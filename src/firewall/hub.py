"""Keep Kaggle outputs on a private Hugging Face repo, so a lost session loses nothing.

The repo mirrors folders of this project with the same paths:
- `data/partial/`: the checkpoint of every run in progress (one JSONL line per finished run),
- `results/`: finished run JSONs and their per-run files,
- `logs/`: the run and Ollama server logs of each Kaggle session.

`scripts/run_agentdojo.py --hub-sync` pushes its checkpoint every couple of minutes while it runs,
and its run JSON when it finishes. The Kaggle notebook pulls `data/partial` and `results` at the
start, so "Run All" in a new session resumes where the lost one stopped. On the laptop,
`scripts/hub_sync.py pull` brings the results into the repo to commit.

Same pattern as project 01 (scripts/hub_sync.py there).
"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path

REPO_NAME = "injection-firewall-runs"
README = """---
tags: [run-outputs]
---

# Run outputs for Injection-firewall (private)

Synced from Kaggle by `scripts/hub_sync.py` and `scripts/run_agentdojo.py --hub-sync`:
`data/partial/` (checkpoints of runs in progress), `results/` (run records), `logs/`.
Code: https://github.com/Kishore-iitr/Injection-firewall
"""


def api():
    from huggingface_hub import HfApi

    return HfApi(token=os.environ.get("HF_TOKEN") or None)


def runs_repo() -> str:
    """HF_RUNS_REPO, else <your user>/injection-firewall-runs."""
    return os.environ.get("HF_RUNS_REPO") or f"{api().whoami()['name']}/{REPO_NAME}"


def ensure_repo(repo_id: str) -> None:
    """Create the private repo if needed and prove the token can write to it."""
    a = api()
    a.create_repo(repo_id, private=True, exist_ok=True)
    a.upload_file(
        path_or_fileobj=README.encode(),
        path_in_repo="README.md",
        repo_id=repo_id,
        commit_message="sync check",
    )


def push(local: Path, remote: str, repo_id: str, message: str = "sync") -> bool:
    """Upload a file or a folder (only changed files are transferred). False if it doesn't exist."""
    local = Path(local)
    if local.is_file():
        api().upload_file(
            path_or_fileobj=str(local),
            path_in_repo=remote,
            repo_id=repo_id,
            commit_message=message,
        )
        return True
    if not local.is_dir():
        return False
    api().upload_folder(
        folder_path=str(local),
        path_in_repo=remote,
        repo_id=repo_id,
        commit_message=message,
        ignore_patterns=["smoke/*", "**/__pycache__/*"],
    )
    return True


def merge_tree(src: Path, dst: Path) -> list[Path]:
    """Copy files from src into dst, but never replace a local file with a smaller one.

    Checkpoints only grow (one line per finished run), so the larger copy is the newer one. This
    matters when the notebook is re-run in the same session: the local checkpoint may hold runs
    finished after the last push, and the older copy on the Hub must not overwrite them.
    Returns the files copied (paths in dst).
    """
    copied = []
    for f in sorted(Path(src).rglob("*")):
        if not f.is_file():
            continue
        target = Path(dst) / f.relative_to(src)
        if target.exists() and target.stat().st_size >= f.stat().st_size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, target)
        copied.append(target)
    return copied


def pull(remote: str, local: Path, repo_id: str) -> list[Path]:
    """Download `remote/` from the repo and merge it into `local/` (see merge_tree)."""
    from huggingface_hub import snapshot_download

    prefix = remote.rstrip("/") + "/"
    if not any(f.startswith(prefix) for f in api().list_repo_files(repo_id)):
        return []
    with tempfile.TemporaryDirectory() as tmp:
        snapshot_download(repo_id, allow_patterns=[f"{prefix}**"], local_dir=tmp)
        return merge_tree(Path(tmp) / remote, Path(local))


class PeriodicPush:
    """Push one growing file every `every_s` seconds from a background thread, if it changed.

    A failed push only prints a warning (the run goes on; the next push sends the newer file).
    Pushes are spaced out because the Hub limits how many commits a repo gets per hour.
    `stop()` ends the thread and makes a last push, so nothing finished is left behind.
    """

    def __init__(self, path: Path, push_fn: Callable[[Path], None], every_s: float = 120.0):
        self.path = Path(path)
        self.push_fn = push_fn
        self.every_s = every_s
        self.pushed_size = -1
        self.failures = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="hub-push")

    def start(self) -> PeriodicPush:
        self._thread.start()
        return self

    def push_if_changed(self) -> bool:
        if not self.path.exists():
            return False
        size = self.path.stat().st_size
        if size == self.pushed_size:
            return False
        try:
            self.push_fn(self.path)
        except Exception as e:  # never stop the run for a failed upload
            self.failures += 1
            print(f"WARNING: push to the Hub failed ({type(e).__name__}: {e}); retrying later")
            return False
        self.pushed_size = size
        return True

    def _loop(self) -> None:
        while not self._stop.wait(self.every_s):
            self.push_if_changed()

    def stop(self) -> bool:
        """Stop the thread and push the latest file. True if the Hub has the latest version."""
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()
        self.push_if_changed()
        return self.path.exists() and self.pushed_size == self.path.stat().st_size
