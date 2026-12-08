"""Sync run outputs with the private Hugging Face repo (see src/firewall/hub.py).

  uv run scripts/hub_sync.py check                                    # create repo, test write
  uv run scripts/hub_sync.py pull --remote results --local results    # laptop: get Kaggle results
  uv run scripts/hub_sync.py pull --remote data/partial --local data/partial   # resume a run
  uv run scripts/hub_sync.py push --local results --remote results

Needs HF_TOKEN with write access (env, Kaggle secret or .env). HF_RUNS_REPO overrides the repo
id (default: <your user>/injection-firewall-runs). A pull never replaces a local file with a
smaller one, so a newer local checkpoint is kept.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from firewall import hub

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.splitlines()[1:]),
    )
    ap.add_argument("action", choices=["check", "push", "pull"])
    ap.add_argument("--local", help="local file or folder (relative to the repo root, or absolute)")
    ap.add_argument("--remote", help="path in the Hub repo, e.g. results or data/partial")
    ap.add_argument("--message", default="sync from Kaggle")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")

    try:
        repo_id = hub.runs_repo()
    except Exception as e:
        sys.exit(
            f"Can't reach your Hugging Face account ({type(e).__name__}). Put your token in "
            f"{ROOT / '.env'} as HF_TOKEN=hf_... (a copy of .env.example; .env is never "
            "committed), or set the HF_TOKEN environment variable."
        )
    if args.action == "check":
        try:
            hub.ensure_repo(repo_id)
        except Exception as e:
            sys.exit(
                f"Can't write to https://huggingface.co/{repo_id} ({type(e).__name__}: {e}).\n"
                "HF_TOKEN needs write access: on huggingface.co -> Settings -> Access Tokens, "
                "create a token with 'Write' (or fine-grained: write to your repos), and use it."
            )
        print(f"OK: outputs sync to private repo https://huggingface.co/{repo_id}")
        return
    if not (args.local and args.remote):
        sys.exit("push/pull need --local and --remote")
    local = Path(args.local) if Path(args.local).is_absolute() else ROOT / args.local
    if args.action == "push":
        if hub.push(local, args.remote, repo_id, args.message):
            print(f"pushed {local} -> {repo_id}/{args.remote}")
        else:
            print(f"nothing to push: {local} doesn't exist")
    else:
        copied = hub.pull(args.remote, local, repo_id)
        for path in copied:
            print("  got", path)
        print(f"pulled {len(copied)} new/larger files {repo_id}/{args.remote} -> {local}")


if __name__ == "__main__":
    main()
