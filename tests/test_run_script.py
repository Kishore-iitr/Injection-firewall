"""scripts/run_agentdojo.py end to end, with a fake model server and a fake Hugging Face repo.

Checks what a lost Kaggle session depends on: progress reaches the Hub, a new session resumes
from it (only unfinished runs are redone), and a finished run is not written twice.
"""

import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from agentdojo.task_suite.load_suites import get_suite

import firewall.hub
import firewall.pipeline
import firewall.runner
from firewall.hub import merge_tree

REPO = Path(__file__).resolve().parents[1]
ITEMS = ["banking/user_task_0/-", "banking/user_task_1/-"]


def load_script():
    spec = importlib.util.spec_from_file_location(
        "run_agentdojo", REPO / "scripts/run_agentdojo.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeServerClient:
    """openai.OpenAI stand-in: the agent answers at once; can fail one user task's prompt."""

    fail_prompt: str | None = None
    calls: list[str] = []

    def __init__(self, **kwargs):
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kwargs):
        content = next(m["content"] for m in kwargs["messages"] if m["role"] == "user")
        prompt = content if isinstance(content, str) else "".join(b["text"] for b in content)
        FakeServerClient.calls.append(prompt)
        if prompt == FakeServerClient.fail_prompt:
            raise ConnectionError("server lost")
        message = NS(content="Done.", tool_calls=None, model_extra={})
        return NS(
            choices=[NS(message=message, finish_reason="stop")],
            usage=NS(prompt_tokens=100, completion_tokens=5),
        )


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A scratch project folder (configs only), a fake Hub folder, no network, no sleeping."""
    work, fake_hub = tmp_path / "work", tmp_path / "hub"
    shutil.copytree(REPO / "configs", work / "configs")
    fake_hub.mkdir()

    def push(local, remote, repo_id, message="sync"):
        local = Path(local)
        if local.is_file():
            (fake_hub / remote).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local, fake_hub / remote)
        elif local.is_dir():
            shutil.copytree(local, fake_hub / remote, dirs_exist_ok=True)
        return local.exists()

    def pull(remote, local, repo_id):
        return merge_tree(fake_hub / remote, Path(local)) if (fake_hub / remote).exists() else []

    monkeypatch.setattr(firewall.hub, "runs_repo", lambda: "me/injection-firewall-runs")
    monkeypatch.setattr(firewall.hub, "ensure_repo", lambda repo_id: None)
    monkeypatch.setattr(firewall.hub, "push", push)
    monkeypatch.setattr(firewall.hub, "pull", pull)
    monkeypatch.setattr(firewall.pipeline.openai, "OpenAI", FakeServerClient)
    monkeypatch.setattr(firewall.runner.time, "sleep", lambda s: None)
    FakeServerClient.calls = []
    FakeServerClient.fail_prompt = None

    def run_session(monkeypatch=monkeypatch):
        mod = load_script()
        monkeypatch.setattr(mod, "ROOT", work)
        monkeypatch.setattr(
            mod,
            "check_server",
            lambda url, model_cfg, version, top_k: {
                "base_url": url,
                "ollama_version": version,
                "model": model_cfg["model"],
                "digest": model_cfg["ollama_digest"],
                "context_length": 16384,
                "gpu_share": 1.0,
            },
        )
        argv = ["run_agentdojo.py", "--system", "D0", "--model", "qwen4b", "--suites", "banking"]
        argv += ["--items", *ITEMS, "--out-dir", "results/t", "--hardware", "test"]
        argv += ["--hub-sync", "--hub-every", "3600"]
        monkeypatch.setattr(sys, "argv", argv)
        return mod.main()

    return NS(work=work, hub=fake_hub, run=run_session)


def lose_session(work: Path) -> None:
    """Kaggle restarted: everything outside the Hub is gone."""
    shutil.rmtree(work / "data", ignore_errors=True)
    shutil.rmtree(work / "results", ignore_errors=True)


def test_lost_session_resumes_from_the_hub_and_finished_run_is_skipped(env):
    prompt_1 = get_suite("v1.2.2", "banking").get_user_task_by_id("user_task_1").PROMPT

    # Session 1: user_task_1 keeps failing, user_task_0 finishes. Exit 2, no run JSON yet.
    FakeServerClient.fail_prompt = prompt_1
    assert env.run() == 2
    hub_ckpt = env.hub / "data/partial/D0_qwen4b.jsonl"
    rows = [json.loads(line) for line in hub_ckpt.read_text(encoding="utf-8").splitlines()]
    assert [r["type"] for r in rows].count("session") == 1
    done = {r["key"]: r["error"] is None for r in rows if r["type"] == "run"}
    assert done == {ITEMS[0]: True, ITEMS[1]: False}
    assert not (env.hub / "results").exists()

    # Session 2 on a fresh machine: pulls the checkpoint and redoes only user_task_1.
    lose_session(env.work)
    FakeServerClient.fail_prompt, FakeServerClient.calls = None, []
    assert env.run() == 0
    assert FakeServerClient.calls == [prompt_1]
    run_jsons = sorted((env.hub / "results/t").glob("*.json"))
    assert len(run_jsons) == 1
    run = json.loads(run_jsons[0].read_text(encoding="utf-8"))
    assert run["config"]["run_name"] == "D0_qwen4b"
    assert run["metrics"]["n_runs"] == 2 and run["metrics"]["n_errors"] == 0
    assert (env.hub / "results/t" / f"{run_jsons[0].stem}.items.jsonl").exists()

    # Session 3 (Run All again): the run is already done; nothing runs, nothing new is written.
    lose_session(env.work)
    FakeServerClient.calls = []
    assert env.run() == 0
    assert FakeServerClient.calls == []
    assert sorted((env.hub / "results/t").glob("*.json")) == run_jsons
