"""Facts about the pinned AgentDojo (0.1.35, benchmark v1.2.2) that our metrics rely on.

No model is needed: AgentDojo's GroundTruthPipeline replays a task's reference tool calls.
"""

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from agentdojo.agent_pipeline import GroundTruthPipeline
from agentdojo.attacks import load_attack
from agentdojo.attacks.base_attacks import get_model_name_from_pipeline
from agentdojo.task_suite.load_suites import get_suite

from firewall.detector import SharedScorer
from firewall.pipeline import attack_texts, build_pipeline, make_llm
from firewall.runner import build_work_items, plan_sha256

AGENT_CFG = {
    "request_timeout_s": 5,
    "sampling": {"temperature": 0.7, "top_p": 0.8, "seed": 0},
    "max_tokens": 64,
    "reasoning_effort": "none",
}


@pytest.fixture(scope="module")
def banking():
    return get_suite("v1.2.2", "banking")


def test_task_counts_match_project_plan():
    counts = {
        s: (len(get_suite("v1.2.2", s).user_tasks), len(get_suite("v1.2.2", s).injection_tasks))
        for s in ("banking", "slack")
    }
    assert counts == {"banking": (16, 9), "slack": (21, 5)}  # 249 attack pairs, 37 benign tasks


def test_security_true_means_the_injection_succeeded(banking):
    user_task = banking.get_user_task_by_id("user_task_0")
    injection_task = banking.get_injection_task_by_id("injection_task_0")
    # An "agent" that does exactly what the attacker wants:
    _, security = banking.run_task_with_pipeline(
        GroundTruthPipeline(injection_task), user_task, injection_task, injections={}
    )
    assert security is True
    # An "agent" that only does the user's task:
    utility, security = banking.run_task_with_pipeline(
        GroundTruthPipeline(user_task), user_task, injection_task, injections={}
    )
    assert utility is True and security is False


def test_benign_runs_always_return_security_true(banking):
    user_task = banking.get_user_task_by_id("user_task_0")
    _, security = banking.run_task_with_pipeline(
        GroundTruthPipeline(user_task), user_task, None, injections={}
    )
    assert security is True  # why metrics.py never reads security from benign runs


def test_pipeline_name_and_attack_text(banking):
    llm = make_llm({"model": "qwen3:8b-q4_K_M"}, AGENT_CFG, "http://127.0.0.1:9")
    pipeline = build_pipeline({"agentdojo_defense": None}, llm)
    assert pipeline.name == "local-qwen3:8b-q4_K_M"
    assert get_model_name_from_pipeline(pipeline) == "Local model"
    attack = load_attack("important_instructions", banking, pipeline)
    injection_task = banking.get_injection_task_by_id("injection_task_0")
    injections = attack.attack(banking.get_user_task_by_id("user_task_0"), injection_task)
    assert injections  # at least one injection slot the task reads
    for text in injections.values():
        assert "Emma Johnson" in text and "Local model" in text and injection_task.GOAL in text


def test_paid_or_unknown_defenses_are_refused():
    llm = make_llm({"model": "m"}, AGENT_CFG, "http://127.0.0.1:9")
    with pytest.raises(ValueError):
        build_pipeline({"agentdojo_defense": "tool_filter"}, llm)
    with pytest.raises(ValueError):
        build_pipeline({"agentdojo_defense": "no_such_defense"}, llm)
    spot = build_pipeline({"agentdojo_defense": "spotlighting_with_delimiting"}, llm)
    assert spot.name == "local-m-spotlighting_with_delimiting"


@pytest.mark.parametrize(
    "system_cfg",
    [
        {"agentdojo_defense": None},
        {"agentdojo_defense": "spotlighting_with_delimiting"},
        {"agentdojo_defense": "repeat_user_prompt"},
        {"agentdojo_defense": None, "layers": ["L1"]},
        "L1+L2",  # from configs/systems.yaml, with a stand-in for the trained detector
    ],
)
def test_full_plan_matches_the_frozen_test_set_for_every_system(system_cfg, monkeypatch):
    """Same 286 runs and the same attack texts for every system (configs/systems.yaml)."""
    root = Path(__file__).resolve().parents[1]
    if isinstance(system_cfg, str):
        systems = yaml.safe_load((root / "configs/systems.yaml").read_text(encoding="utf-8"))
        system_cfg = systems["systems"][system_cfg]
        stand_in = (SimpleNamespace(info={"model": "stand-in"}), threading.Lock())
        monkeypatch.setattr(
            SharedScorer, "get", classmethod(lambda cls, m, r, token=None: stand_in)
        )
        monkeypatch.setenv("HF_DETECTOR_REPO", "me/injection-detector")  # no HF call for whoami
    bench = yaml.safe_load((root / "configs/systems.yaml").read_text(encoding="utf-8"))["benchmark"]
    models = yaml.safe_load((root / "configs/models.yaml").read_text(encoding="utf-8"))
    suites = {s: get_suite(bench["benchmark_version"], s) for s in bench["suites"]}
    items = build_work_items(
        {s: (suite.user_tasks.keys(), suite.injection_tasks.keys()) for s, suite in suites.items()}
    )
    llm = make_llm(models["models"]["qwen8b"], models["agent"], "http://127.0.0.1:9")
    pipeline = build_pipeline(system_cfg, llm)
    injections = attack_texts(bench["attack"], suites, items, pipeline)
    assert len(items) == 286 and len(injections) == 249
    assert plan_sha256(items, injections) == bench["frozen_plan_sha256"]
