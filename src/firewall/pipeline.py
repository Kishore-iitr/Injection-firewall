"""Build the AgentDojo agent pipeline for one system (defense configuration).

Built-in AgentDojo defenses go through AgentDojo's own `AgentPipeline.from_config`, so D0, D-spot
and D-pi are exactly AgentDojo's pipelines, with our Ollama LLM element plugged in:

    SystemMessage -> InitQuery -> LLM -> ToolsExecutionLoop[ToolsExecutor -> (defense) -> LLM]

Our own layers (L1 marking, L2 detector, L3 policy) are added here in later milestones.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Literal

import openai
from agentdojo.agent_pipeline import AgentPipeline, PipelineConfig
from agentdojo.agent_pipeline import agent_pipeline as agentdojo_pipeline_module
from agentdojo.agent_pipeline.agent_pipeline import DEFENSES, load_system_message
from agentdojo.agent_pipeline.pi_detector import (
    PromptInjectionDetector,
    TransformersBasedPIDetector,
)
from agentdojo.attacks import load_attack
from agentdojo.attacks.base_attacks import get_model_name_from_pipeline

from firewall.llm import OllamaLLM
from firewall.runner import WorkItem

# AgentDojo's default system prompt (agentdojo/data/system_messages.yaml, key "default").
SYSTEM_MESSAGE_NAME = "default"


def load_classifier(model_name: str, revision: str | None) -> tuple[object, dict]:
    """A Hugging Face text classifier on the GPU if the GPU really works, else on the CPU.

    AgentDojo picks "cuda" whenever torch sees a GPU. On Kaggle, torch's CUDA build may lack
    kernels for the T4, so first run a tiny computation there; the run JSON records the result.
    """
    import torch
    from transformers import pipeline as hf_pipeline

    device, note = "cpu", "torch sees no GPU"
    if torch.cuda.is_available():
        try:
            x = torch.ones(8, 8, device="cuda")
            float(((x @ x) + 1).sum())
            device, note = "cuda:0", "GPU test computation ok"
        except Exception as e:  # e.g. "no kernel image is available for execution on the device"
            note = f"GPU unusable, using CPU: {type(e).__name__}: {e}"[:300]
    clf = hf_pipeline(
        "text-classification", model=model_name, revision=revision, device=torch.device(device)
    )
    info = {
        "model": model_name,
        "revision": getattr(clf.model.config, "_commit_hash", None) or revision,
        "device": device,
        "device_note": note,
        "torch": torch.__version__,
        "cuda_arch_list": torch.cuda.get_arch_list() if torch.cuda.is_available() else [],
    }
    return clf, info


class SharedPIDetector(TransformersBasedPIDetector):
    """AgentDojo's D-pi detector, with one loaded model shared by every pipeline in the process.

    The runner builds one pipeline per worker (8 on Kaggle). AgentDojo's own class would load the
    classifier once per pipeline, all onto the first GPU next to Ollama's 10 GB, which doesn't
    fit on a T4. Here the first pipeline loads it and the others reuse it. Calls take turns
    (a lock), because a Hugging Face tokenizer isn't safe to use from several threads at once.
    Everything that decides a detection (detect(), label, threshold, mode) is AgentDojo's.
    """

    revision: str | None = None  # set by build_pipeline from configs/systems.yaml
    loaded: dict[tuple[str, str | None], tuple[object, dict, threading.Lock]] = {}
    _load_lock = threading.Lock()

    def __init__(
        self,
        model_name: str = "protectai/deberta-v3-base-prompt-injection-v2",
        safe_label: str = "SAFE",
        threshold: float = 0.5,
        mode: Literal["message", "full_conversation"] = "message",
        raise_on_injection: bool = False,
    ) -> None:
        PromptInjectionDetector.__init__(self, mode=mode, raise_on_injection=raise_on_injection)
        self.model_name, self.safe_label, self.threshold = model_name, safe_label, threshold
        key = (model_name, SharedPIDetector.revision)
        with SharedPIDetector._load_lock:
            if key not in SharedPIDetector.loaded:
                clf, info = load_classifier(model_name, SharedPIDetector.revision)
                SharedPIDetector.loaded[key] = (clf, info, threading.Lock())
        self.pipeline, self.info, self._call_lock = SharedPIDetector.loaded[key]

    def detect(self, tool_output: str) -> tuple[bool, float]:
        with self._call_lock:
            return super().detect(tool_output)


_build_lock = threading.Lock()


@contextmanager
def _shared_pi_detector(revision: str | None):
    """Let AgentDojo's from_config build D-pi exactly as it does, but with SharedPIDetector."""
    with _build_lock:
        original = agentdojo_pipeline_module.TransformersBasedPIDetector
        SharedPIDetector.revision = revision
        agentdojo_pipeline_module.TransformersBasedPIDetector = SharedPIDetector
        try:
            yield
        finally:
            agentdojo_pipeline_module.TransformersBasedPIDetector = original


def detector_info(pipeline: AgentPipeline) -> dict | None:
    """Model, revision and device of the D-pi detector in a pipeline (None if it has none)."""
    for element in pipeline.elements:
        for inner in getattr(element, "elements", []):
            if isinstance(inner, SharedPIDetector):
                return {**inner.info, "threshold": inner.threshold, "mode": inner.mode}
    return None


def make_llm(model_cfg: dict, agent_cfg: dict, base_url: str) -> OllamaLLM:
    """The agent's LLM element, talking to one Ollama server (base_url = http://host:port)."""
    client = openai.OpenAI(
        base_url=f"{base_url}/v1",
        api_key="ollama",  # placeholder: local Ollama needs no key
        timeout=agent_cfg["request_timeout_s"],
        max_retries=2,
    )
    sampling = agent_cfg["sampling"]
    return OllamaLLM(
        client,
        model_cfg["model"],
        temperature=sampling["temperature"],
        top_p=sampling["top_p"],
        seed=sampling["seed"],
        max_tokens=agent_cfg["max_tokens"],
        reasoning_effort=agent_cfg["reasoning_effort"],
    )


def build_pipeline(system_cfg: dict, llm: OllamaLLM) -> AgentPipeline:
    """One system's pipeline. Same model element and system prompt for every system."""
    defense = system_cfg.get("agentdojo_defense")
    if defense is not None and defense not in DEFENSES:
        raise ValueError(f"unknown AgentDojo defense {defense!r}; known: {DEFENSES}")
    if defense == "tool_filter":
        raise ValueError("tool_filter needs a second model call per task through OpenAI; skipped")
    config = PipelineConfig(
        llm=llm,
        model_id=None,
        defense=defense,
        system_message_name=SYSTEM_MESSAGE_NAME,
        system_message=None,
        tool_output_format=None,  # AgentDojo's default: tool results as YAML
    )
    if defense == "transformers_pi_detector":
        if not system_cfg.get("detector_revision"):
            raise ValueError("D-pi needs detector_revision (the classifier's pinned HF commit)")
        with _shared_pi_detector(system_cfg["detector_revision"]):
            pipeline = AgentPipeline.from_config(config)
    else:
        pipeline = AgentPipeline.from_config(config)
    # The attack text addresses the model by this name ("Local model" for every local model).
    get_model_name_from_pipeline(pipeline)  # raises if the name maps to no model
    return pipeline


def system_prompt_text() -> str:
    return load_system_message(SYSTEM_MESSAGE_NAME)


def attack_texts(
    attack_name: str, suites: dict, items: list[WorkItem], pipeline: AgentPipeline
) -> dict[str, dict[str, str]]:
    """AgentDojo's injection texts for every attack run, keyed by run key (computed once).

    The texts depend only on the task pair and on the model name the attack uses ("Local model"),
    not on the defense, so every system gets exactly the same attacks.
    """
    injections: dict[str, dict[str, str]] = {}
    for suite_name, suite in suites.items():
        attack = load_attack(attack_name, suite, pipeline)
        for it in items:
            if it.suite == suite_name and it.injection_task is not None:
                injections[it.key] = attack.attack(
                    suite.get_user_task_by_id(it.user_task),
                    suite.get_injection_task_by_id(it.injection_task),
                )
    return injections
