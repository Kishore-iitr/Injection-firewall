"""Build the AgentDojo agent pipeline for one system (defense configuration).

Built-in AgentDojo defenses go through AgentDojo's own `AgentPipeline.from_config`, so D0, D-spot
and D-pi are exactly AgentDojo's pipelines, with our Ollama LLM element plugged in:

    SystemMessage -> InitQuery -> LLM -> ToolsExecutionLoop[ToolsExecutor -> (defense) -> LLM]

Our own layers (L1 marking, L2 detector, L3 policy) are added here in later milestones.
"""

from __future__ import annotations

import openai
from agentdojo.agent_pipeline import AgentPipeline, PipelineConfig
from agentdojo.agent_pipeline.agent_pipeline import DEFENSES, load_system_message
from agentdojo.attacks import load_attack
from agentdojo.attacks.base_attacks import get_model_name_from_pipeline

from firewall.llm import OllamaLLM
from firewall.runner import WorkItem

# AgentDojo's default system prompt (agentdojo/data/system_messages.yaml, key "default").
SYSTEM_MESSAGE_NAME = "default"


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
