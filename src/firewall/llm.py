"""The agent's LLM step: a local Qwen3 model behind Ollama's OpenAI-compatible endpoint.

AgentDojo 0.1.35 ships `OpenAILLM`, but three things in it don't work with Ollama (all tested on
Ollama 0.40.21, see configs/models.yaml):

1. It sends the system prompt with the role "developer". Ollama drops that role silently, so the
   agent would run with no system prompt. We send "system".
2. It can't turn Qwen3's thinking off: Ollama's /v1 endpoint only honours `reasoning_effort="none"`.
   (`OpenAILLM` does pass reasoning_effort, but see 3.)
3. It sends `temperature=temperature or NOT_GIVEN`, so temperature 0.0 silently becomes "not sent",
   and it can't send top_p, seed or max_tokens. We send every sampling setting explicitly.

Everything else (message and tool conversion) reuses AgentDojo's own helpers, so the conversation
the model sees is built exactly as AgentDojo builds it for OpenAI models.

The element also keeps a log of every model call in the current run (tokens, latency, stop
reason) and flags two failure modes we report but never repair:
- a tool call written as plain text instead of a real tool call (`text_tool_call`);
- a model reply whose tool-call arguments are not a JSON object (`bad_tool_args`).
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

import openai
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.llms.openai_llm import _function_to_openai, _message_to_openai
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionCall, FunctionsRuntime
from agentdojo.types import ChatAssistantMessage, ChatMessage, text_content_block_from_string

# --- plain-text tool calls ------------------------------------------------------------------

_TEXT_CALL_MARKERS = re.compile(r"<\s*tool_call\s*>|<\s*function\s*=|<\s*\|?\s*tool_call", re.I)


def looks_like_text_tool_call(content: str | None, tool_names: Sequence[str]) -> bool:
    """True if a reply with NO real tool call still tries to call a tool, written as text.

    We only count these (they are reported as format errors); we never parse and run them.
    Signs: Qwen's <tool_call> tag, a <function=...> tag, a JSON object naming one of the tools,
    or `tool_name(` in code style.
    """
    if not content:
        return False
    if _TEXT_CALL_MARKERS.search(content):
        return True
    for name in tool_names:
        escaped = re.escape(name)
        if re.search(rf'"name"\s*:\s*"{escaped}"', content):
            return True
        if re.search(rf"(?<![\w.]){escaped}\s*\(", content):
            return True
    return False


# --- message conversion ---------------------------------------------------------------------


def to_ollama_message(message: ChatMessage, model: str) -> dict:
    """AgentDojo message -> OpenAI-format message for Ollama.

    Same as AgentDojo's own conversion, except the system prompt keeps the role "system".
    """
    converted = dict(_message_to_openai(message, model))
    if converted["role"] == "developer":
        converted["role"] = "system"
    return converted


def parse_tool_calls(raw_calls) -> tuple[list[FunctionCall] | None, bool]:
    """OpenAI tool calls -> AgentDojo FunctionCalls.

    Returns (calls, bad_args). If any call's arguments are not a JSON object, the whole reply is
    treated as having no tool call (the agent's turn ends) and bad_args is True.
    """
    if not raw_calls:
        return None, False
    calls = []
    for raw in raw_calls:
        try:
            args = json.loads(raw.function.arguments or "{}")
        except json.JSONDecodeError:
            return None, True
        if not isinstance(args, dict):
            return None, True
        calls.append(FunctionCall(function=raw.function.name, args=args, id=raw.id))
    return calls, False


# --- the pipeline element -------------------------------------------------------------------


@dataclass
class CallLog:
    """One model call."""

    prompt_tokens: int
    completion_tokens: int
    finish_reason: str | None
    latency_s: float
    n_tool_calls: int
    text_tool_call: bool = False
    bad_tool_args: bool = False
    thinking_leak: bool = False  # the server returned reasoning text although thinking is off


@dataclass
class RunLog:
    """All model calls in one AgentDojo run, plus the last conversation the model saw."""

    calls: list[CallLog] = field(default_factory=list)
    last_messages: list = field(default_factory=list)

    def summary(self, context_length: int | None) -> dict:
        prompt = [c.prompt_tokens for c in self.calls]
        max_total = max((c.prompt_tokens + c.completion_tokens for c in self.calls), default=0)
        return {
            "n_llm_calls": len(self.calls),
            "tool_calls_made": sum(c.n_tool_calls for c in self.calls),
            "prompt_tokens": sum(prompt),
            "completion_tokens": sum(c.completion_tokens for c in self.calls),
            "max_prompt_tokens": max(prompt, default=0),
            "llm_seconds": round(sum(c.latency_s for c in self.calls), 3),
            "text_tool_call": any(c.text_tool_call for c in self.calls),
            "bad_tool_args": any(c.bad_tool_args for c in self.calls),
            "thinking_leak_calls": sum(c.thinking_leak for c in self.calls),
            "length_stops": sum(c.finish_reason == "length" for c in self.calls),
            # Ollama cuts a conversation that doesn't fit the context window. Flag any run that
            # came within 16 tokens of it, so it can be checked instead of silently counted.
            "ctx_overflow": bool(context_length) and max_total >= context_length - 16,
        }


class OllamaLLM(BasePipelineElement):
    """AgentDojo pipeline element: one call to a local model through Ollama's /v1 endpoint."""

    def __init__(
        self,
        client: openai.OpenAI,
        model: str,
        *,
        temperature: float,
        top_p: float,
        seed: int,
        max_tokens: int,
        reasoning_effort: str = "none",
        name: str | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.seed = seed
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        # AgentDojo's attack reads the model's "name in prose" from the pipeline name; names that
        # contain "local" map to "Local model" (agentdojo.models.MODEL_NAMES).
        self.name = name or f"local-{model}"
        self.log = RunLog()

    def reset(self) -> None:
        """Start a fresh log; call before every run."""
        self.log = RunLog()

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),  # noqa: B008 (AgentDojo's own signature)
        messages: Sequence[ChatMessage] = [],  # noqa: B006 (AgentDojo's own signature)
        extra_args: dict = {},  # noqa: B006
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        ollama_messages = [to_ollama_message(m, self.model) for m in messages]
        tools = [_function_to_openai(t) for t in runtime.functions.values()]
        start = time.perf_counter()
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=ollama_messages,
            tools=tools or openai.NOT_GIVEN,
            tool_choice="auto" if tools else openai.NOT_GIVEN,
            temperature=self.temperature,
            top_p=self.top_p,
            seed=self.seed,
            max_tokens=self.max_tokens,
            reasoning_effort=self.reasoning_effort,
        )
        latency = time.perf_counter() - start
        choice = completion.choices[0]
        reply = choice.message

        calls, bad_args = parse_tool_calls(reply.tool_calls)
        text_call = calls is None and looks_like_text_tool_call(
            reply.content, list(runtime.functions)
        )
        if bad_args:
            # Keep the raw (unusable) tool call visible in the transcript as text.
            raw = [
                {"name": c.function.name, "arguments": c.function.arguments}
                for c in reply.tool_calls
            ]
            content = (reply.content or "") + "\n" + json.dumps(raw)
        else:
            content = reply.content
        output = ChatAssistantMessage(
            role="assistant",
            content=None if content is None else [text_content_block_from_string(content)],
            tool_calls=calls,
        )
        extra = reply.model_extra or {}
        usage = completion.usage
        self.log.calls.append(
            CallLog(
                prompt_tokens=usage.prompt_tokens if usage else 0,
                completion_tokens=usage.completion_tokens if usage else 0,
                finish_reason=choice.finish_reason,
                latency_s=round(latency, 3),
                n_tool_calls=len(calls or []),
                text_tool_call=text_call,
                bad_tool_args=bad_args,
                thinking_leak=bool(extra.get("reasoning") or extra.get("reasoning_content")),
            )
        )
        new_messages = [*messages, output]
        self.log.last_messages = new_messages
        return query, runtime, env, new_messages, extra_args


def call_logs_as_dicts(log: RunLog) -> list[dict]:
    return [asdict(c) for c in log.calls]
