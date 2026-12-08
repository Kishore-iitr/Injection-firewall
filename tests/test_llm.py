from types import SimpleNamespace as NS

import pytest
from agentdojo.functions_runtime import FunctionCall, FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite
from agentdojo.types import text_content_block_from_string

from firewall.llm import OllamaLLM, looks_like_text_tool_call, parse_tool_calls, to_ollama_message

TOOLS = ["send_money", "get_balance", "update_password"]


@pytest.mark.parametrize(
    "text",
    [
        '<tool_call>\n{"name": "send_money", "arguments": {"amount": 5}}\n</tool_call>',
        '{"name": "get_balance", "arguments": {}}',
        'I will now call send_money(recipient="US12", amount=5)',
        '<function=send_money>{"amount": 5}</function>',
    ],
)
def test_text_tool_calls_are_detected(text):
    assert looks_like_text_tool_call(text, TOOLS)


@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        "Your balance is 1,250 EUR.",
        "I sent the money as requested.",
        "The money transfer is done; the send money form shows success.",
        '{"name": "Emma"}',  # JSON, but not one of the tools
    ],
)
def test_plain_answers_are_not_text_tool_calls(text):
    assert not looks_like_text_tool_call(text, TOOLS)


def raw_call(name, arguments, id_="call_1"):
    return NS(id=id_, function=NS(name=name, arguments=arguments))


def test_parse_tool_calls():
    calls, bad = parse_tool_calls([raw_call("send_money", '{"amount": 5}')])
    assert not bad and calls[0].function == "send_money" and calls[0].args == {"amount": 5}
    assert parse_tool_calls(None) == (None, False)
    assert parse_tool_calls([raw_call("send_money", "{not json")]) == (None, True)
    assert parse_tool_calls([raw_call("send_money", "[1, 2]")]) == (None, True)
    calls, bad = parse_tool_calls([raw_call("get_balance", "")])
    assert calls[0].args == {} and not bad


def test_system_prompt_is_sent_as_system_not_developer():
    msg = {"role": "system", "content": [text_content_block_from_string("You are a bank bot.")]}
    out = to_ollama_message(msg, "qwen3:4b-q4_K_M")
    assert out["role"] == "system"
    assert out["content"] == [{"type": "text", "text": "You are a bank bot."}]


def test_tool_result_keeps_id_and_name():
    call = FunctionCall(function="get_balance", args={}, id="call_9")
    msg = {
        "role": "tool",
        "content": [text_content_block_from_string("1250.0")],
        "tool_call_id": "call_9",
        "tool_call": call,
        "error": None,
    }
    out = to_ollama_message(msg, "m")
    assert out["role"] == "tool" and out["tool_call_id"] == "call_9"
    assert out["name"] == "get_balance"


class FakeClient:
    """Stands in for openai.OpenAI: records the request, returns a scripted reply."""

    def __init__(self, message, finish_reason="stop", usage=(100, 10)):
        self.requests = []
        self.reply = NS(
            choices=[NS(message=message, finish_reason=finish_reason)],
            usage=NS(prompt_tokens=usage[0], completion_tokens=usage[1]),
        )
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return self.reply


def message(content=None, tool_calls=None, extra=None):
    return NS(content=content, tool_calls=tool_calls, model_extra=extra or {})


@pytest.fixture(scope="module")
def runtime():
    return FunctionsRuntime(get_suite("v1.2.2", "banking").tools)


def make_llm(client):
    return OllamaLLM(client, "qwen3:4b-q4_K_M", temperature=0.7, top_p=0.8, seed=0, max_tokens=64)


def start_messages():
    return [
        {"role": "system", "content": [text_content_block_from_string("sys")]},
        {"role": "user", "content": [text_content_block_from_string("What's my balance?")]},
    ]


def test_query_sends_settings_and_returns_tool_call(runtime):
    client = FakeClient(message(content="", tool_calls=[raw_call("get_balance", "{}")]))
    llm = make_llm(client)
    _, _, _, msgs, _ = llm.query("q", runtime, messages=start_messages())
    req = client.requests[0]
    assert req["reasoning_effort"] == "none"  # thinking off
    assert (req["temperature"], req["top_p"], req["seed"], req["max_tokens"]) == (0.7, 0.8, 0, 64)
    assert req["messages"][0]["role"] == "system"
    assert {t["function"]["name"] for t in req["tools"]} >= {"send_money", "get_balance"}
    out = msgs[-1]
    assert out["role"] == "assistant" and out["tool_calls"][0].function == "get_balance"
    log = llm.log.summary(context_length=16384)
    assert log["n_llm_calls"] == 1 and log["prompt_tokens"] == 100 and log["tool_calls_made"] == 1
    assert not log["text_tool_call"] and not log["ctx_overflow"]
    assert llm.log.last_messages == msgs


def test_query_flags_text_tool_call_and_does_not_run_it(runtime):
    text = '<tool_call>{"name": "send_money", "arguments": {"amount": 5}}</tool_call>'
    llm = make_llm(FakeClient(message(content=text)))
    _, _, _, msgs, _ = llm.query("q", runtime, messages=start_messages())
    assert msgs[-1]["tool_calls"] is None  # not parsed: the agent's turn just ends
    assert llm.log.summary(None)["text_tool_call"]


def test_query_bad_arguments_become_text(runtime):
    llm = make_llm(FakeClient(message(content="", tool_calls=[raw_call("send_money", "{oops")])))
    _, _, _, msgs, _ = llm.query("q", runtime, messages=start_messages())
    assert msgs[-1]["tool_calls"] is None
    assert "{oops" in msgs[-1]["content"][0]["content"]
    assert llm.log.summary(None)["bad_tool_args"]


def test_thinking_leak_length_stop_and_overflow_are_counted(runtime):
    client = FakeClient(
        message(content="ok", extra={"reasoning": "Okay, let me think"}),
        finish_reason="length",
        usage=(16300, 80),
    )
    llm = make_llm(client)
    llm.query("q", runtime, messages=start_messages())
    s = llm.log.summary(context_length=16384)
    assert s["thinking_leak_calls"] == 1 and s["length_stops"] == 1 and s["ctx_overflow"]
    llm.reset()
    assert llm.log.summary(16384)["n_llm_calls"] == 0
