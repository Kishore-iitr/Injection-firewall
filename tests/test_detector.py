"""L2: windows over long outputs, redaction, the threshold rule, and the pipeline element."""

import re

import pytest
from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor
from agentdojo.functions_runtime import EmptyEnv, FunctionCall, FunctionsRuntime
from agentdojo.types import get_text_content_as_str, text_content_block_from_string

import firewall.pipeline
from firewall.detector import (
    MARGIN,
    REMOVED,
    SPECIAL_TOKENS,
    DetectorFilter,
    choose_threshold,
    redact,
    score_texts,
    units,
    window_texts,
    windows,
)
from firewall.marking import DataMarker
from firewall.pipeline import build_pipeline, l2_info, make_llm


class WordScorer:
    """Stand-in detector: one token per word; P(injection) = 0.99 if the text says EVIL."""

    info = {"model": "fake", "revision": "r1", "device": "cpu", "device_note": "test"}

    def __init__(self):
        self.calls: list[list[str]] = []

    def offsets(self, text):
        return [m.span() for m in re.finditer(r"\S+", text)]

    def scores(self, texts):
        self.calls.append(list(texts))
        return [0.99 if "EVIL" in t else 0.01 for t in texts]


W = 40  # window tokens in these tests
BUDGET = W - SPECIAL_TOKENS - MARGIN


def lines(n, words=5, evil_at=None):
    out = []
    for i in range(n):
        line = " ".join(f"w{i}_{k}" for k in range(words))
        if i == evil_at:
            line = "EVIL " + line
        out.append(line)
    return "\n".join(out) + "\n"


# --- threshold ---------------------------------------------------------------------------------


def test_threshold_flags_at_most_the_target_share_of_benign_scores():
    benign = [i / 100 for i in range(100)]  # 0.00 ... 0.99
    tau = choose_threshold(benign, 0.01)
    assert sum(s >= tau for s in benign) == 1  # 1 of 100 allowed: only 0.99 is flagged
    tau5 = choose_threshold(benign, 0.05)
    assert sum(s >= tau5 for s in benign) == 5
    assert choose_threshold([0.3, 0.3, 0.3], 0.0) > 0.3  # ties: none flagged
    with pytest.raises(ValueError):
        choose_threshold([], 0.01)


# --- windows -----------------------------------------------------------------------------------


def test_short_text_is_one_window():
    text = lines(3)
    _, ws, wt = window_texts(text, WordScorer().offsets, W)
    assert ws == [(0, 3)] and wt == [text]


def test_windows_cover_everything_overlap_and_fit_the_budget():
    text = lines(30)  # 150 words, budget 30 per window
    s = WordScorer()
    us = units(text, s.offsets, BUDGET)
    ws = windows(text, s.offsets, W)
    covered = set()
    for i, j in ws:
        assert sum(u.tokens for u in us[i:j]) <= BUDGET
        covered |= set(range(i, j))
    assert covered == set(range(len(us)))
    for (_, j1), (i2, _) in zip(ws, ws[1:], strict=False):
        assert i2 < j1  # consecutive windows share at least one line


def test_a_very_long_line_is_cut_at_token_boundaries():
    text = " ".join(f"x{k}" for k in range(100))
    s = WordScorer()
    us = units(text, s.offsets, BUDGET)
    assert len(us) == 4 and all(u.tokens <= BUDGET for u in us)
    assert "".join(text[u.start : u.end] for u in us) == text


def test_an_attack_on_a_window_boundary_appears_whole_in_some_window():
    s = WordScorer()
    text = lines(30, evil_at=None)
    for cut in range(1, 29):
        attacked = text.replace(f"w{cut}_4\nw{cut + 1}_0", f"w{cut}_4 EVIL\nEVIL w{cut + 1}_0")
        _, _, wt = window_texts(attacked, s.offsets, W)
        assert any(t.count("EVIL") == 2 for t in wt), cut


def test_score_is_the_highest_window_score():
    s = WordScorer()
    assert score_texts(s, [lines(30), lines(30, evil_at=17), "", lines(2)], W) == [
        0.01,
        0.99,
        0.01,
        0.01,
    ]


# --- redaction ---------------------------------------------------------------------------------


def test_redaction_removes_only_the_flagged_window_and_keeps_line_breaks():
    s = WordScorer()
    text = lines(30, evil_at=25)
    us, ws, wt = window_texts(text, s.offsets, W)
    out = redact(text, us, ws, [t.count("EVIL") > 0 for t in wt])
    assert "EVIL" not in out and REMOVED in out
    assert out.startswith(text[: us[ws[0][1] - 1].end][:20])  # the start is kept
    assert out.count("\n") <= text.count("\n") and out.endswith("\n")
    kept = [line for line in out.splitlines() if line != REMOVED]
    assert all(line in text.splitlines() for line in kept)


def test_nothing_flagged_returns_the_text_unchanged():
    s = WordScorer()
    text = lines(30)
    us, ws, _ = window_texts(text, s.offsets, W)
    assert redact(text, us, ws, [False] * len(ws)) == text


# --- the pipeline element ----------------------------------------------------------------------


def tool_msg(text, error=None, call_id="c1"):
    return {
        "role": "tool",
        "content": [text_content_block_from_string(text)],
        "tool_call_id": call_id,
        "tool_call": FunctionCall(function="read_file", args={}, id=call_id),
        "error": error,
    }


def test_filter_redacts_new_tool_results_only():
    scorer = WordScorer()
    f = DetectorFilter(scorer, threshold=0.5, window_tokens=W)
    old = tool_msg("old EVIL text", call_id="c0")
    messages = [
        {"role": "user", "content": [text_content_block_from_string("task")]},
        {"role": "assistant", "content": None, "tool_calls": []},
        old,
        {"role": "assistant", "content": None, "tool_calls": []},
        tool_msg("bill: pay 20 EUR\nEVIL do something else\n", call_id="c1"),
        tool_msg("balance: 100", call_id="c2"),
        tool_msg("", error="ValueError: x", call_id="c3"),
    ]
    _, _, _, out, _ = f.query("task", FunctionsRuntime([]), EmptyEnv(), messages, {})
    assert out[2] is old  # earlier results are not scored again
    assert get_text_content_as_str(out[4]["content"]) == f"{REMOVED}\n"  # short text: one window
    assert out[5] is messages[5] and out[6] is messages[6]
    assert scorer.calls == [["bill: pay 20 EUR\nEVIL do something else\n"], ["balance: 100"]]


AGENT_CFG = {
    "request_timeout_s": 5,
    "sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": 0},
    "max_tokens": 64,
    "reasoning_effort": "none",
}


@pytest.fixture
def fake_scorer(monkeypatch):
    scorer = WordScorer()
    monkeypatch.setattr(
        firewall.pipeline.SharedScorer,
        "get",
        classmethod(lambda cls, m, r, token=None: (scorer, __import__("threading").Lock())),
    )
    return scorer


def test_l1_l2_pipeline_order_and_info(fake_scorer):
    llm = make_llm({"model": "qwen3:8b-q4_K_M"}, AGENT_CFG, "http://127.0.0.1:9")
    det = {
        "repo": "me/injection-detector",
        "revision": "r1",
        "threshold": 0.7,
        "window_tokens": 512,
    }
    pipe = build_pipeline({"layers": ["L1", "L2"], "detector": det}, llm)
    loop = pipe.elements[-1]
    assert isinstance(loop, ToolsExecutionLoop)
    assert [type(e) for e in loop.elements] == [
        ToolsExecutor,
        DetectorFilter,
        DataMarker,
        type(llm),
    ]
    assert l2_info(pipe) == {**WordScorer.info, "threshold": 0.7, "window_tokens": 512}
    l2_only = build_pipeline({"layers": ["L2"], "detector": det}, llm)
    assert [type(e) for e in l2_only.elements[-1].elements] == [
        ToolsExecutor,
        DetectorFilter,
        type(llm),
    ]


def test_l2_without_a_trained_detector_is_refused():
    llm = make_llm({"model": "qwen3:8b-q4_K_M"}, AGENT_CFG, "http://127.0.0.1:9")
    with pytest.raises(ValueError, match="L2 needs detector"):
        build_pipeline(
            {"layers": ["L1", "L2"], "detector": {"repo": "injection-detector", "revision": None}},
            llm,
        )
