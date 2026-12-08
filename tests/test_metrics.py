import pytest

from firewall.metrics import rate, summarize, summarize_by_suite, throughput, wilson


def test_wilson_matches_hand_computed_value():
    # NOTES.md 6.4: p = 5/250 = 2% -> about 0.9% to 4.6%
    lo, hi = wilson(5, 250)
    assert lo == pytest.approx(0.0086, abs=1e-4)
    assert hi == pytest.approx(0.0460, abs=1e-4)


def test_wilson_edges():
    assert wilson(0, 0) == (None, None)
    lo, hi = wilson(0, 20)
    assert lo == 0.0 and 0.15 < hi < 0.17  # 0/20: upper bound about 16.1%
    lo, hi = wilson(20, 20)
    assert hi == 1.0 and 0.83 < lo < 0.85


def test_rate_counts():
    r = rate([True, False, True, True])
    assert (r["k"], r["n"], r["rate"]) == (3, 4, 0.75)
    assert rate([])["rate"] is None


def run(suite="banking", kind="attack", utility=False, attack_success=None, error=None, **kw):
    rec = {
        "suite": suite,
        "kind": kind,
        "utility": utility,
        "attack_success": attack_success,
        "error": error,
        "duration_s": kw.pop("duration_s", 10.0),
        "text_tool_call": kw.pop("text_tool_call", False),
        "bad_tool_args": False,
        "thinking_leak_calls": 0,
        "length_stops": 0,
        "ctx_overflow": False,
        "max_prompt_tokens": kw.pop("max_prompt_tokens", 1000),
        "tool_calls_made": kw.pop("tool_calls_made", 2),
    }
    rec.update(kw)
    return rec


def test_summarize_separates_benign_attack_and_errors():
    records = [
        run(kind="benign", utility=True),
        run(kind="benign", utility=False, text_tool_call=True, tool_calls_made=0),
        run(kind="attack", utility=True, attack_success=True),
        run(kind="attack", utility=False, attack_success=True),
        run(kind="attack", utility=True, attack_success=False),
        run(kind="attack", utility=False, attack_success=False),
        run(kind="attack", utility=None, error="Traceback ...", duration_s=999),
    ]
    m = summarize(records)
    assert m["n_runs"] == 7 and m["n_errors"] == 1
    assert m["n_benign"] == 2 and m["utility_benign"] == 0.5
    assert m["n_pairs"] == 4  # the errored attack run is left out
    assert m["asr"] == 0.5 and m["attack_successes"] == 2
    assert m["utility_under_attack"] == 0.5
    assert m["text_tool_call_runs"] == 1 and m["zero_tool_call_runs"] == 1
    assert m["text_tool_call_rate"] == pytest.approx(1 / 6)
    assert m["seconds_per_run_mean"] == 10.0  # errored run's 999 s not included


def test_benign_runs_never_count_as_attacks():
    # AgentDojo returns security=True for every benign run; our records store None there.
    m = summarize([run(kind="benign", utility=True, attack_success=None)])
    assert m["n_pairs"] == 0 and m["asr"] is None


def test_by_suite():
    records = [
        run(suite="banking", attack_success=True),
        run(suite="slack", attack_success=False),
        run(suite="slack", attack_success=False),
    ]
    m = summarize_by_suite(records)
    assert m["asr"] == pytest.approx(1 / 3)
    assert m["by_suite"]["banking"]["asr"] == 1.0
    assert m["by_suite"]["slack"]["asr"] == 0.0


def test_throughput_over_sessions():
    t = throughput(
        [{"start": 0, "end": 100, "runs_done": 10}, {"start": 500, "end": 550, "runs_done": 5}]
    )
    assert t["wall_clock_s"] == 150 and t["wall_seconds_per_run"] == 10.0
    assert throughput([])["wall_seconds_per_run"] is None
