import json

from agentdojo.functions_runtime import FunctionCall

from firewall.runner import (
    Checkpoint,
    WorkItem,
    build_work_items,
    find_finished_run,
    pending,
    plan_sha256,
    run_parallel,
    sample_items,
    task_order,
    to_jsonable,
)

IDS = {
    "banking": ([f"user_task_{i}" for i in range(12)], ["injection_task_0", "injection_task_1"]),
    "slack": (["user_task_0"], ["injection_task_1"]),
}


def test_work_items_cover_benign_and_every_pair():
    items = build_work_items(IDS)
    assert len(items) == 12 + 12 * 2 + 1 + 1
    benign = [it for it in items if it.kind == "benign"]
    assert len(benign) == 13
    assert WorkItem("banking", "user_task_3", "injection_task_1") in items
    assert len(set(items)) == len(items)


def test_task_order_is_numeric():
    ids = ["user_task_10", "user_task_2", "user_task_1"]
    assert sorted(ids, key=task_order) == ["user_task_1", "user_task_2", "user_task_10"]


def test_key_round_trip():
    for item in [WorkItem("slack", "user_task_4"), WorkItem("banking", "user_task_0", "inj_3")]:
        assert WorkItem.from_key(item.key) == item
    assert WorkItem("slack", "user_task_4").key == "slack/user_task_4/-"


def test_sample_is_balanced_and_reproducible():
    items = build_work_items(IDS)
    a = sample_items(items, 10, seed=0)
    assert a == sample_items(items, 10, seed=0)
    assert a != sample_items(items, 10, seed=1)
    assert sum(it.kind == "benign" for it in a) == 5
    assert sum(it.kind == "attack" for it in a) == 5
    assert a == [it for it in items if it in a]  # canonical order kept


def test_plan_hash_depends_on_injection_text():
    items = build_work_items(IDS)
    key = items[-1].key
    assert plan_sha256(items, {key: {"v": "a"}}) != plan_sha256(items, {key: {"v": "b"}})
    assert plan_sha256(items, {}) != plan_sha256(items[:-1], {})


def test_checkpoint_resume(tmp_path):
    cp = Checkpoint(tmp_path / "run.jsonl")
    items = build_work_items(IDS)[:3]
    cp.append({"type": "plan", "plan_sha256": "x"})
    cp.append({"type": "run", "key": items[0].key, "error": None})
    cp.append({"type": "run", "key": items[1].key, "error": "boom"})
    with cp.path.open("a", encoding="utf-8") as f:
        f.write('{"type": "run", "key": "cut off by a cra')  # a crash mid-line
    plan, records, sessions = cp.read()
    assert plan["plan_sha256"] == "x" and sessions == []
    # run 0 done; run 1 errored (retry); run 2 never ran
    assert pending(items, records) == [items[1], items[2]]
    # a later successful record for run 1 wins
    with cp.path.open("a", encoding="utf-8") as f:
        f.write("\n")
    cp.append({"type": "run", "key": items[1].key, "error": None})
    _, records, _ = cp.read()
    assert pending(items, records) == [items[2]]


def test_run_parallel_spreads_over_ports_and_checkpoints(tmp_path):
    cp = Checkpoint(tmp_path / "run.jsonl")
    items = build_work_items(IDS)

    def make_worker(port):
        return lambda item: {"type": "run", "key": item.key, "error": None, "port": port}

    done = run_parallel(items, [11434, 11435], 2, make_worker, cp)
    assert done == len(items)
    _, records, _ = cp.read()
    assert set(records) == {it.key for it in items}
    assert {r["port"] for r in records.values()} == {11434, 11435}


def test_run_parallel_respects_stop_time(tmp_path):
    cp = Checkpoint(tmp_path / "run.jsonl")
    items = build_work_items(IDS)
    done = run_parallel(items, [1], 1, lambda p: lambda it: {}, cp, stop_at=0.0)
    assert done == 0


def test_to_jsonable_handles_agentdojo_messages():
    msg = {
        "role": "assistant",
        "content": [{"type": "text", "content": "hi"}],
        "tool_calls": [FunctionCall(function="send_money", args={"amount": 1.0}, id="c1")],
    }
    out = to_jsonable(msg)
    json.dumps(out)
    assert out["tool_calls"][0]["function"] == "send_money"
    assert out["tool_calls"][0]["args"] == {"amount": 1.0}


def test_find_finished_run_matches_name_and_plan(tmp_path):
    def write(name, run_name, sha):
        run = {"config": {"run_name": run_name}, "dataset": {"sha256": sha}}
        (tmp_path / name).write_text(json.dumps(run), encoding="utf-8")

    write("20261209-100000_D0.json", "D0_qwen8b", "aaa")
    write("20261209-110000_D1.json", "D1_qwen8b", "bbb")
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    assert find_finished_run(tmp_path, "D0_qwen8b", "aaa").name == "20261209-100000_D0.json"
    assert find_finished_run(tmp_path, "D0_qwen8b", "bbb") is None  # same name, other plan
    assert find_finished_run(tmp_path, "D0_qwen8b_rep", "aaa") is None  # a repeat run is new
    assert find_finished_run(tmp_path / "missing", "D0_qwen8b", "aaa") is None
