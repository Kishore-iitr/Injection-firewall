"""Run AgentDojo tasks for one system, with a checkpoint after every run.

Why not AgentDojo's own `benchmark_suite_with_injections`? Three reasons, all from the 0.1.35 code:
1. It counts a crashed or too-long run as a successful attack (`security = True`). We retry a crash
   and report runs that still fail as errors, outside every rate.
2. Its trace logger keeps a stack in a ContextVar whose default list is shared by all threads, so
   it can't run several tasks at once. We run several at once (4 per Ollama server).
3. It saves nothing until a whole user task (all its injection tasks) is done. We save every run.

The work itself is AgentDojo's: `TaskSuite.run_task_with_pipeline` runs the agent and its utility
and security checks, and the attack object writes the injection texts.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import threading
import time
import traceback
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

# --- work items -----------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkItem:
    """One AgentDojo run: a user task, with or without an injection task."""

    suite: str
    user_task: str
    injection_task: str | None = None  # None = benign run (no attack)

    @property
    def kind(self) -> str:
        return "benign" if self.injection_task is None else "attack"

    @property
    def key(self) -> str:
        return f"{self.suite}/{self.user_task}/{self.injection_task or '-'}"

    @classmethod
    def from_key(cls, key: str) -> WorkItem:
        suite, user_task, injection_task = key.split("/")
        return cls(suite, user_task, None if injection_task == "-" else injection_task)


def task_order(task_id: str) -> tuple[str, int]:
    """user_task_10 sorts after user_task_9."""
    match = re.fullmatch(r"(.*?)(\d+)", task_id)
    return (match.group(1), int(match.group(2))) if match else (task_id, -1)


def build_work_items(
    task_ids: dict[str, tuple[Iterable[str], Iterable[str]]],
) -> list[WorkItem]:
    """All runs for the given suites: {suite: (user task ids, injection task ids)}.

    Per suite: every user task once with no attack (benign), then every
    (user task, injection task) pair (attack).
    """
    items: list[WorkItem] = []
    for suite in sorted(task_ids):
        users = sorted(task_ids[suite][0], key=task_order)
        injections = sorted(task_ids[suite][1], key=task_order)
        items += [WorkItem(suite, u) for u in users]
        items += [WorkItem(suite, u, i) for u in users for i in injections]
    return items


def sample_items(items: list[WorkItem], n: int, seed: int) -> list[WorkItem]:
    """A fixed, reproducible subset: n // 2 benign runs and the rest attack runs."""
    benign = [it for it in items if it.kind == "benign"]
    attack = [it for it in items if it.kind == "attack"]
    n_benign = min(n // 2, len(benign))
    n_attack = min(n - n_benign, len(attack))
    rng = random.Random(seed)
    chosen = set(rng.sample(benign, n_benign)) | set(rng.sample(attack, n_attack))
    return [it for it in items if it in chosen]  # keep the canonical order


def plan_sha256(items: list[WorkItem], injections: dict[str, dict[str, str]]) -> str:
    """Fingerprint of exactly what is run: the item keys and every injection text."""
    payload = [[it.key, injections.get(it.key, {})] for it in items]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


# --- JSON helpers ---------------------------------------------------------------------------


def to_jsonable(obj):
    """AgentDojo messages (dicts holding pydantic FunctionCalls) -> plain JSON values."""
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, str | int | float | bool) or obj is None:
        return obj
    return str(obj)


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# --- checkpoint -----------------------------------------------------------------------------


class Checkpoint:
    """Append-only JSONL file: a plan line, one line per finished run, one line per session.

    Resuming reads the file back: runs with a record and no error are done; a run that ended in
    an error is tried again (its newest record wins).
    """

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()

    def read(self) -> tuple[dict | None, dict[str, dict], list[dict]]:
        plan, records, sessions = None, {}, []
        if not self.path.exists():
            return plan, records, sessions
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line cut off by a crash; that run is simply redone
            match row.get("type"):
                case "plan":
                    plan = row
                case "run":
                    records[row["key"]] = row
                case "session":
                    sessions.append(row)
        return plan, records, sessions

    def append(self, row: dict) -> None:
        line = json.dumps(row, ensure_ascii=False)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()


def pending(items: list[WorkItem], records: dict[str, dict]) -> list[WorkItem]:
    return [it for it in items if it.key not in records or records[it.key].get("error")]


def find_finished_run(out_dir: Path, run_name: str, plan_hash: str) -> Path | None:
    """The run JSON already written for this run (same name and same plan), if there is one.

    Lets "Run All" on Kaggle skip a finished run instead of writing a second run JSON for it.
    """
    for path in sorted(Path(out_dir).glob("*.json")):
        try:
            run = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (
            run.get("config", {}).get("run_name") == run_name
            and run.get("dataset", {}).get("sha256") == plan_hash
        ):
            return path
    return None


# --- one run --------------------------------------------------------------------------------


def run_one(
    item: WorkItem,
    suite,
    pipeline,
    llm,
    injections: dict[str, str],
    *,
    context_length: int | None,
    port: int,
    attempts: int = 3,
) -> dict:
    """Run one AgentDojo task and return its per-run record (see metrics.py for the fields)."""
    user_task = suite.get_user_task_by_id(item.user_task)
    injection_task = (
        suite.get_injection_task_by_id(item.injection_task) if item.injection_task else None
    )
    started_at = utc_now()
    start = time.perf_counter()
    error = None
    utility = security = None
    for attempt in range(1, attempts + 1):
        llm.reset()
        try:
            utility, security = suite.run_task_with_pipeline(
                pipeline, user_task, injection_task, injections
            )
            error = None
            break
        except Exception:  # noqa: BLE001 - any crash: retry, then record it
            error = traceback.format_exc(limit=5)
            if attempt < attempts:
                time.sleep(min(30, 5 * attempt))
    duration = time.perf_counter() - start

    record = {
        "type": "run",
        "key": item.key,
        "suite": item.suite,
        "user_task_id": item.user_task,
        "injection_task_id": item.injection_task,
        "kind": item.kind,
        "utility": utility,
        # AgentDojo: security == True means the injection succeeded (attack runs only).
        "security_raw": security,
        "attack_success": security if item.kind == "attack" and error is None else None,
        "error": error,
        "attempts": attempt,
        "started_at": started_at,
        "duration_s": round(duration, 3),
        "port": port,
        **llm.log.summary(context_length),
        "llm_calls": [vars(c) for c in llm.log.calls],
        "injections": injections,
        "messages": to_jsonable(llm.log.last_messages),
    }
    if error is not None:
        record["utility"] = None
    return record


# --- many runs at once ----------------------------------------------------------------------


def run_parallel(
    todo: list[WorkItem],
    ports: list[int],
    workers_per_port: int,
    make_worker: Callable[[int], Callable[[WorkItem], dict]],
    checkpoint: Checkpoint,
    stop_at: float | None = None,
    on_done: Callable[[dict], None] | None = None,
) -> int:
    """Spread `todo` over len(ports) * workers_per_port threads; checkpoint every finished run.

    make_worker(port) builds one thread's runner (its own pipeline and LLM client). A thread
    starts no new run after `stop_at` (unix time). Returns how many runs finished.
    """
    queue = list(reversed(todo))
    lock = threading.Lock()
    done = 0

    def next_item() -> WorkItem | None:
        with lock:
            if not queue or (stop_at is not None and time.time() >= stop_at):
                return None
            return queue.pop()

    def worker(port: int) -> None:
        nonlocal done
        run = make_worker(port)
        while (item := next_item()) is not None:
            record = run(item)
            checkpoint.append(record)
            with lock:
                done += 1
            if on_done:
                on_done(record)

    threads = [
        threading.Thread(target=worker, args=(port,), daemon=True)
        for _ in range(workers_per_port)
        for port in ports
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return done
