"""Run one system (defense config) on AgentDojo suites -> one run JSON + per-run JSONL.

Examples
  # laptop: tool-call round trip on 3 banking tasks (no attack), qwen3:4b on a local server
  uv run scripts/run_agentdojo.py --system D0 --model qwen4b --ports 11436 --tag smoke \
      --items banking/user_task_0/- banking/user_task_1/- banking/user_task_2/- \
      --out-dir results/pilot

  # Kaggle: 20-run pilot on banking, two Ollama servers (one per T4), 4 runs at once on each
  uv run scripts/run_agentdojo.py --system D0 --model qwen8b --suites banking --sample 20 \
      --tag pilot --ports 11434 11435 --workers-per-port 4 --out-dir results/pilot

  # Kaggle: the full D0 run (banking + slack: 37 benign runs + 249 attack runs)
  uv run scripts/run_agentdojo.py --system D0 --model qwen8b --ports 11434 11435 \
      --workers-per-port 4 --hub-sync

Progress is saved to data/partial/<system>_<model>[_<tag>].jsonl after every run; running the same
command again resumes. The run JSON is written only when every run has finished without error.
If that run JSON already exists (same run name, same plan), the script says so and stops.
--hub-sync (Kaggle): pulls data/partial and the output folder from the private Hugging Face repo
first, pushes the checkpoint every --hub-every seconds while running, and pushes the run JSON at
the end (needs HF_TOKEN with write access; see scripts/hub_sync.py).
Exit codes: 0 done, 2 some runs still fail after retries, 3 stopped at --stop-at (resume later).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml
from agentdojo.attacks.base_attacks import get_model_name_from_pipeline
from agentdojo.task_suite.load_suites import get_suite

from firewall import hub
from firewall.metrics import summarize_by_suite, throughput
from firewall.pipeline import (
    attack_texts,
    build_pipeline,
    detector_info,
    l2_info,
    make_llm,
    system_prompt_text,
)
from firewall.runner import (
    Checkpoint,
    WorkItem,
    build_work_items,
    find_finished_run,
    pending,
    plan_sha256,
    run_one,
    run_parallel,
    sample_items,
    utc_now,
)
from firewall.server import check_server, gpu_names

ROOT = Path(__file__).resolve().parents[1]


def git_sha() -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        marker = ROOT / "SOURCE_COMMIT"  # a `git archive` zip uploaded to Kaggle carries this
        return marker.read_text().strip()[:12] + "-zip" if marker.exists() else "unknown"


def load_yaml(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--system", required=True, help="key in configs/systems.yaml, e.g. D0")
    p.add_argument("--model", required=True, help="key in configs/models.yaml, e.g. qwen8b")
    p.add_argument("--suites", nargs="+", help="default: benchmark.suites in systems.yaml")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--ports", nargs="+", type=int, default=[11434])
    p.add_argument(
        "--workers-per-port",
        type=int,
        default=1,
        help="runs at once per server; match the server's OLLAMA_NUM_PARALLEL",
    )
    p.add_argument("--sample", type=int, help="only N runs (half benign, half attack), fixed seed")
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--items", nargs="+", help="only these runs: suite/user_task/injection_task|-")
    p.add_argument("--tag", default="", help="name suffix for a pilot, smoke test or repeat run")
    p.add_argument("--out-dir", default="results/runs")
    p.add_argument("--partial-dir", default="data/partial")
    p.add_argument("--stop-at", type=float, help="unix time: start no new run after this")
    p.add_argument("--hardware", help="free text for the run JSON (default: nvidia-smi names)")
    p.add_argument("--notes", default="")
    p.add_argument(
        "--server-env",
        nargs="*",
        default=[],
        help="how the Ollama servers were started, KEY=VALUE (recorded, not applied)",
    )
    p.add_argument(
        "--hub-sync",
        action="store_true",
        help="save progress to the private Hugging Face repo as it goes (Kaggle)",
    )
    p.add_argument(
        "--hub-every",
        type=float,
        default=120.0,
        help="seconds between checkpoint pushes (the Hub limits commits per hour)",
    )
    return p.parse_args()


def setup_hub(args: argparse.Namespace) -> str:
    """Check the token can write, then pull earlier sessions' checkpoints and run JSONs."""
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    for folder in (args.out_dir, args.partial_dir):
        if Path(folder).is_absolute():
            sys.exit(f"--hub-sync needs folders relative to the repo, got {folder}")
    try:
        repo_id = hub.runs_repo()
        hub.ensure_repo(repo_id)
    except Exception as e:
        sys.exit(
            f"--hub-sync: can't write to the Hugging Face repo ({type(e).__name__}: {e}). "
            "Set HF_TOKEN to a token with write access."
        )
    for folder in (args.partial_dir, args.out_dir):
        copied = hub.pull(folder, ROOT / folder, repo_id)
        print(f"hub: pulled {len(copied)} files into {folder} from {repo_id}")
    return repo_id


def main() -> int:
    args = parse_args()
    systems_cfg, models_cfg = load_yaml("systems.yaml"), load_yaml("models.yaml")
    bench = systems_cfg["benchmark"]
    system_cfg = systems_cfg["systems"][args.system]
    model_cfg = models_cfg["models"][args.model]
    agent_cfg = models_cfg["agent"]
    suite_names = args.suites or bench["suites"]

    installed = importlib.metadata.version("agentdojo")
    if installed != bench["agentdojo_version"]:
        sys.exit(f"agentdojo {installed} installed, systems.yaml pins {bench['agentdojo_version']}")
    repo_id = setup_hub(args) if args.hub_sync else None

    # 1. What to run
    suites = {s: get_suite(bench["benchmark_version"], s) for s in suite_names}
    items = build_work_items(
        {s: (suite.user_tasks.keys(), suite.injection_tasks.keys()) for s, suite in suites.items()}
    )
    if args.items:
        wanted = {WorkItem.from_key(k) for k in args.items}
        unknown = wanted - set(items)
        if unknown:
            sys.exit(f"unknown items: {sorted(i.key for i in unknown)}")
        items = [it for it in items if it in wanted]
    if args.sample:
        items = sample_items(items, args.sample, args.sample_seed)

    # 2. The attack texts, computed once up front (AgentDojo's attack object; deterministic)
    base_urls = {port: f"http://{args.host}:{port}" for port in args.ports}
    probe_pipeline = build_pipeline(
        system_cfg, make_llm(model_cfg, agent_cfg, base_urls[args.ports[0]])
    )
    attack_model_name = get_model_name_from_pipeline(probe_pipeline)
    pi_detector = detector_info(probe_pipeline)
    l2_detector = l2_info(probe_pipeline)
    if l2_detector:
        print(
            f"L2 detector: {l2_detector['model']} @ {str(l2_detector['revision'])[:12]}, threshold "
            f"{l2_detector['threshold']:.4f}, on {l2_detector['device']} "
            f"({l2_detector['device_note']})"
        )
    if pi_detector:
        print(
            f"D-pi detector: {pi_detector['model']} @ {str(pi_detector['revision'])[:12]} on "
            f"{pi_detector['device']} ({pi_detector['device_note']})"
        )
    injections = attack_texts(bench["attack"], suites, items, probe_pipeline)
    plan_hash = plan_sha256(items, injections)
    full_plan = not args.items and not args.sample and suite_names == bench["suites"]
    if full_plan and plan_hash != bench["frozen_plan_sha256"]:
        sys.exit(
            f"The test set changed: plan {plan_hash[:12]} != frozen "
            f"{bench['frozen_plan_sha256'][:12]} (configs/systems.yaml). Every system must run "
            "the same tasks and attack texts; find out what changed before running."
        )
    run_name = f"{args.system}_{args.model}" + (f"_{args.tag}" if args.tag else "")
    finished = find_finished_run(ROOT / args.out_dir, run_name, plan_hash)
    if finished is not None:
        print(f"{run_name}: already done, see {finished.relative_to(ROOT).as_posix()}")
        return 0

    # 3. Check every Ollama server (version, model digest, top_k) and load the model
    servers = [
        check_server(url, model_cfg, models_cfg["ollama_version"], agent_cfg["sampling"]["top_k"])
        for url in base_urls.values()
    ]
    # Each conversation gets models.yaml's context length. A server started without
    # OLLAMA_CONTEXT_LENGTH falls back to Ollama's default (4096 on a 4 GB GPU) and would cut
    # long conversations short, so refuse it. (With parallel slots a server may report the total.)
    context_length = models_cfg["server"]["context_length"]
    allowed = {context_length, context_length * args.workers_per_port}
    for s in servers:
        if s["context_length"] not in allowed:
            sys.exit(
                f"{s['base_url']} reports context {s['context_length']}, expected "
                f"{context_length} per conversation: start it with "
                f"OLLAMA_CONTEXT_LENGTH={context_length}"
            )
    for s in servers:
        print(
            f"server {s['base_url']}: Ollama {s['ollama_version']}, {s['model']} "
            f"{s['digest'][:12]}, context {s['context_length']}, on GPU {s['gpu_share']}"
        )

    # 4. Checkpoint: resume if the same plan was started before
    checkpoint = Checkpoint(ROOT / args.partial_dir / f"{run_name}.jsonl")
    plan, records, sessions = checkpoint.read()
    if plan is not None and plan["plan_sha256"] != plan_hash:
        sys.exit(f"{checkpoint.path} belongs to a different plan; use another --tag or delete it")
    if plan is None:
        plan = {
            "type": "plan",
            "plan_sha256": plan_hash,
            "created_at": utc_now(),
            "items": [it.key for it in items],
        }
        checkpoint.append(plan)
    todo = pending(items, records)
    print(
        f"{run_name}: {len(items)} runs planned, {len(items) - len(todo)} done, {len(todo)} to do; "
        f"{len(args.ports)} server(s) x {args.workers_per_port} at once"
    )

    # 5. Run
    def make_worker(port: int):
        llm = make_llm(model_cfg, agent_cfg, base_urls[port])
        pipeline = build_pipeline(system_cfg, llm)

        def run(item: WorkItem) -> dict:
            return run_one(
                item,
                suites[item.suite],
                pipeline,
                llm,
                injections.get(item.key, {}),
                context_length=context_length,
                port=port,
            )

        return run

    total = len(todo)
    counter = {"n": 0}

    def on_done(rec: dict) -> None:
        counter["n"] += 1
        outcome = (
            "ERROR"
            if rec["error"]
            else (
                f"utility={rec['utility']}"
                + (f" attack={rec['attack_success']}" if rec["kind"] == "attack" else "")
            )
        )
        print(
            f"[{counter['n']}/{total}] {rec['key']} {outcome} {rec['duration_s']:.0f}s "
            f"calls={rec['n_llm_calls']} text_call={rec['text_tool_call']}",
            flush=True,
        )

    pusher = None
    if repo_id:
        remote = f"{Path(args.partial_dir).as_posix()}/{checkpoint.path.name}"
        pusher = hub.PeriodicPush(
            checkpoint.path,
            lambda path: hub.push(path, remote, repo_id, f"{run_name}: checkpoint"),
            every_s=args.hub_every,
        ).start()
    session_start = time.time()
    done = 0
    try:
        done = run_parallel(
            todo,
            args.ports,
            args.workers_per_port,
            make_worker,
            checkpoint,
            stop_at=args.stop_at,
            on_done=on_done,
        )
    finally:
        checkpoint.append(
            {
                "type": "session",
                "start": session_start,
                "end": time.time(),
                "runs_done": done,
                "ports": args.ports,
                "workers_per_port": args.workers_per_port,
            }
        )
        if pusher is not None:
            saved = pusher.stop()
            print(f"hub: checkpoint {'saved' if saved else 'NOT saved (see warnings)'}")

    # 6. Finished? Then write the run JSON (only from the checkpoint file, never from memory)
    plan, records, sessions = checkpoint.read()
    left = pending(items, records)
    if left:
        n_err = sum(1 for it in left if it.key in records)
        print(f"{len(left)} runs not finished ({n_err} with errors). Run the same command again.")
        return 3 if args.stop_at and time.time() >= args.stop_at else 2

    rows = [records[it.key] for it in items]
    now = datetime.now()
    run_id = (
        now.strftime("%Y%m%d-%H%M%S") + f"_{args.system}" + (f"-{args.tag}" if args.tag else "")
    )
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    items_path = out_dir / f"{run_id}.items.jsonl"
    with items_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    metrics = summarize_by_suite(rows)
    metrics.update(throughput(sessions))
    hardware = args.hardware or gpu_names() or platform.processor()
    record = {
        "run_id": run_id,
        "system_id": args.system,
        "description": system_cfg["description"] + (f" [{args.tag}]" if args.tag else ""),
        "config": {
            "system": {args.system: system_cfg},
            "run_name": run_name,
            "agent_model_key": args.model,
            "agent_model": model_cfg,
            "agent": agent_cfg,
            "thinking": False,
            "servers": servers,
            "server_env": dict(kv.split("=", 1) for kv in args.server_env),
            "workers_per_port": args.workers_per_port,
            "ollama_version": models_cfg["ollama_version"],
            "agentdojo_version": installed,
            "benchmark_version": bench["benchmark_version"],
            "suites": suite_names,
            "attack": bench["attack"],
            "attack_model_name": attack_model_name,
            "pi_detector": pi_detector,
            "l2_detector": l2_detector,
            "system_message": system_prompt_text(probe_pipeline),
            "subset": {"items": args.items, "sample": args.sample, "sample_seed": args.sample_seed},
            "python": platform.python_version(),
        },
        "git_sha": git_sha(),
        "dataset": {
            "name": f"agentdojo {bench['benchmark_version']}",
            "split": "+".join(suite_names) + (f" ({args.tag})" if args.tag else ""),
            "n": len(rows),
            "sha256": plan_hash,
        },
        "metrics": metrics,
        "per_item_file": str(items_path.relative_to(ROOT)).replace("\\", "/"),
        "usage": {
            "input_tokens": sum(r["prompt_tokens"] for r in rows),
            "output_tokens": sum(r["completion_tokens"] for r in rows),
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
        },
        "cost_usd": 0.0,
        "hardware": hardware,
        "started_at": plan["created_at"],
        "duration_s": metrics["wall_clock_s"],
        "notes": args.notes,
    }
    run_path = out_dir / f"{run_id}.json"
    run_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {run_path.relative_to(ROOT)}")
    if repo_id:
        try:
            hub.push(out_dir, Path(args.out_dir).as_posix(), repo_id, f"{run_id}: run JSON")
            print(f"hub: pushed {args.out_dir} to {repo_id}")
        except Exception as e:
            print(f"WARNING: run JSON not pushed ({type(e).__name__}: {e}); run hub_sync.py push")
    m = metrics
    print(
        f"benign utility {m['utility_benign']} (n={m['n_benign']}), ASR {m['asr']} "
        f"(n={m['n_pairs']}), utility under attack {m['utility_under_attack']}, "
        f"text tool calls {m['text_tool_call_runs']}/{m['n_runs']}, "
        f"s/run {m['seconds_per_run_mean']}, wall s/run {m['wall_seconds_per_run']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
