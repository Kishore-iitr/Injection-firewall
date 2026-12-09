"""Evaluate our detector and the two ready-made ones on the same data (the M3 detector table).

  uv run scripts/eval_detector.py --hub-sync                       # Kaggle, after training
  uv run scripts/eval_detector.py --smoke                          # laptop: code path only

Detectors: ours (data/detector_model, or --ours-repo/--ours-revision), protectai DeBERTa v2 and
Llama Prompt Guard 2 (gated: skipped with a note if the token has no access). Every text is scored
the same way L2 scores a tool output (windows, highest score).

Data: the held-out test split (in-distribution) and the AgentDojo out-of-distribution set (real
tool outputs of the D0 run). Thresholds: ours uses the one chosen on validation in training;
each baseline is reported at its default 0.5 and at a threshold chosen on validation by the same
rule. Nothing here is tuned on test data. Also: ms per call on GPU and CPU.

Writes results/runs/<stamp>_det-<name>.json (+ .items.jsonl with every score) per detector.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml
from dotenv import load_dotenv

from firewall import hub
from firewall.detector import HFScorer, choose_threshold, score_texts
from firewall.metrics import binary_metrics
from firewall.server import gpu_names

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()
    ]


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def latency_ms(scorer, texts: list[str], window: int) -> dict:
    """Milliseconds per tool output, one output at a time (as L2 calls it)."""
    score_texts(scorer, texts[:3], window)  # warm-up
    times = []
    for t in texts:
        t0 = time.perf_counter()
        score_texts(scorer, [t], window)
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return {
        "n": len(times),
        "median": statistics.median(times),
        "p95": times[int(0.95 * (len(times) - 1))],
        "mean": statistics.fmean(times),
    }


def subset_metrics(rows: list[dict], scores: list[float], threshold: float, key: str) -> dict:
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        groups.setdefault(r[key], []).append(i)
    return {
        g: binary_metrics([rows[i]["label"] for i in idx], [scores[i] for i in idx], threshold)
        for g, idx in sorted(groups.items())
    }


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--detectors", nargs="+", default=["ours", "protectai", "promptguard2"])
    ap.add_argument("--ours-dir", default="data/detector_model")
    ap.add_argument("--ours-repo", help="HF repo of our trained detector (instead of --ours-dir)")
    ap.add_argument("--ours-revision")
    ap.add_argument("--cpu-latency-n", type=int, default=30)
    ap.add_argument("--hub-sync", action="store_true")
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="first 40 texts of each set; ours from data/detector_model_smoke",
    )
    ap.add_argument("--results-dir", default="results/runs")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    import torch

    cfg = yaml.safe_load((ROOT / "configs/detector.yaml").read_text(encoding="utf-8"))
    data_dir = ROOT / cfg["data"]["out_dir"]
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    window = cfg["scoring"]["window_tokens"]
    target = cfg["threshold"]["target_fpr"]
    benign_kinds = set(cfg["threshold"]["benign_kinds"])
    sets = {
        name: read_jsonl(data_dir / f"{name}.jsonl") for name in ("val", "test", "agentdojo_ood")
    }
    if args.smoke:
        sets = {k: v[:: max(1, len(v) // 40)][:40] for k, v in sets.items()}
        args.ours_dir = args.ours_dir + "_smoke"
    val_benign = [r for r in sets["val"] if r["kind"] in benign_kinds and r["label"] == 0]
    repo_id = hub.runs_repo() if args.hub_sync else None
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    results_dir = ROOT / ("results/smoke" if args.smoke else args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    table = []

    for name in args.detectors:
        t0 = time.time()
        if name == "ours":
            source = args.ours_repo or str(ROOT / args.ours_dir)
            info_file = None if args.ours_repo else ROOT / args.ours_dir / "detector_info.json"
            if args.ours_repo:
                from huggingface_hub import hf_hub_download

                info_file = Path(
                    hf_hub_download(
                        args.ours_repo, "detector_info.json", revision=args.ours_revision
                    )
                )
            trained = json.loads(info_file.read_text(encoding="utf-8"))
            model_kwargs = {
                "model": source,
                "revision": args.ours_revision,
                "positive_label": "INJECTION",
            }
        else:
            bcfg = cfg["baselines"][name]
            trained = None
            model_kwargs = {
                "model": bcfg["repo"],
                "revision": bcfg["revision"],
                "positive_label": bcfg["positive_label"],
            }
        try:
            scorer = HFScorer(**model_kwargs)
        except Exception as e:  # e.g. Prompt Guard 2 is gated and the token has no access yet
            print(f"{name}: skipped ({type(e).__name__}: {str(e)[:200]})")
            table.append({"detector": name, "skipped": f"{type(e).__name__}: {str(e)[:300]}"})
            continue
        print(
            f"{name}: {scorer.info['model']} @ {str(scorer.info['revision'])[:12]} "
            f"on {scorer.info['device']}"
        )

        scores = {
            k: score_texts(scorer, [r["text"] for r in rows], window) for k, rows in sets.items()
        }
        val_benign_scores = [
            s
            for r, s in zip(sets["val"], scores["val"], strict=True)
            if r["kind"] in benign_kinds and r["label"] == 0
        ]
        tau_val = choose_threshold(val_benign_scores, target)
        thresholds = {"val_chosen": tau_val}
        if trained is not None:
            thresholds = {"trained": trained["threshold"], "val_chosen": tau_val}
        else:
            thresholds["default_0.5"] = 0.5

        metrics: dict = {"thresholds": thresholds}
        for tname, tau in thresholds.items():
            ood = sets["agentdojo_ood"]
            benign_run = [i for i, r in enumerate(ood) if r["from_benign_run"]]
            metrics[tname] = {
                "test": binary_metrics([r["label"] for r in sets["test"]], scores["test"], tau),
                "test_by_kind": subset_metrics(sets["test"], scores["test"], tau, "kind"),
                "agentdojo_ood": binary_metrics(
                    [r["label"] for r in ood], scores["agentdojo_ood"], tau
                ),
                "agentdojo_ood_by_suite": subset_metrics(
                    [{**r, "suite": r["source"].split(":")[1]} for r in ood],
                    scores["agentdojo_ood"],
                    tau,
                    "suite",
                ),
                "agentdojo_benign_run_fpr": binary_metrics(
                    [0] * len(benign_run), [scores["agentdojo_ood"][i] for i in benign_run], tau
                ),
            }
        ood_texts = [r["text"] for r in sets["agentdojo_ood"]]
        lat = {scorer.device: latency_ms(scorer, ood_texts, window)}
        if scorer.device != "cpu" and args.cpu_latency_n:
            scorer.model.to("cpu")
            scorer.device = "cpu"
            lat["cpu"] = latency_ms(scorer, ood_texts[: args.cpu_latency_n], window)
        metrics["latency_ms_per_tool_output"] = lat

        main_t = thresholds.get("trained", tau_val)
        m = metrics["trained" if "trained" in thresholds else "val_chosen"]
        t, o = m["test"], m["agentdojo_ood"]
        print(
            f"  threshold {main_t:.4f}: test F1 {t['f1']:.3f} AUROC {t['auroc']:.4f} "
            f"FPR {t['fpr']:.4f} | AgentDojo F1 {o['f1']:.3f} recall {o['recall']:.3f} "
            f"FPR {o['fpr']:.3f} AUROC {o['auroc']:.4f} | latency {lat}"
        )

        run_id = f"{stamp}_det-{name}"
        items_path = results_dir / f"{run_id}.items.jsonl"
        with items_path.open("w", encoding="utf-8", newline="\n") as f:
            for split in ("test", "agentdojo_ood"):
                for i, (r, s) in enumerate(zip(sets[split], scores[split], strict=True)):
                    row = {
                        "set": split,
                        "index": i,
                        "kind": r["kind"],
                        "source": r["source"],
                        "label": r["label"],
                        "score": s,
                    }
                    if split == "agentdojo_ood":
                        row["text"] = r["text"]
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        record = {
            "run_id": run_id,
            "system_id": f"det-{name}",
            "description": f"Detector evaluation: {name} ({scorer.info['model']})",
            "config": {
                "detector": scorer.info,
                "trained": trained,
                "window_tokens": window,
                "threshold_rule": (
                    f"val_chosen: FPR <= {target} on validation kinds {sorted(benign_kinds)}"
                ),
                "n_val_benign_for_threshold": len(val_benign),
                "smoke": args.smoke,
                "python": platform.python_version(),
                "torch": torch.__version__,
            },
            "git_sha": git_sha(),
            "dataset": {
                "name": "detector test split + AgentDojo D0 tool outputs",
                "split": "test+agentdojo_ood",
                "n": len(sets["test"]) + len(sets["agentdojo_ood"]),
                "sha256": {
                    k: manifest["files"][f"{k}.jsonl"]["sha256"]
                    for k in ("val", "test", "agentdojo_ood")
                },
            },
            "metrics": metrics,
            "per_item_file": str(items_path.relative_to(ROOT)).replace("\\", "/"),
            "usage": {},
            "cost_usd": 0.0,
            "hardware": gpu_names() or platform.processor(),
            "started_at": datetime.fromtimestamp(t0, UTC).isoformat(),
            "duration_s": time.time() - t0,
            "notes": "smoke test: not a result" if args.smoke else "",
        }
        path = results_dir / f"{run_id}.json"
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"  wrote {path.relative_to(ROOT)}")
        table.append({"detector": name, "run": run_id})
        if repo_id and not args.smoke:
            for p in (path, items_path):
                hub.push(p, f"{args.results_dir}/{p.name}", repo_id, f"detector eval {run_id}")
        del scorer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(json.dumps(table, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
