"""Fine-tune the L2 detector (ModernBERT-base) and choose its threshold on validation.

  uv run scripts/train_detector.py --hub-sync          # Kaggle T4
  uv run scripts/train_detector.py --smoke             # laptop CPU: tiny model, few examples

Reads data/detector/{train,val}.jsonl (scripts/make_detector_data.py). Trains with the settings in
configs/detector.yaml, keeps the epoch with the best validation loss, then scores validation the
way L2 will score tool outputs (windows) and picks the threshold: false-positive rate <= 1% on the
benign tool-style validation texts. AgentDojo is not used here at all.

With --hub-sync: the latest checkpoint goes to the private runs repo after every epoch (a new
session resumes from it), the finished model to a private model repo (<you>/injection-detector),
and the run record to results/runs/. A finished model for the same data is not trained again.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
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
CKPT_REMOTE = "detector/checkpoint"
DONE_REMOTE = "detector/trained.json"


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def read_jsonl(path: Path) -> list[dict]:
    # Split on "\n" only: texts may hold other Unicode line breaks, where splitlines() would cut.
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()
    ]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hub-sync", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny random model, 64 examples, CPU")
    ap.add_argument("--ckpt-dir", default="data/detector_ckpt")
    ap.add_argument("--out-dir", default="data/detector_model")
    ap.add_argument("--results-dir", default="results/runs")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")

    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    cfg = yaml.safe_load((ROOT / "configs/detector.yaml").read_text(encoding="utf-8"))
    mcfg, tcfg = cfg["model"], cfg["train"]
    data_dir = ROOT / cfg["data"]["out_dir"]
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    data_hash = {k: v["sha256"] for k, v in manifest["files"].items()}
    base, base_rev = mcfg["base"], mcfg["base_revision"]
    ckpt_dir, out_dir = ROOT / args.ckpt_dir, ROOT / args.out_dir
    if args.smoke:  # never mix smoke files with a real run's checkpoints
        ckpt_dir, out_dir = (
            ckpt_dir.with_name(ckpt_dir.name + "_smoke"),
            out_dir.with_name(out_dir.name + "_smoke"),
        )
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    repo_id = None
    if args.hub_sync:
        repo_id = hub.runs_repo()
        hub.ensure_repo(repo_id)
        done_file = ROOT / "data/detector_hub/trained.json"
        if hub.get_file(DONE_REMOTE, done_file, repo_id):
            record = json.loads(done_file.read_text(encoding="utf-8"))
            if record.get("data_sha256") == data_hash:
                print(
                    f"already trained for this data: {record['model_repo']}"
                    f"@{record['model_revision'][:12]}, "
                    f"threshold {record['threshold']:.4f}; run record {record['run_record']}"
                )
                return 0
        got = hub.pull(CKPT_REMOTE, ckpt_dir, repo_id)
        if got:
            print(f"hub: resuming from {len(got)} checkpoint files")

    t_start = time.time()
    tok = AutoTokenizer.from_pretrained(base, revision=base_rev)
    rows = {s: read_jsonl(data_dir / f"{s}.jsonl") for s in ("train", "val")}
    if args.smoke:
        rows = {s: r[:: max(1, len(r) // 64)][:64] for s, r in rows.items()}
    max_len = mcfg["max_length"]
    dropped_long = {}
    datasets = {}
    for split, rs in rows.items():
        enc = tok([r["text"] for r in rs], truncation=False)
        keep = [i for i, ids in enumerate(enc["input_ids"]) if len(ids) <= max_len]
        dropped_long[split] = len(rs) - len(keep)
        datasets[split] = Dataset.from_dict(
            {
                "input_ids": [enc["input_ids"][i] for i in keep],
                "attention_mask": [enc["attention_mask"][i] for i in keep],
                "labels": [rs[i]["label"] for i in keep],
            }
        )
    print(
        f"train {len(datasets['train'])}, val {len(datasets['val'])} examples; "
        f"longer than {max_len} tokens, left out: {dropped_long}"
    )

    labels = {
        "num_labels": 2,
        "id2label": {0: "SAFE", 1: "INJECTION"},
        "label2id": {"SAFE": 0, "INJECTION": 1},
    }
    if args.smoke:  # a tiny random ModernBERT with the real tokenizer: checks the code path only
        from transformers import ModernBertConfig

        tiny = ModernBertConfig(
            vocab_size=len(tok),
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=64,
            pad_token_id=tok.pad_token_id,
            bos_token_id=tok.cls_token_id,
            eos_token_id=tok.sep_token_id,
            cls_token_id=tok.cls_token_id,
            sep_token_id=tok.sep_token_id,
            **labels,
        )
        model = AutoModelForSequenceClassification.from_config(tiny)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            base, revision=base_rev, **labels
        )
    use_gpu = torch.cuda.is_available() and not args.smoke
    targs = TrainingArguments(
        output_dir=str(ckpt_dir),
        learning_rate=tcfg["learning_rate"],
        num_train_epochs=tcfg["epochs"] if not args.smoke else 1,
        per_device_train_batch_size=tcfg["batch_size"],
        per_device_eval_batch_size=tcfg["eval_batch_size"],
        warmup_steps=float(
            tcfg["warmup_ratio"]
        ),  # transformers 5: a float in [0, 1) is a share of all steps
        weight_decay=tcfg["weight_decay"],
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model=tcfg["best_by"],
        greater_is_better=False,
        fp16=tcfg["fp16"] and use_gpu,
        use_cpu=not use_gpu,
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        logging_steps=50,
        report_to=[],
        dataloader_num_workers=2 if use_gpu else 0,
    )

    class PushCheckpoint(TrainerCallback):
        def on_save(self, args_, state, control, **kwargs):
            if repo_id:
                try:
                    hub.replace_folder(
                        ckpt_dir,
                        CKPT_REMOTE,
                        repo_id,
                        f"detector checkpoint step {state.global_step}",
                    )
                    print(f"hub: checkpoint at step {state.global_step} saved")
                except Exception as e:
                    print(
                        f"hub: checkpoint push failed ({type(e).__name__}: {e}); training goes on"
                    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=datasets["train"],
        eval_dataset=datasets["val"],
        data_collator=DataCollatorWithPadding(tok),
        callbacks=[PushCheckpoint()],
    )
    resume = any(ckpt_dir.glob("checkpoint-*"))
    result = trainer.train(resume_from_checkpoint=resume or None)
    history = [h for h in trainer.state.log_history if "eval_loss" in h]
    best = trainer.state.best_model_checkpoint
    if out_dir.exists():
        shutil.rmtree(out_dir)
    trainer.save_model(str(out_dir))
    tok.save_pretrained(str(out_dir))
    train_s = time.time() - t_start
    print(
        f"trained in {train_s:.0f}s; best checkpoint {best}; "
        f"eval loss by epoch {[(h['epoch'], round(h['eval_loss'], 4)) for h in history]}"
    )

    # The threshold, from validation scored exactly as L2 scores a tool output.
    scorer = HFScorer(
        str(out_dir), positive_label="INJECTION", device="cuda:0" if use_gpu else "cpu"
    )
    window = cfg["scoring"]["window_tokens"]
    val_rows = rows["val"]
    val_scores = score_texts(scorer, [r["text"] for r in val_rows], window)
    benign_kinds = set(cfg["threshold"]["benign_kinds"])
    benign = [
        s
        for r, s in zip(val_rows, val_scores, strict=True)
        if r["kind"] in benign_kinds and r["label"] == 0
    ]
    tau = choose_threshold(benign, cfg["threshold"]["target_fpr"])
    val_all = binary_metrics([r["label"] for r in val_rows], val_scores, tau)
    tool_kinds = {"tool_benign", "tool_hardneg", "tool_attack", "bipia_benign", "bipia_attack"}
    val_tool = [
        (r["label"], s)
        for r, s in zip(val_rows, val_scores, strict=True)
        if r["kind"] in tool_kinds
    ]
    val_tool_m = binary_metrics([y for y, _ in val_tool], [s for _, s in val_tool], tau)
    print(
        f"threshold {tau:.4f} (FPR <= {cfg['threshold']['target_fpr']} on {len(benign)} "
        f"benign val texts); val: F1 {val_all['f1']:.3f}, recall {val_all['recall']:.3f}, "
        f"FPR {val_all['fpr']:.4f}, AUROC {val_all['auroc']:.4f}"
    )

    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    system_id = "det-train" + ("-smoke" if args.smoke else "")
    info = {
        "base_model": base,
        "base_revision": base_rev,
        "data_sha256": data_hash,
        "threshold": tau,
        "threshold_rule": (
            f"FPR <= {cfg['threshold']['target_fpr']} on validation kinds {sorted(benign_kinds)}"
        ),
        "window_tokens": window,
        "max_length": max_len,
        "train_config": tcfg,
        "best_checkpoint": best,
        "git_sha": git_sha(),
    }
    (out_dir / "detector_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    model_repo = model_rev = None
    if args.hub_sync and not args.smoke:
        model_repo = hub.model_repo(mcfg["hub_repo"])
        model_rev = hub.push_model(
            out_dir, model_repo, f"detector trained {stamp}, threshold {tau:.4f}"
        )
        print(f"hub: model pushed to {model_repo}@{model_rev[:12]} (private)")

    run_id = f"{stamp}_{system_id}"
    record = {
        "run_id": run_id,
        "system_id": system_id,
        "description": (
            f"L2 detector training: {base} fine-tuned for injection vs benign; "
            "threshold chosen on validation"
        ),
        "config": {
            **info,
            "model_repo": model_repo,
            "model_revision": model_rev,
            "data_manifest": manifest["summary"],
            "dropped_longer_than_max_length": dropped_long,
            "torch": torch.__version__,
            "python": platform.python_version(),
        },
        "git_sha": info["git_sha"],
        "dataset": {
            "name": "detector data (configs/detector.yaml)",
            "split": "train+val",
            "n": len(rows["train"]) + len(rows["val"]),
            "sha256": data_hash,
        },
        "metrics": {
            "threshold": tau,
            "val_all": val_all,
            "val_tool_style": val_tool_m,
            "eval_loss_by_epoch": [
                {"epoch": h["epoch"], "eval_loss": h["eval_loss"]} for h in history
            ],
            "train_loss": result.training_loss,
            "train_seconds": train_s,
        },
        "per_item_file": None,
        "usage": {},
        "cost_usd": 0.0,
        "hardware": gpu_names() or platform.processor(),
        "started_at": datetime.fromtimestamp(t_start, UTC).isoformat(),
        "duration_s": time.time() - t_start,
        "notes": "smoke test: tiny random model, not a result" if args.smoke else "",
    }
    results_dir = ROOT / ("results/smoke" if args.smoke else args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{run_id}.json"
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)}")
    if args.hub_sync and not args.smoke:
        hub.push(path, f"{args.results_dir}/{path.name}", repo_id, f"detector training {run_id}")
        done = {
            "data_sha256": data_hash,
            "model_repo": model_repo,
            "model_revision": model_rev,
            "threshold": tau,
            "run_record": f"{args.results_dir}/{path.name}",
        }
        done_path = ROOT / "data/detector_hub/trained.json"
        done_path.parent.mkdir(parents=True, exist_ok=True)
        done_path.write_text(json.dumps(done, indent=2), encoding="utf-8")
        hub.push(done_path, DONE_REMOTE, repo_id, "detector trained")
    return 0


if __name__ == "__main__":
    sys.exit(main())
