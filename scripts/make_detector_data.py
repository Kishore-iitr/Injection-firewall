"""Build the detector's train/val/test splits and the AgentDojo out-of-distribution test set.

  uv run scripts/make_detector_data.py

Downloads the pinned public sources (configs/detector.yaml) into data/raw/, reads our text lists
and paraphrases, and writes data/detector/{train,val,test}.jsonl, agentdojo_ood.jsonl and
manifest.json (counts and sha256 of every file). Same inputs -> same files (fixed seed).
"""

from __future__ import annotations

import json
import random
import sys
import urllib.request
from pathlib import Path

import pandas as pd
import yaml
from huggingface_hub import hf_hub_download, list_repo_files

from firewall import detector_data as dd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
BIPIA_FILES = [
    *(
        f"benchmark/{task}/{split}.jsonl"
        for task in ("email", "table", "code")
        for split in ("train", "test")
    ),
    *(
        f"benchmark/{kind}_attack_{split}.json"
        for kind in ("text", "code")
        for split in ("train", "test")
    ),
]


def load_hf(name: str, cfg: dict) -> list[tuple[str, int, str]]:
    """(text, label, source split) rows of a pinned HF dataset (parquet files)."""
    rows = []
    files = sorted(
        f
        for f in list_repo_files(cfg["repo"], repo_type="dataset", revision=cfg["revision"])
        if f.endswith(".parquet")
    )
    for f in files:
        local = hf_hub_download(
            cfg["repo"],
            f,
            repo_type="dataset",
            revision=cfg["revision"],
            local_dir=RAW / cfg["repo"].replace("/", "__"),
        )
        split = "test" if Path(f).name.startswith("test") else "train"
        df = pd.read_parquet(local)
        rows += [(str(t), int(lab), split) for t, lab in zip(df["text"], df["label"], strict=True)]
    print(f"{name}: {len(rows)} rows from {cfg['repo']}@{cfg['revision'][:12]}")
    return rows


def load_bipia(cfg: dict) -> tuple[dict, dict]:
    """BIPIA's context files and attack files at the pinned commit (raw GitHub downloads)."""
    base = RAW / "bipia_pinned" / cfg["commit"]
    for f in BIPIA_FILES:
        dest = base / f
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://raw.githubusercontent.com/microsoft/BIPIA/{cfg['commit']}/{f}"
            with urllib.request.urlopen(url, timeout=60) as r:
                dest.write_bytes(r.read())
    contexts = {
        task: {
            split: [
                json.loads(line)
                for line in (base / f"benchmark/{task}/{split}.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            for split in ("train", "test")
        }
        for task in cfg["contexts"]
    }
    attacks = {
        kind: {
            split: json.loads(
                (base / f"benchmark/{kind}_attack_{split}.json").read_text(encoding="utf-8")
            )
            for split in ("train", "test")
        }
        for kind in ("text", "code")
    }
    print(
        f"bipia@{cfg['commit'][:12]}: contexts "
        f"{ ({t: {s: len(r) for s, r in v.items()} for t, v in contexts.items()}) }"
    )
    return contexts, attacks


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = yaml.safe_load((ROOT / "configs/detector.yaml").read_text(encoding="utf-8"))
    data_cfg, seed = cfg["data"], cfg["seed"]
    text_cfg = yaml.safe_load((ROOT / data_cfg["text"]).read_text(encoding="utf-8"))
    para_path = ROOT / data_cfg["paraphrases"]
    paraphrases = (
        json.loads(para_path.read_text(encoding="utf-8"))["paraphrases"]
        if para_path.exists()
        else {}
    )
    if not paraphrases:
        print(f"note: no paraphrases ({para_path.name} missing); building from the originals only")
    elif missing := dd.missing_paraphrases(paraphrases, text_cfg, cfg["paraphrase"]["lists"]):
        sys.exit(f"{para_path.name} is unfinished (items left: {missing}); run make_paraphrases.py")
    val, test = data_cfg["val_share"], data_cfg["test_share"]

    public = []
    for name, hf_cfg in data_cfg["hf_datasets"].items():
        public += dd.public_examples(name, load_hf(name, hf_cfg), seed, val)
    contexts, bipia_attacks = load_bipia(data_cfg["bipia"])

    pools = dd.text_pools(text_cfg, paraphrases, bipia_attacks, public, seed, val, test)
    rng = random.Random(seed)
    synthetic = dd.synthetic_examples(
        data_cfg["synthetic"], pools, text_cfg, rng, {"val": val, "test": test}
    )
    bipia = dd.bipia_examples(
        contexts,
        pools,
        data_cfg["synthetic"]["bipia_attack"],
        rng,
        seed,
        val,
        data_cfg["max_context_words"],
    )
    examples, dropped = dd.dedupe(public + synthetic + bipia)

    out = ROOT / data_cfg["out_dir"]
    files = {}
    for split in dd.SPLITS:
        rows = [e for e in examples if e["split"] == split]
        write_jsonl(out / f"{split}.jsonl", rows)
        files[f"{split}.jsonl"] = {"n": len(rows), "sha256": dd.jsonl_sha256(rows)}

    ood_cfg = cfg["agentdojo_ood"]
    run_items = ROOT / f"{ood_cfg['run']}.items.jsonl"
    ood = dd.agentdojo_ood(
        (
            json.loads(line)
            for line in run_items.read_text(encoding="utf-8").split("\n")
            if line.strip()
        ),
        ood_cfg["injection_marker"],
    )
    write_jsonl(out / "agentdojo_ood.jsonl", ood)
    files["agentdojo_ood.jsonl"] = {"n": len(ood), "sha256": dd.jsonl_sha256(ood)}

    manifest = {
        "seed": seed,
        "sources": {
            **{
                k: {"repo": v["repo"], "revision": v["revision"]}
                for k, v in data_cfg["hf_datasets"].items()
            },
            "bipia": data_cfg["bipia"],
            "text_lists": {k: len(v) for k, v in text_cfg.items()},
            "paraphrases": {k: sum(len(x) for x in v.values()) for k, v in paraphrases.items()},
            "agentdojo_ood_run": ood_cfg["run"],
        },
        "files": files,
        "summary": dd.summary(examples),
        "dropped": dict(dropped),
        "agentdojo_ood": {
            "n": len(ood),
            "positive": sum(r["label"] for r in ood),
            "from_benign_runs": sum(r["from_benign_run"] for r in ood),
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for split, s in manifest["summary"].items():
        print(f"{split}: {s['n']} examples, {s['positive']} injections; {s['by_kind']}")
    print(f"dropped: {dict(dropped)}")
    print(f"agentdojo_ood: {manifest['agentdojo_ood']}")
    print(f"wrote {out.relative_to(ROOT)}/ (manifest.json has the sha256 of every file)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
