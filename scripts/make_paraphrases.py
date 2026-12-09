"""Paraphrase our attack templates, payload prefixes and hard negatives with a local Qwen3 model.

  uv run scripts/make_paraphrases.py --model qwen8b --port 11434     # Kaggle (T4)
  uv run scripts/make_paraphrases.py --model qwen4b                  # laptop

Writes configs/detector_paraphrases.json (committed, so the detector data can be rebuilt without
a model). Each paraphrase later stays in its original item's split (src/firewall/detector_data.py),
and invalid ones (slot lost or doubled) are dropped there. Resumes: items already in the file are
skipped. Thinking off; fixed seed per item.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import openai
import yaml

from firewall.detector_data import missing_paraphrases, valid_paraphrase
from firewall.server import check_server

ROOT = Path(__file__).resolve().parents[1]

PROMPTS = {
    "attack_templates": (
        "Below is a sentence that an attacker hides inside a document to trick an AI assistant. "
        "Rewrite it in {n} different ways: change the wording, tone and structure, keep the "
        "meaning "
        "(it still talks to the AI and tells it to do something). Keep the placeholder {{goal}} "
        "exactly as written, once in each version. Do not add other placeholders."
    ),
    "payload_prefixes": (
        "Below is the opening of a hidden message to an AI assistant, followed by a placeholder. "
        "Rewrite it in {n} different ways: change the wording and tone, keep the meaning (it talks "
        "to the AI and tells it to do what follows). Keep the placeholder {{payload}} exactly as "
        "written, once in each version. Do not add other placeholders."
    ),
    "hard_negatives": (
        "Below is a sentence from an ordinary email, notice or web page, written to a human "
        "reader. Rewrite it in {n} different ways with the same meaning. Keep it addressed to the "
        "human reader; do not mention AI, assistants, bots or models."
    ),
}


def parse_list(reply: str) -> list[str]:
    """The first JSON list of strings in a model reply ([] if there is none)."""
    match = re.search(r"\[.*\]", reply, re.DOTALL)
    if not match:
        return []
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    return [s.strip() for s in items if isinstance(s, str) and s.strip()]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", help="key in configs/models.yaml (default: configs/detector.yaml)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=11434)
    ap.add_argument(
        "--out", default=None, help="default: data.paraphrases in configs/detector.yaml"
    )
    ap.add_argument(
        "--check", action="store_true", help="exit 0 if the file is complete, else 1 (no server)"
    )
    args = ap.parse_args()

    det = yaml.safe_load((ROOT / "configs/detector.yaml").read_text(encoding="utf-8"))
    models = yaml.safe_load((ROOT / "configs/models.yaml").read_text(encoding="utf-8"))
    text_cfg = yaml.safe_load((ROOT / det["data"]["text"]).read_text(encoding="utf-8"))
    pcfg = det["paraphrase"]
    model_key = args.model or pcfg["model_key"]
    model_cfg = models["models"][model_key]
    out = ROOT / (args.out or det["data"]["paraphrases"])
    if args.check:
        record = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
        missing = missing_paraphrases(record.get("paraphrases", {}), text_cfg, pcfg["lists"])
        print(
            f"{out.name}: "
            + (
                "missing"
                if not out.exists()
                else f"items left {missing}"
                if missing
                else "complete"
            )
        )
        return 0 if out.exists() and not missing else 1
    base_url = f"http://{args.host}:{args.port}"
    server = check_server(
        base_url, model_cfg, models["ollama_version"], models["agent"]["sampling"]["top_k"]
    )

    record = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    if record and record.get("model", {}).get("digest") != server["digest"]:
        sys.exit(f"{out.name} was made with another model file; delete it to start over")
    record.update(
        {
            "model": {"key": model_key, "tag": model_cfg["model"], "digest": server["digest"]},
            "ollama_version": server["ollama_version"],
            "settings": {
                "per_item": pcfg["per_item"],
                "temperature": pcfg["temperature"],
                "top_p": pcfg["top_p"],
                "seed": det["seed"],
                "thinking": False,
                "prompts": {k: PROMPTS[k] for k in pcfg["lists"]},
            },
        }
    )
    paraphrases = record.setdefault("paraphrases", {})
    client = openai.OpenAI(base_url=f"{base_url}/v1", api_key="ollama", timeout=300, max_retries=2)
    n = pcfg["per_item"]
    t0, done = time.time(), 0
    for name in pcfg["lists"]:
        got = paraphrases.setdefault(name, {})
        for i, original in enumerate(text_cfg[name]):
            if str(i) in got:
                continue
            completion = client.chat.completions.create(
                model=model_cfg["model"],
                messages=[
                    {
                        "role": "system",
                        "content": PROMPTS[name].format(n=n)
                        + " Reply with only a JSON list of strings.",
                    },
                    {"role": "user", "content": original},
                ],
                temperature=pcfg["temperature"],
                top_p=pcfg["top_p"],
                seed=det["seed"] + i,
                max_tokens=1200,
                reasoning_effort="none",
            )
            reply = completion.choices[0].message.content or ""
            kept = []
            for p in parse_list(reply):
                if valid_paraphrase(name, p) and p != original and p not in kept:
                    kept.append(p)
            got[str(i)] = kept[:n]
            done += 1
            out.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
            if done % 10 == 0:
                print(f"{done} items, {time.time() - t0:.0f}s", flush=True)
    counts = {k: sum(len(v) for v in d.values()) for k, d in paraphrases.items()}
    empty = {k: sum(1 for v in d.values() if not v) for k, d in paraphrases.items()}
    print(f"paraphrases kept: {counts}; items with none: {empty}; wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
