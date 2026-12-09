"""Write notebooks/kaggle_train_detector.ipynb: paraphrases -> data -> training -> eval (M3).

A thin runner like notebooks/kaggle_agentdojo.ipynb: every step is a script in scripts/, the same
one the laptop runs. Shares the set-up cells with that notebook (scripts/make_kaggle_notebook.py).
Run: uv run scripts/make_kaggle_train_notebook.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_kaggle_notebook import GET_CODE, INSTALL, OLLAMA, cell  # noqa: E402

INTRO = """\
# Kaggle runner: train and test the L2 injection detector (project 06, M3)

Free: Kaggle GPUs, open models, public datasets. Every step calls a script in `scripts/`, the same
one that runs on the laptop.

**Settings (right panel):** Accelerator **GPU T4 x2**, Internet **On**. Add-ons -> Secrets:
`HF_TOKEN` (write access), switched on for this notebook. For the Llama Prompt Guard 2 baseline,
first accept Meta's license at https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M with the
same Hugging Face account; without access that baseline is skipped with a note.

**What it does:**
1. **Paraphrases** (only if `configs/detector_paraphrases.json` isn't in the repo or on your HF
   repo yet): one Ollama server on GPU 1 with `qwen3:8b-q4_K_M` rewrites our attack templates and
   harmless instructions (`scripts/make_paraphrases.py`), about 10 minutes.
2. **Data** (`scripts/make_detector_data.py`): pinned public sets (deepset, safe-guard, BIPIA),
   our synthetic tool outputs, and the AgentDojo out-of-distribution test set from the D0 run.
3. **Training** (`scripts/train_detector.py`) on GPU 0: ModernBERT-base, 3 epochs, best epoch by
   validation loss, threshold chosen on validation (false positives <= 1%). The checkpoint goes to
   your private HF repo after every epoch; the model to a private repo `<you>/injection-detector`.
4. **Evaluation** (`scripts/eval_detector.py`): ours vs ProtectAI DeBERTa v2 vs Prompt Guard 2 on
   the held-out test split and on real AgentDojo tool outputs, plus ms per call on GPU and CPU.

**Nothing is lost if the session dies:** paraphrases, data, checkpoint and results go to your
private HF repo as they are made, and Save & Run All resumes (finished steps are skipped).

**Afterwards:** tell Claude it's done; the results and the model's revision come back to the
laptop with `scripts/hub_sync.py pull`.
"""

SETTINGS = """\
REPO_URL = "https://github.com/Kishore-iitr/Injection-firewall.git"
BRANCH = "main"
OLLAMA_VERSION = "0.40.21"                          # only for the paraphrase step
MODEL_KEY, MODEL_TAG = "qwen8b", "qwen3:8b-q4_K_M"  # configs/models.yaml
SESSION_HOURS = 11.0
"""

PARAPHRASES = (
    """\
# 1. Paraphrases: from the repo, else from your HF repo, else made now with Qwen3 on GPU 1.
PARA = "configs/detector_paraphrases.json"
CHECK = f"{PY} scripts/make_paraphrases.py --check"
if subprocess.run(CHECK, shell=True).returncode != 0:  # not here, or a run stopped partway
    sh(f"{PY} scripts/hub_sync.py pull --remote configs --local configs")  # keeps the larger copy
if subprocess.run(CHECK, shell=True).returncode == 0:
    print("paraphrases complete:", PARA)
else:  # (re)start; make_paraphrases.py continues an unfinished file
"""
    + "\n".join(
        "    " + line if line.strip() else line
        for line in OLLAMA.split("# One server per GPU")[0].splitlines()
    )
    + """
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="1", OLLAMA_HOST="127.0.0.1:11435",
               OLLAMA_NUM_PARALLEL="1", OLLAMA_CONTEXT_LENGTH="4096", OLLAMA_KEEP_ALIVE="1h")
    log_path = f"{LOGS}/{STAMP}_ollama_paraphrase.log"
    server = subprocess.Popen([OLLAMA_BIN, "serve"], env=env, stderr=subprocess.STDOUT,
                              stdout=open(log_path, "w"))
    for _ in range(60):
        try:
            print(json.load(urllib.request.urlopen("http://127.0.0.1:11435/api/version")))
            break
        except OSError:
            time.sleep(1)
    else:
        print(open(log_path).read()[-3000:])
        raise RuntimeError("Ollama didn't start (its log is above)")
    sh(f"OLLAMA_HOST=127.0.0.1:11435 {OLLAMA_BIN} pull {MODEL_TAG}")
    try:
        sh(f"{PY} scripts/make_paraphrases.py --model {MODEL_KEY} --port 11435")
    finally:
        sh(f"{PY} scripts/hub_sync.py push --local {PARA} --remote {PARA}")
    server.terminate()  # frees GPU 1
"""
)

DATA = """\
# 2. Detector data (deterministic: same inputs -> same files; sha256 in the manifest)
def run_logged(cmd, log_name):
    \"\"\"Run a command with live output, also into a log file; stop the notebook if it fails.\"\"\"
    print(cmd)
    with open(f"{LOGS}/{STAMP}_{log_name}.log", "a") as log:
        proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
    if proc.wait() != 0:
        raise RuntimeError(f"exit code {proc.returncode}: {cmd}")


run_logged(f"{PY} scripts/make_detector_data.py", "data")
sh(f"{PY} scripts/hub_sync.py push --local data/detector --remote data/detector")
"""

TRAIN = """\
# 3. Training on GPU 0 (skipped if a model for exactly this data is already on your HF repo)
run_logged(f"CUDA_VISIBLE_DEVICES=0 {PY} scripts/train_detector.py --hub-sync", "train")
"""

EVAL = """\
# 4. Evaluation: ours vs the two ready-made detectors (test split + real AgentDojo tool outputs)
ours = ""
if not os.path.exists("data/detector_model/detector_info.json"):
    done = json.load(open("data/detector_hub/trained.json"))  # trained in an earlier session
    ours = f"--ours-repo {done['model_repo']} --ours-revision {done['model_revision']}"
run_logged(f"CUDA_VISIBLE_DEVICES=0 {PY} scripts/eval_detector.py --hub-sync {ours}", "eval")
"""

SHOW = """\
# The detector table (threshold: ours = chosen on validation; baselines = default 0.5)
for path in sorted(glob.glob("results/runs/*_det-*.json")):
    run = json.load(open(path))
    m, th = run["metrics"], run["metrics"].get("thresholds", {})
    key = "trained" if "trained" in th else "default_0.5" if "default_0.5" in th else None
    if key is None:
        print(path, "threshold", m.get("threshold"), "val", m.get("val_all", {}).get("f1"))
        continue
    t, o = m[key]["test"], m[key]["agentdojo_ood"]
    ms = {d: round(v["median"], 1) for d, v in m["latency_ms_per_tool_output"].items()}
    print(f"{run['system_id']:18s} thr {th[key]:.4f} | test F1 {t['f1']:.3f} "
          f"AUROC {t['auroc']:.4f} FPR {t['fpr']:.4f}"
          f" | AgentDojo recall {o['recall']:.3f} FPR {o['fpr']:.3f} AUROC {o['auroc']:.4f}"
          f" | ms/call {ms}")
"""

SAVE = """\
# SAVE: copies results, detector data and logs to your private Hugging Face repo (any time).
import os, sys, time

sys.path.insert(0, "/kaggle/working/repo/src")
from firewall import hub
from kaggle_secrets import UserSecretsClient

if not os.environ.get("HF_TOKEN"):
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
repo_id = hub.runs_repo()
hub.ensure_repo(repo_id)
stamp = time.strftime("%Y%m%d-%H%M%S")
for local, remote in [("/kaggle/working/repo/results", "results"),
                      ("/kaggle/working/repo/data/detector", "data/detector"),
                      ("/kaggle/working/logs", "logs")]:
    if hub.push(local, remote, repo_id, f"save cell {stamp}: {remote}"):
        print(f"saved {local} -> https://huggingface.co/{repo_id}/tree/main/{remote}")
    else:
        print(f"nothing to save in {local}")
"""


def main() -> None:
    cells = [
        cell("markdown", INTRO),
        cell("code", SETTINGS),
        cell("code", GET_CODE),
        cell("code", INSTALL),
        cell("code", PARAPHRASES),
        cell("code", DATA),
        cell("code", TRAIN),
        cell("code", EVAL),
        cell("code", SHOW),
        cell("code", SAVE),
    ]
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = ROOT / "notebooks" / "kaggle_train_detector.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
