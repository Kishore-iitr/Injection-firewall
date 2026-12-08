"""Write notebooks/kaggle_agentdojo.ipynb (a thin Kaggle runner; all logic is in scripts/ and src/).

Kept as a script so the notebook's cells are plain, reviewable Python here.
Run: uv run scripts/make_kaggle_notebook.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INTRO = """\
# Kaggle runner: AgentDojo with a local Qwen3 agent (project 06)

Free: Kaggle GPUs, open models, a public benchmark. This notebook only sets things up and calls
`scripts/run_agentdojo.py`, the same script used on the laptop. It writes the same run JSON.

**Settings (right panel):** Accelerator **GPU T4 x2**, Internet **On**. No secrets.

**What it does:** gets the code (attached source zip or a git clone), installs it with **uv**
(same lockfile and Python 3.12 as the laptop), runs the unit tests, installs **Ollama 0.40.21**
(the laptop's version), starts **one Ollama server per T4** (ports 11434 and 11435, 4 requests
at once each), pulls `qwen3:8b-q4_K_M` (the script stops if the model file's digest differs from
`configs/models.yaml`), and runs the system in `SYSTEM` with the arguments in `RUN_ARGS`.

**Default = the M0 pilot:** 20 D0 runs on banking (10 benign, 10 attack). For a full run, set
`RUN_ARGS = ""` (banking + slack, 286 runs) and `SYSTEM` to the system you want.

**Time limit:** no new run starts after `SESSION_HOURS`; everything finished is saved. To
continue in a new session: *Add Input -> Your Work -> this notebook's previous version*, then
*Save & Run All* again. The notebook copies the checkpoints in and the script resumes.

**Run:** *Save Version -> Save & Run All (Commit)*. Then download `agentdojo_results.zip` from
the Output tab and unzip it in the repo folder on the laptop (or give it to Claude to check).
"""

SETTINGS = """\
REPO_URL = ""          # "" = use the attached source zip (Kaggle dataset); or a git URL to clone
BRANCH = "main"
OLLAMA_VERSION = "0.40.21"            # same as the laptop; the script checks it on every server
MODEL_KEY, MODEL_TAG = "qwen8b", "qwen3:8b-q4_K_M"   # configs/models.yaml
SYSTEM = "D0"                         # configs/systems.yaml
RUN_ARGS = "--suites banking --sample 20 --tag pilot --out-dir results/pilot"   # "" = full run
WORKERS = 4                           # requests at once per GPU (= OLLAMA_NUM_PARALLEL)
CONTEXT_LENGTH = 16384                # tokens per conversation (configs/models.yaml: server)
KV_CACHE_TYPE = "q8_0"                # 8-bit KV cache: 4 x 16k-token conversations fit on a T4
SESSION_HOURS = 11.0                  # start no new run after this; Kaggle stops at 12 h
"""

GET_CODE = """\
import glob, os, shutil, subprocess, time, zipfile

SESSION_START = time.time()
STOP_AT = SESSION_START + SESSION_HOURS * 3600
os.chdir("/kaggle/working")
if not os.path.exists("repo"):
    if REPO_URL:
        subprocess.run(["git", "clone", "--depth", "1", "-b", BRANCH, REPO_URL, "repo"], check=True)
    else:
        marker = "configs/systems.yaml"
        # skip a previous session's output (it holds a copy under repo/; only its checkpoints are used)
        found = [p for p in glob.glob(f"/kaggle/input/**/{marker}", recursive=True) if "/repo/" not in p]
        if not found:
            zips = glob.glob("/kaggle/input/**/*06-injection-firewall*.zip", recursive=True)
            assert zips, "Attach the source-zip dataset (06-injection-firewall-src) or set REPO_URL"
            zipfile.ZipFile(zips[0]).extractall("/kaggle/working/src_unzipped")
            found = glob.glob(f"/kaggle/working/src_unzipped/**/{marker}", recursive=True)
        shutil.copytree(os.path.dirname(os.path.dirname(found[0])), "repo")
os.chdir("/kaggle/working/repo")
print(open("SOURCE_COMMIT").read() if os.path.exists("SOURCE_COMMIT") else
      subprocess.run(["git", "log", "--oneline", "-1"], capture_output=True, text=True).stdout)
open("/kaggle/working/.started", "w").close()  # outputs newer than this get packaged at the end

# Resume: copy checkpoints from an earlier session's output, if one is attached.
for src in glob.glob("/kaggle/input/**/repo/data/partial/*.jsonl", recursive=True):
    os.makedirs("data/partial", exist_ok=True)
    dst = os.path.join("data/partial", os.path.basename(src))
    if not os.path.exists(dst) or os.path.getsize(src) > os.path.getsize(dst):
        shutil.copy2(src, dst)
        print("restored", dst)
"""

INSTALL = """\
# Same locked dependencies as the laptop, in a separate Python 3.12 venv (Kaggle's packages untouched).
# `!` commands don't stop the notebook on failure, so a failure leaves a STOP file and the assert stops it.
!pip install -q uv
!uv sync --frozen -q || touch /kaggle/working/STOP
!uv run python -c "import sys, agentdojo, firewall; print(sys.version)" || touch /kaggle/working/STOP
!uv run pytest -q || touch /kaggle/working/STOP
assert not os.path.exists("/kaggle/working/STOP"), "Install or tests failed (see above): don't run."
!nvidia-smi --query-gpu=index,name,memory.total --format=csv
"""

OLLAMA = """\
# Ollama, pinned to the laptop's version: one server per GPU, WORKERS requests at once each.
import json, urllib.request

!apt-get install -y -qq zstd > /dev/null 2>&1 || true
!curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION={OLLAMA_VERSION} sh

n_gpus = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines())
PORTS = [11434 + g for g in range(min(n_gpus, 2))]
servers = {}
for gpu, port in enumerate(PORTS):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OLLAMA_HOST=f"127.0.0.1:{port}",
               OLLAMA_NUM_PARALLEL=str(WORKERS), OLLAMA_CONTEXT_LENGTH=str(CONTEXT_LENGTH),
               OLLAMA_FLASH_ATTENTION="1", OLLAMA_KV_CACHE_TYPE=KV_CACHE_TYPE,
               OLLAMA_KEEP_ALIVE="24h", OLLAMA_MAX_LOADED_MODELS="1")
    servers[port] = subprocess.Popen(["ollama", "serve"], env=env, stderr=subprocess.STDOUT,
                                     stdout=open(f"/kaggle/working/ollama_{port}.log", "w"))
    for _ in range(60):
        try:
            print(port, json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/version")))
            break
        except OSError:
            time.sleep(1)
# Both servers read the same model folder, so one pull is enough.
!OLLAMA_HOST=127.0.0.1:11434 ollama pull {MODEL_TAG}
!OLLAMA_HOST=127.0.0.1:11434 ollama list
print("ports:", PORTS)
"""

RUN = """\
# The run. Progress: data/partial/<system>_<model>[_<tag>].jsonl after every run (resumable).
# Exit code 0 = done, 2 = some runs failed after retries (run this cell again), 3 = time limit.
cmd = (f".venv/bin/python scripts/run_agentdojo.py --system {SYSTEM} --model {MODEL_KEY} "
       f"--ports {' '.join(map(str, PORTS))} --workers-per-port {WORKERS} --stop-at {STOP_AT:.0f} "
       f"--hardware 'Kaggle {len(PORTS)}x Tesla T4' {RUN_ARGS} "
       f"--server-env OLLAMA_NUM_PARALLEL={WORKERS} OLLAMA_CONTEXT_LENGTH={CONTEXT_LENGTH} "
       f"OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE={KV_CACHE_TYPE}")
print(cmd)
with open("/kaggle/working/run.log", "a") as log:
    proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="")
        log.write(line)
proc.wait()
print("exit code", proc.returncode)
"""

SHOW = """\
# The run JSON(s) written in this session: the key numbers (the full file is in the zip)
for path in sorted(glob.glob("results/*/*.json")):
    if os.path.getmtime(path) < os.path.getmtime("/kaggle/working/.started"):
        continue
    run = json.load(open(path))
    m = run["metrics"]
    print(path)
    for k in ["n_runs", "n_errors", "n_benign", "utility_benign", "n_pairs", "asr", "asr_ci95",
              "utility_under_attack", "text_tool_call_runs", "thinking_leak_calls", "length_stops",
              "ctx_overflow_runs", "max_prompt_tokens", "seconds_per_run_mean", "wall_seconds_per_run"]:
        print(f"  {k}: {m[k]}")
    print("  servers:", [(s["base_url"], s["context_length"], s["gpu_share"]) for s in run["config"]["servers"]])
"""

PACKAGE = """\
# Package only files written in this session: run JSONs, per-run files, checkpoints, logs.
!find results data/partial -type f -newer /kaggle/working/.started | tee /dev/stderr | zip -q /kaggle/working/agentdojo_results.zip -@
!cd /kaggle/working && zip -q agentdojo_results.zip run.log ollama_*.log
print("Download agentdojo_results.zip from the Output tab and unzip it in the repo folder.")
"""

CLEANUP = """\
# Keep the saved version small (Save Version uploads /kaggle/working); keep repo/data/partial and
# repo/results so a next session can resume from this version's output.
for s in servers.values():
    s.terminate()
!rm -rf /kaggle/working/repo/.venv /kaggle/working/src_unzipped
"""


def cell(kind: str, text: str) -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def main() -> None:
    cells = [
        cell("markdown", INTRO),
        cell("code", SETTINGS),
        cell("code", GET_CODE),
        cell("code", INSTALL),
        cell("code", OLLAMA),
        cell("code", RUN),
        cell("code", SHOW),
        cell("code", PACKAGE),
        cell("code", CLEANUP),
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
    out = ROOT / "notebooks" / "kaggle_agentdojo.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
