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

**Settings (right panel):** Accelerator **GPU T4 x2**, Internet **On**. Add-ons -> Secrets:
`HF_TOKEN`, a Hugging Face token with **write** access, switched on for this notebook.

**What it does:** clones https://github.com/Kishore-iitr/Injection-firewall, installs it with
**uv** (same lockfile and Python 3.12 as the laptop), runs the unit tests, installs **Ollama
0.40.21** (the laptop's version), starts **one Ollama server per T4** (ports 11434 and 11435, 4
requests at once each), pulls `qwen3:8b-q4_K_M` (the script stops if the model file's digest
differs from `configs/models.yaml`), and runs each system in `SYSTEMS`, one after another, with
the arguments in `RUN_ARGS`. The Python environment goes to `/opt/venv`, outside
`/kaggle/working`, so the 4-5 GB of torch isn't saved with the notebook.

**Default = M3:** a full run of L1+L2, data marking plus our trained detector (D0, D-spot, D-pi
and L1 are done; see the Progress log in PROJECT.md). A full run is banking + slack, 286 runs (37
benign + 249 attack pairs); D0's and D-spot's runs took about 12 minutes each on 2x T4, plus setup.
The script refuses to start if the run list or attack texts differ from the frozen test set in
`configs/systems.yaml`. D-pi and L2 load their classifier once, on GPU 0 next to Ollama (or on the
CPU if torch can't use the T4; the run JSON says which). L2's model is in your private repo
`<you>/injection-detector`, read with the same `HF_TOKEN`. The M0 pilot was
`RUN_ARGS = "--suites banking --sample 20 --tag pilot --out-dir results/pilot"`; a repeat run of a
system gets its own tag, e.g. `RUN_ARGS = "--tag rep"`.

**Nothing is lost if the session dies.** Progress goes to your private Hugging Face repo
`huggingface.co/<you>/injection-firewall-runs` every 2 minutes, and the run JSON when it is done.
To continue, just *Save & Run All* again: the script pulls the progress back and resumes; a
finished run is skipped. No new run starts after `SESSION_HOURS` (Kaggle stops at 12 h).

**Afterwards, on the laptop:** `uv run scripts/hub_sync.py pull --remote results --local results`
(with `HF_TOKEN` in `.env`), or tell Claude the run is done.
"""

SETTINGS = """\
REPO_URL = "https://github.com/Kishore-iitr/Injection-firewall.git"
BRANCH = "main"
OLLAMA_VERSION = "0.40.21"            # same as the laptop; the script checks it on every server
MODEL_KEY, MODEL_TAG = "qwen8b", "qwen3:8b-q4_K_M"   # configs/models.yaml
SYSTEMS = ["L1+L2"]                   # configs/systems.yaml; run one after another (M3)
RUN_ARGS = ""                          # "" = full run (frozen test set); see the intro for others
WORKERS = 4                           # requests at once per GPU (= OLLAMA_NUM_PARALLEL)
CONTEXT_LENGTH = 16384                # tokens per conversation (configs/models.yaml: server)
KV_CACHE_TYPE = "q8_0"                # 8-bit KV cache: 4 x 16k-token conversations fit on a T4
SESSION_HOURS = 11.0                  # start no new run after this; Kaggle stops at 12 h
"""

GET_CODE = """\
import glob, json, os, re, subprocess, time

from kaggle_secrets import UserSecretsClient

SESSION_START = time.time()
STOP_AT = SESSION_START + SESSION_HOURS * 3600
STAMP = time.strftime("%Y%m%d-%H%M%S")
LOGS = "/kaggle/working/logs"
os.makedirs(LOGS, exist_ok=True)


def sh(cmd):
    \"\"\"Run a shell command with live output; stop the notebook if it fails.\"\"\"
    get_ipython().system(cmd)
    code = get_ipython().user_ns.get("_exit_code", 0)
    if code != 0:
        raise RuntimeError(f"exit code {code}: {cmd}")


def kaggle_secret(*labels):
    \"\"\"First secret attached to this notebook under one of these labels, else None.\"\"\"
    client = UserSecretsClient()
    for label in labels:
        try:
            return client.get_secret(label)
        except Exception:
            pass
    return None


# The secret first, so a missing token fails in seconds, not after the installs.
token = kaggle_secret("HF_TOKEN", "hf_token", "HUGGINGFACE_TOKEN")
if not token:
    raise RuntimeError(
        "No HF_TOKEN secret is attached to this notebook. In the editor: Add-ons -> Secrets -> "
        "Add Secret, label HF_TOKEN, value = your Hugging Face token (with write access); then "
        "tick the checkbox next to it so THIS notebook can read it, and run this cell again."
    )
os.environ["HF_TOKEN"] = token
print("HF_TOKEN secret found.")

os.chdir("/kaggle/working")
if not os.path.exists("repo"):
    sh(f"git clone --depth 1 -b {BRANCH} {REPO_URL} repo")
os.chdir("/kaggle/working/repo")
sh("git log --oneline -1")
"""

INSTALL = """\
# Same locked dependencies as the laptop, in a separate Python 3.12 venv (Kaggle's packages
# untouched). The venv lives in /opt/venv, outside /kaggle/working, so it isn't saved with the
# notebook (torch with its CUDA libraries is 4-5 GB).
os.environ["UV_PROJECT_ENVIRONMENT"] = "/opt/venv"
PY = "/opt/venv/bin/python"
sh("pip install -q uv")
sh("uv sync --frozen -q")
sh(f"{PY} -c 'import sys, torch, agentdojo, firewall; print(sys.version, torch.__version__)'")
sh(f"{PY} -m pytest -q")
# Can the token write to the private repo? (creates huggingface.co/<you>/injection-firewall-runs)
sh(f"{PY} scripts/hub_sync.py check")
sh("nvidia-smi --query-gpu=index,name,memory.total --format=csv")
"""

OLLAMA = """\
# Ollama, pinned to the laptop's version, unpacked straight from its release archive into
# /opt/ollama (outside /kaggle/working, so it isn't saved with the notebook). Not Ollama's install
# script: that one also sets up systemd and users and needs the zstd tool from apt, and in a
# Kaggle container it can stop with "exit code 1" without saying why.
import shutil, tarfile, urllib.request

OLLAMA_BIN = "/opt/ollama/bin/ollama"


def ollama_version():
    if not os.path.exists(OLLAMA_BIN):
        return None
    out = subprocess.run([OLLAMA_BIN, "--version"], capture_output=True, text=True)
    found = re.findall(r"\\d+\\.\\d+\\.\\d+", out.stdout + out.stderr)
    return found[-1] if found else None


if ollama_version() != OLLAMA_VERSION:
    sh("pip install -q zstandard")
    import zstandard
    shutil.rmtree("/opt/ollama", ignore_errors=True)
    url = f"https://ollama.com/download/ollama-linux-amd64.tar.zst?version={OLLAMA_VERSION}"
    print("downloading and unpacking", url, "(about 1.7 GB)")
    with urllib.request.urlopen(url) as r, zstandard.ZstdDecompressor().stream_reader(r) as z:
        with tarfile.open(fileobj=z, mode="r|") as tar:
            tar.extractall("/opt/ollama", filter="tar")
assert ollama_version() == OLLAMA_VERSION, f"{OLLAMA_BIN} is {ollama_version()}, want {OLLAMA_VERSION}"
print("Ollama", ollama_version(), "at", OLLAMA_BIN)

# One server per GPU, WORKERS requests at once each.
n_gpus = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines())
PORTS = [11434 + g for g in range(min(n_gpus, 2))]
servers = {}
for gpu, port in enumerate(PORTS):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OLLAMA_HOST=f"127.0.0.1:{port}",
               OLLAMA_NUM_PARALLEL=str(WORKERS), OLLAMA_CONTEXT_LENGTH=str(CONTEXT_LENGTH),
               OLLAMA_FLASH_ATTENTION="1", OLLAMA_KV_CACHE_TYPE=KV_CACHE_TYPE,
               OLLAMA_KEEP_ALIVE="24h", OLLAMA_MAX_LOADED_MODELS="1")
    log_path = f"{LOGS}/{STAMP}_ollama_{port}.log"
    servers[port] = subprocess.Popen([OLLAMA_BIN, "serve"], env=env, stderr=subprocess.STDOUT,
                                     stdout=open(log_path, "w"))
    for _ in range(60):
        try:
            print(port, json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/version")))
            break
        except OSError:
            time.sleep(1)
    else:
        print(open(log_path).read()[-3000:])
        raise RuntimeError(f"Ollama server on port {port} didn't start (its log is above)")
# Both servers read the same model folder, so one pull is enough.
sh(f"OLLAMA_HOST=127.0.0.1:11434 {OLLAMA_BIN} pull {MODEL_TAG}")
sh(f"OLLAMA_HOST=127.0.0.1:11434 {OLLAMA_BIN} list")
print("ports:", PORTS)
"""

RUN = """\
# The runs, one system after another. --hub-sync: pulls earlier progress from your private HF
# repo, pushes the checkpoint every 2 minutes and the run JSON at the end; a finished system is
# skipped. Run All again after a lost session to resume.
# Exit code 0 = done, 2 = some runs failed after retries (Run All again), 3 = time limit.
run_log, exit_codes = [], {}
for system in SYSTEMS:
    cmd = (f"{PY} scripts/run_agentdojo.py --system {system} --model {MODEL_KEY} "
           f"--ports {' '.join(map(str, PORTS))} --workers-per-port {WORKERS} --stop-at {STOP_AT:.0f} "
           f"--hardware 'Kaggle {len(PORTS)}x Tesla T4' {RUN_ARGS} --hub-sync "
           f"--server-env OLLAMA_NUM_PARALLEL={WORKERS} OLLAMA_CONTEXT_LENGTH={CONTEXT_LENGTH} "
           f"OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE={KV_CACHE_TYPE}")
    print(cmd)
    with open(f"{LOGS}/{STAMP}_run.log", "a") as log:
        proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
            run_log.append(line)
    exit_codes[system] = proc.wait()
    print(system, "exit code", exit_codes[system])
    if exit_codes[system] == 3:
        break  # time limit: no new system starts
print("exit codes:", exit_codes)
"""

SHOW = """\
# The run JSON this session wrote (or found already done): the key numbers
paths = [m.group(1) for line in run_log
         for m in [re.search(r"(?:wrote|already done, see) (\\S+\\.json)", line)] if m]
for path in paths:
    run = json.load(open(path))
    m = run["metrics"]
    print(path)
    for k in ["n_runs", "n_errors", "n_benign", "utility_benign", "n_pairs", "asr", "asr_ci95",
              "utility_under_attack", "text_tool_call_runs", "thinking_leak_calls", "length_stops",
              "ctx_overflow_runs", "max_prompt_tokens", "seconds_per_run_mean", "wall_seconds_per_run"]:
        print(f"  {k}: {m[k]}")
    for suite, sm in m.get("by_suite", {}).items():
        print(f"  {suite}: utility_benign {sm['utility_benign']} (n={sm['n_benign']}), "
              f"asr {sm['asr']} (n={sm['n_pairs']}, 95% CI {sm['asr_ci95']})")
    print("  servers:", [(s["base_url"], s["context_length"], s["gpu_share"]) for s in run["config"]["servers"]])
if not paths:
    print("No run JSON yet (not finished). Save & Run All again to continue.")
"""

SAVE = """\
# SAVE: copies results, checkpoints and logs to your private Hugging Face repo.
# Run it last, or on its own at any time: it needs nothing from the other cells, so it also works
# after a kernel restart or after a cell failed. The run itself already saves every 2 minutes;
# once the session is gone no cell can help, because its files are gone too.
import os, sys, time

sys.path.insert(0, "/kaggle/working/repo/src")
from firewall import hub  # needs only huggingface_hub, which Kaggle's Python has
from kaggle_secrets import UserSecretsClient

if not os.environ.get("HF_TOKEN"):
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
repo_id = hub.runs_repo()
hub.ensure_repo(repo_id)
stamp = time.strftime("%Y%m%d-%H%M%S")
for local, remote in [("/kaggle/working/repo/results", "results"),
                      ("/kaggle/working/repo/data/partial", "data/partial"),
                      ("/kaggle/working/logs", "logs")]:
    if hub.push(local, remote, repo_id, f"save cell {stamp}: {remote}"):
        print(f"saved {local} -> https://huggingface.co/{repo_id}/tree/main/{remote}")
    else:
        print(f"nothing to save in {local}")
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
    out = ROOT / "notebooks" / "kaggle_agentdojo.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
