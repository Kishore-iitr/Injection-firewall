"""Checks on an Ollama server before a run: version, model file (digest), settings.

A run only starts if every server runs the pinned Ollama version and serves the exact model file
named in configs/models.yaml. What each server reports (context length, how much of the model is
on the GPU) goes into the run JSON.
"""

from __future__ import annotations

import re

import httpx


class ServerCheckError(RuntimeError):
    pass


def parse_parameters(text: str | None) -> dict[str, str]:
    """Ollama's /api/show "parameters" text (one `name value` per line) -> dict.

    Repeated names (e.g. several `stop` lines) keep the last value; we only read numbers here.
    """
    out: dict[str, str] = {}
    for line in (text or "").splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            out[parts[0]] = parts[1].strip().strip('"')
    return out


def check_server(base_url: str, model_cfg: dict, ollama_version: str, top_k: int) -> dict:
    """Verify one server and load the model. Returns what the run JSON records about it."""
    with httpx.Client(base_url=base_url, timeout=900) as http:
        version = http.get("/api/version").json()["version"]
        if version != ollama_version:
            raise ServerCheckError(f"{base_url}: Ollama {version}, expected {ollama_version}")

        name = model_cfg["model"]
        tags = http.get("/api/tags").json().get("models", [])
        entry = next((m for m in tags if m["name"] == name or m.get("model") == name), None)
        if entry is None:
            raise ServerCheckError(f"{base_url}: model {name} not pulled (ollama pull {name})")
        digest = entry["digest"].removeprefix("sha256:")
        if not digest.startswith(model_cfg["ollama_digest"]):
            raise ServerCheckError(
                f"{base_url}: {name} digest {digest[:12]} != pinned {model_cfg['ollama_digest']}"
            )

        show = http.post("/api/show", json={"model": name}).json()
        params = parse_parameters(show.get("parameters"))
        if int(params.get("top_k", -1)) != top_k:
            raise ServerCheckError(
                f"{base_url}: {name} top_k is {params.get('top_k')}, not {top_k}"
            )
        capabilities = show.get("capabilities", [])
        if "tools" not in capabilities:
            raise ServerCheckError(f"{base_url}: {name} has no tool-calling capability")

        # Load the model with a one-token request (thinking off), then read what the server did.
        http.post(
            "/v1/chat/completions",
            json={
                "model": name,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1,
                "reasoning_effort": "none",
            },
        ).raise_for_status()
        running = http.get("/api/ps").json().get("models", [])
        ps = next((m for m in running if m["name"] == name or m.get("model") == name), {})

    size, size_vram = ps.get("size"), ps.get("size_vram")
    return {
        "base_url": base_url,
        "ollama_version": version,
        "model": name,
        "digest": digest,
        "parameters": params,
        "capabilities": capabilities,
        "context_length": ps.get("context_length"),
        "loaded_size_bytes": size,
        "loaded_vram_bytes": size_vram,
        "gpu_share": round(size_vram / size, 3) if size and size_vram is not None else None,
    }


def gpu_names() -> str | None:
    """'2x Tesla T4' etc. from nvidia-smi, or None if there is no NVIDIA GPU."""
    import subprocess

    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    names = [re.sub(r"\s+", " ", n).strip() for n in out.splitlines() if n.strip()]
    if not names:
        return None
    if len(set(names)) == 1:
        return f"{len(names)}x {names[0]}" if len(names) > 1 else names[0]
    return " + ".join(names)
