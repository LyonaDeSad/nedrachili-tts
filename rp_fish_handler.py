"""RunPod Serverless worker wrapping Fish Speech 1.5 (tools/api_server.py).

Supports:
  - Built-in voices baked into /opt/fish-speech/refs/ (cartman, kubik, rick, domain, kira, nova)
  - On-the-fly custom reference cloning via ref_audio_b64 + ref_text
  - Fast mp3 output with Fish Speech's native memory cache
"""
from __future__ import annotations

import base64
import json
import pathlib
import subprocess
import time
import urllib.request

import runpod

REFS_DIR = pathlib.Path("/opt/fish-speech/refs")
API_URL = "http://127.0.0.1:8080/v1/tts"
HEALTH_URL = "http://127.0.0.1:8080/v1/health"

print("[boot] Starting Fish Speech 1.5 API server...", flush=True)
t_boot = time.time()

server_proc = subprocess.Popen(
    [
        "python",
        "-u",
        "tools/api_server.py",
        "--listen", "127.0.0.1:8080",
        "--llama-checkpoint-path", "checkpoints/fish-speech-1.5",
        "--decoder-checkpoint-path", "checkpoints/fish-speech-1.5/firefly-gan-vq-fsq-8x1024-21hz-generator.pth",
        "--decoder-config-name", "firefly_gan_vq",
        "--device", "cuda",
        "--half",
    ],
    cwd="/opt/fish-speech",
)

# Wait until internal Fish Speech server is ready
ready = False
for _ in range(180):
    if server_proc.poll() is not None:
        raise RuntimeError(f"Fish Speech server exited early with code {server_proc.returncode}")
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=2) as r:
            if r.status == 200:
                ready = True
                break
    except Exception:
        time.sleep(1.0)

if not ready:
    raise RuntimeError("Fish Speech server did not become healthy in time")

# Preload built-in references as base64 strings
REFS: dict[str, tuple[str, str]] = {}
if (REFS_DIR / "refs.json").exists():
    meta = json.loads((REFS_DIR / "refs.json").read_text(encoding="utf-8"))
    for name, ref_text in meta.items():
        mp3_p = REFS_DIR / f"{name}.mp3"
        if mp3_p.exists():
            REFS[name] = (base64.b64encode(mp3_p.read_bytes()).decode("ascii"), ref_text)

print(f"[boot] Fish Speech 1.5 ready in {time.time() - t_boot:.1f}s, voices={list(REFS.keys())}", flush=True)


def handler(job: dict) -> dict:
    inp = job.get("input") or {}
    text = str(inp.get("text") or "").strip()[:1000]
    if not text:
        return {"ok": False, "error": "empty text"}

    voice = str(inp.get("voice") or "cartman").strip().lower()
    references = []

    if inp.get("ref_audio_b64") and inp.get("ref_text"):
        references.append({
            "audio": str(inp["ref_audio_b64"]),
            "text": str(inp["ref_text"]).strip(),
        })
        voice = "custom"
    elif voice in REFS:
        audio_b64, ref_text = REFS[voice]
        references.append({"audio": audio_b64, "text": ref_text})

    payload = {
        "text": text,
        "chunk_length": 200,
        "format": "mp3",
        "references": references,
        "use_memory_cache": "on",
        "normalize": True,
        "temperature": float(inp.get("temperature") or 0.7),
        "top_p": float(inp.get("top_p") or 0.7),
        "repetition_penalty": float(inp.get("repetition_penalty") or 1.2),
    }

    t0 = time.time()
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        mp3_bytes = r.read()
    ms = int((time.time() - t0) * 1000)

    return {
        "ok": True,
        "voice": voice,
        "ms": ms,
        "format": "mp3",
        "audio_b64": base64.b64encode(mp3_bytes).decode("ascii"),
    }


runpod.serverless.start({"handler": handler})
