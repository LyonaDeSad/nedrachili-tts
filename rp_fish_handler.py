"""RunPod Serverless worker wrapping Fish Speech 1.5 (tools/api_server.py).

Supports:
  - Built-in voices in /opt/fish-speech/references/<voice>/ (cartman, kubik, rick, domain, kira, nova)
    using Fish Speech's native per-ID memory cache (reference_id)
  - On-the-fly custom reference cloning via ref_audio_b64 + ref_text (use_memory_cache=off)
"""
from __future__ import annotations

import base64
import json
import pathlib
import shutil
import subprocess
import time
import urllib.request

import runpod

REFS_SRC = pathlib.Path("/opt/fish-speech/refs")
REFS_DST = pathlib.Path("/opt/fish-speech/references")
API_URL = "http://127.0.0.1:8080/v1/tts"
HEALTH_URL = "http://127.0.0.1:8080/v1/health"

print("[boot] Preparing Fish Speech reference folders...", flush=True)
t_boot = time.time()

VOICES: set[str] = set()
if (REFS_SRC / "refs.json").exists():
    meta = json.loads((REFS_SRC / "refs.json").read_text(encoding="utf-8"))
    for name, ref_text in meta.items():
        mp3_p = REFS_SRC / f"{name}.mp3"
        if mp3_p.exists():
            vdir = REFS_DST / name
            vdir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(mp3_p, vdir / "ref.mp3")
            (vdir / "ref.lab").write_text(ref_text.strip(), encoding="utf-8")
            VOICES.add(name)

print(f"[boot] Prepared {len(VOICES)} voice folders: {sorted(VOICES)}", flush=True)
print("[boot] Starting Fish Speech 1.5 API server...", flush=True)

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

print(f"[boot] Fish Speech 1.5 ready in {time.time() - t_boot:.1f}s", flush=True)


def handler(job: dict) -> dict:
    inp = job.get("input") or {}
    text = str(inp.get("text") or "").strip()[:1000]
    if not text:
        return {"ok": False, "error": "empty text"}

    voice = str(inp.get("voice") or "cartman").strip().lower()

    payload: dict = {
        "text": text,
        "chunk_length": 200,
        "format": "mp3",
        "normalize": True,
        "temperature": float(inp.get("temperature") or 0.7),
        "top_p": float(inp.get("top_p") or 0.7),
        "repetition_penalty": float(inp.get("repetition_penalty") or 1.2),
    }

    if inp.get("ref_audio_b64") and inp.get("ref_text"):
        payload["references"] = [{
            "audio": str(inp["ref_audio_b64"]),
            "text": str(inp["ref_text"]).strip(),
        }]
        payload["use_memory_cache"] = "off"
        voice = "custom"
    elif voice in VOICES:
        payload["reference_id"] = voice
        payload["use_memory_cache"] = "on"
    else:
        payload["use_memory_cache"] = "off"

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
