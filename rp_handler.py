"""RunPod Serverless worker for F5-TTS_RUSSIAN + RUAccent.

Input JSON:
  {
    "input": {
      "voice": "domain",        # domain | kira | nova | rick | kubik | sidorovich
      "text": "Привет!",
      "speed": 0.94,
      "ref_audio_b64": "...",   # optional custom reference audio (mp3/wav)
      "ref_text": "..."         # optional transcript for custom ref_audio_b64
    }
  }

Output JSON:
  {"ok": true, "voice": "domain", "ms": 1850, "format": "mp3", "audio_b64": "..."}
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import pathlib
import re
import subprocess
import tempfile
import time

import numpy as np
import runpod
import soundfile as sf
from huggingface_hub import hf_hub_download
from f5_tts.api import F5TTS
from ruaccent import RUAccent

MODEL_REPO = "Misha24-10/F5-TTS_RUSSIAN"
CKPT_FILE = "F5TTS_v1_Base_v2/model_last_inference.safetensors"
VOCAB_FILE = "F5TTS_v1_Base/vocab.txt"
CACHE_DIR = "/app/cache"
REFS_DIR = pathlib.Path("/app/refs")

os.environ["HF_HOME"] = f"{CACHE_DIR}/hf"

_UNITS = [
    "ноль", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять",
    "десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать", "пятнадцать",
    "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать",
]
_TENS = ["", "", "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят", "семьдесят", "восемьдесят", "девяносто"]
_HUND = ["", "сто", "двести", "триста", "четыреста", "пятьсот", "шестьсот", "семьсот", "восемьсот", "девятьсот"]

# Custom stress overrides for service terms and Russian slang/profanity
# (F5-TTS_RUSSIAN uses '+' right before the stressed vowel)
CUSTOM_STRESS = {
    "недрачили": "недрач+или",
    "випиэн": "випи+эн",
    "влесс": "вл+есс",
    "хистерия": "хист+ерия",
    "перчик": "п+ерчик",
    "перчика": "п+ерчика",
    "перчике": "п+ерчике",
    "баклажан": "баклаж+ан",
    "баклажана": "баклаж+ана",
    "баклажане": "баклаж+ане",
    "клубника": "клубн+ика",
    "клубнику": "клубн+ику",
    "клубники": "клубн+ики",
    "банан": "бан+ан",
    "банана": "бан+ана",
    "банане": "бан+ане",
    "вайфай": "вайф+ай",
    "гигабайт": "гигаб+айт",
    "гигов": "г+игов",
    "нахуй": "н+ахуй",
    "похуй": "п+охуй",
    "хули": "х+ули",
    "пиздец": "пизд+ец",
    "ебать": "еб+ать",
    "охуенно": "оху+енно",
    "заебись": "заеб+ись",
    "заебал": "заеб+ал",
    "заебала": "заеб+ала",
    "долбоёб": "долбо+ёб",
    "долбоеб": "долбо+ёб",
    "хуйня": "хуйн+я",
    "хуйню": "хуйн+ю",
    "мудила": "муд+ила",
    "братан": "брат+ан",
    "кореш": "к+ореш",
}


def _num_ru(n: int) -> str:
    if n < 20:
        return _UNITS[n]
    if n < 100:
        return (_TENS[n // 10] + (" " + _UNITS[n % 10] if n % 10 else "")).strip()
    if n < 1000:
        rem = n % 100
        return (_HUND[n // 100] + (" " + _num_ru(rem) if rem else "")).strip()
    return " ".join(_UNITS[int(d)] for d in str(n))


def _normalize_ru(text: str) -> str:
    t = text.strip()
    t = t.replace("—", "... ").replace("–", "... ")
    t = re.sub(r"\d+", lambda m: " " + _num_ru(int(m.group(0))) + " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    if not t:
        return "Привет..."
    # Ensure a clean sentence-ending punctuation so F5-TTS doesn't clip the last syllable
    if t[-1] not in ".!?…":
        t += "."
    return t


def _apply_custom_stress(accented_text: str) -> str:
    def _repl(m: re.Match) -> str:
        word = m.group(0)
        bare = word.replace("+", "").lower()
        if bare in CUSTOM_STRESS:
            rep = CUSTOM_STRESS[bare]
            if word[0].isupper():
                rep = rep[0].upper() + rep[1:]
            return rep
        return word

    return re.sub(r"[А-Яа-яЁё+]+", _repl, accented_text)


print("[boot] Loading F5-TTS_RUSSIAN + RUAccent...", flush=True)
t_boot = time.time()

ckpt = hf_hub_download(repo_id=MODEL_REPO, filename=CKPT_FILE, cache_dir=f"{CACHE_DIR}/hf")
vocab = hf_hub_download(repo_id=MODEL_REPO, filename=VOCAB_FILE, cache_dir=f"{CACHE_DIR}/hf")

accentizer = RUAccent()
accentizer.load(
    omograph_model_size="turbo3.1",
    use_dictionary=True,
    tiny_mode=False,
    workdir=f"{CACHE_DIR}/ruaccent",
)

tts = F5TTS(
    model="F5TTS_v1_Base",
    ckpt_file=ckpt,
    vocab_file=vocab,
    device="cuda",
)

REFS: dict[str, tuple[str, str]] = {}
if (REFS_DIR / "refs.json").exists():
    meta = json.loads((REFS_DIR / "refs.json").read_text(encoding="utf-8"))
    for name, ref_text in meta.items():
        mp3_p = REFS_DIR / f"{name}.mp3"
        wav_p = f"/tmp/ref_{name}.wav"
        if mp3_p.exists():
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(mp3_p), "-ar", "24000", "-ac", "1", wav_p],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            REFS[name] = (wav_p, _apply_custom_stress(accentizer.process_all(ref_text)))

print(f"[boot] Ready in {time.time() - t_boot:.1f}s, voices={list(REFS.keys())}", flush=True)


def _wav_to_mp3(wav_bytes: bytes) -> bytes:
    proc = subprocess.run(
        ["ffmpeg", "-y", "-f", "wav", "-i", "pipe:0", "-b:a", "128k", "-f", "mp3", "pipe:1"],
        input=wav_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return proc.stdout


def handler(job: dict) -> dict:
    inp = job.get("input") or {}
    text = str(inp.get("text") or "").strip()[:800]
    if not text:
        return {"ok": False, "error": "empty text"}

    voice = str(inp.get("voice") or "domain").strip().lower()
    speed = max(0.75, min(1.25, float(inp.get("speed") or 0.94)))

    if inp.get("ref_audio_b64") and inp.get("ref_text"):
        raw = base64.b64decode(inp["ref_audio_b64"])
        h = hashlib.sha1(raw).hexdigest()[:12]
        ref_wav = f"/tmp/custom_{h}.wav"
        if not os.path.exists(ref_wav):
            with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
                tf.write(raw)
                src = tf.name
            try:
                subprocess.run(
                    ["ffmpeg", "-y", "-i", src, "-ar", "24000", "-ac", "1", ref_wav],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            finally:
                os.unlink(src)
        ref_text = _apply_custom_stress(accentizer.process_all(str(inp["ref_text"]).strip()))
        voice = "custom"
    else:
        if voice not in REFS:
            voice = "domain"
        ref_wav, ref_text = REFS[voice]

    gen_text = _apply_custom_stress(accentizer.process_all(_normalize_ru(text))) + " ... "

    t0 = time.time()
    wav, sr, _ = tts.infer(
        ref_file=ref_wav,
        ref_text=ref_text,
        gen_text=gen_text,
        speed=speed,
        nfe_step=28,
        cfg_strength=2.0,
        cross_fade_duration=0.18,
        remove_silence=False,
    )
    ms = int((time.time() - t0) * 1000)

    # Pad 0.25s clean silence at the end so MP3 encoder never clips the final syllable
    pad = np.zeros(int(sr * 0.25), dtype=wav.dtype)
    wav = np.concatenate([wav, pad])

    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
    mp3_bytes = _wav_to_mp3(buf.getvalue())

    return {
        "ok": True,
        "voice": voice,
        "ms": ms,
        "format": "mp3",
        "audio_b64": base64.b64encode(mp3_bytes).decode("ascii"),
    }


runpod.serverless.start({"handler": handler})
