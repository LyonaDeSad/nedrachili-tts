FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/cache/hf

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libsndfile1 git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv && \
    uv pip install --system --no-cache \
    torchaudio==2.5.1 \
    runpod \
    f5-tts \
    ruaccent \
    huggingface_hub \
    soundfile

# Bake F5-TTS_RUSSIAN + RUAccent + Vocos weights into the image for fast Flashboot cold starts
RUN python -c "\
import os; \
os.makedirs('/app/cache/hf', exist_ok=True); \
from huggingface_hub import hf_hub_download; \
hf_hub_download('Misha24-10/F5-TTS_RUSSIAN', 'F5TTS_v1_Base_v2/model_last_inference.safetensors', cache_dir='/app/cache/hf'); \
hf_hub_download('Misha24-10/F5-TTS_RUSSIAN', 'F5TTS_v1_Base/vocab.txt', cache_dir='/app/cache/hf'); \
from ruaccent import RUAccent; \
a = RUAccent(); \
a.load(omograph_model_size='turbo3.1', use_dictionary=True, tiny_mode=False, workdir='/app/cache/ruaccent'); \
from vocos import Vocos; \
Vocos.from_pretrained('charactr/vocos-mel-24khz'); \
print('All weights cached!')"

COPY refs/ /app/refs/
COPY rp_handler.py /app/rp_handler.py

CMD ["python", "-u", "/app/rp_handler.py"]
