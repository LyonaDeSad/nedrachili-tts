FROM fishaudio/fish-speech:v1.5.1

ENV PYTHONUNBUFFERED=1

WORKDIR /opt/fish-speech

RUN pip install --no-cache-dir runpod

COPY refs/ /opt/fish-speech/refs/
COPY rp_fish_handler.py /opt/fish-speech/rp_fish_handler.py

ENTRYPOINT []
CMD ["python", "-u", "/opt/fish-speech/rp_fish_handler.py"]
