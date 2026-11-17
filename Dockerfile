# ---------------------------------------------------------------------------
# AuraSync Backend — imagen de producción
#   docker build -t aurasync-backend .
#   docker run -p 8000:8000 -v aurasync_data:/data aurasync-backend
# ---------------------------------------------------------------------------
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# FFmpeg: decodifica cualquier audio/vídeo a WAV. libsndfile1: backend de soundfile.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1) torch CPU primero, desde el índice oficial (evita arrastrar CUDA, ~2 GB).
COPY requirements.txt ./
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2,<3.0" "torchaudio>=2.2,<3.0"

# 2) Resto de dependencias (torch ya está satisfecho, no se reinstala).
RUN pip install -r requirements.txt

# 3) Código de la aplicación.
COPY backend ./backend

# 4) Usuario sin privilegios y volumen de datos.
RUN useradd --create-home --uid 10001 aurasync \
    && mkdir -p /data \
    && chown -R aurasync:aurasync /app /data

USER aurasync

ENV AURASYNC_ENVIRONMENT=production \
    AURASYNC_DATA_DIR=/data \
    AURASYNC_ENGINE=demucs \
    AURASYNC_LOG_LEVEL=INFO

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
