# ---------------------------------------------------------------------------
# AuraSync — imagen ligera para Render (runtime docker, plan free)
#
# Diferencias con el Dockerfile de producción:
#   · Escucha en $PORT (Render lo inyecta; por defecto 8000).
#   · Instala solo dependencias ligeras: sin torch/demucs/whisperx, que pesan
#     ~2 GB y no caben en el arranque de un servicio gratuito.
#   · Los motores arrancan en modo determinista (mock/passthrough/dsp), así que
#     el flujo completo —subida, job asíncrono, conversión, mezcla— funciona sin
#     descargar pesos. Para modelos reales, cambia las variables de entorno y usa
#     hardware con GPU (ver deploy/README.md).
# ---------------------------------------------------------------------------
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/tmp/hf \
    PORT=8000

# FFmpeg decodifica cualquier audio/vídeo a WAV; libsndfile1 es el backend de soundfile.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-render.txt ./
RUN pip install -r requirements-render.txt

COPY backend ./backend
COPY models ./models

# El contenedor puede arrancar con un UID arbitrario: /data debe ser escribible
# por cualquiera o el primer trabajo falla al crear el directorio.
RUN mkdir -p /data && chmod 777 /data

ENV AURASYNC_ENVIRONMENT=production \
    AURASYNC_DATA_DIR=/data \
    AURASYNC_ENGINE=mock \
    AURASYNC_TRANSCRIPTION_ENGINE=mock \
    AURASYNC_TRANSLATION_PROVIDER=passthrough \
    AURASYNC_VOICE_ENGINE=dsp \
    AURASYNC_RVC_F0_METHOD=dsp \
    AURASYNC_MAX_UPLOAD_SIZE_MB=100 \
    AURASYNC_JOB_TTL_HOURS=2 \
    AURASYNC_LOG_LEVEL=INFO

EXPOSE 8000

# `--proxy-headers` es obligatorio detrás del proxy de Render: sin él las URLs
# de descarga que devuelve la API saldrían con el host interno del contenedor.
CMD ["sh", "-c", "exec uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]
