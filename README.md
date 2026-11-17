# 🎬 AuraSync

Backend de **doblaje, traducción y clonación de voz con IA de alta fidelidad**.

> **Fase 1 (este repositorio):** estructura base + API FastAPI para gestión de archivos
> y **motor de separación de pistas** (voces / instrumental) con Demucs.

---

## Tabla de contenidos

1. [Arquitectura](#arquitectura)
2. [Estructura del proyecto](#estructura-del-proyecto)
3. [Requisitos](#requisitos)
4. [Puesta en marcha](#puesta-en-marcha)
5. [API](#api)
6. [Configuración](#configuración)
7. [Calidad del modelo](#calidad-del-modelo)
8. [Tests](#tests)
9. [Docker](#docker)
10. [Roadmap](#roadmap)

---

## Arquitectura

```
Cliente ──HTTP──▶ FastAPI (routers / v1)
                     │
                     ├─ core/       configuración · errores · logging · storage temporal
                     ├─ schemas/    contratos Pydantic (request/response)
                     └─ services/   AudioProcessor ──▶ FFmpeg ──▶ Demucs (torch)
                                                        │
                                                        └─▶ <data_dir>/<job_id>/stems/{vocals,instrumental}.wav
```

Decisiones de diseño clave:

| Decisión | Motivo |
|---|---|
| **Import diferido de torch/demucs** | El backend arranca en ~1 s y los tests corren sin descargar ~800 MB de dependencias. `/health` informa si el motor está listo. |
| **FFmpeg como normalizador** | Cualquier contenedor (MP4, MKV, WebM, MP3…) se convierte a WAV 44.1 kHz estéreo antes de tocar Python. Es la vía más rápida y robusta, y evita decodificadores frágiles. |
| **Un `Separator` cacheado por proceso** | Cargar `htdemucs` tarda varios segundos y ocupa RAM: se instancia una vez y se reutiliza (protegido con `threading.Lock`). |
| **`job_id` opaco + validación por regex** | Aísla cada trabajo en su propio directorio e impide *path traversal*. |
| **Motor intercambiable (`demucs` \| `mock`)** | CI y demos sin GPU funcionan sin descargar pesos; el flujo HTTP es idéntico. |
| **Separación síncrona (Fase 1)** | Simple y suficiente para MVP; la Fase 2 introduce cola de tareas (Celery/RQ) + WebSocket de progreso. |

---

## Estructura del proyecto

```
aurasync/
├── .github/workflows/ci.yml        # Lint + tests + build Docker (main)
├── backend/
│   ├── app/
│   │   ├── main.py                 # factory create_app(), lifespan, CORS, handlers
│   │   ├── api/
│   │   │   ├── deps.py             # dependencias (settings, storage, processor)
│   │   │   └── v1/
│   │   │       ├── router.py       # agregador /api/v1
│   │   │       └── endpoints/
│   │   │           ├── audio.py    # upload · separate · download · delete
│   │   │           └── health.py   # GET /health
│   │   ├── core/
│   │   │   ├── config.py           # Settings (pydantic-settings, prefijo AURASYNC_)
│   │   │   ├── exceptions.py       # errores de dominio → HTTP uniforme
│   │   │   ├── logging.py
│   │   │   └── storage.py          # JobStorage: directorios temporales por job
│   │   ├── schemas/audio.py        # DTOs Pydantic
│   │   └── services/
│   │       └── audio_processor.py  # ★ motor Demucs (normaliza · separa · guarda)
│   └── tests/                      # pytest (motor mock, sin torch)
├── scripts/
│   ├── smoke_test.py               # E2E contra el servidor en marcha
│   ├── separate_local.py           # separación sin API (depuración)
│   └── make_test_tone.py           # WAV sintético de prueba
├── Dockerfile · docker-compose.yml
├── Makefile · pyproject.toml · .env.example
├── requirements.txt                # runtime (incluye torch + demucs)
├── requirements-ci.txt             # ligero: API + pytest + ruff (sin torch)
└── requirements-dev.txt            # runtime + herramientas
```

---

## Requisitos

- **Python 3.10+** (probado en 3.11)
- **FFmpeg** en el `PATH` (con `ffprobe`)
  ```bash
  # Debian/Ubuntu
  sudo apt-get install -y ffmpeg libsndfile1
  # macOS
  brew install ffmpeg
  ```
- **Opcional:** GPU NVIDIA con CUDA para separar ~10-20× más rápido que en CPU.

---

## Puesta en marcha

```bash
git clone https://github.com/samcordero33-ai/AuraSync.git
cd AuraSync

python3 -m venv .venv && source .venv/bin/activate

# torch CPU explícito: evita descargar ~2 GB de CUDA si no tienes GPU
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2,<3.0" "torchaudio>=2.2,<3.0"
pip install -r requirements.txt

cp .env.example .env
uvicorn backend.app.main:app --reload --port 8000
```

Abre **http://127.0.0.1:8000/docs** (Swagger UI).

> **Sin GPU / sin ganas de descargar torch:** `AURASYNC_ENGINE=mock uvicorn backend.app.main:app --reload`
> devuelve pistas sintéticas para probar el flujo completo al instante.

Prueba rápida de extremo a extremo:

```bash
python scripts/make_test_tone.py --output demo.wav --duration 5
python scripts/smoke_test.py --file demo.wav
```

---

## API

Base: `http://127.0.0.1:8000` · Documentación interactiva: `/docs`

### `GET /health`

```json
{
  "status": "ok",
  "app": "AuraSync API",
  "version": "0.1.0",
  "environment": "local",
  "uptime_seconds": 12.4,
  "engine": {
    "engine": "demucs",
    "model": "htdemucs",
    "device": "cuda",
    "ready": true,
    "ffmpeg": true,
    "ffprobe": true
  },
  "storage": { "data_dir": "/tmp/aurasync", "active_jobs": 0, "free_disk_gb": 41.2 }
}
```

`status` es `degraded` si falta Demucs/torch o FFmpeg (el servicio sigue vivo, pero
no puede separar). También disponible en `/api/v1/health`.

### `POST /api/v1/audio/upload`

`multipart/form-data` con el campo `file` (audio o vídeo, ≤ 500 MB por defecto).

```bash
curl -X POST http://127.0.0.1:8000/api/v1/audio/upload \
     -F "file=@entrevista.mp4"
```

```json
{
  "job_id": "6f1c2a9b4e8d4c1f9a3b5d7e0f2a4c68",
  "filename": "entrevista.mp4",
  "content_type": "video/mp4",
  "size_bytes": 18432000,
  "sha256": "b1946ac92492d2347c6235b4d2611184...",
  "duration_seconds": 63.4,
  "uploaded_at": "2026-02-11T10:12:33Z",
  "next_step": "POST /api/v1/audio/separate con el cuerpo {'job_id': '<job_id>'}"
}
```

### `POST /api/v1/audio/separate`

```bash
curl -X POST http://127.0.0.1:8000/api/v1/audio/separate \
     -H "Content-Type: application/json" \
     -d '{"job_id":"6f1c2a9b4e8d4c1f9a3b5d7e0f2a4c68","model_name":"htdemucs","shifts":1}'
```

```json
{
  "job_id": "6f1c2a9b4e8d4c1f9a3b5d7e0f2a4c68",
  "model": "htdemucs",
  "device": "cuda",
  "sample_rate": 44100,
  "duration_seconds": 63.4,
  "processing_seconds": 9.8,
  "realtime_factor": 0.155,
  "vocals": {
    "name": "vocals",
    "filename": "vocals.wav",
    "size_bytes": 11183340,
    "path": "/tmp/aurasync/6f1c.../stems/vocals.wav",
    "download_url": "/api/v1/audio/jobs/6f1c.../stems/vocals"
  },
  "instrumental": {
    "name": "instrumental",
    "filename": "instrumental.wav",
    "size_bytes": 11183340,
    "path": "/tmp/aurasync/6f1c.../stems/instrumental.wav",
    "download_url": "/api/v1/audio/jobs/6f1c.../stems/instrumental"
  },
  "stems": ["…"]
}
```

Atajo *one-shot* (sube y separa en la misma petición):

```bash
curl -X POST http://127.0.0.1:8000/api/v1/audio/separate/direct \
     -F "file=@cancion.mp3" -F "model_name=htdemucs_ft"
```

### Endpoints auxiliares

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/api/v1/audio/jobs/{job_id}` | Estado del trabajo y pistas disponibles |
| `GET` | `/api/v1/audio/jobs/{job_id}/stems/{vocals\|instrumental}` | Descarga el WAV |
| `DELETE` | `/api/v1/audio/jobs/{job_id}` | Borra el trabajo y sus archivos |

### Errores

Formato uniforme:

```json
{ "error": { "code": "job_not_found", "message": "El trabajo no existe o expiró.", "details": { "job_id": "…" } } }
```

| HTTP | `code` | Cuándo |
|---|---|---|
| 400 | `invalid_payload` | Archivo vacío |
| 404 | `job_not_found` | `job_id` inexistente/expirado o pista no generada |
| 413 | `payload_too_large` | Supera `AURASYNC_MAX_UPLOAD_SIZE_MB` |
| 415 | `unsupported_media_type` | Extensión no permitida |
| 422 | `audio_processing_failed` / `validation_error` | Fallo de FFmpeg/Demucs o contrato inválido |
| 503 | `engine_unavailable` | Demucs/torch no instalados |

---

## Configuración

Todas las variables llevan el prefijo `AURASYNC_` (ver `.env.example`).

| Variable | Default | Descripción |
|---|---|---|
| `AURASYNC_ENVIRONMENT` | `local` | `local` \| `staging` \| `production` |
| `AURASYNC_DATA_DIR` | `/tmp/aurasync` | Raíz de los directorios temporales |
| `AURASYNC_MAX_UPLOAD_SIZE_MB` | `500` | Límite por archivo |
| `AURASYNC_JOB_TTL_HOURS` | `12` | Purga automática de trabajos al arrancar |
| `AURASYNC_ENGINE` | `demucs` | `demucs` (real) \| `mock` (sintético) |
| `AURASYNC_DEMUCS_MODEL` | `htdemucs` | `htdemucs`, `htdemucs_ft`, `mdx_extra`… |
| `AURASYNC_DEMUCS_DEVICE` | `auto` | `auto` \| `cpu` \| `cuda` \| `mps` |
| `AURASYNC_DEMUCS_SHIFTS` | `1` | Más shifts = más calidad, más lento |
| `AURASYNC_DEMUCS_OVERLAP` | `0.25` | Solape entre segmentos |
| `AURASYNC_CORS_ORIGINS` | `*` | Orígenes permitidos (coma-separados) |

---

## Calidad del modelo

| Modelo | Pistas | Velocidad (CPU) | Uso recomendado |
|---|---|---|---|
| `htdemucs` | 4 → 2 | 1× | **Default**: mejor equilibrio calidad/tiempo |
| `htdemucs_ft` | 4 → 2 | ~4× más lento | Doblaje final, máxima limpieza de voces |
| `mdx_extra` | 4 → 2 | ~2× | Alternativa para mezclas densas |

El *instrumental* se obtiene sumando `drums + bass + other` y recortando a
`[-1, 1]` para evitar clipping, en lugar de restar la voz de la mezcla (la resta
deja artefactos de fase).

---

## Tests

```bash
pip install -r requirements-ci.txt
pytest --cov=backend --cov-report=term-missing
```

- **22 tests** de API + unidad, ~3 s, **sin torch ni FFmpeg** (motor `mock` y WAV generado con la librería estándar).
- CI: `.github/workflows/ci.yml` ejecuta `ruff check`, `ruff format --check` y `pytest` en cada push/PR a `main` y `develop`.

---

## Docker

```bash
docker compose up --build          # http://localhost:8000
# o
docker build -t aurasync-backend .
docker run -p 8000:8000 -v aurasync_data:/data aurasync-backend
```

La imagen usa `python:3.11-slim` + FFmpeg, instala **torch CPU** desde el índice
oficial (evita ~2 GB de CUDA) y corre como usuario sin privilegios (`uid 10001`)
con `HEALTHCHECK` sobre `/health`.

---

## Roadmap

- [x] **Fase 1** — Estructura del repo, API de archivos, separación de pistas (Demucs), CI.
- [ ] **Fase 2** — Cola asíncrona (Celery + Redis), progreso por WebSocket, caché por `sha256`.
- [ ] **Fase 3** — Transcripción (Whisper) + traducción + *timing* por segmento (SRT/VTT).
- [ ] **Fase 4** — Clonación de voz (XTTS-v2 / RVC) y *re-doblaje* con mezcla final.
- [ ] **Fase 5** — Frontend, autenticación, cuotas y almacenamiento S3.

---

## Licencia

MIT — ver [LICENSE](LICENSE).
