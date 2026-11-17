# 🎬 AuraSync

Backend de **doblaje, traducción y clonación de voz con IA de alta fidelidad**.

> **Fase 1** — estructura del repositorio, API de archivos y separación de pistas (Demucs).
> **Fase 2** — transcripción con marcas de tiempo **por palabra** (WhisperX) y
> traducción adaptada al **español latinoamericano** con ajuste de duración.

---

## Tabla de contenidos

1. [Arquitectura](#arquitectura)
2. [Estructura del proyecto](#estructura-del-proyecto)
3. [Requisitos](#requisitos)
4. [Puesta en marcha](#puesta-en-marcha)
5. [Pipeline completo](#pipeline-completo)
6. [API](#api)
7. [Traducción adaptativa](#traducción-adaptativa)
8. [Configuración](#configuración)
9. [Calidad de los modelos](#calidad-de-los-modelos)
10. [Tests](#tests)
11. [Docker](#docker)
12. [Roadmap](#roadmap)

---

## Arquitectura

```
                    ┌──────────────────────────────────────────────┐
   vídeo/audio ───▶ │  1. SEPARACIÓN      Demucs (htdemucs)        │──▶ vocals.wav
                    │     + FFmpeg → WAV 44.1 kHz estéreo          │    instrumental.wav
                    └──────────────────────────────────────────────┘
                                        │
                    ┌──────────────────────────────────────────────┐
                    │  2. TRANSCRIPCIÓN   WhisperX (large-v3)      │──▶ palabras con
                    │     + alineación    wav2vec2 (forzada)       │    start_ms/end_ms
                    └──────────────────────────────────────────────┘
                                        │
                    ┌──────────────────────────────────────────────┐
                    │  3. TRADUCCIÓN      LLM / DeepL / MarianMT   │──▶ es-419 con los
                    │     + ajuste        normalización + encaje   │    mismos intervalos
                    └──────────────────────────────────────────────┘
                                        │
                                        ▼
                             (Fase 4) clonación de voz + mezcla final
```

Capas del backend:

```
Cliente ──HTTP──▶ FastAPI (routers /api/v1)
                     │
                     ├─ core/       configuración · errores · logging · storage temporal
                     ├─ schemas/    contratos Pydantic (audio, transcription)
                     └─ services/   audio_processor · transcription_service · translation_service
                                    └─ timeline.py (utilidades de marcas temporales)
```

Decisiones de diseño clave:

| Decisión | Motivo |
|---|---|
| **Import diferido de torch/demucs/whisperx** | El backend arranca en ~1 s y los tests corren sin descargar ~5 GB de dependencias. `/health` informa del estado de cada motor. |
| **FFmpeg como normalizador** | Cualquier contenedor (MP4, MKV, WebM, MP3…) se convierte a WAV 44.1 kHz estéreo antes de tocar Python. |
| **Alineación forzada obligatoria** | Whisper solo da tiempos por segmento; sin wav2vec2 el doblaje se desincroniza en cuanto hay pausas o palabras largas. |
| **Marcas en milisegundos enteros** | Es la unidad que consumen los motores de TTS y evita acumulación de error en coma flotante. |
| **Proveedor de traducción enchufable** | LLM para modismos, DeepL para coste/velocidad, MarianMT para 100 % offline: misma lógica de encaje temporal. |
| **`job_id` opaco + validación por regex** | Aísla cada trabajo en su directorio e impide *path traversal*. |
| **Motores `mock` conmutables** | CI y demos sin GPU con el flujo HTTP idéntico al real. |

---

## Estructura del proyecto

```
aurasync/
├── .github/workflows/ci.yml         # Lint + tests + build Docker (main)
├── backend/
│   ├── app/
│   │   ├── main.py                  # create_app(), lifespan, CORS, handlers
│   │   ├── api/
│   │   │   ├── deps.py              # dependencias (settings, storage, servicios)
│   │   │   └── v1/
│   │   │       ├── router.py
│   │   │       └── endpoints/
│   │   │           ├── audio.py          # upload · separate · download · delete
│   │   │           ├── transcription.py  # ★ POST /audio/transcribe
│   │   │           ├── text.py           # ★ POST /text/translate
│   │   │           └── health.py
│   │   ├── core/                    # config · exceptions · logging · storage
│   │   ├── schemas/
│   │   │   ├── audio.py
│   │   │   └── transcription.py     # ★ WordTimestamp · TranscriptSegment · DTOs
│   │   └── services/
│   │       ├── audio_processor.py       # ★ Demucs (Fase 1)
│   │       ├── transcription_service.py # ★ WhisperX + alineación (Fase 2)
│   │       ├── translation_providers.py # ★ OpenAI · DeepL · MarianMT · passthrough
│   │       ├── translation_service.py   # ★ normalización es-419 + encaje temporal
│   │       └── timeline.py              # utilidades de marcas por palabra
│   └── tests/                       # 64 tests (motores mock, sin torch)
├── scripts/
│   ├── smoke_test.py                # E2E: subida → separación → transcripción → traducción
│   ├── separate_local.py            # separación sin API
│   └── make_test_tone.py
├── Dockerfile · docker-compose.yml · Makefile · pyproject.toml · .env.example
├── requirements.txt                 # runtime (torch + demucs + whisperx)
├── requirements-ci.txt              # ligero: API + pytest + ruff (sin torch)
└── requirements-dev.txt
```

---

## Requisitos

- **Python 3.10+** (probado en 3.11)
- **FFmpeg** en el `PATH` (con `ffprobe`)
  ```bash
  sudo apt-get install -y ffmpeg libsndfile1
  ```
- **Opcional:** GPU NVIDIA con CUDA. Referencia en CPU: Demucs ~2,4× tiempo real;
  WhisperX `large-v3` ~3-6× tiempo real (con `medium` baja a ~1×).
- **Primera ejecución:** WhisperX descarga los pesos del modelo (`large-v3` ≈ 3 GB)
  y el modelo de alineación wav2vec2 del idioma (≈ 360 MB) desde Hugging Face.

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

> **Sin GPU / sin ganas de descargar modelos:**
> ```bash
> AURASYNC_ENGINE=mock AURASYNC_TRANSCRIPTION_ENGINE=mock \
> AURASYNC_TRANSLATION_PROVIDER=passthrough uvicorn backend.app.main:app --reload
> ```
> Devuelve pistas y transcripciones sintéticas para probar el flujo completo al instante.

---

## Pipeline completo

```bash
# 1. subir el vídeo
JOB=$(curl -s -X POST localhost:8000/api/v1/audio/upload -F "file=@entrevista.mp4" | jq -r .job_id)

# 2. separar voces / música
curl -s -X POST localhost:8000/api/v1/audio/separate \
     -H "Content-Type: application/json" -d "{\"job_id\":\"$JOB\"}" | jq '.vocals.path'

# 3. transcribir la pista vocal (marcas por palabra)
curl -s -X POST localhost:8000/api/v1/audio/transcribe \
     -H "Content-Type: application/json" -d "{\"job_id\":\"$JOB\"}" > transcript.json

# 4. traducir al español latino respetando los tiempos
curl -s -X POST localhost:8000/api/v1/text/translate \
     -H "Content-Type: application/json" -d "{\"transcription\": $(cat transcript.json)}" > traduccion.json
```

O todo de una vez con el *smoke test*:

```bash
python scripts/smoke_test.py --file entrevista.mp4 --transcribe
```

---

## API

Base: `http://127.0.0.1:8000` · Documentación interactiva: `/docs`

### `GET /health`

```json
{
  "status": "ok",
  "version": "0.1.0",
  "uptime_seconds": 12.4,
  "engine":        { "engine": "demucs", "model": "htdemucs", "device": "cuda", "ready": true, "ffmpeg": true, "ffprobe": true },
  "transcription": { "engine": "whisperx", "model": "large-v3", "device": "cuda", "compute_type": "float16", "align": true, "ready": true },
  "translation":   { "provider": "openai", "target_language": "es-419", "ready": true },
  "storage":       { "data_dir": "/tmp/aurasync", "active_jobs": 0, "free_disk_gb": 41.2 }
}
```

`status` es `ok` solo si los **tres** motores están operativos; si falta Demucs,
WhisperX o la clave del proveedor de traducción, pasa a `degraded` (el servicio
sigue vivo y responde). También disponible en `/api/v1/health`.

### `POST /api/v1/audio/upload`

`multipart/form-data` con el campo `file` (audio o vídeo, ≤ 500 MB por defecto).

```bash
curl -X POST localhost:8000/api/v1/audio/upload -F "file=@entrevista.mp4"
```

Devuelve `job_id`, `filename`, `size_bytes`, `sha256`, `duration_seconds`.

### `POST /api/v1/audio/separate`

```bash
curl -X POST localhost:8000/api/v1/audio/separate \
     -H "Content-Type: application/json" \
     -d '{"job_id":"6f1c2a9b…","model_name":"htdemucs","shifts":1}'
```

Devuelve `vocals` e `instrumental` con ruta absoluta, tamaño y URL de descarga,
más `processing_seconds` y `realtime_factor`. Atajo *one-shot*:
`POST /api/v1/audio/separate/direct` (multipart).

### `POST /api/v1/audio/transcribe` ★ Fase 2

Recibe la pista vocal del trabajo (`job_id` + `stem`) o una ruta dentro de
`AURASYNC_DATA_DIR` (`path`).

```bash
curl -X POST localhost:8000/api/v1/audio/transcribe \
     -H "Content-Type: application/json" \
     -d '{"job_id":"6f1c2a9b…","stem":"vocals","language":"en","align":true}'
```

```json
{
  "job_id": "6f1c2a9b…",
  "source_path": "/tmp/aurasync/6f1c2a9b…/stems/vocals.wav",
  "language": "en",
  "language_probability": 0.98,
  "duration_ms": 63400,
  "model": "large-v3",
  "device": "cuda",
  "compute_type": "float16",
  "aligned": true,
  "processing_seconds": 18.7,
  "segments": [
    {
      "id": 0,
      "start_ms": 120,
      "end_ms": 3820,
      "text": "And so my fellow Americans ask not",
      "words": [
        { "word": "And",    "start_ms": 120, "end_ms": 260, "score": 0.94 },
        { "word": "so",     "start_ms": 260, "end_ms": 340, "score": 0.91 },
        { "word": "my",     "start_ms": 340, "end_ms": 470, "score": 0.97 },
        { "word": "fellow", "start_ms": 470, "end_ms": 980, "score": 0.89 }
      ],
      "speaker": null
    }
  ],
  "words": ["…lista aplanada de todas las palabras…"]
}
```

El resultado se guarda en `<job>/transcripts/transcript.json` y se recupera con
`GET /api/v1/audio/jobs/{job_id}/transcript`.

**Garantías del contrato:** `end_ms >= start_ms`, marcas monótonas dentro del
segmento, sin solapes entre palabras consecutivas y todas las marcas en ms
enteros. Si la alineación fonética falla, se degrada a tiempos por segmento
repartidos proporcionalmente (`aligned: false`) en lugar de devolver un error.

### `POST /api/v1/text/translate` ★ Fase 2

Recibe el JSON de transcripción **tal cual** (es un superconjunto del contrato de
entrada) y devuelve la versión en español latino con los mismos intervalos.

```bash
curl -X POST localhost:8000/api/v1/text/translate \
     -H "Content-Type: application/json" \
     -d '{"transcription": '"$(cat transcript.json)"', "target_language":"es-419", "provider":"openai"}'
```

```json
{
  "target_language": "es-419",
  "source_language": "en",
  "provider": "openai",
  "segments": [
    {
      "id": 0,
      "start_ms": 120,
      "end_ms": 3820,
      "source_text": "And so my fellow Americans ask not",
      "text": "Y así, compatriotas, no pregunten",
      "words": [
        { "word": "Y", "start_ms": 120, "end_ms": 190 },
        { "word": "así,", "start_ms": 190, "end_ms": 420 }
      ],
      "duration_ms": 3700,
      "chars_per_second": 9.7,
      "speed_factor": 0.65,
      "status": "ok"
    }
  ],
  "stats": { "segments": 12, "characters": 812, "overflow_segments": 1, "tight_segments": 3, "avg_speed_factor": 0.94 },
  "warnings": ["1 segmento(s) superan la duración objetivo incluso acelerando hasta 1.15x…"]
}
```

### Endpoints auxiliares

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/api/v1/audio/jobs/{job_id}` | Estado del trabajo y pistas disponibles |
| `GET` | `/api/v1/audio/jobs/{job_id}/stems/{vocals\|instrumental}` | Descarga el WAV |
| `GET` | `/api/v1/audio/jobs/{job_id}/transcript` | Recupera la transcripción guardada |
| `DELETE` | `/api/v1/audio/jobs/{job_id}` | Borra el trabajo y sus archivos |

### Errores

```json
{ "error": { "code": "job_not_found", "message": "El trabajo no existe o expiró.", "details": { "job_id": "…" } } }
```

| HTTP | `code` | Cuándo |
|---|---|---|
| 400 | `invalid_payload` | Archivo vacío |
| 403 | `forbidden_path` | `path` fuera de `AURASYNC_DATA_DIR` |
| 404 | `job_not_found` / `transcript_not_found` | Trabajo, pista o transcripción inexistente |
| 413 | `payload_too_large` | Supera `AURASYNC_MAX_UPLOAD_SIZE_MB` |
| 415 | `unsupported_media_type` | Extensión no permitida |
| 422 | `audio_processing_failed` / `transcription_failed` / `validation_error` | Fallo de FFmpeg, Demucs, WhisperX o contrato inválido |
| 502 | `translation_failed` | Fallo del proveedor de traducción |
| 503 | `engine_unavailable` | Demucs/WhisperX no instalados |

---

## Traducción adaptativa

Traducir no basta: el texto tiene que **caber** en el mismo hueco temporal. El
servicio resuelve tres problemas por separado:

**1. Traducción contextual.** El proveedor recibe cada segmento con su tiempo
disponible (`[0] (3700 ms) And so my fellow Americans…`) y se le pide priorizar
frases cortas y directas. Se traduce el lote completo de una vez para mantener la
coherencia terminológica entre segmentos.

**2. Normalización a español latinoamericano.** Red de seguridad determinista
independiente del proveedor: `coche→carro`, `ordenador→computadora` (con
concordancia de género: `el ordenador → la computadora`), `móvil→celular`,
`coger→tomar`, `vosotros tenéis→ustedes tienen`, `zumo→jugo`, `patata→papa`,
`fichero→archivo`, `aparcar→estacionar`… Los marcadores discursivos ambiguos
(`tío`, `vale`, `os`) se dejan al LLM, que sí tiene contexto.

**3. Encaje temporal.** Se estima la velocidad necesaria con
`caracteres / (segundos × 15 car/s)`:

| `status` | `speed_factor` | Significado |
|---|---|---|
| `ok` | ≤ 1.0 | Cabe a ritmo natural |
| `tight` | 1.0 – `max_speed_factor` | Cabe acelerando un poco |
| `overflow` | > `max_speed_factor` | No cabe: se intenta condensar (muletillas, rodeos) y, si sigue sin caber, se marca para revisión |

Las palabras traducidas se redistribuyen proporcionalmente entre la primera y la
última palabra del original, de modo que el TTS puede programar cada palabra en
su hueco exacto.

Proveedores disponibles (`AURASYNC_TRANSLATION_PROVIDER`):

| Proveedor | Requiere | Ventaja |
|---|---|---|
| `openai` | `AURASYNC_OPENAI_API_KEY` | Mejor para modismos y contexto |
| `deepl` | `AURASYNC_DEEPL_API_KEY` | Rápido, determinista y barato |
| `marian` | `transformers` + `sentencepiece` | 100 % local, sin coste por uso |
| `passthrough` | — | Tests/CI: no traduce, valida el pipeline |

`auto` (por defecto) elige el primero disponible en ese orden.

---

## Configuración

Todas las variables llevan el prefijo `AURASYNC_` (ver `.env.example`).

| Variable | Default | Descripción |
|---|---|---|
| `AURASYNC_ENVIRONMENT` | `local` | `local` \| `staging` \| `production` |
| `AURASYNC_DATA_DIR` | `/tmp/aurasync` | Raíz de los directorios temporales |
| `AURASYNC_MAX_UPLOAD_SIZE_MB` | `500` | Límite por archivo |
| `AURASYNC_JOB_TTL_HOURS` | `12` | Purga automática de trabajos al arrancar |
| `AURASYNC_ENGINE` | `demucs` | `demucs` \| `mock` |
| `AURASYNC_DEMUCS_MODEL` | `htdemucs` | `htdemucs`, `htdemucs_ft`, `mdx_extra`… |
| `AURASYNC_DEMUCS_DEVICE` | `auto` | `auto` \| `cpu` \| `cuda` \| `mps` |
| `AURASYNC_DEMUCS_SHIFTS` | `1` | Más shifts = más calidad, más lento |
| `AURASYNC_TRANSCRIPTION_ENGINE` | `whisperx` | `whisperx` \| `mock` |
| `AURASYNC_WHISPER_MODEL` | `large-v3` | `large-v3`, `medium`, `small`, `base`, `tiny` |
| `AURASYNC_WHISPER_DEVICE` | `auto` | `auto` \| `cpu` \| `cuda` |
| `AURASYNC_WHISPER_COMPUTE_TYPE` | `auto` | `auto` → `float16` (GPU) / `int8` (CPU) |
| `AURASYNC_WHISPER_BATCH_SIZE` | `16` | Batch de inferencia |
| `AURASYNC_WHISPER_LANGUAGE` | *(vacío)* | Fija el idioma; vacío = autodetección |
| `AURASYNC_WHISPER_ALIGN` | `true` | Alineación fonética por palabra |
| `AURASYNC_TRANSLATION_PROVIDER` | `auto` | `auto` \| `openai` \| `deepl` \| `marian` \| `passthrough` |
| `AURASYNC_TRANSLATION_TARGET_LANGUAGE` | `es-419` | Español latinoamericano |
| `AURASYNC_TRANSLATION_CHARS_PER_SECOND` | `15` | Ritmo de habla de referencia |
| `AURASYNC_TRANSLATION_MAX_SPEED_FACTOR` | `1.15` | Aceleración máxima aceptable |
| `AURASYNC_OPENAI_API_KEY` / `_MODEL` | — / `gpt-4o-mini` | Proveedor LLM |
| `AURASYNC_DEEPL_API_KEY` | — | Proveedor DeepL |
| `AURASYNC_MARIAN_MODEL` | `Helsinki-NLP/opus-mt-en-es` | Modelo local |
| `AURASYNC_CORS_ORIGINS` | `*` | Orígenes permitidos (coma-separados) |

---

## Calidad de los modelos

**Separación (Demucs)**

| Modelo | Velocidad (CPU) | Uso recomendado |
|---|---|---|
| `htdemucs` | 1× | **Default**: mejor equilibrio calidad/tiempo |
| `htdemucs_ft` | ~4× más lento | Doblaje final, máxima limpieza de voces |
| `mdx_extra` | ~2× | Alternativa para mezclas densas |

El *instrumental* se obtiene sumando `drums + bass + other` y recortando a
`[-1, 1]`, en lugar de restar la voz (la resta deja artefactos de fase).

**Transcripción (WhisperX)**

| Modelo | VRAM | Velocidad (CPU) | Uso |
|---|---|---|---|
| `large-v3` | ~10 GB (fp16) | 3-6× tiempo real | **Default**: máxima precisión multilingüe |
| `medium` | ~5 GB | ~1-2× | Equilibrio para servidores sin GPU |
| `small` / `base` | ~2 GB | < 1× | Pruebas y previsualizaciones |

La alineación se hace con wav2vec2 por idioma (`load_align_model`), que es lo que
convierte los tiempos por segmento en tiempos por palabra con precisión de
~20-50 ms. En palabras muy cortas o con ruido, el token puede no alinearse: se
interpola entre las anclas vecinas en lugar de dejar huecos.

---

## Tests

```bash
pip install -r requirements-ci.txt
pytest --cov=backend --cov-report=term-missing
```

- **64 tests** (~4 s) sin torch, sin WhisperX y sin FFmpeg: motores `mock`, WAV
  generado con la librería estándar y proveedor de traducción `passthrough`.
- Cubren: API de audio, transcripción y traducción por HTTP, normalización
  léxica, condensación, encaje temporal, interpolación de marcas, monotonía,
  rechazo de *path traversal* y estado de `/health`.
- CI: `.github/workflows/ci.yml` ejecuta `ruff check`, `ruff format --check` y
  `pytest` en cada push/PR a `main` y `develop`.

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
con `HEALTHCHECK` sobre `/health`. Los modelos se descargan en el primer uso:
monta un volumen en `~/.cache/huggingface` para no repetir la descarga.

---

## Roadmap

- [x] **Fase 1** — Estructura del repo, API de archivos, separación de pistas (Demucs), CI.
- [x] **Fase 2** — Transcripción con marcas por palabra (WhisperX) y traducción adaptada al español latino.
- [ ] **Fase 3** — Cola asíncrona (Celery + Redis), progreso por WebSocket, caché por `sha256`.
- [ ] **Fase 4** — Clonación de voz (XTTS-v2 / RVC) y *re-doblaje* con mezcla final.
- [ ] **Fase 5** — Exportación SRT/VTT, frontend, autenticación, cuotas y almacenamiento S3.

---

## Licencia

MIT — ver [LICENSE](LICENSE).
