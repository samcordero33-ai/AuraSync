# 🎬 AuraSync

Backend de **doblaje, traducción y clonación de voz con IA de alta fidelidad**.

> **Fase 1** — estructura del repositorio, API de archivos y separación de pistas (Demucs).
> **Fase 2** — transcripción con marcas de tiempo **por palabra** (WhisperX) y
> traducción adaptada al **español latinoamericano** con ajuste de duración.
> **Fase 3** — **conversión de voz** Speech-to-Speech (RVC + curva de F0) y
> **mezcla/masterización** final con el instrumental.
> **Fase 4** — **app Android** nativa (Kotlin + Compose) que consume la API
> asíncrona por `job_id` con progreso por etapas.
> **Fase 5** — **CI/CD**: backend validado en cada push, APK compilado y publicado
> automáticamente en **GitHub Releases**.

[![Descargar APK](https://img.shields.io/badge/Descargar-AuraSync.apk-2F6BFF?logo=android&logoColor=white)](https://github.com/samcordero33-ai/AuraSync/releases/download/latest/AuraSync.apk)

---

## Tabla de contenidos

1. [Arquitectura](#arquitectura)
2. [Estructura del proyecto](#estructura-del-proyecto)
3. [Requisitos](#requisitos)
4. [Puesta en marcha](#puesta-en-marcha)
5. [Pipeline completo](#pipeline-completo)
6. [Doblaje por segmentos](#doblaje-por-segmentos)
7. [API](#api)
8. [Traducción adaptativa](#traducción-adaptativa)
9. [Conversión de voz](#conversión-de-voz)
10. [Mezcla y masterización](#mezcla-y-masterización)
11. [App Android](#app-android-fase-4)
12. [CI/CD y Releases](#cicd-y-releases)
13. [Configuración](#configuración)
14. [Calidad de los modelos](#calidad-de-los-modelos)
15. [Tests](#tests)
16. [Docker](#docker)
17. [Despliegue en la nube](#despliegue-en-la-nube)
18. [Roadmap](#roadmap)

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
                    ┌──────────────────────────────────────────────┐
                    │  4. CONVERSIÓN      RVC + F0 (RMVPE/CREPE)   │──▶ vocals_converted.wav
                    │     de voz (202)    o backend DSP · worker   │    (misma duración)
                    └──────────────────────────────────────────────┘
                                        │
                    ┌──────────────────────────────────────────────┐
                    │  5. MEZCLA          EQ + de-esser + ducking  │──▶ final_mix.wav
                    │     y máster        LUFS + limitador         │    (−16 LUFS, −1 dBFS)
                    └──────────────────────────────────────────────┘
```

Capas del backend:

```
Cliente ──HTTP──▶ FastAPI (routers /api/v1)
                     │
                     ├─ core/       configuración · errores · logging · storage · paths
                     ├─ schemas/    contratos Pydantic (audio, transcription, voice)
                     └─ services/   audio_processor · transcription_service · translation_service
                                    voice_conversion_service · audio_mixer_service
                                    └─ audio_io · f0 · voice_analysis · voice_models · timeline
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
| **Backends de voz intercambiables (`rvc`/`dsp`)** | RVC da la máxima similitud, pero exige `fairseq` (no instalable en Python 3.11+) y pesos. El backend DSP garantiza que el pipeline funcione siempre, sin GPU. |
| **F0 antes que timbre** | Sin curva de tono no hay entonación ni emoción: se extrae con RMVPE → CREPE → PYIN → autocorrelación, y se suaviza con `filter_radius`. |
| **La duración es intocable** | La conversión nunca estira el audio: se ajusta al número exacto de muestras y se mide el desfase por segmento (`max_offset_error_ms`). |
| **Masterizar en LUFS, no en pico** | Dos mezclas con el mismo pico pueden diferir 10 dB de sonoridad percibida; el objetivo se fija con ITU-R BS.1770-4. |

---

## Estructura del proyecto

```
aurasync/
├── .github/workflows/
│   ├── backend-ci.yml               # lint · tests · E2E del worker · Docker (main)
│   └── android-release.yml          # APK + GitHub Release (main · tags v* · manual)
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
│   │   │           ├── voice.py          # ★ POST /voice/convert (202) · perfiles
│   │   │           ├── jobs.py           # ★ GET /jobs/{id} (estado del worker)
│   │   │           ├── mix.py            # ★ POST /audio/mix
│   │   │           └── health.py
│   │   ├── core/                    # config · exceptions · logging · storage · paths
│   │   ├── schemas/
│   │   │   ├── audio.py
│   │   │   ├── transcription.py     # ★ WordTimestamp · TranscriptSegment · DTOs
│   │   │   └── voice.py             # ★ DTOs de conversión y mezcla
│   │   └── services/
│   │       ├── audio_processor.py       # ★ Demucs (Fase 1)
│   │       ├── transcription_service.py # ★ WhisperX + alineación (Fase 2)
│   │       ├── translation_providers.py # ★ OpenAI · DeepL · MarianMT · passthrough
│   │       ├── translation_service.py   # ★ normalización es-419 + encaje temporal
│   │       ├── background_jobs.py        # ★ worker local + estado persistido
│   │       ├── rvc_voice_engine.py       # ★ adaptador RVC (.pth/.index) inyectable
│   │       ├── voice_conversion_service.py # ★ RVC/DSP + sincronía (Fase 3)
│   │       ├── audio_mixer_service.py   # ★ mezcla + LUFS + limitador (Fase 3)
│   │       ├── voice_models.py          # ★ catálogo de perfiles + índice vectorial
│   │       ├── voice_analysis.py        # ★ formantes (LPC) · timbre (LTAS) · warping
│   │       ├── f0.py                    # ★ curva de tono (RMVPE/CREPE/PYIN/DSP)
│   │       ├── audio_io.py              # ★ E/S de audio unificada
│   │       └── timeline.py              # utilidades de marcas por palabra
│   └── tests/                       # 270 tests (motores mock, sin torch)
├── models/voices/                   # perfiles: voices.json · *.pth · *.index · referencias
├── scripts/
│   ├── smoke_test.py                # E2E: subida → separación → transcripción → traducción
│   ├── dubbing_pipeline.py          # ★ E2E completo: + conversión de voz + mezcla
│   ├── separate_local.py            # separación sin API
│   └── make_test_tone.py
├── android/                         # ★ app nativa (Fase 4)
│   ├── app/src/main/java/com/aurasync/app/
│   │   ├── core/                    # ApiResult + ApiError (errores en español)
│   │   ├── data/remote/             # Retrofit · OkHttp · DTOs snake_case
│   │   ├── data/repository/         # contrato + implementación con reintentos
│   │   ├── data/local/              # DataStore: ajustes e historial
│   │   ├── domain/pipeline/         # DubbingPipeline (subida → mezcla)
│   │   ├── di/                      # AppContainer manual + MediaPicker
│   │   └── ui/                      # theme · navigation · components · screens
│   └── app/src/test/                # 49 tests JVM (MockWebServer, coroutines-test)
├── Dockerfile · docker-compose.yml · Makefile · pyproject.toml · .env.example
├── requirements.txt                 # runtime (torch + demucs + whisperx + faiss)
├── requirements-rvc.txt             # extra opcional: runtime neuronal de RVC
├── requirements-ci.txt              # ligero: API + pytest + ruff (sin torch)
└── requirements-dev.txt
```

---

## App Android (Fase 4)

Cliente nativo en **Kotlin + Jetpack Compose** que habla con la API asíncrona por
`job_id`. Vive en `android/`, se compila con su propio workflow y no comparte
código con el backend: solo el contrato HTTP.

### Stack

| Capa | Tecnología |
|---|---|
| UI | Jetpack Compose + Material 3 (tema oscuro propio) |
| Estado | `ViewModel` + `StateFlow` + `collectAsStateWithLifecycle` |
| Navegación | Navigation Compose, barra inferior en teléfono y rail a partir de 600 dp |
| Red | Retrofit 2.11 + OkHttp 4.12 + Gson (`LOWER_CASE_WITH_UNDERSCORES`) |
| Persistencia | DataStore Preferences (ajustes + historial en JSON) |
| Reproducción | Media3 ExoPlayer |
| Build | AGP 8.7 · Kotlin 2.0 · `compileSdk 34` · `minSdk 26` |

Sin Hilt ni kapt: un `AppContainer` explícito resuelve el grafo completo y mantiene
el build de CI rápido y reproducible.

### Estructura

```
android/app/src/main/java/com/aurasync/app/
├── MainActivity.kt · AuraSyncApplication.kt
├── core/ApiResult.kt            # Success/Failure + traducción de errores a español
├── data/
│   ├── remote/                  # AuraSyncApi · ApiFactory · ProgressRequestBody · DTOs
│   ├── repository/              # AuraSyncRepository + NetworkAuraSyncRepository
│   └── local/                   # DataStoreSettingsStore · DataStoreProjectStore
├── domain/
│   ├── model/                   # PipelineStage · PipelineSnapshot · ProjectRecord
│   └── pipeline/                # DubbingPipeline (Kotlin puro, testeable)
├── di/                          # AppContainer · MediaPicker · fábricas de ViewModel
└── ui/
    ├── theme/                   # AuraColors · tipografía · formas
    ├── navigation/              # destinos de primer nivel
    ├── components/              # SectionCard · StageRow · StatusChip · EmptyState
    └── screens/
        ├── newdubbing/          # formulario + progreso por etapas
        ├── projects/            # historial + detalle con reproductor y descarga
        └── settings/            # URL base, timeout, reintentos, motor
```

### Pantallas

1. **Doblaje** — elegir archivo (SAF), perfil de voz, idioma, motor y tono; lanzar
   el pipeline y ver el avance etapa por etapa (Subida → Separación →
   Transcripción → Traducción → Conversión → Mezcla) con el `job_id` en curso.
2. **Proyectos** — historial local con estado real, fecha, voz y duración. El
   detalle abre el reproductor del máster y la descarga vía `DownloadManager`.
3. **Ajustes** — URL del backend, timeout por petición, reintentos y motor
   preferido. *Guardar y probar* normaliza la URL y consulta `/health`.

### Paleta

| Rol | Hex |
|---|---|
| Fondo (`Ink`) | `#07090D` |
| Superficie (`Carbon`) | `#0F131A` |
| Elevada (`Graphite`) | `#161C26` |
| Borde (`Outline`) | `#232B38` |
| Texto (`White` / `Silver`) | `#F5F7FA` / `#C3CAD6` |
| Acento azul | `#2F6BFF` |
| Acento celeste | `#4CC9F0` |

### Compilar y probar

```bash
cd android
./gradlew :app:testDebugUnitTest    # 49 tests JVM (+5 de integración)
./gradlew :app:lintDebug
./gradlew :app:assembleDebug        # APK en app/build/outputs/apk/debug/
```

La URL por defecto es `http://10.0.2.2:8000/api/v1/` (el host visto desde el
emulador). Para un dispositivo físico se cambia en **Ajustes** o al compilar:

```bash
./gradlew :app:assembleDebug -PaurasyncBaseUrl=http://192.168.1.20:8000/api/v1/
```

Cada push a `main` y cada tag `v*` publica el APK en
[**Releases**](https://github.com/samcordero33-ai/AuraSync/releases): no hace falta
compilar para probarla en un teléfono. Los detalles están en
[CI/CD y Releases](#cicd-y-releases).

### Cuando la app no conecta

La app distingue **no llegar** de **tardar**, porque se arreglan de forma distinta:

| Síntoma en la app | Causa habitual | Solución |
|---|---|---|
| «No se pudo abrir la conexión con …» tras ~10 s | El backend escucha solo en `127.0.0.1`, el firewall bloquea el puerto o la IP es de otra red | `make run` (usa `--host 0.0.0.0`) y `make url` para ver la IP correcta |
| «No se encontró el servidor …» | Nombre mal escrito o sin red | Revisar la URL base en Ajustes |
| «El servidor tardó demasiado en responder» | Un trabajo largo de verdad (separación, conversión) | Es informativo: el servidor sigue trabajando y el resultado aparece en Proyectos |
| «Respondió 404» en el diagnóstico | La URL apunta a otro servicio del puerto | La URL debe terminar en `/api/v1/` |

**Diagnóstico de conexión** (Ajustes → *Analizar conexión*) comprueba en orden
URL → nombre → TCP → `/ping` → `/health`, muestra los milisegundos de cada paso y
el primero que falla, con el consejo concreto para ese caso.

Equivalente sin la app, desde el navegador del dispositivo:

```
http://<host>:8000/api/v1/ping      → {"status":"ok",...} si hay red
http://<host>:8000/api/v1/health    → estado de los motores
```

### Flujo con `job_id`

1. `POST /audio/upload` → `job_id`.
2. `POST /audio/separate`, `/audio/transcribe`, `/text/translate` (síncronos).
3. `POST /voice/convert` → **202**; se sondea `GET /jobs/{job_id}` cada 1,5 s
   hasta `completed` o `failed`.
4. `POST /audio/mix` → URL del máster, que se reproduce y se descarga.

Si una etapa falla, el pipeline se corta y la UI muestra el mensaje del servidor
(`503` motor no disponible, `409` conversión en curso, `415` formato…). El proyecto
queda registrado como `FAILED` con ese error, nunca como completado.

### Tests

49 tests JVM, sin emulador (54 con `AURASYNC_LIVE_URL`):

- `DubbingPipelineTest` — orden de llamadas, corte en la primera etapa fallida,
  propagación de avisos del servidor.
- `NetworkAuraSyncRepositoryTest` — MockWebServer: parseo `snake_case`, subida
  multipart con progreso, sondeo hasta `completed`, mapeo de `503` y reintentos.
- `NewDubbingViewModelTest` / `SettingsViewModelTest` — estado de la UI,
  historial y validación de la URL.
- `ApiErrorTest` — distingue «no llego» (sin reintentos) de «tarda», y el consejo
  que se muestra en cada caso.
- `ConnectionDoctorTest` — diagnóstico completo contra un servidor HTTP de juguete
  y contra un puerto cerrado.
- `LiveBackendTest` — integración opcional contra un backend real: `/health`,
  perfiles, diagnóstico y **pipeline completo** (subida → mezcla) por HTTP.
  Sin `AURASYNC_LIVE_URL` se marca como *skipped*, así que CI no lo necesita:
  ```bash
  AURASYNC_ENGINE=mock uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 &
  cd android && AURASYNC_LIVE_URL=http://127.0.0.1:8000 ./gradlew :app:testDebugUnitTest
  ```
- `BaseUrlTest` — normalización de lo que el usuario escribe (`10.0.2.2:8000`).

---

## Requisitos

- **Python 3.10+** (probado en 3.11)
- **FFmpeg** en el `PATH` (con `ffprobe`)
  ```bash
  sudo apt-get install -y ffmpeg libsndfile1
  ```
- **Para compilar la app Android:** JDK 17 y Android SDK 34. Si solo quieres
  usarla, descarga el APK de [Releases](https://github.com/samcordero33-ai/AuraSync/releases/latest).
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
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```

Abre **http://127.0.0.1:8000/docs** (Swagger UI).

> **`--host 0.0.0.0` no es opcional si vas a usar la app Android.** Con el valor
> por defecto (`127.0.0.1`) el servidor solo escucha en la propia máquina: el
> emulador (`10.0.2.2`) y cualquier móvil de la red local se quedan esperando
> hasta el *timeout* de conexión. `make dev` y `make run` ya lo incluyen.

> **Sin GPU / sin ganas de descargar modelos:**
> ```bash
> AURASYNC_ENGINE=mock AURASYNC_TRANSCRIPTION_ENGINE=mock \
> AURASYNC_TRANSLATION_PROVIDER=passthrough uvicorn backend.app.main:app --reload --host 0.0.0.0
> ```
> Devuelve transcripciones sintéticas para probar el flujo completo al instante. La
> pista instrumental no es silencio: se calcula una extracción de karaoke (cancelación
> de centro en estéreo, recorte de la banda de voz en mono), así que el máster sigue
> teniendo música y efectos.

### ¿Qué URL pongo en la app?

```bash
make url          # imprime las URL válidas para este equipo y comprueba el puerto
```

| Dónde corre la app | URL base |
|---|---|
| Emulador de Android Studio | `http://10.0.2.2:8000/api/v1/` |
| Genymotion | `http://10.0.3.2:8000/api/v1/` |
| Móvil o tablet real (misma Wi-Fi) | `http://<IP-del-PC>:8000/api/v1/` |
| Navegador del propio PC | `http://127.0.0.1:8000/api/v1/` |
| Backend en la nube | `https://<host>/api/v1/` |

Comprobación rápida, sin la app: abrir `http://<host>:8000/api/v1/ping` en el
navegador del dispositivo. Si no devuelve `{"status":"ok"}` el problema es de red,
no de la app.

### Backend en la nube

Con el backend desplegado, la app funciona desde cualquier red (sin depender de
la Wi-Fi de casa). El servicio se publica en **Render** con la imagen ligera de
[`deploy/render/`](deploy/render/Dockerfile); los pasos están en
[`deploy/README.md`](deploy/README.md).

```bash
docker build -f deploy/render/Dockerfile -t aurasync-api:test .   # imagen sin torch
docker run -d --name aurasync -p 8000:8000 aurasync-api:test
cloudflared tunnel --url http://127.0.0.1:8000                     # URL HTTPS temporal
```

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

# 5. encolar la conversión (HTTP 202, devuelve status_url)
curl -s -X POST localhost:8000/api/v1/voice/convert \
     -H "Content-Type: application/json" \
     -d "{\"job_id\":\"$JOB\",\"voice_id\":\"narrador\",\"pitch_shift\":0}" | jq

# Esperar completed; abortar si failed (requiere jq).
while true; do
  STATUS=$(curl -fsS "localhost:8000/api/v1/jobs/$JOB") || exit 1
  STATE=$(printf '%s' "$STATUS" | jq -r .status)
  printf '%s' "$STATUS" | jq '{status, progress, stage}'
  case "$STATE" in
    completed) break ;;
    failed) printf '%s' "$STATUS" | jq .error; exit 1 ;;
  esac
  sleep 1
done

# 6. mezclar SOLO después de completed y masterizar
curl -s -X POST localhost:8000/api/v1/audio/mix \
     -H "Content-Type: application/json" -d "{\"job_id\":\"$JOB\"}" | jq '{lufs, peak_dbfs}'
```

O todo de una vez:

```bash
python scripts/smoke_test.py --file entrevista.mp4 --transcribe   # fases 1-2
python scripts/dubbing_pipeline.py --file entrevista.mp4 --voice narrador   # fases 1-3
```

---

## Doblaje por segmentos

Un solo `POST` que hace **todo** el doblaje, procesando el audio en bloques de
30–45 s para que el consumo de memoria no dependa de la duración del archivo.
Es la ruta recomendada en hosts pequeños (512 MB – 1 GB) y la que evita los
`502` por OOM con entrevistas largas.

```bash
curl -X POST localhost:8000/api/v1/pipeline/dub \
     -F "file=@entrevista.mp4" \
     -F "voice_id=narrador" \
     -F "target_language=es-419"
```

```json
{
  "job_id": "8af2c082c84443be8f2d9e470644bfdf",
  "status": "queued",
  "progress": 0,
  "stage": "queued",
  "status_url": "/api/v1/jobs/8af2c082c84443be8f2d9e470644bfdf",
  "segments_total": 3,
  "duration_seconds": 100.0,
  "segment_seconds": 40.0
}
```

El avance se consulta como cualquier otro trabajo y **nombra el bloque**:

```bash
curl -s localhost:8000/api/v1/jobs/$JOB | jq '{status, progress, stage}'
# {"status":"processing","progress":35,"stage":"segmento 2/3 · mezclando"}
```

Al terminar, la descarga es la de siempre —no hay endpoints nuevos que aprender:

```bash
curl -o doblaje.wav localhost:8000/api/v1/audio/jobs/$JOB/mix
```

### Qué hace con el archivo

1. **Mide** con `ffprobe` (duración, frecuencia, canales) sin leer muestras.
2. **Detecta silencios** con `silencedetect` a 8 kHz (5× más rápido que a 44,1 kHz).
3. **Planifica** cortes de 30–45 s: en cada bloque busca un silencio cuyo punto
   medio caiga en la ventana y corta ahí; si no hay, corta al llegar al objetivo.
   Nunca parte una frase si el audio respira.
4. **Procesa un bloque cada vez** —corte → separación → transcripción →
   traducción → conversión → mezcla—, borra su carpeta y hace `gc.collect()`
   antes del siguiente.
5. **Une** los másters con el demuxer *concat* (`pcm_s24le`, 44,1 kHz estéreo,
   muestra exacta) y deja el resultado en `mixes/final_mix.wav`.
6. **Limpia** los temporales al terminar **y también si falla**; con
   `keep_segments=true` se conservan para depurar.

### Memoria medida

Audio de prueba, motores `mock`/`passthrough`, un vCPU (antes y después):

| Archivo | Enfoque | Tiempo | Pico de RSS |
|---|---|---|---|
| 100 s (3 bloques) | segmentado | **6,4 s** | **368 MB** |
| 200 s (5 bloques) | segmentado | 12,3 s | **368 MB** |
| 100 s (3 bloques) | segmentado, motor DSP | 6,5 s | 369 MB |
| 100 s (3 bloques) | segmentado, F0 neuronal | 230 s | 2 200 MB |

Dos correcciones salieron de medir esto:

- **El pico ya no crece con la duración** (368 MB con 3 y con 5 bloques): es la
  propiedad que buscábamos.
- **Tres servicios importaban torch solo para preguntar si había CUDA**
  (`AudioProcessor`, `TranscriptionService`, `VoiceConversionService`). Eso son
  ~450 MB de RSS antes de procesar nada. Ahora, con motores `mock`/`dsp`, se
  responde `cpu` sin importarlo.
- El extractor de F0 neuronal (CREPE) gastaba **93 s y 2,19 GB por bloque**;
  con el backend DSP no aporta calidad, así que en modo segmentado se usa el
  autocorrelador (`AURASYNC_PIPELINE_F0_METHOD=dsp`).

### Configuración

| Variable | Por defecto | Efecto |
|---|---|---|
| `AURASYNC_PIPELINE_SEGMENT_SECONDS` | `40` | Duración objetivo del bloque |
| `AURASYNC_PIPELINE_SEGMENT_MIN_SECONDS` | `20` | Mínimo (salvo el último bloque) |
| `AURASYNC_PIPELINE_SEGMENT_MAX_SECONDS` | `45` | **Techo real de memoria por etapa** |
| `AURASYNC_PIPELINE_MAX_MEDIA_SECONDS` | `1800` | Duración máxima aceptada (30 min) |
| `AURASYNC_PIPELINE_MAX_SEGMENTS` | `120` | Tope de bloques por trabajo |
| `AURASYNC_PIPELINE_SILENCE_DB` | `-32` | Umbral de silencio para cortar |
| `AURASYNC_PIPELINE_SILENCE_MIN_MS` | `350` | Silencio mínimo para considerarlo pausa |
| `AURASYNC_PIPELINE_KEEP_SEGMENTS` | `false` | Conserva los bloques (depuración) |
| `AURASYNC_PIPELINE_F0_METHOD` | `auto` | `auto` = DSP con motores `dsp`/`mock`, el del servidor con RVC |

Los endpoints por etapas (`/audio/separate`, `/text/translate`,
`/voice/convert`, `/audio/mix`) **siguen intactos**: la app Android actual no
necesita cambios y el control fino sigue disponible para quien lo quiera.

## API

Base: `http://127.0.0.1:8000` · Documentación interactiva: `/docs`

### `GET /ping`

Señal de vida mínima: responde `200` sin tocar motores, disco ni modelos.

```json
{ "status": "ok", "app": "AuraSync API", "version": "0.1.0", "uptime_seconds": 6.99 }
```

Sirve para separar **"no llego al servidor"** de **"el servidor está degradado"**:
la app Android la usa como tercera comprobación de su diagnóstico de conexión
(URL → TCP → `/ping` → `/health`). También en `/api/v1/ping`.

### `GET /health`

```json
{
  "status": "ok",
  "version": "0.1.0",
  "uptime_seconds": 12.4,
  "engine":        { "engine": "demucs", "model": "htdemucs", "device": "cuda", "ready": true, "ffmpeg": true, "ffprobe": true },
  "transcription": { "engine": "whisperx", "model": "large-v3", "device": "cuda", "compute_type": "float16", "align": true, "ready": true },
  "translation":   { "provider": "openai", "target_language": "es-419", "ready": true },
  "voice":         { "engine": "rvc", "device": "cuda:0", "f0_method": "rmvpe", "profiles": 4, "rvc_models": 3, "index_backend": "faiss", "ready": true },
  "mixer":         { "ready": true, "default_target_lufs": -16.0, "limiter": true, "loudness_standard": "ITU-R BS.1770-4" },
  "storage":       { "data_dir": "/tmp/aurasync", "active_jobs": 0, "free_disk_gb": 41.2 }
}
```

`status` es `ok` solo si los **cuatro** motores están operativos; si falta Demucs,
WhisperX, la clave del proveedor de traducción o el backend de conversión de voz,
pasa a `degraded` (el servicio sigue vivo y responde). También disponible en
`/api/v1/health`.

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

### `POST /api/v1/voice/convert` ★ Fase 3

Convierte la pista vocal a la voz de un perfil **sin pasar por texto**: conserva
entonación, ritmo y duración. Acepta `job_id` (recomendado) o `path` dentro de
`AURASYNC_DATA_DIR`. **Ahora devuelve HTTP 202 de inmediato**, no la conversión
síncrona anterior. El análisis de referencia/selección automática y la inferencia
se ejecutan en el worker. Se conserva el `job_id` de entrada; con `path` se crea uno.

```bash
curl -X POST localhost:8000/api/v1/voice/convert \
     -H "Content-Type: application/json" \
     -d '{
           "job_id": "6f1c2a9b…",
           "voice_id": "narrador",
           "pitch_shift": 0,
           "index_rate": 0.75,
           "filter_radius": 3,
           "rms_mix_rate": 0.25,
           "protect": 0.33,
           "f0_method": "rmvpe"
         }'
```

Respuesta de envío (incluye cabeceras `Location: <status_url>` y `Retry-After: 1`):

```json
{
  "job_id": "6f1c2a9b…",
  "status": "queued",
  "progress": 0,
  "stage": "queued",
  "status_url": "/api/v1/jobs/6f1c2a9b…"
}
```

### `GET /api/v1/jobs/{job_id}`

Devuelve `status` (`queued`, `processing`, `completed`, `failed`), `progress`
(0–100 estimado por etapa), `stage`, `created_at` y `updated_at` (UTC ISO 8601).
Durante el proceso `result`, `output_path`, `download_url` y `error` son `null`.
Al completar, `progress=100`, las rutas quedan disponibles y **`result` contiene
el antiguo `ConvertResponse` completo** mostrado abajo. En `failed`, `error`
contiene `code`, `message` y detalles de dominio, sin traceback interno.

```bash
curl -s localhost:8000/api/v1/jobs/"$JOB" | jq '{status, progress, stage, result, error}'
```

Ejemplo del campo `result` cuando el estado es `completed`:

```json
{
  "job_id": "6f1c2a9b…",
  "voice_id": "narrador",
  "engine": "rvc",
  "device": "cuda:0",
  "f0_method": "rmvpe",
  "source_path": "/tmp/aurasync/6f1c…/stems/vocals.wav",
  "output_path": "/tmp/aurasync/6f1c…/converted/vocals_converted.wav",
  "download_url": "/api/v1/voice/jobs/6f1c…/converted",
  "sample_rate": 44100,
  "channels": 1,
  "duration_ms": 63400,
  "processing_seconds": 9.8,
  "realtime_factor": 0.155,
  "pitch_semitones_applied": 0.0,
  "formant_ratio_applied": 1.0,
  "source_f0": { "method": "rmvpe", "median_hz": 118.4, "voiced_ratio": 0.62, "std_hz": 21.7 },
  "target_f0_median_hz": 118.4,
  "segments_processed": 0,
  "max_offset_error_ms": 0.0,
  "params": { "index_rate": 0.75, "filter_radius": 3, "rms_mix_rate": 0.25 },
  "warnings": []
}
```

| Campo | Efecto |
|---|---|
| `pitch_shift` | Semitonos de desplazamiento de tono (−24…+24). |
| `index_rate` | Peso de la búsqueda vectorial en el índice del hablante (0 = solo el modelo, 1 = solo el catálogo). |
| `filter_radius` | Radio del filtro de mediana sobre la curva de F0: quita saltos de octava sin comerse los ataques. |
| `rms_mix_rate` | Mezcla entre la envolvente de volumen original y la del modelo (0 = dinámica del actor de voz). |
| `protect` | Protege consonantes sordas del warping de formantes (0…0.5). |
| `formant_shift` | Mueve los formantes en semitonos, independiente de la F0. |
| `split_by_segment` | Procesa ventana a ventana con *crossfade* (útil para no tocar respiraciones). |

### Trabajos asíncronos y worker

`POST /voice/convert` ya no bloquea la petición: responde **202** y el trabajo se
ejecuta en un pool local. Esta implementación es deliberadamente pequeña:

| Garantía | Comportamiento |
|---|---|
| Un solo worker | `ThreadPoolExecutor(max_workers=1)`: RVC/F0 no comparten pesos mutables ni saturan la GPU. |
| Cola acotada | `AURASYNC_VOICE_JOB_CAPACITY` (16 por defecto, incluye el activo). Al llenarse: `503 job_queue_full`. |
| Un intento por trabajo | Un segundo `POST` con el mismo `job_id` mientras está activo devuelve `409 job_conflict`. |
| Estado durable | `<job>/job_status.json` se escribe con *rename* atómico; sobrevive reinicios. |
| Reinicio abrupto | Los estados `queued`/`processing` se marcan `failed`/`interrupted`; **no se reanuda** trabajo perdido. |
| Fallo de inferencia | Se publica en `error` del job; el 202 ya emitido no cambia. |
| Resultado parcial | Descarga, metadatos y mezcla devuelven `409` hasta `completed`; nunca se sirve un WAV a medias. |
| Apagado | El *lifespan* drena los trabajos aceptados antes de salir. |

**Cómo ejecutar el worker:** no hay proceso aparte. Se inicia con la API y **debe
haber un solo proceso Uvicorn por `AURASYNC_DATA_DIR`** (el `Dockerfile` ya usa
`--workers 1`). Varios workers exigirían un broker y *locks* distribuidos; ese es
el siguiente paso (Fase 6), no una propiedad de este diseño.

```bash
# terminal única: API + worker embebido
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --workers 1

# otra terminal: job completo de principio a fin
python scripts/dubbing_pipeline.py --file entrevista.mp4 --voice narrador
```

El script hace `POST /voice/convert`, consulta `GET /jobs/{job_id}` cada 500 ms y
solo mezcla cuando el estado es `completed`; si es `failed`, imprime el error y
sale con código 1.

### `GET|POST /api/v1/voice/profiles` ★ Fase 3

`GET` lista el catálogo con F0, formantes y bandas de timbre de cada perfil
(`?compare_to=<voice_id>` añade la distancia de timbre). `POST` crea un perfil a
partir de un audio de referencia (clonar por muestra, sin entrenar nada):

```bash
curl -X POST localhost:8000/api/v1/voice/profiles \
     -H "Content-Type: application/json" \
     -d '{"voice_id":"narrador","reference_path":"/tmp/aurasync/muestra.wav","name":"Narrador"}'
```

### `POST /api/v1/audio/mix` ★ Fase 3

Mezcla la voz (convertida si existe) con el instrumental y masteriza.

```bash
curl -X POST localhost:8000/api/v1/audio/mix \
     -H "Content-Type: application/json" \
     -d '{"job_id":"6f1c2a9b…","target_lufs":-16,"ducking_db":4,"output_format":"wav"}'
```

```json
{
  "output_path": "/tmp/aurasync/6f1c…/mixes/final_mix.wav",
  "download_url": "/api/v1/audio/jobs/6f1c…/mix",
  "sample_rate": 44100,
  "channels": 2,
  "duration_ms": 63400,
  "lufs": -16.01,
  "peak_dbfs": -1.0,
  "loudness_gain_db": 2.4,
  "limiter_reduction_db": 1.8,
  "ducking_applied_db": 4.1,
  "vocal":        { "peak_dbfs": -3.1, "rms_dbfs": -18.0, "lufs": -17.6 },
  "instrumental": { "peak_dbfs": -6.2, "rms_dbfs": -21.4, "lufs": -20.1 }
}
```

### `POST /api/v1/pipeline/dub` ★ Doblaje por segmentos

Sube el archivo, planifica los cortes y encola el trabajo completo. Devuelve
**202** con el plan ya calculado (`segments_total`), así que la UI puede mostrar
el número de bloques desde el principio.

```bash
curl -X POST localhost:8000/api/v1/pipeline/dub \
     -F "file=@entrevista.mp4" \
     -F "voice_id=narrador" \
     -F "target_language=es-419" \
     -F "keep_segments=false"
```

| Campo | Tipo | Por defecto | Descripción |
|---|---|---|---|
| `file` | multipart | — | Audio o vídeo (mismas extensiones que `/audio/upload`) |
| `voice_id` | form | `neutro` | Perfil del catálogo; se valida **antes** de subir nada |
| `target_language` | form | `es-419` | Idioma destino de la traducción |
| `keep_segments` | form | `false` | Conserva los bloques intermedios (depuración) |

Respuestas: **415** extensión no soportada · **404** perfil inexistente ·
**413** archivo demasiado grande, largo o con demasiados bloques · **503** cola
llena. El resultado aparece en `GET /api/v1/jobs/{job_id}` con
`segments_total`, `segments_processed`, `peak_memory_mb` y el detalle por bloque
(`lufs`, `peak_dbfs`, `duration_ms`, `words`).

### Endpoints auxiliares

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/api/v1/ping` | Señal de vida barata (sin motores) |
| `GET` | `/api/v1/audio/jobs/{job_id}` | Estado del trabajo y pistas disponibles |
| `GET` | `/api/v1/audio/jobs/{job_id}/stems/{vocals\|instrumental}` | Descarga el WAV |
| `GET` | `/api/v1/audio/jobs/{job_id}/transcript` | Recupera la transcripción guardada |
| `GET` | `/api/v1/jobs/{job_id}` | Estado/progreso del worker y resultado de la conversión |
| `GET` | `/api/v1/voice/jobs/{job_id}/converted` | Descarga la voz clonada (WAV) |
| `GET` | `/api/v1/voice/jobs/{job_id}/conversion` | Parámetros, F0 y sincronía de la conversión |
| `GET` | `/api/v1/audio/jobs/{job_id}/mix` | Descarga el máster final (WAV/MP3) |
| `GET` | `/api/v1/audio/jobs/{job_id}/mix/metadata` | Métricas de la mezcla (LUFS, pico, ducking) |
| `POST` | `/api/v1/pipeline/dub` | Doblaje completo por segmentos (202 + `segments_total`) |
| `DELETE` | `/api/v1/audio/jobs/{job_id}` | Borra el trabajo y sus archivos |

### Errores

```json
{ "error": { "code": "job_not_found", "message": "El trabajo no existe o expiró.", "details": { "job_id": "…" } } }
```

| HTTP | `code` | Cuándo |
|---|---|---|
| 400 | `invalid_payload` | Archivo vacío o ruta de referencia inválida |
| 403 | `forbidden_path` | `path` fuera de `AURASYNC_DATA_DIR` |
| 404 | `job_not_found` / `transcript_not_found` / `voice_not_found` | Trabajo, pista, transcripción o perfil inexistente |
| 409 | `job_conflict` | Conversión activa, resultado aún no completado o borrado de un job activo |
| 413 | `payload_too_large` | Supera `AURASYNC_MAX_UPLOAD_SIZE_MB` |
| 415 | `unsupported_media_type` | Extensión no permitida |
| 422 | `audio_processing_failed` / `transcription_failed` / `voice_conversion_failed` / `mixing_failed` / `validation_error` | Fallo de FFmpeg, Demucs, WhisperX, conversión, mezcla o contrato inválido |
| 502 | `translation_failed` | Fallo del proveedor de traducción |
| 503 | `engine_unavailable` / `job_queue_full` | Falta un motor o la cola local está llena/apagándose |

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

## Conversión de voz

El objetivo no es leer un texto con un TTS, sino **imitar la voz de otra persona
diciendo lo que ya se grabó**. Eso conserva la interpretación: pausas, énfasis,
risas, respiración. Es la diferencia entre un doblaje que se cree y uno que suena
a GPS.

### Backends

| Backend | Qué hace | Requiere |
|---|---|---|
| `rvc` | Red neuronal *Retrieval-based Voice Conversion*: convierte el timbre manteniendo el contenido lingüístico | `requirements-rvc.txt` + `.pth` por perfil (+ `.index` opcional) |
| `dsp` | Conversión por procesado de señal: *pitch shift* con vocoder de fase, warping de formantes por cepstrum y EQ de largo plazo hacia el vector de timbre | Solo `librosa`/`scipy` (siempre disponible) |
| `mock` | Copia identidad | Nada (CI) |

`AURASYNC_VOICE_ENGINE=auto` (default) usa `rvc` si el runtime y el checkpoint
existen y, si no, cae a `dsp` añadiendo un aviso en la respuesta. Con
`AURASYNC_RVC_FALLBACK_TO_DSP=false` devuelve `503` en su lugar.

### Conectar RVC real

El adaptador vive en `backend/app/services/rvc_voice_engine.py`
(`RvcVoiceEngine`, `engine="rvc"`). El servicio conserva la misma interfaz
`convert()` y delega en él; no hay rutas paralelas ni *mock* disfrazado:

1. Crea un entorno **Python 3.9/3.10** (fairseq no soporta 3.11+) e instala
   `requirements-rvc.txt`.
2. Coloca `models/voices/<perfil>.pth` y, opcionalmente, `<perfil>.index`, y
   declara ambos en `models/voices/voices.json`.
3. Arranca con `AURASYNC_VOICE_ENGINE=rvc` (o `auto`) y comprueba
   `GET /health → voice.engine == "rvc"` y `rvc_models > 0`.
4. Envía `pitch_shift`, `index_rate`, `filter_radius` y `rms_mix_rate`; el
   adaptador los traduce a `f0up_key`, `index_rate`, `filter_radius` y
   `rms_mix_rate` del runtime, carga el `.pth` con su `.index`, infiere sobre un
   WAV temporal y libera el modelo en `finally`.

La frontera es por archivos (`infer_file`) precisamente para poder sustituir
`rvc-python` por un servicio de inferencia externo sin tocar el pipeline. Si
falta el runtime **o el checkpoint del perfil elegido**, el servicio degrada a
`dsp` con un aviso explícito; `engine="rvc"` + `AURASYNC_RVC_FALLBACK_TO_DSP=false`
falla con `503/422` en lugar de fingir una conversión neuronal.

> **Por qué existe el backend DSP.** `fairseq` —dependencia de RVC— no publica
> wheels para Python 3.11+ ni convive con `numpy≥2`. Sin un camino alternativo, el
> endpoint sería inutilizable en la mayoría de entornos. El backend DSP no suena
> como una red neuronal, pero produce una conversión real (medible: mueve la F0 y
> el espectro) y mantiene el contrato y la sincronía idénticos.

### Curva de tono (F0)

| Método | Motor | Precisión | Disponibilidad |
|---|---|---|---|
| `rmvpe` | Red neuronal (la de RVC) | Muy alta, también en voz susurrada | `rmvpe` + `rmvpe.pt` |
| `crepe` | Red neuronal CREPE *full* | Alta, robusta en voz cantada | `torchcrepe` |
| `pyin` | Probabilístico con HMM | Buena en habla limpia | `librosa` |
| `dsp` | YIN (diferencia normalizada acumulada) | Justa en voz limpia; falla con ruido o banda telefónica | `numpy` |

`auto` degrada en ese orden y el método **realmente usado** se devuelve en
`f0_method` (la API nunca miente sobre lo que ejecutó). La curva se muestrea a
10 ms y se suaviza con un filtro de mediana de radio `filter_radius`, que elimina
saltos de octava sin comerse los ataques de consonante.

> `dsp` existe para que el pipeline funcione sin dependencias, no para producción:
> YIN necesita periodicidad clara y en audio telefónico o con música residual
> puede equivocarse de octava. Si la pista tiene menos de un 30 % de tramas
> sonoras, el servicio **omite** el ajuste automático de F0 al perfil (y lo avisa)
> en lugar de aplicar un desplazamiento calculado sobre una mediana dudosa.

### Sincronía con el doblaje

La conversión **no cambia la duración**: la salida se ajusta al número exacto de
muestras de la entrada. Además, si se envían segmentos (o `use_transcript=true`
para tomarlos del `transcript.json` de la Fase 2), se mide el desfase real por
segmento correlacionando envolventes de energía a 10 ms en una ventana de ±150 ms
y se devuelve en `max_offset_error_ms`. Un valor distinto de 0 indica que algo
estiró el audio: es la comprobación que evita desincronizaciones en el montaje.

### Perfiles de voz

```
models/voices/
├── voices.json          # manifiesto (recomendado en producción)
├── narrador.pth         # checkpoint RVC
├── narrador.index       # índice FAISS del hablante (opcional)
├── narrador.profile.json# análisis cacheado (F0, formantes, timbre)
└── referencia.wav       # audio de referencia (opcional)
```

```json
{
  "voices": [
    {
      "id": "narrador",
      "name": "Narrador ES",
      "description": "Voz masculina, tono medio",
      "model": "narrador.pth",
      "index": "narrador.index",
      "reference": "referencia.wav"
    }
  ]
}
```

Sin manifiesto, cualquier `.pth` del directorio se registra por su nombre. Y con
`POST /voice/profiles` (o `reference_path` en la conversión) se crea un perfil
analizando una muestra: F0 mediana, formantes por LPC y vector LTAS de 40 bandas.
Ese vector es el que indexa el catálogo (`faiss` si está instalado, `numpy` si no)
para que `voice_id="auto"` elija el timbre más parecido al de origen.

---

## Mezcla y masterización

Cadena aplicada por `POST /audio/mix`:

| Etapa | Procesado | Por qué |
|---|---|---|
| 1. Voz | Paso alto 80 Hz, de-esser 4-9 kHz, presencia +1,5 dB @3 kHz, aire +1 dB @10 kHz | Quita retumbe y sala; las sibilantes del español latino son duras |
| 2. Fondo | Paso alto 30 Hz, nivelación a −20 dBFS RMS | Elimina rumble sin adelgazar la música |
| 3. Ducking | `sidechaincompress` de FFmpeg: −4 dB de media en el fondo (ataque 25 ms, liberación 320 ms, tope 6 dB) | El diálogo se entiende y la música vuelve sola en las pausas |
| 4. Suma | Voz a −18 dBFS RMS + fondo, con ganancias de equilibrio | Niveles predecibles sea cual sea el origen |
| 5. Sonoridad | Normalización a `target_lufs` (ITU-R BS.1770-4, con puertas) | El pico no mide lo que se percibe |
| 6. Limitador | Techo `ceiling_dbfs`, *lookahead* 5 ms, liberación 80 ms | Que ningún transitorio sature al codificar AAC/MP3 |

Los filtros de ecualización son biquads RBJ aplicados en fase cero
(`sosfiltfilt`); el de-esser, el ducking y el limitador son causales a propósito,
porque deben comportarse como un compresor real y no como un filtro ideal.

La medición de sonoridad implementa la norma completa —K-weighting derivado por
transformada bilineal para la frecuencia de trabajo, bloques de 400 ms al 75 % de
solape, puerta absoluta a −70 LUFS y relativa a −10 LU— en lugar de una
aproximación RMS: así el número es comparable con lo que reportan las plataformas.
Un seno de 1 kHz a −20 dBFS mide −23,0 LUFS, que es el valor de referencia.

---

## CI/CD y Releases

Dos workflows independientes en `.github/workflows/`. **Ninguno descarga pesos de
IA**: el backend se prueba con motores sintéticos y la app se compila contra el
SDK público, así que una ejecución completa ronda los **5-10 minutos**.

| Workflow | Se dispara con | Qué hace |
|---|---|---|
| [`backend-ci.yml`](.github/workflows/backend-ci.yml) | push/PR a `main` y `develop` que toquen `backend/`, `scripts/`, dependencias o el propio workflow; manual | `ruff` → `pytest` con cobertura → E2E real contra Uvicorn → imagen Docker (solo `main`) |
| [`android-release.yml`](.github/workflows/android-release.yml) | push a `main`, tags `v*`, manual y PR que toque `android/` | `lintDebug` → `testDebugUnitTest` → APK → artefacto → **GitHub Release** |

### Versiones de actions y runtime

Todas las actions están en la major que corre sobre **Node.js 24** (Node 20 ya
está retirado del runner y provoca el aviso *"Node.js 20 is deprecated"*):

| Action | Versión | Runtime |
|---|---|---|
| `actions/checkout` | `v7` | `node24` |
| `actions/setup-python` | `v7` | `node24` |
| `actions/setup-java` | `v6` | `node24` |
| `actions/upload-artifact` | `v7` | `node24` |
| `gradle/actions/setup-gradle` | `v5` | `node24` |
| `softprops/action-gh-release` | `v3` | `node24` |
| `docker/setup-buildx-action` | `v4` | `node24` |
| `docker/build-push-action` | `v7` | `node24` |

`setup-gradle` se queda deliberadamente en `v5`: la `v6` mueve la caché a
`gradle-actions-caching`, un componente con términos de uso propios que no
aporta nada a este proyecto.

**Concurrencia.** Un grupo por workflow y rama
(`<workflow>-<ref>`). En `pull_request` se cancela el run anterior (feedback
rápido); en `push` a `main`/tags **no** se cancela, porque un run cortado a mitad
de `action-gh-release` puede dejar assets incompletos en la release `latest`.
GitHub encola el nuevo run y descarta el pendiente anterior, así que nunca hay dos
ejecuciones simultáneas sobre la misma rama.

Ambos workflows se validan con [`actionlint`](https://github.com/rhysd/actionlint)
(y `shellcheck` sobre los bloques `run`) antes de subir cambios:

```bash
actionlint -shellcheck=shellcheck .github/workflows/*.yml
```

### Backend CI

```
lint ──┬──▶ tests ──▶ docker (solo main / manual)
       └──▶ e2e
```

| Job | Contenido |
|---|---|
| **lint** | `ruff check .` y `ruff format --check .` |
| **tests** | Los **270 tests** con `--cov` y JUnit XML: API de audio, transcripción/traducción, cola asíncrona (`202`, `queued`/`processing`/`completed`/`failed`, 409/503), conversión y mezcla |
| **e2e** | Arranca `uvicorn --workers 1` con motores `mock`, genera un tono y ejecuta `scripts/dubbing_pipeline.py`: subida → separación → transcripción → traducción → `POST /voice/convert` (202) → polling de `GET /jobs/{job_id}` → mezcla. Verifica que los cuatro WAV existan y sube la salida como artefacto |
| **docker** | `docker build` sin push, solo en `main` o manual: la imagen descarga torch (~800 MB) y no debe penalizar cada PR |

La velocidad viene de `requirements-ci.txt`: sin torch, sin demucs y sin
whisperx. El código los importa de forma diferida, así que la suite corre igual.
El job `tests` incluye una **guarda** que falla si `torch` aparece en el runner,
para que nadie convierta el CI en una descarga de 10 minutos sin darse cuenta.

### Android: APK y GitHub Releases

El workflow compila con **JDK 17 (temurin)**, instala `platforms;android-34` y
`build-tools;34.0.0`, da permiso de ejecución a `./gradlew`, cachea Gradle y
publica el APK con [`softprops/action-gh-release`](https://github.com/softprops/action-gh-release)
(`permissions: contents: write`).

| Evento | `versionName` | Etiqueta | Release |
|---|---|---|---|
| push a `main` | `0.0.0-main.<run>` | `latest` | *prerelease* que se **actualiza** en cada push |
| tag `v1.2.0` | `1.2.0` | `v1.2.0` | release estable, marcada como *latest* |
| manual con `version=1.3.0` | `1.3.0` | `v1.3.0` | release estable |
| manual sin versión | `0.0.0-main.<run>` | `latest` | *prerelease* |
| pull request | `0.0.0-main.<run>` | — | solo artefacto, sin release |

El APK se publica siempre como **`AuraSync.apk`** (más una copia con la versión y
un `SHA256SUMS.txt`). El enlace estable para descargar la última compilación es:

```
https://github.com/samcordero33-ai/AuraSync/releases/download/latest/AuraSync.apk
```

**Firma.** Sin keystore, el workflow publica el APK de **debug**: está firmado con
la clave de desarrollo y se instala en cualquier teléfono (su `applicationId` es
`com.aurasync.app.debug`). Para distribuir el build ofuscado y firmado de verdad,
basta con definir cuatro secretos en *Settings → Secrets and variables → Actions*:

| Secreto | Contenido |
|---|---|
| `ANDROID_KEYSTORE_BASE64` | `base64 -w0 release.jks` |
| `ANDROID_KEYSTORE_PASSWORD` | contraseña del keystore |
| `ANDROID_KEY_ALIAS` | alias de la clave (p. ej. `aurasync`) |
| `ANDROID_KEY_PASSWORD` | contraseña de la clave |

```bash
keytool -genkeypair -v -keystore release.jks -alias aurasync \
        -keyalg RSA -keysize 2048 -validity 10000
base64 -w0 release.jks   # pegar en ANDROID_KEYSTORE_BASE64
```

`release.jks` **nunca** se commitea: `android/.gitignore` excluye `*.keystore`, y el
workflow lo decodifica en `$RUNNER_TEMP` y lo borra con el runner.

### Publicar una versión

```bash
git tag -a v1.0.0 -m "AuraSync 1.0.0"
git push origin v1.0.0
```

Eso dispara `android-release.yml`, que compila, firma (si hay secretos), adjunta
`AuraSync.apk` a la release `v1.0.0` y deja el artefacto descargable también desde
la pestaña *Actions*. Para una compilación suelta: *Actions → Android Release →
Run workflow*.

### Instalar el APK

1. Descarga `AuraSync.apk` desde [Releases](https://github.com/samcordero33-ai/AuraSync/releases/latest).
2. Acepta la instalación desde orígenes desconocidos cuando Android la pregunte.
3. Abre **Ajustes** y escribe la URL del backend, p. ej. `http://192.168.1.20:8000/api/v1/`
   (en el emulador, `http://10.0.2.2:8000/api/v1/`).
4. **Guardar y probar** debe responder `status: ok`. La app usa HTTP en claro solo
   para redes locales (`network_security_config.xml`); para un dominio público,
   sirve el backend por HTTPS.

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
| `AURASYNC_VOICE_JOB_CAPACITY` | `16` | Trabajos activos + pendientes del worker local |
| `AURASYNC_VOICE_ENGINE` | `auto` | `auto` \| `rvc` \| `dsp` \| `mock` |
| `AURASYNC_VOICE_MODELS_DIR` | `models/voices` | Catálogo de perfiles de voz |
| `AURASYNC_VOICE_SAMPLE_RATE` | `44100` | Frecuencia de trabajo de la conversión |
| `AURASYNC_RVC_DEVICE` | `auto` | `auto` \| `cpu` \| `cuda:0` \| `mps` |
| `AURASYNC_RVC_F0_METHOD` | `rmvpe` | `rmvpe` \| `crepe` \| `pyin` \| `dsp` \| `auto` |
| `AURASYNC_RMVPE_MODEL` | *(vacío)* | Ruta al checkpoint `rmvpe.pt` |
| `AURASYNC_RVC_INDEX_RATE` | `0.75` | Peso de la búsqueda vectorial (0-1) |
| `AURASYNC_RVC_FILTER_RADIUS` | `3` | Filtro de mediana sobre la curva de F0 (0-7) |
| `AURASYNC_RVC_RMS_MIX_RATE` | `0.25` | Mezcla de envolvente original vs. modelo |
| `AURASYNC_RVC_PROTECT` | `0.33` | Protección de consonantes sordas |
| `AURASYNC_RVC_FALLBACK_TO_DSP` | `true` | Degradar a DSP si falta el runtime de RVC |
| `AURASYNC_VOICE_MAX_MATCH_SEMITONES` | `6` | Límite del ajuste automático de F0 al perfil |
| `AURASYNC_VOICE_SEGMENT_PAD_MS` / `_CROSSFADE_MS` | `120` / `30` | Contexto y fundido al procesar por segmentos |
| `AURASYNC_MIX_SAMPLE_RATE` | `44100` | Frecuencia del máster |
| `AURASYNC_MIX_TARGET_LUFS` | `-16` | Sonoridad objetivo (−14 para vídeo, −16 para podcast) |
| `AURASYNC_MIX_CEILING_DBFS` | `-1` | Techo de pico |
| `AURASYNC_MIX_VOCAL_GAIN_DB` / `_INSTRUMENTAL_GAIN_DB` | `0` / `-3` | Equilibrio voz/fondo |
| `AURASYNC_MIX_DUCKING_DB` | `4` | Reducción del fondo cuando hay voz (3–5 dB: se aparta, no se silencia) |
| `AURASYNC_MIX_DUCKING_ATTACK_MS` / `_RELEASE_MS` | `25` / `320` | Ataque rápido y liberación suave del ducking |
| `AURASYNC_MIX_DUCKING_MAX_DB` | `6` | Tope duro: el fondo nunca baja más de esto |
| `AURASYNC_MIX_DUCKING_ENGINE` | `ffmpeg` | `ffmpeg` (`sidechaincompress`) \| `envelope` (NumPy) |
| `AURASYNC_MIX_VOCAL_HIGHPASS_HZ` / `_INSTRUMENTAL_HIGHPASS_HZ` | `80` / `30` | Paso alto por pista |
| `AURASYNC_MIX_PRESENCE_DB` / `_AIR_DB` | `1.5` / `1.0` | Realces de presencia y aire |
| `AURASYNC_MIX_DEESSER` | `true` | Control de sibilantes |
| `AURASYNC_MIX_OUTPUT_FORMAT` | `wav` | `wav` (máster) \| `mp3` (revisión) |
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

**Conversión de voz**

| Backend | Similitud de timbre | Velocidad (CPU) | Uso |
|---|---|---|---|
| `rvc` (GPU) | Muy alta | ~0,15× tiempo real | Producción |
| `rvc` (CPU) | Muy alta | ~1-2× tiempo real | Pruebas sin GPU |
| `dsp` | Media (F0, formantes y EQ espectral) | ~0,2× tiempo real tras el primer uso | Desarrollo, CI, entornos sin `fairseq` |

El primer uso de `dsp` incluye la carga perezosa de `librosa` (≈ 1,8 s); después
el coste real del procesado es de ~0,6 s por cada 3 s de audio.

**Mezcla**

La sonoridad se mide con la norma completa, así que `-16 LUFS` aquí es el mismo
`-16 LUFS` que reporta cualquier verificador. Referencias habituales: −14 LUFS
(YouTube/Spotify), −16 LUFS (podcast estéreo), −23 LUFS (EBU R128 broadcast).

---

## Tests

```bash
pip install -r requirements-ci.txt
pytest --cov=backend --cov-report=term-missing
```

- **270 tests** (~90 s, 88 % de cobertura) sin torch, sin WhisperX y sin pesos de
  RVC: motores `mock`/`dsp`, audio sintético generado en el propio test y
  proveedor de traducción `passthrough`.
- Cubren: API de audio, transcripción, traducción, conversión de voz y mezcla por
  HTTP; normalización léxica y encaje temporal; interpolación y monotonía de
  marcas; extracción de F0 y suavizado; formantes, timbre y warping espectral;
  catálogo de perfiles e índice vectorial (con respaldo numpy); adaptador de RVC
  con un runtime simulado (mapeo de parámetros, liberación y fallos); cola local
  (202 inmediato, `queued`/`processing`/`completed`/`failed`, 409/503, reinicio y
  estados corruptos); preservación de duración y desfase por segmento; sonoridad
  LUFS, limitador y ducking; rechazo de *path traversal*; y estado de `/health`.
- CI: `.github/workflows/backend-ci.yml` ejecuta `ruff check`, `ruff format --check`,
  `pytest` con cobertura y un E2E real contra Uvicorn (subida → separación →
  transcripción → traducción → `202` → polling → mezcla) en cada push/PR a `main`
  y `develop`. La app Android aporta **49 tests JVM** que corre
  `.github/workflows/android-release.yml`.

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

## Despliegue en la nube

Para usar la app fuera de la red local hace falta una URL HTTPS pública. El
despliegue vive en [`deploy/`](deploy/README.md):

| Archivo | Para qué |
|---|---|
| [`deploy/render/Dockerfile`](deploy/render/Dockerfile) | Imagen ligera (1,1 GB, sin torch) que escucha en `$PORT` y arranca con motores `mock`/`dsp` |
| [`requirements-render.txt`](requirements-render.txt) | Dependencias mínimas para servir la API y procesar audio |
| [`deploy/README.md`](deploy/README.md) | Blueprint de Render, variables del contenedor y túnel de pruebas |

El servicio corre en **Render** (runtime docker, plan free): se duerme tras
15 min sin tráfico y tarda ~30 s en el primer arranque.

Verificado en local con Docker sobre esta imagen: arranca en `$PORT`, responde
`/api/v1/ping` y completa el pipeline entero (subida → `job_id` →
`mixes/final_mix.wav`) sin descargar pesos. Con motores `mock`/`dsp`: un clip de
3 s tarda 0,35 s; 10 min de audio se parten en 15 segmentos y salen en 42 s
(RTF 0,07) con un pico de 430 MB, así que cabe en los 512 MB del plan free.

---

## Roadmap

- [x] **Fase 1** — Estructura del repo, API de archivos, separación de pistas (Demucs), CI.
- [x] **Fase 2** — Transcripción con marcas por palabra (WhisperX) y traducción adaptada al español latino.
- [x] **Fase 3** — Conversión de voz Speech-to-Speech (RVC + F0) y mezcla/masterización final.
- [x] **Fase 4** — App Android nativa (Kotlin + Compose) con cliente de la API asíncrona.
- [x] **Fase 5** — CI/CD: `backend-ci.yml` (lint + tests + E2E) y `android-release.yml` (APK en GitHub Releases).
- [ ] **Fase 6** — Cola distribuida (Celery + Redis) con progreso por WebSocket y caché por `sha256`.
- [ ] **Fase 7** — *Re-doblaje* con TTS: sintetizar el texto traducido y sustituir la voz por segmento.
- [ ] **Fase 8** — Exportación SRT/VTT, autenticación, cuotas y almacenamiento S3.

---

## Licencia

MIT — ver [LICENSE](LICENSE).
