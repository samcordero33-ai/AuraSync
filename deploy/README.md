# Despliegue del backend

La app Android solo necesita una URL HTTPS que exponga `/api/v1/`. Hay dos
caminos probados; ambos usan la **misma imagen** (`deploy/huggingface/Dockerfile`).

## Estado de Hugging Face (2026-12)

| Intento | Respuesta |
|---|---|
| `POST /api/repos/create` · `sdk: docker` · `cpu-basic` | **HTTP 402** · *"hosting Gradio and Docker Spaces on free cpu-basic requires a PRO subscription"* |
| `POST /api/repos/create` · `sdk: gradio` · `cpu-basic` | **HTTP 402** · mismo mensaje |

El token es válido (auth OK, permisos de escritura), pero la cuenta no tiene
PRO: Hugging Face ya no da cómputo gratis a cuentas nuevas, solo Spaces
**estáticos** (que no ejecutan Python). Con PRO activo basta:

```bash
export HF_TOKEN=hf_...            # solo en el entorno, nunca en un archivo
python scripts/deploy_hf_space.py --repo Samael-00/AuraSync
```

El script crea el Space, sube `backend/`, `models/`, `requirements-space.txt`,
`Dockerfile` y `README.md` (310 KB, 44 archivos), espera el build y devuelve:

```
URL del Space  : https://huggingface.co/spaces/Samael-00/AuraSync
API para la app: https://samael-00-aurasync.hf.space/api/v1/
```

## Alternativa sin coste: Render

Render sí ofrece web services Docker gratuitos (se duermen tras 15 min sin
tráfico; el primer arranque tras dormir tarda ~30 s). Pasos:

1. **New → Blueprint**, conecta el repo `samcordero33-ai/AuraSync`.
2. Pega esto en un `render.yaml` en la raíz del repo:

```yaml
services:
  - type: web
    name: aurasync-api
    runtime: docker
    plan: free
    dockerfilePath: ./deploy/huggingface/Dockerfile
    dockerContext: .
    healthCheckPath: /api/v1/ping
    envVars:
      - key: AURASYNC_ENGINE
        value: mock
      - key: AURASYNC_TRANSCRIPTION_ENGINE
        value: mock
      - key: AURASYNC_TRANSLATION_PROVIDER
        value: passthrough
      - key: AURASYNC_VOICE_ENGINE
        value: dsp
```

3. La URL queda como `https://aurasync-api.onrender.com/api/v1/`.

## Túnel temporal (solo pruebas)

Mientras no haya host definitivo, `cloudflared` publica el contenedor local sin
cuenta ni tarjeta:

```bash
docker run -d --name aurasync -p 7860:7860 --user 1000 aurasync-space:test
cloudflared tunnel --url http://127.0.0.1:7860
```

Devuelve un `https://<palabras>.trycloudflare.com` válido mientras el proceso
siga vivo. **No sirve para producción**: si el contenedor o el túnel se caen, la
URL muere y hay que generar otra.

## Variables del contenedor

| Variable | Valor en el Space | Efecto |
|---|---|---|
| `AURASYNC_ENGINE` | `mock` | Pistas sintéticas (sin torch) |
| `AURASYNC_TRANSCRIPTION_ENGINE` | `mock` | Transcripción sintética |
| `AURASYNC_TRANSLATION_PROVIDER` | `passthrough` | Copia el texto, sin API externa |
| `AURASYNC_VOICE_ENGINE` | `dsp` | Conversión real por procesado de señal |
| `AURASYNC_MAX_UPLOAD_SIZE_MB` | `100` | Límite de subida en el Space |
| `AURASYNC_JOB_TTL_HOURS` | `2` | Los jobs se borran solos |

Para motores reales hace falta torch (~2 GB) y, en la práctica, GPU: cambia
`requirements-space.txt` por `requirements.txt`, pon `AURASYNC_ENGINE=demucs`,
`AURASYNC_TRANSCRIPTION_ENGINE=whisperx` y sube el Space a hardware `cpu-upgrade`
o `t4-small`.
