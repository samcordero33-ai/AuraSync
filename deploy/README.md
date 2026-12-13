# Despliegue del backend

La app Android solo necesita una URL HTTPS que exponga `/api/v1/`. El servicio
se publica en **Render** (runtime docker, plan free) con la imagen ligera de
[`deploy/render/Dockerfile`](render/Dockerfile).

## Render

Render ofrece web services Docker gratuitos (se duermen tras 15 min sin tráfico;
el primer arranque tras dormir tarda ~30 s). Pasos:

1. **New → Blueprint**, conecta el repo `samcordero33-ai/AuraSync`.
2. Pega esto en un `render.yaml` en la raíz del repo:

```yaml
services:
  - type: web
    name: aurasync-api
    runtime: docker
    plan: free
    dockerfilePath: ./deploy/render/Dockerfile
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

La imagen escucha en `$PORT` (Render lo inyecta; por defecto 8000), instala solo
las dependencias de [`requirements-render.txt`](../requirements-render.txt) —sin
torch, ~1,1 GB de imagen— y arranca con motores deterministas, así que el flujo
completo responde sin descargar pesos.

Presupuesto de memoria (medido con `--memory=512m`, el límite del plan free):
10 min de audio → 15 segmentos, 42 s de proceso y **pico de 430 MB**, sin OOM.
El pico depende del tamaño del bloque (40 s), no de la duración del archivo, así
que subir el límite de subida no lo empeora; bajar `AURASYNC_PIPELINE_SEGMENT_SECONDS`
lo reduce.

## Túnel temporal (solo pruebas)

Mientras no haya host definitivo, `cloudflared` publica el contenedor local sin
cuenta ni tarjeta:

```bash
docker build -f deploy/render/Dockerfile -t aurasync-api:test .
docker run -d --name aurasync -p 8000:8000 aurasync-api:test
cloudflared tunnel --url http://127.0.0.1:8000
```

Devuelve un `https://<palabras>.trycloudflare.com` válido mientras el proceso
siga vivo. **No sirve para producción**: si el contenedor o el túnel se caen, la
URL muere y hay que generar otra.

## Variables del contenedor

| Variable | Valor en Render | Efecto |
|---|---|---|
| `AURASYNC_ENGINE` | `mock` | Pistas sintéticas (sin torch) |
| `AURASYNC_TRANSCRIPTION_ENGINE` | `mock` | Transcripción sintética |
| `AURASYNC_TRANSLATION_PROVIDER` | `passthrough` | Copia el texto, sin API externa |
| `AURASYNC_VOICE_ENGINE` | `dsp` | Conversión real por procesado de señal |
| `AURASYNC_MAX_UPLOAD_SIZE_MB` | `100` | Límite de subida |
| `AURASYNC_JOB_TTL_HOURS` | `2` | Los jobs se borran solos |

Para motores reales hace falta torch (~2 GB) y, en la práctica, GPU: cambia
`requirements-render.txt` por `requirements.txt` y el `Dockerfile` por el de la
raíz del repo, pon `AURASYNC_ENGINE=demucs`, `AURASYNC_TRANSCRIPTION_ENGINE=whisperx`
y sube el servicio a un plan con más memoria o GPU.
