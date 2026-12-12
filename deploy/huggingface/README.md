---
title: AuraSync API
emoji: 🎙️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Doblaje al español con jobs asíncronos
---

# AuraSync API

Backend FastAPI de **AuraSync**, la app Android para doblar vídeos al español
manteniendo el timbre del hablante.

- Documentación interactiva: [`/docs`](https://huggingface.co/spaces)
- Señal de vida barata: [`/api/v1/ping`](/api/v1/ping)
- Estado de motores: [`/api/v1/health`](/api/v1/health)
- Perfiles de voz: [`/api/v1/voice/profiles`](/api/v1/voice/profiles)

## Modo de esta imagen

El Space corre en **cpu-basic**, así que arranca con motores deterministas para
que el flujo completo responda sin descargar pesos:

| Etapa | Motor en este Space | Cómo activar el real |
|---|---|---|
| Separación | `mock` (pistas sintéticas) | `AURASYNC_ENGINE=demucs` + torch (GPU recomendada) |
| Transcripción | `mock` | `AURASYNC_TRANSCRIPTION_ENGINE=whisperx` |
| Traducción | `passthrough` | `AURASYNC_TRANSLATION_PROVIDER=openai` + `AURASYNC_OPENAI_API_KEY` |
| Conversión de voz | `dsp` (procesado de señal real) | `AURASYNC_VOICE_ENGINE=rvc` + `.pth/.index` en `models/voices` |

La **mezcla y masterización sí son reales** (LUFS, limitador, de-esser): el WAV
de salida se genera de verdad, con la voz procesada por DSP.

## Endpoints

```
GET  /api/v1/ping
GET  /api/v1/health
GET  /api/v1/voice/profiles
POST /api/v1/pipeline/dub            (multipart: file, voice_id) → 202
GET  /api/v1/jobs/{job_id}           → queued|processing|completed|failed
GET  /api/v1/audio/jobs/{job_id}/mix → máster final
POST /api/v1/audio/jobs              (multipart: file)
POST /api/v1/voice/convert           → 202 {job_id}
```

`/pipeline/dub` es la ruta recomendada aquí: procesa el audio en bloques de
30-45 s y libera cada uno antes del siguiente, así que el pico de memoria no
depende de la duración (medido: 368 MB con 3 y con 5 bloques, frente a 2,2 GB
del pipeline monolítico). El progreso nombra el bloque: `segmento 2/3 · mezclando`.

## Uso desde la app Android

En **Ajustes → Servidor** escribe:

```
https://<usuario>-<space>.hf.space/api/v1/
```

El espacio de disco es efímero: los trabajos se borran al reiniciar el
contenedor (TTL de 2 h mientras esté vivo).
