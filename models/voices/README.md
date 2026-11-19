# Catálogo de perfiles de voz

Este directorio es el que lee `AURASYNC_VOICE_MODELS_DIR` (por defecto
`models/voices`). Su contenido **no se versiona** (ver `.gitignore`): los pesos de
RVC pesan cientos de MB y los audios de referencia suelen tener licencia propia.

## Estructura esperada

```
models/voices/
├── voices.json           # manifiesto (opcional pero recomendado)
├── <id>.pth              # checkpoint RVC del hablante
├── <id>.index            # índice FAISS de features (opcional, mejora la similitud)
├── <id>.profile.json     # análisis acústico cacheado (lo genera la API)
└── <id>_referencia.wav   # audio de referencia para el backend DSP
```

## Manifiesto

```json
{
  "voices": [
    {
      "id": "narrador",
      "name": "Narrador ES",
      "description": "Voz masculina, tono medio, registro neutro",
      "model": "narrador.pth",
      "index": "narrador.index",
      "reference": "narrador_referencia.wav",
      "sample_rate": 44100
    }
  ]
}
```

Las rutas relativas se resuelven contra este mismo directorio. Si no hay
manifiesto, cualquier `.pth` se registra automáticamente usando su nombre como
`voice_id`.

## Sin checkpoint

`POST /api/v1/voice/profiles` analiza un audio de referencia (F0, formantes por
LPC y vector LTAS de 40 bandas) y guarda el resultado en `<id>.profile.json`. Ese
perfil funciona con el backend `dsp` sin necesidad de pesos neuronales.
