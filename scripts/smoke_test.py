#!/usr/bin/env python3
"""Prueba de humo *end-to-end* contra un servidor AuraSync en ejecución.

Uso típico::

    # 1) arranca el backend
    uvicorn backend.app.main:app --port 8000

    # 2) en otra terminal
    python scripts/smoke_test.py --file /ruta/video.mp4

    # o con un tono sintético (sin necesitar archivos de audio)
    python scripts/smoke_test.py

    # pipeline completo de la Fase 2 (separación → transcripción → traducción)
    python scripts/smoke_test.py --file entrevista.mp4 --transcribe

El script verifica: salud → subida → separación → descarga de pistas y, con
``--transcribe``, transcripción con marcas por palabra y traducción al español.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import struct
import sys
import time
import wave
from pathlib import Path

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:8000"


def generate_tone(seconds: float = 3.0, rate: int = 44_100) -> bytes:
    """Genera un WAV de prueba (acorde simple) en memoria."""
    frames = bytearray()
    for index in range(int(seconds * rate)):
        value = sum(math.sin(2 * math.pi * freq * index / rate) for freq in (220.0, 330.0, 440.0))
        frames += struct.pack("<h", int(4_000 * value))

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(bytes(frames))
    return buffer.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke test de AuraSync")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="URL del backend")
    parser.add_argument("--file", type=Path, help="Audio/vídeo a procesar (opcional)")
    parser.add_argument("--output-dir", type=Path, default=Path("smoke-output"))
    parser.add_argument("--model", default=None, help="Modelo Demucs (p. ej. htdemucs_ft)")
    parser.add_argument(
        "--timeout", type=float, default=1800.0, help="Timeout de la separación (s)"
    )
    parser.add_argument(
        "--transcribe",
        action="store_true",
        help="Encadena también transcripción (WhisperX) y traducción al español",
    )
    args = parser.parse_args()

    if args.file:
        if not args.file.is_file():
            print(f"✗ No existe el archivo: {args.file}", file=sys.stderr)
            return 2
        content = args.file.read_bytes()
        filename = args.file.name
    else:
        content = generate_tone()
        filename = "tono_sintetico.wav"
        print("· No se indicó --file: se usará un tono sintético de 3 s")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    with httpx.Client(base_url=args.base_url, timeout=args.timeout) as client:
        # 1) Salud ---------------------------------------------------------
        health = client.get("/health")
        health.raise_for_status()
        info = health.json()
        print(
            f"✓ /health → {info['status']} (motor={info['engine']['engine']}, "
            f"device={info['engine']['device']}, libre={info['storage']['free_disk_gb']} GB)"
        )
        if info["status"] != "ok":
            print("  ⚠ el motor no está operativo: la separación real fallará")

        # 2) Subida --------------------------------------------------------
        started = time.perf_counter()
        upload = client.post(
            "/api/v1/audio/upload",
            files={"file": (filename, content, "application/octet-stream")},
        )
        upload.raise_for_status()
        job = upload.json()
        print(
            f"✓ /upload → job_id={job['job_id']} ({job['size_bytes'] / 1024:.1f} KB, "
            f"duración={job['duration_seconds']}s)"
        )

        # 3) Separación ----------------------------------------------------
        payload = {"job_id": job["job_id"]}
        if args.model:
            payload["model_name"] = args.model
        separation = client.post("/api/v1/audio/separate", json=payload)
        separation.raise_for_status()
        result = separation.json()
        print(
            f"✓ /separate → {result['model']} en {result['processing_seconds']}s "
            f"(RTF={result['realtime_factor']}, sr={result['sample_rate']} Hz)"
        )

        # 4) Descarga ------------------------------------------------------
        for stem in result["stems"]:
            response = client.get(stem["download_url"])
            response.raise_for_status()
            target = args.output_dir / f"{job['job_id']}_{stem['name']}.wav"
            target.write_bytes(response.content)
            print(
                f"✓ descarga {stem['name']:<12} → {target} ({len(response.content) / 1024:.1f} KB)"
            )

        # 5) Transcripción + traducción (Fase 2) ---------------------------
        if args.transcribe:
            transcription = client.post(
                "/api/v1/audio/transcribe",
                json={"job_id": job["job_id"], "stem": "vocals"},
            )
            transcription.raise_for_status()
            transcript = transcription.json()
            print(
                f"✓ /transcribe → {len(transcript['segments'])} segmentos, "
                f"{len(transcript['words'])} palabras, idioma={transcript['language']} "
                f"(alineado={transcript['aligned']})"
            )
            preview = " ".join(word["word"] for word in transcript["words"][:12])
            print(f"    «{preview}…»")

            translation = client.post("/api/v1/text/translate", json={"transcription": transcript})
            translation.raise_for_status()
            translated = translation.json()
            stats = translated["stats"]
            print(
                f"✓ /translate → {stats['segments']} segmentos en "
                f"{translated['target_language']} vía {translated['provider']} "
                f"(velocidad media {stats['avg_speed_factor']}x, "
                f"{stats['overflow_segments']} desbordados)"
            )
            for segment in translated["segments"][:3]:
                print(f"    [{segment['start_ms']}-{segment['end_ms']} ms] {segment['text']}")

            transcript_path = args.output_dir / f"{job['job_id']}_transcript.json"
            transcript_path.write_text(json.dumps(transcript, ensure_ascii=False, indent=2))
            translation_path = args.output_dir / f"{job['job_id']}_translation.json"
            translation_path.write_text(json.dumps(translated, ensure_ascii=False, indent=2))
            print(f"    JSON guardados en {transcript_path.name} y {translation_path.name}")

    elapsed = time.perf_counter() - started
    print(f"\nTodo correcto en {elapsed:.1f}s. Resultados en {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
