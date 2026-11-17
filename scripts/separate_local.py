#!/usr/bin/env python3
"""Separa un archivo local sin levantar el servidor (útil para depurar Demucs).

Ejemplos::

    python scripts/separate_local.py cancion.mp4
    python scripts/separate_local.py video.mkv --model htdemucs_ft --shifts 2 -o salida/
"""

from __future__ import annotations

import argparse
import logging
import sys
import uuid
from pathlib import Path

# Permite ejecutar el script desde cualquier directorio del repo.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.core.config import Settings
from backend.app.services.audio_processor import AudioProcessor


def main() -> int:
    parser = argparse.ArgumentParser(description="Separación de pistas en local (sin API)")
    parser.add_argument("input", type=Path, help="Archivo de audio o vídeo de entrada")
    parser.add_argument(
        "-o", "--output", type=Path, default=Path("stems"), help="Carpeta de salida"
    )
    parser.add_argument("--model", default=None, help="Modelo Demucs (htdemucs, htdemucs_ft…)")
    parser.add_argument("--shifts", type=int, default=None, help="Shifts aleatorios (1-10)")
    parser.add_argument("--device", default=None, help="cpu | cuda | mps | auto")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-8s | %(message)s")

    if not args.input.is_file():
        print(f"No existe el archivo: {args.input}", file=sys.stderr)
        return 2

    settings = Settings()
    processor = AudioProcessor(settings)
    if not processor.engine_ready():
        print(
            "El motor Demucs no está disponible. Instala las dependencias con\n"
            "  pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 3

    job_id = uuid.uuid4().hex
    output_dir = args.output.resolve()
    result = processor.separate(
        args.input.resolve(),
        work_dir=output_dir / job_id / "work",
        stems_dir=output_dir / job_id / "stems",
        job_id=job_id,
        model_name=args.model,
        shifts=args.shifts,
        device=args.device,
    )

    print(f"\nModelo: {result.model_name} | dispositivo: {result.device}")
    print(
        f"Duración: {result.duration_seconds}s | proceso: {result.processing_seconds}s "
        f"(RTF {result.realtime_factor})"
    )
    for stem in result.stems:
        print(f"  • {stem.name:<12} {stem.path}  ({stem.size_bytes / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
