#!/usr/bin/env python3
"""Genera un WAV de prueba con dos fuentes mezcladas (sin dependencias externas).

Sirve para validar el pipeline completo (subida → separación → descarga) sin
necesidad de descargar audio con derechos de autor::

    python scripts/make_test_tone.py --output demo.wav --duration 5
"""

from __future__ import annotations

import argparse
import math
import struct
import wave
from pathlib import Path


def write_mix(output: Path, duration: float, sample_rate: int) -> Path:
    """Escribe una mezcla estéreo de dos tonos (440 Hz + 110 Hz)."""
    output.parent.mkdir(parents=True, exist_ok=True)
    frames = bytearray()

    for index in range(int(duration * sample_rate)):
        t = index / sample_rate
        high = 0.30 * math.sin(2 * math.pi * 440.0 * t)  # "voz"
        low = 0.30 * math.sin(2 * math.pi * 110.0 * t)  # "música"
        # Fade-in/out de 0.25 s para evitar clics en los extremos.
        fade = min(1.0, t / 0.25, max(0.0, (duration - t) / 0.25))
        sample = int(32_767 * (high + low) * fade)
        frames += struct.pack("<hh", sample, sample)

    with wave.open(str(output), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(bytes(frames))
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Genera un WAV de prueba")
    parser.add_argument("--output", type=Path, default=Path("demo.wav"))
    parser.add_argument("--duration", type=float, default=5.0, help="Duración en segundos")
    parser.add_argument("--sample-rate", type=int, default=44_100)
    args = parser.parse_args()

    path = write_mix(args.output, args.duration, args.sample_rate)
    print(f"Generado {path} ({path.stat().st_size / 1024:.1f} KB, {args.duration}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
