"""Utilidades compartidas por los tests (generación de audio sintético)."""

from __future__ import annotations

import io
import math
import struct
import wave


def make_tone_wav(seconds: float = 1.0, rate: int = 44_100, freq: float = 440.0) -> bytes:
    """Genera un WAV mono PCM 16 bits con un tono senoidal.

    Se usa la librería estándar (``wave``) para que los tests no dependan de
    FFmpeg, torch ni de archivos de audio versionados en el repositorio.
    """
    frames = bytearray()
    for index in range(int(seconds * rate)):
        sample = int(12_000 * math.sin(2 * math.pi * freq * index / rate))
        frames += struct.pack("<h", sample)

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(bytes(frames))
    return buffer.getvalue()
