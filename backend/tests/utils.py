"""Utilidades compartidas por los tests (generación de audio sintético)."""

from __future__ import annotations

import io
import math
import struct
import time
import wave

import numpy as np


def wait_for_job(client, job_id: str, timeout: float = 30.0) -> dict:
    """Polling con deadline; un fallo de worker no se confunde con HTTP 202 exitoso."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/jobs/{job_id}")
        assert response.status_code == 200, response.text
        body = response.json()
        if body["status"] in {"completed", "failed"}:
            return body
        time.sleep(0.01)
    raise AssertionError(f"El job {job_id} no terminó antes del timeout")


def completed_conversion(client, response) -> dict:
    """Valida el acuse asíncrono y devuelve el mismo resultado de la antigua API."""
    assert response.status_code == 202, response.text
    accepted = response.json()
    assert accepted["status"] in {"queued", "processing"}
    assert response.headers["location"] == accepted["status_url"]
    body = wait_for_job(client, accepted["job_id"])
    assert body["status"] == "completed", body
    assert body["progress"] == 100
    return body["result"]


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


def make_voiced_signal(
    seconds: float = 2.0,
    f0: float = 120.0,
    *,
    sample_rate: int = 44_100,
    harmonics: int = 30,
    formant_hz: float = 700.0,
) -> np.ndarray:
    """Señal pseudo-vocal: tren de armónicos con un pico formántico.

    Sirve para los tests de F0 y de conversión: tiene una periodicidad clara (F0
    medible) y un espectro con forma, así que el warping de formantes y la
    ecualización de timbre tienen algo sobre lo que actuar.
    """
    import numpy as np

    time = np.arange(int(seconds * sample_rate)) / sample_rate
    signal = np.zeros_like(time)
    for harmonic in range(1, harmonics + 1):
        frequency = harmonic * f0
        if frequency >= sample_rate / 2:
            break
        envelope = 1.0 / harmonic + 2.0 * np.exp(-(((frequency - formant_hz) / 250.0) ** 2))
        signal += envelope * np.sin(2 * np.pi * frequency * time)
    peak = float(np.max(np.abs(signal))) or 1.0
    return (0.3 * signal / peak).astype(np.float32)


def make_voiced_clip(seconds: float = 2.0, f0: float = 120.0, **kwargs):
    """``AudioClip`` con la señal pseudo-vocal de :func:`make_voiced_signal`."""
    from backend.app.services.audio_io import AudioClip

    sample_rate = kwargs.pop("sample_rate", 44_100)
    return AudioClip(
        samples=make_voiced_signal(seconds, f0, sample_rate=sample_rate, **kwargs),
        sample_rate=sample_rate,
    )


def write_voiced_wav(path, seconds: float = 2.0, f0: float = 120.0, **kwargs):
    """Escribe un WAV con la señal pseudo-vocal y devuelve la ruta."""
    from pathlib import Path

    from backend.app.services.audio_io import save_audio

    target = Path(path)
    save_audio(target, make_voiced_clip(seconds, f0, **kwargs))
    return target
