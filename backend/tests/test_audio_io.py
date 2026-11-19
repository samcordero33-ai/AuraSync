"""Tests de la capa de E/S y procesado básico de audio."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from backend.app.services.audio_io import (
    AudioClip,
    amp_to_db,
    apply_envelope,
    db_to_amp,
    export_audio,
    frame_rms,
    load_audio,
    ms_to_frames,
    normalize_peak,
    probe_duration_ms,
    save_audio,
    smooth_envelope,
)

SAMPLE_RATE = 44_100


def _clip(seconds: float = 1.0, channels: int = 1, amplitude: float = 0.5) -> AudioClip:
    time = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    samples = amplitude * np.sin(2 * np.pi * 440 * time)
    if channels == 2:
        samples = np.stack([samples, samples], axis=1)
    return AudioClip(samples=samples.astype(np.float32), sample_rate=SAMPLE_RATE)


def test_decibel_roundtrip() -> None:
    assert amp_to_db(1.0) == pytest.approx(0.0)
    assert amp_to_db(0.5) == pytest.approx(-6.02, abs=0.01)
    assert float(db_to_amp(-6.02)) == pytest.approx(0.5, abs=0.001)
    assert amp_to_db(0.0) == pytest.approx(-180.0, abs=0.1)  # suelo, no -inf


def test_clip_geometry_and_levels() -> None:
    clip = _clip(seconds=2.0)

    assert clip.frames == 88_200
    assert clip.duration_ms == 2000
    assert clip.channels == 1
    assert clip.peak_dbfs() == pytest.approx(-6.02, abs=0.05)
    assert clip.rms_dbfs() == pytest.approx(-9.03, abs=0.1)


def test_clip_slicing_padding_and_channels() -> None:
    clip = _clip(seconds=1.0)

    assert clip.slice_ms(250, 750).duration_ms == 500
    assert clip.slice_ms(-100, 10_000).frames == clip.frames
    assert clip.padded(clip.frames + 1000).frames == clip.frames + 1000
    assert clip.padded(100).frames == 100
    assert clip.to_channels(2).channels == 2
    assert clip.to_channels(2).to_channels(1).channels == 1
    assert clip.clipped(0.1).peak_dbfs() == pytest.approx(-20.0, abs=0.05)


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    clip = _clip(seconds=0.5, channels=2)
    path = save_audio(tmp_path / "roundtrip.wav", clip)

    loaded = load_audio(path)

    assert loaded.sample_rate == SAMPLE_RATE
    assert loaded.channels == 2
    assert loaded.frames == clip.frames
    assert loaded.peak_dbfs() == pytest.approx(clip.peak_dbfs(), abs=0.2)


def test_load_resamples_and_downmixes(tmp_path: Path) -> None:
    path = save_audio(tmp_path / "stereo.wav", _clip(seconds=1.0, channels=2))

    loaded = load_audio(path, sample_rate=16_000, mono=True)

    assert loaded.sample_rate == 16_000
    assert loaded.channels == 1
    assert loaded.duration_ms == pytest.approx(1000, abs=10)


def test_load_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_audio(tmp_path / "no-existe.wav")


def test_frame_rms_shape_and_values() -> None:
    signal = np.ones(1000, dtype=np.float32)

    envelope = frame_rms(signal, frame_length=100, hop_length=50)

    assert envelope.size == 19
    assert np.allclose(envelope, 1.0)


def test_smooth_envelope_reacts_faster_than_it_releases() -> None:
    step = np.array([0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    smoothed = smooth_envelope(step, attack_ms=1.0, release_ms=100.0, hop_ms=10.0)

    assert smoothed[1] > 0.8  # ataque rápido
    assert smoothed[4] > 0.5  # liberación lenta


def test_apply_envelope_interpolates_between_frames() -> None:
    signal = np.ones(100, dtype=np.float32)
    envelope = np.array([0.0, 1.0], dtype=np.float32)

    result = apply_envelope(signal, envelope, hop_length=50)

    assert result[0] == pytest.approx(0.0, abs=0.1)
    assert result[-1] == pytest.approx(1.0, abs=0.1)


def test_normalize_peak_sets_the_ceiling() -> None:
    clip = _clip(amplitude=0.9)

    normalized = normalize_peak(clip, ceiling_dbfs=-3.0)

    assert normalized.peak_dbfs() == pytest.approx(-3.0, abs=0.05)


def test_probe_duration_uses_soundfile(tmp_path: Path) -> None:
    path = save_audio(tmp_path / "dos_segundos.wav", _clip(seconds=2.0))

    assert probe_duration_ms(path) == pytest.approx(2000, abs=5)


def test_ms_to_frames() -> None:
    assert ms_to_frames(1000, 44_100) == 44_100
    assert ms_to_frames(500, 16_000) == 8_000


def test_load_decodes_mp4_through_ffmpeg(tmp_path: Path) -> None:
    if shutil.which("ffmpeg") is None:  # pragma: no cover
        pytest.skip("FFmpeg no disponible")
    video = tmp_path / "clip.mp4"
    completed = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=160x120:rate=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100",
            "-t",
            "1",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            "-shortest",
            str(video),
        ],
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:  # pragma: no cover - códec no disponible
        pytest.skip(f"FFmpeg no pudo generar el MP4: {completed.stderr[-120:]}")

    clip = load_audio(video, sample_rate=16_000, mono=True)

    assert clip.sample_rate == 16_000
    assert clip.duration_ms == pytest.approx(1000, abs=120)
    assert clip.peak_dbfs() > -40


def test_export_audio_to_mp3(tmp_path: Path) -> None:
    if shutil.which("ffmpeg") is None:  # pragma: no cover
        pytest.skip("FFmpeg no disponible")
    encoders = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True
    )
    if "libmp3lame" not in encoders.stdout:  # pragma: no cover
        pytest.skip("FFmpeg sin libmp3lame")

    path = export_audio(tmp_path / "salida.mp3", _clip(seconds=1.0), codec="mp3")

    assert path.suffix == ".mp3"
    assert path.stat().st_size > 1000
