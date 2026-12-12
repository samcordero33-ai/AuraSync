"""Tests del troceado: silencios, plan de cortes y unión con FFmpeg.

Las funciones puras (``parse_silences``, ``plan_segments``) se prueban con datos
sintéticos; los pasos que llaman a FFmpeg se marcan como *skip* si el binario no
está instalado, para que la suite siga corriendo en portátiles sin FFmpeg.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from backend.app.core.exceptions import AudioProcessingError
from backend.app.services.segmentation import (
    Segment,
    Silence,
    concat_wavs,
    parse_silences,
    plan_segments,
    probe_media,
    split_segments,
)
from backend.tests.utils import make_tone_wav

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="FFmpeg/FFprobe no están instalados",
)


# ----------------------------------------------------------------------
# Silencios
# ----------------------------------------------------------------------
def test_parse_silences_pairs_start_and_end() -> None:
    stderr = """
[silencedetect @ 0x55] silence_start: 1.5
[silencedetect @ 0x55] silence_end: 2.25 | silence_duration: 0.75
[silencedetect @ 0x55] silence_start: 10.0
[silencedetect @ 0x55] silence_end: 11.0 | silence_duration: 1
"""
    silences = parse_silences(stderr)

    assert [(s.start, s.end) for s in silences] == [(1.5, 2.25), (10.0, 11.0)]
    assert silences[0].midpoint == pytest.approx(1.875)


def test_parse_silences_closes_trailing_silence_with_duration() -> None:
    stderr = "[silencedetect @ 0x1] silence_start: 8.0\n"

    assert parse_silences(stderr, duration=10.0) == [Silence(start=8.0, end=10.0)]
    assert parse_silences(stderr) == []


def test_parse_silences_ignores_inverted_and_garbage() -> None:
    stderr = "sin nada\nsilence_start: 5\nsilence_end: 4\nsilence_end: 9\n"

    assert parse_silences(stderr) == []


# ----------------------------------------------------------------------
# Plan de cortes
# ----------------------------------------------------------------------
def test_plan_without_silences_uses_target_length() -> None:
    segments = plan_segments(100.0, [], target_seconds=40, min_seconds=20, max_seconds=45)

    assert [(round(s.start), round(s.end)) for s in segments] == [(0, 40), (40, 80), (80, 100)]
    assert [s.index for s in segments] == [1, 2, 3]


def test_plan_prefers_silence_near_the_target() -> None:
    # Silencio centrado en 37 s: mejor cortar ahí que en los 40 s exactos.
    silences = [Silence(start=36.5, end=37.5)]
    segments = plan_segments(100.0, silences, target_seconds=40, min_seconds=20, max_seconds=45)

    assert segments[0].end == pytest.approx(37.0)
    assert segments[1].start == pytest.approx(37.0)


def test_plan_ignores_silence_outside_the_window() -> None:
    # Un silencio en 5 s queda por debajo del mínimo del primer bloque (20 s).
    silences = [Silence(start=4.5, end=5.5)]
    segments = plan_segments(100.0, silences, target_seconds=40, min_seconds=20, max_seconds=45)

    assert segments[0].end == pytest.approx(40.0)


def test_plan_respects_maximum_when_silence_is_late() -> None:
    silences = [Silence(start=60.0, end=61.0)]
    segments = plan_segments(100.0, silences, target_seconds=40, min_seconds=20, max_seconds=45)

    assert segments[0].end == pytest.approx(40.0)
    assert segments[0].duration <= 45


def test_plan_merges_a_tiny_tail() -> None:
    segments = plan_segments(81.0, [], target_seconds=40, min_seconds=20, max_seconds=45)

    assert len(segments) == 2
    assert segments[-1].end == pytest.approx(81.0)


def test_plan_short_audio_is_one_segment() -> None:
    segments = plan_segments(12.0, [], target_seconds=40, min_seconds=20, max_seconds=45)

    assert len(segments) == 1
    assert segments[0].start == 0.0
    assert segments[0].end == pytest.approx(12.0)


def test_plan_rejects_empty_audio_and_bad_limits() -> None:
    assert plan_segments(0.0) == []
    with pytest.raises(ValueError):
        plan_segments(10.0, [], target_seconds=50, min_seconds=20, max_seconds=45)


def test_plan_never_exceeds_maximum_with_many_silences() -> None:
    silences = [Silence(start=float(t) - 0.2, end=float(t) + 0.2) for t in range(25, 900, 3)]

    segments = plan_segments(900.0, silences, target_seconds=40, min_seconds=20, max_seconds=45)

    assert all(segment.duration <= 45.001 for segment in segments)
    assert segments[-1].end == pytest.approx(900.0)
    assert sum(segment.duration for segment in segments) == pytest.approx(900.0)


# ----------------------------------------------------------------------
# FFmpeg: medir, cortar y unir
# ----------------------------------------------------------------------
@needs_ffmpeg
def test_probe_split_and_concat_roundtrip(tmp_path: Path) -> None:
    source = tmp_path / "tono.wav"
    source.write_bytes(make_tone_wav(seconds=3.0))

    info = probe_media(source)
    assert info.duration_seconds == pytest.approx(3.0, abs=0.05)
    assert info.sample_rate == 44_100
    assert info.channels == 1

    segments = [Segment(index=1, start=0.0, end=1.5), Segment(index=2, start=1.5, end=3.0)]
    parts = split_segments(source, segments, tmp_path / "parts", prefix="in")

    assert [part.name for part in parts] == ["in_0001.wav", "in_0002.wav"]
    assert all(part.stat().st_size > 0 for part in parts)

    joined = concat_wavs(parts, tmp_path / "join.wav", sample_rate=44_100, channels=2)
    assert probe_media(joined).duration_seconds == pytest.approx(3.0, abs=0.1)
    assert not (tmp_path / "join_list.txt").exists(), "la lista temporal debe borrarse"


@needs_ffmpeg
def test_concat_single_segment_copies_file(tmp_path: Path) -> None:
    source = tmp_path / "uno.wav"
    source.write_bytes(make_tone_wav(seconds=1.0))

    joined = concat_wavs([source], tmp_path / "out.wav")

    assert joined.read_bytes() == source.read_bytes()


def test_probe_rejects_file_without_audio(tmp_path: Path) -> None:
    broken = tmp_path / "vacio.wav"
    broken.write_bytes(b"no soy audio")

    with pytest.raises(AudioProcessingError):
        probe_media(broken)


def test_concat_without_inputs_raises(tmp_path: Path) -> None:
    with pytest.raises(AudioProcessingError):
        concat_wavs([], tmp_path / "x.wav")


def test_split_reports_missing_ffmpeg(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)

    with pytest.raises(AudioProcessingError) as error:
        split_segments(tmp_path / "x.wav", [Segment(1, 0, 1)], tmp_path / "out")

    assert error.value.status_code == 422
    assert "ffmpeg" in error.value.message.lower()


def test_split_surfaces_ffmpeg_failure(monkeypatch, tmp_path: Path) -> None:
    source = tmp_path / "roto.wav"
    source.write_bytes(b"x")

    def boom(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "ffmpeg", stderr="Invalid data found")

    monkeypatch.setattr(subprocess, "run", boom)

    with pytest.raises(AudioProcessingError) as error:
        split_segments(source, [Segment(1, 0, 1)], tmp_path / "out")

    assert "Invalid data" in error.value.message
