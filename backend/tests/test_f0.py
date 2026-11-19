"""Tests de la extracción de F0 (curva de tono)."""

from __future__ import annotations

import numpy as np
import pytest

from backend.app.services.audio_io import AudioClip
from backend.app.services.f0 import (
    F0_METHODS,
    F0Extractor,
    PitchTrack,
    shift_to_match,
)
from backend.tests.utils import make_voiced_clip


def _track(frequencies: list[float], hop_ms: float = 10.0) -> PitchTrack:
    values = np.asarray(frequencies, dtype=np.float32)
    return PitchTrack(
        times_ms=np.arange(values.size, dtype=np.float32) * hop_ms,
        frequency_hz=values,
        confidence=np.ones_like(values),
        hop_ms=hop_ms,
        method="test",
    )


def test_stats_ignore_unvoiced_frames() -> None:
    track = _track([0.0, 100.0, 120.0, 140.0, 0.0])

    stats = track.stats()

    assert track.voiced_ratio == pytest.approx(0.6)
    assert stats["median_hz"] == pytest.approx(120.0)
    assert stats["min_hz"] == pytest.approx(100.0)
    assert stats["max_hz"] == pytest.approx(140.0)


def test_semitone_curve_is_relative_and_nan_on_silence() -> None:
    track = _track([0.0, 100.0, 200.0])

    curve = track.semitones(reference_hz=100.0)

    assert np.isnan(curve[0])
    assert curve[1] == pytest.approx(0.0)
    assert curve[2] == pytest.approx(12.0)


def test_smoothed_removes_isolated_spike() -> None:
    track = _track([120.0] * 9 + [480.0] + [120.0] * 9)

    smoothed = track.smoothed(radius_frames=2)

    assert smoothed.frequency_hz[9] == pytest.approx(120.0)
    assert track.frequency_hz[9] == pytest.approx(480.0)  # el original no se muta


def test_smoothed_does_not_invent_voicing() -> None:
    track = _track([0.0, 0.0, 120.0, 120.0, 0.0, 0.0])

    smoothed = track.smoothed(radius_frames=2)

    assert smoothed.frequency_hz[0] == 0.0
    assert smoothed.frequency_hz[-1] == 0.0


def test_dsp_extractor_measures_a_known_pitch() -> None:
    clip = make_voiced_clip(seconds=1.5, f0=120.0)

    track = F0Extractor().extract(clip, method="dsp")

    assert track.method == "dsp"
    assert track.median_hz == pytest.approx(120.0, abs=3.0)
    assert track.voiced_ratio > 0.8


def test_pyin_extractor_agrees_with_dsp() -> None:
    pytest.importorskip("librosa")
    clip = make_voiced_clip(seconds=1.0, f0=180.0)

    pyin = F0Extractor().extract(clip, method="pyin")
    dsp = F0Extractor().extract(clip, method="dsp")

    assert pyin.median_hz == pytest.approx(180.0, abs=4.0)
    assert dsp.median_hz == pytest.approx(pyin.median_hz, abs=4.0)


def test_auto_resolves_to_an_available_method() -> None:
    extractor = F0Extractor()

    resolved = extractor.resolve("auto")

    assert resolved in F0_METHODS
    assert extractor.available_methods()[resolved] is True


def test_unavailable_method_falls_back() -> None:
    extractor = F0Extractor()
    available = extractor.available_methods()
    if available["rmvpe"]:  # pragma: no cover - el entorno de CI no lo tiene
        pytest.skip("RMVPE instalado: no hay nada que degradar")

    assert extractor.resolve("rmvpe") != "rmvpe"


def test_silence_has_no_pitch() -> None:
    clip = AudioClip(samples=np.zeros(44_100, dtype=np.float32), sample_rate=44_100)

    track = F0Extractor().extract(clip, method="dsp")

    assert track.voiced_ratio == 0.0
    assert track.median_hz is None


def test_shift_to_match_is_bounded() -> None:
    assert shift_to_match(100.0, 100.0) == pytest.approx(0.0)
    assert shift_to_match(100.0, 200.0) == pytest.approx(8.0)  # 12 st acotados a 8
    assert shift_to_match(None, 200.0) == 0.0
    assert shift_to_match(0.0, 200.0) == 0.0


def test_interpolation_returns_zero_outside_range() -> None:
    track = _track([100.0, 100.0, 100.0])

    values = track.interpolated(np.array([-50.0, 5.0, 500.0], dtype=np.float32))

    assert values[0] == 0.0
    assert values[1] == pytest.approx(100.0)
    assert values[2] == 0.0
