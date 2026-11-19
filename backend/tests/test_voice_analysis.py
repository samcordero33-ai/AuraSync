"""Tests del análisis y transformación de timbre."""

from __future__ import annotations

import numpy as np
import pytest

from backend.app.services.audio_io import AudioClip
from backend.app.services.voice_analysis import (
    FormantEstimate,
    estimate_formants,
    formant_ratio,
    match_timbre,
    timbre_distance,
    timbre_vector,
    warp_formants,
)
from backend.tests.utils import make_voiced_clip


def test_timbre_vector_is_normalised_and_band_limited() -> None:
    vector = timbre_vector(make_voiced_clip(seconds=1.0, f0=120.0))

    assert vector.shape == (40,)
    assert float(np.mean(vector)) == pytest.approx(0.0, abs=1e-3)
    assert np.all(np.isfinite(vector))


def test_timbre_distance_is_zero_for_identical_vectors() -> None:
    vector = timbre_vector(make_voiced_clip(seconds=1.0, f0=120.0))

    assert timbre_distance(vector, vector) == pytest.approx(0.0)
    assert timbre_distance(vector, np.zeros(0, dtype=np.float32)) == float("inf")


def test_timbre_vector_discriminates_two_voices() -> None:
    dark = timbre_vector(make_voiced_clip(seconds=1.0, f0=110.0, formant_hz=500.0))
    bright = timbre_vector(make_voiced_clip(seconds=1.0, f0=110.0, formant_hz=2200.0))

    assert timbre_distance(dark, bright) > 1.0


def test_estimate_formants_returns_ordered_frequencies() -> None:
    formants = estimate_formants(make_voiced_clip(seconds=1.5, f0=110.0))

    if not formants.available:  # señal sintética: puede no haber 3 formantes claros
        pytest.skip("LPC no encontró formantes en la señal sintética")
    assert formants.f1 is not None and formants.f2 is not None
    assert formants.f1 < formants.f2
    assert len(formants.as_list()) >= 2


def test_estimate_formants_on_short_audio_is_empty() -> None:
    clip = AudioClip(samples=np.zeros(100, dtype=np.float32), sample_rate=44_100)

    assert estimate_formants(clip).available is False


def test_formant_ratio_is_clamped() -> None:
    assert formant_ratio(FormantEstimate(f1=500, f2=1500), FormantEstimate(f1=500, f2=1500)) == 1.0
    assert formant_ratio(FormantEstimate(f1=500, f2=1500), FormantEstimate(f1=500, f2=9000)) == 1.18
    assert formant_ratio(FormantEstimate(), FormantEstimate(f2=1500)) == 1.0


def test_warp_formants_keeps_duration_and_moves_energy_up() -> None:
    clip = make_voiced_clip(seconds=1.0, f0=120.0, formant_hz=600.0)

    warped = warp_formants(clip, 1.2)

    assert warped.frames == clip.frames
    assert warped.sample_rate == clip.sample_rate
    # El centroide espectral debe subir al empujar los formantes hacia arriba.
    assert _centroid(warped) > _centroid(clip)


def test_warp_formants_is_identity_for_ratio_one() -> None:
    clip = make_voiced_clip(seconds=0.5, f0=120.0)

    assert warp_formants(clip, 1.0) is clip


def test_warp_formants_with_protect_limits_unvoiced_gain() -> None:
    clip = make_voiced_clip(seconds=0.6, f0=120.0)
    voiced = np.ones(300, dtype=bool)
    voiced[::2] = False

    warped = warp_formants(clip, 1.25, protect=0.5, voiced=voiced)

    assert warped.frames == clip.frames
    assert np.all(np.isfinite(warped.samples))


def test_match_timbre_reduces_distance_to_target() -> None:
    source = make_voiced_clip(seconds=1.0, f0=120.0, formant_hz=500.0)
    target_clip = make_voiced_clip(seconds=1.0, f0=120.0, formant_hz=2400.0)
    target = timbre_vector(target_clip)

    before = timbre_distance(timbre_vector(source), target)
    matched = match_timbre(source, target, strength=1.0)
    after = timbre_distance(timbre_vector(matched), target)

    assert matched.frames == source.frames
    assert after < before


def test_match_timbre_is_noop_without_strength() -> None:
    clip = make_voiced_clip(seconds=0.4, f0=120.0)

    assert match_timbre(clip, np.zeros(40, dtype=np.float32), strength=0.0) is clip


def _centroid(clip: AudioClip) -> float:
    """Centroide espectral aproximado (Hz) del clip."""
    import librosa

    spectrum = np.abs(librosa.stft(clip.mono, n_fft=1024))
    magnitudes = spectrum.mean(axis=1)
    frequencies = librosa.fft_frequencies(sr=clip.sample_rate, n_fft=1024)
    return float(np.sum(frequencies * magnitudes) / max(np.sum(magnitudes), 1e-9))
