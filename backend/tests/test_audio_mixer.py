"""Tests de la mezcla, la ecualización y la medición de sonoridad."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from backend.app.core.exceptions import MixingError
from backend.app.services.audio_io import AudioClip, load_audio, save_audio
from backend.app.services.audio_mixer_service import (
    AudioMixerService,
    MixParams,
    _filter,
    measure_levels,
    measure_lufs,
)

SAMPLE_RATE = 44_100


def _sine(seconds: float, amplitude: float = 0.1, frequency: float = 1000.0) -> AudioClip:
    time = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    samples = (amplitude * np.sin(2 * np.pi * frequency * time)).astype(np.float32)
    return AudioClip(samples=samples, sample_rate=SAMPLE_RATE)


def _noise(seconds: float, amplitude: float = 0.1, seed: int = 7) -> AudioClip:
    rng = np.random.default_rng(seed)
    samples = (amplitude * rng.standard_normal((int(seconds * SAMPLE_RATE), 2))).astype(np.float32)
    return AudioClip(samples=samples, sample_rate=SAMPLE_RATE)


# ----------------------------------------------------------------------
# Sonoridad
# ----------------------------------------------------------------------
def test_lufs_of_mono_sine_matches_the_reference_value() -> None:
    # Un seno de 1 kHz a -20 dBFS de pico (RMS -23 dBFS) mide -23.0 LUFS.
    assert measure_lufs(_sine(3.0, amplitude=0.1)) == pytest.approx(-23.0, abs=0.3)


def test_lufs_sums_channels() -> None:
    mono = _sine(3.0, amplitude=0.1)
    stereo = AudioClip(samples=np.repeat(mono.samples, 2, axis=1), sample_rate=SAMPLE_RATE)

    assert measure_lufs(stereo) == pytest.approx(-20.0, abs=0.3)


def test_lufs_is_minus_infinity_for_silence() -> None:
    silence = AudioClip(samples=np.zeros(SAMPLE_RATE, dtype=np.float32), sample_rate=SAMPLE_RATE)

    assert measure_lufs(silence) == -np.inf


def test_levels_report_peak_and_rms() -> None:
    levels = measure_levels(_sine(1.0, amplitude=0.5))

    assert levels["peak_dbfs"] == pytest.approx(-6.02, abs=0.1)
    assert levels["rms_dbfs"] == pytest.approx(-9.03, abs=0.1)


# ----------------------------------------------------------------------
# Filtros y dinámica
# ----------------------------------------------------------------------
def test_highpass_attenuates_low_frequencies() -> None:
    low = _sine(1.0, amplitude=0.5, frequency=50.0)

    filtered = _filter(low, highpass_hz=200.0, order=2)

    assert filtered.peak_dbfs() < low.peak_dbfs() - 20.0


def test_limiter_respects_the_ceiling() -> None:
    loud = _sine(1.0, amplitude=1.0)
    service = AudioMixerService()

    limited, reduction = service._limit(loud, ceiling_dbfs=-1.0)

    assert limited.peak_dbfs() <= -1.0 + 0.05
    assert reduction > 0.5


def test_ducking_lowers_the_instrumental_under_voice() -> None:
    service = AudioMixerService()
    voice = AudioClip(
        samples=np.repeat(_sine(2.0, amplitude=0.3).samples, 2, axis=1), sample_rate=SAMPLE_RATE
    )
    background = _noise(2.0, amplitude=0.2)

    without, _ = service._duck(background, voice, MixParams(ducking_db=0.0))
    with_ducking, applied = service._duck(background, voice, MixParams(ducking_db=6.0))

    assert applied > 0.0
    assert with_ducking.rms_dbfs() < without.rms_dbfs() - 0.5


# ----------------------------------------------------------------------
# El fondo no se silencia: ducking suave y recuperación en las pausas
# ----------------------------------------------------------------------
def _voiced(seconds: float, *, gap: tuple[float, float] | None = None) -> AudioClip:
    """Señal pseudo-vocal estéreo, con un hueco opcional (pausa entre frases)."""
    time = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    envelope = (0.5 + 0.5 * np.sin(2 * np.pi * 4.0 * time)) ** 1.5
    if gap is not None:
        start, end = gap
        envelope[int(start * SAMPLE_RATE) : int(end * SAMPLE_RATE)] = 0.0
    signal = sum(
        (0.12 / harmonic) * np.sin(2 * np.pi * 150 * harmonic * time) for harmonic in range(1, 20)
    )
    mono = (signal * envelope).astype(np.float32)
    return AudioClip(samples=np.repeat(mono[:, np.newaxis], 2, axis=1), sample_rate=SAMPLE_RATE)


def _window_db(clip: AudioClip, start: float, end: float) -> float:
    return clip.slice_ms(int(start * 1000), int(end * 1000)).rms_dbfs()


def test_ducking_keeps_the_background_audible_under_the_voice() -> None:
    """El fondo baja 3–5 dB con la voz, pero nunca se queda mudo."""
    service = AudioMixerService()
    background = _noise(4.0, amplitude=0.12)

    ducked, applied = service._apply_ducking(background, _voiced(4.0), MixParams(), [])

    assert 2.5 <= applied <= 6.0, applied
    assert _window_db(ducked, 0.5, 2.5) > -40.0, "el fondo debe seguir audible con la voz"
    assert _window_db(ducked, 0.5, 2.5) > _window_db(background, 0.5, 2.5) - 6.5


def test_ducking_releases_the_background_in_the_pauses() -> None:
    """En la pausa el fondo vuelve a su nivel: sin huecos ni bombeo."""
    service = AudioMixerService()
    background = _noise(4.0, amplitude=0.12)

    ducked, _ = service._apply_ducking(background, _voiced(4.0, gap=(2.0, 2.8)), MixParams(), [])

    pause = _window_db(ducked, 2.4, 2.78) - _window_db(background, 2.4, 2.78)
    assert abs(pause) < 0.7, f"el fondo debería recuperarse en la pausa (Δ {pause:.1f} dB)"


def test_ducking_respects_the_maximum_reduction() -> None:
    """Aunque se pida mucha atenuación, el tope deja el fondo audible."""
    service = AudioMixerService()
    background = _noise(3.0, amplitude=0.12)
    params = MixParams(ducking_db=12.0, ducking_max_db=4.0)

    ducked, applied = service._apply_ducking(background, _voiced(3.0), params, [])

    assert applied <= 4.05, applied
    assert _window_db(ducked, 0.4, 2.6) > -40.0


def test_mix_keeps_the_music_band_during_dialogue(tracks, tmp_path: Path) -> None:
    """En el máster, la música no desaparece mientras habla la voz doblada.

    El fondo es un tono de 220 Hz y la voz uno de 1 kHz: al medir solo la banda
    del fondo se ve si el máster lo conservó o lo enterró bajo el diálogo.
    """
    from scipy.signal import butter, sosfiltfilt

    background = _sine(4.0, amplitude=0.2, frequency=220.0).to_channels(2)
    voice = _sine(4.0, amplitude=0.25, frequency=1000.0).to_channels(2)
    voice_samples = voice.samples.copy()
    voice_samples[int(2.0 * SAMPLE_RATE) :] = 0.0
    voice = AudioClip(samples=voice_samples, sample_rate=SAMPLE_RATE)

    vocal_path = save_audio(tmp_path / "vocal.wav", voice)
    bed_path = save_audio(tmp_path / "bed.wav", background)
    result = AudioMixerService().mix(vocal_path, bed_path, tmp_path / "mix.wav")
    mixed = load_audio(result.output_path)

    sos = butter(4, [200.0, 240.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")

    def band_db(clip: AudioClip, start: float, end: float) -> float:
        window = clip.slice_ms(int(start * 1000), int(end * 1000)).mono.astype(np.float64)
        filtered = sosfiltfilt(sos, window)
        return float(20 * np.log10(np.sqrt(np.mean(filtered**2)) + 1e-12))

    under_voice = band_db(mixed, 0.5, 1.8)
    after_voice = band_db(mixed, 2.4, 3.6)

    assert under_voice > -50.0, "la música desapareció del máster durante el diálogo"
    assert under_voice > after_voice - 6.5, "el fondo cayó más que el tope de ducking"


def test_deesser_reduces_sibilance_energy() -> None:
    service = AudioMixerService()
    hiss = _sine(1.0, amplitude=0.4, frequency=7000.0)

    processed = service._prepare_vocal(
        AudioClip(samples=np.repeat(hiss.samples, 2, axis=1), sample_rate=SAMPLE_RATE),
        MixParams(vocal_highpass_hz=0.0, presence_db=0.0, air_db=0.0, deesser=True),
    )

    assert processed.peak_dbfs() < hiss.peak_dbfs()


# ----------------------------------------------------------------------
# Mezcla completa
# ----------------------------------------------------------------------
@pytest.fixture()
def tracks(tmp_path: Path) -> tuple[Path, Path]:
    vocal = save_audio(tmp_path / "vocal.wav", _sine(2.0, amplitude=0.2))
    instrumental = save_audio(tmp_path / "instrumental.wav", _noise(2.0, amplitude=0.15))
    return vocal, instrumental


def test_mix_produces_a_master_at_the_target_loudness(tracks, tmp_path: Path) -> None:
    vocal, instrumental = tracks

    result = AudioMixerService().mix(
        vocal, instrumental, tmp_path / "mix.wav", params=MixParams(target_lufs=-16.0)
    )

    assert result.output_path.is_file()
    assert result.output_path.suffix == ".wav"
    assert result.duration_ms == 2000
    assert result.channels == 2
    assert result.lufs == pytest.approx(-16.0, abs=0.5)
    assert result.peak_dbfs <= -0.9
    assert result.vocal.source == "vocal"
    assert result.instrumental.source == "instrumental"


def test_mix_pads_the_shorter_track(tmp_path: Path) -> None:
    vocal = save_audio(tmp_path / "vocal.wav", _sine(1.0, amplitude=0.2))
    instrumental = save_audio(tmp_path / "instrumental.wav", _noise(3.0, amplitude=0.1))

    result = AudioMixerService().mix(vocal, instrumental, tmp_path / "mix.wav")

    assert result.duration_ms == 3000


def test_mix_resamples_to_the_requested_rate(tracks, tmp_path: Path) -> None:
    vocal, instrumental = tracks

    result = AudioMixerService().mix(
        vocal, instrumental, tmp_path / "mix.wav", params=MixParams(sample_rate=48_000)
    )

    assert result.sample_rate == 48_000
    assert load_audio(result.output_path).sample_rate == 48_000


def test_mix_can_export_mp3(tracks, tmp_path: Path) -> None:
    if shutil.which("ffmpeg") is None:  # pragma: no cover - depende del entorno
        pytest.skip("FFmpeg no disponible")
    encoders = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True
    )
    if "libmp3lame" not in encoders.stdout:  # pragma: no cover
        pytest.skip("FFmpeg sin libmp3lame")

    vocal, instrumental = tracks
    result = AudioMixerService().mix(
        vocal, instrumental, tmp_path / "mix.mp3", params=MixParams(output_format="mp3")
    )

    assert result.output_path.suffix == ".mp3"
    assert result.output_path.stat().st_size > 1000


def test_mix_reports_missing_tracks(tmp_path: Path) -> None:
    vocal = save_audio(tmp_path / "vocal.wav", _sine(1.0))

    with pytest.raises(MixingError):
        AudioMixerService().mix(vocal, tmp_path / "no-existe.wav", tmp_path / "mix.wav")


def test_mix_rejects_silent_result(tmp_path: Path) -> None:
    silence = AudioClip(samples=np.zeros(SAMPLE_RATE, dtype=np.float32), sample_rate=SAMPLE_RATE)
    vocal = save_audio(tmp_path / "vocal.wav", silence)
    instrumental = save_audio(tmp_path / "instrumental.wav", silence)

    with pytest.raises(MixingError):
        AudioMixerService().mix(vocal, instrumental, tmp_path / "mix.wav")


def test_mix_metadata_is_serialisable(tracks, tmp_path: Path) -> None:
    vocal, instrumental = tracks

    payload = AudioMixerService().mix(vocal, instrumental, tmp_path / "mix.wav").to_dict()

    assert payload["params"]["target_lufs"] == -16.0
    assert isinstance(payload["warnings"], list)
    assert payload["vocal"]["lufs"] < 0
