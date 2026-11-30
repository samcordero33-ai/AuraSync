"""Tests del servicio de conversión de voz (backends DSP, mock y RVC)."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from backend.app.core.config import Settings
from backend.app.core.exceptions import EngineUnavailableError, VoiceConversionError
from backend.app.services.audio_io import AudioClip, load_audio, save_audio
from backend.app.services.f0 import F0Extractor
from backend.app.services.voice_conversion_service import (
    ConversionParams,
    SegmentWindow,
    VoiceConversionService,
    merge_segments_from_transcript,
)
from backend.app.services.voice_models import VoiceProfile, VoiceRegistry
from backend.tests.utils import make_voiced_clip


def _service(tmp_path: Path, **overrides) -> tuple[VoiceConversionService, VoiceRegistry]:
    options = {
        "voice_engine": "dsp",
        "voice_models_dir": tmp_path / "voices",
        "voice_sample_rate": 44_100,
        **overrides,
    }
    settings = Settings(**options)
    registry = VoiceRegistry(settings.voice_models_dir)
    return VoiceConversionService(settings, registry), registry


def _source(tmp_path: Path, seconds: float = 2.0, f0: float = 120.0) -> Path:
    return save_audio(tmp_path / "source.wav", make_voiced_clip(seconds=seconds, f0=f0))


def _median_f0(path: Path) -> float:
    track = F0Extractor().extract(load_audio(path, mono=True), method="dsp")
    assert track.median_hz is not None
    return track.median_hz


def test_mock_engine_is_identity(tmp_path: Path) -> None:
    service, registry = _service(tmp_path)
    source = _source(tmp_path, seconds=1.0)

    result = service.convert(
        source,
        voice=registry.get("neutro"),
        output_path=tmp_path / "out.wav",
        params=ConversionParams(engine="mock", f0_method="dsp"),
    )

    assert result.engine == "mock"
    original = load_audio(source, mono=True)
    converted = load_audio(result.output_path, mono=True)
    assert converted.frames == original.frames
    assert np.allclose(converted.mono, original.mono, atol=1e-4)


def test_dsp_pitch_shift_moves_f0(tmp_path: Path) -> None:
    service, registry = _service(tmp_path)
    source = _source(tmp_path, seconds=1.5, f0=120.0)

    result = service.convert(
        source,
        voice=registry.get("neutro"),
        output_path=tmp_path / "out.wav",
        params=ConversionParams(pitch_shift=7.0, match_profile_f0=False, f0_method="dsp"),
    )

    expected = 120.0 * 2 ** (7 / 12)
    assert result.engine == "dsp"
    assert result.pitch_semitones_applied == pytest.approx(7.0)
    assert _median_f0(result.output_path) == pytest.approx(expected, rel=0.04)


def test_duration_is_preserved_and_sync_is_measured(tmp_path: Path) -> None:
    service, registry = _service(tmp_path)
    source = _source(tmp_path, seconds=2.0)

    result = service.convert(
        source,
        voice=registry.get("neutro"),
        output_path=tmp_path / "out.wav",
        params=ConversionParams(pitch_shift=3.0, f0_method="dsp"),
        segments=[SegmentWindow(0, 1000), SegmentWindow(1000, 2000)],
    )

    assert result.duration_ms == 2000
    assert result.max_offset_error_ms <= 10.0
    assert load_audio(result.output_path).duration_ms == 2000


def test_segmented_mode_leaves_other_regions_untouched(tmp_path: Path) -> None:
    service, registry = _service(tmp_path)
    source = _source(tmp_path, seconds=2.0)

    result = service.convert(
        source,
        voice=registry.get("neutro"),
        output_path=tmp_path / "out.wav",
        params=ConversionParams(
            pitch_shift=6.0, f0_method="dsp", split_by_segment=True, match_profile_f0=False
        ),
        segments=[SegmentWindow(800, 1400)],
    )

    original = load_audio(source, mono=True).mono
    converted = load_audio(result.output_path, mono=True).mono
    assert result.segments_processed == 1
    # Fuera de la ventana (más el pad y el crossfade) la señal debe ser idéntica.
    head = slice(0, int(0.3 * 44_100))
    assert np.allclose(converted[head], original[head], atol=1e-5)
    # Dentro de la ventana, el contenido cambia (se aplicó conversión).
    inside = slice(int(0.9 * 44_100), int(1.3 * 44_100))
    assert not np.allclose(converted[inside], original[inside], atol=1e-3)


def test_profile_f0_is_matched_and_clamped(tmp_path: Path) -> None:
    service, registry = _service(tmp_path, voice_max_match_semitones=4.0)
    source = _source(tmp_path, seconds=1.0, f0=100.0)
    voice = VoiceProfile(voice_id="agudo", name="Agudo", f0_median_hz=400.0)

    result = service.convert(
        source,
        voice=voice,
        output_path=tmp_path / "out.wav",
        params=ConversionParams(f0_method="dsp", match_profile_formants=False),
    )

    # 100 → 400 Hz son 24 semitonos, pero el ajuste se limita a 4.
    assert result.pitch_semitones_applied == pytest.approx(4.0)
    assert any("limitó" in warning for warning in result.warnings)


def test_rvc_backend_maps_parameters(tmp_path: Path, monkeypatch) -> None:
    service, _ = _service(tmp_path)
    checkpoint = tmp_path / "voz.pth"
    checkpoint.write_bytes(b"fake")
    index = tmp_path / "voz.index"
    index.write_bytes(b"contract-only index")
    voice = VoiceProfile(voice_id="voz", name="Voz", model_path=checkpoint, index_path=index)

    calls: dict[str, object] = {}

    class FakeInference:
        def __init__(self, device: str | None = None) -> None:
            calls["device"] = device

        def load_model(self, path: str, index_path: str = "") -> None:
            calls["model"] = path
            calls["index"] = index_path

        def set_params(self, **kwargs: object) -> None:
            calls["params"] = kwargs

        def infer_file(self, source: str, target: str) -> None:
            calls["infer"] = (source, target)
            shutil.copyfile(source, target)

        def unload_model(self) -> None:
            calls["unloaded"] = True

    monkeypatch.setattr(
        VoiceConversionService, "_rvc_runtime_available", staticmethod(lambda: True)
    )
    monkeypatch.setattr(VoiceConversionService, "_import_rvc", staticmethod(lambda: FakeInference))

    result = service.convert(
        _source(tmp_path, seconds=1.0),
        voice=voice,
        output_path=tmp_path / "out.wav",
        params=ConversionParams(
            engine="rvc",
            pitch_shift=5.0,
            index_rate=0.5,
            filter_radius=4,
            rms_mix_rate=0.3,
            protect=0.2,
            f0_method="rmvpe",
        ),
    )

    params = calls["params"]
    assert result.engine == "rvc"
    assert calls["model"] == str(checkpoint)
    assert calls["index"] == str(index)
    assert calls["unloaded"] is True
    assert all(not Path(path).exists() for path in calls["infer"])
    assert result.duration_ms == 1000
    assert params["f0up_key"] == 5
    assert params["f0method"] == "rmvpe"
    assert params["index_rate"] == pytest.approx(0.5)
    assert params["filter_radius"] == 4
    assert params["rms_mix_rate"] == pytest.approx(0.3)
    assert params["protect"] == pytest.approx(0.2)
    assert params["resample_sr"] == 44_100


def test_rvc_requires_a_checkpoint_when_fallback_is_disabled(tmp_path: Path) -> None:
    service, registry = _service(tmp_path, rvc_fallback_to_dsp=False)

    with pytest.raises(VoiceConversionError) as error:
        service.convert(
            _source(tmp_path, seconds=1.0),
            voice=registry.get("neutro"),
            output_path=tmp_path / "out.wav",
            params=ConversionParams(engine="rvc"),
        )

    assert "checkpoint" in error.value.message


def test_rvc_falls_back_to_dsp_when_runtime_is_missing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        VoiceConversionService, "_rvc_runtime_available", staticmethod(lambda: False)
    )
    service, _ = _service(tmp_path)
    checkpoint = tmp_path / "voz.pth"
    checkpoint.write_bytes(b"fake")
    voice = VoiceProfile(voice_id="voz", name="Voz", model_path=checkpoint)

    result = service.convert(
        _source(tmp_path, seconds=1.0),
        voice=voice,
        output_path=tmp_path / "out.wav",
        params=ConversionParams(engine="rvc", pitch_shift=2.0, f0_method="dsp"),
    )

    assert result.engine == "dsp"
    assert any("Runtime de RVC" in warning for warning in result.warnings)


def test_rvc_without_fallback_raises_engine_unavailable(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        VoiceConversionService, "_rvc_runtime_available", staticmethod(lambda: False)
    )
    service, _ = _service(tmp_path, rvc_fallback_to_dsp=False)
    checkpoint = tmp_path / "voz.pth"
    checkpoint.write_bytes(b"fake")

    with pytest.raises(EngineUnavailableError):
        service.convert(
            _source(tmp_path, seconds=1.0),
            voice=VoiceProfile(voice_id="voz", name="Voz", model_path=checkpoint),
            output_path=tmp_path / "out.wav",
            params=ConversionParams(engine="rvc", f0_method="dsp"),
        )


def test_short_audio_is_rejected(tmp_path: Path) -> None:
    service, registry = _service(tmp_path)
    short = save_audio(
        tmp_path / "corto.wav",
        AudioClip(samples=np.zeros(1000, dtype=np.float32), sample_rate=44_100),
    )

    with pytest.raises(VoiceConversionError):
        service.convert(
            short,
            voice=registry.get("neutro"),
            output_path=tmp_path / "out.wav",
            params=ConversionParams(engine="mock"),
        )


def test_missing_source_is_rejected(tmp_path: Path) -> None:
    service, registry = _service(tmp_path)

    with pytest.raises(VoiceConversionError):
        service.convert(
            tmp_path / "no-existe.wav",
            voice=registry.get("neutro"),
            output_path=tmp_path / "out.wav",
        )


def test_merge_segments_from_transcript() -> None:
    payload = {
        "segments": [
            {"id": 0, "start_ms": 0, "end_ms": 500},
            {"id": 1, "start_ms": 700, "end_ms": 1200},
            {"id": 2, "start_ms": 1500, "end_ms": 1500},  # inválido, se descarta
            {"id": 3},
        ]
    }

    windows = merge_segments_from_transcript(payload)

    assert [window.id for window in windows] == [0, 1]
    assert windows[1].start_ms == 700


def test_overlapping_windows_are_merged(tmp_path: Path) -> None:
    service, _ = _service(tmp_path)
    clip = make_voiced_clip(seconds=3.0)

    merged = service._prepare_windows(
        clip,
        [SegmentWindow(0, 1000), SegmentWindow(800, 1500), SegmentWindow(2000, 2600)],
    )

    assert [(window.start_ms, window.end_ms) for window in merged] == [(0, 1500), (2000, 2600)]


def test_describe_reports_engine_and_f0_methods(tmp_path: Path) -> None:
    service, _ = _service(tmp_path)

    described = service.describe()

    assert described["engine"] == "dsp"
    assert described["ready"] is True
    assert described["f0_methods"]["dsp"] is True
    assert described["profiles"] >= 1


def test_profile_f0_match_is_skipped_without_reliable_voice(tmp_path: Path) -> None:
    service, _ = _service(tmp_path)
    # Ruido blanco: sin periodicidad clara, la mediana de F0 no es fiable.
    rng = np.random.default_rng(3)
    noisy = save_audio(
        tmp_path / "ruido.wav",
        AudioClip(
            samples=(0.1 * rng.standard_normal(44_100)).astype(np.float32), sample_rate=44_100
        ),
    )
    voice = VoiceProfile(voice_id="perfil", name="Perfil", f0_median_hz=300.0)

    result = service.convert(
        noisy,
        voice=voice,
        output_path=tmp_path / "out.wav",
        params=ConversionParams(f0_method="dsp", match_profile_formants=False),
    )

    assert result.pitch_semitones_applied == 0.0
    assert any("Poca voz" in warning for warning in result.warnings)


@pytest.mark.parametrize("requested", ["rvc", "auto"])
@pytest.mark.parametrize("profile_kind", ["builtin", "reference", "missing_file"])
def test_missing_selected_checkpoint_falls_back_to_dsp(
    tmp_path: Path, monkeypatch, requested: str, profile_kind: str
) -> None:
    service, registry = _service(tmp_path)
    monkeypatch.setattr(
        VoiceConversionService, "_rvc_runtime_available", staticmethod(lambda: True)
    )
    if profile_kind == "builtin":
        voice = registry.get("neutro")
    else:
        voice = VoiceProfile(
            voice_id="selected",
            name="Selected",
            source="reference" if profile_kind == "reference" else "manifest",
            model_path=tmp_path / "missing.pth" if profile_kind == "missing_file" else None,
        )

    def unexpected_import():
        pytest.fail("Missing selected checkpoint must not import RVC")

    monkeypatch.setattr(VoiceConversionService, "_import_rvc", staticmethod(unexpected_import))
    result = service.convert(
        _source(tmp_path, seconds=0.3),
        voice=voice,
        output_path=tmp_path / "fallback.wav",
        params=ConversionParams(engine=requested, f0_method="dsp", match_profile_f0=False),
    )

    assert result.engine == "dsp"
    assert result.device == "cpu"
    assert result.duration_ms == 300
    assert result.output_path.is_file()
    assert any("checkpoint" in warning and "DSP" in warning for warning in result.warnings)


@pytest.mark.parametrize("selection", ["request", "settings"])
def test_auto_allows_missing_model_even_with_strict_rvc_setting(
    tmp_path: Path, monkeypatch, selection: str
) -> None:
    service, registry = _service(
        tmp_path,
        voice_engine="auto" if selection == "settings" else "rvc",
        rvc_fallback_to_dsp=False,
    )
    monkeypatch.setattr(
        VoiceConversionService, "_rvc_runtime_available", staticmethod(lambda: True)
    )
    # Un modelo de otro perfil no hace convertible el perfil seleccionado.
    (registry.root).mkdir(parents=True, exist_ok=True)
    (registry.root / "other.pth").write_bytes(b"contract-only other profile")

    result = service.convert(
        _source(tmp_path, seconds=0.3),
        voice=None,
        output_path=tmp_path / "auto.wav",
        params=ConversionParams(
            engine="auto" if selection == "request" else None,
            f0_method="dsp",
        ),
    )

    assert result.engine == "dsp"
    assert result.voice_id == "neutro"
    assert any("checkpoint" in warning for warning in result.warnings)


@pytest.mark.parametrize("selection", ["request", "settings"])
def test_auto_allows_missing_runtime_even_with_strict_rvc_setting(
    tmp_path: Path, monkeypatch, selection: str
) -> None:
    service, _ = _service(
        tmp_path,
        voice_engine="auto" if selection == "settings" else "rvc",
        rvc_fallback_to_dsp=False,
    )
    checkpoint = tmp_path / "contract-only.pth"
    checkpoint.write_bytes(b"contract-only checkpoint")
    voice = VoiceProfile(voice_id="selected", name="Selected", model_path=checkpoint)
    monkeypatch.setattr(
        VoiceConversionService, "_rvc_runtime_available", staticmethod(lambda: False)
    )

    result = service.convert(
        _source(tmp_path, seconds=0.3),
        voice=voice,
        output_path=tmp_path / "auto.wav",
        params=ConversionParams(
            engine="auto" if selection == "request" else None,
            f0_method="dsp",
        ),
    )

    assert result.engine == "dsp"
    assert result.device == "cpu"
    assert any("Runtime de RVC" in warning for warning in result.warnings)


@pytest.mark.parametrize("selection", ["request", "settings"])
def test_forced_rvc_missing_model_is_strict_without_fallback(
    tmp_path: Path, selection: str
) -> None:
    service, _ = _service(
        tmp_path,
        voice_engine="rvc" if selection == "settings" else "dsp",
        rvc_fallback_to_dsp=False,
    )
    with pytest.raises(VoiceConversionError, match="checkpoint"):
        service.convert(
            _source(tmp_path, seconds=0.3),
            voice=VoiceProfile(
                voice_id="missing", name="Missing", model_path=tmp_path / "missing.pth"
            ),
            output_path=tmp_path / "strict.wav",
            params=ConversionParams(engine="rvc" if selection == "request" else None),
        )


@pytest.mark.parametrize(
    ("requested", "fallback", "expected_engine"),
    [("rvc", True, "dsp"), ("auto", False, "dsp"), ("rvc", False, None)],
)
def test_runtime_import_failure_obeys_fallback_policy(
    tmp_path: Path, monkeypatch, requested: str, fallback: bool, expected_engine: str | None
) -> None:
    service, _ = _service(tmp_path, rvc_fallback_to_dsp=fallback)
    checkpoint = tmp_path / "contract-only.pth"
    checkpoint.write_bytes(b"contract-only checkpoint")
    voice = VoiceProfile(voice_id="selected", name="Selected", model_path=checkpoint)
    monkeypatch.setattr(
        VoiceConversionService, "_rvc_runtime_available", staticmethod(lambda: True)
    )

    def broken_import():
        raise EngineUnavailableError("Missing runtime dependency")

    monkeypatch.setattr(VoiceConversionService, "_import_rvc", staticmethod(broken_import))
    kwargs = {
        "voice": voice,
        "output_path": tmp_path / "out.wav",
        "params": ConversionParams(engine=requested, f0_method="dsp"),
    }
    source = _source(tmp_path, seconds=0.3)
    if expected_engine is None:
        with pytest.raises(EngineUnavailableError):
            service.convert(source, **kwargs)
        assert not kwargs["output_path"].exists()
    else:
        result = service.convert(source, **kwargs)
        assert result.engine == expected_engine
        assert result.device == "cpu"
        assert any("al importar" in warning for warning in result.warnings)


def test_inference_failure_is_not_silently_reported_as_rvc_or_dsp(
    tmp_path: Path, monkeypatch
) -> None:
    service, _ = _service(tmp_path)
    checkpoint = tmp_path / "contract-only.pth"
    checkpoint.write_bytes(b"contract-only checkpoint")
    voice = VoiceProfile(voice_id="selected", name="Selected", model_path=checkpoint)
    calls = []

    class FailingRuntime:
        def __init__(self, **kwargs: object) -> None:
            pass

        def load_model(self, *args: object, **kwargs: object) -> None:
            pass

        def set_params(self, **kwargs: object) -> None:
            pass

        def infer_file(self, source: str, target: str) -> None:
            calls.extend([Path(source), Path(target)])
            raise RuntimeError("inference failed")

        def unload_model(self) -> None:
            calls.append("unloaded")

    monkeypatch.setattr(
        VoiceConversionService, "_rvc_runtime_available", staticmethod(lambda: True)
    )
    monkeypatch.setattr(VoiceConversionService, "_import_rvc", staticmethod(lambda: FailingRuntime))
    with pytest.raises(VoiceConversionError, match="inference failed"):
        service.convert(
            _source(tmp_path, seconds=0.3),
            voice=voice,
            output_path=tmp_path / "out.wav",
            params=ConversionParams(engine="rvc", f0_method="dsp"),
        )

    assert calls[-1] == "unloaded"
    assert all(not path.exists() for path in calls[:2])
    assert not (tmp_path / "out.wav").exists()
