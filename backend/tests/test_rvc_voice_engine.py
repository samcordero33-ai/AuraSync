"""Contrato del adaptador RVC con runtimes inyectados, no inferencia neuronal real."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from backend.app.core.config import Settings
from backend.app.core.exceptions import EngineUnavailableError, VoiceConversionError
from backend.app.services.audio_io import AudioClip, load_audio, save_audio
from backend.app.services.rvc_voice_engine import RvcVoiceEngine
from backend.app.services.voice_conversion_service import ConversionParams
from backend.app.services.voice_models import VoiceProfile
from backend.tests.utils import make_voiced_clip


@pytest.fixture
def voice(tmp_path: Path) -> VoiceProfile:
    checkpoint = tmp_path / "contract-only.pth"
    checkpoint.write_bytes(b"not a real checkpoint: injected runtime contract test")
    index = tmp_path / "contract-only.index"
    index.write_bytes(b"not a real FAISS index")
    return VoiceProfile(
        voice_id="contract", name="Contract", model_path=checkpoint, index_path=index
    )


def test_engine_wires_parameters_and_returns_runtime_output(voice: VoiceProfile) -> None:
    calls = {}

    class Runtime:
        def __init__(self, *, device: str) -> None:
            calls["device"] = device

        def load_model(self, path: str, *, index_path: str) -> None:
            calls["model"] = path
            calls["index"] = index_path

        def set_params(self, **kwargs: object) -> None:
            calls["params"] = kwargs

        def infer_file(self, source: str, target: str) -> None:
            calls["files"] = (Path(source), Path(target))
            original = load_audio(Path(source), mono=True)
            # Un resultado diferente prueba que se lee la salida del runtime.
            output = AudioClip(samples=original.mono * 0.5, sample_rate=original.sample_rate)
            save_audio(Path(target), output)

        def unload_model(self) -> None:
            calls["unloaded"] = True
            assert all(path.is_file() for path in calls["files"])

    engine = RvcVoiceEngine(Settings(), runtime_factory=Runtime)
    clip = make_voiced_clip(seconds=0.3)
    result = engine.convert(
        clip,
        voice,
        ConversionParams(
            pitch_shift=1.0,
            index_rate=0.4,
            filter_radius=5,
            rms_mix_rate=0.6,
            protect=0.15,
            f0_method="pyin",
        ),
        pitch_semitones=7.6,
        device="cuda:0",
    )

    assert engine.engine == "rvc"
    assert engine.available()
    assert calls["device"] == "cuda:0"
    assert calls["model"] == str(voice.model_path)
    assert calls["index"] == str(voice.index_path)
    assert calls["params"] == {
        "f0up_key": 8,
        "f0method": "harvest",
        "index_rate": 0.4,
        "filter_radius": 5,
        "resample_sr": clip.sample_rate,
        "rms_mix_rate": 0.6,
        "protect": 0.15,
    }
    assert result.sample_rate == clip.sample_rate
    assert result.channels == 1
    assert result.frames == clip.frames
    assert np.allclose(result.mono, clip.mono * 0.5, atol=3e-5)
    assert calls["unloaded"]
    assert all(not path.exists() for path in calls["files"])


def test_optional_index_and_runtime_without_unload_are_supported(voice: VoiceProfile) -> None:
    profile = VoiceProfile(voice_id=voice.voice_id, name=voice.name, model_path=voice.model_path)
    calls = {}

    def infer(source: str, target: str) -> None:
        original = load_audio(Path(source))
        # El runtime puede producir una frecuencia distinta de la solicitada.
        save_audio(Path(target), original.resampled(22_050).to_channels(2))

    runtime = SimpleNamespace(
        load_model=lambda path, **kwargs: calls.update(kwargs),
        set_params=lambda **kwargs: None,
        infer_file=infer,
    )
    engine = RvcVoiceEngine(Settings(), runtime_factory=lambda **kwargs: runtime)
    clip = make_voiced_clip(seconds=0.3)

    converted = engine.convert(clip, profile, ConversionParams(), 0, "cpu")

    assert calls["index_path"] == ""
    assert converted.sample_rate == clip.sample_rate
    assert converted.channels == 1
    assert converted.duration_seconds == pytest.approx(clip.duration_seconds, abs=1e-4)


@pytest.mark.parametrize("stage", ["load", "params", "infer", "missing_output", "decode"])
def test_unload_and_temporary_cleanup_on_failure(voice: VoiceProfile, stage: str) -> None:
    calls = {}

    class Runtime:
        def __init__(self, **kwargs: object) -> None:
            calls["created"] = True

        def load_model(self, path: str, **kwargs: object) -> None:
            if stage == "load":
                raise RuntimeError("load failed")

        def set_params(self, **kwargs: object) -> None:
            if stage == "params":
                raise RuntimeError("params failed")

        def infer_file(self, source: str, target: str) -> None:
            calls["files"] = (Path(source), Path(target))
            if stage == "infer":
                raise RuntimeError("infer failed")
            if stage == "decode":
                Path(target).write_bytes(b"not audio")

        def unload_model(self) -> None:
            calls["unloaded"] = calls.get("unloaded", 0) + 1

    engine = RvcVoiceEngine(Settings(), runtime_factory=Runtime)
    with pytest.raises(VoiceConversionError) as error:
        engine.convert(make_voiced_clip(seconds=0.3), voice, ConversionParams(), 0, "cpu")

    assert calls["created"]
    assert calls["unloaded"] == 1
    assert error.value.details["voice_id"] == voice.voice_id
    if stage == "missing_output":
        assert "no generó" in error.value.message
    if "files" in calls:
        assert all(not path.exists() for path in calls["files"])


def test_cleanup_failure_does_not_mask_inference_error(voice: VoiceProfile, caplog) -> None:
    def fail_inference(*args: object) -> None:
        raise RuntimeError("original inference failure")

    def fail_unload() -> None:
        raise RuntimeError("cleanup failure")

    runtime = SimpleNamespace(
        load_model=lambda *args, **kwargs: None,
        set_params=lambda **kwargs: None,
        infer_file=fail_inference,
        unload_model=fail_unload,
    )
    engine = RvcVoiceEngine(Settings(), runtime_factory=lambda **kwargs: runtime)
    with pytest.raises(VoiceConversionError, match="original inference failure"):
        engine.convert(make_voiced_clip(seconds=0.3), voice, ConversionParams(), 0, "cpu")

    assert "no pudo liberar" in caplog.text


@pytest.mark.parametrize("model_path", [None, Path("missing.pth")])
def test_missing_checkpoint_fails_before_loading_runtime(model_path: Path | None) -> None:
    calls = []
    engine = RvcVoiceEngine(Settings(), runtime_factory=lambda **kwargs: calls.append(kwargs))
    voice = VoiceProfile(voice_id="missing", name="Missing", model_path=model_path)

    with pytest.raises(VoiceConversionError, match="checkpoint"):
        engine.convert(make_voiced_clip(seconds=0.3), voice, ConversionParams(), 0, "cpu")

    assert calls == []


def test_runtime_import_is_lazy_and_missing_runtime_is_explicit(
    voice: VoiceProfile, monkeypatch
) -> None:
    calls = []

    def missing_runtime():
        calls.append("import")
        raise EngineUnavailableError("Runtime de RVC no disponible")

    monkeypatch.setattr(RvcVoiceEngine, "import_runtime", staticmethod(missing_runtime))
    monkeypatch.setattr(RvcVoiceEngine, "runtime_available", staticmethod(lambda: False))
    engine = RvcVoiceEngine(Settings())

    assert not engine.available()
    assert calls == []
    with pytest.raises(EngineUnavailableError):
        engine.convert(make_voiced_clip(seconds=0.3), voice, ConversionParams(), 0, "cpu")
    assert calls == ["import"]


def test_import_error_is_wrapped_as_engine_unavailable(monkeypatch) -> None:
    import builtins

    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "rvc_python.infer":
            raise ImportError("missing optional runtime dependency")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    with pytest.raises(EngineUnavailableError, match="requirements-rvc.txt") as error:
        RvcVoiceEngine.import_runtime()
    assert isinstance(error.value.__cause__, ImportError)


@pytest.mark.parametrize("present", [True, False])
def test_runtime_probe_uses_package_spec_without_import(present: bool, monkeypatch) -> None:
    monkeypatch.setattr(
        "backend.app.services.rvc_voice_engine.importlib.util.find_spec",
        lambda name: object() if present else None,
    )
    assert RvcVoiceEngine.runtime_available() is present


@pytest.mark.parametrize("error", [ImportError, ValueError])
def test_runtime_probe_handles_invalid_package_spec(error, monkeypatch) -> None:
    def invalid_spec(name):
        raise error("invalid spec")

    monkeypatch.setattr(
        "backend.app.services.rvc_voice_engine.importlib.util.find_spec", invalid_spec
    )
    assert not RvcVoiceEngine.runtime_available()


@pytest.mark.parametrize(
    ("requested", "default", "expected"),
    [
        ("rmvpe", "dsp", "rmvpe"),
        ("crepe", "rmvpe", "crepe"),
        ("dsp", "rmvpe", "pm"),
        ("pyin", "rmvpe", "harvest"),
        ("auto", "pyin", "harvest"),
        ("auto", "dsp", "pm"),
        ("auto", "auto", "rmvpe"),
    ],
)
def test_f0_method_translation(requested: str, default: str, expected: str) -> None:
    engine = RvcVoiceEngine(Settings(rvc_f0_method=default))
    assert engine.f0_method(requested) == expected
