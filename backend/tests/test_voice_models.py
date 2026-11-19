"""Tests del catálogo de perfiles de voz y del índice vectorial."""

from __future__ import annotations

import json

import numpy as np
import pytest

from backend.app.core.exceptions import InvalidPayloadError, VoiceNotFoundError
from backend.app.services.f0 import F0Extractor
from backend.app.services.voice_models import (
    BUILTIN_VOICE_ID,
    VoiceIndex,
    VoiceProfile,
    VoiceRegistry,
    describe_profiles,
)
from backend.tests.utils import write_voiced_wav


@pytest.fixture()
def registry(tmp_path) -> VoiceRegistry:
    """Registro apuntando a un directorio temporal y con F0 rápido (dsp)."""
    return VoiceRegistry(tmp_path / "voices", f0_extractor=F0Extractor(default_method="dsp"))


def test_registry_always_offers_the_neutral_profile(registry: VoiceRegistry) -> None:
    profiles = registry.list()

    assert [profile.voice_id for profile in profiles] == [BUILTIN_VOICE_ID]
    assert registry.get(BUILTIN_VOICE_ID).rvc_ready is False
    assert registry.stats()["profiles"] == 1


def test_registry_discovers_checkpoints_and_indexes(registry: VoiceRegistry) -> None:
    models_dir = registry.root
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "narrador.pth").write_bytes(b"fake-checkpoint")
    (models_dir / "narrador.index").write_bytes(b"fake-index")

    registry.reload()
    profile = registry.get("narrador")

    assert profile.rvc_ready is True
    assert profile.has_index is True
    assert profile.source == "discovered"
    assert profile.name == "Narrador"


def test_registry_reads_the_manifest(registry: VoiceRegistry) -> None:
    models_dir = registry.root
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "doblaje.pth").write_bytes(b"fake")
    (models_dir / "voices.json").write_text(
        json.dumps(
            {
                "voices": [
                    {
                        "id": "doblaje",
                        "name": "Doblaje ES",
                        "description": "Voz principal",
                        "model": "doblaje.pth",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    registry.reload()
    profile = registry.get("doblaje")

    assert profile.name == "Doblaje ES"
    assert profile.description == "Voz principal"
    assert profile.model_path is not None and profile.model_path.name == "doblaje.pth"


def test_unknown_voice_raises_not_found(registry: VoiceRegistry) -> None:
    with pytest.raises(VoiceNotFoundError) as error:
        registry.get("inexistente")

    assert error.value.details["available"] == [BUILTIN_VOICE_ID]


def test_build_from_reference_analyses_and_persists(registry: VoiceRegistry, tmp_path) -> None:
    reference = write_voiced_wav(tmp_path / "ref.wav", seconds=1.5, f0=150.0)

    profile = registry.build_from_reference(reference, voice_id="clon_01", name="Clon 01")

    assert profile.f0_median_hz == pytest.approx(150.0, abs=5.0)
    assert profile.timbre is not None and profile.timbre.size == 40
    assert profile.source == "reference"
    assert (registry.root / "clon_01.profile.json").is_file()
    assert registry.index.size >= 1

    # La caché se relee al recargar el registro: no se reanaliza el audio.
    registry.reload()
    assert registry.get("clon_01").f0_median_hz == pytest.approx(profile.f0_median_hz)


def test_build_from_reference_rejects_bad_input(registry: VoiceRegistry, tmp_path) -> None:
    with pytest.raises(InvalidPayloadError):
        registry.build_from_reference(tmp_path / "no-existe.wav", voice_id="x1")

    short = write_voiced_wav(tmp_path / "corto.wav", seconds=0.2, f0=120.0)
    with pytest.raises(InvalidPayloadError):
        registry.build_from_reference(short, voice_id="x2")

    reference = write_voiced_wav(tmp_path / "ok.wav", seconds=1.0, f0=120.0)
    with pytest.raises(InvalidPayloadError):
        registry.build_from_reference(reference, voice_id="id con espacios")


def test_best_match_finds_the_closest_timbre(registry: VoiceRegistry, tmp_path) -> None:
    registry.build_from_reference(
        write_voiced_wav(tmp_path / "grave.wav", seconds=1.0, f0=110.0, formant_hz=500.0),
        voice_id="grave",
    )
    registry.build_from_reference(
        write_voiced_wav(tmp_path / "aguda.wav", seconds=1.0, f0=210.0, formant_hz=2400.0),
        voice_id="aguda",
    )
    query = registry.get("aguda").timbre

    assert registry.best_match(query) is not None
    assert registry.best_match(query).voice_id == "aguda"


def test_index_falls_back_to_numpy(monkeypatch) -> None:
    index = VoiceIndex()
    monkeypatch.setattr(VoiceIndex, "_build_faiss", lambda self, matrix: None)
    profiles = [
        VoiceProfile(voice_id="a", name="A", timbre=np.array([1.0, 0.0], dtype=np.float32)),
        VoiceProfile(voice_id="b", name="B", timbre=np.array([0.0, 1.0], dtype=np.float32)),
    ]

    index.build(profiles)
    voice_id, score, blended = index.search(np.array([0.9, 0.1], dtype=np.float32))

    assert index.backend == "numpy"
    assert voice_id == "a"
    assert score >= 0.89
    assert blended is not None and blended.shape == (2,)


def test_index_search_without_vectors_returns_nothing() -> None:
    index = VoiceIndex()
    index.build([VoiceProfile(voice_id="x", name="X")])

    assert index.search(np.zeros(3, dtype=np.float32)) == (None, 0.0, None)
    assert index.search(None) == (None, 0.0, None)


def test_index_rate_interpolates_the_vector() -> None:
    index = VoiceIndex()
    index.build(
        [VoiceProfile(voice_id="a", name="A", timbre=np.array([1.0, 0.0], dtype=np.float32))]
    )

    _, _, pure = index.search(np.array([0.0, 1.0], dtype=np.float32), index_rate=1.0)
    _, _, mixed = index.search(np.array([0.0, 1.0], dtype=np.float32), index_rate=0.0)

    assert pure is not None and mixed is not None
    assert pure[0] > mixed[0]  # con index_rate=1 domina el vector del catálogo
    assert mixed[1] == pytest.approx(1.0)


def test_describe_profiles_adds_distance_to_reference(registry: VoiceRegistry, tmp_path) -> None:
    registry.build_from_reference(
        write_voiced_wav(tmp_path / "a.wav", seconds=1.0, f0=120.0, formant_hz=700.0),
        voice_id="a",
    )
    registry.build_from_reference(
        write_voiced_wav(tmp_path / "b.wav", seconds=1.0, f0=120.0, formant_hz=2000.0),
        voice_id="b",
    )

    described = describe_profiles(registry.list(), reference=registry.get("a"))

    distances = {item["voice_id"]: item.get("timbre_distance_db") for item in described}
    assert distances["a"] == pytest.approx(0.0, abs=0.01)
    assert distances["b"] is not None and distances["b"] > 0.5
