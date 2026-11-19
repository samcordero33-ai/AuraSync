"""Fixtures compartidas por la suite de tests.

Los tests corren con motores ``mock``: no se descarga ningún modelo y el flujo
HTTP completo (subida → separación → transcripción → conversión → mezcla) se
valida en segundos. La fixture ``dsp_client`` levanta el mismo backend con el
motor de conversión real por procesado de señal, que tampoco necesita pesos.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import get_settings
from backend.tests.utils import make_tone_wav


def build_app(monkeypatch, tmp_path, **overrides):
    """Crea la aplicación con un directorio de datos aislado y los motores indicados."""
    env = {
        "AURASYNC_ENGINE": "mock",
        "AURASYNC_TRANSCRIPTION_ENGINE": "mock",
        "AURASYNC_TRANSLATION_PROVIDER": "passthrough",
        "AURASYNC_VOICE_ENGINE": "mock",
        "AURASYNC_VOICE_MODELS_DIR": str(tmp_path / "voices"),
        "AURASYNC_DATA_DIR": str(tmp_path / "data"),
        "AURASYNC_LOG_LEVEL": "WARNING",
    }
    env.update({key: str(value) for key, value in overrides.items()})
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    get_settings.cache_clear()
    from backend.app.main import create_app

    return create_app(get_settings())


@pytest.fixture()
def client(tmp_path, monkeypatch) -> Iterator[TestClient]:
    """Cliente HTTP con motores mock (todo el pipeline en milisegundos)."""
    application = build_app(monkeypatch, tmp_path)
    with TestClient(application) as test_client:
        yield test_client
    get_settings.cache_clear()


@pytest.fixture()
def dsp_client(tmp_path, monkeypatch) -> Iterator[TestClient]:
    """Cliente con el backend DSP real de conversión de voz."""
    application = build_app(monkeypatch, tmp_path, AURASYNC_VOICE_ENGINE="dsp")
    with TestClient(application) as test_client:
        yield test_client
    get_settings.cache_clear()


@pytest.fixture()
def wav_bytes() -> bytes:
    """Un segundo de tono a 440 Hz en WAV PCM 16 bits."""
    return make_tone_wav(seconds=1.0)


@pytest.fixture()
def uploaded_job(client: TestClient, wav_bytes: bytes) -> str:
    """Sube un WAV de prueba y devuelve su ``job_id``."""
    response = client.post(
        "/api/v1/audio/upload",
        files={"file": ("tono.wav", wav_bytes, "audio/wav")},
    )
    assert response.status_code == 201, response.text
    return response.json()["job_id"]


@pytest.fixture()
def separated_job(client: TestClient, uploaded_job: str) -> str:
    """Trabajo con las pistas ``vocals.wav`` e ``instrumental.wav`` ya generadas."""
    response = client.post("/api/v1/audio/separate", json={"job_id": uploaded_job})
    assert response.status_code == 200, response.text
    return uploaded_job
