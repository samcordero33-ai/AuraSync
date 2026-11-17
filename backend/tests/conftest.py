"""Fixtures compartidas por la suite de tests.

Los tests corren con ``AURASYNC_ENGINE=mock``: no se descarga ningún modelo y el
flujo HTTP completo (subida → separación → descarga) se valida en milisegundos.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import get_settings
from backend.tests.utils import make_tone_wav


@pytest.fixture()
def client(tmp_path, monkeypatch) -> Iterator[TestClient]:
    """Cliente HTTP con un directorio de datos aislado y motor mock."""
    monkeypatch.setenv("AURASYNC_ENGINE", "mock")
    monkeypatch.setenv("AURASYNC_TRANSCRIPTION_ENGINE", "mock")
    monkeypatch.setenv("AURASYNC_TRANSLATION_PROVIDER", "passthrough")
    monkeypatch.setenv("AURASYNC_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AURASYNC_LOG_LEVEL", "WARNING")
    get_settings.cache_clear()

    from backend.app.main import create_app

    application = create_app(get_settings())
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
