"""Tests de integración del flujo de audio (subida → separación → descarga)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.services.audio_io import load_audio

API = "/api/v1/audio"


def test_upload_returns_job_id(client: TestClient, wav_bytes: bytes) -> None:
    response = client.post(f"{API}/upload", files={"file": ("tono.wav", wav_bytes, "audio/wav")})

    assert response.status_code == 201, response.text
    body = response.json()
    assert len(body["job_id"]) == 32
    assert body["filename"] == "tono.wav"
    assert body["size_bytes"] == len(wav_bytes)
    assert len(body["sha256"]) == 64
    assert body["duration_seconds"] == 1.0
    assert body["next_step"].startswith("POST /api/v1/audio/separate")


def test_upload_rejects_unsupported_extension(client: TestClient) -> None:
    response = client.post(f"{API}/upload", files={"file": ("notas.txt", b"hola", "text/plain")})

    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_media_type"


def test_upload_rejects_empty_file(client: TestClient) -> None:
    response = client.post(f"{API}/upload", files={"file": ("vacio.wav", b"", "audio/wav")})

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_payload"


def test_separate_returns_both_stems(client: TestClient, uploaded_job: str) -> None:
    response = client.post(f"{API}/separate", json={"job_id": uploaded_job})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["job_id"] == uploaded_job
    assert body["sample_rate"] == 44_100
    assert body["duration_seconds"] > 0
    assert body["realtime_factor"] >= 0
    assert body["vocals"]["name"] == "vocals"
    assert body["instrumental"]["name"] == "instrumental"
    assert body["vocals"]["path"].endswith("vocals.wav")
    assert body["instrumental"]["path"].endswith("instrumental.wav")
    assert body["vocals"]["size_bytes"] > 0
    assert body["vocals"]["download_url"].endswith(f"/jobs/{uploaded_job}/stems/vocals")
    assert len(body["stems"]) == 2


def test_separate_unknown_job_returns_404(client: TestClient) -> None:
    response = client.post(f"{API}/separate", json={"job_id": "a" * 32})

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "job_not_found"


def test_separate_mock_keeps_a_non_silent_background(client: TestClient, uploaded_job: str) -> None:
    """El modo ligero (``mock``) no puede entregar la pista instrumental vacía.

    Antes escribía un WAV de ceros: el doblaje salía con la voz sobre el vacío y
    la música y los efectos desaparecían sin avisar.
    """
    assert client.post(f"{API}/separate", json={"job_id": uploaded_job}).status_code == 200
    job_dir = Path(client.app.state.storage.root) / uploaded_job

    background = load_audio(job_dir / "stems" / "instrumental.wav")

    assert background.frames > 0
    assert background.rms_dbfs() > -45.0, "el fondo llegó en silencio"
    assert float(abs(background.samples).max()) > 0.0


def test_separate_invalid_job_id_returns_422(client: TestClient) -> None:
    response = client.post(f"{API}/separate", json={"job_id": "no-es-un-id"})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_separate_direct_one_shot(client: TestClient, wav_bytes: bytes) -> None:
    response = client.post(
        f"{API}/separate/direct",
        files={"file": ("directo.wav", wav_bytes, "audio/wav")},
        data={"model_name": "htdemucs"},
    )

    assert response.status_code == 200, response.text
    assert response.json()["model"] == "htdemucs"


def test_download_stem_before_separation_returns_404(client: TestClient, uploaded_job: str) -> None:
    response = client.get(f"{API}/jobs/{uploaded_job}/stems/vocals")

    assert response.status_code == 404


def test_download_stem_returns_wav(client: TestClient, uploaded_job: str) -> None:
    client.post(f"{API}/separate", json={"job_id": uploaded_job})

    response = client.get(f"{API}/jobs/{uploaded_job}/stems/vocals")

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.content[:4] == b"RIFF"
    assert len(response.content) > 1000


def test_job_status_reports_ready(client: TestClient, uploaded_job: str) -> None:
    assert client.get(f"{API}/jobs/{uploaded_job}").json()["ready"] is False

    client.post(f"{API}/separate", json={"job_id": uploaded_job})

    body = client.get(f"{API}/jobs/{uploaded_job}").json()
    assert body["ready"] is True
    assert {stem["name"] for stem in body["stems"]} == {"vocals", "instrumental"}


def test_delete_job_removes_files(client: TestClient, uploaded_job: str) -> None:
    assert client.delete(f"{API}/jobs/{uploaded_job}").status_code == 204
    assert client.get(f"{API}/jobs/{uploaded_job}").status_code == 404
