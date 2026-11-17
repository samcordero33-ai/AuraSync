"""Tests de integración de la Fase 2: transcripción y traducción por HTTP."""

from __future__ import annotations

from itertools import pairwise

from fastapi.testclient import TestClient

AUDIO = "/api/v1/audio"
TEXT = "/api/v1/text"


def _separate(client: TestClient, job_id: str) -> None:
    response = client.post(f"{AUDIO}/separate", json={"job_id": job_id})
    assert response.status_code == 200, response.text


def test_transcribe_returns_word_level_timestamps(client: TestClient, uploaded_job: str) -> None:
    _separate(client, uploaded_job)

    response = client.post(f"{AUDIO}/transcribe", json={"job_id": uploaded_job})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["job_id"] == uploaded_job
    assert body["language"] == "en"
    assert body["duration_ms"] == 1000
    assert body["segments"], "debe haber al menos un segmento"
    assert body["words"], "debe haber palabras alineadas"

    for word in body["words"]:
        assert isinstance(word["start_ms"], int)
        assert word["end_ms"] >= word["start_ms"]
        assert word["start_ms"] >= 0
    for previous, current in pairwise(body["words"]):
        assert current["start_ms"] >= previous["start_ms"]


def test_transcribe_requires_separated_stems(client: TestClient, uploaded_job: str) -> None:
    response = client.post(f"{AUDIO}/transcribe", json={"job_id": uploaded_job})

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "job_not_found"


def test_transcribe_persists_and_retrieves_transcript(
    client: TestClient, uploaded_job: str
) -> None:
    _separate(client, uploaded_job)

    assert client.get(f"{AUDIO}/jobs/{uploaded_job}/transcript").status_code == 404

    created = client.post(f"{AUDIO}/transcribe", json={"job_id": uploaded_job}).json()

    stored = client.get(f"{AUDIO}/jobs/{uploaded_job}/transcript")
    assert stored.status_code == 200
    assert stored.json()["segments"] == created["segments"]


def test_transcribe_can_skip_persistence(client: TestClient, uploaded_job: str) -> None:
    _separate(client, uploaded_job)

    client.post(f"{AUDIO}/transcribe", json={"job_id": uploaded_job, "save": False})

    assert client.get(f"{AUDIO}/jobs/{uploaded_job}/transcript").status_code == 404


def test_transcribe_accepts_path_inside_data_dir(client: TestClient, uploaded_job: str) -> None:
    _separate(client, uploaded_job)
    storage_root = client.app.state.storage.root  # type: ignore[attr-defined]
    source = storage_root / uploaded_job / "stems" / "vocals.wav"

    response = client.post(f"{AUDIO}/transcribe", json={"path": str(source)})

    assert response.status_code == 200, response.text
    assert response.json()["job_id"] is None


def test_transcribe_rejects_path_outside_data_dir(client: TestClient) -> None:
    response = client.post(f"{AUDIO}/transcribe", json={"path": "/etc/passwd"})

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "forbidden_path"


def test_transcribe_requires_exactly_one_source(client: TestClient) -> None:
    assert client.post(f"{AUDIO}/transcribe", json={}).status_code == 422
    assert (
        client.post(
            f"{AUDIO}/transcribe", json={"job_id": "a" * 32, "path": "/tmp/x.wav"}
        ).status_code
        == 422
    )


def test_translate_roundtrip_keeps_intervals(client: TestClient, uploaded_job: str) -> None:
    _separate(client, uploaded_job)
    transcript = client.post(f"{AUDIO}/transcribe", json={"job_id": uploaded_job}).json()

    response = client.post(f"{TEXT}/translate", json={"transcription": transcript})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["provider"] == "passthrough"
    assert body["target_language"] == "es-419"
    assert len(body["segments"]) == len(transcript["segments"])
    assert [segment["start_ms"] for segment in body["segments"]] == [
        segment["start_ms"] for segment in transcript["segments"]
    ]
    assert [segment["end_ms"] for segment in body["segments"]] == [
        segment["end_ms"] for segment in transcript["segments"]
    ]
    for segment in body["segments"]:
        assert segment["text"]
        assert segment["words"]
        assert segment["speed_factor"] > 0


def test_translate_rejects_empty_segments(client: TestClient) -> None:
    response = client.post(
        f"{TEXT}/translate", json={"transcription": {"language": "en", "segments": []}}
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_translate_rejects_incoherent_timestamps(client: TestClient) -> None:
    payload = {
        "transcription": {
            "language": "en",
            "segments": [{"id": 0, "start_ms": 500, "end_ms": 100, "text": "hola"}],
        }
    }

    response = client.post(f"{TEXT}/translate", json=payload)

    assert response.status_code == 422
