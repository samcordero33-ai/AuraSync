"""Regresiones HTTP: 202 real, estados, errores y resultados del worker local."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from backend.app.core.exceptions import VoiceConversionError
from backend.app.main import create_app
from backend.tests.utils import completed_conversion, wait_for_job, write_voiced_wav

CONVERT = "/api/v1/voice/convert"


@pytest.fixture()
def blocked_converter(client, monkeypatch):
    """Barrera, no sleep: la inferencia no termina hasta que el test lo permite."""
    started = threading.Event()
    release = threading.Event()
    service = client.app.state.voice_conversion
    original = service.convert

    def blocked(*args, **kwargs):
        started.set()
        if not release.wait(10):
            raise RuntimeError("El test no liberó el worker")
        return original(*args, **kwargs)

    monkeypatch.setattr(service, "convert", blocked)
    yield started, release
    release.set()


def test_post_returns_before_inference_finishes(client, separated_job, blocked_converter):
    started, release = blocked_converter
    # Deadline externo detecta una regresión a 'await convert' sin colgar la suite.
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(client.post, CONVERT, json={"job_id": separated_job})
        try:
            response = future.result(timeout=2)
            assert response.status_code == 202
            assert response.json()["job_id"] == separated_job
            assert response.json()["status"] in {"queued", "processing"}
            assert response.headers["retry-after"] == "1"
            assert started.wait(2)
            snapshot = client.get(response.json()["status_url"]).json()
            assert snapshot["status"] == "processing"
            assert snapshot["stage"] == "converting"
            assert 0 < snapshot["progress"] < 100
            assert snapshot["result"] is None
            assert snapshot["output_path"] is None
            assert snapshot["error"] is None
            assert client.get("/health").status_code == 200
        finally:
            release.set()
    completed_conversion(client, response)


def test_duplicate_active_job_is_409(client, separated_job, blocked_converter):
    started, release = blocked_converter
    accepted = client.post(CONVERT, json={"job_id": separated_job})
    assert started.wait(2)
    duplicate = client.post(CONVERT, json={"job_id": separated_job, "pitch_shift": 4})
    assert duplicate.status_code == 409
    assert duplicate.json()["error"]["code"] == "job_conflict"
    release.set()
    completed_conversion(client, accepted)


def test_second_job_stays_queued_until_worker_is_free(client, separated_job, blocked_converter):
    started, release = blocked_converter
    first = client.post(CONVERT, json={"job_id": separated_job})
    assert started.wait(2)
    source = write_voiced_wav(client.app.state.storage.root / "another.wav", seconds=0.5)
    second = client.post(CONVERT, json={"path": str(source)})
    assert second.status_code == 202
    assert second.json()["job_id"] != separated_job
    queued = client.get(second.json()["status_url"]).json()
    assert queued["status"] == "queued"
    assert queued["progress"] == 0
    release.set()
    completed_conversion(client, first)
    completed_conversion(client, second)


def test_full_queue_is_503_and_does_not_leak_new_job(client, separated_job, blocked_converter):
    started, release = blocked_converter
    client.app.state.jobs.capacity = 1
    first = client.post(CONVERT, json={"job_id": separated_job})
    assert started.wait(2)
    root = client.app.state.storage.root
    source = write_voiced_wav(root / "next.wav", seconds=0.5)
    directories_before = {path.name for path in root.iterdir() if path.is_dir()}
    refused = client.post(CONVERT, json={"path": str(source)})
    assert refused.status_code == 503
    assert refused.json()["error"]["code"] == "job_queue_full"
    assert directories_before == {path.name for path in root.iterdir() if path.is_dir()}
    release.set()
    completed_conversion(client, first)


def test_active_job_cannot_be_downloaded_mixed_or_deleted(client, separated_job, blocked_converter):
    started, release = blocked_converter
    response = client.post(CONVERT, json={"job_id": separated_job})
    assert started.wait(2)
    assert client.get(f"/api/v1/voice/jobs/{separated_job}/converted").status_code == 409
    assert client.get(f"/api/v1/voice/jobs/{separated_job}/conversion").status_code == 409
    assert client.post("/api/v1/audio/mix", json={"job_id": separated_job}).status_code == 409
    assert client.delete(f"/api/v1/audio/jobs/{separated_job}").status_code == 409
    release.set()
    completed_conversion(client, response)
    assert client.delete(f"/api/v1/audio/jobs/{separated_job}").status_code == 204
    assert client.get(f"/api/v1/jobs/{separated_job}").status_code == 404


@pytest.mark.parametrize("domain_error", [True, False])
def test_worker_failure_is_persisted_and_sanitized(
    client, separated_job, monkeypatch, domain_error
):
    def fail(*args, **kwargs):
        # Incluso un WAV parcial no debe exponerse tras el fallo.
        kwargs["output_path"].write_bytes(b"partial")
        if domain_error:
            raise VoiceConversionError("Modelo ilegible", details={"voice_id": "neutro"})
        raise RuntimeError("private traceback detail")

    monkeypatch.setattr(client.app.state.voice_conversion, "convert", fail)
    accepted = client.post(CONVERT, json={"job_id": separated_job})
    assert accepted.status_code == 202
    status = wait_for_job(client, separated_job)
    assert status["status"] == "failed"
    assert status["progress"] < 100
    assert status["result"] is None
    assert status["download_url"] is None
    assert status["output_path"] is None
    expected = "voice_conversion_failed" if domain_error else "internal_error"
    assert status["error"]["code"] == expected
    assert "private traceback detail" not in json.dumps(status)
    assert not client.app.state.storage.converted_path(separated_job).exists()
    assert client.get(f"/api/v1/voice/jobs/{separated_job}/converted").status_code == 409


def test_invalid_reference_path_rejected_before_enqueue(client, separated_job):
    response = client.post(CONVERT, json={"job_id": separated_job, "reference_path": "/etc/hosts"})
    assert response.status_code == 403
    assert client.get(f"/api/v1/jobs/{separated_job}").status_code == 404


def test_reference_analysis_runs_in_background(client, separated_job, monkeypatch):
    from backend.app.api.v1.endpoints import voice

    original = voice._resolve_voice
    started, release = threading.Event(), threading.Event()
    reference = write_voiced_wav(client.app.state.storage.root / "reference.wav", seconds=0.5)

    def resolve(*args, **kwargs):
        started.set()
        if not release.wait(10):
            raise RuntimeError("Worker bloqueado por el test")
        return original(*args, **kwargs)

    monkeypatch.setattr(voice, "_resolve_voice", resolve)
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(
            client.post, CONVERT, json={"job_id": separated_job, "reference_path": str(reference)}
        )
        try:
            accepted = future.result(timeout=2)
            assert accepted.status_code == 202
            assert started.wait(2)
            assert client.get(accepted.json()["status_url"]).json()["stage"] == "resolving_voice"
        finally:
            release.set()
    completed_conversion(client, accepted)


@pytest.mark.parametrize("job_id", ["a" * 32, "invalid", "..%2F..%2Fetc%2Fpasswd"])
def test_unknown_or_malformed_job_returns_404(client, job_id):
    assert client.get(f"/api/v1/jobs/{job_id}").status_code == 404


def test_upload_without_conversion_has_no_async_status(client, uploaded_job):
    assert client.get(f"/api/v1/jobs/{uploaded_job}").status_code == 404
    assert client.get(f"/api/v1/audio/jobs/{uploaded_job}").status_code == 200


def test_completed_status_survives_new_application(client, separated_job):
    converted = completed_conversion(client, client.post(CONVERT, json={"job_id": separated_job}))
    with TestClient(create_app(client.app.state.settings)) as restarted:
        status = restarted.get(f"/api/v1/jobs/{separated_job}").json()
        assert status["status"] == "completed"
        assert status["result"] == converted
        assert status["output_path"] == converted["output_path"]
        assert restarted.get(status["download_url"]).status_code == 200


def test_save_false_still_persists_status_and_downloadable_result(client, separated_job):
    response = client.post(CONVERT, json={"job_id": separated_job, "save": False})
    converted = completed_conversion(client, response)
    assert client.get(converted["download_url"]).status_code == 200
    assert client.get(f"/api/v1/voice/jobs/{separated_job}/conversion").status_code == 404
    assert client.app.state.storage.job_dir(separated_job).joinpath("job_status.json").is_file()


def test_terminal_job_can_be_reconverted(client, separated_job):
    completed_conversion(client, client.post(CONVERT, json={"job_id": separated_job}))
    second = client.post(CONVERT, json={"job_id": separated_job, "index_rate": 0.2})
    converted = completed_conversion(client, second)
    assert converted["params"]["index_rate"] == 0.2


def test_retry_failure_does_not_expose_previous_success(client, separated_job, monkeypatch):
    completed_conversion(client, client.post(CONVERT, json={"job_id": separated_job}))

    def fail(*args, **kwargs):
        raise VoiceConversionError("Fallo en el segundo intento")

    monkeypatch.setattr(client.app.state.voice_conversion, "convert", fail)
    response = client.post(CONVERT, json={"job_id": separated_job})
    assert response.status_code == 202
    status = wait_for_job(client, separated_job)
    assert status["status"] == "failed"
    assert status["result"] is None
    assert not client.app.state.storage.conversion_meta_path(separated_job).exists()


def test_non_default_api_prefix_is_used_in_job_links(client, separated_job):
    from backend.app.core.config import Settings

    settings = Settings(**client.app.state.settings.model_dump() | {"api_v1_prefix": "/v2"})
    with TestClient(create_app(settings)) as alternate:
        accepted = alternate.post("/v2/voice/convert", json={"job_id": separated_job})
        assert accepted.status_code == 202
        assert accepted.json()["status_url"] == f"/v2/jobs/{separated_job}"
        alternate.app.state.jobs.shutdown()
        record = alternate.get(accepted.json()["status_url"]).json()
        assert record["status"] == "completed"
        assert record["download_url"] == f"/v2/voice/jobs/{separated_job}/converted"
