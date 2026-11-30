"""Ciclo de vida del worker y recuperación del estado persistido."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from backend.app.core.config import Settings
from backend.app.core.exceptions import JobQueueFullError
from backend.app.schemas.jobs import JobStatusResponse
from backend.app.services.background_jobs import BackgroundJobRunner, write_json_atomic
from backend.tests.utils import completed_conversion


@pytest.mark.parametrize("state", ["queued", "processing"])
def test_interrupted_jobs_are_failed_on_restart(client, state):
    storage = client.app.state.storage
    job_id = storage.create_job()
    record = JobStatusResponse(
        job_id=job_id,
        status=state,
        progress=30 if state == "processing" else 0,
        stage="converting" if state == "processing" else "queued",
        created_at=datetime.now(timezone.utc).isoformat(),
        updated_at=datetime.now(timezone.utc).isoformat(),
    )
    storage.converted_path(job_id).write_bytes(b"partial")
    write_json_atomic(storage.job_dir(job_id) / "job_status.json", record.model_dump(mode="json"))
    restarted = BackgroundJobRunner(storage)
    try:
        status = restarted.get(job_id)
        assert status.status == "failed"
        assert status.stage == "interrupted"
        assert status.error["code"] == "worker_interrupted"
        assert status.result is None
        assert not storage.converted_path(job_id).exists()
    finally:
        restarted.shutdown()


def test_corrupt_status_does_not_prevent_startup(client):
    storage = client.app.state.storage
    job_id = storage.create_job()
    path = storage.job_dir(job_id) / "job_status.json"
    path.write_text("{not valid json", encoding="utf-8")
    runner = BackgroundJobRunner(storage)
    try:
        status = runner.get(job_id)
        assert status.status == "failed"
        assert status.stage == "corrupt"
        assert status.error["code"] == "job_state_corrupt"
        assert (
            storage.job_dir(job_id) / "job_status.corrupt.json"
        ).read_text() == "{not valid json"
    finally:
        runner.shutdown()


def test_shutdown_drains_accepted_work_and_refuses_new_work(client, separated_job, monkeypatch):
    result = completed_conversion(
        client, client.post("/api/v1/voice/convert", json={"job_id": separated_job})
    )
    from backend.app.schemas.voice import ConvertResponse

    runner = BackgroundJobRunner(client.app.state.storage)
    started, release = threading.Event(), threading.Event()
    job_id = runner.storage.create_job()

    def work(progress):
        started.set()
        assert release.wait(10)
        return ConvertResponse(**result | {"job_id": job_id})

    closing = threading.Event()
    original_shutdown = runner._executor.shutdown

    def tracked_shutdown(*args, **kwargs):
        closing.set()
        return original_shutdown(*args, **kwargs)

    monkeypatch.setattr(runner._executor, "shutdown", tracked_shutdown)
    runner.submit(job_id, work)
    assert started.wait(2)
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            stopped = executor.submit(runner.shutdown)
            try:
                # El cierre marca _closed antes de esperar al executor.
                assert closing.wait(2)
                with pytest.raises(JobQueueFullError):
                    runner.submit(runner.storage.create_job(), work)
                assert not stopped.done()
            finally:
                release.set()
            stopped.result(timeout=5)
        assert runner.get(job_id).status == "completed"
    finally:
        release.set()
        runner.shutdown()


def test_atomic_writer_leaves_no_partial_file(tmp_path):
    path = tmp_path / "status.json"
    write_json_atomic(path, {"progress": 10})
    assert json.loads(path.read_text()) == {"progress": 10}
    assert list(tmp_path.iterdir()) == [path]
    with pytest.raises(ValueError):
        write_json_atomic(path, {"invalid": float("nan")})
    assert json.loads(path.read_text()) == {"progress": 10}
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("capacity", [0, -1, 1025])
def test_invalid_capacity_config_is_rejected(capacity):
    with pytest.raises(ValidationError):
        Settings(voice_job_capacity=capacity)
