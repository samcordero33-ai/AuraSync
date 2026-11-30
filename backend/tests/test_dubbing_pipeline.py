"""El cliente E2E espera el job y no mezcla al recibir solo un 202."""

from __future__ import annotations

import httpx
import pytest
from scripts.dubbing_pipeline import wait_conversion_job


def test_polling_queued_processing_completed(monkeypatch):
    states = iter(
        [
            {"status": "queued"},
            {"status": "processing"},
            {"status": "completed", "result": {"engine": "dsp", "job_id": "a" * 32}},
        ]
    )
    monkeypatch.setattr("scripts.dubbing_pipeline.time.sleep", lambda seconds: None)
    with httpx.Client(
        base_url="http://testserver",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=next(states))),
    ) as client:
        result = wait_conversion_job(client, "/api/v1/jobs/test")
        assert result["engine"] == "dsp"


@pytest.mark.parametrize(
    "record",
    [
        {"status": "failed", "error": {"code": "voice_conversion_failed"}},
        {"status": "unexpected"},
        {"status": "completed", "result": None},
    ],
)
def test_polling_reports_failure_or_invalid_status(record):
    with (
        httpx.Client(
            base_url="http://testserver",
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json=record)),
        ) as client,
        pytest.raises(RuntimeError),
    ):
        wait_conversion_job(client, "/jobs/test")


def test_polling_has_a_deadline(monkeypatch):
    clock = iter([0.0, 0.0, 2.0, 2.0])
    monkeypatch.setattr("scripts.dubbing_pipeline.time.monotonic", lambda: next(clock))
    monkeypatch.setattr("scripts.dubbing_pipeline.time.sleep", lambda seconds: None)
    with (
        httpx.Client(
            base_url="http://testserver",
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json={"status": "queued"})
            ),
        ) as client,
        pytest.raises(TimeoutError),
    ):
        wait_conversion_job(client, "/jobs/test", timeout=1.0)


def test_polling_propagates_http_error():
    with (
        httpx.Client(
            base_url="http://testserver",
            transport=httpx.MockTransport(lambda request: httpx.Response(404)),
        ) as client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        wait_conversion_job(client, "/jobs/test")


@pytest.mark.parametrize("timeout,interval", [(0, 0.5), (10, 0)])
def test_polling_rejects_invalid_limits(timeout, interval):
    with httpx.Client() as client, pytest.raises(ValueError):
        wait_conversion_job(client, "/jobs/test", timeout=timeout, interval=interval)
