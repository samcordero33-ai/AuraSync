"""Tests del endpoint de salud y de la información del servicio."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_health_returns_ok(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["engine"]["engine"] == "mock"
    assert body["engine"]["ready"] is True
    assert body["storage"]["active_jobs"] == 0
    assert body["uptime_seconds"] >= 0


def test_health_reports_pipeline_engines(client: TestClient) -> None:
    body = client.get("/health").json()

    assert body["transcription"]["engine"] == "mock"
    assert body["transcription"]["ready"] is True
    assert body["transcription"]["align"] is True
    assert body["translation"]["provider"] == "passthrough"
    assert body["translation"]["target_language"] == "es-419"
    assert body["translation"]["ready"] is True


def test_health_available_under_api_prefix(client: TestClient) -> None:
    assert client.get("/api/v1/health").status_code == 200


def test_ping_is_cheap_and_available_under_api_prefix(client: TestClient) -> None:
    response = client.get("/api/v1/ping")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["version"]
    assert body["uptime_seconds"] >= 0


def test_ping_does_not_touch_the_engines(client: TestClient, monkeypatch) -> None:
    """``/ping`` debe responder aunque los motores estén caídos."""
    from backend.app.services.voice_conversion_service import VoiceConversionService

    def boom(self):  # pragma: no cover - solo se ejecuta si se llama
        raise AssertionError("/ping no debe describir motores")

    monkeypatch.setattr(VoiceConversionService, "describe", boom)
    monkeypatch.setattr(VoiceConversionService, "engine_ready", boom)

    assert client.get("/api/v1/ping").status_code == 200


def test_root_exposes_links(client: TestClient) -> None:
    body = client.get("/").json()

    assert body["health"] == "/health"
    assert body["api"] == "/api/v1"
    assert body["docs"] == "/docs"


def test_openapi_schema_is_valid(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()

    assert "/api/v1/audio/upload" in schema["paths"]
    assert "/api/v1/audio/separate" in schema["paths"]
    assert "/health" in schema["paths"]
