"""Regresiones del doblaje por segmentos (``POST /api/v1/pipeline/dub``).

Comprueban lo que puede romperse en silencio: que el 202 llegue antes de
procesar, que el progreso nombre el segmento, que los temporales se borren, que
un fallo a mitad se reporte con el bloque exacto y que la descarga siga siendo
la de siempre (``/audio/jobs/{id}/mix``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.tests.conftest import build_app
from backend.tests.utils import make_tone_wav, wait_for_job

DUB = "/api/v1/pipeline/dub"


def _post(client: TestClient, seconds: float = 3.0, **form: str):
    return client.post(
        DUB,
        files={"file": ("clip.wav", make_tone_wav(seconds=seconds), "audio/wav")},
        data={"voice_id": "neutro", "target_language": "es-419", **form},
    )


def test_dub_returns_202_with_plan_before_processing(client: TestClient) -> None:
    response = _post(client, seconds=3.0)

    assert response.status_code == 202, response.text
    body = response.json()
    assert body["status"] in {"queued", "processing"}
    assert body["segments_total"] == 1
    assert body["duration_seconds"] == pytest.approx(3.0, abs=0.1)
    assert response.headers["location"] == body["status_url"]


def test_dub_completes_and_master_is_downloadable(client: TestClient) -> None:
    accepted = _post(client, seconds=3.0).json()

    status = wait_for_job(client, accepted["job_id"])

    assert status["status"] == "completed", status
    assert status["progress"] == 100
    result = status["result"]
    assert result["segments_total"] == 1
    assert result["segments_processed"] == 1
    assert result["voice_id"] == "neutro"
    assert result["target_language"] == "es-419"
    assert result["duration_ms"] == pytest.approx(3000, abs=150)
    assert result["engines"]["separation"] == "mock"
    assert result["download_url"] == f"/api/v1/audio/jobs/{accepted['job_id']}/mix"

    download = client.get(result["download_url"])
    assert download.status_code == 200
    assert download.headers["content-type"].startswith("audio/")
    assert len(download.content) > 1000


def test_dub_reports_progress_per_segment(client: TestClient) -> None:
    """El worker debe publicar la etapa con el número de bloque, no un genérico."""
    stages: list[str] = []
    service = client.app.state.dubbing
    original = service.run

    def spy(*args, **kwargs):
        progress = kwargs["progress"]

        def record(percent: int, stage: str) -> None:
            stages.append(stage)
            progress(percent, stage)

        kwargs["progress"] = record
        return original(*args, **kwargs)

    service.run = spy  # type: ignore[method-assign]
    try:
        accepted = _post(client, seconds=3.0).json()
        wait_for_job(client, accepted["job_id"])
    finally:
        service.run = original  # type: ignore[method-assign]

    assert any(stage.startswith("segmento 1/1") for stage in stages), stages
    assert any("separando" in stage for stage in stages)
    assert any("mezclando" in stage for stage in stages)
    assert stages[-1].startswith("uniendo") or "limpiando" in stages[-1]


def test_dub_splits_long_audio_into_several_blocks(tmp_path: Path, monkeypatch) -> None:
    application = build_app(
        monkeypatch,
        tmp_path,
        AURASYNC_PIPELINE_SEGMENT_SECONDS="5",
        AURASYNC_PIPELINE_SEGMENT_MIN_SECONDS="2",
        AURASYNC_PIPELINE_SEGMENT_MAX_SECONDS="6",
    )
    with TestClient(application) as client:
        accepted = _post(client, seconds=12.0).json()

        status = wait_for_job(client, accepted["job_id"], timeout=120)

        assert status["status"] == "completed", status
        assert accepted["segments_total"] == 3
        assert status["result"]["segments_processed"] == 3


def test_dub_removes_intermediate_files(tmp_path: Path, monkeypatch) -> None:
    application = build_app(monkeypatch, tmp_path)
    with TestClient(application) as client:
        accepted = _post(client, seconds=3.0).json()
        wait_for_job(client, accepted["job_id"])
        job_dir = Path(application.state.storage.root) / accepted["job_id"]

        assert (job_dir / "mixes" / "final_mix.wav").is_file()
        assert not (job_dir / "segments").exists(), "los bloques deben borrarse al terminar"


def test_dub_keeps_segments_when_asked(tmp_path: Path, monkeypatch) -> None:
    application = build_app(monkeypatch, tmp_path)
    with TestClient(application) as client:
        accepted = _post(client, seconds=3.0, keep_segments="true").json()
        wait_for_job(client, accepted["job_id"])
        job_dir = Path(application.state.storage.root) / accepted["job_id"]

        assert (job_dir / "segments" / "seg_0001" / "input_0001.wav").is_file()


def test_dub_failure_reports_the_exact_segment(client: TestClient, monkeypatch) -> None:
    service = client.app.state.dubbing
    conversion = service._conversion

    def boom(*args, **kwargs):
        raise RuntimeError("memoria agotada")

    monkeypatch.setattr(conversion, "convert", boom)
    accepted = _post(client, seconds=3.0).json()

    status = wait_for_job(client, accepted["job_id"])

    assert status["status"] == "failed"
    assert status["error"]["code"] == "audio_processing_failed"
    assert "segmento 1/1" in status["error"]["message"]
    assert "convirtiendo" in status["error"]["message"]
    assert status["error"]["details"]["segment"] == 1


def test_dub_rejects_unsupported_extension(client: TestClient) -> None:
    response = client.post(
        DUB,
        files={"file": ("nota.txt", b"hola", "text/plain")},
        data={"voice_id": "neutro"},
    )

    assert response.status_code == 415


def test_dub_rejects_unknown_voice(client: TestClient) -> None:
    response = _post(client, seconds=3.0, voice_id="inexistente")

    assert response.status_code == 404
    assert "inexistente" in response.text


def test_dub_rejects_audio_longer_than_limit(tmp_path: Path, monkeypatch) -> None:
    application = build_app(monkeypatch, tmp_path, AURASYNC_PIPELINE_MAX_MEDIA_SECONDS="2")
    with TestClient(application) as client:
        response = _post(client, seconds=3.0)

        assert response.status_code == 413
        assert "límite" in response.text


def test_dub_does_not_leave_jobs_behind_when_rejected(tmp_path: Path, monkeypatch) -> None:
    application = build_app(monkeypatch, tmp_path, AURASYNC_PIPELINE_MAX_MEDIA_SECONDS="2")
    with TestClient(application) as client:
        _post(client, seconds=3.0)

        leftovers = [p for p in Path(application.state.storage.root).iterdir() if p.is_dir()]
        assert leftovers == []


def test_legacy_pipeline_still_works(client: TestClient) -> None:
    """Los endpoints por etapas no cambian: la app Android actual sigue igual."""
    upload = client.post(
        "/api/v1/audio/upload",
        files={"file": ("tono.wav", make_tone_wav(seconds=1.0), "audio/wav")},
    )
    assert upload.status_code == 201
    job_id = upload.json()["job_id"]

    separation = client.post("/api/v1/audio/separate", json={"job_id": job_id})
    assert separation.status_code == 200

    conversion = client.post(
        "/api/v1/voice/convert",
        json={"job_id": job_id, "voice_id": "neutro"},
    )
    assert conversion.status_code == 202
    status = wait_for_job(client, conversion.json()["job_id"])
    assert status["status"] == "completed"
    assert "f0_method" in status["result"], "el resultado de conversión conserva su forma"


# ----------------------------------------------------------------------
# El fondo (no_vocals) sobrevive al doblaje y a la unión de bloques
# ----------------------------------------------------------------------
def _segment_fades(client: TestClient, position: int, total: int) -> tuple[float, float]:
    return client.app.state.dubbing._mix_params(position=position, total=total).fade_in_ms, (
        client.app.state.dubbing._mix_params(position=position, total=total).fade_out_ms
    )


def test_segment_fades_only_apply_at_the_file_edges(client: TestClient) -> None:
    """Un fundido por bloque dejaría un hueco de silencio en cada costura."""
    assert _segment_fades(client, 1, 3) == (10.0, 0.0)
    assert _segment_fades(client, 2, 3) == (0.0, 0.0)
    assert _segment_fades(client, 3, 3) == (0.0, 40.0)
    assert _segment_fades(client, 1, 1) == (10.0, 40.0)


def test_final_mix_has_no_silent_gaps_between_segments(tmp_path: Path, monkeypatch) -> None:
    """Con una entrada continua, el máster no puede tener baches de silencio.

    El tono de prueba no tiene pausas, así que cualquier ventana muda del máster
    es un artefacto del pipeline: el fondo desapareciendo al cambiar de bloque.
    """
    from backend.app.services.audio_io import load_audio

    application = build_app(
        monkeypatch,
        tmp_path,
        AURASYNC_PIPELINE_SEGMENT_SECONDS="5",
        AURASYNC_PIPELINE_SEGMENT_MIN_SECONDS="2",
        AURASYNC_PIPELINE_SEGMENT_MAX_SECONDS="6",
    )
    with TestClient(application) as client:
        accepted = _post(client, seconds=18.0).json()
        assert accepted["segments_total"] >= 3
        status = wait_for_job(client, accepted["job_id"], timeout=120)
        assert status["status"] == "completed", status

        job_dir = Path(application.state.storage.root) / accepted["job_id"]
        mixed = load_audio(job_dir / "mixes" / "final_mix.wav")

        windows = [
            mixed.slice_ms(start, start + 20).rms_dbfs()
            for start in range(0, max(1, mixed.duration_ms - 20), 20)
        ]
        quietest, median = min(windows), float(np.median(windows))
        assert quietest > median - 6.0, (
            f"el máster cae {median - quietest:.1f} dB en algún punto: "
            "el fondo se corta entre bloques"
        )

        # Las costuras entre bloques deben mantener el nivel del fondo.
        for segment in status["result"]["segments"][1:]:
            boundary = int(segment["start_seconds"] * 1000)
            seam = mixed.slice_ms(boundary - 10, boundary + 10).rms_dbfs()
            before = mixed.slice_ms(boundary - 210, boundary - 190).rms_dbfs()
            assert seam > before - 3.0, (
                f"hueco de {before - seam:.1f} dB en la costura de {segment['start_seconds']:.1f}s"
            )
