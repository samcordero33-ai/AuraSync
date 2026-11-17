"""Tests unitarios del motor de separación y del almacenamiento de trabajos."""

from __future__ import annotations

import io
import os
import time
from pathlib import Path

import pytest

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    AudioProcessingError,
    JobNotFoundError,
    PayloadTooLargeError,
)
from backend.app.core.storage import JobStorage
from backend.app.services.audio_processor import INSTRUMENTAL, VOCALS, AudioProcessor
from backend.tests.utils import make_tone_wav


@pytest.fixture()
def mock_processor(tmp_path: Path) -> AudioProcessor:
    """Motor en modo mock aislado en un directorio temporal."""
    return AudioProcessor(Settings(engine="mock", data_dir=tmp_path))


def test_engine_reports_mock_ready(mock_processor: AudioProcessor) -> None:
    described = mock_processor.describe()

    assert described["engine"] == "mock"
    assert described["ready"] is True
    assert described["model"] == "htdemucs"


def test_separation_writes_both_stems(mock_processor: AudioProcessor, tmp_path: Path) -> None:
    source = tmp_path / "entrada.wav"
    source.write_bytes(make_tone_wav(seconds=0.5))

    result = mock_processor.separate(
        source,
        work_dir=tmp_path / "work",
        stems_dir=tmp_path / "stems",
        job_id="job-de-prueba",
    )

    assert {stem.name for stem in result.stems} == {VOCALS, INSTRUMENTAL}
    assert result.stem(VOCALS).path.is_file()
    assert result.stem(INSTRUMENTAL).path.is_file()
    assert result.sample_rate == 44_100
    assert result.duration_seconds == pytest.approx(0.5, abs=0.05)
    assert result.realtime_factor >= 0


def test_separation_missing_source_raises(mock_processor: AudioProcessor, tmp_path: Path) -> None:
    with pytest.raises(AudioProcessingError):
        mock_processor.separate(
            tmp_path / "no-existe.wav",
            work_dir=tmp_path / "work",
            stems_dir=tmp_path / "stems",
        )


def test_storage_rejects_path_traversal(tmp_path: Path) -> None:
    storage = JobStorage(tmp_path, max_upload_bytes=1024)

    with pytest.raises(JobNotFoundError):
        storage.job_dir("../../etc/passwd")


def test_storage_sanitizes_filename() -> None:
    assert JobStorage._sanitize_filename("../../mi cancion (1).mp3") == "mi_cancion_1_.mp3"
    assert JobStorage._sanitize_filename(None) == "upload"


def test_storage_enforces_max_size(tmp_path: Path) -> None:
    storage = JobStorage(tmp_path, max_upload_bytes=10)
    job_id = storage.create_job()

    with pytest.raises(PayloadTooLargeError):
        storage.save_upload(job_id, "grande.wav", io.BytesIO(b"x" * 50))


def test_storage_purges_expired_jobs(tmp_path: Path) -> None:
    storage = JobStorage(tmp_path, max_upload_bytes=1024, ttl_hours=1)
    job_id = storage.create_job()
    expired = time.time() - 7200

    job_path = storage.job_dir(job_id)
    for path in [job_path, *job_path.rglob("*")]:
        os.utime(path, (expired, expired))

    assert storage.purge_expired() == 1
    assert not (tmp_path / job_id).exists()
