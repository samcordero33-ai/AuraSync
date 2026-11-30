"""Worker de conversión embebido, acotado y fuera del ciclo de la petición HTTP.

Un solo proceso Uvicorn por DATA_DIR. No es una cola distribuida: el estado se
persiste, pero los callables pendientes no. Tras un reinicio abrupto se marcan
como failed/worker_interrupted, nunca se simula una reanudación. Para varios
procesos/nodos, sustituir submit por un broker (Celery/Redis) y locks distribuidos.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from ..core.exceptions import AuraSyncError, JobConflictError, JobNotFoundError, JobQueueFullError
from ..core.storage import JOB_ID_PATTERN, JobStorage
from ..schemas.jobs import JobAcceptedResponse, JobStatusResponse
from ..schemas.voice import ConvertResponse

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, str], None]
JobWork = Callable[[ProgressCallback], ConvertResponse]
ACTIVE_STATES = {"queued", "processing"}


def write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    """Publica un JSON completo mediante rename; los lectores no ven escritura parcial."""
    temporary = path.with_name(f".{path.name}.{threading.get_ident()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class BackgroundJobRunner:
    """Cola local con límite de trabajos pendientes + en ejecución y estado en disco.

    La exclusión por job y el límite se comprueban bajo el mismo lock. Por defecto
    solo un hilo ejecuta modelos: evita carreras en cachés F0/RVC y presión de GPU.
    El cierre ordenado drena la cola; no se puede matar con seguridad un hilo RVC.
    """

    def __init__(self, storage: JobStorage, *, capacity: int = 16, api_prefix: str = "/api/v1"):
        if capacity < 1:
            raise ValueError("capacity debe ser positivo")
        self.storage = storage
        self.capacity = capacity
        self.api_prefix = api_prefix
        self._lock = threading.RLock()
        self._active: set[str] = set()
        self._closed = False
        self._recover_interrupted()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="aurasync-voice")

    def _path(self, job_id: str) -> Path:
        return self.storage.job_dir(job_id) / "job_status.json"

    def get(self, job_id: str) -> JobStatusResponse:
        """Consulta sin depender de memoria del worker y sin cargar modelos."""
        with self._lock:
            path = self._path(job_id)
            if not path.is_file():
                raise JobNotFoundError(
                    "Este trabajo aún no tiene una conversión encolada.",
                    details={"job_id": job_id},
                )
            return JobStatusResponse.model_validate_json(path.read_text(encoding="utf-8"))

    def submit(self, job_id: str, work: JobWork) -> JobAcceptedResponse:
        """Guarda queued y entrega el trabajo al executor; jamás espera a la inferencia."""
        with self._lock:
            path = self._path(job_id)
            if self._closed:
                raise JobQueueFullError("El worker se está apagando; reintenta más tarde.")
            if job_id in self._active:
                raise JobConflictError(
                    "Este trabajo ya tiene una conversión pendiente.", details={"job_id": job_id}
                )
            if len(self._active) >= self.capacity:
                raise JobQueueFullError("La cola de conversión está llena; reintenta más tarde.")

            stamp = _now()
            record = JobStatusResponse(
                job_id=job_id,
                status="queued",
                progress=0,
                stage="queued",
                created_at=stamp,
                updated_at=stamp,
            )
            # Un reintento nunca expone WAV/metadatos del intento anterior.
            self.storage.converted_path(job_id).unlink(missing_ok=True)
            self.storage.conversion_meta_path(job_id).unlink(missing_ok=True)
            write_json_atomic(path, record.model_dump(mode="json"))
            os.utime(path.parent, None)
            self._active.add(job_id)
            try:
                self._executor.submit(self._run, job_id, work)
            except Exception:
                self._active.discard(job_id)
                self._update(
                    job_id,
                    status="failed",
                    stage="failed",
                    error={
                        "code": "worker_unavailable",
                        "message": "No se pudo iniciar el worker.",
                    },
                )
                raise JobQueueFullError(
                    "No se pudo iniciar el worker; reintenta más tarde."
                ) from None

            return JobAcceptedResponse(job_id=job_id, status_url=f"{self.api_prefix}/jobs/{job_id}")

    def _update(self, job_id: str, **changes: object) -> None:
        with self._lock:
            current = self.get(job_id).model_dump(mode="json")
            current.update(changes, updated_at=_now())
            validated = JobStatusResponse.model_validate(current)
            path = self._path(job_id)
            write_json_atomic(path, validated.model_dump(mode="json"))
            os.utime(path.parent, None)

    def _run(self, job_id: str, work: JobWork) -> None:
        def progress(percent: int, stage: str) -> None:
            self._update(job_id, status="processing", progress=percent, stage=stage)

        try:
            progress(5, "starting")
            result = work(progress)
            self._update(
                job_id,
                status="completed",
                progress=100,
                stage="completed",
                result=result.model_dump(mode="json"),
                output_path=result.output_path,
                download_url=result.download_url,
            )
        except Exception as exc:
            logger.exception("falló el worker de conversión job=%s", job_id)
            error = (
                exc.to_payload()
                if isinstance(exc, AuraSyncError)
                else {"code": "internal_error", "message": "La conversión falló inesperadamente."}
            )
            try:
                self.storage.converted_path(job_id).unlink(missing_ok=True)
                self.storage.conversion_meta_path(job_id).unlink(missing_ok=True)
                self._update(job_id, status="failed", stage="failed", error=error)
            except Exception:
                logger.exception("no se pudo persistir el fallo job=%s", job_id)
        finally:
            with self._lock:
                self._active.discard(job_id)

    def ensure_result_ready(self, job_id: str) -> None:
        """Impide descargar/mezclar resultados parciales; permite jobs antiguos sin estado."""
        with self._lock:
            if self._path(job_id).is_file() and self.get(job_id).status != "completed":
                raise JobConflictError(
                    "La conversión no está completada. Consulta /jobs/{job_id}.",
                    details={"job_id": job_id},
                )

    def delete(self, job_id: str) -> None:
        """No permite borrar la entrada mientras el worker la está usando."""
        with self._lock:
            if job_id in self._active:
                raise JobConflictError("No se puede borrar un trabajo activo.")
            self.storage.delete_job(job_id)

    def _recover_interrupted(self) -> None:
        for directory in self.storage.root.iterdir():
            if not directory.is_dir() or not JOB_ID_PATTERN.fullmatch(directory.name):
                continue
            path = directory / "job_status.json"
            if not path.is_file():
                continue
            try:
                record = JobStatusResponse.model_validate_json(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, ValidationError):
                # Un JSON corrupto no debe impedir arrancar toda la API: se
                # conserva para diagnóstico y el job queda reintentable.
                logger.warning("job_status.json ilegible job=%s", directory.name, exc_info=True)
                path.replace(directory / "job_status.corrupt.json")
                record = JobStatusResponse(
                    job_id=directory.name,
                    status="failed",
                    progress=0,
                    stage="corrupt",
                    created_at=_now(),
                    updated_at=_now(),
                    error={
                        "code": "job_state_corrupt",
                        "message": "El estado guardado era ilegible. Reenvía la conversión.",
                    },
                )
                self.storage.converted_path(directory.name).unlink(missing_ok=True)
                self.storage.conversion_meta_path(directory.name).unlink(missing_ok=True)
                write_json_atomic(path, record.model_dump(mode="json"))
                os.utime(directory, None)
                continue
            if record.status in ACTIVE_STATES:
                record.status = "failed"
                record.stage = "interrupted"
                record.updated_at = _now()
                record.error = {
                    "code": "worker_interrupted",
                    "message": "El proceso se reinició antes de terminar. Reenvía la conversión.",
                }
                self.storage.converted_path(directory.name).unlink(missing_ok=True)
                self.storage.conversion_meta_path(directory.name).unlink(missing_ok=True)
                write_json_atomic(path, record.model_dump(mode="json"))
                os.utime(directory, None)

    def shutdown(self) -> None:
        """Cierra admisión y espera fuera del event loop al trabajo aceptado."""
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=True)
