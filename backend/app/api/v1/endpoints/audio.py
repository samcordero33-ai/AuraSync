"""Endpoints del módulo de audio.

Flujo recomendado (dos pasos, permite reintentar sin volver a subir el archivo)::

    POST /api/v1/audio/upload     -> { job_id }
    POST /api/v1/audio/separate   -> { vocals: {...}, instrumental: {...} }
    GET  /api/v1/audio/jobs/{job_id}/stems/{stem}   (descarga)

También existe ``POST /api/v1/audio/separate/direct`` para hacerlo en un solo
paso con ``multipart/form-data`` (útil para prototipos y para el *smoke test*).
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Form, Response, UploadFile, status
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from ....core.config import Settings
from ....core.exceptions import AudioProcessingError, JobNotFoundError, UnsupportedMediaTypeError
from ....core.storage import JobStorage
from ....schemas.audio import (
    JobResponse,
    SeparateRequest,
    SeparationResponse,
    StemInfo,
    UploadResponse,
)
from ....services.audio_processor import INSTRUMENTAL, VOCALS, AudioProcessor, SeparationResult
from ....services.background_jobs import BackgroundJobRunner
from ...deps import get_background_jobs, get_processor, get_settings_dep, get_storage

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/audio", tags=["Audio"])

StorageDep = Annotated[JobStorage, Depends(get_storage)]
ProcessorDep = Annotated[AudioProcessor, Depends(get_processor)]
SettingsDep = Annotated[Settings, Depends(get_settings_dep)]
JobsDep = Annotated[BackgroundJobRunner, Depends(get_background_jobs)]

StemName = Literal["vocals", "instrumental"]


# ----------------------------------------------------------------------
# POST /upload
# ----------------------------------------------------------------------
@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Sube un archivo de audio o vídeo",
    responses={
        413: {"description": "Archivo demasiado grande"},
        415: {"description": "Formato no soportado"},
    },
)
async def upload_media(
    file: Annotated[UploadFile, File(description="Audio (wav, mp3, flac…) o vídeo (mp4, mkv…).")],
    storage: StorageDep,
    processor: ProcessorDep,
    settings: SettingsDep,
) -> UploadResponse:
    """Guarda el archivo en un directorio de trabajo aislado y devuelve su ``job_id``."""
    suffix = Path(file.filename or "").suffix.lower().lstrip(".")
    if suffix not in settings.allowed_extensions:
        raise UnsupportedMediaTypeError(
            f"Extensión '.{suffix or '?'}' no soportada.",
            details={"allowed": list(settings.allowed_extensions)},
        )

    job_id = storage.create_job()
    try:
        stored = await run_in_threadpool(storage.save_upload, job_id, file.filename, file.file)
    except Exception:
        storage.delete_job(job_id)  # no dejamos basura en disco si falla la escritura
        raise
    finally:
        await file.close()

    duration = await run_in_threadpool(processor.probe_duration, stored.path)

    logger.info("upload job=%s file=%s size=%d", job_id, stored.filename, stored.size_bytes)
    return UploadResponse(
        job_id=job_id,
        filename=stored.filename,
        content_type=file.content_type,
        size_bytes=stored.size_bytes,
        sha256=stored.sha256,
        duration_seconds=round(duration, 2) if duration else None,
        uploaded_at=datetime.now(UTC),
    )


# ----------------------------------------------------------------------
# POST /separate
# ----------------------------------------------------------------------
@router.post(
    "/separate",
    response_model=SeparationResponse,
    summary="Separa la pista vocal del instrumental",
    responses={
        404: {"description": "job_id inexistente o expirado"},
        422: {"description": "Fallo en el procesamiento de audio"},
        503: {"description": "Motor de separación no disponible"},
    },
)
async def separate_tracks(
    payload: SeparateRequest,
    storage: StorageDep,
    processor: ProcessorDep,
    settings: SettingsDep,
) -> SeparationResponse:
    """Ejecuta Demucs sobre un archivo previamente subido.

    Devuelve las rutas absolutas de ``vocals.wav`` e ``instrumental.wav`` junto con
    su URL de descarga. La llamada es síncrona (bloquea hasta terminar); para
    archivos largos conviene usar ``/separate/direct`` desde un cliente con timeout
    amplio o migrar a una cola de tareas en la Fase 2.
    """
    return await _run_separation(
        job_id=payload.job_id,
        model_name=payload.model_name,
        shifts=payload.shifts,
        device=payload.device,
        storage=storage,
        processor=processor,
        settings=settings,
    )


@router.post(
    "/separate/direct",
    response_model=SeparationResponse,
    summary="Sube y separa en un solo paso",
    status_code=status.HTTP_200_OK,
)
async def separate_direct(
    file: Annotated[UploadFile, File(description="Archivo a separar.")],
    storage: StorageDep,
    processor: ProcessorDep,
    settings: SettingsDep,
    model_name: Annotated[str | None, Form(description="Modelo Demucs.")] = None,
    shifts: Annotated[int | None, Form(description="Shifts aleatorios (1-10).")] = None,
) -> SeparationResponse:
    """Atajo *one-shot*: sube el archivo y lo separa en la misma petición."""
    suffix = Path(file.filename or "").suffix.lower().lstrip(".")
    if suffix not in settings.allowed_extensions:
        raise UnsupportedMediaTypeError(
            f"Extensión '.{suffix or '?'}' no soportada.",
            details={"allowed": list(settings.allowed_extensions)},
        )

    job_id = storage.create_job()
    try:
        await run_in_threadpool(storage.save_upload, job_id, file.filename, file.file)
    finally:
        await file.close()

    return await _run_separation(
        job_id=job_id,
        model_name=model_name,
        shifts=shifts,
        device=None,
        storage=storage,
        processor=processor,
        settings=settings,
    )


# ----------------------------------------------------------------------
# Consulta y descarga de resultados
# ----------------------------------------------------------------------
@router.get(
    "/jobs/{job_id}",
    response_model=JobResponse,
    summary="Estado y pistas disponibles de un trabajo",
)
def get_job(job_id: str, storage: StorageDep, settings: SettingsDep) -> JobResponse:
    """Lista las pistas ya generadas para un ``job_id``."""
    stems = storage.list_stems(job_id)
    return JobResponse(
        job_id=job_id,
        ready=bool(stems),
        stems=[
            _stem_info(name, path, job_id=job_id, api_prefix=settings.api_v1_prefix)
            for name, path in stems.items()
        ],
    )


@router.get(
    "/jobs/{job_id}/stems/{stem_name}",
    response_class=FileResponse,
    summary="Descarga una pista generada",
    responses={404: {"description": "Trabajo o pista inexistente"}},
)
def download_stem(job_id: str, stem_name: StemName, storage: StorageDep) -> FileResponse:
    """Devuelve el WAV de la pista solicitada."""
    path = storage.stems_dir(job_id) / f"{stem_name}.wav"
    if not path.is_file():
        raise JobNotFoundError(
            "La pista solicitada aún no existe. Ejecuta primero /audio/separate.",
            details={"job_id": job_id, "stem": stem_name},
        )
    return FileResponse(
        path=path,
        media_type="audio/wav",
        filename=f"aurasync_{job_id}_{stem_name}.wav",
    )


@router.delete(
    "/jobs/{job_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    response_model=None,
    summary="Elimina un trabajo y sus archivos",
)
def delete_job(job_id: str, jobs: JobsDep) -> Response:
    """Borra el trabajo completo; 409 si una conversión está usando sus archivos."""
    jobs.delete(job_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ----------------------------------------------------------------------
# Helpers internos
# ----------------------------------------------------------------------
async def _run_separation(
    *,
    job_id: str,
    model_name: str | None,
    shifts: int | None,
    device: str | None,
    storage: JobStorage,
    processor: AudioProcessor,
    settings: Settings,
) -> SeparationResponse:
    """Orquesta la separación y construye la respuesta HTTP."""
    source = _locate_source(storage, job_id)

    result: SeparationResult = await run_in_threadpool(
        processor.separate,
        source,
        work_dir=storage.work_dir(job_id),
        stems_dir=storage.stems_dir(job_id),
        job_id=job_id,
        model_name=model_name,
        shifts=shifts,
        device=device,
    )
    return _to_response(result, api_prefix=settings.api_v1_prefix)


def _locate_source(storage: JobStorage, job_id: str) -> Path:
    """Recupera el archivo original subido para el trabajo indicado."""
    candidates = [path for path in storage.input_dir(job_id).iterdir() if path.is_file()]
    if not candidates:
        raise JobNotFoundError(
            "El trabajo no tiene archivo de entrada. Vuelve a subirlo.",
            details={"job_id": job_id},
        )
    return max(candidates, key=lambda path: path.stat().st_size)


def _stem_info(name: str, path: Path, *, job_id: str, api_prefix: str) -> StemInfo:
    """Construye el DTO de una pista a partir de su ruta en disco."""
    return StemInfo(
        name=name,
        filename=path.name,
        size_bytes=path.stat().st_size,
        path=str(path.resolve()),
        download_url=f"{api_prefix}/audio/jobs/{job_id}/stems/{name}",
    )


def _to_response(result: SeparationResult, *, api_prefix: str) -> SeparationResponse:
    """Convierte el resultado del dominio en el esquema de respuesta."""
    stems = [
        _stem_info(stem.name, stem.path, job_id=result.job_id, api_prefix=api_prefix)
        for stem in result.stems
    ]
    by_name = {stem.name: stem for stem in stems}

    missing = {VOCALS, INSTRUMENTAL} - set(by_name)
    if missing:
        raise AudioProcessingError(
            "La separación no produjo todas las pistas esperadas.",
            details={"missing": sorted(missing)},
        )

    return SeparationResponse(
        job_id=result.job_id,
        model=result.model_name,
        device=result.device,
        sample_rate=result.sample_rate,
        duration_seconds=result.duration_seconds,
        processing_seconds=result.processing_seconds,
        realtime_factor=result.realtime_factor,
        vocals=by_name[VOCALS],
        instrumental=by_name[INSTRUMENTAL],
        stems=stems,
    )
