"""Endpoint de transcripción con WhisperX (marcas a nivel de palabra).

Se expone bajo el prefijo ``/audio`` para mantener la cohesión del dominio, pero
en un router propio: la transcripción es un motor independiente del de separación
y evoluciona a su ritmo (diarización, ``batch``, etc.).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, status
from starlette.concurrency import run_in_threadpool

from ....core.exceptions import (
    ForbiddenPathError,
    JobNotFoundError,
    TranscriptionError,
    TranscriptNotFoundError,
)
from ....core.storage import JobStorage
from ....schemas.transcription import TranscribeRequest, TranscriptionResponse
from ....services.transcription_service import TranscriptionService
from ...deps import get_storage, get_transcription_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/audio", tags=["Transcripción"])

StorageDep = Annotated[JobStorage, Depends(get_storage)]
TranscriptionDep = Annotated[TranscriptionService, Depends(get_transcription_service)]


@router.post(
    "/transcribe",
    response_model=TranscriptionResponse,
    status_code=status.HTTP_200_OK,
    summary="Transcribe una pista con marcas de tiempo por palabra",
    responses={
        403: {"description": "Ruta fuera del directorio de datos"},
        404: {"description": "Trabajo o pista inexistente"},
        422: {"description": "Audio ilegible o sin voz"},
        503: {"description": "WhisperX no instalado"},
    },
)
async def transcribe_audio(
    payload: TranscribeRequest,
    storage: StorageDep,
    service: TranscriptionDep,
) -> TranscriptionResponse:
    """Ejecuta WhisperX sobre la pista vocal de un trabajo (o una ruta permitida).

    Flujo recomendado::

        POST /api/v1/audio/upload      -> job_id
        POST /api/v1/audio/separate    -> vocals.wav
        POST /api/v1/audio/transcribe  -> palabras con start_ms/end_ms
        POST /api/v1/text/translate    -> mismo timeline, texto en español

    El resultado se persiste en ``<job>/transcripts/transcript.json`` para poder
    recuperarlo después con ``GET /audio/jobs/{job_id}/transcript``.
    """
    source = _resolve_source(payload, storage)

    result = await run_in_threadpool(
        service.transcribe,
        source,
        job_id=payload.job_id,
        language=payload.language,
        model_name=payload.model_name,
        align=payload.align,
        device=payload.device,
        compute_type=payload.compute_type,
    )

    if payload.job_id and payload.save:
        transcript_path = storage.transcript_path(payload.job_id)
        await run_in_threadpool(
            transcript_path.write_text, result.model_dump_json(indent=2), "utf-8"
        )
        logger.info("transcripción guardada job=%s path=%s", payload.job_id, transcript_path)

    return result


@router.get(
    "/jobs/{job_id}/transcript",
    response_model=TranscriptionResponse,
    summary="Recupera la transcripción guardada de un trabajo",
    responses={404: {"description": "El trabajo no tiene transcripción"}},
)
def get_transcript(job_id: str, storage: StorageDep) -> TranscriptionResponse:
    """Devuelve el ``transcript.json`` persistido durante la transcripción."""
    path = storage.transcript_path(job_id)
    if not path.is_file():
        raise TranscriptNotFoundError(
            "Este trabajo aún no tiene transcripción guardada.",
            details={"job_id": job_id},
        )
    return TranscriptionResponse.model_validate_json(path.read_text(encoding="utf-8"))


def _resolve_source(payload: TranscribeRequest, storage: JobStorage) -> Path:
    """Resuelve y valida el audio a transcribir.

    Con ``job_id`` se usa la pista ya separada; con ``path`` se exige que el
    archivo esté **dentro** de ``AURASYNC_DATA_DIR`` para impedir que un cliente
    lea archivos arbitrarios del servidor.
    """
    if payload.job_id:
        stem_path = storage.stems_dir(payload.job_id) / f"{payload.stem}.wav"
        if not stem_path.is_file():
            raise JobNotFoundError(
                "La pista solicitada no existe. Ejecuta /audio/separate antes de transcribir.",
                details={"job_id": payload.job_id, "stem": payload.stem},
            )
        return stem_path

    assert payload.path is not None  # garantizado por el validador del esquema
    candidate = Path(payload.path).expanduser()
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise TranscriptionError(
            "La ruta indicada no existe o no es accesible.",
            details={"path": str(candidate)},
        ) from exc

    if not resolved.is_relative_to(storage.root):
        raise ForbiddenPathError(
            "Solo se permiten rutas dentro del directorio de datos del servidor.",
            details={"data_dir": str(storage.root)},
        )
    return resolved
