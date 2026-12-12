"""Endpoint de doblaje completo con procesamiento por segmentos.

Un solo ``POST`` recibe el vídeo o audio, planifica los cortes y encola el
trabajo. El cliente sigue el avance con ``GET /api/v1/jobs/{job_id}`` (etapa
``segmento 3/12 · mezclando``) y descarga el máster con la ruta de siempre,
``GET /api/v1/audio/jobs/{job_id}/mix``, porque la unión final se escribe en
``mixes/final_mix.wav``.

Es el flujo pensado para hosts de 512 MB: el pico de memoria depende del bloque
(30–45 s), no del archivo. Los endpoints por etapas (``/audio/separate``,
``/text/translate``, ``/voice/convert``, ``/audio/mix``) siguen intactos para
quien quiera control fino o procesar material ya subido.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Response, UploadFile, status
from starlette.concurrency import run_in_threadpool

from ....core.config import Settings
from ....core.exceptions import UnsupportedMediaTypeError
from ....core.storage import JobStorage
from ....schemas.pipeline import DubbingAcceptedResponse
from ....services.background_jobs import BackgroundJobRunner, ProgressCallback
from ....services.segmented_dubbing import SegmentedDubbingService
from ....services.voice_models import VoiceRegistry
from ...deps import (
    get_background_jobs,
    get_dubbing_service,
    get_settings_dep,
    get_storage,
    get_voice_registry,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/pipeline", tags=["Doblaje"])

StorageDep = Annotated[JobStorage, Depends(get_storage)]
SettingsDep = Annotated[Settings, Depends(get_settings_dep)]
RegistryDep = Annotated[VoiceRegistry, Depends(get_voice_registry)]
DubbingDep = Annotated[SegmentedDubbingService, Depends(get_dubbing_service)]
JobsDep = Annotated[BackgroundJobRunner, Depends(get_background_jobs)]


@router.post(
    "/dub",
    response_model=DubbingAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Dobla un vídeo o audio completo procesándolo por segmentos",
    responses={
        400: {"description": "Archivo vacío o ilegible"},
        404: {"description": "Perfil de voz inexistente"},
        413: {"description": "Archivo demasiado grande, largo o con demasiados bloques"},
        415: {"description": "Formato no soportado"},
        422: {"description": "El audio no se pudo analizar"},
        503: {"description": "Cola llena o worker apagándose"},
    },
)
async def dub_media(
    response: Response,
    file: Annotated[UploadFile, File(description="Vídeo o audio de entrada.")],
    storage: StorageDep,
    settings: SettingsDep,
    registry: RegistryDep,
    dubbing: DubbingDep,
    jobs: JobsDep,
    voice_id: Annotated[str, Form(description="Perfil de voz del catálogo.")] = "neutro",
    target_language: Annotated[str, Form(description="Idioma destino (es-419).")] = "es-419",
    keep_segments: Annotated[
        bool, Form(description="Conserva los bloques intermedios (depuración).")
    ] = False,
) -> DubbingAcceptedResponse:
    """Sube, planifica y encola el doblaje completo.

    La respuesta 202 incluye ``segments_total`` porque el plan se calcula antes
    de encolar: solo hacen falta ``ffprobe`` y la detección de silencios, que
    corren en un hilo aparte y no cargan muestras en memoria.
    """
    suffix = Path(file.filename or "").suffix.lower().lstrip(".")
    if suffix not in settings.allowed_extensions:
        raise UnsupportedMediaTypeError(
            f"Extensión '.{suffix or '?'}' no soportada.",
            details={"allowed": list(settings.allowed_extensions)},
        )

    # Falla rápido y sin gastar disco si el perfil no existe.
    registry.get(voice_id)

    job_id = storage.create_job()
    try:
        stored = await run_in_threadpool(storage.save_upload, job_id, file.filename, file.file)
    except Exception:
        storage.delete_job(job_id)
        raise
    finally:
        await file.close()

    try:
        plan = await run_in_threadpool(dubbing.plan, stored.path)
    except Exception:
        storage.delete_job(job_id)
        raise

    job_dir = storage.job_dir(job_id)

    def work(progress: ProgressCallback):
        return dubbing.run(
            job_id,
            stored.path,
            job_dir=job_dir,
            voice_id=voice_id,
            target_language=target_language,
            progress=progress,
            plan=plan,
            keep_segments=keep_segments,
        )

    try:
        accepted = jobs.submit(job_id, work)
    except Exception:
        storage.delete_job(job_id)
        raise

    logger.info(
        "doblaje encolado job=%s file=%s duración=%.1fs segmentos=%d voz=%s",
        job_id,
        stored.filename,
        plan.media.duration_seconds,
        plan.total,
        voice_id,
    )
    response.headers["Location"] = accepted.status_url
    response.headers["Retry-After"] = "1"
    return DubbingAcceptedResponse(
        **accepted.model_dump(),
        segments_total=plan.total,
        duration_seconds=round(plan.media.duration_seconds, 2),
        segment_seconds=settings.pipeline_segment_seconds,
    )


__all__ = ["router"]
