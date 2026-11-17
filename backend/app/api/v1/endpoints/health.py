"""Endpoint de salud del servicio."""

from __future__ import annotations

import time
from typing import Annotated

from fastapi import APIRouter, Depends, Request

from ....core.config import Settings
from ....core.storage import JobStorage
from ....schemas.audio import EngineInfo, HealthResponse, StorageInfo
from ....services.audio_processor import AudioProcessor
from ...deps import get_processor, get_settings_dep, get_storage

router = APIRouter(tags=["Sistema"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Comprobación de estado del servidor",
    description=(
        "Devuelve `status=ok` si el motor de separación está operativo y "
        "`status=degraded` si falta Demucs/torch o FFmpeg. Pensado para "
        "liveness/readiness probes de Docker o Kubernetes."
    ),
)
def health(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings_dep)],
    storage: Annotated[JobStorage, Depends(get_storage)],
    processor: Annotated[AudioProcessor, Depends(get_processor)],
) -> HealthResponse:
    """Estado del servidor, del motor de audio y del almacenamiento temporal."""
    engine = EngineInfo(**processor.describe())
    started_at: float = getattr(request.app.state, "started_at", time.perf_counter())

    return HealthResponse(
        status="ok" if engine.ready else "degraded",
        app=settings.app_name,
        version=settings.version,
        environment=settings.environment,
        uptime_seconds=round(time.perf_counter() - started_at, 2),
        engine=engine,
        storage=StorageInfo(**storage.stats()),
    )
