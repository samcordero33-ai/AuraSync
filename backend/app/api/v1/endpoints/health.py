"""Endpoint de salud del servicio."""

from __future__ import annotations

import time
from typing import Annotated

from fastapi import APIRouter, Depends, Request

from ....core.config import Settings
from ....core.storage import JobStorage
from ....schemas.audio import (
    EngineInfo,
    HealthResponse,
    MixerInfo,
    PingResponse,
    StorageInfo,
    TranscriptionInfo,
    TranslationInfo,
    VoiceInfo,
)
from ....services.audio_mixer_service import AudioMixerService
from ....services.audio_processor import AudioProcessor
from ....services.transcription_service import TranscriptionService
from ....services.translation_service import TranslationService
from ....services.voice_conversion_service import VoiceConversionService
from ...deps import (
    get_mixer,
    get_processor,
    get_settings_dep,
    get_storage,
    get_transcription_service,
    get_translation_service,
    get_voice_conversion,
)

router = APIRouter(tags=["Sistema"])


@router.get(
    "/ping",
    response_model=PingResponse,
    summary="Señal de vida del servidor",
    description=(
        "Respuesta mínima y barata (sin comprobar motores ni disco) para separar "
        "'no llego al servidor' de 'el servidor está degradado'. La app Android la "
        "usa como primer paso del diagnóstico de conexión."
    ),
)
def ping(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> PingResponse:
    """Responde `ok` en cuanto el proceso HTTP está vivo."""
    started_at: float = getattr(request.app.state, "started_at", time.perf_counter())
    return PingResponse(
        status="ok",
        app=settings.app_name,
        version=settings.version,
        uptime_seconds=round(time.perf_counter() - started_at, 2),
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Comprobación de estado del servidor",
    description=(
        "Devuelve `status=ok` si todos los motores (separación, transcripción, "
        "traducción y conversión de voz) están operativos, y `status=degraded` si a "
        "alguno le faltan dependencias o credenciales. Pensado para liveness/readiness "
        "probes."
    ),
)
def health(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings_dep)],
    storage: Annotated[JobStorage, Depends(get_storage)],
    processor: Annotated[AudioProcessor, Depends(get_processor)],
    transcription: Annotated[TranscriptionService, Depends(get_transcription_service)],
    translation: Annotated[TranslationService, Depends(get_translation_service)],
    voice: Annotated[VoiceConversionService, Depends(get_voice_conversion)],
    mixer: Annotated[AudioMixerService, Depends(get_mixer)],
) -> HealthResponse:
    """Estado del servidor y de cada motor del pipeline."""
    engine = EngineInfo(**processor.describe())
    transcription_info = TranscriptionInfo(**transcription.describe())
    translation_info = TranslationInfo(**translation.describe())
    voice_info = VoiceInfo(**voice.describe())
    mixer_info = MixerInfo(**mixer.describe())
    started_at: float = getattr(request.app.state, "started_at", time.perf_counter())

    all_ready = (
        engine.ready and transcription_info.ready and translation_info.ready and voice_info.ready
    )

    return HealthResponse(
        status="ok" if all_ready else "degraded",
        app=settings.app_name,
        version=settings.version,
        environment=settings.environment,
        uptime_seconds=round(time.perf_counter() - started_at, 2),
        engine=engine,
        transcription=transcription_info,
        translation=translation_info,
        voice=voice_info,
        mixer=mixer_info,
        storage=StorageInfo(**storage.stats()),
    )
