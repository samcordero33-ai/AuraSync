"""Endpoint de traducción adaptada al doblaje.

Recibe la transcripción (el mismo JSON que devuelve ``/audio/transcribe``) y
devuelve el texto en español latinoamericano con **los mismos intervalos
temporales**, listo para alimentar el motor de TTS de la Fase 4.
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends
from starlette.concurrency import run_in_threadpool

from ....schemas.transcription import TranslateRequest, TranslationResponse
from ....services.translation_service import TranslationService
from ...deps import get_translation_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/text", tags=["Traducción"])

TranslationDep = Annotated[TranslationService, Depends(get_translation_service)]


@router.post(
    "/translate",
    response_model=TranslationResponse,
    summary="Traduce una transcripción al español latino respetando los tiempos",
    responses={
        422: {"description": "Contrato de transcripción inválido"},
        502: {"description": "Fallo del proveedor de traducción"},
    },
)
async def translate_transcript(
    payload: TranslateRequest,
    service: TranslationDep,
) -> TranslationResponse:
    """Traduce y reajusta cada segmento al hueco temporal del original.

    El proveedor recibe el tiempo disponible de cada segmento como restricción,
    de modo que la traducción nace ya condicionada por la duración del doblaje.
    Después se aplica la normalización léxica a español latinoamericano, la
    condensación automática si el texto se desborda y la redistribución de las
    palabras traducidas dentro del intervalo original.

    Cada segmento devuelve ``speed_factor`` (aceleración que deberá aplicar el
    TTS) y ``status`` (``ok`` / ``tight`` / ``overflow``), lo que permite al
    cliente decidir si regenera el guion o acepta una locución más rápida.
    """
    return await run_in_threadpool(
        service.translate,
        payload.transcription,
        target_language=payload.target_language,
        provider=payload.provider,
        preserve_timings=payload.preserve_timings,
        max_speed_factor=payload.max_speed_factor,
        compress=payload.compress,
    )
