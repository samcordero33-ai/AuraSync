"""Endpoints de conversión de voz (Speech-to-Speech).

Flujo completo del doblaje con AuraSync::

    POST /api/v1/audio/upload        -> job_id
    POST /api/v1/audio/separate      -> vocals.wav + instrumental.wav
    POST /api/v1/audio/transcribe    -> palabras con marcas de tiempo
    POST /api/v1/text/translate      -> texto adaptado al español latino
    POST /api/v1/voice/convert       -> voz clonada (misma duración y sincronía)
    POST /api/v1/audio/mix           -> máster final

``/voice/convert`` acepta la pista por ``job_id`` (recomendado) o por ``path``
dentro de ``AURASYNC_DATA_DIR``. Si se usa ``path`` se crea un trabajo nuevo para
alojar el resultado, de modo que siempre hay una URL de descarga.
"""

from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, Query, status
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from ....core.config import Settings
from ....core.exceptions import JobNotFoundError
from ....core.paths import resolve_within
from ....core.storage import JobStorage
from ....schemas.voice import (
    ConvertRequest,
    ConvertResponse,
    VoiceListResponse,
    VoiceProfileInfo,
    VoiceReferenceRequest,
)
from ....services.audio_io import load_audio
from ....services.voice_analysis import timbre_vector
from ....services.voice_conversion_service import (
    ConversionParams,
    SegmentWindow,
    VoiceConversionService,
    merge_segments_from_transcript,
)
from ....services.voice_models import (
    BUILTIN_VOICE_ID,
    VoiceProfile,
    VoiceRegistry,
    describe_profiles,
)
from ...deps import get_settings_dep, get_storage, get_voice_conversion, get_voice_registry

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/voice", tags=["Voz"])

StorageDep = Annotated[JobStorage, Depends(get_storage)]
SettingsDep = Annotated[Settings, Depends(get_settings_dep)]
RegistryDep = Annotated[VoiceRegistry, Depends(get_voice_registry)]
ConversionDep = Annotated[VoiceConversionService, Depends(get_voice_conversion)]


# ----------------------------------------------------------------------
# POST /voice/convert
# ----------------------------------------------------------------------
@router.post(
    "/convert",
    response_model=ConvertResponse,
    status_code=status.HTTP_200_OK,
    summary="Convierte una pista vocal a la voz de un perfil",
    responses={
        400: {"description": "Ruta inválida o referencia ilegible"},
        403: {"description": "Ruta fuera del directorio de datos"},
        404: {"description": "Trabajo o perfil de voz inexistente"},
        422: {"description": "Audio ilegible o fallo de conversión"},
        503: {"description": "Backend de conversión no disponible"},
    },
)
async def convert_voice(
    payload: ConvertRequest,
    storage: StorageDep,
    settings: SettingsDep,
    registry: RegistryDep,
    service: ConversionDep,
) -> ConvertResponse:
    """Convierte la pista vocal conservando entonación, ritmo y duración.

    El resultado se guarda en ``<job>/converted/vocals_converted.wav`` y puede
    pasarse directamente a ``POST /audio/mix``.

    Notas de implementación:

    * La duración de salida es **exactamente** la de entrada; el desfase medido se
      devuelve en ``max_offset_error_ms``.
    * Con ``voice_id="auto"`` se elige el perfil más parecido por similitud de
      timbre (búsqueda vectorial en el índice).
    * Con ``reference_path`` se crea un perfil al vuelo a partir de un audio.
    """
    source = _resolve_source(payload, storage)
    job_id = payload.job_id or storage.create_job()
    params = _build_params(payload, settings)
    profile = await run_in_threadpool(_resolve_voice, payload, registry, storage, source, params)
    segments = _resolve_segments(payload, storage, job_id)

    output_path = storage.converted_path(job_id)
    result = await run_in_threadpool(
        service.convert,
        source,
        voice=profile,
        output_path=output_path,
        params=params,
        segments=segments,
        job_id=job_id,
    )

    if payload.save:
        _write_json(storage.conversion_meta_path(job_id), result.to_dict())

    logger.info(
        "conversión job=%s voice=%s engine=%s desfase=%.0f ms",
        job_id,
        result.voice_id,
        result.engine,
        result.max_offset_error_ms,
    )

    return ConvertResponse(
        **result.to_dict(),
        download_url=f"{settings.api_v1_prefix}/voice/jobs/{job_id}/converted",
    )


# ----------------------------------------------------------------------
# Catálogo de perfiles
# ----------------------------------------------------------------------
@router.get(
    "/profiles",
    response_model=VoiceListResponse,
    summary="Lista los perfiles de voz disponibles",
)
def list_profiles(
    registry: RegistryDep,
    compare_to: Annotated[
        str | None,
        Query(description="Perfil de referencia para calcular la distancia de timbre."),
    ] = None,
) -> VoiceListResponse:
    """Devuelve el catálogo con los estadísticos acústicos de cada perfil."""
    profiles = registry.list()
    reference = registry.get(compare_to) if compare_to else None
    return VoiceListResponse(
        profiles=[
            VoiceProfileInfo(**item) for item in describe_profiles(profiles, reference=reference)
        ],
        total=len(profiles),
        index_backend=registry.index.backend,
        models_dir=str(registry.root),
    )


@router.post(
    "/profiles",
    response_model=VoiceProfileInfo,
    status_code=status.HTTP_201_CREATED,
    summary="Crea un perfil de voz desde un audio de referencia",
    responses={400: {"description": "Referencia demasiado corta o sin voz"}},
)
async def create_profile(
    payload: VoiceReferenceRequest,
    storage: StorageDep,
    registry: RegistryDep,
) -> VoiceProfileInfo:
    """Analiza el audio de referencia (F0, formantes, timbre) y registra el perfil.

    Sirve para "clonar por muestra" sin entrenar nada: el backend DSP traslada las
    características acústicas de la referencia a la pista vocal.
    """
    reference = resolve_within(payload.reference_path, storage.root, field="reference_path")
    profile = await run_in_threadpool(
        registry.build_from_reference,
        reference,
        voice_id=payload.voice_id,
        name=payload.name,
        description=payload.description,
    )
    return VoiceProfileInfo(**profile.describe())


# ----------------------------------------------------------------------
# Descarga y metadatos
# ----------------------------------------------------------------------
@router.get(
    "/jobs/{job_id}/converted",
    response_class=FileResponse,
    summary="Descarga la pista vocal convertida",
    responses={404: {"description": "El trabajo no tiene conversión"}},
)
def download_converted(job_id: str, storage: StorageDep) -> FileResponse:
    """Devuelve el WAV con la voz clonada."""
    path = storage.converted_path(job_id)
    if not path.is_file():
        raise JobNotFoundError(
            "Este trabajo aún no tiene una voz convertida.",
            details={"job_id": job_id},
        )
    return FileResponse(
        path=path, media_type="audio/wav", filename=f"aurasync_{job_id}_converted.wav"
    )


@router.get(
    "/jobs/{job_id}/conversion",
    summary="Metadatos de la conversión (parámetros, F0, sincronía)",
    responses={404: {"description": "El trabajo no tiene conversión"}},
)
def get_conversion(job_id: str, storage: StorageDep) -> dict[str, object]:
    """Devuelve el ``conversion.json`` guardado durante la conversión."""
    path = storage.conversion_meta_path(job_id)
    if not path.is_file():
        raise JobNotFoundError(
            "Este trabajo aún no tiene metadatos de conversión.",
            details={"job_id": job_id},
        )
    return json.loads(path.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _resolve_source(payload: ConvertRequest, storage: JobStorage) -> Path:
    """Localiza la pista a convertir (por ``job_id`` o por ruta validada)."""
    if payload.job_id:
        path = storage.stems_dir(payload.job_id) / f"{payload.stem}.wav"
        if not path.is_file():
            raise JobNotFoundError(
                "La pista solicitada no existe. Ejecuta /audio/separate antes de convertir.",
                details={"job_id": payload.job_id, "stem": payload.stem},
            )
        return path

    assert payload.path is not None  # garantizado por el validador del esquema
    return resolve_within(payload.path, storage.root)


def _resolve_voice(
    payload: ConvertRequest,
    registry: VoiceRegistry,
    storage: JobStorage,
    source: Path,
    params: ConversionParams,
) -> VoiceProfile:
    """Determina el perfil de destino: referencia, autodetección o catálogo."""
    if payload.reference_path:
        reference = resolve_within(payload.reference_path, storage.root, field="reference_path")
        voice_id = payload.voice_id
        if voice_id in {BUILTIN_VOICE_ID, "auto"}:
            voice_id = f"ref_{uuid.uuid4().hex[:8]}"
        return registry.build_from_reference(reference, voice_id=voice_id, persist=payload.save)

    if payload.voice_id == "auto":
        clip = load_audio(source, sample_rate=registry.get(BUILTIN_VOICE_ID).sample_rate, mono=True)
        match = registry.best_match(timbre_vector(clip), index_rate=params.index_rate)
        if match is None:
            logger.info("sin perfiles con timbre analizado: se usa el perfil neutro")
            return registry.get(BUILTIN_VOICE_ID)
        return match

    return registry.get(payload.voice_id)


def _resolve_segments(
    payload: ConvertRequest, storage: JobStorage, job_id: str
) -> list[SegmentWindow] | None:
    """Segmentos explícitos o los del ``transcript.json`` del trabajo."""
    if payload.segments:
        return [
            SegmentWindow(start_ms=segment.start_ms, end_ms=segment.end_ms, id=segment.id)
            for segment in payload.segments
        ]
    if not (payload.use_transcript and payload.job_id):
        return None

    transcript = storage.transcript_path(job_id)
    if not transcript.is_file():
        logger.debug("el trabajo %s no tiene transcript.json", job_id)
        return None

    windows = merge_segments_from_transcript(json.loads(transcript.read_text(encoding="utf-8")))
    return windows or None


def _build_params(payload: ConvertRequest, settings: Settings) -> ConversionParams:
    """Combina la petición con los valores por defecto del servidor."""

    def pick(value: object, default: object) -> object:
        return default if value is None else value

    return ConversionParams(
        pitch_shift=float(pick(payload.pitch_shift, 0.0)),
        index_rate=float(pick(payload.index_rate, settings.rvc_index_rate)),
        filter_radius=int(pick(payload.filter_radius, settings.rvc_filter_radius)),
        rms_mix_rate=float(pick(payload.rms_mix_rate, settings.rvc_rms_mix_rate)),
        protect=float(pick(payload.protect, settings.rvc_protect)),
        formant_shift=float(pick(payload.formant_shift, 0.0)),
        match_profile_f0=bool(pick(payload.match_profile_f0, True)),
        match_profile_formants=bool(pick(payload.match_profile_formants, True)),
        f0_method=str(pick(payload.f0_method, settings.rvc_f0_method)),
        engine=pick(payload.engine, settings.voice_engine),
        split_by_segment=payload.split_by_segment,
    )


def _write_json(path: Path, payload: dict[str, object]) -> None:
    """Escribe un JSON legible creando el directorio si hace falta."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


__all__ = ["router"]
