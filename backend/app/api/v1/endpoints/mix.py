"""Endpoint de mezcla final (voz convertida + instrumental).

Cierra el pipeline de doblaje: recibe las dos pistas, las acondiciona, aplica
*ducking*, normaliza sonoridad a un objetivo LUFS y entrega un máster con techo
de pico controlado.

Acepta ``job_id`` (las rutas se resuelven solas dentro del trabajo) o rutas
explícitas validadas contra ``AURASYNC_DATA_DIR``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, status
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from ....core.config import Settings
from ....core.exceptions import JobNotFoundError
from ....core.paths import resolve_within
from ....core.storage import JobStorage
from ....schemas.voice import MixRequest, MixResponse
from ....services.audio_mixer_service import AudioMixerService, MixParams
from ....services.background_jobs import BackgroundJobRunner
from ...deps import get_background_jobs, get_mixer, get_settings_dep, get_storage

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/audio", tags=["Mezcla"])

StorageDep = Annotated[JobStorage, Depends(get_storage)]
SettingsDep = Annotated[Settings, Depends(get_settings_dep)]
MixerDep = Annotated[AudioMixerService, Depends(get_mixer)]
JobsDep = Annotated[BackgroundJobRunner, Depends(get_background_jobs)]


# ----------------------------------------------------------------------
# POST /audio/mix
# ----------------------------------------------------------------------
@router.post(
    "/mix",
    response_model=MixResponse,
    status_code=status.HTTP_200_OK,
    summary="Mezcla la voz (clonada) con el instrumental y masteriza",
    responses={
        400: {"description": "Rutas inválidas o pistas ilegibles"},
        403: {"description": "Ruta fuera del directorio de datos"},
        404: {"description": "Trabajo o pistas inexistentes"},
        409: {"description": "La conversión aún no está completada"},
        422: {"description": "Fallo de mezcla o resultado en silencio"},
    },
)
async def mix_tracks(
    payload: MixRequest,
    storage: StorageDep,
    settings: SettingsDep,
    mixer: MixerDep,
    jobs: JobsDep,
) -> MixResponse:
    """Genera el máster final del doblaje.

    Cadena aplicada (ver ``audio_mixer_service``):

    1. paso alto, de-esser, presencia y aire en la voz;
    2. paso alto y nivelación en el fondo;
    3. *ducking* del fondo cuando hay voz;
    4. suma, normalización a ``target_lufs`` y limitador a ``ceiling_dbfs``.

    Con ``job_id`` se usa ``converted/vocals_converted.wav`` si existe
    (``use_converted=true``) y ``stems/instrumental.wav``.
    """
    if payload.job_id and payload.use_converted:
        jobs.ensure_result_ready(payload.job_id)
    job_id = payload.job_id or storage.create_job()
    vocal_path, instrumental_path = _resolve_tracks(payload, storage)
    params = _build_params(payload, settings)

    output_path = storage.mix_path(job_id, params.output_format)
    result = await run_in_threadpool(
        mixer.mix,
        vocal_path,
        instrumental_path,
        output_path,
        params=params,
        job_id=job_id,
    )

    _write_json(storage.mix_meta_path(job_id), result.to_dict())
    logger.info(
        "mezcla job=%s lufs=%.1f pico=%.1f dBFS ducking=%.1f dB",
        job_id,
        result.lufs,
        result.peak_dbfs,
        result.ducking_applied_db,
    )

    return MixResponse(
        **result.to_dict(),
        download_url=f"{settings.api_v1_prefix}/audio/jobs/{job_id}/mix",
    )


# ----------------------------------------------------------------------
# Descarga y metadatos
# ----------------------------------------------------------------------
@router.get(
    "/jobs/{job_id}/mix",
    response_class=FileResponse,
    summary="Descarga la mezcla final",
    responses={404: {"description": "El trabajo no tiene mezcla"}},
)
def download_mix(job_id: str, storage: StorageDep) -> FileResponse:
    """Devuelve el máster (WAV o MP3, el que exista)."""
    for extension, media_type in (("wav", "audio/wav"), ("mp3", "audio/mpeg")):
        path = storage.mix_path(job_id, extension)
        if path.is_file():
            return FileResponse(
                path=path,
                media_type=media_type,
                filename=f"aurasync_{job_id}_mix.{extension}",
            )
    raise JobNotFoundError(
        "Este trabajo aún no tiene mezcla final.",
        details={"job_id": job_id},
    )


@router.get(
    "/jobs/{job_id}/mix/metadata",
    summary="Métricas de la mezcla (LUFS, pico, ducking)",
    responses={404: {"description": "El trabajo no tiene mezcla"}},
)
def get_mix_metadata(job_id: str, storage: StorageDep) -> dict[str, object]:
    """Devuelve el ``mix.json`` guardado al mezclar."""
    path = storage.mix_meta_path(job_id)
    if not path.is_file():
        raise JobNotFoundError(
            "Este trabajo aún no tiene métricas de mezcla.",
            details={"job_id": job_id},
        )
    return json.loads(path.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _resolve_tracks(payload: MixRequest, storage: JobStorage) -> tuple[Path, Path]:
    """Localiza la pista vocal y el instrumental."""
    if not payload.job_id:
        assert payload.vocal_path and payload.instrumental_path  # validado por el esquema
        return (
            resolve_within(payload.vocal_path, storage.root, field="vocal_path"),
            resolve_within(payload.instrumental_path, storage.root, field="instrumental_path"),
        )

    job_id = payload.job_id
    instrumental = storage.stems_dir(job_id) / "instrumental.wav"
    if not instrumental.is_file():
        raise JobNotFoundError(
            "El trabajo no tiene instrumental. Ejecuta /audio/separate primero.",
            details={"job_id": job_id},
        )

    converted = storage.converted_path(job_id)
    original = storage.stems_dir(job_id) / "vocals.wav"
    if payload.use_converted and converted.is_file():
        vocal = converted
    elif original.is_file():
        vocal = original
    else:
        raise JobNotFoundError(
            "El trabajo no tiene pista vocal. Ejecuta /audio/separate o /voice/convert.",
            details={"job_id": job_id},
        )
    return vocal, instrumental


def _build_params(payload: MixRequest, settings: Settings) -> MixParams:
    """Combina la petición con los valores por defecto del servidor."""

    def pick(value: object, default: object) -> object:
        return default if value is None else value

    return MixParams(
        sample_rate=int(pick(payload.sample_rate, settings.mix_sample_rate)),
        channels=int(pick(payload.channels, 2)),
        vocal_gain_db=float(pick(payload.vocal_gain_db, settings.mix_vocal_gain_db)),
        instrumental_gain_db=float(
            pick(payload.instrumental_gain_db, settings.mix_instrumental_gain_db)
        ),
        ducking_db=float(pick(payload.ducking_db, settings.mix_ducking_db)),
        target_lufs=float(pick(payload.target_lufs, settings.mix_target_lufs)),
        ceiling_dbfs=float(pick(payload.ceiling_dbfs, settings.mix_ceiling_dbfs)),
        vocal_highpass_hz=float(pick(payload.vocal_highpass_hz, settings.mix_vocal_highpass_hz)),
        presence_db=float(pick(payload.presence_db, settings.mix_presence_db)),
        air_db=float(pick(payload.air_db, settings.mix_air_db)),
        deesser=bool(pick(payload.deesser, settings.mix_deesser)),
        instrumental_highpass_hz=float(
            pick(payload.instrumental_highpass_hz, settings.mix_instrumental_highpass_hz)
        ),
        output_format=str(pick(payload.output_format, settings.mix_output_format)),
    )


def _write_json(path: Path, payload: dict[str, object]) -> None:
    """Escribe un JSON legible creando el directorio si hace falta."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


__all__ = ["router"]
