"""Excepciones de dominio de AuraSync.

El dominio nunca conoce HTTP: cada excepción declara su ``status_code`` y un
``code`` estable que el manejador global traduce a una respuesta JSON uniforme.
"""

from __future__ import annotations

from typing import Any


class AuraSyncError(Exception):
    """Base de todos los errores controlados de la aplicación."""

    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_payload(self) -> dict[str, Any]:
        """Representación serializable del error para la respuesta HTTP."""
        payload: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.details:
            payload["details"] = self.details
        return payload


class UnsupportedMediaTypeError(AuraSyncError):
    """El archivo subido no es audio/vídeo soportado."""

    status_code = 415
    code = "unsupported_media_type"


class PayloadTooLargeError(AuraSyncError):
    """El archivo supera el límite configurado."""

    status_code = 413
    code = "payload_too_large"


class InvalidPayloadError(AuraSyncError):
    """La petición llegó vacía o mal formada."""

    status_code = 400
    code = "invalid_payload"


class JobNotFoundError(AuraSyncError):
    """El identificador de trabajo no existe o ya expiró."""

    status_code = 404
    code = "job_not_found"


class JobConflictError(AuraSyncError):
    """Trabajo activo o resultado aún no disponible."""

    status_code = 409
    code = "job_conflict"


class JobQueueFullError(AuraSyncError):
    """La cola local está llena o el worker se está apagando."""

    status_code = 503
    code = "job_queue_full"


class AudioProcessingError(AuraSyncError):
    """Fallo durante la normalización o la separación de pistas."""

    status_code = 422
    code = "audio_processing_failed"


class EngineUnavailableError(AuraSyncError):
    """El motor de separación (Demucs/torch) no está instalado o no es usable."""

    status_code = 503
    code = "engine_unavailable"


class TranscriptionError(AuraSyncError):
    """Fallo durante la transcripción o la alineación fonética."""

    status_code = 422
    code = "transcription_failed"


class TranslationError(AuraSyncError):
    """Fallo del proveedor de traducción (API externa o modelo local)."""

    status_code = 502
    code = "translation_failed"


class TranscriptNotFoundError(AuraSyncError):
    """No existe transcripción guardada para el trabajo indicado."""

    status_code = 404
    code = "transcript_not_found"


class VoiceNotFoundError(AuraSyncError):
    """El perfil de voz solicitado no está en el catálogo."""

    status_code = 404
    code = "voice_not_found"


class VoiceConversionError(AuraSyncError):
    """Fallo durante la conversión de voz (RVC o DSP)."""

    status_code = 422
    code = "voice_conversion_failed"


class MixingError(AuraSyncError):
    """Fallo al mezclar o masterizar las pistas."""

    status_code = 422
    code = "mixing_failed"


class ForbiddenPathError(AuraSyncError):
    """La ruta solicitada está fuera del directorio de datos permitido."""

    status_code = 403
    code = "forbidden_path"
