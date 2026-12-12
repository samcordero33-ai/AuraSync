"""Contratos del doblaje completo por segmentos (``POST /pipeline/dub``)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from .job_contracts import JobAcceptedResponse


class DubbingAcceptedResponse(JobAcceptedResponse):
    """Acuse del trabajo con el plan de segmentación ya calculado.

    El plan se conoce antes de procesar (solo hace falta ``ffprobe`` y detectar
    silencios), así que el cliente puede mostrar "12 segmentos" desde el segundo
    cero en lugar de esperar al primer progreso.
    """

    segments_total: int = Field(..., ge=1, description="Bloques en los que se dividió el audio.")
    duration_seconds: float = Field(..., ge=0, description="Duración total del archivo de entrada.")
    segment_seconds: float = Field(..., ge=0, description="Duración objetivo de cada bloque.")


class SegmentReport(BaseModel):
    """Resultado de un bloque ya procesado."""

    index: int = Field(..., ge=1)
    start_seconds: float
    end_seconds: float
    duration_ms: int
    lufs: float
    peak_dbfs: float
    processing_seconds: float
    words: int = 0


class DubbingResult(BaseModel):
    """Resultado del doblaje completo, listo para descargar.

    ``output_path`` y ``download_url`` son obligatorios porque el worker los usa
    para publicar el estado; el resto describe cómo se llegó hasta ahí.
    """

    job_id: str
    output_path: str
    download_url: str
    duration_ms: int
    segments_total: int = Field(..., ge=1)
    segments_processed: int = Field(..., ge=0)
    segment_seconds: float
    voice_id: str
    target_language: str
    engines: dict[str, str] = Field(
        default_factory=dict, description="Motor realmente usado en cada etapa."
    )
    processing_seconds: float
    realtime_factor: float = Field(..., description="processing_seconds / duración del audio.")
    peak_memory_mb: float | None = Field(
        None, description="Máximo RSS observado por el worker durante el trabajo."
    )
    segments: list[SegmentReport] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


__all__ = ["DubbingAcceptedResponse", "DubbingResult", "SegmentReport"]
