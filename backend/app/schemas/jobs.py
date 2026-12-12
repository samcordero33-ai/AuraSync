"""Contratos de envío y consulta de trabajos asíncronos.

``result`` es una unión de los dos tipos de resultado que produce el worker:
conversión de voz (``/voice/convert``) y doblaje completo por segmentos
(``/pipeline/dub``). Pydantic la resuelve por forma: cada resultado tiene campos
obligatorios que el otro no posee (``segments_total`` frente a ``f0_method``), así
que no hay ambigüedad.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from .job_contracts import JobAcceptedResponse, JobState
from .pipeline import DubbingResult
from .voice import ConvertResponse


class JobStatusResponse(BaseModel):
    """Estado persistido del último intento de un job."""

    job_id: str
    status: JobState
    progress: int = Field(..., ge=0, le=100, description="Estimación por etapas, no un ETA.")
    stage: str
    created_at: str
    updated_at: str
    output_path: str | None = None
    download_url: str | None = None
    result: ConvertResponse | DubbingResult | None = None
    error: dict[str, object] | None = None


__all__ = ["JobAcceptedResponse", "JobState", "JobStatusResponse"]
