"""Contratos de envío y consulta de trabajos de conversión asíncronos."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .voice import ConvertResponse

JobState = Literal["queued", "processing", "completed", "failed"]


class JobAcceptedResponse(BaseModel):
    """Acuse inmediato; no contiene un resultado que aún no existe."""

    job_id: str
    status: Literal["queued", "processing"] = "queued"
    progress: int = Field(0, ge=0, le=100)
    stage: str = "queued"
    status_url: str


class JobStatusResponse(BaseModel):
    """Estado persistido del último intento de conversión de un job."""

    job_id: str
    status: JobState
    progress: int = Field(..., ge=0, le=100, description="Estimación por etapas, no un ETA.")
    stage: str
    created_at: str
    updated_at: str
    output_path: str | None = None
    download_url: str | None = None
    result: ConvertResponse | None = None
    error: dict[str, object] | None = None
