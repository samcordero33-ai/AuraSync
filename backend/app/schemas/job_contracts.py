"""Contratos mínimos compartidos por todos los trabajos asíncronos.

Vive aparte de ``jobs.py`` para romper el ciclo de importación: ``jobs`` conoce
los resultados concretos (conversión y doblaje) y ambos necesitan el acuse.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

JobState = Literal["queued", "processing", "completed", "failed"]


class JobAcceptedResponse(BaseModel):
    """Acuse inmediato; no contiene un resultado que aún no existe."""

    job_id: str
    status: Literal["queued", "processing"] = "queued"
    progress: int = Field(0, ge=0, le=100)
    stage: str = "queued"
    status_url: str


__all__ = ["JobAcceptedResponse", "JobState"]
