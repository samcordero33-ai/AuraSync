"""Consulta de estado del último intento de conversión de un trabajo."""

from typing import Annotated

from fastapi import APIRouter, Depends

from ....schemas.jobs import JobStatusResponse
from ....services.background_jobs import BackgroundJobRunner
from ...deps import get_background_jobs

router = APIRouter(prefix="/jobs", tags=["Trabajos"])
JobsDep = Annotated[BackgroundJobRunner, Depends(get_background_jobs)]


@router.get(
    "/{job_id}",
    response_model=JobStatusResponse,
    summary="Estado, progreso aproximado y resultado de una conversión",
    responses={404: {"description": "Trabajo inexistente o sin conversión encolada"}},
)
def get_job_status(job_id: str, jobs: JobsDep) -> JobStatusResponse:
    """queued → processing → completed/failed; result solo existe al completar."""
    return jobs.get(job_id)
