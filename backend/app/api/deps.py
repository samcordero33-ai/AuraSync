"""Dependencias compartidas de FastAPI.

Los servicios viven en ``app.state`` (creados una sola vez en el *lifespan*), de
modo que cada petición recibe la misma instancia cacheada del motor Demucs.
"""

from __future__ import annotations

from fastapi import Request

from ..core.config import Settings
from ..core.storage import JobStorage
from ..services.audio_processor import AudioProcessor


def get_settings_dep(request: Request) -> Settings:
    """Configuración activa de la aplicación."""
    return request.app.state.settings


def get_storage(request: Request) -> JobStorage:
    """Almacén de trabajos en disco."""
    return request.app.state.storage


def get_processor(request: Request) -> AudioProcessor:
    """Motor de separación de pistas."""
    return request.app.state.processor
