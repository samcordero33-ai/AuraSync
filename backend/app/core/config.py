"""Configuración central de AuraSync.

Toda la configuración se resuelve mediante variables de entorno con el prefijo
``AURASYNC_`` (metodología 12-factor). Esto permite el mismo binario en local,
staging y producción sin cambios de código.
"""

from __future__ import annotations

import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

#: Extensiones aceptadas por el endpoint de subida (audio y vídeo).
DEFAULT_EXTENSIONS: tuple[str, ...] = (
    "wav",
    "mp3",
    "flac",
    "ogg",
    "m4a",
    "aac",
    "opus",
    "wma",
    "mp4",
    "mov",
    "mkv",
    "webm",
    "avi",
)


class Settings(BaseSettings):
    """Parámetros de ejecución del backend."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="AURASYNC_",
        extra="ignore",
    )

    # --- Identidad de la aplicación -------------------------------------
    app_name: str = "AuraSync API"
    version: str = "0.1.0"
    environment: Literal["local", "staging", "production"] = "local"
    debug: bool = False
    api_v1_prefix: str = "/api/v1"

    # --- Almacenamiento temporal de trabajos ----------------------------
    data_dir: Path = Field(default_factory=lambda: Path(tempfile.gettempdir()) / "aurasync")
    max_upload_size_mb: int = 500
    job_ttl_hours: int = 12
    allowed_extensions: tuple[str, ...] = DEFAULT_EXTENSIONS

    # --- Motor de separación (Demucs) -----------------------------------
    #: ``demucs`` ejecuta el modelo real; ``mock`` genera pistas sintéticas
    #: (pensado para CI y tests rápidos sin GPU ni descarga de pesos).
    engine: Literal["demucs", "mock"] = "demucs"
    demucs_model: str = "htdemucs"
    demucs_device: str = "auto"
    demucs_shifts: int = 1
    demucs_overlap: float = 0.25
    demucs_jobs: int = 0
    demucs_segment: int | None = None

    # --- Red ------------------------------------------------------------
    cors_origins: tuple[str, ...] = ("*",)
    log_level: str = "INFO"

    # --- Validadores ----------------------------------------------------
    @field_validator("allowed_extensions", mode="before")
    @classmethod
    def _parse_extensions(cls, value: object) -> object:
        """Acepta ``AURASYNC_ALLOWED_EXTENSIONS="wav,mp3"`` o una tupla."""
        if isinstance(value, str):
            return tuple(
                item.strip().lower().lstrip(".") for item in value.split(",") if item.strip()
            )
        return value

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_origins(cls, value: object) -> object:
        """Acepta ``AURASYNC_CORS_ORIGINS="http://localhost:3000,..."``."""
        if isinstance(value, str):
            return tuple(item.strip() for item in value.split(",") if item.strip())
        return value

    # --- Derivados ------------------------------------------------------
    @property
    def max_upload_size_bytes(self) -> int:
        """Límite de subida expresado en bytes."""
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def is_production(self) -> bool:
        return self.environment == "production"


@lru_cache
def get_settings() -> Settings:
    """Devuelve la configuración como singleton (cacheada por proceso).

    Se cachea para que FastAPI pueda usarla como dependencia sin reconstruir el
    objeto en cada petición. En tests se invalida con ``get_settings.cache_clear()``.
    """
    return Settings()
