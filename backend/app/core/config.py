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

from pydantic import Field, field_validator, model_validator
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

    # --- Transcripción (WhisperX) ---------------------------------------
    #: ``whisperx`` ejecuta el modelo real; ``mock`` genera una transcripción
    #: sintética determinista (CI y tests sin GPU ni descarga de pesos).
    transcription_engine: Literal["whisperx", "mock"] = "whisperx"
    whisper_model: str = "large-v3"
    whisper_device: str = "auto"
    whisper_compute_type: str = "auto"
    whisper_batch_size: int = 16
    whisper_language: str | None = None
    whisper_align: bool = True
    whisper_align_model: str | None = None

    # --- Traducción adaptada al doblaje ---------------------------------
    translation_provider: Literal["auto", "openai", "deepl", "marian", "passthrough"] = "auto"
    translation_target_language: str = "es-419"
    #: Caracteres por segundo de habla natural en español (referencia de doblaje).
    translation_chars_per_second: float = 15.0
    translation_max_speed_factor: float = 1.15
    translation_timeout_seconds: float = 60.0
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    deepl_api_key: str | None = None
    deepl_base_url: str = "https://api-free.deepl.com"
    marian_model: str = "Helsinki-NLP/opus-mt-en-es"

    # --- Worker local de conversión ------------------------------------
    #: Trabajos en ejecución + pendientes; un único hilo ejecuta los modelos.
    voice_job_capacity: int = Field(16, ge=1, le=1024)

    # --- Conversión de voz (Fase 3) -------------------------------------
    #: ``auto`` usa RVC si el runtime y el modelo existen, y si no, el backend DSP.
    voice_engine: Literal["auto", "rvc", "dsp", "mock"] = "auto"
    #: Directorio con los perfiles (manifiesto ``voices.json``, ``.pth``, ``.index``).
    voice_models_dir: Path = Path("models/voices")
    voice_sample_rate: int = 44_100
    rvc_device: str = "auto"
    #: Método de F0 por defecto; ``auto`` resuelve rmvpe → crepe → pyin → dsp.
    rvc_f0_method: Literal["rmvpe", "crepe", "pyin", "dsp", "auto"] = "rmvpe"
    #: Checkpoint de RMVPE (obligatorio solo si se usa ese método).
    rmvpe_model: Path | None = None
    rvc_index_rate: float = 0.75
    rvc_filter_radius: int = 3
    rvc_rms_mix_rate: float = 0.25
    rvc_protect: float = 0.33
    #: Si el runtime de RVC falta, degradar a DSP en lugar de devolver 503.
    rvc_fallback_to_dsp: bool = True
    #: Límite de ajuste automático de F0 hacia el perfil (semitonos).
    voice_max_match_semitones: float = 6.0
    #: Contexto extra al procesar por segmentos y *crossfade* entre ventanas.
    voice_segment_pad_ms: int = 120
    voice_crossfade_ms: int = 30

    # --- Mezcla y masterización (Fase 3) --------------------------------
    mix_sample_rate: int = 44_100
    mix_target_lufs: float = -16.0
    mix_ceiling_dbfs: float = -1.0
    mix_vocal_gain_db: float = 0.0
    mix_instrumental_gain_db: float = -3.0
    #: Atenuación del fondo mientras hay voz. 4 dB es el centro del rango audible
    #: como "el fondo se aparta" sin que el espectador note un bache.
    mix_ducking_db: float = 4.0
    #: Ataque rápido (la voz entra y el fondo cede antes de la primera sílaba).
    mix_ducking_attack_ms: float = 25.0
    #: Liberación suave: la música y los efectos vuelven a su nivel en las pausas.
    mix_ducking_release_ms: float = 320.0
    #: Tope duro de atenuación: el fondo nunca se silencia, ni en los picos de voz.
    mix_ducking_max_db: float = 6.0
    #: ``ffmpeg`` usa ``sidechaincompress``; ``envelope`` la envolvente en NumPy.
    mix_ducking_engine: Literal["ffmpeg", "envelope"] = "ffmpeg"
    mix_vocal_highpass_hz: float = 80.0
    mix_instrumental_highpass_hz: float = 30.0
    mix_presence_db: float = 1.5
    mix_air_db: float = 1.0
    mix_deesser: bool = True
    mix_output_format: Literal["wav", "mp3"] = "wav"

    # --- Doblaje por segmentos (memoria acotada) -------------------------
    #: Duración objetivo de cada bloque. El pico de RAM del pipeline depende de
    #: esto, no de la duración del archivo: 45 s estéreo en float32 son ~16 MB.
    pipeline_segment_seconds: float = Field(40.0, ge=5.0, le=300.0)
    #: Ningún bloque baja de aquí salvo el último, que puede ser más corto.
    pipeline_segment_min_seconds: float = Field(20.0, ge=2.0, le=300.0)
    #: Ningún bloque sube de aquí: es el techo real de memoria por etapa.
    pipeline_segment_max_seconds: float = Field(45.0, ge=5.0, le=600.0)
    #: Duración máxima aceptada por el endpoint de doblaje (30 min por defecto).
    pipeline_max_media_seconds: float = Field(1800.0, ge=1.0)
    #: Tope de bloques por trabajo; evita colas eternas con archivos enormes.
    pipeline_max_segments: int = Field(120, ge=1, le=2000)
    #: Umbral de silencio para elegir los puntos de corte.
    pipeline_silence_db: float = Field(-32.0, ge=-80.0, le=-5.0)
    pipeline_silence_min_ms: int = Field(350, ge=100, le=5000)
    #: Conserva las carpetas de cada bloque (solo para depurar; ocupa disco).
    pipeline_keep_segments: bool = False
    #: Extractor de F0 en modo segmentado. ``auto`` usa el del servidor con RVC y
    #: el autocorrelador DSP con los backends ``dsp``/``mock`` (mucho más barato).
    pipeline_f0_method: Literal["auto", "rmvpe", "crepe", "pyin", "dsp"] = "auto"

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

    @model_validator(mode="after")
    def _check_segment_plan(self) -> Settings:
        """Impide arrancar con un plan de segmentación incoherente."""
        low = self.pipeline_segment_min_seconds
        target = self.pipeline_segment_seconds
        high = self.pipeline_segment_max_seconds
        if not (0 < low <= target <= high):
            raise ValueError(
                "Plan de segmentación incoherente: se requiere "
                "AURASYNC_PIPELINE_SEGMENT_MIN_SECONDS <= "
                "AURASYNC_PIPELINE_SEGMENT_SECONDS <= "
                "AURASYNC_PIPELINE_SEGMENT_MAX_SECONDS "
                f"(recibido {low} / {target} / {high})."
            )
        return self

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
