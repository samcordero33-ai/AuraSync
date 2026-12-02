"""Esquemas Pydantic (contratos de entrada/salida de la API)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

JOB_ID_FIELD = Field(
    ...,
    pattern=r"^[0-9a-f]{32}$",
    description="Identificador devuelto por `/audio/upload`.",
    examples=["6f1c2a9b4e8d4c1f9a3b5d7e0f2a4c68"],
)


class StemInfo(BaseModel):
    """Pista de audio generada por el motor de separación."""

    model_config = ConfigDict(protected_namespaces=())

    name: str = Field(..., description="Nombre lógico de la pista.", examples=["vocals"])
    filename: str = Field(..., description="Nombre del archivo en disco.")
    size_bytes: int = Field(..., description="Tamaño del archivo en bytes.")
    path: str = Field(..., description="Ruta absoluta en el servidor.")
    download_url: str = Field(..., description="URL relativa para descargar la pista.")


class UploadResponse(BaseModel):
    """Resultado de la subida de un archivo multimedia."""

    job_id: str
    filename: str
    content_type: str | None = None
    size_bytes: int
    sha256: str
    duration_seconds: float | None = Field(
        None, description="Duración detectada del audio (si FFprobe está disponible)."
    )
    uploaded_at: datetime
    next_step: str = Field(
        default="POST /api/v1/audio/separate con el cuerpo {'job_id': '<job_id>'}",
        description="Pista para el cliente sobre el siguiente paso del flujo.",
    )


class SeparateRequest(BaseModel):
    """Parámetros de la separación de pistas."""

    job_id: str = JOB_ID_FIELD
    model_name: str | None = Field(
        None,
        description="Modelo Demucs a usar. Por defecto `htdemucs`. "
        "`htdemucs_ft` ofrece más calidad a ~4x coste.",
        examples=["htdemucs"],
    )
    shifts: int | None = Field(
        None, ge=1, le=10, description="Desplazamientos aleatorios (calidad vs. velocidad)."
    )
    device: Literal["auto", "cpu", "cuda", "mps"] | None = Field(
        None, description="Dispositivo de cómputo; `auto` detecta GPU si existe."
    )


class SeparationResponse(BaseModel):
    """Resultado de la separación, con las rutas de voces e instrumental."""

    job_id: str
    model: str
    device: str
    sample_rate: int = Field(..., description="Frecuencia de muestreo de salida (Hz).")
    duration_seconds: float = Field(..., description="Duración del audio procesado.")
    processing_seconds: float = Field(..., description="Tiempo de cómputo empleado.")
    realtime_factor: float = Field(
        ..., description="processing_seconds / duration_seconds (menor es mejor)."
    )
    vocals: StemInfo
    instrumental: StemInfo
    stems: list[StemInfo] = Field(default_factory=list, description="Todas las pistas generadas.")


class JobResponse(BaseModel):
    """Estado de un trabajo y pistas disponibles."""

    job_id: str
    ready: bool = Field(..., description="`true` si la separación ya se ejecutó.")
    stems: list[StemInfo] = Field(default_factory=list)


class EngineInfo(BaseModel):
    """Estado del motor de separación."""

    engine: str
    model: str
    device: str
    ready: bool
    ffmpeg: bool
    ffprobe: bool


class StorageInfo(BaseModel):
    """Estado del almacenamiento temporal."""

    data_dir: str
    active_jobs: int
    free_disk_gb: float


class TranscriptionInfo(BaseModel):
    """Estado del motor de transcripción (WhisperX)."""

    engine: str = Field(..., description="`whisperx` o `mock`.")
    model: str
    device: str
    compute_type: str
    align: bool = Field(..., description="Alineación fonética a nivel de palabra activada.")
    ready: bool


class TranslationInfo(BaseModel):
    """Estado del servicio de traducción."""

    provider: str = Field(..., description="Proveedor resuelto (`openai`, `deepl`, `marian`…).")
    target_language: str
    ready: bool


class VoiceInfo(BaseModel):
    """Estado del motor de conversión de voz (Fase 3)."""

    engine: str = Field(..., description="Backend efectivo: `rvc`, `dsp` o `mock`.")
    device: str
    f0_method: str = Field(..., description="Extractor de F0 resuelto.")
    f0_methods: dict[str, bool] = Field(
        default_factory=dict, description="Métodos de F0 disponibles en este entorno."
    )
    profiles: int = Field(0, description="Perfiles de voz en el catálogo.")
    rvc_models: int = Field(0, description="Perfiles con checkpoint `.pth`.")
    index_backend: str = Field("numpy", description="`faiss` o `numpy`.")
    ready: bool


class MixerInfo(BaseModel):
    """Estado del mezclador y masterizador."""

    ready: bool
    default_target_lufs: float
    limiter: bool
    loudness_standard: str


class HealthResponse(BaseModel):
    """Respuesta de ``GET /health``."""

    status: Literal["ok", "degraded"]
    app: str
    version: str
    environment: str
    uptime_seconds: float
    engine: EngineInfo
    transcription: TranscriptionInfo
    translation: TranslationInfo
    voice: VoiceInfo
    mixer: MixerInfo
    storage: StorageInfo


class PingResponse(BaseModel):
    """Respuesta de ``GET /ping``: señal de vida sin tocar los motores."""

    status: Literal["ok"]
    app: str
    version: str
    uptime_seconds: float


class ErrorResponse(BaseModel):
    """Formato uniforme de error de la API."""

    code: str
    message: str
    details: dict[str, object] | None = None
