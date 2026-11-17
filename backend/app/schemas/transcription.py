"""Esquemas de transcripción (WhisperX) y traducción adaptada al doblaje."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class WordTimestamp(BaseModel):
    """Una palabra con su intervalo exacto en milisegundos."""

    word: str = Field(..., description="Palabra normalizada (sin espacios).", examples=["hola"])
    start_ms: int = Field(..., ge=0, description="Inicio en milisegundos.")
    end_ms: int = Field(..., ge=0, description="Fin en milisegundos.")
    score: float | None = Field(
        None, description="Confianza de la alineación forzada (0-1); `null` si no se alineó."
    )
    speaker: str | None = Field(None, description="Etiqueta de hablante (si hay diarización).")

    @model_validator(mode="after")
    def _validate_interval(self) -> WordTimestamp:
        if self.end_ms < self.start_ms:
            raise ValueError(
                f"Intervalo inválido para '{self.word}': end_ms ({self.end_ms}) < start_ms ({self.start_ms})."
            )
        return self

    @property
    def duration_ms(self) -> int:
        """Duración de la palabra en milisegundos."""
        return self.end_ms - self.start_ms


class TranscriptSegment(BaseModel):
    """Un segmento (frase) con sus palabras alineadas."""

    id: int = Field(..., description="Índice del segmento en el audio.")
    start_ms: int = Field(..., ge=0)
    end_ms: int = Field(..., ge=0)
    text: str = Field(..., description="Texto del segmento.")
    words: list[WordTimestamp] = Field(default_factory=list)
    speaker: str | None = None

    @model_validator(mode="after")
    def _validate_interval(self) -> TranscriptSegment:
        if self.end_ms < self.start_ms:
            raise ValueError(
                f"Segmento {self.id}: end_ms ({self.end_ms}) < start_ms ({self.start_ms})."
            )
        return self

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


class TranscriptInput(BaseModel):
    """Contrato mínimo para traducir una transcripción existente.

    ``TranscriptionResponse`` es un superconjunto de este modelo, así que el JSON
    devuelto por ``/audio/transcribe`` puede enviarse tal cual a ``/text/translate``.
    """

    language: str | None = Field(None, description="Idioma de origen detectado (ISO-639-1).")
    duration_ms: int | None = Field(None, description="Duración total del audio.")
    segments: list[TranscriptSegment] = Field(..., min_length=1)


class TranscribeRequest(BaseModel):
    """Parámetros de la transcripción.

    Debe indicarse **exactamente uno** de ``job_id`` o ``path``. Se recomienda
    ``job_id``: ``path`` solo se acepta si está dentro de ``AURASYNC_DATA_DIR``.
    """

    model_config = ConfigDict(protected_namespaces=())

    job_id: str | None = Field(None, description="Trabajo de la Fase 1 con pistas ya separadas.")
    path: str | None = Field(None, description="Ruta absoluta a un audio dentro de DATA_DIR.")
    stem: Literal["vocals", "instrumental"] = Field(
        "vocals", description="Pista a transcribir cuando se usa `job_id`."
    )
    language: str | None = Field(
        None, description="Idioma de origen (ISO-639-1). `null` = autodetección."
    )
    model_name: str | None = Field(None, description="Modelo Whisper (p. ej. `large-v3`).")
    align: bool | None = Field(
        None, description="Forzar alineación fonética; `null` usa la configuración del servidor."
    )
    device: Literal["auto", "cpu", "cuda"] | None = None
    compute_type: str | None = Field(None, description="`int8`, `float16`, `float32`…")
    save: bool = Field(True, description="Persistir el resultado como `transcript.json` del job.")

    @model_validator(mode="after")
    def _validate_source(self) -> TranscribeRequest:
        if bool(self.job_id) == bool(self.path):
            raise ValueError("Indica exactamente uno de 'job_id' o 'path'.")
        return self


class TranscriptionResponse(BaseModel):
    """Transcripción completa con marcas de tiempo a nivel de palabra."""

    job_id: str | None = Field(
        None, description="Trabajo asociado (si se transcribió por `job_id`)."
    )
    source_path: str = Field(..., description="Archivo de audio transcrito.")
    language: str = Field(..., description="Idioma detectado (ISO-639-1).")
    language_probability: float | None = Field(None, description="Confianza de la detección.")
    duration_ms: int = Field(..., description="Duración del audio analizado.")
    model: str
    device: str
    compute_type: str | None = None
    aligned: bool = Field(
        ..., description="`true` si las palabras se alinearon fonéticamente (wav2vec2)."
    )
    processing_seconds: float
    segments: list[TranscriptSegment]
    words: list[WordTimestamp] = Field(
        default_factory=list, description="Todas las palabras aplanadas, en orden temporal."
    )


class TranslatedSegment(BaseModel):
    """Segmento traducido, ajustado al hueco temporal del original."""

    id: int
    start_ms: int
    end_ms: int
    source_text: str = Field(..., description="Texto original del segmento.")
    text: str = Field(..., description="Texto traducido y adaptado al español latino.")
    words: list[WordTimestamp] = Field(default_factory=list)
    duration_ms: int
    chars_per_second: float = Field(..., description="Densidad del texto traducido en el hueco.")
    speed_factor: float = Field(
        ...,
        description="Velocidad relativa que debe aplicar el TTS para caber (1.0 = ritmo natural).",
    )
    status: Literal["ok", "tight", "overflow"] = Field(
        ..., description="`overflow` indica que el texto no cabe ni acelerando dentro del límite."
    )


class TranslationStats(BaseModel):
    """Métricas agregadas del proceso de traducción."""

    segments: int
    characters: int
    overflow_segments: int
    tight_segments: int
    avg_speed_factor: float


class TranslateRequest(BaseModel):
    """Petición de traducción adaptada al doblaje."""

    model_config = ConfigDict(protected_namespaces=())

    transcription: TranscriptInput = Field(..., description="Salida de `/audio/transcribe`.")
    target_language: str = Field("es-419", description="Español latinoamericano por defecto.")
    provider: Literal["auto", "openai", "deepl", "marian", "passthrough"] | None = Field(
        None, description="Proveedor de traducción; `null` usa el configurado en el servidor."
    )
    preserve_timings: bool = Field(
        True, description="Redistribuir las palabras traducidas en el hueco del segmento."
    )
    max_speed_factor: float = Field(
        1.15, ge=1.0, le=2.0, description="Aceleración máxima aceptable para encajar el texto."
    )
    compress: bool = Field(
        True, description="Aplicar condensación automática cuando el texto no cabe."
    )


class TranslationResponse(BaseModel):
    """Traducción con los mismos intervalos temporales que la transcripción."""

    target_language: str
    source_language: str | None = None
    provider: str
    segments: list[TranslatedSegment]
    words: list[WordTimestamp] = Field(default_factory=list)
    stats: TranslationStats
    warnings: list[str] = Field(default_factory=list)
