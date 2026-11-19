"""Esquemas de conversión de voz y mezcla final (Fase 3).

Los valores opcionales (``None``) significan "usa el valor configurado en el
servidor": así el cliente puede enviar solo lo que quiere cambiar y la API sigue
siendo determinista con el resto.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class VoiceProfileInfo(BaseModel):
    """Perfil de voz del catálogo."""

    voice_id: str = Field(..., description="Identificador usado en `/voice/convert`.")
    name: str
    description: str | None = None
    source: str = Field(..., description="`manifest`, `discovered`, `reference` o `builtin`.")
    sample_rate: int
    rvc_ready: bool = Field(..., description="Hay checkpoint `.pth` para el backend neuronal.")
    has_index: bool = Field(..., description="Hay índice FAISS `.index` del hablante.")
    has_reference: bool = Field(..., description="Hay audio de referencia analizado.")
    f0_median_hz: float | None = Field(None, description="F0 mediana de la referencia (Hz).")
    f0_std_hz: float | None = None
    voiced_ratio: float | None = None
    formants: dict[str, float | None] = Field(
        default_factory=dict, description="F1-F3 estimadas por LPC (Hz)."
    )
    timbre_bands: int = Field(0, description="Bandas del vector de timbre (0 = sin analizar).")
    timbre_distance_db: float | None = Field(
        None, description="Distancia al perfil de referencia, si se pidió comparación."
    )


class VoiceListResponse(BaseModel):
    """Catálogo completo de perfiles disponibles."""

    profiles: list[VoiceProfileInfo]
    total: int
    index_backend: str = Field(..., description="`faiss` o `numpy` según disponibilidad.")
    models_dir: str


class VoiceReferenceRequest(BaseModel):
    """Alta de un perfil a partir de un audio de referencia."""

    voice_id: str = Field(..., pattern=r"^[A-Za-z0-9_-]{2,40}$", examples=["narrador_es"])
    reference_path: str = Field(
        ..., description="Audio de referencia dentro de `AURASYNC_DATA_DIR`."
    )
    name: str | None = None
    description: str | None = None


class ConversionSegment(BaseModel):
    """Ventana temporal a convertir (normalmente un segmento de la Fase 2)."""

    id: int | None = None
    start_ms: int = Field(..., ge=0)
    end_ms: int = Field(..., ge=0)

    @model_validator(mode="after")
    def _validate_interval(self) -> ConversionSegment:
        if self.end_ms <= self.start_ms:
            raise ValueError(f"Segmento inválido: {self.start_ms} → {self.end_ms} ms.")
        return self


class ConvertRequest(BaseModel):
    """Petición de conversión Speech-to-Speech.

    Debe indicarse **exactamente uno** de ``job_id`` o ``path``. Con ``job_id`` se
    usa la pista vocal de la Fase 1 (o la convertida previamente).
    """

    model_config = ConfigDict(protected_namespaces=())

    job_id: str | None = Field(None, description="Trabajo con pistas ya separadas.")
    path: str | None = Field(None, description="Ruta a un audio dentro de DATA_DIR.")
    stem: Literal["vocals", "instrumental"] = Field(
        "vocals", description="Pista a convertir cuando se usa `job_id`."
    )

    voice_id: str = Field(
        "neutro",
        description="Perfil de destino. `auto` elige el más parecido al timbre de origen.",
    )
    reference_path: str | None = Field(
        None,
        description="Audio de referencia para crear un perfil al vuelo (dentro de DATA_DIR).",
    )

    pitch_shift: float | None = Field(
        None, ge=-24, le=24, description="Semitonos de desplazamiento de tono."
    )
    index_rate: float | None = Field(
        None, ge=0.0, le=1.0, description="Peso de la búsqueda vectorial en el índice."
    )
    filter_radius: int | None = Field(
        None, ge=0, le=7, description="Radio del filtro de mediana sobre la curva de F0."
    )
    rms_mix_rate: float | None = Field(
        None, ge=0.0, le=1.0, description="Mezcla de envolvente original vs. convertida."
    )
    protect: float | None = Field(
        None, ge=0.0, le=0.5, description="Protección de consonantes sordas."
    )
    formant_shift: float | None = Field(
        None, ge=-5.0, le=5.0, description="Desplazamiento de formantes en semitonos."
    )
    match_profile_f0: bool | None = Field(
        None, description="Ajustar la F0 hacia la mediana del perfil."
    )
    match_profile_formants: bool | None = Field(
        None, description="Ajustar los formantes hacia los del perfil."
    )
    f0_method: Literal["auto", "rmvpe", "crepe", "pyin", "dsp"] | None = Field(
        None, description="Extractor de F0; `auto` degrada rmvpe → crepe → pyin → dsp."
    )
    engine: Literal["auto", "rvc", "dsp", "mock"] | None = Field(
        None, description="Backend de conversión; `null` usa el del servidor."
    )
    split_by_segment: bool = Field(
        False, description="Procesar segmento a segmento (con crossfade) en vez de una pasada."
    )
    use_transcript: bool = Field(
        True, description="Cargar los segmentos del `transcript.json` del trabajo si existe."
    )
    segments: list[ConversionSegment] | None = Field(
        None, description="Segmentos explícitos; tienen prioridad sobre el transcript."
    )
    save: bool = Field(True, description="Persistir la conversión y sus metadatos en el trabajo.")

    @model_validator(mode="after")
    def _validate_source(self) -> ConvertRequest:
        if bool(self.job_id) == bool(self.path):
            raise ValueError("Indica exactamente uno de 'job_id' o 'path'.")
        return self


class ConvertResponse(BaseModel):
    """Resultado de la conversión de voz."""

    job_id: str | None = Field(None, description="Trabajo donde se guardó el resultado.")
    voice_id: str
    engine: str = Field(..., description="Backend realmente ejecutado: `rvc`, `dsp` o `mock`.")
    device: str
    f0_method: str = Field(..., description="Extractor de F0 realmente usado.")
    source_path: str
    output_path: str
    download_url: str
    sample_rate: int
    channels: int
    duration_ms: int
    processing_seconds: float
    realtime_factor: float = Field(
        ..., description="processing_seconds / duración (menor es mejor)."
    )
    pitch_semitones_applied: float = Field(
        ..., description="Desplazamiento total aplicado, incluido el ajuste al perfil."
    )
    formant_ratio_applied: float = Field(..., description="Factor de escala de los formantes.")
    source_f0: dict[str, object] = Field(
        default_factory=dict, description="Estadísticos de la curva de F0 de origen."
    )
    target_f0_median_hz: float | None = None
    segments_processed: int = Field(0, description="Ventanas convertidas por separado.")
    max_offset_error_ms: float = Field(
        0.0, description="Desfase máximo medido entre origen y salida (sincronía)."
    )
    params: dict[str, object] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class ChannelLevels(BaseModel):
    """Niveles medidos de una fuente de la mezcla."""

    source: str
    duration_ms: int
    peak_dbfs: float
    rms_dbfs: float
    lufs: float | None = Field(None, description="`null` si la pista es silencio (-inf LUFS).")


class MixRequest(BaseModel):
    """Petición de mezcla final (voz + instrumental).

    Con ``job_id`` las rutas se resuelven solas: se usa la voz convertida si existe
    (``use_converted``) y el instrumental de la Fase 1. También admite rutas
    explícitas dentro de ``AURASYNC_DATA_DIR``.
    """

    job_id: str | None = Field(None, description="Trabajo con pistas ya generadas.")
    vocal_path: str | None = Field(None, description="Ruta de la pista vocal.")
    instrumental_path: str | None = Field(None, description="Ruta del fondo/instrumental.")
    use_converted: bool = Field(
        True, description="Preferir `converted/vocals_converted.wav` si existe."
    )

    sample_rate: int | None = Field(None, ge=8_000, le=192_000)
    channels: Literal[1, 2] | None = Field(None, description="Canales del máster.")
    vocal_gain_db: float | None = Field(None, ge=-24.0, le=24.0)
    instrumental_gain_db: float | None = Field(None, ge=-60.0, le=12.0)
    ducking_db: float | None = Field(
        None, ge=0.0, le=18.0, description="Reducción del fondo cuando hay voz."
    )
    target_lufs: float | None = Field(None, ge=-30.0, le=-5.0)
    ceiling_dbfs: float | None = Field(None, ge=-6.0, le=0.0)
    vocal_highpass_hz: float | None = Field(None, ge=0.0, le=400.0)
    presence_db: float | None = Field(None, ge=-6.0, le=6.0)
    air_db: float | None = Field(None, ge=-6.0, le=6.0)
    deesser: bool | None = None
    instrumental_highpass_hz: float | None = Field(None, ge=0.0, le=200.0)
    output_format: Literal["wav", "mp3"] | None = None

    @model_validator(mode="after")
    def _validate_sources(self) -> MixRequest:
        if self.job_id:
            return self
        if not (self.vocal_path and self.instrumental_path):
            raise ValueError("Indica 'job_id' o ambas rutas ('vocal_path' e 'instrumental_path').")
        return self


class MixResponse(BaseModel):
    """Resultado de la mezcla con las métricas de masterización."""

    job_id: str | None = None
    output_path: str
    download_url: str
    sample_rate: int
    channels: int
    duration_ms: int
    processing_seconds: float
    peak_dbfs: float = Field(..., description="Pico del máster (dBFS).")
    rms_dbfs: float
    lufs: float | None = Field(..., description="Sonoridad integrada ITU-R BS.1770-4.")
    loudness_gain_db: float | None = Field(
        ..., description="Ganancia aplicada para llegar al objetivo."
    )
    limiter_reduction_db: float = Field(..., description="Reducción máxima del limitador.")
    ducking_applied_db: float = Field(..., description="Ducking máximo aplicado al fondo.")
    vocal: ChannelLevels
    instrumental: ChannelLevels
    params: dict[str, object] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
