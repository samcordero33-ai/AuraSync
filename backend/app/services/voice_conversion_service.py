"""Conversión de voz (Speech-to-Speech) con RVC y seguimiento de F0.

Este módulo convierte una pista vocal ya grabada en la voz de un perfil, **sin
pasar por texto**: se conservan la entonación, el ritmo, las pausas y la emoción
del original. Es lo que evita el efecto "TTS robótico" del doblaje sintético.

Arquitectura de *backends* intercambiables (misma interfaz, mismo resultado en
forma de :class:`ConversionResult`):

``rvc``
    Red neuronal real (Retrieval-based Voice Conversion). Requiere el runtime de
    RVC y un checkpoint ``.pth`` (+ índice FAISS opcional). Es el modo de
    producción: máxima similitud de timbre.
``dsp``
    Conversión por procesado de señal: *pitch shift* con vocoder de fase,
    corrección/warping de formantes por cepstrum y ecualización de largo plazo
    hacia el vector de timbre del perfil. No necesita pesos ni GPU y funciona
    siempre; es el modo de desarrollo y el *fallback* del anterior.
``mock``
    Copia identidad. Solo para CI: valida el flujo HTTP en milisegundos.

El seguimiento de F0 (``rmvpe`` → ``crepe`` → ``pyin`` → ``dsp``) se resuelve en
:mod:`.f0` y la curva se suaviza con ``filter_radius``, igual que en RVC.

Sincronía con el doblaje: la conversión **nunca** cambia la duración. La salida se
ajusta al número exacto de muestras de la entrada y, si se reciben los segmentos
de la Fase 2, se mide el desfase real por segmento con correlación de envolventes
(``max_offset_error_ms`` en la respuesta).
"""

from __future__ import annotations

import importlib.util
import logging
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from ..core.config import Settings
from ..core.exceptions import EngineUnavailableError, VoiceConversionError
from .audio_io import (
    AudioClip,
    amp_to_db,
    apply_envelope,
    frame_rms,
    load_audio,
    ms_to_frames,
    normalize_peak,
    save_audio,
    smooth_envelope,
)
from .f0 import F0Extractor, PitchTrack, shift_to_match
from .voice_analysis import estimate_formants, formant_ratio, match_timbre, warp_formants
from .voice_models import BUILTIN_VOICE_ID, VoiceProfile, VoiceRegistry

logger = logging.getLogger(__name__)

#: Hop del análisis de envolventes para medir sincronía (10 ms).
SYNC_HOP_MS = 10.0

EngineName = Literal["rvc", "dsp", "mock"]


# ----------------------------------------------------------------------
# Parámetros y resultados
# ----------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class SegmentWindow:
    """Ventana temporal (ms) que debe procesarse, normalmente un segmento de voz."""

    start_ms: int
    end_ms: int
    id: int | None = None

    def __post_init__(self) -> None:
        if self.end_ms <= self.start_ms:
            raise ValueError(f"Ventana inválida: {self.start_ms} → {self.end_ms} ms.")


@dataclass(frozen=True, slots=True)
class ConversionParams:
    """Parámetros de conversión, con la misma semántica que la UI de RVC."""

    #: Semitonos de desplazamiento de tono (``0`` = conservar la F0 original).
    pitch_shift: float = 0.0
    #: Peso de la búsqueda vectorial en el índice del hablante (0-1).
    index_rate: float = 0.75
    #: Radio del filtro de mediana aplicado a la curva de F0 (0-7).
    filter_radius: int = 3
    #: Mezcla de la envolvente de volumen original vs. convertida (0-1).
    rms_mix_rate: float = 0.25
    #: Protección de consonantes sordas frente a artefactos (0-0.5).
    protect: float = 0.33
    #: Desplazamiento adicional de formantes en semitonos (independiente de la F0).
    formant_shift: float = 0.0
    #: Ajustar la F0 hacia la mediana del perfil de voz.
    match_profile_f0: bool = True
    #: Ajustar los formantes hacia los del perfil de voz.
    match_profile_formants: bool = True
    #: Método de extracción de F0: ``auto``, ``rmvpe``, ``crepe``, ``pyin``, ``dsp``.
    f0_method: str = "auto"
    #: Backend forzado; ``None`` usa el configurado en el servidor.
    engine: str | None = None
    device: str | None = None
    #: Procesar segmento a segmento (con *crossfade*) en lugar de una sola pasada.
    split_by_segment: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "pitch_shift": self.pitch_shift,
            "index_rate": self.index_rate,
            "filter_radius": self.filter_radius,
            "rms_mix_rate": self.rms_mix_rate,
            "protect": self.protect,
            "formant_shift": self.formant_shift,
            "match_profile_f0": self.match_profile_f0,
            "match_profile_formants": self.match_profile_formants,
            "f0_method": self.f0_method,
            "split_by_segment": self.split_by_segment,
        }


@dataclass(frozen=True, slots=True)
class ConversionResult:
    """Resultado completo de una conversión de voz."""

    voice_id: str
    engine: str
    device: str
    f0_method: str
    source_path: Path
    output_path: Path
    sample_rate: int
    channels: int
    duration_ms: int
    processing_seconds: float
    pitch_semitones_applied: float
    formant_ratio_applied: float
    source_f0: dict[str, object]
    target_f0_median_hz: float | None
    segments_processed: int
    max_offset_error_ms: float
    job_id: str | None = None
    params: dict[str, object] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()

    @property
    def realtime_factor(self) -> float:
        """Tiempo de proceso / duración del audio (< 1 es más rápido que real)."""
        if self.duration_ms <= 0:
            return 0.0
        return round(self.processing_seconds / (self.duration_ms / 1000.0), 3)

    def to_dict(self) -> dict[str, object]:
        """Representación JSON (sin objetos ``Path``)."""
        return {
            "job_id": self.job_id,
            "voice_id": self.voice_id,
            "engine": self.engine,
            "device": self.device,
            "f0_method": self.f0_method,
            "source_path": str(self.source_path),
            "output_path": str(self.output_path),
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "duration_ms": self.duration_ms,
            "processing_seconds": self.processing_seconds,
            "realtime_factor": self.realtime_factor,
            "pitch_semitones_applied": self.pitch_semitones_applied,
            "formant_ratio_applied": self.formant_ratio_applied,
            "source_f0": self.source_f0,
            "target_f0_median_hz": self.target_f0_median_hz,
            "segments_processed": self.segments_processed,
            "max_offset_error_ms": self.max_offset_error_ms,
            "params": self.params,
            "warnings": list(self.warnings),
        }


# ----------------------------------------------------------------------
# Servicio
# ----------------------------------------------------------------------
class VoiceConversionService:
    """Motor de conversión de voz con selección de backend y control de sincronía."""

    def __init__(self, settings: Settings, registry: VoiceRegistry) -> None:
        self._settings = settings
        self._registry = registry
        self._f0 = F0Extractor(device=self._resolve_device(settings.rvc_device))

    # ------------------------------------------------------------------
    # Capacidades
    # ------------------------------------------------------------------
    def engine_ready(self) -> bool:
        """``True`` si el backend configurado puede convertir audio."""
        engine = self._resolve_engine(None)
        if engine == "mock":
            return True
        if engine == "dsp":
            return _has_module("librosa")
        return _has_module("torch") and self._rvc_runtime_available()

    def describe(self) -> dict[str, object]:
        """Metadatos del motor para ``/health``."""
        engine = self._resolve_engine(None)
        stats = self._registry.stats()
        return {
            "engine": engine,
            "device": self._resolve_device(self._settings.rvc_device),
            "f0_method": self._f0.resolve(self._settings.rvc_f0_method),
            "f0_methods": self._f0.available_methods(),
            "profiles": stats["profiles"],
            "rvc_models": stats["rvc_ready"],
            "index_backend": stats["index_backend"],
            "ready": self.engine_ready(),
        }

    # ------------------------------------------------------------------
    # API principal
    # ------------------------------------------------------------------
    def convert(
        self,
        source_path: Path,
        *,
        voice: VoiceProfile | None,
        output_path: Path,
        params: ConversionParams | None = None,
        segments: list[SegmentWindow] | None = None,
        job_id: str | None = None,
    ) -> ConversionResult:
        """Convierte ``source_path`` a la voz del perfil indicado.

        Args:
            source_path: Pista vocal de entrada (WAV de la Fase 1 o cualquier audio).
            voice: Perfil de destino; ``None`` usa el perfil neutro.
            output_path: Archivo WAV de salida.
            params: Parámetros de conversión.
            segments: Segmentos de la Fase 2 para validar la sincronía.
            job_id: Trabajo asociado (trazabilidad y respuesta).

        Returns:
            El resultado con rutas, estadísticos de F0 y error de sincronía.

        Raises:
            VoiceConversionError: Si el audio es ilegible o la conversión falla.
            EngineUnavailableError: Si el backend solicitado no está disponible.
        """
        params = params or ConversionParams()
        profile = voice or self._registry.get(BUILTIN_VOICE_ID)
        engine = self._resolve_engine(params.engine)
        device = self._resolve_device(params.device or self._settings.rvc_device)
        warnings: list[str] = []

        if not source_path.is_file():
            raise VoiceConversionError(
                "No se encontró la pista vocal a convertir.",
                details={"path": str(source_path)},
            )

        if engine == "rvc" and not profile.rvc_ready:
            raise VoiceConversionError(
                f"El perfil '{profile.voice_id}' no tiene checkpoint .pth para RVC.",
                details={"voice_id": profile.voice_id, "engine": "rvc"},
            )
        if engine == "rvc" and not self._rvc_runtime_available():
            if self._settings.rvc_fallback_to_dsp:
                warnings.append(
                    "Runtime de RVC no disponible: se usó el backend DSP. "
                    "Instala requirements-rvc.txt para la conversión neuronal."
                )
                engine = "dsp"
            else:
                raise EngineUnavailableError(
                    "El runtime de RVC no está instalado. Instala 'requirements-rvc.txt' "
                    "o usa engine='dsp'.",
                )

        try:
            clip = load_audio(source_path, sample_rate=self._settings.voice_sample_rate, mono=True)
        except (OSError, ValueError) as exc:
            raise VoiceConversionError(f"No se pudo decodificar el audio: {exc}") from exc

        if clip.duration_seconds < 0.1:
            raise VoiceConversionError(
                "La pista vocal es demasiado corta para convertir (mínimo 100 ms).",
                details={"duration_ms": clip.duration_ms},
            )

        started = time.perf_counter()
        track = self._f0.extract(clip, method=params.f0_method).smoothed(params.filter_radius)
        if track.method != (params.f0_method or "auto") and params.f0_method not in (None, "auto"):
            warnings.append(f"F0 '{params.f0_method}' no disponible: se usó '{track.method}'.")
        if not track.voiced.any():
            warnings.append(
                "No se detectó voz en la pista: la conversión aplicará solo el filtrado espectral."
            )

        pitch = self._resolve_pitch(profile, track, params, warnings)
        ratio = self._resolve_formant_ratio(clip, profile, params, warnings)
        windows = self._prepare_windows(clip, segments)

        logger.info(
            "inicio conversión job=%s voice=%s engine=%s pitch=%+.2f st formantes=%.3f "
            "f0=%s segmentos=%d",
            job_id or "-",
            profile.voice_id,
            engine,
            pitch,
            ratio,
            track.method,
            len(windows),
        )

        if engine == "mock":
            converted = clip
        elif engine == "rvc":
            converted = self._convert_rvc(clip, profile, params, pitch, device)
        elif params.split_by_segment and windows:
            converted = self._convert_segmented(
                clip, windows, profile, params, pitch, ratio, track, warnings
            )
        else:
            converted = self._convert_dsp(clip, profile, params, pitch, ratio, track, warnings)

        # La duración es sagrada: el vídeo original manda y el TTS/mezcla se ajusta a él.
        converted = converted.to_channels(1).padded(clip.frames)
        converted = self._guard_peaks(converted, warnings)

        offset_error = self._measure_sync(clip, converted, segments)
        save_audio(output_path, converted, subtype="PCM_24")

        elapsed = time.perf_counter() - started
        logger.info(
            "conversión completada job=%s en %.2fs (audio=%.1fs, desfase=%.0f ms)",
            job_id or "-",
            elapsed,
            clip.duration_seconds,
            offset_error,
        )

        return ConversionResult(
            job_id=job_id,
            voice_id=profile.voice_id,
            engine=engine,
            device=device if engine == "rvc" else "cpu",
            f0_method=track.method,
            source_path=source_path,
            output_path=output_path,
            sample_rate=converted.sample_rate,
            channels=converted.channels,
            duration_ms=converted.duration_ms,
            processing_seconds=round(elapsed, 2),
            pitch_semitones_applied=round(pitch, 2),
            formant_ratio_applied=round(ratio, 3),
            source_f0=track.stats(),
            target_f0_median_hz=profile.f0_median_hz,
            segments_processed=len(windows) if (params.split_by_segment and windows) else 0,
            max_offset_error_ms=round(offset_error, 1),
            params=params.as_dict(),
            warnings=tuple(warnings),
        )

    # ------------------------------------------------------------------
    # Backend DSP (pitch + formantes + timbre)
    # ------------------------------------------------------------------
    def _convert_dsp(
        self,
        clip: AudioClip,
        voice: VoiceProfile,
        params: ConversionParams,
        pitch_semitones: float,
        formant_ratio_value: float,
        track: PitchTrack,
        warnings: list[str],
    ) -> AudioClip:
        """Conversión por procesado de señal, en cuatro etapas encadenadas."""
        import librosa

        signal = clip.mono.astype(np.float32)

        # 1) Tono: vocoder de fase. Arrastra los formantes, se corrigen en el paso 2.
        if abs(pitch_semitones) >= 0.05:
            signal = librosa.effects.pitch_shift(
                signal, sr=clip.sample_rate, n_steps=float(pitch_semitones), res_type="soxr_hq"
            ).astype(np.float32)
        else:
            pitch_semitones = 0.0

        # 2) Formantes: se compensa lo que movió el pitch y se aplica el ratio objetivo.
        pitch_ratio = 2.0 ** (pitch_semitones / 12.0)
        correction = formant_ratio_value / pitch_ratio
        if abs(correction - 1.0) > 1e-3:
            voiced = self._voiced_frames(track, clip.sample_rate, signal.size)
            warped = warp_formants(
                AudioClip(samples=signal, sample_rate=clip.sample_rate),
                correction,
                protect=params.protect,
                voiced=voiced,
            )
            signal = warped.mono

        # 3) Timbre: EQ de largo plazo hacia el vector del perfil.
        if voice.has_timbre and params.index_rate > 0.0:
            matched = match_timbre(
                AudioClip(samples=signal, sample_rate=clip.sample_rate),
                voice.timbre,  # type: ignore[arg-type]
                strength=params.index_rate,
            )
            signal = matched.mono
        elif voice.voice_id != BUILTIN_VOICE_ID:
            warnings.append(
                f"El perfil '{voice.voice_id}' no tiene vector de timbre: "
                "solo se aplicaron pitch y formantes."
            )

        # 4) Dinámica: mezcla de envolventes para conservar la intención del actor de voz.
        signal = self._mix_rms_envelope(clip.mono, signal, clip.sample_rate, params.rms_mix_rate)
        return AudioClip(samples=signal, sample_rate=clip.sample_rate)

    def _mix_rms_envelope(
        self, original: np.ndarray, converted: np.ndarray, sample_rate: int, mix: float
    ) -> np.ndarray:
        """Mezcla la envolvente de volumen original con la convertida (``rms_mix_rate``).

        RVC expone este parámetro porque la red tiende a "aplanar" la dinámica: con
        ``0`` se respeta el volumen original trama a trama, con ``1`` se usa el que
        produce el modelo. La mezcla se hace en dB (media geométrica) para que no
        aparezcan bombeos.
        """
        mix = float(np.clip(mix, 0.0, 1.0))
        if mix <= 0.0:
            return converted

        hop = max(1, ms_to_frames(SYNC_HOP_MS, sample_rate))
        frame = hop * 4
        original_env = frame_rms(original, frame_length=frame, hop_length=hop)
        converted_env = frame_rms(converted, frame_length=frame, hop_length=hop)
        count = min(original_env.size, converted_env.size)
        if count < 2:
            return converted

        original_db = amp_to_db(original_env[:count])
        converted_db = amp_to_db(converted_env[:count])
        target_db = (1.0 - mix) * original_db + mix * converted_db
        gain = np.power(10.0, (target_db - converted_db) / 20.0)
        gain = smooth_envelope(gain, attack_ms=5.0, release_ms=40.0, hop_ms=SYNC_HOP_MS)
        gain = np.clip(gain, 0.1, 10.0)
        return apply_envelope(converted, gain, hop_length=hop)

    def _convert_segmented(
        self,
        clip: AudioClip,
        windows: list[SegmentWindow],
        voice: VoiceProfile,
        params: ConversionParams,
        pitch_semitones: float,
        formant_ratio_value: float,
        track: PitchTrack,
        warnings: list[str],
    ) -> AudioClip:
        """Convierte cada ventana y la reinserta en su posición exacta con *crossfade*.

        Se usa cuando el cliente quiere procesar solo los tramos con voz (por
        ejemplo, para no tocar la respiración entre frases) o cuando cada segmento
        tiene un tratamiento distinto. El audio entre ventanas se deja intacto.
        """
        output = clip.samples.copy()
        sample_rate = clip.sample_rate
        crossfade = max(1, ms_to_frames(self._settings.voice_crossfade_ms, sample_rate))
        pad = ms_to_frames(self._settings.voice_segment_pad_ms, sample_rate)

        for window in windows:
            start = max(0, ms_to_frames(window.start_ms, sample_rate) - pad)
            end = min(clip.frames, ms_to_frames(window.end_ms, sample_rate) + pad)
            if end - start < crossfade * 2:
                continue

            chunk = AudioClip(samples=clip.samples[start:end], sample_rate=sample_rate)
            converted = self._convert_dsp(
                chunk, voice, params, pitch_semitones, formant_ratio_value, track, warnings
            )
            data = converted.padded(chunk.frames).samples

            # Rampa 0→1→0 en los bordes: evita clics y costuras audibles.
            weight = np.ones(data.shape[0], dtype=np.float32)
            ramp = min(crossfade, data.shape[0] // 2)
            if ramp > 1:
                curve = np.linspace(0.0, 1.0, ramp, dtype=np.float32)
                weight[:ramp] = curve
                weight[-ramp:] = curve[::-1]

            segment = output[start:end]
            output[start:end] = (
                segment * (1.0 - weight[:, np.newaxis]) + data * weight[:, np.newaxis]
            )

        return AudioClip(samples=output, sample_rate=sample_rate)

    # ------------------------------------------------------------------
    # Backend RVC (neuronal)
    # ------------------------------------------------------------------
    def _convert_rvc(
        self,
        clip: AudioClip,
        voice: VoiceProfile,
        params: ConversionParams,
        pitch_semitones: float,
        device: str,
    ) -> AudioClip:
        """Ejecuta el runtime de RVC sobre un WAV temporal y devuelve el resultado.

        El adaptador es deliberadamente fino: RVC recibe un archivo, no un array,
        y devuelve otro archivo. Mantener esa frontera permite usar tanto
        ``rvc-python`` como un servicio de inferencia externo sin tocar el resto
        del pipeline.
        """
        runtime = self._import_rvc()
        with tempfile.TemporaryDirectory(prefix="aurasync-rvc-") as tmp:
            source_wav = save_audio(Path(tmp) / "input.wav", clip, subtype="PCM_16")
            target_wav = Path(tmp) / "output.wav"

            try:
                inference = runtime(device=device)
                inference.load_model(
                    str(voice.model_path),
                    index_path=str(voice.index_path) if voice.index_path else "",
                )
                inference.set_params(
                    f0up_key=round(pitch_semitones),
                    f0method=self._rvc_f0_method(params.f0_method),
                    index_rate=float(params.index_rate),
                    filter_radius=int(params.filter_radius),
                    resample_sr=int(clip.sample_rate),
                    rms_mix_rate=float(params.rms_mix_rate),
                    protect=float(params.protect),
                )
                inference.infer_file(str(source_wav), str(target_wav))
                if hasattr(inference, "unload_model"):
                    inference.unload_model()
            except Exception as exc:
                raise VoiceConversionError(
                    f"RVC falló al convertir la voz: {exc}",
                    details={"voice_id": voice.voice_id, "device": device},
                ) from exc

            if not target_wav.is_file():
                raise VoiceConversionError(
                    "RVC no generó el archivo de salida.",
                    details={"voice_id": voice.voice_id},
                )
            return load_audio(target_wav, sample_rate=clip.sample_rate, mono=True)

    # ------------------------------------------------------------------
    # Resolución de parámetros
    # ------------------------------------------------------------------
    def _resolve_engine(self, requested: str | None) -> EngineName:
        """Resuelve el backend efectivo (``auto`` → rvc si está, si no dsp)."""
        engine = requested or self._settings.voice_engine
        if engine in {"rvc", "dsp", "mock"}:
            return engine  # type: ignore[return-value]
        if _has_module("torch") and self._rvc_runtime_available():
            return "rvc"
        return "dsp"

    def _resolve_pitch(
        self,
        voice: VoiceProfile,
        track: PitchTrack,
        params: ConversionParams,
        warnings: list[str],
    ) -> float:
        """Suma el desplazamiento del cliente y el ajuste hacia la F0 del perfil."""
        pitch = float(params.pitch_shift)
        if params.match_profile_f0 and track.voiced_ratio < 0.3:
            # Con poca voz fiable (ruido, música residual) el ajuste automático haría
            # más daño que bien: se respeta el tono original.
            warnings.append(
                "Poca voz detectada en la pista: se omite el ajuste automático de F0 al perfil."
            )
        elif params.match_profile_f0 and voice.f0_median_hz and track.median_hz:
            match = shift_to_match(
                track.median_hz,
                voice.f0_median_hz,
                max_semitones=self._settings.voice_max_match_semitones,
            )
            pitch += match
            if abs(match) >= self._settings.voice_max_match_semitones - 1e-6:
                warnings.append(
                    f"El ajuste de F0 hacia el perfil se limitó a "
                    f"{self._settings.voice_max_match_semitones:+.0f} semitonos."
                )
        if abs(pitch) > 24.0:
            warnings.append("El desplazamiento de tono se recortó a ±24 semitonos.")
            pitch = float(np.clip(pitch, -24.0, 24.0))
        return pitch

    def _resolve_formant_ratio(
        self,
        clip: AudioClip,
        voice: VoiceProfile,
        params: ConversionParams,
        warnings: list[str],
    ) -> float:
        """Combina el ``formant_shift`` del cliente con el ratio del perfil."""
        ratio = 2.0 ** (float(params.formant_shift) / 12.0)
        if not (params.match_profile_formants and voice.formants.available):
            return ratio

        source = estimate_formants(clip)
        if not source.available:
            warnings.append("No se pudieron estimar los formantes de origen.")
            return ratio

        ratio *= formant_ratio(source, voice.formants)
        return float(np.clip(ratio, 0.8, 1.25))

    @staticmethod
    def _prepare_windows(
        clip: AudioClip, segments: list[SegmentWindow] | None
    ) -> list[SegmentWindow]:
        """Ordena, recorta y fusiona las ventanas solapadas.

        Procesar dos veces la misma muestra con dos ventanas distintas produce un
        salto de timbre en la costura; fusionarlas antes evita ese artefacto.
        """
        if not segments:
            return []

        ordered = sorted(
            (
                SegmentWindow(
                    start_ms=max(0, min(clip.duration_ms, segment.start_ms)),
                    end_ms=max(0, min(clip.duration_ms, segment.end_ms)),
                    id=segment.id,
                )
                for segment in segments
                if segment.end_ms > 0 and segment.start_ms < clip.duration_ms
            ),
            key=lambda window: window.start_ms,
        )

        merged: list[SegmentWindow] = []
        for window in ordered:
            if window.end_ms <= window.start_ms:
                continue
            if merged and window.start_ms <= merged[-1].end_ms:
                previous = merged[-1]
                merged[-1] = SegmentWindow(
                    start_ms=previous.start_ms,
                    end_ms=max(previous.end_ms, window.end_ms),
                    id=previous.id,
                )
            else:
                merged.append(window)
        return merged

    # ------------------------------------------------------------------
    # Utilidades
    # ------------------------------------------------------------------
    def _guard_peaks(self, clip: AudioClip, warnings: list[str]) -> AudioClip:
        """Evita clipping digital en la salida (la mezcla final hace el mastering)."""
        if clip.peak_dbfs() > -0.5:
            warnings.append("La salida saturaba: se normalizó el pico a -1 dBFS.")
            return normalize_peak(clip, ceiling_dbfs=-1.0)
        return clip

    def _measure_sync(
        self, source: AudioClip, converted: AudioClip, segments: list[SegmentWindow] | None
    ) -> float:
        """Desfase máximo (ms) entre origen y salida, medido por segmento.

        Se correlacionan las envolventes de energía a 10 ms dentro de una ventana
        de ±150 ms. Si la conversión hubiera estirado o desplazado el audio, este
        número lo delata: es la comprobación que evita desincronizaciones en el
        montaje final.
        """
        if not segments:
            return 0.0

        hop = max(1, ms_to_frames(SYNC_HOP_MS, source.sample_rate))
        frame = hop * 4
        source_env = frame_rms(source.mono, frame_length=frame, hop_length=hop)
        converted_env = frame_rms(converted.mono, frame_length=frame, hop_length=hop)

        max_lag = max(1, int(150 / SYNC_HOP_MS))
        errors: list[float] = []

        for segment in segments:
            start = int(segment.start_ms / SYNC_HOP_MS)
            end = int(segment.end_ms / SYNC_HOP_MS)
            reference = source_env[start:end]
            candidate = converted_env[start:end]
            if reference.size < 5 or candidate.size < 5:
                continue

            best_lag, best_score = 0, -np.inf
            for lag in range(-max_lag, max_lag + 1):
                shifted = _shift(candidate, lag)
                if shifted is None:
                    continue
                score = float(np.dot(reference, shifted))
                if score > best_score:
                    best_lag, best_score = lag, score
            errors.append(abs(best_lag) * SYNC_HOP_MS)

        return max(errors) if errors else 0.0

    @staticmethod
    def _voiced_frames(track: PitchTrack, sample_rate: int, samples: int) -> np.ndarray | None:
        """Máscara de sonoridad alineada con las tramas del STFT (2048/4)."""
        if not track.frequency_hz.size:
            return None
        hop_ms = 2048 / 4 / sample_rate * 1000.0
        times = np.arange(0.0, samples / sample_rate * 1000.0, hop_ms)
        return track.interpolated(times.astype(np.float32)) > 0.0

    def _rvc_f0_method(self, requested: str) -> str:
        """Traduce nuestro nombre de método al vocabulario de RVC."""
        mapping = {"rmvpe": "rmvpe", "crepe": "crepe", "pyin": "harvest", "dsp": "pm"}
        return mapping.get(requested, self._settings.rvc_f0_method)

    @staticmethod
    def _rvc_runtime_available() -> bool:
        return _has_module("rvc_python")

    @staticmethod
    def _import_rvc() -> type:
        """Importa el runtime de RVC con un error de dominio claro."""
        try:
            from rvc_python.infer import RVCInference
        except ImportError as exc:  # pragma: no cover - depende del entorno
            raise EngineUnavailableError(
                "El runtime de RVC no está instalado. Instala 'requirements-rvc.txt' "
                "o usa AURASYNC_VOICE_ENGINE=dsp."
            ) from exc
        return RVCInference

    def _resolve_device(self, requested: str | None) -> str:
        """Traduce ``auto`` al mejor acelerador disponible para torch."""
        device = requested or self._settings.rvc_device
        if device and device != "auto":
            return device
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda:0"
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _shift(array: np.ndarray, lag: int) -> np.ndarray | None:
    """Desplaza un array rellenando con ceros (``None`` si no queda solape)."""
    if lag == 0:
        return array
    if abs(lag) >= array.size:
        return None
    if lag > 0:
        return np.concatenate([np.zeros(lag, dtype=array.dtype), array[:-lag]])
    return np.concatenate([array[-lag:], np.zeros(-lag, dtype=array.dtype)])


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):  # pragma: no cover
        return False


def merge_segments_from_transcript(payload: dict) -> list[SegmentWindow]:
    """Extrae las ventanas de voz de un ``transcript.json`` de la Fase 2.

    Se aceptan tanto la transcripción original como la traducción: ambas comparten
    el mismo contrato de segmentos (``start_ms`` / ``end_ms``).
    """
    windows: list[SegmentWindow] = []
    for segment in payload.get("segments") or []:
        try:
            start = int(segment["start_ms"])
            end = int(segment["end_ms"])
        except (KeyError, TypeError, ValueError):
            continue
        if end > start:
            windows.append(SegmentWindow(start_ms=start, end_ms=end, id=segment.get("id")))
    return windows


__all__ = [
    "ConversionParams",
    "ConversionResult",
    "SegmentWindow",
    "VoiceConversionService",
    "merge_segments_from_transcript",
]
