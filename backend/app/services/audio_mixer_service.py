"""Postproducción y mezcla final: voz convertida + instrumental.

El objetivo no es solo sumar dos pistas, sino entregar un máster de doblaje que
suene a producto terminado. La cadena, en orden:

1. **Acondicionamiento de la voz** — filtro paso alto (quita retumbe y ruido de
   sala), *de-esser* (las sibilantes del español latino son duras: ``s``, ``c``,
   ``z``) y dos realces suaves de presencia y aire.
2. **Acondicionamiento del fondo** — paso alto muy bajo y ganancia de equilibrio.
3. **Ducking (sidechain)** — el instrumental baja unos dB cuando hay voz. Sin
   esto, el diálogo se pelea con la música y el espectador sube el volumen.
4. **Suma y normalización de sonoridad** — objetivo en LUFS (BS.1770-4), no en
   pico: dos mezclas con el mismo pico pueden sonar 10 dB distintas.
5. **Limitador** con *lookahead* y techo de pico para que ningún transitorio
   sature al codificar en AAC/MP3.

Todo el procesado es offline y de fase cero (``sosfiltfilt``) salvo el de-esser y
el limitador, que son causales a propósito: su comportamiento debe parecerse al de
un compresor real, no al de un filtro ideal.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.signal import sosfilt, sosfiltfilt

from ..core.exceptions import MixingError
from .audio_io import (
    SILENCE_FLOOR,
    AudioClip,
    amp_to_db,
    apply_envelope,
    db_to_amp,
    export_audio,
    frame_rms,
    load_audio,
    ms_to_frames,
    save_audio,
    smooth_envelope,
)

logger = logging.getLogger(__name__)

#: Por debajo de esto el fondo se considera vacío (no es música baja, es un fallo).
BED_SILENCE_DBFS = -55.0

#: Umbral del sidechain relativo al RMS de la voz. Con 7 dB y ratio 1,5 la
#: reducción típica queda en −3 a −5 dB: el fondo se aparta sin desaparecer.
SIDECHAIN_OFFSET_DB = 7.0
#: Pendiente del compresor. Baja a propósito: un ratio alto convierte el ducking
#: en un portazo cada vez que el actor sube el tono.
SIDECHAIN_RATIO = 1.5

#: Ventana de integración de sonoridad (ITU-R BS.1770-4): 400 ms al 75 % de solape.
LOUDNESS_BLOCK_SECONDS = 0.4
LOUDNESS_HOP_SECONDS = 0.1
ABSOLUTE_GATE_LUFS = -70.0
RELATIVE_GATE_LU = -10.0


# ----------------------------------------------------------------------
# Parámetros y resultados
# ----------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class MixParams:
    """Parámetros de mezcla y masterización."""

    sample_rate: int = 44_100
    channels: int = 2
    #: Ganancia extra de la voz sobre el nivel de referencia (dB).
    vocal_gain_db: float = 0.0
    #: Ganancia del instrumental respecto a la voz (dB).
    instrumental_gain_db: float = -3.0
    #: Reducción del fondo cuando hay voz (dB). ``0`` desactiva el ducking.
    #: 3–5 dB es el rango en el que el fondo "se aparta" sin sonar a bache.
    ducking_db: float = 4.0
    #: Ataque del ducking (ms): rápido, para que el fondo ceda antes de la sílaba.
    ducking_attack_ms: float = 25.0
    #: Liberación del ducking (ms): suave, para que la música vuelva sin bombeo.
    ducking_release_ms: float = 320.0
    #: Tope duro de atenuación (dB): el fondo **nunca** se silencia.
    ducking_max_db: float = 6.0
    #: ``ffmpeg`` = ``sidechaincompress``; ``envelope`` = envolvente en NumPy.
    ducking_engine: str = "ffmpeg"
    #: Sonoridad integrada objetivo de la mezcla (LUFS).
    target_lufs: float = -16.0
    #: Techo de pico del máster (dBFS).
    ceiling_dbfs: float = -1.0
    #: Paso alto de la voz (Hz): por debajo solo hay ruido y retumbe.
    vocal_highpass_hz: float = 80.0
    #: Realce de presencia (dB) en torno a 3 kHz.
    presence_db: float = 1.5
    #: Realce de aire (dB) por encima de 10 kHz.
    air_db: float = 1.0
    #: De-esser activo (controla sibilantes).
    deesser: bool = True
    #: Paso alto del instrumental (Hz).
    instrumental_highpass_hz: float = 30.0
    #: Fundido de entrada/salida (ms) para evitar clics en los extremos.
    fade_in_ms: float = 10.0
    fade_out_ms: float = 40.0
    #: Formato de entrega: ``wav`` (máster) o ``mp3`` (revisión ligera).
    output_format: str = "wav"

    def as_dict(self) -> dict[str, object]:
        return {
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "vocal_gain_db": self.vocal_gain_db,
            "instrumental_gain_db": self.instrumental_gain_db,
            "ducking_db": self.ducking_db,
            "ducking_attack_ms": self.ducking_attack_ms,
            "ducking_release_ms": self.ducking_release_ms,
            "ducking_max_db": self.ducking_max_db,
            "ducking_engine": self.ducking_engine,
            "target_lufs": self.target_lufs,
            "ceiling_dbfs": self.ceiling_dbfs,
            "vocal_highpass_hz": self.vocal_highpass_hz,
            "presence_db": self.presence_db,
            "air_db": self.air_db,
            "deesser": self.deesser,
            "instrumental_highpass_hz": self.instrumental_highpass_hz,
            "output_format": self.output_format,
        }


@dataclass(frozen=True, slots=True)
class ChannelReport:
    """Niveles medidos de una fuente de la mezcla."""

    source: str
    duration_ms: int
    peak_dbfs: float
    rms_dbfs: float
    lufs: float

    def to_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "duration_ms": self.duration_ms,
            "peak_dbfs": round(self.peak_dbfs, 2),
            "rms_dbfs": round(self.rms_dbfs, 2),
            # Un silencio mide -inf LUFS: se serializa como null, no como Infinity.
            "lufs": _finite(self.lufs),
        }


@dataclass(frozen=True, slots=True)
class _ProcessedMix:
    """Resultado interno de la cadena de mezcla (clip + métricas)."""

    clip: AudioClip
    vocal: ChannelReport
    instrumental: ChannelReport
    processing_seconds: float
    loudness_gain_db: float
    limiter_reduction_db: float
    ducking_applied_db: float


@dataclass(frozen=True, slots=True)
class MixResult:
    """Resultado de la mezcla, con las métricas de masterización."""

    output_path: Path
    sample_rate: int
    channels: int
    duration_ms: int
    processing_seconds: float
    peak_dbfs: float
    rms_dbfs: float
    lufs: float
    loudness_gain_db: float
    limiter_reduction_db: float
    ducking_applied_db: float
    vocal: ChannelReport
    instrumental: ChannelReport
    job_id: str | None = None
    params: dict[str, object] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "job_id": self.job_id,
            "output_path": str(self.output_path),
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "duration_ms": self.duration_ms,
            "processing_seconds": self.processing_seconds,
            "peak_dbfs": round(self.peak_dbfs, 2),
            "rms_dbfs": round(self.rms_dbfs, 2),
            "lufs": _finite(self.lufs),
            "loudness_gain_db": _finite(self.loudness_gain_db),
            "limiter_reduction_db": round(self.limiter_reduction_db, 2),
            "ducking_applied_db": round(self.ducking_applied_db, 2),
            "vocal": self.vocal.to_dict(),
            "instrumental": self.instrumental.to_dict(),
            "params": self.params,
            "warnings": list(self.warnings),
        }


# ----------------------------------------------------------------------
# Servicio
# ----------------------------------------------------------------------
class AudioMixerService:
    """Mezcla, ecualiza y masteriza la voz convertida con el fondo musical."""

    #: Niveles de referencia antes de sumar (dBFS RMS). Dejan headroom de sobra.
    VOCAL_REFERENCE_DBFS = -18.0
    INSTRUMENTAL_REFERENCE_DBFS = -20.0

    def describe(self) -> dict[str, object]:
        """Metadatos del mezclador para ``/health``."""
        return {
            "ready": True,
            "default_target_lufs": -16.0,
            "limiter": True,
            "loudness_standard": "ITU-R BS.1770-4",
        }

    # ------------------------------------------------------------------
    # API principal
    # ------------------------------------------------------------------
    def mix(
        self,
        vocal_path: Path,
        instrumental_path: Path,
        output_path: Path,
        *,
        params: MixParams | None = None,
        job_id: str | None = None,
    ) -> MixResult:
        """Mezcla los dos archivos y escribe el máster en ``output_path``.

        Raises:
            MixingError: Si alguna pista no se puede leer o el resultado es silencio.
        """
        params = params or MixParams()
        warnings: list[str] = []

        vocal = self._load(vocal_path, params, label="voz")
        instrumental = self._load(instrumental_path, params, label="instrumental")
        processed = self._process(vocal, instrumental, params, warnings)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            written = export_audio(output_path, processed.clip, codec=params.output_format)
        except (RuntimeError, ValueError) as exc:
            raise MixingError(f"No se pudo exportar la mezcla: {exc}") from exc

        levels = measure_levels(processed.clip)
        return MixResult(
            job_id=job_id,
            output_path=written,
            sample_rate=processed.clip.sample_rate,
            channels=processed.clip.channels,
            duration_ms=processed.clip.duration_ms,
            processing_seconds=round(processed.processing_seconds, 2),
            peak_dbfs=levels["peak_dbfs"],
            rms_dbfs=levels["rms_dbfs"],
            lufs=levels["lufs"],
            loudness_gain_db=processed.loudness_gain_db,
            limiter_reduction_db=processed.limiter_reduction_db,
            ducking_applied_db=processed.ducking_applied_db,
            vocal=processed.vocal,
            instrumental=processed.instrumental,
            params=params.as_dict(),
            warnings=tuple(warnings),
        )

    # ------------------------------------------------------------------
    # Cadena de procesado
    # ------------------------------------------------------------------
    def _process(
        self,
        vocal: AudioClip,
        instrumental: AudioClip,
        params: MixParams,
        warnings: list[str],
    ) -> _ProcessedMix:
        """Ejecuta la cadena completa y devuelve el máster con sus métricas."""
        import time

        started = time.perf_counter()
        frames = max(vocal.frames, instrumental.frames)
        vocal = vocal.padded(frames).to_channels(params.channels)
        instrumental = instrumental.padded(frames).to_channels(params.channels)

        vocal = self._prepare_vocal(vocal, params)
        instrumental = self._prepare_instrumental(instrumental, params)

        # Nivelación a referencias fijas: así la mezcla no depende del volumen de origen.
        vocal, _ = _normalize_rms(vocal, self.VOCAL_REFERENCE_DBFS)
        instrumental, _ = _normalize_rms(instrumental, self.INSTRUMENTAL_REFERENCE_DBFS)

        vocal = vocal.with_gain_db(params.vocal_gain_db)
        instrumental = instrumental.with_gain_db(params.instrumental_gain_db)

        ducking_db = 0.0
        if params.ducking_db > 0.0:
            instrumental, ducking_db = self._apply_ducking(instrumental, vocal, params, warnings)

        # El fondo no se descarta nunca: si llega vacío es un fallo de la
        # separación, y el usuario lo oiría como "la música desapareció".
        if instrumental.rms_dbfs() < BED_SILENCE_DBFS:
            warnings.append(
                f"La pista instrumental llegó prácticamente en silencio "
                f"({instrumental.rms_dbfs():.0f} dBFS): revisa la separación."
            )

        mixed = replace(vocal, samples=(vocal.samples + instrumental.samples).astype(np.float32))
        peak_before = mixed.peak_dbfs()
        if peak_before > params.ceiling_dbfs:
            warnings.append(
                f"La suma saturaba ({peak_before:.1f} dBFS): se aplicó limitador "
                f"a {params.ceiling_dbfs:.1f} dBFS."
            )

        mixed, loudness_gain = _normalize_loudness(mixed, params.target_lufs)
        mixed, limiter_reduction = self._limit(mixed, params.ceiling_dbfs)
        mixed = _apply_fades(mixed, params.fade_in_ms, params.fade_out_ms)

        if mixed.peak_dbfs() <= amp_to_db(SILENCE_FLOOR * 1e3):
            raise MixingError("La mezcla resultante es silencio: revisa las pistas de entrada.")

        elapsed = time.perf_counter() - started
        logger.info(
            "mezcla completada en %.2fs (%.1f s de audio, %.1f LUFS, ducking %.1f dB)",
            elapsed,
            mixed.duration_seconds,
            measure_lufs(mixed),
            ducking_db,
        )

        return _ProcessedMix(
            clip=mixed,
            vocal=_channel_report("vocal", vocal),
            instrumental=_channel_report("instrumental", instrumental),
            processing_seconds=elapsed,
            loudness_gain_db=loudness_gain,
            limiter_reduction_db=limiter_reduction,
            ducking_applied_db=ducking_db,
        )

    def _prepare_vocal(self, vocal: AudioClip, params: MixParams) -> AudioClip:
        """Filtra y moldea la voz antes de mezclarla."""
        if params.vocal_highpass_hz > 0:
            vocal = _filter(vocal, highpass_hz=params.vocal_highpass_hz, order=2)
        if params.deesser:
            vocal = _deess(vocal)
        if params.presence_db:
            vocal = _filter(vocal, peaking=(3000.0, params.presence_db, 1.0))
        if params.air_db:
            vocal = _filter(vocal, highshelf=(10_000.0, params.air_db))
        return vocal

    def _prepare_instrumental(self, instrumental: AudioClip, params: MixParams) -> AudioClip:
        """Limpia el fondo: solo se quita el rumble por debajo del paso alto."""
        if params.instrumental_highpass_hz > 0:
            return _filter(instrumental, highpass_hz=params.instrumental_highpass_hz, order=2)
        return instrumental

    def _apply_ducking(
        self,
        instrumental: AudioClip,
        vocal: AudioClip,
        params: MixParams,
        warnings: list[str],
    ) -> tuple[AudioClip, float]:
        """Aplica el ducking con el motor configurado, degradando con aviso.

        ``ffmpeg`` es el camino normal (``sidechaincompress``, el mismo compresor
        de programa que usa una mesa de mezclas); la envolvente en NumPy queda
        como respaldo para entornos sin FFmpeg.
        """
        if params.ducking_engine == "ffmpeg":
            result = self._duck_ffmpeg(instrumental, vocal, params)
            if result is not None:
                return result
            warnings.append(
                "FFmpeg no pudo aplicar el sidechain: se usó la envolvente interna "
                "(mismo resultado audible, sin compresor externo)."
            )
        return self._duck(instrumental, vocal, params)

    def _duck(
        self, instrumental: AudioClip, vocal: AudioClip, params: MixParams
    ) -> tuple[AudioClip, float]:
        """Baja el fondo cuando hay voz (envolvente con ataque/liberación suaves).

        El umbral es relativo al nivel de la propia voz (percentil 90 − 6 dB): así
        el ducking solo actúa en las frases y no en las respiraciones ni en las
        pausas, donde el fondo recupera su nivel sin bombeo.

        La reducción se recorta a ``ducking_max_db``: el fondo se aparta, nunca se
        silencia.
        """
        hop_ms = 10.0
        hop = max(1, ms_to_frames(hop_ms, vocal.sample_rate))
        frame = hop * 4

        vocal_env = frame_rms(vocal.mono, frame_length=frame, hop_length=hop)
        vocal_db = amp_to_db(vocal_env)
        reference = float(np.percentile(vocal_db, 90)) if vocal_db.size else -60.0
        threshold = reference - 6.0

        # 12 dB por encima del umbral ya se considera voz a plena intensidad.
        excess = np.clip((vocal_db - threshold) / 12.0, 0.0, 1.0)
        reduction_db = -float(params.ducking_db) * excess
        reduction_db = np.maximum(reduction_db, -abs(params.ducking_max_db))
        reduction_db = smooth_envelope(
            reduction_db,
            attack_ms=params.ducking_attack_ms,
            release_ms=params.ducking_release_ms,
            hop_ms=hop_ms,
        )

        gain = np.power(10.0, reduction_db / 20.0).astype(np.float32)
        ducked = replace(
            instrumental, samples=apply_envelope(instrumental.samples, gain, hop_length=hop)
        )
        return ducked, float(np.abs(reduction_db).max()) if reduction_db.size else 0.0

    def _duck_ffmpeg(
        self, instrumental: AudioClip, vocal: AudioClip, params: MixParams
    ) -> tuple[AudioClip, float] | None:
        """Ducking con ``sidechaincompress`` de FFmpeg, por archivos en disco.

        Se escribe cada pista a un WAV temporal y se deja que FFmpeg aplique el
        compresor de cadena lateral: la voz gobierna la ganancia del fondo con
        ataque rápido y liberación lenta, que es exactamente el comportamiento
        que se busca (el fondo cede al hablar y vuelve solo en las pausas).

        El umbral se deriva de la propia voz (RMS − 7 dB) y el *ratio* es 1,5: con
        una frase típica la reducción ronda 4 dB, sin llegar nunca al silencio.
        Después se recorta la envolvente a ``ducking_max_db`` en NumPy, porque el
        compresor de FFmpeg no admite un tope explícito.

        Returns:
            ``(fondo_atenuado, reducción_aplicada_db)`` o ``None`` si FFmpeg no
            está disponible o falla, para que el llamador use la envolvente.
        """
        if shutil.which("ffmpeg") is None or instrumental.frames == 0:
            return None

        workdir = Path(tempfile.mkdtemp(prefix="aurasync-duck-"))
        try:
            voice_path = workdir / "voice.wav"
            bed_path = workdir / "bed.wav"
            out_path = workdir / "ducked.wav"
            save_audio(voice_path, vocal, subtype="PCM_24")
            save_audio(bed_path, instrumental, subtype="PCM_24")

            threshold_db = float(np.clip(vocal.rms_dbfs() - SIDECHAIN_OFFSET_DB, -45.0, -12.0))
            threshold = float(np.clip(db_to_amp(threshold_db), 0.001, 1.0))
            filters = (
                "[1:a]aformat=sample_fmts=fltp:channel_layouts=stereo[bed];"
                "[0:a]aformat=sample_fmts=fltp:channel_layouts=stereo,highpass=f=120[sc];"
                f"[bed][sc]sidechaincompress=threshold={threshold:.6f}:"
                f"ratio={SIDECHAIN_RATIO}:"
                f"attack={params.ducking_attack_ms:.1f}:release={params.ducking_release_ms:.1f}:"
                "knee=2.5:makeup=1:level_sc=1[out]"
            )
            command = [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(voice_path),
                "-i",
                str(bed_path),
                "-filter_complex",
                filters,
                "-map",
                "[out]",
                "-c:a",
                "pcm_s24le",
                str(out_path),
            ]
            completed = subprocess.run(command, capture_output=True, text=True, timeout=120)
            if completed.returncode != 0 or not out_path.is_file():
                logger.warning(
                    "sidechaincompress falló (%s): %s",
                    completed.returncode,
                    (completed.stderr or "").strip().splitlines()[-3:],
                )
                return None

            ducked = load_audio(out_path, sample_rate=instrumental.sample_rate, mono=False)
            if ducked.frames != instrumental.frames:
                ducked = ducked.padded(instrumental.frames)
                ducked = replace(ducked, samples=ducked.samples[: instrumental.frames])
            return self._cap_ducking(instrumental, ducked, params)
        except (OSError, ValueError, RuntimeError) as exc:
            logger.warning("sidechaincompress no disponible: %s", exc)
            return None
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    @staticmethod
    def _cap_ducking(
        instrumental: AudioClip, ducked: AudioClip, params: MixParams
    ) -> tuple[AudioClip, float]:
        """Recorta la ganancia del compresor a ``ducking_max_db``.

        FFmpeg decide la *forma* (ataque y liberación); aquí solo se pone el techo
        para que ni el grito más fuerte deje el fondo mudo.
        """
        hop_ms = 10.0
        hop = max(1, ms_to_frames(hop_ms, instrumental.sample_rate))
        frame = hop * 4
        original = frame_rms(instrumental.mono, frame_length=frame, hop_length=hop)
        compressed = frame_rms(ducked.mono, frame_length=frame, hop_length=hop)
        count = min(original.size, compressed.size)
        original, compressed = original[:count], compressed[:count]

        with np.errstate(divide="ignore", invalid="ignore"):
            gain_db = amp_to_db(np.maximum(compressed, SILENCE_FLOOR)) - amp_to_db(
                np.maximum(original, SILENCE_FLOOR)
            )
        gain_db = np.nan_to_num(gain_db, nan=0.0)
        deepest = float(gain_db.min()) if gain_db.size else 0.0

        # Camino normal: el compresor ya se quedó dentro del tope y se respeta su
        # audio tal cual (ataque y liberación son los que calculó FFmpeg).
        if deepest >= -abs(params.ducking_max_db):
            return ducked, abs(deepest)

        # Caso extremo: se recorta la envolvente y se reaplica al fondo original.
        gain_db = np.clip(gain_db, -abs(params.ducking_max_db), 0.0)
        gain = np.power(10.0, gain_db / 20.0).astype(np.float32)
        capped = replace(
            instrumental, samples=apply_envelope(instrumental.samples, gain, hop_length=hop)
        )
        return capped, float(np.abs(gain_db).max()) if gain_db.size else 0.0

    def _limit(self, clip: AudioClip, ceiling_dbfs: float) -> tuple[AudioClip, float]:
        """Limitador de picos con *lookahead* y liberación suave.

        El *lookahead* es imprescindible: sin él, la ganancia baja después de que el
        pico ya pasó y el limitador solo recorta la onda (distorsión audible).
        """
        if clip.frames == 0:
            return clip, 0.0

        ceiling = float(db_to_amp(ceiling_dbfs))
        magnitude = np.max(np.abs(clip.samples), axis=1)
        lookahead = max(1, ms_to_frames(5.0, clip.sample_rate))

        from scipy.ndimage import maximum_filter1d

        envelope = maximum_filter1d(magnitude, size=lookahead * 2 + 1, mode="nearest")
        envelope = np.maximum(envelope, SILENCE_FLOOR)
        reduction_db = np.minimum(0.0, ceiling_dbfs - amp_to_db(envelope)).astype(np.float32)

        # Ataque instantáneo (ya hay lookahead) y liberación lenta para no bombear.
        smoothed = _release_only(reduction_db, release_ms=80.0, hop_ms=5.0)
        gain = np.power(10.0, smoothed / 20.0).astype(np.float32)
        limited = replace(
            clip, samples=np.clip(clip.samples * gain[:, np.newaxis], -ceiling, ceiling)
        )
        return limited, float(np.abs(smoothed).max()) if smoothed.size else 0.0

    # ------------------------------------------------------------------
    # Utilidades
    # ------------------------------------------------------------------
    @staticmethod
    def _load(path: Path, params: MixParams, *, label: str) -> AudioClip:
        """Carga una pista y la adapta al formato de la mezcla."""
        try:
            return load_audio(path, sample_rate=params.sample_rate, mono=False)
        except FileNotFoundError as exc:
            raise MixingError(f"No se encontró la pista de {label}: {path.name}") from exc
        except (OSError, ValueError) as exc:
            raise MixingError(f"No se pudo decodificar la pista de {label}: {exc}") from exc


# ----------------------------------------------------------------------
# Medición de sonoridad (ITU-R BS.1770-4)
# ----------------------------------------------------------------------
def measure_lufs(clip: AudioClip) -> float:
    """Sonoridad integrada en LUFS con *gating* absoluto y relativo.

    Se implementa la norma completa (K-weighting + puertas) en lugar de una
    aproximación RMS: es la única forma de que el número sea comparable con lo que
    reportan los verificadores de plataforma.
    """
    if clip.frames == 0:
        return -np.inf

    samples = clip.samples.astype(np.float64)
    weighted = sosfilt(_k_weighting_sos(clip.sample_rate), samples, axis=0)

    block = max(1, int(LOUDNESS_BLOCK_SECONDS * clip.sample_rate))
    hop = max(1, int(LOUDNESS_HOP_SECONDS * clip.sample_rate))
    if weighted.shape[0] < block:
        weighted = np.pad(weighted, ((0, block - weighted.shape[0]), (0, 0)))

    count = 1 + (weighted.shape[0] - block) // hop
    # ``sliding_window_view`` sobre el eje temporal devuelve (bloques, canales, muestras).
    windows = np.lib.stride_tricks.sliding_window_view(weighted, block, axis=0)[::hop]
    windows = windows[:count]

    mean_square = np.mean(np.square(windows), axis=-1)  # (bloques, canales)
    energy = mean_square.sum(axis=-1)  # canales con peso 1.0
    with np.errstate(divide="ignore"):
        block_loudness = -0.691 + 10.0 * np.log10(np.maximum(energy, 1e-12))

    gated = block_loudness > ABSOLUTE_GATE_LUFS
    if not np.any(gated):
        return -np.inf

    relative = -0.691 + 10.0 * np.log10(np.mean(energy[gated])) + RELATIVE_GATE_LU
    gated &= block_loudness > relative
    if not np.any(gated):
        return -np.inf

    return float(-0.691 + 10.0 * np.log10(np.mean(energy[gated])))


def measure_levels(clip: AudioClip) -> dict[str, float]:
    """Pico, RMS y LUFS de un clip (usado en informes y tests)."""
    return {
        "peak_dbfs": float(amp_to_db(np.max(np.abs(clip.samples))) if clip.frames else 0.0),
        "rms_dbfs": float(clip.rms_dbfs()),
        "lufs": measure_lufs(clip),
    }


def _k_weighting_sos(sample_rate: int) -> np.ndarray:
    """Coeficientes K-weighting derivados por transformada bilineal para ``sample_rate``.

    Se calculan a partir de los parámetros analógicos de la norma en vez de usar
    los coeficientes tabulados a 48 kHz: así la medición es correcta también a
    44,1 kHz, que es la frecuencia de trabajo del pipeline.
    """
    # Etapa 1: estante de agudos (aproximación del efecto cabeza/torso).
    shelf_f0, shelf_gain, shelf_q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = np.tan(np.pi * shelf_f0 / sample_rate)
    vh = 10.0 ** (shelf_gain / 20.0)
    vb = vh**0.4996667741545416
    a0 = 1.0 + k / shelf_q + k * k
    shelf = [
        (vh + vb * k / shelf_q + k * k) / a0,
        2.0 * (k * k - vh) / a0,
        (vh - vb * k / shelf_q + k * k) / a0,
        1.0,
        2.0 * (k * k - 1.0) / a0,
        (1.0 - k / shelf_q + k * k) / a0,
    ]

    # Etapa 2: paso alto (elimina el continuo y el retumbe).
    highpass_f0, highpass_q = 38.13547087602444, 0.5003270373238773
    k = np.tan(np.pi * highpass_f0 / sample_rate)
    a0 = 1.0 + k / highpass_q + k * k
    highpass = [
        1.0,
        -2.0,
        1.0,
        1.0,
        2.0 * (k * k - 1.0) / a0,
        (1.0 - k / highpass_q + k * k) / a0,
    ]
    return np.asarray([shelf, highpass], dtype=np.float64)


# ----------------------------------------------------------------------
# Filtros (RBJ Audio EQ Cookbook)
# ----------------------------------------------------------------------
def _biquad(
    kind: str,
    sample_rate: int,
    *,
    frequency: float,
    gain_db: float = 0.0,
    q: float = 0.707,
) -> np.ndarray:
    """Coeficientes ``sos`` de un biquad según el libro de recetas de RBJ."""
    frequency = float(np.clip(frequency, 10.0, sample_rate / 2.0 * 0.98))
    omega = 2.0 * np.pi * frequency / sample_rate
    cos_w, sin_w = np.cos(omega), np.sin(omega)
    alpha = sin_w / (2.0 * q)
    a = 10.0 ** (gain_db / 40.0)

    if kind == "highpass":
        b = [(1.0 + cos_w) / 2.0, -(1.0 + cos_w), (1.0 + cos_w) / 2.0]
        denominator = [1.0 + alpha, -2.0 * cos_w, 1.0 - alpha]
    elif kind == "lowpass":
        b = [(1.0 - cos_w) / 2.0, 1.0 - cos_w, (1.0 - cos_w) / 2.0]
        denominator = [1.0 + alpha, -2.0 * cos_w, 1.0 - alpha]
    elif kind == "peaking":
        b = [1.0 + alpha * a, -2.0 * cos_w, 1.0 - alpha * a]
        denominator = [1.0 + alpha / a, -2.0 * cos_w, 1.0 - alpha / a]
    elif kind == "highshelf":
        sqrt_a = np.sqrt(a)
        b = [
            a * ((a + 1) + (a - 1) * cos_w + 2 * sqrt_a * alpha),
            -2 * a * ((a - 1) + (a + 1) * cos_w),
            a * ((a + 1) + (a - 1) * cos_w - 2 * sqrt_a * alpha),
        ]
        denominator = [
            (a + 1) - (a - 1) * cos_w + 2 * sqrt_a * alpha,
            2 * ((a - 1) - (a + 1) * cos_w),
            (a + 1) - (a - 1) * cos_w - 2 * sqrt_a * alpha,
        ]
    else:  # pragma: no cover - kind validado por los llamadores
        raise ValueError(f"Tipo de filtro no soportado: {kind}")

    a0 = denominator[0]
    return np.asarray([[*[value / a0 for value in b], *[value / a0 for value in denominator]]])


def _filter(
    clip: AudioClip,
    *,
    highpass_hz: float | None = None,
    lowpass_hz: float | None = None,
    peaking: tuple[float, float, float] | None = None,
    highshelf: tuple[float, float] | None = None,
    order: int = 1,
) -> AudioClip:
    """Aplica uno o varios biquads en cascada con fase cero (offline)."""
    sections: list[np.ndarray] = []
    for _ in range(max(1, order) if highpass_hz or lowpass_hz else 0):
        if highpass_hz:
            sections.append(_biquad("highpass", clip.sample_rate, frequency=highpass_hz))
        elif lowpass_hz:
            sections.append(_biquad("lowpass", clip.sample_rate, frequency=lowpass_hz))
    if peaking:
        frequency, gain_db, q = peaking
        sections.append(
            _biquad("peaking", clip.sample_rate, frequency=frequency, gain_db=gain_db, q=q)
        )
    if highshelf:
        frequency, gain_db = highshelf
        sections.append(
            _biquad("highshelf", clip.sample_rate, frequency=frequency, gain_db=gain_db)
        )
    if not sections:
        return clip

    filtered = sosfiltfilt(np.vstack(sections), clip.samples, axis=0)
    return replace(clip, samples=filtered.astype(np.float32))


def _deess(clip: AudioClip, *, frequency: float = 6000.0, depth_db: float = 6.0) -> AudioClip:
    """Reduce las sibilantes: separa la banda 4-9 kHz y la atenúa cuando domina.

    Se hace en el dominio del tiempo (banda + envolvente) en lugar de con un
    multibanda completo: es suficiente para voces habladas y no altera el resto
    del espectro, que es lo que sí haría un ecualizador dinámico genérico.
    """
    low = _filter(clip, lowpass_hz=frequency * 0.67, order=2)
    band = replace(clip, samples=(clip.samples - low.samples).astype(np.float32))

    hop = max(1, ms_to_frames(5.0, clip.sample_rate))
    frame = hop * 8
    band_env = frame_rms(band.mono, frame_length=frame, hop_length=hop)
    band_db = amp_to_db(band_env)
    reference = float(np.percentile(band_db, 95)) if band_db.size else -60.0

    # Solo actúa en los picos de la banda (las eses), no en la media.
    excess = np.clip((band_db - (reference - 6.0)) / 12.0, 0.0, 1.0)
    reduction_db = -depth_db * excess
    reduction_db = smooth_envelope(reduction_db, attack_ms=1.0, release_ms=60.0, hop_ms=5.0)
    gain = np.power(10.0, reduction_db / 20.0).astype(np.float32)

    attenuated = apply_envelope(band.samples, gain, hop_length=hop)
    return replace(clip, samples=np.clip(low.samples + attenuated, -1.0, 1.0))


# ----------------------------------------------------------------------
# Nivelación y dinámica
# ----------------------------------------------------------------------
def _normalize_rms(clip: AudioClip, target_dbfs: float) -> tuple[AudioClip, float]:
    """Lleva el RMS del clip a ``target_dbfs`` (sin tocar la dinámica interna)."""
    current = clip.rms_dbfs()
    if not np.isfinite(current) or current <= amp_to_db(SILENCE_FLOOR):
        return clip, 0.0
    gain = target_dbfs - current
    return clip.with_gain_db(gain), gain


def _normalize_loudness(clip: AudioClip, target_lufs: float) -> tuple[AudioClip, float]:
    """Ajusta la sonoridad integrada al objetivo LUFS."""
    current = measure_lufs(clip)
    if not np.isfinite(current):
        return clip, 0.0
    gain = target_lufs - current
    return clip.with_gain_db(gain), gain


def _apply_fades(clip: AudioClip, fade_in_ms: float, fade_out_ms: float) -> AudioClip:
    """Aplica fundidos de entrada y salida muy cortos (anti-clic)."""
    samples = clip.samples.copy()
    for milliseconds, at_start in ((fade_in_ms, True), (fade_out_ms, False)):
        length = min(ms_to_frames(milliseconds, clip.sample_rate), samples.shape[0] // 2)
        if length <= 1:
            continue
        ramp = np.linspace(0.0, 1.0, length, dtype=np.float32)
        if at_start:
            samples[:length] *= ramp[:, np.newaxis]
        else:
            samples[-length:] *= ramp[::-1, np.newaxis]
    return replace(clip, samples=samples)


def _release_only(reduction_db: np.ndarray, *, release_ms: float, hop_ms: float) -> np.ndarray:
    """Suaviza una reducción de ganancia permitiendo bajadas instantáneas."""
    if reduction_db.size == 0:
        return reduction_db
    coefficient = max(1e-4, 1.0 - np.exp(-hop_ms / max(release_ms, 1e-3)))
    output = np.empty_like(reduction_db, dtype=np.float32)
    current = float(reduction_db[0])
    for index, value in enumerate(reduction_db):
        current = min(float(value), current + coefficient * (float(value) - current))
        output[index] = current
    return output


# ----------------------------------------------------------------------
# Informes
# ----------------------------------------------------------------------
def _finite(value: float) -> float | None:
    """Redondea y convierte ``inf``/``nan`` en ``None`` (JSON no los admite)."""
    return round(value, 2) if np.isfinite(value) else None


def _channel_report(name: str, clip: AudioClip) -> ChannelReport:
    levels = measure_levels(clip)
    return ChannelReport(
        source=name,
        duration_ms=clip.duration_ms,
        peak_dbfs=levels["peak_dbfs"],
        rms_dbfs=levels["rms_dbfs"],
        lufs=levels["lufs"],
    )
