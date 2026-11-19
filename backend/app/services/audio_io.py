"""Utilidades de E/S y análisis de audio compartidas por los servicios de la Fase 3.

Todo el audio se representa como :class:`AudioClip`: un array ``float32`` de forma
``(frames, canales)`` junto a su frecuencia de muestreo. Esta representación evita
el baile de tipos y ejes que aparece al mezclar SoundFile, Librosa y PyDub.

Decisiones relevantes:

* **SoundFile** para leer/escribir (libsndfile, sin pérdida, rápido).
* **FFmpeg** como decodificador de último recurso: SoundFile no abre MP4/MKV/M4A,
  y los servicios de conversión y mezcla deben aceptar cualquier contenedor.
* **Librosa** solo para remuestreo (usa SoXR, mucho mejor que un decimador naive).

El módulo es puro cálculo: no conoce FastAPI, ni jobs, ni rutas de trabajo.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)

#: Nivel por debajo del cual consideramos silencio (evita ``log10(0)``).
SILENCE_FLOOR = 1e-9


# ----------------------------------------------------------------------
# Representación
# ----------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class AudioClip:
    """Audio en memoria: ``samples`` tiene forma ``(frames, canales)``."""

    samples: np.ndarray
    sample_rate: int

    def __post_init__(self) -> None:
        if self.samples.ndim == 1:
            object.__setattr__(self, "samples", self.samples[:, np.newaxis])
        if self.samples.ndim != 2:
            raise ValueError("samples debe ser 1-D (mono) o 2-D (frames, canales).")
        if self.samples.dtype != np.float32:
            object.__setattr__(self, "samples", self.samples.astype(np.float32, copy=False))

    # --- Metadatos ----------------------------------------------------
    @property
    def frames(self) -> int:
        return int(self.samples.shape[0])

    @property
    def channels(self) -> int:
        return int(self.samples.shape[1])

    @property
    def duration_seconds(self) -> float:
        return self.frames / float(self.sample_rate or 1)

    @property
    def duration_ms(self) -> int:
        return round(self.duration_seconds * 1000)

    # --- Vistas derivadas --------------------------------------------
    @property
    def mono(self) -> np.ndarray:
        """Suma de canales normalizada (media), 1-D."""
        if self.channels == 1:
            return self.samples[:, 0]
        return self.samples.mean(axis=1, dtype=np.float32)

    def to_channels(self, channels: int) -> AudioClip:
        """Fuerza un número de canales (mono → estéreo duplicando, etc.)."""
        if channels == self.channels:
            return self
        if channels == 1:
            return replace(self, samples=self.mono[:, np.newaxis])
        if self.channels == 1:
            return replace(self, samples=np.repeat(self.samples, channels, axis=1))
        # Reducción/expansión genérica: se repite la media de los canales existentes.
        return replace(self, samples=np.repeat(self.mono[:, np.newaxis], channels, axis=1))

    def resampled(self, sample_rate: int) -> AudioClip:
        """Remuestrea al vuelo preservando los canales."""
        if sample_rate == self.sample_rate:
            return self
        return replace(
            self,
            samples=resample(self.samples, self.sample_rate, sample_rate),
            sample_rate=sample_rate,
        )

    # --- Recorte y relleno -------------------------------------------
    def slice_ms(self, start_ms: int, end_ms: int) -> AudioClip:
        """Devuelve la ventana ``[start_ms, end_ms)`` recortada a los límites."""
        start = max(0, min(self.frames, ms_to_frames(start_ms, self.sample_rate)))
        end = max(start, min(self.frames, ms_to_frames(end_ms, self.sample_rate)))
        return replace(self, samples=self.samples[start:end])

    def padded(self, frames: int) -> AudioClip:
        """Ajusta la longitud a ``frames`` (rellena con silencio o recorta)."""
        if frames == self.frames:
            return self
        if frames < self.frames:
            return replace(self, samples=self.samples[:frames])
        pad = np.zeros((frames - self.frames, self.channels), dtype=np.float32)
        return replace(self, samples=np.concatenate([self.samples, pad], axis=0))

    def clipped(self, ceiling: float = 1.0) -> AudioClip:
        """Recorta la forma de onda al rango ``[-ceiling, ceiling]``."""
        return replace(self, samples=np.clip(self.samples, -ceiling, ceiling))

    # --- Niveles ------------------------------------------------------
    def peak_dbfs(self) -> float:
        peak = float(np.max(np.abs(self.samples))) if self.frames else 0.0
        return amp_to_db(peak)

    def rms_dbfs(self) -> float:
        if not self.frames:
            return amp_to_db(0.0)
        return amp_to_db(float(np.sqrt(np.mean(np.square(self.samples, dtype=np.float64)))))

    def with_gain_db(self, gain_db: float) -> AudioClip:
        """Aplica un factor de ganancia constante."""
        if gain_db == 0.0:
            return self
        return replace(self, samples=(self.samples * db_to_amp(gain_db)).astype(np.float32))


# ----------------------------------------------------------------------
# Conversión de unidades
# ----------------------------------------------------------------------
def ms_to_frames(milliseconds: float, sample_rate: int) -> int:
    """Convierte milisegundos a número de muestras (redondeo al más cercano)."""
    return round(milliseconds * sample_rate / 1000.0)


def frames_to_ms(frames: int, sample_rate: int) -> float:
    """Convierte un número de muestras a milisegundos."""
    return frames * 1000.0 / float(sample_rate or 1)


def db_to_amp(decibels: float | np.ndarray) -> float | np.ndarray:
    """dBFS → amplitud lineal."""
    return np.power(10.0, np.asarray(decibels, dtype=np.float64) / 20.0)


def amp_to_db(amplitude: float | np.ndarray) -> float | np.ndarray:
    """Amplitud lineal → dBFS con suelo para evitar ``-inf``."""
    return 20.0 * np.log10(np.maximum(np.asarray(amplitude, dtype=np.float64), SILENCE_FLOOR))


# ----------------------------------------------------------------------
# Entrada / salida
# ----------------------------------------------------------------------
def load_audio(
    path: Path | str,
    *,
    sample_rate: int | None = None,
    mono: bool = False,
) -> AudioClip:
    """Carga un archivo de audio (o extrae la pista de un vídeo) en memoria.

    Args:
        path: Archivo de entrada; cualquier contenedor que entienda FFmpeg.
        sample_rate: Frecuencia destino; ``None`` conserva la original.
        mono: Si es ``True`` devuelve un único canal.

    Raises:
        FileNotFoundError: Si el archivo no existe.
        ValueError: Si ningún decodificador puede abrirlo.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de audio: {source}")

    try:
        samples, file_rate = sf.read(str(source), dtype="float32", always_2d=True)
    except (RuntimeError, sf.LibsndfileError, ValueError):
        # SoundFile no soporta MP4/MKV/M4A: se decodifica con FFmpeg a un WAV temporal.
        logger.debug("SoundFile no pudo abrir %s; se usa FFmpeg", source.name)
        samples, file_rate = _decode_with_ffmpeg(source)

    clip = AudioClip(samples=samples, sample_rate=int(file_rate))
    if mono:
        clip = clip.to_channels(1)
    if sample_rate and sample_rate != clip.sample_rate:
        clip = clip.resampled(sample_rate)
    return clip


def save_audio(path: Path | str, clip: AudioClip, *, subtype: str = "PCM_24") -> Path:
    """Escribe el clip como WAV (24 bits por defecto) y devuelve la ruta."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # libsndfile no recorta: sin este clip, un pico > 1.0 se envuelve y suena fatal.
    sf.write(str(target), np.clip(clip.samples, -1.0, 1.0), clip.sample_rate, subtype=subtype)
    return target


def export_audio(path: Path | str, clip: AudioClip, *, codec: str = "wav") -> Path:
    """Exporta a WAV o MP3 (FFmpeg + LAME) y devuelve la ruta final.

    Se usa en la entrega de la mezcla final: el WAV es el máster de trabajo y el
    MP3 el formato ligero para revisión.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if codec.lower() == "wav":
        return save_audio(target, clip)

    if codec.lower() not in {"mp3", "m4a"}:
        raise ValueError(f"Formato de exportación no soportado: {codec}")

    if shutil.which("ffmpeg") is None:
        raise RuntimeError("FFmpeg no está instalado: no se puede exportar a MP3.")

    with tempfile.TemporaryDirectory(prefix="aurasync-export-") as tmp:
        wav_path = save_audio(Path(tmp) / "master.wav", clip, subtype="PCM_24")
        codec_args = (
            ["-c:a", "libmp3lame", "-q:a", "2"]
            if codec.lower() == "mp3"
            else ["-c:a", "aac", "-b:a", "192k"]
        )
        completed = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(wav_path),
                "-vn",
                *codec_args,
                str(target),
            ],
            capture_output=True,
            text=True,
            timeout=1800,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"FFmpeg falló al exportar {codec}: {(completed.stderr or '').strip()[-400:]}"
            )
    return target


def probe_duration_ms(path: Path | str) -> int:
    """Duración en milisegundos (SoundFile y, si falla, FFprobe)."""
    source = Path(path)
    try:
        info = sf.info(str(source))
        return round(info.frames / float(info.samplerate or 1) * 1000)
    except (RuntimeError, sf.LibsndfileError, ValueError):
        pass

    if shutil.which("ffprobe"):
        try:
            completed = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(source),
                ],
                capture_output=True,
                text=True,
                timeout=60,
                check=True,
            )
            return round(float(completed.stdout.strip()) * 1000)
        except (subprocess.SubprocessError, ValueError):
            logger.debug("ffprobe no pudo medir %s", source.name)
    return 0


# ----------------------------------------------------------------------
# Procesado de señal
# ----------------------------------------------------------------------
def resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Remuestrea un array ``(frames, canales)`` con SoXR (Librosa)."""
    if source_rate == target_rate:
        return samples
    import librosa

    data = samples if samples.ndim == 2 else samples[:, np.newaxis]
    out = librosa.resample(
        data.T, orig_sr=source_rate, target_sr=target_rate, res_type="soxr_hq", axis=-1
    )
    return np.ascontiguousarray(out.T, dtype=np.float32)


def frame_rms(samples: np.ndarray, *, frame_length: int, hop_length: int) -> np.ndarray:
    """Envolvente RMS por tramas de un array 1-D."""
    signal = np.asarray(samples, dtype=np.float32).reshape(-1)
    if signal.size == 0:
        return np.zeros(1, dtype=np.float32)

    if signal.size < frame_length:
        signal = np.pad(signal, (0, frame_length - signal.size))

    # Vista deslizante sin copia: mucho más rápido que iterar en Python.
    windows = np.lib.stride_tricks.sliding_window_view(signal, frame_length)[::hop_length]
    return np.sqrt(np.mean(np.square(windows, dtype=np.float64), axis=1)).astype(np.float32)


def smooth_envelope(
    envelope: np.ndarray, *, attack_ms: float, release_ms: float, hop_ms: float
) -> np.ndarray:
    """Suaviza una envolvente con constantes de ataque/liberación (one-pole).

    Se usa tanto para la reducción de sibilancias como para el *ducking* del
    instrumental: un escalón de ganancia audible delata el procesado.
    """
    attack = max(1e-4, 1.0 - np.exp(-hop_ms / max(attack_ms, 1e-3)))
    release = max(1e-4, 1.0 - np.exp(-hop_ms / max(release_ms, 1e-3)))

    smoothed = np.empty_like(envelope, dtype=np.float64)
    current = float(envelope[0]) if envelope.size else 0.0
    for index, value in enumerate(envelope.astype(np.float64)):
        coefficient = attack if value > current else release
        current += coefficient * (value - current)
        smoothed[index] = current
    return smoothed.astype(np.float32)


def apply_envelope(samples: np.ndarray, envelope: np.ndarray, *, hop_length: int) -> np.ndarray:
    """Aplica una envolvente por tramas a una señal, interpolando entre tramas."""
    signal = np.asarray(samples, dtype=np.float32)
    if envelope.size == 0:
        return signal
    if envelope.size == 1:
        return (signal * envelope[0]).astype(np.float32)

    positions = np.arange(envelope.size) * hop_length + hop_length / 2.0
    gain = np.interp(
        np.arange(signal.shape[0]), positions, envelope, left=envelope[0], right=envelope[-1]
    )
    if signal.ndim == 2:
        gain = gain[:, np.newaxis]
    return (signal * gain).astype(np.float32)


def normalize_peak(clip: AudioClip, *, ceiling_dbfs: float = -1.0) -> AudioClip:
    """Escala el clip para que su pico quede en ``ceiling_dbfs``."""
    peak = float(np.max(np.abs(clip.samples))) if clip.frames else 0.0
    if peak <= SILENCE_FLOOR:
        return clip
    target = float(db_to_amp(ceiling_dbfs))
    return replace(clip, samples=(clip.samples * (target / peak)).astype(np.float32))


# ----------------------------------------------------------------------
# Helpers privados
# ----------------------------------------------------------------------
def _decode_with_ffmpeg(source: Path) -> tuple[np.ndarray, int]:
    """Decodifica cualquier contenedor a WAV PCM flotante mediante FFmpeg."""
    if shutil.which("ffmpeg") is None:
        raise ValueError(
            f"'{source.name}' no se puede decodificar: SoundFile falló y FFmpeg no está instalado."
        )

    with tempfile.TemporaryDirectory(prefix="aurasync-decode-") as tmp:
        wav_path = Path(tmp) / "decoded.wav"
        completed = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(source),
                "-vn",
                "-c:a",
                "pcm_f32le",
                str(wav_path),
            ],
            capture_output=True,
            text=True,
            timeout=1800,
        )
        if completed.returncode != 0 or not wav_path.is_file():
            raise ValueError(
                f"FFmpeg no pudo decodificar '{source.name}': "
                f"{(completed.stderr or '').strip()[-300:]}"
            )
        samples, rate = sf.read(str(wav_path), dtype="float32", always_2d=True)
    return samples, int(rate)
