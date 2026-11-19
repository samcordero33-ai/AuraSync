"""Extracción de la curva de tono (F0) para la conversión de voz.

La F0 es la señal que transporta entonación, acentos y buena parte de la emoción.
Si se pierde, la voz clonada suena plana aunque el timbre sea correcto; si se
estima mal, aparecen saltos de octava y "gallos" muy audibles en el doblaje.

Métodos soportados, de mayor a menor precisión:

===========  =========================================================  ==============
Método       Motor                                                      Dependencia
===========  =========================================================  ==============
``rmvpe``    Red neuronal (RMVPE), el estándar de RVC                  ``rmvpe`` + torch
``crepe``    Red neuronal (CREPE full), muy robusta en voz cantada     ``torchcrepe``
``pyin``     Probabilístico con HMM (Librosa), sin modelos             ``librosa``
``dsp``      YIN (diferencia normalizada acumulada)                   ``numpy``
===========  =========================================================  ==============

``auto`` resuelve en ese mismo orden y degrada sin romper la petición: el método
realmente usado se devuelve en :attr:`PitchTrack.method` para que la respuesta de
la API sea honesta sobre lo que se ejecutó.

La rejilla de salida es siempre de 10 ms (100 fps), que es la que usa RVC
internamente; así el resto del pipeline no tiene que preocuparse por el *hop* de
cada estimador.
"""

from __future__ import annotations

import importlib.util
import logging
import threading
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .audio_io import AudioClip, ms_to_frames

logger = logging.getLogger(__name__)

#: Rejilla común de la curva de tono (RVC usa 100 fps).
DEFAULT_HOP_MS = 10.0
#: Rango de voz humana: 50 Hz (bajo profundo) a 1100 Hz (soprano en grito).
MIN_F0_HZ = 50.0
MAX_F0_HZ = 1100.0
#: Frecuencia de trabajo de los modelos neuronales (RMVPE y CREPE).
NEURAL_SAMPLE_RATE = 16_000

F0_METHODS: tuple[str, ...] = ("rmvpe", "crepe", "pyin", "dsp")


# ----------------------------------------------------------------------
# Curva de tono
# ----------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class PitchTrack:
    """Curva de F0 muestreada uniformemente (``0.0`` = tramo sordo)."""

    times_ms: np.ndarray
    frequency_hz: np.ndarray
    confidence: np.ndarray
    hop_ms: float
    method: str

    def __post_init__(self) -> None:
        if self.times_ms.shape != self.frequency_hz.shape:
            raise ValueError("times_ms y frequency_hz deben tener la misma longitud.")

    # --- Consultas ----------------------------------------------------
    @property
    def voiced(self) -> np.ndarray:
        """Máscara booleana de tramas con voz."""
        return self.frequency_hz > 0.0

    @property
    def voiced_ratio(self) -> float:
        """Proporción de tramas sonoras (0-1)."""
        return float(np.mean(self.voiced)) if self.frequency_hz.size else 0.0

    @property
    def median_hz(self) -> float | None:
        """F0 mediana de las tramas sonoras; ``None`` si no hay voz."""
        voiced = self.frequency_hz[self.voiced]
        return float(np.median(voiced)) if voiced.size else None

    @property
    def duration_ms(self) -> float:
        return float(self.times_ms[-1]) if self.times_ms.size else 0.0

    # --- Transformaciones --------------------------------------------
    def smoothed(self, radius_frames: int) -> PitchTrack:
        """Filtro de mediana sobre la curva (equivalente al ``filter_radius`` de RVC).

        Elimina picos de una o dos tramas sin suavizar los ataques reales, que es
        justo lo que necesita el doblaje para no perder consonantes.
        """
        if radius_frames <= 0 or self.frequency_hz.size < 3:
            return self

        from scipy.ndimage import median_filter

        size = 2 * radius_frames + 1
        smoothed = median_filter(self.frequency_hz.astype(np.float64), size=size, mode="nearest")
        # El filtro de mediana puede "inventar" voz en tramos sordos: se respeta la máscara.
        smoothed = np.where(self.voiced, smoothed, 0.0)
        return replace(self, frequency_hz=smoothed.astype(np.float32))

    def semitones(self, reference_hz: float | None = None) -> np.ndarray:
        """Curva en semitonos respecto a ``reference_hz`` (``nan`` en tramos sordos)."""
        reference = reference_hz or self.median_hz
        if not reference:
            return np.full_like(self.frequency_hz, np.nan, dtype=np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            curve = 12.0 * np.log2(self.frequency_hz / reference)
        return np.where(self.voiced, curve, np.nan).astype(np.float32)

    def interpolated(self, times_ms: np.ndarray) -> np.ndarray:
        """F0 en tiempos arbitrarios (interpolación lineal; 0 fuera del rango)."""
        if self.times_ms.size == 0:
            return np.zeros_like(times_ms, dtype=np.float32)
        return np.interp(times_ms, self.times_ms, self.frequency_hz, left=0.0, right=0.0).astype(
            np.float32
        )

    def stats(self) -> dict[str, float | int | str | None]:
        """Resumen serializable para la respuesta HTTP."""
        voiced = self.frequency_hz[self.voiced]
        return {
            "method": self.method,
            "hop_ms": self.hop_ms,
            "frames": int(self.frequency_hz.size),
            "voiced_ratio": round(self.voiced_ratio, 3),
            "median_hz": round(float(np.median(voiced)), 1) if voiced.size else None,
            "min_hz": round(float(np.min(voiced)), 1) if voiced.size else None,
            "max_hz": round(float(np.max(voiced)), 1) if voiced.size else None,
            "std_hz": round(float(np.std(voiced)), 1) if voiced.size else None,
        }


# ----------------------------------------------------------------------
# Extractor
# ----------------------------------------------------------------------
class F0Extractor:
    """Fábrica de curvas de tono con degradación controlada entre métodos."""

    def __init__(
        self,
        *,
        device: str = "cpu",
        rmvpe_model: Path | None = None,
        default_method: str = "auto",
    ) -> None:
        self._device = device
        self._rmvpe_model = rmvpe_model
        self._default_method = default_method
        self._lock = threading.Lock()
        self._rmvpe: object | None = None

    # --- Capacidades --------------------------------------------------
    @staticmethod
    def available_methods() -> dict[str, bool]:
        """Métodos realmente ejecutables en este entorno."""
        return {
            "rmvpe": _has_module("rmvpe") and _has_module("torch"),
            "crepe": _has_module("torchcrepe") and _has_module("torch"),
            "pyin": _has_module("librosa"),
            "dsp": True,
        }

    def resolve(self, requested: str | None) -> str:
        """Traduce ``auto`` (o un método no disponible) al mejor método usable."""
        available = self.available_methods()
        if requested and requested != "auto":
            if available.get(requested):
                return requested
            fallback = next((name for name in F0_METHODS if available[name]), "dsp")
            logger.warning("F0 '%s' no disponible; se usa '%s'", requested, fallback)
            return fallback
        return next((name for name in F0_METHODS if available[name]), "dsp")

    # --- API principal ------------------------------------------------
    def extract(
        self,
        clip: AudioClip,
        *,
        method: str | None = None,
        fmin: float = MIN_F0_HZ,
        fmax: float = MAX_F0_HZ,
        hop_ms: float = DEFAULT_HOP_MS,
    ) -> PitchTrack:
        """Extrae la curva de F0 del clip (mono, remuestreado si hace falta).

        Args:
            clip: Audio de entrada; se usa la mezcla mono.
            method: ``rmvpe``, ``crepe``, ``pyin``, ``dsp`` o ``auto``.
            fmin: F0 mínima esperada (Hz).
            fmax: F0 máxima esperada (Hz).
            hop_ms: Resolución temporal de la curva.

        Returns:
            La curva de tono en la rejilla de ``hop_ms`` solicitada.
        """
        resolved = self.resolve(method or self._default_method)
        fmin = max(20.0, float(fmin))
        fmax = min(clip.sample_rate / 2.0 - 1.0, max(fmax, fmin + 10.0))

        if clip.frames == 0:
            return _empty_track(hop_ms, resolved)

        if resolved == "rmvpe":
            times, frequency, confidence = self._extract_rmvpe(
                clip, fmin=fmin, fmax=fmax, hop_ms=hop_ms
            )
        elif resolved == "crepe":
            times, frequency, confidence = self._extract_crepe(
                clip, fmin=fmin, fmax=fmax, hop_ms=hop_ms
            )
        elif resolved == "pyin":
            times, frequency, confidence = self._extract_pyin(
                clip, fmin=fmin, fmax=fmax, hop_ms=hop_ms
            )
        else:
            times, frequency, confidence = self._extract_dsp(
                clip, fmin=fmin, fmax=fmax, hop_ms=hop_ms
            )

        return PitchTrack(
            times_ms=times,
            frequency_hz=frequency,
            confidence=confidence,
            hop_ms=hop_ms,
            method=resolved,
        )

    # --- Backends -----------------------------------------------------
    def _extract_rmvpe(
        self, clip: AudioClip, *, fmin: float, fmax: float, hop_ms: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """RMVPE: la red que usa RVC; precisión alta también en voz susurrada."""
        model = self._get_rmvpe()
        audio = clip.resampled(NEURAL_SAMPLE_RATE).mono.astype(np.float32)

        raw = model.infer_from_audio(audio, thred=0.03)  # type: ignore[attr-defined]
        frequency = np.asarray(raw, dtype=np.float32).reshape(-1)
        frequency = np.where((frequency >= fmin) & (frequency <= fmax), frequency, 0.0)

        # RMVPE devuelve 100 fps sobre audio de 16 kHz: su hop natural es 10 ms.
        source_hop = max(1e-3, clip.duration_seconds * 1000.0 / max(frequency.size, 1))
        times, resampled = _regrid(frequency, source_hop, hop_ms)
        confidence = np.where(resampled > 0, 1.0, 0.0).astype(np.float32)
        return times, resampled, confidence

    def _extract_crepe(
        self, clip: AudioClip, *, fmin: float, fmax: float, hop_ms: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """CREPE (torchcrepe): red neuronal robusta, buena con voz cantada."""
        import torch
        import torchcrepe

        audio = clip.resampled(NEURAL_SAMPLE_RATE).mono.astype(np.float32)
        tensor = torch.from_numpy(audio).unsqueeze(0)
        hop_frames = max(1, ms_to_frames(hop_ms, NEURAL_SAMPLE_RATE))

        # ``return_periodicity=True`` devuelve (pitch, periodicity) en lugar de solo pitch:
        # la periodicidad es la confianza que usamos para descartar tramas sordas.
        frequency, confidence = torchcrepe.predict(
            tensor,
            NEURAL_SAMPLE_RATE,
            hop_length=hop_frames,
            fmin=fmin,
            fmax=fmax,
            model="full",
            batch_size=512,
            device=self._device,
            return_periodicity=True,
        )
        frequency = frequency.numpy().reshape(-1).astype(np.float32)
        confidence = confidence.numpy().reshape(-1).astype(np.float32)
        frequency = np.where(confidence >= 0.2, frequency, 0.0)
        frequency = np.where((frequency >= fmin) & (frequency <= fmax), frequency, 0.0)

        times = np.arange(frequency.size, dtype=np.float32) * hop_ms
        return times, frequency, confidence

    def _extract_pyin(
        self, clip: AudioClip, *, fmin: float, fmax: float, hop_ms: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """PYIN (Librosa): probabilístico con HMM, sin descargar modelos."""
        import librosa

        audio = clip.mono.astype(np.float32)
        hop_length = max(1, ms_to_frames(hop_ms, clip.sample_rate))
        frame_length = 2048 if clip.sample_rate <= 24_000 else 4096

        f0, _, voiced_prob = librosa.pyin(
            audio,
            fmin=fmin,
            fmax=fmax,
            sr=clip.sample_rate,
            frame_length=frame_length,
            hop_length=hop_length,
            fill_na=0.0,
        )
        frequency = np.nan_to_num(np.asarray(f0, dtype=np.float32), nan=0.0)
        confidence = np.nan_to_num(np.asarray(voiced_prob, dtype=np.float32), nan=0.0)
        times = np.arange(frequency.size, dtype=np.float32) * hop_ms
        return times, frequency, confidence

    def _extract_dsp(
        self, clip: AudioClip, *, fmin: float, fmax: float, hop_ms: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """YIN: diferencia normalizada acumulada (de Cheveigné & Kawahara, 2002).

        Es el mismo principio que usa ``pyin`` sin el HMM. Frente a la
        autocorrelación clásica, la normalización acumulada elimina el sesgo hacia
        los retardos largos, que es lo que provoca los saltos de octava y las
        lecturas absurdas en voz telefónica. Sin dependencias: solo numpy.
        """
        audio = clip.mono.astype(np.float64)
        sample_rate = clip.sample_rate
        hop = max(1, ms_to_frames(hop_ms, sample_rate))
        window = max(hop * 4, ms_to_frames(40.0, sample_rate))

        min_lag = max(2, int(sample_rate / fmax))
        max_lag = min(int(sample_rate / fmin), window - 1)
        if max_lag <= min_lag + 1:
            return _empty_track(hop_ms, "dsp")

        needed = window + max_lag
        if audio.size < needed:
            audio = np.pad(audio, (0, needed - audio.size))
        count = 1 + (audio.size - needed) // hop

        threshold = 0.15
        frequency = np.zeros(count, dtype=np.float32)
        confidence = np.zeros(count, dtype=np.float32)
        lags = np.arange(max_lag + 1)

        for index in range(count):
            chunk = audio[index * hop : index * hop + needed]
            energy = float(np.dot(chunk[:window], chunk[:window]))
            if energy < 1e-7:
                continue

            # d(τ) = Σ(x_j − x_{j+τ})² resuelto con una sola FFT por trama.
            size = 1 << int(np.ceil(np.log2(2 * needed)))
            spectrum = np.fft.rfft(chunk, size)
            correlation = np.fft.irfft(spectrum * np.conj(spectrum), size)[: max_lag + 1]

            cumulative = np.concatenate(([0.0], np.cumsum(np.square(chunk))))
            difference = (
                cumulative[lags + window]
                - cumulative[lags]
                + cumulative[window]
                - 2.0 * correlation
            )
            difference[0] = 0.0

            # Normalización acumulada: d'(τ) = d(τ) · τ / Σ_{j=1..τ} d(j)
            running = np.cumsum(difference[1:])
            with np.errstate(divide="ignore", invalid="ignore"):
                normalized = np.ones_like(difference)
                normalized[1:] = difference[1:] * lags[1:] / np.maximum(running, 1e-12)
            normalized = np.nan_to_num(normalized, nan=1.0, posinf=1.0)

            search = normalized[min_lag : max_lag + 1]
            candidates = np.flatnonzero(search < threshold)
            if candidates.size:
                lag = min_lag + int(candidates[0])
                # Avanza al mínimo local de ese "valle" para afinar el periodo.
                while lag + 1 <= max_lag and normalized[lag + 1] < normalized[lag]:
                    lag += 1
            else:
                lag = min_lag + int(np.argmin(search))

            # Interpolación parabólica sobre d': sin ella la F0 salta en escalones.
            if min_lag < lag < max_lag:
                left, center, right = normalized[lag - 1], normalized[lag], normalized[lag + 1]
                denominator = left - 2.0 * center + right
                if abs(denominator) > 1e-12:
                    lag = lag + 0.5 * (left - right) / denominator

            index_lag = min(max_lag, max(0, round(float(lag))))
            # Solo se aceptan tramas con periodicidad clara: es preferible dejar un
            # hueco (que se interpola después) a inventar una octava equivocada.
            if lag <= 0 or normalized[index_lag] >= 0.35:
                continue

            frequency[index] = sample_rate / lag
            confidence[index] = float(np.clip(1.0 - normalized[index_lag], 0.0, 1.0))

        times = np.arange(count, dtype=np.float32) * hop_ms
        return times, frequency, confidence

    # --- Caché de modelos ---------------------------------------------
    def _get_rmvpe(self) -> object:
        """Carga (una vez por proceso) el checkpoint de RMVPE."""
        with self._lock:
            if self._rmvpe is None:
                try:
                    from rmvpe import RMVPE
                except ImportError as exc:  # pragma: no cover - depende del entorno
                    raise RuntimeError(
                        "RMVPE no está instalado. Usa f0_method='crepe'/'pyin' o instala "
                        "el paquete 'rmvpe'."
                    ) from exc

                if self._rmvpe_model is None:
                    raise RuntimeError("Falta AURASYNC_RMVPE_MODEL: ruta al checkpoint rmvpe.pt.")
                logger.info("cargando RMVPE desde %s en %s", self._rmvpe_model, self._device)
                self._rmvpe = RMVPE(
                    str(self._rmvpe_model), is_half=self._device == "cuda", device=self._device
                )
            return self._rmvpe


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def shift_to_match(
    source_median_hz: float | None, target_median_hz: float | None, *, max_semitones: float = 8.0
) -> float:
    """Semitonos necesarios para llevar la F0 origen a la del perfil de voz."""
    if not source_median_hz or not target_median_hz or source_median_hz <= 0:
        return 0.0
    semitones = 12.0 * float(np.log2(target_median_hz / source_median_hz))
    return float(np.clip(semitones, -max_semitones, max_semitones))


def _regrid(
    frequency: np.ndarray, source_hop_ms: float, target_hop_ms: float
) -> tuple[np.ndarray, np.ndarray]:
    """Lleva una curva de F0 de una rejilla temporal a otra."""
    if frequency.size == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    source_times = np.arange(frequency.size, dtype=np.float64) * source_hop_ms
    target_times = np.arange(0.0, source_times[-1] + 1e-6, target_hop_ms)
    return (
        target_times.astype(np.float32),
        np.interp(target_times, source_times, frequency).astype(np.float32),
    )


def _empty_track(hop_ms: float, method: str) -> PitchTrack:
    return PitchTrack(
        times_ms=np.zeros(0, dtype=np.float32),
        frequency_hz=np.zeros(0, dtype=np.float32),
        confidence=np.zeros(0, dtype=np.float32),
        hop_ms=hop_ms,
        method=method,
    )


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):  # pragma: no cover
        return False
