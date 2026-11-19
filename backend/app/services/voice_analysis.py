"""Análisis y transformación del timbre (formantes y envolvente espectral).

El timbre de una voz está determinado, a grandes rasgos, por dos cosas:

* **La envolvente espectral** (qué armónicos se refuerzan): es lo que hace que dos
  personas cantando la misma nota suenen distintas.
* **Las frecuencias formantes** (F1-F3), que dependen de la longitud del tracto
  vocal: por eso una voz grave y una aguda "suenan" a cuerpos distintos.

Este módulo calcula ambas cosas y sabe transformarlas:

* :func:`estimate_formants` — LPC sobre tramas sonoras (sin modelos externos).
* :func:`timbre_vector` — LTAS en bandas mel, normalizada: el "voice vector" que
  se compara por similitud coseno para elegir el perfil más cercano.
* :func:`warp_formants` — desplaza los formantes sin mover la F0 (lo contrario de
  un *pitch shift* ingenuo, que arrastra los formantes y suena a chipmunk).
* :func:`match_timbre` — ecualización de largo plazo hacia el vector del perfil.

Todo se implementa con STFT + cepstrum + LPC: son técnicas clásicas, deterministas
y auditables, pensadas para funcionar sin GPU y sin pesos preentrenados.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .audio_io import AudioClip

logger = logging.getLogger(__name__)

#: Nº de bandas del vector de timbre (compromiso entre detalle y robustez).
TIMBRE_BANDS = 40
TIMBRE_FMIN = 60.0
#: Log-|X| natural → dB (20/ln(10)).
_NEPER_TO_DB = 8.685889638065035


@dataclass(frozen=True, slots=True)
class FormantEstimate:
    """Frecuencias formantes medias (Hz) de una voz."""

    f1: float | None = None
    f2: float | None = None
    f3: float | None = None

    @property
    def available(self) -> bool:
        return self.f1 is not None and self.f2 is not None

    def as_list(self) -> list[float]:
        return [value for value in (self.f1, self.f2, self.f3) if value is not None]

    def to_dict(self) -> dict[str, float | None]:
        return {"f1_hz": self.f1, "f2_hz": self.f2, "f3_hz": self.f3}


# ----------------------------------------------------------------------
# Análisis
# ----------------------------------------------------------------------
def estimate_formants(
    clip: AudioClip, *, max_formants: int = 3, fmax: float = 5000.0
) -> FormantEstimate:
    """Estima F1-F3 por predicción lineal (LPC) sobre las tramas con voz.

    Se analizan solo tramas con energía suficiente y se toma la mediana: los
    formantes instantáneos oscilan mucho entre vocales, y la media sería sensible
    a las consonantes explosivas.
    """
    import librosa

    signal = clip.mono.astype(np.float64)
    sample_rate = clip.sample_rate
    if signal.size < sample_rate // 10:  # menos de 100 ms no es analizable
        return FormantEstimate()

    frame = int(0.04 * sample_rate)  # 40 ms: cubre 2-3 periodos de F0 grave
    hop = max(1, frame // 2)
    order = min(2 + int(sample_rate / 1000), 18)  # regla clásica: 2 + fs(kHz)

    count = 1 + max(0, (signal.size - frame) // hop)
    if count < 4:
        return FormantEstimate()

    windows = np.lib.stride_tricks.sliding_window_view(signal, frame)[::hop]
    energies = np.sqrt(np.mean(np.square(windows), axis=1))
    threshold = float(np.percentile(energies, 60))  # descarta silencios y ruido
    candidates = np.flatnonzero(energies >= max(threshold, 1e-4))
    if candidates.size > 400:  # límite de coste: 400 tramas son más que suficientes
        candidates = candidates[np.linspace(0, candidates.size - 1, 400).astype(int)]

    formants: list[list[float]] = [[], [], []]
    for index in candidates:
        chunk = windows[index] * np.hamming(frame)
        chunk = np.append(chunk[0], chunk[1:] - 0.97 * chunk[:-1])  # pre-énfasis
        try:
            coefficients = librosa.lpc(chunk, order=order)
        except (np.linalg.LinAlgError, ValueError):
            continue

        roots = np.roots(coefficients)
        roots = roots[np.imag(roots) > 0]
        if roots.size == 0:
            continue

        frequencies = np.angle(roots) * sample_rate / (2.0 * np.pi)
        bandwidths = -0.5 * (sample_rate / (2.0 * np.pi)) * np.log(np.abs(roots) + 1e-12)
        valid = (frequencies > 90.0) & (frequencies < fmax) & (bandwidths < 500.0)
        frequencies = np.sort(frequencies[valid])
        if frequencies.size < 2:
            continue

        for slot in range(min(max_formants, frequencies.size)):
            formants[slot].append(float(frequencies[slot]))

    medians = [float(np.median(values)) if values else None for values in formants]
    return FormantEstimate(f1=medians[0], f2=medians[1], f3=medians[2])


def timbre_vector(
    clip: AudioClip,
    *,
    bands: int = TIMBRE_BANDS,
    fmin: float = TIMBRE_FMIN,
    fmax: float | None = None,
) -> np.ndarray:
    """Vector de timbre: LTAS en bandas mel, en dB y normalizado a media 0.

    Normalizar la media elimina el volumen global y deja solo la *forma* del
    espectro, que es lo que distingue una voz de otra. Dos vectores se comparan
    con distancia absoluta media o similitud coseno.
    """
    import librosa

    signal = clip.mono.astype(np.float32)
    if signal.size == 0:
        return np.zeros(bands, dtype=np.float32)

    nyquist = clip.sample_rate / 2.0
    fmax = min(fmax or nyquist, nyquist)
    n_fft = 2048 if clip.sample_rate > 24_000 else 1024

    spectrum = np.abs(librosa.stft(signal, n_fft=n_fft, hop_length=n_fft // 4))
    if spectrum.size == 0:
        return np.zeros(bands, dtype=np.float32)

    power = np.mean(np.square(spectrum), axis=1)
    filters = librosa.filters.mel(
        sr=clip.sample_rate, n_fft=n_fft, n_mels=bands, fmin=fmin, fmax=fmax
    )
    energies = filters @ power
    decibels = 10.0 * np.log10(np.maximum(energies, 1e-12))
    decibels -= float(np.mean(decibels))
    return decibels.astype(np.float32)


def timbre_distance(left: np.ndarray, right: np.ndarray) -> float:
    """Distancia media absoluta (dB) entre dos vectores de timbre."""
    if left.size == 0 or right.size == 0 or left.shape != right.shape:
        return float("inf")
    return float(np.mean(np.abs(left - right)))


def formant_ratio(source: FormantEstimate, target: FormantEstimate) -> float:
    """Factor de escala del tracto vocal para pasar de ``source`` a ``target``.

    Se usa F2 (la formante más correlacionada con el tamaño del tracto) y se
    acota a ±18 %, que es el rango en el que el warping sigue sonando natural.
    """
    if source.f2 is None or target.f2 is None or source.f2 <= 0:
        return 1.0
    return float(np.clip(target.f2 / source.f2, 0.82, 1.18))


# ----------------------------------------------------------------------
# Transformación
# ----------------------------------------------------------------------
def warp_formants(
    clip: AudioClip,
    ratio: float,
    *,
    protect: float = 0.0,
    voiced: np.ndarray | None = None,
) -> AudioClip:
    """Desplaza la envolvente espectral ``ratio`` octavas arriba/abajo sin tocar la F0.

    Se separa la señal en magnitud y fase, se calcula la envolvente por cepstrum
    (liftering), se reescala en frecuencia y se aplica la diferencia como ganancia
    manteniendo la fase original. Al conservar la fase, la F0 y la duración no
    cambian: solo se mueve el "tamaño aparente" del tracto vocal.

    Args:
        clip: Audio de entrada.
        ratio: ``> 1`` sube los formantes (voz más pequeña/aguda), ``< 1`` los baja.
        protect: 0-1; reduce el efecto en tramas sordas para no romper consonantes
            (equivalente al ``protect`` de RVC).
        voiced: máscara por trama (misma longitud que las tramas del STFT).

    Returns:
        El clip con los formantes desplazados.
    """
    import librosa
    from scipy.ndimage import map_coordinates

    if abs(ratio - 1.0) < 1e-3 or clip.frames == 0:
        return clip

    signal = clip.mono.astype(np.float32)
    n_fft = 1024 if clip.sample_rate <= 24_000 else 2048
    hop = n_fft // 4
    spectrum = librosa.stft(signal, n_fft=n_fft, hop_length=hop, window="hann", center=True)
    magnitude, phase = np.abs(spectrum), np.angle(spectrum)
    if magnitude.size == 0:
        return clip

    envelope = _cepstral_envelope(magnitude, n_fft)
    bins = envelope.shape[0]
    frequencies = np.linspace(0.0, clip.sample_rate / 2.0, bins)

    # Envolvente destino: env_new(f) = env(f / ratio) → los picos se mueven a f*ratio.
    sample_points = np.clip(frequencies / ratio, 0.0, frequencies[-1])
    coordinates = np.broadcast_to(sample_points[:, np.newaxis], envelope.shape)
    warped = map_coordinates(
        envelope, [coordinates, np.indices(envelope.shape)[1]], order=1, mode="nearest"
    )

    gain_db = np.clip((warped - envelope) * _NEPER_TO_DB, -18.0, 18.0)
    if protect > 0.0 and voiced is not None and voiced.size:
        mask = _align_mask(voiced, gain_db.shape[1])
        gain_db = gain_db * (1.0 - np.clip(protect, 0.0, 1.0) * (~mask)[np.newaxis, :])

    boosted = magnitude * np.power(10.0, gain_db / 20.0)
    restored = librosa.istft(
        boosted * np.exp(1j * phase), hop_length=hop, length=signal.size, window="hann"
    )
    return AudioClip(samples=np.asarray(restored, dtype=np.float32), sample_rate=clip.sample_rate)


def match_timbre(
    clip: AudioClip,
    target: np.ndarray,
    *,
    strength: float = 1.0,
    bands: int = TIMBRE_BANDS,
) -> AudioClip:
    """Ecualiza el espectro medio del clip hacia ``target`` (vector de timbre).

    Args:
        clip: Audio a ecualizar.
        target: Vector LTAS del perfil de voz (misma longitud que ``bands``).
        strength: 0 = sin cambio, 1 = igualar del todo el vector del perfil.

    Returns:
        El clip con la envolvente media aproximada a la del perfil.
    """
    import librosa

    if strength <= 0.0 or target.size != bands or clip.frames == 0:
        return clip

    signal = clip.mono.astype(np.float32)
    nyquist = clip.sample_rate / 2.0
    n_fft = 2048 if clip.sample_rate > 24_000 else 1024
    hop = n_fft // 4

    spectrum = librosa.stft(signal, n_fft=n_fft, hop_length=hop, window="hann", center=True)
    magnitude, phase = np.abs(spectrum), np.angle(spectrum)
    if magnitude.size == 0:
        return clip

    current = _band_levels(magnitude, clip.sample_rate, n_fft=n_fft, bands=bands, fmax=nyquist)
    gains_db = np.clip((target - current) * float(np.clip(strength, 0.0, 1.0)), -9.0, 9.0)

    centers = _band_centers(clip.sample_rate, n_fft=n_fft, bands=bands, fmax=nyquist)
    bin_hz = np.linspace(0.0, nyquist, magnitude.shape[0])
    bin_gain_db = np.interp(bin_hz, centers, gains_db)
    boosted = magnitude * np.power(10.0, bin_gain_db[:, np.newaxis] / 20.0)

    restored = librosa.istft(
        boosted * np.exp(1j * phase), hop_length=hop, length=signal.size, window="hann"
    )
    return AudioClip(samples=np.asarray(restored, dtype=np.float32), sample_rate=clip.sample_rate)


# ----------------------------------------------------------------------
# Helpers internos
# ----------------------------------------------------------------------
def _cepstral_envelope(magnitude: np.ndarray, n_fft: int, *, lifter: int = 48) -> np.ndarray:
    """Envolvente espectral suave (log) mediante liftering del cepstrum real.

    Quedarse con las primeras ``lifter`` muestras del cepstrum equivale a un
    suavizado paso bajo sobre el log-espectro: borra el rizado de los armónicos y
    deja la forma del tracto vocal, que es justo lo que queremos mover.
    """
    log_magnitude = np.log(np.maximum(magnitude, 1e-8))
    cepstrum = np.fft.irfft(log_magnitude, n=n_fft, axis=0)
    cepstrum[lifter : n_fft - lifter + 1, :] = 0.0
    return np.fft.rfft(cepstrum, axis=0).real


def _band_levels(
    magnitude: np.ndarray, sample_rate: int, *, n_fft: int, bands: int, fmax: float
) -> np.ndarray:
    """Nivel medio por banda mel (dB) de un espectrograma de magnitud."""
    import librosa

    filters = librosa.filters.mel(
        sr=sample_rate, n_fft=n_fft, n_mels=bands, fmin=TIMBRE_FMIN, fmax=fmax
    )
    power = np.mean(np.square(magnitude), axis=1)
    levels = 10.0 * np.log10(np.maximum(filters @ power, 1e-12))
    return (levels - float(np.mean(levels))).astype(np.float32)


def _band_centers(sample_rate: int, *, n_fft: int, bands: int, fmax: float) -> np.ndarray:
    """Frecuencia central (Hz) de cada banda mel, para interpolar la ganancia."""
    import librosa

    filters = librosa.filters.mel(
        sr=sample_rate, n_fft=n_fft, n_mels=bands, fmin=TIMBRE_FMIN, fmax=fmax
    )
    bin_hz = np.linspace(0.0, sample_rate / 2.0, filters.shape[1])
    weights = filters.sum(axis=1)
    return (filters @ bin_hz) / np.maximum(weights, 1e-9)


def _align_mask(mask: np.ndarray, target_length: int) -> np.ndarray:
    """Ajusta una máscara booleana a la longitud de tramas del STFT."""
    if mask.size == target_length:
        return mask.astype(bool)
    indices = np.linspace(0, mask.size - 1, target_length).astype(int)
    return mask[indices].astype(bool)
