"""Troceado de audio en bloques procesables sin cargar el archivo en memoria.

Todo el trabajo pesado lo hace FFmpeg sobre **rutas de disco**: este módulo nunca
lee muestras en Python, así que la RAM necesaria para partir un vídeo de una hora
es la del propio proceso de FFmpeg (unos pocos MB), no la del archivo.

El flujo es:

1. ``probe_media`` — duración, frecuencia y canales con ``ffprobe``.
2. ``detect_silences`` — intervalos de silencio con el filtro ``silencedetect``.
3. ``plan_segments`` — cortes de 30–45 s que caen, cuando se puede, en mitad de
   un silencio para no partir una frase.
4. ``split_segments`` — un WAV por bloque en la carpeta temporal del trabajo.
5. ``concat_wavs`` — unión final con el demuxer *concat* de FFmpeg.

Las funciones puras (``parse_silences``, ``plan_segments``) se prueban sin FFmpeg.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from ..core.exceptions import AudioProcessingError

logger = logging.getLogger(__name__)

#: Silencios por debajo de este umbral se consideran ruido de fondo.
_SILENCE_START = re.compile(r"silence_start:\s*(-?\d+(?:\.\d+)?)")
_SILENCE_END = re.compile(r"silence_end:\s*(\d+(?:\.\d+)?)")

#: Un bloque final más corto que esto se pega al anterior en lugar de existir solo.
_MIN_TAIL_SECONDS = 1.0


@dataclass(frozen=True, slots=True)
class MediaInfo:
    """Metadatos mínimos para planificar el troceado."""

    duration_seconds: float
    sample_rate: int
    channels: int
    codec: str


@dataclass(frozen=True, slots=True)
class Silence:
    """Intervalo ``[start, end]`` sin voz (en segundos)."""

    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def midpoint(self) -> float:
        """Punto medio: el corte más seguro, deja aire a ambos lados."""
        return (self.start + self.end) / 2


@dataclass(frozen=True, slots=True)
class Segment:
    """Bloque de audio listo para procesarse de forma aislada."""

    index: int
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


# ----------------------------------------------------------------------
# Ejecución de FFmpeg
# ----------------------------------------------------------------------
def _binary(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise AudioProcessingError(
            f"'{name}' no está instalado en el servidor: no se puede segmentar el audio.",
            details={"missing_binary": name},
        )
    return path


def _run(command: list[str], *, timeout: float, what: str) -> subprocess.CompletedProcess[str]:
    """Ejecuta un binario externo con ``-nostdin`` ya incluido por el llamante."""
    logger.debug("%s: %s", what, " ".join(command))
    try:
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=True,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioProcessingError(
            f"{what} superó el tiempo máximo de {timeout:.0f} s.",
            details={"timeout_seconds": timeout},
        ) from exc
    except subprocess.CalledProcessError as exc:
        tail = (exc.stderr or "").strip().splitlines()[-3:]
        raise AudioProcessingError(
            f"{what} falló: {' / '.join(tail) or 'sin detalle'}",
            details={"returncode": exc.returncode},
        ) from exc


# ----------------------------------------------------------------------
# 1. Análisis
# ----------------------------------------------------------------------
def probe_media(path: Path, *, timeout: float = 60.0) -> MediaInfo:
    """Lee duración, frecuencia de muestreo y canales con ``ffprobe``.

    Raises:
        AudioProcessingError: Si el archivo no tiene pista de audio o no se puede
            leer la duración.
    """
    import json

    completed = _run(
        [
            _binary("ffprobe"),
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate,channels,codec_name",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        timeout=timeout,
        what=f"ffprobe ({path.name})",
    )

    try:
        payload = json.loads(completed.stdout or "{}")
    except ValueError as exc:
        raise AudioProcessingError("FFprobe devolvió una respuesta ilegible.") from exc

    streams = payload.get("streams") or []
    if not streams:
        raise AudioProcessingError(
            "El archivo no contiene ninguna pista de audio.",
            details={"file": path.name},
        )

    stream = streams[0]
    duration = _as_float((payload.get("format") or {}).get("duration"))
    if duration is None or duration <= 0:
        duration = _as_float(stream.get("duration"))
    if duration is None or duration <= 0:
        raise AudioProcessingError(
            "No se pudo determinar la duración del audio.",
            details={"file": path.name},
        )

    return MediaInfo(
        duration_seconds=duration,
        sample_rate=int(_as_float(stream.get("sample_rate")) or 44_100),
        channels=int(_as_float(stream.get("channels")) or 2),
        codec=str(stream.get("codec_name") or "unknown"),
    )


def detect_silences(
    path: Path,
    *,
    noise_db: float = -32.0,
    min_silence_seconds: float = 0.35,
    timeout: float = 900.0,
) -> list[Silence]:
    """Localiza los silencios del archivo con ``silencedetect``.

    Se remuestrea a 8 kHz antes de analizar: para detectar huecos de voz sobra y
    multiplica por cinco la velocidad en archivos largos.
    """
    completed = _run(
        [
            _binary("ffmpeg"),
            "-nostdin",
            "-hide_banner",
            "-nostats",
            "-loglevel",
            "info",
            "-i",
            str(path),
            "-vn",
            "-map",
            "0:a:0",
            "-af",
            f"aresample=8000,silencedetect=noise={noise_db}dB:d={min_silence_seconds}",
            "-f",
            "null",
            "-",
        ],
        timeout=timeout,
        what=f"silencedetect ({path.name})",
    )
    return parse_silences(completed.stderr or "", duration=None)


def parse_silences(stderr: str, *, duration: float | None = None) -> list[Silence]:
    """Convierte la salida de ``silencedetect`` en intervalos ordenados.

    Un ``silence_start`` sin ``silence_end`` significa que el archivo termina en
    silencio: se cierra con ``duration`` cuando se conoce.
    """
    silences: list[Silence] = []
    pending: float | None = None

    for line in stderr.splitlines():
        start_match = _SILENCE_START.search(line)
        if start_match:
            pending = float(start_match.group(1))
            continue
        end_match = _SILENCE_END.search(line)
        if end_match and pending is not None:
            end = float(end_match.group(1))
            if end > pending:
                silences.append(Silence(start=max(0.0, pending), end=end))
            pending = None

    if pending is not None and duration is not None and duration > pending:
        silences.append(Silence(start=max(0.0, pending), end=duration))

    silences.sort(key=lambda item: item.start)
    return silences


# ----------------------------------------------------------------------
# 2. Planificación de cortes
# ----------------------------------------------------------------------
def plan_segments(
    duration: float,
    silences: list[Silence] | None = None,
    *,
    target_seconds: float = 40.0,
    min_seconds: float = 20.0,
    max_seconds: float = 45.0,
) -> list[Segment]:
    """Divide ``duration`` en bloques de ``min..max`` segundos.

    Para cada bloque se busca un silencio cuyo punto medio caiga en la ventana
    ``[inicio+min, inicio+max]`` y se corta en el más cercano al objetivo; si no
    hay ninguno, se corta en seco al llegar al objetivo. Así se respeta el ritmo
    de la frase cuando el audio tiene pausas y no se depende de ellas cuando no
    las hay.
    """
    if duration <= 0:
        return []
    if not (0 < min_seconds <= target_seconds <= max_seconds):
        raise ValueError("Se requiere 0 < min_seconds <= target_seconds <= max_seconds")

    silences = silences or []
    segments: list[Segment] = []
    start = 0.0
    index = 1

    while duration - start > max_seconds:
        low = start + min_seconds
        high = min(start + max_seconds, duration)
        goal = start + target_seconds

        candidates = [item.midpoint for item in silences if low <= item.midpoint <= high]
        cut = min(candidates, key=lambda point: abs(point - goal)) if candidates else goal
        cut = min(max(cut, low), high)

        segments.append(Segment(index=index, start=start, end=cut))
        index += 1
        start = cut

    tail = duration - start
    if tail > 0:
        if segments and tail < _MIN_TAIL_SECONDS:
            previous = segments.pop()
            segments.append(Segment(index=previous.index, start=previous.start, end=duration))
        else:
            segments.append(Segment(index=index, start=start, end=duration))

    return segments


# ----------------------------------------------------------------------
# 3. Corte y 4. Unión
# ----------------------------------------------------------------------
def split_segments(
    source: Path,
    segments: list[Segment],
    output_dir: Path,
    *,
    prefix: str = "seg",
    timeout: float = 600.0,
) -> list[Path]:
    """Escribe un WAV por segmento en ``output_dir`` y devuelve las rutas en orden.

    Se usa ``-ss`` antes de ``-i`` (búsqueda rápida) y PCM de 16 bits: el corte
    queda en muestra exacta y las etapas siguientes ya trabajan sobre WAV.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = _binary("ffmpeg")
    paths: list[Path] = []

    for segment in segments:
        target = output_dir / f"{prefix}_{segment.index:04d}.wav"
        _run(
            [
                ffmpeg,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{segment.start:.3f}",
                "-t",
                f"{segment.duration:.3f}",
                "-i",
                str(source),
                "-vn",
                "-map",
                "0:a:0",
                "-c:a",
                "pcm_s16le",
                str(target),
            ],
            timeout=timeout,
            what=f"corte segmento {segment.index}/{len(segments)}",
        )
        if not target.is_file() or target.stat().st_size == 0:
            raise AudioProcessingError(
                f"El segmento {segment.index} quedó vacío al cortar el audio.",
                details={"segment": segment.index, "start": segment.start},
            )
        paths.append(target)

    logger.info("audio dividido en %d segmentos (%s)", len(paths), output_dir)
    return paths


def concat_wavs(
    inputs: list[Path],
    output: Path,
    *,
    sample_rate: int = 44_100,
    channels: int = 2,
    timeout: float = 900.0,
) -> Path:
    """Une los WAV en orden con el demuxer *concat*.

    Todos los bloques salen del mezclador con el mismo formato, pero se fuerza
    ``pcm_s24le`` a la frecuencia y canales indicados para que la unión no dependa
    de eso y para no acumular cuantización entre segmentos.
    """
    if not inputs:
        raise AudioProcessingError("No hay segmentos que unir.")
    output.parent.mkdir(parents=True, exist_ok=True)

    if len(inputs) == 1:
        shutil.copy2(inputs[0], output)
        logger.info("un solo segmento: %s copiado a %s", inputs[0].name, output.name)
        return output

    list_file = output.parent / "concat_list.txt"
    lines = ["ffconcat version 1.0"]
    for path in inputs:
        escaped = str(path.resolve()).replace("'", r"'\''")
        lines.append(f"file '{escaped}'")
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    try:
        _run(
            [
                _binary("ffmpeg"),
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_file),
                "-c:a",
                "pcm_s24le",
                "-ar",
                str(sample_rate),
                "-ac",
                str(channels),
                str(output),
            ],
            timeout=timeout,
            what="unión final",
        )
    finally:
        list_file.unlink(missing_ok=True)

    if not output.is_file() or output.stat().st_size == 0:
        raise AudioProcessingError("La unión final no generó ningún archivo.")
    return output


def _as_float(value: object) -> float | None:
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return None


__all__ = [
    "MediaInfo",
    "Segment",
    "Silence",
    "concat_wavs",
    "detect_silences",
    "parse_silences",
    "plan_segments",
    "probe_media",
    "split_segments",
]
