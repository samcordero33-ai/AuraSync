"""Motor de separación de pistas de audio (Demucs).

Responsabilidades del módulo:

1. **Normalizar** cualquier entrada (MP4, MKV, MP3, M4A...) a un WAV canónico de
   44.1 kHz estéreo PCM, que es el formato que espera Demucs. De esto se encarga
   FFmpeg, mucho más rápido y tolerante que los decodificadores de Python.
2. **Separar** la mezcla en ``vocals`` e ``instrumental`` usando Demucs.
3. **Persistir** los resultados como WAV sin pérdida dentro del directorio del job.

El import de ``torch``/``demucs`` es diferido: así el backend arranca (y los tests
corren) sin necesidad de descargar ~2 GB de dependencias. El modelo se instancia
una sola vez por proceso y se reutiliza entre peticiones, porque cargarlo tarda
varios segundos y consume RAM de forma significativa.
"""

from __future__ import annotations

import importlib.util
import logging
import shutil
import subprocess
import sys
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path

from ..core.config import Settings
from ..core.exceptions import AudioProcessingError, EngineUnavailableError

logger = logging.getLogger(__name__)

VOCALS = "vocals"
INSTRUMENTAL = "instrumental"

#: Formato canónico de trabajo: Demucs está entrenado a 44.1 kHz estéreo.
TARGET_SAMPLE_RATE = 44_100
TARGET_CHANNELS = 2


@dataclass(frozen=True, slots=True)
class Stem:
    """Una pista generada por el motor."""

    name: str
    path: Path
    size_bytes: int


@dataclass(frozen=True, slots=True)
class SeparationResult:
    """Resultado completo de una separación."""

    job_id: str
    source_path: Path
    model_name: str
    device: str
    sample_rate: int
    duration_seconds: float
    processing_seconds: float
    stems: tuple[Stem, ...]

    def stem(self, name: str) -> Stem | None:
        """Devuelve una pista por nombre (``vocals`` / ``instrumental``)."""
        return next((stem for stem in self.stems if stem.name == name), None)

    @property
    def realtime_factor(self) -> float:
        """Relación tiempo de proceso / duración del audio (< 1 es más rápido que real)."""
        if self.duration_seconds <= 0:
            return 0.0
        return round(self.processing_seconds / self.duration_seconds, 3)


class AudioProcessor:
    """Servicio de separación de fuentes musicales."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.Lock()
        self._separators: dict[tuple[str, str, int], object] = {}

    # ------------------------------------------------------------------
    # Capacidades del motor
    # ------------------------------------------------------------------
    def engine_ready(self) -> bool:
        """Indica si el motor configurado puede ejecutar separaciones reales."""
        if self._settings.engine == "mock":
            return True
        return self._has_module("demucs") and self._has_module("torch")

    def describe(self) -> dict[str, object]:
        """Metadatos del motor para el endpoint de salud."""
        return {
            "engine": self._settings.engine,
            "model": self._settings.demucs_model,
            "device": self._resolve_device(self._settings.demucs_device),
            "ready": self.engine_ready(),
            "ffmpeg": shutil.which("ffmpeg") is not None,
            "ffprobe": shutil.which("ffprobe") is not None,
        }

    # ------------------------------------------------------------------
    # API principal
    # ------------------------------------------------------------------
    def separate(
        self,
        source_path: Path,
        *,
        work_dir: Path,
        stems_dir: Path,
        job_id: str = "",
        model_name: str | None = None,
        shifts: int | None = None,
        device: str | None = None,
    ) -> SeparationResult:
        """Separa ``source_path`` en voces e instrumental.

        Args:
            source_path: Archivo original (audio o vídeo).
            work_dir: Directorio de trabajo para el WAV normalizado.
            stems_dir: Directorio donde se escriben ``vocals.wav`` e ``instrumental.wav``.
            job_id: Identificador del trabajo (solo para trazabilidad).
            model_name: Modelo Demucs; por defecto el de la configuración.
            shifts: Nº de desplazamientos aleatorios (más = mejor calidad, más lento).
            device: ``cpu``, ``cuda``, ``mps`` o ``auto``.

        Returns:
            El resultado con las rutas de las pistas generadas.

        Raises:
            AudioProcessingError: Si FFmpeg o Demucs fallan.
            EngineUnavailableError: Si el motor no está instalado.
        """
        if not source_path.is_file():
            raise AudioProcessingError(f"No se encontró el archivo de origen: {source_path.name}")

        model = model_name or self._settings.demucs_model
        shifts = self._settings.demucs_shifts if shifts is None else max(1, shifts)
        resolved_device = self._resolve_device(device or self._settings.demucs_device)

        work_dir.mkdir(parents=True, exist_ok=True)
        stems_dir.mkdir(parents=True, exist_ok=True)

        started = time.perf_counter()
        logger.info(
            "inicio separación job=%s model=%s device=%s source=%s",
            job_id,
            model,
            resolved_device,
            source_path.name,
        )

        if self._settings.engine == "mock":
            stems = self._separate_mock(source_path, stems_dir)
            sample_rate = TARGET_SAMPLE_RATE
            duration = self.probe_duration(source_path) or 0.0
        else:
            if not self.engine_ready():
                raise EngineUnavailableError(
                    "Demucs/torch no están instalados. Instala 'requirements.txt' "
                    "o ejecuta con AURASYNC_ENGINE=mock para pruebas.",
                )
            wav_path = self._normalize_to_wav(source_path, work_dir)
            duration = self.probe_duration(wav_path) or 0.0
            stems = self._separate_demucs(
                wav_path,
                stems_dir,
                model_name=model,
                shifts=shifts,
                device=resolved_device,
            )
            sample_rate = TARGET_SAMPLE_RATE

        elapsed = time.perf_counter() - started
        logger.info(
            "separación completada job=%s en %.2fs (audio=%.1fs, stems=%s)",
            job_id,
            elapsed,
            duration,
            [stem.name for stem in stems],
        )

        return SeparationResult(
            job_id=job_id,
            source_path=source_path,
            model_name=model,
            device=resolved_device,
            sample_rate=sample_rate,
            duration_seconds=round(duration, 2),
            processing_seconds=round(elapsed, 2),
            stems=tuple(stems),
        )

    # ------------------------------------------------------------------
    # Backend Demucs
    # ------------------------------------------------------------------
    def _separate_demucs(
        self,
        wav_path: Path,
        stems_dir: Path,
        *,
        model_name: str,
        shifts: int,
        device: str,
    ) -> list[Stem]:
        """Ejecuta Demucs vía API Python; si no está disponible, vía CLI."""
        try:
            return self._separate_with_api(
                wav_path, stems_dir, model_name=model_name, shifts=shifts, device=device
            )
        except ImportError:
            logger.warning("demucs.api no disponible; se usa la CLI de Demucs")
            return self._separate_with_cli(
                wav_path, stems_dir, model_name=model_name, shifts=shifts, device=device
            )

    def _separate_with_api(
        self,
        wav_path: Path,
        stems_dir: Path,
        *,
        model_name: str,
        shifts: int,
        device: str,
    ) -> list[Stem]:
        """Separación en proceso usando ``demucs.api`` (recomendado)."""
        import torch
        from demucs.api import save_audio

        separator = self._get_separator(model_name, device, shifts)
        _, separated = separator.separate_audio_file(str(wav_path))  # type: ignore[attr-defined]

        if VOCALS not in separated:
            raise AudioProcessingError(
                f"El modelo '{model_name}' no devolvió la pista de voces.",
                details={"available_stems": sorted(separated)},
            )

        vocals = separated[VOCALS]
        others = [tensor for name, tensor in separated.items() if name != VOCALS]
        if others:
            # El "instrumental" es la mezcla del resto de fuentes (batería+bajo+otros),
            # recortada para evitar clipping al sumar.
            instrumental = torch.stack(others, dim=0).sum(dim=0).clamp(-1.0, 1.0)
        else:
            instrumental = torch.zeros_like(vocals)

        stems: list[Stem] = []
        for name, tensor in ((VOCALS, vocals), (INSTRUMENTAL, instrumental)):
            target = stems_dir / f"{name}.wav"
            save_audio(
                tensor,
                str(target),
                samplerate=getattr(separator, "samplerate", TARGET_SAMPLE_RATE),
            )
            stems.append(Stem(name=name, path=target, size_bytes=target.stat().st_size))
        return stems

    def _separate_with_cli(
        self,
        wav_path: Path,
        stems_dir: Path,
        *,
        model_name: str,
        shifts: int,
        device: str,
    ) -> list[Stem]:
        """Fallback: invoca ``python -m demucs.separate`` como subproceso."""
        raw_dir = stems_dir / "_demucs"
        command = [
            sys.executable,
            "-m",
            "demucs.separate",
            "--two-stems=vocals",
            "-n",
            model_name,
            "-o",
            str(raw_dir),
            "--shifts",
            str(shifts),
        ]
        if device and device != "auto":
            command += ["-d", device]
        command.append(str(wav_path))

        self._run(command, "Demucs")

        produced = raw_dir / model_name / wav_path.stem
        vocals_src = produced / f"{VOCALS}.wav"
        instrumental_src = produced / "no_vocals.wav"
        if not vocals_src.is_file() or not instrumental_src.is_file():
            raise AudioProcessingError(
                "Demucs no generó las pistas esperadas.",
                details={"expected_dir": str(produced)},
            )

        stems: list[Stem] = []
        for name, src in ((VOCALS, vocals_src), (INSTRUMENTAL, instrumental_src)):
            target = stems_dir / f"{name}.wav"
            shutil.move(str(src), target)
            stems.append(Stem(name=name, path=target, size_bytes=target.stat().st_size))

        shutil.rmtree(raw_dir, ignore_errors=True)
        return stems

    def _get_separator(self, model_name: str, device: str, shifts: int) -> object:
        """Devuelve (y cachea) el ``Separator`` de Demucs para esta configuración."""
        key = (model_name, device, shifts)
        with self._lock:
            if key not in self._separators:
                from demucs.api import Separator

                logger.info("cargando modelo Demucs %s en %s", model_name, device)
                self._separators[key] = Separator(
                    model=model_name,
                    device=device,
                    shifts=shifts,
                    overlap=self._settings.demucs_overlap,
                    jobs=self._settings.demucs_jobs,
                    segment=self._settings.demucs_segment,
                    progress=False,
                )
            return self._separators[key]

    # ------------------------------------------------------------------
    # Backend mock (CI / tests)
    # ------------------------------------------------------------------
    def _separate_mock(self, source_path: Path, stems_dir: Path) -> list[Stem]:
        """Genera pistas sintéticas sin cargar torch (solo para tests/CI).

        ``vocals.wav`` es una copia del audio original e ``instrumental.wav`` un
        silencio del mismo tamaño: suficiente para validar el flujo HTTP completo
        sin descargar modelos de cientos de MB.
        """
        vocals_path = stems_dir / f"{VOCALS}.wav"
        instrumental_path = stems_dir / f"{INSTRUMENTAL}.wav"

        if source_path.suffix.lower() == ".wav":
            with wave.open(str(source_path), "rb") as src:
                params = src.getparams()
                frames = src.readframes(params.nframes)
            with wave.open(str(vocals_path), "wb") as out:
                out.setparams(params)
                out.writeframes(frames)
            with wave.open(str(instrumental_path), "wb") as out:
                out.setparams(params)
                out.writeframes(b"\x00" * len(frames))
        else:  # entrada no-WAV en modo mock: se copia tal cual
            shutil.copyfile(source_path, vocals_path)
            shutil.copyfile(source_path, instrumental_path)

        return [
            Stem(name=VOCALS, path=vocals_path, size_bytes=vocals_path.stat().st_size),
            Stem(
                name=INSTRUMENTAL,
                path=instrumental_path,
                size_bytes=instrumental_path.stat().st_size,
            ),
        ]

    # ------------------------------------------------------------------
    # Utilidades de audio
    # ------------------------------------------------------------------
    def _normalize_to_wav(self, source_path: Path, work_dir: Path) -> Path:
        """Convierte cualquier audio/vídeo a WAV 44.1 kHz estéreo PCM 16 bits."""
        if shutil.which("ffmpeg") is None:
            raise EngineUnavailableError(
                "FFmpeg no está instalado: es necesario para decodificar el archivo de entrada."
            )

        target = work_dir / "normalized.wav"
        work_dir.mkdir(parents=True, exist_ok=True)
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source_path),
            "-vn",  # descarta el vídeo
            "-ac",
            str(TARGET_CHANNELS),
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            str(target),
        ]
        self._run(command, "FFmpeg")
        return target

    def probe_duration(self, path: Path) -> float | None:
        """Duración en segundos del archivo (``ffprobe``; ``wave`` como fallback)."""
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
                        str(path),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=True,
                )
                return float(completed.stdout.strip())
            except (subprocess.SubprocessError, ValueError):
                logger.debug("ffprobe no pudo leer la duración de %s", path.name)

        if path.suffix.lower() == ".wav":
            try:
                with wave.open(str(path), "rb") as handle:
                    return handle.getnframes() / float(handle.getframerate() or 1)
            except (wave.Error, OSError):
                return None
        return None

    @staticmethod
    def _run(command: list[str], label: str) -> None:
        """Ejecuta un subproceso y traduce sus fallos a ``AudioProcessingError``."""
        try:
            completed = subprocess.run(command, capture_output=True, text=True, timeout=3600)
        except (OSError, subprocess.SubprocessError) as exc:
            raise AudioProcessingError(f"{label} no pudo ejecutarse: {exc}") from exc

        if completed.returncode != 0:
            stderr = (completed.stderr or "").strip().splitlines()[-8:]
            raise AudioProcessingError(
                f"{label} falló con código {completed.returncode}.",
                details={"stderr": " | ".join(stderr)},
            )

    @staticmethod
    def _has_module(name: str) -> bool:
        try:
            return importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):  # pragma: no cover
            return False

    def _resolve_device(self, requested: str | None) -> str:
        """Traduce ``auto`` al mejor acelerador disponible.

        En modo ``mock`` no se importa torch: cargarlo solo para preguntar si hay
        CUDA cuesta ~450 MB de RSS, y este backend no lo usa para nada.
        """
        if requested and requested != "auto":
            return requested
        if self._settings.engine == "mock":
            return "cpu"
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            mps = getattr(torch.backends, "mps", None)
            if mps is not None and mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"
