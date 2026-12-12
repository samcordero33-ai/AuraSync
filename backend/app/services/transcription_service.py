"""Servicio de transcripción ultraprecisa con WhisperX.

Pipeline (idéntico al oficial de WhisperX):

1. **Carga** del audio a 16 kHz mono con ``whisperx.load_audio`` (usa FFmpeg).
2. **Transcripción** con un modelo Whisper vía faster-whisper/CTranslate2
   (``large-v3`` por defecto) + VAD para no alucinar en silencios.
3. **Alineación forzada** (phoneme-based, wav2vec2) para obtener el inicio y fin
   exacto de *cada palabra*. Sin este paso, Whisper solo da tiempos por segmento
   y el doblaje se desincroniza en cuanto hay pausas o palabras largas.
4. **Saneado** de las marcas: interpolación de tokens sin tiempo, recorte al
   segmento y monotonía estricta (``start[n] >= end[n-1]``).

Los modelos se cargan una sola vez por proceso (``large-v3`` ronda 3 GB en VRAM
y varios segundos de arranque) y se cachean por ``(modelo, dispositivo,
compute_type, idioma)``.
"""

from __future__ import annotations

import importlib.util
import logging
import threading
import time
import wave
from pathlib import Path

from ..core.config import Settings
from ..core.exceptions import EngineUnavailableError, TranscriptionError
from ..schemas.transcription import TranscriptionResponse, TranscriptSegment
from .timeline import distribute_words, normalize_word_timings

logger = logging.getLogger(__name__)

#: WhisperX remuestrea internamente todo el audio a 16 kHz mono float32.
WHISPER_SAMPLE_RATE = 16_000

#: Vocabulario del motor "mock" (inglés neutro, para ejercitar la traducción).
_MOCK_VOCAB: tuple[str, ...] = (
    "the",
    "final",
    "mix",
    "sounds",
    "clear",
    "but",
    "we",
    "need",
    "another",
    "take",
    "of",
    "the",
    "vocal",
    "line",
    "and",
    "then",
    "we",
    "can",
    "start",
    "dubbing",
)


class TranscriptionService:
    """Transcripción con marcas de tiempo a nivel de palabra."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.Lock()
        self._models: dict[tuple[str, str, str, str | None], object] = {}
        self._align_models: dict[tuple[str, str, str | None], tuple[object, dict]] = {}

    # ------------------------------------------------------------------
    # Capacidades
    # ------------------------------------------------------------------
    def engine_ready(self) -> bool:
        """Indica si el motor configurado puede transcribir de verdad."""
        if self._settings.transcription_engine == "mock":
            return True
        return self._has_module("whisperx")

    def describe(self) -> dict[str, object]:
        """Metadatos del motor para ``/health``."""
        device = self._resolve_device(self._settings.whisper_device)
        return {
            "engine": self._settings.transcription_engine,
            "model": self._settings.whisper_model,
            "device": device,
            "compute_type": self._resolve_compute_type(self._settings.whisper_compute_type, device),
            "align": self._settings.whisper_align,
            "ready": self.engine_ready(),
        }

    # ------------------------------------------------------------------
    # API principal
    # ------------------------------------------------------------------
    def transcribe(
        self,
        audio_path: Path,
        *,
        job_id: str | None = None,
        language: str | None = None,
        model_name: str | None = None,
        align: bool | None = None,
        device: str | None = None,
        compute_type: str | None = None,
    ) -> TranscriptionResponse:
        """Transcribe ``audio_path`` y devuelve palabras con marcas en milisegundos.

        Args:
            audio_path: Pista vocal aislada (WAV de la Fase 1) o cualquier audio.
            job_id: Trabajo asociado, solo para trazabilidad y respuesta.
            language: Idioma de origen; ``None`` activa la autodetección.
            model_name: Modelo Whisper; por defecto el de la configuración.
            align: Forzar o desactivar la alineación fonética.
            device: ``cpu`` o ``cuda``; ``auto`` detecta GPU.
            compute_type: ``int8``, ``float16``, ``float32``…

        Raises:
            TranscriptionError: Si el audio no se puede leer o no contiene voz.
            EngineUnavailableError: Si WhisperX no está instalado.
        """
        if not audio_path.is_file():
            raise TranscriptionError(
                "No se encontró la pista de audio a transcribir.",
                details={"path": str(audio_path)},
            )

        resolved_device = self._resolve_device(device or self._settings.whisper_device)
        resolved_compute = self._resolve_compute_type(
            compute_type or self._settings.whisper_compute_type, resolved_device
        )
        model_name = model_name or self._settings.whisper_model
        should_align = self._settings.whisper_align if align is None else align

        started = time.perf_counter()
        logger.info(
            "inicio transcripción job=%s model=%s device=%s compute=%s source=%s",
            job_id or "-",
            model_name,
            resolved_device,
            resolved_compute,
            audio_path.name,
        )

        if self._settings.transcription_engine == "mock":
            segments, duration_ms, detected, probability, aligned = self._transcribe_mock(
                audio_path, language
            )
        else:
            segments, duration_ms, detected, probability, aligned = self._transcribe_whisperx(
                audio_path,
                language=language,
                model_name=model_name,
                align=should_align,
                device=resolved_device,
                compute_type=resolved_compute,
            )

        elapsed = time.perf_counter() - started
        words = [word for segment in segments for word in segment.words]
        logger.info(
            "transcripción completada job=%s en %.2fs (%d segmentos, %d palabras, idioma=%s, alineado=%s)",
            job_id or "-",
            elapsed,
            len(segments),
            len(words),
            detected,
            aligned,
        )

        return TranscriptionResponse(
            job_id=job_id,
            source_path=str(audio_path.resolve()),
            language=detected,
            language_probability=probability,
            duration_ms=duration_ms,
            model=model_name if self._settings.transcription_engine != "mock" else "mock",
            device=resolved_device,
            compute_type=resolved_compute,
            aligned=aligned,
            processing_seconds=round(elapsed, 2),
            segments=segments,
            words=words,
        )

    # ------------------------------------------------------------------
    # Backend WhisperX
    # ------------------------------------------------------------------
    def _transcribe_whisperx(
        self,
        audio_path: Path,
        *,
        language: str | None,
        model_name: str,
        align: bool,
        device: str,
        compute_type: str,
    ) -> tuple[list[TranscriptSegment], int, str, float | None, bool]:
        """Ejecuta el pipeline real de WhisperX (transcripción + alineación)."""
        whisperx = self._import_whisperx()

        audio = whisperx.load_audio(str(audio_path))
        duration_ms = int(len(audio) / WHISPER_SAMPLE_RATE * 1000)

        model = self._get_model(model_name, device, compute_type, language)
        try:
            raw = model.transcribe(  # type: ignore[attr-defined]
                audio,
                batch_size=self._settings.whisper_batch_size,
                language=language,
                print_progress=False,
            )
        except Exception as exc:
            raise TranscriptionError(f"Whisper falló al transcribir: {exc}") from exc

        detected = str(raw.get("language") or language or "und")
        probability = raw.get("language_probability")
        raw_segments = list(raw.get("segments") or [])
        if not raw_segments:
            raise TranscriptionError(
                "No se detectó voz en el audio. Verifica que la pista vocal no esté vacía.",
                details={"source": audio_path.name},
            )

        aligned = False
        if align:
            raw_segments, aligned = self._align(whisperx, raw_segments, audio, detected, device)

        return (
            self._build_segments(raw_segments),
            duration_ms,
            detected,
            float(probability) if probability is not None else None,
            aligned,
        )

    def _align(
        self,
        whisperx: object,
        raw_segments: list[dict],
        audio: object,
        language: str,
        device: str,
    ) -> tuple[list[dict], bool]:
        """Alineación forzada a nivel de palabra; degrada con elegancia si falla."""
        try:
            align_model, metadata = self._get_align_model(language, device)
            result = whisperx.align(  # type: ignore[attr-defined]
                raw_segments,
                align_model,
                metadata,
                audio,
                device,
                return_char_alignments=False,
                print_progress=False,
            )
            segments = list(result.get("segments") or [])
            has_timings = any(
                word.get("start") is not None
                for segment in segments
                for word in segment.get("words") or []
            )
            if not has_timings:
                logger.warning("la alineación no devolvió tiempos; se usan los del segmento")
                return raw_segments, False
            return segments, True
        except Exception as exc:
            logger.warning("alineación fonética fallida (%s); se interpolan los tiempos", exc)
            return raw_segments, False

    @staticmethod
    def _build_segments(raw_segments: list[dict]) -> list[TranscriptSegment]:
        """Convierte los segmentos crudos de WhisperX al esquema de la API."""
        segments: list[TranscriptSegment] = []
        for index, raw in enumerate(raw_segments):
            start_ms = round(float(raw.get("start") or 0.0) * 1000)
            end_ms = max(round(float(raw.get("end") or 0.0) * 1000), start_ms + 1)
            text = str(raw.get("text") or "").strip()

            words = normalize_word_timings(
                raw.get("words") or [],
                segment_start_ms=start_ms,
                segment_end_ms=end_ms,
            )
            if not words:  # sin palabras del alineador: reparto proporcional
                words = distribute_words(text, start_ms, end_ms)

            segments.append(
                TranscriptSegment(
                    id=index,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    text=text,
                    words=words,
                    speaker=raw.get("speaker"),
                )
            )
        return segments

    # ------------------------------------------------------------------
    # Backend mock (CI / tests)
    # ------------------------------------------------------------------
    def _transcribe_mock(
        self, audio_path: Path, language: str | None
    ) -> tuple[list[TranscriptSegment], int, str, float | None, bool]:
        """Transcripción sintética determinista (sin WhisperX ni torch)."""
        duration_ms = self._probe_duration_ms(audio_path)
        segments: list[TranscriptSegment] = []
        cursor = 0
        index = 0

        while cursor < duration_ms:
            end_ms = min(cursor + 3200, duration_ms)
            if end_ms - cursor < 300 and segments:
                break
            start = index * 6
            text = " ".join(_MOCK_VOCAB[(start + offset) % len(_MOCK_VOCAB)] for offset in range(6))
            segments.append(
                TranscriptSegment(
                    id=index,
                    start_ms=cursor,
                    end_ms=end_ms,
                    text=text,
                    words=distribute_words(text, cursor, end_ms),
                )
            )
            cursor = end_ms + 200  # pausa entre segmentos
            index += 1

        return segments, duration_ms, (language or "en"), 0.99, False

    # ------------------------------------------------------------------
    # Carga de modelos (cacheada)
    # ------------------------------------------------------------------
    def _get_model(
        self, model_name: str, device: str, compute_type: str, language: str | None
    ) -> object:
        """Devuelve (y cachea) el modelo Whisper cargado."""
        key = (model_name, device, compute_type, language)
        with self._lock:
            if key not in self._models:
                whisperx = self._import_whisperx()
                logger.info("cargando WhisperX %s en %s (%s)", model_name, device, compute_type)
                self._models[key] = whisperx.load_model(
                    model_name,
                    device,
                    compute_type=compute_type,
                    language=language,
                )
            return self._models[key]

    def _get_align_model(self, language: str, device: str) -> tuple[object, dict]:
        """Devuelve (y cachea) el modelo de alineación wav2vec2 del idioma."""
        key = (language, device, self._settings.whisper_align_model)
        with self._lock:
            if key not in self._align_models:
                whisperx = self._import_whisperx()
                logger.info("cargando modelo de alineación para '%s' en %s", language, device)
                self._align_models[key] = whisperx.load_align_model(
                    language_code=language,
                    device=device,
                    model_name=self._settings.whisper_align_model,
                )
            return self._align_models[key]

    # ------------------------------------------------------------------
    # Utilidades
    # ------------------------------------------------------------------
    def _probe_duration_ms(self, path: Path) -> int:
        """Duración del archivo en ms (``wave`` para WAV; 3 s como último recurso)."""
        if path.suffix.lower() == ".wav":
            try:
                with wave.open(str(path), "rb") as handle:
                    return int(handle.getnframes() / float(handle.getframerate() or 1) * 1000)
            except (wave.Error, OSError):
                pass
        try:
            import subprocess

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
            return int(float(completed.stdout.strip()) * 1000)
        except Exception:
            logger.debug("no se pudo medir la duración de %s", path.name)
            return 3000

    @staticmethod
    def _import_whisperx() -> object:
        """Importa WhisperX de forma diferida con un error de dominio claro."""
        try:
            import whisperx
        except ImportError as exc:
            raise EngineUnavailableError(
                "WhisperX no está instalado. Ejecuta 'pip install -r requirements.txt' "
                "o usa AURASYNC_TRANSCRIPTION_ENGINE=mock para pruebas.",
            ) from exc
        return whisperx

    @staticmethod
    def _has_module(name: str) -> bool:
        try:
            return importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):  # pragma: no cover
            return False

    def _resolve_device(self, requested: str | None) -> str:
        """WhisperX/CTranslate2 solo soporta ``cpu`` y ``cuda``.

        Con el motor ``mock`` se responde ``cpu`` sin importar torch: cargarlo
        para preguntar por CUDA cuesta ~450 MB y no se usa para nada.
        """
        device = requested or self._settings.whisper_device
        if device and device != "auto":
            if device == "mps":  # no soportado por CTranslate2
                logger.warning("'mps' no está soportado por WhisperX; se usa CPU")
                return "cpu"
            return device
        if self._settings.transcription_engine == "mock":
            return "cpu"
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
        return "cpu"

    @staticmethod
    def _resolve_compute_type(requested: str | None, device: str) -> str:
        """Elige una precisión razonable: fp16 en GPU, int8 en CPU."""
        if requested and requested != "auto":
            return requested
        return "float16" if device == "cuda" else "int8"
