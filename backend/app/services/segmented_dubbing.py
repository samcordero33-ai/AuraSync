"""Doblaje completo procesando el audio por bloques, con memoria acotada.

El problema que resuelve: las etapas (Demucs, WhisperX, conversión, mezcla)
trabajan sobre arrays de NumPy del archivo **entero**. Una entrevista de 40
minutos son ~400 MB de muestras en float32 y, sumado a los pesos de los modelos,
tumba cualquier contenedor de 512 MB con un 502.

La solución es la misma que aplica un editor de vídeo: cortar en bloques de
30–45 s (respetando los silencios), procesar **uno cada vez** y soltar la memoria
antes del siguiente. El pico de RAM pasa a depender de la duración del bloque
(≈16 MB por minuto de audio estéreo en float32), no del archivo.

Ciclo de vida de un trabajo::

    <job>/segments/seg_0001/input.wav      corte del bloque
    <job>/segments/seg_0001/stems/         vocals.wav + instrumental.wav
    <job>/segments/seg_0001/converted/     voz convertida
    <job>/segments/seg_0001/mixes/         máster del bloque
    <job>/segments/masters/seg_0001.wav    copia que sobrevive a la limpieza
    <job>/mixes/final_mix.wav              unión final (misma ruta que la Fase 3)

Tras cada bloque se borra su carpeta, se hace ``gc.collect()`` y se liberan las
referencias a los objetos del pipeline. Los cortes se hacen **de uno en uno** a
propósito: así el disco ocupado es el de un bloque, no el del audio decodificado
completo (una hora en WAV de 16 bits son ~600 MB).
"""

from __future__ import annotations

import gc
import logging
import resource
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from ..core.config import Settings
from ..core.exceptions import AudioProcessingError, PayloadTooLargeError
from ..schemas.pipeline import DubbingResult, SegmentReport
from .audio_mixer_service import BED_SILENCE_DBFS, AudioMixerService, MixParams
from .audio_processor import AudioProcessor
from .background_jobs import ProgressCallback
from .segmentation import (
    MediaInfo,
    Segment,
    concat_wavs,
    detect_silences,
    plan_segments,
    probe_media,
    split_segments,
)
from .transcription_service import TranscriptionService
from .translation_service import TranslationService
from .voice_conversion_service import (
    ConversionParams,
    VoiceConversionService,
    merge_segments_from_transcript,
)
from .voice_models import VoiceProfile, VoiceRegistry

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SegmentPlan:
    """Plan de troceado calculado antes de encolar el trabajo."""

    media: MediaInfo
    segments: list[Segment]
    silence_count: int

    @property
    def total(self) -> int:
        return len(self.segments)


class SegmentedDubbingService:
    """Orquesta separación → transcripción → traducción → voz → mezcla por bloque."""

    def __init__(
        self,
        settings: Settings,
        processor: AudioProcessor,
        transcription: TranscriptionService,
        translation: TranslationService,
        voices: VoiceRegistry,
        conversion: VoiceConversionService,
        mixer: AudioMixerService,
    ) -> None:
        self._settings = settings
        self._processor = processor
        self._transcription = transcription
        self._translation = translation
        self._voices = voices
        self._conversion = conversion
        self._mixer = mixer

    # ------------------------------------------------------------------
    # Planificación
    # ------------------------------------------------------------------
    def plan(self, source_path: Path) -> SegmentPlan:
        """Mide el archivo y decide dónde cortar.

        Solo abre el archivo con ``ffprobe``/``ffmpeg``: no carga muestras.
        """
        started = time.perf_counter()
        media = probe_media(source_path)
        max_seconds = self._settings.pipeline_max_media_seconds
        if media.duration_seconds > max_seconds:
            raise PayloadTooLargeError(
                f"El audio dura {media.duration_seconds / 60:.1f} min y el límite es "
                f"{max_seconds / 60:.0f} min. Divide el archivo o sube "
                "AURASYNC_PIPELINE_MAX_MEDIA_SECONDS.",
                details={
                    "duration_seconds": round(media.duration_seconds, 2),
                    "max_media_seconds": max_seconds,
                },
            )

        silences = detect_silences(
            source_path,
            noise_db=self._settings.pipeline_silence_db,
            min_silence_seconds=self._settings.pipeline_silence_min_ms / 1000,
        )
        segments = plan_segments(
            media.duration_seconds,
            silences,
            target_seconds=self._settings.pipeline_segment_seconds,
            min_seconds=self._settings.pipeline_segment_min_seconds,
            max_seconds=self._settings.pipeline_segment_max_seconds,
        )
        if not segments:
            raise AudioProcessingError("El archivo no contiene audio procesable.")
        if len(segments) > self._settings.pipeline_max_segments:
            raise PayloadTooLargeError(
                f"El audio se dividiría en {len(segments)} bloques y el máximo es "
                f"{self._settings.pipeline_max_segments}.",
                details={"segments": len(segments)},
            )

        logger.info(
            "plan de segmentación: %.1fs en %d bloques (objetivo %.0fs, %d silencios) en %.2fs",
            media.duration_seconds,
            len(segments),
            self._settings.pipeline_segment_seconds,
            len(silences),
            time.perf_counter() - started,
        )
        return SegmentPlan(media=media, segments=segments, silence_count=len(silences))

    # ------------------------------------------------------------------
    # Ejecución
    # ------------------------------------------------------------------
    def run(
        self,
        job_id: str,
        source_path: Path,
        *,
        job_dir: Path,
        voice_id: str,
        target_language: str,
        progress: ProgressCallback,
        plan: SegmentPlan | None = None,
        keep_segments: bool | None = None,
    ) -> DubbingResult:
        """Procesa el archivo por bloques y devuelve el resultado final.

        Args:
            job_id: Trabajo al que pertenecen los archivos.
            source_path: Archivo original (audio o vídeo) en ``input/``.
            job_dir: Raíz del trabajo (``<data_dir>/<job_id>``).
            voice_id: Perfil del catálogo; se valida antes de empezar.
            target_language: Idioma destino de la traducción.
            progress: ``callable(percent, stage)`` del worker.
            plan: Plan ya calculado por el endpoint; si falta, se calcula aquí.
            keep_segments: Conserva las carpetas de cada bloque (depuración).

        Raises:
            VoiceNotFoundError: El perfil no existe.
            AudioProcessingError: Falló un bloque o la unión final.
        """
        started = time.perf_counter()
        plan = plan or self.plan(source_path)
        voice = self._voices.get(voice_id)
        keep = self._settings.pipeline_keep_segments if keep_segments is None else keep_segments

        segments_root = job_dir / "segments"
        masters_root = segments_root / "masters"
        masters_root.mkdir(parents=True, exist_ok=True)

        total = plan.total
        reports: list[SegmentReport] = []
        warnings: list[str] = []
        master_path = job_dir / "mixes" / "final_mix.wav"
        conversion_params = self._conversion_params()
        progress(3, f"planificado · {total} segmentos")

        try:
            for position, segment in enumerate(plan.segments, start=1):
                report = self._run_segment(
                    job_id=job_id,
                    position=position,
                    total=total,
                    segment=segment,
                    source_path=source_path,
                    segments_root=segments_root,
                    masters_root=masters_root,
                    voice=voice,
                    target_language=target_language,
                    progress=progress,
                    warnings=warnings,
                    keep=keep,
                    conversion_params=conversion_params,
                )
                reports.append(report)
                progress(
                    5 + int(90 * position / total),
                    f"segmento {position}/{total} · completado",
                )

            progress(96, f"uniendo {total} segmentos")
            concat_wavs(
                [masters_root / f"seg_{report.index:04d}.wav" for report in reports],
                master_path,
                sample_rate=self._settings.mix_sample_rate,
                channels=2,
            )
            progress(99, "limpiando temporales")
        finally:
            self._cleanup(segments_root, keep=keep)
            gc.collect()

        elapsed = time.perf_counter() - started
        duration_ms = round(plan.media.duration_seconds * 1000)
        result = DubbingResult(
            job_id=job_id,
            output_path=str(master_path.resolve()),
            download_url=f"{self._settings.api_v1_prefix}/audio/jobs/{job_id}/mix",
            duration_ms=duration_ms,
            segments_total=total,
            segments_processed=len(reports),
            segment_seconds=self._settings.pipeline_segment_seconds,
            voice_id=voice.voice_id,
            target_language=target_language,
            engines=self._engines(voice),
            processing_seconds=round(elapsed, 2),
            realtime_factor=round(elapsed / plan.media.duration_seconds, 3)
            if plan.media.duration_seconds
            else 0.0,
            peak_memory_mb=round(_peak_rss_mb(), 1),
            segments=reports,
            warnings=warnings,
        )
        logger.info(
            "doblaje job=%s segmentos=%d duración=%.1fs proceso=%.1fs rt=%.3f pico=%.0fMB",
            job_id,
            total,
            plan.media.duration_seconds,
            elapsed,
            result.realtime_factor,
            result.peak_memory_mb or 0,
        )
        return result

    # ------------------------------------------------------------------
    # Un bloque
    # ------------------------------------------------------------------
    def _run_segment(
        self,
        *,
        job_id: str,
        position: int,
        total: int,
        segment: Segment,
        source_path: Path,
        segments_root: Path,
        masters_root: Path,
        voice: VoiceProfile,
        target_language: str,
        progress: ProgressCallback,
        warnings: list[str],
        keep: bool,
        conversion_params: ConversionParams,
    ) -> SegmentReport:
        """Procesa un bloque completo y deja su máster en ``masters/``."""
        label = f"segmento {position}/{total}"
        segment_dir = segments_root / f"seg_{position:04d}"
        started = time.perf_counter()
        stage = "cortando"

        try:
            progress(5 + int(90 * (position - 1) / total), f"{label} · cortando")
            cut_path = split_segments(
                source_path,
                [Segment(index=position, start=segment.start, end=segment.end)],
                segment_dir,
                prefix="input",
            )[0]

            stage = "separando"
            progress(5 + int(90 * (position - 1) / total), f"{label} · separando")
            separation = self._processor.separate(
                cut_path,
                work_dir=segment_dir / "work",
                stems_dir=segment_dir / "stems",
                job_id=f"{job_id}-{position:04d}",
            )
            vocals = separation.stem("vocals")
            instrumental = separation.stem("instrumental")
            if vocals is None or instrumental is None:
                raise AudioProcessingError(
                    "La separación no devolvió voz e instrumental.",
                    details={"segment": position},
                )

            stage = "transcribiendo"
            progress(5 + int(90 * (position - 1) / total), f"{label} · transcribiendo")
            transcript = self._transcription.transcribe(
                vocals.path, job_id=f"{job_id}-{position:04d}"
            )

            stage = "traduciendo"
            progress(5 + int(90 * (position - 1) / total), f"{label} · traduciendo")
            translation = self._translation.translate(transcript, target_language=target_language)

            stage = "convirtiendo"
            progress(5 + int(90 * (position - 1) / total), f"{label} · convirtiendo")
            conversion = self._conversion.convert(
                vocals.path,
                voice=voice,
                output_path=segment_dir / "converted" / "vocals_converted.wav",
                params=conversion_params,
                segments=merge_segments_from_transcript(translation.model_dump(mode="json")),
                job_id=f"{job_id}-{position:04d}",
            )

            stage = "mezclando"
            progress(5 + int(90 * (position - 1) / total), f"{label} · mezclando")
            mix = self._mixer.mix(
                conversion.output_path,
                instrumental.path,
                segment_dir / "mixes" / "final_mix.wav",
                params=self._mix_params(position=position, total=total),
                job_id=f"{job_id}-{position:04d}",
            )

            master = masters_root / f"seg_{position:04d}.wav"
            shutil.copy2(mix.output_path, master)
            warnings.extend(f"{label}: {warning}" for warning in mix.warnings)
            if mix.instrumental.rms_dbfs < BED_SILENCE_DBFS:
                warnings.append(
                    f"{label}: el fondo llegó en silencio ({mix.instrumental.rms_dbfs:.0f} dBFS); "
                    "el doblaje sonará sin música ni efectos."
                )

            elapsed = time.perf_counter() - started
            logger.info(
                "%s ok (%.1f-%.1fs, %d palabras, %.1f LUFS, %.2fs)",
                label,
                segment.start,
                segment.end,
                len(transcript.words),
                mix.lufs,
                elapsed,
            )
            return SegmentReport(
                index=position,
                start_seconds=round(segment.start, 3),
                end_seconds=round(segment.end, 3),
                duration_ms=mix.duration_ms,
                lufs=mix.lufs,
                peak_dbfs=mix.peak_dbfs,
                processing_seconds=round(elapsed, 2),
                words=len(transcript.words),
            )
        except Exception as exc:  # se reetiqueta con el bloque exacto
            logger.exception("falló %s en la etapa '%s'", label, stage)
            if isinstance(exc, AudioProcessingError):
                raise
            message = getattr(exc, "message", None) or str(exc) or exc.__class__.__name__
            raise AudioProcessingError(
                f"Falló el {label} en la etapa '{stage}': {message}",
                details={
                    "segment": position,
                    "segments_total": total,
                    "stage": stage,
                    "start_seconds": round(segment.start, 3),
                    "end_seconds": round(segment.end, 3),
                },
            ) from exc
        finally:
            # Liberar el bloque antes de medir nada más: sin esto el pico de RAM
            # lo marca el segmento más pesado acumulado, no el actual.
            if keep:
                logger.info("%s conservado en %s (depuración)", label, segment_dir)
            else:
                shutil.rmtree(segment_dir, ignore_errors=True)
            gc.collect()

    # ------------------------------------------------------------------
    # Utilidades
    # ------------------------------------------------------------------
    def _conversion_params(self) -> ConversionParams:
        """Parámetros de conversión con un extractor de F0 proporcionado al motor.

        Con los backends ``dsp`` y ``mock`` la curva de F0 se usa para desplazar
        tono y formantes, no para alimentar una red: el extractor neuronal
        (CREPE/RMVPE) no aporta calidad y sí cuesta caro. Medido en este equipo,
        40 s de audio con CREPE son **93 s y 2,19 GB de pico**; con el
        autocorrelador DSP, 0,8 s y 83 MB. Por eso en modo segmentado se degrada
        a ``dsp`` salvo que el motor sea RVC o se pida otro método a mano.
        """
        settings = self._settings
        engine = str(self._conversion.describe().get("engine", "dsp"))
        requested = settings.pipeline_f0_method
        method = requested if requested != "auto" else ("auto" if engine == "rvc" else "dsp")
        if engine != "rvc" and method not in {"dsp"}:
            logger.info("motor %s con F0 '%s': se respeta la petición explícita", engine, method)
        return ConversionParams(
            pitch_shift=0.0,
            index_rate=settings.rvc_index_rate,
            filter_radius=settings.rvc_filter_radius,
            rms_mix_rate=settings.rvc_rms_mix_rate,
            protect=settings.rvc_protect,
            f0_method=method,
        )

    def _mix_params(self, *, position: int = 1, total: int = 1) -> MixParams:
        """Parámetros de mezcla del bloque, tomados de la configuración del servidor.

        Los fundidos anti-clic se aplican **solo en los extremos del archivo**. Si
        cada bloque se fundiera a cero por su cuenta, la unión tendría un hueco de
        silencio cada 40 s: justo el fondo desapareciendo entre frases. El primer
        bloque entra con 10 ms y el último sale con 40 ms; los de en medio, sin
        fundido, para que la música siga continua en la costura.
        """
        settings = self._settings
        return MixParams(
            sample_rate=settings.mix_sample_rate,
            channels=2,
            vocal_gain_db=settings.mix_vocal_gain_db,
            instrumental_gain_db=settings.mix_instrumental_gain_db,
            ducking_db=settings.mix_ducking_db,
            ducking_attack_ms=settings.mix_ducking_attack_ms,
            ducking_release_ms=settings.mix_ducking_release_ms,
            ducking_max_db=settings.mix_ducking_max_db,
            ducking_engine=settings.mix_ducking_engine,
            target_lufs=settings.mix_target_lufs,
            ceiling_dbfs=settings.mix_ceiling_dbfs,
            vocal_highpass_hz=settings.mix_vocal_highpass_hz,
            presence_db=settings.mix_presence_db,
            air_db=settings.mix_air_db,
            deesser=settings.mix_deesser,
            instrumental_highpass_hz=settings.mix_instrumental_highpass_hz,
            fade_in_ms=10.0 if position == 1 else 0.0,
            fade_out_ms=40.0 if position == total else 0.0,
            output_format="wav",
        )

    def _engines(self, voice: VoiceProfile) -> dict[str, str]:
        """Motor realmente activo en cada etapa, para el resultado y los logs."""
        return {
            "separation": str(self._processor.describe().get("engine", "unknown")),
            "transcription": str(self._transcription.describe().get("engine", "unknown")),
            "translation": str(self._translation.describe().get("provider", "unknown")),
            "voice": str(self._conversion.describe().get("engine", "unknown")),
            "voice_id": voice.voice_id,
        }

    @staticmethod
    def _cleanup(segments_root: Path, *, keep: bool) -> None:
        """Borra los cortes y los másters intermedios (salvo en modo depuración)."""
        if keep:
            logger.info("segmentos conservados en %s", segments_root)
            return
        shutil.rmtree(segments_root, ignore_errors=True)
        logger.debug("temporales de segmentación borrados: %s", segments_root)


def _peak_rss_mb() -> float:
    """Pico de memoria residente del proceso (Linux: ``ru_maxrss`` en KiB)."""
    try:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except (AttributeError, OSError):  # pragma: no cover - plataformas sin rusage
        return 0.0


__all__ = ["SegmentPlan", "SegmentedDubbingService"]
