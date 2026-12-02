package com.aurasync.app.domain.pipeline

import com.aurasync.app.core.ApiError
import com.aurasync.app.core.ApiResult
import com.aurasync.app.data.repository.AuraSyncRepository
import com.aurasync.app.domain.model.DubbingOutcome
import com.aurasync.app.domain.model.MixOutcome
import com.aurasync.app.domain.model.PipelineStage
import com.aurasync.app.domain.model.StageState
import java.io.File
import kotlin.coroutines.cancellation.CancellationException
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch

/** Entrada del pipeline: todo lo que el usuario eligió en la pantalla. */
data class DubbingRequest(
    val file: File,
    val fileName: String,
    val mimeType: String,
    val voiceId: String,
    val voiceName: String,
    val targetLanguage: String = "es-419",
    val pitchShift: Double? = null,
    val engine: String = "auto",
    val sourceLanguage: String? = null,
)

/** Eventos que el pipeline emite para refrescar la UI etapa por etapa. */
sealed interface PipelineEvent {
    data class StageChanged(
        val stage: PipelineStage,
        val state: StageState,
        val detail: String? = null,
    ) : PipelineEvent

    data class UploadProgress(val percent: Int) : PipelineEvent

    /** El servidor ya asignó `job_id`: a partir de aquí el trabajo es consultable. */
    data class JobCreated(val jobId: String) : PipelineEvent

    data class ConversionProgress(val percent: Int, val serverStage: String) : PipelineEvent

    data class Warning(val message: String) : PipelineEvent
}

/**
 * Orquestador del doblaje completo.
 *
 * Encadena los endpoints del backend en el mismo orden que
 * `scripts/dubbing_pipeline.py`:
 * subida → separación → transcripción → traducción → conversión (asíncrona) → mezcla.
 *
 * Es Kotlin puro (sin Android) para poder testearlo con un repositorio falso.
 * La primera etapa que falla aborta el pipeline con el mensaje del servidor: no se
 * continúa con datos a medias ni se inventa un resultado.
 */
class DubbingPipeline(
    private val repository: AuraSyncRepository,
    private val conversionTimeoutMs: Long = DEFAULT_CONVERSION_TIMEOUT_MS,
) {

    suspend fun run(
        request: DubbingRequest,
        onEvent: suspend (PipelineEvent) -> Unit,
    ): ApiResult<DubbingOutcome> = try {
        ApiResult.Success(execute(request, onEvent))
    } catch (failure: StageFailure) {
        ApiResult.Failure(failure.error)
    } catch (cancellation: CancellationException) {
        throw cancellation
    } catch (throwable: Throwable) {
        ApiResult.Failure(ApiError.from(throwable))
    }

    private suspend fun execute(
        request: DubbingRequest,
        onEvent: suspend (PipelineEvent) -> Unit,
    ): DubbingOutcome = coroutineScope {
        // 1. Subida -------------------------------------------------------
        // OkHttp informa del progreso desde su propio hilo y con un callback no
        // suspendible; se canaliza para poder emitir eventos suspendibles sin
        // bloquear la escritura del socket.
        val uploadProgress = Channel<Int>(Channel.CONFLATED)
        val progressReporter = launch {
            for (percent in uploadProgress) onEvent(PipelineEvent.UploadProgress(percent))
        }
        val uploaded = try {
            step(
                stage = PipelineStage.UPLOAD,
                onEvent = onEvent,
                detailOf = { "%.1f MB en el servidor".format(it.sizeBytes / 1_048_576.0) },
            ) {
                repository.uploadAudio(
                    file = request.file,
                    fileName = request.fileName,
                    mimeType = request.mimeType,
                    onProgress = { uploadProgress.trySend(it) },
                )
            }
        } finally {
            uploadProgress.close()
            progressReporter.join()
        }
        val jobId = uploaded.jobId
        onEvent(PipelineEvent.JobCreated(jobId))

        // 2. Separación ---------------------------------------------------
        step(
            stage = PipelineStage.SEPARATE,
            onEvent = onEvent,
            detailOf = { "Voz e instrumental listos" },
        ) { repository.separate(jobId) }

        // 3. Transcripción ------------------------------------------------
        val transcript = step(
            stage = PipelineStage.TRANSCRIBE,
            onEvent = onEvent,
            detailOf = { "${it.segments.size} segmentos · ${it.language}" },
        ) { repository.transcribe(jobId, request.sourceLanguage) }

        // 4. Traducción ---------------------------------------------------
        step(
            stage = PipelineStage.TRANSLATE,
            onEvent = onEvent,
            detailOf = { "${it.segments} segmentos · ${it.provider ?: "auto"}" },
        ) { repository.translate(transcript, request.targetLanguage) }

        // 5. Conversión de voz (asíncrona en el servidor) -----------------
        onEvent(PipelineEvent.StageChanged(PipelineStage.CONVERT, StageState.RUNNING))
        val queuedJobId = when (
            val queued = repository.requestConversion(
                jobId = jobId,
                voiceId = request.voiceId,
                pitchShift = request.pitchShift,
                engine = request.engine,
            )
        ) {
            is ApiResult.Success -> queued.value
            is ApiResult.Failure -> fail(PipelineStage.CONVERT, queued.error, onEvent)
        }

        val conversion = when (
            val polled = repository.awaitConversion(
                jobId = queuedJobId,
                timeoutMs = conversionTimeoutMs,
                onUpdate = { percent, stage ->
                    onEvent(PipelineEvent.ConversionProgress(percent, stage))
                },
            )
        ) {
            is ApiResult.Success -> polled.value
            is ApiResult.Failure -> fail(PipelineStage.CONVERT, polled.error, onEvent)
        }

        for (warning in conversion.warnings) onEvent(PipelineEvent.Warning(warning))
        onEvent(
            PipelineEvent.StageChanged(
                PipelineStage.CONVERT,
                StageState.DONE,
                "${conversion.engine.uppercase()} · %+.1f st · desfase %.0f ms".format(
                    conversion.pitchSemitonesApplied,
                    conversion.maxOffsetErrorMs,
                ),
            ),
        )

        // 6. Mezcla y masterización ---------------------------------------
        val mix = step(
            stage = PipelineStage.MIX,
            onEvent = onEvent,
            detailOf = { mixDetail(it) },
        ) { repository.mix(jobId) }

        for (warning in mix.warnings) onEvent(PipelineEvent.Warning(warning))

        DubbingOutcome(
            jobId = jobId,
            mix = mix,
            conversion = conversion,
            warnings = conversion.warnings + mix.warnings,
        )
    }

    /** Marca la etapa como fallida y corta el pipeline. */
    private suspend fun fail(
        stage: PipelineStage,
        error: ApiError,
        onEvent: suspend (PipelineEvent) -> Unit,
    ): Nothing {
        onEvent(PipelineEvent.StageChanged(stage, StageState.FAILED, error.message))
        throw StageFailure(error)
    }

    private suspend fun <T> step(
        stage: PipelineStage,
        onEvent: suspend (PipelineEvent) -> Unit,
        detailOf: (T) -> String,
        block: suspend () -> ApiResult<T>,
    ): T {
        onEvent(PipelineEvent.StageChanged(stage, StageState.RUNNING))
        return when (val result = block()) {
            is ApiResult.Success -> {
                onEvent(PipelineEvent.StageChanged(stage, StageState.DONE, detailOf(result.value)))
                result.value
            }

            is ApiResult.Failure -> fail(stage, result.error, onEvent)
        }
    }

    private fun mixDetail(mix: MixOutcome): String {
        val lufs = mix.lufs?.let { "%.1f LUFS".format(it) } ?: "sin medición LUFS"
        return "$lufs · pico %.1f dBFS".format(mix.peakDbfs)
    }

    /** Excepción interna para cortar la cadena conservando el error de dominio. */
    private class StageFailure(val error: ApiError) : Exception(error.message)

    companion object {
        /** 30 minutos: margen amplio para CPU sin GPU en audios largos. */
        const val DEFAULT_CONVERSION_TIMEOUT_MS = 30 * 60 * 1_000L
    }
}
