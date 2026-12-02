package com.aurasync.app.data.repository

import com.aurasync.app.core.ApiError
import com.aurasync.app.core.ApiResult
import com.aurasync.app.data.remote.ApiFactory
import com.aurasync.app.data.remote.AuraSyncApi
import com.aurasync.app.data.remote.BaseUrl
import com.aurasync.app.data.remote.ConnectionDoctor
import com.aurasync.app.data.remote.ProgressRequestBody
import com.aurasync.app.data.remote.dto.ApiErrorDto
import com.aurasync.app.data.remote.dto.ConvertRequestDto
import com.aurasync.app.data.remote.dto.JobStatusDto
import com.aurasync.app.data.remote.dto.MixRequestDto
import com.aurasync.app.data.remote.dto.SeparateRequestDto
import com.aurasync.app.data.remote.dto.TranscribeRequestDto
import com.aurasync.app.data.remote.dto.TranscriptInputDto
import com.aurasync.app.data.remote.dto.TranscriptSegmentDto
import com.aurasync.app.data.remote.dto.TranslateRequestDto
import com.aurasync.app.data.remote.dto.WordDto
import com.aurasync.app.domain.model.ConversionOutcome
import com.aurasync.app.domain.model.DiagnosticLevel
import com.aurasync.app.domain.model.DiagnosticReport
import com.aurasync.app.domain.model.DiagnosticStep
import com.aurasync.app.domain.model.MixOutcome
import com.aurasync.app.domain.model.ServerConfig
import com.aurasync.app.domain.model.ServerHealth
import com.aurasync.app.domain.model.Transcript
import com.aurasync.app.domain.model.TranscriptSegment
import com.aurasync.app.domain.model.TranslationSummary
import com.aurasync.app.domain.model.UploadedAudio
import com.aurasync.app.domain.model.VoiceProfile
import com.aurasync.app.domain.model.Word
import com.google.gson.Gson
import java.io.File
import kotlin.coroutines.cancellation.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaTypeOrNull
import okhttp3.MultipartBody
import retrofit2.HttpException

/**
 * Implementación real contra el backend FastAPI.
 *
 * Decisiones relevantes:
 * * El cliente Retrofit se reconstruye solo cuando cambia la configuración de red
 *   (URL base o timeout), no en cada llamada.
 * * Solo se reintentan peticiones **idempotentes** (GET) o fallos de transporte
 *   marcados como reintentables: reintentar un `POST /voice/convert` duplicaría
 *   trabajo en el servidor.
 * * `awaitConversion` sondea `GET /jobs/{id}` con retroceso suave hasta que el
 *   trabajo termina o vence el plazo del cliente.
 */
class NetworkAuraSyncRepository(
    private val configProvider: () -> ServerConfig,
    private val debugLogging: Boolean = false,
    /**
     * Suspende hasta que la configuración persistida esté disponible.
     *
     * Al arrancar, la URL guardada en DataStore tarda unos milisegundos en llegar;
     * sin esta espera la primera petición saldría contra la URL por defecto y la
     * app mostraría un error de conexión falso aunque todo esté bien configurado.
     */
    private val awaitConfig: suspend () -> Unit = {},
) : AuraSyncRepository {

    private val gson = Gson()

    @Volatile
    private var cached: Pair<ServerConfig, AuraSyncApi>? = null

    override val baseUrl: String
        get() = configProvider().baseUrl

    override fun absoluteUrl(relative: String): String = BaseUrl.resolve(baseUrl, relative)

    // ------------------------------------------------------------------
    // Construcción perezosa del cliente
    // ------------------------------------------------------------------
    private suspend fun api(): AuraSyncApi {
        awaitConfig()
        val config = configProvider()
        cached?.let { (cachedConfig, api) -> if (cachedConfig == config) return api }
        return synchronized(this) {
            val current = cached
            if (current != null && current.first == config) {
                current.second
            } else {
                ApiFactory.create(config.baseUrl, config.timeoutSeconds, debugLogging)
                    .also { cached = config to it }
            }
        }
    }

    // ------------------------------------------------------------------
    // Salud y catálogo
    // ------------------------------------------------------------------
    override suspend fun health(): ApiResult<ServerHealth> = retrying {
        call {
            val dto = api().health()
            ServerHealth(
                status = dto.status,
                version = dto.version,
                engine = dto.engine?.engine ?: "desconocido",
                engineReady = dto.engine?.ready ?: false,
                voiceEngine = dto.voice?.engine ?: "desconocido",
                voiceReady = dto.voice?.ready ?: false,
                profiles = dto.voice?.profiles ?: 0,
                f0Method = dto.voice?.f0Method,
            )
        }
    }

    override suspend fun voiceProfiles(): ApiResult<List<VoiceProfile>> = retrying {
        call {
            api().voiceProfiles().profiles.map {
                VoiceProfile(
                    id = it.voiceId,
                    name = it.name,
                    description = it.description,
                    rvcReady = it.rvcReady,
                    hasIndex = it.hasIndex,
                    f0MedianHz = it.f0MedianHz,
                )
            }
        }
    }

    // ------------------------------------------------------------------
    // Pipeline
    // ------------------------------------------------------------------
    override suspend fun uploadAudio(
        file: File,
        fileName: String,
        mimeType: String,
        onProgress: (Int) -> Unit,
    ): ApiResult<UploadedAudio> = call {
        val body = ProgressRequestBody(file, mimeType.toMediaTypeOrNull(), onProgress)
        val part = MultipartBody.Part.createFormData("file", fileName, body)
        val dto = api().upload(part)
        UploadedAudio(
            jobId = dto.jobId,
            fileName = dto.filename,
            durationSeconds = dto.durationSeconds,
            sizeBytes = dto.sizeBytes,
        )
    }

    override suspend fun separate(jobId: String): ApiResult<Unit> = call {
        api().separate(SeparateRequestDto(jobId = jobId))
        Unit
    }

    override suspend fun transcribe(jobId: String, language: String?): ApiResult<Transcript> = call {
        val dto = api().transcribe(TranscribeRequestDto(jobId = jobId, language = language))
        Transcript(
            language = dto.language,
            durationMs = dto.durationMs,
            segments = dto.segments.map { segment ->
                TranscriptSegment(
                    id = segment.id,
                    startMs = segment.startMs,
                    endMs = segment.endMs,
                    text = segment.text,
                    words = segment.words.map { Word(it.word, it.startMs, it.endMs) },
                )
            },
        )
    }

    override suspend fun translate(
        transcript: Transcript,
        targetLanguage: String,
    ): ApiResult<TranslationSummary> = call {
        val payload = TranslateRequestDto(
            transcription = TranscriptInputDto(
                language = transcript.language,
                durationMs = transcript.durationMs,
                segments = transcript.segments.map {
                    TranscriptSegmentDto(
                        id = it.id,
                        startMs = it.startMs,
                        endMs = it.endMs,
                        text = it.text,
                        words = it.words.map { w -> WordDto(w.text, w.startMs, w.endMs) },
                    )
                },
            ),
            targetLanguage = targetLanguage,
        )
        val dto = api().translate(payload)
        TranslationSummary(
            targetLanguage = dto.targetLanguage,
            provider = dto.provider,
            segments = dto.segments.size,
            overflowSegments = dto.stats?.overflowSegments ?: 0,
            warnings = dto.warnings,
        )
    }

    override suspend fun requestConversion(
        jobId: String,
        voiceId: String,
        pitchShift: Double?,
        engine: String?,
    ): ApiResult<String> = call {
        val accepted = api().convert(
            ConvertRequestDto(
                jobId = jobId,
                voiceId = voiceId,
                pitchShift = pitchShift,
                engine = engine?.takeUnless { it == "auto" },
            ),
        )
        accepted.jobId
    }

    override suspend fun awaitConversion(
        jobId: String,
        timeoutMs: Long,
        pollIntervalMs: Long,
        onUpdate: suspend (Int, String) -> Unit,
    ): ApiResult<ConversionOutcome> {
        val deadline = System.currentTimeMillis() + timeoutMs
        var lastProgress = -1
        while (true) {
            val result = retrying { call { api().jobStatus(jobId) } }
            when (result) {
                is ApiResult.Failure -> return result
                is ApiResult.Success -> {
                    val status: JobStatusDto = result.value
                    if (status.progress != lastProgress) {
                        lastProgress = status.progress
                        onUpdate(status.progress, status.stage)
                    }
                    when (status.status) {
                        "completed" -> {
                            val conversion = status.result
                            return if (conversion == null) {
                                ApiResult.Failure(
                                    ApiError(
                                        ApiError.Kind.HTTP,
                                        "El servidor terminó el trabajo sin devolver el resultado.",
                                        retryable = true,
                                    ),
                                )
                            } else {
                                ApiResult.Success(
                                    ConversionOutcome(
                                        voiceId = conversion.voiceId,
                                        engine = conversion.engine,
                                        f0Method = conversion.f0Method,
                                        durationMs = conversion.durationMs,
                                        pitchSemitonesApplied = conversion.pitchSemitonesApplied,
                                        maxOffsetErrorMs = conversion.maxOffsetErrorMs,
                                        warnings = conversion.warnings,
                                    ),
                                )
                            }
                        }

                        "failed" -> return ApiResult.Failure(
                            ApiError(
                                kind = ApiError.Kind.HTTP,
                                message = status.error?.message
                                    ?: "La conversión de voz falló en el servidor.",
                                retryable = true,
                            ),
                        )
                    }
                }
            }

            if (System.currentTimeMillis() + pollIntervalMs > deadline) {
                return ApiResult.Failure(
                    ApiError(
                        kind = ApiError.Kind.TIMEOUT,
                        message = "La conversión sigue en curso en el servidor. " +
                            "Puedes volver al proyecto más tarde para ver el resultado.",
                        retryable = true,
                    ),
                )
            }
            delay(pollIntervalMs)
        }
    }

    override suspend fun mix(jobId: String, format: String): ApiResult<MixOutcome> = call {
        val dto = api().mix(MixRequestDto(jobId = jobId, outputFormat = format))
        MixOutcome(
            downloadUrl = absoluteUrl(dto.downloadUrl),
            format = format,
            durationMs = dto.durationMs,
            lufs = dto.lufs,
            peakDbfs = dto.peakDbfs,
            warnings = dto.warnings,
        )
    }

    override suspend fun deleteJob(jobId: String) {
        // Borrado best-effort: si falla, el TTL del servidor lo limpia igual.
        runCatching { api().deleteJob(jobId) }
    }

    override suspend fun diagnose(): DiagnosticReport = withContext(Dispatchers.IO) {
        // El diagnóstico usa su propio cliente de vida corta: no debe heredar el
        // timeout de 600 s pensado para trabajos largos.
        runCatching { ConnectionDoctor(configProvider().baseUrl).run() }
            .getOrElse { error ->
                DiagnosticReport(
                    baseUrl = configProvider().baseUrl,
                    steps = listOf(
                        DiagnosticStep(
                            label = "Diagnóstico",
                            level = DiagnosticLevel.FAIL,
                            detail = error.message ?: "Fallo inesperado al analizar la conexión.",
                        ),
                    ),
                )
            }
    }

    // ------------------------------------------------------------------
    // Utilidades
    // ------------------------------------------------------------------
    private suspend fun <T> call(block: suspend () -> T): ApiResult<T> = try {
        ApiResult.Success(block())
    } catch (cancellation: CancellationException) {
        throw cancellation
    } catch (http: HttpException) {
        ApiResult.Failure(httpError(http))
    } catch (throwable: Throwable) {
        // El mensaje necesita saber *qué* dirección falló: "sin conexión" a secas
        // no dice nada cuando hay dos servidores en juego.
        ApiResult.Failure(ApiError.from(throwable, target = configProvider().baseUrl))
    }

    private fun httpError(exception: HttpException): ApiError {
        val body = runCatching { exception.response()?.errorBody()?.string() }.getOrNull()
        val message = body
            ?.takeIf { it.isNotBlank() }
            ?.let { runCatching { gson.fromJson(it, ApiErrorDto::class.java).message }.getOrNull() }
        return ApiError.fromHttp(exception.code(), message)
    }

    /**
     * Reintenta solo errores marcados como recuperables (red, timeout, 5xx).
     * El número de reintentos viene de la configuración de Ajustes.
     */
    private suspend fun <T> retrying(block: suspend () -> ApiResult<T>): ApiResult<T> {
        val attempts = configProvider().retries.coerceIn(0, ServerConfig.MAX_RETRIES) + 1
        var last: ApiResult<T> = ApiResult.Failure(
            ApiError(ApiError.Kind.UNKNOWN, "Sin intentos disponibles."),
        )
        repeat(attempts) { index ->
            last = block()
            val error = (last as? ApiResult.Failure)?.error
            if (error == null || !error.retryable || index == attempts - 1) return last
            delay(RETRY_BASE_MS * (1L shl index))
        }
        return last
    }

    private companion object {
        const val RETRY_BASE_MS = 600L
    }
}
