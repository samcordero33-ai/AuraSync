package com.aurasync.app.data.repository

import com.aurasync.app.core.ApiResult
import com.aurasync.app.domain.model.ConversionOutcome
import com.aurasync.app.domain.model.DiagnosticReport
import com.aurasync.app.domain.model.MixOutcome
import com.aurasync.app.domain.model.ServerHealth
import com.aurasync.app.domain.model.Transcript
import com.aurasync.app.domain.model.TranslationSummary
import com.aurasync.app.domain.model.UploadedAudio
import com.aurasync.app.domain.model.VoiceProfile
import java.io.File

/**
 * Contrato de acceso al backend de AuraSync.
 *
 * La UI y los ViewModels solo conocen esta interfaz: los tests usan un doble
 * en memoria y la app real inyecta [NetworkAuraSyncRepository].
 */
interface AuraSyncRepository {

    /** URL base efectiva (útil para construir enlaces de descarga). */
    val baseUrl: String

    suspend fun health(): ApiResult<ServerHealth>

    suspend fun voiceProfiles(): ApiResult<List<VoiceProfile>>

    /** Sube el archivo y devuelve el `job_id` que encadena el pipeline. */
    suspend fun uploadAudio(
        file: File,
        fileName: String,
        mimeType: String,
        onProgress: (Int) -> Unit = {},
    ): ApiResult<UploadedAudio>

    /** Separa voz e instrumental; se espera de forma síncrona (la API es síncrona). */
    suspend fun separate(jobId: String): ApiResult<Unit>

    suspend fun transcribe(jobId: String, language: String? = null): ApiResult<Transcript>

    suspend fun translate(transcript: Transcript, targetLanguage: String): ApiResult<TranslationSummary>

    /** Encola la conversión (202) y devuelve el `job_id` del trabajo. */
    suspend fun requestConversion(
        jobId: String,
        voiceId: String,
        pitchShift: Double? = null,
        engine: String? = null,
    ): ApiResult<String>

    /** Sondea `GET /jobs/{id}` hasta `completed`/`failed` o agotar el tiempo. */
    suspend fun awaitConversion(
        jobId: String,
        timeoutMs: Long,
        pollIntervalMs: Long = DEFAULT_POLL_MS,
        onUpdate: suspend (progress: Int, stage: String) -> Unit = { _, _ -> },
    ): ApiResult<ConversionOutcome>

    suspend fun mix(jobId: String, format: String = "mp3"): ApiResult<MixOutcome>

    suspend fun deleteJob(jobId: String)

    /**
     * Analiza la conexión paso a paso (URL → DNS → TCP → HTTP → motores).
     *
     * No lanza excepciones: devuelve un informe con el primer punto que falla y
     * consejos concretos, para que Ajustes pueda decir *dónde* se rompe.
     */
    suspend fun diagnose(): DiagnosticReport

    /** Convierte una ruta relativa de la API en URL absoluta descargable. */
    fun absoluteUrl(relative: String): String

    companion object {
        const val DEFAULT_POLL_MS = 1_500L
    }
}
