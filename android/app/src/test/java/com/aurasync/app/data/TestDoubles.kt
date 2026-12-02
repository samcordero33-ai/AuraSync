package com.aurasync.app.data

import com.aurasync.app.core.ApiResult
import com.aurasync.app.data.local.ProjectStore
import com.aurasync.app.data.local.SettingsStore
import com.aurasync.app.data.repository.AuraSyncRepository
import com.aurasync.app.di.MediaPicker
import com.aurasync.app.di.PickedMedia
import com.aurasync.app.domain.model.ConversionOutcome
import com.aurasync.app.domain.model.DiagnosticLevel
import com.aurasync.app.domain.model.DiagnosticReport
import com.aurasync.app.domain.model.DiagnosticStep
import com.aurasync.app.domain.model.MixOutcome
import com.aurasync.app.domain.model.ProjectRecord
import com.aurasync.app.domain.model.ServerConfig
import com.aurasync.app.domain.model.ServerHealth
import com.aurasync.app.domain.model.Transcript
import com.aurasync.app.domain.model.TranscriptSegment
import com.aurasync.app.domain.model.TranslationSummary
import com.aurasync.app.domain.model.UploadedAudio
import com.aurasync.app.domain.model.VoiceProfile
import java.io.File
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.map

/**
 * Dobles de prueba compartidos por los tests de pipeline, ViewModel y repositorio.
 * Viven en `src/test` para que no entren en el APK.
 */

class FakeRepository(
    var healthResult: ApiResult<ServerHealth> = ApiResult.Success(SAMPLE_HEALTH),
    var profilesResult: ApiResult<List<VoiceProfile>> = ApiResult.Success(SAMPLE_VOICES),
    var uploadResult: ApiResult<UploadedAudio> = ApiResult.Success(
        UploadedAudio("job-1", "demo.wav", 12.0, 1_000_000),
    ),
    var separateResult: ApiResult<Unit> = ApiResult.Success(Unit),
    var transcribeResult: ApiResult<Transcript> = ApiResult.Success(SAMPLE_TRANSCRIPT),
    var translateResult: ApiResult<TranslationSummary> = ApiResult.Success(
        TranslationSummary("es-419", "marian", 2, 0),
    ),
    var convertRequestResult: ApiResult<String> = ApiResult.Success("job-1"),
    var conversionResult: ApiResult<ConversionOutcome> = ApiResult.Success(SAMPLE_CONVERSION),
    var mixResult: ApiResult<MixOutcome> = ApiResult.Success(SAMPLE_MIX),
    var diagnoseResult: DiagnosticReport = SAMPLE_DIAGNOSTIC,
) : AuraSyncRepository {

    val calls = mutableListOf<String>()
    var deletedJobId: String? = null

    override val baseUrl: String = "http://localhost:8000/api/v1/"

    override suspend fun health(): ApiResult<ServerHealth> {
        calls += "health"
        return healthResult
    }

    override suspend fun voiceProfiles(): ApiResult<List<VoiceProfile>> {
        calls += "profiles"
        return profilesResult
    }

    override suspend fun uploadAudio(
        file: File,
        fileName: String,
        mimeType: String,
        onProgress: (Int) -> Unit,
    ): ApiResult<UploadedAudio> {
        calls += "upload"
        onProgress(50)
        onProgress(100)
        return uploadResult
    }

    override suspend fun separate(jobId: String): ApiResult<Unit> {
        calls += "separate:$jobId"
        return separateResult
    }

    override suspend fun transcribe(jobId: String, language: String?): ApiResult<Transcript> {
        calls += "transcribe:$jobId"
        return transcribeResult
    }

    override suspend fun translate(
        transcript: Transcript,
        targetLanguage: String,
    ): ApiResult<TranslationSummary> {
        calls += "translate:$targetLanguage"
        return translateResult
    }

    override suspend fun requestConversion(
        jobId: String,
        voiceId: String,
        pitchShift: Double?,
        engine: String?,
    ): ApiResult<String> {
        calls += "convert:$jobId:$voiceId"
        return convertRequestResult
    }

    override suspend fun awaitConversion(
        jobId: String,
        timeoutMs: Long,
        pollIntervalMs: Long,
        onUpdate: suspend (Int, String) -> Unit,
    ): ApiResult<ConversionOutcome> {
        calls += "await:$jobId"
        onUpdate(100, "completed")
        return conversionResult
    }

    override suspend fun mix(jobId: String, format: String): ApiResult<MixOutcome> {
        calls += "mix:$jobId"
        return mixResult
    }

    override suspend fun deleteJob(jobId: String) {
        deletedJobId = jobId
    }

    override suspend fun diagnose(): DiagnosticReport {
        calls += "diagnose"
        return diagnoseResult
    }

    override fun absoluteUrl(relative: String): String =
        "http://localhost:8000" + (if (relative.startsWith("/")) relative else "/$relative")

    companion object {
        val SAMPLE_HEALTH = ServerHealth(
            status = "ok",
            version = "3.0.0",
            engine = "htdemucs",
            engineReady = true,
            voiceEngine = "dsp",
            voiceReady = true,
            profiles = 2,
            f0Method = "pyin",
        )

        val SAMPLE_VOICES = listOf(
            VoiceProfile(id = "neutro", name = "Neutro", rvcReady = false),
            VoiceProfile(id = "narrador", name = "Narrador", rvcReady = true, hasIndex = true),
        )

        val SAMPLE_TRANSCRIPT = Transcript(
            language = "en",
            durationMs = 12_000,
            segments = listOf(
                TranscriptSegment(0, 0, 4_000, "Hello world"),
                TranscriptSegment(1, 4_000, 9_000, "This is AuraSync"),
            ),
        )

        val SAMPLE_CONVERSION = ConversionOutcome(
            voiceId = "narrador",
            engine = "dsp",
            f0Method = "pyin",
            durationMs = 12_000,
            pitchSemitonesApplied = 4.0,
            maxOffsetErrorMs = 0.0,
        )

        val SAMPLE_MIX = MixOutcome(
            downloadUrl = "http://localhost:8000/api/v1/audio/jobs/job-1/mix",
            format = "mp3",
            durationMs = 12_000,
            lufs = -16.0,
            peakDbfs = -1.5,
        )

        val SAMPLE_DIAGNOSTIC = DiagnosticReport(
            baseUrl = "http://localhost:8000/api/v1/",
            steps = listOf(
                DiagnosticStep("URL", DiagnosticLevel.OK, "http://localhost:8000/api/v1/"),
                DiagnosticStep("Nombre", DiagnosticLevel.OK, "localhost → 127.0.0.1", 1),
                DiagnosticStep("TCP localhost:8000", DiagnosticLevel.OK, "Puerto abierto.", 2),
                DiagnosticStep("HTTP /ping", DiagnosticLevel.OK, "200 · AuraSync v3.0.0", 3),
                DiagnosticStep("HTTP /health", DiagnosticLevel.OK, "ok · htdemucs", 4),
            ),
        )

        val SAMPLE_FAILED_DIAGNOSTIC = DiagnosticReport(
            baseUrl = "http://10.0.2.2:8000/api/v1/",
            steps = listOf(
                DiagnosticStep("URL", DiagnosticLevel.OK, "http://10.0.2.2:8000/api/v1/"),
                DiagnosticStep("Nombre", DiagnosticLevel.OK, "10.0.2.2 → 10.0.2.2", 1),
                DiagnosticStep(
                    "TCP 10.0.2.2:8000",
                    DiagnosticLevel.FAIL,
                    "Sin respuesta en 5 s: los paquetes se pierden.",
                    5_000,
                ),
            ),
            advice = listOf("El puerto 8000 no es alcanzable desde este dispositivo."),
        )
    }
}

class FakeProjectStore(initial: List<ProjectRecord> = emptyList()) : ProjectStore {
    private val state = MutableStateFlow(initial)

    override val projects: Flow<List<ProjectRecord>> = state

    override suspend fun get(jobId: String): ProjectRecord? =
        state.value.firstOrNull { it.jobId == jobId }

    override suspend fun upsert(record: ProjectRecord) {
        state.value = (listOf(record) + state.value.filterNot { it.jobId == record.jobId })
            .sortedByDescending { it.updatedAt }
    }

    override suspend fun remove(jobId: String) {
        state.value = state.value.filterNot { it.jobId == jobId }
    }

    fun snapshot(): List<ProjectRecord> = state.value
}

class FakeSettingsStore(
    initial: ServerConfig = ServerConfig("http://10.0.2.2:8000/api/v1/"),
) : SettingsStore {
    private val state = MutableStateFlow(initial)

    override val config: Flow<ServerConfig> = state.map { it }

    override suspend fun current(): ServerConfig = state.value

    override suspend fun save(config: ServerConfig) {
        state.value = config
    }
}

class FakeMediaPicker(
    private val media: PickedMedia? = PickedMedia(
        uri = "content://test/demo.wav",
        file = File("/tmp/demo.wav"),
        fileName = "demo.wav",
        mimeType = "audio/wav",
        sizeBytes = 1_000_000,
    ),
) : MediaPicker {
    var cleared = false

    override suspend fun import(uri: String): PickedMedia? = media

    override fun clear() {
        cleared = true
    }
}
