package com.aurasync.app.data.remote.dto

import com.google.gson.annotations.SerializedName

/**
 * Contratos de la API v1 de AuraSync.
 *
 * Gson está configurado con `LOWER_CASE_WITH_UNDERSCORES`, así que `jobId` mapea
 * a `job_id` sin anotaciones. Solo se anota lo que se desvía de esa regla.
 */

// ---------------------------------------------------------------------------
// Salud del servidor
// ---------------------------------------------------------------------------
/** Respuesta de `GET /ping`: señal de vida sin comprobar motores. */
data class PingDto(
    val status: String,
    val app: String? = null,
    val version: String? = null,
    val uptimeSeconds: Double = 0.0,
)

data class HealthDto(    val status: String,
    val app: String,
    val version: String,
    val environment: String? = null,
    val uptimeSeconds: Double = 0.0,
    val engine: EngineDto? = null,
    val voice: VoiceInfoDto? = null,
    val storage: StorageInfoDto? = null,
)

data class EngineDto(
    val engine: String,
    val model: String? = null,
    val device: String? = null,
    val ready: Boolean = false,
)

data class VoiceInfoDto(
    val engine: String,
    val device: String? = null,
    val f0Method: String? = null,
    val profiles: Int = 0,
    val rvcModels: Int = 0,
    val ready: Boolean = false,
)

data class StorageInfoDto(
    val dataDir: String? = null,
    val activeJobs: Int = 0,
    val freeDiskGb: Double = 0.0,
)

// ---------------------------------------------------------------------------
// Subida y separación
// ---------------------------------------------------------------------------
data class UploadResponseDto(
    val jobId: String,
    val filename: String,
    val contentType: String? = null,
    val sizeBytes: Long = 0,
    val sha256: String? = null,
    val durationSeconds: Double? = null,
    val uploadedAt: String? = null,
)

data class SeparateRequestDto(
    val jobId: String,
    val modelName: String? = null,
    val device: String? = null,
)

data class StemDto(
    val name: String,
    val filename: String,
    val sizeBytes: Long = 0,
    val path: String,
    val downloadUrl: String,
)

data class SeparationResponseDto(
    val jobId: String,
    val model: String? = null,
    val device: String? = null,
    val sampleRate: Int = 44_100,
    val durationSeconds: Double = 0.0,
    val processingSeconds: Double = 0.0,
    val realtimeFactor: Double = 0.0,
    val vocals: StemDto? = null,
    val instrumental: StemDto? = null,
    val stems: List<StemDto> = emptyList(),
)

// ---------------------------------------------------------------------------
// Transcripción y traducción
// ---------------------------------------------------------------------------
data class TranscribeRequestDto(
    val jobId: String,
    val stem: String = "vocals",
    val language: String? = null,
    val save: Boolean = true,
)

data class WordDto(
    val word: String,
    val startMs: Long,
    val endMs: Long,
    val score: Double? = null,
)

data class TranscriptSegmentDto(
    val id: Int,
    val startMs: Long,
    val endMs: Long,
    val text: String,
    val words: List<WordDto> = emptyList(),
)

data class TranscriptionResponseDto(
    val jobId: String? = null,
    val sourcePath: String? = null,
    val language: String,
    val durationMs: Long,
    val model: String? = null,
    val device: String? = null,
    val aligned: Boolean = false,
    val processingSeconds: Double = 0.0,
    val segments: List<TranscriptSegmentDto> = emptyList(),
)

data class TranslateRequestDto(
    val transcription: TranscriptInputDto,
    val targetLanguage: String = "es-419",
    val provider: String? = null,
    val preserveTimings: Boolean = true,
    val maxSpeedFactor: Double = 1.15,
    val compress: Boolean = true,
)

data class TranscriptInputDto(
    val language: String? = null,
    val durationMs: Long? = null,
    val segments: List<TranscriptSegmentDto>,
)

data class TranslatedSegmentDto(
    val id: Int,
    val startMs: Long,
    val endMs: Long,
    val sourceText: String = "",
    val text: String,
    val status: String = "ok",
    val speedFactor: Double = 1.0,
    val charsPerSecond: Double = 0.0,
)

data class TranslationStatsDto(
    val segments: Int = 0,
    val characters: Int = 0,
    val overflowSegments: Int = 0,
    val tightSegments: Int = 0,
    val avgSpeedFactor: Double = 1.0,
)

data class TranslationResponseDto(
    val targetLanguage: String,
    val sourceLanguage: String? = null,
    val provider: String? = null,
    val segments: List<TranslatedSegmentDto> = emptyList(),
    val stats: TranslationStatsDto? = null,
    val warnings: List<String> = emptyList(),
)

// ---------------------------------------------------------------------------
// Conversión de voz (asíncrona)
// ---------------------------------------------------------------------------
data class ConvertRequestDto(
    val jobId: String,
    val voiceId: String,
    val stem: String = "vocals",
    val pitchShift: Double? = null,
    val engine: String? = null,
    val f0Method: String? = null,
    val splitBySegment: Boolean = false,
    val useTranscript: Boolean = true,
    val save: Boolean = true,
)

/** Acuse 202: el trabajo está aceptado pero aún no hay resultado. */
data class JobAcceptedDto(
    val jobId: String,
    val status: String = "queued",
    val progress: Int = 0,
    val stage: String = "queued",
    val statusUrl: String? = null,
)

data class ConversionResultDto(
    val jobId: String? = null,
    val voiceId: String = "",
    val engine: String = "",
    val device: String = "",
    val f0Method: String = "",
    val outputPath: String? = null,
    val downloadUrl: String? = null,
    val sampleRate: Int = 0,
    val durationMs: Long = 0,
    val processingSeconds: Double = 0.0,
    val realtimeFactor: Double = 0.0,
    val pitchSemitonesApplied: Double = 0.0,
    val maxOffsetErrorMs: Double = 0.0,
    val segmentsProcessed: Int = 0,
    val warnings: List<String> = emptyList(),
)

data class JobStatusDto(
    val jobId: String,
    val status: String,
    val progress: Int = 0,
    val stage: String = "queued",
    val createdAt: String? = null,
    val updatedAt: String? = null,
    val outputPath: String? = null,
    val downloadUrl: String? = null,
    val result: ConversionResultDto? = null,
    val error: JobErrorDto? = null,
)

data class JobErrorDto(
    val code: String? = null,
    val message: String? = null,
)

// ---------------------------------------------------------------------------
// Mezcla final
// ---------------------------------------------------------------------------
data class MixRequestDto(
    val jobId: String,
    val useConverted: Boolean = true,
    val outputFormat: String? = "mp3",
    val targetLufs: Double? = null,
)

data class ChannelLevelsDto(
    val source: String,
    val durationMs: Long = 0,
    val peakDbfs: Double = 0.0,
    val rmsDbfs: Double = 0.0,
    val lufs: Double? = null,
)

data class MixResponseDto(
    val jobId: String? = null,
    val outputPath: String,
    val downloadUrl: String,
    val sampleRate: Int = 44_100,
    val channels: Int = 2,
    val durationMs: Long = 0,
    val processingSeconds: Double = 0.0,
    val peakDbfs: Double = 0.0,
    val rmsDbfs: Double = 0.0,
    val lufs: Double? = null,
    val loudnessGainDb: Double? = null,
    val limiterReductionDb: Double = 0.0,
    val duckingAppliedDb: Double = 0.0,
    val warnings: List<String> = emptyList(),
)

// ---------------------------------------------------------------------------
// Perfiles de voz
// ---------------------------------------------------------------------------
data class VoiceProfileDto(
    val voiceId: String,
    val name: String,
    val description: String? = null,
    val source: String = "manifest",
    val sampleRate: Int = 0,
    val rvcReady: Boolean = false,
    val hasIndex: Boolean = false,
    val hasReference: Boolean = false,
    val f0MedianHz: Double? = null,
    val timbreBands: Int = 0,
)

data class VoiceListDto(
    val profiles: List<VoiceProfileDto> = emptyList(),
    val total: Int = 0,
    val indexBackend: String = "numpy",
    val modelsDir: String? = null,
)

/** Error uniforme de la API (`{code, message, details}`). */
data class ApiErrorDto(
    val code: String? = null,
    val message: String? = null,
    @SerializedName("details") val details: Map<String, Any>? = null,
)
