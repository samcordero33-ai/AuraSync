package com.aurasync.app.domain.model

/**
 * Etapas del pipeline de doblaje, en orden de ejecución.
 *
 * El peso de cada etapa se usa para calcular el progreso global: la conversión de
 * voz pesa más porque es la que domina el tiempo de cómputo en el servidor.
 */
enum class PipelineStage(
    val label: String,
    val description: String,
    val weight: Int,
) {
    UPLOAD("Subida", "Enviando el archivo al servidor", 8),
    SEPARATE("Separación", "Separando voz e instrumental (Demucs)", 22),
    TRANSCRIBE("Transcripción", "Detectando palabras y tiempos (WhisperX)", 15),
    TRANSLATE("Traducción", "Adaptando el texto al español latino", 10),
    CONVERT("Conversión de voz", "Aplicando el perfil de voz elegido", 33),
    MIX("Mezcla", "Masterizando voz + instrumental", 12),
    ;

    companion object {
        val totalWeight: Int = entries.sumOf { it.weight }
    }
}

/** Estado de una etapa dentro de una ejecución. */
enum class StageState { PENDING, RUNNING, DONE, FAILED, SKIPPED }

data class StageStatus(
    val stage: PipelineStage,
    val state: StageState = StageState.PENDING,
    val detail: String? = null,
)

/** Progreso agregado que consume la UI. */
data class PipelineSnapshot(
    val stages: List<StageStatus> = PipelineStage.entries.map { StageStatus(it) },
    val overallPercent: Int = 0,
    val running: Boolean = false,
) {
    fun stateOf(stage: PipelineStage): StageState =
        stages.firstOrNull { it.stage == stage }?.state ?: StageState.PENDING

    fun detailOf(stage: PipelineStage): String? =
        stages.firstOrNull { it.stage == stage }?.detail

    /** Marca una etapa y recalcula el porcentaje global. */
    fun withStage(stage: PipelineStage, state: StageState, detail: String? = null): PipelineSnapshot {
        val updated = stages.map {
            if (it.stage == stage) it.copy(state = state, detail = detail ?: it.detail) else it
        }
        val done = updated.filter { it.state == StageState.DONE || it.state == StageState.SKIPPED }
            .sumOf { it.stage.weight }
        val runningStage = updated.firstOrNull { it.state == StageState.RUNNING }
        val partial = if (runningStage != null) runningStage.stage.weight / 2 else 0
        return copy(
            stages = updated,
            overallPercent = ((done + partial) * 100 / PipelineStage.totalWeight).coerceIn(0, 100),
        )
    }
}

/** Perfil de voz del catálogo del servidor. */
data class VoiceProfile(
    val id: String,
    val name: String,
    val description: String? = null,
    val rvcReady: Boolean = false,
    val hasIndex: Boolean = false,
    val f0MedianHz: Double? = null,
) {
    /** Texto corto para el selector: indica si hay clonación neuronal real. */
    val badge: String
        get() = if (rvcReady) "RVC" else "DSP"
}

/** Estado del backend según `GET /health`. */
data class ServerHealth(
    val status: String,
    val version: String,
    val engine: String,
    val engineReady: Boolean,
    val voiceEngine: String,
    val voiceReady: Boolean,
    val profiles: Int,
    val f0Method: String?,
)

/** Audio ya subido al servidor. */
data class UploadedAudio(
    val jobId: String,
    val fileName: String,
    val durationSeconds: Double?,
    val sizeBytes: Long,
)

/** Palabra con marcas temporales. */
data class Word(val text: String, val startMs: Long, val endMs: Long)

/** Segmento de la transcripción original. */
data class TranscriptSegment(
    val id: Int,
    val startMs: Long,
    val endMs: Long,
    val text: String,
    val words: List<Word> = emptyList(),
)

/** Transcripción lista para enviarse a `/text/translate`. */
data class Transcript(
    val language: String,
    val durationMs: Long,
    val segments: List<TranscriptSegment>,
)

data class TranslationSummary(
    val targetLanguage: String,
    val provider: String?,
    val segments: Int,
    val overflowSegments: Int,
    val warnings: List<String> = emptyList(),
)

/** Resultado real de la conversión (lo que el servidor ejecutó, no lo pedido). */
data class ConversionOutcome(
    val voiceId: String,
    val engine: String,
    val f0Method: String,
    val durationMs: Long,
    val pitchSemitonesApplied: Double,
    val maxOffsetErrorMs: Double,
    val warnings: List<String> = emptyList(),
)

data class MixOutcome(
    val downloadUrl: String,
    val format: String,
    val durationMs: Long,
    val lufs: Double?,
    val peakDbfs: Double,
    val warnings: List<String> = emptyList(),
)

/** Resultado completo de un doblaje. */
data class DubbingOutcome(
    val jobId: String,
    val mix: MixOutcome,
    val conversion: ConversionOutcome?,
    val warnings: List<String> = emptyList(),
)

/** Estado de un proyecto en el historial local. */
enum class ProjectStatus { RUNNING, COMPLETED, FAILED }

/**
 * Entrada del historial. Se guarda en disco (DataStore) para que la pestaña
 * "Mis proyectos" funcione incluso sin conexión; la fuente de verdad del
 * resultado sigue siendo el servidor.
 */
data class ProjectRecord(
    val jobId: String,
    val fileName: String,
    val createdAt: Long,
    val updatedAt: Long,
    val status: ProjectStatus,
    val voiceId: String = "",
    val voiceName: String = "",
    val targetLanguage: String = "es-419",
    val mixUrl: String? = null,
    val durationMs: Long = 0,
    val error: String? = null,
)

/** Configuración de conexión editable en Ajustes. */
data class ServerConfig(
    val baseUrl: String,
    val timeoutSeconds: Long = 600,
    val retries: Int = 2,
    val preferredEngine: String = "auto",
) {
    companion object {
        const val DEFAULT_TIMEOUT_SECONDS = 600L
        const val MAX_TIMEOUT_SECONDS = 3600L
        const val MAX_RETRIES = 3
    }
}
