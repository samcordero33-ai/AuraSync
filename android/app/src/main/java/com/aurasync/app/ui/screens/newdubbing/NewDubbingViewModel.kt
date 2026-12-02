package com.aurasync.app.ui.screens.newdubbing

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.aurasync.app.core.ApiResult
import com.aurasync.app.data.local.ProjectStore
import com.aurasync.app.data.repository.AuraSyncRepository
import com.aurasync.app.di.MediaPicker
import com.aurasync.app.di.PickedMedia
import com.aurasync.app.domain.model.DubbingOutcome
import com.aurasync.app.domain.model.PipelineSnapshot
import com.aurasync.app.domain.model.ProjectRecord
import com.aurasync.app.domain.model.ProjectStatus
import com.aurasync.app.domain.model.VoiceProfile
import com.aurasync.app.domain.pipeline.DubbingPipeline
import com.aurasync.app.domain.pipeline.DubbingRequest
import com.aurasync.app.domain.pipeline.PipelineEvent
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

data class NewDubbingUiState(
    val picked: PickedMedia? = null,
    val importing: Boolean = false,
    val voices: List<VoiceProfile> = emptyList(),
    val voicesLoading: Boolean = false,
    /** Fallo al cargar el catálogo; se muestra dentro del propio selector. */
    val voicesError: String? = null,
    val voicesErrorHint: String? = null,
    val selectedVoiceId: String = "",
    val targetLanguage: String = "es-419",
    val engine: String = "auto",
    val pitchShift: Float = 0f,
    val snapshot: PipelineSnapshot = PipelineSnapshot(),
    val uploadPercent: Int = 0,
    val conversionPercent: Int = 0,
    val conversionStage: String = "",
    val running: Boolean = false,
    val error: String? = null,
    val errorHint: String? = null,
    val outcome: DubbingOutcome? = null,
    val warnings: List<String> = emptyList(),
) {
    val canStart: Boolean
        get() = picked != null && selectedVoiceId.isNotBlank() && !running && !importing

    val selectedVoice: VoiceProfile?
        get() = voices.firstOrNull { it.id == selectedVoiceId }
}

/**
 * ViewModel del pipeline de doblaje.
 *
 * Mantiene el estado de la pantalla y delega la orquestación en [DubbingPipeline].
 * El proyecto se registra en el historial en cuanto el servidor asigna `job_id`
 * (estado RUNNING) y se actualiza al terminar, de modo que "Mis proyectos" dice la
 * verdad aunque el usuario cambie de pestaña o cierre la app a mitad de proceso.
 */
class NewDubbingViewModel(
    private val pipeline: DubbingPipeline,
    private val repository: AuraSyncRepository,
    private val mediaPicker: MediaPicker,
    private val projectStore: ProjectStore,
    private val now: () -> Long = System::currentTimeMillis,
) : ViewModel() {

    private val _state = MutableStateFlow(NewDubbingUiState())
    val state: StateFlow<NewDubbingUiState> = _state.asStateFlow()

    private var activeJobId: String? = null

    /** Último error del catálogo; permite limpiarlo sin borrar fallos del pipeline. */
    private var lastVoicesError: String? = null

    init {
        loadVoices()
    }

    fun loadVoices() {
        if (_state.value.voicesLoading) return
        _state.update { it.copy(voicesLoading = true, voicesError = null) }
        viewModelScope.launch {
            when (val result = repository.voiceProfiles()) {
                is ApiResult.Success -> {
                    val previous = lastVoicesError
                    lastVoicesError = null
                    _state.update { current ->
                        val voices = result.value
                        current.copy(
                            voices = voices,
                            voicesLoading = false,
                            voicesError = null,
                            voicesErrorHint = null,
                            // El banner solo se limpia si el error venía del catálogo:
                            // un fallo del pipeline debe seguir visible.
                            error = current.error?.takeUnless { it == previous },
                            errorHint = if (current.error == previous) null else current.errorHint,
                            selectedVoiceId = current.selectedVoiceId
                                .takeIf { id -> voices.any { it.id == id } }
                                ?: voices.firstOrNull()?.id.orEmpty(),
                        )
                    }
                }

                is ApiResult.Failure -> {
                    lastVoicesError = result.error.message
                    _state.update { current ->
                        current.copy(
                            voicesLoading = false,
                            voicesError = result.error.message,
                            voicesErrorHint = result.error.hint,
                            error = if (current.running) current.error else result.error.message,
                            errorHint = if (current.running) current.errorHint else result.error.hint,
                        )
                    }
                }
            }
        }
    }

    fun importFile(uri: String) {
        _state.update { it.copy(importing = true, error = null) }
        viewModelScope.launch {
            val picked = mediaPicker.import(uri)
            _state.update {
                it.copy(
                    picked = picked ?: it.picked,
                    importing = false,
                    error = if (picked == null) "No se pudo leer el archivo seleccionado." else null,
                )
            }
        }
    }

    fun selectVoice(voiceId: String) = _state.update { it.copy(selectedVoiceId = voiceId) }

    fun selectLanguage(language: String) = _state.update { it.copy(targetLanguage = language) }

    fun selectEngine(engine: String) = _state.update { it.copy(engine = engine) }

    fun setPitch(semitones: Float) = _state.update { it.copy(pitchShift = semitones) }

    fun dismissError() = _state.update { it.copy(error = null, errorHint = null) }

    /** Reinicia el formulario conservando la voz elegida y el idioma. */
    fun reset() {
        if (_state.value.running) return
        mediaPicker.clear()
        activeJobId = null
        _state.update {
            it.copy(
                picked = null,
                snapshot = PipelineSnapshot(),
                uploadPercent = 0,
                conversionPercent = 0,
                conversionStage = "",
                outcome = null,
                warnings = emptyList(),
                error = null,
                errorHint = null,
            )
        }
    }

    fun start() {
        val current = _state.value
        val picked = current.picked ?: return
        val voice = current.selectedVoice ?: return
        if (current.running) return

        val startedAt = now()
        activeJobId = null
        _state.update {
            it.copy(
                running = true,
                error = null,
                outcome = null,
                warnings = emptyList(),
                uploadPercent = 0,
                conversionPercent = 0,
                snapshot = PipelineSnapshot(running = true),
            )
        }

        val request = DubbingRequest(
            file = picked.file,
            fileName = picked.fileName,
            mimeType = picked.mimeType,
            voiceId = voice.id,
            voiceName = voice.name,
            targetLanguage = current.targetLanguage,
            pitchShift = current.pitchShift.takeUnless { it == 0f }?.toDouble(),
            engine = current.engine,
        )

        viewModelScope.launch {
            val result = pipeline.run(request) { event ->
                applyEvent(event, picked, voice, current.targetLanguage, startedAt)
            }

            when (result) {
                is ApiResult.Success -> {
                    val outcome = result.value
                    _state.update {
                        it.copy(
                            running = false,
                            outcome = outcome,
                            snapshot = it.snapshot.copy(running = false, overallPercent = 100),
                        )
                    }
                    projectStore.upsert(
                        ProjectRecord(
                            jobId = outcome.jobId,
                            fileName = picked.fileName,
                            createdAt = startedAt,
                            updatedAt = now(),
                            status = ProjectStatus.COMPLETED,
                            voiceId = voice.id,
                            voiceName = voice.name,
                            targetLanguage = current.targetLanguage,
                            mixUrl = outcome.mix.downloadUrl,
                            durationMs = outcome.mix.durationMs,
                        ),
                    )
                }

                is ApiResult.Failure -> {
                    _state.update {
                        it.copy(
                            running = false,
                            error = result.error.message,
                            errorHint = result.error.hint,
                            snapshot = it.snapshot.copy(running = false),
                        )
                    }
                    // Solo hay historial si el servidor llegó a crear el job: un fallo
                    // de subida no deja nada consultable.
                    val jobId = activeJobId
                    if (jobId != null) {
                        projectStore.upsert(
                            ProjectRecord(
                                jobId = jobId,
                                fileName = picked.fileName,
                                createdAt = startedAt,
                                updatedAt = now(),
                                status = ProjectStatus.FAILED,
                                voiceId = voice.id,
                                voiceName = voice.name,
                                targetLanguage = current.targetLanguage,
                                error = result.error.message,
                            ),
                        )
                    }
                }
            }
        }
    }

    private suspend fun applyEvent(
        event: PipelineEvent,
        picked: PickedMedia,
        voice: VoiceProfile,
        language: String,
        startedAt: Long,
    ) {
        when (event) {
            is PipelineEvent.JobCreated -> {
                activeJobId = event.jobId
                // Se escribe en el mismo hilo lógico que el resto de eventos: si se
                // lanzara en otro `launch`, el registro RUNNING podría llegar después
                // del COMPLETED/FAILED y pisar el estado final.
                projectStore.upsert(
                    ProjectRecord(
                        jobId = event.jobId,
                        fileName = picked.fileName,
                        createdAt = startedAt,
                        updatedAt = now(),
                        status = ProjectStatus.RUNNING,
                        voiceId = voice.id,
                        voiceName = voice.name,
                        targetLanguage = language,
                    ),
                )
            }

            is PipelineEvent.StageChanged -> _state.update {
                it.copy(snapshot = it.snapshot.withStage(event.stage, event.state, event.detail))
            }

            is PipelineEvent.UploadProgress -> _state.update { it.copy(uploadPercent = event.percent) }

            is PipelineEvent.ConversionProgress -> _state.update {
                it.copy(conversionPercent = event.percent, conversionStage = event.serverStage)
            }

            is PipelineEvent.Warning -> _state.update {
                it.copy(warnings = (it.warnings + event.message).distinct())
            }
        }
    }
}
