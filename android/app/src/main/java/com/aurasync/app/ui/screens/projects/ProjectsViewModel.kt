package com.aurasync.app.ui.screens.projects

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.aurasync.app.data.local.ProjectStore
import com.aurasync.app.data.repository.AuraSyncRepository
import com.aurasync.app.domain.model.ProjectRecord
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch

/** Historial de proyectos guardado en el dispositivo. */
class ProjectsViewModel(
    private val projectStore: ProjectStore,
    private val repository: AuraSyncRepository,
) : ViewModel() {

    val projects: StateFlow<List<ProjectRecord>> = projectStore.projects
        .map { list -> list.sortedByDescending { it.updatedAt } }
        .stateIn(
            scope = viewModelScope,
            started = SharingStarted.WhileSubscribed(5_000),
            initialValue = emptyList(),
        )

    private val _deletingJobId = MutableStateFlow<String?>(null)
    val deletingJobId: StateFlow<String?> = _deletingJobId.asStateFlow()

    /**
     * Borra el proyecto en local y, en segundo plano, en el servidor.
     * El servidor aplica TTL, así que un fallo aquí no bloquea al usuario.
     */
    fun delete(record: ProjectRecord) {
        if (_deletingJobId.value != null) return
        _deletingJobId.value = record.jobId
        viewModelScope.launch {
            projectStore.remove(record.jobId)
            repository.deleteJob(record.jobId)
            _deletingJobId.value = null
        }
    }
}

/** Detalle de un proyecto concreto del historial. */
class ProjectDetailViewModel(
    private val jobId: String,
    projectStore: ProjectStore,
) : ViewModel() {

    val project: StateFlow<ProjectRecord?> = projectStore.projects
        .map { list -> list.firstOrNull { it.jobId == jobId } }
        .stateIn(
            scope = viewModelScope,
            started = SharingStarted.WhileSubscribed(5_000),
            initialValue = null,
        )
}
