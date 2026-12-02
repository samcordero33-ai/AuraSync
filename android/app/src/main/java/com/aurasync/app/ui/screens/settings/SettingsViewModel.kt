package com.aurasync.app.ui.screens.settings

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.aurasync.app.core.ApiResult
import com.aurasync.app.data.local.SettingsStore
import com.aurasync.app.data.remote.BaseUrl
import com.aurasync.app.data.repository.AuraSyncRepository
import com.aurasync.app.domain.model.DiagnosticReport
import com.aurasync.app.domain.model.ServerConfig
import com.aurasync.app.domain.model.ServerHealth
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

data class SettingsUiState(
    val loading: Boolean = true,
    val baseUrl: String = "",
    val timeoutSeconds: String = ServerConfig.DEFAULT_TIMEOUT_SECONDS.toString(),
    val retries: Int = 2,
    val engine: String = "auto",
    val urlError: String? = null,
    val testing: Boolean = false,
    val diagnosing: Boolean = false,
    val health: ServerHealth? = null,
    val report: DiagnosticReport? = null,
    val message: String? = null,
    val error: String? = null,
    val errorHint: String? = null,
    val savedAt: Long? = null,
)

/**
 * Ajustes de conexión.
 *
 * "Guardar y probar" normaliza la URL (`10.0.2.2:8000` → `http://10.0.2.2:8000/api/v1/`),
 * la persiste y consulta `/health` para confirmar que el backend responde antes de
 * dar el cambio por bueno.
 */
class SettingsViewModel(
    private val settingsStore: SettingsStore,
    private val repository: AuraSyncRepository,
    private val onConfigSaved: (ServerConfig) -> Unit,
) : ViewModel() {

    private val _state = MutableStateFlow(SettingsUiState())
    val state: StateFlow<SettingsUiState> = _state.asStateFlow()

    init {
        viewModelScope.launch {
            val config = settingsStore.current()
            _state.update {
                it.copy(
                    loading = false,
                    baseUrl = config.baseUrl,
                    timeoutSeconds = config.timeoutSeconds.toString(),
                    retries = config.retries,
                    engine = config.preferredEngine,
                )
            }
        }
    }

    fun onBaseUrlChange(value: String) = _state.update {
        it.copy(baseUrl = value, urlError = null, error = null, errorHint = null, report = null)
    }

    fun onTimeoutChange(value: String) = _state.update { it.copy(timeoutSeconds = value.filter(Char::isDigit)) }

    fun onRetriesChange(value: Int) = _state.update { it.copy(retries = value.coerceIn(0, ServerConfig.MAX_RETRIES)) }

    fun onEngineChange(value: String) = _state.update { it.copy(engine = value) }

    fun dismissMessage() = _state.update {
        it.copy(message = null, error = null, errorHint = null, report = null)
    }

    fun save(testAfterSave: Boolean = false) {
        val current = _state.value
        val normalized = BaseUrl.normalize(current.baseUrl)
        if (normalized == null) {
            _state.update { it.copy(urlError = "Escribe una URL válida, por ejemplo http://192.168.1.20:8000") }
            return
        }
        val timeout = current.timeoutSeconds.toLongOrNull()
            ?.coerceIn(30, ServerConfig.MAX_TIMEOUT_SECONDS)
            ?: ServerConfig.DEFAULT_TIMEOUT_SECONDS
        val config = ServerConfig(
            baseUrl = normalized,
            timeoutSeconds = timeout,
            retries = current.retries,
            preferredEngine = current.engine,
        )

        viewModelScope.launch {
            settingsStore.save(config)
            onConfigSaved(config)
            _state.update {
                it.copy(
                    baseUrl = normalized,
                    timeoutSeconds = timeout.toString(),
                    savedAt = System.currentTimeMillis(),
                    message = "Ajustes guardados.",
                    urlError = null,
                )
            }
            if (testAfterSave) probe()
        }
    }

    /** Consulta `/health` con la configuración ya guardada. */
    fun probe() {
        if (_state.value.testing) return
        _state.update { it.copy(testing = true, error = null, errorHint = null, message = null, health = null) }
        viewModelScope.launch {
            when (val result = repository.health()) {
                is ApiResult.Success -> _state.update {
                    it.copy(testing = false, health = result.value, message = "Conexión correcta.")
                }

                is ApiResult.Failure -> _state.update {
                    it.copy(
                        testing = false,
                        error = result.error.message,
                        errorHint = result.error.hint,
                    )
                }
            }
        }
    }

    /**
     * Analiza la conexión paso a paso.
     *
     * Es lo que se pulsa cuando "Guardar y probar" falla: distingue entre "el
     * servidor no existe en esa IP", "el puerto está cerrado" y "el servidor está
     * pero degradado", que se arreglan de formas muy distintas.
     */
    fun diagnose() {
        if (_state.value.diagnosing) return
        _state.update { it.copy(diagnosing = true, error = null, errorHint = null, message = null) }
        viewModelScope.launch {
            val report = repository.diagnose()
            _state.update {
                it.copy(
                    diagnosing = false,
                    report = report,
                    error = report.firstFailure?.let { step -> "${step.label}: ${step.detail}" },
                    errorHint = report.firstFailure?.let { report.advice.firstOrNull() },
                    message = if (report.reachable) "Diagnóstico completado: el servidor responde." else null,
                )
            }
        }
    }
}
