package com.aurasync.app.di

import android.content.Context
import com.aurasync.app.BuildConfig
import com.aurasync.app.data.local.DataStoreProjectStore
import com.aurasync.app.data.local.DataStoreSettingsStore
import com.aurasync.app.data.local.ProjectStore
import com.aurasync.app.data.local.SettingsStore
import com.aurasync.app.data.repository.AuraSyncRepository
import com.aurasync.app.data.repository.NetworkAuraSyncRepository
import com.aurasync.app.domain.model.ServerConfig
import com.aurasync.app.domain.pipeline.DubbingPipeline
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull

/**
 * Contenedor de dependencias manual (sin Hilt).
 *
 * La app es pequeña y un grafo explícito de una sola clase es más fácil de leer,
 * de testear y de compilar en CI que un procesador de anotaciones.
 */
class AppContainer(context: Context) {

    private val appContext: Context = context.applicationContext

    val settingsStore: SettingsStore =
        DataStoreSettingsStore(appContext, BuildConfig.DEFAULT_BASE_URL)

    val projectStore: ProjectStore = DataStoreProjectStore(appContext)

    val mediaPicker: MediaPicker = AndroidMediaPicker(appContext)

    /**
     * Espejo en memoria de la configuración para que el cliente Retrofit pueda
     * reconstruirse de forma síncrona cuando cambia la URL base.
     *
     * Arranca con el valor por defecto de compilación, pero [configReady] impide
     * que la primera petición salga antes de leer la URL guardada: si no, el
     * primer arranque tras cambiar de red usaría la dirección equivocada.
     */
    private val configState = MutableStateFlow(
        ServerConfig(baseUrl = BuildConfig.DEFAULT_BASE_URL),
    )

    private val configReady = CompletableDeferred<Unit>()

    init {
        CoroutineScope(SupervisorJob() + Dispatchers.IO).launch {
            settingsStore.config.collect {
                configState.value = it
                configReady.complete(Unit)
            }
        }
    }

    val repository: AuraSyncRepository by lazy {
        NetworkAuraSyncRepository(
            configProvider = { configState.value },
            debugLogging = BuildConfig.DEBUG,
            awaitConfig = { withTimeoutOrNull(CONFIG_WAIT_MS) { configReady.await() } },
        )
    }

    val pipeline: DubbingPipeline by lazy { DubbingPipeline(repository) }

    /** Refleja de inmediato un cambio de configuración guardado en Ajustes. */
    fun onConfigSaved(config: ServerConfig) {
        configState.value = config
        configReady.complete(Unit)
    }

    private companion object {
        /** Tope de espera: si DataStore no responde, la app reintenta con lo que tenga. */
        const val CONFIG_WAIT_MS = 2_000L
    }
}
