package com.aurasync.app.data.local

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.longPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import com.aurasync.app.domain.model.ProjectRecord
import com.aurasync.app.domain.model.ProjectStatus
import com.aurasync.app.domain.model.ServerConfig
import com.google.gson.Gson
import com.google.gson.reflect.TypeToken
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.map

/** Configuración de conexión persistida. */
interface SettingsStore {
    val config: Flow<ServerConfig>
    suspend fun current(): ServerConfig
    suspend fun save(config: ServerConfig)
}

/** Historial de proyectos persistido en el dispositivo. */
interface ProjectStore {
    val projects: Flow<List<ProjectRecord>>
    suspend fun get(jobId: String): ProjectRecord?
    suspend fun upsert(record: ProjectRecord)
    suspend fun remove(jobId: String)
}

private val Context.settingsDataStore: DataStore<Preferences> by preferencesDataStore("aurasync_settings")
private val Context.projectsDataStore: DataStore<Preferences> by preferencesDataStore("aurasync_projects")

class DataStoreSettingsStore(
    private val context: Context,
    private val defaultBaseUrl: String,
) : SettingsStore {

    private object Keys {
        val baseUrl = stringPreferencesKey("base_url")
        val timeout = longPreferencesKey("timeout_seconds")
        val retries = intPreferencesKey("retries")
        val engine = stringPreferencesKey("preferred_engine")
    }

    override val config: Flow<ServerConfig> = context.settingsDataStore.data.map { prefs ->
        ServerConfig(
            baseUrl = prefs[Keys.baseUrl] ?: defaultBaseUrl,
            timeoutSeconds = prefs[Keys.timeout] ?: ServerConfig.DEFAULT_TIMEOUT_SECONDS,
            retries = prefs[Keys.retries] ?: 2,
            preferredEngine = prefs[Keys.engine] ?: "auto",
        )
    }

    override suspend fun current(): ServerConfig = config.first()

    override suspend fun save(config: ServerConfig) {
        context.settingsDataStore.edit { prefs ->
            prefs[Keys.baseUrl] = config.baseUrl
            prefs[Keys.timeout] = config.timeoutSeconds
            prefs[Keys.retries] = config.retries
            prefs[Keys.engine] = config.preferredEngine
        }
    }
}

/**
 * Historial local en DataStore.
 *
 * Se guarda como JSON en una sola clave: el historial es pequeño (máximo
 * [MAX_PROJECTS]) y así evitamos introducir Room para una lista de metadatos.
 */
class DataStoreProjectStore(
    private val context: Context,
    private val gson: Gson = Gson(),
) : ProjectStore {

    private object Keys {
        val projects = stringPreferencesKey("projects_json")
    }

    private val type = object : TypeToken<List<ProjectRecordJson>>() {}.type

    override val projects: Flow<List<ProjectRecord>> = context.projectsDataStore.data.map { prefs ->
        decode(prefs[Keys.projects])
    }

    override suspend fun get(jobId: String): ProjectRecord? =
        projects.first().firstOrNull { it.jobId == jobId }

    override suspend fun upsert(record: ProjectRecord) {
        context.projectsDataStore.edit { prefs ->
            val current = decode(prefs[Keys.projects])
            val updated = (listOf(record) + current.filterNot { it.jobId == record.jobId })
                .sortedByDescending { it.updatedAt }
                .take(MAX_PROJECTS)
            prefs[Keys.projects] = gson.toJson(updated)
        }
    }

    override suspend fun remove(jobId: String) {
        context.projectsDataStore.edit { prefs ->
            val updated = decode(prefs[Keys.projects]).filterNot { it.jobId == jobId }
            prefs[Keys.projects] = gson.toJson(updated)
        }
    }

    private fun decode(json: String?): List<ProjectRecord> {
        if (json.isNullOrBlank()) return emptyList()
        return runCatching { gson.fromJson<List<ProjectRecordJson>>(json, type) }
            .getOrDefault(emptyList())
            .mapNotNull { it?.toRecord() }
    }

    /**
     * Espejo de [ProjectRecord] con todos los campos anulables: Gson escribe `null`
     * cuando el JSON viene de una versión anterior del modelo y así la UI nunca
     * recibe un enum nulo.
     */
    private data class ProjectRecordJson(
        val jobId: String? = null,
        val fileName: String? = null,
        val createdAt: Long? = null,
        val updatedAt: Long? = null,
        val status: ProjectStatus? = null,
        val voiceId: String? = null,
        val voiceName: String? = null,
        val targetLanguage: String? = null,
        val mixUrl: String? = null,
        val durationMs: Long? = null,
        val error: String? = null,
    ) {
        fun toRecord(): ProjectRecord? {
            val id = jobId ?: return null
            val created = createdAt ?: 0L
            return ProjectRecord(
                jobId = id,
                fileName = fileName ?: "audio",
                createdAt = created,
                updatedAt = updatedAt ?: created,
                status = status ?: ProjectStatus.FAILED,
                voiceId = voiceId.orEmpty(),
                voiceName = voiceName.orEmpty(),
                targetLanguage = targetLanguage ?: "es-419",
                mixUrl = mixUrl,
                durationMs = durationMs ?: 0L,
                error = error,
            )
        }
    }

    private companion object {
        const val MAX_PROJECTS = 50
    }
}
