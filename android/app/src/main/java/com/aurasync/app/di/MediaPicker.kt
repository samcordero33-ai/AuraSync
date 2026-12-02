package com.aurasync.app.di

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import java.io.File
import java.util.UUID
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/** Archivo elegido por el usuario, ya materializado en caché para poder subirlo. */
data class PickedMedia(
    val uri: String,
    val file: File,
    val fileName: String,
    val mimeType: String,
    val sizeBytes: Long,
)

/**
 * Copia el contenido del `content://` de SAF a un archivo temporal propio.
 *
 * Retrofit necesita un [File] con longitud conocida para calcular el progreso de
 * subida; además así el archivo sobrevive si el usuario cambia de pantalla.
 */
interface MediaPicker {
    suspend fun import(uri: String): PickedMedia?
    fun clear()
}

class AndroidMediaPicker(private val context: Context) : MediaPicker {

    private val uploadDir: File
        get() = File(context.cacheDir, "uploads").apply { mkdirs() }

    override suspend fun import(uri: String): PickedMedia? = withContext(Dispatchers.IO) {
        val parsed = runCatching { Uri.parse(uri) }.getOrNull() ?: return@withContext null
        val resolver = context.contentResolver
        val name = queryName(parsed) ?: "audio_${System.currentTimeMillis()}"
        val mime = resolver.getType(parsed) ?: guessMime(name)
        val target = File(uploadDir, "${UUID.randomUUID()}_${name.substringAfterLast('/')}")

        val copied = runCatching {
            resolver.openInputStream(parsed)?.use { input ->
                target.outputStream().use { output -> input.copyTo(output, DEFAULT_BUFFER) }
            } ?: return@withContext null
        }.isSuccess

        if (!copied) {
            target.delete()
            return@withContext null
        }

        PickedMedia(
            uri = uri,
            file = target,
            fileName = name,
            mimeType = mime,
            sizeBytes = target.length(),
        )
    }

    override fun clear() {
        runCatching { uploadDir.listFiles()?.forEach { it.delete() } }
    }

    private fun queryName(uri: Uri): String? = runCatching {
        context.contentResolver.query(uri, null, null, null, null)?.use { cursor ->
            val index = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
            if (index >= 0 && cursor.moveToFirst()) cursor.getString(index) else null
        }
    }.getOrNull()

    private fun guessMime(name: String): String = when (name.substringAfterLast('.', "").lowercase()) {
        "wav" -> "audio/wav"
        "mp3" -> "audio/mpeg"
        "flac" -> "audio/flac"
        "m4a" -> "audio/mp4"
        "ogg" -> "audio/ogg"
        "mp4" -> "video/mp4"
        "mkv" -> "video/x-matroska"
        "mov" -> "video/quicktime"
        "webm" -> "video/webm"
        else -> "application/octet-stream"
    }

    private companion object {
        const val DEFAULT_BUFFER = 64 * 1024
    }
}
