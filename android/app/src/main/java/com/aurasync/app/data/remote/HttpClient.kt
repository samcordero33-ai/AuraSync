package com.aurasync.app.data.remote

import java.io.File
import java.util.concurrent.TimeUnit
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import okhttp3.MediaType
import okhttp3.OkHttpClient
import okhttp3.RequestBody
import okhttp3.logging.HttpLoggingInterceptor
import okio.BufferedSink
import retrofit2.Retrofit
import retrofit2.converter.gson.GsonConverterFactory
import com.google.gson.FieldNamingPolicy
import com.google.gson.GsonBuilder

/** Normalización y validación de la URL base que el usuario escribe en Ajustes. */
object BaseUrl {

    /**
     * Devuelve la URL lista para Retrofit (siempre terminada en `/api/v1/`) o
     * `null` si no es una URL http(s) válida.
     *
     * Acepta lo que la gente escribe de verdad:
     * `10.0.2.2:8000`, `http://192.168.1.5:8000/api/v1`, `https://host/`…
     */
    fun normalize(raw: String): String? {
        val trimmed = raw.trim()
        if (trimmed.isEmpty()) return null
        val withScheme = when {
            trimmed.startsWith("http://", ignoreCase = true) -> trimmed
            trimmed.startsWith("https://", ignoreCase = true) -> trimmed
            else -> "http://$trimmed"
        }
        val url = withScheme.toHttpUrlOrNull() ?: return null
        if (url.host.isBlank()) return null

        val path = url.encodedPath.trimEnd('/')
        val basePath = when {
            path.endsWith("/api/v1") -> path
            path.contains("/api/v1/") -> path.substringBefore("/api/v1/") + "/api/v1"
            else -> "$path/api/v1"
        }
        return url.newBuilder()
            .encodedPath(if (basePath.endsWith("/")) basePath else "$basePath/")
            .query(null)
            .fragment(null)
            .build()
            .toString()
    }

    /** Une una URL relativa devuelta por la API (`/api/v1/...`) con la base. */
    fun resolve(baseUrl: String, relative: String): String {
        if (relative.startsWith("http://", true) || relative.startsWith("https://", true)) return relative
        val origin = baseUrl.toHttpUrlOrNull()?.newBuilder()?.encodedPath("/")?.query(null)?.build()
            ?: return relative
        return origin.toString().trimEnd('/') + "/" + relative.trimStart('/')
    }
}

/** `RequestBody` de archivo que informa del progreso real de subida. */
class ProgressRequestBody(
    private val file: File,
    private val contentType: MediaType?,
    private val onProgress: (percent: Int) -> Unit,
) : RequestBody() {

    override fun contentType(): MediaType? = contentType

    override fun contentLength(): Long = file.length()

    override fun writeTo(sink: BufferedSink) {
        val total = file.length().coerceAtLeast(1L)
        var uploaded = 0L
        var lastPercent = -1
        file.inputStream().use { input ->
            val buffer = ByteArray(DEFAULT_BUFFER)
            while (true) {
                val read = input.read(buffer)
                if (read == -1) break
                sink.write(buffer, 0, read)
                uploaded += read
                val percent = ((uploaded * 100) / total).toInt().coerceIn(0, 100)
                if (percent != lastPercent) {
                    lastPercent = percent
                    onProgress(percent)
                }
            }
        }
        sink.flush()
        if (lastPercent < 100) onProgress(100)
    }

    private companion object {
        const val DEFAULT_BUFFER = 8 * 1024
    }
}

/** Construye el cliente Retrofit con timeouts de proceso largo. */
object ApiFactory {

    private val gson = GsonBuilder()
        .setFieldNamingPolicy(FieldNamingPolicy.LOWER_CASE_WITH_UNDERSCORES)
        .setLenient()
        .create()

    fun okHttp(timeoutSeconds: Long, debugLogging: Boolean): OkHttpClient {
        val builder = OkHttpClient.Builder()
            // La separación y la conversión pueden tardar minutos en CPU.
            .connectTimeout(CONNECT_TIMEOUT_SECONDS, TimeUnit.SECONDS)
            .writeTimeout(timeoutSeconds, TimeUnit.SECONDS)
            .readTimeout(timeoutSeconds, TimeUnit.SECONDS)
            .callTimeout(0, TimeUnit.SECONDS)
            .retryOnConnectionFailure(true)

        if (debugLogging) {
            builder.addInterceptor(
                HttpLoggingInterceptor().apply { level = HttpLoggingInterceptor.Level.BASIC },
            )
        }
        return builder.build()
    }

    /**
     * Cliente de vida corta para el diagnóstico de conexión.
     *
     * No sirve para el pipeline (los trabajos reales duran minutos), pero aquí
     * interesa lo contrario: responder en segundos con "no llego" en lugar de
     * dejar al usuario mirando un spinner.
     */
    fun diagnostic(): OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(DIAGNOSTIC_TIMEOUT_SECONDS, TimeUnit.SECONDS)
        .readTimeout(DIAGNOSTIC_TIMEOUT_SECONDS, TimeUnit.SECONDS)
        .callTimeout(DIAGNOSTIC_TIMEOUT_SECONDS + 2, TimeUnit.SECONDS)
        .retryOnConnectionFailure(false)
        .build()

    fun create(baseUrl: String, timeoutSeconds: Long, debugLogging: Boolean): AuraSyncApi =
        Retrofit.Builder()
            .baseUrl(baseUrl)
            .client(okHttp(timeoutSeconds, debugLogging))
            .addConverterFactory(GsonConverterFactory.create(gson))
            .build()
            .create(AuraSyncApi::class.java)

    /** Gson compartido para parsear respuestas sueltas del diagnóstico. */
    val diagnosticGson: com.google.gson.Gson get() = gson

    /**
     * Tiempo máximo para abrir el socket TCP.
     *
     * Diez segundos es el orden de magnitud de un TCP handshake en una red local
     * saturada; esperar más solo alarga el error sin cambiar el resultado.
     */
    const val CONNECT_TIMEOUT_SECONDS = 10L

    /** Tiempo máximo de cada comprobación del diagnóstico. */
    const val DIAGNOSTIC_TIMEOUT_SECONDS = 6L
}
