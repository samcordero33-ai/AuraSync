package com.aurasync.app.core

import com.google.gson.JsonParseException
import java.io.IOException
import java.net.ConnectException
import java.net.NoRouteToHostException
import java.net.PortUnreachableException
import java.net.SocketTimeoutException
import java.net.UnknownHostException
import javax.net.ssl.SSLException
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import retrofit2.HttpException

/**
 * Resultado de una operación de red.
 *
 * La app nunca propaga excepciones de transporte a la UI: todo se traduce a
 * [Failure] con un mensaje en español y una marca de reintentable, para que las
 * pantallas decidan si ofrecen "Reintentar" o un error definitivo.
 */
sealed interface ApiResult<out T> {
    data class Success<T>(val value: T) : ApiResult<T>
    data class Failure(val error: ApiError) : ApiResult<Nothing>
}

/** Valor si la llamada fue bien, `null` si falló. */
val <T> ApiResult<T>.valueOrNull: T?
    get() = (this as? ApiResult.Success)?.value

/** Error si la llamada falló, `null` si fue bien. */
val <T> ApiResult<T>.errorOrNull: ApiError?
    get() = (this as? ApiResult.Failure)?.error

inline fun <T> ApiResult<T>.onSuccess(block: (T) -> Unit): ApiResult<T> {
    if (this is ApiResult.Success) block(value)
    return this
}

inline fun <T> ApiResult<T>.onFailure(block: (ApiError) -> Unit): ApiResult<T> {
    if (this is ApiResult.Failure) block(error)
    return this
}

/** Error de red ya normalizado para mostrarse tal cual en la interfaz. */
data class ApiError(
    val kind: Kind,
    val message: String,
    val httpStatus: Int? = null,
    val retryable: Boolean = false,
    /** Consejo accionable para el usuario; la UI lo muestra bajo el mensaje. */
    val hint: String? = null,
) {
    enum class Kind {
        /** El host o el puerto no responden: no es lentitud, es inalcanzable. */
        UNREACHABLE,
        NETWORK,
        TIMEOUT,
        HTTP,
        SERIALIZATION,
        UNKNOWN,
    }

    companion object {
        /**
         * Traduce excepciones de Retrofit/OkHttp a errores de dominio.
         *
         * El backend devuelve `{code, message}` en los errores; cuando el cuerpo
         * no está disponible se usa el mensaje por defecto del código HTTP.
         *
         * @param target URL base contra la que se hizo la petición. Se usa para
         *   escribir mensajes que digan *qué* dirección falló, en lugar de un
         *   genérico "sin conexión".
         */
        fun from(throwable: Throwable, target: String? = null): ApiError {
            val where = target?.trimEnd('/')?.takeIf { it.isNotBlank() }
            val hint = hintsFor(where)

            return when {
                // Antes que SocketTimeoutException: OkHttp envuelve el timeout de
                // conexión en un ConnectException con causa SocketTimeoutException.
                isConnectFailure(throwable) -> ApiError(
                    kind = Kind.UNREACHABLE,
                    message = "No se pudo abrir la conexión con " +
                        (where ?: "el servidor") + ". Nadie responde en esa dirección.",
                    hint = hint,
                    retryable = false,
                )

                throwable is SocketTimeoutException -> ApiError(
                    kind = Kind.TIMEOUT,
                    message = "El servidor tardó demasiado en responder" +
                        (where?.let { " ($it)" } ?: "") +
                        ". El procesamiento puede seguir en curso.",
                    hint = "Si el trabajo era largo, vuelve al proyecto en unos minutos: " +
                        "el servidor sigue trabajando aunque la app deje de esperar.",
                    retryable = true,
                )

                throwable is UnknownHostException -> ApiError(
                    kind = Kind.NETWORK,
                    message = "No se encontró el servidor " + (where ?: "") + ".",
                    hint = hint,
                    retryable = false,
                )

                throwable is IOException -> ApiError(
                    kind = Kind.NETWORK,
                    message = "Se cortó la conexión con " + (where ?: "el servidor") +
                        " antes de terminar.",
                    hint = "Comprueba la red Wi-Fi y que el backend siga encendido.",
                    retryable = true,
                )

                throwable is JsonParseException -> ApiError(
                    kind = Kind.SERIALIZATION,
                    message = "La respuesta del servidor no tiene el formato esperado.",
                    hint = "Suele indicar que la URL apunta a otro servicio: comprueba que " +
                        "termine en /api/v1/.",
                )

                throwable is HttpException -> fromHttp(throwable.code(), throwable.message())

                else -> ApiError(
                    kind = Kind.UNKNOWN,
                    message = throwable.message ?: "Ocurrió un error inesperado.",
                )
            }
        }

        /**
         * ¿El fallo es de *alcance* del servidor (DNS, TCP, TLS) y no de lentitud?
         *
         * Distinguirlo importa: reintentar tres veces una IP inalcanzable solo hace
         * esperar al usuario un minuto para leer el mismo error.
         */
        fun isConnectFailure(throwable: Throwable): Boolean {
            var current: Throwable? = throwable
            var depth = 0
            while (current != null && depth < 6) {
                when (current) {
                    is ConnectException, is NoRouteToHostException, is PortUnreachableException ->
                        return true

                    is SocketTimeoutException -> {
                        val message = current.message.orEmpty().lowercase()
                        if ("connect" in message || "failed to connect" in message) return true
                    }

                    is SSLException -> return true
                }
                current = current.cause
                depth++
            }
            return false
        }

        /** Consejos concretos según el host que se está intentando alcanzar. */
        fun hintsFor(target: String?): String? {
            val host = target?.toHttpUrlOrNull()?.host?.lowercase() ?: return null
            return when {
                host == "10.0.2.2" || host == "10.0.2.3" ->
                    "10.0.2.2 solo existe dentro del emulador de Android. En un móvil o " +
                        "tablet real escribe la IP del ordenador en la red local " +
                        "(por ejemplo http://192.168.1.20:8000)."

                host == "10.0.3.2" ->
                    "10.0.3.2 es el alias del equipo anfitrión en Genymotion, no en el AVD " +
                        "de Android Studio."

                host == "127.0.0.1" || host == "localhost" ->
                    "127.0.0.1 apunta al propio dispositivo, no a tu ordenador. Usa la IP " +
                        "de la red local o 10.0.2.2 si estás en el emulador."

                else ->
                    "Comprueba que el backend escucha en 0.0.0.0:8000 (make run), que el " +
                        "firewall permite el puerto y que el dispositivo está en la misma " +
                        "red Wi-Fi."
            }
        }

        /** Mensajes alineados con los códigos documentados de la API. */
        fun fromHttp(status: Int, serverMessage: String? = null): ApiError {
            val fallback = when (status) {
                400 -> "La petición no es válida."
                403 -> "Ruta fuera del directorio de datos del servidor."
                404 -> "El trabajo o el recurso ya no existe en el servidor."
                409 -> "Ya hay una conversión en curso para este trabajo."
                413 -> "El archivo supera el tamaño máximo permitido."
                415 -> "Formato no soportado. Usa WAV, MP3, FLAC, MP4 o MKV."
                422 -> "El audio no se pudo procesar."
                500 -> "El servidor falló al procesar el audio."
                503 -> "El motor necesario no está disponible en el servidor."
                else -> "Error del servidor ($status)."
            }
            return ApiError(
                kind = Kind.HTTP,
                message = serverMessage?.takeIf { it.isNotBlank() } ?: fallback,
                httpStatus = status,
                retryable = status >= 500,
            )
        }
    }
}
