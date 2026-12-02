package com.aurasync.app.core

import com.google.gson.JsonParseException
import java.io.IOException
import java.net.SocketTimeoutException
import java.net.UnknownHostException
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
) {
    enum class Kind { NETWORK, TIMEOUT, HTTP, SERIALIZATION, UNKNOWN }

    companion object {
        /**
         * Traduce excepciones de Retrofit/OkHttp a errores de dominio.
         *
         * El backend devuelve `{code, message}` en los errores; cuando el cuerpo
         * no está disponible se usa el mensaje por defecto del código HTTP.
         */
        fun from(throwable: Throwable): ApiError = when (throwable) {
            is SocketTimeoutException -> ApiError(
                kind = Kind.TIMEOUT,
                message = "El servidor tardó demasiado en responder. El procesamiento puede seguir en curso.",
                retryable = true,
            )

            is UnknownHostException -> ApiError(
                kind = Kind.NETWORK,
                message = "No se encontró el servidor. Revisa la URL en Ajustes y que esté encendido.",
                retryable = true,
            )

            is IOException -> ApiError(
                kind = Kind.NETWORK,
                message = "Sin conexión con el backend. Comprueba la red e inténtalo de nuevo.",
                retryable = true,
            )

            is JsonParseException -> ApiError(
                kind = Kind.SERIALIZATION,
                message = "La respuesta del servidor no tiene el formato esperado.",
            )

            is HttpException -> fromHttp(throwable.code(), throwable.message())

            else -> ApiError(
                kind = Kind.UNKNOWN,
                message = throwable.message ?: "Ocurrió un error inesperado.",
            )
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
