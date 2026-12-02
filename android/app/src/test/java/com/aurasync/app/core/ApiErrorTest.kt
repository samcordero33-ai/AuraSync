package com.aurasync.app.core

import java.net.ConnectException
import java.net.SocketTimeoutException
import java.net.UnknownHostException
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * La diferencia entre "el servidor tarda" y "no llego al servidor" decide si el
 * usuario espera o arregla la URL. Estos tests fijan esa distinción.
 */
class ApiErrorTest {

    @Test
    fun `connect timeout is unreachable and not retried`() {
        val timeout = SocketTimeoutException("failed to connect to /10.0.2.2:8000")

        val error = ApiError.from(timeout, target = "http://10.0.2.2:8000/api/v1/")

        assertEquals(ApiError.Kind.UNREACHABLE, error.kind)
        assertFalse("reintentar una IP inalcanzable solo hace esperar", error.retryable)
        assertTrue(error.message.contains("10.0.2.2:8000"))
    }

    @Test
    fun `okhttp connect timeout wrapped in ConnectException is unreachable`() {
        val wrapped = ConnectException("Failed to connect to /192.168.1.20:8000").apply {
            initCause(SocketTimeoutException("connect timed out"))
        }

        assertEquals(
            ApiError.Kind.UNREACHABLE,
            ApiError.from(wrapped, target = "http://192.168.1.20:8000/api/v1/").kind,
        )
    }

    @Test
    fun `read timeout is still a timeout with the long job explanation`() {
        val error = ApiError.from(
            SocketTimeoutException("timeout"),
            target = "http://192.168.1.20:8000/api/v1/",
        )

        assertEquals(ApiError.Kind.TIMEOUT, error.kind)
        assertTrue(error.retryable)
        assertTrue(error.message.contains("tardó demasiado"))
    }

    @Test
    fun `unknown host explains what to fix`() {
        val error = ApiError.from(
            UnknownHostException("nas.local"),
            target = "http://nas.local:8000/api/v1/",
        )

        assertEquals(ApiError.Kind.NETWORK, error.kind)
        assertNotNull(error.hint)
    }

    @Test
    fun `emulator alias gets a device specific hint`() {
        val hint = ApiError.hintsFor("http://10.0.2.2:8000/api/v1/")

        assertNotNull(hint)
        assertTrue(hint!!.contains("emulador"))
        assertTrue(hint.contains("IP del ordenador"))
    }

    @Test
    fun `loopback gets a hint about the phone itself`() {
        val hint = ApiError.hintsFor("http://127.0.0.1:8000/api/v1/")

        assertNotNull(hint)
        assertTrue(hint!!.contains("propio dispositivo"))
    }

    @Test
    fun `lan address gets the firewall and binding hint`() {
        val hint = ApiError.hintsFor("http://192.168.1.20:8000/api/v1/")

        assertNotNull(hint)
        assertTrue(hint!!.contains("0.0.0.0"))
    }

    @Test
    fun `http errors keep the server message`() {
        val error = ApiError.fromHttp(409, "Ya hay una conversión en curso")

        assertEquals(ApiError.Kind.HTTP, error.kind)
        assertEquals(409, error.httpStatus)
        assertEquals("Ya hay una conversión en curso", error.message)
        assertFalse(error.retryable)
    }

    @Test
    fun `5xx errors are retryable`() {
        assertTrue(ApiError.fromHttp(503).retryable)
    }
}
