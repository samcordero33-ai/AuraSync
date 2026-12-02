package com.aurasync.app.data.remote

import com.aurasync.app.domain.model.DiagnosticLevel
import java.io.BufferedReader
import java.io.Closeable
import java.io.InputStreamReader
import java.io.PrintWriter
import java.net.ServerSocket
import java.net.Socket
import kotlin.concurrent.thread
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * El diagnóstico es la herramienta que el usuario pulsa cuando "no conecta":
 * tiene que señalar el paso exacto que falla, no un "error de red" genérico.
 *
 * Se prueba contra un servidor HTTP de juguete en `127.0.0.1` (sin red externa)
 * y contra un puerto cerrado.
 */
class ConnectionDoctorTest {

    @Test
    fun `reports a closed port as the failing step`() {
        val port = freePort()
        val report = ConnectionDoctor("http://127.0.0.1:$port/api/v1/").run()

        assertFalse(report.reachable)
        val failure = report.firstFailure
        assertNotNull(failure)
        assertEquals(DiagnosticLevel.FAIL, failure!!.level)
        assertTrue(failure.label.startsWith("TCP 127.0.0.1:$port"))
        assertTrue("debe decir qué arreglar", report.advice.isNotEmpty())
    }

    @Test
    fun `walks through every step against a healthy backend`() {
        FakeBackend().use { backend ->
            val report = ConnectionDoctor("http://127.0.0.1:${backend.port}/api/v1/").run()

            assertTrue(report.advice.joinToString(), report.reachable)
            assertEquals(
                listOf("URL", "Nombre", "TCP 127.0.0.1:${backend.port}", "HTTP /ping", "HTTP /health"),
                report.steps.map { it.label },
            )
            assertTrue(report.steps.last().detail.startsWith("ok"))
        }
    }

    @Test
    fun `a non AuraSync service on the port is reported as ping failure`() {
        FakeBackend(pingStatus = 404, pingBody = "{\"detail\":\"Not Found\"}").use { backend ->
            val report = ConnectionDoctor("http://127.0.0.1:${backend.port}/api/v1/").run()

            assertFalse(report.reachable)
            assertEquals("HTTP /ping", report.firstFailure?.label)
            assertTrue(report.advice.any { it.contains("AuraSync") })
        }
    }

    @Test
    fun `an invalid url fails before touching the network`() {
        val report = ConnectionDoctor("no es una url").run()

        assertEquals("URL", report.firstFailure?.label)
        assertEquals(1, report.steps.size)
    }

    @Test
    fun `base url without scheme is normalized before use`() {
        FakeBackend().use { backend ->
            val report = ConnectionDoctor("127.0.0.1:${backend.port}").run()

            assertTrue(report.steps.first().detail.endsWith("/api/v1/"))
            assertTrue(report.reachable)
        }
    }

    // ------------------------------------------------------------------
    // Utilidades
    // ------------------------------------------------------------------

    private fun freePort(): Int = ServerSocket(0).use { it.localPort }

    /**
     * Servidor HTTP mínimo: responde `/ping` y `/health` y cierra la conexión.
     * Suficiente para validar el diagnóstico sin depender del backend real.
     */
    private class FakeBackend(
        private val pingStatus: Int = 200,
        private val pingBody: String = """{"status":"ok","app":"AuraSync","version":"3.0.0"}""",
    ) : Closeable {

        private val server = ServerSocket(0)
        val port: Int = server.localPort
        private val worker = thread(isDaemon = true) { accept() }

        private fun accept() {
            while (!server.isClosed) {
                val socket = runCatching { server.accept() }.getOrNull() ?: return
                socket.use { respond(it) }
            }
        }

        private fun respond(socket: Socket) {
            val reader = BufferedReader(InputStreamReader(socket.getInputStream()))
            val requestLine = reader.readLine() ?: return
            while (true) {
                val line = reader.readLine() ?: break
                if (line.isEmpty()) break
            }
            val path = requestLine.split(" ").getOrElse(1) { "/" }
            val (status, body) = if (path.endsWith("/ping")) {
                pingStatus to pingBody
            } else {
                200 to HEALTH
            }
            val writer = PrintWriter(socket.getOutputStream(), false)
            writer.print(
                "HTTP/1.1 $status OK\r\n" +
                    "Content-Type: application/json\r\n" +
                    "Content-Length: ${body.toByteArray().size}\r\n" +
                    "Connection: close\r\n\r\n" +
                    body,
            )
            writer.flush()
        }

        override fun close() {
            runCatching { server.close() }
            worker.join(1_000)
        }

        private companion object {
            const val HEALTH = """{"status":"ok","app":"AuraSync","version":"3.0.0",
                "engine":{"engine":"mock","ready":true},
                "voice":{"engine":"dsp","profiles":2,"ready":true}}"""
        }
    }
}
