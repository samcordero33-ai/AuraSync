package com.aurasync.app.data

import com.aurasync.app.core.ApiResult
import com.aurasync.app.data.repository.NetworkAuraSyncRepository
import com.aurasync.app.domain.model.ServerConfig
import java.io.File
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.delay
import kotlinx.coroutines.test.runTest
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

/**
 * Tests de contrato contra un servidor HTTP falso: verifican rutas, parseo de
 * `snake_case` y traducción de errores, sin levantar el backend de Python.
 */
@OptIn(ExperimentalCoroutinesApi::class)
class NetworkAuraSyncRepositoryTest {

    private lateinit var server: MockWebServer

    @Before
    fun setUp() {
        server = MockWebServer()
        server.start()
    }

    @After
    fun tearDown() {
        server.shutdown()
    }

    private fun repository(retries: Int = 0): NetworkAuraSyncRepository =
        NetworkAuraSyncRepository(
            configProvider = {
                ServerConfig(
                    baseUrl = server.url("/api/v1/").toString(),
                    timeoutSeconds = 30,
                    retries = retries,
                )
            },
        )

    @Test
    fun `parses health response into domain model`() = runTest {
        server.enqueue(
            MockResponse().setResponseCode(200).setBody(
                """
                {
                  "status": "ok",
                  "app": "AuraSync",
                  "version": "3.0.0",
                  "uptime_seconds": 12.5,
                  "engine": {"engine": "htdemucs", "ready": true},
                  "voice": {"engine": "dsp", "profiles": 3, "ready": true, "f0_method": "pyin"},
                  "storage": {"active_jobs": 1, "free_disk_gb": 42.0}
                }
                """.trimIndent(),
            ),
        )

        val result = repository().health()

        assertTrue(result is ApiResult.Success)
        val health = (result as ApiResult.Success).value
        assertEquals("ok", health.status)
        assertEquals("htdemucs", health.engine)
        assertEquals(3, health.profiles)
        assertEquals("pyin", health.f0Method)
        assertEquals("/api/v1/health", server.takeRequest().path)
    }

    @Test
    fun `uploads multipart and returns job id`() = runTest {
        server.enqueue(
            MockResponse().setResponseCode(201).setBody(
                """{"job_id":"abc123","filename":"demo.wav","size_bytes":10,"sha256":"ff"}""",
            ),
        )
        val file = File.createTempFile("demo", ".wav").apply {
            writeBytes(ByteArray(10))
            deleteOnExit()
        }
        val progress = mutableListOf<Int>()

        val result = repository().uploadAudio(file, "demo.wav", "audio/wav") { progress += it }

        assertTrue(result is ApiResult.Success)
        assertEquals("abc123", (result as ApiResult.Success).value.jobId)
        assertEquals(listOf(100), progress)

        val request = server.takeRequest()
        assertEquals("/api/v1/audio/upload", request.path)
        assertTrue(request.body.readUtf8().contains("demo.wav"))
    }

    @Test
    fun `polls conversion until completed`() = runTest {
        server.enqueue(
            MockResponse().setResponseCode(200).setBody(
                """{"job_id":"abc123","status":"processing","progress":40,"stage":"converting"}""",
            ),
        )
        server.enqueue(
            MockResponse().setResponseCode(200).setBody(
                """
                {
                  "job_id": "abc123",
                  "status": "completed",
                  "progress": 100,
                  "stage": "completed",
                  "result": {
                    "voice_id": "narrador",
                    "engine": "dsp",
                    "f0_method": "pyin",
                    "duration_ms": 12000,
                    "pitch_semitones_applied": 4.0,
                    "max_offset_error_ms": 0.0
                  }
                }
                """.trimIndent(),
            ),
        )
        val updates = mutableListOf<Int>()

        val result = repository().awaitConversion(
            jobId = "abc123",
            timeoutMs = 5_000,
            pollIntervalMs = 1,
        ) { progress, _ -> updates += progress }

        assertTrue(result is ApiResult.Success)
        val outcome = (result as ApiResult.Success).value
        assertEquals("dsp", outcome.engine)
        assertEquals(4.0, outcome.pitchSemitonesApplied, 0.001)
        assertEquals(listOf(40, 100), updates)
    }

    @Test
    fun `maps 503 to a retryable domain error`() = runTest {
        server.enqueue(
            MockResponse().setResponseCode(503).setBody(
                """{"code":"engine_unavailable","message":"Motor no disponible"}""",
            ),
        )

        val result = repository().separate("abc123")

        assertTrue(result is ApiResult.Failure)
        val error = (result as ApiResult.Failure).error
        assertEquals(503, error.httpStatus)
        assertEquals("Motor no disponible", error.message)
        assertTrue(error.retryable)
    }

    @Test
    fun `reports failed conversion with server message`() = runTest {
        server.enqueue(
            MockResponse().setResponseCode(200).setBody(
                """
                {
                  "job_id": "abc123",
                  "status": "failed",
                  "progress": 60,
                  "stage": "failed",
                  "error": {"code": "conversion_failed", "message": "El modelo no cargó"}
                }
                """.trimIndent(),
            ),
        )

        val result = repository().awaitConversion("abc123", timeoutMs = 5_000, pollIntervalMs = 1)

        assertTrue(result is ApiResult.Failure)
        assertEquals("El modelo no cargó", (result as ApiResult.Failure).error.message)
    }

    @Test
    fun `retries idempotent calls when the server fails`() = runTest {
        server.enqueue(MockResponse().setResponseCode(500).setBody("""{"message":"boom"}"""))
        server.enqueue(
            MockResponse().setResponseCode(200).setBody(
                """{"profiles":[],"total":0,"index_backend":"numpy"}""",
            ),
        )

        val result = repository(retries = 1).voiceProfiles()

        assertTrue(result is ApiResult.Success)
        assertNotNull((result as ApiResult.Success).value)
        assertEquals(2, server.requestCount)
    }

    @Test
    fun `builds absolute download url from relative path`() {
        val url = repository().absoluteUrl("/api/v1/audio/jobs/abc/mix")
        assertTrue(url.endsWith("/api/v1/audio/jobs/abc/mix"))
        assertTrue(url.startsWith("http://"))
    }

    /**
     * Al arrancar, la URL guardada en DataStore llega unos milisegundos después
     * que el primer ViewModel. Sin esperarla, la primera petición saldría contra
     * la URL por defecto y la app mostraría un error de conexión inexistente.
     */
    @Test
    fun `waits for the stored configuration before the first request`() = runTest {
        server.enqueue(
            MockResponse().setResponseCode(200).setBody(
                """{"status":"ok","app":"AuraSync","version":"3.0.0"}""",
            ),
        )
        var config = ServerConfig(baseUrl = "http://10.0.2.2:8000/api/v1/", retries = 0)
        val repository = NetworkAuraSyncRepository(
            configProvider = { config },
            awaitConfig = {
                // Simula la lectura de DataStore: cuando termina, ya hay URL buena.
                delay(50)
                config = ServerConfig(baseUrl = server.url("/api/v1/").toString(), retries = 0)
            },
        )

        val result = repository.health()

        assertTrue(result is ApiResult.Success)
        assertEquals("/api/v1/health", server.takeRequest().path)
    }
}
