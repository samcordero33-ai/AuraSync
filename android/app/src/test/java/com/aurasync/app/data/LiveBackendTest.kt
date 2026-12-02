package com.aurasync.app.data

import com.aurasync.app.core.ApiResult
import com.aurasync.app.data.remote.BaseUrl
import com.aurasync.app.data.repository.NetworkAuraSyncRepository
import com.aurasync.app.domain.model.DiagnosticLevel
import com.aurasync.app.domain.model.ServerConfig
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Test

/**
 * Prueba de integración *opcional* contra un backend real.
 *
 * No corre en CI (no hay servidor levantado): se activa a mano para validar que
 * los DTO y el diagnóstico siguen hablando el mismo idioma que la API::
 *
 *     AURASYNC_ENGINE=mock uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 &
 *     cd android && AURASYNC_LIVE_URL=http://127.0.0.1:8000 \
 *       ./gradlew :app:testDebugUnitTest --tests "com.aurasync.app.data.LiveBackendTest"
 *
 * Sin `AURASYNC_LIVE_URL` los tests se marcan como *skipped*.
 */
class LiveBackendTest {

    private var baseUrl: String? = null

    @Before
    fun requireLiveBackend() {
        baseUrl = System.getenv("AURASYNC_LIVE_URL")?.let { BaseUrl.normalize(it) }
        assumeTrue("define AURASYNC_LIVE_URL para ejecutar la integración", baseUrl != null)
    }

    private fun repository() = NetworkAuraSyncRepository(
        configProvider = { ServerConfig(baseUrl = baseUrl!!, retries = 0) },
    )

    @Test
    fun `health parses the real payload`() = runBlocking {
        val result = repository().health()

        val health = (result as? ApiResult.Success)?.value
        assertNotNull("health falló: $result", health)
        assertTrue(health!!.version.isNotBlank())
        assertTrue(health.engine.isNotBlank())
        assertTrue(health.voiceEngine.isNotBlank())
    }

    @Test
    fun `voice profiles parse snake case ids`() = runBlocking {
        val result = repository().voiceProfiles()

        val profiles = (result as? ApiResult.Success)?.value
        assertNotNull("profiles falló: $result", profiles)
        assertTrue("el catálogo llega vacío", profiles!!.isNotEmpty())
        assertTrue(profiles.all { it.id.isNotBlank() && it.name.isNotBlank() })
    }

    @Test
    fun `diagnose walks every step against the live server`() = runBlocking {
        val report = repository().diagnose()

        assertTrue(
            "pasos: ${report.steps.joinToString { "${it.label}=${it.level}" }}",
            report.reachable,
        )
        assertEquals(
            listOf("URL", "Nombre", "TCP 127.0.0.1:8000", "HTTP /ping", "HTTP /health"),
            report.steps.map { it.label },
        )
        assertTrue(report.steps.none { it.level == DiagnosticLevel.FAIL })
        assertTrue("el diagnóstico debe medir tiempos", report.steps.any { it.millis != null })
    }

    @Test
    fun `diagnose points at the port when the server is not there`() = runBlocking {
        val dead = NetworkAuraSyncRepository(
            configProvider = { ServerConfig(baseUrl = "http://127.0.0.1:9/api/v1/", retries = 0) },
        )

        val report = dead.diagnose()

        assertFalse(report.reachable)
        assertTrue(report.firstFailure!!.label.startsWith("TCP 127.0.0.1:9"))
    }

    /**
     * El pipeline completo tal y como lo ejecuta la app: subida multipart,
     * separación, transcripción, traducción, conversión asíncrona y mezcla.
     * Es la prueba que detecta un DTO desincronizado del backend real.
     */
    @Test
    fun `full pipeline works end to end`() = runBlocking {
        val repository = repository()
        val file = toneWav(seconds = 1.0)

        val uploaded = repository.uploadAudio(file, "tono.wav", "audio/wav")
        assertTrue("subida: $uploaded", uploaded is ApiResult.Success)
        val jobId = (uploaded as ApiResult.Success).value.jobId
        assertTrue(jobId.isNotBlank())

        assertTrue("separación: ${repository.separate(jobId)}", repository.separate(jobId) is ApiResult.Success)

        val transcript = repository.transcribe(jobId)
        assertTrue("transcripción: $transcript", transcript is ApiResult.Success)
        val segments = (transcript as ApiResult.Success).value.segments
        assertTrue("la transcripción llegó vacía", segments.isNotEmpty())

        val translation = repository.translate(transcript.value, "es-419")
        assertTrue("traducción: $translation", translation is ApiResult.Success)

        val accepted = repository.requestConversion(jobId, voiceId = "neutro")
        assertTrue("conversión (202): $accepted", accepted is ApiResult.Success)

        val conversion = repository.awaitConversion(jobId, timeoutMs = 60_000, pollIntervalMs = 300)
        assertTrue("conversión: $conversion", conversion is ApiResult.Success)
        assertTrue((conversion as ApiResult.Success).value.durationMs > 0)

        val mix = repository.mix(jobId, "mp3")
        assertTrue("mezcla: $mix", mix is ApiResult.Success)
        val outcome = (mix as ApiResult.Success).value
        assertTrue("la URL del máster debe ser absoluta", outcome.downloadUrl.startsWith("http"))

        repository.deleteJob(jobId)
    }

    /** WAV PCM 16 bits mono con un tono de 440 Hz: no depende de archivos externos. */
    private fun toneWav(seconds: Double, sampleRate: Int = 16_000): java.io.File {
        val samples = (seconds * sampleRate).toInt()
        val dataSize = samples * 2
        val file = java.io.File.createTempFile("aurasync-tono", ".wav")
        file.outputStream().buffered().use { out ->
            fun le32(value: Int) = byteArrayOf(
                (value and 0xFF).toByte(),
                ((value shr 8) and 0xFF).toByte(),
                ((value shr 16) and 0xFF).toByte(),
                ((value shr 24) and 0xFF).toByte(),
            )
            fun le16(value: Int) = byteArrayOf(
                (value and 0xFF).toByte(),
                ((value shr 8) and 0xFF).toByte(),
            )
            out.write("RIFF".toByteArray())
            out.write(le32(36 + dataSize))
            out.write("WAVEfmt ".toByteArray())
            out.write(le32(16))
            out.write(le16(1))              // PCM
            out.write(le16(1))              // mono
            out.write(le32(sampleRate))
            out.write(le32(sampleRate * 2)) // byte rate
            out.write(le16(2))              // block align
            out.write(le16(16))             // bits
            out.write("data".toByteArray())
            out.write(le32(dataSize))
            for (i in 0 until samples) {
                val value = (kotlin.math.sin(2 * Math.PI * 440 * i / sampleRate) * 12_000).toInt()
                out.write(le16(value))
            }
        }
        return file
    }
}
