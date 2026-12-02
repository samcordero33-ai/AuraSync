package com.aurasync.app.domain

import com.aurasync.app.core.ApiError
import com.aurasync.app.core.ApiResult
import com.aurasync.app.data.FakeRepository
import com.aurasync.app.domain.model.PipelineStage
import com.aurasync.app.domain.model.StageState
import com.aurasync.app.domain.pipeline.DubbingPipeline
import com.aurasync.app.domain.pipeline.DubbingRequest
import com.aurasync.app.domain.pipeline.PipelineEvent
import java.io.File
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * El pipeline es la pieza que más se rompe al tocar la API: estos tests fijan el
 * orden de las llamadas, el corte ante el primer error y los eventos que ve la UI.
 */
@OptIn(ExperimentalCoroutinesApi::class)
class DubbingPipelineTest {

    private val request = DubbingRequest(
        file = File("/tmp/demo.wav"),
        fileName = "demo.wav",
        mimeType = "audio/wav",
        voiceId = "narrador",
        voiceName = "Narrador",
        targetLanguage = "es-419",
    )

    @Test
    fun `runs every stage in order and returns the mix`() = runTest {
        val repository = FakeRepository()
        val events = mutableListOf<PipelineEvent>()

        val result = DubbingPipeline(repository).run(request) { events += it }

        assertTrue("esperaba éxito, fue $result", result is ApiResult.Success)
        val outcome = (result as ApiResult.Success).value
        assertEquals("job-1", outcome.jobId)
        assertEquals(-16.0, outcome.mix.lufs!!, 0.001)

        assertEquals(
            listOf(
                "upload",
                "separate:job-1",
                "transcribe:job-1",
                "translate:es-419",
                "convert:job-1:narrador",
                "await:job-1",
                "mix:job-1",
            ),
            repository.calls,
        )

        // La UI recibe el job_id en cuanto existe, no al final.
        assertTrue(events.any { it is PipelineEvent.JobCreated && it.jobId == "job-1" })
        assertTrue(events.any { it is PipelineEvent.UploadProgress && it.percent == 100 })
    }

    @Test
    fun `stops at the first failing stage and reports it`() = runTest {
        val repository = FakeRepository(
            separateResult = ApiResult.Failure(ApiError(ApiError.Kind.HTTP, "Motor no disponible", 503)),
        )
        val events = mutableListOf<PipelineEvent>()

        val result = DubbingPipeline(repository).run(request) { events += it }

        assertTrue(result is ApiResult.Failure)
        assertEquals("Motor no disponible", (result as ApiResult.Failure).error.message)
        assertEquals(listOf("upload", "separate:job-1"), repository.calls)

        val failed = events.filterIsInstance<PipelineEvent.StageChanged>()
            .last { it.stage == PipelineStage.SEPARATE }
        assertEquals(StageState.FAILED, failed.state)
    }

    @Test
    fun `does not mix when the conversion fails`() = runTest {
        val repository = FakeRepository(
            conversionResult = ApiResult.Failure(ApiError(ApiError.Kind.TIMEOUT, "Sigue en curso")),
        )

        val result = DubbingPipeline(repository).run(request) { }

        assertTrue(result is ApiResult.Failure)
        assertTrue("no debe mezclar", repository.calls.none { it.startsWith("mix") })
    }

    @Test
    fun `propagates server warnings as events`() = runTest {
        val repository = FakeRepository(
            conversionResult = ApiResult.Success(
                FakeRepository.SAMPLE_CONVERSION.copy(warnings = listOf("Poca voz detectada")),
            ),
        )
        val warnings = mutableListOf<String>()

        DubbingPipeline(repository).run(request) { event ->
            if (event is PipelineEvent.Warning) warnings += event.message
        }

        assertEquals(listOf("Poca voz detectada"), warnings)
    }
}
