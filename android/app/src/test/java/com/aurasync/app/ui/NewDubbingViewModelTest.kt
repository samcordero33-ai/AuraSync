package com.aurasync.app.ui

import com.aurasync.app.core.ApiError
import com.aurasync.app.core.ApiResult
import com.aurasync.app.data.FakeMediaPicker
import com.aurasync.app.data.FakeProjectStore
import com.aurasync.app.data.FakeRepository
import com.aurasync.app.data.MainDispatcherRule
import com.aurasync.app.domain.model.ProjectStatus
import com.aurasync.app.domain.model.StageState
import com.aurasync.app.domain.pipeline.DubbingPipeline
import com.aurasync.app.ui.screens.newdubbing.NewDubbingViewModel
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test

/**
 * Comportamiento observable de la pantalla de doblaje: qué se habilita, qué se
 * guarda en el historial y qué se muestra cuando algo falla.
 */
@OptIn(ExperimentalCoroutinesApi::class)
class NewDubbingViewModelTest {

    @get:Rule
    val mainDispatcherRule = MainDispatcherRule()

    private fun viewModel(
        repository: FakeRepository = FakeRepository(),
        store: FakeProjectStore = FakeProjectStore(),
    ) = NewDubbingViewModel(
        pipeline = DubbingPipeline(repository),
        repository = repository,
        mediaPicker = FakeMediaPicker(),
        projectStore = store,
        now = { 1_700_000_000_000 },
    )

    @Test
    fun `loads voices and preselects the first one`() = runTest(mainDispatcherRule.dispatcher) {
        val model = viewModel()

        advanceUntilIdle()

        assertEquals(2, model.state.value.voices.size)
        assertEquals("neutro", model.state.value.selectedVoiceId)
        assertFalse(model.state.value.voicesLoading)
    }

    @Test
    fun `cannot start without a file`() = runTest(mainDispatcherRule.dispatcher) {
        val model = viewModel()
        advanceUntilIdle()

        model.start()
        advanceUntilIdle()

        assertFalse(model.state.value.running)
        assertNull(model.state.value.outcome)
    }

    @Test
    fun `completes the pipeline and stores a completed project`() =
        runTest(mainDispatcherRule.dispatcher) {
            val repository = FakeRepository()
            val store = FakeProjectStore()
            val model = viewModel(repository, store)
            advanceUntilIdle()

            model.importFile("content://test/demo.wav")
            advanceUntilIdle()
            model.selectVoice("narrador")
            model.start()
            advanceUntilIdle()

            val state = model.state.value
            assertNotNull(state.outcome)
            assertEquals("job-1", state.outcome?.jobId)
            assertEquals(100, state.snapshot.overallPercent)
            assertFalse(state.running)
            assertEquals(StageState.DONE, state.snapshot.stateOf(com.aurasync.app.domain.model.PipelineStage.MIX))

            val records = store.snapshot()
            assertEquals(1, records.size)
            assertEquals(ProjectStatus.COMPLETED, records[0].status)
            assertEquals("narrador", records[0].voiceId)
            assertNotNull(records[0].mixUrl)
        }

    @Test
    fun `records a failed project with the server message`() =
        runTest(mainDispatcherRule.dispatcher) {
            val repository = FakeRepository(
                separateResult = ApiResult.Failure(
                    ApiError(ApiError.Kind.HTTP, "Motor de separación no disponible", 503),
                ),
            )
            val store = FakeProjectStore()
            val model = viewModel(repository, store)
            advanceUntilIdle()

            model.importFile("content://test/demo.wav")
            advanceUntilIdle()
            model.start()
            advanceUntilIdle()

            assertEquals("Motor de separación no disponible", model.state.value.error)
            assertNull(model.state.value.outcome)
            assertFalse(model.state.value.running)

            val records = store.snapshot()
            assertEquals(1, records.size)
            assertEquals(ProjectStatus.FAILED, records[0].status)
            assertEquals("Motor de separación no disponible", records[0].error)
        }

    @Test
    fun `reset clears the selection but keeps the voice`() =
        runTest(mainDispatcherRule.dispatcher) {
            val model = viewModel()
            advanceUntilIdle()
            model.importFile("content://test/demo.wav")
            advanceUntilIdle()
            model.selectVoice("narrador")

            model.reset()
            advanceUntilIdle()

            assertNull(model.state.value.picked)
            assertEquals("narrador", model.state.value.selectedVoiceId)
            assertTrue(model.state.value.voices.isNotEmpty())
        }
}
