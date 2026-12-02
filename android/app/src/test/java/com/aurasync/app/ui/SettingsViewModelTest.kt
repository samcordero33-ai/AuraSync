package com.aurasync.app.ui

import com.aurasync.app.core.ApiError
import com.aurasync.app.core.ApiResult
import com.aurasync.app.data.FakeRepository
import com.aurasync.app.data.FakeSettingsStore
import com.aurasync.app.data.MainDispatcherRule
import com.aurasync.app.domain.model.ServerConfig
import com.aurasync.app.ui.screens.settings.SettingsViewModel
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Rule
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class SettingsViewModelTest {

    @get:Rule
    val mainDispatcherRule = MainDispatcherRule()

    @Test
    fun `loads the stored configuration`() = runTest(mainDispatcherRule.dispatcher) {
        val store = FakeSettingsStore(ServerConfig("http://192.168.0.10:8000/api/v1/", retries = 3))
        val model = SettingsViewModel(store, FakeRepository()) { }

        advanceUntilIdle()

        assertEquals("http://192.168.0.10:8000/api/v1/", model.state.value.baseUrl)
        assertEquals(3, model.state.value.retries)
    }

    @Test
    fun `saves a normalized url and notifies the container`() =
        runTest(mainDispatcherRule.dispatcher) {
            var saved: ServerConfig? = null
            val model = SettingsViewModel(FakeSettingsStore(), FakeRepository()) { saved = it }
            advanceUntilIdle()

            model.onBaseUrlChange("192.168.1.5:8000")
            model.save()
            advanceUntilIdle()

            assertEquals("http://192.168.1.5:8000/api/v1/", saved?.baseUrl)
            assertEquals("http://192.168.1.5:8000/api/v1/", model.state.value.baseUrl)
            assertNull(model.state.value.urlError)
        }

    @Test
    fun `rejects an invalid url without saving`() = runTest(mainDispatcherRule.dispatcher) {
        var saved: ServerConfig? = null
        val model = SettingsViewModel(FakeSettingsStore(), FakeRepository()) { saved = it }
        advanceUntilIdle()

        model.onBaseUrlChange("http://")
        model.save()
        advanceUntilIdle()

        assertNull(saved)
        assertNotNull(model.state.value.urlError)
    }

    @Test
    fun `probe exposes server health`() = runTest(mainDispatcherRule.dispatcher) {
        val model = SettingsViewModel(FakeSettingsStore(), FakeRepository()) { }
        advanceUntilIdle()

        model.probe()
        advanceUntilIdle()

        val health = model.state.value.health
        assertNotNull(health)
        assertEquals("ok", health?.status)
        assertEquals("dsp", health?.voiceEngine)
    }

    @Test
    fun `probe surfaces the error message`() = runTest(mainDispatcherRule.dispatcher) {
        val repository = FakeRepository(
            healthResult = ApiResult.Failure(ApiError(ApiError.Kind.NETWORK, "Sin conexión con el backend")),
        )
        val model = SettingsViewModel(FakeSettingsStore(), repository) { }
        advanceUntilIdle()

        model.probe()
        advanceUntilIdle()

        assertEquals("Sin conexión con el backend", model.state.value.error)
        assertNull(model.state.value.health)
    }
}
