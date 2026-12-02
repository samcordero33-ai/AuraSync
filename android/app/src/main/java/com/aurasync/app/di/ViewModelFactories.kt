package com.aurasync.app.di

import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import com.aurasync.app.ui.screens.newdubbing.NewDubbingViewModel
import com.aurasync.app.ui.screens.projects.ProjectDetailViewModel
import com.aurasync.app.ui.screens.projects.ProjectsViewModel
import com.aurasync.app.ui.screens.settings.SettingsViewModel

/**
 * Fábricas de ViewModel sin framework de inyección.
 * Cada pantalla pide la suya y recibe sus dependencias del [AppContainer].
 */
object ViewModelFactories {

    fun newDubbing(container: AppContainer) = viewModelFactory {
        initializer {
            NewDubbingViewModel(
                pipeline = container.pipeline,
                repository = container.repository,
                mediaPicker = container.mediaPicker,
                projectStore = container.projectStore,
            )
        }
    }

    fun projects(container: AppContainer) = viewModelFactory {
        initializer {
            ProjectsViewModel(
                projectStore = container.projectStore,
                repository = container.repository,
            )
        }
    }

    fun projectDetail(container: AppContainer, jobId: String) = viewModelFactory {
        initializer {
            ProjectDetailViewModel(jobId = jobId, projectStore = container.projectStore)
        }
    }

    fun settings(container: AppContainer) = viewModelFactory {
        initializer {
            SettingsViewModel(
                settingsStore = container.settingsStore,
                repository = container.repository,
                onConfigSaved = container::onConfigSaved,
            )
        }
    }
}
