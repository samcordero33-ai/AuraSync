package com.aurasync.app.ui.navigation

import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.GraphicEq
import androidx.compose.material.icons.rounded.LibraryMusic
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.ui.graphics.vector.ImageVector

/** Secciones de primer nivel (barra inferior o rail lateral). */
sealed class Destination(
    val route: String,
    val label: String,
    val icon: ImageVector,
) {
    data object NewDubbing : Destination("new_dubbing", "Doblaje", Icons.Rounded.GraphicEq)
    data object Projects : Destination("projects", "Proyectos", Icons.Rounded.LibraryMusic)
    data object Settings : Destination("settings", "Ajustes", Icons.Rounded.Settings)

    companion object {
        val topLevel: List<Destination> = listOf(NewDubbing, Projects, Settings)

        /** Icono del detalle: se reutiliza el de proyectos para mantener coherencia. */
        val detailIcon: ImageVector = Icons.Rounded.Tune
    }
}

object Routes {
    const val PROJECT_DETAIL = "project/{jobId}"
    const val ARG_JOB_ID = "jobId"

    fun projectDetail(jobId: String): String = "project/$jobId"
}
