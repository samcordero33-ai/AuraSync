package com.aurasync.app.ui.screens.projects

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.LibraryMusic
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.aurasync.app.di.AppContainer
import com.aurasync.app.di.ViewModelFactories
import com.aurasync.app.domain.model.ProjectRecord
import com.aurasync.app.domain.model.ProjectStatus
import com.aurasync.app.ui.components.EmptyState
import com.aurasync.app.ui.components.StatusChip
import com.aurasync.app.ui.components.clickableNoRipple
import com.aurasync.app.ui.theme.AuraColors
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.util.Locale

/**
 * Pantalla 2 · Mis proyectos.
 *
 * Historial local de trabajos con su estado real. Los completados se pueden
 * abrir para reproducir o descargar; los fallidos muestran el error guardado.
 */
@Composable
fun ProjectsScreen(
    container: AppContainer,
    onOpenProject: (String) -> Unit,
) {
    val viewModel: ProjectsViewModel = viewModel(
        factory = ViewModelFactories.projects(container),
    )
    val projects by viewModel.projects.collectAsStateWithLifecycle()
    val deletingJobId by viewModel.deletingJobId.collectAsStateWithLifecycle()

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(horizontal = 18.dp, vertical = 20.dp),
    ) {
        Text(
            text = "Mis proyectos",
            style = MaterialTheme.typography.displaySmall,
            color = AuraColors.White,
        )
        Spacer(Modifier.height(6.dp))
        Text(
            text = "${projects.size} trabajos · guardados en este dispositivo",
            style = MaterialTheme.typography.bodyMedium,
            color = AuraColors.Silver,
        )
        Spacer(Modifier.height(18.dp))

        if (projects.isEmpty()) {
            EmptyState(
                icon = Icons.Rounded.LibraryMusic,
                title = "Aún no hay proyectos",
                message = "Cuando lances tu primer doblaje aparecerá aquí con su estado y el resultado.",
            )
        } else {
            LazyColumn(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                items(projects, key = { it.jobId }) { project ->
                    ProjectCard(
                        project = project,
                        deleting = deletingJobId == project.jobId,
                        onClick = { onOpenProject(project.jobId) },
                        onDelete = { viewModel.delete(project) },
                    )
                }
                item { Spacer(Modifier.height(12.dp)) }
            }
        }
    }
}

@Composable
private fun ProjectCard(
    project: ProjectRecord,
    deleting: Boolean,
    onClick: () -> Unit,
    onDelete: () -> Unit,
) {
    Surface(
        modifier = Modifier
            .fillMaxWidth()
            .clickableNoRipple(enabled = !deleting, onClick = onClick),
        color = AuraColors.Carbon,
        shape = MaterialTheme.shapes.medium,
        border = BorderStroke(1.dp, AuraColors.Outline),
    ) {
        Row(
            modifier = Modifier.padding(16.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = project.fileName,
                    style = MaterialTheme.typography.titleSmall,
                    color = AuraColors.White,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Spacer(Modifier.height(6.dp))
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    StatusChip(
                        text = project.status.label,
                        color = project.status.color,
                    )
                    Text(
                        text = buildString {
                            if (project.voiceName.isNotBlank()) append(project.voiceName)
                            if (project.durationMs > 0) {
                                if (isNotEmpty()) append(" · ")
                                append(formatDuration(project.durationMs))
                            }
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = AuraColors.SilverMuted,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                Spacer(Modifier.height(6.dp))
                Text(
                    text = formatDate(project.updatedAt),
                    style = MaterialTheme.typography.bodySmall,
                    color = AuraColors.SilverMuted,
                )
            }

            if (deleting) {
                CircularProgressIndicator(
                    modifier = Modifier.size(18.dp),
                    color = AuraColors.SilverMuted,
                    strokeWidth = 2.dp,
                )
            } else {
                Icon(
                    imageVector = Icons.Rounded.DeleteOutline,
                    contentDescription = "Borrar proyecto",
                    tint = AuraColors.SilverMuted,
                    modifier = Modifier
                        .size(22.dp)
                        .clickableNoRipple(onClick = onDelete),
                )
            }
        }
    }
}

internal val ProjectStatus.label: String
    get() = when (this) {
        ProjectStatus.RUNNING -> "En proceso"
        ProjectStatus.COMPLETED -> "Completado"
        ProjectStatus.FAILED -> "Fallido"
    }

internal val ProjectStatus.color: androidx.compose.ui.graphics.Color
    get() = when (this) {
        ProjectStatus.RUNNING -> AuraColors.Celeste
        ProjectStatus.COMPLETED -> AuraColors.Success
        ProjectStatus.FAILED -> AuraColors.Danger
    }

internal fun formatDate(epochMillis: Long): String {
    val formatter = DateTimeFormatter.ofPattern("d MMM yyyy · HH:mm", Locale.getDefault())
    return Instant.ofEpochMilli(epochMillis).atZone(ZoneId.systemDefault()).format(formatter)
}

internal fun formatDuration(durationMs: Long): String {
    val totalSeconds = durationMs / 1000
    val minutes = totalSeconds / 60
    val seconds = totalSeconds % 60
    return if (minutes > 0) "%d:%02d min".format(minutes, seconds) else "%d s".format(seconds)
}
