package com.aurasync.app.ui.screens.projects

import android.app.DownloadManager
import android.content.Context
import android.net.Uri
import android.os.Environment
import androidx.annotation.OptIn
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.Download
import androidx.compose.material.icons.rounded.MusicOff
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.media3.common.MediaItem
import androidx.media3.common.util.UnstableApi
import androidx.media3.exoplayer.ExoPlayer
import androidx.media3.ui.PlayerView
import com.aurasync.app.di.AppContainer
import com.aurasync.app.di.ViewModelFactories
import com.aurasync.app.domain.model.ProjectStatus
import com.aurasync.app.ui.components.EmptyState
import com.aurasync.app.ui.components.MetaRow
import com.aurasync.app.ui.components.SectionCard
import com.aurasync.app.ui.components.StatusChip
import com.aurasync.app.ui.components.clickableNoRipple
import com.aurasync.app.ui.theme.AuraColors

/**
 * Detalle de un proyecto: metadatos, reproductor y descarga del máster.
 * La descarga usa `DownloadManager`, así que sigue viva aunque se cierre la app.
 */
@Composable
fun ProjectDetailScreen(
    container: AppContainer,
    jobId: String,
    onBack: () -> Unit,
) {
    val viewModel: ProjectDetailViewModel = viewModel(
        factory = ViewModelFactories.projectDetail(container, jobId),
        key = "detail-$jobId",
    )
    val project by viewModel.project.collectAsStateWithLifecycle()
    val context = LocalContext.current

    Column(modifier = Modifier.fillMaxSize()) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 10.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Icon(
                imageVector = Icons.AutoMirrored.Rounded.ArrowBack,
                contentDescription = "Volver",
                tint = AuraColors.Silver,
                modifier = Modifier
                    .size(24.dp)
                    .clickableNoRipple(onClick = onBack)
                    .padding(2.dp),
            )
            Spacer(Modifier.size(12.dp))
            Text(
                text = "Proyecto",
                style = MaterialTheme.typography.headlineSmall,
                color = AuraColors.White,
            )
        }

        val record = project
        if (record == null) {
            Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                CircularProgressIndicator(color = AuraColors.Celeste, strokeWidth = 2.dp)
            }
            return@Column
        }

        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 18.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            Column {
                Text(
                    text = record.fileName,
                    style = MaterialTheme.typography.headlineMedium,
                    color = AuraColors.White,
                )
                Spacer(Modifier.height(8.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    StatusChip(text = record.status.label, color = record.status.color)
                    if (record.targetLanguage.isNotBlank()) {
                        StatusChip(text = record.targetLanguage, color = AuraColors.Silver)
                    }
                }
            }

            SectionCard(title = "Detalles") {
                MetaRow("Perfil de voz", record.voiceName.ifBlank { "—" })
                MetaRow("Idioma destino", record.targetLanguage)
                MetaRow("Duración", if (record.durationMs > 0) formatDuration(record.durationMs) else "—")
                MetaRow("Creado", formatDate(record.createdAt))
                MetaRow("Job ID", record.jobId)
                if (record.error != null) {
                    Spacer(Modifier.height(10.dp))
                    Text(
                        text = record.error.orEmpty(),
                        style = MaterialTheme.typography.bodyMedium,
                        color = AuraColors.Danger,
                    )
                }
            }

            when {
                record.status == ProjectStatus.RUNNING -> SectionCard(title = "En proceso") {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(12.dp),
                    ) {
                        CircularProgressIndicator(
                            modifier = Modifier.size(18.dp),
                            color = AuraColors.Celeste,
                            strokeWidth = 2.dp,
                        )
                        Text(
                            text = "El servidor sigue trabajando en este doblaje.",
                            style = MaterialTheme.typography.bodyMedium,
                            color = AuraColors.Silver,
                        )
                    }
                }

                record.mixUrl.isNullOrBlank() -> EmptyState(
                    icon = Icons.Rounded.MusicOff,
                    title = "Sin audio final",
                    message = "Este proyecto no llegó a generar una mezcla descargable.",
                )

                else -> {
                    SectionCard(title = "Vista previa", subtitle = "Máster final") {
                        AudioPlayer(url = record.mixUrl.orEmpty())
                        Spacer(Modifier.height(14.dp))
                        Button(
                            onClick = { enqueueDownload(context, record.mixUrl.orEmpty(), record.fileName) },
                            modifier = Modifier.fillMaxWidth().height(48.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = AuraColors.Azul,
                                contentColor = AuraColors.White,
                            ),
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Download,
                                contentDescription = null,
                                modifier = Modifier.size(18.dp),
                            )
                            Spacer(Modifier.size(8.dp))
                            Text("Descargar resultado")
                        }
                    }
                }
            }

            Spacer(Modifier.height(20.dp))
        }
    }
}

@OptIn(UnstableApi::class)
@Composable
private fun AudioPlayer(url: String) {
    val context = LocalContext.current
    val player = remember(url) {
        ExoPlayer.Builder(context).build().apply {
            setMediaItem(MediaItem.fromUri(url))
            prepare()
        }
    }
    DisposableEffect(player) {
        onDispose { player.release() }
    }

    Surface(
        color = AuraColors.Graphite,
        shape = MaterialTheme.shapes.small,
        border = BorderStroke(1.dp, AuraColors.Outline),
    ) {
        AndroidView(
            factory = { ctx ->
                PlayerView(ctx).apply {
                    this.player = player
                    useController = true
                    setShowNextButton(false)
                    setShowPreviousButton(false)
                }
            },
            modifier = Modifier
                .fillMaxWidth()
                .height(180.dp),
        )
    }
}

/** Encola la descarga en el gestor del sistema (sin permisos en API 26+ con dir propio). */
private fun enqueueDownload(context: Context, url: String, fileName: String) {
    val safeName = fileName.substringBeforeLast('.').ifBlank { "aurasync" }
    val request = DownloadManager.Request(Uri.parse(url))
        .setTitle("AuraSync · $safeName")
        .setDescription("Doblaje final")
        .setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED)
        .setDestinationInExternalFilesDir(context, Environment.DIRECTORY_MUSIC, "$safeName-doblaje.mp3")
        .setAllowedOverMetered(true)

    runCatching {
        (context.getSystemService(Context.DOWNLOAD_SERVICE) as DownloadManager).enqueue(request)
    }
}
