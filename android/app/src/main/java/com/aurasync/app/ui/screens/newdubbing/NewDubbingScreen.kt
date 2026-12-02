package com.aurasync.app.ui.screens.newdubbing

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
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
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AudioFile
import androidx.compose.material.icons.rounded.CloudUpload
import androidx.compose.material.icons.rounded.ExpandMore
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.aurasync.app.di.AppContainer
import com.aurasync.app.di.ViewModelFactories
import com.aurasync.app.domain.model.PipelineStage
import com.aurasync.app.domain.model.StageState
import com.aurasync.app.ui.components.ErrorBanner
import com.aurasync.app.ui.components.SectionCard
import com.aurasync.app.ui.components.StageRow
import com.aurasync.app.ui.components.StatusChip
import com.aurasync.app.ui.components.clickableNoRipple
import com.aurasync.app.ui.theme.AuraColors

private val LANGUAGES = listOf(
    "es-419" to "Español (Latinoamérica)",
    "es-ES" to "Español (España)",
)

private val ENGINES = listOf(
    "auto" to "Auto",
    "rvc" to "RVC",
    "dsp" to "DSP",
)

/**
 * Pantalla 1 · Nuevo doblaje.
 *
 * Tres bloques separados (origen, voz/idioma, progreso) en lugar de un formulario
 * monolítico. El progreso aparece solo cuando hay algo que contar.
 */
@Composable
fun NewDubbingScreen(
    container: AppContainer,
    onOpenProject: (String) -> Unit,
) {
    val viewModel: NewDubbingViewModel = viewModel(
        factory = ViewModelFactories.newDubbing(container),
    )
    val state by viewModel.state.collectAsStateWithLifecycle()

    val picker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument(),
    ) { uri -> uri?.let { viewModel.importFile(it.toString()) } }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 18.dp, vertical = 20.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        ScreenHeader(
            title = "Nuevo doblaje",
            subtitle = "Sube un video o audio, elige la voz y AuraSync hace el resto.",
        )

        if (state.error != null) {
            ErrorBanner(
                message = state.error.orEmpty(),
                hint = state.errorHint,
                actionLabel = if (state.voices.isEmpty() && !state.running) "Reintentar" else null,
                onAction = if (state.voices.isEmpty() && !state.running) {
                    { viewModel.loadVoices() }
                } else {
                    null
                },
            )
        }

        // ---------------------------------------------------------------- Origen
        SectionCard(title = "Origen", subtitle = "Video o audio local (WAV, MP3, FLAC, MP4, MKV)") {
            val picked = state.picked
            if (picked == null) {
                Surface(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickableNoRipple(enabled = !state.importing) {
                            picker.launch(arrayOf("audio/*", "video/*"))
                        },
                    color = AuraColors.Graphite,
                    shape = MaterialTheme.shapes.small,
                    border = BorderStroke(1.dp, AuraColors.Outline),
                ) {
                    Column(
                        modifier = Modifier.padding(vertical = 26.dp, horizontal = 16.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        if (state.importing) {
                            CircularProgressIndicator(
                                modifier = Modifier.size(26.dp),
                                color = AuraColors.Celeste,
                                strokeWidth = 2.dp,
                            )
                        } else {
                            Icon(
                                imageVector = Icons.Rounded.CloudUpload,
                                contentDescription = null,
                                tint = AuraColors.Celeste,
                                modifier = Modifier.size(30.dp),
                            )
                        }
                        Text(
                            text = if (state.importing) "Preparando el archivo…" else "Elegir archivo",
                            style = MaterialTheme.typography.titleSmall,
                            color = AuraColors.White,
                        )
                        Text(
                            text = "Se copia a la caché de la app antes de subirlo",
                            style = MaterialTheme.typography.bodySmall,
                            color = AuraColors.SilverMuted,
                        )
                    }
                }
            } else {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    Box(
                        modifier = Modifier
                            .size(40.dp)
                            .background(AuraColors.Azul.copy(alpha = 0.14f), RoundedCornerShape(10.dp)),
                        contentAlignment = Alignment.Center,
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.AudioFile,
                            contentDescription = null,
                            tint = AuraColors.Celeste,
                            modifier = Modifier.size(20.dp),
                        )
                    }
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = picked.fileName,
                            style = MaterialTheme.typography.titleSmall,
                            color = AuraColors.White,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                        Text(
                            text = "${formatBytes(picked.sizeBytes)} · ${picked.mimeType}",
                            style = MaterialTheme.typography.bodySmall,
                            color = AuraColors.SilverMuted,
                        )
                    }
                    Text(
                        text = "Cambiar",
                        style = MaterialTheme.typography.labelLarge,
                        color = AuraColors.Celeste,
                        modifier = Modifier
                            .clickableNoRipple { picker.launch(arrayOf("audio/*", "video/*")) }
                            .padding(6.dp),
                    )
                }
            }
        }

        // ------------------------------------------------------------ Voz e idioma
        SectionCard(title = "Voz e idioma", subtitle = "Perfil de destino y ajustes de conversión") {
            VoiceSelector(
                voices = state.voices.map { Triple(it.id, it.name, it.badge) },
                selectedId = state.selectedVoiceId,
                loading = state.voicesLoading,
                error = state.voicesError,
                onSelect = viewModel::selectVoice,
                onRefresh = viewModel::loadVoices,
            )

            Spacer(Modifier.height(16.dp))
            Label("Idioma de destino")
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                LANGUAGES.forEach { (code, label) ->
                    AuraChip(
                        text = label,
                        selected = state.targetLanguage == code,
                        onClick = { viewModel.selectLanguage(code) },
                    )
                }
            }

            Spacer(Modifier.height(16.dp))
            Label("Motor de conversión")
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                ENGINES.forEach { (value, label) ->
                    AuraChip(
                        text = label,
                        selected = state.engine == value,
                        onClick = { viewModel.selectEngine(value) },
                    )
                }
            }
            Text(
                text = "Auto usa RVC si el servidor tiene el modelo y, si no, cae a DSP.",
                style = MaterialTheme.typography.bodySmall,
                color = AuraColors.SilverMuted,
                modifier = Modifier.padding(top = 8.dp),
            )

            Spacer(Modifier.height(16.dp))
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Label("Tono")
                Text(
                    text = if (state.pitchShift == 0f) "Original" else "%+.1f st".format(state.pitchShift),
                    style = MaterialTheme.typography.labelLarge,
                    color = AuraColors.Celeste,
                )
            }
            Slider(
                value = state.pitchShift,
                onValueChange = viewModel::setPitch,
                valueRange = -12f..12f,
                steps = 23,
                enabled = !state.running,
                colors = SliderDefaults.colors(
                    thumbColor = AuraColors.Celeste,
                    activeTrackColor = AuraColors.Azul,
                    inactiveTrackColor = AuraColors.Outline,
                ),
            )
        }

        // ------------------------------------------------------------- Progreso
        if (state.running || state.outcome != null || state.snapshot.overallPercent > 0) {
            SectionCard(title = "Progreso", subtitle = progressSubtitle(state)) {
                LinearProgressIndicator(
                    progress = { state.snapshot.overallPercent / 100f },
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(6.dp),
                    color = AuraColors.Celeste,
                    trackColor = AuraColors.Outline,
                    gapSize = 0.dp,
                    drawStopIndicator = {},
                )
                Spacer(Modifier.height(16.dp))

                PipelineStage.entries.forEach { stage ->
                    StageRow(
                        stage = stage,
                        state = state.snapshot.stateOf(stage),
                        detail = stageDetail(state, stage),
                    )
                }

                if (state.warnings.isNotEmpty()) {
                    Spacer(Modifier.height(12.dp))
                    state.warnings.forEach { warning ->
                        Text(
                            text = "· $warning",
                            style = MaterialTheme.typography.bodySmall,
                            color = AuraColors.Warning,
                        )
                    }
                }
            }
        }

        // --------------------------------------------------------------- Acción
        val outcome = state.outcome
        if (outcome != null) {
            SectionCard(title = "Resultado", subtitle = "Doblaje listo para descargar") {
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    StatusChip(
                        text = outcome.conversion?.engine?.uppercase() ?: "OK",
                        color = AuraColors.Success,
                    )
                    StatusChip(
                        text = outcome.mix.lufs?.let { "%.1f LUFS".format(it) } ?: "sin LUFS",
                        color = AuraColors.Celeste,
                    )
                    StatusChip(
                        text = "%.1f dBFS".format(outcome.mix.peakDbfs),
                        color = AuraColors.Silver,
                    )
                }
                Spacer(Modifier.height(16.dp))
                Button(
                    onClick = { onOpenProject(outcome.jobId) },
                    modifier = Modifier.fillMaxWidth().height(50.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = AuraColors.Azul,
                        contentColor = AuraColors.White,
                    ),
                ) {
                    Icon(Icons.Rounded.PlayArrow, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.size(8.dp))
                    Text("Ver y descargar")
                }
            }
        }

        Button(
            onClick = { if (outcome != null) viewModel.reset() else viewModel.start() },
            enabled = if (outcome != null) !state.running else state.canStart,
            modifier = Modifier.fillMaxWidth().height(54.dp),
            colors = ButtonDefaults.buttonColors(
                containerColor = AuraColors.Azul,
                contentColor = AuraColors.White,
                disabledContainerColor = AuraColors.Graphite,
                disabledContentColor = AuraColors.SilverMuted,
            ),
        ) {
            if (state.running) {
                CircularProgressIndicator(
                    modifier = Modifier.size(18.dp),
                    color = AuraColors.White,
                    strokeWidth = 2.dp,
                )
                Spacer(Modifier.size(10.dp))
                Text("Procesando…")
            } else {
                Text(if (outcome != null) "Nuevo doblaje" else "Iniciar doblaje")
            }
        }

        Text(
            text = "El proceso puede tardar varios minutos: el servidor separa, transcribe, " +
                "traduce, convierte la voz y masteriza. Puedes cambiar de pestaña mientras avanza.",
            style = MaterialTheme.typography.bodySmall,
            color = AuraColors.SilverMuted,
            modifier = Modifier.padding(bottom = 12.dp),
        )
    }
}

@Composable
private fun ScreenHeader(title: String, subtitle: String) {
    Column {
        Text(text = title, style = MaterialTheme.typography.displaySmall, color = AuraColors.White)
        Spacer(Modifier.height(6.dp))
        Text(text = subtitle, style = MaterialTheme.typography.bodyMedium, color = AuraColors.Silver)
    }
}

@Composable
private fun Label(text: String) {
    Text(
        text = text.uppercase(),
        style = MaterialTheme.typography.labelSmall,
        color = AuraColors.SilverMuted,
        modifier = Modifier.padding(bottom = 8.dp),
    )
}

@Composable
private fun AuraChip(text: String, selected: Boolean, onClick: () -> Unit) {
    FilterChip(
        selected = selected,
        onClick = onClick,
        label = { Text(text, style = MaterialTheme.typography.labelMedium) },
        colors = FilterChipDefaults.filterChipColors(
            containerColor = AuraColors.Graphite,
            labelColor = AuraColors.Silver,
            selectedContainerColor = AuraColors.Azul.copy(alpha = 0.20f),
            selectedLabelColor = AuraColors.Celeste,
        ),
        border = FilterChipDefaults.filterChipBorder(
            enabled = true,
            selected = selected,
            borderColor = AuraColors.Outline,
            selectedBorderColor = AuraColors.Azul.copy(alpha = 0.55f),
        ),
    )
}

/**
 * Selector de voz sin `ExposedDropdownMenuBox`: un botón y un `DropdownMenu`
 * dan el mismo resultado con menos superficie de API experimental.
 */
@Composable
private fun VoiceSelector(
    voices: List<Triple<String, String, String>>,
    selectedId: String,
    loading: Boolean,
    error: String?,
    onSelect: (String) -> Unit,
    onRefresh: () -> Unit,
) {
    var expanded by remember { mutableStateOf(false) }
    val selected = voices.firstOrNull { it.first == selectedId }
    val placeholder = when {
        selected != null -> null
        loading -> "Cargando perfiles…"
        error != null -> "Sin conexión · toca para reintentar"
        else -> "Sin perfiles"
    }

    Label("Perfil de voz")
    Box {
        Surface(
            modifier = Modifier
                .fillMaxWidth()
                .clickableNoRipple { expanded = true },
            color = AuraColors.Graphite,
            shape = MaterialTheme.shapes.small,
            border = BorderStroke(
                1.dp,
                if (error != null && voices.isEmpty()) AuraColors.Danger.copy(alpha = 0.55f)
                else AuraColors.Outline,
            ),
        ) {
            Row(
                modifier = Modifier.padding(horizontal = 14.dp, vertical = 14.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = selected?.second ?: placeholder.orEmpty(),
                        style = MaterialTheme.typography.titleSmall,
                        color = when {
                            selected != null -> AuraColors.White
                            error != null && !loading -> AuraColors.Danger
                            else -> AuraColors.SilverMuted
                        },
                    )
                    if (selected != null) {
                        Text(
                            text = "Backend ${selected.third}",
                            style = MaterialTheme.typography.bodySmall,
                            color = AuraColors.SilverMuted,
                        )
                    } else if (error != null && !loading) {
                        Text(
                            text = error,
                            style = MaterialTheme.typography.bodySmall,
                            color = AuraColors.SilverMuted,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                }
                if (loading) {
                    CircularProgressIndicator(
                        modifier = Modifier.size(16.dp),
                        color = AuraColors.Celeste,
                        strokeWidth = 2.dp,
                    )
                } else {
                    Icon(
                        imageVector = Icons.Rounded.ExpandMore,
                        contentDescription = null,
                        tint = AuraColors.SilverMuted,
                    )
                }
            }
        }

        DropdownMenu(
            expanded = expanded,
            onDismissRequest = { expanded = false },
            modifier = Modifier.background(AuraColors.Graphite),
        ) {
            if (voices.isEmpty()) {
                DropdownMenuItem(
                    text = {
                        Text(
                            text = if (error != null) "Reintentar conexión" else "No hay perfiles. Toca para recargar.",
                            color = if (error != null) AuraColors.Danger else AuraColors.Silver,
                        )
                    },
                    onClick = {
                        expanded = false
                        onRefresh()
                    },
                )
            }
            voices.forEach { (id, name, badge) ->
                DropdownMenuItem(
                    text = {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                        ) {
                            Text(
                                text = name,
                                color = if (id == selectedId) AuraColors.Celeste else AuraColors.White,
                            )
                            Text(text = badge, style = MaterialTheme.typography.labelSmall, color = AuraColors.SilverMuted)
                        }
                    },
                    onClick = {
                        onSelect(id)
                        expanded = false
                    },
                )
            }
        }
    }
}

private fun progressSubtitle(state: NewDubbingUiState): String = when {
    state.running -> "${state.snapshot.overallPercent}% · en curso"
    state.outcome != null -> "Completado"
    else -> "Sin actividad"
}

private fun stageDetail(state: NewDubbingUiState, stage: PipelineStage): String? {
    val stageState = state.snapshot.stateOf(stage)
    val base = state.snapshot.detailOf(stage)
    return when {
        stage == PipelineStage.UPLOAD && stageState == StageState.RUNNING && state.uploadPercent > 0 ->
            "Subiendo… ${state.uploadPercent}%"

        stage == PipelineStage.CONVERT && stageState == StageState.RUNNING && state.conversionPercent > 0 ->
            "$base · servidor ${state.conversionPercent}%"

        else -> base
    }
}

private fun formatBytes(bytes: Long): String = when {
    bytes >= 1_048_576 -> "%.1f MB".format(bytes / 1_048_576.0)
    bytes >= 1024 -> "%.0f KB".format(bytes / 1024.0)
    else -> "$bytes B"
}
