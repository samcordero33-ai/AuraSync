package com.aurasync.app.ui.components

import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.Remove
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.aurasync.app.domain.model.PipelineStage
import com.aurasync.app.domain.model.StageState
import com.aurasync.app.ui.theme.AuraColors

/**
 * Tarjeta base: superficie carbón con borde plata muy tenue.
 * Es el contenedor de todas las secciones para mantener el ritmo visual.
 */
@Composable
fun SectionCard(
    modifier: Modifier = Modifier,
    title: String? = null,
    subtitle: String? = null,
    content: @Composable ColumnScope.() -> Unit,
) {
    Surface(
        modifier = modifier.fillMaxWidth(),
        color = AuraColors.Carbon,
        shape = MaterialTheme.shapes.medium,
        border = BorderStroke(1.dp, AuraColors.Outline),
    ) {
        Column(modifier = Modifier.padding(18.dp)) {
            if (title != null) {
                Text(
                    text = title.uppercase(),
                    style = MaterialTheme.typography.labelMedium,
                    color = AuraColors.SilverMuted,
                )
                if (subtitle != null) {
                    Spacer(Modifier.height(4.dp))
                    Text(
                        text = subtitle,
                        style = MaterialTheme.typography.bodyMedium,
                        color = AuraColors.Silver,
                    )
                }
                Spacer(Modifier.height(14.dp))
            }
            content()
        }
    }
}

/** Etiqueta de estado con color semántico. */
@Composable
fun StatusChip(
    text: String,
    color: Color,
    modifier: Modifier = Modifier,
) {
    Box(
        modifier = modifier
            .background(color.copy(alpha = 0.12f), RoundedCornerShape(50))
            .border(1.dp, color.copy(alpha = 0.35f), RoundedCornerShape(50))
            .padding(horizontal = 10.dp, vertical = 4.dp),
    ) {
        Text(
            text = text,
            style = MaterialTheme.typography.labelSmall,
            color = color,
        )
    }
}

/**
 * Fila de una etapa del pipeline: icono de estado, nombre y detalle.
 * La etapa en curso muestra un indicador circular animado.
 */
@Composable
fun StageRow(
    stage: PipelineStage,
    state: StageState,
    detail: String?,
    modifier: Modifier = Modifier,
) {
    Row(
        modifier = modifier
            .fillMaxWidth()
            .padding(vertical = 7.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        StageIndicator(state = state)
        Column(modifier = Modifier.weight(1f)) {
            Text(
                text = stage.label,
                style = MaterialTheme.typography.titleSmall,
                color = when (state) {
                    StageState.PENDING -> AuraColors.SilverMuted
                    StageState.FAILED -> AuraColors.Danger
                    else -> AuraColors.White
                },
            )
            Text(
                text = detail ?: stage.description,
                style = MaterialTheme.typography.bodySmall,
                color = if (state == StageState.FAILED) AuraColors.Danger else AuraColors.SilverMuted,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
            )
        }
    }
}

@Composable
private fun StageIndicator(state: StageState) {
    when (state) {
        StageState.DONE -> CircleIcon(AuraColors.Success) {
            Icon(
                imageVector = Icons.Rounded.Check,
                contentDescription = "Completado",
                tint = AuraColors.Ink,
                modifier = Modifier.size(14.dp),
            )
        }

        StageState.FAILED -> CircleIcon(AuraColors.Danger) {
            Icon(
                imageVector = Icons.Rounded.Close,
                contentDescription = "Error",
                tint = AuraColors.Ink,
                modifier = Modifier.size(14.dp),
            )
        }

        StageState.SKIPPED -> CircleIcon(AuraColors.SilverMuted) {
            Icon(
                imageVector = Icons.Rounded.Remove,
                contentDescription = "Omitido",
                tint = AuraColors.Ink,
                modifier = Modifier.size(14.dp),
            )
        }

        StageState.RUNNING -> {
            val transition = rememberInfiniteTransition(label = "stage-pulse")
            val alpha by transition.animateFloat(
                initialValue = 0.35f,
                targetValue = 1f,
                animationSpec = infiniteRepeatable(
                    animation = tween(900),
                    repeatMode = RepeatMode.Reverse,
                ),
                label = "stage-alpha",
            )
            CircularProgressIndicator(
                modifier = Modifier.size(20.dp).alpha(alpha),
                color = AuraColors.Celeste,
                strokeWidth = 2.dp,
            )
        }

        StageState.PENDING -> Box(
            modifier = Modifier
                .size(20.dp)
                .border(1.5.dp, AuraColors.Outline, CircleShape),
        )
    }
}

@Composable
private fun CircleIcon(color: Color, content: @Composable () -> Unit) {
    Box(
        modifier = Modifier
            .size(20.dp)
            .background(color, CircleShape),
        contentAlignment = Alignment.Center,
    ) { content() }
}

/** Aviso de error con acción opcional de reintento. */
@Composable
fun ErrorBanner(
    message: String,
    modifier: Modifier = Modifier,
    hint: String? = null,
    actionLabel: String? = null,
    onAction: (() -> Unit)? = null,
) {
    Surface(
        modifier = modifier.fillMaxWidth(),
        color = AuraColors.Danger.copy(alpha = 0.10f),
        shape = MaterialTheme.shapes.small,
        border = BorderStroke(1.dp, AuraColors.Danger.copy(alpha = 0.4f)),
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 14.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = message,
                    style = MaterialTheme.typography.bodyMedium,
                    color = AuraColors.Danger,
                )
                if (!hint.isNullOrBlank()) {
                    Spacer(Modifier.height(6.dp))
                    Text(
                        text = hint,
                        style = MaterialTheme.typography.bodySmall,
                        color = AuraColors.Silver,
                    )
                }
            }
            if (actionLabel != null && onAction != null) {
                Text(
                    text = actionLabel,
                    style = MaterialTheme.typography.labelLarge,
                    color = AuraColors.White,
                    modifier = Modifier
                        .background(AuraColors.Danger.copy(alpha = 0.22f), RoundedCornerShape(50))
                        .padding(horizontal = 12.dp, vertical = 6.dp)
                        .clickableNoRipple(onClick = onAction),
                )
            }
        }
    }
}

/** Estado vacío centrado con icono y explicación. */
@Composable
fun EmptyState(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    title: String,
    message: String,
    modifier: Modifier = Modifier,
) {
    Column(
        modifier = modifier.fillMaxWidth().padding(32.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Icon(
            imageVector = icon,
            contentDescription = null,
            tint = AuraColors.SilverMuted,
            modifier = Modifier.size(40.dp),
        )
        Spacer(Modifier.height(14.dp))
        Text(text = title, style = MaterialTheme.typography.titleMedium, color = AuraColors.White)
        Spacer(Modifier.height(6.dp))
        Text(
            text = message,
            style = MaterialTheme.typography.bodyMedium,
            color = AuraColors.SilverMuted,
            textAlign = androidx.compose.ui.text.style.TextAlign.Center,
        )
    }
}

/** Fila etiqueta/valor para metadatos. */
@Composable
fun MetaRow(label: String, value: String, modifier: Modifier = Modifier) {
    Row(
        modifier = modifier.fillMaxWidth().padding(vertical = 3.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Text(text = label, style = MaterialTheme.typography.bodyMedium, color = AuraColors.SilverMuted)
        Text(text = value, style = MaterialTheme.typography.bodyMedium, color = AuraColors.Silver)
    }
}
