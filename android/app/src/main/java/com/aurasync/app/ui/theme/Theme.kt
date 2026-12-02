package com.aurasync.app.ui.theme

import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.unit.dp

private val AuraColorScheme = darkColorScheme(
    primary = AuraColors.Azul,
    onPrimary = AuraColors.White,
    primaryContainer = AuraColors.AzulDeep,
    onPrimaryContainer = AuraColors.White,
    secondary = AuraColors.Celeste,
    onSecondary = AuraColors.Ink,
    secondaryContainer = AuraColors.Graphite,
    onSecondaryContainer = AuraColors.Celeste,
    tertiary = AuraColors.Celeste,
    onTertiary = AuraColors.Ink,
    background = AuraColors.Ink,
    onBackground = AuraColors.White,
    surface = AuraColors.Carbon,
    onSurface = AuraColors.White,
    surfaceVariant = AuraColors.Graphite,
    onSurfaceVariant = AuraColors.Silver,
    surfaceContainer = AuraColors.Carbon,
    surfaceContainerHigh = AuraColors.Graphite,
    surfaceContainerHighest = AuraColors.Graphite,
    outline = AuraColors.Outline,
    outlineVariant = AuraColors.Outline,
    error = AuraColors.Danger,
    onError = AuraColors.Ink,
    errorContainer = AuraColors.Graphite,
    onErrorContainer = AuraColors.Danger,
    scrim = AuraColors.Ink,
)

private val AuraShapes = Shapes(
    extraSmall = RoundedCornerShape(8.dp),
    small = RoundedCornerShape(12.dp),
    medium = RoundedCornerShape(16.dp),
    large = RoundedCornerShape(22.dp),
    extraLarge = RoundedCornerShape(28.dp),
)

/** Tema único (oscuro) de AuraSync. */
@Composable
fun AuraSyncTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = AuraColorScheme,
        typography = AuraTypography,
        shapes = AuraShapes,
        content = content,
    )
}
