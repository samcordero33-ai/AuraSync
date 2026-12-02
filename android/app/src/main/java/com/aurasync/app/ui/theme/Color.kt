package com.aurasync.app.ui.theme

import androidx.compose.ui.graphics.Color

/**
 * Paleta de AuraSync: negro profundo, carbón, plata, azul y celeste.
 * No hay variante clara a propósito: la app está diseñada en oscuro.
 */
object AuraColors {
    /** Fondo raíz, casi negro con un punto de azul. */
    val Ink = Color(0xFF07090D)

    /** Superficie de tarjetas y paneles. */
    val Carbon = Color(0xFF0F131A)

    /** Superficie elevada (hojas, menús, campos). */
    val Graphite = Color(0xFF161C26)

    /** Bordes finos y separadores. */
    val Outline = Color(0xFF232B38)

    /** Texto principal. */
    val White = Color(0xFFF5F7FA)

    /** Texto secundario y metadatos. */
    val Silver = Color(0xFFC3CAD6)

    /** Texto deshabilitado. */
    val SilverMuted = Color(0xFF7C8698)

    /** Acento principal: azul eléctrico. */
    val Azul = Color(0xFF2F6BFF)

    /** Azul profundo para contenedores. */
    val AzulDeep = Color(0xFF1B3FB0)

    /** Acento secundario: celeste. */
    val Celeste = Color(0xFF4CC9F0)

    /** Estados. */
    val Success = Color(0xFF3DDC97)
    val Warning = Color(0xFFFFB454)
    val Danger = Color(0xFFFF5C7A)
}
