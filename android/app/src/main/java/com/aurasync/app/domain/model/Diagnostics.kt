package com.aurasync.app.domain.model

/** Severidad de un paso del diagnóstico de conexión. */
enum class DiagnosticLevel { OK, WARN, FAIL }

/**
 * Un paso del diagnóstico: qué se comprobó, cómo salió y cuánto tardó.
 *
 * Se muestra tal cual en Ajustes, de modo que el usuario pueda decir "falla en
 * TCP" en lugar de "no funciona".
 */
data class DiagnosticStep(
    val label: String,
    val level: DiagnosticLevel,
    val detail: String,
    val millis: Long? = null,
)

/** Resultado completo de analizar la conexión con el backend. */
data class DiagnosticReport(
    val baseUrl: String,
    val steps: List<DiagnosticStep> = emptyList(),
    val advice: List<String> = emptyList(),
) {
    /** `true` si ningún paso falló (los avisos no cuentan como fallo). */
    val reachable: Boolean
        get() = steps.isNotEmpty() && steps.none { it.level == DiagnosticLevel.FAIL }

    /** Primer paso que falló; es el que hay que arreglar. */
    val firstFailure: DiagnosticStep?
        get() = steps.firstOrNull { it.level == DiagnosticLevel.FAIL }
}
