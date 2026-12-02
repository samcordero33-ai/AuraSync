package com.aurasync.app.ui.screens.settings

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
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.aurasync.app.di.AppContainer
import com.aurasync.app.di.ViewModelFactories
import com.aurasync.app.domain.model.DiagnosticLevel
import com.aurasync.app.domain.model.ServerConfig
import com.aurasync.app.ui.components.ErrorBanner
import com.aurasync.app.ui.components.MetaRow
import com.aurasync.app.ui.components.SectionCard
import com.aurasync.app.ui.components.StatusChip
import com.aurasync.app.ui.theme.AuraColors

/**
 * Pantalla 3 · Ajustes.
 *
 * Único sitio donde se cambia la URL del backend. "Guardar y probar" valida,
 * persiste y consulta `/health`, así el usuario sabe si el cambio funciona antes
 * de lanzar un doblaje de veinte minutos.
 */
@Composable
fun SettingsScreen(container: AppContainer) {
    val viewModel: SettingsViewModel = viewModel(
        factory = ViewModelFactories.settings(container),
    )
    val state by viewModel.state.collectAsStateWithLifecycle()

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 18.dp, vertical = 20.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        Text(
            text = "Ajustes",
            style = MaterialTheme.typography.displaySmall,
            color = AuraColors.White,
        )
        Text(
            text = "Conexión con el backend de AuraSync",
            style = MaterialTheme.typography.bodyMedium,
            color = AuraColors.Silver,
        )

        if (state.error != null) {
            ErrorBanner(
                message = state.error.orEmpty(),
                hint = state.errorHint,
                actionLabel = if (state.diagnosing) null else "Diagnóstico",
                onAction = { viewModel.diagnose() },
            )
        }
        if (state.message != null) {
            StatusChip(text = state.message.orEmpty(), color = AuraColors.Success)
        }

        SectionCard(title = "Servidor", subtitle = "Dirección del backend FastAPI") {
            OutlinedTextField(
                value = state.baseUrl,
                onValueChange = viewModel::onBaseUrlChange,
                modifier = Modifier.fillMaxWidth(),
                label = { Text("URL base") },
                placeholder = { Text("http://192.168.1.20:8000") },
                singleLine = true,
                isError = state.urlError != null,
                supportingText = {
                    Text(
                        text = state.urlError
                            ?: "Se añade /api/v1/ automáticamente si falta.",
                        color = if (state.urlError != null) AuraColors.Danger else AuraColors.SilverMuted,
                    )
                },
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri),
                colors = fieldColors(),
            )

            Spacer(Modifier.height(12.dp))
            OutlinedTextField(
                value = state.timeoutSeconds,
                onValueChange = viewModel::onTimeoutChange,
                modifier = Modifier.fillMaxWidth(),
                label = { Text("Timeout por petición (s)") },
                singleLine = true,
                supportingText = {
                    Text(
                        text = "La separación y la conversión pueden tardar minutos. Máximo ${ServerConfig.MAX_TIMEOUT_SECONDS} s.",
                        color = AuraColors.SilverMuted,
                    )
                },
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                colors = fieldColors(),
            )

            Spacer(Modifier.height(16.dp))
            Text(
                text = "REINTENTOS DE RED",
                style = MaterialTheme.typography.labelSmall,
                color = AuraColors.SilverMuted,
            )
            Spacer(Modifier.height(8.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                (0..ServerConfig.MAX_RETRIES).forEach { value ->
                    AuraChoice(
                        text = value.toString(),
                        selected = state.retries == value,
                        onClick = { viewModel.onRetriesChange(value) },
                    )
                }
            }
            Text(
                text = "Solo se reintentan peticiones idempotentes (estado, perfiles, salud).",
                style = MaterialTheme.typography.bodySmall,
                color = AuraColors.SilverMuted,
                modifier = Modifier.padding(top = 8.dp),
            )

            Spacer(Modifier.height(16.dp))
            Text(
                text = "MOTOR PREFERIDO",
                style = MaterialTheme.typography.labelSmall,
                color = AuraColors.SilverMuted,
            )
            Spacer(Modifier.height(8.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf("auto" to "Auto", "rvc" to "RVC", "dsp" to "DSP").forEach { (value, label) ->
                    AuraChoice(
                        text = label,
                        selected = state.engine == value,
                        onClick = { viewModel.onEngineChange(value) },
                    )
                }
            }
        }

        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            Button(
                onClick = { viewModel.save(testAfterSave = true) },
                enabled = !state.testing && !state.loading,
                modifier = Modifier.weight(1f).height(50.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = AuraColors.Azul,
                    contentColor = AuraColors.White,
                ),
            ) {
                if (state.testing) {
                    CircularProgressIndicator(
                        modifier = Modifier.size(16.dp),
                        color = AuraColors.White,
                        strokeWidth = 2.dp,
                    )
                    Spacer(Modifier.size(8.dp))
                }
                Text(if (state.testing) "Probando…" else "Guardar y probar")
            }
            Button(
                onClick = { viewModel.save(testAfterSave = false) },
                enabled = !state.loading,
                modifier = Modifier.height(50.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = AuraColors.Graphite,
                    contentColor = AuraColors.Silver,
                ),
            ) {
                Text("Guardar")
            }
        }

        val health = state.health
        if (health != null) {
            SectionCard(title = "Estado del servidor") {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    StatusChip(
                        text = health.status.uppercase(),
                        color = if (health.status == "ok") AuraColors.Success else AuraColors.Warning,
                    )
                    StatusChip(text = "v${health.version}", color = AuraColors.Silver)
                    StatusChip(text = health.engine, color = AuraColors.Celeste)
                }
                Spacer(Modifier.height(14.dp))
                MetaRow("Separación lista", if (health.engineReady) "Sí" else "No")
                MetaRow("Motor de voz", health.voiceEngine)
                MetaRow("F0", health.f0Method ?: "—")
                MetaRow("Perfiles de voz", health.profiles.toString())
            }
        }

        // ------------------------------------------------------------ Diagnóstico
        SectionCard(
            title = "Diagnóstico de conexión",
            subtitle = "Comprueba URL, red, puerto y motores uno por uno",
        ) {
            Button(
                onClick = { viewModel.diagnose() },
                enabled = !state.diagnosing,
                modifier = Modifier.fillMaxWidth().height(48.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = AuraColors.Graphite,
                    contentColor = AuraColors.Celeste,
                ),
            ) {
                if (state.diagnosing) {
                    CircularProgressIndicator(
                        modifier = Modifier.size(16.dp),
                        color = AuraColors.Celeste,
                        strokeWidth = 2.dp,
                    )
                    Spacer(Modifier.size(8.dp))
                }
                Text(if (state.diagnosing) "Analizando…" else "Analizar conexión")
            }

            val report = state.report
            if (report != null) {
                Spacer(Modifier.height(14.dp))
                report.steps.forEach { step ->
                    DiagnosticRow(
                        label = step.label,
                        detail = step.detail,
                        millis = step.millis,
                        level = step.level,
                    )
                }
                if (report.advice.isNotEmpty()) {
                    Spacer(Modifier.height(12.dp))
                    report.advice.forEach { tip ->
                        Text(
                            text = "• $tip",
                            style = MaterialTheme.typography.bodySmall,
                            color = AuraColors.Silver,
                            modifier = Modifier.padding(bottom = 6.dp),
                        )
                    }
                }
            }
        }

        Text(
            text = "En el emulador, 10.0.2.2 apunta a la máquina anfitriona. " +
                "En un dispositivo físico usa la IP de tu equipo en la red local.",
            style = MaterialTheme.typography.bodySmall,
            color = AuraColors.SilverMuted,
            modifier = Modifier.padding(bottom = 12.dp),
        )
    }
}

@Composable
private fun DiagnosticRow(
    label: String,
    detail: String,
    millis: Long?,
    level: DiagnosticLevel,
) {
    val color = when (level) {
        DiagnosticLevel.OK -> AuraColors.Success
        DiagnosticLevel.WARN -> AuraColors.Warning
        DiagnosticLevel.FAIL -> AuraColors.Danger
    }
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 5.dp),
        verticalAlignment = Alignment.Top,
    ) {
        Box(
            modifier = Modifier
                .padding(top = 6.dp)
                .size(8.dp)
                .background(color, CircleShape),
        )
        Spacer(Modifier.size(10.dp))
        Column(modifier = Modifier.weight(1f)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Text(
                    text = label,
                    style = MaterialTheme.typography.titleSmall,
                    color = AuraColors.White,
                )
                if (millis != null) {
                    Text(
                        text = "$millis ms",
                        style = MaterialTheme.typography.bodySmall,
                        color = AuraColors.SilverMuted,
                    )
                }
            }
            Text(
                text = detail,
                style = MaterialTheme.typography.bodySmall,
                color = AuraColors.Silver,
            )
        }
    }
}

@Composable
private fun AuraChoice(text: String, selected: Boolean, onClick: () -> Unit) {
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

@Composable
private fun fieldColors() = OutlinedTextFieldDefaults.colors(
    focusedContainerColor = AuraColors.Graphite,
    unfocusedContainerColor = AuraColors.Graphite,
    focusedBorderColor = AuraColors.Azul,
    unfocusedBorderColor = AuraColors.Outline,
    focusedTextColor = AuraColors.White,
    unfocusedTextColor = AuraColors.White,
    focusedLabelColor = AuraColors.Celeste,
    unfocusedLabelColor = AuraColors.SilverMuted,
    cursorColor = AuraColors.Celeste,
    errorBorderColor = AuraColors.Danger,
)
