package com.aurasync.app

import android.graphics.Color
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import com.aurasync.app.di.AppContainer
import com.aurasync.app.ui.AuraSyncApp
import com.aurasync.app.ui.theme.AuraSyncTheme

class MainActivity : ComponentActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // La app es siempre oscura: se fuerzan iconos claros en las barras del sistema.
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(Color.TRANSPARENT),
        )

        val container: AppContainer = (application as AuraSyncApplication).container

        setContent {
            AuraSyncTheme {
                AuraSyncApp(container = container)
            }
        }
    }
}
