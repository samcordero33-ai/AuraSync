package com.aurasync.app.ui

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
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.GraphicEq
import androidx.compose.material3.Icon
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.NavigationRail
import androidx.compose.material3.NavigationRailItem
import androidx.compose.material3.NavigationRailItemDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.navigation.NavHostController
import androidx.navigation.NavType
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import androidx.navigation.navArgument
import com.aurasync.app.di.AppContainer
import com.aurasync.app.ui.navigation.Destination
import com.aurasync.app.ui.navigation.Routes
import com.aurasync.app.ui.screens.newdubbing.NewDubbingScreen
import com.aurasync.app.ui.screens.projects.ProjectDetailScreen
import com.aurasync.app.ui.screens.projects.ProjectsScreen
import com.aurasync.app.ui.screens.settings.SettingsScreen
import com.aurasync.app.ui.theme.AuraColors

/**
 * Raíz de la app.
 *
 * Navegación adaptativa: barra inferior en teléfono y rail lateral a partir de
 * 600 dp de ancho (tablet, plegable abierto o ventana grande). Cada sección tiene
 * su propia pantalla; nada se apila en una sola vista.
 */
@Composable
fun AuraSyncApp(container: AppContainer) {
    val navController = rememberNavController()
    val backStackEntry by navController.currentBackStackEntryAsState()
    val currentRoute = backStackEntry?.destination?.route
    val wideLayout = LocalConfiguration.current.screenWidthDp >= WIDE_BREAKPOINT_DP

    val onNavigate: (Destination) -> Unit = { destination ->
        navController.navigate(destination.route) {
            popUpTo(navController.graph.startDestinationId) { saveState = true }
            launchSingleTop = true
            restoreState = true
        }
    }

    Scaffold(
        containerColor = AuraColors.Ink,
        bottomBar = {
            if (!wideLayout) {
                AuraBottomBar(currentRoute = currentRoute, onNavigate = onNavigate)
            }
        },
    ) { padding ->
        Row(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .background(AuraColors.Ink),
        ) {
            if (wideLayout) {
                AuraRail(currentRoute = currentRoute, onNavigate = onNavigate)
            }
            NavHost(
                navController = navController,
                startDestination = Destination.NewDubbing.route,
                modifier = Modifier.fillMaxSize(),
            ) {
                composable(Destination.NewDubbing.route) {
                    NewDubbingScreen(
                        container = container,
                        onOpenProject = { jobId ->
                            navController.navigate(Routes.projectDetail(jobId))
                        },
                    )
                }
                composable(Destination.Projects.route) {
                    ProjectsScreen(
                        container = container,
                        onOpenProject = { jobId ->
                            navController.navigate(Routes.projectDetail(jobId))
                        },
                    )
                }
                composable(Destination.Settings.route) {
                    SettingsScreen(container = container)
                }
                composable(
                    route = Routes.PROJECT_DETAIL,
                    arguments = listOf(navArgument(Routes.ARG_JOB_ID) { type = NavType.StringType }),
                ) { entry ->
                    ProjectDetailScreen(
                        container = container,
                        jobId = entry.arguments?.getString(Routes.ARG_JOB_ID).orEmpty(),
                        onBack = { navController.popBackStack() },
                    )
                }
            }
        }
    }
}

@Composable
private fun AuraBottomBar(
    currentRoute: String?,
    onNavigate: (Destination) -> Unit,
) {
    NavigationBar(
        containerColor = AuraColors.Carbon,
        tonalElevation = 0.dp,
    ) {
        Destination.topLevel.forEach { destination ->
            NavigationBarItem(
                selected = currentRoute == destination.route,
                onClick = { onNavigate(destination) },
                icon = { Icon(destination.icon, contentDescription = destination.label) },
                label = { Text(destination.label) },
                colors = NavigationBarItemDefaults.colors(
                    selectedIconColor = AuraColors.Celeste,
                    selectedTextColor = AuraColors.Celeste,
                    indicatorColor = AuraColors.Azul.copy(alpha = 0.16f),
                    unselectedIconColor = AuraColors.SilverMuted,
                    unselectedTextColor = AuraColors.SilverMuted,
                ),
            )
        }
    }
}

@Composable
private fun AuraRail(
    currentRoute: String?,
    onNavigate: (Destination) -> Unit,
) {
    NavigationRail(
        containerColor = AuraColors.Carbon,
        header = { BrandMark() },
    ) {
        Spacer(Modifier.height(12.dp))
        Destination.topLevel.forEach { destination ->
            NavigationRailItem(
                selected = currentRoute == destination.route,
                onClick = { onNavigate(destination) },
                icon = { Icon(destination.icon, contentDescription = destination.label) },
                label = { Text(destination.label) },
                colors = NavigationRailItemDefaults.colors(
                    selectedIconColor = AuraColors.Celeste,
                    selectedTextColor = AuraColors.Celeste,
                    indicatorColor = AuraColors.Azul.copy(alpha = 0.16f),
                    unselectedIconColor = AuraColors.SilverMuted,
                    unselectedTextColor = AuraColors.SilverMuted,
                ),
            )
        }
    }
}

/** Marca de la app: cuadrado azul con la onda y el nombre. */
@Composable
private fun BrandMark() {
    Column(
        modifier = Modifier.padding(top = 20.dp, bottom = 4.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Box(
            modifier = Modifier
                .size(38.dp)
                .background(AuraColors.Azul.copy(alpha = 0.18f), RoundedCornerShape(12.dp)),
            contentAlignment = Alignment.Center,
        ) {
            Icon(
                imageVector = Icons.Rounded.GraphicEq,
                contentDescription = null,
                tint = AuraColors.Celeste,
                modifier = Modifier.size(20.dp),
            )
        }
        Text(
            text = "Aura",
            style = androidx.compose.material3.MaterialTheme.typography.labelMedium,
            fontWeight = FontWeight.SemiBold,
            color = AuraColors.White,
        )
    }
}

private const val WIDE_BREAKPOINT_DP = 600
