plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.compose)
}

// URL por defecto del backend. `10.0.2.2` es el host de desarrollo visto desde el
// emulador de Android; en un dispositivo real se cambia desde la pantalla Ajustes
// o al compilar: ./gradlew assembleDebug -PaurasyncBaseUrl=http://192.168.1.20:8000/api/v1/
val aurasyncBaseUrl: String =
    (project.findProperty("aurasyncBaseUrl") as String?) ?: "http://10.0.2.2:8000/api/v1/"

// Versión inyectable desde CI para que el APK publicado coincida con el tag:
// ./gradlew assembleRelease -PaurasyncVersionName=1.2.0 -PaurasyncVersionCode=42
val aurasyncVersionName: String =
    (project.findProperty("aurasyncVersionName") as String?) ?: "1.0.0"
val aurasyncVersionCode: Int =
    (project.findProperty("aurasyncVersionCode") as String?)?.toIntOrNull() ?: 1

android {
    namespace = "com.aurasync.app"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.aurasync.app"
        minSdk = 26
        targetSdk = 34
        versionCode = aurasyncVersionCode
        versionName = aurasyncVersionName

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        buildConfigField("String", "DEFAULT_BASE_URL", "\"$aurasyncBaseUrl\"")
    }

    // Firma opcional: el keystore nunca vive en el repositorio. CI lo decodifica
    // desde el secreto ANDROID_KEYSTORE_BASE64 a un archivo temporal y exporta
    // AURASYNC_KEYSTORE_PATH; en local, sin esas variables, no se crea el bloque
    // y `assembleRelease` produce un APK sin firmar.
    signingConfigs {
        val keystorePath: String? = System.getenv("AURASYNC_KEYSTORE_PATH")
        if (!keystorePath.isNullOrBlank()) {
            create("release") {
                storeFile = file(keystorePath)
                storePassword = System.getenv("AURASYNC_KEYSTORE_PASSWORD")
                keyAlias = System.getenv("AURASYNC_KEY_ALIAS")
                keyPassword = System.getenv("AURASYNC_KEY_PASSWORD")
            }
        }
    }

    buildTypes {
        debug {
            applicationIdSuffix = ".debug"
            versionNameSuffix = "-debug"
            isMinifyEnabled = false
        }
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            signingConfig = signingConfigs.findByName("release")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    packaging {
        resources {
            excludes += setOf("/META-INF/{AL2.0,LGPL2.1}", "/META-INF/LICENSE*", "/META-INF/*.kotlin_module")
        }
    }

    testOptions {
        unitTests {
            isIncludeAndroidResources = true
            isReturnDefaultValues = true
        }
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.lifecycle.runtime.compose)
    implementation(libs.androidx.lifecycle.viewmodel.compose)
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.navigation.compose)
    implementation(libs.androidx.datastore.preferences)

    implementation(platform(libs.compose.bom))
    implementation(libs.compose.ui)
    implementation(libs.compose.ui.graphics)
    implementation(libs.compose.ui.tooling.preview)
    implementation(libs.compose.material3)
    implementation(libs.compose.material3.window)
    implementation(libs.compose.material.icons)
    debugImplementation(libs.compose.ui.tooling)

    // Reproducción de la vista previa del resultado.
    implementation(libs.androidx.media3.exoplayer)
    implementation(libs.androidx.media3.ui)

    // Red: Retrofit + OkHttp + Gson (DTO con @SerializedName, sin kapt).
    implementation(libs.retrofit)
    implementation(libs.retrofit.gson)
    implementation(libs.okhttp)
    implementation(libs.okhttp.logging)
    implementation(libs.gson)
    implementation(libs.coroutines.android)

    testImplementation(libs.junit)
    testImplementation(libs.kotlin.test)
    testImplementation(libs.coroutines.test)
    testImplementation(libs.okhttp.mockwebserver)
}
