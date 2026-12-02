package com.aurasync.app

import android.app.Application
import com.aurasync.app.di.AppContainer

class AuraSyncApplication : Application() {

    lateinit var container: AppContainer
        private set

    override fun onCreate() {
        super.onCreate()
        container = AppContainer(this)
    }
}
