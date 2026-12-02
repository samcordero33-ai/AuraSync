package com.aurasync.app.data.remote

import com.aurasync.app.domain.model.DiagnosticLevel
import com.aurasync.app.domain.model.DiagnosticReport
import com.aurasync.app.domain.model.DiagnosticStep
import com.aurasync.app.data.remote.dto.HealthDto
import com.aurasync.app.data.remote.dto.PingDto
import com.google.gson.Gson
import java.io.IOException
import java.net.ConnectException
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.NoRouteToHostException
import java.net.Socket
import java.net.SocketTimeoutException
import java.net.UnknownHostException
import javax.net.ssl.SSLException
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import okhttp3.OkHttpClient
import okhttp3.Request

/**
 * Diagnóstico de conexión con el backend, paso a paso.
 *
 * El orden importa: cada comprobación descarta una causa distinta y la primera
 * que falla es la que el usuario tiene que arreglar.
 *
 * 1. **URL** — ¿lo que hay escrito en Ajustes es una URL utilizable?
 * 2. **DNS/host** — ¿el nombre resuelve a una IP?
 * 3. **TCP** — ¿hay alguien escuchando en host:puerto? (firewall, IP errónea,
 *    servidor apagado, backend escuchando solo en 127.0.0.1…)
 * 4. **HTTP `/ping`** — ¿responde la aplicación y no otro servicio del puerto?
 * 5. **`/health`** — ¿están los motores listos? (aviso, no fallo)
 */
class ConnectionDoctor(
    private val baseUrl: String,
    private val client: OkHttpClient = ApiFactory.diagnostic(),
    private val gson: Gson = ApiFactory.diagnosticGson,
    private val tcpTimeoutMs: Int = TCP_TIMEOUT_MS,
) {

    fun run(): DiagnosticReport {
        val steps = mutableListOf<DiagnosticStep>()
        val advice = mutableListOf<String>()

        val normalized = BaseUrl.normalize(baseUrl)
        if (normalized == null) {
            steps += DiagnosticStep(
                label = "URL",
                level = DiagnosticLevel.FAIL,
                detail = "«$baseUrl» no es una dirección http(s) válida.",
            )
            advice += "Escribe la dirección completa, por ejemplo http://192.168.1.20:8000."
            return DiagnosticReport(baseUrl, steps, advice)
        }
        steps += DiagnosticStep("URL", DiagnosticLevel.OK, normalized)

        val url = normalized.toHttpUrlOrNull()
            ?: return DiagnosticReport(baseUrl, steps, advice)
        val host = url.host
        val port = if (url.port > 0) url.port else url.scheme.defaultPort()

        // ---------------------------------------------------------------- DNS
        val dnsStarted = System.nanoTime()
        val address = try {
            InetAddress.getByName(host)
        } catch (unknown: UnknownHostException) {
            steps += DiagnosticStep(
                label = "Nombre",
                level = DiagnosticLevel.FAIL,
                detail = "No se pudo resolver «$host».",
                millis = elapsedMs(dnsStarted),
            )
            advice += "Revisa que el nombre esté bien escrito y que el dispositivo tenga red."
            return DiagnosticReport(baseUrl, steps, advice)
        }
        steps += DiagnosticStep(
            label = "Nombre",
            level = DiagnosticLevel.OK,
            detail = "$host → ${address.hostAddress}",
            millis = elapsedMs(dnsStarted),
        )

        // ---------------------------------------------------------------- TCP
        val tcpStarted = System.nanoTime()
        val tcpFailure = try {
            Socket().use { socket ->
                socket.connect(InetSocketAddress(address, port), tcpTimeoutMs)
            }
            null
        } catch (timeout: SocketTimeoutException) {
            "Sin respuesta en ${tcpTimeoutMs / 1000} s: los paquetes se pierden."
        } catch (refused: ConnectException) {
            "Conexión rechazada: nadie escucha en el puerto $port."
        } catch (route: NoRouteToHostException) {
            "Sin ruta hasta $host: redes distintas o firewall."
        } catch (tls: SSLException) {
            "El puerto habla TLS pero la URL es http://."
        } catch (io: IOException) {
            io.message ?: "Fallo de red al abrir el socket."
        }

        if (tcpFailure != null) {
            steps += DiagnosticStep(
                label = "TCP $host:$port",
                level = DiagnosticLevel.FAIL,
                detail = tcpFailure,
                millis = elapsedMs(tcpStarted),
            )
            advice += tcpAdvice(host, port, tcpFailure)
            return DiagnosticReport(baseUrl, steps, advice)
        }
        steps += DiagnosticStep(
            label = "TCP $host:$port",
            level = DiagnosticLevel.OK,
            detail = "Puerto abierto.",
            millis = elapsedMs(tcpStarted),
        )

        // ------------------------------------------------------------- /ping
        val pingUrl = normalized + "ping"
        val pingStarted = System.nanoTime()
        val ping = try {
            httpGet(pingUrl)
        } catch (io: IOException) {
            steps += DiagnosticStep(
                label = "HTTP /ping",
                level = DiagnosticLevel.FAIL,
                detail = "El puerto acepta la conexión pero no responde HTTP: ${io.describe()}",
                millis = elapsedMs(pingStarted),
            )
            advice += "El puerto $port parece ocupado por otro programa, no por AuraSync."
            return DiagnosticReport(baseUrl, steps, advice)
        }

        if (ping.first !in 200..299) {
            steps += DiagnosticStep(
                label = "HTTP /ping",
                level = DiagnosticLevel.FAIL,
                detail = "Respondió ${ping.first}. ${ping.second.take(120)}",
                millis = elapsedMs(pingStarted),
            )
            advice += when (ping.first) {
                404 -> "El servidor existe pero no es AuraSync, o la URL no apunta a /api/v1/."
                502, 503, 504 -> "Hay un proxy delante del backend y no lo alcanza."
                else -> "Revisa los logs del backend para ver qué devolvió ese código."
            }
            return DiagnosticReport(baseUrl, steps, advice)
        }

        val pingDto = runCatching { gson.fromJson(ping.second, PingDto::class.java) }.getOrNull()
        steps += DiagnosticStep(
            label = "HTTP /ping",
            level = DiagnosticLevel.OK,
            detail = "200 · ${pingDto?.app ?: "AuraSync"} v${pingDto?.version ?: "?"}",
            millis = elapsedMs(pingStarted),
        )

        // ----------------------------------------------------------- /health
        val healthStarted = System.nanoTime()
        val health = try {
            httpGet(normalized + "health")
        } catch (io: IOException) {
            steps += DiagnosticStep(
                label = "HTTP /health",
                level = DiagnosticLevel.WARN,
                detail = "No respondió: ${io.describe()}",
                millis = elapsedMs(healthStarted),
            )
            advice += "/ping funciona pero /health no: el servidor está arrancando o bloqueado."
            return DiagnosticReport(baseUrl, steps, advice)
        }

        val healthDto = runCatching { gson.fromJson(health.second, HealthDto::class.java) }.getOrNull()
        if (health.first !in 200..299 || healthDto == null) {
            steps += DiagnosticStep(
                label = "HTTP /health",
                level = DiagnosticLevel.WARN,
                detail = "Respondió ${health.first}.",
                millis = elapsedMs(healthStarted),
            )
            return DiagnosticReport(baseUrl, steps, advice)
        }

        val ready = healthDto.engine?.ready == true
        val voiceReady = healthDto.voice?.ready == true
        steps += DiagnosticStep(
            label = "HTTP /health",
            level = if (healthDto.status == "ok") DiagnosticLevel.OK else DiagnosticLevel.WARN,
            detail = "${healthDto.status} · ${healthDto.engine?.engine ?: "?"} · " +
                "voz ${healthDto.voice?.engine ?: "?"} · ${healthDto.voice?.profiles ?: 0} perfiles",
            millis = elapsedMs(healthStarted),
        )

        if (!ready) {
            advice += "La separación (Demucs) no está operativa: instala torch+demucs o usa " +
                "AURASYNC_ENGINE=mock para probar el flujo."
        }
        if (!voiceReady) {
            advice += "La conversión de voz no está operativa: revisa models/voices o " +
                "AURASYNC_VOICE_ENGINE."
        }
        return DiagnosticReport(baseUrl, steps, advice)
    }

    private fun httpGet(url: String): Pair<Int, String> {
        val request = Request.Builder().url(url).get().build()
        client.newCall(request).execute().use { response ->
            return response.code to response.body?.string().orEmpty()
        }
    }

    private fun tcpAdvice(host: String, port: Int, failure: String): String = when {
        "rechazada" in failure ->
            "Arranca el backend (make run) o revisa el puerto: no hay ningún proceso " +
                "escuchando en $port."

        "pierden" in failure ->
            if (host == "10.0.2.2" || host == "10.0.2.3" || host == "10.0.3.2") {
                "Ese alias solo funciona dentro del emulador. En un dispositivo real usa la " +
                    "IP del ordenador (ipconfig / ifconfig) y arranca el backend con " +
                    "make run, que escucha en 0.0.0.0:$port."
            } else {
                "El puerto $port no es alcanzable desde este dispositivo: comprueba el " +
                    "firewall del ordenador, que el backend escuche en 0.0.0.0 (no en " +
                    "127.0.0.1) y que ambos estén en la misma red Wi-Fi."
            }

        "ruta" in failure -> "Están en redes distintas: conecta el móvil a la misma Wi-Fi."
        else -> "No se pudo abrir el socket hacia $host:$port."
    }

    private fun Throwable.describe(): String =
        message?.takeIf { it.isNotBlank() } ?: this::class.java.simpleName

    private fun elapsedMs(startNanos: Long): Long =
        (System.nanoTime() - startNanos) / 1_000_000

    private companion object {
        const val TCP_TIMEOUT_MS = 5_000
    }
}

private fun String.defaultPort(): Int = if (equals("https", ignoreCase = true)) 443 else 80
