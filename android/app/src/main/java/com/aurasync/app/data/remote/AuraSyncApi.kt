package com.aurasync.app.data.remote

import com.aurasync.app.data.remote.dto.ConvertRequestDto
import com.aurasync.app.data.remote.dto.HealthDto
import com.aurasync.app.data.remote.dto.JobAcceptedDto
import com.aurasync.app.data.remote.dto.JobStatusDto
import com.aurasync.app.data.remote.dto.MixRequestDto
import com.aurasync.app.data.remote.dto.MixResponseDto
import com.aurasync.app.data.remote.dto.PingDto
import com.aurasync.app.data.remote.dto.SeparateRequestDto
import com.aurasync.app.data.remote.dto.SeparationResponseDto
import com.aurasync.app.data.remote.dto.TranscribeRequestDto
import com.aurasync.app.data.remote.dto.TranscriptionResponseDto
import com.aurasync.app.data.remote.dto.TranslateRequestDto
import com.aurasync.app.data.remote.dto.TranslationResponseDto
import com.aurasync.app.data.remote.dto.UploadResponseDto
import com.aurasync.app.data.remote.dto.VoiceListDto
import okhttp3.MultipartBody
import retrofit2.http.Body
import retrofit2.http.DELETE
import retrofit2.http.GET
import retrofit2.http.Multipart
import retrofit2.http.POST
import retrofit2.http.Part
import retrofit2.http.Path

/**
 * Superficie HTTP del backend de AuraSync (prefijo `/api/v1/`).
 *
 * Todas las llamadas son `suspend`: Retrofit las ejecuta en su propio
 * `Dispatcher` de OkHttp y la UI nunca bloquea el hilo principal.
 */
interface AuraSyncApi {

    /** Señal de vida barata: sirve para separar "no llego" de "está degradado". */
    @GET("ping")
    suspend fun ping(): PingDto

    @GET("health")
    suspend fun health(): HealthDto

    @GET("voice/profiles")
    suspend fun voiceProfiles(): VoiceListDto

    /** Subida multipart; devuelve el `job_id` que encadena el resto del pipeline. */
    @Multipart
    @POST("audio/upload")
    suspend fun upload(@Part file: MultipartBody.Part): UploadResponseDto

    @POST("audio/separate")
    suspend fun separate(@Body body: SeparateRequestDto): SeparationResponseDto

    @POST("audio/transcribe")
    suspend fun transcribe(@Body body: TranscribeRequestDto): TranscriptionResponseDto

    @POST("text/translate")
    suspend fun translate(@Body body: TranslateRequestDto): TranslationResponseDto

    /** Responde **202 Accepted** con el estado inicial; hay que sondear [jobStatus]. */
    @POST("voice/convert")
    suspend fun convert(@Body body: ConvertRequestDto): JobAcceptedDto

    @GET("jobs/{jobId}")
    suspend fun jobStatus(@Path("jobId") jobId: String): JobStatusDto

    @POST("audio/mix")
    suspend fun mix(@Body body: MixRequestDto): MixResponseDto

    @DELETE("audio/jobs/{jobId}")
    suspend fun deleteJob(@Path("jobId") jobId: String)
}
