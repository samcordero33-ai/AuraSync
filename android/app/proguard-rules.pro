# Los DTO se deserializan por reflexión con Gson: hay que conservar sus nombres.
-keep class com.aurasync.app.data.remote.dto.** { *; }
-keep class com.aurasync.app.domain.model.** { *; }
-keepattributes Signature
-keepattributes *Annotation*
-dontwarn okhttp3.**
-dontwarn okio.**
-dontwarn retrofit2.**
