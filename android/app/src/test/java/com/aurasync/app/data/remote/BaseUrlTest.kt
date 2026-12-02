package com.aurasync.app.data.remote

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

/**
 * La URL base la escribe una persona: estos tests fijan exactamente qué se acepta
 * y cómo se normaliza antes de entregársela a Retrofit.
 */
class BaseUrlTest {

    @Test
    fun `adds http scheme and api prefix when missing`() {
        assertEquals(
            "http://10.0.2.2:8000/api/v1/",
            BaseUrl.normalize("10.0.2.2:8000"),
        )
    }

    @Test
    fun `keeps https and existing prefix`() {
        assertEquals(
            "https://aurasync.example.com/api/v1/",
            BaseUrl.normalize("https://aurasync.example.com/api/v1"),
        )
    }

    @Test
    fun `trims trailing slash and query`() {
        assertEquals(
            "http://192.168.1.20:8000/api/v1/",
            BaseUrl.normalize("http://192.168.1.20:8000/?token=abc"),
        )
    }

    @Test
    fun `ignores path after api v1`() {
        assertEquals(
            "http://host:9000/api/v1/",
            BaseUrl.normalize("http://host:9000/api/v1/audio/upload"),
        )
    }

    @Test
    fun `rejects blank input`() {
        assertNull(BaseUrl.normalize("   "))
    }

    @Test
    fun `rejects invalid host`() {
        assertNull(BaseUrl.normalize("http://"))
    }

    @Test
    fun `resolve builds absolute download url from relative path`() {
        assertEquals(
            "http://host:8000/api/v1/audio/jobs/abc/mix",
            BaseUrl.resolve("http://host:8000/api/v1/", "/api/v1/audio/jobs/abc/mix"),
        )
    }

    @Test
    fun `resolve keeps already absolute urls`() {
        val absolute = "https://cdn.example.com/file.mp3"
        assertEquals(absolute, BaseUrl.resolve("http://host:8000/api/v1/", absolute))
    }
}
