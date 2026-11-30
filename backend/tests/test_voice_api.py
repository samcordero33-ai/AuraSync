"""Tests HTTP de los endpoints de conversión de voz y mezcla (Fase 3)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.tests.utils import completed_conversion, write_voiced_wav

VOICE = "/api/v1/voice"
AUDIO = "/api/v1/audio"


def _prepare(client: TestClient, wav_bytes: bytes) -> str:
    """Sube y separa un archivo, devolviendo el ``job_id`` listo para convertir."""
    upload = client.post(
        "/api/v1/audio/upload", files={"file": ("voz.wav", wav_bytes, "audio/wav")}
    )
    assert upload.status_code == 201, upload.text
    job_id = upload.json()["job_id"]
    separated = client.post(f"{AUDIO}/separate", json={"job_id": job_id})
    assert separated.status_code == 200, separated.text
    return job_id


def _reference(client: TestClient, name: str = "referencia.wav") -> str:
    """Crea un WAV de referencia dentro del directorio de datos y devuelve su ruta."""
    root = client.app.state.storage.root  # type: ignore[attr-defined]
    path = write_voiced_wav(root / name, seconds=1.2, f0=150.0)
    return str(path)


# ----------------------------------------------------------------------
# POST /voice/convert
# ----------------------------------------------------------------------
def test_convert_uses_the_separated_vocals(client: TestClient, wav_bytes: bytes) -> None:
    job_id = _prepare(client, wav_bytes)

    response = client.post(f"{VOICE}/convert", json={"job_id": job_id, "voice_id": "neutro"})

    body = completed_conversion(client, response)
    assert body["job_id"] == job_id
    assert body["engine"] == "mock"
    assert body["duration_ms"] == 1000
    assert body["max_offset_error_ms"] == 0.0
    assert body["download_url"].endswith(f"/voice/jobs/{job_id}/converted")

    download = client.get(body["download_url"])
    assert download.status_code == 200
    assert download.headers["content-type"] == "audio/wav"


def test_convert_with_the_dsp_engine_changes_the_audio(
    dsp_client: TestClient, wav_bytes: bytes
) -> None:
    job_id = _prepare(dsp_client, wav_bytes)

    response = dsp_client.post(
        f"{VOICE}/convert",
        json={"job_id": job_id, "pitch_shift": 4.0, "f0_method": "dsp"},
    )

    body = completed_conversion(dsp_client, response)
    assert body["engine"] == "dsp"
    assert body["f0_method"] == "dsp"
    assert body["pitch_semitones_applied"] == 4.0
    assert body["duration_ms"] == 1000
    assert body["source_f0"]["median_hz"] is not None


def test_convert_creates_a_profile_from_a_reference(client: TestClient, wav_bytes: bytes) -> None:
    job_id = _prepare(client, wav_bytes)
    reference = _reference(client)

    response = client.post(
        f"{VOICE}/convert",
        json={
            "job_id": job_id,
            "reference_path": reference,
            "voice_id": "clon_demo",
            "engine": "mock",
        },
    )

    body = completed_conversion(client, response)
    assert body["voice_id"] == "clon_demo"
    listed = client.get(f"{VOICE}/profiles").json()
    assert "clon_demo" in {profile["voice_id"] for profile in listed["profiles"]}


def test_convert_requires_exactly_one_source(client: TestClient) -> None:
    assert client.post(f"{VOICE}/convert", json={"voice_id": "neutro"}).status_code == 422
    assert (
        client.post(f"{VOICE}/convert", json={"job_id": "a" * 32, "path": "/tmp/x.wav"}).status_code
        == 422
    )


def test_convert_rejects_paths_outside_the_data_dir(client: TestClient) -> None:
    response = client.post(f"{VOICE}/convert", json={"path": "/etc/passwd"})

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "forbidden_path"


def test_convert_with_unknown_voice_returns_404(client: TestClient, wav_bytes: bytes) -> None:
    job_id = _prepare(client, wav_bytes)

    response = client.post(f"{VOICE}/convert", json={"job_id": job_id, "voice_id": "fantasma"})

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "voice_not_found"


def test_convert_without_stems_returns_404(client: TestClient, wav_bytes: bytes) -> None:
    upload = client.post(
        "/api/v1/audio/upload", files={"file": ("voz.wav", wav_bytes, "audio/wav")}
    )
    job_id = upload.json()["job_id"]

    response = client.post(f"{VOICE}/convert", json={"job_id": job_id})

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "job_not_found"


def test_convert_persists_metadata(client: TestClient, wav_bytes: bytes) -> None:
    job_id = _prepare(client, wav_bytes)
    completed_conversion(client, client.post(f"{VOICE}/convert", json={"job_id": job_id}))

    response = client.get(f"{VOICE}/jobs/{job_id}/conversion")

    assert response.status_code == 200
    assert response.json()["params"]["index_rate"] == 0.75


def test_converted_download_404_without_conversion(client: TestClient) -> None:
    response = client.get(f"{VOICE}/jobs/{'a' * 32}/converted")

    assert response.status_code == 404


# ----------------------------------------------------------------------
# Perfiles de voz
# ----------------------------------------------------------------------
def test_profiles_listing_includes_the_builtin(client: TestClient) -> None:
    response = client.get(f"{VOICE}/profiles")

    assert response.status_code == 200
    body = response.json()
    assert body["total"] >= 1
    assert body["index_backend"] in {"faiss", "numpy"}
    assert body["profiles"][0]["voice_id"] == "neutro"


def test_create_profile_endpoint(client: TestClient) -> None:
    reference = _reference(client, "narrador.wav")

    response = client.post(
        f"{VOICE}/profiles",
        json={"voice_id": "narrador", "reference_path": reference, "name": "Narrador"},
    )

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["voice_id"] == "narrador"
    assert body["name"] == "Narrador"
    assert body["timbre_bands"] == 40
    assert body["f0_median_hz"] == 150.0 or abs(body["f0_median_hz"] - 150.0) < 8.0


def test_create_profile_rejects_path_outside_data_dir(client: TestClient) -> None:
    response = client.post(
        f"{VOICE}/profiles", json={"voice_id": "x1", "reference_path": "/etc/hosts"}
    )

    assert response.status_code == 403


# ----------------------------------------------------------------------
# POST /audio/mix
# ----------------------------------------------------------------------
def test_mix_uses_the_converted_vocal(client: TestClient, wav_bytes: bytes) -> None:
    job_id = _prepare(client, wav_bytes)
    completed_conversion(client, client.post(f"{VOICE}/convert", json={"job_id": job_id}))

    response = client.post(f"{AUDIO}/mix", json={"job_id": job_id})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["job_id"] == job_id
    assert body["lufs"] == -16.0 or abs(body["lufs"] + 16.0) < 0.6
    assert body["peak_dbfs"] <= -0.9
    assert body["vocal"]["source"] == "vocal"

    download = client.get(body["download_url"])
    assert download.status_code == 200
    assert download.headers["content-type"] == "audio/wav"


def test_mix_accepts_explicit_paths(client: TestClient, wav_bytes: bytes) -> None:
    job_id = _prepare(client, wav_bytes)
    root = client.app.state.storage.root  # type: ignore[attr-defined]
    vocal = root / job_id / "stems" / "vocals.wav"
    instrumental = root / job_id / "stems" / "instrumental.wav"

    response = client.post(
        f"{AUDIO}/mix",
        json={
            "vocal_path": str(vocal),
            "instrumental_path": str(instrumental),
            "target_lufs": -18.0,
            "output_format": "wav",
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert abs(body["lufs"] + 18.0) < 0.6
    # Sin job_id se crea uno nuevo para alojar el resultado.
    assert body["job_id"] is not None


def test_mix_requires_job_or_paths(client: TestClient) -> None:
    assert client.post(f"{AUDIO}/mix", json={}).status_code == 422
    assert client.post(f"{AUDIO}/mix", json={"vocal_path": "/tmp/a.wav"}).status_code == 422


def test_mix_with_unknown_job_returns_404(client: TestClient) -> None:
    response = client.post(f"{AUDIO}/mix", json={"job_id": "b" * 32})

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "job_not_found"


def test_mix_metadata_endpoint(client: TestClient, wav_bytes: bytes) -> None:
    job_id = _prepare(client, wav_bytes)
    client.post(f"{AUDIO}/mix", json={"job_id": job_id})

    response = client.get(f"{AUDIO}/jobs/{job_id}/mix/metadata")

    assert response.status_code == 200
    assert response.json()["params"]["target_lufs"] == -16.0


# ----------------------------------------------------------------------
# Salud
# ----------------------------------------------------------------------
def test_health_reports_voice_and_mixer(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["voice"]["engine"] == "mock"
    assert body["voice"]["ready"] is True
    assert body["voice"]["f0_methods"]["dsp"] is True
    assert body["mixer"]["loudness_standard"] == "ITU-R BS.1770-4"
    assert body["status"] == "ok"
