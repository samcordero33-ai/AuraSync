#!/usr/bin/env python3
"""Pipeline de doblaje completo contra un servidor AuraSync en ejecución.

Ejecuta, en orden, las tres fases del backend:

1. **Separación** (Demucs): voz aislada + instrumental.
2. **Transcripción y traducción** (WhisperX + traductor): texto con marcas por
   palabra y versión adaptada al español latino en los mismos intervalos.
3. **Conversión y mezcla** (RVC/DSP + masterización): voz clonada y máster final.

Uso::

    uvicorn backend.app.main:app --port 8000          # terminal 1

    # clonar la voz de un perfil registrado
    python scripts/dubbing_pipeline.py --file entrevista.mp4 --voice narrador

    # clonar a partir de una muestra (crea el perfil al vuelo)
    python scripts/dubbing_pipeline.py --file entrevista.mp4 --reference muestra.wav

    # sin traducción (solo separar, convertir y mezclar)
    python scripts/dubbing_pipeline.py --file entrevista.mp4 --voice narrador --skip-translate

El script imprime tiempos, niveles y el desfase medido en cada etapa, y deja los
archivos intermedios en ``--output-dir`` para poder auditarlos.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:8000"


def main() -> int:
    parser = argparse.ArgumentParser(description="Pipeline de doblaje de AuraSync")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="URL del backend")
    parser.add_argument("--file", type=Path, required=True, help="Audio o vídeo de entrada")
    parser.add_argument("--output-dir", type=Path, default=Path("dubbing-output"))
    parser.add_argument("--voice", default="neutro", help="Perfil de voz del catálogo")
    parser.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="Audio de referencia: crea el perfil al vuelo (requiere copiarlo a DATA_DIR)",
    )
    parser.add_argument("--pitch", type=float, default=0.0, help="Semitonos de ajuste de tono")
    parser.add_argument("--f0-method", default="auto", help="rmvpe | crepe | pyin | dsp | auto")
    parser.add_argument(
        "--engine", default=None, help="rvc | dsp | mock (por defecto, el servidor)"
    )
    parser.add_argument("--target-lufs", type=float, default=-16.0)
    parser.add_argument(
        "--skip-translate", action="store_true", help="Omitir transcripción/traducción"
    )
    parser.add_argument(
        "--timeout", type=float, default=3600.0, help="Timeout HTTP y deadline del job (s)"
    )
    parser.add_argument(
        "--poll-interval", type=float, default=0.5, help="Intervalo de polling del job (s)"
    )
    args = parser.parse_args()

    if not args.file.is_file():
        print(f"No existe el archivo: {args.file}", file=sys.stderr)
        return 2

    args.output_dir.mkdir(parents=True, exist_ok=True)
    api = f"{args.base_url.rstrip('/')}/api/v1"
    client = httpx.Client(base_url=args.base_url, timeout=args.timeout)

    try:
        health = client.get(f"{args.base_url}/health").json()
        print(
            f"servidor: {health['status']} | separación={health['engine']['engine']} "
            f"transcripción={health['transcription']['engine']} "
            f"voz={health['voice']['engine']} (F0 {health['voice']['f0_method']})"
        )
    except httpx.HTTPError as exc:
        print(f"No se pudo contactar con el backend: {exc}", file=sys.stderr)
        return 2

    # ------------------------------------------------------------------
    # 1) Subida y separación
    # ------------------------------------------------------------------
    started = time.perf_counter()
    with args.file.open("rb") as handle:
        upload = client.post(
            f"{api}/audio/upload",
            files={"file": (args.file.name, handle, "application/octet-stream")},
        )
    upload.raise_for_status()
    job_id = upload.json()["job_id"]
    print(f"\n[1/3] subida      {upload.json()['size_bytes'] / 1024:.1f} KB -> job {job_id}")

    separation = client.post(f"{api}/audio/separate", json={"job_id": job_id})
    separation.raise_for_status()
    data = separation.json()
    print(
        f"      separación  {data['model']} en {data['processing_seconds']:.1f}s "
        f"(RTF {data['realtime_factor']}, {data['duration_seconds']:.1f}s de audio)"
    )
    _save(client, data["vocals"]["download_url"], args.output_dir / "vocals.wav")
    _save(client, data["instrumental"]["download_url"], args.output_dir / "instrumental.wav")

    # ------------------------------------------------------------------
    # 2) Transcripción y traducción
    # ------------------------------------------------------------------
    transcript = None
    if not args.skip_translate:
        transcript = client.post(f"{api}/audio/transcribe", json={"job_id": job_id})
        if transcript.status_code == 200:
            body = transcript.json()
            words = len(body["words"])
            print(
                f"\n[2/3] transcripción {body['language']} · {len(body['segments'])} segmentos · "
                f"{words} palabras · alineado={body['aligned']} en {body['processing_seconds']:.1f}s"
            )
            (args.output_dir / "transcript.json").write_text(
                json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8"
            )

            translation = client.post(f"{api}/text/translate", json={"transcription": body})
            if translation.status_code == 200:
                translated = translation.json()
                stats = translated["stats"]
                print(
                    f"      traducción   {translated['provider']} · "
                    f"{stats['characters']} caracteres · "
                    f"{stats['overflow_segments']} desbordados · "
                    f"ritmo medio {stats['avg_speed_factor']:.2f}x"
                )
                (args.output_dir / "translation.json").write_text(
                    json.dumps(translated, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            else:
                print(f"      traducción   omitida ({translation.status_code})")
        else:
            print(
                f"\n[2/3] transcripción omitida ({transcript.status_code}: {transcript.text[:120]})"
            )
    else:
        print("\n[2/3] transcripción omitida por --skip-translate")

    # ------------------------------------------------------------------
    # 3) Conversión de voz
    # ------------------------------------------------------------------
    conversion_payload: dict[str, object] = {
        "job_id": job_id,
        "voice_id": args.voice,
        "pitch_shift": args.pitch,
        "f0_method": args.f0_method,
        "split_by_segment": False,
    }
    if args.engine:
        conversion_payload["engine"] = args.engine
    if args.reference:
        conversion_payload["reference_path"] = str(args.reference.resolve())

    conversion = client.post(f"{api}/voice/convert", json=conversion_payload)
    if conversion.status_code != 202:
        print(
            f"\n[3/3] conversión falló ({conversion.status_code}): {conversion.text[:300]}",
            file=sys.stderr,
        )
        return 1

    accepted = conversion.json()
    print(f"\n[3/3] conversión encolada -> job {accepted['job_id']}")
    try:
        converted = wait_conversion_job(
            client, accepted["status_url"], timeout=args.timeout, interval=args.poll_interval
        )
    except (httpx.HTTPError, TimeoutError, RuntimeError, ValueError) as exc:
        print(f"      conversión falló: {exc}", file=sys.stderr)
        return 1
    print(
        f"\n[3/3] conversión   {converted['engine']} · perfil '{converted['voice_id']}' · "
        f"F0 {converted['f0_method']} · {converted['pitch_semitones_applied']:+.2f} st · "
        f"{converted['processing_seconds']:.1f}s (RTF {converted['realtime_factor']})"
    )
    print(
        f"      sincronía    {converted['duration_ms']} ms · desfase máximo "
        f"{converted['max_offset_error_ms']:.0f} ms"
    )
    for warning in converted["warnings"]:
        print(f"      aviso        {warning}")
    _save(client, converted["download_url"], args.output_dir / "vocals_converted.wav")

    # ------------------------------------------------------------------
    # 4) Mezcla final
    # ------------------------------------------------------------------
    mixed = client.post(
        f"{api}/audio/mix",
        json={"job_id": job_id, "target_lufs": args.target_lufs, "output_format": "wav"},
    )
    if mixed.status_code != 200:
        print(
            f"      mezcla       falló ({mixed.status_code}): {mixed.text[:300]}", file=sys.stderr
        )
        return 1

    master = mixed.json()
    master_path = _save(client, master["download_url"], args.output_dir / "final_mix.wav")
    print(
        f"      mezcla       {master['lufs']:.1f} LUFS · pico {master['peak_dbfs']:.1f} dBFS · "
        f"ducking {master['ducking_applied_db']:.1f} dB · limitador "
        f"{master['limiter_reduction_db']:.1f} dB"
    )
    (args.output_dir / "report.json").write_text(
        json.dumps(
            {
                "job_id": job_id,
                "separation": data,
                "conversion": converted,
                "mix": master,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\ntotal {time.perf_counter() - started:.1f}s · máster en {master_path}")
    return 0


def wait_conversion_job(
    client: httpx.Client, status_url: str, *, timeout: float = 3600.0, interval: float = 0.5
) -> dict:
    """Consulta hasta completar; falla explícitamente sin mezclar una voz no convertida."""
    if timeout <= 0 or interval <= 0:
        raise ValueError("timeout e interval deben ser positivos")
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        response = client.get(status_url, timeout=min(10.0, remaining))
        response.raise_for_status()
        record = response.json()
        if record["status"] == "completed":
            if record.get("result") is None:
                raise RuntimeError("El job completado no contiene resultado")
            return record["result"]
        if record["status"] == "failed":
            raise RuntimeError(f"Job fallido: {record.get('error')}")
        if record["status"] not in {"queued", "processing"}:
            raise RuntimeError(f"Estado de job desconocido: {record['status']}")
        time.sleep(min(interval, max(0.0, deadline - time.monotonic())))
    raise TimeoutError(f"El job no terminó en {timeout}s ({status_url})")


def _save(client: httpx.Client, url: str, target: Path) -> Path:
    """Descarga un artefacto del servidor (la URL llega relativa a la raíz)."""
    response = client.get(url)
    response.raise_for_status()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(response.content)
    return target


if __name__ == "__main__":
    raise SystemExit(main())
