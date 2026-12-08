#!/usr/bin/env python3
"""Crea o actualiza el Space de Hugging Face con el backend de AuraSync.

El token se lee **solo** de la variable de entorno ``HF_TOKEN``: nunca se escribe
en un archivo, ni en el repositorio, ni en los argumentos del proceso (donde
aparecería en ``ps``).

Uso::

    export HF_TOKEN=hf_...
    python scripts/deploy_hf_space.py --repo Samael-00/AuraSync

    # sin token ni red: prepara el árbol y dice qué subiría
    python scripts/deploy_hf_space.py --repo Samael-00/AuraSync --dry-run

El Space se compone en un directorio temporal con la disposición exacta que
espera Docker (``backend/``, ``models/``, ``requirements-space.txt``,
``Dockerfile``, ``README.md``). No se suben tests, cachés ni pesos.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPACE_SRC = ROOT / "deploy" / "huggingface"

IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", "tests")


def fail(message: str) -> None:
    print(f"✗ {message}", file=sys.stderr)
    raise SystemExit(1)


def stage_space(target: Path) -> list[Path]:
    """Copia al directorio temporal solo lo que necesita el contenedor."""
    target.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "backend", target / "backend", ignore=IGNORE, dirs_exist_ok=True)
    shutil.copytree(ROOT / "models", target / "models", ignore=IGNORE, dirs_exist_ok=True)
    shutil.copy2(ROOT / "requirements-space.txt", target / "requirements-space.txt")
    shutil.copy2(SPACE_SRC / "Dockerfile", target / "Dockerfile")
    shutil.copy2(SPACE_SRC / "README.md", target / "README.md")
    return sorted(p for p in target.rglob("*") if p.is_file())


def wait_running(api, repo_id: str, timeout: int) -> str:
    """Espera a que el Space salga de BUILDING/RUNNING_BUILD."""
    from huggingface_hub.utils import HfHubHTTPError

    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        try:
            info = api.space_info(repo_id)
            stage = str((info.runtime or {}).get("stage"))
        except HfHubHTTPError:
            stage = "UNKNOWN"
        if stage != last:
            print(f"  · stage: {stage}")
            last = stage
        if stage == "RUNNING":
            return stage
        if stage in {"BUILD_ERROR", "CONFIG_ERROR", "RUNTIME_ERROR", "PAUSED"}:
            return stage
        time.sleep(10)
    return str(last)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="Samael-00/AuraSync", help="<usuario>/<space>")
    parser.add_argument("--private", action="store_true", help="crear el Space privado")
    parser.add_argument("--dry-run", action="store_true", help="no toca la red")
    parser.add_argument("--wait", type=int, default=900, help="segundos de espera al build")
    parser.add_argument("--keep", action="store_true", help="no borrar el árbol temporal")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token and not args.dry_run:
        fail("falta HF_TOKEN en el entorno (export HF_TOKEN=hf_...)")

    workdir = Path(tempfile.mkdtemp(prefix="aurasync-space-"))
    files = stage_space(workdir)
    total = sum(p.stat().st_size for p in files)

    print(f"Space destino : {args.repo}")
    print(f"Árbol         : {workdir}")
    print(f"Archivos      : {len(files)} ({total / 1024:.1f} KB)")
    for path in files:
        if path.parent == workdir or path.name in {"Dockerfile", "README.md"}:
            print(f"  · {path.relative_to(workdir)} ({path.stat().st_size / 1024:.1f} KB)")

    if args.dry_run:
        print("\n(dry-run) árbol preparado, no se ha creado ni subido nada.")
        if not args.keep:
            shutil.rmtree(workdir, ignore_errors=True)
        return 0

    from huggingface_hub import HfApi
    from huggingface_hub.utils import HfHubHTTPError

    api = HfApi(token=token)
    try:
        print(f"Autenticado   : {api.whoami().get('name')}")
    except HfHubHTTPError as exc:
        fail(f"token rechazado por Hugging Face: {exc}")

    try:
        api.create_repo(
            repo_id=args.repo,
            repo_type="space",
            space_sdk="docker",
            private=args.private,
            exist_ok=True,
        )
        print("Repositorio   : creado o ya existente")
    except HfHubHTTPError as exc:
        text = str(exc)
        if "402" in text or "PRO subscription" in text:
            fail(
                "Hugging Face rechaza el Space (HTTP 402): los Spaces con SDK "
                "docker/gradio sobre cpu-basic exigen suscripción PRO.\n"
                "  Opciones:\n"
                "    1. Activar PRO en https://huggingface.co/pro y repetir este script.\n"
                "    2. Desplegar la misma imagen en un host gratuito (deploy/README.md).\n"
                "  Los Spaces estáticos sí son gratuitos, pero no ejecutan Python."
            )
        fail(f"no se pudo crear el Space: {exc}")

    print("Subiendo      : ", end="", flush=True)
    api.upload_folder(
        repo_id=args.repo,
        repo_type="space",
        folder_path=str(workdir),
        commit_message="deploy: backend AuraSync (FastAPI + worker de jobs)",
    )
    print("hecho")

    print(f"Esperando build (máx. {args.wait} s)…")
    stage = wait_running(api, args.repo, args.wait)
    slug = args.repo.replace("/", "-").replace("_", "-").lower()
    url = f"https://{slug}.hf.space"

    print(f"\nstage final    : {stage}")
    print(f"URL del Space  : https://huggingface.co/spaces/{args.repo}")
    print(f"API para la app: {url}/api/v1/")
    if not args.keep:
        shutil.rmtree(workdir, ignore_errors=True)
    if stage != "RUNNING":
        print("El build no terminó en RUNNING: revisa los logs del Space.")
        return 1
    print(f"Ping           : {url}/api/v1/ping")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
