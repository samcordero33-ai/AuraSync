"""Gestión del almacenamiento temporal de trabajos.

Cada petición crea un *job* con un identificador opaco y un árbol de directorios
aislado::

    <data_dir>/<job_id>/
        input/    # archivo original subido por el usuario
        work/     # WAV normalizado (44.1 kHz, estéreo) usado por Demucs
        stems/    # resultados: vocals.wav / instrumental.wav

El identificador se valida con una expresión regular antes de tocar el sistema
de archivos para impedir *path traversal* (``../../etc/passwd``).
"""

from __future__ import annotations

import hashlib
import logging
import re
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from .exceptions import InvalidPayloadError, JobNotFoundError, PayloadTooLargeError

logger = logging.getLogger(__name__)

JOB_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_CHUNK_SIZE = 1024 * 1024  # 1 MiB


@dataclass(frozen=True, slots=True)
class StoredUpload:
    """Metadatos del archivo persistido en disco."""

    path: Path
    filename: str
    size_bytes: int
    sha256: str


class JobStorage:
    """Repositorio en disco de los trabajos de separación."""

    def __init__(self, root: Path, *, max_upload_bytes: int, ttl_hours: int = 12) -> None:
        self._root = Path(root).resolve()
        self._max_upload_bytes = max_upload_bytes
        self._ttl_hours = ttl_hours
        self._root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Rutas
    # ------------------------------------------------------------------
    @property
    def root(self) -> Path:
        return self._root

    def create_job(self) -> str:
        """Crea el árbol de directorios de un trabajo nuevo y devuelve su id."""
        job_id = uuid.uuid4().hex
        for sub in ("input", "work", "stems", "transcripts", "converted", "mixes"):
            (self._root / job_id / sub).mkdir(parents=True, exist_ok=True)
        logger.info("job creado id=%s", job_id)
        return job_id

    def job_dir(self, job_id: str) -> Path:
        """Devuelve el directorio del trabajo validando el identificador."""
        if not JOB_ID_PATTERN.match(job_id or ""):
            raise JobNotFoundError("Identificador de trabajo inválido.")
        path = self._root / job_id
        if not path.is_dir():
            raise JobNotFoundError(
                "El trabajo no existe o expiró. Vuelve a subir el archivo.",
                details={"job_id": job_id},
            )
        return path

    def input_dir(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "input"

    def work_dir(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "work"

    def stems_dir(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "stems"

    def transcripts_dir(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "transcripts"

    def transcript_path(self, job_id: str) -> Path:
        """Ruta del ``transcript.json`` persistido para un trabajo."""
        return self.transcripts_dir(job_id) / "transcript.json"

    def converted_dir(self, job_id: str) -> Path:
        """Pistas vocales convertidas (Fase 3)."""
        return self.job_dir(job_id) / "converted"

    def converted_path(self, job_id: str) -> Path:
        """WAV de la voz convertida con el perfil solicitado."""
        return self.converted_dir(job_id) / "vocals_converted.wav"

    def conversion_meta_path(self, job_id: str) -> Path:
        """Metadatos de la última conversión (parámetros, F0, sincronía)."""
        return self.converted_dir(job_id) / "conversion.json"

    def mixes_dir(self, job_id: str) -> Path:
        """Mezclas finales del trabajo."""
        return self.job_dir(job_id) / "mixes"

    def mix_path(self, job_id: str, extension: str = "wav") -> Path:
        """Ruta de la mezcla final con la extensión indicada."""
        return self.mixes_dir(job_id) / f"final_mix.{extension.lstrip('.')}"

    def mix_meta_path(self, job_id: str) -> Path:
        """Métricas de la última mezcla."""
        return self.mixes_dir(job_id) / "mix.json"

    # ------------------------------------------------------------------
    # Escritura
    # ------------------------------------------------------------------
    def save_upload(self, job_id: str, filename: str | None, stream: BinaryIO) -> StoredUpload:
        """Persiste el flujo de subida en ``input/`` calculando su SHA-256.

        Args:
            job_id: Trabajo destino.
            filename: Nombre original aportado por el cliente.
            stream: Flujo binario de lectura (``UploadFile.file``).

        Raises:
            PayloadTooLargeError: Si el archivo excede ``max_upload_bytes``.
        """
        safe_name = self._sanitize_filename(filename)
        destination = self.input_dir(job_id) / safe_name

        digest = hashlib.sha256()
        size = 0
        with destination.open("wb") as target:
            while chunk := stream.read(_CHUNK_SIZE):
                size += len(chunk)
                if size > self._max_upload_bytes:
                    target.close()
                    destination.unlink(missing_ok=True)
                    raise PayloadTooLargeError(
                        f"El archivo supera el límite de {self._max_upload_bytes // (1024 * 1024)} MB.",
                        details={"max_size_bytes": self._max_upload_bytes},
                    )
                digest.update(chunk)
                target.write(chunk)

        if size == 0:
            destination.unlink(missing_ok=True)
            raise InvalidPayloadError("El archivo recibido está vacío.")

        logger.info("archivo guardado job=%s name=%s size=%d", job_id, safe_name, size)
        return StoredUpload(
            path=destination,
            filename=safe_name,
            size_bytes=size,
            sha256=digest.hexdigest(),
        )

    # ------------------------------------------------------------------
    # Lectura / borrado
    # ------------------------------------------------------------------
    def list_stems(self, job_id: str) -> dict[str, Path]:
        """Devuelve las pistas ya generadas para un trabajo (nombre -> ruta)."""
        stems: dict[str, Path] = {}
        for path in sorted(self.stems_dir(job_id).glob("*.wav")):
            stems[path.stem] = path
        return stems

    def delete_job(self, job_id: str) -> None:
        """Elimina el trabajo y todo su contenido del disco."""
        shutil.rmtree(self.job_dir(job_id), ignore_errors=True)
        logger.info("job eliminado id=%s", job_id)

    def purge_expired(self) -> int:
        """Borra los trabajos más antiguos que el TTL configurado.

        Returns:
            Número de trabajos eliminados.
        """
        if self._ttl_hours <= 0:
            return 0

        threshold = time.time() - self._ttl_hours * 3600
        removed = 0
        for entry in self._root.iterdir():
            if not entry.is_dir() or not JOB_ID_PATTERN.match(entry.name):
                continue
            try:
                if entry.stat().st_mtime < threshold:
                    shutil.rmtree(entry, ignore_errors=True)
                    removed += 1
            except OSError:  # pragma: no cover - carrera con otro worker
                logger.warning("no se pudo purgar el job %s", entry.name, exc_info=True)
        if removed:
            logger.info("purgados %d trabajos expirados (ttl=%dh)", removed, self._ttl_hours)
        return removed

    def stats(self) -> dict[str, float | int | str]:
        """Resumen del almacenamiento, usado por ``/health``."""
        jobs = sum(1 for entry in self._root.iterdir() if entry.is_dir())
        usage = shutil.disk_usage(self._root)
        return {
            "data_dir": str(self._root),
            "active_jobs": jobs,
            "free_disk_gb": round(usage.free / (1024**3), 2),
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _sanitize_filename(filename: str | None) -> str:
        """Normaliza el nombre del archivo para que sea seguro en disco."""
        raw = Path(filename or "upload").name  # descarta rutas del cliente
        cleaned = _UNSAFE_CHARS.sub("_", raw).strip("._") or "upload"
        return cleaned[:120]
