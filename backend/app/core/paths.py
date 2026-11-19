"""Resolución segura de rutas aportadas por el cliente.

Varios endpoints aceptan una ruta absoluta (``path``, ``reference_path``,
``vocal_path``…) en lugar de un ``job_id``. Aceptar rutas arbitrarias sería una
lectura de archivos del servidor disfrazada de parámetro, así que toda ruta pasa
por aquí: se resuelve (siguiendo *symlinks*) y se exige que quede **dentro** del
directorio de datos.

Es la única puerta de entrada de rutas externas al dominio; si mañana se añade un
nuevo endpoint con ``path``, debe usar esta función.
"""

from __future__ import annotations

from pathlib import Path

from .exceptions import ForbiddenPathError, InvalidPayloadError


def resolve_within(raw: str | Path, root: Path, *, field: str = "path") -> Path:
    """Resuelve ``raw`` y verifica que sea un archivo dentro de ``root``.

    Args:
        raw: Ruta aportada por el cliente (absoluta o con ``~``).
        root: Directorio de datos permitido (``AURASYNC_DATA_DIR``).
        field: Nombre del campo, solo para el mensaje de error.

    Returns:
        La ruta absoluta ya resuelta.

    Raises:
        InvalidPayloadError: Si la ruta no existe o no es un archivo.
        ForbiddenPathError: Si apunta fuera del directorio de datos.
    """
    candidate = Path(raw).expanduser()
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise InvalidPayloadError(
            f"La ruta de '{field}' no existe o no es accesible.",
            details={field: str(candidate)},
        ) from exc

    if not resolved.is_relative_to(Path(root).resolve()):
        raise ForbiddenPathError(
            f"'{field}' debe apuntar a un archivo dentro del directorio de datos.",
            details={field: str(candidate), "data_dir": str(Path(root).resolve())},
        )
    if not resolved.is_file():
        raise InvalidPayloadError(
            f"'{field}' debe ser un archivo, no un directorio.",
            details={field: str(resolved)},
        )
    return resolved
