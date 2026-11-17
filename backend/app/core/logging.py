"""Configuración de logging homogénea para el backend."""

from __future__ import annotations

import logging
import sys

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S"


def configure_logging(level: str = "INFO") -> None:
    """Configura el logger raíz una sola vez (idempotente).

    Args:
        level: Nivel de log en texto (``DEBUG``, ``INFO``, ``WARNING``...).
    """
    root = logging.getLogger()
    if root.handlers:  # ya configurado (p. ej. por uvicorn)
        root.setLevel(level.upper())
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))

    root.setLevel(level.upper())
    root.addHandler(handler)

    # Demucs y torch son muy verbosos en INFO: los dejamos en WARNING.
    for noisy in ("demucs", "torch", "numba", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
