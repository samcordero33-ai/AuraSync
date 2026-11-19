"""Catálogo de perfiles de voz (voice models / voice vectors).

Un *perfil de voz* reúne todo lo que el motor de conversión necesita para imitar
un timbre:

* ``model_path`` — checkpoint ``.pth`` de RVC (el modelo generativo real).
* ``index_path`` — índice FAISS ``.index`` con los vectores del hablante, usado
  para la búsqueda por similitud (``index_rate``).
* ``reference_path`` — audio de referencia del que se extraen los *voice vectors*
  (F0, formantes y LTAS) cuando no hay checkpoint, o para caracterizar el timbre.

El registro descubre los perfiles de tres formas, en este orden:

1. ``voices.json`` (manifiesto explícito, el recomendado en producción).
2. Archivos ``.pth`` sueltos en el directorio de modelos (se registran por nombre).
3. Perfiles construidos al vuelo a partir de un audio de referencia.

El análisis acústico se cachea en ``<voice_id>.profile.json``: extraer F0 y
formantes tarda segundos y no cambia mientras no cambie el audio.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np

from ..core.exceptions import InvalidPayloadError, VoiceNotFoundError
from .audio_io import load_audio
from .f0 import F0Extractor
from .voice_analysis import (
    TIMBRE_BANDS,
    FormantEstimate,
    estimate_formants,
    timbre_distance,
    timbre_vector,
)

logger = logging.getLogger(__name__)

MANIFEST_NAME = "voices.json"
#: Perfil vacío que sirve de línea base: aplica solo los parámetros del cliente.
BUILTIN_VOICE_ID = "neutro"


@dataclass(frozen=True, slots=True)
class VoiceProfile:
    """Perfil de timbre listo para el motor de conversión."""

    voice_id: str
    name: str
    description: str | None = None
    model_path: Path | None = None
    index_path: Path | None = None
    reference_path: Path | None = None
    sample_rate: int = 44_100
    f0_median_hz: float | None = None
    f0_std_hz: float | None = None
    voiced_ratio: float | None = None
    formants: FormantEstimate = field(default_factory=FormantEstimate)
    timbre: np.ndarray | None = None
    source: Literal["manifest", "discovered", "reference", "builtin"] = "manifest"

    @property
    def rvc_ready(self) -> bool:
        """``True`` si hay checkpoint para el backend neuronal de RVC."""
        return self.model_path is not None and self.model_path.is_file()

    @property
    def has_index(self) -> bool:
        """``True`` si existe el índice FAISS del hablante (búsqueda vectorial)."""
        return self.index_path is not None and self.index_path.is_file()

    @property
    def has_timbre(self) -> bool:
        return self.timbre is not None and self.timbre.size > 0

    @property
    def embedding(self) -> np.ndarray | None:
        """Vector de recuperación: LTAS normalizado (norma 1).

        Se indexa solo la *forma* del espectro, que es lo que identifica un timbre;
        la F0 se ajusta después con ``match_profile_f0``. Normalizar a norma 1 hace
        que el producto interno de FAISS equivalga a la similitud coseno.
        """
        if not self.has_timbre:
            return None
        vector = np.asarray(self.timbre, dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm > 0 else None

    def describe(self) -> dict[str, object]:
        """Resumen serializable para la API (sin volcar vectores completos)."""
        return {
            "voice_id": self.voice_id,
            "name": self.name,
            "description": self.description,
            "source": self.source,
            "sample_rate": self.sample_rate,
            "rvc_ready": self.rvc_ready,
            "has_index": self.has_index,
            "has_reference": self.reference_path is not None and self.reference_path.is_file(),
            "f0_median_hz": round(self.f0_median_hz, 1) if self.f0_median_hz else None,
            "f0_std_hz": round(self.f0_std_hz, 1) if self.f0_std_hz else None,
            "voiced_ratio": round(self.voiced_ratio, 3) if self.voiced_ratio is not None else None,
            "formants": self.formants.to_dict(),
            "timbre_bands": int(self.timbre.size) if self.has_timbre else 0,
        }


# ----------------------------------------------------------------------
# Índice vectorial
# ----------------------------------------------------------------------
class VoiceIndex:
    """Búsqueda del perfil más parecido por similitud de timbre.

    Usa FAISS (``IndexFlatIP`` sobre vectores normalizados) cuando está instalado
    y cae a numpy en caso contrario: el catálogo de voces de un proyecto de doblaje
    tiene decenas de entradas, no millones, así que la fuerza bruta es perfectamente
    válida y evita una dependencia obligatoria.
    """

    def __init__(self) -> None:
        self._ids: list[str] = []
        self._matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._faiss_index: object | None = None
        self._backend = "numpy"

    # --- Construcción -------------------------------------------------
    def build(self, profiles: list[VoiceProfile]) -> None:
        """Reconstruye el índice con los perfiles que tengan vector."""
        entries = [(profile.voice_id, profile.embedding) for profile in profiles]
        entries = [(voice_id, vector) for voice_id, vector in entries if vector is not None]

        self._ids = [voice_id for voice_id, _ in entries]
        if not entries:
            self._matrix = np.zeros((0, 0), dtype=np.float32)
            self._faiss_index = None
            return

        self._matrix = np.vstack([vector for _, vector in entries]).astype(np.float32)
        self._faiss_index = self._build_faiss(self._matrix)

    def _build_faiss(self, matrix: np.ndarray) -> object | None:
        try:
            import faiss
        except ImportError:
            self._backend = "numpy"
            return None

        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        self._backend = "faiss"
        return index

    # --- Consulta -----------------------------------------------------
    @property
    def backend(self) -> str:
        return self._backend

    @property
    def size(self) -> int:
        return len(self._ids)

    def search(
        self, vector: np.ndarray | None, *, index_rate: float = 1.0
    ) -> tuple[str | None, float, np.ndarray | None]:
        """Devuelve ``(voice_id, similitud, vector_mezclado)`` del perfil más cercano.

        ``index_rate`` mezcla el vector consultado con el recuperado, igual que hace
        RVC con sus features: 0 ignora el índice, 1 usa solo el vector del catálogo.
        """
        if vector is None or not self._ids or self._matrix.size == 0:
            return None, 0.0, None

        query = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        if query.shape[1] != self._matrix.shape[1]:
            return None, 0.0, None

        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(query, 1)  # type: ignore[attr-defined]
            score, index = float(scores[0][0]), int(indices[0][0])
        else:
            scores = self._matrix @ query[0]
            index = int(np.argmax(scores))
            score = float(scores[index])

        if index < 0:
            return None, 0.0, None

        blend = float(np.clip(index_rate, 0.0, 1.0))
        mixed = (1.0 - blend) * query[0] + blend * self._matrix[index]
        return self._ids[index], round(score, 4), mixed.astype(np.float32)

    def nearest(self, profile: VoiceProfile, *, top_k: int = 3) -> list[tuple[str, float]]:
        """Perfiles más parecidos a ``profile`` (útil para audicionar alternativas)."""
        if not profile.has_timbre or not self._ids:
            return []
        scores = self._matrix @ np.asarray(profile.embedding, dtype=np.float32)
        order = np.argsort(scores)[::-1][:top_k]
        return [(self._ids[i], round(float(scores[i]), 4)) for i in order]


# ----------------------------------------------------------------------
# Registro
# ----------------------------------------------------------------------
class VoiceRegistry:
    """Catálogo de perfiles de voz disponible para el servicio de conversión."""

    def __init__(
        self,
        root: Path,
        *,
        sample_rate: int = 44_100,
        f0_extractor: F0Extractor | None = None,
        f0_method: str = "auto",
    ) -> None:
        self._root = Path(root)
        self._sample_rate = sample_rate
        self._f0 = f0_extractor or F0Extractor(default_method=f0_method)
        self._lock = threading.RLock()
        self._profiles: dict[str, VoiceProfile] = {}
        self._index = VoiceIndex()
        self._loaded = False

    # --- Acceso -------------------------------------------------------
    @property
    def root(self) -> Path:
        return self._root

    @property
    def index(self) -> VoiceIndex:
        return self._index

    def list(self) -> list[VoiceProfile]:
        """Todos los perfiles, incluido el integrado."""
        self._ensure_loaded()
        return sorted(self._profiles.values(), key=lambda profile: profile.voice_id)

    def get(self, voice_id: str) -> VoiceProfile:
        """Perfil por identificador.

        Raises:
            VoiceNotFoundError: Si no existe en el catálogo.
        """
        self._ensure_loaded()
        profile = self._profiles.get(voice_id)
        if profile is None:
            raise VoiceNotFoundError(
                f"El perfil de voz '{voice_id}' no existe.",
                details={"available": sorted(self._profiles)},
            )
        return profile

    def stats(self) -> dict[str, object]:
        """Resumen para ``/health``."""
        self._ensure_loaded()
        return {
            "models_dir": str(self._root),
            "profiles": len(self._profiles),
            "rvc_ready": sum(1 for profile in self._profiles.values() if profile.rvc_ready),
            "index_backend": self._index.backend,
            "indexed": self._index.size,
        }

    def reload(self) -> None:
        """Fuerza la relectura del manifiesto y el reanálisis de perfiles."""
        with self._lock:
            self._loaded = False
            self._profiles.clear()
            self._index.build([])
        self._ensure_loaded()

    # --- Construcción de perfiles -------------------------------------
    def build_from_reference(
        self,
        reference: Path,
        *,
        voice_id: str,
        name: str | None = None,
        description: str | None = None,
        persist: bool = True,
    ) -> VoiceProfile:
        """Crea un perfil a partir de un audio de referencia ("clonar por muestra").

        Es la vía sin checkpoint: se analiza el timbre del audio y el motor DSP
        traslada esas características a la pista vocal.

        Args:
            reference: WAV/MP3/MP4 de la voz de referencia.
            voice_id: Identificador con el que se registrará el perfil.
            name: Nombre legible; por defecto el ``voice_id``.
            description: Texto libre para el catálogo.
            persist: Guardar el análisis en disco para reutilizarlo.
        """
        if not reference.is_file():
            raise InvalidPayloadError(
                "El audio de referencia no existe.",
                details={"path": str(reference)},
            )
        if not voice_id or not voice_id.replace("-", "").replace("_", "").isalnum():
            raise InvalidPayloadError(
                "El identificador de voz solo admite letras, números, '-' y '_'.",
                details={"voice_id": voice_id},
            )

        clip = load_audio(reference, sample_rate=self._sample_rate, mono=True)
        if clip.duration_seconds < 0.5:
            raise InvalidPayloadError(
                "El audio de referencia es demasiado corto (mínimo 0,5 s de voz).",
                details={"duration_ms": clip.duration_ms},
            )

        track = self._f0.extract(clip)  # usa el método por defecto del registro
        profile = VoiceProfile(
            voice_id=voice_id,
            name=name or voice_id,
            description=description,
            reference_path=reference.resolve(),
            sample_rate=self._sample_rate,
            f0_median_hz=track.median_hz,
            f0_std_hz=float(np.std(track.frequency_hz[track.voiced]))
            if track.voiced.any()
            else None,
            voiced_ratio=track.voiced_ratio,
            formants=estimate_formants(clip),
            timbre=timbre_vector(clip, bands=TIMBRE_BANDS),
            source="reference",
        )

        with self._lock:
            # Cargar el catálogo antes de añadir: si no, la primera lectura lo
            # reconstruiría desde disco y se perdería el perfil recién creado.
            self._ensure_loaded()
            self._profiles[voice_id] = profile
            if persist:
                self._write_cache(profile)
            self._index.build(list(self._profiles.values()))
        logger.info(
            "perfil '%s' creado desde %s (f0=%.1f Hz, formantes=%s)",
            voice_id,
            reference.name,
            profile.f0_median_hz or 0.0,
            profile.formants.as_list(),
        )
        return profile

    def best_match(self, timbre: np.ndarray, *, index_rate: float = 1.0) -> VoiceProfile | None:
        """Perfil del catálogo más parecido a un vector de timbre dado."""
        self._ensure_loaded()
        voice_id, _, _ = self._index.search(timbre, index_rate=index_rate)
        return self._profiles.get(voice_id) if voice_id else None

    # --- Carga --------------------------------------------------------
    def _ensure_loaded(self) -> None:
        with self._lock:
            if self._loaded:
                return
            self._profiles = {BUILTIN_VOICE_ID: _builtin_profile(self._sample_rate)}
            self._profiles.update(self._load_manifest())
            self._profiles.update(self._discover_checkpoints())
            self._profiles.update(self._discover_reference_profiles())
            self._index.build(list(self._profiles.values()))
            self._loaded = True
            logger.info(
                "catálogo de voces cargado: %d perfiles (%d con checkpoint) en %s",
                len(self._profiles),
                sum(1 for profile in self._profiles.values() if profile.rvc_ready),
                self._root,
            )

    def _load_manifest(self) -> dict[str, VoiceProfile]:
        manifest_path = self._root / MANIFEST_NAME
        if not manifest_path.is_file():
            return {}

        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("manifiesto de voces ilegible (%s): se ignora", exc)
            return {}

        profiles: dict[str, VoiceProfile] = {}
        for entry in payload.get("voices", []):
            voice_id = str(entry.get("id") or "").strip()
            if not voice_id:
                continue
            reference = self._resolve_optional(entry.get("reference"))
            cached = self._read_cache(voice_id)
            profiles[voice_id] = VoiceProfile(
                voice_id=voice_id,
                name=str(entry.get("name") or voice_id),
                description=entry.get("description"),
                model_path=self._resolve_optional(entry.get("model")),
                index_path=self._resolve_optional(entry.get("index")),
                reference_path=reference,
                sample_rate=int(entry.get("sample_rate") or self._sample_rate),
                f0_median_hz=cached.get("f0_median_hz"),
                f0_std_hz=cached.get("f0_std_hz"),
                voiced_ratio=cached.get("voiced_ratio"),
                formants=_formants_from_cache(cached),
                timbre=_timbre_from_cache(cached),
                source="manifest",
            )
        return profiles

    def _discover_checkpoints(self) -> dict[str, VoiceProfile]:
        """Registra los ``.pth`` sin entrada en el manifiesto (convención por nombre)."""
        if not self._root.is_dir():
            return {}

        profiles: dict[str, VoiceProfile] = {}
        for checkpoint in sorted(self._root.glob("*.pth")):
            voice_id = checkpoint.stem
            if voice_id in self._profiles:
                continue
            index_path = self._root / f"{voice_id}.index"
            cached = self._read_cache(voice_id)
            profiles[voice_id] = VoiceProfile(
                voice_id=voice_id,
                name=voice_id.replace("_", " ").title(),
                description="Perfil descubierto automáticamente (sin manifiesto).",
                model_path=checkpoint.resolve(),
                index_path=index_path.resolve() if index_path.is_file() else None,
                sample_rate=self._sample_rate,
                f0_median_hz=cached.get("f0_median_hz"),
                f0_std_hz=cached.get("f0_std_hz"),
                voiced_ratio=cached.get("voiced_ratio"),
                formants=_formants_from_cache(cached),
                timbre=_timbre_from_cache(cached),
                source="discovered",
            )
        return profiles

    def _discover_reference_profiles(self) -> dict[str, VoiceProfile]:
        """Recupera los perfiles creados desde un audio de referencia.

        Sin esto, un perfil creado con ``POST /voice/profiles`` desaparecería al
        reiniciar el proceso: no tiene ``.pth`` ni entrada en el manifiesto, solo
        su análisis cacheado.
        """
        if not self._root.is_dir():
            return {}

        profiles: dict[str, VoiceProfile] = {}
        for cache_path in sorted(self._root.glob("*.profile.json")):
            voice_id = cache_path.name[: -len(".profile.json")]
            if voice_id in self._profiles:
                continue
            cached = self._read_cache(voice_id)
            reference = cached.get("reference")
            if not reference:
                continue
            profiles[voice_id] = VoiceProfile(
                voice_id=voice_id,
                name=str(cached.get("name") or voice_id),
                description=cached.get("description"),
                reference_path=Path(str(reference)),
                sample_rate=int(cached.get("sample_rate") or self._sample_rate),
                f0_median_hz=cached.get("f0_median_hz"),
                f0_std_hz=cached.get("f0_std_hz"),
                voiced_ratio=cached.get("voiced_ratio"),
                formants=_formants_from_cache(cached),
                timbre=_timbre_from_cache(cached),
                source="reference",
            )
        return profiles

    # --- Caché del análisis -------------------------------------------
    def _cache_path(self, voice_id: str) -> Path:
        return self._root / f"{voice_id}.profile.json"

    def _read_cache(self, voice_id: str) -> dict:
        path = self._cache_path(voice_id)
        if not path.is_file():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.debug("caché de perfil ilegible: %s", path.name)
            return {}

    def _write_cache(self, profile: VoiceProfile) -> None:
        payload = {
            "voice_id": profile.voice_id,
            "name": profile.name,
            "description": profile.description,
            "sample_rate": profile.sample_rate,
            "reference": str(profile.reference_path) if profile.reference_path else None,
            "analyzed_at": datetime.now(UTC).isoformat(),
            "f0_median_hz": profile.f0_median_hz,
            "f0_std_hz": profile.f0_std_hz,
            "voiced_ratio": profile.voiced_ratio,
            "formants": profile.formants.to_dict(),
            "timbre": profile.timbre.tolist() if profile.has_timbre else [],
        }
        try:
            self._root.mkdir(parents=True, exist_ok=True)
            self._cache_path(profile.voice_id).write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except OSError:  # pragma: no cover - disco lleno o sin permisos
            logger.warning("no se pudo escribir la caché del perfil %s", profile.voice_id)

    def _resolve_optional(self, value: object) -> Path | None:
        """Resuelve una ruta del manifiesto relativa al directorio de modelos."""
        if not value:
            return None
        candidate = Path(str(value))
        return candidate if candidate.is_absolute() else (self._root / candidate)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _builtin_profile(sample_rate: int) -> VoiceProfile:
    """Perfil neutro: no impone timbre, solo los parámetros del cliente."""
    return VoiceProfile(
        voice_id=BUILTIN_VOICE_ID,
        name="Neutro",
        description="Perfil sin timbre de referencia: aplica únicamente los parámetros "
        "de conversión (pitch, formantes, EQ) sobre la voz original.",
        sample_rate=sample_rate,
        source="builtin",
    )


def _formants_from_cache(cache: dict) -> FormantEstimate:
    formants = cache.get("formants") or {}
    return FormantEstimate(
        f1=formants.get("f1_hz"), f2=formants.get("f2_hz"), f3=formants.get("f3_hz")
    )


def _timbre_from_cache(cache: dict) -> np.ndarray | None:
    values = cache.get("timbre") or []
    return np.asarray(values, dtype=np.float32) if values else None


def describe_profiles(
    profiles: list[VoiceProfile], *, reference: VoiceProfile | None = None
) -> list[dict[str, object]]:
    """Serializa perfiles añadiendo la distancia de timbre al perfil de referencia."""
    described: list[dict[str, object]] = []
    for profile in profiles:
        item = profile.describe()
        if reference is not None and reference.has_timbre and profile.has_timbre:
            item["timbre_distance_db"] = round(timbre_distance(reference.timbre, profile.timbre), 2)
        described.append(item)
    return described
