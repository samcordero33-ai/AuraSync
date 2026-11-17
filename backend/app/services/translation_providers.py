"""Proveedores de traducción enchufables.

El servicio de traducción no sabe *quién* traduce: solo pide lotes de textos y
recibe lotes de textos. Así se puede empezar con un LLM (mejor para modismos),
cambiar a DeepL (más barato y determinista) o correr 100 % offline con MarianMT
sin tocar la lógica de ajuste temporal.

Contrato: ``translate_batch`` devuelve **exactamente** el mismo número de textos
que recibe y en el mismo orden.
"""

from __future__ import annotations

import importlib.util
import json
import logging
from typing import Protocol, runtime_checkable

import httpx

from ..core.config import Settings
from ..core.exceptions import TranslationError

logger = logging.getLogger(__name__)

#: Instrucción de sistema para los proveedores basados en LLM.
SYSTEM_PROMPT = """\
Eres un traductor y adaptador de guiones para doblaje profesional al español \
latinoamericano (es-419).

Reglas:
1. Traduce cada segmento numerado manteniendo su número.
2. Usa español latinoamericano neutro: evita "vosotros", "coger", "ordenador",
   "móvil", "coche"; usa "ustedes", "tomar", "computadora", "celular", "carro".
3. Conserva los modismos con su equivalente natural en Latinoamérica, no literal.
4. Respeta el registro y el tono del original (formal/informal, técnico/coloquial).
5. Cada segmento debe poder pronunciarse en el tiempo indicado entre paréntesis:
   prioriza frases cortas y directas antes que traducciones literales largas.
6. No añadas ni elimines información; no expliques nada.
7. Devuelve exclusivamente JSON válido con la forma {"segments": ["...", "..."]}.
"""


@runtime_checkable
class TranslationProvider(Protocol):
    """Interfaz mínima que debe cumplir todo proveedor."""

    name: str

    def translate_batch(
        self,
        texts: list[str],
        *,
        source_language: str | None,
        target_language: str,
        hints: list[str] | None = None,
    ) -> list[str]:
        """Traduce un lote de textos manteniendo orden y cardinalidad."""
        ...


class PassthroughProvider:
    """No traduce: devuelve el texto original (tests, CI y demos offline)."""

    name = "passthrough"

    def translate_batch(
        self,
        texts: list[str],
        *,
        source_language: str | None = None,
        target_language: str = "es-419",
        hints: list[str] | None = None,
    ) -> list[str]:
        return list(texts)


class OpenAIProvider:
    """Traducción con un LLM de OpenAI (mejor opción para modismos y contexto)."""

    name = "openai"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def translate_batch(
        self,
        texts: list[str],
        *,
        source_language: str | None = None,
        target_language: str = "es-419",
        hints: list[str] | None = None,
    ) -> list[str]:
        api_key = self._settings.openai_api_key
        if not api_key:
            raise TranslationError("Falta AURASYNC_OPENAI_API_KEY para usar el proveedor 'openai'.")

        hints = hints or [""] * len(texts)
        payload_lines = [
            f"[{index}] ({hint}) {text}" if hint else f"[{index}] {text}"
            for index, (text, hint) in enumerate(zip(texts, hints, strict=False))
        ]
        user_content = (
            f"Idioma de origen: {source_language or 'desconocido'}. "
            f"Idioma destino: {target_language}.\n"
            "Cada línea indica el tiempo disponible para pronunciar el segmento.\n\n"
            + "\n".join(payload_lines)
        )

        body = {
            "model": self._settings.openai_model,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        }

        try:
            response = httpx.post(
                f"{self._settings.openai_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=body,
                timeout=self._settings.translation_timeout_seconds,
            )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            translated = json.loads(content)["segments"]
        except (httpx.HTTPError, KeyError, ValueError, TypeError) as exc:
            raise TranslationError(
                f"El proveedor 'openai' falló: {exc}",
                details={"model": self._settings.openai_model},
            ) from exc

        return _reconcile(texts, [str(item) for item in translated])


class DeepLProvider:
    """Traducción con DeepL (rápida y determinista; sin control fino de estilo)."""

    name = "deepl"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def translate_batch(
        self,
        texts: list[str],
        *,
        source_language: str | None = None,
        target_language: str = "es-419",
        hints: list[str] | None = None,
    ) -> list[str]:
        api_key = self._settings.deepl_api_key
        if not api_key:
            raise TranslationError("Falta AURASYNC_DEEPL_API_KEY para usar el proveedor 'deepl'.")

        body: dict[str, object] = {"text": texts, "target_lang": "ES"}
        if source_language:
            body["source_lang"] = source_language.upper()

        try:
            response = httpx.post(
                f"{self._settings.deepl_base_url.rstrip('/')}/v2/translate",
                headers={"Authorization": f"DeepL-Auth-Key {api_key}"},
                json=body,
                timeout=self._settings.translation_timeout_seconds,
            )
            response.raise_for_status()
            translations = response.json()["translations"]
            return _reconcile(texts, [item["text"] for item in translations])
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise TranslationError(f"El proveedor 'deepl' falló: {exc}") from exc


class MarianProvider:
    """Traducción 100 % local con MarianMT (Helsinki-NLP) vía transformers."""

    name = "marian"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._pipeline: object | None = None

    def translate_batch(
        self,
        texts: list[str],
        *,
        source_language: str | None = None,
        target_language: str = "es-419",
        hints: list[str] | None = None,
    ) -> list[str]:
        pipeline = self._load_pipeline()
        try:
            results = [
                pipeline(text, max_length=512)[0]["translation_text"]  # type: ignore[operator]
                for text in texts
            ]
        except Exception as exc:
            raise TranslationError(f"El proveedor 'marian' falló: {exc}") from exc
        return _reconcile(texts, [str(item) for item in results])

    def _load_pipeline(self) -> object:
        """Carga perezosa del pipeline (el modelo pesa ~300 MB)."""
        if self._pipeline is None:
            try:
                from transformers import pipeline as hf_pipeline
            except ImportError as exc:
                raise TranslationError(
                    "El proveedor 'marian' requiere 'transformers'. "
                    "Instálalo con 'pip install transformers sentencepiece'."
                ) from exc
            logger.info("cargando modelo MarianMT %s", self._settings.marian_model)
            self._pipeline = hf_pipeline(
                "translation",
                model=self._settings.marian_model,
                device=-1,
            )
        return self._pipeline


# ----------------------------------------------------------------------
# Factoría
# ----------------------------------------------------------------------
def resolve_provider_name(name: str | None, settings: Settings) -> str:
    """Resuelve ``auto`` al mejor proveedor realmente disponible."""
    candidate = (name or settings.translation_provider or "auto").lower()
    if candidate != "auto":
        return candidate
    if settings.openai_api_key:
        return "openai"
    if settings.deepl_api_key:
        return "deepl"
    if _has_module("transformers"):
        return "marian"
    return "passthrough"


def build_provider(name: str | None, settings: Settings) -> TranslationProvider:
    """Instancia el proveedor indicado (o el resuelto por ``auto``)."""
    resolved = resolve_provider_name(name, settings)
    providers: dict[str, type] = {
        "openai": OpenAIProvider,
        "deepl": DeepLProvider,
        "marian": MarianProvider,
        "passthrough": PassthroughProvider,
    }
    provider_class = providers.get(resolved)
    if provider_class is None:
        raise TranslationError(
            f"Proveedor de traducción desconocido: '{resolved}'.",
            details={"available": sorted(providers)},
        )
    if resolved == "passthrough":
        return PassthroughProvider()  # type: ignore[return-value]
    return provider_class(settings)  # type: ignore[return-value]


def provider_ready(name: str, settings: Settings) -> bool:
    """Indica si el proveedor tiene lo necesario para funcionar."""
    if name == "openai":
        return bool(settings.openai_api_key)
    if name == "deepl":
        return bool(settings.deepl_api_key)
    if name == "marian":
        return _has_module("transformers")
    return True  # passthrough siempre está listo


def _reconcile(source: list[str], translated: list[str]) -> list[str]:
    """Ajusta el resultado al cardinal del origen (nunca rompe el alineado)."""
    if len(translated) == len(source):
        return translated
    logger.warning(
        "el proveedor devolvió %d textos para %d segmentos; se ajusta el lote",
        len(translated),
        len(source),
    )
    fixed = translated[: len(source)]
    fixed.extend(source[len(fixed) :])
    return fixed


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):  # pragma: no cover
        return False
