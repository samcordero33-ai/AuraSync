"""Traducción adaptativa al español latinoamericano para doblaje.

El problema real del doblaje no es traducir, es **encajar**: el texto traducido
debe poder pronunciarse en el mismo hueco temporal que el original. Este módulo
resuelve las tres piezas:

1. **Traducción contextual** delegada en un proveedor (LLM, DeepL o MarianMT)
   con el tiempo disponible de cada segmento como restricción explícita.
2. **Normalización léxica** determinista al español de Latinoamérica (``coche`` →
   ``carro``, ``ordenador`` → ``computadora``, ``vosotros tenéis`` → ``ustedes
   tienen``). Funciona como red de seguridad cuando el proveedor no es un LLM y
   como garantía de consistencia cuando sí lo es.
3. **Ajuste temporal**: estimación de la velocidad de habla necesaria
   (caracteres/segundo), condensación automática si el texto se desborda y
   redistribución de las palabras traducidas dentro del intervalo original.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Literal

from ..core.config import Settings
from ..core.exceptions import TranslationError
from ..schemas.transcription import (
    TranscriptInput,
    TranslatedSegment,
    TranslationResponse,
    TranslationStats,
)
from .timeline import distribute_words
from .translation_providers import (
    TranslationProvider,
    build_provider,
    provider_ready,
    resolve_provider_name,
)

logger = logging.getLogger(__name__)

FitStatus = Literal["ok", "tight", "overflow"]

#: Muletillas y rodeos que se eliminan solo cuando el texto no cabe.
_FILLERS = re.compile(
    r"\b(?:bueno|pues|o sea|eh|digamos|en plan|"
    r"la verdad es que|de alguna manera|es que)\b[,\s]*",
    re.IGNORECASE,
)
_WHITESPACE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?])")

#: Equivalencias léxicas España → Latinoamérica (red de seguridad determinista).
#: No incluye marcadores discursivos ambiguos ("tío", "vale", "os") porque
#: requieren contexto: de eso se encarga el proveedor LLM.
_LEXICON: tuple[tuple[str, str], ...] = (
    (r"\bel ordenador\b", "la computadora"),
    (r"\bun ordenador\b", "una computadora"),
    (r"\blos ordenadores\b", "las computadoras"),
    (r"\bunos ordenadores\b", "unas computadoras"),
    (r"\bdel ordenador\b", "de la computadora"),
    (r"\bal ordenador\b", "a la computadora"),
    (r"\bordenadores\b", "computadoras"),
    (r"\bordenador\b", "computadora"),
    (r"\bficheros\b", "archivos"),
    (r"\bfichero\b", "archivo"),
    (r"\bmóviles\b", "celulares"),
    (r"\bmóvil\b", "celular"),
    (r"\bcoches\b", "carros"),
    (r"\bcoche\b", "carro"),
    (r"\bconducir\b", "manejar"),
    (r"\bconduces\b", "manejas"),
    (r"\baparcamiento\b", "estacionamiento"),
    (r"\baparcar\b", "estacionar"),
    (r"\bcoger\b", "tomar"),
    (r"\bcoges\b", "tomas"),
    (r"\bcoge\b", "toma"),
    (r"\bzumos\b", "jugos"),
    (r"\bzumo\b", "jugo"),
    (r"\bpatatas\b", "papas"),
    (r"\bpatata\b", "papa"),
    (r"\bbilletes\b", "boletos"),
    (r"\bbillete\b", "boleto"),
    (r"\balquilar\b", "rentar"),
    (r"\bnevera\b", "refrigerador"),
    (r"\bcamarero\b", "mesero"),
    (r"\bcamarera\b", "mesera"),
    (r"\bfontanero\b", "plomero"),
    (r"\bzapatillas\b", "tenis"),
    (r"\bguay\b", "chévere"),
    (r"\bcurro\b", "trabajo"),
    (r"\bvosotros\b", "ustedes"),
    (r"\bvuestros\b", "sus"),
    (r"\bvuestras\b", "sus"),
    (r"\bvuestro\b", "su"),
    (r"\bvuestra\b", "su"),
    (r"\btenéis\b", "tienen"),
    (r"\bqueréis\b", "quieren"),
    (r"\bpodéis\b", "pueden"),
    (r"\bsois\b", "son"),
    (r"\bvais\b", "van"),
    (r"\bhabéis\b", "han"),
    (r"\bestáis\b", "están"),
    (r"\bsabéis\b", "saben"),
    (r"\bhacéis\b", "hacen"),
    (r"\bdecís\b", "dicen"),
    (r"\bvenís\b", "vienen"),
)


class LatinSpanishNormalizer:
    """Normaliza texto en español peninsular hacia español latinoamericano."""

    def __init__(self) -> None:
        self._rules = tuple(
            (re.compile(pattern, re.IGNORECASE), replacement) for pattern, replacement in _LEXICON
        )

    def normalize(self, text: str) -> str:
        """Aplica el léxico latinoamericano y limpia espacios y puntuación."""
        if not text:
            return ""

        result = text
        for pattern, replacement in self._rules:
            result = pattern.sub(
                lambda match, repl=replacement: _match_case(match.group(0), repl), result
            )

        result = _WHITESPACE.sub(" ", result).strip()
        result = _SPACE_BEFORE_PUNCT.sub(r"\1", result)
        return result


@dataclass(frozen=True, slots=True)
class DurationFit:
    """Diagnóstico de encaje de un texto en su hueco temporal."""

    duration_ms: int
    characters: int
    chars_per_second: float
    speed_factor: float
    status: FitStatus


def fit_to_duration(
    text: str,
    duration_ms: int,
    *,
    chars_per_second: float = 15.0,
    max_speed_factor: float = 1.15,
) -> DurationFit:
    """Estima si ``text`` cabe en ``duration_ms`` a un ritmo de habla natural.

    ``speed_factor`` es la aceleración que debería aplicar el TTS: ``1.0`` significa
    ritmo natural, ``1.3`` un 30 % más rápido.

    Args:
        text: Texto traducido.
        duration_ms: Hueco disponible del segmento original.
        chars_per_second: Ritmo natural de referencia (≈15 car/s en español).
        max_speed_factor: Aceleración máxima tolerada antes de marcar desbordamiento.
    """
    characters = len(text.strip())
    seconds = max(duration_ms, 1) / 1000.0
    natural_seconds = characters / max(chars_per_second, 0.1)
    speed_factor = natural_seconds / seconds

    if speed_factor <= 1.0:
        status: FitStatus = "ok"
    elif speed_factor <= max_speed_factor:
        status = "tight"
    else:
        status = "overflow"

    return DurationFit(
        duration_ms=duration_ms,
        characters=characters,
        chars_per_second=round(characters / seconds, 2),
        speed_factor=round(speed_factor, 3),
        status=status,
    )


def compress_text(text: str) -> str:
    """Condensa el texto eliminando muletillas y rodeos (solo si no cabe)."""
    if not text:
        return ""

    compressed = _FILLERS.sub(" ", text)
    compressed = _WHITESPACE.sub(" ", compressed).strip(" ,;:")
    compressed = _SPACE_BEFORE_PUNCT.sub(r"\1", compressed)

    if compressed and text[:1].isupper() and compressed[:1].islower():
        compressed = compressed[0].upper() + compressed[1:]
    return compressed


class TranslationService:
    """Traducción y ajuste temporal de una transcripción completa."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._normalizer = LatinSpanishNormalizer()
        self._providers: dict[str, TranslationProvider] = {}

    # ------------------------------------------------------------------
    # Capacidades
    # ------------------------------------------------------------------
    def describe(self) -> dict[str, object]:
        """Estado del proveedor para ``/health``."""
        resolved = resolve_provider_name(None, self._settings)
        return {
            "provider": resolved,
            "target_language": self._settings.translation_target_language,
            "ready": provider_ready(resolved, self._settings),
        }

    # ------------------------------------------------------------------
    # API principal
    # ------------------------------------------------------------------
    def translate(
        self,
        transcript: TranscriptInput,
        *,
        target_language: str | None = None,
        provider: str | None = None,
        preserve_timings: bool = True,
        max_speed_factor: float | None = None,
        compress: bool = True,
    ) -> TranslationResponse:
        """Traduce los segmentos y los reajusta al hueco temporal original.

        Args:
            transcript: Transcripción de entrada (salida de ``/audio/transcribe``).
            target_language: Idioma destino; por defecto ``es-419``.
            provider: Proveedor puntual; ``None`` usa el configurado.
            preserve_timings: Redistribuir las palabras traducidas en el hueco.
            max_speed_factor: Aceleración máxima aceptable.
            compress: Condensar automáticamente los segmentos que se desbordan.

        Returns:
            La traducción con los mismos ``start_ms``/``end_ms`` que el original.
        """
        target = target_language or self._settings.translation_target_language
        max_speed = max_speed_factor or self._settings.translation_max_speed_factor
        cps = self._settings.translation_chars_per_second
        provider_object = self._get_provider(provider)

        texts = [segment.text.strip() for segment in transcript.segments]
        hints = [f"{segment.end_ms - segment.start_ms} ms" for segment in transcript.segments]

        logger.info(
            "traducción de %d segmentos con '%s' → %s",
            len(texts),
            provider_object.name,
            target,
        )
        translated_texts = provider_object.translate_batch(
            texts,
            source_language=transcript.language,
            target_language=target,
            hints=hints,
        )

        segments: list[TranslatedSegment] = []
        warnings: list[str] = []
        total_characters = 0
        overflow = 0
        tight = 0
        speed_factors: list[float] = []

        for index, source in enumerate(transcript.segments):
            raw_text = translated_texts[index] if index < len(translated_texts) else source.text
            text = self._normalizer.normalize(raw_text or source.text)
            duration_ms = max(source.end_ms - source.start_ms, 1)

            fit = fit_to_duration(
                text, duration_ms, chars_per_second=cps, max_speed_factor=max_speed
            )
            if compress and fit.status == "overflow":
                condensed = self._normalizer.normalize(compress_text(text))
                if condensed and condensed != text:
                    text = condensed
                    fit = fit_to_duration(
                        text, duration_ms, chars_per_second=cps, max_speed_factor=max_speed
                    )

            total_characters += len(text)
            speed_factors.append(fit.speed_factor)
            if fit.status == "overflow":
                overflow += 1
            elif fit.status == "tight":
                tight += 1

            words = []
            if preserve_timings:
                span_start, span_end = _speech_span(source)
                words = distribute_words(text, span_start, span_end)

            segments.append(
                TranslatedSegment(
                    id=source.id,
                    start_ms=source.start_ms,
                    end_ms=source.end_ms,
                    source_text=source.text,
                    text=text,
                    words=words,
                    duration_ms=duration_ms,
                    chars_per_second=fit.chars_per_second,
                    speed_factor=fit.speed_factor,
                    status=fit.status,
                )
            )

        if provider_object.name == "passthrough":
            warnings.append(
                "Proveedor 'passthrough' activo: el texto NO se ha traducido realmente "
                "(modo de pruebas). Configura AURASYNC_OPENAI_API_KEY o AURASYNC_DEEPL_API_KEY."
            )
        if overflow:
            warnings.append(
                f"{overflow} segmento(s) superan la duración objetivo incluso acelerando "
                f"hasta {max_speed:.2f}x. Revisa el guion o sube 'max_speed_factor'."
            )

        all_words = [word for segment in segments for word in segment.words]
        average_speed = round(sum(speed_factors) / len(speed_factors), 3) if speed_factors else 0.0

        logger.info(
            "traducción completada: %d segmentos, %d caracteres, %d desbordados (velocidad media %.2fx)",
            len(segments),
            total_characters,
            overflow,
            average_speed,
        )

        return TranslationResponse(
            target_language=target,
            source_language=transcript.language,
            provider=provider_object.name,
            segments=segments,
            words=all_words,
            stats=TranslationStats(
                segments=len(segments),
                characters=total_characters,
                overflow_segments=overflow,
                tight_segments=tight,
                avg_speed_factor=average_speed,
            ),
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _get_provider(self, name: str | None) -> TranslationProvider:
        """Instancia y cachea el proveedor solicitado."""
        try:
            provider = build_provider(name, self._settings)
        except TranslationError:
            raise
        except Exception as exc:
            raise TranslationError(f"No se pudo inicializar el proveedor: {exc}") from exc

        cached = self._providers.get(provider.name)
        if cached is None:
            self._providers[provider.name] = provider
            cached = provider
        return cached


def _speech_span(segment: object) -> tuple[int, int]:
    """Intervalo realmente hablado del segmento (primera a última palabra)."""
    words = getattr(segment, "words", None) or []
    if words:
        start = int(words[0].start_ms)
        end = int(words[-1].end_ms)
        if end > start:
            return start, end
    return int(getattr(segment, "start_ms", 0)), int(getattr(segment, "end_ms", 0))


def _match_case(original: str, replacement: str) -> str:
    """Conserva el estilo de mayúsculas del texto reemplazado."""
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    if original[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement
