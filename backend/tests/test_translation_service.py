"""Tests del servicio de traducción adaptada al doblaje."""

from __future__ import annotations

import pytest

from backend.app.core.config import Settings
from backend.app.core.exceptions import TranslationError
from backend.app.schemas.transcription import TranscriptInput, TranscriptSegment
from backend.app.services.timeline import distribute_words
from backend.app.services.translation_service import (
    LatinSpanishNormalizer,
    TranslationService,
    compress_text,
    fit_to_duration,
)


def _service(**overrides: object) -> TranslationService:
    settings = Settings(translation_provider="passthrough", **overrides)  # type: ignore[arg-type]
    return TranslationService(settings)


def _transcript(texts: list[str], duration_ms: int = 2000) -> TranscriptInput:
    segments = []
    for index, text in enumerate(texts):
        start = index * duration_ms
        end = start + duration_ms
        segments.append(
            TranscriptSegment(
                id=index,
                start_ms=start,
                end_ms=end,
                text=text,
                words=distribute_words(text, start, end),
            )
        )
    return TranscriptInput(language="en", duration_ms=len(texts) * duration_ms, segments=segments)


# ----------------------------------------------------------------------
# Normalización léxica
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("Coge el ordenador y mira el móvil", "Toma la computadora y mira el celular"),
        ("Vosotros tenéis razón", "Ustedes tienen razón"),
        ("Los ficheros del ordenador", "Los archivos de la computadora"),
        ("El ordenador portátil está en el coche", "La computadora portátil está en el carro"),
        ("Nos vemos en el aparcamiento", "Nos vemos en el estacionamiento"),
        ("Quiero un zumo y una patata", "Quiero un jugo y una papa"),
        ("VUESTRO COCHE ES GUAY", "SU CARRO ES CHÉVERE"),
    ],
)
def test_normalizer_adapts_peninsular_spanish(source: str, expected: str) -> None:
    assert LatinSpanishNormalizer().normalize(source) == expected


def test_normalizer_leaves_neutral_text_untouched() -> None:
    text = "El proyecto está listo para producción"

    assert LatinSpanishNormalizer().normalize(text) == text


def test_normalizer_collapses_extra_spaces() -> None:
    assert LatinSpanishNormalizer().normalize("Hola   mundo ,  adiós") == "Hola mundo, adiós"


# ----------------------------------------------------------------------
# Condensación y ajuste temporal
# ----------------------------------------------------------------------
def test_compress_text_removes_fillers() -> None:
    assert compress_text("Bueno, pues la verdad es que es muy interesante") == "Es muy interesante"


def test_compress_text_keeps_meaningful_words() -> None:
    text = "Mira la pantalla y pulsa el botón"

    assert compress_text(text) == text


def test_fit_reports_ok_when_text_is_short() -> None:
    fit = fit_to_duration("hola", 5000)

    assert fit.status == "ok"
    assert fit.speed_factor < 1.0


def test_fit_reports_tight_within_tolerance() -> None:
    fit = fit_to_duration("x" * 16, 1000)  # 16 car/s a un ritmo natural de 15 car/s

    assert fit.status == "tight"
    assert 1.0 < fit.speed_factor <= 1.15


def test_fit_reports_overflow_beyond_tolerance() -> None:
    fit = fit_to_duration("x" * 60, 1000)

    assert fit.status == "overflow"
    assert fit.speed_factor > 1.15
    assert fit.chars_per_second == 60.0


# ----------------------------------------------------------------------
# Servicio completo
# ----------------------------------------------------------------------
def test_translate_preserves_segment_timeline() -> None:
    transcript = _transcript(["Take the computer", "and check the phone"])
    result = _service().translate(transcript)

    assert result.provider == "passthrough"
    assert [segment.start_ms for segment in result.segments] == [0, 2000]
    assert [segment.end_ms for segment in result.segments] == [2000, 4000]
    assert result.stats.segments == 2
    assert result.stats.characters == sum(len(segment.text) for segment in result.segments)


def test_translate_keeps_words_inside_their_segment() -> None:
    transcript = _transcript(["Coge el ordenador y mira el móvil"])
    segment = _service().translate(transcript).segments[0]

    assert segment.text == "Toma la computadora y mira el celular"
    assert segment.words[0].start_ms >= segment.start_ms
    assert segment.words[-1].end_ms <= segment.end_ms
    assert len(segment.words) == len(segment.text.split())


def test_translate_compresses_when_text_does_not_fit() -> None:
    transcript = _transcript(["Bueno, pues la verdad es que es muy interesante"], duration_ms=2000)
    segment = _service().translate(transcript).segments[0]

    assert segment.text == "Es muy interesante"
    assert segment.status == "ok"


def test_translate_flags_overflow_and_warns() -> None:
    transcript = _transcript(["palabra " * 30], duration_ms=1000)
    result = _service().translate(transcript)

    assert result.segments[0].status == "overflow"
    assert result.stats.overflow_segments == 1
    assert any("duración objetivo" in warning for warning in result.warnings)


def test_translate_warns_about_passthrough_provider() -> None:
    result = _service().translate(_transcript(["Hello world"]))

    assert any("passthrough" in warning for warning in result.warnings)


def test_translate_can_skip_timing_redistribution() -> None:
    result = _service().translate(_transcript(["Hello world"]), preserve_timings=False)

    assert result.segments[0].words == []
    assert result.words == []


def test_translate_raises_on_unknown_provider() -> None:
    with pytest.raises(TranslationError):
        _service().translate(_transcript(["Hello world"]), provider="inexistente")


def test_describe_reports_provider_state() -> None:
    described = _service().describe()

    assert described["provider"] == "passthrough"
    assert described["ready"] is True
    assert described["target_language"] == "es-419"
