"""Tests de las utilidades de línea de tiempo (palabras en milisegundos)."""

from __future__ import annotations

from itertools import pairwise

from backend.app.services.timeline import (
    distribute_words,
    normalize_word_timings,
    words_to_text,
)


def test_distribute_words_covers_whole_interval() -> None:
    words = distribute_words("hola mundo cruel", 0, 900)

    assert [word.word for word in words] == ["hola", "mundo", "cruel"]
    assert words[0].start_ms == 0
    assert words[-1].end_ms == 900
    for previous, current in pairwise(words):
        assert current.start_ms == previous.end_ms  # sin huecos ni solapes


def test_distribute_words_weights_longer_words() -> None:
    words = distribute_words("sí extraordinariamente", 0, 1000)

    assert words[0].duration_ms < words[1].duration_ms


def test_distribute_words_handles_empty_text() -> None:
    assert distribute_words("   ", 0, 500) == []


def test_distribute_words_survives_degenerate_interval() -> None:
    words = distribute_words("una dos tres", 500, 500)

    assert len(words) == 3
    for word in words:
        assert word.start_ms == 500
        assert word.end_ms == 500


def test_normalize_converts_seconds_to_milliseconds() -> None:
    raw = [
        {"word": " hola", "start": 0.0, "end": 0.42, "score": 0.91},
        {"word": " mundo", "start": 0.42, "end": 0.9, "score": 0.87},
    ]

    words = normalize_word_timings(raw, segment_start_ms=0, segment_end_ms=1000)

    assert [word.word for word in words] == ["hola", "mundo"]
    assert words[0].start_ms == 0
    assert words[0].end_ms == 420
    assert words[1].end_ms == 900
    assert words[0].score == 0.91


def test_normalize_interpolates_tokens_without_timings() -> None:
    raw = [
        {"word": "uno", "start": 0.0, "end": 0.2},
        {"word": ",", "start": None, "end": None},
        {"word": "dos", "start": 0.5, "end": 0.8},
    ]

    words = normalize_word_timings(raw, segment_start_ms=0, segment_end_ms=1000)

    assert len(words) == 3
    assert words[1].start_ms == 200
    assert words[1].end_ms == 500


def test_normalize_enforces_monotonic_timeline() -> None:
    raw = [
        {"word": "a", "start": 0.0, "end": 0.5},
        {"word": "b", "start": 0.4, "end": 0.6},  # solape típico de la alineación
    ]

    words = normalize_word_timings(raw, segment_start_ms=0, segment_end_ms=1000)

    assert words[1].start_ms >= words[0].end_ms


def test_normalize_clamps_to_segment_bounds() -> None:
    raw = [{"word": "fuera", "start": 5.0, "end": 6.0}]

    words = normalize_word_timings(raw, segment_start_ms=0, segment_end_ms=1000)

    assert words[0].start_ms <= 1000
    assert words[0].end_ms <= 1000 + 30  # holgura mínima de articulación


def test_words_to_text_roundtrip() -> None:
    words = distribute_words("texto de prueba", 0, 1000)

    assert words_to_text(words) == "texto de prueba"
