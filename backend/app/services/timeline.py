"""Utilidades de línea de tiempo a nivel de palabra.

Funciones puras (sin I/O) que comparten el módulo de transcripción y el de
traducción: reparto proporcional de palabras en un intervalo, interpolación de
marcas ausentes y saneado de la monotonía temporal.

Todas las marcas se expresan en **milisegundos enteros**, que es la unidad que
espera un motor de TTS/doblaje para programar cada palabra sin acumular error.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Any

from ..schemas.transcription import WordTimestamp

#: Duración mínima de una palabra para que el TTS pueda articularla.
MIN_WORD_MS = 30


def distribute_words(text: str, start_ms: int, end_ms: int) -> list[WordTimestamp]:
    """Reparte las palabras de ``text`` proporcionalmente dentro del intervalo.

    El peso de cada palabra combina su longitud y una pausa implícita, de forma
    que las palabras largas ocupan más tiempo que las cortas (aproximación al
    ritmo real del habla, sin necesidad de un alineador fonético).

    Args:
        text: Texto a repartir (se tokeniza por espacios).
        start_ms: Inicio del intervalo.
        end_ms: Fin del intervalo (se garantiza ``>= start_ms``).

    Returns:
        Lista de palabras con marcas monótonas y sin solapes.
    """
    tokens = text.split()
    if not tokens:
        return []

    start_ms = max(0, start_ms)
    end_ms = max(start_ms, end_ms)
    span = end_ms - start_ms

    weights = [len(token) + 1 for token in tokens]  # +1 modela la separación entre palabras
    total_weight = sum(weights)

    words: list[WordTimestamp] = []
    cursor = start_ms
    for index, (token, weight) in enumerate(zip(tokens, weights, strict=True)):
        if index == len(tokens) - 1:
            word_end = end_ms
        else:
            word_end = cursor + round(span * weight / total_weight)
        word_end = min(max(word_end, cursor + MIN_WORD_MS), end_ms)
        words.append(WordTimestamp(word=token, start_ms=cursor, end_ms=word_end, score=None))
        cursor = word_end
    return words


def normalize_word_timings(
    raw_words: Sequence[dict[str, Any]],
    *,
    segment_start_ms: int,
    segment_end_ms: int,
) -> list[WordTimestamp]:
    """Convierte las palabras crudas de WhisperX en marcas limpias en milisegundos.

    WhisperX devuelve segundos en coma flotante y deja ``start``/``end`` en
    ``None`` para tokens que no pudo alinear (puntuación, palabras muy cortas).
    Esta función:

    1. descarta tokens vacíos,
    2. interpola linealmente las marcas ausentes entre anclas conocidas,
    3. recorta todo al intervalo del segmento,
    4. fuerza monotonía (``start[n] >= end[n-1]``) para que ningún motor de
       doblaje reciba palabras solapadas.

    Args:
        raw_words: Lista de dicts con claves ``word``, ``start``, ``end``, ``score``.
        segment_start_ms: Inicio del segmento que contiene las palabras.
        segment_end_ms: Fin del segmento.

    Returns:
        Palabras con marcas válidas y ordenadas.
    """
    entries: list[list[Any]] = []
    for item in raw_words:
        word = str(item.get("word") or "").strip()
        if not word:
            continue
        start = item.get("start")
        end = item.get("end")
        entries.append(
            [
                word,
                None if start is None else float(start) * 1000.0,
                None if end is None else float(end) * 1000.0,
                item.get("score"),
            ]
        )

    if not entries:
        return []

    _interpolate_missing(entries, segment_start_ms, segment_end_ms)

    words: list[WordTimestamp] = []
    cursor = segment_start_ms
    latest_start = max(segment_end_ms - MIN_WORD_MS, segment_start_ms)
    for word, start, end, score in entries:
        # Recorta al segmento: WhisperX a veces devuelve palabras que se salen
        # del límite cuando hay habla superpuesta o ruido.
        start_ms = min(round(max(float(start), segment_start_ms, cursor)), latest_start)
        end_ms = round(max(float(end), start_ms + MIN_WORD_MS))
        end_ms = min(end_ms, max(segment_end_ms, start_ms + MIN_WORD_MS))
        words.append(
            WordTimestamp(
                word=word,
                start_ms=start_ms,
                end_ms=end_ms,
                score=None if score is None else round(float(score), 4),
            )
        )
        cursor = end_ms
    return words


def words_to_text(words: Sequence[WordTimestamp]) -> str:
    """Reconstruye el texto de una lista de palabras."""
    return " ".join(word.word for word in words).strip()


def _interpolate_missing(
    entries: list[list[Any]], segment_start_ms: int, segment_end_ms: int
) -> None:
    """Rellena in-place las marcas ``None`` repartiendo el hueco entre anclas."""
    anchors = [
        (index, start, end)
        for index, (_, start, end, _) in enumerate(entries)
        if start is not None and end is not None
    ]

    if not anchors:
        _fill_range(entries, 0, len(entries), segment_start_ms, segment_end_ms)
        return

    first_index, first_start, _ = anchors[0]
    _fill_range(entries, 0, first_index, segment_start_ms, first_start)

    for previous, current in pairwise(anchors):
        prev_index, _, prev_end = previous
        next_index, next_start, _ = current
        _fill_range(entries, prev_index + 1, next_index, prev_end, next_start)

    last_index, _, last_end = anchors[-1]
    _fill_range(entries, last_index + 1, len(entries), last_end, segment_end_ms)


def _fill_range(
    entries: list[list[Any]], start_index: int, end_index: int, from_ms: float, to_ms: float
) -> None:
    """Reparte uniformemente ``[from_ms, to_ms]`` entre ``entries[start:end]``."""
    count = end_index - start_index
    if count <= 0:
        return
    step = max(0.0, float(to_ms) - float(from_ms)) / count
    for offset, index in enumerate(range(start_index, end_index)):
        entries[index][1] = float(from_ms) + step * offset
        entries[index][2] = float(from_ms) + step * (offset + 1)
