"""Различимость Кандидатов по упоминанию пользователя (Шов: подбор события по reference).

Стем «встреч» в названии «Встреча с Андреем» и «Встреча с Иваном» не различает —
он общий для всех событий; различают «андре»/«иван». Кандидат однозначен, если
в его названии есть хотя бы один различающий стем; иначе он остаётся спорным.
"""

from __future__ import annotations

import re

# упоминание сверяем со стемами названия: «встречу»/«встреча» → «встреч»
_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+")
_MIN_TOKEN_LEN = 3
STEM_LEN = 4


def stems(text: str) -> set[str]:
    """Грубые стемы для сверки упоминания с названием: «встречу» → «встреч»."""
    tokens = _TOKEN_RE.findall(text.lower())
    return {t[:STEM_LEN] for t in tokens if len(t) >= _MIN_TOKEN_LEN}


def mentions(title: str, reference: str | None) -> bool:
    """Есть ли в названии хоть один стем из упоминания пользователя.

    Нет упоминания (None/пусто/одни служебные слова) — подходит любое событие.
    """
    if not reference:
        return True
    ref = stems(reference)
    if not ref:
        return True
    return bool(ref & stems(title))


def filter_unique_matches(titles: list[str], reference: str | None) -> list[str]:
    """Из спорных названий оставить однозначные по различающим стемам.

    Спорных < 2 или нет упоминания — вернуть как есть: уточнять нечего.
    Стем, общий для всех спорных («встреч»), не различает; однозначен
    кандидат с любым стемом, который не общий.
    """
    if len(titles) < 2 or not reference:
        return titles
    ref = stems(reference)
    if not ref:
        return titles
    stem_sets = [stems(t) for t in titles]
    common: set[str] = set.intersection(*stem_sets) if stem_sets else set()
    discriminating = ref - common
    if not discriminating:
        return titles
    unique = [t for t, ts in zip(titles, stem_sets, strict=True) if ts & discriminating]
    return unique if unique else titles
