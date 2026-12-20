"""Distinguishability of Candidates by the user's mention (Seam: matching an event by reference).

The stem «встреч» in the titles «Встреча с Андреем» and «Встреча с Иваном» does not
distinguish them — it is common to all events; «андре»/«иван» do. A Candidate is
unambiguous if its title contains at least one discriminating stem; otherwise it
remains disputed.
"""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+")
_MIN_TOKEN_LEN = 3
STEM_LEN = 4


def stems(text: str) -> set[str]:
    """Rough stems for matching a mention against a title: «встречу» → «встреч»."""
    tokens = _TOKEN_RE.findall(text.lower())
    return {t[:STEM_LEN] for t in tokens if len(t) >= _MIN_TOKEN_LEN}


def mentions(title: str, reference: str | None) -> bool:
    """Whether the title has at least one stem from the user's mention.

    No mention (None/empty/only stop words) — any event matches.
    """
    if not reference:
        return True
    ref = stems(reference)
    if not ref:
        return True
    return bool(ref & stems(title))


def filter_unique_matches(titles: list[str], reference: str | None) -> list[str]:
    """Keep unambiguous titles from the disputed ones by discriminating stems.

    Fewer than 2 disputed or no mention — return as is: nothing to clarify.
    A stem common to all disputed ones («встреч») does not discriminate; a
    candidate is unambiguous if it has any non-common stem.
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
