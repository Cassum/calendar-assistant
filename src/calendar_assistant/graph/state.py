from __future__ import annotations

from datetime import datetime
from typing import TypedDict


class GraphState(TypedDict, total=False):
    """Graph state of the MVP: input → routing → event fields → reply."""

    message: str
    chat_id: int
    node: str
    reason: str
    layer: str
    confidence: float | None
    confirm: str | None
    title: str | None
    starts_at: datetime | None
    reminder_offset_minutes: int | None
    event_id: int
    fire_at: datetime
    series_pattern: str | None
    reply: str
