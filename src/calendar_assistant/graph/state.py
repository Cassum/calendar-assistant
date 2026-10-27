from __future__ import annotations

from datetime import datetime
from typing import TypedDict


class GraphState(TypedDict, total=False):
    """Состояние графа MVP: вход → роутинг → поля события → ответ."""

    message: str
    chat_id: int
    # решение Роутера (после политики)
    node: str
    reason: str
    layer: str
    confidence: float | None
    # ответ пользователя на Подтверждение массовой Отмены (иначе нода не зовётся)
    confirm: str | None
    # поля события
    title: str | None
    starts_at: datetime | None  # aware UTC, детерминированный слой (dates.py)
    reminder_offset_minutes: int | None
    # результат create_event
    event_id: int
    fire_at: datetime
    # ритм Созданной Серии для ответа (None → одиночное Событие)
    series_pattern: str | None
    # исходящая реплика (LLM или Шаблонная)
    reply: str
