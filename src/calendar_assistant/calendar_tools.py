from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol

from tzlocal import get_localzone

from calendar_assistant.db import repo
from calendar_assistant.db.repo import SessionFactory

DEFAULT_TITLE_FALLBACK = "Встреча"

# упоминание сверяем со стемами названия: «встречу»/«встреча» → «встр»
_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+")
_MIN_TOKEN_LEN = 3
_STEM_LEN = 4


def _clamp_offset(offset: int | None, starts_at: datetime, now: datetime) -> int | None:
    """Смещение Напоминания из реплики не доверяем дальше нуля.

    <= 0 («через N минут» вылилось в -N) → без сдвига; сдвиг в прошлом
    (fire = starts - offset уже наступил) → тоже без сдвига: напоминание в момент события.
    """
    if offset is None or offset <= 0:
        return None
    starts = starts_at if starts_at.tzinfo else starts_at.replace(tzinfo=UTC)
    current = now if now.tzinfo else now.replace(tzinfo=UTC)
    if starts - timedelta(minutes=offset) <= current:
        return None
    return offset


def _stems(text: str) -> set[str]:
    """Грубые стемы для сверки упоминания с названием: «встречу» → «встреч»."""
    tokens = _TOKEN_RE.findall(text.lower())
    return {t[:_STEM_LEN] for t in tokens if len(t) >= _MIN_TOKEN_LEN}


def _mentions(title: str, reference: str | None) -> bool:
    """Есть ли в названии хоть один стем из упоминания пользователя.

    Нет упоминания (None/пусто/одни служебные слова) — подходит любое событие.
    """
    if not reference:
        return True
    ref = _stems(reference)
    if not ref:
        return True
    return bool(ref & _stems(title))


@dataclass(frozen=True)
class CreatedEvent:
    event_id: int
    reminder_id: int
    fire_at: datetime
    offset_minutes: int
    title: str


@dataclass(frozen=True)
class FoundEvent:
    """Событие-Кандидат для Чтения/Выборки, правки или отмены."""

    event_id: int
    title: str
    starts_at: datetime  # aware UTC
    reminder_offset_minutes: int | None  # override события (None → дефолт конфига)


@dataclass(frozen=True)
class UpdatedEvent:
    event_id: int
    title: str
    starts_at: datetime
    offset_minutes: int  # эффективный сдвиг (override или дефолт)
    fire_at: datetime


@dataclass(frozen=True)
class DeletedEvent:
    event_id: int
    title: str
    starts_at: datetime


class CalendarTools(Protocol):
    """Шов, через который граф (ноды) трогает хранение."""

    async def create_event_with_reminder(
        self,
        *,
        telegram_id: int,
        title: str,
        starts_at: datetime,
        reminder_offset_minutes: int | None,
    ) -> CreatedEvent: ...

    async def find_events(
        self,
        *,
        telegram_id: int,
        day: datetime | None = None,
        reference: str | None = None,
        now: datetime | None = None,
    ) -> list[FoundEvent]: ...

    async def update_event(
        self,
        *,
        telegram_id: int,
        event_id: int,
        starts_at: datetime | None = None,
        title: str | None = None,
        reminder_offset_minutes: int | None = None,
        now: datetime | None = None,
    ) -> UpdatedEvent | None: ...

    async def delete_event(
        self,
        *,
        telegram_id: int,
        event_id: int,
    ) -> DeletedEvent | None: ...


class SqliteCalendarTools:
    """Реализация поверх async-репозитория; смещение из реплики → дефолт из конфига."""

    def __init__(self, factory: SessionFactory, default_offset_minutes: int = 0):
        self._factory = factory
        self._default_offset_minutes = default_offset_minutes

    async def create_event_with_reminder(
        self,
        *,
        telegram_id: int,
        title: str,
        starts_at: datetime,
        reminder_offset_minutes: int | None,
        now: datetime | None = None,
    ) -> CreatedEvent:
        await repo.upsert_user(self._factory, telegram_id)
        clamped = _clamp_offset(
            reminder_offset_minutes, starts_at, now or datetime.now(UTC)
        )
        offset = self._default_offset_minutes if clamped is None else clamped
        stored_title = title.strip() or DEFAULT_TITLE_FALLBACK
        event_id = await repo.create_event(
            self._factory,
            owner_telegram_id=telegram_id,
            title=stored_title,
            starts_at=starts_at,
            reminder_offset_minutes=clamped,
        )
        fire_at = starts_at - timedelta(minutes=offset)
        reminder_id = await repo.add_reminder(self._factory, event_id=event_id, fire_at=fire_at)
        return CreatedEvent(
            event_id=event_id,
            reminder_id=reminder_id,
            fire_at=fire_at,
            offset_minutes=offset,
            title=stored_title,
        )

    async def find_events(
        self,
        *,
        telegram_id: int,
        day: datetime | None = None,
        reference: str | None = None,
        now: datetime | None = None,
    ) -> list[FoundEvent]:
        """Кандидаты пользователя: сначала окно дня (Выборка), затем упоминание.

        Без дня — только предстоящие события (Чтение без фильтра и неявное
        Чтение Правки/Отмены): прошлое не показываем. Явный день берётся
        как есть, даже если он в прошлом.
        """
        since = until = None
        if day is not None:
            local_day = day if day.tzinfo else day.replace(tzinfo=get_localzone())
            start = local_day.astimezone(get_localzone())
            since = start.replace(hour=0, minute=0, second=0, microsecond=0)
            until = since + timedelta(days=1)
        else:
            since = now or datetime.now(UTC)
        events = await repo.find_events(
            self._factory, owner_telegram_id=telegram_id, since=since, until=until
        )
        return [
            FoundEvent(
                event_id=e.id,
                title=e.title,
                starts_at=repo.as_utc(e.starts_at),
                reminder_offset_minutes=(
                    e.reminder_offset_minutes
                    if e.reminder_offset_minutes is not None
                    else self._default_offset_minutes
                ),
            )
            for e in events
            if _mentions(e.title, reference)
        ]

    async def update_event(
        self,
        *,
        telegram_id: int,
        event_id: int,
        starts_at: datetime | None = None,
        title: str | None = None,
        reminder_offset_minutes: int | None = None,
        now: datetime | None = None,
    ) -> UpdatedEvent | None:
        """Правка События; Напоминание пересчитывается вслед. Чужое/нет → None."""
        event = await repo.get_event(
            self._factory, owner_telegram_id=telegram_id, event_id=event_id
        )
        if event is None:
            return None
        current = now or datetime.now(UTC)
        new_starts = starts_at if starts_at is not None else repo.as_utc(event.starts_at)
        if title is None:
            new_title = event.title
        else:
            new_title = title.strip() or DEFAULT_TITLE_FALLBACK
        if reminder_offset_minutes is not None:
            stored: int | None = _clamp_offset(reminder_offset_minutes, new_starts, current)
        elif starts_at is not None:
            # сдвиг не меняли, но после переноса он мог «уехать» в прошлое
            stored = _clamp_offset(event.reminder_offset_minutes, new_starts, current)
        else:
            stored = event.reminder_offset_minutes
        offset = self._default_offset_minutes if stored is None else stored
        fire_at = new_starts - timedelta(minutes=offset)
        saved = await repo.update_event(
            self._factory,
            owner_telegram_id=telegram_id,
            event_id=event_id,
            title=new_title,
            starts_at=new_starts,
            reminder_offset_minutes=stored,
        )
        if not saved:
            return None
        if starts_at is not None or reminder_offset_minutes is not None:
            await repo.resync_reminders(
                self._factory, event_id=event_id, starts_at=new_starts, offset_minutes=offset
            )
        return UpdatedEvent(
            event_id=event_id,
            title=new_title,
            starts_at=new_starts,
            offset_minutes=offset,
            fire_at=fire_at,
        )

    async def delete_event(
        self,
        *,
        telegram_id: int,
        event_id: int,
    ) -> DeletedEvent | None:
        """Отмена События со всеми Напоминаниями. Чужое/нет → None."""
        event = await repo.get_event(
            self._factory, owner_telegram_id=telegram_id, event_id=event_id
        )
        if event is None:
            return None
        deleted = await repo.delete_event(
            self._factory, owner_telegram_id=telegram_id, event_id=event_id
        )
        if not deleted:
            return None
        return DeletedEvent(
            event_id=event.id,
            title=event.title,
            starts_at=repo.as_utc(event.starts_at),
        )
