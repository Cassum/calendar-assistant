from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol

from tzlocal import get_localzone

from calendar_assistant.db import repo
from calendar_assistant.db.repo import SessionFactory
from calendar_assistant.matching import filter_unique_matches, mentions
from calendar_assistant.series import HORIZON, expand_series, first_occurrence

DEFAULT_TITLE_FALLBACK = "Встреча"


def _clamp_offset(offset: int | None, starts_at: datetime, now: datetime) -> int | None:
    """Смещение Напоминания из реплики: отрицательному не верим, явный — держим.

    «напомни за 10 минут» — это сдвиг Напоминания, а не время события: пока
    Событие не началось, сдвиг остаётся. Началось — сдвиг в прошлом, отпускаем.
    """
    if offset is None or offset <= 0:
        return None
    starts = starts_at if starts_at.tzinfo else starts_at.replace(tzinfo=UTC)
    current = now if now.tzinfo else now.replace(tzinfo=UTC)
    if starts <= current:
        return None
    return offset


@dataclass(frozen=True)
class CreatedEvent:
    event_id: int
    reminder_id: int
    fire_at: datetime
    offset_minutes: int
    title: str
    starts_at: datetime  # фактическое начало: у Серии — первое Вхождение


@dataclass(frozen=True)
class SeriesRef:
    """Серия, которой принадлежит Вхождение: их и показываем, и правим вместе."""

    series_id: int
    freq: str
    interval: int


@dataclass(frozen=True)
class FoundEvent:
    """Событие-Кандидат для Чтения/Выборки, правки или отмены."""

    event_id: int
    title: str
    starts_at: datetime  # aware UTC
    reminder_offset_minutes: int | None  # override события (None → дефолт конфига)
    series: SeriesRef | None = None  # Вхождение Серии, None → одиночное Событие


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


@dataclass(frozen=True)
class UpdatedSeries:
    """Правленая Серия: ближайшее Вхождение — что показываем в ответе."""

    series_id: int
    title: str
    offset_minutes: int  # эффективный сдвиг (override или дефолт)
    next_starts_at: datetime
    next_fire_at: datetime


class CalendarTools(Protocol):
    """Шов, через который граф (ноды) трогает хранение."""

    async def create_event_with_reminder(
        self,
        *,
        telegram_id: int,
        title: str,
        starts_at: datetime,
        reminder_offset_minutes: int | None,
        recurrence: tuple[str, int] | None = None,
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

    async def update_series(
        self,
        *,
        telegram_id: int,
        series_id: int,
        starts_at: datetime | None = None,
        title: str | None = None,
        reminder_offset_minutes: int | None = None,
        now: datetime | None = None,
    ) -> UpdatedSeries | None: ...

    async def delete_event(
        self,
        *,
        telegram_id: int,
        event_id: int,
    ) -> DeletedEvent | None: ...

    async def cancel_series(
        self,
        *,
        telegram_id: int,
        series_id: int,
        now: datetime | None = None,
    ) -> int: ...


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
        recurrence: tuple[str, int] | None = None,
    ) -> CreatedEvent:
        """Создание События; recurrence — Серия, якорь которой ложится в первое Вхождение.

        Для weekdays субботний/воскресный якорь уходит на понедельник; горизонт
        нарезки дотягивается сразу, не дожидаясь первого Чтения.
        """
        await repo.upsert_user(self._factory, telegram_id)
        anchor = (
            first_occurrence(starts_at, *recurrence) if recurrence is not None else starts_at
        )
        current = now if now is not None else datetime.now(UTC)
        clamped = _clamp_offset(reminder_offset_minutes, anchor, current)
        offset = self._default_offset_minutes if clamped is None else clamped
        stored_title = title.strip() or DEFAULT_TITLE_FALLBACK
        series_id = None
        if recurrence is not None:
            freq, interval = recurrence
            series_id = await repo.create_series(
                self._factory,
                owner_telegram_id=telegram_id,
                title=stored_title,
                freq=freq,
                interval=interval,
                anchor_starts_at=anchor,
                materialized_until=anchor,
                reminder_offset_minutes=clamped,
            )
        event_id = await repo.create_event(
            self._factory,
            owner_telegram_id=telegram_id,
            title=stored_title,
            starts_at=anchor,
            reminder_offset_minutes=clamped,
            series_id=series_id,
        )
        fire_at = anchor - timedelta(minutes=offset)
        reminder_id = await repo.add_reminder(self._factory, event_id=event_id, fire_at=fire_at)
        if series_id is not None:
            await self._ensure_series_horizon(telegram_id, current)
        return CreatedEvent(
            event_id=event_id,
            reminder_id=reminder_id,
            fire_at=fire_at,
            offset_minutes=offset,
            title=stored_title,
            starts_at=anchor,
        )

    async def _ensure_series_horizon(self, telegram_id: int, now: datetime) -> None:
        """Ленивая дозакладка Вхождений Серий до горизонта — при обращении, не на тике.

        Горизонт ленивый: юзер спросил → бот дотянул. С сегодняшнего дня
        нарезаем заново всё, что не доложено, но прошлые дни не дозакладываем —
        старый якорь иначе породил бы лавину просроченных Напоминаний.
        """
        series_list = await repo.list_series(self._factory, owner_telegram_id=telegram_id)
        if not series_list:
            return
        now_utc = repo.to_utc(now)
        today = now_utc.astimezone(get_localzone()).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        for s in series_list:
            anchor = repo.as_utc(s.anchor_starts_at)
            floor = max(repo.as_utc(s.materialized_until), today)
            horizon = max(now_utc, anchor) + HORIZON
            if horizon <= floor:
                continue
            starts = expand_series(
                anchor, s.freq, s.interval, until=horizon, after=floor
            )
            offset = (
                s.reminder_offset_minutes
                if s.reminder_offset_minutes is not None
                else self._default_offset_minutes
            )
            await repo.materialize_series(
                self._factory,
                series_id=s.id,
                owner_telegram_id=telegram_id,
                title=s.title,
                reminder_offset_minutes=s.reminder_offset_minutes,
                occurrences=[(t, t - timedelta(minutes=offset)) for t in starts],
                materialized_until=horizon,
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
        как есть, но если день — сегодняшний, уже начавшиеся События
        отсекаются: «что у меня сегодня?» — про то, что ещё впереди.
        """
        current = now if now is not None else datetime.now(UTC)
        await self._ensure_series_horizon(telegram_id, current)
        since = until = None
        if day is not None:
            local_day = day if day.tzinfo else day.replace(tzinfo=get_localzone())
            start = local_day.astimezone(get_localzone())
            since = start.replace(hour=0, minute=0, second=0, microsecond=0)
            until = since + timedelta(days=1)
            if since <= current < until:
                # сегодня: прошедшие События не показываем
                since = current
        else:
            since = current
        events = await repo.find_events(
            self._factory, owner_telegram_id=telegram_id, since=since, until=until
        )
        matched = [e for e in events if mentions(e.title, reference)]
        # несколько Кандидатов: отсекаем неоднозначные по общим стемам («встреч»)
        unique = filter_unique_matches([e.title for e in matched], reference)
        if len(unique) < len(matched):
            matched = [e for e in matched if e.title in unique]
        refs = await self._series_refs(
            telegram_id, {e.series_id for e in matched if e.series_id is not None}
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
                series=refs.get(e.series_id) if e.series_id is not None else None,
            )
            for e in matched
        ]

    async def _series_refs(self, telegram_id: int, series_ids: set[int]) -> dict[int, SeriesRef]:
        """Ритмы Серий для найденных Вхождений; погашенные тоже — они ещё в БД."""
        if not series_ids:
            return {}
        rows = await repo.list_series(
            self._factory, owner_telegram_id=telegram_id, active_only=False
        )
        return {
            s.id: SeriesRef(series_id=s.id, freq=s.freq, interval=s.interval)
            for s in rows
            if s.id in series_ids
        }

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

    async def update_series(
        self,
        *,
        telegram_id: int,
        series_id: int,
        starts_at: datetime | None = None,
        title: str | None = None,
        reminder_offset_minutes: int | None = None,
        now: datetime | None = None,
    ) -> UpdatedSeries | None:
        """Правка Серии целиком: якорь переезжает, ритм сохраняется, Вхождения заново.

        Прошлые Вхождения остаются как были — это уже история; под новым якорем
        перерезаются только предстоящие. Чужая/нет Серия → None.
        """
        series = await repo.get_series(
            self._factory, owner_telegram_id=telegram_id, series_id=series_id
        )
        if series is None:
            return None
        current = now if now is not None else datetime.now(UTC)
        anchor = (
            first_occurrence(starts_at, series.freq, series.interval)
            if starts_at is not None
            else repo.as_utc(series.anchor_starts_at)
        )
        if title is None:
            new_title = series.title
        else:
            new_title = title.strip() or DEFAULT_TITLE_FALLBACK
        if reminder_offset_minutes is not None:
            stored: int | None = _clamp_offset(reminder_offset_minutes, anchor, current)
        elif starts_at is not None:
            # дата уехала, но сдвиг мог «уехать» в прошлое вместе с якорем
            stored = _clamp_offset(series.reminder_offset_minutes, anchor, current)
        else:
            stored = series.reminder_offset_minutes
        offset = self._default_offset_minutes if stored is None else stored
        horizon = max(current, anchor) + HORIZON
        starts = expand_series(
            anchor, series.freq, series.interval, until=horizon, after=current
        )
        saved = await repo.replace_series_occurrences(
            self._factory,
            series_id=series_id,
            owner_telegram_id=telegram_id,
            since=current,
            title=new_title,
            reminder_offset_minutes=stored,
            anchor_starts_at=anchor,
            materialized_until=horizon,
            occurrences=[(t, t - timedelta(minutes=offset)) for t in starts],
        )
        if not saved:
            return None
        next_starts = starts[0]
        return UpdatedSeries(
            series_id=series_id,
            title=new_title,
            offset_minutes=offset,
            next_starts_at=next_starts,
            next_fire_at=next_starts - timedelta(minutes=offset),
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

    async def cancel_series(
        self,
        *,
        telegram_id: int,
        series_id: int,
        now: datetime | None = None,
    ) -> int:
        """Отменить Серию целиком: догенерация встаёт, предстоящие Вхождения уходят.

        Порядок обязателен: сначала гасим Серию (иначе следующая выборка
        догенерирует Вхождения заново), потом вычищаем нарезанные.
        Возвращает число удалённых Вхождений.
        """
        current = now if now is not None else datetime.now(UTC)
        await repo.set_series_active(
            self._factory,
            owner_telegram_id=telegram_id,
            series_id=series_id,
            active=False,
        )
        return await repo.delete_series_occurrences(
            self._factory,
            owner_telegram_id=telegram_id,
            series_id=series_id,
            since=current,
        )
