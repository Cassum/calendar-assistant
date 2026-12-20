from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from calendar_assistant.db.models import (
    STATUS_FAILED,
    STATUS_PENDING,
    STATUS_SENT,
    Event,
    Reminder,
    Series,
    User,
)

SessionFactory = async_sessionmaker[AsyncSession]


class _Unset:
    """Distinguishes "leave the field untouched" from an explicit None
    (clear the offset override)."""

    def __repr__(self) -> str:
        return "UNSET"


UNSET = _Unset()


def to_utc(dt: datetime) -> datetime:
    """Normalization on DB input: naive values are treated as UTC, aware ones are converted to UTC.

    SQLite stores aware time with the offset stripped (without conversion), so the
    input must be exactly UTC — then the stored naive value is read back as UTC.
    """
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def as_utc(dt: datetime) -> datetime:
    """Normalization on DB output: attach UTC to naive values."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


@dataclass(frozen=True)
class DueReminder:
    reminder_id: int
    event_id: int
    chat_id: int
    title: str
    fire_at: datetime
    attempts: int


async def upsert_user(
    factory: SessionFactory,
    telegram_id: int,
    default_reminder_offset_minutes: int | None = None,
) -> None:
    async with factory() as session:
        existing = await session.get(User, telegram_id)
        if existing is None:
            session.add(
                User(
                    telegram_id=telegram_id,
                    default_reminder_offset_minutes=default_reminder_offset_minutes,
                )
            )
        elif default_reminder_offset_minutes is not None and (
            existing.default_reminder_offset_minutes is None
        ):
            existing.default_reminder_offset_minutes = default_reminder_offset_minutes
        await session.commit()


async def create_event(
    factory: SessionFactory,
    *,
    owner_telegram_id: int,
    title: str,
    starts_at: datetime,
    reminder_offset_minutes: int | None = None,
    series_id: int | None = None,
) -> int:
    async with factory() as session:
        event = Event(
            owner_telegram_id=owner_telegram_id,
            title=title,
            starts_at=to_utc(starts_at),
            reminder_offset_minutes=reminder_offset_minutes,
            series_id=series_id,
        )
        session.add(event)
        await session.commit()
        return event.id


async def add_reminder(
    factory: SessionFactory,
    *,
    event_id: int,
    fire_at: datetime,
) -> int:
    async with factory() as session:
        reminder = Reminder(event_id=event_id, fire_at=to_utc(fire_at))
        session.add(reminder)
        await session.commit()
        return reminder.id


async def due_reminders(factory: SessionFactory, now: datetime) -> list[DueReminder]:
    """All pending reminders with fire_at <= now — overdue ones are delivered automatically."""
    stmt = (
        select(Reminder, Event)
        .join(Event, Reminder.event_id == Event.id)
        .where(Reminder.status == STATUS_PENDING, Reminder.fire_at <= to_utc(now))
        .order_by(Reminder.fire_at, Reminder.id)
    )
    async with factory() as session:
        rows = (await session.execute(stmt)).all()
        return [
            DueReminder(
                reminder_id=reminder.id,
                event_id=event.id,
                chat_id=event.owner_telegram_id,
                title=event.title,
                fire_at=as_utc(reminder.fire_at),
                attempts=reminder.attempts,
            )
            for reminder, event in rows
        ]


async def mark_reminder_sent(factory: SessionFactory, reminder_id: int) -> None:
    async with factory() as session:
        await session.execute(
            update(Reminder)
            .where(Reminder.id == reminder_id, Reminder.status == STATUS_PENDING)
            .values(status=STATUS_SENT)
        )
        await session.commit()


async def mark_reminder_failed(factory: SessionFactory, reminder_id: int) -> None:
    async with factory() as session:
        await session.execute(
            update(Reminder).where(Reminder.id == reminder_id).values(status=STATUS_FAILED)
        )
        await session.commit()


async def bump_attempt(factory: SessionFactory, reminder_id: int) -> int:
    """attempts += 1, returns the new value (for deciding pending → failed)."""
    async with factory() as session:
        result = await session.execute(
            update(Reminder)
            .where(Reminder.id == reminder_id)
            .values(attempts=Reminder.attempts + 1)
            .returning(Reminder.attempts)
        )
        await session.commit()
        return int(result.scalar_one())


async def find_events(
    factory: SessionFactory,
    *,
    owner_telegram_id: int,
    since: datetime | None = None,
    until: datetime | None = None,
) -> list[Event]:
    """Owner's Events ordered by start; the window is for Selection by day/period."""
    stmt = select(Event).where(Event.owner_telegram_id == owner_telegram_id)
    if since is not None:
        stmt = stmt.where(Event.starts_at >= to_utc(since))
    if until is not None:
        stmt = stmt.where(Event.starts_at < to_utc(until))
    stmt = stmt.order_by(Event.starts_at, Event.id)
    async with factory() as session:
        return list((await session.execute(stmt)).scalars())


async def get_event(
    factory: SessionFactory,
    *,
    owner_telegram_id: int,
    event_id: int,
) -> Event | None:
    """A single Event of the owner together with its Reminders; someone else's is not returned."""
    stmt = (
        select(Event)
        .options(selectinload(Event.reminders))
        .where(Event.id == event_id, Event.owner_telegram_id == owner_telegram_id)
    )
    async with factory() as session:
        return (await session.execute(stmt)).scalar_one_or_none()


async def update_event(
    factory: SessionFactory,
    *,
    owner_telegram_id: int,
    event_id: int,
    title: str | None = None,
    starts_at: datetime | None = None,
    reminder_offset_minutes: int | None | _Unset = UNSET,
) -> bool:
    """Edit fields of an Event; one not belonging to the owner → False (nothing touched).

    reminder_offset_minutes=None clears the override (falls back to the config default),
    UNSET leaves the field untouched.
    """
    values: dict = {}
    if title is not None:
        values["title"] = title
    if starts_at is not None:
        values["starts_at"] = to_utc(starts_at)
    if reminder_offset_minutes is not UNSET:
        values["reminder_offset_minutes"] = reminder_offset_minutes
    if not values:
        return True
    async with factory() as session:
        result = await session.execute(
            update(Event)
            .where(Event.id == event_id, Event.owner_telegram_id == owner_telegram_id)
            .values(**values)
        )
        await session.commit()
        return result.rowcount > 0


async def resync_reminders(
    factory: SessionFactory,
    *,
    event_id: int,
    starts_at: datetime,
    offset_minutes: int,
) -> list[int]:
    """The Reminder is recalculated accordingly: pending rows get a new fire_at.

    If no pending row remains (it has already been sent) — a new row is created.
    Returns the ids of all pending Reminders of the event.
    """
    fire_at = to_utc(starts_at - timedelta(minutes=offset_minutes))
    async with factory() as session:
        result = await session.execute(
            update(Reminder)
            .where(Reminder.event_id == event_id, Reminder.status == STATUS_PENDING)
            .values(fire_at=fire_at)
        )
        ids: list[int] = []
        if result.rowcount == 0:
            reminder = Reminder(event_id=event_id, fire_at=fire_at)
            session.add(reminder)
            await session.flush()
            ids.append(reminder.id)
        else:
            rows = await session.execute(
                select(Reminder.id).where(
                    Reminder.event_id == event_id, Reminder.status == STATUS_PENDING
                )
            )
            ids.extend(int(i) for (i,) in rows)
        await session.commit()
        return ids


async def delete_event(
    factory: SessionFactory,
    *,
    owner_telegram_id: int,
    event_id: int,
) -> bool:
    """Cancellation of an Event together with all its Reminders (cascade);
    someone else's → False."""
    async with factory() as session:
        event = await session.get(Event, event_id)
        if event is None or event.owner_telegram_id != owner_telegram_id:
            return False
        await session.delete(event)
        await session.commit()
        return True


async def list_series(
    factory: SessionFactory,
    *,
    owner_telegram_id: int,
    active_only: bool = True,
) -> list[Series]:
    """Owner's Series; by default only active ones — those are the ones we materialize."""
    stmt = select(Series).where(Series.owner_telegram_id == owner_telegram_id)
    if active_only:
        stmt = stmt.where(Series.active.is_(True))
    stmt = stmt.order_by(Series.id)
    async with factory() as session:
        return list((await session.execute(stmt)).scalars())


async def get_series(
    factory: SessionFactory,
    *,
    owner_telegram_id: int,
    series_id: int,
) -> Series | None:
    """A single Series of the owner; someone else's is not returned."""
    stmt = select(Series).where(
        Series.id == series_id, Series.owner_telegram_id == owner_telegram_id
    )
    async with factory() as session:
        return (await session.execute(stmt)).scalar_one_or_none()


async def create_series(
    factory: SessionFactory,
    *,
    owner_telegram_id: int,
    title: str,
    freq: str,
    interval: int,
    anchor_starts_at: datetime,
    materialized_until: datetime,
    reminder_offset_minutes: int | None = None,
    active: bool = True,
) -> int:
    async with factory() as session:
        series = Series(
            owner_telegram_id=owner_telegram_id,
            title=title,
            reminder_offset_minutes=reminder_offset_minutes,
            freq=freq,
            interval=interval,
            anchor_starts_at=to_utc(anchor_starts_at),
            active=active,
            materialized_until=to_utc(materialized_until),
        )
        session.add(series)
        await session.commit()
        return series.id


async def set_series_active(
    factory: SessionFactory,
    *,
    owner_telegram_id: int,
    series_id: int,
    active: bool,
) -> bool:
    """Deactivate/reactivate a Series; someone else's → False."""
    async with factory() as session:
        result = await session.execute(
            update(Series)
            .where(Series.id == series_id, Series.owner_telegram_id == owner_telegram_id)
            .values(active=active)
        )
        await session.commit()
        return result.rowcount > 0


async def materialize_series(
    factory: SessionFactory,
    *,
    series_id: int,
    owner_telegram_id: int,
    title: str,
    reminder_offset_minutes: int | None,
    occurrences: list[tuple[datetime, datetime]],
    materialized_until: datetime,
) -> int:
    """Bulk materialization of Series Occurrences in one commit: Events + Reminders + horizon.

    occurrences are pairs (start, reminder); an empty list only advances the
    horizon (there is nothing left to generate).
    """
    async with factory() as session:
        for starts_at, fire_at in occurrences:
            event = Event(
                owner_telegram_id=owner_telegram_id,
                title=title,
                starts_at=to_utc(starts_at),
                reminder_offset_minutes=reminder_offset_minutes,
                series_id=series_id,
            )
            session.add(event)
            await session.flush()
            session.add(Reminder(event_id=event.id, fire_at=to_utc(fire_at)))
        series = await session.get(Series, series_id)
        if series is not None and series.owner_telegram_id == owner_telegram_id:
            series.materialized_until = to_utc(materialized_until)
        await session.commit()
    return len(occurrences)


async def delete_series_occurrences(
    factory: SessionFactory,
    *,
    owner_telegram_id: int,
    series_id: int,
    since: datetime,
) -> int:
    """Deactivation of a Series: delete its upcoming Occurrences (Reminders go via cascade).

    Occurrences starting strictly after since are not-yet-started future ones; the past
    remains history. Returns the number of deleted Occurrences.
    """
    async with factory() as session:
        stmt = select(Event).where(
            Event.series_id == series_id,
            Event.owner_telegram_id == owner_telegram_id,
            Event.starts_at > to_utc(since),
        )
        events = list((await session.execute(stmt)).scalars())
        for event in events:
            await session.delete(event)
        await session.commit()
        return len(events)


async def replace_series_occurrences(
    factory: SessionFactory,
    *,
    series_id: int,
    owner_telegram_id: int,
    since: datetime,
    title: str,
    reminder_offset_minutes: int | None,
    anchor_starts_at: datetime,
    materialized_until: datetime,
    occurrences: list[tuple[datetime, datetime]],
) -> bool:
    """Edit a Series as a whole: anchor/title/offset rewritten, Occurrences recreated.

    The past is history and is left untouched: only those starting strictly
    after since are deleted (Reminders go via cascade). Someone else's / missing Series → False.
    """
    async with factory() as session:
        series = await session.get(Series, series_id)
        if series is None or series.owner_telegram_id != owner_telegram_id:
            return False
        stmt = select(Event).where(
            Event.series_id == series_id,
            Event.owner_telegram_id == owner_telegram_id,
            Event.starts_at > to_utc(since),
        )
        for event in (await session.execute(stmt)).scalars():
            await session.delete(event)
        series.title = title
        series.reminder_offset_minutes = reminder_offset_minutes
        series.anchor_starts_at = to_utc(anchor_starts_at)
        series.materialized_until = to_utc(materialized_until)
        for starts_at, fire_at in occurrences:
            event = Event(
                owner_telegram_id=owner_telegram_id,
                title=title,
                starts_at=to_utc(starts_at),
                reminder_offset_minutes=reminder_offset_minutes,
                series_id=series_id,
            )
            session.add(event)
            await session.flush()
            session.add(Reminder(event_id=event.id, fire_at=to_utc(fire_at)))
        await session.commit()
    return True
