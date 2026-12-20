from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from tzlocal import get_localzone

from calendar_assistant.calendar_tools import (
    DeletedEvent,
    SqliteCalendarTools,
    _clamp_offset,
)
from calendar_assistant.db import repo
from calendar_assistant.db.base import Base
from calendar_assistant.db.models import STATUS_PENDING, Event, Reminder
from calendar_assistant.db.repo import SessionFactory
from calendar_assistant.db.session import create_engine_and_sessions
from calendar_assistant.matching import mentions
from calendar_assistant.series import HORIZON

NOW = datetime(2026, 10, 1, 14, 45, tzinfo=UTC)
STARTS_IN_2H = NOW + timedelta(hours=2)
DAY1 = datetime(2026, 10, 5, 12, 0, tzinfo=UTC)
DAY2 = datetime(2026, 10, 6, 12, 0, tzinfo=UTC)


class TestClampOffset:
    def test_negative_offset_dropped(self):
        """\"in 10 minutes\" → offset -10: no offset, fire = event start."""
        assert _clamp_offset(-10, STARTS_IN_2H, NOW) is None

    def test_zero_offset_dropped(self):
        assert _clamp_offset(0, STARTS_IN_2H, NOW) is None

    def test_none_offset_untouched(self):
        assert _clamp_offset(None, STARTS_IN_2H, NOW) is None

    def test_offset_with_fire_in_past_kept_while_event_not_started(self):
        """\"remind me 10 minutes before\" and an event in 10 minutes: the offset is kept.

        The Reminder will fire immediately, but we do not lose the offset from the message.
        """
        starts = NOW + timedelta(minutes=10)
        assert _clamp_offset(10, starts, NOW) == 10

    def test_offset_dropped_when_event_already_started(self):
        """The Event has already started — the offset is in the past, so we drop it."""
        assert _clamp_offset(30, NOW - timedelta(minutes=1), NOW) is None

    def test_valid_offset_kept(self):
        assert _clamp_offset(30, STARTS_IN_2H, NOW) == 30

    def test_naive_datetimes_do_not_crash(self):
        assert _clamp_offset(30, STARTS_IN_2H.replace(tzinfo=None), NOW.replace(tzinfo=None)) == 30


async def _db(tmp_path) -> tuple:
    engine, factory = create_engine_and_sessions(f"sqlite+aiosqlite:///{tmp_path}/t.db")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    return engine, factory


async def _stored_offsets(factory: SessionFactory) -> list:
    async with factory() as session:
        rows = (await session.execute(select(Event.reminder_offset_minutes))).all()
        return [r[0] for r in rows]


class TestCreateEventWithReminderClamp:
    async def test_garbage_negative_offset_becomes_no_offset(self, tmp_path):
        engine, factory = await _db(tmp_path)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        made = await tools.create_event_with_reminder(
            telegram_id=777,
            title="Холодильник",
            starts_at=NOW + timedelta(minutes=3),
            reminder_offset_minutes=-3,
            now=NOW,
        )
        assert made.offset_minutes == 0
        assert made.fire_at == NOW + timedelta(minutes=3)
        assert await _stored_offsets(factory) == [None]
        await engine.dispose()

    async def test_fire_in_past_offset_kept_while_event_not_started(self, tmp_path):
        """An explicit offset is not lost while the Event has not started yet."""
        engine, factory = await _db(tmp_path)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        made = await tools.create_event_with_reminder(
            telegram_id=777,
            title="Пельмени",
            starts_at=NOW + timedelta(minutes=10),
            reminder_offset_minutes=10,
            now=NOW,
        )
        assert made.offset_minutes == 10
        assert made.fire_at == NOW
        assert await _stored_offsets(factory) == [10]
        await engine.dispose()

    async def test_started_event_offset_becomes_no_offset(self, tmp_path):
        engine, factory = await _db(tmp_path)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        made = await tools.create_event_with_reminder(
            telegram_id=777,
            title="Пельмени",
            starts_at=NOW - timedelta(minutes=1),
            reminder_offset_minutes=10,
            now=NOW,
        )
        assert made.offset_minutes == 0
        assert made.fire_at == NOW - timedelta(minutes=1)
        assert await _stored_offsets(factory) == [None]
        await engine.dispose()

    async def test_valid_offset_untouched(self, tmp_path):
        engine, factory = await _db(tmp_path)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        made = await tools.create_event_with_reminder(
            telegram_id=777,
            title="Встреча",
            starts_at=STARTS_IN_2H,
            reminder_offset_minutes=30,
            now=NOW,
        )
        assert made.offset_minutes == 30
        assert made.fire_at == STARTS_IN_2H - timedelta(minutes=30)
        assert await _stored_offsets(factory) == [30]
        await engine.dispose()


class TestMentions:
    def test_morphology_matches_by_stem(self):
        assert mentions("Встреча с Иваном", "встречу с Иваном")

    def test_foreign_reference_no_match(self):
        assert not mentions("Встреча с Иваном", "приём у стоматолога")

    def test_empty_reference_matches_anything(self):
        assert mentions("Встреча", None)
        assert mentions("Встреча", "")
        assert mentions("Встреча", "с")


async def _seed_event(
    factory: SessionFactory,
    *,
    title: str,
    starts_at: datetime,
    offset: int | None = None,
    owner: int = 777,
) -> int:
    await repo.upsert_user(factory, owner)
    event_id = await repo.create_event(
        factory,
        owner_telegram_id=owner,
        title=title,
        starts_at=starts_at,
        reminder_offset_minutes=offset,
    )
    await repo.add_reminder(
        factory, event_id=event_id, fire_at=starts_at - timedelta(minutes=offset or 0)
    )
    return event_id


class TestFindEvents:
    async def test_day_filter_selects_only_that_day(self, tmp_path):
        engine, factory = await _db(tmp_path)
        await _seed_event(factory, title="Утренняя", starts_at=DAY1)
        await _seed_event(factory, title="Вечерняя", starts_at=DAY2)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        found = await tools.find_events(telegram_id=777, day=DAY1)
        assert [f.title for f in found] == ["Утренняя"]
        await engine.dispose()

    async def test_reference_matches_by_stem(self, tmp_path):
        engine, factory = await _db(tmp_path)
        await _seed_event(factory, title="Встреча с Иваном", starts_at=DAY1)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        found = await tools.find_events(
            telegram_id=777, reference="встречу с Иваном", now=NOW
        )
        assert [f.title for f in found] == ["Встреча с Иваном"]
        await engine.dispose()

    async def test_reference_resolves_ambiguous_by_name(self, tmp_path):
        """\"a meeting with Andrey\" among same-named events: distinguishes by the name stem,
        not the \"meeting\" stem."""
        engine, factory = await _db(tmp_path)
        await _seed_event(factory, title="Встреча с Андреем", starts_at=DAY1)
        await _seed_event(factory, title="Встреча с Иваном", starts_at=DAY2)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        found = await tools.find_events(
            telegram_id=777, reference="встречу с Андреем", now=NOW
        )
        assert [f.title for f in found] == ["Встреча с Андреем"]
        await engine.dispose()

    async def test_reference_miss_returns_empty(self, tmp_path):
        engine, factory = await _db(tmp_path)
        await _seed_event(factory, title="Встреча с Иваном", starts_at=DAY1)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        found = await tools.find_events(
            telegram_id=777, reference="стоматолог", now=NOW
        )
        assert found == []
        await engine.dispose()

    async def test_no_filters_returns_all_in_order(self, tmp_path):
        engine, factory = await _db(tmp_path)
        await _seed_event(factory, title="Вторая", starts_at=DAY2)
        await _seed_event(factory, title="Первая", starts_at=DAY1)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        found = await tools.find_events(telegram_id=777, now=NOW)
        assert [f.title for f in found] == ["Первая", "Вторая"]
        await engine.dispose()

    async def test_past_events_excluded_without_day(self, tmp_path):
        """Without a day — upcoming events only: the past is not shown."""
        engine, factory = await _db(tmp_path)
        await _seed_event(factory, title="Прошлая", starts_at=NOW - timedelta(days=2))
        await _seed_event(factory, title="Предстоящая", starts_at=DAY1)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        found = await tools.find_events(telegram_id=777, now=NOW)
        assert [f.title for f in found] == ["Предстоящая"]
        await engine.dispose()

    async def test_past_day_still_matched_when_day_given(self, tmp_path):
        """An explicit day in the past is taken as is — the "upcoming only" filter does not
        interfere."""
        engine, factory = await _db(tmp_path)
        past_day = NOW - timedelta(days=2)
        await _seed_event(factory, title="Вчерашняя", starts_at=past_day)
        await _seed_event(factory, title="Предстоящая", starts_at=DAY1)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        found = await tools.find_events(telegram_id=777, day=past_day, now=NOW)
        assert [f.title for f in found] == ["Вчерашняя"]
        await engine.dispose()

    async def test_today_filter_hides_already_started_events(self, tmp_path):
        """The \"what do I have today?\" query — only what has not started yet."""
        engine, factory = await _db(tmp_path)
        today = NOW
        await _seed_event(factory, title="Уже прошло", starts_at=today - timedelta(hours=2))
        await _seed_event(factory, title="Ещё впереди", starts_at=today + timedelta(hours=2))
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        found = await tools.find_events(telegram_id=777, day=today, now=NOW)
        assert [f.title for f in found] == ["Ещё впереди"]
        await engine.dispose()

    async def test_other_day_keeps_started_events(self, tmp_path):
        """Another day — the "not started" filter is not applied."""
        engine, factory = await _db(tmp_path)
        await _seed_event(factory, title="Утренняя", starts_at=DAY1 - timedelta(hours=6))
        await _seed_event(factory, title="Вечерняя", starts_at=DAY1 + timedelta(hours=6))
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        found = await tools.find_events(telegram_id=777, day=DAY1, now=NOW)
        assert [f.title for f in found] == ["Утренняя", "Вечерняя"]
        await engine.dispose()

    async def test_foreign_owner_ignored(self, tmp_path):
        engine, factory = await _db(tmp_path)
        await _seed_event(factory, title="Чужая", starts_at=DAY1, owner=888)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        found = await tools.find_events(telegram_id=777, now=NOW)
        assert found == []
        await engine.dispose()

    async def test_default_offset_applied_in_candidate(self, tmp_path):
        engine, factory = await _db(tmp_path)
        await _seed_event(factory, title="Встреча", starts_at=DAY1, offset=None)
        tools = SqliteCalendarTools(factory, default_offset_minutes=45)
        found = await tools.find_events(telegram_id=777, now=NOW)
        assert found[0].reminder_offset_minutes == 45
        await engine.dispose()


class TestUpdateEvent:
    async def test_move_recalculates_pending_reminder(self, tmp_path):
        engine, factory = await _db(tmp_path)
        event_id = await _seed_event(factory, title="Встреча", starts_at=DAY1, offset=30)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        updated = await tools.update_event(
            telegram_id=777, event_id=event_id, starts_at=DAY2, now=NOW
        )
        assert updated is not None
        assert updated.starts_at == DAY2
        assert updated.offset_minutes == 30
        assert updated.fire_at == DAY2 - timedelta(minutes=30)
        event = await repo.get_event(factory, owner_telegram_id=777, event_id=event_id)
        assert repo.as_utc(event.starts_at) == DAY2
        pending = [r for r in event.reminders if r.status == STATUS_PENDING]
        assert len(pending) == 1
        assert repo.as_utc(pending[0].fire_at) == DAY2 - timedelta(minutes=30)
        await engine.dispose()

    async def test_title_only_keeps_reminder(self, tmp_path):
        engine, factory = await _db(tmp_path)
        event_id = await _seed_event(factory, title="Встреча", starts_at=DAY1, offset=30)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        updated = await tools.update_event(
            telegram_id=777, event_id=event_id, title="Планёрка", now=NOW
        )
        assert updated.title == "Планёрка"
        assert updated.starts_at == DAY1
        assert updated.fire_at == DAY1 - timedelta(minutes=30)
        event = await repo.get_event(factory, owner_telegram_id=777, event_id=event_id)
        assert event.title == "Планёрка"
        assert repo.as_utc(event.starts_at) == DAY1
        pending = [r for r in event.reminders if r.status == STATUS_PENDING]
        assert repo.as_utc(pending[0].fire_at) == DAY1 - timedelta(minutes=30)
        await engine.dispose()

    async def test_offset_change_updates_stored_and_fire(self, tmp_path):
        engine, factory = await _db(tmp_path)
        event_id = await _seed_event(factory, title="Встреча", starts_at=DAY1, offset=30)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        updated = await tools.update_event(
            telegram_id=777, event_id=event_id, reminder_offset_minutes=10, now=NOW
        )
        assert updated.offset_minutes == 10
        assert updated.fire_at == DAY1 - timedelta(minutes=10)
        event = await repo.get_event(factory, owner_telegram_id=777, event_id=event_id)
        assert event.reminder_offset_minutes == 10
        pending = [r for r in event.reminders if r.status == STATUS_PENDING]
        assert repo.as_utc(pending[0].fire_at) == DAY1 - timedelta(minutes=10)
        await engine.dispose()

    async def test_offset_kept_when_event_not_started_yet(self, tmp_path):
        """A move into the near future: the explicit 10-minute offset remains."""
        engine, factory = await _db(tmp_path)
        event_id = await _seed_event(factory, title="Встреча", starts_at=DAY1, offset=10)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        new_starts = NOW + timedelta(minutes=5)
        updated = await tools.update_event(
            telegram_id=777, event_id=event_id, starts_at=new_starts,
            reminder_offset_minutes=10, now=NOW,
        )
        assert updated.offset_minutes == 10
        assert updated.fire_at == new_starts - timedelta(minutes=10)
        event = await repo.get_event(factory, owner_telegram_id=777, event_id=event_id)
        assert event.reminder_offset_minutes == 10
        pending = [r for r in event.reminders if r.status == STATUS_PENDING]
        assert repo.as_utc(pending[0].fire_at) == new_starts - timedelta(minutes=10)
        await engine.dispose()

    async def test_wrong_owner_returns_none_and_keeps_event(self, tmp_path):
        engine, factory = await _db(tmp_path)
        event_id = await _seed_event(factory, title="Встреча", starts_at=DAY1)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        updated = await tools.update_event(
            telegram_id=888, event_id=event_id, title="Хак", now=NOW
        )
        assert updated is None
        event = await repo.get_event(factory, owner_telegram_id=777, event_id=event_id)
        assert event.title == "Встреча"
        await engine.dispose()

    async def test_missing_event_returns_none(self, tmp_path):
        engine, factory = await _db(tmp_path)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        assert await tools.update_event(telegram_id=777, event_id=404, now=NOW) is None
        await engine.dispose()


class TestDeleteEvent:
    async def test_delete_removes_event_and_reminders(self, tmp_path):
        engine, factory = await _db(tmp_path)
        event_id = await _seed_event(factory, title="Встреча", starts_at=DAY1, offset=30)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        deleted = await tools.delete_event(telegram_id=777, event_id=event_id)
        assert deleted == DeletedEvent(event_id=event_id, title="Встреча", starts_at=DAY1)
        assert await repo.get_event(factory, owner_telegram_id=777, event_id=event_id) is None
        async with factory() as session:
            rows = (await session.execute(select(Reminder))).all()
        assert rows == []
        await engine.dispose()

    async def test_wrong_owner_keeps_event(self, tmp_path):
        engine, factory = await _db(tmp_path)
        event_id = await _seed_event(factory, title="Встреча", starts_at=DAY1)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        assert await tools.delete_event(telegram_id=888, event_id=event_id) is None
        assert await repo.get_event(factory, owner_telegram_id=777, event_id=event_id) is not None
        await engine.dispose()


async def _seed_series(
    factory: SessionFactory,
    *,
    anchor: datetime,
    freq: str = "daily",
    interval: int = 1,
    title: str = "Стендап",
    offset: int | None = None,
    owner: int = 777,
    active: bool = True,
    first: bool = True,
    default_offset: int = 0,
) -> int:
    await repo.upsert_user(factory, owner)
    series_id = await repo.create_series(
        factory,
        owner_telegram_id=owner,
        title=title,
        freq=freq,
        interval=interval,
        anchor_starts_at=anchor,
        materialized_until=anchor,
        reminder_offset_minutes=offset,
        active=active,
    )
    if first:
        effective = default_offset if offset is None else offset
        event_id = await repo.create_event(
            factory,
            owner_telegram_id=owner,
            title=title,
            starts_at=anchor,
            reminder_offset_minutes=offset,
            series_id=series_id,
        )
        await repo.add_reminder(
            factory, event_id=event_id, fire_at=anchor - timedelta(minutes=effective)
        )
    return series_id


async def _series_starts(factory: SessionFactory, series_id: int) -> list[datetime]:
    async with factory() as session:
        rows = (
            await session.execute(
                select(Event.starts_at)
                .where(Event.series_id == series_id)
                .order_by(Event.starts_at)
            )
        ).all()
    return [repo.as_utc(r[0]) for r in rows]


async def _series_fires(factory: SessionFactory, series_id: int) -> list:
    stmt = (
        select(Event.starts_at, Reminder.fire_at)
        .join(Reminder, Reminder.event_id == Event.id)
        .where(Event.series_id == series_id)
        .order_by(Event.starts_at)
    )
    async with factory() as session:
        rows = (await session.execute(stmt)).all()
    return [(repo.as_utc(s), repo.as_utc(f)) for s, f in rows]


class TestSeriesHorizon:
    async def test_read_materializes_series_up_to_horizon(self, tmp_path):
        """A Read backfills Occurrences up to the horizon; the time of day is preserved."""
        engine, factory = await _db(tmp_path)
        await _seed_series(factory, anchor=DAY1)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        found = await tools.find_events(telegram_id=777, reference="стендап", now=NOW)
        starts = [f.starts_at for f in found]
        assert len(starts) >= 20
        assert starts == sorted(set(starts))
        local = get_localzone()
        assert {s.astimezone(local).strftime("%H:%M") for s in starts} == {
            DAY1.astimezone(local).strftime("%H:%M")
        }
        assert max(starts) <= DAY1 + HORIZON
        assert max(starts) + timedelta(days=1, hours=2) > DAY1 + HORIZON
        await engine.dispose()

    async def test_second_read_adds_nothing(self, tmp_path):
        engine, factory = await _db(tmp_path)
        series_id = await _seed_series(factory, anchor=DAY1)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        await tools.find_events(telegram_id=777, reference="стендап", now=NOW)
        first = await _series_starts(factory, series_id)
        await tools.find_events(telegram_id=777, reference="стендап", now=NOW)
        assert await _series_starts(factory, series_id) == first
        await engine.dispose()

    async def test_horizon_extends_when_time_passes(self, tmp_path):
        engine, factory = await _db(tmp_path)
        series_id = await _seed_series(factory, anchor=DAY1)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        await tools.find_events(telegram_id=777, reference="стендап", now=NOW)
        before = await _series_starts(factory, series_id)
        await tools.find_events(
            telegram_id=777, reference="стендап", now=NOW + timedelta(days=20)
        )
        after = await _series_starts(factory, series_id)
        assert len(after) > len(before)
        assert max(after) <= NOW + timedelta(days=20) + HORIZON
        await engine.dispose()

    async def test_past_anchor_backfills_only_from_today(self, tmp_path):
        """An old anchor does not spawn an avalanche of past Occurrences and overdue Reminders."""
        engine, factory = await _db(tmp_path)
        old_anchor = NOW - timedelta(days=40)
        series_id = await _seed_series(factory, anchor=old_anchor, first=False)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        await tools.find_events(telegram_id=777, reference="стендап", now=NOW)
        starts = await _series_starts(factory, series_id)
        today = NOW.astimezone(get_localzone()).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        assert starts
        assert min(starts) >= today
        assert max(starts) <= NOW + HORIZON
        assert max(starts) + timedelta(days=1, hours=2) > NOW + HORIZON
        await engine.dispose()

    async def test_inactive_series_not_materialized(self, tmp_path):
        engine, factory = await _db(tmp_path)
        series_id = await _seed_series(
            factory, anchor=DAY1, active=False, first=False
        )
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        await tools.find_events(telegram_id=777, reference="стендап", now=NOW)
        assert await _series_starts(factory, series_id) == []
        await engine.dispose()

    async def test_reminders_born_with_effective_offset(self, tmp_path):
        engine, factory = await _db(tmp_path)
        series_id = await _seed_series(factory, anchor=DAY1, offset=30)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        await tools.find_events(telegram_id=777, reference="стендап", now=NOW)
        fires = await _series_fires(factory, series_id)
        assert fires
        assert all(f == s - timedelta(minutes=30) for s, f in fires)
        await engine.dispose()

    async def test_default_offset_applied_to_series_reminders(self, tmp_path):
        engine, factory = await _db(tmp_path)
        series_id = await _seed_series(
            factory, anchor=DAY1, offset=None, default_offset=45
        )
        tools = SqliteCalendarTools(factory, default_offset_minutes=45)
        await tools.find_events(telegram_id=777, reference="стендап", now=NOW)
        fires = await _series_fires(factory, series_id)
        assert fires
        assert all(f == s - timedelta(minutes=45) for s, f in fires)
        await engine.dispose()


class TestSeriesRef:
    async def test_found_events_carry_their_series(self, tmp_path):
        engine, factory = await _db(tmp_path)
        series_id = await _seed_series(factory, anchor=DAY1, freq="weekly")
        await _seed_event(factory, title="Разовая", starts_at=DAY2)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        found = await tools.find_events(telegram_id=777, now=NOW)
        with_series = [f for f in found if f.series is not None]
        assert with_series
        assert all(f.series.series_id == series_id for f in with_series)
        assert all(f.series.freq == "weekly" and f.series.interval == 1 for f in with_series)
        assert any(f.series is None for f in found)
        await engine.dispose()

    async def test_inactive_series_still_refenced_by_its_occurrences(self, tmp_path):
        engine, factory = await _db(tmp_path)
        series_id = await _seed_series(factory, anchor=DAY1, active=False)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        found = await tools.find_events(telegram_id=777, reference="стендап", now=NOW)
        assert [f.series.series_id for f in found] == [series_id]
        await engine.dispose()


class TestCreateSeries:
    async def test_series_created_and_horizon_filled_right_away(self, tmp_path):
        engine, factory = await _db(tmp_path)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        made = await tools.create_event_with_reminder(
            telegram_id=777,
            title="Стендап",
            starts_at=DAY1,
            reminder_offset_minutes=30,
            now=NOW,
            recurrence=("weekly", 1),
        )
        assert made.starts_at == DAY1
        series = await repo.list_series(factory, owner_telegram_id=777)
        assert len(series) == 1
        assert (series[0].freq, series[0].interval) == ("weekly", 1)
        assert repo.as_utc(series[0].anchor_starts_at) == DAY1
        starts = await _series_starts(factory, series[0].id)
        assert len(starts) >= 4
        assert starts[0] == DAY1
        local = get_localzone()
        assert {s.astimezone(local).weekday() for s in starts} == {
            DAY1.astimezone(local).weekday()
        }
        fires = await _series_fires(factory, series[0].id)
        assert all(f == s - timedelta(minutes=30) for s, f in fires)
        await engine.dispose()

    async def test_weekend_anchor_creates_monday_series(self, tmp_path):
        engine, factory = await _db(tmp_path)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        saturday = datetime(2026, 10, 3, 12, 0, tzinfo=UTC)
        made = await tools.create_event_with_reminder(
            telegram_id=777,
            title="Будни",
            starts_at=saturday,
            reminder_offset_minutes=None,
            now=NOW,
            recurrence=("weekdays", 1),
        )
        local = made.starts_at.astimezone(get_localzone())
        assert local.strftime("%d.%m.%Y") == "05.10.2026"
        assert made.starts_at > saturday
        series = await repo.list_series(factory, owner_telegram_id=777)
        assert repo.as_utc(series[0].anchor_starts_at) == made.starts_at
        await engine.dispose()

    async def test_weekdays_series_never_lands_on_weekend(self, tmp_path):
        engine, factory = await _db(tmp_path)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        await tools.create_event_with_reminder(
            telegram_id=777,
            title="Будни",
            starts_at=DAY1,
            reminder_offset_minutes=None,
            now=NOW,
            recurrence=("weekdays", 1),
        )
        series = await repo.list_series(factory, owner_telegram_id=777)
        starts = await _series_starts(factory, series[0].id)
        assert len(starts) >= 15
        local = get_localzone()
        assert {s.astimezone(local).weekday() for s in starts} <= {0, 1, 2, 3, 4}
        await engine.dispose()

    async def test_single_event_creates_no_series(self, tmp_path):
        engine, factory = await _db(tmp_path)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        made = await tools.create_event_with_reminder(
            telegram_id=777,
            title="Разовая",
            starts_at=STARTS_IN_2H,
            reminder_offset_minutes=None,
            now=NOW,
        )
        assert made.starts_at == STARTS_IN_2H
        assert await repo.list_series(factory, owner_telegram_id=777) == []
        await engine.dispose()


async def _event_titles(factory: SessionFactory, series_id: int) -> dict:
    async with factory() as session:
        rows = (
            await session.execute(
                select(Event.title, Event.starts_at)
                .where(Event.series_id == series_id)
                .order_by(Event.starts_at)
            )
        ).all()
    return {repo.as_utc(s): t for t, s in rows}


class TestUpdateSeries:
    async def test_date_move_reslices_future_under_new_anchor(self, tmp_path):
        engine, factory = await _db(tmp_path)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        series_id = await _seed_series(factory, anchor=DAY1, freq="weekly", offset=30)
        await tools.find_events(telegram_id=777, now=NOW)
        assert len(await _series_starts(factory, series_id)) > 1

        friday = datetime(2026, 10, 2, 12, 0, tzinfo=UTC)
        updated = await tools.update_series(
            telegram_id=777, series_id=series_id, starts_at=friday, now=NOW
        )
        assert updated is not None
        assert updated.next_starts_at == friday
        assert updated.offset_minutes == 30

        local = get_localzone()
        starts = await _series_starts(factory, series_id)
        assert starts[0] == friday
        assert {s.astimezone(local).weekday() for s in starts} == {
            friday.astimezone(local).weekday()
        }
        assert all(
            (b - a) == timedelta(days=7) for a, b in zip(starts, starts[1:], strict=False)
        )
        fires = await _series_fires(factory, series_id)
        assert all(f == s - timedelta(minutes=30) for s, f in fires)

        series = await repo.get_series(factory, owner_telegram_id=777, series_id=series_id)
        assert repo.as_utc(series.anchor_starts_at) == friday
        assert repo.as_utc(series.materialized_until) == max(NOW, friday) + HORIZON
        await engine.dispose()

    async def test_title_only_edit_keeps_dates(self, tmp_path):
        engine, factory = await _db(tmp_path)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        series_id = await _seed_series(factory, anchor=DAY1, freq="weekly", offset=30)
        await tools.find_events(telegram_id=777, now=NOW)
        before = await _series_starts(factory, series_id)

        updated = await tools.update_series(
            telegram_id=777, series_id=series_id, title="Ретро", now=NOW
        )
        assert updated is not None
        assert updated.title == "Ретро"
        assert await _series_starts(factory, series_id) == before
        titles = await _event_titles(factory, series_id)
        assert set(titles.values()) == {"Ретро"}
        series = await repo.get_series(factory, owner_telegram_id=777, series_id=series_id)
        assert repo.as_utc(series.anchor_starts_at) == DAY1
        await engine.dispose()

    async def test_past_occurrence_is_history_and_survives(self, tmp_path):
        engine, factory = await _db(tmp_path)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        series_id = await _seed_series(factory, anchor=DAY1, freq="weekly", offset=30)
        await tools.find_events(telegram_id=777, now=NOW)
        past = NOW - timedelta(days=2)
        past_id = await repo.create_event(
            factory,
            owner_telegram_id=777,
            title="Стендап",
            starts_at=past,
            reminder_offset_minutes=30,
            series_id=series_id,
        )
        await repo.add_reminder(
            factory, event_id=past_id, fire_at=past - timedelta(minutes=30)
        )

        friday = datetime(2026, 10, 2, 12, 0, tzinfo=UTC)
        await tools.update_series(
            telegram_id=777,
            series_id=series_id,
            starts_at=friday,
            title="Ретро",
            now=NOW,
        )
        starts = await _series_starts(factory, series_id)
        assert starts[0] == past
        assert starts[1] == friday
        titles = await _event_titles(factory, series_id)
        assert titles[past] == "Стендап"
        assert titles[friday] == "Ретро"
        await engine.dispose()

    async def test_offset_change_resyncs_fires(self, tmp_path):
        engine, factory = await _db(tmp_path)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        series_id = await _seed_series(factory, anchor=DAY1, freq="weekly", offset=30)
        await tools.find_events(telegram_id=777, now=NOW)

        updated = await tools.update_series(
            telegram_id=777, series_id=series_id, reminder_offset_minutes=45, now=NOW
        )
        assert updated is not None
        assert updated.offset_minutes == 45
        fires = await _series_fires(factory, series_id)
        assert all(f == s - timedelta(minutes=45) for s, f in fires)
        await engine.dispose()

    async def test_weekend_anchor_normalizes_for_weekdays_series(self, tmp_path):
        engine, factory = await _db(tmp_path)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        series_id = await _seed_series(
            factory, anchor=datetime(2026, 10, 3, 12, 0, tzinfo=UTC), freq="weekdays"
        )
        await tools.find_events(telegram_id=777, now=NOW)

        saturday = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)
        updated = await tools.update_series(
            telegram_id=777, series_id=series_id, starts_at=saturday, now=NOW
        )
        assert updated is not None
        local = get_localzone()
        first = updated.next_starts_at.astimezone(local)
        assert first.strftime("%d.%m.%Y") == "12.10.2026"
        assert first.weekday() == 0
        starts = await _series_starts(factory, series_id)
        assert {s.astimezone(local).weekday() for s in starts} <= {0, 1, 2, 3, 4}
        await engine.dispose()

    async def test_foreign_series_is_not_touched(self, tmp_path):
        engine, factory = await _db(tmp_path)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        series_id = await _seed_series(factory, anchor=DAY1, freq="weekly")

        assert (
            await tools.update_series(
                telegram_id=888, series_id=series_id, title="Чужое", now=NOW
            )
            is None
        )
        series = await repo.get_series(factory, owner_telegram_id=777, series_id=series_id)
        assert series is not None and series.title == "Стендап"
        await engine.dispose()


class TestDeletedOccurrence:
    async def test_deleted_day_occurrence_is_not_regenerated(self, tmp_path):
        engine, factory = await _db(tmp_path)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        await _seed_series(factory, anchor=DAY1, freq="daily")
        found = await tools.find_events(telegram_id=777, now=NOW)
        assert len(found) > 1

        assert await tools.delete_event(telegram_id=777, event_id=found[0].event_id)
        after = await tools.find_events(telegram_id=777, now=NOW)
        assert [e.event_id for e in after] == [e.event_id for e in found[1:]]
        await engine.dispose()


class TestCancelSeries:
    async def test_cancelling_removes_future_occurrences(self, tmp_path):
        engine, factory = await _db(tmp_path)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        series_id = await _seed_series(factory, anchor=DAY1, freq="daily")
        before = await tools.find_events(telegram_id=777, now=NOW)
        assert len(before) > 1

        removed = await tools.cancel_series(telegram_id=777, series_id=series_id, now=NOW)
        assert removed == len(before)
        assert await _series_starts(factory, series_id) == []
        await engine.dispose()

    async def test_cancelled_series_is_not_materialized_again(self, tmp_path):
        """A deactivated Series does not come back to life on the next DB access."""
        engine, factory = await _db(tmp_path)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        series_id = await _seed_series(factory, anchor=DAY1, freq="daily")
        await tools.find_events(telegram_id=777, now=NOW)

        await tools.cancel_series(telegram_id=777, series_id=series_id, now=NOW)
        after = await tools.find_events(telegram_id=777, now=NOW)
        assert after == []
        await engine.dispose()

    async def test_cancelling_keeps_past_occurrences_as_history(self, tmp_path):
        engine, factory = await _db(tmp_path)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        past = NOW - timedelta(days=2)
        series_id = await _seed_series(factory, anchor=past, freq="daily")
        await tools.find_events(telegram_id=777, now=NOW)

        await tools.cancel_series(telegram_id=777, series_id=series_id, now=NOW)
        starts = await _series_starts(factory, series_id)
        assert [s for s in starts if s <= NOW] != []
        await engine.dispose()

    async def test_reminders_of_cancelled_occurrences_go_away(self, tmp_path):
        engine, factory = await _db(tmp_path)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        series_id = await _seed_series(factory, anchor=DAY1, freq="daily", offset=15)
        await tools.find_events(telegram_id=777, now=NOW)

        await tools.cancel_series(telegram_id=777, series_id=series_id, now=NOW)
        assert await _series_fires(factory, series_id) == []
        await engine.dispose()

    async def test_foreign_series_is_not_cancelled(self, tmp_path):
        engine, factory = await _db(tmp_path)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        series_id = await _seed_series(factory, anchor=DAY1)

        removed = await tools.cancel_series(telegram_id=888, series_id=series_id, now=NOW)
        assert removed == 0
        series = await repo.get_series(factory, owner_telegram_id=777, series_id=series_id)
        assert series is not None and series.active is True
        await engine.dispose()
