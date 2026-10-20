from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import select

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

NOW = datetime(2026, 10, 1, 14, 45, tzinfo=UTC)
STARTS_IN_2H = NOW + timedelta(hours=2)
DAY1 = datetime(2026, 10, 5, 12, 0, tzinfo=UTC)
DAY2 = datetime(2026, 10, 6, 12, 0, tzinfo=UTC)


class TestClampOffset:
    def test_negative_offset_dropped(self):
        """«через 10 минут» → сдвиг -10: без сдвига, fire = начало события."""
        assert _clamp_offset(-10, STARTS_IN_2H, NOW) is None

    def test_zero_offset_dropped(self):
        assert _clamp_offset(0, STARTS_IN_2H, NOW) is None

    def test_none_offset_untouched(self):
        assert _clamp_offset(None, STARTS_IN_2H, NOW) is None

    def test_offset_with_fire_in_past_dropped(self):
        """Событие через 10 минут и сдвиг 10 → fire = сейчас: напоминание сразу, отбрасываем."""
        starts = NOW + timedelta(minutes=10)
        assert _clamp_offset(10, starts, NOW) is None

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

    async def test_past_fire_offset_becomes_no_offset(self, tmp_path):
        engine, factory = await _db(tmp_path)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        made = await tools.create_event_with_reminder(
            telegram_id=777,
            title="Пельмени",
            starts_at=NOW + timedelta(minutes=10),
            reminder_offset_minutes=10,
            now=NOW,
        )
        assert made.offset_minutes == 0
        assert made.fire_at == NOW + timedelta(minutes=10)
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
        assert mentions("Встреча", "с")  # только служебные слова — не фильтр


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
        """«встречу с Андреем» среди одноимённых: различает стем «андре», не «встреч»."""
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
        """Без дня — только предстоящие: прошлое не показывается."""
        engine, factory = await _db(tmp_path)
        await _seed_event(factory, title="Прошлая", starts_at=NOW - timedelta(days=2))
        await _seed_event(factory, title="Предстоящая", starts_at=DAY1)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        found = await tools.find_events(telegram_id=777, now=NOW)
        assert [f.title for f in found] == ["Предстоящая"]
        await engine.dispose()

    async def test_past_day_still_matched_when_day_given(self, tmp_path):
        """Явный день в прошлом берётся как есть — фильтр «только предстоящие» не мешает."""
        engine, factory = await _db(tmp_path)
        past_day = NOW - timedelta(days=2)
        await _seed_event(factory, title="Вчерашняя", starts_at=past_day)
        await _seed_event(factory, title="Предстоящая", starts_at=DAY1)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        found = await tools.find_events(telegram_id=777, day=past_day, now=NOW)
        assert [f.title for f in found] == ["Вчерашняя"]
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

    async def test_offset_clamped_when_fire_lands_in_past(self, tmp_path):
        """Перенос в ближайшее будущее: сдвиг 10 минут не помещается → без сдвига."""
        engine, factory = await _db(tmp_path)
        event_id = await _seed_event(factory, title="Встреча", starts_at=DAY1, offset=10)
        tools = SqliteCalendarTools(factory, default_offset_minutes=0)
        new_starts = NOW + timedelta(minutes=5)
        updated = await tools.update_event(
            telegram_id=777, event_id=event_id, starts_at=new_starts,
            reminder_offset_minutes=10, now=NOW,
        )
        assert updated.offset_minutes == 0
        assert updated.fire_at == new_starts
        event = await repo.get_event(factory, owner_telegram_id=777, event_id=event_id)
        assert event.reminder_offset_minutes is None  # override снят
        pending = [r for r in event.reminders if r.status == STATUS_PENDING]
        assert repo.as_utc(pending[0].fire_at) == new_starts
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
