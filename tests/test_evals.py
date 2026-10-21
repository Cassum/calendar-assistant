from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from calendar_assistant.evals import (
    ActualEvent,
    Case,
    CaseFormatError,
    CountingLLM,
    Expect,
    ExpectedEvent,
    SeedEvent,
    evaluate_case,
    expected_moment,
    load_cases,
    seed_moment,
)

MSK = ZoneInfo("Europe/Moscow")
NOW = datetime(2026, 10, 9, 14, 5, tzinfo=MSK)


def _case(expect: Expect, **kwargs) -> Case:
    kwargs.setdefault("message", "Встреча завтра в 15:00")
    return Case(id=kwargs.pop("id", "c1"), expect=expect, **kwargs)


def _actual(
    title: str = "Встреча с Иваном",
    starts_local: datetime = datetime(2026, 10, 10, 15, 0, tzinfo=MSK),
    offset: int | None = None,
) -> ActualEvent:
    return ActualEvent(title=title, starts_at=starts_local.astimezone(UTC), offset_minutes=offset)


class TestExpectedMoment:
    def test_day_offset_with_time(self):
        exp = ExpectedEvent(day_offset=1, time="15:00")
        assert expected_moment(exp, NOW) == datetime(2026, 10, 10, 15, 0, tzinfo=MSK)

    def test_absolute_date(self):
        exp = ExpectedEvent(date="2026-11-05", time="14:00")
        assert expected_moment(exp, NOW) == datetime(2026, 11, 5, 14, 0, tzinfo=MSK)

    def test_rel_minutes(self):
        exp = ExpectedEvent(rel_minutes=30)
        assert expected_moment(exp, NOW) == NOW + timedelta(minutes=30)

    def test_weekday_next_occurrence(self):
        # 2026-10-09 — пятница (weekday=4); суббота (5) → 10.10
        exp = ExpectedEvent(weekday=5, time="11:00")
        assert expected_moment(exp, NOW) == datetime(2026, 10, 10, 11, 0, tzinfo=MSK)

    def test_weekday_on_day_gives_next_week(self):
        # в саму пятницу dateparser отдаёт следующую (PREFER_DATES_FROM=future) — ожидание то же
        exp = ExpectedEvent(weekday=4, time="18:00")
        assert expected_moment(exp, NOW) == datetime(2026, 10, 16, 18, 0, tzinfo=MSK)

    def test_no_date_fields_returns_none(self):
        assert expected_moment(ExpectedEvent(title="X"), NOW) is None


class TestSeedMoment:
    def test_in_minutes(self):
        seed = SeedEvent(title="X", in_minutes=90)
        assert seed_moment(seed, NOW) == NOW + timedelta(minutes=90)

    def test_day_offset_with_time(self):
        seed = SeedEvent(title="X", day_offset=1, time="15:00")
        assert seed_moment(seed, NOW) == datetime(2026, 10, 10, 15, 0, tzinfo=MSK)

    def test_weekday_next_occurrence(self):
        # 2026-10-09 — пятница (weekday=4); суббота (5) → 10.10
        seed = SeedEvent(title="X", weekday=5, time="11:00")
        assert seed_moment(seed, NOW) == datetime(2026, 10, 10, 11, 0, tzinfo=MSK)

    def test_weekday_on_day_gives_next_week(self):
        # в саму пятницу dateparser отдаёт следующую — сид должен совпадать с парсером
        seed = SeedEvent(title="X", weekday=4, time="18:00")
        assert seed_moment(seed, NOW) == datetime(2026, 10, 16, 18, 0, tzinfo=MSK)

    def test_default_is_future(self):
        seed = SeedEvent(title="X")
        assert seed_moment(seed, NOW) == NOW + timedelta(minutes=90)

    def test_absolute_naive_attaches_tz(self):
        seed = SeedEvent(title="X", starts_at=datetime(2026, 11, 1, 10, 0))
        assert seed_moment(seed, NOW) == datetime(2026, 11, 1, 10, 0, tzinfo=MSK)


class TestEvaluateCase:
    def test_create_ok(self):
        expected = ExpectedEvent(
            title="Встреча с Иваном", day_offset=1, time="15:00", no_offset=True
        )
        case = _case(
            Expect(
                node="create_event",
                events=[expected],
                reply_contains="Записал",
            )
        )
        ev = evaluate_case(
            case,
            node_actual="create_event",
            reply="Записал: «Встреча с Иваном» — 10.10.2026 15:00.",
            actual_events=[_actual(offset=0)],
            default_offset=0,
            now_local=NOW,
            duration_ms=100.0,
        )
        assert ev.ok and ev.datetime_ok and ev.slots_ok
        assert not ev.critical
        assert ev.node_ok is True

    def test_time_only_expectation_checks_hour(self):
        # назван только час, день не задан — сверяем время суток
        expected = ExpectedEvent(title="Коты", time="11:30", no_offset=True)
        case = _case(Expect(node="create_event", events=[expected]))
        ev = evaluate_case(
            case,
            node_actual="create_event",
            reply="Записал",
            actual_events=[
                _actual(title="Коты", starts_local=datetime(2026, 10, 10, 11, 30, tzinfo=MSK))
            ],
            default_offset=0,
            now_local=NOW,
            duration_ms=1.0,
        )
        assert ev.ok and ev.datetime_ok

    def test_time_only_expectation_catches_wrong_hour(self):
        expected = ExpectedEvent(title="Коты", time="11:30")
        case = _case(Expect(node="create_event", events=[expected]))
        ev = evaluate_case(
            case,
            node_actual="create_event",
            reply="Записал",
            actual_events=[
                _actual(title="Коты", starts_local=datetime(2026, 10, 10, 12, 30, tzinfo=MSK))
            ],
            default_offset=0,
            now_local=NOW,
            duration_ms=1.0,
        )
        assert ev.critical and not ev.datetime_ok

    def test_wrong_day_is_critical(self):
        expected = ExpectedEvent(day_offset=1, time="15:00")
        case = _case(Expect(node="create_event", events=[expected]))
        ev = evaluate_case(
            case,
            node_actual="create_event",
            reply="Записал",
            actual_events=[_actual(starts_local=datetime(2026, 10, 11, 15, 0, tzinfo=MSK))],
            default_offset=0,
            now_local=NOW,
            duration_ms=1.0,
        )
        assert ev.critical and not ev.datetime_ok
        assert not ev.ok

    def test_wrong_title_is_slots_not_datetime(self):
        case = _case(
            Expect(
                node="create_event",
                events=[ExpectedEvent(title="Планёрка", day_offset=1, time="15:00")],
            )
        )
        ev = evaluate_case(
            case,
            node_actual="create_event",
            reply="Записал",
            actual_events=[_actual()],  # дата верная, заголовок другой
            default_offset=0,
            now_local=NOW,
            duration_ms=1.0,
        )
        assert ev.datetime_ok and not ev.critical
        assert not ev.slots_ok

    def test_wrong_offset_is_slots(self):
        case = _case(Expect(node="create_event", events=[ExpectedEvent(offset_minutes=30)]))
        ev = evaluate_case(
            case,
            node_actual="create_event",
            reply="Записал",
            actual_events=[_actual(offset=10)],
            default_offset=0,
            now_local=NOW,
            duration_ms=1.0,
        )
        assert ev.slots_checked and not ev.slots_ok
        assert not ev.datetime_checked

    def test_rel_minutes_within_tolerance(self):
        case = _case(Expect(node="create_event", events=[ExpectedEvent(rel_minutes=30)]))
        actual = _actual(starts_local=NOW + timedelta(minutes=31))
        ev = evaluate_case(
            case,
            node_actual="create_event",
            reply="Записал",
            actual_events=[actual],
            default_offset=0,
            now_local=NOW,
            duration_ms=1.0,
        )
        assert ev.datetime_ok

    def test_delete_empty_db_ok(self):
        case = _case(
            Expect(node="delete_event", events=[], reply_contains="Отменил"),
            message="Отмени встречу",
        )
        ev = evaluate_case(
            case,
            node_actual="delete_event",
            reply="Отменил: «Встреча» — 10.10.2026 15:00.",
            actual_events=[],
            default_offset=0,
            now_local=NOW,
            duration_ms=1.0,
        )
        assert ev.ok

    def test_delete_leftovers_fail(self):
        case = _case(Expect(node="delete_event", events=[]), message="Отмени всё завтра")
        ev = evaluate_case(
            case,
            node_actual="delete_event",
            reply="Отменил 2 события",
            actual_events=[_actual()],
            default_offset=0,
            now_local=NOW,
            duration_ms=1.0,
        )
        assert not ev.slots_ok and not ev.ok

    def test_reply_template_prefix_match(self):
        expect = Expect(node="delete_event", events=[], reply_template="TEMPLATE_DELETE_CANDIDATES")
        case = _case(expect)
        ev = evaluate_case(
            case,
            node_actual="delete_event",
            reply="Нашёл несколько событий:\n1) «Встреча»",
            actual_events=[],
            default_offset=0,
            now_local=NOW,
            duration_ms=1.0,
        )
        assert ev.reply_ok is True

    def test_node_mismatch_is_informational(self):
        case = _case(Expect(node="create_event", reply_template="TEMPLATE_MISSING_DATETIME"))
        ev = evaluate_case(
            case,
            node_actual="unrecognized",
            reply="Не понял запрос. Например: «Встреча с Иваном завтра в 15:00»",
            actual_events=[],
            default_offset=0,
            now_local=NOW,
            duration_ms=1.0,
        )
        assert ev.node_ok is False
        assert ev.reply_ok is False  # реплика — жёсткая проверка
        assert not ev.ok


class _FakeInner:
    def __init__(self, *, result=None, error=None, flips_schema_flag=False):
        self._result = result if result is not None else {"title": "X"}
        self._error = error
        self._flips = flips_schema_flag
        self._schema_rejected = False

    async def complete_json(self, *, system: str, user: str, schema: dict) -> dict:
        if self._flips:
            self._schema_rejected = True
        if self._error is not None:
            raise RuntimeError(self._error)
        return self._result


class TestCountingLLM:
    async def test_ok_call_is_valid(self):
        counting = CountingLLM(_FakeInner())
        data = await counting.complete_json(system="s", user="u", schema={"name": "event_extract"})
        assert data == {"title": "X"}
        assert len(counting.calls) == 1
        assert counting.calls[0].valid
        assert counting.calls[0].schema_name == "event_extract"

    async def test_schema_fallback_is_invalid(self):
        counting = CountingLLM(_FakeInner(flips_schema_flag=True))
        await counting.complete_json(system="s", user="u", schema={"name": "event_extract"})
        assert not counting.calls[0].strict_schema
        assert not counting.calls[0].valid

    async def test_error_call_is_invalid_and_reraises(self):
        counting = CountingLLM(_FakeInner(error="boom"))
        with pytest.raises(RuntimeError, match="boom"):
            await counting.complete_json(system="s", user="u", schema={"name": "event_extract"})
        assert not counting.calls[0].ok
        assert "boom" in (counting.calls[0].error or "")


class TestLoadCases:
    def _write(self, tmp_path: Path, *lines: str) -> Path:
        p = tmp_path / "cases.jsonl"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return p

    def test_loads_valid_cases(self, tmp_path):
        p = self._write(
            tmp_path,
            '{"id": "a", "message": "привет", "expect": {"node": "unrecognized"}}',
            "",
            '{"id": "b", "messages": ["удали всё завтра", "да"],'
            ' "expect": {"node": "delete_event"}}',
        )
        cases = load_cases(p)
        assert [c.id for c in cases] == ["a", "b"]
        assert cases[1].turns() == ["удали всё завтра", "да"]

    def test_invalid_json_reports_line(self, tmp_path):
        p = self._write(tmp_path, '{"id": "a", "message": "x", "expect": {}}', "{broken")
        with pytest.raises(CaseFormatError, match=":2:"):
            load_cases(p)

    def test_message_xor_messages(self, tmp_path):
        p = self._write(tmp_path, '{"id": "a", "expect": {}}')
        with pytest.raises(CaseFormatError, match="message"):
            load_cases(p)

    def test_duplicate_id_rejected(self, tmp_path):
        line = '{"id": "a", "message": "x", "expect": {}}'
        p = self._write(tmp_path, line, line)
        with pytest.raises(CaseFormatError, match="дублируется"):
            load_cases(p)

    def test_unknown_reply_template_rejected(self, tmp_path):
        line = '{"id": "a", "message": "x", "expect": {"reply_template": "NOPE"}}'
        p = self._write(tmp_path, line)
        with pytest.raises(CaseFormatError, match="reply_template"):
            load_cases(p)

    def test_missing_file(self):
        with pytest.raises(CaseFormatError, match="не найден"):
            load_cases("no/such/file.jsonl")
