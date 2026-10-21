from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from tzlocal import get_localzone

from calendar_assistant.dates import extract_event_datetime
from calendar_assistant.series import HORIZON, expand_series, first_occurrence, parse_recurrence

MOSCOW = ZoneInfo("Europe/Moscow")
BERLIN = ZoneInfo("Europe/Berlin")


def _utc(wall: datetime, tz: ZoneInfo) -> datetime:
    return wall.replace(tzinfo=tz).astimezone(UTC)


def _local_hours(instants: list[datetime], tz: ZoneInfo) -> list[int]:
    return [w.astimezone(tz).hour for w in instants]


class TestExpandDaily:
    def test_anchor_included_and_daily_step(self):
        anchor = _utc(datetime(2026, 10, 5, 10, 0), MOSCOW)
        got = expand_series(
            anchor, "daily", 1, until=_utc(datetime(2026, 10, 8, 10, 0), MOSCOW), tz=MOSCOW
        )
        assert got == [
            _utc(datetime(2026, 10, d, 10, 0), MOSCOW) for d in (5, 6, 7, 8)
        ]

    def test_interval_widens_step(self):
        anchor = _utc(datetime(2026, 10, 5, 10, 0), MOSCOW)
        got = expand_series(
            anchor, "daily", 3, until=_utc(datetime(2026, 10, 14, 10, 0), MOSCOW), tz=MOSCOW
        )
        assert got == [
            _utc(datetime(2026, 10, d, 10, 0), MOSCOW) for d in (5, 8, 11, 14)
        ]

    def test_interval_below_one_counts_as_one(self):
        anchor = _utc(datetime(2026, 10, 5, 10, 0), MOSCOW)
        got = expand_series(
            anchor, "daily", 0, until=_utc(datetime(2026, 10, 6, 10, 0), MOSCOW), tz=MOSCOW
        )
        assert len(got) == 2

    def test_after_is_exclusive(self):
        anchor = _utc(datetime(2026, 10, 5, 10, 0), MOSCOW)
        got = expand_series(
            anchor,
            "daily",
            1,
            until=_utc(datetime(2026, 10, 7, 10, 0), MOSCOW),
            after=anchor,
            tz=MOSCOW,
        )
        assert got == [_utc(datetime(2026, 10, d, 10, 0), MOSCOW) for d in (6, 7)]

    def test_until_is_inclusive(self):
        anchor = _utc(datetime(2026, 10, 5, 10, 0), MOSCOW)
        until = _utc(datetime(2026, 10, 6, 10, 0), MOSCOW)
        got = expand_series(anchor, "daily", 1, until=until, tz=MOSCOW)
        assert got[-1] == until

    def test_until_before_anchor_is_empty(self):
        anchor = _utc(datetime(2026, 10, 5, 10, 0), MOSCOW)
        assert expand_series(
            anchor, "daily", 1, until=anchor - timedelta(days=1), tz=MOSCOW
        ) == []

    def test_naive_anchor_read_as_utc(self):
        anchor = datetime(2026, 10, 5, 7, 0)
        got = expand_series(
            anchor, "daily", 1, until=datetime(2026, 10, 5, 8, 0), tz=MOSCOW
        )
        assert got == [datetime(2026, 10, 5, 7, 0, tzinfo=UTC)]

    def test_unknown_freq_rejected(self):
        anchor = _utc(datetime(2026, 10, 5, 10, 0), MOSCOW)
        with pytest.raises(ValueError):
            expand_series(anchor, "monthly", 1, until=anchor, tz=MOSCOW)

    def test_horizon_is_four_weeks(self):
        assert HORIZON == timedelta(weeks=4)


class TestExpandWeekly:
    def test_keeps_weekday_of_anchor(self):
        anchor = _utc(datetime(2026, 10, 5, 10, 0), MOSCOW)  # понедельник
        got = expand_series(
            anchor, "weekly", 1, until=_utc(datetime(2026, 11, 2, 10, 0), MOSCOW), tz=MOSCOW
        )
        assert [w.astimezone(MOSCOW).weekday() for w in got] == [0] * 5
        assert got[1] - got[0] == timedelta(days=7)

    def test_interval_widens_to_two_weeks(self):
        anchor = _utc(datetime(2026, 10, 5, 10, 0), MOSCOW)
        got = expand_series(
            anchor, "weekly", 2, until=_utc(datetime(2026, 11, 2, 10, 0), MOSCOW), tz=MOSCOW
        )
        assert got == [
            _utc(datetime(2026, 10, 5, 10, 0), MOSCOW),
            _utc(datetime(2026, 10, 19, 10, 0), MOSCOW),
            _utc(datetime(2026, 11, 2, 10, 0), MOSCOW),
        ]


class TestExpandWeekdays:
    def test_weekend_skipped(self):
        anchor = _utc(datetime(2026, 10, 2, 10, 0), MOSCOW)  # пятница
        got = expand_series(
            anchor, "weekdays", 1, until=_utc(datetime(2026, 10, 12, 10, 0), MOSCOW), tz=MOSCOW
        )
        assert [w.astimezone(MOSCOW).weekday() for w in got] == [4, 0, 1, 2, 3, 4, 0]
        assert _local_hours(got, MOSCOW) == [10] * len(got)

    def test_weekend_anchor_starts_monday(self):
        anchor = _utc(datetime(2026, 10, 3, 10, 0), MOSCOW)  # суббота
        got = expand_series(
            anchor, "weekdays", 1, until=_utc(datetime(2026, 10, 5, 10, 0), MOSCOW), tz=MOSCOW
        )
        assert got == [_utc(datetime(2026, 10, 5, 10, 0), MOSCOW)]

    def test_interval_takes_every_second_weekday(self):
        anchor = _utc(datetime(2026, 10, 5, 10, 0), MOSCOW)  # понедельник
        got = expand_series(
            anchor, "weekdays", 2, until=_utc(datetime(2026, 10, 16, 10, 0), MOSCOW), tz=MOSCOW
        )
        assert [w.astimezone(MOSCOW).strftime("%d.%m") for w in got] == [
            "05.10",
            "07.10",
            "09.10",
            "13.10",
            "15.10",
        ]


class TestLocalFrame:
    def test_daily_keeps_local_time_across_dst(self):
        anchor = _utc(datetime(2026, 3, 27, 10, 0), BERLIN)
        got = expand_series(
            anchor, "daily", 1, until=_utc(datetime(2026, 4, 1, 10, 0), BERLIN), tz=BERLIN
        )
        assert _local_hours(got, BERLIN) == [10] * len(got)
        assert got[2] == _utc(datetime(2026, 3, 29, 10, 0), BERLIN)

    def test_midnight_occurrence_does_not_drift(self):
        """Ночные вхождения: в UTC шаг сдвинул бы время суток после перевода часов."""
        anchor = _utc(datetime(2026, 3, 27, 0, 30), BERLIN)
        got = expand_series(
            anchor, "daily", 1, until=_utc(datetime(2026, 3, 31, 0, 30), BERLIN), tz=BERLIN
        )
        assert [w.astimezone(BERLIN).strftime("%d.%m %H:%M") for w in got] == [
            "27.03 00:30",
            "28.03 00:30",
            "29.03 00:30",
            "30.03 00:30",
            "31.03 00:30",
        ]

    def test_weekly_keeps_local_time_not_utc(self):
        anchor = _utc(datetime(2026, 10, 5, 10, 0), BERLIN)
        got = expand_series(
            anchor, "weekly", 1, until=_utc(datetime(2026, 11, 2, 10, 0), BERLIN), tz=BERLIN
        )
        assert _local_hours(got, BERLIN) == [10] * len(got)


class TestParseRecurrence:
    def test_canonical_values_pass_through(self):
        assert parse_recurrence({"freq": "weekly", "interval": 1}) == ("weekly", 1)
        assert parse_recurrence({"freq": "weekdays", "interval": 2}) == ("weekdays", 2)

    def test_missing_interval_defaults_to_one(self):
        assert parse_recurrence({"freq": "daily", "interval": None}) == ("daily", 1)
        assert parse_recurrence({"freq": "daily", "interval": 0}) == ("daily", 1)
        assert parse_recurrence({"freq": "daily", "interval": True}) == ("daily", 1)

    def test_alias_and_case_normalized(self):
        assert parse_recurrence({"freq": "Weekly", "interval": None}) == ("weekly", 1)
        assert parse_recurrence({"freq": "по будням", "interval": 1}) == ("weekdays", 1)

    def test_garbage_means_no_series(self):
        assert parse_recurrence(None) is None
        assert parse_recurrence("weekly") is None
        assert parse_recurrence({}) is None
        assert parse_recurrence({"freq": None, "interval": 1}) is None
        assert parse_recurrence({"freq": "monthly", "interval": 1}) is None


class TestFirstOccurrence:
    def test_weekday_anchor_is_itself(self):
        anchor = _utc(datetime(2026, 10, 5, 10, 0), MOSCOW)  # понедельник
        assert first_occurrence(anchor, "weekly", 1, tz=MOSCOW) == anchor
        assert first_occurrence(anchor, "daily", 1, tz=MOSCOW) == anchor

    def test_weekend_anchor_jumps_to_monday_for_weekdays(self):
        anchor = _utc(datetime(2026, 10, 3, 12, 0), MOSCOW)  # суббота
        got = first_occurrence(anchor, "weekdays", 1, tz=MOSCOW)
        assert got == _utc(datetime(2026, 10, 5, 12, 0), MOSCOW)
        assert got.astimezone(MOSCOW).weekday() == 0

    def test_weekend_anchor_kept_for_daily(self):
        anchor = _utc(datetime(2026, 10, 3, 12, 0), MOSCOW)
        assert first_occurrence(anchor, "daily", 1, tz=MOSCOW) == anchor

    def test_weekend_anchor_kept_for_weekly(self):
        anchor = _utc(datetime(2026, 10, 3, 12, 0), MOSCOW)  # суббота
        assert first_occurrence(anchor, "weekly", 1, tz=MOSCOW) == anchor


class TestAnchorFromPhrase:
    """Якорь Серии берётся из даты реплики: день недели тянется в ритм."""

    def test_plural_weekday_phrase_slices_on_that_weekday(self):
        # регресс: «по понедельникам» не читался как понедельник — серия ехала по четвергам
        anchor = extract_event_datetime(
            "по понедельникам в 13:00", now=datetime(2026, 10, 21, 12, 0)
        )
        assert anchor is not None
        local = anchor.astimezone(get_localzone())
        assert local.weekday() == 0
        assert (local.hour, local.minute) == (13, 0)
        occurrences = expand_series(
            anchor, "weekly", 1, until=anchor + HORIZON, tz=get_localzone()
        )
        assert {w.astimezone(get_localzone()).weekday() for w in occurrences} == {0}

    def test_daily_phrase_anchors_daily_series(self):
        anchor = extract_event_datetime(
            "каждый день в 8:00", now=datetime(2026, 10, 21, 12, 0)
        )
        assert anchor is not None
        local = anchor.astimezone(get_localzone())
        assert (local.hour, local.minute) == (8, 0)
        assert first_occurrence(anchor, "daily", 1, tz=get_localzone()) == anchor
