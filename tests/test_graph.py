from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from tzlocal import get_localzone

from calendar_assistant.calendar_tools import (
    CreatedEvent,
    DeletedEvent,
    FoundEvent,
    SeriesRef,
    UpdatedEvent,
    UpdatedSeries,
)
from calendar_assistant.dates import (
    ParsedDateTime,
    extract_event_datetime,
)
from calendar_assistant.graph import (
    TEMPLATE_AMBIGUOUS,
    TEMPLATE_DELETE_CANDIDATES,
    TEMPLATE_DELETE_CONFIRM,
    TEMPLATE_DELETE_DECLINED,
    TEMPLATE_DELETE_ERROR,
    TEMPLATE_MISSING_DATETIME,
    TEMPLATE_NOT_FOUND,
    TEMPLATE_NOT_FOUND_READ,
    TEMPLATE_SAVE_ERROR,
    TEMPLATE_UNRECOGNIZED,
    TEMPLATE_UPDATE_ERROR,
    TEMPLATE_UPDATE_UNCLEAR,
    build_graph,
)
from calendar_assistant.graph.nodes import (
    _fmt_local,
    _keep_time_of_day,
    _reference,
    _series_pattern,
)
from calendar_assistant.router import (
    NODE_CREATE_EVENT,
    NODE_DELETE_EVENT,
    NODE_READ_EVENTS,
    NODE_UNRECOGNIZED,
    NODE_UPDATE_EVENT,
    Route,
)

EXAMPLE = "Встреча с Иваном завтра в 15:00, напомни за полчаса"

FOUND_ONE = FoundEvent(
    event_id=1,
    title="Встреча с Иваном",
    starts_at=datetime(2026, 10, 5, 12, 0, tzinfo=UTC),
    reminder_offset_minutes=30,
)
FOUND_TWO = FoundEvent(
    event_id=2,
    title="Встреча с Петей",
    starts_at=datetime(2026, 10, 6, 9, 0, tzinfo=UTC),
    reminder_offset_minutes=None,
)
SERIES_WEEKLY = SeriesRef(series_id=7, freq="weekly", interval=1)
FOUND_SERIES = [
    FoundEvent(
        event_id=11,
        title="Стендап",
        starts_at=datetime(2026, 10, 5, 12, 0, tzinfo=UTC),
        reminder_offset_minutes=15,
        series=SERIES_WEEKLY,
    ),
    FoundEvent(
        event_id=12,
        title="Стендап",
        starts_at=datetime(2026, 10, 12, 12, 0, tzinfo=UTC),
        reminder_offset_minutes=15,
        series=SERIES_WEEKLY,
    ),
    FOUND_ONE,
]
UPDATE_FIELDS = {
    "reference": "встреча",
    "new_title": None,
    "reminder_offset_minutes": None,
}


class FakeRouter:
    def __init__(self, route: Route):
        self._route = route
        self.messages: list[str] = []

    async def route(self, message: str) -> Route:
        self.messages.append(message)
        return self._route


class FakeLlm:
    """Only complete_json: if a respond node asks for text, it will fail with AttributeError."""

    def __init__(self, *, fields=None, json_error=False):
        self._fields = fields if fields is not None else {
            "title": "Встреча с Иваном",
            "reminder_offset_minutes": 30,
        }
        self._json_error = json_error

    async def complete_json(self, *, system: str, user: str, schema: dict) -> dict:
        if self._json_error:
            raise RuntimeError("json boom")
        return self._fields


class FakeTools:
    def __init__(self, *, fail=False, found=None):
        self.calls: list[dict] = []
        self.find_calls: list[dict] = []
        self.update_calls: list[dict] = []
        self.series_update_calls: list[dict] = []
        self.delete_calls: list[dict] = []
        self.cancel_calls: list[dict] = []
        self._fail = fail
        self._found = found

    async def create_event_with_reminder(
        self, *, telegram_id: int, title: str, starts_at, reminder_offset_minutes,
        recurrence=None,
    ) -> CreatedEvent:
        self.calls.append(
            {
                "telegram_id": telegram_id,
                "title": title,
                "starts_at": starts_at,
                "reminder_offset_minutes": reminder_offset_minutes,
                "recurrence": recurrence,
            }
        )
        if self._fail:
            raise RuntimeError("db boom")
        offset = 0 if reminder_offset_minutes is None else reminder_offset_minutes
        stored = title.strip() or "Встреча"
        return CreatedEvent(
            event_id=1,
            reminder_id=2,
            fire_at=starts_at - timedelta(minutes=offset),
            offset_minutes=offset,
            title=stored,
            starts_at=starts_at,
        )

    async def find_events(self, *, telegram_id: int, day=None, reference=None):
        self.find_calls.append(
            {"telegram_id": telegram_id, "day": day, "reference": reference}
        )
        if self._found is None:
            return [FOUND_ONE]
        return list(self._found)

    async def update_event(
        self, *, telegram_id: int, event_id: int, starts_at=None, title=None,
        reminder_offset_minutes=None, now=None,
    ) -> UpdatedEvent | None:
        self.update_calls.append(
            {
                "telegram_id": telegram_id,
                "event_id": event_id,
                "starts_at": starts_at,
                "title": title,
                "reminder_offset_minutes": reminder_offset_minutes,
            }
        )
        if self._fail:
            raise RuntimeError("db boom")
        starts = starts_at if starts_at is not None else FOUND_ONE.starts_at
        offset = 0 if reminder_offset_minutes is None else reminder_offset_minutes
        return UpdatedEvent(
            event_id=event_id,
            title=title or FOUND_ONE.title,
            starts_at=starts,
            offset_minutes=offset,
            fire_at=starts - timedelta(minutes=offset),
        )

    async def update_series(
        self, *, telegram_id: int, series_id: int, starts_at=None, title=None,
        reminder_offset_minutes=None, now=None,
    ) -> UpdatedSeries | None:
        self.series_update_calls.append(
            {
                "telegram_id": telegram_id,
                "series_id": series_id,
                "starts_at": starts_at,
                "title": title,
                "reminder_offset_minutes": reminder_offset_minutes,
            }
        )
        if self._fail:
            raise RuntimeError("db boom")
        starts = starts_at if starts_at is not None else FOUND_SERIES[0].starts_at
        offset = 0 if reminder_offset_minutes is None else reminder_offset_minutes
        return UpdatedSeries(
            series_id=series_id,
            title=title or FOUND_SERIES[0].title,
            offset_minutes=offset,
            next_starts_at=starts,
            next_fire_at=starts - timedelta(minutes=offset),
        )

    async def delete_event(self, *, telegram_id: int, event_id: int) -> DeletedEvent | None:
        self.delete_calls.append({"telegram_id": telegram_id, "event_id": event_id})
        if self._fail:
            raise RuntimeError("db boom")
        return DeletedEvent(
            event_id=event_id, title=FOUND_ONE.title, starts_at=FOUND_ONE.starts_at
        )

    async def cancel_series(self, *, telegram_id: int, series_id: int, now=None) -> int:
        self.cancel_calls.append(
            {"telegram_id": telegram_id, "series_id": series_id}
        )
        if self._fail:
            raise RuntimeError("db boom")
        return 2


class FakeDateParser:
    """Date parsing from a pre-set moment — instead of parsing the text."""

    def __init__(self, dt=None):
        self._dt = dt

    async def parse(self, message: str, now=None) -> ParsedDateTime:
        return ParsedDateTime(self._dt, self._dt is not None)


def _route(node: str, confidence: float | None = None) -> Route:
    return Route(node, confidence, "fake", "llm")


def _graph(route, llm=None, tools=None, threshold=0.5, router=None, date_parser=None):
    return build_graph(
        router=router or FakeRouter(route),
        llm=llm or FakeLlm(),
        tools=tools or FakeTools(),
        threshold=threshold,
        layer_name="llm",
        date_parser=date_parser,
    )


async def test_happy_path_creates_event_and_template_reply():
    graph = _graph(_route(NODE_CREATE_EVENT))
    result = await graph.ainvoke({"message": EXAMPLE, "chat_id": 42})
    assert result["reply"].startswith("Записал: «Встреча с Иваном» —")
    assert "Напомню за 30 минут" in result["reply"]
    assert result["title"] == "Встреча с Иваном"
    assert result["event_id"] == 1
    assert result["fire_at"] == result["starts_at"] - timedelta(minutes=30)
    assert result["reminder_offset_minutes"] == 30
    assert result["starts_at"].astimezone(get_localzone()).hour == 15


async def test_happy_path_passes_chat_id_to_tools():
    tools = FakeTools()
    graph = _graph(_route(NODE_CREATE_EVENT), tools=tools)
    await graph.ainvoke({"message": EXAMPLE, "chat_id": 42})
    assert tools.calls[0]["telegram_id"] == 42
    assert tools.calls[0]["reminder_offset_minutes"] == 30


async def test_missing_datetime_gets_template():
    tools = FakeTools()
    graph = _graph(_route(NODE_CREATE_EVENT), tools=tools)
    result = await graph.ainvoke({"message": "привет как дела", "chat_id": 1})
    assert result["reply"] == TEMPLATE_MISSING_DATETIME
    assert tools.calls == []


async def test_unrecognized_gets_template():
    graph = _graph(_route(NODE_UNRECOGNIZED))
    result = await graph.ainvoke(
        {"message": "что такое второе начало термодинамики?", "chat_id": 1}
    )
    assert result["reply"] == TEMPLATE_UNRECOGNIZED


async def test_low_confidence_routed_to_unrecognized():
    graph = _graph(_route(NODE_CREATE_EVENT, confidence=0.3), threshold=0.5)
    result = await graph.ainvoke({"message": EXAMPLE, "chat_id": 1})
    assert result["reply"] == TEMPLATE_UNRECOGNIZED
    assert result["confidence"] == 0.3


async def test_extract_llm_error_still_creates_event():
    graph = _graph(_route(NODE_CREATE_EVENT), llm=FakeLlm(json_error=True))
    result = await graph.ainvoke({"message": EXAMPLE, "chat_id": 1})
    assert result["title"] == "Встреча"
    assert result["event_id"] == 1
    assert result["reply"].startswith("Записал: «Встреча»")


async def test_respond_is_template_without_llm_call():
    """respond does not call the LLM: FakeLlm has no complete_text — a call would fail with
    AttributeError."""
    graph = _graph(_route(NODE_CREATE_EVENT))
    result = await graph.ainvoke({"message": EXAMPLE, "chat_id": 1})
    starts_local = _fmt_local(result["starts_at"])
    fire_local = _fmt_local(result["fire_at"])
    assert result["reply"] == (
        f"Записал: «Встреча с Иваном» — {starts_local}. "
        f"Напомню за 30 минут ({fire_local})."
    )


async def test_save_error_gets_template():
    graph = _graph(_route(NODE_CREATE_EVENT), tools=FakeTools(fail=True))
    result = await graph.ainvoke({"message": EXAMPLE, "chat_id": 1})
    assert result["reply"] == TEMPLATE_SAVE_ERROR


def _recurrence_fields(freq, interval=1, title="Стендап"):
    return {
        "title": title,
        "reminder_offset_minutes": None,
        "recurrence": {"freq": freq, "interval": interval},
    }


async def test_create_passes_recurrence_to_tools():
    tools = FakeTools()
    graph = _graph(
        _route(NODE_CREATE_EVENT), llm=FakeLlm(fields=_recurrence_fields("weekly")),
        tools=tools,
    )
    await graph.ainvoke({"message": "стендап каждый понедельник в 10:00", "chat_id": 42})
    assert tools.calls[0]["recurrence"] == ("weekly", 1)


async def test_create_without_recurrence_passes_none():
    tools = FakeTools()
    graph = _graph(_route(NODE_CREATE_EVENT), tools=tools)
    await graph.ainvoke({"message": EXAMPLE, "chat_id": 42})
    assert tools.calls[0]["recurrence"] is None


async def test_unknown_freq_creates_single_event():
    tools = FakeTools()
    graph = _graph(
        _route(NODE_CREATE_EVENT),
        llm=FakeLlm(fields=_recurrence_fields("monthly")),
        tools=tools,
    )
    await graph.ainvoke({"message": "встреча в первый понедельник месяца", "chat_id": 42})
    assert tools.calls[0]["recurrence"] is None


async def test_weekend_anchor_shows_first_occurrence():
    """\"On weekdays\" with a Saturday anchor: Monday in both the reply and the tool."""
    saturday = datetime(2026, 10, 3, 12, 0, tzinfo=UTC)
    tools = FakeTools()
    graph = _graph(
        _route(NODE_CREATE_EVENT),
        llm=FakeLlm(fields=_recurrence_fields("weekdays")),
        tools=tools,
        date_parser=FakeDateParser(saturday),
    )
    result = await graph.ainvoke({"message": "поставь по будням в 10:00", "chat_id": 42})
    passed = tools.calls[0]["starts_at"]
    assert passed.astimezone(get_localzone()).weekday() == 0
    assert result["starts_at"] == passed
    assert result["reply"].startswith("Записал: «Стендап» — по будням в")
    assert "(след. 05.10)" in result["reply"]
    assert "03.10" not in result["reply"]


async def test_create_series_reply_shows_weekly_rhythm():
    """The reply to creating a Series uses the rhythm as in a Read, not the date of one
    Occurrence."""
    graph = _graph(
        _route(NODE_CREATE_EVENT),
        llm=FakeLlm(fields=_recurrence_fields("weekly")),
        tools=FakeTools(),
    )
    result = await graph.ainvoke({"message": "стендап каждый понедельник в 10:00", "chat_id": 42})
    assert result["reply"].startswith("Записал: «Стендап» — каждый понедельник в")
    assert "(след." in result["reply"]


async def test_create_single_event_reply_keeps_date_format():
    graph = _graph(_route(NODE_CREATE_EVENT))
    result = await graph.ainvoke({"message": EXAMPLE, "chat_id": 42})
    assert "каждый" not in result["reply"]
    assert "след." not in result["reply"]


async def test_read_single_event_listed():
    graph = _graph(_route(NODE_READ_EVENTS))
    result = await graph.ainvoke({"message": "что у меня завтра", "chat_id": 42})
    assert result["reply"].startswith("Одно событие:")
    assert "«Встреча с Иваном»" in result["reply"]
    assert "напоминание за 30 мин" in result["reply"]


async def test_read_no_candidates_not_found():
    graph = _graph(_route(NODE_READ_EVENTS), tools=FakeTools(found=[]))
    result = await graph.ainvoke({"message": "что у меня в пятницу", "chat_id": 42})
    assert result["reply"] == TEMPLATE_NOT_FOUND_READ


async def test_read_many_candidates_numbered():
    graph = _graph(_route(NODE_READ_EVENTS), tools=FakeTools(found=[FOUND_ONE, FOUND_TWO]))
    result = await graph.ainvoke({"message": "покажи встречи", "chat_id": 42})
    assert result["reply"].startswith("Что нашёл:")
    assert "1) «Встреча с Иваном»" in result["reply"]
    assert "2) «Встреча с Петей»" in result["reply"]


async def test_read_groups_series_occurrences_into_one_line():
    """Without a day, a Series is one line: rhythm and next Occurrence, no duplicates."""
    graph = _graph(_route(NODE_READ_EVENTS), tools=FakeTools(found=FOUND_SERIES))
    result = await graph.ainvoke({"message": "что у меня", "chat_id": 42})
    local = FOUND_SERIES[0].starts_at.astimezone(get_localzone())
    line = (
        f"1) «Стендап» — каждый понедельник в {local.strftime('%H:%M')} "
        f"(след. {local.strftime('%d.%m')}), напоминание за 15 мин"
    )
    assert line in result["reply"]
    assert "2) «Встреча с Иваном»" in result["reply"]
    assert result["reply"].count("\n") == 2


async def test_read_with_day_keeps_occurrences_separate():
    """An explicit day — ordinary lines with a date: "next" has nothing to do here."""
    graph = _graph(_route(NODE_READ_EVENTS), tools=FakeTools(found=FOUND_SERIES))
    result = await graph.ainvoke({"message": "покажи 05.10.2026", "chat_id": 42})
    assert "каждый понедельник" not in result["reply"]
    assert result["reply"].count("\n") == 3
    assert "05.10" in result["reply"]
    assert "12.10" in result["reply"]


class TestSeriesPattern:
    MONDAY = datetime(2026, 10, 5, 12, 0, tzinfo=UTC)

    def test_weekly_uses_russian_case_agreement(self):
        phrases = (
            "каждый понедельник",
            "каждый вторник",
            "каждую среду",
            "каждый четверг",
            "каждую пятницу",
            "каждую субботу",
            "каждое воскресенье",
        )
        ref = SeriesRef(series_id=1, freq="weekly", interval=1)
        for i, phrase in enumerate(phrases):
            day = self.MONDAY + timedelta(days=i)
            assert _series_pattern(ref, day) == phrase

    def test_daily_phrases(self):
        assert (
            _series_pattern(SeriesRef(1, "daily", 1), self.MONDAY) == "каждый день"
        )
        assert _series_pattern(SeriesRef(1, "daily", 2), self.MONDAY) == "раз в 2 дня"
        assert _series_pattern(SeriesRef(1, "daily", 5), self.MONDAY) == "раз в 5 дней"

    def test_weekdays_phrase(self):
        assert _series_pattern(SeriesRef(1, "weekdays", 1), self.MONDAY) == "по будням"
        assert (
            _series_pattern(SeriesRef(1, "weekdays", 2), self.MONDAY)
            == "по будням раз в 2 дня"
        )

    def test_weekly_with_interval_keeps_weekday(self):
        assert (
            _series_pattern(SeriesRef(1, "weekly", 2), self.MONDAY)
            == "каждые 2 недели по понедельникам"
        )
        assert (
            _series_pattern(SeriesRef(1, "weekly", 5), self.MONDAY)
            == "каждые 5 недель по понедельникам"
        )


async def test_read_passes_day_and_reference_to_tools():
    llm = FakeLlm(fields={"reference": "стоматолог"})
    tools = FakeTools()
    graph = _graph(_route(NODE_READ_EVENTS), llm=llm, tools=tools)
    await graph.ainvoke({"message": "что у меня завтра", "chat_id": 42})
    call = tools.find_calls[0]
    assert call["telegram_id"] == 42
    assert call["day"] is not None
    assert call["reference"] == "стоматолог"


class TestReferenceGuard:
    """A date and time are not an event mention: asking \"what about 22.10?\" is not a
    reference to \"22.10\"."""

    def test_numeric_date_is_not_a_reference(self):
        assert _reference({"reference": "22.10"}) is None

    def test_date_with_year_is_not_a_reference(self):
        assert _reference({"reference": "05.10.2026"}) is None

    def test_word_day_is_not_a_reference(self):
        assert _reference({"reference": "завтра"}) is None

    def test_clock_is_not_a_reference(self):
        assert _reference({"reference": "в 15:00"}) is None

    def test_empty_reference(self):
        assert _reference({"reference": None}) is None
        assert _reference({}) is None

    def test_event_name_is_a_reference(self):
        assert _reference({"reference": "встреча с Иваном"}) == "встреча с Иваном"

    async def test_read_by_numeric_date_ignores_reference(self):
        llm = FakeLlm(fields={"reference": "22.10"})
        tools = FakeTools()
        graph = _graph(_route(NODE_READ_EVENTS), llm=llm, tools=tools)
        await graph.ainvoke({"message": "что 22.10?", "chat_id": 42})
        assert tools.find_calls[0]["reference"] is None


class RecordingLlm(FakeLlm):
    """Records what was sent to the LLM: the greeting must be stripped."""

    def __init__(self, *, fields=None):
        super().__init__(fields=fields)
        self.users: list[str] = []

    async def complete_json(self, *, system: str, user: str, schema: dict) -> dict:
        self.users.append(user)
        return await super().complete_json(system=system, user=user, schema=schema)


class TestExtractionCleanup:
    """The greeting is not part of the title; the code parses the reminder offset."""

    async def test_greeting_is_cut_before_extraction(self):
        llm = RecordingLlm(fields={"title": "Созвон", "reminder_offset_minutes": None})
        tools = FakeTools()
        graph = _graph(_route(NODE_CREATE_EVENT), llm=llm, tools=tools)
        await graph.ainvoke(
            {"message": "Добрый день, запланируй завтра в 15:00 созвон", "chat_id": 42}
        )
        assert llm.users[0] == "запланируй завтра в 15:00 созвон"

    async def test_code_offset_beats_llm_units(self):
        llm = FakeLlm(fields={"title": "Обед", "reminder_offset_minutes": 120})
        tools = FakeTools()
        graph = _graph(_route(NODE_CREATE_EVENT), llm=llm, tools=tools)
        await graph.ainvoke(
            {"message": "Завтра в 12:00 обед, напомни за 12 часов", "chat_id": 42}
        )
        assert tools.calls[0]["reminder_offset_minutes"] == 720

    async def test_duration_phrase_is_not_a_shift(self):
        llm = FakeLlm(fields={"title": "Кофе", "reminder_offset_minutes": 30})
        tools = FakeTools()
        graph = _graph(_route(NODE_CREATE_EVENT), llm=llm, tools=tools)
        await graph.ainvoke({"message": "Через 30 минут кофе с коллегой", "chat_id": 42})
        assert tools.calls[0]["reminder_offset_minutes"] is None


async def test_update_moves_event_and_keeps_time_without_explicit_time():
    """\"for tomorrow\" without a time — the time of day stays the same (in the local frame)."""
    tomorrow = datetime(2026, 10, 26, 12, 0, tzinfo=UTC)
    llm = FakeLlm(fields=UPDATE_FIELDS)
    tools = FakeTools()
    graph = _graph(
        _route(NODE_UPDATE_EVENT),
        llm=llm,
        tools=tools,
        date_parser=FakeDateParser(tomorrow),
    )
    message = "перенести встречу на завтра"
    result = await graph.ainvoke({"message": message, "chat_id": 42})
    call = tools.update_calls[0]
    assert call["event_id"] == FOUND_ONE.event_id
    got = call["starts_at"].astimezone(get_localzone())
    prev_local = FOUND_ONE.starts_at.astimezone(get_localzone())
    tomorrow_local = tomorrow.astimezone(get_localzone())
    assert got.date() == tomorrow_local.date()
    assert (got.hour, got.minute) == (prev_local.hour, prev_local.minute)
    assert result["reply"].startswith("Изменил: «Встреча с Иваном»")


async def test_update_uses_explicit_time_from_message():
    llm = FakeLlm(fields=UPDATE_FIELDS)
    tools = FakeTools()
    graph = _graph(_route(NODE_UPDATE_EVENT), llm=llm, tools=tools)
    message = "перенести встречу на завтра в 16:00"
    await graph.ainvoke({"message": message, "chat_id": 42})
    assert tools.update_calls[0]["starts_at"] == extract_event_datetime(message)


async def test_update_title_only_without_date():
    llm = FakeLlm(fields={"reference": "встреча", "new_title": "Планёрка",
                          "reminder_offset_minutes": None})
    tools = FakeTools()
    graph = _graph(_route(NODE_UPDATE_EVENT), llm=llm, tools=tools)
    result = await graph.ainvoke({"message": "переименуй встречу", "chat_id": 42})
    call = tools.update_calls[0]
    assert call["title"] == "Планёрка"
    assert call["starts_at"] is None
    assert result["reply"].startswith("Изменил: «Планёрка»")


async def test_update_nothing_to_change_template():
    llm = FakeLlm(fields={"reference": "встреча", "new_title": None,
                          "reminder_offset_minutes": None})
    tools = FakeTools()
    graph = _graph(_route(NODE_UPDATE_EVENT), llm=llm, tools=tools)
    result = await graph.ainvoke({"message": "перенести встречу", "chat_id": 42})
    assert result["reply"] == TEMPLATE_UPDATE_UNCLEAR
    assert tools.update_calls == []


async def test_update_ambiguous_lists_candidates():
    llm = FakeLlm(fields=UPDATE_FIELDS)
    tools = FakeTools(found=[FOUND_ONE, FOUND_TWO])
    graph = _graph(_route(NODE_UPDATE_EVENT), llm=llm, tools=tools)
    result = await graph.ainvoke({"message": "перенести встречу на завтра", "chat_id": 42})
    assert result["reply"].startswith(TEMPLATE_AMBIGUOUS)
    assert "1) «Встреча с Иваном»" in result["reply"]
    assert "2) «Встреча с Петей»" in result["reply"]
    assert tools.update_calls == []


async def test_update_no_candidates_not_found():
    llm = FakeLlm(fields=UPDATE_FIELDS)
    tools = FakeTools(found=[])
    graph = _graph(_route(NODE_UPDATE_EVENT), llm=llm, tools=tools)
    result = await graph.ainvoke({"message": "перенести встречу на завтра", "chat_id": 42})
    assert result["reply"] == TEMPLATE_NOT_FOUND
    assert tools.update_calls == []


async def test_update_save_error_template():
    llm = FakeLlm(fields=UPDATE_FIELDS)
    graph = _graph(_route(NODE_UPDATE_EVENT), llm=llm, tools=FakeTools(fail=True))
    result = await graph.ainvoke({"message": "перенести встречу на завтра", "chat_id": 42})
    assert result["reply"] == TEMPLATE_UPDATE_ERROR


class TestUpdateSeries:
    async def test_date_move_shifts_whole_series(self):
        llm = FakeLlm(fields=UPDATE_FIELDS)
        tools = FakeTools(found=FOUND_SERIES[:2])
        graph = _graph(_route(NODE_UPDATE_EVENT), llm=llm, tools=tools)
        message = "перенести стендап на пятницу"
        result = await graph.ainvoke({"message": message, "chat_id": 42})
        assert tools.update_calls == []
        call = tools.series_update_calls[0]
        assert call["series_id"] == SERIES_WEEKLY.series_id
        local = get_localzone()
        moved = call["starts_at"].astimezone(local)
        prev_local = FOUND_SERIES[0].starts_at.astimezone(local)
        assert moved.weekday() == 4
        assert moved.hour == prev_local.hour
        assert result["reply"].startswith("Изменил повторяющееся событие: «Стендап»")
        assert "след." in result["reply"]

    async def test_single_occurrence_still_edits_the_series(self):
        """A single Occurrence Candidate is no reason to edit the events row."""
        llm = FakeLlm(fields=UPDATE_FIELDS)
        tools = FakeTools(found=[FOUND_SERIES[0]])
        graph = _graph(_route(NODE_UPDATE_EVENT), llm=llm, tools=tools)
        result = await graph.ainvoke(
            {"message": "перенести стендап на завтра", "chat_id": 42}
        )
        assert tools.update_calls == []
        assert len(tools.series_update_calls) == 1
        assert tools.series_update_calls[0]["series_id"] == SERIES_WEEKLY.series_id
        assert result["reply"].startswith("Изменил повторяющееся событие:")

    async def test_time_only_edit_keeps_weekday(self):
        """\"change the time to 14:30\" without a day — the Series keeps its weekday."""
        llm = FakeLlm(fields=UPDATE_FIELDS)
        tools = FakeTools(found=FOUND_SERIES[:2])
        graph = _graph(_route(NODE_UPDATE_EVENT), llm=llm, tools=tools)
        result = await graph.ainvoke({"message": "измени время на 14:30", "chat_id": 42})
        call = tools.series_update_calls[0]
        moved = call["starts_at"].astimezone(get_localzone())
        assert moved.weekday() == 0
        assert (moved.hour, moved.minute) == (14, 30)
        assert "каждый понедельник в 14:30" in result["reply"]

    async def test_title_only_edit_keeps_dates(self):
        llm = FakeLlm(fields={"reference": "стендап", "new_title": "Дейли",
                              "reminder_offset_minutes": None})
        tools = FakeTools(found=FOUND_SERIES[:2])
        graph = _graph(_route(NODE_UPDATE_EVENT), llm=llm, tools=tools)
        result = await graph.ainvoke({"message": "переименуй стендап", "chat_id": 42})
        call = tools.series_update_calls[0]
        assert call["title"] == "Дейли"
        assert call["starts_at"] is None
        assert result["reply"].startswith("Изменил повторяющееся событие: «Дейли»")

    async def test_mixed_candidates_still_ask(self):
        llm = FakeLlm(fields=UPDATE_FIELDS)
        tools = FakeTools(found=FOUND_SERIES)
        graph = _graph(_route(NODE_UPDATE_EVENT), llm=llm, tools=tools)
        result = await graph.ainvoke(
            {"message": "перенести стендап на пятницу", "chat_id": 42}
        )
        assert result["reply"].startswith(TEMPLATE_AMBIGUOUS)
        assert "1) «Стендап» — каждый понедельник" in result["reply"]
        assert "2) «Встреча с Иваном» — 05.10 15:00" in result["reply"]
        assert tools.update_calls == [] and tools.series_update_calls == []

    async def test_nothing_to_change_template(self):
        llm = FakeLlm(fields={"reference": "стендап", "new_title": None,
                              "reminder_offset_minutes": None})
        tools = FakeTools(found=FOUND_SERIES[:2])
        graph = _graph(_route(NODE_UPDATE_EVENT), llm=llm, tools=tools)
        result = await graph.ainvoke({"message": "перенести стендап", "chat_id": 42})
        assert result["reply"] == TEMPLATE_UPDATE_UNCLEAR
        assert tools.series_update_calls == []

    async def test_save_error_template(self):
        llm = FakeLlm(fields=UPDATE_FIELDS)
        tools = FakeTools(fail=True, found=FOUND_SERIES[:2])
        graph = _graph(_route(NODE_UPDATE_EVENT), llm=llm, tools=tools)
        result = await graph.ainvoke(
            {"message": "перенести стендап на пятницу", "chat_id": 42}
        )
        assert result["reply"] == TEMPLATE_UPDATE_ERROR


class TestKeepTimeOfDay:
    """Night seeds: previously the clock time was copied in UTC and shifted the day by ±1."""

    @pytest.fixture(autouse=True)
    def _moscow(self, monkeypatch):
        import calendar_assistant.graph.nodes as nodes_mod

        monkeypatch.setattr(nodes_mod, "get_localzone", lambda: ZoneInfo("Europe/Moscow"))

    def test_night_event_keeps_day_and_time(self):
        moscow = ZoneInfo("Europe/Moscow")
        previous = datetime(2026, 10, 12, 1, 35, tzinfo=moscow).astimezone(UTC)
        new_dt = datetime(2026, 10, 13, 23, 35, tzinfo=moscow).astimezone(UTC)
        kept = _keep_time_of_day(new_dt, previous)
        assert kept == datetime(2026, 10, 13, 1, 35, tzinfo=moscow).astimezone(UTC)

    def test_night_event_backward_keeps_day(self):
        moscow = ZoneInfo("Europe/Moscow")
        previous = datetime(2026, 10, 12, 3, 35, tzinfo=moscow).astimezone(UTC)
        new_dt = datetime(2026, 10, 14, 0, 0, tzinfo=moscow).astimezone(UTC)
        kept = _keep_time_of_day(new_dt, previous)
        assert kept == datetime(2026, 10, 14, 3, 35, tzinfo=moscow).astimezone(UTC)

    def test_daytime_event_kept(self):
        moscow = ZoneInfo("Europe/Moscow")
        previous = datetime(2026, 10, 12, 19, 0, tzinfo=moscow).astimezone(UTC)
        new_dt = datetime(2026, 10, 13, 23, 35, tzinfo=moscow).astimezone(UTC)
        kept = _keep_time_of_day(new_dt, previous)
        assert kept == datetime(2026, 10, 13, 19, 0, tzinfo=moscow).astimezone(UTC)

    def test_result_is_aware_utc(self):
        moscow = ZoneInfo("Europe/Moscow")
        previous = datetime(2026, 10, 12, 1, 35, tzinfo=moscow).astimezone(UTC)
        new_dt = datetime(2026, 10, 13, 12, 0, tzinfo=moscow).astimezone(UTC)
        kept = _keep_time_of_day(new_dt, previous)
        assert kept.tzinfo is not None
        assert kept.utcoffset() == timedelta(0)


async def test_delete_happy_path():
    tools = FakeTools()
    graph = _graph(_route(NODE_DELETE_EVENT), tools=tools)
    result = await graph.ainvoke({"message": "отмени встречу", "chat_id": 42})
    local = _fmt_local(FOUND_ONE.starts_at)
    assert result["reply"] == f"Отменил: «Встреча с Иваном» — {local}."
    assert tools.delete_calls == [{"telegram_id": 42, "event_id": FOUND_ONE.event_id}]


async def test_delete_passes_day_filter():
    tools = FakeTools()
    graph = _graph(_route(NODE_DELETE_EVENT), tools=tools)
    await graph.ainvoke({"message": "отмени всё завтра", "chat_id": 42})
    assert tools.find_calls[0]["day"] is not None


async def test_delete_asks_confirmation_for_selection():
    tools = FakeTools(found=[FOUND_ONE, FOUND_TWO])
    graph = _graph(_route(NODE_DELETE_EVENT), tools=tools)
    result = await graph.ainvoke({"message": "удали все события", "chat_id": 42})
    assert result["reply"].startswith(TEMPLATE_DELETE_CANDIDATES)
    assert "1) «Встреча с Иваном»" in result["reply"]
    assert "2) «Встреча с Петей»" in result["reply"]
    assert result["reply"].endswith(TEMPLATE_DELETE_CONFIRM)
    assert tools.delete_calls == []


async def test_delete_confirmed_deletes_whole_selection():
    tools = FakeTools(found=[FOUND_ONE, FOUND_TWO])
    router = FakeRouter(_route(NODE_DELETE_EVENT))
    graph = _graph(_route(NODE_DELETE_EVENT), tools=tools, router=router)
    await graph.ainvoke({"message": "удали все события", "chat_id": 42})
    result = await graph.ainvoke({"message": "Да!", "chat_id": 42})
    assert router.messages == ["удали все события"]
    assert tools.delete_calls == [
        {"telegram_id": 42, "event_id": FOUND_ONE.event_id},
        {"telegram_id": 42, "event_id": FOUND_TWO.event_id},
    ]
    assert result["reply"].startswith("Отменил 2 события:")


async def test_delete_declined_keeps_selection():
    tools = FakeTools(found=[FOUND_ONE, FOUND_TWO])
    graph = _graph(_route(NODE_DELETE_EVENT), tools=tools)
    await graph.ainvoke({"message": "удали все события", "chat_id": 42})
    result = await graph.ainvoke({"message": "Нет!", "chat_id": 42})
    assert result["reply"] == TEMPLATE_DELETE_DECLINED
    assert tools.delete_calls == []


async def test_delete_pending_dropped_on_unrelated_message():
    tools = FakeTools(found=[FOUND_ONE, FOUND_TWO])
    router = FakeRouter(_route(NODE_DELETE_EVENT))
    graph = _graph(_route(NODE_DELETE_EVENT), tools=tools, router=router)
    await graph.ainvoke({"message": "удали все события", "chat_id": 42})
    await graph.ainvoke({"message": "да и вообще-то привет", "chat_id": 42})
    assert router.messages == ["удали все события", "да и вообще-то привет"]
    assert tools.delete_calls == []


async def test_delete_confirmation_is_per_chat():
    tools = FakeTools(found=[FOUND_ONE, FOUND_TWO])
    router = FakeRouter(_route(NODE_DELETE_EVENT))
    graph = _graph(_route(NODE_DELETE_EVENT), tools=tools, router=router)
    await graph.ainvoke({"message": "удали все события", "chat_id": 42})
    await graph.ainvoke({"message": "да", "chat_id": 7})
    assert router.messages == ["удали все события", "да"]
    assert tools.delete_calls == []


async def test_delete_no_candidates_not_found():
    graph = _graph(_route(NODE_DELETE_EVENT), tools=FakeTools(found=[]))
    result = await graph.ainvoke({"message": "отмени встречу", "chat_id": 42})
    assert result["reply"] == TEMPLATE_NOT_FOUND


async def test_delete_save_error_template():
    graph = _graph(_route(NODE_DELETE_EVENT), tools=FakeTools(fail=True))
    result = await graph.ainvoke({"message": "отмени встречу", "chat_id": 42})
    assert result["reply"] == TEMPLATE_DELETE_ERROR


class TestDeleteSeries:
    async def test_one_series_many_occurrences_deletes_without_confirmation(self):
        """Occurrences of one Series are one Candidate: we do not ask for confirmation."""
        tools = FakeTools(found=FOUND_SERIES[:2])
        graph = _graph(_route(NODE_DELETE_EVENT), tools=tools)
        result = await graph.ainvoke({"message": "отмени стендап", "chat_id": 42})
        assert TEMPLATE_DELETE_CANDIDATES not in result["reply"]
        assert tools.cancel_calls == [
            {"telegram_id": 42, "series_id": SERIES_WEEKLY.series_id}
        ]
        assert tools.delete_calls == [
            {"telegram_id": 42, "event_id": FOUND_SERIES[0].event_id}
        ]
        reply = result["reply"]
        assert reply.startswith("Отменил повторяющееся событие: «Стендап»")
        assert "каждый понедельник" in reply

    async def test_confirm_list_shows_series_as_one_line(self):
        tools = FakeTools(found=FOUND_SERIES)
        graph = _graph(_route(NODE_DELETE_EVENT), tools=tools)
        result = await graph.ainvoke({"message": "отмени всё", "chat_id": 42})
        assert result["reply"].startswith(TEMPLATE_DELETE_CANDIDATES)
        assert "«Стендап» — каждый понедельник" in result["reply"]
        assert "12.10.2026" not in result["reply"]
        assert result["reply"].endswith(TEMPLATE_DELETE_CONFIRM)
        assert tools.delete_calls == [] and tools.cancel_calls == []

    async def test_confirmed_gases_series_and_deletes_occurrences(self):
        tools = FakeTools(found=FOUND_SERIES)
        router = FakeRouter(_route(NODE_DELETE_EVENT))
        graph = _graph(_route(NODE_DELETE_EVENT), tools=tools, router=router)
        await graph.ainvoke({"message": "отмени всё", "chat_id": 42})
        result = await graph.ainvoke({"message": "да", "chat_id": 42})
        assert tools.cancel_calls == [
            {"telegram_id": 42, "series_id": SERIES_WEEKLY.series_id}
        ]
        assert tools.delete_calls == [
            {"telegram_id": 42, "event_id": FOUND_SERIES[0].event_id},
            {"telegram_id": 42, "event_id": FOUND_SERIES[1].event_id},
            {"telegram_id": 42, "event_id": FOUND_ONE.event_id},
        ]
        assert "«Стендап» — каждый понедельник" in result["reply"]
        assert "«Встреча с Иваном»" in result["reply"]

    async def test_single_occurrence_without_day_gases_series(self):
        tools = FakeTools(found=[FOUND_SERIES[0]])
        graph = _graph(_route(NODE_DELETE_EVENT), tools=tools)
        result = await graph.ainvoke({"message": "отмени стендап", "chat_id": 42})
        assert tools.cancel_calls == [
            {"telegram_id": 42, "series_id": SERIES_WEEKLY.series_id}
        ]
        assert len(tools.delete_calls) == 1
        assert result["reply"].startswith("Отменил повторяющееся событие: «Стендап»")

    async def test_explicit_day_gases_series(self):
        """Cancellation with an explicit day also deactivates the Series entirely — there is
        no point cancellation."""
        tools = FakeTools(found=[FOUND_SERIES[0]])
        graph = _graph(_route(NODE_DELETE_EVENT), tools=tools)
        result = await graph.ainvoke(
            {"message": "отмени стендап 05.10.2026", "chat_id": 42}
        )
        assert tools.cancel_calls == [
            {"telegram_id": 42, "series_id": SERIES_WEEKLY.series_id}
        ]
        assert len(tools.delete_calls) == 1
        assert result["reply"].startswith("Отменил повторяющееся событие: «Стендап»")

    async def test_explicit_day_gases_series_in_mass_cancel(self):
        """Mass Cancellation deactivates the Series entirely — otherwise lazy generation
        would resurrect it."""
        tools = FakeTools(found=FOUND_SERIES)
        router = FakeRouter(_route(NODE_DELETE_EVENT))
        graph = _graph(_route(NODE_DELETE_EVENT), tools=tools, router=router)
        await graph.ainvoke({"message": "отмени всё 05.10.2026", "chat_id": 42})
        result = await graph.ainvoke({"message": "да", "chat_id": 42})
        assert tools.cancel_calls == [
            {"telegram_id": 42, "series_id": SERIES_WEEKLY.series_id}
        ]
        assert len(tools.delete_calls) == 3
        assert "«Стендап» — каждый понедельник" in result["reply"]

    async def test_confirmed_selection_reports_series_not_occurrences(self):
        """After \"yes\", Series get one line each, not one per Occurrence."""
        other_series = SeriesRef(series_id=8, freq="daily", interval=2)
        found = [
            FOUND_SERIES[0],
            FoundEvent(
                event_id=3,
                title="Тренировка",
                starts_at=datetime(2026, 10, 6, 19, 0, tzinfo=UTC),
                reminder_offset_minutes=None,
                series=other_series,
            ),
        ]
        tools = FakeTools(found=found)
        router = FakeRouter(_route(NODE_DELETE_EVENT))
        graph = _graph(_route(NODE_DELETE_EVENT), tools=tools, router=router)
        await graph.ainvoke({"message": "отмени всё", "chat_id": 42})
        result = await graph.ainvoke({"message": "да", "chat_id": 42})
        assert result["reply"].startswith("Отменил 2 повторяющихся события:")
        assert "«Стендап» — каждый понедельник" in result["reply"]
        assert "«Тренировка» — раз в 2 дня" in result["reply"]
        assert "05.10.2026" not in result["reply"] and "06.10.2026" not in result["reply"]

    async def test_confirmed_mixed_selection_counts_series_and_events(self):
        """A Series and an ordinary Event in one Selection: both lines, counted by type."""
        other_series = SeriesRef(series_id=8, freq="weekly", interval=1)
        found = [
            FOUND_SERIES[0],
            FOUND_SERIES[1],
            FoundEvent(
                event_id=3,
                title="Встреча с Петей",
                starts_at=datetime(2026, 10, 7, 9, 0, tzinfo=UTC),
                reminder_offset_minutes=None,
                series=other_series,
            ),
        ]
        tools = FakeTools(found=found)
        router = FakeRouter(_route(NODE_DELETE_EVENT))
        graph = _graph(_route(NODE_DELETE_EVENT), tools=tools, router=router)
        await graph.ainvoke({"message": "отмени всё", "chat_id": 42})
        result = await graph.ainvoke({"message": "да", "chat_id": 42})
        assert result["reply"].startswith("Отменил 2 повторяющихся события:")
        assert "«Стендап» — каждый понедельник" in result["reply"]
        assert "«Встреча с Петей»" in result["reply"]
        assert "05.10.2026" not in result["reply"]

    async def test_update_candidates_collapse_series(self):
        """Candidate list in an Edit: a Series is one line, not all its Occurrences."""
        llm = FakeLlm(fields=UPDATE_FIELDS)
        tools = FakeTools(found=FOUND_SERIES)
        graph = _graph(_route(NODE_UPDATE_EVENT), llm=llm, tools=tools)
        result = await graph.ainvoke(
            {"message": "перенести стендап на пятницу", "chat_id": 42}
        )
        assert result["reply"].startswith(TEMPLATE_AMBIGUOUS)
        assert "«Стендап» — каждый понедельник" in result["reply"]
        assert "12.10.2026" not in result["reply"]
        assert tools.update_calls == [] and tools.series_update_calls == []
