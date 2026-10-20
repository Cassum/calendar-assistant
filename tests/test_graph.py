from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from tzlocal import get_localzone

from calendar_assistant.calendar_tools import CreatedEvent, DeletedEvent, FoundEvent, UpdatedEvent
from calendar_assistant.dates import extract_event_datetime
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
from calendar_assistant.graph.nodes import _keep_time_of_day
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
    """Только complete_json: если respond-нода зовёт текст — упадёт AttributeError."""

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
        self.delete_calls: list[dict] = []
        self._fail = fail
        self._found = found

    async def create_event_with_reminder(
        self, *, telegram_id: int, title: str, starts_at, reminder_offset_minutes
    ) -> CreatedEvent:
        self.calls.append(
            {
                "telegram_id": telegram_id,
                "title": title,
                "starts_at": starts_at,
                "reminder_offset_minutes": reminder_offset_minutes,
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

    async def delete_event(self, *, telegram_id: int, event_id: int) -> DeletedEvent | None:
        self.delete_calls.append({"telegram_id": telegram_id, "event_id": event_id})
        if self._fail:
            raise RuntimeError("db boom")
        return DeletedEvent(
            event_id=event_id, title=FOUND_ONE.title, starts_at=FOUND_ONE.starts_at
        )


def _route(node: str, confidence: float | None = None) -> Route:
    return Route(node, confidence, "fake", "llm")


def _graph(route, llm=None, tools=None, threshold=0.5, router=None):
    return build_graph(
        router=router or FakeRouter(route),
        llm=llm or FakeLlm(),
        tools=tools or FakeTools(),
        threshold=threshold,
        layer_name="llm",
    )


async def test_happy_path_creates_event_and_template_reply():
    graph = _graph(_route(NODE_CREATE_EVENT))
    result = await graph.ainvoke({"message": EXAMPLE, "chat_id": 42})
    assert result["reply"].startswith("Создал: «Встреча с Иваном» —")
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
    assert result["title"] == "Встреча"  # fallback из кода
    assert result["event_id"] == 1
    assert result["reply"].startswith("Создал: «Встреча»")


async def test_respond_is_template_without_llm_call():
    """respond не зовёт LLM: у FakeLlm нет complete_text — вызов упал бы с AttributeError."""
    graph = _graph(_route(NODE_CREATE_EVENT))
    result = await graph.ainvoke({"message": EXAMPLE, "chat_id": 1})
    starts_local = result["starts_at"].astimezone(get_localzone()).strftime("%d.%m.%Y %H:%M")
    fire_local = result["fire_at"].astimezone(get_localzone()).strftime("%d.%m.%Y %H:%M")
    assert result["reply"] == (
        f"Создал: «Встреча с Иваном» — {starts_local}. "
        f"Напомню за 30 минут ({fire_local})."
    )


async def test_save_error_gets_template():
    graph = _graph(_route(NODE_CREATE_EVENT), tools=FakeTools(fail=True))
    result = await graph.ainvoke({"message": EXAMPLE, "chat_id": 1})
    assert result["reply"] == TEMPLATE_SAVE_ERROR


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


async def test_read_passes_day_and_reference_to_tools():
    llm = FakeLlm(fields={"reference": "стоматолог"})
    tools = FakeTools()
    graph = _graph(_route(NODE_READ_EVENTS), llm=llm, tools=tools)
    await graph.ainvoke({"message": "что у меня завтра", "chat_id": 42})
    call = tools.find_calls[0]
    assert call["telegram_id"] == 42
    assert call["day"] is not None
    assert call["reference"] == "стоматолог"


async def test_update_moves_event_and_keeps_time_without_explicit_time():
    llm = FakeLlm(fields=UPDATE_FIELDS)
    tools = FakeTools()
    graph = _graph(_route(NODE_UPDATE_EVENT), llm=llm, tools=tools)
    message = "перенести встречу на завтра"
    result = await graph.ainvoke({"message": message, "chat_id": 42})
    call = tools.update_calls[0]
    expected = extract_event_datetime(message)
    prev = FOUND_ONE.starts_at
    assert call["event_id"] == FOUND_ONE.event_id
    assert call["starts_at"] == expected.replace(
        hour=prev.hour, minute=prev.minute, second=prev.second, microsecond=0
    )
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


class TestKeepTimeOfDay:
    """Ночные семена: раньше часы копировались в UTC и двигали день на ±1."""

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
    local = FOUND_ONE.starts_at.astimezone(get_localzone()).strftime("%d.%m.%Y %H:%M")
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
    assert router.messages == ["удали все события"]  # ответ на Подтверждение — не роутинг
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
