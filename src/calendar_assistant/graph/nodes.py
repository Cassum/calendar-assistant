from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal, Protocol

from langgraph.graph import END, START, StateGraph
from tzlocal import get_localzone

from calendar_assistant.calendar_tools import (
    CalendarTools,
    CreatedEvent,
    DeletedEvent,
    FoundEvent,
    SeriesRef,
    UpdatedEvent,
    UpdatedSeries,
)
from calendar_assistant.date_parser import CodeDateParser, DateParser
from calendar_assistant.dates import explicit_offset_minutes, sanitize_offset
from calendar_assistant.db.models import FREQ_WEEKDAYS, FREQ_WEEKLY
from calendar_assistant.graph.state import GraphState
from calendar_assistant.logs import get_logger
from calendar_assistant.router import (
    KNOWN_NODES,
    NODE_CREATE_EVENT,
    NODE_DELETE_EVENT,
    NODE_READ_EVENTS,
    NODE_UNRECOGNIZED,
    NODE_UPDATE_EVENT,
    Route,
    Router,
    apply_policy,
)
from calendar_assistant.series import first_occurrence, parse_recurrence

log = get_logger(__name__)

EXAMPLE = "Встреча с Иваном завтра в 15:00, напомни за полчаса"
EXAMPLE_UPDATE = "перенести встречу на завтра в 15:00"
TEMPLATE_UNRECOGNIZED = f'Не понял запрос. Например: «{EXAMPLE}»'
TEMPLATE_MISSING_DATETIME = f'Не хватает даты/времени. Например: «{EXAMPLE}»'
TEMPLATE_SAVE_ERROR = "Не получилось сохранить событие. Попробуй ещё раз."
TEMPLATE_UPDATE_ERROR = "Не получилось изменить событие. Попробуй ещё раз."
TEMPLATE_DELETE_ERROR = "Не получилось отменить событие. Попробуй ещё раз."
TEMPLATE_NOT_FOUND = "Не нашёл такого события."
TEMPLATE_NOT_FOUND_READ = "Событий не нашёл."
TEMPLATE_UPDATE_UNCLEAR = f"Не понял, что изменить. Например: «{EXAMPLE_UPDATE}»"
TEMPLATE_AMBIGUOUS = "Нашёл несколько событий — какое имелось в виду?"
TEMPLATE_DELETE_CANDIDATES = "Нашёл несколько событий:"
TEMPLATE_DELETE_CONFIRM = "Удалить их все? Ответь «да» или «нет»."
TEMPLATE_DELETE_DECLINED = "Хорошо, ничего не отменял."

# ответ на Подтверждение: ровно одно слово, иначе реплика — обычный запрос
_YES_WORDS = frozenset(
    {"да", "ага", "угу", "ок", "окей", "давай", "точно", "конечно", "подтверждаю", "yes", "y"}
)
_NO_WORDS = frozenset({"нет", "не надо", "не нужно", "не хочу", "отбой", "отмена", "no", "n"})

# «в 15:00» / «в 15 часов» / «в 9 утра» — явное время в реплике
_EXPLICIT_TIME_RE = re.compile(
    r"\b\d{1,2}:\d{2}\b|\bв\s+\d{1,2}\s*(?:час\w*|утра|дня|вечера|ночи)\b",
    re.IGNORECASE,
)

# дата или время целиком — не упоминание события: «что 22.10?» не про «22.10»
_DATE_ONLY_RE = re.compile(
    r"^(?:сегодня|вчера|завтра|послезавтра|сейчас|"
    r"\d{1,2}[./]\d{1,2}(?:[./]\d{2,4})?|"
    r"(?:в\s*)?\d{1,2}:\d{2}|"
    r"(?:в\s*)?\d{1,2}\s*(?:час\w*|утра|дня|вечера|ночи))$",
    re.IGNORECASE,
)

# приветствие в начале реплики — не часть названия события
_GREETING_RE = re.compile(
    r"^\s*(?:доброе утро|добрый день|добрый вечер|здравствуй\w*|привет\w*|хай)\b[,\s]*",
    re.IGNORECASE,
)

# ритм еженедельной Серии в строке Чтения — с ударением на падеж, как говорят
_WEEKDAY_EVERY = (
    "каждый понедельник",
    "каждый вторник",
    "каждую среду",
    "каждый четверг",
    "каждую пятницу",
    "каждую субботу",
    "каждое воскресенье",
)
_WEEKDAY_BY = (
    "по понедельникам",
    "по вторникам",
    "по средам",
    "по четвергам",
    "по пятницам",
    "по субботам",
    "по воскресеньям",
)

EVENT_EXTRACT_SCHEMA: dict = {
    "name": "event_extract",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "title": {"type": ["string", "null"]},
            "reminder_offset_minutes": {"type": ["integer", "null"]},
            "recurrence": {
                "type": ["object", "null"],
                "properties": {
                    "freq": {"type": ["string", "null"]},
                    "interval": {"type": ["integer", "null"]},
                },
                "required": ["freq", "interval"],
                "additionalProperties": False,
            },
        },
        "required": ["title", "reminder_offset_minutes", "recurrence"],
        "additionalProperties": False,
    },
}

EVENT_EXTRACT_SYSTEM = (
    "Ты извлекаешь из сообщения пользователя данные события календаря.\n"
    "Верни JSON:\n"
    "- title: название события СЛОВАМИ ИЗ РЕПЛИКИ (1-6 слов), без перефразирования; "
    "служебные слова («запланируй», «напомни», «создай», «добрый день») в название "
    "НЕ клади; время и дату («через 15 минут», «в 9», «каждое утро») в название "
    "тоже НЕ клади — в названии только само дело; "
    "null, только если названия в реплике нет;\n"
    "- reminder_offset_minutes: смещение напоминания от начала события В МИНУТАХ, "
    "только из явной формулировки «за N до»/«напомни за N» "
    "(«за полчаса» → 30, «за 10 минут» → 10, «за день» → 1440); "
    "иначе null. Отрицательных чисел здесь не бывает.\n"
    "- recurrence: повторяющееся событие (Серия), объект {\"freq\", \"interval\"} "
    "ТОЛЬКО если пользователь прямо просит повторение («каждый понедельник», "
    "«по будням», «раз в 2 дня», «ежедневно», «каждое утро»), иначе null.\n"
    "- freq — одно из \"daily\" (каждый день: «ежедневно», «каждое утро», "
    "«каждый вечер»), \"weekly\" (каждую неделю, в тот же день: «каждый понедельник»), "
    "\"weekdays\" (по будням: «по понедельникам»); interval — через сколько "
    "дней/недель повтор («раз в 2 дня» → freq=\"daily\", interval=2; обычно 1).\n"
    "- День недели БЕЗ слова повторения («в понедельник в 9:00») — это ОДНО "
    "событие в тот день: recurrence: null.\n"
    "«Через неделю»/«через 2 дня» — это дата ОДИНОЧНОГО события (её извлечёт код), "
    "не повторение: recurrence: null. "
    "«Разово»/одиночная встреча — recurrence: null.\n"
    "Дата и время тебя НЕ интересуют — их извлекает код: "
    "«через 10 минут», «через 3 минуты», «через 2 часа» — это ВРЕМЯ СОБЫТИЯ, "
    "а не сдвиг напоминания; в reminder_offset_minutes класть null."
)

REFERENCE_SCHEMA: dict = {
    "name": "event_reference",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "reference": {"type": ["string", "null"]},
        },
        "required": ["reference"],
        "additionalProperties": False,
    },
}

REFERENCE_SYSTEM = (
    "Ты извлекаешь из сообщения пользователя, о каком событии календаря идёт речь.\n"
    "Верни JSON:\n"
    "- reference: ключевые слова из названия упоминаемого события "
    "(«встреча с Иваном», «у стоматолога»), null, если конкретное событие не названо.\n"
    "Дату и время в reference НЕ клади — их извлекает код: «сегодня», «завтра», "
    "«22.10», «в 15:00» — это не упоминание события."
)

UPDATE_EXTRACT_SCHEMA: dict = {
    "name": "event_update",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "reference": {"type": ["string", "null"]},
            "new_title": {"type": ["string", "null"]},
            "reminder_offset_minutes": {"type": ["integer", "null"]},
        },
        "required": ["reference", "new_title", "reminder_offset_minutes"],
        "additionalProperties": False,
    },
}

UPDATE_EXTRACT_SYSTEM = (
    "Ты извлекаешь из сообщения пользователя правку события календаря.\n"
    "Верни JSON:\n"
    "- reference: ключевые слова названия события, которое меняют; "
    "null, если событие не названо;\n"
    "- new_title: новое название события (2-6 слов), ТОЛЬКО если пользователь явно "
    "просит переименовать («переименуй», «назови», «поменяй название»); "
    "перенос даты/времени/сдвига напоминания название НЕ меняет — тогда null;\n"
    "- reminder_offset_minutes: новое смещение напоминания В МИНУТАХ, только из явной "
    "формулировки «за N до»/«напомни за N» («за полчаса» → 30, «за день» → 1440); "
    "иначе null. Отрицательных чисел здесь не бывает.\n"
    "Дата и время тебя НЕ интересуют — их извлекает код."
)


class Llm(Protocol):
    """JSON по схеме: всё, что графу нужно от llm.LLMClient."""

    async def complete_json(self, *, system: str, user: str, schema: dict) -> dict: ...


def _fmt_local(dt: datetime) -> str:
    """Дата и время по-русски: «22.10 23:58»; год — только если он не текущий."""
    local = dt.astimezone(get_localzone())
    if local.year == datetime.now(get_localzone()).year:
        return local.strftime("%d.%m %H:%M")
    return local.strftime("%d.%m.%Y %H:%M")


async def _extract_fields(
    llm: Llm, message: str, *, system: str, schema: dict, node: str
) -> dict:
    """Извлечение полей из реплики; сбой LLM — пустой dict (код работает вслепую)."""
    try:
        return await llm.complete_json(
            system=system, user=_GREETING_RE.sub("", message).strip() or message, schema=schema
        )
    except Exception as e:
        log.warning(f"{node}.extract_llm_error", error=str(e))
        return {}


def _offset_minutes(message: str, from_llm: int | None) -> int | None:
    """Сдвиг Напоминания: разбор кода важнее разбора LLM.

    Код разбирает «напомни за 30 минут» безошибочно; LLM путает единицы
    («за 12 часов» → 120). Если кода не хватило — берём разбор LLM,
    отбросив подмену «через N минут» (это время события).
    """
    explicit = explicit_offset_minutes(message)
    if explicit is not None:
        return explicit
    return sanitize_offset(message, from_llm)


def _reference(fields: dict) -> str | None:
    """Упоминание события из разбора LLM; дата и время упоминанием не считаются."""
    raw = str(fields["reference"]).strip().strip(" .,!?;:") if fields.get("reference") else ""
    if not raw or _DATE_ONLY_RE.match(raw):
        return None
    return raw


def _candidates_reply(found: list[FoundEvent]) -> str:
    """Список Кандидатов: Серия — одной строкой (ритмом), Событие — датой."""
    rows = "\n".join(
        f"{i}) «{e.title}» — "
        + (_series_line(e) if e.series is not None else _fmt_local(e.starts_at))
        for i, e in enumerate(_collapse_series(found), start=1)
    )
    return f"{TEMPLATE_AMBIGUOUS}\n{rows}"


def _collapse_series(found: list[FoundEvent]) -> list[FoundEvent]:
    """Вхождения одной Серии — одна строка (ближайшее Вхождение), без дублей."""
    seen: set[int] = set()
    kept: list[FoundEvent] = []
    for e in found:
        if e.series is None:
            kept.append(e)
        elif e.series.series_id not in seen:
            seen.add(e.series.series_id)
            kept.append(e)
    return kept


def _pattern(freq: str, interval: int, starts_at: datetime) -> str:
    """Ритм Серии человеческим текстом: «каждую пятницу», «по будням», «раз в 2 дня».

    Оставшаяся частота (daily и любая неизвестная) — ежедневная.
    """
    days = _plural(interval, "день", "дня", "дней")
    if freq == FREQ_WEEKDAYS:
        return "по будням" if interval == 1 else f"по будням раз в {interval} {days}"
    if freq == FREQ_WEEKLY:
        weekday = starts_at.astimezone(get_localzone()).weekday()
        if interval == 1:
            return _WEEKDAY_EVERY[weekday]
        weeks = _plural(interval, "неделю", "недели", "недель")
        return f"каждые {interval} {weeks} {_WEEKDAY_BY[weekday]}"
    return "каждый день" if interval == 1 else f"раз в {interval} {days}"


def _series_pattern(ref: SeriesRef, starts_at: datetime) -> str:
    return _pattern(ref.freq, ref.interval, starts_at)


def _rhythm_line(pattern: str, starts_at: datetime) -> str:
    """Ритм и время с датой следующего Вхождения: «каждый понедельник в 10:00 (след. 05.10)»."""
    local = starts_at.astimezone(get_localzone())
    return f"{pattern} в {local.strftime('%H:%M')} (след. {local.strftime('%d.%m')})"


def _series_line(e: FoundEvent) -> str:
    """Строка Серии без дня: ритм, время и дата следующего Вхождения."""
    return _rhythm_line(_series_pattern(e.series, e.starts_at), e.starts_at)


def _list_reply(found: list[FoundEvent], *, series_grouped: bool = False) -> str:
    rows = []
    for i, e in enumerate(found, start=1):
        when = _series_line(e) if series_grouped and e.series is not None else _fmt_local(
            e.starts_at
        )
        row = f"{i}) «{e.title}» — {when}"
        if e.reminder_offset_minutes:
            row += f", напоминание за {e.reminder_offset_minutes} мин"
        rows.append(row)
    header = "Одно событие:" if len(found) == 1 else "Что нашёл:"
    return f"{header}\n" + "\n".join(rows)


def _updated_reply(u: UpdatedEvent) -> str:
    reply = f"Изменил: «{u.title}» — {_fmt_local(u.starts_at)}."
    if u.offset_minutes:
        reply += f" Напомню за {_minutes(u.offset_minutes)} ({_fmt_local(u.fire_at)})."
    return reply


def _updated_series_reply(ref: SeriesRef, u: UpdatedSeries) -> str:
    """Ответ на правку Серии: ритм и ближайшее Вхождение — как в Чтении."""
    local = u.next_starts_at.astimezone(get_localzone())
    pattern = _series_pattern(ref, u.next_starts_at)
    reply = (
        f"Изменил повторяющееся событие: «{u.title}» — {pattern} в "
        f"{local.strftime('%H:%M')} (след. {local.strftime('%d.%m')})."
    )
    if u.offset_minutes:
        reply += f" Напомню за {_minutes(u.offset_minutes)} ({_fmt_local(u.next_fire_at)})."
    return reply


def _deleted_reply(d: DeletedEvent) -> str:
    return f"Отменил: «{d.title}» — {_fmt_local(d.starts_at)}."


def _confirm_verdict(message: str) -> Literal["yes", "no"] | None:
    """«да»/«нет» на Подтверждение; иная реплика — не ответ, обрабатывается как обычно."""
    text = message.strip().lower().strip(" .!?")
    if text in _YES_WORDS:
        return "yes"
    if text in _NO_WORDS:
        return "no"
    return None


def _plural(n: int, one: str, few: str, many: str) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def _minutes(n: int) -> str:
    """Сдвиг Напоминания словами: «2 минуты», «5 минут», «21 минуту»."""
    return f"{n} {_plural(n, 'минуту', 'минуты', 'минут')}"


def _events_plural(n: int) -> str:
    return _plural(n, "событие", "события", "событий")


def _recurring_plural(n: int) -> str:
    return _plural(n, "повторяющееся событие", "повторяющихся события", "повторяющихся событий")


def _confirm_reply(found: list[FoundEvent], *, series_grouped: bool = False) -> str:
    rows = "\n".join(
        f"{i}) «{e.title}» — "
        + (
            _series_line(e)
            if series_grouped and e.series is not None
            else _fmt_local(e.starts_at)
        )
        for i, e in enumerate(found, start=1)
    )
    return f"{TEMPLATE_DELETE_CANDIDATES}\n{rows}\n{TEMPLATE_DELETE_CONFIRM}"


def _deleted_series_reply(title: str, ref: SeriesRef, starts_at: datetime) -> str:
    """Ответ на Отмену Серии: ритм без дат — серия погашена, Вхождений больше не будет."""
    return f"Отменил повторяющееся событие: «{title}» — {_series_pattern(ref, starts_at)}."


def _deleted_selection_reply(display: list[FoundEvent]) -> str:
    """Ответ после Подтверждения: Серии — по одной строке (ритмом), События — датами.

    Показываем то же, что спрашивали на подтверждении: погашенные Серии ритмом,
    а не каждым Вхождением по отдельности.
    """
    rows = [
        f"«{e.title}» — "
        + (
            _series_pattern(e.series, e.starts_at)
            if e.series is not None
            else _fmt_local(e.starts_at)
        )
        for e in display
    ]
    n_series = sum(1 for e in display if e.series is not None)
    n_events = len(display) - n_series
    if n_events == 0:
        head = f"Отменил {n_series} {_recurring_plural(n_series)}:"
    else:
        head = (
            f"Отменил {n_series} {_recurring_plural(n_series)} "
            f"и {n_events} {_events_plural(n_events)}:"
        )
    numbered = "\n".join(f"{i}) {row}" for i, row in enumerate(rows, start=1))
    return f"{head}\n{numbered}"


def _deleted_many_reply(deleted: list[DeletedEvent]) -> str:
    if len(deleted) == 1:
        return _deleted_reply(deleted[0])
    rows = "\n".join(
        f"{i}) «{d.title}» — {_fmt_local(d.starts_at)}"
        for i, d in enumerate(deleted, start=1)
    )
    return f"Отменил {len(deleted)} {_events_plural(len(deleted))}:\n{rows}"


def _has_explicit_time(message: str) -> bool:
    return bool(_EXPLICIT_TIME_RE.search(message))


def _keep_time_of_day(new_dt: datetime, previous: datetime) -> datetime:
    """Дата без времени («на завтра») → у события остаётся прежнее время суток.

    Обе даты aware-UTC; часы копируются в локальном кадре: в UTC ночные
    события (локальный час < сдвига пояса) перепрыгивали через полночь
    и получали лишний/минус день.
    """
    local_tz = get_localzone()
    new_local = new_dt.astimezone(local_tz)
    prev_local = previous.astimezone(local_tz)
    kept = new_local.replace(
        hour=prev_local.hour,
        minute=prev_local.minute,
        second=prev_local.second,
        microsecond=0,
    )
    return kept.astimezone(UTC)


def _keep_weekday(new_dt: datetime, previous: datetime) -> datetime:
    """День недели не назван → оставляем прежний (день Серии), время — из new_dt.

    Обе даты aware-UTC; день недели считаем в локальном кадре: сдвиг идёт
    календарными днями, поэтому ритм Серии (понедельник — понедельник)
    не поедет на день разбора реплики.
    """
    local_tz = get_localzone()
    new_local = new_dt.astimezone(local_tz)
    prev_local = previous.astimezone(local_tz)
    days_ahead = (prev_local.weekday() - new_local.weekday()) % 7
    kept = new_local + timedelta(days=days_ahead)
    return kept.astimezone(UTC)


@dataclass(frozen=True)
class PendingDelete:
    """Кандидаты Отмены, ждущие Подтверждения: списком Событий и Сериями под гашение."""

    event_ids: tuple[int, ...]
    series_ids: tuple[int, ...] = ()
    display: tuple[FoundEvent, ...] = ()


def build_graph(
    *,
    router: Router,
    llm: Llm,
    tools: CalendarTools,
    threshold: float,
    layer_name: str,
    date_parser: DateParser | None = None,
):
    """Собрать граф: route → create/read/update/delete + unrecognized (Шаблонные реплики)."""

    # chat_id → Кандидаты, ждущие Подтверждения («да»/«нет») на массовую Отмену
    pending_deletes: dict[int, PendingDelete] = {}
    # разбор даты/времени: по умолчанию код, в проде — гибрид (код + отдельный LLM)
    parser: DateParser = date_parser or CodeDateParser()

    async def route_node(state: GraphState) -> GraphState:
        chat_id = state.get("chat_id")
        if chat_id in pending_deletes:
            verdict = _confirm_verdict(state["message"])
            if verdict is None:
                # реплика — не ответ на Подтверждение: выборка отменяется, ждём заново
                pending_deletes.pop(chat_id, None)
                log.info("delete_confirm.stale", chat_id=chat_id)
            else:
                log.info("delete_confirm.answered", chat_id=chat_id, verdict=verdict)
                return {
                    "node": NODE_DELETE_EVENT,
                    "reason": "подтверждение выборки",
                    "layer": layer_name,
                    "confidence": None,
                    "confirm": verdict,
                }
        try:
            route = await router.route(state["message"])
        except Exception as e:
            log.warning("route.router_error", error=str(e))
            route = Route(NODE_UNRECOGNIZED, None, f"ошибка роутера: {e}", layer_name)  # type: ignore[arg-type]
        route = apply_policy(route, threshold)
        log.info(
            "route.decided",
            node=route.node,
            layer=route.layer,
            confidence=route.confidence,
            reason=route.reason,
        )
        return {
            "node": route.node,
            "reason": route.reason,
            "layer": route.layer,
            "confidence": route.confidence,
        }

    async def create_event_node(state: GraphState) -> GraphState:
        message = state["message"]
        starts_at = (await parser.parse(message)).dt
        if starts_at is None:
            log.info("create_event.missing_datetime", message=message)
            return {"reply": TEMPLATE_MISSING_DATETIME}
        fields = await _extract_fields(
            llm, message, system=EVENT_EXTRACT_SYSTEM, schema=EVENT_EXTRACT_SCHEMA,
            node="create_event",
        )
        title = fields.get("title") or None
        offset = _offset_minutes(message, fields.get("reminder_offset_minutes"))
        recurrence = parse_recurrence(fields.get("recurrence"))
        if recurrence is not None:
            starts_at = first_occurrence(starts_at, *recurrence)
        try:
            created: CreatedEvent = await tools.create_event_with_reminder(
                telegram_id=state["chat_id"],
                title=title or "",
                starts_at=starts_at,
                reminder_offset_minutes=offset,
                recurrence=recurrence,
            )
        except Exception as e:
            log.error("create_event.save_error", error=str(e))
            return {"reply": TEMPLATE_SAVE_ERROR}
        log.info(
            "create_event.created",
            event_id=created.event_id,
            reminder_id=created.reminder_id,
            title=created.title,
            starts_at=created.fire_at,
            offset_minutes=created.offset_minutes,
            recurrence=recurrence,
        )
        return {
            "title": created.title,
            "starts_at": created.starts_at,
            "reminder_offset_minutes": created.offset_minutes,
            "event_id": created.event_id,
            "fire_at": created.fire_at,
            "series_pattern": _pattern(*recurrence, starts_at)
            if recurrence is not None
            else None,
        }

    async def read_events_node(state: GraphState) -> GraphState:
        message = state["message"]
        day = (await parser.parse(message)).dt
        fields = await _extract_fields(
            llm, message, system=REFERENCE_SYSTEM, schema=REFERENCE_SCHEMA,
            node="read_events",
        )
        found = await tools.find_events(
            telegram_id=state["chat_id"], day=day, reference=_reference(fields)
        )
        if not found:
            log.info("read_events.not_found", message=message)
            return {"reply": TEMPLATE_NOT_FOUND_READ}
        grouped = day is None
        if grouped:
            found = _collapse_series(found)
        log.info("read_events.found", count=len(found), series_grouped=grouped)
        return {"reply": _list_reply(found, series_grouped=grouped)}

    async def update_event_node(state: GraphState) -> GraphState:
        message = state["message"]
        fields = await _extract_fields(
            llm, message, system=UPDATE_EXTRACT_SYSTEM, schema=UPDATE_EXTRACT_SCHEMA,
            node="update_event",
        )
        new_title = fields.get("new_title") or None
        offset = _offset_minutes(message, fields.get("reminder_offset_minutes"))
        parsed = await parser.parse(message)
        new_dt = parsed.dt
        found = await tools.find_events(
            telegram_id=state["chat_id"], day=None, reference=_reference(fields)
        )
        if not found:
            log.info("update_event.not_found", message=message)
            return {"reply": TEMPLATE_NOT_FOUND}
        series_ids = [e.series.series_id for e in found if e.series is not None]
        # Серия — единая сущность: правится целиком, по одному Вхождению не бывает
        whole_series = (
            bool(series_ids) and len(series_ids) == len(found) and len(set(series_ids)) == 1
        )
        if not whole_series and len(found) > 1:
            log.info("update_event.ambiguous", count=len(found))
            return {"reply": _candidates_reply(found)}
        if new_dt is None and new_title is None and offset is None:
            log.info("update_event.nothing_to_change", message=message)
            return {"reply": TEMPLATE_UPDATE_UNCLEAR}
        event = found[0]
        if new_dt is not None and not _has_explicit_time(message):
            new_dt = _keep_time_of_day(new_dt, event.starts_at)
        if whole_series:
            if new_dt is not None and not parsed.has_date:
                # день не назван — Серия сохраняет свой день недели, меняется время
                new_dt = _keep_weekday(new_dt, event.starts_at)
            try:
                updated = await tools.update_series(
                    telegram_id=state["chat_id"],
                    series_id=series_ids[0],
                    starts_at=new_dt,
                    title=new_title,
                    reminder_offset_minutes=offset,
                )
            except Exception as e:
                log.error("update_event.save_error", error=str(e))
                return {"reply": TEMPLATE_UPDATE_ERROR}
            if updated is None:
                log.info("update_event.not_found", series_id=series_ids[0])
                return {"reply": TEMPLATE_NOT_FOUND}
            log.info(
                "update_event.series_updated",
                series_id=updated.series_id,
                starts_at=updated.next_starts_at,
            )
            return {"reply": _updated_series_reply(event.series, updated)}
        try:
            updated = await tools.update_event(
                telegram_id=state["chat_id"],
                event_id=event.event_id,
                starts_at=new_dt,
                title=new_title,
                reminder_offset_minutes=offset,
            )
        except Exception as e:
            log.error("update_event.save_error", error=str(e))
            return {"reply": TEMPLATE_UPDATE_ERROR}
        if updated is None:
            log.info("update_event.not_found", event_id=event.event_id)
            return {"reply": TEMPLATE_NOT_FOUND}
        log.info("update_event.updated", event_id=updated.event_id, starts_at=updated.starts_at)
        return {"reply": _updated_reply(updated)}

    async def delete_event_node(state: GraphState) -> GraphState:
        message = state["message"]
        chat_id = state["chat_id"]
        verdict = state.get("confirm")
        if verdict == "no":
            pending_deletes.pop(chat_id, None)
            log.info("delete_event.declined", chat_id=chat_id)
            return {"reply": TEMPLATE_DELETE_DECLINED}
        if verdict == "yes":
            return await _delete_pending(chat_id)
        day = (await parser.parse(message)).dt
        fields = await _extract_fields(
            llm, message, system=REFERENCE_SYSTEM, schema=REFERENCE_SCHEMA,
            node="delete_event",
        )
        found = await tools.find_events(
            telegram_id=chat_id, day=day, reference=_reference(fields)
        )
        if not found:
            log.info("delete_event.not_found", message=message)
            return {"reply": TEMPLATE_NOT_FOUND}
        # Отмена гасит Серию целиком — точечной отмены Вхождения не бывает:
        # иначе догенерация воскресила бы его заново
        display = _collapse_series(found)
        # Кандидат считается по строкам после свёртки: Вхождения одной Серии —
        # один Кандидат, спрашивать подтверждение в их числе не о чем
        mass = len(display) > 1
        series_ids = tuple(dict.fromkeys(e.series.series_id for e in found if e.series))
        if mass:
            # выборка: показываем Кандидатов и ждём Подтверждения, не угадываем
            pending_deletes[chat_id] = PendingDelete(
                event_ids=tuple(e.event_id for e in found),
                series_ids=series_ids,
                display=tuple(display),
            )
            log.info("delete_event.confirm_requested", chat_id=chat_id, count=len(display))
            return {"reply": _confirm_reply(display, series_grouped=True)}
        event = found[0]
        series = event.series
        try:
            deleted = await tools.delete_event(
                telegram_id=chat_id, event_id=event.event_id
            )
            if series is not None:
                removed = await tools.cancel_series(
                    telegram_id=chat_id, series_id=series.series_id
                )
                log.info(
                    "delete_event.series_cancelled",
                    series_id=series.series_id,
                    removed=removed,
                )
        except Exception as e:
            log.error("delete_event.save_error", error=str(e))
            return {"reply": TEMPLATE_DELETE_ERROR}
        if deleted is None:
            log.info("delete_event.not_found", event_id=event.event_id)
            return {"reply": TEMPLATE_NOT_FOUND}
        log.info("delete_event.deleted", event_id=deleted.event_id)
        if series is not None:
            return {"reply": _deleted_series_reply(event.title, series, event.starts_at)}
        return {"reply": _deleted_reply(deleted)}

    async def _delete_pending(chat_id: int) -> GraphState:
        """Подтверждение получено — гасим Серии выборки и отменяем Кандидаты каскадом."""
        pending = pending_deletes.pop(chat_id, None)
        if pending is None or not pending.event_ids:
            log.info("delete_event.confirm_empty", chat_id=chat_id)
            return {"reply": TEMPLATE_NOT_FOUND}
        deleted: list[DeletedEvent] = []
        try:
            for series_id in pending.series_ids:
                removed = await tools.cancel_series(
                    telegram_id=chat_id, series_id=series_id
                )
                log.info(
                    "delete_event.series_cancelled", series_id=series_id, removed=removed
                )
            for event_id in pending.event_ids:
                d = await tools.delete_event(telegram_id=chat_id, event_id=event_id)
                if d is not None:
                    deleted.append(d)
        except Exception as e:
            log.error("delete_event.save_error", error=str(e), deleted=len(deleted))
            return {"reply": TEMPLATE_DELETE_ERROR}
        if not deleted and not pending.series_ids:
            log.info(
                "delete_event.not_found", chat_id=chat_id, count=len(pending.event_ids)
            )
            return {"reply": TEMPLATE_NOT_FOUND}
        log.info(
            "delete_event.deleted_many",
            chat_id=chat_id,
            count=len(deleted),
            series=len(pending.series_ids),
        )
        if pending.series_ids:
            # выборка без дня: гасили Серии — показываем их ритмом, а не Вхождениями
            return {"reply": _deleted_selection_reply(list(pending.display))}
        return {"reply": _deleted_many_reply(deleted)}

    def respond_node(state: GraphState) -> GraphState:
        offset = state["reminder_offset_minutes"]
        title = state["title"]
        fire_local = _fmt_local(state["fire_at"])
        pattern = state.get("series_pattern")
        if pattern is not None:
            reply = f"Записал: «{title}» — {_rhythm_line(pattern, state['starts_at'])}."
        else:
            reply = f"Записал: «{title}» — {_fmt_local(state['starts_at'])}."
        if offset:
            reply += f" Напомню за {_minutes(offset)} ({fire_local})."
        return {
            "reply": reply
        }

    async def unrecognized_node(state: GraphState) -> GraphState:
        return {"reply": TEMPLATE_UNRECOGNIZED}

    def after_route(state: GraphState) -> str:
        node = state.get("node")
        return node if node in KNOWN_NODES else NODE_UNRECOGNIZED

    def after_create(state: GraphState) -> str:
        return "respond" if state.get("fire_at") else END

    g: StateGraph = StateGraph(GraphState)
    g.add_node("route", route_node)
    g.add_node("create_event", create_event_node)
    g.add_node("read_events", read_events_node)
    g.add_node("update_event", update_event_node)
    g.add_node("delete_event", delete_event_node)
    g.add_node("respond", respond_node)
    g.add_node("unrecognized", unrecognized_node)
    g.add_edge(START, "route")
    g.add_conditional_edges(
        "route",
        after_route,
        {
            NODE_CREATE_EVENT: "create_event",
            NODE_READ_EVENTS: "read_events",
            NODE_UPDATE_EVENT: "update_event",
            NODE_DELETE_EVENT: "delete_event",
            NODE_UNRECOGNIZED: "unrecognized",
        },
    )
    g.add_conditional_edges("create_event", after_create, {"respond": "respond", END: END})
    g.add_edge("read_events", END)
    g.add_edge("update_event", END)
    g.add_edge("delete_event", END)
    g.add_edge("respond", END)
    g.add_edge("unrecognized", END)
    return g.compile()
