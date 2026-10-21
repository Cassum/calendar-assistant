from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from pydantic import BaseModel, model_validator
from tzlocal import get_localzone

from calendar_assistant import _upgrade_db
from calendar_assistant.calendar_tools import SqliteCalendarTools
from calendar_assistant.config import Config, load_config
from calendar_assistant.date_parser import make_date_parser
from calendar_assistant.db import repo
from calendar_assistant.db.session import create_engine_and_sessions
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
from calendar_assistant.llm import LLMClient
from calendar_assistant.logs import get_logger, setup_logging
from calendar_assistant.router import make_router
from calendar_assistant.series import parse_recurrence

log = get_logger(__name__)

EVALS_CHAT_ID = 42
# гейты фазы 2 (docs/PLAN.md): критика даты/времени — ноль; слоты и tool-call — пороги
GATE_DATETIME_CRITICAL = 0
GATE_SLOTS_RATE = 0.90
GATE_TOOL_CALL_RATE = 0.95
# «через N минут» сравниваем с допуском: кейс и код смотрят на «сейчас» с разницей в секунды
REL_MINUTES_TOLERANCE = 1

_REPLY_TEMPLATES: dict[str, str] = {
    "TEMPLATE_UNRECOGNIZED": TEMPLATE_UNRECOGNIZED,
    "TEMPLATE_MISSING_DATETIME": TEMPLATE_MISSING_DATETIME,
    "TEMPLATE_SAVE_ERROR": TEMPLATE_SAVE_ERROR,
    "TEMPLATE_UPDATE_ERROR": TEMPLATE_UPDATE_ERROR,
    "TEMPLATE_DELETE_ERROR": TEMPLATE_DELETE_ERROR,
    "TEMPLATE_NOT_FOUND": TEMPLATE_NOT_FOUND,
    "TEMPLATE_NOT_FOUND_READ": TEMPLATE_NOT_FOUND_READ,
    "TEMPLATE_UPDATE_UNCLEAR": TEMPLATE_UPDATE_UNCLEAR,
    "TEMPLATE_AMBIGUOUS": TEMPLATE_AMBIGUOUS,
    "TEMPLATE_DELETE_CANDIDATES": TEMPLATE_DELETE_CANDIDATES,
    "TEMPLATE_DELETE_CONFIRM": TEMPLATE_DELETE_CONFIRM,
    "TEMPLATE_DELETE_DECLINED": TEMPLATE_DELETE_DECLINED,
}

_SAFE_ID_RE = re.compile(r"[^\w.-]+")


class CaseFormatError(ValueError):
    """Кейс или набор кейсов некорректны — падаем до прогона, а не посреди него."""


class SeedEvent(BaseModel):
    """Событие, посаженное в БД напрямую (без LLM) перед репликой кейса."""

    title: str
    starts_at: datetime | None = None  # абсолютный ISO; иначе — относительные поля ниже
    in_minutes: int | None = None
    day_offset: int | None = None
    weekday: int | None = None  # 0 = понедельник; строго следующее вхождение (в свой день +7)
    time: str | None = None  # HH:MM вместе с day_offset/weekday
    offset_minutes: int | None = None
    recurrence: dict | None = None  # {"freq": "weekly", "interval": 1} — сажаем Серию


class ExpectedEvent(BaseModel):
    """Ожидаемое событие в БД после кейса; None-поля — не проверяются."""

    title: str | None = None
    day_offset: int | None = None  # 0 = сегодня
    date: str | None = None  # YYYY-MM-DD, абсолютная дата
    weekday: int | None = None  # 0 = понедельник; строго следующее вхождение (в свой день +7)
    time: str | None = None  # HH:MM; без него сверяем только дату
    rel_minutes: int | None = None  # «через N минут» с допуском
    offset_minutes: int | None = None  # эффективное смещение Напоминания
    no_offset: bool = False  # смещения нет → эффективное == дефолт конфига


class SeriesExpect(BaseModel):
    """Ожидания Серии: ритм, время и число Вхождений; None-поля — не проверяются."""

    title: str | None = None
    freq: str | None = None  # daily | weekly | weekdays
    interval: int | None = None
    weekday: int | None = None  # 0 = понедельник; день всех Вхождений (у weekdays не задаётся)
    time: str | None = None  # HH:MM — время всех Вхождений
    active: bool | None = None
    occurrences: int | None = None  # точное число Вхождений в БД
    min_occurrences: int | None = None  # не меньше (горизонт ленивой нарезки — 4 недели)
    offset_minutes: int | None = None  # эффективное смещение Напоминания у Вхождений
    no_offset: bool = False


class Expect(BaseModel):
    """Ожидания кейса; метрика интента (node) — справочная, её гейт в фазе 3."""

    node: str | None = None
    events: list[ExpectedEvent] | None = None
    series: SeriesExpect | None = None
    reply_template: str | None = None  # имя константы TEMPLATE_* из graph
    reply_contains: str | None = None

    @model_validator(mode="after")
    def _known_template(self) -> Expect:
        if self.reply_template is not None and self.reply_template not in _REPLY_TEMPLATES:
            known = ", ".join(sorted(_REPLY_TEMPLATES))
            raise ValueError(f'неизвестный reply_template "{self.reply_template}", есть: {known}')
        return self

    @model_validator(mode="after")
    def _events_xor_series(self) -> Expect:
        if self.events is not None and self.series is not None:
            raise ValueError('кейс не может ждать одновременно "events" и "series"')
        return self


class Case(BaseModel):
    """Один кейс evals: одна или несколько реплик (многотёрн — Подтверждение)."""

    id: str
    message: str | None = None
    messages: list[str] | None = None
    seed: list[SeedEvent] | None = None
    expect: Expect

    @model_validator(mode="after")
    def _message_xor_messages(self) -> Case:
        if (self.message is None) == (self.messages is None):
            raise ValueError('кейс должен содержать ровно одно из полей: "message" | "messages"')
        if self.messages is not None and not self.messages:
            raise ValueError('"messages" не может быть пустым')
        return self

    def turns(self) -> list[str]:
        return [self.message] if self.message is not None else list(self.messages or [])


@dataclass
class LLMCallStat:
    schema_name: str
    ok: bool
    strict_schema: bool  # провайдер принял json_schema (без деградации в json_object)
    duration_ms: float
    error: str | None = None

    @property
    def valid(self) -> bool:
        return self.ok and self.strict_schema


class CountingLLM:
    """Обёртка LLMClient: считает валидность tool-call'ов для метрики фазы 2.

    Деградация json_schema → json_object живёт внутри LLMClient (_schema_rejected);
    обёртка ловит переключение флага и засчитывает такой вызов невалидным.
    """

    def __init__(self, inner: LLMClient):
        self._inner = inner
        self.calls: list[LLMCallStat] = []

    async def complete_json(self, *, system: str, user: str, schema: dict) -> dict:
        name = str(schema.get("name") or "?")
        strict_before = not bool(getattr(self._inner, "_schema_rejected", False))
        t0 = time.perf_counter()
        try:
            data = await self._inner.complete_json(system=system, user=user, schema=schema)
        except Exception as e:
            self.calls.append(
                LLMCallStat(
                    schema_name=name,
                    ok=False,
                    strict_schema=strict_before,
                    duration_ms=(time.perf_counter() - t0) * 1000,
                    error=str(e),
                )
            )
            raise
        strict_after = not bool(getattr(self._inner, "_schema_rejected", False))
        self.calls.append(
            LLMCallStat(
                schema_name=name,
                ok=True,
                strict_schema=strict_before and strict_after,
                duration_ms=(time.perf_counter() - t0) * 1000,
            )
        )
        return data


@dataclass
class ActualEvent:
    title: str
    starts_at: datetime  # aware UTC
    offset_minutes: int | None  # override из БД (None → дефолт конфига)
    series_id: int | None = None  # Вхождение Серии; None → одиночное Событие
    series_freq: str | None = None
    series_interval: int | None = None
    series_active: bool | None = None


@dataclass
class CaseEvaluation:
    case_id: str
    reply: str
    duration_ms: float
    node_ok: bool | None
    datetime_checked: bool
    datetime_ok: bool
    slots_checked: bool
    slots_ok: bool
    reply_ok: bool | None
    failures: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures

    @property
    def critical(self) -> bool:
        """Критическая ошибка даты/времени — гейт фазы 2 требует ноль таких."""
        return self.datetime_checked and not self.datetime_ok


def load_cases(path: str | Path) -> list[Case]:
    """Кейсы из JSONL: одна JSON-запись на строку, пустые строки пропускаются."""
    p = Path(path)
    if not p.exists():
        raise CaseFormatError(f"{p} не найден — создай набор кейсов (см. evals/cases.jsonl)")
    cases: list[Case] = []
    seen: set[str] = set()
    for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as e:
            raise CaseFormatError(f"{p}:{lineno}: невалидный JSON: {e}") from e
        try:
            case = Case.model_validate(raw)
        except ValueError as e:
            raise CaseFormatError(f"{p}:{lineno}: {e}") from e
        if case.id in seen:
            raise CaseFormatError(f"{p}:{lineno}: дублируется id {case.id!r}")
        seen.add(case.id)
        cases.append(case)
    if not cases:
        raise CaseFormatError(f"{p} пуст — нужен хотя бы один кейс")
    return cases


def seed_moment(seed: SeedEvent, now_local: datetime) -> datetime:
    """Момент старта посаженного события: абсолютный ISO > in_minutes > day_offset/weekday/time."""
    tz = now_local.tzinfo
    if seed.starts_at is not None:
        dt = seed.starts_at
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=tz)
    if seed.in_minutes is not None:
        return now_local + timedelta(minutes=seed.in_minutes)
    if seed.day_offset is not None or seed.weekday is not None:
        if seed.weekday is not None:
            # строго будущее: dateparser в день недели отдаёт +7 (PREFER_DATES_FROM=future)
            days = (seed.weekday - now_local.weekday() - 1) % 7 + 1
            day = now_local.date() + timedelta(days=days)
        else:
            day = now_local.date() + timedelta(days=seed.day_offset)
        hour, minute = _parse_hhmm(seed.time) if seed.time else (now_local.hour, now_local.minute)
        return datetime(day.year, day.month, day.day, hour, minute, tzinfo=tz)
    # дефолт: через 90 минут — гарантированно в будущем, find_events(day=None) его видит
    return now_local + timedelta(minutes=90)


def expected_moment(exp: ExpectedEvent, now_local: datetime) -> datetime | None:
    """Ожидаемый локальный момент из полей ожидания; None — дата в ожидании не задана."""
    if exp.rel_minutes is not None:
        return now_local + timedelta(minutes=exp.rel_minutes)
    day: date | None = None
    if exp.date is not None:
        day = date.fromisoformat(exp.date)
    elif exp.day_offset is not None:
        day = now_local.date() + timedelta(days=exp.day_offset)
    elif exp.weekday is not None:
        # строго будущее вхождение — как dateparser (PREFER_DATES_FROM=future, в свой день +7)
        day = now_local.date() + timedelta(days=(exp.weekday - now_local.weekday() - 1) % 7 + 1)
    if day is None:
        return None
    hour, minute = _parse_hhmm(exp.time) if exp.time else (0, 0)
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=now_local.tzinfo)


def _parse_hhmm(value: str) -> tuple[int, int]:
    hour, minute = (int(p) for p in value.split(":"))
    return hour, minute


def _datetime_matches(exp: ExpectedEvent, actual_utc: datetime, now_local: datetime) -> bool:
    actual = actual_utc.astimezone(now_local.tzinfo)
    want = expected_moment(exp, now_local)
    if want is None:
        if exp.time is None:
            return True
        # назван только час — сверяем время суток, день не задан
        return (actual.hour, actual.minute) == _parse_hhmm(exp.time)
    if exp.rel_minutes is not None:
        return abs((actual - want).total_seconds()) <= REL_MINUTES_TOLERANCE * 60
    if exp.time is None:
        return actual.date() == want.date()  # дата без времени — час события не проверяем
    return actual == want


def _title_matches(expected: str, actual: str) -> bool:
    return expected.strip().casefold() == actual.strip().casefold()


def _has_dt(exp: ExpectedEvent) -> bool:
    fields = (exp.day_offset, exp.date, exp.weekday, exp.time, exp.rel_minutes)
    return any(v is not None for v in fields)


def _has_slots(exp: ExpectedEvent) -> bool:
    return exp.title is not None or exp.offset_minutes is not None or exp.no_offset


def _dt_part_matches(exp: ExpectedEvent, actual: ActualEvent, now_local: datetime) -> bool:
    return _datetime_matches(exp, actual.starts_at, now_local)


def _slots_part_matches(
    exp: ExpectedEvent, actual: ActualEvent, *, default_offset: int
) -> bool:
    if exp.title is not None and not _title_matches(exp.title, actual.title):
        return False
    effective = default_offset if actual.offset_minutes is None else actual.offset_minutes
    if exp.no_offset and effective != default_offset:
        return False
    if exp.offset_minutes is not None and effective != exp.offset_minutes:
        return False
    return True


def _event_matches(
    exp: ExpectedEvent, actual: ActualEvent, *, now_local: datetime, default_offset: int
) -> bool:
    if not _slots_part_matches(exp, actual, default_offset=default_offset):
        return False
    if not _has_dt(exp):
        return True
    return _dt_part_matches(exp, actual, now_local)


def _match_events(
    expected: list[ExpectedEvent],
    actual: list[ActualEvent],
    *,
    now_local: datetime,
    default_offset: int,
) -> tuple[list[str], bool, bool, bool]:
    """Сверка состава БД с ожиданиями: (проблемы, состав сошёлся, дата/время, слоты)."""
    problems: list[str] = []
    if len(expected) != len(actual):
        problems.append(f"в БД {len(actual)} событий, ожидалось {len(expected)}")
    unmatched = list(actual)
    dt_fail = 0
    slots_fail = 0
    for exp in expected:
        full = next(
            (
                a
                for a in unmatched
                if _event_matches(exp, a, now_local=now_local, default_offset=default_offset)
            ),
            None,
        )
        if full is not None:
            unmatched.remove(full)
            continue
        # полного совпадения нет — определяем, какой осью упали: датой или слотами
        dt_only = next(
            (a for a in unmatched if _dt_part_matches(exp, a, now_local)), None
        )
        slots_only = next(
            (
                a
                for a in unmatched
                if _slots_part_matches(exp, a, default_offset=default_offset)
            ),
            None,
        )
        if _has_dt(exp) and dt_only is None:
            dt_fail += 1
        if _has_slots(exp) and slots_only is None:
            slots_fail += 1
        if dt_only is not None:
            unmatched.remove(dt_only)
        elif slots_only is not None:
            unmatched.remove(slots_only)
        problems.append(f"событие не совпало: {exp.model_dump(exclude_none=True)}")
    for leftover in unmatched:
        problems.append(f"лишнее событие: «{leftover.title}» {leftover.starts_at.isoformat()}")
    count_ok = len(expected) == len(actual) and not unmatched
    return problems, count_ok, dt_fail == 0, slots_fail == 0


def _match_series(
    exp: SeriesExpect,
    actual: list[ActualEvent],
    *,
    now_local: datetime,
    default_offset: int,
) -> tuple[list[str], bool, bool, bool, bool]:
    """Сверка Серии: ритм/время/число Вхождений.

    Возвращает (проблемы, дата/время сошлось, слоты сошлись, проверялись ли даты,
    проверялись ли слоты). Даты — ось критики фазы 2 (день недели, время);
    ритм и состав Вхождений — ось слотов.
    """
    problems: list[str] = []
    group = [
        a
        for a in actual
        if a.series_id is not None
        and (exp.title is None or _title_matches(exp.title, a.title))
    ]
    dt_checked = exp.weekday is not None or exp.time is not None
    slots_checked = any(
        (
            exp.title,
            exp.freq,
            exp.interval,
            exp.active,
            exp.occurrences,
            exp.min_occurrences,
            exp.offset_minutes is not None,
            exp.no_offset,
        )
    )
    if not group:
        problems.append(f"Вхождений Серии не найдено: {exp.model_dump(exclude_none=True)}")
        return problems, not dt_checked, not slots_checked, dt_checked, slots_checked
    dt_fail = 0
    slots_fail = 0
    ids = {a.series_id for a in group}
    if len(ids) > 1:
        slots_fail += 1
        problems.append(f"Вхождения разошлись по Сериям: {sorted(i for i in ids if i is not None)}")
    ref = group[0]
    if exp.freq is not None and ref.series_freq != exp.freq:
        slots_fail += 1
        problems.append(f"частота {ref.series_freq!r}, ожидалась {exp.freq!r}")
    if exp.interval is not None and ref.series_interval != exp.interval:
        slots_fail += 1
        problems.append(f"шаг {ref.series_interval!r}, ожидался {exp.interval!r}")
    if exp.active is not None and ref.series_active is not exp.active:
        slots_fail += 1
        problems.append(f"active={ref.series_active!r}, ожидался {exp.active!r}")
    local_tz = now_local.tzinfo
    weekdays = {a.starts_at.astimezone(local_tz).weekday() for a in group}
    if exp.weekday is not None and weekdays != {exp.weekday}:
        dt_fail += 1
        problems.append(f"дни недели Вхождений {sorted(weekdays)}, ожидался {exp.weekday}")
    times = {a.starts_at.astimezone(local_tz).strftime("%H:%M") for a in group}
    if exp.time is not None and times != {exp.time}:
        dt_fail += 1
        problems.append(f"время Вхождений {sorted(times)}, ожидалось {exp.time}")
    if exp.occurrences is not None and len(group) != exp.occurrences:
        slots_fail += 1
        problems.append(f"Вхождений {len(group)}, ожидалось {exp.occurrences}")
    if exp.min_occurrences is not None and len(group) < exp.min_occurrences:
        slots_fail += 1
        problems.append(f"Вхождений {len(group)}, ожидалось не меньше {exp.min_occurrences}")
    for a in group:
        if exp.title is not None and not _title_matches(exp.title, a.title):
            slots_fail += 1
            problems.append(f"заголовок «{a.title}», ожидался «{exp.title}»")
            break
        effective = default_offset if a.offset_minutes is None else a.offset_minutes
        if exp.no_offset and effective != default_offset:
            slots_fail += 1
            problems.append(f"сдвиг {effective}, ожидался дефолт {default_offset}")
            break
        if exp.offset_minutes is not None and effective != exp.offset_minutes:
            slots_fail += 1
            problems.append(f"сдвиг {effective}, ожидался {exp.offset_minutes}")
            break
    return problems, dt_fail == 0, slots_fail == 0, dt_checked, slots_checked


def _reply_matches(expect: Expect, reply: str) -> bool | None:
    """Проверка реплики; None — реплика в ожиданиях кейса не участвовала."""
    if expect.reply_template is not None:
        want = _REPLY_TEMPLATES[expect.reply_template]
        if not (reply == want or reply.startswith(want)):
            return False
    if expect.reply_contains is not None and expect.reply_contains not in reply:
        return False
    if expect.reply_template is not None or expect.reply_contains is not None:
        return True
    return None


def evaluate_case(
    case: Case,
    *,
    node_actual: str | None,
    reply: str,
    actual_events: list[ActualEvent],
    default_offset: int,
    now_local: datetime,
    duration_ms: float,
) -> CaseEvaluation:
    """Свести прогон кейса к метрикам; node — справочно (гейт интента в фазе 3)."""
    failures: list[str] = []
    node_ok = None if case.expect.node is None else case.expect.node == node_actual

    reply_ok = _reply_matches(case.expect, reply)
    if reply_ok is False:
        failures.append("реплика не совпала с ожиданием")

    datetime_checked = False
    datetime_ok = True
    slots_checked = False
    slots_ok = True

    node = case.expect.node
    if case.expect.series is not None:
        mode = "series"
    elif case.expect.events is not None:
        mode = "match"
    elif node == "delete_event":
        mode = "empty"  # Отмена без списка ожиданий = БД должна опустеть
    elif node in ("create_event", "update_event"):
        mode = "match"  # ожиданий нет → создано/изменено быть не должно
    else:
        mode = "skip"

    if mode == "series":
        problems, dt_ok, slots_ok_axis, dt_checked_axis, slots_checked_axis = _match_series(
            case.expect.series,
            actual_events,
            now_local=now_local,
            default_offset=default_offset,
        )
        datetime_checked = dt_checked_axis
        datetime_ok = dt_ok
        slots_checked = slots_checked_axis
        slots_ok = slots_ok_axis
        failures.extend(problems)
    elif mode == "empty":
        datetime_checked = slots_checked = False
        if actual_events:
            slots_checked = True
            slots_ok = False
            failures.append(f"после Отмены остались события: {len(actual_events)}")
    elif mode == "match":
        expected = case.expect.events or []
        problems, count_ok, dt_ok, slots_ok_axis = _match_events(
            expected, actual_events, now_local=now_local, default_offset=default_offset
        )
        datetime_checked = any(_has_dt(e) for e in expected)
        slots_checked = any(_has_slots(e) for e in expected)
        datetime_ok = dt_ok
        slots_ok = slots_ok_axis
        if not count_ok and expected == []:
            # пустой список ожиданий + реальные события: состав — это и есть слоты
            slots_checked = True
            slots_ok = False
        failures.extend(problems)

    return CaseEvaluation(
        case_id=case.id,
        reply=reply,
        duration_ms=duration_ms,
        node_ok=node_ok,
        datetime_checked=datetime_checked,
        datetime_ok=datetime_ok,
        slots_checked=slots_checked,
        slots_ok=slots_ok,
        reply_ok=reply_ok,
        failures=failures,
    )


@dataclass
class EvalReport:
    cases_path: str
    total: int
    cases_ok: int
    node_checked: int
    node_correct: int
    datetime_checked: int
    datetime_critical: int
    slots_checked: int
    slots_exact: int
    tool_calls: int
    tool_calls_valid: int
    durations_ms: list[float]
    evaluations: list[CaseEvaluation]
    model: str
    router_layer: str

    @property
    def node_accuracy(self) -> float | None:
        return self.node_correct / self.node_checked if self.node_checked else None

    @property
    def slots_rate(self) -> float | None:
        return self.slots_exact / self.slots_checked if self.slots_checked else None

    @property
    def tool_call_rate(self) -> float | None:
        return self.tool_calls_valid / self.tool_calls if self.tool_calls else None

    @property
    def latency_p50_ms(self) -> float:
        return _percentile(self.durations_ms, 0.50)

    @property
    def latency_p95_ms(self) -> float:
        return _percentile(self.durations_ms, 0.95)

    def gates(self) -> list[tuple[str, bool, str]]:
        """(название, пройден, деталь) — гейты фазы 2."""
        result: list[tuple[str, bool, str]] = []
        result.append(
            (
                "крит. ошибки даты/времени",
                self.datetime_critical <= GATE_DATETIME_CRITICAL,
                f"{self.datetime_critical} (гейт ≤ {GATE_DATETIME_CRITICAL})",
            )
        )
        if self.slots_rate is not None:
            result.append(
                (
                    "слоты exact-match",
                    self.slots_rate >= GATE_SLOTS_RATE,
                    f"{self.slots_rate:.0%} (гейт ≥ {GATE_SLOTS_RATE:.0%})",
                )
            )
        if self.tool_call_rate is not None:
            result.append(
                (
                    "tool-call валидность",
                    self.tool_call_rate >= GATE_TOOL_CALL_RATE,
                    f"{self.tool_call_rate:.0%} (гейт ≥ {GATE_TOOL_CALL_RATE:.0%})",
                )
            )
        return result

    @property
    def gates_passed(self) -> bool:
        return all(passed for _, passed, _ in self.gates())


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, round(p * (len(ordered) - 1))))
    return ordered[idx]


def _db_url(db_file: Path) -> str:
    return f"sqlite+aiosqlite:///{db_file.resolve().as_posix()}"


def _safe_filename(case_id: str) -> str:
    return _SAFE_ID_RE.sub("_", case_id) or "case"


async def _load_actual_events(factory) -> list[ActualEvent]:
    rows = await repo.find_events(factory, owner_telegram_id=EVALS_CHAT_ID)
    series = {
        s.id: s
        for s in await repo.list_series(
            factory, owner_telegram_id=EVALS_CHAT_ID, active_only=False
        )
    }
    actual: list[ActualEvent] = []
    for row in rows:
        s = series.get(row.series_id) if row.series_id is not None else None
        actual.append(
            ActualEvent(
                title=row.title,
                starts_at=repo.as_utc(row.starts_at),
                offset_minutes=row.reminder_offset_minutes,
                series_id=row.series_id,
                series_freq=s.freq if s is not None else None,
                series_interval=s.interval if s is not None else None,
                series_active=s.active if s is not None else None,
            )
        )
    return actual


async def _run_case(
    case: Case,
    *,
    cfg: Config,
    router,
    counting: CountingLLM,
    date_parser,
    template_db: Path,
    workdir: Path,
    tz,
) -> CaseEvaluation:
    """Один кейс: свежая копия БД → посев → реплики → сверка БД и реплики."""
    db_file = workdir / f"{_safe_filename(case.id)}.db"
    shutil.copy(template_db, db_file)
    engine, factory = create_engine_and_sessions(_db_url(db_file))
    tools = SqliteCalendarTools(factory, cfg.reminders.default_offset_minutes)
    # граф на каждый кейс: pending_deletes живёт в замыкании и не должен перетекать
    graph = build_graph(
        router=router,
        llm=counting,
        tools=tools,
        threshold=cfg.router.threshold,
        layer_name=cfg.router.layer,
        date_parser=date_parser,
    )
    now_local = datetime.now(tz)
    try:
        for seed in case.seed or []:
            await tools.create_event_with_reminder(
                telegram_id=EVALS_CHAT_ID,
                title=seed.title,
                starts_at=seed_moment(seed, now_local),
                reminder_offset_minutes=seed.offset_minutes,
                recurrence=parse_recurrence(seed.recurrence),
            )
        state: dict = {}
        t0 = time.perf_counter()
        for message in case.turns():
            state = await graph.ainvoke({"message": message, "chat_id": EVALS_CHAT_ID})
        duration_ms = (time.perf_counter() - t0) * 1000
        actual = await _load_actual_events(factory)
    finally:
        await engine.dispose()
    return evaluate_case(
        case,
        node_actual=state.get("node"),
        reply=str(state.get("reply") or ""),
        actual_events=actual,
        default_offset=cfg.reminders.default_offset_minutes,
        now_local=now_local,
        duration_ms=duration_ms,
    )


async def run_evals(
    *,
    cases_path: str | Path = "evals/cases.jsonl",
    report_path: str | Path = "docs/evals-report.md",
    config_path: str | Path = "config.yaml",
    limit: int | None = None,
    llm_client: LLMClient | None = None,
) -> EvalReport:
    """Прогнать набор кейсов через реальный стек (LLM + роутер + SQLite) и записать отчёт.

    llm_client — готовый клиент вместо сборки из конфига (исследования, сравнение моделей).
    """
    cases = load_cases(cases_path)
    if limit is not None:
        cases = cases[:limit]
    cfg = load_config(config_path)
    counting = CountingLLM(llm_client if llm_client is not None else LLMClient(cfg.llm))
    router = make_router(cfg, counting)
    date_parser = make_date_parser(cfg, counting)
    tz = get_localzone()
    evaluations: list[CaseEvaluation] = []
    with tempfile.TemporaryDirectory(prefix="calendar-assistant-evals-") as td:
        workdir = Path(td)
        template_db = workdir / "template.db"
        # апгрейд синхронный и внутри зовёт asyncio.run — уводим в поток мимо текущего цикла
        await asyncio.to_thread(_upgrade_db, _db_url(template_db))
        for i, case in enumerate(cases, start=1):
            evaluation = await _run_case(
                case,
                cfg=cfg,
                router=router,
                counting=counting,
                date_parser=date_parser,
                template_db=template_db,
                workdir=workdir,
                tz=tz,
            )
            evaluations.append(evaluation)
            verdict = "ok" if evaluation.ok else "FAIL"
            log.info(
                "evals.case",
                index=i,
                total=len(cases),
                case_id=case.id,
                verdict=verdict,
                duration_ms=round(evaluation.duration_ms),
            )
    report = EvalReport(
        cases_path=str(cases_path),
        total=len(evaluations),
        cases_ok=sum(1 for e in evaluations if e.ok),
        node_checked=sum(1 for e in evaluations if e.node_ok is not None),
        node_correct=sum(1 for e in evaluations if e.node_ok is True),
        datetime_checked=sum(1 for e in evaluations if e.datetime_checked),
        datetime_critical=sum(1 for e in evaluations if e.critical),
        slots_checked=sum(1 for e in evaluations if e.slots_checked),
        slots_exact=sum(1 for e in evaluations if e.slots_checked and e.slots_ok),
        tool_calls=len(counting.calls),
        tool_calls_valid=sum(1 for c in counting.calls if c.valid),
        durations_ms=[e.duration_ms for e in evaluations],
        evaluations=evaluations,
        model=cfg.llm.model,
        router_layer=cfg.router.layer,
    )
    report_file = Path(report_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(render_report(report), encoding="utf-8")
    return report


def render_report(report: EvalReport) -> str:
    """Отчёт markdown: метрики с гейтами, сбойные кейсы, условия прогона."""
    lines = [
        "# Eval-отчёт",
        "",
        f"- Дата прогона: {datetime.now(UTC).astimezone().strftime('%Y-%m-%d %H:%M %Z')}",
        f"- Кейсы: `{report.cases_path}` ({report.total}), прошли: {report.cases_ok}",
        f"- Модель: `{report.model}`, роутер: `{report.router_layer}`",
        "",
        "| Метрика | Значение | Гейт | Статус |",
        "|---|---|---|---|",
    ]
    gate_by_name = {name: (passed, detail) for name, passed, detail in report.gates()}
    rows = [
        (
            "Крит. ошибки даты/времени",
            str(report.datetime_critical),
            f"≤ {GATE_DATETIME_CRITICAL}",
            gate_by_name.get("крит. ошибки даты/времени", (True, ""))[0],
        ),
        (
            "Слоты exact-match",
            f"{report.slots_rate:.0%}" if report.slots_rate is not None else "—",
            f"≥ {GATE_SLOTS_RATE:.0%}",
            gate_by_name.get("слоты exact-match", (True, ""))[0],
        ),
        (
            "Tool-call валидность",
            f"{report.tool_call_rate:.0%}" if report.tool_call_rate is not None else "—",
            f"≥ {GATE_TOOL_CALL_RATE:.0%}",
            gate_by_name.get("tool-call валидность", (True, ""))[0],
        ),
        (
            "Интент роутера (справочно)",
            f"{report.node_accuracy:.0%}" if report.node_accuracy is not None else "—",
            "фаза 3",
            None,
        ),
        (
            "Latency p50 / p95",
            f"{report.latency_p50_ms:.0f} / {report.latency_p95_ms:.0f} мс",
            "—",
            None,
        ),
    ]
    for name, value, gate, passed in rows:
        status = "" if passed is None else ("PASS" if passed else "FAIL")
        lines.append(f"| {name} | {value} | {gate} | {status} |")
    failed = [e for e in report.evaluations if not e.ok]
    lines.extend(["", f"## Сбойные кейсы ({len(failed)})", ""])
    if not failed:
        lines.append("Нет — все кейсы сошлись.")
    for e in failed:
        lines.append(f"- **{e.case_id}**: " + "; ".join(e.failures))
        lines.append(f"  - реплика: {e.reply!r}")
    lines.extend(
        [
            "",
            "## Как перезапустить",
            "",
            "```bash",
            "uv run python scripts/run_evals.py --cases evals/cases.jsonl",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def run_evals_cli(argv: list[str] | None = None) -> int:
    """CLI: 0 — гейты пройдены, 1 — гейт(ы) провалены, 2 — ошибка запуска."""
    parser = argparse.ArgumentParser(description="Прогон evals-кейсов через реальный стек бота")
    parser.add_argument("--cases", default="evals/cases.jsonl", help="путь к JSONL с кейсами")
    parser.add_argument("--report", default="docs/evals-report.md", help="куда записать отчёт")
    parser.add_argument("--config", default="config.yaml", help="конфиг бота (LLM/роутер)")
    parser.add_argument("--limit", type=int, default=None, help="прогнать только первые N кейсов")
    args = parser.parse_args(argv)
    # пайп/перенаправление на Windows даёт cp1251 — символы ≥/≤ не должны ронять печать
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    setup_logging("WARNING", None)
    try:
        report = asyncio.run(
            run_evals(
                cases_path=args.cases,
                report_path=args.report,
                config_path=args.config,
                limit=args.limit,
            )
        )
    except Exception as e:  # CLI-граница: любую ошибку прогона печатаем и возвращаем кодом 2
        print(f"evals: ошибка запуска: {e}")
        return 2
    print(f"кейсы: {report.cases_ok}/{report.total} ok, отчёт: {args.report}")
    for name, passed, detail in report.gates():
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}: {detail}")
    if report.node_accuracy is not None:
        print(f"  [info] интент роутера: {report.node_accuracy:.0%} (гейт в фазе 3)")
    return 0 if report.gates_passed else 1
