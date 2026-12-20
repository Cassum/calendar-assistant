from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from calendar_assistant.date_parser import (
    CodeDateParser,
    HybridDateParser,
    LlmDateParser,
    _grounded,
    make_date_parser,
)

NOW = datetime(2026, 10, 21, 12, 0, tzinfo=UTC)
MOSCOW = ZoneInfo("Europe/Moscow")


class FakeCompleter:
    """LLM date-parsing response — a pre-set dictionary keyed by phrase."""

    def __init__(self, payload=None, error=False):
        self._payload = payload
        self._error = error
        self.calls: list[dict] = []

    async def complete_json(self, *, system: str, user: str, schema: dict) -> dict:
        self.calls.append({"system": system, "user": user, "schema": schema})
        if self._error:
            raise RuntimeError("llm boom")
        return dict(self._payload or {})


class TestCodeDateParser:
    async def test_parses_relative_day(self):
        parsed = await CodeDateParser().parse("встреча завтра в 15:00", NOW)
        assert parsed.dt is not None
        local = parsed.dt.astimezone(MOSCOW)
        assert (local.day, local.hour, local.minute) == (22, 15, 0)
        assert parsed.has_date is True

    async def test_rhythm_without_day_has_no_date(self):
        parsed = await CodeDateParser().parse("каждый день в 8:00", NOW)
        assert parsed.has_date is False
        assert parsed.dt is not None

    async def test_absent_date_returns_none(self):
        parsed = await CodeDateParser().parse("привет как дела", NOW)
        assert parsed.dt is None
        assert parsed.has_date is False

    async def test_numeric_date_without_year_is_read_as_day_month(self):
        """«22.10» — the code does not parse it, so the day stays unknown (that is the
        LLM's job)."""
        parsed = await CodeDateParser().parse("встреча 22.10 в 15:00", NOW)
        assert parsed.has_date is False


class TestLlmDateParser:
    async def test_uses_llm_day_and_time(self):
        completer = FakeCompleter(
            {
                "date": "2026-10-22",
                "time": "15:00",
                "has_date": True,
                "has_time": True,
                "phrase": "22.10 в 15:00",
            }
        )
        parsed = await LlmDateParser(completer).parse("встреча 22.10 в 15:00", NOW)
        assert parsed.dt is not None
        local = parsed.dt.astimezone(MOSCOW)
        assert (local.day, local.hour, local.minute) == (22, 15, 0)

    async def test_ungrounded_answer_is_rejected(self):
        """The LLM made up a date that is not in the message — we do not trust it."""
        completer = FakeCompleter(
            {
                "date": "2026-11-30",
                "time": None,
                "has_date": True,
                "has_time": False,
                "phrase": "30 ноября",
            }
        )
        parsed = await LlmDateParser(completer).parse("встреча 22.10", NOW)
        assert parsed.dt is None

    async def test_llm_error_is_not_fatal(self):
        completer = FakeCompleter(error=True)
        parsed = await LlmDateParser(completer).parse("встреча завтра", NOW)
        assert parsed.dt is None

    async def test_prompt_mentions_current_moment(self):
        completer = FakeCompleter()
        await LlmDateParser(completer).parse("встреча", NOW)
        assert "Сейчас:" in completer.calls[0]["user"]


class TestHybridDateParser:
    async def test_trusted_code_answer_is_not_asked_again(self):
        """Code parses rhythms and relative dates — we do not call the LLM."""
        completer = FakeCompleter()
        parser = HybridDateParser(CodeDateParser(), LlmDateParser(completer))
        parsed = await parser.parse("завтра в 15:00", NOW)
        assert parsed.dt is not None
        assert completer.calls == []

    async def test_unknown_format_goes_to_llm(self):
        completer = FakeCompleter(
            {
                "date": "2026-10-22",
                "time": "15:00",
                "has_date": True,
                "has_time": True,
                "phrase": "22.10 в 15:00",
            }
        )
        parser = HybridDateParser(CodeDateParser(), LlmDateParser(completer))
        parsed = await parser.parse("встреча 22.10 в 15:00", NOW)
        assert parsed.dt is not None
        assert parsed.dt.astimezone(MOSCOW).day == 22
        assert len(completer.calls) == 1

    async def test_code_time_wins_over_llm_day(self):
        """The time given in the message stays as is; the LLM refines the day."""
        completer = FakeCompleter(
            {
                "date": "2026-10-22",
                "time": "09:00",
                "has_date": True,
                "has_time": True,
                "phrase": "22.10",
            }
        )
        parser = HybridDateParser(CodeDateParser(), LlmDateParser(completer))
        parsed = await parser.parse("встреча 22.10 в 15:00", NOW)
        local = parsed.dt.astimezone(MOSCOW)
        assert (local.day, local.hour, local.minute) == (22, 15, 0)

    async def test_llm_failure_leaves_code_answer(self):
        completer = FakeCompleter(error=True)
        parser = HybridDateParser(CodeDateParser(), LlmDateParser(completer))
        parsed = await parser.parse("встреча 22.10 в 15:00", NOW)
        assert parsed.dt is not None
        assert parsed.has_date is False


class TestMakeDateParser:
    def test_layer_code_ignores_llm(self):
        cfg = _cfg("code")
        parser = make_date_parser(cfg, FakeCompleter())
        assert isinstance(parser, CodeDateParser)

    def test_layer_llm_is_llm_parser(self):
        cfg = _cfg("llm")
        parser = make_date_parser(cfg, FakeCompleter())
        assert isinstance(parser, LlmDateParser)

    def test_layer_hybrid_is_hybrid(self):
        cfg = _cfg("hybrid")
        parser = make_date_parser(cfg, FakeCompleter())
        assert isinstance(parser, HybridDateParser)


def _cfg(layer: str):
    class Cfg:
        class dates:
            pass

    cfg = Cfg()
    cfg.dates.layer = layer
    return cfg


class TestGrounded:
    def test_phrase_in_message(self):
        assert _grounded("22.10 в 15:00", "встреча 22.10 в 15:00") is True

    def test_same_numbers_other_format(self):
        assert _grounded("22 октября", "встреча 22.10") is True

    def test_foreign_numbers_rejected(self):
        assert _grounded("30 ноября", "встреча 22.10") is False

    def test_no_phrase_rejected(self):
        assert _grounded(None, "встреча 22.10") is False
