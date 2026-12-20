from __future__ import annotations

import json
import logging

from calendar_assistant.logs import get_logger, setup_logging


def _lines(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


class TestSetupLogging:
    def test_structlog_event_written_to_file(self, tmp_path):
        log_file = tmp_path / "bot.log"
        setup_logging("INFO", log_file)
        get_logger("test.file").info("probe.event", chat_id=42, текст="встреча")
        events = _lines(log_file)
        hit = [e for e in events if e.get("event") == "probe.event"]
        assert hit, f"probe.event не найден в {events}"
        assert hit[0]["chat_id"] == 42
        assert hit[0]["текст"] == "встреча"
        assert hit[0]["level"] == "info"
        assert "_record" not in hit[0]

    def test_foreign_stdlib_record_does_not_break(self, tmp_path):
        log_file = tmp_path / "bot.log"
        setup_logging("INFO", log_file)
        logging.getLogger("aiogram").info("чужая запись из стороннего логгера")
        events = _lines(log_file)
        assert any("чужая запись" in str(e.get("event", "")) for e in events), events

    def test_no_file_when_disabled(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        setup_logging("INFO", None)
        get_logger("test.nofile").info("only.stdout.event")
        assert not (tmp_path / "bot.log").exists()

    def test_rerun_does_not_duplicate_handlers(self, tmp_path):
        log_file = tmp_path / "bot.log"
        setup_logging("INFO", log_file)
        setup_logging("INFO", log_file)
        get_logger("test.once").info("single.event")
        events = [e for e in _lines(log_file) if e.get("event") == "single.event"]
        assert len(events) == 1


class TestSchedulerChatter:
    """Scheduler chatter («Job … executed successfully») goes to debug and is not written
    to output."""

    def test_scheduler_chatter_not_in_file(self, tmp_path):
        log_file = tmp_path / "bot.log"
        setup_logging("INFO", log_file)
        logging.getLogger("apscheduler.executors.default").info('Job "_tick" executed successfully')
        get_logger("test.sent").info("reminders.sent", reminder_id=7)
        events = _lines(log_file)
        assert [e for e in events if e.get("event") == "reminders.sent"]
        assert not [e for e in events if "executed successfully" in str(e.get("event", ""))]

    def test_scheduler_chatter_not_in_stdout(self, tmp_path, capsys):
        log_file = tmp_path / "bot.log"
        setup_logging("INFO", log_file)
        logging.getLogger("apscheduler.executors.default").info('Job "_tick" executed successfully')
        assert "executed successfully" not in capsys.readouterr().out

    def test_debug_visible_in_stdout_but_not_in_file(self, tmp_path, capsys):
        """With log_level: DEBUG, debug is visible in stdout but not written to the file."""
        log_file = tmp_path / "bot.log"
        setup_logging("DEBUG", log_file)
        get_logger("test.debug").debug("debug.event")
        assert "debug.event" in capsys.readouterr().out
        assert not [e for e in _lines(log_file) if e.get("event") == "debug.event"]

    def test_file_keeps_info_and_above_only(self, tmp_path):
        log_file = tmp_path / "bot.log"
        setup_logging("DEBUG", log_file)
        get_logger("test.debug").debug("debug.event")
        get_logger("test.info").info("info.event")
        events = [e.get("event") for e in _lines(log_file)]
        assert "info.event" in events
        assert "debug.event" not in events


def test_alembic_does_not_reconfigure_root(tmp_path):
    """Migrations must not override the root logger: fileConfig installs a handler
    without a level there."""
    from calendar_assistant import _upgrade_db

    setup_logging("INFO", tmp_path / "bot.log")
    root = logging.getLogger()
    before = list(root.handlers)
    _upgrade_db(f"sqlite+aiosqlite:///{(tmp_path / 'm.db').as_posix()}")
    assert list(root.handlers) == before
