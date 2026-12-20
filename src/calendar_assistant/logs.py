from __future__ import annotations

import logging
import sys
from pathlib import Path

import structlog

_HANDLER_NAME = "calendar-assistant-json"
_FILE_LEVEL = logging.INFO


class _DemoteSchedulerChatter(logging.Filter):
    """Scheduler info chatter («Job … executed successfully») → debug.

    The filter lives on the APScheduler emitter logger: parent filters do not
    apply on propagate (the record reaches the handlers as created), and we
    cannot change the level at the call site — it is hardcoded in APScheduler.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno == logging.INFO:
            record.levelno = logging.DEBUG
            record.levelname = "DEBUG"
        return True


def _quiet_scheduler() -> None:
    """Silence APScheduler info noise: a tick twice a minute, not a bot event."""
    names = {n for n in logging.root.manager.loggerDict if n.startswith("apscheduler.executors.")}
    names.add("apscheduler.executors.default")
    for name in names:
        logger = logging.getLogger(name)
        if not any(isinstance(f, _DemoteSchedulerChatter) for f in logger.filters):
            logger.addFilter(_DemoteSchedulerChatter())


def setup_logging(level: str = "INFO", log_file: str | Path | None = None) -> None:
    """JSON logs to stdout and (optionally) to a file — the same line in both places.

    structlog sends event_dict through the stdlib rail; each handler renders it
    with its own ProcessorFormatter: the file is written as utf-8 so Cyrillic
    does not crash on Windows.
    Handler levels are explicit: stdout — per config (with log_level: DEBUG
    debug is visible), file — always info and above.
    """
    level_num = getattr(logging, level.upper(), logging.INFO)
    formatter = structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.JSONRenderer(),
        ],
    )

    root = logging.getLogger()
    root.setLevel(level_num)
    for h in [h for h in root.handlers if h.get_name() == _HANDLER_NAME]:
        root.removeHandler(h)
        h.close()

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    stream_handler.set_name(_HANDLER_NAME)
    stream_handler.setLevel(level_num)
    root.addHandler(stream_handler)

    if log_file:
        p = Path(log_file)
        if p.parent != Path("."):
            p.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(p, encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.set_name(_HANDLER_NAME)
        file_handler.setLevel(_FILE_LEVEL)
        root.addHandler(file_handler)

    _quiet_scheduler()

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.make_filtering_bound_logger(level_num),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)
