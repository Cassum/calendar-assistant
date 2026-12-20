from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from calendar_assistant.config import LangfuseConfig
from calendar_assistant.logs import get_logger

log = get_logger(__name__)

_client: Any = None


class _NoopObs:
    """Stub when traces are disabled: same API, no network calls."""

    def update(self, **_: Any) -> None:
        return None

    def end(self, **_: Any) -> None:
        return None


def setup_langfuse(cfg: LangfuseConfig) -> bool:
    """Bare SDK wiring: initialize only when keys are provided.

    False — traces are disabled (keys are absent from .env), everything below works no-op.
    """
    global _client
    if cfg.public_key is None or cfg.secret_key is None:
        return False
    from langfuse import Langfuse

    _client = Langfuse(
        public_key=cfg.public_key.get_secret_value(),
        secret_key=cfg.secret_key.get_secret_value(),
        host=cfg.host,
    )
    log.info("langfuse.enabled", host=cfg.host)
    return True


def flush_langfuse() -> None:
    if _client is None:
        return
    try:
        _client.flush()
    except Exception as e:
        log.warning("langfuse.flush_error", error=str(e))


@contextmanager
def _observation(kind: str, name: str, **kwargs: Any) -> Iterator[Any]:
    if _client is None:
        yield _NoopObs()
        return
    with _client.start_as_current_observation(name=name, as_type=kind, **kwargs) as obs:
        yield obs


def span(name: str, *, input: Any = None) -> Any:
    """Top-level span (user message) — the root of the trace."""
    return _observation("span", name, input=input)


def generation(
    name: str,
    *,
    input: Any = None,
    model: str | None = None,
    usage_details: dict | None = None,
) -> Any:
    """A single LLM call: latency is taken from the trace, input/output and usage are ours."""
    return _observation(
        "generation",
        name,
        input=input,
        model=model,
        usage_details=usage_details,
    )
