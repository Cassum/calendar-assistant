from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

NODE_CREATE_EVENT = "create_event"
NODE_READ_EVENTS = "read_events"
NODE_UPDATE_EVENT = "update_event"
NODE_DELETE_EVENT = "delete_event"
NODE_UNRECOGNIZED = "unrecognized"
KNOWN_NODES = frozenset(
    {
        NODE_CREATE_EVENT,
        NODE_READ_EVENTS,
        NODE_UPDATE_EVENT,
        NODE_DELETE_EVENT,
        NODE_UNRECOGNIZED,
    }
)


@dataclass(frozen=True)
class Route:
    """Контракт Роутера (единственный шов принятия решений)."""

    node: str
    confidence: float | None
    reason: str
    layer: Literal["laya", "llm"]


class Router(Protocol):
    async def route(self, message: str) -> Route: ...


class JsonCompleter(Protocol):
    """Минимальный шов к LLM: JSON по схеме. Реализуется в llm.py."""

    async def complete_json(self, *, system: str, user: str, schema: dict) -> dict: ...


def apply_policy(route: Route, threshold: float) -> Route:
    """Политика приложения (порог в конфиге), единая для обоих роутеров: fail-open."""
    if route.node not in KNOWN_NODES:
        return Route(
            node=NODE_UNRECOGNIZED,
            confidence=route.confidence,
            reason=f"неизвестная метка {route.node!r}; {route.reason}",
            layer=route.layer,
        )
    if route.confidence is not None and route.confidence < threshold:
        return Route(
            node=NODE_UNRECOGNIZED,
            confidence=route.confidence,
            reason=f"confidence {route.confidence} < порога {threshold}; {route.reason}",
            layer=route.layer,
        )
    return route


def make_router(cfg, completer: JsonCompleter) -> Router:
    """Зависимость от Config только ради выбора реализации; граф знает только протокол."""
    if cfg.router.layer == "laya":
        from calendar_assistant.router.laya import LayaRouter

        return LayaRouter()
    from calendar_assistant.router.llm import LLMRouter

    return LLMRouter(completer)
