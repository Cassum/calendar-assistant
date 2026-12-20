from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from calendar_assistant.llm import JsonCompleter as JsonCompleter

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
    """Router contract (the single decision-making seam)."""

    node: str
    confidence: float | None
    reason: str
    layer: Literal["laya", "llm"]


class Router(Protocol):
    async def route(self, message: str) -> Route: ...


def apply_policy(route: Route, threshold: float) -> Route:
    """Application policy (threshold from config), shared by both routers: fail-open."""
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
    """Depends on Config only to choose the implementation; the graph knows only the protocol."""
    if cfg.router.layer == "laya":
        from calendar_assistant.router.laya import LayaRouter

        return LayaRouter()
    from calendar_assistant.router.llm import LLMRouter

    return LLMRouter(completer)
