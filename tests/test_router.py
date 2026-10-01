from __future__ import annotations

import pytest

from calendar_assistant.router import (
    NODE_CREATE_EVENT,
    NODE_UNRECOGNIZED,
    Route,
    apply_policy,
)
from calendar_assistant.router.laya import LayaRouter
from calendar_assistant.router.llm import LLMRouter


class TestApplyPolicy:
    def test_unknown_label_fails_open(self):
        r = Route("banana", 0.9, "метка вне enum", "laya")
        out = apply_policy(r, threshold=0.5)
        assert out.node == NODE_UNRECOGNIZED
        assert out.confidence == 0.9
        assert out.layer == "laya"
        assert "banana" in out.reason

    def test_low_confidence_rejected(self):
        r = Route(NODE_CREATE_EVENT, 0.3, "", "laya")
        out = apply_policy(r, threshold=0.5)
        assert out.node == NODE_UNRECOGNIZED
        assert out.confidence == 0.3

    def test_confidence_at_threshold_passes(self):
        r = Route(NODE_CREATE_EVENT, 0.5, "", "laya")
        assert apply_policy(r, threshold=0.5).node == NODE_CREATE_EVENT

    def test_none_confidence_not_gated(self):
        """Облачная LLM: честное None — порог не применяется."""
        r = Route(NODE_CREATE_EVENT, None, "", "llm")
        out = apply_policy(r, threshold=0.9)
        assert out.node == NODE_CREATE_EVENT
        assert out.confidence is None


class FakeCompleter:
    def __init__(self, result=None, raise_exc=None):
        self.result = result
        self.raise_exc = raise_exc

    async def complete_json(self, *, system, user, schema):
        if self.raise_exc:
            raise self.raise_exc
        return self.result


class TestLLMRouter:
    async def test_valid_route(self):
        router = LLMRouter(
            FakeCompleter({"node": NODE_CREATE_EVENT, "reason": "просьба создать встречу"})
        )
        r = await router.route("Встреча с Иваном завтра в 15:00")
        assert r.node == NODE_CREATE_EVENT
        assert r.confidence is None
        assert r.layer == "llm"

    async def test_llm_error_fails_open(self):
        router = LLMRouter(FakeCompleter(raise_exc=RuntimeError("boom")))
        r = await router.route("что-то")
        assert r.node == NODE_UNRECOGNIZED
        assert r.confidence is None
        assert "boom" in r.reason

    async def test_label_out_of_enum(self):
        router = LLMRouter(FakeCompleter({"node": "delete_all", "reason": "?"}))
        r = await router.route("отмени всё")
        assert r.node == NODE_UNRECOGNIZED

    async def test_not_a_dict(self):
        router = LLMRouter(FakeCompleter("мусор вместо JSON"))
        r = await router.route("привет")
        assert r.node == NODE_UNRECOGNIZED


class FakeAgent:
    def __init__(self, answer=None, raise_exc=None):
        self.answer = answer
        self.raise_exc = raise_exc

    def predict(self, state, questions, **kwargs):
        if self.raise_exc:
            raise self.raise_exc
        return {"model": "fake", "answers": {"intent": self.answer}, "usage": {}}


class TestLayaRouter:
    def test_valid_route_with_confidence(self):
        agent = FakeAgent(
            {"type": "choice", "choice": NODE_CREATE_EVENT, "answer_confidence": 0.87}
        )
        router = LayaRouter(agent=agent)
        r = router._route_sync("Встреча с Иваном")
        assert r.node == NODE_CREATE_EVENT
        assert r.confidence == 0.87
        assert r.layer == "laya"

    def test_low_confidence_passes_through_policy(self):
        agent = FakeAgent(
            {"type": "choice", "choice": NODE_CREATE_EVENT, "answer_confidence": 0.2}
        )
        router = LayaRouter(agent=agent)
        out = apply_policy(router._route_sync("смайл :)"), threshold=0.5)
        assert out.node == NODE_UNRECOGNIZED

    def test_unknown_choice_fails_open(self):
        agent = FakeAgent({"type": "choice", "choice": "cancel", "answer_confidence": 0.99})
        router = LayaRouter(agent=agent)
        r = router._route_sync("отмени всё")
        assert r.node == NODE_UNRECOGNIZED

    def test_agent_error_fails_open(self):
        router = LayaRouter(agent=FakeAgent(raise_exc=RuntimeError("no weights")))
        r = router._route_sync("привет")
        assert r.node == NODE_UNRECOGNIZED
        assert "no weights" in r.reason

    @pytest.mark.skipif(True, reason="качает веса; включается вручную для прогона на живой laya")
    async def test_live_laya(self):
        router = LayaRouter()
        r = await router.route("Встреча с Иваном завтра в 15:00")
        assert r.node in {NODE_CREATE_EVENT, NODE_UNRECOGNIZED}
