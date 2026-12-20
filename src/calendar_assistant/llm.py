from __future__ import annotations

import asyncio
import json
from typing import Protocol

from openai import AsyncOpenAI, BadRequestError

from calendar_assistant import monitoring
from calendar_assistant.config import LLMConfig
from calendar_assistant.logs import get_logger

log = get_logger(__name__)

_MAX_ATTEMPTS = 3
_EMPTY_PAUSE_SECONDS = 1.0


class JsonCompleter(Protocol):
    """Minimal seam to the LLM: JSON by schema. Implemented in llm.py.

    The seam is shared by the router, date parsing and the graph: replaced without
    touching the nodes.
    """

    async def complete_json(self, *, system: str, user: str, schema: dict) -> dict: ...


def _usage_details(resp) -> dict | None:
    u = getattr(resp, "usage", None)
    if u is None:
        return None
    return {
        "input": u.prompt_tokens,
        "output": u.completion_tokens,
        "total": u.total_tokens,
    }


class LLMClient:
    """JSON responses via an OpenAI-compatible API (cloud or Ollama).

    Implements JsonCompleter (the router seam) and the graph's Llm (event fields).
    Each call is a separate generation in langfuse (when traces are enabled).
    """

    def __init__(self, cfg: LLMConfig):
        self._client = AsyncOpenAI(
            base_url=cfg.base_url,
            api_key=cfg.api_key.get_secret_value(),
            timeout=cfg.timeout,
            max_retries=2,
        )
        self._model = cfg.model
        self._temperature = cfg.temperature
        self._timeout = cfg.timeout
        # Ollama on /v1 enables thinking for think models (qwen3.5 etc.):
        # +500 reasoning tokens per response, minute-long delays and timeouts -> disable it.
        self._extra_body = (
            {"reasoning_effort": "none"} if cfg.provider == "ollama" else None
        )
        self._schema_rejected = False

    async def _create(self, *, system: str, user: str, response_format: dict | None):
        if (
            response_format is not None
            and response_format.get("type") == "json_schema"
            and self._schema_rejected
        ):
            response_format = {"type": "json_object"}
        payload = {
            "model": self._model,
            "temperature": self._temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if self._extra_body:
            payload["extra_body"] = self._extra_body
        if response_format is not None:
            payload["response_format"] = response_format
        attempt = 0
        while attempt < _MAX_ATTEMPTS:
            try:
                resp = await asyncio.wait_for(
                    self._client.chat.completions.create(**payload),
                    timeout=self._timeout,
                )
            except BadRequestError:
                if (
                    payload.get("response_format", {}).get("type") != "json_schema"
                    or self._schema_rejected
                ):
                    raise
                log.warning("llm.json_schema_rejected", model=self._model)
                self._schema_rejected = True
                payload["response_format"] = {"type": "json_object"}
                continue
            attempt += 1
            content = (resp.choices[0].message.content or "").strip()
            if content:
                return resp, content
            log.warning("llm.empty_content", attempt=attempt, model=self._model)
            if attempt < _MAX_ATTEMPTS:
                await asyncio.sleep(_EMPTY_PAUSE_SECONDS)
        raise RuntimeError(f"пустой ответ LLM после {_MAX_ATTEMPTS} попыток ({self._model})")

    async def complete_json(self, *, system: str, user: str, schema: dict) -> dict:
        with monitoring.generation(
            "llm.complete_json",
            input={"system": system, "user": user},
            model=self._model,
        ) as gen:
            resp, content = await self._create(
                system=system,
                user=user,
                response_format={"type": "json_schema", "json_schema": schema},
            )
            data = json.loads(content)
            gen.update(output=data, usage_details=_usage_details(resp))
            return data
