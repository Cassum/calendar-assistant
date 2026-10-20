"""Проверка langfuse end-to-end: включить SDK, сделать один LLM-вызов, flush, найти трейс в API.

Запуск: uv run python scripts/check_langfuse.py
Коды выхода: 0 — трейс найден; 3 — ключи не заданы; 4 — трейса в API нет.
"""

from __future__ import annotations

import asyncio
import sys
from datetime import UTC, datetime, timedelta

import httpx

from calendar_assistant import monitoring
from calendar_assistant.config import load_config
from calendar_assistant.llm import LLMClient

TRACE_NAME = "smoke.langfuse-check"
SCHEMA = {"name": "smoke_check", "strict": False, "schema": {"type": "object"}}


async def main() -> int:
    cfg = load_config("config.yaml")
    if not monitoring.setup_langfuse(cfg.langfuse):
        print(
            "langfuse: ключи не заданы (LANGFUSE_PUBLIC_KEY/SECRET_KEY в .env) — трейсы выключены"
        )
        return 3

    llm = LLMClient(cfg.llm)
    with monitoring.span(TRACE_NAME, input={"message": "тестовый вызов для langfuse"}):
        out = await llm.complete_json(
            system="Отвечай строго валидным JSON без пояснений.",
            user='Верни JSON вида {"ok": true}',
            schema=SCHEMA,
        )
    print(f"llm ответ: {out}")
    monitoring.flush_langfuse()
    print("flush выполнен, иду в API langfuse...")

    public_key = cfg.langfuse.public_key.get_secret_value()
    secret_key = cfg.langfuse.secret_key.get_secret_value()
    now = datetime.now(UTC)
    async with httpx.AsyncClient(timeout=30) as client:
        # чтение: Observations API v2 (старый /api/public/traces выведен из эксплуатации)
        resp = await client.get(
            f"{cfg.langfuse.host}/api/public/v2/observations",
            params={
                "fromStartTime": (now - timedelta(hours=1)).isoformat(),
                "toStartTime": (now + timedelta(minutes=5)).isoformat(),
                "name": TRACE_NAME,
                "limit": 5,
                "fields": "core,basic,metrics,usage",
            },
            auth=(public_key, secret_key),
        )
        resp.raise_for_status()
        rows = resp.json().get("data", [])
        if not rows:
            print("ПРОБЛЕМА: наблюдение в API не найдено")
            return 4
        trace_id = rows[0]["traceId"]
        print(f"OK: наблюдение id={rows[0]['id']} traceId={trace_id} name={rows[0].get('name')}")

        # вложенные наблюдения того же трейса — показывает иерархию span/generation
        resp2 = await client.get(
            f"{cfg.langfuse.host}/api/public/v2/observations",
            params={"traceId": trace_id, "limit": 20, "fields": "core,basic,metrics,usage"},
            auth=(public_key, secret_key),
        )
        resp2.raise_for_status()
        for o in resp2.json().get("data", []):
            usage = o.get("usageDetails") or {}
            print(
                f"  - {o.get('type'):10} {o.get('name'):24} "
                f"latency={o.get('latency')}s tokens={usage.get('total')}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
