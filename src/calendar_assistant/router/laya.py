from __future__ import annotations

import asyncio

from calendar_assistant.logs import get_logger
from calendar_assistant.router import (
    KNOWN_NODES,
    NODE_UNRECOGNIZED,
    Route,
)

log = get_logger(__name__)

QUESTION_ID = "intent"
INSTRUCTIONS = (
    "Какую задачу выполняет сообщение пользователя Telegram-бота календаря "
    "и напоминаний?"
)
CRITERIA = {
    "create_event": (
        "создать, запланировать новое событие или напоминание; "
        "«встреча с Иваном завтра в 15:00», «напомни купить кота»"
    ),
    "read_events": (
        "показать сохранённые события, в том числе вопросами о расписании: "
        "«покажи встречи», «что у меня завтра», «что в пятницу», "
        "«какие события сохранены?», «что запланировано на завтра?»"
    ),
    "update_event": "изменить существующее событие: перенести, сдвинуть, переименовать",
    "delete_event": "отменить, удалить, убрать существующее событие",
    "unrecognized": (
        "не про события календаря: «привет», «спасибо», разговор, "
        "погода, новости, мусор"
    ),
}


class LayaRouter:
    """Router on laya (System 1, CPU, outside VRAM).

    Only the multilingual checkpoint is loaded (~0.6 GB, downloaded on first run).
    predict is synchronous and CPU-bound, hence asyncio.to_thread.
    """

    def __init__(self, agent=None, model_id: str = "convaiinnovations/laya"):
        if agent is None:
            import laya

            log.info("laya.loading_model", model_id=model_id)
            agent = laya.load(model_id, subfolder="multilingual")
        self._agent = agent

    async def route(self, message: str) -> Route:
        return await asyncio.to_thread(self._route_sync, message)

    def _route_sync(self, message: str) -> Route:
        try:
            result = self._agent.predict(
                message,
                {QUESTION_ID: {"type": "choice",
                                "instructions": INSTRUCTIONS,
                                "criteria": CRITERIA}},
            )
            answer = result["answers"][QUESTION_ID]
            node = answer["choice"]
            confidence = answer.get("answer_confidence")
            log.debug("route.laya_debug", result=result)
        except Exception as e:
            log.warning("route.laya_error", error=str(e))
            return Route(NODE_UNRECOGNIZED, None, f"ошибка laya-роутера: {e}", "laya")
        if node not in KNOWN_NODES:
            return Route(NODE_UNRECOGNIZED, confidence, f"метка вне enum: {node!r}", "laya")
        return Route(str(node), confidence, f"laya choice={node}", "laya")
