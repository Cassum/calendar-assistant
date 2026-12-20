from __future__ import annotations

from aiogram import Dispatcher, F
from aiogram.filters import Command, CommandStart
from aiogram.types import Message

from calendar_assistant import monitoring
from calendar_assistant.logs import get_logger

log = get_logger(__name__)

TEMPLATE_START = (
    "Привет! Я — твой календарь в Telegram: скажешь, что и когда, — запомню и напомню.\n"
    "Например: «пельмени через 15 минут» или «стендап каждый понедельник в 10:00».\n"
    "/help — что я ещё умею."
)
TEMPLATE_HELP = (
    "Я — календарь в Telegram: запоминаю встречи и напоминаю о них.\n"
    "\n"
    "Сказать можно как угодно: «встреча с Иваном завтра в 15:00» или совсем коротко — "
    "«пельмени через 15 минут». С повтором — «стендап каждый понедельник в 10:00», "
    "«таблетки ежедневно в 11».\n"
    "\n"
    "Напомнить заранее: «обед в 12:00, напомни за 30 минут» — напомню за полчаса до.\n"
    "\n"
    "Показать, что запланировано: «что у меня завтра?», «что в понедельник?», "
    "«что 22.10?».\n"
    "\n"
    "Поправить: «перенеси встречу с Иваном на пятницу», «измени время у стендапа на 14:30», "
    "«переименуй планёрку в Совещание».\n"
    "\n"
    "Отменить: «отмени стендап» — отменю целиком, по будущим дням напоминать не буду; "
    "«отмени всё завтра» — всё разом, спрошу подтверждение.\n"
    "\n"
    "Если я понял не так — скажи «отмени» или «перенеси», поправим."
)
TEMPLATE_INTERNAL_ERROR = "Что-то пошло не так. Попробуй ещё раз."


def build_dispatcher(graph) -> Dispatcher:
    """Dispatcher over an already assembled graph — message → graph.ainvoke → reply."""
    dp = Dispatcher()

    @dp.message(CommandStart())
    async def on_start(message: Message) -> None:
        await message.answer(TEMPLATE_START)

    @dp.message(Command("help"))
    async def on_help(message: Message) -> None:
        await message.answer(TEMPLATE_HELP)

    @dp.message(F.text)
    async def on_text(message: Message) -> None:
        text = message.text or ""
        with monitoring.span(
            "handle_message", input={"chat_id": message.chat.id, "text": text}
        ) as trace:
            try:
                result = await graph.ainvoke({"message": text, "chat_id": message.chat.id})
            except Exception as e:
                log.error("bot.graph_error", error=str(e), message=text)
                trace.update(output=TEMPLATE_INTERNAL_ERROR, level="ERROR")
                await message.answer(TEMPLATE_INTERNAL_ERROR)
                return
            reply = str(result.get("reply") or TEMPLATE_INTERNAL_ERROR)
            trace.update(output=reply)
        log.info("bot.reply", chat_id=message.chat.id, node=result.get("node"), reply=reply)
        await message.answer(reply)

    return dp
