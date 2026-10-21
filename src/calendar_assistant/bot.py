from __future__ import annotations

from aiogram import Dispatcher, F
from aiogram.filters import Command, CommandStart
from aiogram.types import Message

from calendar_assistant import monitoring
from calendar_assistant.logs import get_logger

log = get_logger(__name__)

TEMPLATE_START = (
    "Я создаю события календаря и напоминаю о них. "
    "Напиши, например: «Встреча с Иваном завтра в 15:00, напомни за полчаса». "
    "Команда /help — что я умею."
)
TEMPLATE_HELP = (
    "Я создаю события календаря и напоминаю о них.\n"
    "Примеры:\n"
    "• «Встреча с Иваном завтра в 15:00, напомни за полчаса» — создать событие\n"
    "• «Пельмени через 15 минут» — тоже создать: дело и время, глагол не нужен\n"
    "• «Стендап каждый понедельник в 10:00» — создать серию\n"
    "• «Что у меня сегодня?» / «Что у меня 22.10?» — прочитать события\n"
    "• «Перенеси встречу на пятницу в 14:00» — изменить событие\n"
    "• «Отмени стендап в понедельник» — отменить одно вхождение\n"
    "• «Отмени всё завтра» — отменить несколько (спрошу подтверждение)"
)
TEMPLATE_INTERNAL_ERROR = "Что-то пошло не так. Попробуй ещё раз."


def build_dispatcher(graph) -> Dispatcher:
    """Диспетчер поверх уже собранного графа — сообщение → graph.ainvoke → reply."""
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
