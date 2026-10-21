# calendar-assistant

Telegram-бот: создаёт события календаря по реплике на русском и присылает напоминания
в указанный момент. Работает поверх OpenAI-совместимого LLM API — облачного
(openrouter/openai) или локальной ollama; решение о ветке выполнения принимает Роутер
(laya или LLM — переключается в конфиге).

## Примеры запросов

- «Встреча с Иваном завтра в 15:00, напомни за полчаса» — создание события с напоминанием
- «Через 30 минут кофе с коллегой» — событие относительно текущего момента
- «Пельмени через 15 минут», «Таблетки ежедневно в 11» — короткая реплика без глагола: тоже напоминание, сдвиг нулевой
- «Что у меня завтра?» / «Что у меня завтра про стоматолога?» — чтение событий
- «Перенести встречу на послезавтра» / «Переименуй встречу в Планёрку» — правка
- «Отмени всё завтра» — при нескольких кандидатах бот спросит подтверждение («да»/«нет»)

Команда `/help` показывает справку: что бот умеет и как с ним говорить.

## Быстрый старт (Docker)

```bash
cp .env.example .env      # заполни BOT_TOKEN (от @BotFather) и LLM_API_KEY
cp config.example.yaml config.yaml   # выбери провайдер/модель/роутер
docker compose up -d --build
docker compose logs -f bot
```

БД живёт в named volume `bot-data` (в контейнере `/app/data/calendar.db`), HF-кэш
модели laya — в volume `hf-cache`; миграции применяются автоматически при старте.

Если ollama работает **на хосте**, а в `config.yaml` выбран `provider: ollama`, — укажи
адрес хоста при запуске:

```bash
LLM_BASE_URL=http://host.docker.internal:11434/v1 docker compose up -d --build
```

Для облачного LLM (openrouter/openai) `LLM_BASE_URL` не нужен — работает как есть.

## Локальный запуск

```bash
uv sync
uv run calendar-assistant
```

Требуются заполненные `.env` и `config.yaml` (см. быстрый старт). Точка входа сама
прогоняет миграции и стартует polling Telegram.

## Конфигурация

`config.yaml` (не в git; образец — `config.example.yaml`):

- `llm.provider` — `openai` (openrouter/openai и совместимые) или `ollama`;
- `llm.model` — модель провайдера (`openai/gpt-4o-mini`, `qwen3.5:4b`, ...);
- `router.layer` — `llm` или `laya`; `router.threshold` — порог уверенности;
- `dates.layer` — `hybrid` (код разбирает дату сам, LLM уточняет день), `code` или `llm`;
- `reminders.tick_seconds` — как часто рассылатель проверяет наступившие Напоминания.

Ключи и переопределения — в `.env` (образец: `.env.example`):

- `BOT_TOKEN`, `LLM_API_KEY` — обязательные (для ollama ключ не нужен);
- `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` — включают трейсы (опционально);
- `DATABASE_URL`, `LLM_BASE_URL` — переопределения для Docker-окружения.

## Eval

Прогон фиксированного набора русских реплик через реальный стек (LLM + роутер + SQLite)
со сверкой ожиданий:

```bash
uv run python scripts/run_evals.py                # весь набор
uv run python scripts/run_evals.py --limit 5      # дымовой прогон
```

Кейсы лежат в `evals/cases.jsonl` (одна JSON-запись на строку), отчёт пишется в
`docs/evals-report.md`. Гейты фазы 2: ноль критических ошибок даты/времени, слоты
exact-match ≥ 90%, валидность tool-call ≥ 95%; интент роутера и latency — справочно.
Каждый кейс: `message` (или `messages` для диалога с подтверждением), опциональный `seed`
(события, посаженные напрямую в БД) и `expect` (ожидаемый узел, события, реплика).

## Тесты и линт

```bash
uv run pytest -q
uv run ruff check .
```

## Langfuse (опционально)

При заполненных `LANGFUSE_*` ключах бот пишет трейсы сообщений и генерации LLM —
удобно для отчёта по курсу (latency, ход рассуждения). Облачный free tier или
self-hosted — на выбор; детали контура — в `docs/PLAN.md`.
