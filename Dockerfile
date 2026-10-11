# syntax=docker/dockerfile:1

FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim

# tzdata — чтобы TZ из docker-compose (Europe/Moscow) реально применялся
RUN apt-get update \
    && apt-get install -y --no-install-recommends tzdata \
    && rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Сначала только манифесты — слой зависимостей кэшируется, пока не меняются пакеты.
# uv.lock в контексте нет (он в uv-workspace вне репо), резолв идёт из pyproject.toml;
# для linux там закреплён pytorch-cpu index — CUDA-torch (~7 ГБ) в образ не попадает.
COPY pyproject.toml README.md ./
RUN uv sync --no-dev --no-install-project

# alembic.ini нужен в CWD: main() ищет его первым при старте и прогоняет миграции
COPY alembic.ini ./
COPY alembic ./alembic
COPY config.example.yaml ./
COPY src ./src

RUN uv sync --no-dev

CMD ["calendar-assistant"]
