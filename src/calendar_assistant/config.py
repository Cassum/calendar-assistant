from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr, ValidationError, model_validator


class ConfigError(RuntimeError):
    """Конфигурация неполная или некорректна — падаем сразу при старте, а не посреди работы."""


class BotConfig(BaseModel):
    token: SecretStr


# Дефолтные адреса OpenAI-совместимого API по провайдерам
_DEFAULT_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "ollama": "http://localhost:11434/v1",
    "yandex": "https://ai.api.cloud.yandex.net/v1",
}
# Ollama ключ не проверяет, но SDK требует непустую строку
_OLLAMA_DUMMY_KEY = "ollama"


class LLMConfig(BaseModel):
    provider: Literal["openai", "ollama", "yandex"] = "openai"
    base_url: str = ""
    model: str
    temperature: float = 0.1
    api_key: SecretStr = SecretStr("")
    # ID папки Яндекс Облака — только для yandex: собирается в URI модели gpt://<folder>/<model>/latest
    folder_id: str = ""
    # внешний таймаут одного вызова LLM, секунды (провайдеры подвешивают ответы)
    timeout: float = 90.0

    @model_validator(mode="after")
    def _provider_defaults(self) -> LLMConfig:
        if not self.base_url:
            self.base_url = _DEFAULT_BASE_URLS[self.provider]
        # Yandex: model в конфиге — название, полный URI gpt://<folder>/<model>/latest
        # собираем сами; заданный полный URI оставляем как есть (идемпотентно)
        if self.provider == "yandex" and not self.model.startswith("gpt://"):
            if not self.folder_id:
                raise ValueError(
                    "folder_id обязателен для yandex, чтобы собрать URI модели — "
                    "укажи ID папки Яндекс Облака в config.yaml (или env YANDEX_FOLDER_ID) "
                    "либо задай model полным URI вида gpt://<folder_id>/<имя>/latest"
                )
            self.model = f"gpt://{self.folder_id}/{self.model}/latest"
        if not self.api_key.get_secret_value():
            if self.provider != "ollama":
                raise ValueError(
                    "api_key обязателен для openai-совместимого провайдера — "
                    "заполни .env как LLM_API_KEY (образец: .env.example)"
                )
            self.api_key = SecretStr(_OLLAMA_DUMMY_KEY)
        return self


class RouterConfig(BaseModel):
    layer: Literal["llm", "laya"] = "llm"
    threshold: float = Field(default=0.25, ge=0.0, le=1.0)


class DatesConfig(BaseModel):
    # разбор даты: "hybrid" — код берёт своё, LLM дочитывает незнакомые форматы;
    # "code" — только код; "llm" — только отдельный вызов LLM
    layer: Literal["hybrid", "code", "llm"] = "hybrid"


class RemindersConfig(BaseModel):
    default_offset_minutes: int = 0
    tick_seconds: int = 30
    max_attempts: int = 3


class LangfuseConfig(BaseModel):
    host: str = "https://cloud.langfuse.com"
    public_key: SecretStr | None = None
    secret_key: SecretStr | None = None


class Config(BaseModel):
    llm: LLMConfig
    bot: BotConfig
    router: RouterConfig = RouterConfig()
    dates: DatesConfig = DatesConfig()
    reminders: RemindersConfig = RemindersConfig()
    langfuse: LangfuseConfig = LangfuseConfig()
    database_url: str = "sqlite+aiosqlite:///./calendar.db"
    log_level: str = "INFO"
    # куда писать JSON-логи помимо stdout; "" — только stdout
    log_file: str = "bot.log"

    @property
    def langfuse_enabled(self) -> bool:
        return self.langfuse.public_key is not None and self.langfuse.secret_key is not None


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ConfigError(f"нет обязательного ключа {name} — заполни .env (образец: .env.example)")
    return value


def _optional_env(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    return value or None


def load_config(path: str | Path = "config.yaml") -> Config:
    load_dotenv()
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"{p} не найден — скопируй шаблон: cp config.example.yaml {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{p} должен содержать YAML-словарь")

    raw.setdefault("bot", {})["token"] = _require_env("BOT_TOKEN")
    llm_raw = raw.setdefault("llm", {})
    provider = llm_raw.get("provider", "openai")
    if provider not in ("openai", "ollama", "yandex"):
        raise ConfigError(
            f'неизвестный llm.provider "{provider}" в {p} — '
            'допустимы: "openai" | "ollama" | "yandex"'
        )
    if provider == "ollama":
        # Ollama работает без ключа; LLM_API_KEY игнорируется
        llm_raw.setdefault("api_key", _OLLAMA_DUMMY_KEY)
    else:
        llm_raw["api_key"] = _require_env("LLM_API_KEY")
    raw.setdefault("langfuse", {}).update(
        public_key=_optional_env("LANGFUSE_PUBLIC_KEY"),
        secret_key=_optional_env("LANGFUSE_SECRET_KEY"),
    )
    # YANDEX_FOLDER_ID (Docker/CI) перекрывает config.yaml только когда задан —
    # локально достаточно folder_id в самом yaml
    if provider == "yandex" and (env_folder := _optional_env("YANDEX_FOLDER_ID")):
        llm_raw["folder_id"] = env_folder
    # Env-переопределения для Docker: путь БД внутри контейнера и ollama на хосте.
    # В .env их не держим — локальный запуск должен идти с дефолтами из config.yaml.
    if database_url := _optional_env("DATABASE_URL"):
        raw["database_url"] = database_url
    if base_url := _optional_env("LLM_BASE_URL"):
        llm_raw["base_url"] = base_url
    try:
        return Config(**raw)
    except ValidationError as e:
        raise ConfigError(f"{p} некорректен: {e}") from e
