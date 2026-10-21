from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from calendar_assistant import config as config_mod
from calendar_assistant.config import ConfigError, LLMConfig, load_config


@pytest.fixture
def clean_env(monkeypatch):
    """Изолируем от реального .env: load_dotenv — no-op, ключи заданы явно."""
    monkeypatch.setattr(config_mod, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("YANDEX_FOLDER_ID", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)


def _write_yaml(tmp_path: Path, llm_block: str) -> Path:
    p = tmp_path / "config.yaml"
    p.write_text(f"llm:\n{llm_block}\nbot:\n  token: x\n", encoding="utf-8")
    return p


class TestLLMConfigDefaults:
    def test_openai_requires_api_key(self):
        with pytest.raises(ValidationError, match="api_key"):
            LLMConfig(model="gpt-4o-mini")

    def test_openai_default_base_url(self):
        cfg = LLMConfig(model="gpt-4o-mini", api_key="sk-test")
        assert cfg.provider == "openai"
        assert cfg.base_url == "https://api.openai.com/v1"

    def test_ollama_without_key(self):
        cfg = LLMConfig(provider="ollama", model="qwen3:8b")
        assert cfg.base_url == "http://localhost:11434/v1"
        assert cfg.api_key.get_secret_value() == "ollama"

    def test_ollama_explicit_base_url_respected(self):
        cfg = LLMConfig(provider="ollama", model="qwen3:8b", base_url="http://gpu-box:11434/v1")
        assert cfg.base_url == "http://gpu-box:11434/v1"

    def test_unknown_provider_rejected(self):
        with pytest.raises(ValidationError):
            LLMConfig(provider="grok", model="m", api_key="k")  # type: ignore[arg-type]


class TestYandexProvider:
    def test_yandex_default_base_url(self):
        cfg = LLMConfig(
            provider="yandex",
            model="yandexgpt-5-lite",
            api_key="AQV-test",
            folder_id="b1g-fold",
        )
        assert cfg.base_url == "https://ai.api.cloud.yandex.net/v1"
        # model в конфиге — название; полный URI собирается из folder_id
        assert cfg.model == "gpt://b1g-fold/yandexgpt-5-lite/latest"

    def test_yandex_full_uri_taken_as_is(self):
        """Полный URI в model принимается без folder_id и не пересобирается."""
        cfg = LLMConfig(
            provider="yandex",
            model="gpt://b1g-fold/yandexgpt/latest",
            api_key="AQV-test",
        )
        assert cfg.model == "gpt://b1g-fold/yandexgpt/latest"

    def test_yandex_requires_folder_id_for_bare_model(self):
        with pytest.raises(ValidationError, match="folder_id"):
            LLMConfig(provider="yandex", model="yandexgpt-5-lite", api_key="AQV-test")

    def test_yandex_requires_api_key(self):
        with pytest.raises(ValidationError, match="api_key"):
            LLMConfig(provider="yandex", model="m", folder_id="b1g-fold")

    def test_load_config_yandex_folder_from_yaml(self, clean_env, monkeypatch, tmp_path):
        monkeypatch.setenv("LLM_API_KEY", "AQV-secret")
        p = tmp_path / "config.yaml"
        p.write_text(
            'llm:\n  provider: "yandex"\n  model: "yandexgpt-5-lite"'
            '\n  folder_id: "b1g-fold"\nbot:\n  token: x\n',
            encoding="utf-8",
        )
        cfg = load_config(p)
        assert cfg.llm.provider == "yandex"
        assert cfg.llm.api_key.get_secret_value() == "AQV-secret"
        assert cfg.llm.folder_id == "b1g-fold"
        assert cfg.llm.model == "gpt://b1g-fold/yandexgpt-5-lite/latest"
        assert cfg.llm.base_url == "https://ai.api.cloud.yandex.net/v1"

    def test_load_config_yandex_env_folder_injected(self, clean_env, monkeypatch, tmp_path):
        """folder_id в yaml не обязателен: подставляется из env YANDEX_FOLDER_ID."""
        monkeypatch.setenv("LLM_API_KEY", "AQV-secret")
        monkeypatch.setenv("YANDEX_FOLDER_ID", "b1g-env")
        p = _write_yaml(tmp_path, '  provider: "yandex"\n  model: "yandexgpt-5-lite"\n')
        cfg = load_config(p)
        assert cfg.llm.folder_id == "b1g-env"
        assert cfg.llm.model == "gpt://b1g-env/yandexgpt-5-lite/latest"

    def test_load_config_yandex_env_folder_overrides_yaml(self, clean_env, monkeypatch, tmp_path):
        monkeypatch.setenv("LLM_API_KEY", "AQV-secret")
        monkeypatch.setenv("YANDEX_FOLDER_ID", "b1g-env")
        p = _write_yaml(
            tmp_path,
            '  provider: "yandex"\n  model: "yandexgpt-5-lite"\n  folder_id: "b1g-yaml"\n',
        )
        cfg = load_config(p)
        assert cfg.llm.folder_id == "b1g-env"
        assert cfg.llm.model == "gpt://b1g-env/yandexgpt-5-lite/latest"

    def test_load_config_yandex_without_folder_fails(self, clean_env, monkeypatch, tmp_path):
        monkeypatch.setenv("LLM_API_KEY", "AQV-secret")
        p = _write_yaml(tmp_path, '  provider: "yandex"\n  model: "yandexgpt-5-lite"\n')
        with pytest.raises(ConfigError, match="folder_id"):
            load_config(p)


class TestLoadConfig:
    def test_openai_env_key_required(self, clean_env, tmp_path):
        p = _write_yaml(tmp_path, '  provider: "openai"\n  model: "openai/gpt-4o-mini"\n')
        with pytest.raises(ConfigError, match="LLM_API_KEY"):
            load_config(p)

    def test_openai_env_key_injected(self, clean_env, monkeypatch, tmp_path):
        monkeypatch.setenv("LLM_API_KEY", "sk-or-secret")
        p = _write_yaml(tmp_path, '  provider: "openai"\n  model: "openai/gpt-4o-mini"\n')
        cfg = load_config(p)
        assert cfg.llm.api_key.get_secret_value() == "sk-or-secret"
        assert cfg.llm.base_url == "https://api.openai.com/v1"

    def test_ollama_works_without_api_key(self, clean_env, tmp_path):
        p = _write_yaml(
            tmp_path,
            '  provider: "ollama"\n  model: "qwen3:8b"\n',
        )
        cfg = load_config(p)
        assert cfg.llm.provider == "ollama"
        assert cfg.llm.base_url == "http://localhost:11434/v1"
        assert cfg.llm.model == "qwen3:8b"
        assert cfg.llm.api_key.get_secret_value() == "ollama"

    def test_ollama_ignores_llm_api_key(self, clean_env, monkeypatch, tmp_path):
        monkeypatch.setenv("LLM_API_KEY", "stale-key-from-cloud")
        p = _write_yaml(tmp_path, '  provider: "ollama"\n  model: "qwen3:8b"\n')
        cfg = load_config(p)
        assert cfg.llm.api_key.get_secret_value() == "ollama"

    def test_unknown_provider_fails_startup(self, clean_env, tmp_path):
        p = _write_yaml(tmp_path, '  provider: "grok"\n  model: "m"\n')
        with pytest.raises(ConfigError, match="provider"):
            load_config(p)


class TestDatesConfig:
    def test_default_layer_is_hybrid(self, clean_env, tmp_path):
        p = _write_yaml(tmp_path, '  provider: "ollama"\n  model: "qwen3:8b"\n')
        cfg = load_config(p)
        assert cfg.dates.layer == "hybrid"

    def test_layer_from_yaml(self, clean_env, tmp_path):
        p = tmp_path / "config.yaml"
        p.write_text(
            'llm:\n  provider: "ollama"\n  model: "qwen3:8b"\n'
            "bot:\n  token: x\ndates:\n  layer: code\n",
            encoding="utf-8",
        )
        cfg = load_config(p)
        assert cfg.dates.layer == "code"

    def test_unknown_layer_rejected(self, clean_env, tmp_path):
        p = tmp_path / "config.yaml"
        p.write_text(
            'llm:\n  provider: "ollama"\n  model: "qwen3:8b"\n'
            "bot:\n  token: x\ndates:\n  layer: magic\n",
            encoding="utf-8",
        )
        with pytest.raises(ConfigError):
            load_config(p)


class TestEnvOverrides:
    def test_database_url_env_override(self, clean_env, monkeypatch, tmp_path):
        monkeypatch.setenv("DATABASE_URL", "sqlite+aiosqlite:////app/data/calendar.db")
        p = _write_yaml(tmp_path, '  provider: "ollama"\n  model: "qwen3:8b"\n')
        cfg = load_config(p)
        assert cfg.database_url == "sqlite+aiosqlite:////app/data/calendar.db"

    def test_database_url_defaults_without_env(self, clean_env, monkeypatch, tmp_path):
        monkeypatch.delenv("DATABASE_URL", raising=False)
        p = _write_yaml(tmp_path, '  provider: "ollama"\n  model: "qwen3:8b"\n')
        cfg = load_config(p)
        assert cfg.database_url == "sqlite+aiosqlite:///./calendar.db"

    def test_llm_base_url_env_override(self, clean_env, monkeypatch, tmp_path):
        monkeypatch.setenv("LLM_BASE_URL", "http://host.docker.internal:11434/v1")
        p = _write_yaml(tmp_path, '  provider: "ollama"\n  model: "qwen3:8b"\n')
        cfg = load_config(p)
        assert cfg.llm.base_url == "http://host.docker.internal:11434/v1"

    def test_llm_base_url_defaults_without_env(self, clean_env, monkeypatch, tmp_path):
        monkeypatch.delenv("LLM_BASE_URL", raising=False)
        p = _write_yaml(tmp_path, '  provider: "ollama"\n  model: "qwen3:8b"\n')
        cfg = load_config(p)
        assert cfg.llm.base_url == "http://localhost:11434/v1"
