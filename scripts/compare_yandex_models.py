"""Сравнение моделей Yandex AI Studio на evals-кейсах: качество, токены, цена.

Запуск (ключ в .env как LLM_API_KEY, folder_id — в FOLDER_ID ниже):
    uv run python scripts/compare_yandex_models.py [--limit N]

Результат: docs/research/yandex-models-comparison.md + отчёт по каждой модели рядом.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import yaml
from dotenv import load_dotenv

from calendar_assistant.config import LLMConfig
from calendar_assistant.evals import EvalReport, LLMClient, run_evals
from calendar_assistant.logs import setup_logging

FOLDER_ID = "b1g561vnv0h1homevrm1"
OUT_DIR = Path("docs/research")
# Yandex AI Studio отвечает медленно (~45 с на вызов) — таймаут с запасом
MODEL_TIMEOUT_SECONDS = 120.0


@dataclass(frozen=True)
class PricedModel:
    """Модель AI Studio с тарифом: $ за 1000 токенов без НДС (pricing policy, октябрь 2026)."""

    name: str
    model_uri: str
    price_in_per_1k: float
    price_out_per_1k: float


MODELS = [
    PricedModel(
        name="yandexgpt-lite",
        model_uri=f"gpt://{FOLDER_ID}/yandexgpt-lite/latest",
        price_in_per_1k=0.001639344,
        price_out_per_1k=0.001639344,
    ),
    PricedModel(
        name="yandexgpt-5-lite",
        model_uri=f"gpt://{FOLDER_ID}/yandexgpt-5-lite/latest",
        price_in_per_1k=0.001639344,
        price_out_per_1k=0.001639344,
    ),
]


class UsageTracker:
    """Суммирует токены всех вызовов create (включая ретраи и json_schema-деградации)."""

    def __init__(self, client: LLMClient):
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0
        original = client._client.chat.completions.create

        async def wrapped(*args, **kwargs):
            resp = await original(*args, **kwargs)
            usage = getattr(resp, "usage", None)
            if usage is not None:
                self.prompt_tokens += usage.prompt_tokens or 0
                self.completion_tokens += usage.completion_tokens or 0
            self.calls += 1
            return resp

        client._client.chat.completions.create = wrapped  # type: ignore[method-assign]

    def cost_usd(self, model: PricedModel) -> float:
        return (
            self.prompt_tokens / 1000 * model.price_in_per_1k
            + self.completion_tokens / 1000 * model.price_out_per_1k
        )


@dataclass
class RunResult:
    model: PricedModel
    report: EvalReport
    tracker: UsageTracker


def _llm_block(model: PricedModel) -> dict:
    """llm-блок конфига: одна форма и для yaml, и для прямой сборки LLMConfig."""
    return {
        "provider": "yandex",
        "folder_id": FOLDER_ID,
        # model — название; URI gpt://<folder>/<model>/latest собирается в конфиге
        "model": model.name,
        "temperature": 0.1,
        "timeout": MODEL_TIMEOUT_SECONDS,
    }


def _run_config(base: dict, model: PricedModel) -> dict:
    """Копия базового конфига с подменой llm-блока и роутером на LLM (тестируем модели, не laya)."""
    cfg = dict(base)
    cfg["llm"] = _llm_block(model)
    cfg["router"] = {"layer": "llm", "threshold": 0.25}
    return cfg


async def _run_model(
    model: PricedModel, *, base_config: dict, cases_path: str, limit: int | None, workdir: Path
) -> RunResult:
    cfg_path = workdir / f"config-{model.name}.yaml"
    cfg_path.write_text(
        yaml.safe_dump(_run_config(base_config, model), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("нет LLM_API_KEY — заполни .env")
    llm = LLMClient(LLMConfig(api_key=api_key, **_llm_block(model)))
    tracker = UsageTracker(llm)
    report = await run_evals(
        cases_path=cases_path,
        report_path=OUT_DIR / f"evals-{model.name}.md",
        config_path=cfg_path,
        limit=limit,
        llm_client=llm,
    )
    return RunResult(model=model, report=report, tracker=tracker)


def _fmt_pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.0%}"


def render_comparison(results: list[RunResult], *, cases_path: str, limit: int | None) -> str:
    first = results[0].report
    limit_note = f", limit {limit}" if limit else ""
    lines = [
        "# Yandex AI Studio: сравнение моделей на evals-кейсах",
        "",
        f"- Дата прогона: {datetime.now(UTC).astimezone().strftime('%Y-%m-%d %H:%M %Z')}",
        f"- Кейсы: `{cases_path}` ({first.total}{limit_note}), папка `{FOLDER_ID}`",
        "- Условия: роутер `llm` (интент и слоты через модель),",
        "  температура 0.1, стек бота как в проде",
        "- Цены — тариф AI Studio за 1000 токенов без НДС;",
        "  сумма по фактическим usage всех вызовов (вкл. ретраи)",
        "",
        "| Метрика | " + " | ".join(r.model.name for r in results) + " |",
        "|---|" + "---|" * len(results),
    ]

    def row(label: str, cells: list[str]) -> None:
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    row("Кейсы прошли", [f"{r.report.cases_ok}/{r.report.total}" for r in results])
    row("Крит. ошибки даты/времени", [str(r.report.datetime_critical) for r in results])
    row("Слоты exact-match", [_fmt_pct(r.report.slots_rate) for r in results])
    row("Tool-call валидность", [_fmt_pct(r.report.tool_call_rate) for r in results])
    row("Интент роутера", [_fmt_pct(r.report.node_accuracy) for r in results])
    row(
        "Latency p50 / p95, мс",
        [f"{r.report.latency_p50_ms:.0f} / {r.report.latency_p95_ms:.0f}" for r in results],
    )
    row("Вызовов LLM", [str(r.tracker.calls) for r in results])
    row(
        "Токены in / out",
        [f"{r.tracker.prompt_tokens} / {r.tracker.completion_tokens}" for r in results],
    )
    row(
        "Стоимость прогона, $",
        [f"{r.tracker.cost_usd(r.model):.4f}" for r in results],
    )

    for r in results:
        lines.extend(["", f"## {r.model.name}", ""])
        lines.append(f"- Модель: `{r.model.model_uri}`")
        gates = ", ".join(
            f"{'PASS' if passed else 'FAIL'} {name} ({detail})"
            for name, passed, detail in r.report.gates()
        )
        lines.append(f"- Гейты: {gates}")
        failed = [e for e in r.report.evaluations if not e.ok]
        lines.append(f"- Сбойные кейсы ({len(failed)}):")
        if not failed:
            lines.append("  - нет")
        for e in failed:
            lines.append(f"  - **{e.case_id}**: " + "; ".join(e.failures))

    lines.extend(
        [
            "",
            "## Как перезапустить",
            "",
            "```bash",
            "uv run python scripts/compare_yandex_models.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


async def main(limit: int | None) -> int:
    load_dotenv()
    setup_logging("WARNING", None)
    base_path = Path("config.yaml")
    if not base_path.exists():
        print("нет config.yaml — скопируй config.example.yaml")
        return 2
    base_config = yaml.safe_load(base_path.read_text(encoding="utf-8")) or {}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results: list[RunResult] = []
    with tempfile.TemporaryDirectory(prefix="compare-yandex-") as td:
        workdir = Path(td)
        for model in MODELS:
            print(f"прогон: {model.name} ...")
            result = await _run_model(
                model,
                base_config=base_config,
                cases_path="evals/cases.jsonl",
                limit=limit,
                workdir=workdir,
            )
            r = result.report
            print(
                f"  кейсы {r.cases_ok}/{r.total}, слоты {_fmt_pct(r.slots_rate)}, "
                f"интент {_fmt_pct(r.node_accuracy)}, токены "
                f"{result.tracker.prompt_tokens}/{result.tracker.completion_tokens}, "
                f"стоимость ${result.tracker.cost_usd(model):.4f}"
            )
            results.append(result)
    out = OUT_DIR / "yandex-models-comparison.md"
    out.write_text(
        render_comparison(results, cases_path="evals/cases.jsonl", limit=limit), encoding="utf-8"
    )
    print(f"итог: {out}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Сравнение моделей Yandex AI Studio на evals-кейсах"
    )
    parser.add_argument("--limit", type=int, default=None, help="прогнать только первые N кейсов")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(args.limit)))
