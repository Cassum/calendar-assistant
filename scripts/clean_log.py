"""Почистить лог-файл от шума планировщика: uv run python scripts/clean_log.py [файл].

APScheduler на каждый тик (раз в полминуты) пишет две записи INFO — «Running job …»
и «Job … executed successfully». Их много, они ничего не значат; начиная с этой
правки записи уходят в дебаг, а в файл пишется только инфо и выше.

Скрипт чистит файл на месте (truncate + перезапись): логгер держит файл в режиме
append, поэтому следующая запись допишется в конец, а не по старому смещению.
Перед чисткой делается копия <файл>.bak.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

# записи планировщика: по одной на каждый тик, плюс разовые на старте/остановке
_NOISE_PREFIXES = ("Running job \"", "Job \"")
_NOISE_SUFFIX = "executed successfully"


def _is_noise(line: str) -> bool:
    """Шум планировщика ли это? По содержимому JSON-события, не по подстроке."""
    if not line.startswith("{"):
        return False
    try:
        event = json.loads(line).get("event", "")
    except json.JSONDecodeError:
        return False
    if not isinstance(event, str):
        return False
    if event.endswith(_NOISE_SUFFIX):
        return True
    return event.startswith(_NOISE_PREFIXES)


def clean(path: Path) -> tuple[int, int]:
    """Чистит файл на месте; возвращает (оставлено, удалено)."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    kept = [line for line in lines if not _is_noise(line)]
    shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
    path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
    return len(kept), len(lines) - len(kept)


def main(argv: list[str]) -> int:
    path = Path(argv[1]) if len(argv) > 1 else Path("bot.log")
    if not path.exists():
        print(f"нет файла: {path}")
        return 1
    kept, dropped = clean(path)
    print(f"{path}: оставлено {kept}, удалено {dropped} (копия — {path}.bak)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
