"""Clean the log file of scheduler noise: uv run python scripts/clean_log.py [file].

APScheduler writes two INFO records on every tick (every half minute) — "Running job …"
and "Job … executed successfully". There are many of them and they mean nothing; starting
with this change the records go to debug, and only info and above is written to the file.

The script cleans the file in place (truncate + rewrite): the logger holds the file in
append mode, so the next record will be appended at the end rather than at the old offset.
A copy <file>.bak is made before cleaning.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

_NOISE_PREFIXES = ("Running job \"", "Job \"")
_NOISE_SUFFIX = "executed successfully"


def _is_noise(line: str) -> bool:
    """Is this scheduler noise? Checked by JSON event content, not by substring."""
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
    """Clean the file in place; return (kept, removed)."""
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
