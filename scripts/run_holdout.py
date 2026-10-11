"""Тонкий CLI поверх calendar_assistant.holdout: uv run python scripts/run_holdout.py."""

from __future__ import annotations

import sys

from calendar_assistant.holdout import run_holdout_cli

if __name__ == "__main__":
    sys.exit(run_holdout_cli())
