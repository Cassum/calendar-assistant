"""Тонкий CLI поверх calendar_assistant.evals: uv run python scripts/run_evals.py."""

from __future__ import annotations

import sys

from calendar_assistant.evals import run_evals_cli

if __name__ == "__main__":
    sys.exit(run_evals_cli())
