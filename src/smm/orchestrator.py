"""End-to-end orchestrator: text → reel.mp4.

Public API:
    reel(script_path, out_path, *, ...) -> Path
    OrchestratorError

See src/smm/specs/07-orchestrator.md for the run-dir layout, resume rules,
and stage table.
"""
from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass  # noqa: F401 — used in Task 2 stage records
from pathlib import Path

from smm.paths import HEYGEN_RUNS_DIR


class OrchestratorError(RuntimeError):
    """Raised when a stage fails. Wraps the underlying cause with run-dir context."""

    def __init__(
        self, *, stage: str, run_dir: Path, cause: BaseException,
    ) -> None:
        self.stage = stage
        self.run_dir = run_dir
        self.cause = cause
        msg = (
            f"{stage} failed in run {run_dir}: {cause}. "
            f"Inspect artifacts and re-run smm reel to resume."
        )
        super().__init__(msg)


_SLUG_KEEP_RE = re.compile(r"[^a-z0-9]+")


def _slugify(text: str, *, max_len: int = 80) -> str:
    """Lowercase, collapse non-alphanumerics to single dashes, trim ends.

    Raises ValueError on empty / pure-punctuation input (cannot make a slug).
    """
    s = _SLUG_KEEP_RE.sub("-", text.lower()).strip("-")
    if not s:
        raise ValueError(f"_slugify: input has no slug-able characters: {text!r}")
    return s[:max_len]


def _today_iso() -> str:
    """`YYYY-MM-DD` for today in the local timezone. Wrapped so tests can monkeypatch."""
    return _dt.date.today().isoformat()


def _default_run_dir(script_path: Path) -> Path:
    """`<HEYGEN_RUNS_DIR>/<YYYY-MM-DD>_<slug>/` (slug from script stem)."""
    slug = _slugify(Path(script_path).stem)
    return HEYGEN_RUNS_DIR / f"{_today_iso()}_{slug}"
