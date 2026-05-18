"""Format-2 end-to-end orchestrator (workstream 5).

Public API:
    reel(brief, out_path, *, run_dir=None, no_cache=False) -> Path
    Format2Error                        # umbrella for all stage failures

See docs/superpowers/specs/2026-05-14-smm-format-2-workstream-5-compositor-orchestrator-design.md
for the full stage table, run-dir layout, and resume rules.
"""
from __future__ import annotations

import datetime as _dt
import logging
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, TypeVar

from smm.paths import HEYGEN_RUNS_DIR

_log = logging.getLogger("smm.format2.orchestrator")

_T = TypeVar("_T")


# ---------------------------------------------------------------------------
# Format2Error umbrella
# ---------------------------------------------------------------------------

class Format2Error(RuntimeError):
    """Raised when any stage of orchestrator.reel fails.

    Wraps the underlying cause with stage + run_dir context. The peer
    Format2*Error types (Format2BriefError, Format2SpliceError, etc) are
    NOT subclasses — they get wrapped just like any other exception. The
    peer type stays accessible via `.cause` for diagnostic code.
    """

    def __init__(self, *, stage: str, run_dir: Path, cause: BaseException) -> None:
        self.stage = stage
        self.run_dir = run_dir
        self.cause = cause
        msg = (
            f"{stage} failed in run {run_dir}: {cause}. "
            f"Inspect artifacts and re-run smm format2 to resume."
        )
        super().__init__(msg)


# ---------------------------------------------------------------------------
# _slugify, _today_iso, _default_run_dir
# ---------------------------------------------------------------------------

_SLUG_KEEP_RE = re.compile(r"[^a-z0-9]+")


def _slugify(text: str, *, max_len: int = 80) -> str:
    """Lowercase, collapse non-alphanumerics to single dashes, trim ends.

    Raises ValueError on empty / pure-punctuation input.
    """
    s = _SLUG_KEEP_RE.sub("-", text.lower()).strip("-")
    if not s:
        raise ValueError(f"_slugify: input has no slug-able characters: {text!r}")
    return s[:max_len]


def _today_iso() -> str:
    """`YYYY-MM-DD` for today (local tz). Wrapped so tests can monkeypatch."""
    return _dt.date.today().isoformat()


def _default_run_dir(celebrity_name: str) -> Path:
    """`<HEYGEN_RUNS_DIR>/<YYYY-MM-DD>_format2_<slug>/`."""
    slug = _slugify(celebrity_name)
    return HEYGEN_RUNS_DIR / f"{_today_iso()}_format2_{slug}"


# ---------------------------------------------------------------------------
# _run_stage
# ---------------------------------------------------------------------------

def _run_stage(
    *,
    name: str,
    artifacts: list[Path],
    run_dir: Path,
    no_cache: bool,
    fn: Callable[[], _T],
) -> _T | None:
    """Execute `fn()` unless every path in `artifacts` already exists.

    Resume rule: stage is skipped iff `not no_cache and artifacts and
    all(a.exists() for a in artifacts)`. Returns `fn`'s return value when
    run, or `None` when skipped.

    Wraps any non-`Format2Error` exception as `Format2Error(stage=name,
    run_dir=run_dir, cause=e)`. `Format2Error` instances re-raised as-is.
    """
    if not no_cache and artifacts and all(a.exists() for a in artifacts):
        _log.info("[%s] skip — artifacts present: %s",
                  name, [str(a) for a in artifacts])
        return None
    _log.info("[%s] start", name)
    try:
        result = fn()
    except Format2Error:
        raise
    except Exception as e:
        raise Format2Error(stage=name, run_dir=run_dir, cause=e) from e
    _log.info("[%s] done", name)
    return result


# ---------------------------------------------------------------------------
# _attach_run_log
# ---------------------------------------------------------------------------

@contextmanager
def _attach_run_log(run_dir: Path):
    """Attach a FileHandler to the smm logger for the duration of one run.

    Scoped to the `smm` parent logger so every smm.* submodule (recolor,
    heygen, source_prep, format2) tees its INFO records into the run's
    `orchestrator.log` without each submodule needing to know about the
    handler. Detaches on exit.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "orchestrator.log"
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setLevel(logging.INFO)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s")
    )
    logger = logging.getLogger("smm")
    prev_level = logger.level
    if logger.level == logging.NOTSET or logger.level > logging.INFO:
        logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield log_path
    finally:
        logger.removeHandler(handler)
        handler.close()
        logger.setLevel(prev_level)
