"""End-to-end orchestrator: text → reel.mp4.

Public API:
    reel(script_path, out_path, *, ...) -> Path
    OrchestratorError

See src/smm/specs/07-orchestrator.md for the run-dir layout, resume rules,
and stage table.
"""
from __future__ import annotations

import datetime as _dt
import logging
import re
from dataclasses import dataclass  # noqa: F401 — used in Task 2 stage records
from pathlib import Path
from typing import Callable, TypeVar

from smm.brief import (
    Brief,
    CompositorConfig,
    HeygenConfig,
    Source,
    SourceArtifacts,
    TrimConfig,
)
from smm.extraction import ExtractionResult
from smm.paths import HEYGEN_RUNS_DIR
from smm.source_prep import TrimResult

_log = logging.getLogger("smm.orchestrator")

_T = TypeVar("_T")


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


def _assemble_brief(
    *,
    script: str,
    avatar_id: str,
    voice_id: str,
    video_path: Path,
    srt_path: Path,
    duration_s: float,
    trim_result: TrimResult | None,
    extraction: ExtractionResult,
    aspect_ratio: str = "9:16",
) -> Brief:
    """Combine extraction output + source metadata into a final Brief.

    When trim_result is present:
      - source.artifacts points at the *trimmed* video + srt (downstream
        compositor reads source.artifacts, so this is what makes silence
        trim observable to the renderer).
      - brief.trim records the original parameters and the removed seconds.

    When trim_result is None:
      - source.artifacts points at the raw HeyGen output.
      - brief.trim is None.
    """
    if trim_result is not None:
        artifacts = SourceArtifacts(
            video_path=str(trim_result.out_video),
            srt_path=str(trim_result.out_srt),
            duration_s=trim_result.new_duration_s,
        )
        trim = TrimConfig(
            applied=True,
            silence_threshold_db=-30.0,
            silence_min_s=0.4,
            removed_total_s=trim_result.removed_total_s,
            trimmed_video_path=str(trim_result.out_video),
            retimed_srt_path=str(trim_result.out_srt),
        )
    else:
        artifacts = SourceArtifacts(
            video_path=str(video_path),
            srt_path=str(srt_path),
            duration_s=duration_s,
        )
        trim = None

    return Brief(
        schema_version=1,
        source=Source(
            script=script,
            heygen=HeygenConfig(
                avatar_id=avatar_id, voice_id=voice_id, aspect_ratio=aspect_ratio,
            ),
            artifacts=artifacts,
        ),
        segments=list(extraction.segments),
        compositor=CompositorConfig(),
        trim=trim,
        outro=extraction.outro,
    )


def _run_stage(
    *,
    name: str,
    artifacts: list[Path],
    run_dir: Path,
    no_cache: bool,
    fn: Callable[[], _T],
) -> _T | None:
    """Execute `fn()` unless every path in `artifacts` already exists.

    Resume rule: stage is skipped iff `not no_cache and all(a.exists() for a in artifacts)`.
    Returns `fn`'s return value when run, or `None` when skipped.

    Wraps any non-`OrchestratorError` exception as `OrchestratorError(stage=name,
    run_dir=run_dir, cause=e)`. `OrchestratorError` instances re-raised as-is.
    """
    if not no_cache and artifacts and all(a.exists() for a in artifacts):
        _log.info("[%s] skip — artifacts present: %s",
                  name, [str(a) for a in artifacts])
        return None
    _log.info("[%s] start", name)
    try:
        result = fn()
    except OrchestratorError:
        raise
    except BaseException as e:
        raise OrchestratorError(stage=name, run_dir=run_dir, cause=e) from e
    _log.info("[%s] done", name)
    return result
