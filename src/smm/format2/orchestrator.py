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
import os
import re
import shutil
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


# ---------------------------------------------------------------------------
# Pipeline-stage imports. Placed here (not at module top) purely for reading
# order: the Format2Error umbrella and the stage helpers above are the stable
# public surface; the heavy WS3/WS4/HeyGen deps that only `reel()` needs are
# grouped just before it. These are ordinary module-level imports (executed at
# import time regardless of position) — there is no circular dependency and no
# lazy-loading; nothing imports `smm.format2.orchestrator`.
# ---------------------------------------------------------------------------

from smm.format2.brief import Format2Brief, save_brief, validate_brief  # noqa: E402
from smm.format2.compositor import (  # noqa: E402
    NAME_CLIP_SCRIPT,
    append_cta,
    compose_reel,
)
from smm.format2.matte_cache import matte_template  # noqa: E402
from smm.format2.overlays import render_collage, render_reveal  # noqa: E402
from smm.format2.portrait_gen import generate_seasonal_portraits  # noqa: E402
from smm.format2.splice import SpliceBudget, splice_name_clip  # noqa: E402
from smm.heygen.client import render as _heygen_render  # noqa: E402
from smm.heygen.defaults import DEFAULT_VOICE_ID as _DEFAULT_VOICE_ID  # noqa: E402
from smm.heygen.srt import parse_srt  # noqa: E402
from smm.paths import FORMAT2_OVERLAYS_RUN_SUBDIR  # noqa: E402


def _alias_or_copy(src: Path, dst: Path) -> None:
    """Hardlink src to dst; fall back to copy on cross-device or unsupported FS."""
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def reel(
    brief: Format2Brief,
    out_path: Path,
    *,
    run_dir: Path | None = None,
    no_cache: bool = False,
) -> Path:
    """End-to-end: brief -> reel.mp4.

    Stages: validate -> heygen -> portraits -> matte -> splice -> overlays -> compose.
    Each stage is skipped if its primary artifact already exists in run_dir
    (unless `no_cache=True`). Stages B (portraits) and C (matte) use shared
    sha-keyed caches and are always invoked (cache makes them O(ms) on hit).

    Args:
        brief: validated Format2Brief.
        out_path: where the final reel.mp4 lands.
        run_dir: per-run artifact dir; default from `_default_run_dir(name)`.
        no_cache: if True, every stage re-runs even if artifacts exist.

    Returns:
        Absolute path to the produced reel.

    Raises:
        Format2Error: stage-level failure with stage / run_dir / cause.
    """
    out_path = Path(out_path).resolve()
    if run_dir is None:
        run_dir = _default_run_dir(brief.celebrity.name)
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    with _attach_run_log(run_dir):
        # 0. Validate brief (always — cheap). require_matte=False: the matte
        # is a GENERATED artifact produced by stage C (matte_template, always
        # invoked, sha-keyed cache) and consumed from that stage's return —
        # never from brief.template.matte_path. Requiring it to pre-exist here
        # is an unsatisfiable precondition (validate is stage 0, runs before C;
        # the pipeline never writes brief.template.matte_path).
        _run_stage(
            name="validate", artifacts=[], run_dir=run_dir, no_cache=no_cache,
            fn=lambda: validate_brief(brief, require_matte=False),
        )

        # Resolve voice + heygen subdir up front.
        voice_id = brief.heygen.voice_id or _DEFAULT_VOICE_ID
        heygen_dir = run_dir / "_heygen"
        name_clip_mp4 = run_dir / "name_clip.mp4"
        name_clip_srt = run_dir / "name_clip.srt"

        # ---- Stage A: heygen --------------------------------------------------
        def stage_heygen():
            return _heygen_render(
                NAME_CLIP_SCRIPT.format(name=brief.celebrity.name),
                brief.heygen.look_id,
                voice_id,
                heygen_dir,
                aspect_ratio=brief.heygen.aspect_ratio,
                speed=brief.heygen.speed,
            )

        _run_stage(
            name="heygen",
            artifacts=[name_clip_mp4, name_clip_srt],
            run_dir=run_dir, no_cache=no_cache, fn=stage_heygen,
        )
        # Always (re)alias whether the stage ran or skipped — cheap idempotent op.
        if (heygen_dir / "source.mp4").exists():
            _alias_or_copy(heygen_dir / "source.mp4", name_clip_mp4)
            _alias_or_copy(heygen_dir / "source.srt", name_clip_srt)

        # ---- Stage B: portraits (shared cache; always invoked) ----------------
        def stage_portraits():
            return generate_seasonal_portraits(Path(brief.celebrity.photo))

        portraits = _run_stage(
            name="portraits", artifacts=[], run_dir=run_dir, no_cache=no_cache,
            fn=stage_portraits,
        )

        # ---- Stage C: matte (shared cache; always invoked) --------------------
        def stage_matte():
            return matte_template(Path(brief.template.video_path))

        matte_path = _run_stage(
            name="matte", artifacts=[], run_dir=run_dir, no_cache=no_cache,
            fn=stage_matte,
        )

        # ---- Stage D: splice --------------------------------------------------
        spliced = run_dir / "spliced.mp4"

        def stage_splice():
            return splice_name_clip(
                Path(brief.template.video_path),
                name_clip_mp4,
                spliced,
                budget=SpliceBudget.default(),
            )

        _run_stage(
            name="splice", artifacts=[spliced], run_dir=run_dir,
            no_cache=no_cache, fn=stage_splice,
        )

        # ---- Stage E: overlays ------------------------------------------------
        overlays_dir = run_dir / FORMAT2_OVERLAYS_RUN_SUBDIR
        overlays_dir.mkdir(parents=True, exist_ok=True)
        collage_png = overlays_dir / "collage.png"
        # render_collage also writes collage_banner.png next to collage.png
        # (user ask 2026-05-20: banner is a separate layer above the pip).
        collage_banner_png = overlays_dir / "collage_banner.png"
        reveal_pngs = [overlays_dir / f"reveal_{s}.png"
                       for s in ("summer", "spring", "autumn", "winter")]

        def stage_overlays():
            render_collage(
                portraits=portraits, name=brief.celebrity.name,
                output_path=collage_png,
            )
            for s, p in zip(("summer", "spring", "autumn", "winter"), reveal_pngs):
                render_reveal(
                    portrait_path=portraits[s], season=s, output_path=p,
                )

        _run_stage(
            name="overlays",
            artifacts=[collage_png, collage_banner_png, *reveal_pngs],
            run_dir=run_dir, no_cache=no_cache, fn=stage_overlays,
        )

        # ---- Provenance: write brief.yaml snapshot ----------------------------
        brief_yaml = run_dir / "brief.yaml"
        save_brief(brief, brief_yaml)

        # ---- Stage F: compose -------------------------------------------------
        srt_cues = parse_srt(Path(brief.template.srt_path))

        # mtime recompose check: if brief.yaml or spliced is newer than out_path,
        # force re-run by adding a sentinel artifact that doesn't exist.
        compose_artifacts: list[Path] = [out_path]
        if not no_cache and out_path.exists():
            for src in (brief_yaml, spliced):
                if src.exists() and src.stat().st_mtime > out_path.stat().st_mtime:
                    compose_artifacts = [out_path, run_dir / "_force_recompose"]
                    break

        def stage_compose():
            return compose_reel(
                spliced=spliced, matte=matte_path, overlays_dir=overlays_dir,
                brief=brief, srt_cues=srt_cues, out_path=out_path,
            )

        compose_result = _run_stage(
            name="compose", artifacts=compose_artifacts, run_dir=run_dir,
            no_cache=no_cache, fn=stage_compose,
        )

        # ---- Stage G: cta_append (optional) -----------------------------------
        # Append the format-1 CTA tail to the just-rendered reel. Only runs
        # when (a) the brief opted in via compositor.cta_clip_path AND (b)
        # stage F actually ran this invocation — i.e. compose_result is not
        # None. If stage F was skipped (out_path already up to date), the
        # existing on-disk reel already had the CTA appended on a previous
        # run, so this stage is also skipped. Editing the brief touches
        # brief.yaml mtime, which forces stage F to re-run via the mtime
        # gate above, which transitively makes stage G run again.
        if brief.compositor.cta_clip_path is not None and compose_result is not None:
            cta_path = Path(brief.compositor.cta_clip_path)

            def stage_cta_append():
                return append_cta(
                    reel_path=out_path, cta_path=cta_path, out_path=out_path,
                )

            _run_stage(
                name="cta_append", artifacts=[], run_dir=run_dir,
                no_cache=no_cache, fn=stage_cta_append,
            )

        return out_path
