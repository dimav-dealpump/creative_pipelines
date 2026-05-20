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
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, TypeVar

from smm.brief import (
    Brief,
    CompositorConfig,
    HeygenConfig,
    OutroTemplateConfig,
    SfxConfig,
    Source,
    SourceArtifacts,
    TransitionsConfig,
    TrimConfig,
    save_brief,
)
from smm.extraction import ExtractionResult, extract as _extract
from smm.heygen.client import render as _heygen_render
from smm.heygen.defaults import (
    DEFAULT_ASPECT_RATIO,
    DEFAULT_AVATAR_ID as _DEFAULT_AVATAR_ID,
    DEFAULT_VOICE_ID as _DEFAULT_VOICE_ID,
)
from smm.heygen.srt import parse_srt
from smm.pantone import load_palette
from smm.paths import ENDCARD_CLOTHES_CLIP, ENDCARD_QUIZ_CLIP, HEYGEN_RUNS_DIR
from smm.render_pipeline import render_brief as _render_brief
from smm.source_prep import TrimResult
from smm.source_prep.silence_trim import trim_silence as _trim_silence

_log = logging.getLogger("smm.orchestrator")

_T = TypeVar("_T")


# Demo-pattern transitions (sub-spec 06b "FB6 per-element directional").
# Each non-caption layer slides off in its own direction at the end of its
# state — visible movement, not just a subtle alpha cross-fade. Caption keeps
# alpha_fade so text doesn't slide independently of the card it captions.
_DEMO_TRANSITIONS = TransitionsConfig(
    left_card="slide_left",
    right_card="slide_right",
    model_row="slide_down",
    caption="alpha_fade",
    segment_boundary="alpha_fade",
)

# Conservative all-alpha_fade fallback for users who want the pre-FB6 look
# (cross-fade with no slide movement).
_FADE_TRANSITIONS = TransitionsConfig()  # all-alpha_fade defaults from the schema

_TRANSITION_STYLES: dict[str, TransitionsConfig] = {
    "slides": _DEMO_TRANSITIONS,
    "fade": _FADE_TRANSITIONS,
}
DEFAULT_TRANSITION_STYLE = "slides"


def _resolve_transition_style(name: str) -> TransitionsConfig:
    """Map a public style name to a TransitionsConfig.

    Raises ValueError on unknown names so the orchestrator fails loud rather
    than silently falling back to alpha_fade.
    """
    try:
        return _TRANSITION_STYLES[name]
    except KeyError as e:
        valid = sorted(_TRANSITION_STYLES)
        raise ValueError(
            f"unknown transition_style {name!r}; valid options: {valid}"
        ) from e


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
    speed: float = 1.0,
    audio_speedup: float = 1.0,
    applied_threshold_db: float = -30.0,
    applied_min_silence_s: float = 0.2,
    clothes_clip_path: str | None = None,
    quiz_clip_path: str | None = None,
    transitions: TransitionsConfig | None = None,
    sfx_enabled: bool = True,
    speedup: float = 1.0,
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
            silence_threshold_db=applied_threshold_db,
            silence_min_s=applied_min_silence_s,
            removed_total_s=trim_result.removed_total_s,
            trimmed_video_path=str(trim_result.out_video),
            retimed_srt_path=str(trim_result.out_srt),
            audio_speedup=audio_speedup,
        )
    else:
        artifacts = SourceArtifacts(
            video_path=str(video_path),
            srt_path=str(srt_path),
            duration_s=duration_s,
        )
        trim = None

    # Sub-spec 06 OUTRO template: clothes + quiz clips are required when an
    # outro is present. Wire repo-default endcard clips so the CLI works out
    # of the box; callers can override via the kwargs above.
    if extraction.outro is not None:
        outro_template = OutroTemplateConfig(
            clothes_clip_path=clothes_clip_path or str(ENDCARD_CLOTHES_CLIP),
            quiz_clip_path=quiz_clip_path or str(ENDCARD_QUIZ_CLIP),
        )
    else:
        outro_template = OutroTemplateConfig()

    # Sub-spec 06b transitions: orchestrator defaults to the demo slide pattern
    # (left_card=slide_left, right_card=slide_right, model_row=slide_down,
    # caption=alpha_fade) so each element exits in its own direction. The bare
    # TransitionsConfig() defaults are conservative (all alpha_fade) — fine
    # for hand-crafted briefs, but visually flat for end-to-end runs.
    return Brief(
        schema_version=1,
        source=Source(
            script=script,
            heygen=HeygenConfig(
                avatar_id=avatar_id, voice_id=voice_id, aspect_ratio=aspect_ratio,
                speed=speed,
            ),
            artifacts=artifacts,
        ),
        segments=list(extraction.segments),
        compositor=CompositorConfig(
            outro_template=outro_template,
            transitions=transitions if transitions is not None else _DEMO_TRANSITIONS,
            sfx=SfxConfig(enabled=sfx_enabled),
            speedup=speedup,
        ),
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
    except Exception as e:
        raise OrchestratorError(stage=name, run_dir=run_dir, cause=e) from e
    _log.info("[%s] done", name)
    return result


@contextmanager
def _attach_run_log(run_dir: Path):
    """Attach a FileHandler to the smm logger for the duration of one run.

    Scoped to the `smm` parent logger (not `smm.orchestrator`) so that
    every submodule under smm.* — recolor, heygen, source_prep, extraction —
    tees its INFO records into the run's `orchestrator.log` without each
    submodule needing to know about the handler.

    The formatter includes `%(name)s` so each line is attributable to its
    source module (e.g. `smm.recolor INFO ...`). Tools that grep historical
    logs for the older `<asctime> <level> <msg>` shape will need updating.

    Detaches and closes the handler on exit (success or exception) so a second
    `reel()` call doesn't write to the first run's log.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "orchestrator.log"
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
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


def _build_default_llm_client():
    """Lazy import — keeps the LLM SDK optional. Tests monkeypatch this seam.

    Honors $SMM_EXTRACT_MODEL as an override (e.g. to A/B a preview model)
    without touching code; unset → GeminiClient.DEFAULT_MODEL applies.
    """
    import os

    from smm.extraction.gemini_client import GeminiClient

    return GeminiClient(model=os.environ.get("SMM_EXTRACT_MODEL") or None)


def _read_existing_brief_trim(run_dir: Path) -> dict[str, float | None] | None:
    """Return a dict of TrimConfig kwargs from <run_dir>/brief.yaml if present,
    else None. Tolerant of missing file, parse errors, missing 'trim' block,
    or missing individual keys (returns None for missing keys so the caller can
    fall through to defaults).
    """
    import yaml

    brief_path = run_dir / "brief.yaml"
    if not brief_path.exists():
        return None
    try:
        data = yaml.safe_load(brief_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError:
        return None
    trim = data.get("trim")
    if not isinstance(trim, dict):
        return None

    def _to_float(key: str) -> float | None:
        v = trim.get(key)
        try:
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    return {
        "min_silence_s": _to_float("silence_min_s"),
        "threshold_db": _to_float("silence_threshold_db"),
        "audio_speedup": _to_float("audio_speedup"),
    }


def reel(
    script_path: Path,
    out_path: Path,
    *,
    avatar_id: str | None = None,
    voice_id: str | None = None,
    run_dir: Path | None = None,
    skip_silence_trim: bool = False,
    no_cache: bool = False,
    speed: float = 1.0,
    audio_speedup: float = 1.0,
    clothes_clip_path: str | None = None,
    quiz_clip_path: str | None = None,
    transition_style: str = DEFAULT_TRANSITION_STYLE,
    sfx_enabled: bool = True,
    speedup: float = 1.0,
) -> Path:
    """End-to-end: text → reel.mp4.

    Stages: render-source → silence-trim → extract → compose. Each stage is
    skipped if its primary artifact already exists in run_dir (unless no_cache).

    Args:
        script_path: VO script (UTF-8 text).
        out_path: Where the final reel.mp4 lands.
        avatar_id: HeyGen avatar; falls back to defaults.DEFAULT_AVATAR_ID.
        voice_id: HeyGen voice; falls back to defaults.DEFAULT_VOICE_ID.
        run_dir: Per-run artifact directory; default `_default_run_dir(script)`.
        skip_silence_trim: If True, the trim stage is bypassed entirely and
            the brief points at the raw HeyGen output.
        no_cache: If True, every stage re-runs even if artifacts exist.
        speed: HeyGen speech-rate multiplier forwarded to the render-source
            stage; 1.0 = no change. Honored on TTS-driven avatars; ignored on
            avatar_iv engines (pre-recorded playback). When ignored, set
            `audio_speedup` instead — that's the deterministic fallback.
            Forwarded to HeyGen unchanged with no client-side range validation
            (HeyGen returns 4xx for unsupported values, surfaced as
            HeygenAPIError); contrast with `audio_speedup` which is strictly
            validated in [1.0, 2.0] because atempo's per-pass ceiling is 2.0.
        audio_speedup: Post-trim atempo multiplier forwarded to the
            silence-trim stage. Strictly validated in [1.0, 2.0] (TrimError
            outside the range). Stacks multiplicatively with `speed` if both
            are non-default — `speed=1.15, audio_speedup=1.15` ≈ 1.32× total.

    Cache note: changing `speed` or `audio_speedup` against an existing
    run_dir does NOT re-run the stages on its own — the orchestrator skips
    stages whose primary artifacts already exist. To pick up a parameter
    change, pass `no_cache=True` (or `--no-cache` from the CLI), or wipe
    the relevant artifacts under `run_dir`.

    Returns:
        Absolute path to the produced reel.

    Raises:
        OrchestratorError: stage-level failure with stage / run_dir / cause.
    """
    script_path = Path(script_path).resolve()
    out_path = Path(out_path).resolve()
    if run_dir is None:
        run_dir = _default_run_dir(script_path)
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    with _attach_run_log(run_dir):
        # 0. Resolve avatar/voice
        avatar = avatar_id or _DEFAULT_AVATAR_ID
        voice = voice_id or _DEFAULT_VOICE_ID
        if not avatar or not voice:
            raise OrchestratorError(
                stage="config", run_dir=run_dir,
                cause=ValueError(
                    "avatar_id and voice_id are required (no DEFAULT_AVATAR_ID / "
                    "DEFAULT_VOICE_ID configured in smm.heygen.defaults)"
                ),
            )

        # Copy script into run_dir for provenance.
        script_dest = run_dir / "script.txt"
        if not script_dest.exists() or no_cache:
            shutil.copyfile(script_path, script_dest)
        script_text = script_path.read_text(encoding="utf-8")

        # 1. render-source ------------------------------------------------------
        src_video = run_dir / "source.mp4"
        src_srt = run_dir / "source.srt"

        def stage_render():
            return _heygen_render(
                script_text, avatar, voice, run_dir,
                aspect_ratio=DEFAULT_ASPECT_RATIO,
                speed=speed,
            )

        render_result = _run_stage(
            name="render-source",
            artifacts=[src_video, src_srt],
            run_dir=run_dir, no_cache=no_cache, fn=stage_render,
        )
        # Skipped → probe the cached MP4 for duration; ran → use returned value
        if render_result is not None:
            source_duration_s = render_result.duration_s
        else:
            from smm.source_prep.silence_trim import _probe_duration_s
            try:
                source_duration_s = _probe_duration_s(src_video)
            except Exception as e:
                raise OrchestratorError(
                    stage="render-source", run_dir=run_dir, cause=e,
                ) from e

        # FB8: trim params will be set by the trim stage (or remain at defaults
        # if skip_silence_trim). _assemble_brief always reads them so that
        # brief.yaml records the values actually applied — not hardcoded stale
        # defaults that would silently undo the new 0.2 min_silence_s default
        # on every re-run.
        effective_audio_speedup = audio_speedup
        effective_threshold_db: float | None = None
        effective_min_silence_s: float | None = None

        # 2. silence-trim -------------------------------------------------------
        trimmed_video = run_dir / "trimmed.mp4"
        trimmed_srt = run_dir / "trimmed.srt"
        trim_result = None
        if not skip_silence_trim:
            # FB8: if a brief from a prior run exists at the canonical path,
            # use its trim values as the effective parameters. CLI args still
            # override (audio_speedup only — threshold_db / min_silence_s are
            # not CLI-exposed today).
            brief_trim = _read_existing_brief_trim(run_dir)
            if brief_trim is not None:
                # CLI default of 1.0 means "user didn't override" — defer to brief.
                if audio_speedup == 1.0 and brief_trim["audio_speedup"] is not None:
                    effective_audio_speedup = brief_trim["audio_speedup"]
                if brief_trim["threshold_db"] is not None:
                    effective_threshold_db = brief_trim["threshold_db"]
                if brief_trim["min_silence_s"] is not None:
                    effective_min_silence_s = brief_trim["min_silence_s"]

            def stage_trim():
                kw = {"audio_speedup": effective_audio_speedup}
                if effective_threshold_db is not None:
                    kw["threshold_db"] = effective_threshold_db
                if effective_min_silence_s is not None:
                    kw["min_silence_s"] = effective_min_silence_s
                return _trim_silence(
                    src_video, src_srt, trimmed_video, trimmed_srt,
                    **kw,
                )

            trim_result = _run_stage(
                name="silence-trim",
                artifacts=[trimmed_video, trimmed_srt],
                run_dir=run_dir, no_cache=no_cache, fn=stage_trim,
            )
            # Skipped → reconstruct a TrimResult from the cached files (so the
            # brief still records trim.applied=True). On skip we don't know the
            # original removed_total_s; reconstruct just enough for brief shape.
            if trim_result is None:
                from smm.source_prep.silence_trim import _probe_duration_s
                try:
                    new_dur = _probe_duration_s(trimmed_video)
                except Exception as e:
                    raise OrchestratorError(
                        stage="silence-trim", run_dir=run_dir, cause=e,
                    ) from e
                trim_result = TrimResult(
                    out_video=trimmed_video, out_srt=trimmed_srt,
                    removed_total_s=max(0.0, source_duration_s - new_dur),
                    speech_regions=[(0.0, new_dur)],
                    new_duration_s=new_dur,
                    dropped_cue_indices=[],
                )

        # 3. extract ------------------------------------------------------------
        brief_path = run_dir / "brief.yaml"

        # Re-extract if trimmed.srt is newer than brief.yaml (Q7 mtime resume).
        extract_artifacts = [brief_path]
        if (
            not no_cache
            and brief_path.exists()
            and not skip_silence_trim
            and trimmed_srt.exists()
            and trimmed_srt.stat().st_mtime > brief_path.stat().st_mtime
        ):
            # Force re-run by adding a non-existent sentinel to the artifact list
            # (so `all(a.exists() for a in artifacts)` is False).
            extract_artifacts = [brief_path, run_dir / "_force_reextract"]

        def stage_extract():
            srt_for_extract = trimmed_srt if not skip_silence_trim else src_srt
            cues = parse_srt(srt_for_extract)
            palette = load_palette()
            llm = _build_default_llm_client()
            er = _extract(script_text, cues, palette, llm=llm)
            brief = _assemble_brief(
                script=script_text,
                avatar_id=avatar, voice_id=voice,
                video_path=src_video, srt_path=src_srt,
                duration_s=source_duration_s,
                trim_result=trim_result if not skip_silence_trim else None,
                extraction=er,
                aspect_ratio=DEFAULT_ASPECT_RATIO,
                speed=speed,
                audio_speedup=effective_audio_speedup,
                applied_threshold_db=(
                    effective_threshold_db
                    if effective_threshold_db is not None
                    else -30.0
                ),
                applied_min_silence_s=(
                    effective_min_silence_s
                    if effective_min_silence_s is not None
                    else 0.2
                ),
                clothes_clip_path=clothes_clip_path,
                quiz_clip_path=quiz_clip_path,
                transitions=_resolve_transition_style(transition_style),
                sfx_enabled=sfx_enabled,
                speedup=speedup,
            )
            save_brief(brief, brief_path)
            return brief

        _run_stage(
            name="extract",
            artifacts=extract_artifacts,
            run_dir=run_dir, no_cache=no_cache, fn=stage_extract,
        )

        # 4. compose ------------------------------------------------------------
        def stage_compose():
            return _render_brief(brief_path, out_path)

        # Re-compose if brief.yaml is newer than out_path (mirror of the
        # extract-stage check that re-extracts when trimmed.srt is newer than
        # brief.yaml). Without this, hand-edits or auto-regenerations of
        # brief.yaml after a successful compose silently serve the stale mp4.
        compose_artifacts: list[Path] = [out_path]
        if (
            not no_cache
            and out_path.exists()
            and brief_path.exists()
            and brief_path.stat().st_mtime > out_path.stat().st_mtime
        ):
            compose_artifacts = [out_path, run_dir / "_force_recompose"]

        _run_stage(
            name="compose",
            artifacts=compose_artifacts,
            run_dir=run_dir, no_cache=no_cache, fn=stage_compose,
        )
        return out_path
