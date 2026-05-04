"""LLM-driven extractor for SMM color-combo segments.

Public API:
    extract(script, srt_cues, palette, *, llm) -> ExtractionResult

The extractor is pure: it takes an LLMClient (Protocol) and never performs I/O
itself. The orchestrator (sub-spec 07) is responsible for combining the result
with Source/HeygenConfig/CompositorConfig to write a full Brief.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol

from smm.brief import Half, Outro, Segment
from smm.extraction.prompts import build_system_prompt, format_user_prompt
from smm.heygen.srt import SrtCue
from smm.pantone import Palette


_RETRY_SYSTEM_SUFFIX = (
    "\n\nIMPORTANT: Output MUST be a single valid JSON object. "
    "Do not include any prose, code fences, or commentary."
)
_DEFAULT_OUTRO_TEXT = "FIND YOUR STYLE"
_DEFAULT_OUTRO_SUBTITLE = 'COMMENT  "QUIZ"  →  BIO'
_MAX_OUTRO_TEXT = 40
_MAX_OUTRO_SUBTITLE = 60


class ExtractionError(RuntimeError):
    """Raised when the LLM output cannot be turned into a valid ExtractionResult."""


class NoColorContentError(ExtractionError):
    """Raised when the script does not mention recognizable colors (zero segments)."""


class LLMClient(Protocol):
    """Minimal LLM contract: take system + user prompts, return raw text response.

    Implementations are responsible for SDK setup, prompt caching, and surfacing
    transport errors. They do NOT parse the response — the extractor owns that.
    """

    def complete(self, *, system: str, user: str) -> str: ...


@dataclass
class ExtractionResult:
    """Output of `extract()`. Caller combines with Source/Compositor → full Brief."""

    segments: list[Segment]
    outro: Outro | None


def extract(
    script: str,
    srt_cues: list[SrtCue],
    palette: Palette,
    *,
    llm: LLMClient,
) -> ExtractionResult:
    """Extract color-combo segments from script + SRT cues using `llm`.

    Raises:
        ExtractionError: LLM JSON is invalid after one retry, or the result
            fails schema/color/cue validation.
        NoColorContentError: extractor parsed valid JSON but found zero segments.
    """
    system = build_system_prompt(palette)
    user = format_user_prompt(script, srt_cues)

    raw = llm.complete(system=system, user=user)
    try:
        data = _parse_json(raw)
    except ValueError:
        raw = llm.complete(system=system + _RETRY_SYSTEM_SUFFIX, user=user)
        try:
            data = _parse_json(raw)
        except ValueError as e:
            raise ExtractionError(
                f"LLM returned invalid JSON twice. Last attempt:\n{raw[:500]}"
            ) from e

    return _build_result(data, palette=palette, n_cues=len(srt_cues))


def _parse_json(raw: str) -> Any:
    """Strict JSON parse. Returns whatever `json.loads` produces (caller validates shape)."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("empty LLM response")
    return json.loads(raw)


def _build_result(
    data: dict[str, Any], *, palette: Palette, n_cues: int,
) -> ExtractionResult:
    """Convert parsed JSON dict → ExtractionResult, raising on validation error.

    Validation order:
      1. schema (presence + shape of `segments`)
      2. zero-segment short-circuit → NoColorContentError
      3. per-segment field validation (cue_range, halves, colors)  [Task 4]
      4. cross-segment validation (single-cue, contiguity, no-overlap, coverage) [Task 4]
      5. outro (defaults, length, cue placement)  [Task 5]
    """
    if not isinstance(data, dict):
        raise ExtractionError(f"top-level JSON must be an object; got {type(data).__name__}")
    raw_segments = data.get("segments")
    if not isinstance(raw_segments, list):
        raise ExtractionError("missing or non-list `segments` in LLM output")
    if len(raw_segments) == 0:
        raise NoColorContentError("LLM emitted zero segments — script may have no color mentions")

    segments: list[Segment] = []
    for i, s in enumerate(raw_segments):
        if not isinstance(s, dict):
            raise ExtractionError(f"segment {i}: must be an object; got {type(s).__name__}")
        try:
            cue_range = list(s["cue_range"])
            base = s["base"]
            halves_raw = s["halves"]
        except KeyError as e:
            raise ExtractionError(f"segment {i}: missing required field {e}") from e
        if not isinstance(halves_raw, list):
            raise ExtractionError(f"segment {i}: `halves` must be a list")
        halves = [_build_half(h, seg_idx=i, half_idx=j) for j, h in enumerate(halves_raw)]
        segments.append(Segment(cue_range=cue_range, base=base, halves=halves))

    try:
        outro = _build_outro(data.get("outro"))
    except KeyError as e:
        raise ExtractionError(f"outro: missing required field {e}") from e
    return ExtractionResult(segments=segments, outro=outro)


def _build_half(h: Any, *, seg_idx: int, half_idx: int) -> Half:
    if not isinstance(h, dict):
        raise ExtractionError(
            f"segment {seg_idx} half {half_idx}: must be an object; got {type(h).__name__}"
        )
    try:
        return Half(contrast=h["contrast"], adj=h["adj"])
    except KeyError as e:
        raise ExtractionError(
            f"segment {seg_idx} half {half_idx}: missing required field {e}"
        ) from e


def _build_outro(raw: Any) -> Outro | None:
    """Stub for Task 3; full validation lands in Task 5."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ExtractionError(f"`outro` must be an object or null; got {type(raw).__name__}")
    cue_range = list(raw["cue_range"])  # KeyError caught by _build_result and re-raised as ExtractionError
    text = raw.get("text") or _DEFAULT_OUTRO_TEXT
    subtitle = raw.get("cta_subtitle") or _DEFAULT_OUTRO_SUBTITLE
    return Outro(cue_range=cue_range, text=text, cta_subtitle=subtitle)
