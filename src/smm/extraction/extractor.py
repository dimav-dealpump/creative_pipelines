"""LLM-driven extractor for SMM color-combo segments.

Public API:
    extract(script, srt_cues, palette, *, llm) -> ExtractionResult

The extractor is pure: it takes an LLMClient (Protocol) and never performs I/O
itself. The orchestrator (sub-spec 07) is responsible for combining the result
with Source/HeygenConfig/CompositorConfig to write a full Brief.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Protocol

from smm.brief import Half, Outro, Segment
from smm.extraction.prompts import (
    DEFAULT_OUTRO_SUBTITLE as _DEFAULT_OUTRO_SUBTITLE,
    DEFAULT_OUTRO_TEXT as _DEFAULT_OUTRO_TEXT,
    build_system_prompt,
    format_user_prompt,
)
from smm.heygen.srt import SrtCue
from smm.pantone import Palette


logger = logging.getLogger(__name__)

_RETRY_SYSTEM_SUFFIX = (
    "\n\nIMPORTANT: Output MUST be a single valid JSON object. "
    "Do not include any prose, code fences, or commentary."
)
_MAX_OUTRO_TEXT = 40
_MAX_OUTRO_SUBTITLE = 60

# Validation-retry loop (Layer 1, spec 2026-05-12-smm-extractor-robustness):
# when validation of the LLM output fails, re-issue the request with an
# error-feedback turn so Gemini can self-correct. Bounded by the env var
# below (default 2 retries → up to 3 LLM calls per extract).
_VALIDATION_RETRY_ENV = "SMM_EXTRACT_MAX_RETRIES"
_DEFAULT_VALIDATION_MAX_RETRIES = 2


class ExtractionError(RuntimeError):
    """Raised when the LLM output cannot be turned into a valid ExtractionResult."""


class NoColorContentError(ExtractionError):
    """Raised when the script does not mention recognizable colors (zero segments)."""


class LLMClient(Protocol):
    """Minimal LLM contract: take system + user prompts, return raw text response.

    Implementations are responsible for SDK setup, prompt caching, and surfacing
    transport errors. They do NOT parse the response — the extractor owns that.
    """

    def complete(self, *, system: str, user: str) -> str:
        """Send system + user prompts to the LLM and return the raw text response.

        Transport errors (HTTP 5xx, timeouts, rate limits) MUST propagate as
        exceptions and SHOULD be subclasses of RuntimeError. The extractor
        intentionally does NOT retry on transport errors — only on JSON-parse
        failures. Implementers handling retries internally should bound them
        and raise on exhaustion.

        The returned string SHOULD be a JSON object (or be parseable as one
        after stripping common LLM idioms like ```json fences). Truncated
        responses raising json.JSONDecodeError will trigger the extractor's
        one-retry policy.
        """
        ...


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

    Pipeline:
        1. Build system + user prompts (palette-stable system prompt for caching).
        2. Call llm.complete; parse JSON; one stricter retry on parse failure.
        3. Schema validate (`segments` is a non-empty list).
        4. Per-segment + cross-segment validation (palette, single-cue, contiguity, no-overlap).
        5. Coverage validation (segments + optional outro fully cover [1, n_cues]).
        6. Outro validation (cue_range types, text/subtitle length).
        7. If steps 3-6 raise ExtractionError (excluding NoColorContentError),
           reissue the LLM call with an error-feedback turn and re-validate.
           Bounded by SMM_EXTRACT_MAX_RETRIES (default 2).

    Raises:
        ExtractionError: LLM JSON is invalid after one parse-retry, or the
            result fails validation on every retry attempt (last error verbatim).
        NoColorContentError: extractor parsed valid JSON but found zero segments.
            Never retried — the LLM's "no colors here" is operator-meaningful.
    """
    system = build_system_prompt(palette)
    user = format_user_prompt(script, srt_cues)
    max_retries = _max_validation_retries()
    n_cues = len(srt_cues)

    current_user = user
    for attempt in range(max_retries + 1):
        data = _call_and_parse(llm, system=system, user=current_user)
        try:
            return _build_result(data, palette=palette, n_cues=n_cues)
        except NoColorContentError:
            raise
        except ExtractionError as e:
            if attempt < max_retries:
                logger.info(
                    "extractor validation failed on attempt %d/%d (%s); "
                    "retrying with error-feedback turn",
                    attempt + 1, max_retries + 1, e,
                )
                current_user = _build_retry_user_prompt(user, str(e))
                continue
            logger.info(
                "extractor validation exhausted after %d attempt(s); "
                "raising last error: %s",
                max_retries + 1, e,
            )
            raise

    # Unreachable: the loop either returns or raises on the final attempt.
    raise AssertionError("extract: retry loop exited without returning or raising")


def _call_and_parse(llm: LLMClient, *, system: str, user: str) -> Any:
    """One LLM call + JSON parse, with the existing one-shot suffix retry on parse failure."""
    raw = llm.complete(system=system, user=user)
    try:
        return _parse_json(raw)
    except ValueError:
        raw = llm.complete(system=system + _RETRY_SYSTEM_SUFFIX, user=user)
        try:
            return _parse_json(raw)
        except ValueError as e:
            raise ExtractionError(
                f"LLM returned invalid JSON twice. Last attempt:\n{raw[:500]}"
            ) from e


def _build_retry_user_prompt(original_user: str, error_msg: str) -> str:
    """Append a 'fix-up' turn to the original user prompt with the validation error."""
    return (
        f"{original_user}\n\n---\n\n"
        f"Your previous output failed validation:\n  {error_msg}\n\n"
        f"Re-emit the JSON with this fixed. Same input, same rules. "
        f"Output only JSON."
    )


def _max_validation_retries() -> int:
    raw = os.environ.get(_VALIDATION_RETRY_ENV)
    if raw is None:
        return _DEFAULT_VALIDATION_MAX_RETRIES
    try:
        n = int(raw)
    except ValueError:
        logger.warning(
            "ignoring non-integer %s=%r; falling back to default %d",
            _VALIDATION_RETRY_ENV, raw, _DEFAULT_VALIDATION_MAX_RETRIES,
        )
        return _DEFAULT_VALIDATION_MAX_RETRIES
    return max(0, n)


def _strip_json_fences(s: str) -> str:
    """Strip ```json...``` fences and surrounding whitespace.

    Common LLM output idiom: '```json\n{...}\n```' or '```\n{...}\n```'.
    Does NOT attempt prose-extraction; let the retry handle prose.
    """
    s = s.strip()
    if s.startswith("```"):
        # Drop opening fence (with optional language tag)
        first_newline = s.find("\n")
        s = s[first_newline + 1:] if first_newline != -1 else s[3:]
        if s.endswith("```"):
            s = s[:-3]
    return s.strip()


def _parse_json(raw: str) -> Any:
    """Strict JSON parse. Returns whatever `json.loads` produces (caller validates shape)."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("empty LLM response")
    return json.loads(_strip_json_fences(raw))


def _build_result(
    data: dict[str, Any], *, palette: Palette, n_cues: int,
) -> ExtractionResult:
    """Convert parsed JSON dict → ExtractionResult, raising on validation error."""
    if not isinstance(data, dict):
        raise ExtractionError(f"top-level JSON must be an object; got {type(data).__name__}")
    raw_segments = data.get("segments")
    if not isinstance(raw_segments, list):
        raise ExtractionError("missing or non-list `segments` in LLM output")
    if len(raw_segments) == 0:
        raise NoColorContentError("LLM emitted zero segments — script may have no color mentions")

    segments = [_build_segment(s, idx=i) for i, s in enumerate(raw_segments)]
    try:
        outro = _build_outro(data.get("outro"))
    except KeyError as e:
        raise ExtractionError(f"outro: missing required field {e}") from e

    _validate_segments(segments, palette=palette, n_cues=n_cues)
    _validate_coverage(segments, outro=outro, n_cues=n_cues)
    if outro is not None:
        _validate_outro(outro, n_cues=n_cues)

    return ExtractionResult(segments=segments, outro=outro)


def _build_segment(s: Any, *, idx: int) -> Segment:
    if not isinstance(s, dict):
        raise ExtractionError(f"segment {idx}: must be an object; got {type(s).__name__}")
    try:
        cue_range_raw = s["cue_range"]
        base = s["base"]
        halves_raw = s["halves"]
    except KeyError as e:
        raise ExtractionError(f"segment {idx}: missing required field {e}") from e
    if not isinstance(cue_range_raw, list) or len(cue_range_raw) != 2:
        raise ExtractionError(
            f"segment {idx}: cue_range must be [start, end]; got {cue_range_raw!r}"
        )
    if not isinstance(base, str):
        raise ExtractionError(
            f"segment {idx}: base must be a string; got {type(base).__name__}"
        )
    if not isinstance(halves_raw, list):
        raise ExtractionError(f"segment {idx}: `halves` must be a list")
    halves = [_build_half(h, seg_idx=idx, half_idx=j) for j, h in enumerate(halves_raw)]
    return Segment(cue_range=list(cue_range_raw), base=base, halves=halves)


def _validate_segments(
    segments: list[Segment], *, palette: Palette, n_cues: int,
) -> None:
    """Per-segment + cross-segment validation (palette, single-cue, ordering, no-overlap)."""
    prev_end = 0
    for i, seg in enumerate(segments):
        if seg.base not in palette:
            raise ExtractionError(
                f"segment {i}: base color {seg.base!r} not in canonical palette"
            )
        if not 1 <= len(seg.halves) <= 2:
            raise ExtractionError(
                f"segment {i}: halves must be length 1 or 2; got {len(seg.halves)}"
            )
        for j, h in enumerate(seg.halves):
            if h.contrast not in palette:
                raise ExtractionError(
                    f"segment {i} half {j}: contrast {h.contrast!r} not in canonical palette"
                )
        # cue_range entries: int (not bool)
        a, b = seg.cue_range
        for x in (a, b):
            if not isinstance(x, int) or isinstance(x, bool):
                raise ExtractionError(
                    f"segment {i}: cue_range entries must be int; got {seg.cue_range!r}"
                )
        # bounds
        if a < 1 or b > n_cues:
            raise ExtractionError(
                f"segment {i}: cue_range {seg.cue_range} out of bounds "
                f"(valid range is [1, {n_cues}])"
            )
        # Inverted range (start > end) is always invalid.
        if a > b:
            raise ExtractionError(
                f"segment {i}: cue_range {seg.cue_range} is inverted (start > end)"
            )
        # ordering / overlap
        if a <= prev_end:
            raise ExtractionError(
                f"segment {i}: cue_range {seg.cue_range} overlaps previous "
                f"(previous ended at {prev_end})"
            )
        prev_end = b


def _validate_coverage(
    segments: list[Segment], *, outro: Outro | None, n_cues: int,
) -> None:
    """No gaps in [1, n_cues] between segments + (optional) outro."""
    expected = 1
    for i, seg in enumerate(segments):
        a, _ = seg.cue_range
        if a != expected:
            raise ExtractionError(
                f"segment {i}: cue_range starts at {a} but expected {expected}; "
                f"segments must start at cue 1 and be contiguous (no gaps)"
            )
        expected = seg.cue_range[1] + 1
    # `expected` now points at the cue immediately after the last segment.
    last_covered = expected - 1
    if outro is None:
        if last_covered != n_cues:
            raise ExtractionError(
                f"segments cover cues 1..{last_covered}; "
                f"need either segments through cue {n_cues} or an outro covering "
                f"cues {expected}..{n_cues}"
            )
    else:
        oa, ob = outro.cue_range
        if oa != expected or ob != n_cues:
            raise ExtractionError(
                f"outro cue_range {outro.cue_range} must be "
                f"[{expected}, {n_cues}] to fully cover the timeline"
            )


def _build_half(h: Any, *, seg_idx: int, half_idx: int) -> Half:
    if not isinstance(h, dict):
        raise ExtractionError(
            f"segment {seg_idx} half {half_idx}: must be an object; got {type(h).__name__}"
        )
    try:
        contrast = h["contrast"]
        adj = h["adj"]
    except KeyError as e:
        raise ExtractionError(
            f"segment {seg_idx} half {half_idx}: missing required field {e}"
        ) from e
    if not isinstance(contrast, str):
        raise ExtractionError(
            f"segment {seg_idx} half {half_idx}: contrast must be a string; "
            f"got {type(contrast).__name__}"
        )
    if not isinstance(adj, str):
        raise ExtractionError(
            f"segment {seg_idx} half {half_idx}: adj must be a string; "
            f"got {type(adj).__name__}"
        )
    if not adj.strip():
        raise ExtractionError(
            f"segment {seg_idx} half {half_idx}: adj must be non-empty"
        )
    return Half(contrast=contrast, adj=adj)


def _build_outro(raw: Any) -> Outro | None:
    """Build Outro with default text/subtitle if missing. Length checks in `_validate_outro`."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ExtractionError(f"`outro` must be an object or null; got {type(raw).__name__}")
    cue_range_raw = raw["cue_range"]  # KeyError caught by _build_result and re-raised as ExtractionError
    if not isinstance(cue_range_raw, list) or len(cue_range_raw) != 2:
        raise ExtractionError(
            f"outro: cue_range must be [start, end]; got {cue_range_raw!r}"
        )
    for x in cue_range_raw:
        if not isinstance(x, int) or isinstance(x, bool):
            raise ExtractionError(
                f"outro: cue_range entries must be int; got {cue_range_raw!r}"
            )
    text = (raw.get("text") or "").strip() or _DEFAULT_OUTRO_TEXT
    subtitle = (raw.get("cta_subtitle") or "").strip() or _DEFAULT_OUTRO_SUBTITLE
    return Outro(cue_range=list(cue_range_raw), text=text, cta_subtitle=subtitle)


def _validate_outro(outro: Outro, *, n_cues: int) -> None:
    """Length checks for outro text/subtitle.

    Coverage / placement / cue_range types are already enforced upstream
    (`_validate_coverage` and `_build_outro`).
    """
    if len(outro.text) > _MAX_OUTRO_TEXT:
        raise ExtractionError(
            f"outro.text too long ({len(outro.text)} > {_MAX_OUTRO_TEXT})"
        )
    if len(outro.cta_subtitle) > _MAX_OUTRO_SUBTITLE:
        raise ExtractionError(
            f"outro.cta_subtitle too long ({len(outro.cta_subtitle)} > {_MAX_OUTRO_SUBTITLE})"
        )
