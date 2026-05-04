"""LLM-driven extractor for SMM color-combo segments.

Public API:
    extract(script, srt_cues, palette, *, llm) -> ExtractionResult

The extractor is pure: it takes an LLMClient (Protocol) and never performs I/O
itself. The orchestrator (sub-spec 07) is responsible for combining the result
with Source/HeygenConfig/CompositorConfig to write a full Brief.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from smm.brief import Outro, Segment
from smm.heygen.srt import SrtCue
from smm.pantone import Palette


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
    raise NotImplementedError("implemented in Task 3+")
