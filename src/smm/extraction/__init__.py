"""LLM-driven extractor: VO script + SRT cues → segments + optional outro."""
from __future__ import annotations

from smm.extraction.extractor import (
    ExtractionError,
    ExtractionResult,
    LLMClient,
    NoColorContentError,
    extract,
)

__all__ = [
    "ExtractionError",
    "ExtractionResult",
    "LLMClient",
    "NoColorContentError",
    "extract",
]
