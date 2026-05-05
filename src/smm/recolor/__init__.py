"""Color-matched model cutouts via Gemini image-edit + persistent cache.

Public surface:
    recolor_for_segment(
        base, contrast, n,
        *, source_cutouts=None, cache_dir=None, gemini=None,
        rematte_fn=None, palette=None,
    ) -> list[Path]
    RecolorError                — raised on any failure
    RecolorCache, CacheEntry    — for tooling / inspection (e.g. prebake CLI)
    CacheError                  — cache I/O failures
    GeminiImageClient           — Protocol; for tests / alternative backends
    GeminiImageGenAIClient      — real google-genai adapter
"""
from __future__ import annotations

from smm.recolor.cache import CacheEntry, CacheError, RecolorCache
from smm.recolor.gemini import GeminiImageClient, GeminiImageGenAIClient
from smm.recolor.pipeline import RecolorError, recolor_for_segment

__all__ = [
    "CacheEntry",
    "CacheError",
    "GeminiImageClient",
    "GeminiImageGenAIClient",
    "RecolorCache",
    "RecolorError",
    "recolor_for_segment",
]
