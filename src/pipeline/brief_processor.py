"""BriefProcessor: transforms a CreativeBrief into a ProcessedBrief via LLM."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from openai import OpenAI

from src.config import settings

SegmentType = Literal["hook", "body", "cta"]
VALID_SEGMENT_TYPES = ("hook", "body", "cta")

logger = logging.getLogger(__name__)


@dataclass
class CreativeBrief:
    """User-facing input describing an ad creative."""
    hook_text: str
    body_text: str
    cta_text: str
    creative_direction: str
    platform: str = "meta"
    duration_target: int = 30
    style_consistency: float = 0.4
    style_anchor_mode: str = "first_clip"
    style_reference_path: Path | None = None


@dataclass
class ScriptSegment:
    """One timed chunk of the voiceover script."""
    segment_text: str
    segment_type: SegmentType
    target_duration: float
    visual_search_queries: list[str]
    visual_style_hint: str


@dataclass
class PlatformSpecs:
    """Resolution and limits for a target platform."""
    width: int
    height: int
    max_duration: int
    safe_zone_pct: float

    @classmethod
    def for_platform(cls, platform: str) -> PlatformSpecs:
        presets = {
            "meta": cls(width=1080, height=1920, max_duration=60, safe_zone_pct=0.9),
            "tiktok": cls(width=1080, height=1920, max_duration=60, safe_zone_pct=0.85),
            "youtube_shorts": cls(width=1080, height=1920, max_duration=60, safe_zone_pct=0.9),
        }
        if platform not in presets:
            raise ValueError(f"Unknown platform: {platform}. Valid: {list(presets.keys())}")
        return presets[platform]


@dataclass
class StyleConfig:
    """Style parameters for downstream asset selection."""
    consistency: float
    anchor_mode: str
    reference_path: Path | None


@dataclass
class ProcessedBrief:
    """Output of BriefProcessor: structured, timed script with visual queries."""
    full_script: str
    segments: list[ScriptSegment]
    platform_specs: PlatformSpecs
    style_config: StyleConfig

    @property
    def estimated_duration(self) -> float:
        return sum(s.target_duration for s in self.segments)


class BriefProcessor:
    """Transforms a CreativeBrief into a ProcessedBrief via LLM."""

    def __init__(self, model: str | None = None) -> None:
        self.model = model or settings.llm_model
        self._client = OpenAI(api_key=settings.openai_api_key)

    def _call_llm(self, messages: list[dict]) -> dict:
        """Call LLM and return parsed JSON response."""
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        try:
            return json.loads(content)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse LLM response as JSON: {e}\nRaw: {content}")
