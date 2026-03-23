"""BriefProcessor: transforms a CreativeBrief into a ProcessedBrief via LLM."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from openai import APIError, OpenAI

from src.config import settings

SegmentType = Literal["hook", "body", "cta"]
VALID_SEGMENT_TYPES = ("hook", "body", "cta")
VALID_PLATFORMS = ("meta", "tiktok", "youtube_shorts")
VALID_ANCHOR_MODES = ("first_clip", "reference_clip", "average")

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
    transition: str | None = None
    transition_duration: float = 0.5
    voice_id: str = "default"
    caption_style: str = "bold_white"
    output_path: Path = Path("output/final.mp4")

    def __post_init__(self) -> None:
        if self.duration_target <= 0:
            raise ValueError(f"duration_target must be positive, got {self.duration_target}")
        if not 0.0 <= self.style_consistency <= 1.0:
            raise ValueError(
                f"style_consistency must be between 0.0 and 1.0, got {self.style_consistency}"
            )
        if self.platform not in VALID_PLATFORMS:
            raise ValueError(
                f"Unknown platform '{self.platform}'. Valid: {list(VALID_PLATFORMS)}"
            )
        if self.style_anchor_mode not in VALID_ANCHOR_MODES:
            raise ValueError(
                f"Unknown style_anchor_mode '{self.style_anchor_mode}'. "
                f"Valid: {list(VALID_ANCHOR_MODES)}"
            )
        if self.transition is not None and not (0.1 <= self.transition_duration <= 2.0):
            raise ValueError(
                f"transition_duration must be between 0.1 and 2.0, "
                f"got {self.transition_duration}"
            )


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
    processing_cost: float = 0.0

    @property
    def estimated_duration(self) -> float:
        return sum(s.target_duration for s in self.segments)


class BriefProcessor:
    """Transforms a CreativeBrief into a ProcessedBrief via LLM."""

    SYSTEM_PROMPT = """You are a creative ad scriptwriter. Given a creative brief, produce a voiceover script broken into timed segments.

Output ONLY valid JSON matching this exact schema:
{
  "full_script": "<complete voiceover script as a single string>",
  "segments": [
    {
      "segment_text": "<voiceover text for this segment>",
      "segment_type": "<hook|body|cta>",
      "target_duration": <seconds as float>,
      "visual_search_queries": ["<concrete visual description 1>", "<concrete visual description 2>"],
      "visual_style_hint": "<visual style note>"
    }
  ]
}

Rules:
- Write the full voiceover script from the provided hook, body, and CTA text
- Break it into segments: start with "hook", then one or more "body" segments, end with "cta"
- Segment durations MUST sum to the target duration
- visual_search_queries: 2-3 per segment. These must be CONCRETE visual descriptions suitable for image search (e.g. "close-up of hands typing on laptop keyboard", "wide aerial shot of city at sunset"). NOT abstract concepts.
- visual_style_hint: derive from the creative direction for each segment"""

    def __init__(self, model: str | None = None) -> None:
        self.model = model or settings.llm_model
        self._client: OpenAI | None = None

    def _get_client(self) -> OpenAI:
        """Lazy-initialize the OpenAI client on first use."""
        if self._client is None:
            self._client = OpenAI(api_key=settings.openai_api_key)
        return self._client

    def _call_llm(self, messages: list[dict]) -> tuple[dict, float]:
        """Call LLM and return parsed JSON response with cost."""
        try:
            response = self._get_client().chat.completions.create(
                model=self.model,
                messages=messages,
                response_format={"type": "json_object"},
            )
        except APIError as e:
            raise RuntimeError(f"OpenAI API error: {e}") from e

        if not response.choices:
            raise ValueError("LLM returned empty choices list (possibly content filtered)")

        content = response.choices[0].message.content
        try:
            data = json.loads(content)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse LLM response as JSON: {e}\nRaw: {content}")

        if response.usage is not None:
            cost = (
                response.usage.prompt_tokens * 0.15
                + response.usage.completion_tokens * 0.60
            ) / 1_000_000
        else:
            cost = 0.0

        return data, cost

    def process(self, brief: CreativeBrief) -> ProcessedBrief:
        """Transform a creative brief into a processed brief with timed segments."""
        user_msg = (
            f"Hook: {brief.hook_text}\n"
            f"Body: {brief.body_text}\n"
            f"CTA: {brief.cta_text}\n"
            f"Creative direction: {brief.creative_direction}\n"
            f"Platform: {brief.platform}\n"
            f"Target duration: {brief.duration_target} seconds"
        )
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        raw, cost = self._call_llm(messages)
        full_script, segments = self._parse_response(raw, brief.duration_target)

        return ProcessedBrief(
            full_script=full_script,
            segments=segments,
            platform_specs=PlatformSpecs.for_platform(brief.platform),
            style_config=StyleConfig(
                consistency=brief.style_consistency,
                anchor_mode=brief.style_anchor_mode,
                reference_path=brief.style_reference_path,
            ),
            processing_cost=cost,
        )

    def _parse_response(
        self, data: dict, duration_target: int
    ) -> tuple[str, list[ScriptSegment]]:
        """Validate and parse LLM response into full_script + ScriptSegments."""
        if "full_script" not in data or "segments" not in data:
            raise ValueError(
                f"Missing required field: need 'full_script' and 'segments', "
                f"got: {list(data.keys())}"
            )

        segments = []
        for i, seg in enumerate(data["segments"]):
            seg_type = seg.get("segment_type", "")
            if seg_type not in VALID_SEGMENT_TYPES:
                raise ValueError(
                    f"Invalid segment_type '{seg_type}' in segment {i}. "
                    f"Must be one of {VALID_SEGMENT_TYPES}"
                )

            queries = seg.get("visual_search_queries", [])
            if not queries:
                raise ValueError(
                    f"Segment {i} has empty visual_search_queries. "
                    "Each segment needs at least one visual description."
                )
            if not 2 <= len(queries) <= 3:
                logger.warning(
                    "Segment %d has %d visual_search_queries (expected 2-3)", i, len(queries)
                )

            for field in ("segment_text", "target_duration"):
                if field not in seg:
                    raise ValueError(
                        f"Missing required field '{field}' in segment {i}: {list(seg.keys())}"
                    )

            style_hint = seg.get("visual_style_hint", "")
            if not style_hint:
                logger.warning("Segment %d is missing visual_style_hint", i)

            segments.append(ScriptSegment(
                segment_text=seg["segment_text"],
                segment_type=seg_type,
                target_duration=float(seg["target_duration"]),
                visual_search_queries=queries,
                visual_style_hint=style_hint,
            ))

        total = sum(s.target_duration for s in segments)
        if duration_target > 0 and abs(total - duration_target) / duration_target > 0.1:
            logger.warning(
                "Segment durations sum to %.1fs, target was %ds (%.0f%% drift)",
                total, duration_target, abs(total - duration_target) / duration_target * 100,
            )

        return data["full_script"], segments
