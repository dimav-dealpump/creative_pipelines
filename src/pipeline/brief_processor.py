"""BriefProcessor: transforms a CreativeBrief into a ProcessedBrief via LLM."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

from src.captions.ass_generator import CaptionStyle
from src.pipeline.llm_provider import LLMProvider, create_llm_provider

SegmentType = Literal["hook", "body", "cta"]
VALID_SEGMENT_TYPES = ("hook", "body", "cta")
VALID_PLATFORMS = ("meta", "tiktok", "youtube_shorts")
VALID_ANCHOR_MODES = ("first_clip", "reference_clip", "average")

# Verbatim mode: words-per-second placeholder for target_duration.
# Matches the ~2.5-2.6 wps measured in cut-rhythm validation against
# the Amazon UGC reference. stage2 overwrites this with measured VO
# duration, so this is informational until TTS runs.
VERBATIM_WPM = 2.5

logger = logging.getLogger(__name__)


class VerbatimDriftError(ValueError):
    """LLM altered the user's spoken words in verbatim mode."""

    def __init__(self, user_text: str, annotated_text: str, segment_type: str) -> None:
        self.user_text = user_text
        self.annotated_text = annotated_text
        self.segment_type = segment_type
        super().__init__(
            f"Verbatim drift in {segment_type} segment: "
            f"expected {user_text!r}, got {annotated_text!r} after normalization"
        )


_PROMPT_PATH = Path(__file__).resolve().parent.parent.parent / "prompts" / "brief_processor.md"
_PROMPT_V3_PATH = Path(__file__).resolve().parent.parent.parent / "prompts" / "brief_processor_v3.md"
_PROMPT_VERBATIM_PATH = Path(__file__).resolve().parent.parent.parent / "prompts" / "brief_processor_verbatim.md"

VOICE_STYLE_GUIDANCE: dict[str, str] = {
    "auto": (
        "Choose audio tags, delivery style, and pacing entirely based on the "
        "brief's content. Use the full range of available tags freely. No "
        "stylistic constraints — just make it sound great."
    ),
    "energetic": (
        "Lean toward high energy. Suggested: [excited], [cheerfully], [laughs], "
        "[gasps]. Fast pacing with — interruptions and short punchy lines. But "
        "vary the rhythm — drop in a [pause] or [softly] moment for contrast "
        "when it serves the story. Feel free to mix in other tags and delivery "
        "shifts wherever the script benefits."
    ),
    "calm": (
        "Lean toward serenity and reassurance. Suggested: [calm], [softly], "
        "[warm tone], [gentle]. Use [pause] and ... for breathing room. Longer "
        "flowing sentences. But don't flatten — let genuine moments of warmth or "
        "quiet excitement come through. Feel free to mix in other tags and "
        "delivery shifts wherever the script benefits."
    ),
    "urgent": (
        "Lean toward urgency and impact. Suggested: [rushed], [emphasized], "
        "[dramatic tone], [intense]. Short sentences, — cuts, [pause] before key "
        "reveals. But balance — relentless urgency numbs; a brief [softly] or "
        "... moment before the climax hits harder. Feel free to mix in other "
        "tags and delivery shifts wherever the script benefits."
    ),
    "playful": (
        "Lean toward fun and lightness. Suggested: [playfully], [mischievously], "
        "[giggle], [laughs softly]. Conversational rhythm, surprises, — asides. "
        "But ground it — a [sincerely] or [warmly] moment keeps playful from "
        "becoming silly. Feel free to mix in other tags and delivery shifts "
        "wherever the script benefits."
    ),
    "cinematic": (
        "Lean toward grandeur and gravitas. Suggested: [dramatic tone], "
        "[documentary style], [pause], [inner monologue]. Build tension with "
        "... trailing moments. But let the story breathe — not every line needs "
        "weight; contrast with lighter [curiously] or [softly] beats. Feel free "
        "to mix in other tags and delivery shifts wherever the script benefits."
    ),
    "warm": (
        "Lean toward approachability and genuine connection. Suggested: [warmly], "
        "[smiling], [cheerfully], [laughs softly]. Natural conversational flow, "
        "like talking to a good friend. But keep it real — a [sighs] or "
        "[hesitates] moment adds authenticity. Feel free to mix in other tags "
        "and delivery shifts wherever the script benefits."
    ),
    "mysterious": (
        "Lean toward intrigue and tension. Suggested: [whispers], [pause], "
        "[curious], [dramatic tone]. Use ... trailing speech and slow reveals. "
        "But don't be monotone — surprise the listener with unexpected [excited] "
        "or [laughs] shifts. Feel free to mix in other tags and delivery shifts "
        "wherever the script benefits."
    ),
    "professional": (
        "Lean toward authority and clarity. Suggested: [confidently], "
        "[deliberately], [calm], [emphasized]. Measured pacing, clean delivery. "
        "But not robotic — weave in [warmly] or a subtle [pause] to keep the "
        "human connection. Feel free to mix in other tags and delivery shifts "
        "wherever the script benefits."
    ),
    "raw": (
        "Lean toward unpolished realness. Suggested: [hesitates], [sighs], "
        "[clears throat], [stammers]. Natural speech patterns with — "
        "self-corrections and ... trailing thoughts. Like someone talking to a "
        "friend, not performing. But don't overdo imperfection — the message "
        "still needs to land. Feel free to mix in other tags and delivery shifts "
        "wherever the script benefits."
    ),
}


@dataclass
class CreativeBrief:
    """User-facing input describing an ad creative."""
    hook_text: str = ""
    body_text: str = ""
    cta_text: str = ""
    creative_direction: str = ""
    brief_text: str | None = None
    platform: str = "meta"
    duration_target: int = 30
    style_consistency: float = 0.05
    style_anchor_mode: str = "first_clip"
    style_reference_path: Path | None = None
    default_transition: str | None = None
    default_transition_duration: float = 0.3
    transition_overrides: list[dict] | None = None
    clip_transition_overrides: list[dict] | None = None
    voice_id: str = "default"
    tts_model: str = "eleven_v3"
    voice_style: str = "auto"
    caption_style: str | CaptionStyle = "bold_white"
    background_music_path: Path | None = None
    music_volume: float = 0.2
    music_fade_in: float = 2.0
    music_fade_out: float = 2.0
    music_loop: bool = True
    music_duck: bool = True
    music_trim_start: float = 0.0
    music_trim_end: float | None = None
    output_path: Path = Path("output/final.mp4")
    tags: list[str] = field(default_factory=list)
    target_cut_duration: float | None = None
    character_id: UUID | None = None
    character_consistency: bool = False
    verbatim: bool = False
    script_aware_rewrite: bool = False  # pre-TTS rewrite of segments with weak library coverage

    def __post_init__(self) -> None:
        if self.verbatim:
            if self.brief_text:
                raise ValueError(
                    "verbatim mode uses hook_text/body_text/cta_text, not brief_text"
                )
            if not (self.hook_text or self.body_text or self.cta_text):
                raise ValueError(
                    "verbatim mode requires at least one of hook_text/body_text/cta_text"
                )
            if self.tts_model != "eleven_v3":
                raise ValueError(
                    "verbatim mode requires tts_model='eleven_v3' (audio tags need V3)"
                )
            for _field_name, _field_val in (
                ("hook_text", self.hook_text),
                ("body_text", self.body_text),
                ("cta_text", self.cta_text),
            ):
                if "[" in _field_val or "]" in _field_val:
                    raise ValueError(
                        f"verbatim mode rejects square brackets in {_field_name} "
                        f"(they would be stripped by drift detection — use parentheses "
                        f"or rewrite). Got: {_field_val!r}"
                    )
        if not self.brief_text and not (self.hook_text or self.body_text or self.cta_text):
            raise ValueError("Provide either brief_text or hook_text/body_text/cta_text")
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
        if self.default_transition is not None and not (0.1 <= self.default_transition_duration <= 2.0):
            raise ValueError(
                f"default_transition_duration must be between 0.1 and 2.0, "
                f"got {self.default_transition_duration}"
            )
        if not 0.0 <= self.music_volume <= 1.0:
            raise ValueError(
                f"music_volume must be between 0.0 and 1.0, got {self.music_volume}"
            )
        if self.music_fade_in < 0:
            raise ValueError(f"music_fade_in must be non-negative, got {self.music_fade_in}")
        if self.music_fade_out < 0:
            raise ValueError(f"music_fade_out must be non-negative, got {self.music_fade_out}")
        if self.music_trim_start < 0:
            raise ValueError(f"music_trim_start must be non-negative, got {self.music_trim_start}")
        if self.music_trim_end is not None and self.music_trim_end <= self.music_trim_start:
            raise ValueError(
                f"music_trim_end must be greater than music_trim_start, "
                f"got start={self.music_trim_start}, end={self.music_trim_end}"
            )
        if self.voice_style not in VOICE_STYLE_GUIDANCE:
            logger.warning(
                "Unknown voice_style '%s', will fall back to 'auto'", self.voice_style
            )
        if self.target_cut_duration is not None:
            if not 0.3 <= self.target_cut_duration <= 5.0:
                raise ValueError(
                    f"target_cut_duration must be between 0.3 and 5.0 seconds, "
                    f"got {self.target_cut_duration}"
                )
        if isinstance(self.character_id, str):
            self.character_id = UUID(self.character_id)
        if self.character_consistency and self.character_id is None:
            raise ValueError(
                "character_consistency=True requires character_id to be set"
            )


@dataclass
class ScriptSegment:
    """One timed chunk of the voiceover script."""
    segment_text: str
    segment_type: SegmentType
    target_duration: float
    visual_search_queries: list[str]
    visual_style_hint: str
    segment_id: str = field(default_factory=lambda: str(uuid4()))
    requires_character: bool = False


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
    tags: list[str] = field(default_factory=list)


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

    def __init__(self, provider: LLMProvider | None = None) -> None:
        self.provider = provider or create_llm_provider()
        if not _PROMPT_PATH.exists():
            raise FileNotFoundError(
                f"System prompt not found: {_PROMPT_PATH}. "
                "Ensure prompts/brief_processor.md exists at the project root."
            )
        self._system_prompt = _PROMPT_PATH.read_text(encoding="utf-8")
        self._system_prompt_v3 = (
            _PROMPT_V3_PATH.read_text(encoding="utf-8")
            if _PROMPT_V3_PATH.exists()
            else None
        )
        if self._system_prompt_v3 is None:
            logger.warning("V3 prompt not found at %s; V3 requests will use base prompt", _PROMPT_V3_PATH)
        elif "{voice_style_guidance}" not in self._system_prompt_v3:
            logger.warning("V3 prompt missing {voice_style_guidance} placeholder")
        self._system_prompt_verbatim = (
            _PROMPT_VERBATIM_PATH.read_text(encoding="utf-8")
            if _PROMPT_VERBATIM_PATH.exists()
            else None
        )
        if self._system_prompt_verbatim is None:
            logger.warning(
                "Verbatim prompt not found at %s; verbatim requests will fail",
                _PROMPT_VERBATIM_PATH,
            )
        elif "{voice_style_guidance}" not in self._system_prompt_verbatim:
            logger.warning("Verbatim prompt missing {voice_style_guidance} placeholder")

    def _call_llm(self, messages: list[dict]) -> tuple[dict, float]:
        """Call LLM via provider and return parsed JSON response with cost."""
        # Extract system/user from messages list (single system + single user expected)
        system_prompt = ""
        user_prompt = ""
        for msg in messages:
            if msg["role"] == "system":
                system_prompt = msg["content"]
            elif msg["role"] == "user":
                user_prompt = msg["content"]
        return self.provider.call(system_prompt, user_prompt)

    @staticmethod
    def _verify_verbatim(user_text: str, annotated_text: str, segment_type: str) -> None:
        """Assert LLM didn't alter spoken words.

        Normalization (applied to both sides):
          1. Strip bracketed audio tags: [..] -> ""
          2. Collapse runs of whitespace to single space
          3. Strip leading/trailing whitespace
          4. Lowercase

        Punctuation and parentheticals are preserved in comparison.
        Raises VerbatimDriftError on any drift.
        """
        import re

        def _normalize(text: str) -> str:
            stripped = re.sub(r"\[[^\]]*\]", "", text)
            collapsed = re.sub(r"\s+", " ", stripped)
            return collapsed.strip().lower()

        if _normalize(user_text) != _normalize(annotated_text):
            raise VerbatimDriftError(
                user_text=user_text,
                annotated_text=annotated_text,
                segment_type=segment_type,
            )

    def _process_verbatim(self, brief: CreativeBrief) -> ProcessedBrief:
        """Annotate user-supplied hook/body/cta with V3 tags + queries.

        LLM must NOT change any spoken word. Guardrail enforces this per
        segment via _verify_verbatim. target_duration is a word-count/WPM
        estimate; stage2 overwrites it with measured VO duration.
        """
        if self._system_prompt_verbatim is None:
            raise FileNotFoundError(
                f"Verbatim prompt not found: {_PROMPT_VERBATIM_PATH}. "
                "Ensure prompts/brief_processor_verbatim.md exists."
            )

        style_key = brief.voice_style if brief.voice_style in VOICE_STYLE_GUIDANCE else "auto"
        guidance = VOICE_STYLE_GUIDANCE[style_key]
        system_prompt = self._system_prompt_verbatim.replace("{voice_style_guidance}", guidance)

        user_msg = (
            f"Hook: {brief.hook_text}\n"
            f"Body: {brief.body_text}\n"
            f"CTA: {brief.cta_text}\n"
            f"Creative direction: {brief.creative_direction}\n"
            f"Platform: {brief.platform}\n\n"
            "Use each non-empty segment exactly as written above. Add V3 audio "
            "tags inside each segment and derive visual_search_queries. Do not "
            "change any spoken word."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ]
        raw, cost = self._call_llm(messages)

        expected_texts: dict[str, str] = {}
        if brief.hook_text:
            expected_texts["hook"] = brief.hook_text
        if brief.body_text:
            expected_texts["body"] = brief.body_text
        if brief.cta_text:
            expected_texts["cta"] = brief.cta_text

        if "segments" not in raw:
            raise ValueError(
                f"Verbatim response missing 'segments' field. Got: {list(raw.keys())}"
            )

        # Build a lookup: segment_type -> returned segment
        returned_by_type: dict[str, dict] = {}
        for seg in raw["segments"]:
            seg_type = seg.get("segment_type", "")
            if seg_type in VALID_SEGMENT_TYPES:
                returned_by_type[seg_type] = seg

        # Iterate in canonical order hook -> body -> cta, skipping empty input fields
        segments: list[ScriptSegment] = []
        for seg_type in VALID_SEGMENT_TYPES:
            if seg_type not in expected_texts:
                continue
            if seg_type not in returned_by_type:
                raise ValueError(
                    f"Verbatim response missing segment_type='{seg_type}'. "
                    f"Expected segments: {sorted(expected_texts.keys())}"
                )
            seg = returned_by_type[seg_type]
            annotated_text = seg.get("segment_text", "")
            self._verify_verbatim(
                user_text=expected_texts[seg_type],
                annotated_text=annotated_text,
                segment_type=seg_type,
            )

            queries = seg.get("visual_search_queries", [])
            if not queries:
                raise ValueError(
                    f"Verbatim segment '{seg_type}' has empty visual_search_queries"
                )

            # Word count is based on the USER's text, not the annotated text —
            # tags are not spoken, and stripping brackets from annotated is
            # equivalent by construction (we just verified).
            word_count = len(expected_texts[seg_type].split())
            target_duration = max(word_count / VERBATIM_WPM, 0.1)

            segments.append(ScriptSegment(
                segment_text=annotated_text,
                segment_type=seg_type,  # type: ignore[arg-type]
                target_duration=target_duration,
                visual_search_queries=queries,
                visual_style_hint=seg.get("visual_style_hint", ""),
                requires_character=bool(seg.get("requires_character", False)),
            ))

        full_script = " ".join(s.segment_text for s in segments)

        return ProcessedBrief(
            full_script=full_script,
            segments=segments,
            platform_specs=PlatformSpecs.for_platform(brief.platform),
            style_config=StyleConfig(
                consistency=brief.style_consistency,
                anchor_mode=brief.style_anchor_mode,
                reference_path=brief.style_reference_path,
                tags=brief.tags,
            ),
            processing_cost=cost,
        )

    def process(self, brief: CreativeBrief) -> ProcessedBrief:
        """Transform a creative brief into a processed brief with timed segments."""
        if brief.verbatim:
            return self._process_verbatim(brief)

        # Select prompt based on TTS model
        if brief.tts_model == "eleven_v3" and self._system_prompt_v3:
            style_key = brief.voice_style if brief.voice_style in VOICE_STYLE_GUIDANCE else "auto"
            guidance = VOICE_STYLE_GUIDANCE[style_key]
            system_prompt = self._system_prompt_v3.replace("{voice_style_guidance}", guidance)
        else:
            if brief.tts_model == "eleven_v3" and self._system_prompt_v3 is None:
                logger.warning(
                    "V3 prompt unavailable; using base prompt for tts_model=%s",
                    brief.tts_model,
                )
            system_prompt = self._system_prompt

        if brief.brief_text:
            user_msg = (
                f"Brief: {brief.brief_text}\n"
                f"Creative direction: {brief.creative_direction}\n"
                f"Platform: {brief.platform}\n"
                f"Target duration: {brief.duration_target} seconds"
            )
        else:
            user_msg = (
                f"Hook: {brief.hook_text}\n"
                f"Body: {brief.body_text}\n"
                f"CTA: {brief.cta_text}\n"
                f"Creative direction: {brief.creative_direction}\n"
                f"Platform: {brief.platform}\n"
                f"Target duration: {brief.duration_target} seconds"
            )
        messages = [
            {"role": "system", "content": system_prompt},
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
                tags=brief.tags,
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
            if not 2 <= len(queries) <= 10:
                logger.warning(
                    "Segment %d has %d visual_search_queries (expected 2-10)", i, len(queries)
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
                requires_character=bool(seg.get("requires_character", False)),
            ))

        total = sum(s.target_duration for s in segments)
        if duration_target > 0 and abs(total - duration_target) / duration_target > 0.1:
            logger.warning(
                "Segment durations sum to %.1fs, target was %ds (%.0f%% drift)",
                total, duration_target, abs(total - duration_target) / duration_target * 100,
            )

        return data["full_script"], segments
