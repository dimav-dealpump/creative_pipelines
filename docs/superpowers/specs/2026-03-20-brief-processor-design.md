# BriefProcessor Design Spec

**Date:** 2026-03-20
**Module:** `src/pipeline/brief_processor.py`

## Overview

BriefProcessor takes a `CreativeBrief` (user-facing input describing an ad creative) and uses an
LLM to transform it into a `ProcessedBrief` — a structured, timed script with visual search queries
per segment. It does NOT handle asset search or embedding — that's a future `AssetSelector`.

## Dataclasses

### CreativeBrief (input)

```python
@dataclass
class CreativeBrief:
    hook_text: str                          # "first 3 seconds — grab attention"
    body_text: str                          # "main message / value proposition"
    cta_text: str                           # "call to action"
    creative_direction: str                 # "mood/style notes, e.g. energetic, dark, minimal"
    platform: str = "meta"                  # "meta", "tiktok", "youtube_shorts"
    duration_target: int = 30               # seconds, must be > 0
    style_consistency: float = 0.4          # 0.0 = ignore style, 1.0 = style-only matching (validated 0-1)
    style_anchor_mode: str = "first_clip"   # "first_clip", "reference_clip", "average"
    style_reference_path: Path | None = None  # used when style_anchor_mode = "reference_clip"

    # __post_init__ validates: duration_target > 0, 0 <= style_consistency <= 1,
    # platform in (meta, tiktok, youtube_shorts), style_anchor_mode in valid set
```

### ScriptSegment

```python
SegmentType = Literal["hook", "body", "cta"]

@dataclass
class ScriptSegment:
    segment_text: str                    # voiceover text for this segment
    segment_type: SegmentType            # validated during LLM response parsing
    target_duration: float               # seconds
    visual_search_queries: list[str]     # 2-3 concrete visual descriptions for SigLIP text encoding
    visual_style_hint: str               # e.g. "fast cuts", "close-up", "wide angle"
```

### PlatformSpecs

```python
@dataclass
class PlatformSpecs:
    width: int
    height: int
    max_duration: int       # seconds
    safe_zone_pct: float    # e.g. 0.9 = 10% margins

    @classmethod
    def for_platform(cls, platform: str) -> "PlatformSpecs":
        presets = {
            "meta":           cls(width=1080, height=1920, max_duration=60, safe_zone_pct=0.9),
            "tiktok":         cls(width=1080, height=1920, max_duration=60, safe_zone_pct=0.85),
            "youtube_shorts": cls(width=1080, height=1920, max_duration=60, safe_zone_pct=0.9),
        }
        if platform not in presets:
            raise ValueError(f"Unknown platform: {platform}. Valid: {list(presets.keys())}")
        return presets[platform]
```

### StyleConfig

```python
@dataclass
class StyleConfig:
    consistency: float              # 0.0–1.0 weight for style vs content matching
    anchor_mode: str                # "first_clip", "reference_clip", "average"
    reference_path: Path | None     # path when anchor_mode = "reference_clip"
```

### ProcessedBrief (output)

```python
@dataclass
class ProcessedBrief:
    full_script: str
    segments: list[ScriptSegment]
    platform_specs: PlatformSpecs
    style_config: StyleConfig

    @property
    def estimated_duration(self) -> float:
        """Sum of segment durations. Computed, not stored, to avoid drift."""
        return sum(s.target_duration for s in self.segments)
```

> **Note on PlatformSpecs vs RenderBrief.resolution**: `RenderBrief` already carries
> `resolution: tuple[int, int]`. `PlatformSpecs` will become the authoritative source for
> resolution in a future orchestrator refactor. For now both exist independently.

## BriefProcessor Class

```python
class BriefProcessor:
    def __init__(self, model: str | None = None):
        """Uses settings.llm_model as default. Override with model param.
        OpenAI client is lazy-initialized on first _call_llm invocation."""

    def process(self, brief: CreativeBrief) -> ProcessedBrief:
        """Transform a creative brief into a processed brief with timed segments."""

    def _get_client(self) -> OpenAI:
        """Lazy-initialize OpenAI client on first use. Avoids constructor
        failure when openai_api_key is empty (e.g. in test setup)."""

    def _call_llm(self, messages: list[dict]) -> dict:
        """Thin wrapper around openai.OpenAI().chat.completions.create().
        Returns parsed JSON dict. Uses settings.openai_api_key.
        Wraps openai.APIError in RuntimeError with context.
        Guards against empty choices list (content filtering).
        Relies on SDK default retries and timeout.
        Swap provider by changing model + base_url in the future."""

    def _parse_response(self, data: dict, duration_target: int) -> tuple[str, list[ScriptSegment]]:
        """Validate and parse LLM response. Returns (full_script, segments) tuple
        to co-locate validation with access."""
```

### LLM System Prompt Strategy

The system prompt instructs the LLM to:

1. Write a complete voiceover script from the hook_text, body_text, and cta_text
2. Break the script into timed segments that sum to `duration_target`
3. Each segment gets 2-3 `visual_search_queries` — **concrete visual descriptions** suitable for
   SigLIP text-to-image matching (e.g. "close-up of hands typing on laptop keyboard",
   "wide aerial shot of city skyline at sunset"). NOT abstract concepts.
4. Thread `creative_direction` into `visual_style_hint` per segment
5. Output strict JSON matching the schema:

```json
{
  "full_script": "...",
  "segments": [
    {
      "segment_text": "...",
      "segment_type": "hook",
      "target_duration": 3.0,
      "visual_search_queries": ["...", "..."],
      "visual_style_hint": "fast cuts, dramatic lighting"
    }
  ]
}
```

Uses `response_format={"type": "json_object"}` for reliable JSON output.

### Response Validation

After parsing the LLM JSON response:
- Validate `segment_type` is one of "hook", "body", "cta"
- Validate `visual_search_queries` is non-empty per segment (warn outside 2-3 range)
- Warn if `visual_style_hint` is missing
- Warn if segment durations sum differs from `duration_target` by more than 10% (guarded against division by zero)
- Raise `ValueError` with context if required fields (`full_script`, `segments`, `segment_text`, `target_duration`) are missing

## Config Changes

**`src/config.py`** — add:
```python
llm_model: str = "gpt-4o-mini"
```

`openai_api_key` already exists. No other config changes needed.

## Dependencies

Add to `pyproject.toml`:
```
openai = "^1.0"
```

## What This Does NOT Do

- **No asset search** — `visual_search_queries` are text strings. A future `AssetSelector` will
  encode them via `EmbeddingService` (SigLIP text encoder) and search `AssetDatabase`.
- **No text embedding** — no dependency on `assets/embeddings.py`
- **No video rendering** — output feeds into Stage1Pipeline via a future orchestrator

## Downstream Integration (future, not in scope)

```
CreativeBrief → BriefProcessor → ProcessedBrief
                                       ↓
                              AssetSelector (future)
                              - encodes visual_search_queries via SigLIP text encoder
                              - searches AssetDatabase with style_config weighting
                              - returns matched clip paths per segment
                                       ↓
                              RenderBrief → Stage1Pipeline → video
```

## Testing

All tests in `tests/test_brief_processor.py`. Mock `openai.OpenAI` client. 29 tests total.

**CreativeBrief validation:**
1. Negative/zero duration_target raises ValueError
2. style_consistency outside 0-1 raises ValueError
3. Invalid platform raises ValueError
4. Invalid style_anchor_mode raises ValueError

**_call_llm:**
5. Returns parsed JSON dict
6. Uses configured model override
7. Invalid JSON raises ValueError
8. Empty choices list raises ValueError
9. APIError wrapped in RuntimeError
10. Lazy client initialization (not created until first call)

**process() integration (mocked OpenAI):**
11. Happy path: correct full_script, segments, duration
12. Segment type coverage (hook/body/cta present)
13. visual_search_queries non-empty per segment
14. style_config propagation from brief
15. platform_specs resolved correctly
16. Invalid segment_type raises ValueError
17. Empty queries raises ValueError
18. Missing fields raises ValueError
19. Duration drift warns
20. Missing visual_style_hint warns
