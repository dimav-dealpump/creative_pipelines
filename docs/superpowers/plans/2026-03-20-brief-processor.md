# BriefProcessor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement BriefProcessor that transforms a CreativeBrief into a ProcessedBrief with timed script segments and visual search queries via LLM.

**Architecture:** Single module `src/pipeline/brief_processor.py` containing dataclasses + BriefProcessor class. Uses OpenAI SDK for LLM calls (gpt-4o-mini default). Outputs structured segments that a future AssetSelector will use for clip matching.

**Tech Stack:** Python dataclasses, openai SDK, typing.Literal, logging

**Spec:** `docs/superpowers/specs/2026-03-20-brief-processor-design.md`

---

## File Structure

| File | Action | Responsibility |
|------|--------|---------------|
| `src/pipeline/brief_processor.py` | Create | All dataclasses + BriefProcessor class |
| `src/pipeline/__init__.py` | Modify | Re-export new public types |
| `src/config.py` | Modify | Add `llm_model` setting |
| `pyproject.toml` | Modify | Add `openai` dependency |
| `tests/test_brief_processor.py` | Create | All tests with mocked OpenAI |

---

### Task 1: Add openai dependency and llm_model config

**Files:**
- Modify: `pyproject.toml:11-24`
- Modify: `src/config.py:7-11`

- [ ] **Step 1: Add openai to pyproject.toml**

In `pyproject.toml`, add after line 24 (tqdm):
```toml
openai = "^1.0"
```

- [ ] **Step 2: Add llm_model to Settings**

In `src/config.py`, add after line 9 (`openai_api_key`):
```python
    llm_model: str = "gpt-4o-mini"
```

- [ ] **Step 3: Install dependency**

Run: `poetry add openai@^1.0`

- [ ] **Step 4: Commit**

```bash
git add pyproject.toml poetry.lock src/config.py
git commit -m "feat: add openai dependency and llm_model config setting"
```

---

### Task 2: Create dataclasses and PlatformSpecs

**Files:**
- Create: `src/pipeline/brief_processor.py`
- Test: `tests/test_brief_processor.py`

- [ ] **Step 1: Write tests for PlatformSpecs and dataclasses**

Create `tests/test_brief_processor.py`:
```python
"""Tests for BriefProcessor and related dataclasses."""
import json
import logging
from pathlib import Path

import pytest

from src.pipeline.brief_processor import (
    CreativeBrief,
    PlatformSpecs,
    ProcessedBrief,
    ScriptSegment,
    StyleConfig,
)


class TestPlatformSpecs:
    def test_meta_preset(self):
        specs = PlatformSpecs.for_platform("meta")
        assert specs.width == 1080
        assert specs.height == 1920
        assert specs.max_duration == 60
        assert specs.safe_zone_pct == 0.9

    def test_tiktok_preset(self):
        specs = PlatformSpecs.for_platform("tiktok")
        assert specs.width == 1080
        assert specs.height == 1920
        assert specs.max_duration == 60
        assert specs.safe_zone_pct == 0.85

    def test_youtube_shorts_preset(self):
        specs = PlatformSpecs.for_platform("youtube_shorts")
        assert specs.width == 1080
        assert specs.height == 1920
        assert specs.max_duration == 60
        assert specs.safe_zone_pct == 0.9

    def test_unknown_platform_raises(self):
        with pytest.raises(ValueError, match="Unknown platform"):
            PlatformSpecs.for_platform("snapchat")


class TestStyleConfig:
    def test_style_config_from_brief(self):
        brief = CreativeBrief(
            hook_text="Look at this!",
            body_text="Amazing product",
            cta_text="Buy now",
            creative_direction="energetic",
            style_consistency=0.7,
            style_anchor_mode="reference_clip",
            style_reference_path=Path("/ref/clip.mp4"),
        )
        config = StyleConfig(
            consistency=brief.style_consistency,
            anchor_mode=brief.style_anchor_mode,
            reference_path=brief.style_reference_path,
        )
        assert config.consistency == 0.7
        assert config.anchor_mode == "reference_clip"
        assert config.reference_path == Path("/ref/clip.mp4")

    def test_style_config_defaults(self):
        brief = CreativeBrief(
            hook_text="Hook",
            body_text="Body",
            cta_text="CTA",
            creative_direction="minimal",
        )
        config = StyleConfig(
            consistency=brief.style_consistency,
            anchor_mode=brief.style_anchor_mode,
            reference_path=brief.style_reference_path,
        )
        assert config.consistency == 0.4
        assert config.anchor_mode == "first_clip"
        assert config.reference_path is None


class TestProcessedBrief:
    def test_estimated_duration_computed(self):
        segments = [
            ScriptSegment(
                segment_text="Hook line",
                segment_type="hook",
                target_duration=3.0,
                visual_search_queries=["dramatic close-up"],
                visual_style_hint="fast cuts",
            ),
            ScriptSegment(
                segment_text="Body content",
                segment_type="body",
                target_duration=22.0,
                visual_search_queries=["product on table"],
                visual_style_hint="steady shot",
            ),
            ScriptSegment(
                segment_text="Call to action",
                segment_type="cta",
                target_duration=5.0,
                visual_search_queries=["brand logo animation"],
                visual_style_hint="clean minimal",
            ),
        ]
        processed = ProcessedBrief(
            full_script="Hook line. Body content. Call to action.",
            segments=segments,
            platform_specs=PlatformSpecs.for_platform("meta"),
            style_config=StyleConfig(consistency=0.4, anchor_mode="first_clip", reference_path=None),
        )
        assert processed.estimated_duration == 30.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_brief_processor.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.pipeline.brief_processor'`

- [ ] **Step 3: Implement dataclasses**

Create `src/pipeline/brief_processor.py`:
```python
"""BriefProcessor: transforms a CreativeBrief into a ProcessedBrief via LLM."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_brief_processor.py -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/brief_processor.py tests/test_brief_processor.py
git commit -m "feat: add BriefProcessor dataclasses and PlatformSpecs"
```

---

### Task 3: Implement BriefProcessor._call_llm

**Files:**
- Modify: `src/pipeline/brief_processor.py`
- Test: `tests/test_brief_processor.py`

- [ ] **Step 1: Write test for _call_llm**

Add to `tests/test_brief_processor.py`:
```python
from unittest.mock import MagicMock, patch

from src.pipeline.brief_processor import BriefProcessor


class TestCallLlm:
    @patch("src.pipeline.brief_processor.OpenAI")
    def test_call_llm_returns_parsed_json(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = '{"key": "value"}'
        mock_client.chat.completions.create.return_value = mock_response

        processor = BriefProcessor()
        result = processor._call_llm([{"role": "user", "content": "test"}])

        assert result == {"key": "value"}
        mock_client.chat.completions.create.assert_called_once()

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_call_llm_uses_configured_model(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = '{"ok": true}'
        mock_client.chat.completions.create.return_value = mock_response

        processor = BriefProcessor(model="gpt-4o")
        processor._call_llm([{"role": "user", "content": "test"}])

        call_kwargs = mock_client.chat.completions.create.call_args
        assert call_kwargs.kwargs["model"] == "gpt-4o"

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_call_llm_invalid_json_raises(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "not json at all"
        mock_client.chat.completions.create.return_value = mock_response

        processor = BriefProcessor()
        with pytest.raises(ValueError, match="Failed to parse LLM response as JSON"):
            processor._call_llm([{"role": "user", "content": "test"}])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_brief_processor.py::TestCallLlm -v`
Expected: FAIL — `ImportError: cannot import name 'BriefProcessor'`

- [ ] **Step 3: Implement _call_llm**

Add to `src/pipeline/brief_processor.py`, at the top add import:
```python
from openai import OpenAI

from src.config import settings
```

Then add the class at the bottom:
```python
class BriefProcessor:
    """Transforms a CreativeBrief into a ProcessedBrief via LLM."""

    def __init__(self, model: str | None = None):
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_brief_processor.py::TestCallLlm -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/brief_processor.py tests/test_brief_processor.py
git commit -m "feat: add BriefProcessor._call_llm with OpenAI SDK"
```

---

### Task 4: Implement BriefProcessor.process with validation

**Files:**
- Modify: `src/pipeline/brief_processor.py`
- Test: `tests/test_brief_processor.py`

- [ ] **Step 1: Write tests for process()**

Add to `tests/test_brief_processor.py`:
```python
MOCK_LLM_RESPONSE = {
    "full_script": "Stop scrolling! This product changes everything. Get yours today at example.com.",
    "segments": [
        {
            "segment_text": "Stop scrolling!",
            "segment_type": "hook",
            "target_duration": 3.0,
            "visual_search_queries": [
                "dramatic close-up of hand reaching toward camera",
                "bold text animation on dark background",
            ],
            "visual_style_hint": "fast cuts, dramatic lighting",
        },
        {
            "segment_text": "This product changes everything.",
            "segment_type": "body",
            "target_duration": 22.0,
            "visual_search_queries": [
                "person using sleek modern product in bright room",
                "overhead shot of product on white surface",
                "smiling person holding product outdoors",
            ],
            "visual_style_hint": "steady medium shots, warm tones",
        },
        {
            "segment_text": "Get yours today at example.com.",
            "segment_type": "cta",
            "target_duration": 5.0,
            "visual_search_queries": [
                "website URL displayed on clean background",
                "hand tapping phone screen with product page",
            ],
            "visual_style_hint": "clean minimal, brand colors",
        },
    ],
}


def _make_brief(**overrides) -> CreativeBrief:
    defaults = dict(
        hook_text="Stop scrolling!",
        body_text="This product changes everything.",
        cta_text="Get yours today at example.com.",
        creative_direction="energetic, bold",
    )
    defaults.update(overrides)
    return CreativeBrief(**defaults)


class TestProcess:
    @patch("src.pipeline.brief_processor.OpenAI")
    def test_happy_path(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps(MOCK_LLM_RESPONSE)
        mock_client.chat.completions.create.return_value = mock_response

        processor = BriefProcessor()
        result = processor.process(_make_brief())

        assert result.full_script == MOCK_LLM_RESPONSE["full_script"]
        assert len(result.segments) == 3
        assert result.estimated_duration == 30.0

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_segment_types_present(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps(MOCK_LLM_RESPONSE)
        mock_client.chat.completions.create.return_value = mock_response

        processor = BriefProcessor()
        result = processor.process(_make_brief())

        types = [s.segment_type for s in result.segments]
        assert "hook" in types
        assert "body" in types
        assert "cta" in types

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_visual_search_queries_nonempty(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps(MOCK_LLM_RESPONSE)
        mock_client.chat.completions.create.return_value = mock_response

        processor = BriefProcessor()
        result = processor.process(_make_brief())

        for segment in result.segments:
            assert len(segment.visual_search_queries) >= 1

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_style_config_propagation(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps(MOCK_LLM_RESPONSE)
        mock_client.chat.completions.create.return_value = mock_response

        ref = Path("/ref/style.mp4")
        brief = _make_brief(
            style_consistency=0.8,
            style_anchor_mode="reference_clip",
            style_reference_path=ref,
        )
        processor = BriefProcessor()
        result = processor.process(brief)

        assert result.style_config.consistency == 0.8
        assert result.style_config.anchor_mode == "reference_clip"
        assert result.style_config.reference_path == ref

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_platform_specs_meta(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps(MOCK_LLM_RESPONSE)
        mock_client.chat.completions.create.return_value = mock_response

        processor = BriefProcessor()
        result = processor.process(_make_brief(platform="tiktok"))

        assert result.platform_specs.safe_zone_pct == 0.85

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_invalid_segment_type_raises(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        bad_response = {
            "full_script": "test",
            "segments": [{
                "segment_text": "test",
                "segment_type": "intro",
                "target_duration": 5.0,
                "visual_search_queries": ["test"],
                "visual_style_hint": "test",
            }],
        }
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps(bad_response)
        mock_client.chat.completions.create.return_value = mock_response

        processor = BriefProcessor()
        with pytest.raises(ValueError, match="Invalid segment_type"):
            processor.process(_make_brief())

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_empty_queries_raises(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        bad_response = {
            "full_script": "test",
            "segments": [{
                "segment_text": "test",
                "segment_type": "hook",
                "target_duration": 5.0,
                "visual_search_queries": [],
                "visual_style_hint": "test",
            }],
        }
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps(bad_response)
        mock_client.chat.completions.create.return_value = mock_response

        processor = BriefProcessor()
        with pytest.raises(ValueError, match="visual_search_queries"):
            processor.process(_make_brief())

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_missing_fields_raises(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        bad_response = {"full_script": "test"}  # missing segments
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps(bad_response)
        mock_client.chat.completions.create.return_value = mock_response

        processor = BriefProcessor()
        with pytest.raises(ValueError, match="Missing required field"):
            processor.process(_make_brief())

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_duration_drift_warns(self, mock_openai_cls, caplog):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        drifted = {
            "full_script": "test",
            "segments": [
                {
                    "segment_text": "hook",
                    "segment_type": "hook",
                    "target_duration": 20.0,
                    "visual_search_queries": ["test visual"],
                    "visual_style_hint": "test",
                },
                {
                    "segment_text": "cta",
                    "segment_type": "cta",
                    "target_duration": 20.0,
                    "visual_search_queries": ["test visual"],
                    "visual_style_hint": "test",
                },
            ],
        }
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps(drifted)
        mock_client.chat.completions.create.return_value = mock_response

        processor = BriefProcessor()
        with caplog.at_level(logging.WARNING):
            result = processor.process(_make_brief(duration_target=30))

        assert "duration" in caplog.text.lower()
        assert result.estimated_duration == 40.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_brief_processor.py::TestProcess -v`
Expected: FAIL — `AttributeError: 'BriefProcessor' object has no attribute 'process'`

- [ ] **Step 3: Implement process() and _parse_response()**

Add to `BriefProcessor` class in `src/pipeline/brief_processor.py`:
```python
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
        raw = self._call_llm(messages)
        segments = self._parse_response(raw, brief.duration_target)

        return ProcessedBrief(
            full_script=raw["full_script"],
            segments=segments,
            platform_specs=PlatformSpecs.for_platform(brief.platform),
            style_config=StyleConfig(
                consistency=brief.style_consistency,
                anchor_mode=brief.style_anchor_mode,
                reference_path=brief.style_reference_path,
            ),
        )

    def _parse_response(self, data: dict, duration_target: int) -> list[ScriptSegment]:
        """Validate and parse LLM response into ScriptSegments."""
        if "full_script" not in data or "segments" not in data:
            raise ValueError(
                f"Missing required field: need 'full_script' and 'segments', got: {list(data.keys())}"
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
            if len(queries) > 5:
                logger.warning("Segment %d has %d visual_search_queries (expected 2-3)", i, len(queries))

            for field in ("segment_text", "target_duration"):
                if field not in seg:
                    raise ValueError(
                        f"Missing required field '{field}' in segment {i}: {list(seg.keys())}"
                    )

            segments.append(ScriptSegment(
                segment_text=seg["segment_text"],
                segment_type=seg_type,
                target_duration=float(seg["target_duration"]),
                visual_search_queries=queries,
                visual_style_hint=seg.get("visual_style_hint", ""),
            ))

        total = sum(s.target_duration for s in segments)
        if abs(total - duration_target) / duration_target > 0.1:
            logger.warning(
                "Segment durations sum to %.1fs, target was %ds (%.0f%% drift)",
                total, duration_target, abs(total - duration_target) / duration_target * 100,
            )

        return segments
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_brief_processor.py -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/brief_processor.py tests/test_brief_processor.py
git commit -m "feat: implement BriefProcessor.process() with LLM script generation"
```

---

### Task 5: Update pipeline __init__ and ARCHITECTURE.md

**Files:**
- Modify: `src/pipeline/__init__.py`
- Modify: `docs/ARCHITECTURE.md`

- [ ] **Step 1: Update pipeline __init__.py**

Replace contents of `src/pipeline/__init__.py`:
```python
from src.pipeline.brief_processor import (
    BriefProcessor,
    CreativeBrief,
    PlatformSpecs,
    ProcessedBrief,
    ScriptSegment,
    StyleConfig,
)
from src.pipeline.stage1 import RenderBrief, RenderResult, Stage1Pipeline

__all__ = [
    "BriefProcessor",
    "CreativeBrief",
    "PlatformSpecs",
    "ProcessedBrief",
    "RenderBrief",
    "RenderResult",
    "ScriptSegment",
    "Stage1Pipeline",
    "StyleConfig",
]
```

- [ ] **Step 2: Update ARCHITECTURE.md**

Add a new subsection under the `pipeline/` module section describing `brief_processor.py`:
- BriefProcessor: takes CreativeBrief, uses LLM (OpenAI SDK, gpt-4o-mini default) to produce ProcessedBrief
- Dataclasses: CreativeBrief, ScriptSegment, PlatformSpecs, StyleConfig, ProcessedBrief
- Note: visual_search_queries designed for SigLIP text-to-image matching (future AssetSelector)

Add `openai` to the dependencies table.

- [ ] **Step 3: Run all tests to confirm nothing is broken**

Run: `pytest tests/ -v`
Expected: All existing + new tests PASS

- [ ] **Step 4: Commit**

```bash
git add src/pipeline/__init__.py docs/ARCHITECTURE.md
git commit -m "docs: add BriefProcessor to pipeline exports and ARCHITECTURE.md"
```
