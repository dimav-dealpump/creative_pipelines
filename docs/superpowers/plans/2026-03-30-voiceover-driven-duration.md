# Voiceover-Driven Segment Durations — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Use actual voiceover durations (from ElevenLabs word timestamps) instead of LLM estimates to drive asset selection and clip trimming.

**Architecture:** Generate voiceover before asset selection, map word timestamps back to segment boundaries to get real per-segment durations, override `target_duration` with real values, then select assets. Stage1 receives pre-generated voiceover and skips regeneration.

**Tech Stack:** Python, ElevenLabs TTS API, pytest

---

### Task 1: Create Segment Mapper Module

**Files:**
- Create: `src/voiceover/segment_mapper.py`
- Test: `tests/test_segment_mapper.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_segment_mapper.py`:

```python
import pytest
from src.voiceover.elevenlabs_tts import WordTimestamp
from src.voiceover.segment_mapper import SegmentVoiceover, map_words_to_segments


class TestMapWordsToSegments:
    def test_exact_match_two_segments(self):
        """Words map cleanly to two segments."""
        words = [
            WordTimestamp(word="Hello", start_ms=0, end_ms=500),
            WordTimestamp(word="world", start_ms=550, end_ms=1000),
            WordTimestamp(word="Goodbye", start_ms=1100, end_ms=1600),
            WordTimestamp(word="moon", start_ms=1650, end_ms=2000),
        ]
        segment_texts = ["Hello world", "Goodbye moon"]
        result = map_words_to_segments(words, segment_texts, total_duration=2.0)

        assert len(result) == 2
        assert result[0].start_ms == 0
        assert result[0].end_ms == 1000
        assert result[0].duration_seconds == pytest.approx(1.0)
        assert len(result[0].word_timestamps) == 2
        assert result[1].start_ms == 1100
        assert result[1].end_ms == 2000
        assert result[1].duration_seconds == pytest.approx(0.9)
        assert len(result[1].word_timestamps) == 2

    def test_three_segments(self):
        """Words map to three segments of different lengths."""
        words = [
            WordTimestamp(word="Stop", start_ms=0, end_ms=400),
            WordTimestamp(word="scrolling", start_ms=450, end_ms=1000),
            WordTimestamp(word="Our", start_ms=1100, end_ms=1300),
            WordTimestamp(word="app", start_ms=1350, end_ms=1600),
            WordTimestamp(word="saves", start_ms=1650, end_ms=1900),
            WordTimestamp(word="time", start_ms=1950, end_ms=2200),
            WordTimestamp(word="Download", start_ms=2300, end_ms=2800),
            WordTimestamp(word="now", start_ms=2850, end_ms=3000),
        ]
        segment_texts = [
            "Stop scrolling",
            "Our app saves time",
            "Download now",
        ]
        result = map_words_to_segments(words, segment_texts, total_duration=3.0)

        assert len(result) == 3
        assert len(result[0].word_timestamps) == 2
        assert len(result[1].word_timestamps) == 4
        assert len(result[2].word_timestamps) == 2
        assert result[0].duration_seconds == pytest.approx(1.0)

    def test_punctuation_ignored_in_matching(self):
        """Punctuation differences don't break matching."""
        words = [
            WordTimestamp(word="Hello,", start_ms=0, end_ms=500),
            WordTimestamp(word="world!", start_ms=550, end_ms=1000),
            WordTimestamp(word="Bye.", start_ms=1100, end_ms=1500),
        ]
        segment_texts = ["Hello, world!", "Bye."]
        result = map_words_to_segments(words, segment_texts, total_duration=1.5)

        assert len(result) == 2
        assert len(result[0].word_timestamps) == 2
        assert len(result[1].word_timestamps) == 1

    def test_fallback_on_mismatch(self):
        """Falls back to proportional split when words don't match."""
        words = [
            WordTimestamp(word="Completely", start_ms=0, end_ms=500),
            WordTimestamp(word="different", start_ms=550, end_ms=1000),
            WordTimestamp(word="output", start_ms=1050, end_ms=1500),
        ]
        # Segment text doesn't match TTS output at all
        segment_texts = ["Hello world", "Goodbye moon"]
        result = map_words_to_segments(words, segment_texts, total_duration=1.5)

        assert len(result) == 2
        # Proportional: both segments have equal length text (11 chars each)
        # so each gets ~50% of 1.5s
        assert result[0].duration_seconds == pytest.approx(0.75, abs=0.1)
        assert result[1].duration_seconds == pytest.approx(0.75, abs=0.1)

    def test_single_segment(self):
        """Single segment gets all words."""
        words = [
            WordTimestamp(word="Hello", start_ms=0, end_ms=500),
            WordTimestamp(word="world", start_ms=550, end_ms=1000),
        ]
        segment_texts = ["Hello world"]
        result = map_words_to_segments(words, segment_texts, total_duration=1.0)

        assert len(result) == 1
        assert result[0].start_ms == 0
        assert result[0].end_ms == 1000
        assert len(result[0].word_timestamps) == 2

    def test_empty_words_uses_proportional(self):
        """Empty word list falls back to proportional with zero durations."""
        segment_texts = ["Hello world", "Goodbye"]
        result = map_words_to_segments([], segment_texts, total_duration=3.0)
        assert len(result) == 2
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_segment_mapper.py -v`
Expected: FAIL with ImportError

- [ ] **Step 3: Implement the segment mapper**

Create `src/voiceover/segment_mapper.py`:

```python
"""Map voiceover word timestamps back to script segments.

Given a flat list of WordTimestamps from a single TTS generation and
the per-segment text, determines where each segment starts/ends in the
audio. Falls back to proportional split if word matching fails.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from src.voiceover.elevenlabs_tts import WordTimestamp

logger = logging.getLogger(__name__)


@dataclass
class SegmentVoiceover:
    """Voiceover timing for a single segment."""
    start_ms: int
    end_ms: int
    duration_seconds: float
    word_timestamps: list[WordTimestamp]


def _normalize(text: str) -> str:
    """Lowercase and strip punctuation for fuzzy word matching."""
    return re.sub(r"[^\w\s]", "", text.lower()).strip()


def _tokenize(text: str) -> list[str]:
    """Split text into normalized words."""
    return _normalize(text).split()


def map_words_to_segments(
    word_timestamps: list[WordTimestamp],
    segment_texts: list[str],
    total_duration: float,
) -> list[SegmentVoiceover]:
    """Map word timestamps to segments by sequential word matching.

    Walks through word_timestamps, matching against each segment's
    tokenized text in order. If matching fails at any point, falls
    back to proportional duration split based on text length.
    """
    if not word_timestamps or not segment_texts:
        return _proportional_fallback(segment_texts, word_timestamps, total_duration)

    # Try sequential word matching
    segments: list[SegmentVoiceover] = []
    word_idx = 0

    for seg_idx, seg_text in enumerate(segment_texts):
        expected_words = _tokenize(seg_text)
        if not expected_words:
            segments.append(SegmentVoiceover(
                start_ms=0, end_ms=0, duration_seconds=0.0, word_timestamps=[],
            ))
            continue

        seg_words: list[WordTimestamp] = []
        matched = 0

        for expected in expected_words:
            if word_idx >= len(word_timestamps):
                logger.warning(
                    "Segment %d: ran out of words at word %d/%d ('%s'), "
                    "using proportional fallback",
                    seg_idx, matched, len(expected_words), expected,
                )
                return _proportional_fallback(segment_texts, word_timestamps, total_duration)

            actual = _normalize(word_timestamps[word_idx].word)
            if actual != expected:
                logger.warning(
                    "Segment %d: word mismatch at position %d — "
                    "expected '%s', got '%s', using proportional fallback",
                    seg_idx, matched, expected, actual,
                )
                return _proportional_fallback(segment_texts, word_timestamps, total_duration)

            seg_words.append(word_timestamps[word_idx])
            word_idx += 1
            matched += 1

        segments.append(SegmentVoiceover(
            start_ms=seg_words[0].start_ms,
            end_ms=seg_words[-1].end_ms,
            duration_seconds=(seg_words[-1].end_ms - seg_words[0].start_ms) / 1000.0,
            word_timestamps=seg_words,
        ))

    # Any remaining words get appended to the last segment
    if word_idx < len(word_timestamps) and segments:
        last = segments[-1]
        extra = word_timestamps[word_idx:]
        last.word_timestamps.extend(extra)
        last.end_ms = extra[-1].end_ms
        last.duration_seconds = (last.end_ms - last.start_ms) / 1000.0
        logger.info(
            "Appended %d extra words to last segment (new duration: %.1fs)",
            len(extra), last.duration_seconds,
        )

    return segments


def _proportional_fallback(
    segment_texts: list[str],
    word_timestamps: list[WordTimestamp],
    total_duration: float,
) -> list[SegmentVoiceover]:
    """Split duration proportionally by text length."""
    logger.warning(
        "Using proportional duration split for %d segments (total: %.1fs)",
        len(segment_texts), total_duration,
    )
    total_chars = sum(len(t) for t in segment_texts)
    if total_chars == 0:
        total_chars = 1  # avoid division by zero

    results: list[SegmentVoiceover] = []
    cursor_ms = 0
    for seg_text in segment_texts:
        proportion = len(seg_text) / total_chars
        dur_ms = int(total_duration * 1000 * proportion)
        results.append(SegmentVoiceover(
            start_ms=cursor_ms,
            end_ms=cursor_ms + dur_ms,
            duration_seconds=dur_ms / 1000.0,
            word_timestamps=[],  # can't map words in fallback
        ))
        cursor_ms += dur_ms

    return results
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_segment_mapper.py -v`
Expected: All pass

- [ ] **Step 5: Commit**

```bash
git add src/voiceover/segment_mapper.py tests/test_segment_mapper.py
git commit -m "feat: add segment mapper — maps voiceover word timestamps to segments"
```

---

### Task 2: Add Pre-Generated Voiceover Fields to RenderBrief

**Files:**
- Modify: `src/pipeline/stage1.py` (lines 19-29)
- Test: `tests/test_stage1.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_stage1.py`:

```python
class TestRenderBriefVoiceoverFields:
    def test_voiceover_fields_default_none(self):
        from src.pipeline.stage1 import RenderBrief
        brief = RenderBrief(script_text="test", clip_paths=[])
        assert brief.voiceover_path is None
        assert brief.word_timestamps is None

    def test_voiceover_fields_set(self):
        from src.pipeline.stage1 import RenderBrief
        from src.voiceover.elevenlabs_tts import WordTimestamp
        from pathlib import Path
        brief = RenderBrief(
            script_text="test",
            clip_paths=[],
            voiceover_path=Path("/tmp/vo.mp3"),
            word_timestamps=[WordTimestamp(word="test", start_ms=0, end_ms=500)],
        )
        assert brief.voiceover_path == Path("/tmp/vo.mp3")
        assert len(brief.word_timestamps) == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_stage1.py::TestRenderBriefVoiceoverFields -v`
Expected: FAIL with TypeError (unknown field)

- [ ] **Step 3: Add fields to RenderBrief**

In `src/pipeline/stage1.py`, add import at top:

```python
from src.voiceover.elevenlabs_tts import WordTimestamp
```

Add fields to the RenderBrief dataclass (after `keep_clip_audio`):

```python
    voiceover_path: Path | None = None
    word_timestamps: list[WordTimestamp] | None = None
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_stage1.py -v`
Expected: All pass

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/stage1.py tests/test_stage1.py
git commit -m "feat: add voiceover_path and word_timestamps to RenderBrief"
```

---

### Task 3: Update Stage1 to Use Pre-Generated Voiceover

**Files:**
- Modify: `src/pipeline/stage1.py` (lines 185-194)
- Test: `tests/test_stage1.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_stage1.py`:

```python
from unittest.mock import MagicMock, patch, PropertyMock
from pathlib import Path
from src.voiceover.elevenlabs_tts import WordTimestamp


class TestStage1SkipsVoiceover:
    def test_uses_pregenerated_voiceover_when_provided(self):
        """When voiceover_path is set, Stage1 should NOT call voiceover.generate()."""
        from src.pipeline.stage1 import Stage1Pipeline, RenderBrief

        mock_voiceover = MagicMock()
        mock_composer = MagicMock()
        mock_captions = MagicMock()

        pipeline = Stage1Pipeline(
            composer=mock_composer,
            voiceover=mock_voiceover,
            captions=mock_captions,
        )

        brief = RenderBrief(
            script_text="test script",
            clip_paths=[Path("/fake/clip.mp4")],
            voiceover_path=Path("/fake/voiceover.mp3"),
            word_timestamps=[WordTimestamp(word="test", start_ms=0, end_ms=500)],
        )

        # Mock all external calls
        mock_composer.compose.return_value = Path("/fake/composed.mp4")
        mock_composer.mix_audio.return_value = Path("/fake/mixed.mp4")
        mock_composer.burn_subtitles.return_value = Path("/fake/final.mp4")
        mock_captions.generate.return_value = []
        mock_captions.save.return_value = None

        with patch("src.pipeline.stage1._probe_duration", return_value=10.0):
            with patch("src.pipeline.stage1.Path.exists", return_value=True):
                with patch("src.pipeline.stage1.Path.unlink"):
                    pipeline.render(brief)

        # Voiceover.generate should NOT have been called
        mock_voiceover.generate.assert_not_called()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_stage1.py::TestStage1SkipsVoiceover -v`
Expected: FAIL (voiceover.generate IS called)

- [ ] **Step 3: Update Stage1Pipeline.render() to conditionally skip voiceover**

In `src/pipeline/stage1.py`, replace the voiceover and captions steps (lines ~185-194):

```python
            # Voiceover — use pre-generated if provided, otherwise generate
            if brief.voiceover_path is not None and brief.word_timestamps is not None:
                logger.info("Using pre-generated voiceover: %s", brief.voiceover_path)

                class _PregenVO:
                    audio_path = brief.voiceover_path
                    word_timestamps = brief.word_timestamps

                vo_result = _PregenVO()
            else:
                vo_result = self._run_step("voiceover", lambda: self.voiceover.generate(
                    text=brief.script_text,
                    voice_id=brief.voice_id,
                    output_path=tmp_voiceover,
                ))

            self._run_step("captions", lambda: self.captions.save(
                self.captions.generate(vo_result.word_timestamps, style=brief.caption_style),
                tmp_ass,
            ))
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_stage1.py -v`
Expected: All pass

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/stage1.py tests/test_stage1.py
git commit -m "feat: Stage1 skips voiceover generation when pre-generated audio provided"
```

---

### Task 4: Update Pipeline Runner — Generate Voiceover Before Asset Selection

**Files:**
- Modify: `src/ui/pipeline_runner.py`
- Modify: `src/ui/views/generate.py` (Step 2 handler)

This is the core flow change. Voiceover moves from Stage1 (render time) to the "Select Assets" handler in the UI.

- [ ] **Step 1: Add `generate_voiceover` method to PipelineRunner**

In `src/ui/pipeline_runner.py`, add a new public method:

```python
    def generate_voiceover(
        self,
        full_script: str,
        voice_id: str,
        output_dir: Path,
    ) -> VoiceoverResult:
        """Generate voiceover audio for the full script.

        Called before asset selection so real durations can drive clip selection.
        """
        output_path = output_dir / "voiceover.mp3"
        return self.stage1.voiceover.generate(
            text=full_script,
            voice_id=voice_id,
            output_path=output_path,
        )
```

Add the import at the top of `pipeline_runner.py`:

```python
from src.voiceover.elevenlabs_tts import VoiceoverResult, WordTimestamp
from src.voiceover.segment_mapper import map_words_to_segments
```

- [ ] **Step 2: Update `prepare_and_render` to accept and pass voiceover**

In `src/ui/pipeline_runner.py`, update `prepare_and_render` signature and body:

```python
    def prepare_and_render(
        self,
        processed: ProcessedBrief,
        selection: SelectionResult,
        brief: CreativeBrief,
        voiceover_result: VoiceoverResult | None = None,
    ) -> RenderResult:
```

In the RenderBrief construction, add the voiceover fields:

```python
            render_brief = RenderBrief(
                script_text=processed.full_script,
                clip_paths=clip_paths,
                voice_id=brief.voice_id,
                caption_style=caption_style,
                resolution=(processed.platform_specs.width, processed.platform_specs.height),
                transitions=transitions_list,
                output_path=output_path,
                voiceover_path=voiceover_result.audio_path if voiceover_result else None,
                word_timestamps=voiceover_result.word_timestamps if voiceover_result else None,
            )
```

- [ ] **Step 3: Update Step 2 "Select Assets" handler in generate.py**

In `src/ui/views/generate.py`, in the Step 2 handler (the "Select Assets" button block), add voiceover generation before asset selection:

Replace the block that currently does:
```python
                with st.spinner("Selecting assets..."):
                    selection = runner.select_assets(updated_segments, style_config)
```

With:
```python
                with st.spinner("Generating voiceover..."):
                    vo_result = runner.generate_voiceover(
                        full_script=" ".join(e["text"] for e in edited),
                        voice_id=brief.voice_id,
                        output_dir=Path("output"),
                    )

                # Override segment durations with real voiceover durations
                segment_texts = [e["text"] for e in edited]
                segment_voiceovers = map_words_to_segments(
                    vo_result.word_timestamps,
                    segment_texts,
                    vo_result.duration_seconds,
                )
                for seg, sv in zip(updated_segments, segment_voiceovers):
                    logger.info(
                        "Segment '%s': LLM estimate %.1fs → voiceover %.1fs",
                        seg.segment_type, seg.target_duration, sv.duration_seconds,
                    )
                    seg.target_duration = sv.duration_seconds

                with st.spinner("Selecting assets..."):
                    selection = runner.select_assets(updated_segments, style_config)

                st.session_state["voiceover_result"] = vo_result
```

Add the imports at the top of `generate.py`:

```python
from src.voiceover.segment_mapper import map_words_to_segments
```

- [ ] **Step 4: Pass voiceover_result to prepare_and_render in Step 3**

In `src/ui/views/generate.py`, in the Step 3 "Render Video" handler, pass the stored voiceover result:

Replace:
```python
                    result = runner.prepare_and_render(processed, selection, brief)
```

With:
```python
                    vo_result = st.session_state.get("voiceover_result")
                    result = runner.prepare_and_render(
                        processed, selection, brief, voiceover_result=vo_result,
                    )
```

- [ ] **Step 5: Clear voiceover_result when appropriate**

In `generate.py`, in the Step 1 "Process Brief" handler, add to the downstream clearing:

```python
            st.session_state["voiceover_result"] = None
```

- [ ] **Step 6: Run tests**

Run: `pytest tests/ -v --tb=short -x`
Expected: All pass

- [ ] **Step 7: Commit**

```bash
git add src/ui/pipeline_runner.py src/ui/views/generate.py
git commit -m "feat: generate voiceover before asset selection, use real durations"
```

---

### Task 5: Update Stage2 Pipeline (CLI Path)

**Files:**
- Modify: `src/pipeline/stage2.py`

Apply the same voiceover-first flow to the CLI pipeline path.

- [ ] **Step 1: Update stage2.py render() method**

In `src/pipeline/stage2.py`, add imports:

```python
from src.voiceover.elevenlabs_tts import VoiceoverResult
from src.voiceover.segment_mapper import map_words_to_segments
```

In `render()`, after brief processing and before asset selection, add voiceover generation:

```python
        logger.info("Processing brief...")
        processed = self.brief_processor.process(brief)

        # Generate voiceover early to get real per-segment durations
        logger.info("Generating voiceover...")
        vo_result = self.stage1.voiceover.generate(
            text=processed.full_script,
            voice_id=brief.voice_id,
            output_path=Path(tempfile.mkdtemp(prefix="stage2_vo_")) / "voiceover.mp3",
        )

        # Override segment durations with real voiceover durations
        segment_texts = [s.segment_text for s in processed.segments]
        segment_voiceovers = map_words_to_segments(
            vo_result.word_timestamps,
            segment_texts,
            vo_result.duration_seconds,
        )
        for seg, sv in zip(processed.segments, segment_voiceovers):
            logger.info(
                "Segment '%s': LLM estimate %.1fs → voiceover %.1fs",
                seg.segment_type, seg.target_duration, sv.duration_seconds,
            )
            seg.target_duration = sv.duration_seconds

        logger.info("Selecting assets...")
        selection = self.asset_selector.select(
            processed.segments,
            processed.style_config,
            self.database,
            self.embedding_service,
        )
```

Update `_build_render_brief` call to pass voiceover:

```python
            render_brief = self._build_render_brief(
                processed, clip_paths, brief, transitions_list, vo_result,
            )
```

- [ ] **Step 2: Update _build_render_brief to include voiceover fields**

```python
    def _build_render_brief(
        self,
        processed: ProcessedBrief,
        clip_paths: list[Path],
        brief: CreativeBrief,
        transitions: list[TransitionEffect] | None,
        voiceover: VoiceoverResult | None = None,
    ) -> RenderBrief:
        """Convert Stage2 types into a Stage1 RenderBrief."""
        caption_style = CAPTION_PRESETS.get(brief.caption_style)
        if caption_style is None:
            raise ValueError(
                f"Unknown caption_style '{brief.caption_style}'. "
                f"Available: {', '.join(sorted(CAPTION_PRESETS))}"
            )

        return RenderBrief(
            script_text=processed.full_script,
            clip_paths=clip_paths,
            voice_id=brief.voice_id,
            caption_style=caption_style,
            resolution=(processed.platform_specs.width, processed.platform_specs.height),
            transitions=transitions,
            output_path=brief.output_path,
            voiceover_path=voiceover.audio_path if voiceover else None,
            word_timestamps=voiceover.word_timestamps if voiceover else None,
        )
```

- [ ] **Step 3: Run tests**

Run: `pytest tests/ -v --tb=short -x`
Expected: All pass (update any tests that call `_build_render_brief` with the new parameter)

- [ ] **Step 4: Commit**

```bash
git add src/pipeline/stage2.py tests/test_stage2.py
git commit -m "feat: Stage2 generates voiceover before asset selection"
```

---

### Task 6: Update Documentation

**Files:**
- Create: `docs/adr/005-voiceover-driven-duration.md`
- Modify: `docs/adr/README.md`
- Modify: `docs/ARCHITECTURE.md`

- [ ] **Step 1: Create ADR-005**

Create `docs/adr/005-voiceover-driven-duration.md`:

```markdown
# ADR-005: Voiceover-Driven Segment Durations

**Status:** Accepted

**Date:** 2026-03-30

**Context:** The LLM estimates `target_duration` per segment when generating the script, but ElevenLabs TTS speaks at its own natural pace. The mismatch caused videos that were too short (voiceover cut off) or required tpad frame-freezing to compensate. The root cause was that clip selection targeted LLM-estimated durations rather than actual voiceover durations.

**Decision:** Generate the voiceover before asset selection and use actual per-segment durations derived from word timestamps:

1. After the user confirms segment text (Step 2), generate the full voiceover via ElevenLabs TTS.
2. Map word timestamps back to segment boundaries using sequential word matching (`segment_mapper.py`). Fall back to proportional text-length split if matching fails.
3. Override each segment's `target_duration` with the real voiceover duration before asset selection.
4. Pass the pre-generated voiceover to Stage1 via `RenderBrief.voiceover_path` and `word_timestamps`, so Stage1 skips regeneration.

**Consequences:**

- Video clip durations now match actual voiceover timing, eliminating most duration mismatches.
- The LLM's `target_duration` estimate is still generated and shown in Step 2 as a rough guide, but is overridden before asset selection.
- tpad remains as a safety net for minor ffprobe precision mismatches.
- One additional API call timing change: voiceover generates at "Select Assets" time instead of render time. Total API cost is unchanged.
- The CLI path (Stage2) and UI path (PipelineRunner) both generate voiceover early.
- Backward compatibility: Stage1 still generates voiceover if `voiceover_path` is not set (e.g., `cmd_render` CLI path).
```

- [ ] **Step 2: Update ADR README**

Add row to index table:

```markdown
| [ADR-005](005-voiceover-driven-duration.md) | Voiceover-driven segment durations | Accepted |
```

- [ ] **Step 3: Update ARCHITECTURE.md**

Update the Stage2 pipeline flow to show voiceover generation before asset selection. Update RenderBrief field descriptions to include `voiceover_path` and `word_timestamps`.

- [ ] **Step 4: Commit**

```bash
git add docs/adr/005-voiceover-driven-duration.md docs/adr/README.md docs/ARCHITECTURE.md
git commit -m "docs: ADR-005 voiceover-driven durations, update architecture"
```
