# Voiceover-Driven Segment Durations — Design Spec

**Date:** 2026-03-30

## Summary

Replace LLM-estimated segment durations with actual voiceover durations as the source of truth for asset selection and clip trimming. Generate the voiceover before asset selection, map word timestamps back to segments to get real per-segment durations, then select assets to match.

## Problem

The LLM guesses `target_duration` per segment, but ElevenLabs TTS speaks at its own natural pace. The mismatch causes videos that are too short (voiceover cut off) or too long (frozen last frame via tpad). The tpad fix is a safety net, but the root cause is that clip selection targets the wrong duration.

## Flow Change

**Current:** LLM estimate → asset selection → clip trimming → voiceover (in Stage1)

**New:** LLM estimate (display only) → voiceover generation → calculate per-segment durations from word timestamps → asset selection using real durations → clip trimming → Stage1 (reuse pre-generated voiceover)

## Word-to-Segment Mapping

A single voiceover is generated for the full script. Per-segment durations are derived by mapping word timestamps back to segment boundaries.

### Algorithm

1. ElevenLabs returns `word_timestamps`: list of `WordTimestamp(word, start_ms, end_ms)`
2. Each segment has `segment_text`
3. Tokenize each segment text into normalized words (lowercase, strip punctuation)
4. Walk through word timestamps sequentially, matching against each segment's word list in order
5. When all words for segment N are consumed: `segment_duration = last_word_end_ms - first_word_start_ms`
6. Move to segment N+1

### Fallback

If word matching fails (TTS output diverges from input text):
- Log a warning: `"Segment {idx}: word matching failed at word {n}, using proportional split"`
- Fall back to proportional split: `segment_duration = total_vo_duration * (len(segment_text) / len(full_script))`
- Log the proportional durations assigned

### New Module: `src/voiceover/segment_mapper.py`

```python
@dataclass
class SegmentVoiceover:
    start_ms: int
    end_ms: int
    duration_seconds: float
    word_timestamps: list[WordTimestamp]  # subset for this segment

def map_words_to_segments(
    word_timestamps: list[WordTimestamp],
    segment_texts: list[str],
    total_duration: float,
) -> list[SegmentVoiceover]:
    ...
```

## Data Model Changes

### RenderBrief (stage1.py)

Add optional pre-generated voiceover fields:

```python
voiceover_path: Path | None = None
word_timestamps: list[WordTimestamp] | None = None
```

When both are set, Stage1 skips voiceover generation and uses these directly.

## Pipeline Changes

### pipeline_runner.py `prepare_and_render()`

New order:
1. Generate voiceover (full script) — moved from Stage1
2. Map word timestamps to segments → `list[SegmentVoiceover]`
3. Override each `segment.target_duration` with `segment_voiceover.duration_seconds`
4. Build transitions list, calculate overlap
5. Select assets using real durations
6. Prepare clips
7. Build RenderBrief with `voiceover_path` and `word_timestamps` set
8. Stage1.render() — skips voiceover, uses pre-generated audio

### stage2.py `render()`

Same changes as pipeline_runner — generate voiceover early, map segments, override durations.

### Stage1Pipeline.render()

- If `brief.voiceover_path` is set: skip voiceover generation step, use `brief.voiceover_path` as audio and `brief.word_timestamps` for captions
- Otherwise: generate voiceover as before (backward compat for CLI `cmd_render` path)

## What's NOT Changing

- **LLM prompt** — still generates `target_duration` (used as estimate in Step 2 UI)
- **Step 2 UI** — duration field stays editable, shows LLM estimate
- **Step 3 UI** — no changes
- **ElevenLabs TTS API** — still one call for full script
- **Asset selector internals** — `_fill_duration()` and `_score_candidate()` unchanged, receive real durations
- **Clip trimming logic** — unchanged, uses whatever `target_duration` is set to
- **tpad logic** — stays as safety net for minor ffprobe precision mismatches
- **Caption generation** — unchanged, uses word_timestamps

## Testing

- Unit: `map_words_to_segments` — exact word match across 3 segments
- Unit: `map_words_to_segments` — fallback to proportional split on mismatch, verify warning logged
- Unit: Stage1 skips voiceover when `voiceover_path` is provided
- Unit: Stage1 generates voiceover when `voiceover_path` is None (backward compat)
- Integration: pipeline generates voiceover before asset selection, final video duration closely matches voiceover duration
