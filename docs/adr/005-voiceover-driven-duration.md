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
