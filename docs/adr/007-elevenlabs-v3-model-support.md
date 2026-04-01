# ADR-007: ElevenLabs V3 Model Support

- **Status:** Accepted
- **Date:** 2026-04-01

## Context

The codebase hardcoded `model_id="eleven_multilingual_v2"` in `VoiceoverGenerator.generate()`. ElevenLabs released `eleven_v3` with significant improvements:

- 70+ languages (vs 29 for V2)
- 68% lower error rate
- Audio tags support (`[whispers]`, `[sad]`, `[laughs]`, etc. inline in text)
- Better expressiveness and emotional range

However, V3 has a **5,000 character limit** (vs 10,000 for V2). The API endpoints, response format, voice IDs, and `VoiceSettings` parameters are all unchanged — only the `model_id` parameter differs.

We need to default to V3 for better quality while keeping V2 available as a fallback for longer scripts.

## Decision

Make the TTS model configurable at every layer, following the same override pattern already used for `voice_settings`:

1. **Canonical registry** — `ELEVENLABS_MODEL_CHAR_LIMITS` dict in `src/config.py` maps model IDs to their max character limits. This is the single source of truth for known models, imported by `VoiceoverGenerator` and referenced by config validation.

2. **Config** — `elevenlabs_model` field on `Settings` (default: `"eleven_v3"`, env var: `ELEVENLABS_MODEL`). Validated at startup via Pydantic `field_validator` against the canonical registry.

3. **VoiceoverGenerator** — Accepts `model_id` in both `__init__` (instance default, falls back to config) and `generate()` (per-call override). Validates text length against per-model char limits before calling the API. Warns on unknown models.

4. **Pipeline threading** — `tts_model: str` field on both `CreativeBrief` and `RenderBrief` (default: `"eleven_v3"`). Passed to `VoiceoverGenerator.generate(model_id=...)` in Stage1, Stage2, and PipelineRunner.

5. **CLI** — `--tts-model` argument on both `render` and `generate` subcommands with `choices=` validation.

6. **UI** — "TTS Model" sidebar selectbox with display-name-to-model-id mapping (`TTS_MODEL_OPTIONS` in `pipeline_runner.py`).

## Consequences

**Positive:**
- Default is now V3 — better voice quality out of the box.
- V2 remains one click/flag away for scripts that exceed 5K chars.
- Override pattern is consistent with existing `voice_settings` design.
- 3-layer validation (config startup, CLI argparse, runtime warning) catches typos early.
- Single registry (`ELEVENLABS_MODEL_CHAR_LIMITS`) prevents model list drift.

**Negative:**
- Existing users who upgrade will silently switch from V2 to V3. Scripts near the 5K char boundary may start failing. Mitigated by clear error messages that include the limit.
- No automatic chunking for long scripts on V3 — users must manually switch to V2 or shorten text. This is intentional (chunking adds complexity and can break voiceover timing).
- Audio tags (`[whispers]`, etc.) are not yet exposed through the pipeline — text is passed through as-is, so users can manually include them in their scripts.
