# Sub-spec 01 — Script → Brief LLM extractor

**Status:** implemented 2026-05-04 (extractor + GeminiClient + `smm extract` CLI)
**Parent:** `00-architecture.md`
**Module:** `src/smm/extraction/`
**Depends on:** `src/smm/brief.py`, `src/smm/pantone.py`, `src/smm/heygen/srt.py` (sub-spec 0)

## Goal

Given a VO script and the SRT cues from HeyGen's render, emit a validated `Brief.segments` array. The most failure-prone stage in the pipeline; specified tightly so failure modes are explicit.

## Public API

```python
# src/smm/extraction/extractor.py

@dataclass
class ExtractionResult:
    segments: list[Segment]
    outro: Outro | None        # set if the script has a closing line distinct
                               # from the last color segment

def extract(
    script: str,
    srt_cues: list[SrtCue],
    palette: Palette,                 # canonical color set; exposes __contains__,
                                      # so validation set semantics are unchanged.
) -> ExtractionResult:
    """Extract color-combo segments from a script + SRT cues.

    Raises:
        ExtractionError: LLM returned invalid JSON twice in a row, or
            colors/cue ranges failed validation.
        NoColorContentError: script does not mention recognizable colors.
    """
```

Caller: orchestrator. The orchestrator combines `ExtractionResult` with `source` + `compositor` config and writes the full `brief.yaml`. The extractor itself does not write to disk.

## LLM details

- **Model:** Gemini 2.5 Flash (`gemini-2.5-flash`). Already a project dependency (`google-genai`); ~50× cheaper than Claude Opus for this structured-extraction task. The system prompt is small (~1.5K tokens) so explicit context caching is unnecessary at the current call volume.
- **google-genai SDK** with `response_mime_type: "application/json"` + `temperature: 0.0` for deterministic JSON output.
- **System prompt** (in `prompts.py`):
  - Explains the SMM reel structure: segments → halves → base+contrast+adj.
  - Embeds the canonical color list from `palette.json` as the only valid color names. As of 2026-05-18 this list is ~1037 names (curated 29 + CSS + XKCD; see ADR-015), so the prompt's color block is large but constant per palette.
  - Specifies the output JSON shape exactly.
  - Hard rules: every color must be in the canonical list; every `cue_range` must be valid SRT indices; segments must be contiguous and cover the timeline.
- **User prompt:** `{script}\n\n---\n\n{numbered_srt_cues}` where cues are formatted as `[1] 00:00:00,000 → 00:00:02,378 — Red and black is bold` (one per line).

## Output JSON shape

```json
{
  "segments": [
    {
      "cue_range": [1, 1],
      "base": "red",
      "halves": [
        { "contrast": "black", "adj": "bold" },
        { "contrast": "cream", "adj": "elegant" }
      ]
    }
  ],
  "outro": {
    "cue_range": [7, 8],
    "text": "FIND YOUR STYLE",
    "cta_subtitle": "COMMENT  \"QUIZ\"  →  BIO"
  }
}
```

`outro` is optional. When present, it covers cues *after* the last segment's `cue_range` and represents a closing line with no color content (e.g., a CTA). If absent, the last segment runs to the end of the timeline.

**Extractor contract (multi-cue, post 2026-05-12):**

- One segment = one logical "color combo" statement. If a single compound statement ("base + contrastA feels X, but with contrastB it feels Y") naturally spans multiple SRT cues, the extractor emits ONE segment with `cue_range=[first_cue, last_cue]` and TWO halves. Previously v1 required single-cue segments; that constraint was relaxed because real scripts produce 2-3 SRT cues per compound statement, and forcing single-cue caused the LLM to fragment one logical pair into duplicate segments.
- Simple single-contrast statements still map to `cue_range=[N, N]` with one half.
- Inverted ranges (`start > end`) are always invalid.
- Always emit `outro.text` and `outro.cta_subtitle` when an outro is present. Defaults if the script doesn't specify: `text: "FIND YOUR STYLE"`, `cta_subtitle: 'COMMENT  "QUIZ"  →  BIO'`.

## Validation pipeline

After LLM response:

1. Parse JSON. On parse failure → one retry with a stricter system prompt suffix (`"Output MUST be valid JSON. Do not include any prose."`). Second failure → `ExtractionError`.
2. Schema-validate (cue_range present, halves length 1–2, etc.).
3. For every `base` and `contrast`: must exist in `pantone_colors`. Else → `ExtractionError("color not in canonical list: {color}")`.
4. Cue ranges must be (a) start at cue 1 and be contiguous (no gaps between consecutive segments), (b) within `[1, len(srt_cues)]`, (c) non-overlapping, (d) when an outro is present, the outro's cue_range must be exactly `[last_segment_end + 1, len(srt_cues)]`; when no outro is present, the final segment must end at `len(srt_cues)`. The extractor enforces these as `ExtractionError`. The render-time `validate_brief()` is intentionally laxer (gap → `UserWarning`) to allow hand-edited briefs; do not rely on that laxness — extracted briefs must be strict.
5. If no segments emitted → `NoColorContentError`.

### Validation-retry loop (Layer 1, added 2026-05-12)

When step 2-4 raises `ExtractionError` (but NOT `NoColorContentError`), the extractor re-issues the LLM call with an appended "fix-up" turn that quotes the validation error verbatim:

```
{original_user}

---

Your previous output failed validation:
  {error message verbatim}

Re-emit the JSON with this fixed. Same input, same rules. Output only JSON.
```

Bounded by `SMM_EXTRACT_MAX_RETRIES` (default 2 → up to 3 LLM calls per extract). Each retry's user prompt is rebuilt from the original input plus the *current* validation error (not stacked). After exhaustion, the *last* `ExtractionError` is raised verbatim so the operator sees what Gemini was unable to fix.

`NoColorContentError` is never retried — operator-meaningful signal that the script lacks color content.

Paired with the palette-synonym section in the system prompt (`palette_synonyms.py`) — synonyms eliminate most retries by teaching Gemini the canonical name up front; retries catch the long tail. **Largely retired 2026-05-18 (ADR-015):** the ~1037-name palette makes most former synonym sources (cobalt, emerald, lilac, silver, fuchsia, crimson, …) first-class canonical colors, so they were dropped from the registry. Only a few multi-word residuals (`icy blue→teal`, `champagne→cream`, `rose gold→blush`) remain; the mechanism + its target-validation guard are kept live for any future long tail.

## Failure modes table

| Failure | Behavior |
|---|---|
| LLM returns invalid JSON | One retry with stricter system prompt; second failure → raise |
| Color not in canonical list | Retry up to `SMM_EXTRACT_MAX_RETRIES` times with verbatim error-feedback; surface offending color on exhaustion |
| Cue range gap or overlap | Retry up to `SMM_EXTRACT_MAX_RETRIES` times with verbatim error-feedback; raise on exhaustion |
| Multi-cue segment (`start <= end`) | ALLOWED — compositor renders one image set spanning the full cue range |
| Inverted cue_range (`start > end`) | Retry up to `SMM_EXTRACT_MAX_RETRIES` times with verbatim error-feedback; raise on exhaustion |
| LLM emits fewer segments than cues | Allowed — last segment can span to end |
| Script has no color mentions | Raise `NoColorContentError` immediately, no retry |

## What the extractor is NOT responsible for

- Picking avatar/voice (config, not extraction).
- Deciding `model_row` sizing or transitions (compositor config).
- Splitting halves across the cue range — mechanical (midpoint of cue span); LLM emits only the two `(contrast, adj)` pairs.

## Tests

```
tests/test_extraction.py
  - test_extract_happy_path                     # canned LLM response → valid segments
  - test_extract_invalid_json_retries_once
  - test_extract_invalid_json_fails_after_retry
  - test_extract_unknown_color_raises
  - test_extract_overlapping_cue_ranges_raises
  - test_extract_gap_in_cue_ranges_raises
  - test_extract_no_color_mentions_raises
  - test_prompt_includes_canonical_color_list
  - test_gemini_client_passes_json_mime_and_temperature_zero  # JSON-mode + temperature 0
```

LLM stubbed via dependency injection (a `LLMClient` protocol). Real google-genai SDK used only behind `RUN_EXTERNAL=1`.

## Open questions

- Few-shot examples in the prompt: how many and which? Start with 0–1; add if the LLM regularly emits invalid color names. Track in tests.
- Adjective vocabulary: should the LLM be free-form ("bold", "expensive", "dreamy") or pick from a curated list? **Default: free-form.** Compositor uses the adj as overlay text only — no validation needed downstream.
