# SMM Extractor Robustness — Multi-Cue Sentences & Off-Palette Colors

> **Status:** Layer 1 (validation-retry loop) + Option A from palette-coverage TODO shipped 2026-05-12. Layer 2 (separate pre-flight LLM call for palette snapping) intentionally NOT shipped — superseded by the static synonym section in the system prompt, which gives the same coverage deterministically and at zero extra LLM cost.
> **Date:** 2026-05-12
> **Owner:** Dmytro
> **Related code:** `src/smm/extraction/extractor.py` (retry loop), `src/smm/extraction/palette_synonyms.py` (new), `src/smm/extraction/prompts.py` (synonym injection), `src/smm/brief.py`, `src/smm/orchestrator.py`
> **Tests:** `tests/test_smm_extraction.py` (retry path), `tests/test_smm_extraction_prompts.py` (synonyms section)

## Background

`smm reel <script.txt>` runs four stages: HeyGen render → silence-trim → **Gemini extract** → compose. The extract stage takes the script + HeyGen's SRT cues and emits a `brief.yaml` of color-combo segments. Validation in `brief.py::validate_brief` then enforces two hard rules:

1. **Single-cue contract** (`brief.py:285`) — every segment's `cue_range` must satisfy `start == end`.
2. **Palette contract** (`brief.py` palette check) — every `base` and `contrast` color must appear in `assets/smm/palette.json` exactly (lowercase, no aliases).

When either rule fails, the orchestrator aborts the whole `smm reel` run and the user must inspect artifacts and re-run. There is no retry, no auto-restructure, and no synonym fallback today.

## Concrete failure modes (hit on 2026-05-12 with `assets/smm/cobalt.txt`)

### Failure 1 — multi-cue compound sentences

Script line:
```
Cobalt with black feels sharp,
but with silver, it feels futuristic.
```

HeyGen-produced SRT (`assets/smm/tmp/my_run/trimmed.srt` before edit):
```
1  00:00:00,000 → 00:00:01,280  Cobalt with black feels
2  00:00:01,360 → 00:00:02,720  sharp, but with silver,
3  00:00:02,910 → 00:00:04,320  it feels futuristic.
```

Extractor output (Gemini):
```yaml
segments:
- cue_range: [1, 3]      # <-- spans 3 cues
  base: blue             # cobalt → blue
  halves:
  - {contrast: black, adj: sharp}
  - {contrast: gray, adj: futuristic}
```

Orchestrator error:
```
error: extract failed in run …/my_run: segment 0: cue_range [1, 3] spans
multiple cues; v1 requires every segment to be exactly one cue (start == end).
```

**Root cause:** HeyGen segments by audio breaks (~1.3 s per cue) → long "X with A …, but with B …" sentences fan out into 3 cues. The semantic segment is one statement (base=cobalt, halves=[black/sharp, silver/futuristic]), but the spec's per-segment cue index can only point at one cue.

**Today's workaround:** Hand-merge SRT cues so each statement is one cue, then re-run with `--run-dir` so HeyGen is skipped. Tedious + fragile.

### Failure 2 — off-palette color names

Script line:
```
Cobalt with emerald feels rich, but with lilac, it feels refined.
```

After hand-merging the SRT to satisfy Failure 1, the extractor produced (somewhere in segment 5):
```yaml
halves:
- {contrast: green, adj: rich}    # emerald → green (NOT in palette)
- {contrast: lavender, adj: refined}
```

Orchestrator error:
```
error: extract failed in run …/my_run: segment 5 half 0: contrast 'green'
not in canonical palette.
```

The canonical palette is `red, pink, blue, yellow, gray, purple, black, white, cream, navy, brown, burgundy, caramel, beige, olive, mustard, chocolate, blush, tan, sage, coral, teal, mint, charcoal, peach, lavender, mauve, rust, terracotta` — no plain "green". Gemini correctly recognized emerald is a green, but chose a generic English word rather than the closest palette member (likely `sage` or `teal`).

The system prompt at `src/smm/extraction/prompts.py:30-34` already says "Any color you emit MUST be drawn from this list exactly." The model still drifts when the script word has no obvious palette match.

## Why this matters

These two failure modes block any script that:
- has sentences with two consecutive color contrasts ("X with A …, but with B …" pattern) — natural for color-combo content
- uses common color names not in the curated palette (cobalt, emerald, lilac, silver, butter yellow, cherry red, icy blue)

The cobalt.txt script trips both on the same run. The demo script worked only because it used short single-contrast statements and palette-canonical names. The pipeline is currently script-shape-coupled — content authors need to know HeyGen's cue boundaries and the exact palette word list to write a script that survives extraction.

## Proposal — extractor retry-with-error loop + synonym snap

A two-layer fix. Both layers operate on the same Gemini call, so cost stays bounded.

### Layer 1 — Validation-error retry (covers both failure modes)

When `validate_brief` raises a `BriefValidationError` after the LLM call, the extractor should:

1. Catch the error and capture its message.
2. Reissue the request to Gemini, appending a "fix-up" turn:
   ```
   Your previous output failed validation:
     {error message verbatim}

   Re-emit the JSON with this fixed. Same input, same rules. Output only JSON.
   ```
3. Re-validate. If it passes → save brief and return. If it fails again, retry up to N times (default 2).
4. After N retries, give up and raise the last validation error (so the operator can hand-fix).

**Why this works:**
- For multi-cue compound sentences: the error message ("cue_range [1, 3] spans multiple cues; v1 requires …") tells Gemini exactly how to repair. It can either split the segment into per-cue halves (cue 1 = base/contrastA/adj, cue 2 = transition, cue 3 = base/contrastB/adj) OR collapse — depending on prompt nudge.
- For palette mismatches: the error tells Gemini which color was off-palette. It can pick the closest canonical name (emerald → sage).
- Generalizes to any future validation rule without per-rule code.

**Open questions:**
- Should retry-1 prompt include a *hint* (e.g. "for multi-cue compound sentences, expand `halves` and assign `cue_range` to the first cue while keeping the second contrast in halves[1]") or stay pure error-feedback? Latter is more general; former more reliable.
- Cost: each retry is one extra Gemini call (~2-3 s, fractional cent at flash-lite tier). Bounded at 2-3 retries.
- Idempotency: same script may produce different retry outcomes across runs. Cache the *final* brief by SRT digest so re-runs don't burn tokens.

### Layer 2 — Pre-flight palette synonym snap (covers Failure 2 only)

Before sending the cues to Gemini, run a small Gemini call (or local lookup) to map each off-palette color word in the script to its closest palette member. Inject the mapping into the system prompt:

```
# Palette synonyms (use these when the script word isn't canonical)
- cobalt → blue
- emerald → sage
- lilac → lavender
- silver → gray
- butter yellow → yellow
- cherry red → red
- icy blue → blue
- chocolate brown → chocolate
- butter yellow → yellow
```

**Why bother if Layer 1 covers it?** Layer 1 forces a retry round-trip every time. Layer 2 eliminates the round-trip when the only issue is palette drift — cheaper, faster, and the synonym map is reusable across runs.

**Implementation sketch:**
- Add `smm.extraction.palette_snap` module: takes script + palette, returns `dict[str, str]` of script-word → canonical-name.
- Cache by script-text hash + palette-hash.
- Inject snap-map into system prompt before sending.

### What we're *not* doing (rejected alternatives)

- **Schema v2 with multi-cue segments.** Would force compositor changes (currently every per-cue render slot maps 1:1 to a segment via cue_range[0]). Layer 1 retry is much cheaper.
- **SRT auto-merge before extract.** Tempting (we just did it by hand), but the merge rule "merge cues that belong to the same sentence" needs sentence detection. Easier to let Gemini handle it via Layer 1.
- **Auto-rewrite the script.** Brittle, opinionated, hard to debug.

## Acceptance criteria (for the eventual plan)

1. `smm reel assets/smm/cobalt.txt -o … --run-dir …` succeeds on first run (no manual SRT/brief edits) with the layered cobalt content as-is.
2. The original demo (single-contrast palette-clean script) still works with the same number of LLM calls (one) — retry must not fire when validation passes the first time.
3. Layer 1 retry is bounded: after N failures (configurable, default 2), raise the *last* validation error verbatim so the operator can see what Gemini was unable to fix.
4. Tests cover:
   - Happy path (no retry)
   - Multi-cue compound retry path
   - Off-palette name retry path
   - Both-in-one retry path (cobalt.txt)
   - Exhaustion path (Gemini keeps failing → operator-visible error)
5. Retry attempts are logged (count + error message + final outcome) at INFO level.

## Migration / rollout

- Layer 1 is a strict superset: every script that worked before still works (single Gemini call, no validation error → no retry).
- Default ON. No CLI flag needed.
- Add `SMM_EXTRACT_MAX_RETRIES` env var to cap retries (default 2).

## Reference artifacts

- Hand-merged SRT that unblocked the cobalt run (Failure 1 workaround):
  `assets/smm/tmp/my_run/trimmed.srt` (current state)
- Failing run dir: `assets/smm/tmp/my_run/`
- Current prompt: `src/smm/extraction/prompts.py`
- Validation logic: `src/smm/brief.py:validate_brief`

## Next steps

1. Brainstorm Layer 1 retry prompt shape (pure error-feedback vs. with hint).
2. Decide on Layer 2 inclusion (yes / defer / no).
3. Write implementation plan.
4. Subagent-driven execution.
