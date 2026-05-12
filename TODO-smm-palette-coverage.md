# TODO — SMM palette coverage

**Status:** Option A shipped 2026-05-12 via `src/smm/extraction/palette_synonyms.py` with the 15 mappings curated below. Layer-1 retry loop in the linked spec is also live, so off-palette drift now self-heals via retry-with-error-feedback. Option B (Tier-2 curated palette extensions) deferred until ≥5 real scripts show recurring visually-wrong synonym targets. Option C still rejected.
**Related spec:** `docs/superpowers/specs/2026-05-12-smm-extractor-robustness.md`.

## Problem

The canonical Pantone palette at `assets/smm/palette.json` has 29 names. Real scripts use many off-palette color words that are semantic synonyms or close cousins of canonical entries:

| Off-palette word in script | Closest canonical | Could also be |
|---|---|---|
| cobalt | blue | navy |
| silver | gray | charcoal |
| butter yellow | yellow | cream |
| cherry red | red | burgundy |
| icy blue | teal | blue |
| emerald | sage | teal / mint |
| lilac | lavender | mauve / purple |
| chocolate brown | chocolate | brown |
| jade | sage | teal |
| champagne | cream | tan / beige |
| fuchsia | pink | mauve |
| crimson | burgundy | red |
| terracotta (✓ already in palette) | — | — |
| sky blue | blue | teal |
| forest green | olive | sage |
| rose gold | blush | peach |

Validation in `src/smm/brief.py::validate_brief` rejects anything not in `palette.json` exactly. Gemini sometimes emits the English word (`green`, `silver`) anyway, leading to validation failure — see `cobalt.txt` Failure 2 in the linked spec.

## Why this matters

Every new content script likely uses at least one off-palette color name. Without a strategy, the operator hand-edits `brief.yaml` after every extract failure. The extractor retry loop (Layer 1 in the linked spec) will partially mitigate this — Gemini can re-try with the error fed back — but the model's "closest palette match" judgment is non-deterministic and varies across runs.

## Options considered

### Option A — Pre-flight synonym snap (RECOMMENDED, ship first)

Add `src/smm/extraction/palette_synonyms.py` with a hand-curated mapping:

```python
SYNONYMS: dict[str, str] = {
    "cobalt": "blue",
    "silver": "gray",
    "butter yellow": "yellow",
    "cherry red": "red",
    "icy blue": "teal",
    "emerald": "sage",
    "lilac": "lavender",
    "chocolate brown": "chocolate",
    "jade": "sage",
    "champagne": "cream",
    "fuchsia": "pink",
    "crimson": "burgundy",
    "sky blue": "blue",
    "forest green": "olive",
    "rose gold": "blush",
}
```

Inject into the extractor system prompt as a "Palette synonyms" section before the cue list:
```
# Palette synonyms (use the canonical name from the right column)
- cobalt → blue
- silver → gray
- emerald → sage
- ...
```

**Cost:** zero asset impact. No recolor invalidation. ~30 LOC + tests.
**Determinism:** full. Same input → same output.
**Coverage:** the 16 mappings above probably cover 80% of real scripts.

### Option B — Tier-2 curated palette extension

For colors that are visually distinct AND appear frequently enough to deserve their own cutout: add to `palette.json` with hand-picked hex.

Candidates (in priority order of "frequently used + visually distinct from existing canonical"):
1. `emerald` (#046307) — distinct from sage / olive / teal
2. `cobalt` (#0047AB) — distinct from blue / navy
3. `crimson` (#8B0000) — distinct from red / burgundy
4. `jade` (#00A86B) — distinct from sage / teal
5. `silver` (#C0C0C0) — distinct from gray / charcoal (metallic feel)
6. `fuchsia` (#FF00FF) — distinct from pink / mauve

**Cost per addition:**
- One hex entry in `palette.json`
- Pantone card PNG regen (one-time)
- Gemini recolor pass per model in the pool (first time only, cached) — ≈9 calls × $0.04 ≈ **$0.40 per color**
- Total: ~$2.40 for the 6 candidates above

**Constraint:** the new colors should be visually distinct from existing canonical members. Adding `cherry red` AND `red` adds no value — the cutout would look the same as the existing `red`.

**Trigger:** add a Tier-2 color when synonyms in Option A consistently produce visually wrong output for a recurring script word. Track in this TODO when it happens.

### Option C — Web-loaded dynamic palette (REJECTED)

Concept: when extract sees an unknown color name, call Gemini (or a hex-database API) to get a hex code and an "official" canonical mapping, then write to `palette.json` and proceed.

**Why reject:**
- **Non-deterministic.** Same script ↔ different hex picks across runs. Brief cache invalidation becomes opaque.
- **Asset cost still hits.** Once a new color enters palette, the recolor pipeline still has to render new cutouts. So you don't save the $0.40/color.
- **Quality risk.** Auto-picked hex codes have no curation. "Lilac" might come back as #C8A2C8 one day and #B5A5C5 the next — same name, different cutout.
- **No clear authoritative source.** Pantone's API is paid. Wikipedia color list is inconsistent. Gemini's hex picks are LLM-fabricated.
- **Loses operator awareness.** Operator doesn't see new palette names landing — they discover them when a render looks "off". With Option B's curated additions, every new color is reviewed before shipping.

## Recommended order

1. **Ship Option A first** (synonym snap, ~1 day). Pairs with the Layer 1 retry loop in the linked spec — synonyms eliminate most retries, retry catches the long tail.
2. **Observe** which off-palette words actually appear in real scripts over the next ~5 scripts.
3. **Curate Tier-2 additions** (Option B) for words that recur AND look visually distinct from their synonym target. Budget: ~6 colors × $0.40 = $2.40 one-time recolor cost.
4. **Never do Option C.** If we need autonomous palette growth, revisit then — but I doubt we will.

## Implementation skeleton (Option A)

Files:
- Create: `src/smm/extraction/palette_synonyms.py` — `SYNONYMS: dict[str, str]` + `format_synonyms_section(palette) -> str`.
- Modify: `src/smm/extraction/prompts.py:build_system_prompt` — inject synonyms section after canonical color list.
- Test: `tests/test_smm_extraction.py` — assert prompt contains the synonyms block; integration with a known-failing input.

Validation rule unchanged. The synonyms only influence what Gemini emits — `brief.py::validate_brief` keeps enforcing the canonical list verbatim.

## Decision needed from operator

- [ ] Approve Option A as the first ship (yes / propose changes)
- [ ] Sanity-check the 16 synonym mappings in the table above
- [ ] Decide whether to start with the full 16 or a smaller initial set
- [ ] Greenlight Tier-2 colors for later curation (after observation)

## Cross-links

- Extractor robustness spec: `docs/superpowers/specs/2026-05-12-smm-extractor-robustness.md`
- Palette: `assets/smm/palette.json`
- Recolor pipeline: `src/smm/recolor/` (ADR-005 in `src/smm/specs/05-color-models.md`)
- Cards: `src/smm/overlays/pantone_card.py`
