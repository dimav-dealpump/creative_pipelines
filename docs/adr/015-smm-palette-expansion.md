# ADR-015: SMM Palette Expansion (curated 29 → ~1037) and Synonyms Retirement

**Status:** Accepted
**Date:** 2026-05-18

## Context

The SMM color-combos pipeline validated every `base`/`contrast` against a
hand-curated 29-name palette (`assets/smm/palette.json`). Real scripts name far
more colors than 29, so `src/smm/extraction/palette_synonyms.py` carried a
15-entry registry that *collapsed* off-palette words onto the nearest canonical
name (`cobalt→blue`, `emerald→sage`, `lilac→lavender`, …) inside the Gemini
extractor system prompt. Operators hit fidelity loss from this collapsing
(distinct shades like `lime` flattening to `mint`) and asked for a much larger
palette.

## Decision

Expand `palette.json` to the union of: the 29 curated colors (kept **byte-exact**
— their hex is tuned for fabric-realistic Gemini recolor and always wins on a
name collision), the CSS Color Module Level 4 keyword set, and the XKCD
color-survey names. Names containing `/` or `\` are dropped (they break the
Pantone-card `card_{name}.png` path). Result: **1037 names**.

Consequently the synonyms registry is **largely retired**: most former sources
are now first-class canonical colors, and mapping them would tell Gemini to
collapse an independently-selectable color. Only multi-word residuals still
absent from the expanded list remain (`icy blue→teal`, `champagne→cream`,
`rose gold→blush`). The registry and its target-validation guard are kept (not
deleted) for any future long tail.

## Consequences

- **No behavior change for existing flows.** No curated name's hex changes, so
  cached recolors, Pantone cards, and existing briefs are byte-stable.
- The extractor system prompt's canonical-color block is large but constant per
  palette (cacheable).
- New CSS/XKCD colors include fully-saturated values (`lime` `#00ff00`, `aqua`,
  `magenta`) that recolor less fabric-realistically than the curated 29. They
  are opt-in — only used if a brief/extractor selects them.
- Test contracts updated: `test_smm_palette.py` drops the magic `== 29` for a
  byte-exact curated regression guard + structural invariants; invalid-color
  fixtures across the SMM tests moved off `chartreuse` (now a valid CSS color)
  to a guaranteed-absent sentinel; the synonyms tests assert the new
  retirement invariant instead of the old ≥10 / known-offenders contract.
