# Verbatim Brief Mode — Design Spec

**Date:** 2026-04-20
**Status:** Proposed
**Owner:** dimav-dealpump

## Problem

Users with already-polished scripts currently have no way through the pipeline
without losing control of their words: `BriefProcessor` calls the LLM via
`prompts/brief_processor_v3.md`, which rewrites the script into its own voice,
adds V3 audio tags, and emits `visual_search_queries`. The rewrite is the
blocker — the tags and queries are desirable, but the paraphrase is not.

## Goal

Add an opt-in `verbatim` mode on `CreativeBrief` that preserves the user's
spoken words exactly while still producing V3 audio tags and
`visual_search_queries` for downstream asset retrieval. Non-verbatim
(existing) behavior is unchanged.

## Non-Goals

- Freeform single-blob verbatim (LLM segments a `brief_text` blob without
  rewriting). Deferred — pre-split hook/body/cta only.
- LLM retry on drift — hard fail; caller rewords or toggles off.
- Non-V3 TTS model compatibility — rejected with `ValueError`.
- Configurable WPM — module constant, not user-tunable.
- DB schema or migration changes — none required.

## Architecture

`BriefProcessor.process(brief)` gains a branch on `brief.verbatim`:

- **`verbatim=False` (default):** unchanged. Same LLM call, same
  `brief_processor_v3.md` prompt, same outputs.
- **`verbatim=True`:** routes to new `_process_verbatim(brief)` which
  1. validates input shape (see Data Model),
  2. builds per-field user texts from non-empty
     `hook_text` / `body_text` / `cta_text` (in that order),
  3. calls the LLM with a new prompt
     `prompts/brief_processor_verbatim.md` asking it to annotate each
     user-supplied segment with `[V3 tags]` + derive
     `visual_search_queries`, `visual_style_hint`, `requires_character`,
  4. for each returned segment, runs `_verify_verbatim()` — strip tags +
     normalize — and hard-fails on mismatch,
  5. computes `target_duration = word_count / WPM` (WPM=2.5) as a
     placeholder; `stage2` overwrites it with measured VO duration,
  6. builds `full_script` as `" ".join(segment_texts)`.

The branch is additive. Existing `_parse_response` is reused for schema
checks; existing `ProcessedBrief` / `ScriptSegment` types are unchanged.

## Data Model

### `CreativeBrief` (additive)

One new field:

```python
verbatim: bool = False
```

`__post_init__` gains three verbatim-only validations:

1. `verbatim=True` AND all of `hook_text` / `body_text` / `cta_text` empty →
   `ValueError("verbatim mode requires at least one of hook_text/body_text/cta_text")`.
2. `verbatim=True` AND `brief_text` non-empty →
   `ValueError("verbatim mode uses hook_text/body_text/cta_text, not brief_text")`.
3. `verbatim=True` AND `tts_model != "eleven_v3"` →
   `ValueError("verbatim mode requires tts_model='eleven_v3' (audio tags need V3)")`.

Validations fire before the existing `brief_text`-or-`hook_text` check so
verbatim-specific messages surface cleanly.

### `ScriptSegment`

No schema change. In verbatim mode, `segment_text` will contain user words
with `[V3 tags]` inserted; `target_duration` will be a WPM estimate until
`stage2` overrides it.

### `ProcessedBrief`

No schema change. `processing_cost` reflects the single verbatim LLM call.

### New exception

```python
class VerbatimDriftError(ValueError):
    """LLM altered the user's spoken words in verbatim mode."""
    def __init__(self, user_text: str, annotated_text: str, segment_type: str) -> None:
        self.user_text = user_text
        self.annotated_text = annotated_text
        self.segment_type = segment_type
        super().__init__(
            f"Verbatim drift in {segment_type} segment: "
            f"expected {user_text!r}, got {annotated_text!r} after normalization"
        )
```

Defined in `src/pipeline/brief_processor.py` alongside the existing types.

## Interfaces

### `BriefProcessor._process_verbatim(brief) -> ProcessedBrief`

Private. Orchestrates the verbatim flow. Returns a fully-populated
`ProcessedBrief` ready for downstream pipeline stages.

### `BriefProcessor._verify_verbatim(user_text, annotated_text, segment_type) -> None`

Pure function. Normalizes both texts identically and compares. Raises
`VerbatimDriftError` on mismatch. No return value.

Normalization rule (applied to **both** sides before comparison):

1. Remove bracketed tags: regex `\[[^\]]*\]` → `""`. Scope: `[` `]` only.
   Parentheticals (`(...)`) and angle brackets are left alone.
2. Collapse runs of whitespace (spaces, tabs, newlines) to a single space.
3. Strip leading/trailing whitespace.
4. Lowercase (`.lower()`).

Punctuation is **preserved** in the comparison. If the LLM replaces `?`
with `.` the check fails — intentional, since punctuation shapes TTS
prosody and the user picked theirs.

### Module-level constant

```python
VERBATIM_WPM = 2.5  # matches the ~2.5-2.6 wps measured in cut-rhythm
                    # validation (assets/938_Amazon_UGC...); used as a
                    # placeholder target_duration before TTS measurement.
```

### CLI

`src/cli.py` — `generate` subcommand:

```
--verbatim    Use hook/body/CTA as the spoken script (no LLM rewrite).
              Requires --tts-model eleven_v3. Adds V3 audio tags and
              visual search queries but does not change any spoken word.
```

Flag value is passed through to `CreativeBrief(verbatim=...)`.

### UI

`src/ui/views/generate.py`:

- Above the hook input (`~line 549`), add
  `st.checkbox("Verbatim script", key="verbatim_mode", help="Use hook/body/CTA text exactly as written. LLM adds V3 audio tags and visual search queries but does not change any spoken word.")`.
- When `verbatim_mode=True`:
  - Hook/body/CTA placeholders change to `"Exact hook text"` /
    `"Exact body text"` / `"Exact CTA text"`.
  - The `brief_freeform` textarea is hidden (verbatim + freeform is
    mutually exclusive, enforced by `CreativeBrief` validation).
- The kwargs-assembly block (`~line 425-432`) gains
  `kwargs["verbatim"] = st.session_state.get("verbatim_mode", False)`.

### Prompt

New file `prompts/brief_processor_verbatim.md`. Same `{voice_style_guidance}`
placeholder substitution as V3. Key instructions (one section each):

- **Hard rule, stated twice:** never alter, reorder, add, or remove any
  spoken word in `segment_text`. Only addition permitted is
  `[bracketed audio tags]`.
- **Output schema** — same JSON the parser already expects:
  ```json
  {
    "segments": [
      {
        "segment_text": "<user's words, unchanged, with [tags] inserted>",
        "segment_type": "<hook|body|cta>",
        "visual_search_queries": ["...", "..."],
        "visual_style_hint": "...",
        "requires_character": true
      }
    ]
  }
  ```
  (`full_script` is computed locally — omitted from verbatim schema.)
- **V3 tags section** — reuse the tag reference from
  `brief_processor_v3.md` verbatim (copy-paste; see Out-of-Scope for a
  shared-fragment refactor).
- **Visual search queries section** — 2–10 per segment; concrete visual
  descriptions (no brand names, no spoken words, no abstractions).
- **Character guidance** — same `requires_character` rules as V3.

User message (built in `_process_verbatim`):

```
Hook: <hook_text>
Body: <body_text>
CTA: <cta_text>
Creative direction: <creative_direction>
Platform: <platform>

Use each non-empty segment exactly as written above. Add V3 audio tags
inside each segment and derive visual_search_queries. Do not change
any spoken word.
```

Empty fields are included as `Hook: ` etc. so the LLM's segment order is
stable; empty ones produce no segment (we filter client-side).

## Testing

`tests/test_brief_processor_verbatim.py` (new — all tests mock `LLMProvider.call`):

| Test | Covers |
|---|---|
| `test_verbatim_preserves_user_words` | Tags inserted, words identical after normalization; passes. |
| `test_verbatim_detects_word_swap` | LLM swaps "shop" → "buy"; raises `VerbatimDriftError`. |
| `test_verbatim_detects_added_word` | LLM inserts "really" mid-sentence; raises. |
| `test_verbatim_detects_removed_word` | LLM drops "the"; raises. |
| `test_verbatim_detects_punctuation_change` | LLM swaps `?` for `.`; raises. |
| `test_verbatim_allows_tag_insertion` | Only bracketed tags added; passes. |
| `test_verbatim_allows_whitespace_normalization` | LLM collapses double space; passes. |
| `test_verbatim_three_segments_from_three_fields` | hook + body + cta → 3 segments in order. |
| `test_verbatim_skips_empty_fields` | Only hook + cta populated → 2 segments. |
| `test_verbatim_full_script_concatenates_segments` | `full_script == " ".join(segment_texts)`. |
| `test_verbatim_target_duration_from_word_count` | 25 words at WPM=2.5 → `target_duration == 10.0`. |
| `test_verbatim_requires_v3_model` | `verbatim=True, tts_model="eleven_multilingual_v2"` → `ValueError`. |
| `test_verbatim_rejects_brief_text` | `verbatim=True, brief_text="..."` → `ValueError`. |
| `test_verbatim_requires_some_text` | All three fields empty → `ValueError`. |
| `test_verbatim_uses_verbatim_prompt_not_v3` | Assert system prompt is `brief_processor_verbatim.md` contents. |
| `test_non_verbatim_path_unchanged` | `verbatim=False` uses V3 prompt; regression guard. |

`tests/test_cli_generate_verbatim.py` (new):

| Test | Covers |
|---|---|
| `test_cli_verbatim_flag_sets_brief_field` | `--verbatim` → `CreativeBrief.verbatim=True`. |

`tests/test_ui_generate_verbatim.py` (new):

| Test | Covers |
|---|---|
| `test_ui_verbatim_checkbox_off_default` | No checkbox interaction → `verbatim=False`. |
| `test_ui_verbatim_checkbox_on_sets_flag` | Checkbox ticked → `verbatim=True` in kwargs. |
| `test_ui_verbatim_hides_freeform` | Checkbox on → `brief_freeform` not rendered. |

Existing `tests/test_brief_processor.py` runs untouched.

No live-LLM integration test in this spec — guardrail is deterministic and
unit-testable with mocks.

## Invariants

1. **`verbatim=False` path is byte-identical to current behavior.** Pinned
   by `test_non_verbatim_path_unchanged`.
2. **LLM cannot change spoken words.** Pinned by 5 drift-detection tests
   (word swap / add / remove / punctuation / whitespace). On violation,
   pipeline fails before rendering — never produces audio with wrong words.
3. **`target_duration` is never trusted raw from verbatim.** Stage2's
   existing VO-measurement override makes the WPM estimate inert. Pinned
   by `stage2.py:129-150` (unchanged).

## Error Surfaces

| Condition | Surface |
|---|---|
| `verbatim=True, tts_model != "eleven_v3"` | `CreativeBrief.__post_init__` raises at construction |
| `verbatim=True, brief_text` non-empty | `CreativeBrief.__post_init__` raises |
| `verbatim=True, all segment fields empty` | `CreativeBrief.__post_init__` raises |
| LLM returns drifted words | `_verify_verbatim` raises `VerbatimDriftError` mid-`process()`; caller sees exception, no audio generated |
| LLM returns invalid JSON / wrong schema | Existing `_parse_response` error path (reused) |
| Prompt file missing | `BriefProcessor.__init__` raises `FileNotFoundError` (same pattern as V3) |

## Rollout

- No kill-switch — `verbatim=False` default means the branch is inert
  unless explicitly opted in.
- No DB changes. No migrations.
- `ARCHITECTURE.md` — add one bullet under `pipeline/brief_processor`:
  "Verbatim mode (`CreativeBrief.verbatim=True`) preserves spoken words
  exactly; LLM only adds V3 audio tags and derives visual search queries.
  Routed to `prompts/brief_processor_verbatim.md` with post-hoc
  drift check."
- `TODO.md` — mark the verbatim-mode line complete with link to this spec.
- No ADR — additive single-component change, full design captured here.

## Out of Scope (but noted for future)

- **Freeform verbatim** — `brief_text`-only verbatim where LLM segments
  the blob without rewriting. Brainstormed as Q1 Option B; deferred for
  a follow-up if users ask for it.
- **Retry on drift** — currently hard-fails. A one-retry variant was
  considered (Q2 Option B) and rejected for this spec.
- **Shared V3 tag fragment** — `brief_processor_verbatim.md` will
  duplicate the tag reference from `brief_processor_v3.md`. A shared
  `prompts/_v3_tag_reference.md` include is worth doing when a third V3
  prompt lands, not before.
- **Configurable WPM** — `VERBATIM_WPM = 2.5` is module-constant. Adding
  `CreativeBrief.verbatim_wpm` is trivial if stage2's override proves
  insufficient.

## References

- Current brief processor: `src/pipeline/brief_processor.py`
- V3 prompt to fork from: `prompts/brief_processor_v3.md`
- Stage2 VO-duration override: `src/pipeline/stage2.py:129-150`
- WPM measurement: cut-rhythm validation (~2.5-2.6 wps) — see
  `TODO.md` "Validated" section
- TODO entry this spec addresses: `TODO.md:5`
