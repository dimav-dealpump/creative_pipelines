# SMM demo-run feedback tasks (2026-05-06)

User feedback after the first end-to-end `smm reel` run produced output to inspect. Six independent tasks — each self-contained, can be picked up in any order. Priority is the user's call; my recommendation is the order below (FB1 + FB5 are quality-blocking, FB3 + FB4 are visual polish, FB2 + FB6 are larger workstreams).

Companion to `2026-05-06-smm-end-to-end-demo-findings.md` which captured the *bugs* from the same run; this doc captures the *product gaps*.

---

## FB1 — Preserve original color names in `brief.yaml` (palette is too narrow)

**Issue.** The avatar said "Ruby red", "Caramel", "Beige", "Olive green", "Mustard", "Chocolate brown", "Blush pink" — none are in the curated palette (`assets/smm/palette.json`: 12 entries: red, pink, blue, yellow, gray, purple, black, white, cream, navy, brown, burgundy). The extractor's prompt forces every emitted color to be drawn from the canonical list, so it silently substituted: Caramel → brown, Ruby red → red, Beige → cream, Olive green → ???, etc. The brief.yaml lies about what the audio actually said.

**Current behavior.**
- `src/smm/extraction/prompts.py:27-30` injects `{color_list}` into the system prompt and instructs "Any color you emit MUST be drawn from this list".
- `src/smm/brief.py:198-209` (`validate_brief`) rejects any base/contrast not in the palette dict.
- `assets/smm/palette.json` is the 12-entry curated list.

**Proposed approach.** Expand the palette to ~30 entries covering the avatar's actual vocabulary (caramel, beige, olive, mustard, chocolate, blush, ivory, tan, etc.), each with a real hex code. Add Pantone cards for each new entry under `assets/smm/combo_cards/card_<name>.png` (or generate via the existing Pantone card renderer). Update extractor's prompt + tests to assert the new colors round-trip. Optionally expose a `--palette <path>` flag on `smm reel` so different reels can scope different palettes.

**Files touched.**
- `assets/smm/palette.json` — add ~18 entries.
- `assets/smm/combo_cards/` — add ~18 PNG cards (regenerate via `scripts/generate_pantone_card.py`).
- `tests/test_smm_extraction.py` — extend "round-trip" tests.
- Possibly `src/smm/extraction/prompts.py` — no change if the canonical list comes from the palette automatically.

**Scope.** Half a day. Mostly content (hex picking + card regeneration). Code change is trivial.

**Open question.** Do all expanded colors need a real Pantone-style card, or can we use plain swatches? Pantone-licensed colors have legal nuance.

**Cost note (post-FB1 + FB5 landing — bundle merged 2026-05-06).** With the palette at 29 entries and `_PROMPT_VERSION` bumped 1→2, the recolor cache is fully invalidated and the worst-case cold-fill is 29·28÷2 = 406 (base, contrast) pairs × ~$0.48/pair (Gemini × 12 cutouts under FB3's pool warming) ≈ **$195** if every pair is touched. Realistic per-brief cost stays ~$2 (a single brief touches ≤ 4 pairs). The $32 figure that appears in FB3's "Cost note" below refers to the *original 12-color palette* and is no longer the right ceiling.

---

## FB2 — Avatar speaks too slowly; need a speed-up step

**Issue.** Even after silence trim, the demo reel feels sluggish. The avatar's natural pace + uniform inter-sentence gaps make a 33s reel feel like 50s.

**Current behavior.**
- `silence_trim.trim_silence` strips silence > 0.4s below -30 dB, but doesn't compress non-silent audio.
- HeyGen's render API accepts a `speed` or `speech_rate` parameter on the input — currently not exposed in `src/smm/heygen/client.py`.

**Proposed approach.** Two stackable knobs:

1. **HeyGen-side `speed` parameter** at render time. Add `speed: float = 1.15` (or similar) to `smm.heygen.client.render(...)` and the brief's source config. Avoids a second ffmpeg pass and preserves prosody better. Verify HeyGen actually accepts the field — sub-spec 02 wrote against v3 API.
2. **Optional `atempo` post-process in silence_trim.** When `brief.compositor.audio_speedup > 1.0`, append `-filter:a atempo=<speedup>` to the trim ffmpeg call. Pitch-preserving up to 2.0×. Cheap.

Recommend: ship #1 first, fall back to #2 if HeyGen ignores `speed` for avatar_iv engines.

**Files touched.** `smm/heygen/client.py`, `smm/heygen/defaults.py`, `smm/source_prep/silence_trim.py`, `brief.py` (add field), spec doc updates.

**Scope.** 1-2 days. Real-API smoke needed (`RUN_EXTERNAL=1`) to verify HeyGen behavior. Test the audio-only fallback in unit tests.

---

## FB3 — Randomize model cutout selection per segment

**Issue.** Every segment shows the same 4 models in the same order. Should sample 4-of-N from the available cutout pool randomly, so each color combo features a different cast.

**Current behavior.** `recolor_for_segment(base, contrast, n=4)` returns the first N cached entries in `src_idx` order (`src/smm/recolor/pipeline.py:240-242`). The cache lookup is deterministic by `(base, contrast, prompt_version, gemini_model)` — same call → same paths.

**Proposed approach.** Two design choices to lock:

1. **Where does the random seed come from?** Stable per-segment so re-renders are reproducible (e.g. `random.Random(spec_hash).sample(...)`), or fully random per render (e.g. `random.SystemRandom()`)? Recommend: stable per-segment (the existing `_spec_cache_key` from `render_pipeline.py` is the natural seed) so a re-run produces identical output.
2. **Cache strategy.** Pre-warm: `recolor_for_segment(base, contrast, n=12)` on first request to fill the pool, then sample 4 from the 12 cached. Or: keep the existing on-demand fill (Gemini call → rematte → cache one PNG) but expose a `--prebake N` orchestrator flag.

**Files touched.** `smm/render_pipeline.py` (selection), `smm/recolor/pipeline.py` (optional pool-fill helper), tests in both files.

**Scope.** Half a day. Cache rules don't need to change — just selection.

**Cost note.** If we pre-warm to 12 per pair, cost goes from ~$0.16 to ~$0.48 per (base, contrast) pair on first use. With 12-color palette × 11 contrasts ÷ 2 = 66 unique pairs × $0.48 ≈ $32 cold-cache-everything. One-time, then free.

---

## FB4 — Bigger model row + tighter grouping

**Issue.** Current model row at v1 spec defaults (`slot_w=460, slot_h=700, overlap=0.35, y_offset=60`) is bigger than the POC, but user wants larger still and closer-grouped.

**Current behavior.** `Brief.compositor.model_row` defaults — set in `src/smm/brief.py:71-75`, consumed in `smm/overlays/compose_state.py:render_models_row`.

**Proposed approach.** Try `slot_w=560, slot_h=820, overlap=0.45, y_offset=40`. With overlap 0.45 + slot_w 560: step = 308, total_w for n=4 = 308×3 + 560 = 1484 (overflows canvas_w=1080 — central x0 will be negative, edges crop). That may actually be the desired effect ("models extend off-canvas"). If full visibility is preferred: pick numbers such that `step×(n-1) + slot_w ≤ canvas_w`.

Bumps require regeneration of any pixel-baseline fixtures and visual review. Gate by user thumbs-up on a sample render before committing the bumped defaults.

**Files touched.** `src/smm/brief.py` (defaults bump), `tests/fixtures/smm/baseline_overlay_md5s.json` (regen under `RUN_PNG_BASELINE=1`), spec doc note.

**Scope.** ~1-2 hours including a sample render + visual A/B.

**Decision needed.** Three concrete proposals to A/B render:

| Profile | slot_w | slot_h | overlap | y_offset | total_w@n=4 | edge crop? |
|---|---|---|---|---|---|---|
| current | 460 | 700 | 0.35 | 60 | 1357 | yes (~138px) |
| bigger-tighter | 520 | 780 | 0.45 | 40 | 1378 | yes (~149px) |
| max-canvas | 480 | 720 | 0.45 | 40 | 1272 | yes (~96px) |
| no-crop | 360 | 540 | 0.40 | 40 | 1224 | yes (~72px) |

Recommend rendering the same brief with all four and picking visually.

---

## FB5 — Use Pantone hex codes (not color names) in the Gemini recolor prompt

**Issue.** When the recolor pipeline runs, the Gemini prompt currently reads:
> Recolor this person's outfit to red (#d01c1f) top with black (#2d2c2f) accents.

Color names are ambiguous — "red" can mean the SMM palette's `#d01c1f`, but Gemini may interpret based on its own training distribution and drift toward generic red. User wants the prompt to use only the hex code, not the name.

**Current behavior.** `src/smm/recolor/pipeline.py:97-105`:
```python
def _format_color_display(name: str, palette_hex: str | None) -> str:
    if palette_hex:
        return f"{name} ({palette_hex})"
    return name
```

**Proposed approach.** Two options:

1. **Hex-only when palette is provided.** Drop the name; emit `"#d01c1f"` instead of `"red (#d01c1f)"`. Simplest change, no name leak.
2. **Hex-prominent format.** Emit `"the color #d01c1f"` so Gemini knows it's a color reference. Slightly more verbose but reduces "what is #d01c1f?" interpretation drift.

Recommend option 2 — slightly more grounded grammatically. Bump `_PROMPT_VERSION` from 1 → 2 so the existing cache invalidates and re-renders pick up the new prompt (otherwise users would silently keep getting old-prompt outputs).

**Files touched.** `src/smm/recolor/pipeline.py` (prompt format + version bump), tests in `test_smm_recolor_pipeline.py` (assertion update).

**Scope.** 30 minutes. Re-running the full pipeline against a brief will re-fire all Gemini image-edit calls (~$1 cold cache).

**Open question.** Show the user the current prompt template + the proposed change before committing — they specifically asked to see the prompts.

**Current full prompt template** (from `_PROMPT_TEMPLATE` in `pipeline.py:49-53`):
```
Recolor this person's outfit to {base_display} top with
{contrast_display} accents. Preserve the pose, face, hair, body, and
background transparency. Photorealistic, fashion editorial style.
```
With palette: `{base_display} = "red (#d01c1f)"`. Without: `{base_display} = "red"`.

**Proposed new template:**
```
Recolor this person's outfit to a top in the color {base_hex} with
accents in {contrast_hex}. Preserve the pose, face, hair, body, and
background transparency. Photorealistic, fashion editorial style.
```

---

## FB6 — Per-element directional transitions + transition SFX

**Issue.** The current transition is a uniform alpha fade across all elements. User wants directional transitions per element type:
- **Left Pantone card** — slides off to the left.
- **Right Pantone card** — slides off to the right.
- **Model row** — slides down (off the bottom).
- **Caption** — fades or slides similarly.

Plus transition SFX (whoosh) timed to the moment.

**Current behavior.**
- All overlays cross-fade via `fade=t=in/out:alpha=1` per state — see `build_filter_complex` lines 117-138 (`src/smm/compositor/ffmpeg_graph.py`).
- SFX framework exists from sub-spec 06 v1 (`compositor/sfx.py` + `amix` in the audio chain) but visual transition variety is deferred.
- Brief schema has `transitions.default` / `transitions.segment_boundary` fields that are *informational only* in v1.

**Proposed approach.** New sub-spec 06b. Plan:

1. **Refactor overlay rendering** so the back PNG is split into separate left-card / right-card / caption layers (currently composed into one `state_NN_back.png`). Each layer registers as its own ffmpeg input and gets its own setpts + slide filter chain.
2. **Implement named transition factories** matching the existing schema's intent:
   - `slide_left` → `setpts` + `crop` + `pad` to translate the layer leftward off-canvas during the transition window.
   - `slide_right` → mirror of slide_left.
   - `slide_down` → translate downward.
   - `alpha_fade` (existing) — keep as default and as the caption's transition.
3. **Per-element transition mapping** — extend `Brief.compositor.transitions` to a per-element map:
   ```yaml
   transitions:
     left_card: slide_left
     right_card: slide_right
     model_row: slide_down
     caption: alpha_fade
     segment_boundary: alpha_fade
   ```
4. **SFX timing alignment** — tighten the boundary timing rule from FB-related "boundary peak ≈ visual midpoint" to whichever element starts the transition first (typically the cards leaving the frame). Currently boundary fires at `start_s - transition_s/2`; this stays correct if all elements start their out-transition at the boundary.
5. **Light-leak transition** as a fifth named factory — needs a PNG sequence at `assets/smm/sfx/light_leak/*.png`. Already deferred in v1 spec.

**Files touched.** Lots: `src/smm/compositor/ffmpeg_graph.py` (named transitions + per-element graph), `src/smm/overlays/compose_state.py` (split back PNG into layers), `src/smm/brief.py` (extend `TransitionsConfig`), `tests/test_smm_compositor_graph.py` (snapshot + per-transition tests), spec doc updates. New `assets/smm/sfx/whoosh_*.mp3` library (user-supplied) for SFX.

**Scope.** 3-5 days — sub-spec 06b in size. Needs brainstorming + plan + subagent-driven execution per the established pattern. Asset prep (light_leak PNGs, whoosh samples) is out-of-band.

**Dependencies.** FB4 (slot sizing) probably should land first so slide-down distances are calibrated against final geometry. FB5 (prompt) is independent.

---

## Cross-cutting decisions

These cut across multiple tasks and should be locked together (or in a shared brainstorming session):

- **Cache strategy for FB3 + FB5.** Bumping `_PROMPT_VERSION` for FB5 invalidates everything; combining with FB3's pool-warming means we'd want to bump first, then warm to 12-deep on the new prompt. Ordering FB5 before FB3 saves one cycle.
- **Brief schema version.** FB1 (palette expand) + FB2 (audio speedup) + FB6 (per-element transitions) all add fields. Could batch into a single `schema_version: 2` bump so consumers have one upgrade target. Or stay on schema 1 with optional fields (defaults preserve current behavior).
- **Visual A/B method.** FB4 + FB6 both need user visual review. Ship a small `tools/render_variants.sh` that renders the same brief with N profile combinations to compare side-by-side?

---

## Recommended ordering

1. **FB1** (palette expand) + **FB5** (hex prompt) — quality-blockers; brief.yaml is currently dishonest and recolor outputs are off-target.
2. **FB3** (random model selection) — cheap quality lift once FB5's prompt change has settled.
3. **FB4** (model sizing A/B) — visual A/B to lock the new defaults.
4. **FB2** (speed-up) — needs HeyGen real-API verification; can run in parallel with FB1/FB5.
5. **FB6** (per-element transitions) — biggest scope; sub-spec 06b. Schedule after the others land + look right.
