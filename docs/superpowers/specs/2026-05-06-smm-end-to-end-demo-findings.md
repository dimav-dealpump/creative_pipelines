# SMM end-to-end demo findings (2026-05-06)

First real-world `smm reel` run after sub-spec 06 v1 + cleanup branch + retry/logging fixups. Surfaced four issues — three real, one resolved during the run.

**Run setup:**
- Script: `assets/smm/tmp/demo_script.txt` (6 color sentences + CTA, ~330 chars)
- Run dir: `assets/smm/tmp/demo_run/`
- main HEAD at run time: `727cd5b` → `c061406` → `d81a78a`

## Findings

### F1 — Multi-cue SRT fragments break the v1 single-cue contract

**Observation.** HeyGen split each spoken sentence across two SRT cues. Cue 1 = `"Ruby red + purple looks"`, cue 2 = `"bold."`. Cue 3 = `"Beige + purple looks"`, cue 4 = `"elegant."`. And so on — 5–6 sentences became ~13 SRT cues.

**Failure.** The extractor (Gemini Flash 2.5 + Flash 3.1 lite-preview both behaved the same way) correctly recognized cue pairs as one logical phrase and emitted `cue_range: [1, 2]`. `validate_brief` rejected with:

> segment 0: cue_range [1, 2] spans multiple cues; v1 requires every segment to be exactly one cue (start == end).

The single-cue contract lives at `src/smm/brief.py:236-241` (validation) and `src/smm/specs/00-architecture.md:134` (spec).

**Workaround applied.** New `scripts/merge_srt_fragments.py` joins consecutive cues until each ends with `.!?`. Reduced 28 → 13 cues on this run. Extract re-fires off the merged SRT.

**Proper fixes (pick one):**

1. **Add a "merge fragments" step before extract.** Either fold into `silence_trim.trim_silence` (so trimmed.srt is always one-cue-per-sentence) or add a new `smm.source_prep.fragment_merge` stage in the orchestrator before extract. Pro: surgical, preserves the v1 contract. Con: hides the underlying HeyGen behavior.
2. **Lift the single-cue contract.** Bump `schema_version` to 2; update `validate_brief` to allow `cue_range[start] != cue_range[end]`; update compositor's `cue_range_to_seconds` if needed (it already handles ranges per the existing helper). Pro: correct architectural fix. Con: more files touched.

Recommendation: option 1 (fold into silence-trim or new stage). Option 2 is bigger-bang but loosens an invariant that some existing tests rely on.

### F2 — Halves-must-be-length-2 contract vs single-half phrase content

**Observation.** Real avatar content is one color combo per phrase ("<color1> + <color2> looks <adj>"), not two halves per segment. The v1 schema allows length-1 `halves` (per `00-architecture.md:115`) but `validate_brief` enforces length 2 (`brief.py:201-204`).

**Failure (predicted, not yet hit on this run).** If F1 is fixed and the extractor emits one segment per merged phrase with `halves` length 1, validation will reject with `halves must be length 2 in v1`. If the extractor instead pairs up phrases into 2-half segments, the second half's data may be wrong (different base color, different adj, etc).

**Proper fix.** Loosen `validate_brief` to accept `1 <= len(halves) <= 2`, matching the schema's stated 1-or-2 design. Update the extractor's prompt to emit length-1 segments when the source content doesn't pair up. Update the compositor's `brief_to_state_specs` to handle length-1 (currently always emits 2 states per segment).

### F3 — HeyGen avatar_iv ignores the submitted script

**Observation.** Submitted script:
> Red with black is bold, but with cream it feels elegant…

Rendered audio:
> Ruby red + purple looks bold. Beige + purple looks elegant…

Same template + adjectives, different palette. The avatar/voice configured in `smm.heygen.defaults` are an avatar_iv engine that plays a pre-recorded loop and ignores the submitted text.

**Already tracked** in project memory `project_heygen_transparent_avatar.md`. Not a regression — known constraint.

**Proper fix.** Non-iv avatar (TTS-driven) OR avatar_4 retrain. Out of scope for the SMM pipeline itself; needs HeyGen-side action.

### F5 — `matte_image` passes `downsample` as kwarg; upstream RVM rejects it

**Observation.** After F1 was worked around, recolor stage fired Gemini calls successfully but rematte failed:
> rematte failed for src_idx=1 (red, purple): MatteError: RVM inference failed: MattingNetwork.forward() got an unexpected keyword argument 'downsample'.

**Root cause.** `src/smm/source_prep/matte.py:106` called `model(src_t, None, None, None, None, downsample=0.25)`. The upstream `MattingNetwork.forward` signature accepts `downsample` as a positional parameter only (the parameter is unnamed in `__call__`). `matte_speaker` (line 222) and `scripts/build_color_combos_ffmpeg.py` both pass positionally; `matte_image` was inconsistent.

**Fix applied.** Drop the kwarg → `model(src_t, None, None, None, None, 0.25)`. Same call shape as matte_speaker.

**Cost note.** Each rematte failure burns the corresponding Gemini image-edit call (cache.write_entry only runs after successful rematte per sub-spec 05 design). On this run the user lost ~$0.04 × failed-cutout-count before the bug surfaced. After fix + re-run, those cutouts re-fire fresh through Gemini.

### F4 — Retry logging not visible at the user's terminal — RESOLVED in `c061406`

**Observation.** Two consecutive 503s + a 504 from Gemini Flash 2.5; user saw only the final wrapped error. Retries fired silently because the orchestrator's `_attach_run_log` writes only to `<run_dir>/orchestrator.log` (FileHandler), with no console mirror.

**Fix applied.** `c061406` adds INFO/WARNING/ERROR logging to the extract retry loop. `tail -f orchestrator.log` now shows attempts. **Live console mirror still absent** — see TODO-3 below.

## TODOs (in priority order)

- [ ] **TODO-1 (priority: high) — Merge SRT fragments before extract.** Move `scripts/merge_srt_fragments.py` into a real pipeline stage. Two options: (a) extend `silence_trim.trim_silence` to merge after re-timing; (b) new `source_prep.fragment_merge` stage in the orchestrator between silence-trim and extract. Pick (b) for stage isolation. Add unit tests + a `RUN_FFMPEG=1` smoke that round-trips through the new stage.
- [ ] **TODO-2 (priority: high) — Loosen `validate_brief` halves length to 1-or-2 + update extractor prompt + compositor.** Allows real single-color-per-phrase content. Touches `brief.py`, `extraction/prompts.py`, `compositor/ffmpeg_graph.brief_to_state_specs`, plus tests in all three. ~30 LOC + ~6 new tests.
- [ ] **TODO-3 (priority: medium) — Console log mirror for `smm reel` / `smm render`.** Add a `StreamHandler` at INFO level to `logging.getLogger("smm")` in `cli_reel` + `cli_render` so retries / stage starts / progress stream to stderr by default. Provide `--quiet` to suppress. ~15 LOC.
- [ ] **TODO-4 (priority: medium) — Port retry pattern to `recolor.gemini.GeminiImageGenAIClient`.** Already done — was part of sub-spec 05 cleanup. Verify the lite-preview model works for image-edit too. (Lite-preview may not support image edit; if so, the recolor stage should fall back to the production model.)
- [ ] **TODO-5 (priority: low) — Document the v1→v2 schema upgrade path** for multi-cue segments and length-1 halves. Sketch the `schema_version: 2` semantics in `00-architecture.md` so the next iteration has a clean target.
- [ ] **TODO-6 (priority: low) — HeyGen avatar swap for content-correct demos.** Pick a non-iv avatar from the HeyGen catalogue, update `smm.heygen.defaults.DEFAULT_AVATAR_ID` / `DEFAULT_VOICE_ID`, re-run the demo. Validates the script-to-audio path that avatar_iv currently breaks.
- [x] **TODO-7 — `matte_image` downsample kwarg.** Fixed in this session: pass positionally, matching `matte_speaker` and the POC. Add a regression test that calls the real RVM (`RUN_RVM=1` gated) and asserts the kwarg-mismatch failure stays fixed.

## Files referenced

- Workaround: `scripts/merge_srt_fragments.py`
- Validation: `src/smm/brief.py:201-204` (halves length), `:236-241` (single-cue)
- Spec: `src/smm/specs/00-architecture.md:115` (halves), `:134` (single-cue), `:131-132` (v1 contract)
- Retry/logging: `src/smm/extraction/gemini_client.py` (commits `727cd5b`, `c061406`)
- Prior context: `~/.claude/.../memory/project_heygen_transparent_avatar.md` (avatar_iv constraint)
