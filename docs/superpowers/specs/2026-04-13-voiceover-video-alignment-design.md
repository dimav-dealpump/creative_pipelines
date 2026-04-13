# Voiceover ↔ Video Alignment Redesign

**Date:** 2026-04-13
**Status:** Draft — pending user review
**Owner:** Dmytro + Claude
**Related ADRs:** ADR-005 (voiceover-driven duration), ADR-009 (multi-vector keyframe embeddings)
**Related specs:** 2026-03-30-voiceover-driven-duration-design, 2026-04-06-keyframe-embeddings-design, 2026-04-10-cut-rhythm-control-design

## Problem

Generated ads show a visible mismatch between what the voiceover says and what is on screen at that moment. Side-by-side with the reference `assets/938_Amazon_UGC__A1_Video_MS_OP_Meta_9x16.mp4`, the outputs `output/test_amazon_ugc_v2.mp4` and `output/cut_rhythm_1s.mp4` both fail to hit the same alignment quality, regardless of cut rhythm settings.

Ranked failure modes (user-confirmed priority):

1. **Semantic mismatch** — clip on screen isn't what the VO is talking about.
2. **Motion/action mismatch** — right subject/setting, wrong action.
3. **Timing/beat mismatch** — clips don't cut on VO beats.

## Root-cause analysis

Current pipeline (verified against source):

1. `brief_processor.py:264` runs a single LLM call that produces **both** the narration text and the `visual_search_queries` per segment, based only on draft text and an LLM-estimated duration.
2. `voiceover/elevenlabs_tts.py` + `segment_mapper.py` generate TTS and extract per-segment word timestamps; `stage2.py:144` overrides each segment's `target_duration` with the real voiceover duration. **Visual queries are not regenerated at this point.**
3. `asset_selector.py:576` embeds the stale queries via SigLIP 2 (`google/siglip2-so400m-patch14-384`, 1152d).
4. Retrieval uses pgvector recall on mean-of-5 keyframes, then max-keyframe cosine re-rank. Top-1 wins. No LLM reranker.
5. `stage2.py:224` frame-accurately trims clips; `_fill_by_cut_count` anchors on best-matching keyframe.

Root causes of misalignment:

- **Conflated script + shot planning.** The LLM writes narration and visual queries in one breath. Queries reflect the narration's literal words, not "what should appear on screen." Example: VO says "she's holding the device" but the query is anchored on "phone" from the draft.
- **Stale queries.** Queries are frozen before voiceover is finalized. Real wording, pace, and TTS delivery never feed back into retrieval.
- **Frame-only embeddings.** SigLIP 2 is state-of-the-art for frame retrieval but encodes each keyframe independently. Max-keyframe reranking has no temporal/motion signal, so "scrolling phone" matches any frame with a phone.
- **No reranker.** SigLIP top-1 is final. No semantic verification that the top pick actually depicts the intended shot.
- **Library is not the bottleneck.** ~836 scene clips are available (`assets/scenes`); the problem is selection, not inventory.

SigLIP 2 is already best-in-class among frame encoders, so swapping the encoder is not the primary lever. Decoupling script from shot planning, adding a vision-LLM reranker, and allowing narration to adapt to inventory are.

## Goal

Close the alignment gap to the Amazon UGC reference by restructuring the script-and-select pipeline so that:

- Narration text and on-screen shot descriptions are planned in separate stages.
- Shot planning sees the real voiceover timing, not an LLM estimate.
- A vision-LLM judges candidate clips against each shot and picks top-1 by rubric, not SigLIP similarity alone.
- When no clip in inventory matches a narration line well, the narration is rewritten (bounded, segment-local) to match what is retrievable — so a body line that can't be illustrated is fixed rather than shipped broken.
- Hook, CTA, product names, numbers, and brand claims are immutable.
- Existing Step 3 UI (scene search, replacement panel, per-clip transitions, duration overrides) is preserved and augmented with judge scores.
- Cut-rhythm feature is orthogonal and untouched.

Success is measured, not asserted. See Evaluation section.

## Non-goals

- New embedding model / temporal video encoder (InternVideo2 etc.). Deferred as Approach 3 escalation if Phase 2 does not close the gap.
- Library ingestion changes.
- Partial TTS splicing on rewrite (full regeneration for the spike; optimize later).
- Audio-conditioned retrieval (LanguageBind).
- Automatic labeled-set expansion.
- Rewriting hook or CTA narration.
- Any change to cut-rhythm logic.

## Design

### Pipeline architecture

Replace the monolithic Stage 1 with five explicit sub-stages. Stage 2 (assembly/render) is unchanged.

```
Stage 1a  ScriptWriter        brief → ScriptDraft{segments: [narration_text, intent_tag]}
Stage 1b  Voiceover           ScriptDraft → VoiceoverResult  (existing module, unchanged)
Stage 1c  ShotPlanner         ScriptDraft + VoiceoverResult (with real word timings)
                              → ShotList{segments: [[Shot, ...], ...]}
Stage 1d  Retrieval           Shot → SigLIP embed → top-K candidates (existing)
Stage 1e  VisionJudge         (Shot, top-K frame grids) → ranked picks + confidence
Stage 1f  AlignmentLoop       if judge confidence < τ_reject OR no_acceptable_match:
                              → NarrationRewriter rewrites the segment's narration,
                                 constrained by immutable spans and ±15% duration
                              → re-run 1b/1c/1d/1e on that segment only, max 1 retry
Stage 2   Assembly            existing stage2/render, unchanged
```

Key properties:

- Script and visual concerns fully decoupled.
- Shot planner sees finalized voiceover word timings, so shots are planned on real beats.
- Retrieval path (SigLIP recall → keyframe re-rank) is unchanged; the judge sits on top of it as a reranker over top-K.
- Rewrite loop is segment-local and bounded to one retry.
- Hook, CTA, and body spans flagged as immutable are never rewritten.

### New modules

- `src/pipeline/alignment_types.py` — new dataclasses (see Data Contracts).
- `src/pipeline/script_writer.py` — narration only; extracted from `brief_processor.py`.
- `src/pipeline/shot_planner.py` — consumes narration + voiceover timings, emits `ShotList`.
- `src/pipeline/vision_judge.py` — `VisionJudge` protocol + `ClaudeVisionJudge` default implementation.
- `src/pipeline/alignment_loop.py` — orchestrates retrieval → judge → optional rewrite.
- `src/pipeline/narration_rewriter.py` — constrained LLM rewriter with immutable-span enforcement.

### Modified modules

- `src/pipeline/brief_processor.py` — thinned. `ScriptSegment.visual_search_queries` deprecated (kept nullable for legacy mode). Retains brief parsing and intent tagging only.
- `src/pipeline/asset_selector.py` — gains `rerank_with_judge(shots, verdicts)` entrypoint. `SegmentAssets.alternatives` is populated from the judge's ranked list, not raw SigLIP runner-ups.
- `src/pipeline/stage2.py` — unchanged logic; only consumes extended `SelectionResult`.
- `src/ui/step3_helpers.py` — clip cards show judge scores and "rewritten" badge; replacement panel sorts by judge score first, SigLIP similarity as fallback.

### New prompts

- `prompts/script_writer.md`
- `prompts/shot_planner.md`
- `prompts/vision_judge.md`
- `prompts/narration_rewriter.md`

Legacy `prompts/brief_processor_v3.md` archived as `prompts/brief_processor_v3_legacy.md`. Its query-generation section seeds `shot_planner.md`.

### Data contracts

New types in `src/pipeline/alignment_types.py`:

```python
@dataclass
class Shot:
    description: str           # "close-up of hands swiping through outfit grid on phone"
    motion_tag: str            # "scrolling" | "unboxing" | "static" | ...
    subject: str               # "hands + phone"
    must_show: list[str]       # ["phone screen", "finger motion"]
    avoid: list[str]           # ["face", "text overlay"]
    importance: float          # 0..1, allocates retrieval budget and judge effort
    segment_index: int
    shot_index_in_segment: int
    target_duration_sec: float # derived from real voiceover timing

@dataclass
class ShotList:
    segments: list[list[Shot]]
    total_shots: int

@dataclass
class JudgeVerdict:
    shot: Shot
    ranked_asset_ids: list[int]
    scores: list[float]        # 0..1 per asset, aligned with ranked_asset_ids
    confidence: float          # 0..1, "how sure the top pick is actually good"
    reasoning: str             # short, shown in UI tooltip
    no_acceptable_match: bool  # escape hatch, triggers rewrite
```

Additive extensions to existing types (non-breaking):

```python
# SegmentAssets gains:
judge_verdicts: list[JudgeVerdict] | None
shot_list: list[Shot] | None
rewrite_applied: bool
original_narration: str | None
needs_review: bool

# SelectionResult gains:
alignment_mode: Literal["legacy", "aligned"]
eval_trace: dict | None      # per-stage timings + costs for harness
```

Persistence: `judge_verdicts` and `shot_list` are persisted in the generation record JSON. This lets the eval harness replay historical runs without re-calling LLMs.

### Rewrite loop algorithm

```
for each body segment (hook and CTA always skipped):
    shots = ShotPlanner(narration, segment_duration, word_timestamps)
    segment_verdicts = []
    for shot in shots:
        candidates = retrieve_top_k(shot, k=12)          # existing SigLIP path
        verdict    = vision_judge(shot, candidates[:8])  # new
        segment_verdicts.append(verdict)

    seg_confidence = min(v.confidence for v in segment_verdicts)

    if seg_confidence >= τ_accept (default 0.70):
        commit segment
        continue

    if seg_confidence < τ_reject (default 0.45) OR
       any(v.no_acceptable_match for v in segment_verdicts):
        available_captions = [top_pick_caption(v) for v in segment_verdicts]
        new_narration = NarrationRewriter(
            original        = segment.narration,
            intent          = segment.intent_tag,
            available_clips = available_captions,
            constraints     = {
                preserve_intent: True,
                length_tolerance: 0.15,
                immutable_spans: [hook, cta, product_name, numbers, brand_claims],
            },
        )
        if new_narration != original:
            re-run TTS on the full script (spike: full regen for simplicity)
            re-run ShotPlanner → Retrieval → Judge for THIS segment only
            mark rewrite_applied=True, keep original_narration
            break  # exactly one rewrite per segment, no infinite loops

    else:  # τ_reject <= confidence < τ_accept — borderline
        mark needs_review=True
        commit segment
```

Guardrails:

- Max one rewrite per segment. Hard cap.
- Immutable spans enforced pre-LLM by constraint prompt and post-LLM by regex check; violations reject the rewrite and keep the original.
- Rewritten narration must stay within ±15% of original segment duration. Out-of-bounds rewrites are rejected.
- If the post-rewrite judge still rejects, fall back to original narration + best-available clips + `needs_review=True`. A failed rewrite is never shipped.
- All rewrite decisions logged to `eval_trace`.

### Vision-LLM judge

**Model choice:** `claude-sonnet-4-6` by default. Rationale: Anthropic ecosystem consistency, strong frame-grid handling, prompt caching reduces cost across ~10 judge calls per ad. Pluggable via `VisionJudge` protocol for swapping to Gemini 2.5 Flash later.

**Frame grid construction:** Use the 5 existing keyframes per asset from `asset_keyframes`. Compose into a 2×3 JPEG grid at 512×768 (5 frames + 1 metadata panel showing asset_id, duration, tags). For shots with `motion_tag != "static"`, sample 2 extra frames between keyframes via ffmpeg to preserve motion signal in the grid.

**Prompt structure (split for prompt caching):**

```
[CACHED — system]
  Rubric: semantic match (40%), action/motion match (30%),
          subject/framing match (20%), aesthetics (10%).
  Scoring: 0..100 per axis, overall = weighted sum.
  Output format: strict JSON
    {ranked: [{asset_id, score, axes, reasoning}],
     confidence, no_acceptable_match}
  Rules: penalize text overlays, logos, wrong subject,
         static-when-motion-needed.
         Set no_acceptable_match=true if top score < 50.

[CACHED — shot context]
  Shot description, motion_tag, subject, must_show, avoid, importance.

[DYNAMIC]
  Candidate grids (up to 8 images), labeled C1..C8 with asset_ids.
  "Rank these candidates against the shot above."
```

**Batching:** one judge call per shot, all 8 candidates presented together. Comparative ranking is more reliable than absolute scoring.

**Order randomization:** candidates shuffled before presentation; order stored for bias analysis.

**Confidence:** separate field from top score, meaning "how sure the top pick is actually good, independent of how much better than #2." The rewrite gate uses confidence, not score.

**Failure modes and mitigations:**

- Judge rates everything highly → rubric explicitly requires penalizing the best option when it doesn't match; `no_acceptable_match` escape hatch.
- Judge ignores motion → extra sampled frames on motion shots + explicit "look at frame-to-frame changes" instruction.
- JSON parsing failure → pydantic validation with one retry; on second failure, treat as low-confidence and fall back to SigLIP top-1.
- Retry storms → hard cap of 2 judge calls per shot per generation.

**Observability:** every judge call logs shot, candidates, verdict, latency, and cost into `eval_trace`. A `replay_judge` CLI tool can re-run the judge on a stored run without regenerating anything else, for rubric tuning.

### UI integration

Step 3 UI gains (existing layout preserved):

- Clip cards display judge score (0–100) and the shot description the clip was picked for.
- If `rewrite_applied`, a "narration rewritten to match inventory" badge appears; hover reveals original vs final narration.
- Replacement panel sorts alternatives by judge score, then SigLIP similarity as fallback.
- `needs_review` segments get a subtle indicator so the user can prioritize manual checks.

Untouched:

- Library scene search page.
- Cut-rhythm checkbox and slider.
- Per-clip transitions and duration overrides.

### Tiered mode

A `alignment_mode` flag exposed as:

- UI toggle: "Fast" (legacy) vs "Aligned" (new pipeline) on the Generate Ad page.
- CLI flag `--aligned` for `generate` command.
- Default: `aligned` after Phase 2 acceptance.

Legacy mode keeps `brief_processor.py`'s old code path available for A/B comparison and fallback.

## Evaluation

Four layers. Baseline is established in Phase 0 before any new code is shipped.

**Layer 1 — Retrieval-level labeled set**

- `eval/alignment/labeled_set.yaml`: ~15 narration lines from the Amazon UGC brief, each labeled with 2–3 acceptable asset_ids from our library.
- Metrics: recall@1, recall@5, recall@12 per retrieval variant.
- Floor test: if recall@12 < 0.8, retrieval is the bottleneck and the judge cannot save us.

**Layer 2 — End-to-end vision-LLM grader**

- Separate Claude call (different prompt and temperature from in-pipeline judge) grades a finished ad against its voiceover.
- For each VO line, scores semantic / action / beat alignment 0–100.
- Adversarial check: optionally re-grade with Gemini 2.5 Flash as independent second opinion.
- Output: `AlignmentReport{per_line_scores, overall, failure_modes, worst_moments: [{timestamp, reason}]}`.
- Seeded for reproducibility.

**Layer 3 — Head-to-head human review UI**

- New Streamlit page "Alignment A/B". Two runs side-by-side with synced playback.
- VO line-by-line display of which clip is on screen.
- User marks each line A-better / B-better / tie.
- Accumulates preference log used to calibrate Layer 2 rubric.

**Layer 4 — Reference comparison**

- Special case of Layer 3: one side is always `assets/938_Amazon_UGC__A1_Video_MS_OP_Meta_9x16.mp4`.
- Judgment is "same league," not "matched the clips."
- Binary outcome per run.

**Harness runner:**

```
scripts/eval_alignment.py \
    --brief eval/alignment/amazon_ugc_brief.yaml \
    --variants baseline,approach1,approach2 \
    --layers 1,2,3 \
    --out reports/YYYY-MM-DD/
```

Caches TTS, retrieval, and judge responses keyed on input hashes so harness iteration is near-free.

## Phased plan

**Phase 0 — Eval harness + baseline (2 days)**
- Build Layers 1, 2, 4. Layer 3 UI deferred to Phase 2 if time-constrained.
- Label 15 narration lines from the Amazon UGC brief.
- Run current pipeline. Commit baseline numbers.
- **Gate:** baseline Layer 2 overall score recorded. If Layer 1 recall@12 is already >0.9, proceed; otherwise flag retrieval risk before Phase 1.

**Phase 1 — ShotPlanner + VisionJudge (3–4 days)**
- Extract `ScriptWriter` from `brief_processor.py`. Implement `ShotPlanner`, `VisionJudge`, `ClaudeVisionJudge`.
- Persist `shot_list`, `judge_verdicts` in generation records.
- Plug judge into `asset_selector` as a reranker over SigLIP top-12.
- **Gate:** Layer 2 semantic score must improve by ≥15 points over baseline. Otherwise stop and diagnose before adding the rewrite loop.

**Phase 2 — AlignmentLoop + NarrationRewriter + UI badges (3–4 days)**
- Implement `alignment_loop.py` and `narration_rewriter.py` with full-TTS regeneration on rewrite.
- Step 3 UI: judge scores on clip cards and alternatives, "rewritten" badge, `needs_review` indicator.
- **Gate:** Layer 2 overall ≥ baseline + 25, Layer 4 (reference comparison) "same league" in human review. Otherwise escalate to Approach 3 (temporal encoder).

**Phase 3 — Tiered mode + docs (1–2 days)**
- UI toggle and `--aligned` CLI flag.
- Update `docs/ARCHITECTURE.md`.
- Add `docs/adr/010-shot-list-vision-judge-alignment.md`.

## Cost model

Baseline 30s ad (5 body segments, 2 shots each):

- Current pipeline: 1 script LLM call + 1 TTS call ≈ **$0.08**.
- New pipeline, no rewrites: +1 shot-planner call + 10 judge calls ≈ **$0.25 total**.
- New pipeline with 2 segment rewrites: +2 rewriter calls + 2 full TTS regens + re-judge ≈ **$0.50 total**.
- Wall clock worst case: ~60–90s. Matches the user's "quality first, with optional fast-mode toggle" requirement.

## Risks

1. **SigLIP recall@12 ceiling.** If Layer 1 baseline shows recall@12 < 0.7 on the labeled set, the judge cannot compensate. Detected on Day 2. Mitigation: widen K or escalate to Approach 3.
2. **Judge leniency / aesthetic bias.** Adversarial Layer 2 grader catches this; rubric tuning iterates via `replay_judge` CLI. Detected in Phase 1.
3. **Narration drift from marketing intent.** Mitigated by immutable spans, ±15% duration cap, post-rewrite judge check. Worst case: rewrite rejected, original ships with `needs_review=True`.
4. **Latency >2 min.** Judge calls dominate; parallelize per-shot via asyncio (~10 calls per ad). Detected when measured.
5. **Doubled TTS cost on rewrite.** Acceptable for spike; partial-splice optimization is a Phase 2.5 follow-up.
6. **Eval grader circularity.** Mitigated by different prompt/provider for Layer 2 than in-pipeline judge.
7. **Scope creep in `brief_processor.py` refactor.** Mitigated by scoping the extraction: only script-writing moves out; brief parsing and intent tagging stay. Cut-rhythm code is off-limits.

## Baseline measurement (2026-04-13)

First live run of the Phase 0 harness against the Amazon UGC brief, full
production pipeline unchanged, retrieval scoped to the `test_amazon_ugc`
tag pool (53 clips) to mirror production behavior.

**Layer 1 — retrieval recall** (against 12 hand-labeled narration lines):
- recall@1: **0.42**
- recall@5: **0.50**
- recall@12: **0.58**

**Layer 2 — vision grader** (Gemini 3 Flash Preview, rubric in
`eval/alignment/layer2_grader.py`):
- overall: **74.0**
- semantic: 76.1
- action: **63.9**
- beat: 86.3

Worst moments: grader flagged heavily blurred/abstract frames (text-overlay
shots with no concrete subject) as alignment failures at the hook and an
early body line.

### Implications for Phase 1

1. **Retrieval IS the ceiling.** recall@12 = 0.58 is well below the 0.8
   floor the spec called out as "Phase 1 viable." Before expecting a
   shot-planner and vision judge to close the alignment gap, we need to
   understand why SigLIP 2 only surfaces an acceptable clip ~58% of the
   time even with the tag-scoped pool. Likely causes: (a) short queries
   are too sparse for SigLIP to disambiguate, (b) frame-level embeddings
   miss motion/temporal signal so "scrolling" matches static-phone frames.
   This means **query decomposition / rewriting is likely more valuable
   than a reranker alone** — the reranker can only pick from top-K, and
   top-12 is failing 42% of the time.
2. **Action score (63.9) << beat score (86.3)** matches hypothesis B
   (motion/action mismatch is the second-worst failure mode). Temporal
   embeddings or richer shot descriptions would attack this directly.
3. **Semantic score (76.1)** is higher than recall@12 would predict.
   Grader likely lenient on "close-enough" matches; rubric tuning or an
   adversarial grader is needed before Phase 1 numbers are trustworthy.
4. **Aligned measurement caveat**: the in-pipeline judge and the Layer 2
   grader will share the Gemini family until we add a second provider.
   Known circularity; mitigate in Phase 1 with different prompts +
   temperatures or a small OpenAI/human-labeled sanity set.

### What actually ran

- Gemini model: `gemini-3-flash-preview` (2.5-flash was persistently
  503-ing; added exponential retry in `vision_client.py`).
- Retrieval scoped via `tags=[test_amazon_ugc]` using
  `database.search_two_stage` with `filters={"tags": [...]}`, matching
  `asset_selector._fetch_candidates`.
- Pipeline wrapper calls `PipelineRunner.process_brief →
  generate_voiceover → map_words_to_segments → select_assets →
  prepare_and_render` and reads
  `clip_trim_specs`/`clip_duration_overrides`/`asset.duration_seconds`
  in priority order for the `LineOnScreen` timeline.
- Reports at `reports/baseline-2026-04-13/report.{json,md}` with
  side-by-side vs reference under `reference_comparison/`.

## Open questions

None blocking. The following are intentional spike defaults that may change after measurement:

- Full TTS regen on rewrite vs partial splice — full during spike, revisit after Phase 2.
- Judge model (Claude Sonnet 4.6) — swappable via protocol; revisit if cost or latency dominate.
- τ_accept = 0.70, τ_reject = 0.45 — will be tuned from Layer 2 + human preference data.
- Layer 3 UI timing — ship in Phase 0 if cheap, otherwise Phase 2.
