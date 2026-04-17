# ADR-010: Shot-List Decomposition + Vision-Judge Reranker for VO↔Video Alignment

> **Update 2026-04-14:** Phase 2b replaced the two bool flags (`settings.enable_shot_planner`, `settings.enable_vision_judge`) with `PipelineTier`. Use `PIPELINE_TIER=aligned` or the Streamlit sidebar 'Quality Tier → Aligned' toggle to enable the aligned path. The flag names in the Decision and Consequences sections below reflect the original Phase 2a design.

**Status:** Accepted  
**Date:** 2026-04-14

## Context

Voiceover narration and on-screen clips were visibly misaligned in generated ads. Root-cause analysis identified two compounding gaps:

1. **Segment-level granularity.** Each `ScriptSegment` maps to 2–4 clips selected at segment scope. SigLIP text-to-image retrieval operates on whole-segment visual queries, so a 6-second hook narrating "unbox → pour → sip" picked clips for the aggregate concept rather than individual beat moments. Shot-level action beats (pour, sip) went unmatched.

2. **No semantic reranking.** Top-K SigLIP retrieval returns the highest-embedding-similarity clip. There was no multimodal reranking step that could compare actual keyframe content against the voiceover intent. A Phase 0 re-measurement with wider top-K at segment scope confirmed: expanding `candidates_per_query` without granularity changes yielded diminishing returns (recall@12 plateaued).

A two-part solution was designed: (a) decompose each segment into fine-grained "shots" (~1.5 s units) before retrieval, and (b) add a vision-LLM reranker that inspects actual keyframe JPEGs to rerank SigLIP candidates per shot.

## Decision

1. **ShotPlanner** (`src/pipeline/shot_planner.py`): an LLM stage (Gemini 2.5 Flash Preview) that runs between TTS and asset selection. It takes each `ScriptSegment` (with word timestamps from the voiceover) and decomposes it into a `Shot` list — one shot per ~1.5 s of narration. Each shot carries a `motion_aware_query` (visual description tuned to the action beat) and `anchor_ts` (scoring timestamp within the clip). The output is a `ShotPlan` keyed by stable `segment_id` values (UUID4, generated once on `ScriptSegment` creation — see C3 below).

2. **Per-shot retrieval** in `AssetSelector`: a new `_select_all_shot_plan` path uses a two-phase design. Phase A (`_prepare_shot_data`) batch-embeds all shot queries, fetches candidates, and runs parallel keyframe extraction and vision judge scoring. Phase B (`_select_for_shot_plan`) sequentially fills each shot with one or more clips from the pre-scored data (multi-clip fill with `MIN_FILL_DURATION=0.3 s`, `MAX_FILL_CLIPS=8`). When candidates are exhausted mid-fill, a gap re-query re-embeds the remaining narration and fetches fresh candidates. The former `_select_for_shot()` method has been deleted; its logic is now split between the two phases.

3. **VisionJudge reranker** (`src/pipeline/vision_judge.py`): a Gemini vision-LLM call that receives the top-K SigLIP candidate keyframes (extracted as JPEGs) and the shot's `motion_aware_query`, then scores each candidate for semantic relevance. The highest-scoring candidate replaces the raw SigLIP top-1. Exponential retry (2/4/8/16/32 s backoff) and a 60 s client timeout handle Gemini flakiness.

4. **Keyframe cache** (`src/pipeline/keyframe_cache.py`): on-demand ffmpeg extraction of JPEG frames at each `Shot.anchor_ts`, persisted under `/tmp/creative_pipeline_keyframe_cache/`. Shared by VisionJudge across shots that reference the same asset/timestamp.

5. **Stable segment identity (C3):** `ScriptSegment.segment_id` is a UUID4 set at construction. `ShotPlan.shots_by_segment` is keyed by `segment_id`, not list position, making downstream replacement and rewrite loops safe against segment reordering.

6. **Style anchor plumbing (I2):** the shot-plan path honors `first_clip` and `reference_clip` anchor modes; the style anchor selected in shot-plan context is forwarded identically to the baseline path.

7. **Scene replacement (D):** `SegmentAssets.shots` is populated in the shot-plan path alongside `alternatives[]`. `replace_clip_in_selection` branches on provenance — clips selected via shot plan have their trim specs recomputed from the originating `Shot`.

Both ShotPlanner and VisionJudge are **feature-flagged off by default** (`settings.enable_shot_planner`, `settings.enable_vision_judge`). The production pipeline is unchanged until enabled.

## Consequences

- **L2 alignment quality:** +9.7 overall (74.0 → 83.7), L2 semantic +12.1 (76.1 → 88.2), L2 action +9.6 (63.9 → 73.5), L2 beat +5.7 (86.3 → 92.0) on the Amazon UGC brief reference set. User side-by-side confirmed "much better."
- **Latency:** 60–90 s of wall-clock time added per ad when the aligned path is enabled (ShotPlanner LLM call + per-shot VisionJudge calls with keyframe extraction).
- **Gemini dependency:** ShotPlanner and VisionJudge both call Gemini 2.5 Flash Preview, which is occasionally flaky. Retry logic mitigates this; `vision_judge_on_error` controls whether a VisionJudge failure falls back to SigLIP top-1 or raises.
- **Maintenance surface:** The shot-plan path has its own replacement branch in `replace_clip_in_selection`. Any future changes to clip trimming or selection must account for both the baseline and shot-plan code paths.
- **Safe rollout:** Feature flags allow incremental enablement per environment without touching the production code path.

## Alternatives Considered

- **Wider top-K segment retrieval only.** Phase 0 re-measurement showed recall@12 plateaued under segment-level queries regardless of K. Root cause is query granularity, not candidate count.
- **Query decomposition without shot planning.** Generating multiple visual queries per segment (already done via `visual_search_queries`) without temporal shot boundaries still merges results at segment scope, so shot-level action beats are not selected independently.
- **VisionJudge without ShotPlanner.** The judge reranks candidates per retrieval unit. With segment-level retrieval, each segment picks only 1–2 clips total, leaving nothing useful to rerank. Shot planning is a prerequisite that gives the judge a meaningful candidate set per beat.

## References

- Alignment design spec: `docs/superpowers/specs/2026-04-13-voiceover-video-alignment-design.md`
- Phase 2a design spec: `docs/superpowers/specs/2026-04-14-alignment-phase2a-design.md`
- Phase 2a implementation plan: `docs/superpowers/plans/2026-04-14-alignment-phase2a.md`
- Multi-vector keyframe embeddings (prerequisite): [ADR-009](009-multi-vector-keyframe-embeddings.md)
- Voiceover-driven duration (Stage 2 flow): [ADR-005](005-voiceover-driven-duration.md)

## Amendment — Phase 2d (2026-04-15)

**Decision:** When `ZeroClipsError` fires during `_select_for_shot_plan`, the pipeline rewrites
the failing segment's narration via `NarrationRewriter` (Gemini text LLM), regenerates full
TTS, and retries shot selection. Hard cap: 2 rewrite attempts per run. Hook and CTA segments
are never rewritten. A settings-gated soft-threshold pass (`settings.rewrite_soft_threshold`,
default `None`) extends the same mechanism to successful-but-low-scoring selections.

**Rationale:** Accepting low-quality visual matches (prior behavior) hurts output quality more
than the extra 30-60 s latency per rewrite. Full TTS regeneration (vs. segment splice) chosen
for simplicity; splice deferred to Phase 2e.

**Consequences:**
- `SegmentAssets` gains `original_narration: str | None` and `needs_review: bool`.
- `src/pipeline/narration_rewriter.py` and `prompts/narration_rewriter.md` are new artifacts.
- `settings.rewrite_soft_threshold` (default `None`) enables a second soft-failure trigger.
- `PipelineRunner.run_aligned_selection` is the unified entry point harnesses and UI should use.
- Honest L2 baseline on the Amazon UGC brief post-merge (2026-04-15): **82.0** with `temperature=0.0` determinism fix applied. The earlier "89" target was a measurement artifact from a silently-degraded fallback path (commit `75e70d8`); do not compare against it. ALIGNED-tier L2 is library-dependent — Findies TryOn brief scored L2=63.7 on the same pipeline because the library had no clips for half the narration concepts (see `reports/findies-tryon-2026-04-15/report.md`). Library expansion is the first lever for new briefs, not prompt tuning.
