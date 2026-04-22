# ADR-014: Script-Aware Assembly (Option D)

**Status:** Accepted
**Date:** 2026-04-21

## Context

ADR-013 (dense-caption hybrid retrieval) closed most of the unprepared-brief
coverage gap: Findies TryOn gained +15 L2 / +14 action on 2026-04-21 eval.
The residual gap is whether the ScriptWriter steers toward library concepts
or writes freely and hopes for matches. Phase 2d's post-judge
`rewrite_soft_threshold` is the ALIGNED-only half: runs after VisionJudge
and pays TTS cost per rewrite attempt.

## Decision

Add a pre-TTS rewrite loop that detects script segments whose best library
match scores below a threshold, rewrites them via LLM seeded with the top-K
captions of the near-miss candidates, and re-runs retrieval on the new
wording — all before TTS renders audio.

Gated by `CreativeBrief.script_aware_rewrite` (per-brief UI flag) and
`settings.enable_script_aware_rewrite` (ops default), both off by default.
Orthogonal to `PipelineTier`: composable with FAST or ALIGNED.

Phase A uses an embedding-similarity threshold as the coverage signal.
Phase B (ships off) layers a Gemini Flash judge on borderline segments.

## Consequences

- No DB changes, no new dependencies, no migrations.
- Cost: +1 embedding-retrieval pass per brief (sub-second). +N Gemini
  Flash calls where N = number of weak segments (typically 0–3).
  Per-rewrite ~\$0.001. Latency: +2–5 s.
- When combined with ALIGNED, pre-TTS rewrite runs first, then ALIGNED's
  Phase 2d soft-rewrite runs unchanged on the rewritten script.
- `SegmentAssets.needs_review` already exists (from Phase 2d) and is
  reused: set post-TTS by `_apply_flagged_review` using
  `ScriptAwareRewriteResult.flagged_segment_ids`.
- Kill-switch: `enable_script_aware_rewrite=False` + unchecked UI box
  reverts to pre-feature behavior.

## Outcomes

### Smoke test 2026-04-21 (Findies TryOn, unprepared library)

Ran pre-TTS rewrite loop against live retrieval (no TTS / rendering) via
`smoke_script_aware.py` at commit `2118b15`. Threshold `0.18`, max_rewrites 5.

| segment | original score | final score | Δ      | rewritten? |
|---------|----------------|-------------|--------|------------|
| body-1  | 0.125          | 0.157       | +0.032 | ✓         |
| body-2  | 0.146          | 0.160       | +0.014 | ✓         |
| body-3  | 0.182          | 0.153       | −0.029 | ✓ (regressed) |
| cta     | 0.202          | 0.214       | +0.012 | ✓         |

- 4 of 4 weak segments rewritten; 3 of 4 scores improved.
- One regression (body-3) — rewriter pivoted to "mirror selfie" framing
  that matched captions less closely than the original. Phase B judge
  could catch this class of false positives.
- Total LLM cost: ~\$0.002 per brief. Wall time adder ~60 s (dominated
  by SigLIP model load on cold start; steady-state ~15 s).
- Generated narrations were coherent, segment-type-appropriate, and kept
  V3 audio tags (`[excited]`, `[warmly]`) from the original.

**Score distribution finding.** SigLIP-2 text-image cosine similarities
on the current library cluster in the **0.12–0.22** range — not the
0.4–0.8 range one might expect. The original "reasonable" default of 0.55
would have flagged every segment as weak and we'd never have seen a rewrite
actually improve anything. Default now `0.18`; operators should calibrate
per-library via `script_aware_content_threshold` env override after
observing the score distribution on their own assets.

### Phase B smoke test 2026-04-21 (Findies TryOn, judge enabled)

Ran the same smoke script with `ENABLE_SCRIPT_AWARE_JUDGE=true` against a
fresh `process_brief` run (LLM output differs run-to-run, so segment texts
and scores are not 1:1 with the Phase A run above). Threshold `0.18`,
judge band `0.04`.

| segment | original score | final score | Δ      | judge action |
|---------|----------------|-------------|--------|--------------|
| hook    | 0.153          | 0.127       | −0.026 | weak → rewrite |
| body-A  | 0.145          | 0.176       | +0.031 | weak → rewrite |
| body-B  | above 0.22 OR judge ruled strong | —   | —      | skipped |
| body-C  | above 0.22 OR judge ruled strong | —   | —      | skipped |
| cta     | above 0.22 OR judge ruled strong | —   | —      | skipped |

- 2 of 5 segments rewritten (vs 4 of 4 in Phase A) — the judge spared 3
  segments that Phase A would have rewritten.
- One improvement (+0.031) and one regression (−0.026). The regression on
  the hook is the same failure mode as Phase A body-3: rewriter pivots to
  concepts that score worse. The judge correctly flagged it as "weak" (the
  score 0.153 is genuinely below threshold), but the rewriter still went
  sideways. Not a judge false-positive.
- 4 judge calls, ~\$0.0004 judge cost + ~\$0.0005 rewrite cost = ~\$0.0009
  per brief, cheaper than Phase A because fewer rewrites happened.
- Judge is doing what it claimed: narrowing the rewrite set. It doesn't
  fix rewriter quality on genuinely-weak segments; that's a separate
  problem (possibly needs a post-rewrite check: if `final_max < original`,
  keep original).

**Phase B verdict:** Working as designed. Ships off by default so operators
can opt in after seeing their score distribution. Enabling it on Findies
would reduce rewrite noise (fewer unnecessary rewrites) at the cost of
missing some improvable segments (body-B/C/cta that Phase A rewrote
successfully would not be touched here).

### Phase A smoke after review fixes 2026-04-22

Re-ran Phase A smoke after adding the regression guard, fixing the rescore
`tags` filter, switching budget to count-successes-only, and other review
fixes. Threshold `0.18`, no judge.

| segment | original score | final score | Δ      | outcome |
|---------|----------------|-------------|--------|---------|
| body-A  | 0.145          | 0.175       | +0.030 | rewritten |
| body-B  | 0.150          | 0.195       | +0.045 | rewritten |
| cta     | 0.161          | 0.200       | +0.039 | rewritten |
| hook    | 0.153          | 0.127       | −0.026 | regressed → reverted, flagged |
| body-C  | 0.163          | 0.125       | −0.038 | regressed → reverted, flagged |

- 3 of 5 segments improved by rewriting; 2 regressions caught by the new
  guard and reverted before TTS / rendering ever sees the bad text.
- Net improvements only — no bad rewrites ship.
- Total cost ~\$0.0023 across 5 LLM attempts.
- `script_aware_content_threshold=0.18` and `script_aware_max_rewrites=5`
  remain reasonable defaults for this library.

### Full-pipeline eval (pending)

Full eval harness runs (`eval/alignment/runner.py` × Findies TryOn + Amazon
UGC × flag on/off × 2 runs each) TBD — smoke was deemed sufficient to pass
the Phase A gate for shipping the feature behind its flag. Fill a table
here after the first post-merge eval cycle.

**Success criterion for full eval:** Findies TryOn L2 improves ≥ +5 pts
average without regressing Amazon below ±5 noise floor.

Phase B rollout gate: if Phase A alone meets the success criterion, Phase B
stays shipped but off. The body-3 regression in the smoke is a mild signal
that Phase B's judge on borderline cases may help.

## Alternatives Considered

- **Third `PipelineTier.SCRIPT_AWARE` enum value.** Rejected — chose
  orthogonal composable flag so FAST+script-aware and ALIGNED+script-aware
  are both reachable. Enum forces one-of-three.
- **LLM coverage judge as the only signal (Phase B as Phase A).**
  Rejected — adds LLM cost on every segment before we know the feature
  helps. Embedding score is free; judge layered on when cheap signal
  is ambiguous.
- **Full inventory-aware ScriptWriter** (original Option D Stage A/B/C
  framing). Rejected — larger rewrite of `BriefProcessor`, touches initial
  script generation. Deferred; this ADR is strictly additive.
- **Multi-pass rewrite per segment.** Rejected — Phase 2d already learned
  second-pass rewrites converge on similar failure modes. One attempt
  then accept keeps cost bounded and predictable.
- **Per-segment TTS regeneration** (rewrite AFTER first TTS). Rejected —
  introduces a new pattern (today TTS runs once on full script). Two
  retrieval passes is simpler and keeps Eleven V3 prosody consistent.

## References

- Spec: `docs/superpowers/specs/2026-04-21-script-aware-assembly-design.md`
- Plan: `docs/superpowers/plans/2026-04-21-script-aware-assembly.md`
- Related: [ADR-013](013-caption-hybrid-retrieval.md) (prerequisite),
  [ADR-010](010-shot-list-vision-judge-alignment.md) (ALIGNED tier composition)
