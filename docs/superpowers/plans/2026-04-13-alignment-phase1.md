# Alignment Phase 1: Shot-level planning + vision-judge reranker

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Push Layer 1 recall@12 from 0.58 → ≥0.85 and Layer 2 overall from 74.0 → ≥89 by (a) widening retrieval K, (b) decomposing each script segment into shot-sized units with their own visual queries, and (c) reranking top-K candidates per shot with a Gemini vision judge.

**Architecture:** A new `ShotPlanner` LLM step runs after voiceover generation, splitting each `ScriptSegment` into 1–3 `Shot`s aligned to word timestamps. The `AssetSelector` gains a per-shot retrieval path that fetches top-24 candidates per shot, scores them, then a `VisionJudge` reranks the top-12 with a Gemini call and picks one clip per shot. Cut-rhythm is preserved by making shot durations match `target_cut_duration` when set. Existing per-segment selection remains as a fallback path.

**Tech Stack:** Python 3.13/3.14, dataclasses, pgvector via existing `AssetDatabase`, SigLIP 2 via `EmbeddingService`, Gemini via existing `GeminiProvider` for ShotPlanner LLM and `eval/alignment/vision_client.VisionClient` for the judge, pytest TDD.

**Branch:** `feature/alignment-eval-harness` (existing worktree at `.worktrees/alignment-eval-harness`).

---

## Context the engineer needs

**Baseline numbers (from `reports/baseline-2026-04-13/`):**
- Layer 1 recall@1=0.42, recall@5=0.50, recall@12=0.58, recall@24=0.92
- Layer 2 overall=74.0, semantic=76.1, action=63.9, beat=86.3

**Production retrieval flow today** (`src/pipeline/asset_selector.py`):
1. `BriefProcessor` emits 4 segments per 30s ad, each with 4–8 `visual_search_queries` (free-form short text).
2. Per segment, `_fetch_candidates` embeds every query and unions `database.search_two_stage` results into a candidate dict. Effective limit scales with `cuts_needed` when `target_cut_duration` is set.
3. `_score_candidate` ranks by `content + style + duration_fit + variety` against the union of query embeddings.
4. `_fill_with_cut_rhythm` (or `_fill_by_duration`) picks N clips and trims them.

**Why this fails:** All N clips inside a 7s segment are scored against the same union of queries, so they end up semantically homogeneous and don't follow the narration beat-by-beat. recall@24=0.92 says acceptable clips exist within top-24 — they just sit at ranks 13–24 while junk occupies 1–12. Two fixes compound:
- **Per-shot queries** narrow the target so good clips climb in rank for *that* moment.
- **Vision-judge rerank** picks correctly within the top-K.

**File layout this plan creates/modifies:**

- Create:
  - `src/pipeline/shot_planner.py` — new module: types + LLM call + tests
  - `src/pipeline/vision_judge.py` — judge protocol + Gemini implementation
  - `prompts/shot_planner.md` — system prompt for ShotPlanner LLM
  - `tests/pipeline/test_shot_planner.py`
  - `tests/pipeline/test_vision_judge.py`
  - `tests/pipeline/test_asset_selector_per_shot.py`
- Modify:
  - `src/pipeline/asset_selector.py` — add `_select_for_shot_plan` path, gated by presence of `ShotPlan`
  - `src/pipeline/brief_processor.py` — add `Shot` and `ShotPlan` dataclasses (or put in shot_planner.py)
  - `src/ui/pipeline_runner.py` — call ShotPlanner between voiceover and asset selection when `enable_shot_planner=True`
  - `src/config.py` — add `enable_shot_planner: bool`, `enable_vision_judge: bool`, `shot_planner_model: str`
  - `eval/alignment/runner.py` — add `variant: str` and dispatch to baseline vs. aligned-v1 pipeline runner
  - `scripts/eval_alignment.py` — `--variant` flag, builds either `_build_pipeline_runner` (baseline) or `_build_aligned_v1_runner`
  - `eval/alignment/layer1_retrieval.py` — add `make_shot_plan_retrieval_fn` for shot-level recall measurement

**Conventions to match:**
- Dataclasses, no Pydantic.
- LLM provider protocol: `call(system_prompt, user_prompt) → (dict, cost_usd)` from `src/pipeline/llm_provider.py:66`. Use `GeminiProvider` (already in repo, model `gemini-3-flash-preview` per current `.env`).
- Prompts live in `prompts/*.md` and are loaded via existing prompt-loader pattern (see `BriefProcessor` for example).
- No silent fallbacks to feature-flagged-off paths inside library code — gate at the runner.
- Tests use real fixtures where cheap; mock LLM/judge HTTP calls.

**Definition of done:**
- All new tests pass + existing test suite still green.
- `scripts/eval_alignment.py --variant aligned_v1` runs end-to-end, writes a fresh report under `reports/aligned-v1-<date>/`.
- Numbers meet **Phase 1 gate** (Task 9): recall@12 ≥ 0.85 AND Layer 2 overall ≥ 89 (i.e., +15 over baseline). If gate fails, Task 9 produces a written diagnosis instead.

---

## Task 1: Widen retrieval K and re-baseline

**Files:**
- Modify: `src/pipeline/asset_selector.py:243` (the `limit=candidates_per_query * 3` call inside `_select_for_segment`)
- Modify: `eval/alignment/layer1_retrieval.py:57` (default `limit=12` → `limit=24`)
- Test: `tests/test_asset_selector.py` (extend an existing test)

Cheap, isolated change. Doubles the candidate pool so reranking has more to work with.

- [ ] **Step 1: Add a config knob**

Edit `src/config.py` (Settings dataclass). Add:

```python
retrieval_top_k: int = 24
```

- [ ] **Step 2: Plumb it into asset_selector**

In `src/pipeline/asset_selector.py`, add a constructor arg `top_k_per_query: int = 24`. Replace the hardcoded `candidates_per_query * 3` in `_select_for_segment` with:

```python
candidates = self._fetch_candidates(
    query_embeddings=query_embeddings,
    database=database,
    limit=max(self.top_k_per_query, candidates_per_query * 3),
    tags=tags,
    segment_target_duration=segment.target_duration,
)
```

Wire `top_k_per_query=settings.retrieval_top_k` at the construction site (search for `AssetSelector(` to find it; should be `src/ui/pipeline_runner.py`).

- [ ] **Step 3: Update layer1 retrieval default**

In `eval/alignment/layer1_retrieval.py`, change `make_live_retrieval_fn` default `limit: int = 12` to `limit: int = 24`. The harness passes `limit=24` already so this is just a default cleanup.

- [ ] **Step 4: Test asset_selector accepts the knob**

Add to `tests/test_asset_selector.py`:

```python
def test_top_k_per_query_widens_candidate_pool(monkeypatch):
    selector = AssetSelector(top_k_per_query=24)
    assert selector.top_k_per_query == 24
```

Run: `poetry run pytest tests/test_asset_selector.py -k top_k_per_query -v`. Expected: PASS.

- [ ] **Step 5: Re-run baseline harness, record numbers**

```bash
PYTHONPATH=. .venv/bin/python scripts/eval_alignment.py --skip-layer2 \
  --out reports/baseline-k24-2026-04-13
```

Note recall@12 in the report. Expected: small bump from 0.58 toward ~0.62. Document it in the commit message.

- [ ] **Step 6: Commit**

```bash
git add src/config.py src/pipeline/asset_selector.py src/ui/pipeline_runner.py \
        eval/alignment/layer1_retrieval.py tests/test_asset_selector.py \
        reports/baseline-k24-2026-04-13/
git commit -m "feat(retrieval): widen default top-K to 24 (recall@12 baseline +X)"
```

---

## Task 2: ShotPlanner data types

**Files:**
- Create: `src/pipeline/shot_planner.py` (types only in this task)
- Test: `tests/pipeline/test_shot_planner.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/pipeline/test_shot_planner.py
from src.pipeline.shot_planner import Shot, ShotPlan

def test_shot_dataclass_round_trip():
    s = Shot(
        index=0,
        start_sec=0.0,
        end_sec=1.5,
        narration_excerpt="i used to love shopping",
        visual_queries=["woman frustrated at messy closet", "pile of mismatched clothes"],
    )
    assert s.duration == 1.5

def test_shot_plan_groups_shots_by_segment():
    s0 = Shot(index=0, start_sec=0.0, end_sec=1.0, narration_excerpt="a", visual_queries=["q"])
    s1 = Shot(index=1, start_sec=1.0, end_sec=2.0, narration_excerpt="b", visual_queries=["q"])
    plan = ShotPlan(shots_by_segment={0: [s0, s1]})
    assert plan.total_shots() == 2
    assert plan.shots_for_segment(0) == [s0, s1]
    assert plan.shots_for_segment(99) == []
```

Run: `poetry run pytest tests/pipeline/test_shot_planner.py -v`. Expected: FAIL (module not found).

- [ ] **Step 2: Implement the types**

```python
# src/pipeline/shot_planner.py
"""Shot-level decomposition of voiceover segments for finer-grained retrieval."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Shot:
    """A single visual unit within a script segment.

    A shot is the smallest planning granularity for retrieval: one shot →
    one clip on screen. Its narration_excerpt is a substring of the parent
    segment's text aligned to the audio window [start_sec, end_sec].
    """
    index: int
    start_sec: float
    end_sec: float
    narration_excerpt: str
    visual_queries: list[str]

    @property
    def duration(self) -> float:
        return self.end_sec - self.start_sec


@dataclass
class ShotPlan:
    """Per-segment list of shots produced by ShotPlanner."""
    shots_by_segment: dict[int, list[Shot]] = field(default_factory=dict)

    def shots_for_segment(self, segment_index: int) -> list[Shot]:
        return self.shots_by_segment.get(segment_index, [])

    def total_shots(self) -> int:
        return sum(len(v) for v in self.shots_by_segment.values())
```

Run: `poetry run pytest tests/pipeline/test_shot_planner.py -v`. Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add src/pipeline/shot_planner.py tests/pipeline/test_shot_planner.py
git commit -m "feat(shot-planner): add Shot and ShotPlan dataclasses"
```

---

## Task 3: ShotPlanner prompt + LLM call

**Files:**
- Create: `prompts/shot_planner.md`
- Modify: `src/pipeline/shot_planner.py` (add `ShotPlanner` class)
- Test: `tests/pipeline/test_shot_planner.py` (extend)

The planner takes one `ScriptSegment`, the segment's `WordTimestamp` list, and the desired cut duration; returns a list of `Shot`s.

- [ ] **Step 1: Write the prompt**

Create `prompts/shot_planner.md`:

```markdown
You are a video shot planner. Given one segment of voiceover narration with word-level timestamps, split the segment into a sequence of SHOTS that a video editor would cut to. Each shot is a single visual on screen, lasting roughly the requested cut duration.

For each shot, produce:
- start_sec, end_sec: seconds within the segment (start at 0). Shots must be contiguous and cover [0, segment_duration] exactly.
- narration_excerpt: the substring of the segment's narration spoken during this shot. Use the word timestamps to pick the boundary.
- visual_queries: 3-5 SHORT (3-7 words) concrete visual descriptions of what should be on screen during this shot. Each query describes a different way to render the SAME idea (different angles, framings, subjects). Include MOTION verbs ("hands scrolling", "woman walking", "tossing clothes") not static nouns. The queries are embedded with SigLIP 2 and matched against a stock-footage library, so write what a stock clip would actually depict.

If the requested cut duration is longer than the segment, output a single shot covering the whole segment.

Aim for shots that are roughly target_cut_seconds long, but never produce a shot shorter than 0.5 seconds. Round to the nearest word boundary.

Output strict JSON:
{
  "shots": [
    {
      "start_sec": 0.0,
      "end_sec": 1.5,
      "narration_excerpt": "...",
      "visual_queries": ["...", "...", "..."]
    }
  ]
}
```

- [ ] **Step 2: Write the failing test (planner with mock LLM)**

```python
# add to tests/pipeline/test_shot_planner.py
from unittest.mock import MagicMock
from src.pipeline.shot_planner import ShotPlanner
from src.voiceover.elevenlabs_tts import WordTimestamp

def _ts(word, start, end):
    return WordTimestamp(word=word, start_ms=int(start * 1000), end_ms=int(end * 1000))

def test_shot_planner_calls_llm_and_parses_shots():
    fake_llm = MagicMock()
    fake_llm.call.return_value = (
        {"shots": [
            {"start_sec": 0.0, "end_sec": 1.0, "narration_excerpt": "hello world",
             "visual_queries": ["q1", "q2", "q3"]},
            {"start_sec": 1.0, "end_sec": 2.0, "narration_excerpt": "great app",
             "visual_queries": ["q4", "q5", "q6"]},
        ]},
        0.001,
    )
    planner = ShotPlanner(llm_provider=fake_llm, prompt_path="prompts/shot_planner.md")
    words = [_ts("hello", 0.0, 0.4), _ts("world", 0.4, 1.0),
             _ts("great", 1.0, 1.4), _ts("app", 1.4, 2.0)]
    shots = planner.plan_segment(
        segment_text="hello world great app",
        word_timestamps=words,
        target_cut_seconds=1.0,
        segment_duration=2.0,
    )
    assert len(shots) == 2
    assert shots[0].start_sec == 0.0
    assert shots[0].end_sec == 1.0
    assert shots[1].narration_excerpt == "great app"
    assert all(len(s.visual_queries) >= 3 for s in shots)

def test_shot_planner_validates_coverage():
    fake_llm = MagicMock()
    # Returns shots that don't cover [0, segment_duration]
    fake_llm.call.return_value = (
        {"shots": [{"start_sec": 0.0, "end_sec": 0.5, "narration_excerpt": "hi",
                    "visual_queries": ["q"]}]},
        0.0,
    )
    planner = ShotPlanner(llm_provider=fake_llm, prompt_path="prompts/shot_planner.md")
    import pytest
    with pytest.raises(ValueError, match="coverage"):
        planner.plan_segment(
            segment_text="hi", word_timestamps=[_ts("hi", 0, 2)],
            target_cut_seconds=1.0, segment_duration=2.0,
        )
```

Run: `poetry run pytest tests/pipeline/test_shot_planner.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement ShotPlanner**

Append to `src/pipeline/shot_planner.py`:

```python
import json
import logging
from pathlib import Path

from src.pipeline.llm_provider import LLMProvider
from src.voiceover.elevenlabs_tts import WordTimestamp

logger = logging.getLogger(__name__)

COVERAGE_TOLERANCE_SEC = 0.05


class ShotPlanner:
    """LLM-driven decomposition of a script segment into per-shot units."""

    def __init__(self, llm_provider: LLMProvider, prompt_path: str = "prompts/shot_planner.md"):
        self._llm = llm_provider
        self._system_prompt = Path(prompt_path).read_text(encoding="utf-8")
        self.total_cost_usd = 0.0

    def plan_segment(
        self,
        segment_text: str,
        word_timestamps: list[WordTimestamp],
        target_cut_seconds: float,
        segment_duration: float,
    ) -> list[Shot]:
        if segment_duration <= 0:
            return []
        if target_cut_seconds >= segment_duration:
            return [Shot(
                index=0, start_sec=0.0, end_sec=segment_duration,
                narration_excerpt=segment_text,
                visual_queries=[segment_text[:60]],
            )]

        words_payload = [
            {"word": w.word, "start_sec": w.start_ms / 1000.0, "end_sec": w.end_ms / 1000.0}
            for w in word_timestamps
        ]
        user_prompt = json.dumps({
            "segment_text": segment_text,
            "segment_duration": segment_duration,
            "target_cut_seconds": target_cut_seconds,
            "word_timestamps": words_payload,
        })

        data, cost = self._llm.call(self._system_prompt, user_prompt)
        self.total_cost_usd += cost

        raw_shots = data.get("shots") or []
        if not raw_shots:
            raise ValueError("ShotPlanner LLM returned empty shots")

        shots: list[Shot] = []
        for i, rs in enumerate(raw_shots):
            shots.append(Shot(
                index=i,
                start_sec=float(rs["start_sec"]),
                end_sec=float(rs["end_sec"]),
                narration_excerpt=str(rs["narration_excerpt"]),
                visual_queries=[str(q) for q in rs["visual_queries"]],
            ))

        # Validate coverage: shots must span [0, segment_duration] contiguously.
        if abs(shots[0].start_sec) > COVERAGE_TOLERANCE_SEC:
            raise ValueError(f"ShotPlan coverage: first shot starts at {shots[0].start_sec}")
        if abs(shots[-1].end_sec - segment_duration) > COVERAGE_TOLERANCE_SEC:
            raise ValueError(
                f"ShotPlan coverage: last shot ends at {shots[-1].end_sec}, "
                f"expected {segment_duration}"
            )
        for a, b in zip(shots, shots[1:]):
            if abs(a.end_sec - b.start_sec) > COVERAGE_TOLERANCE_SEC:
                raise ValueError(f"ShotPlan gap between shots {a.index} and {b.index}")

        return shots
```

Run tests. Expected: PASS.

- [ ] **Step 4: Add a `plan_brief` convenience method**

Append:

```python
    def plan_brief(
        self,
        segments_with_timing,  # list[tuple[ScriptSegment, list[WordTimestamp], float]]
        target_cut_seconds: float,
    ) -> ShotPlan:
        """Plan all segments. Returns a ShotPlan keyed by segment index."""
        plan = ShotPlan()
        for i, (seg, words, dur) in enumerate(segments_with_timing):
            plan.shots_by_segment[i] = self.plan_segment(
                segment_text=seg.segment_text,
                word_timestamps=words,
                target_cut_seconds=target_cut_seconds,
                segment_duration=dur,
            )
        return plan
```

Add a test that calls `plan_brief` with two fake segments and asserts `total_shots() == 4`. Run.

- [ ] **Step 5: Commit**

```bash
git add prompts/shot_planner.md src/pipeline/shot_planner.py tests/pipeline/test_shot_planner.py
git commit -m "feat(shot-planner): LLM-driven decomposition of segments into shots"
```

---

## Task 4: Per-shot retrieval in AssetSelector

**Files:**
- Modify: `src/pipeline/asset_selector.py` — add `_select_for_shot_plan`, `_select_for_shot`
- Test: `tests/pipeline/test_asset_selector_per_shot.py`

The new path takes a `ShotPlan` plus the existing segments and returns the same `SelectionResult` shape. Each shot becomes one clip with a `TrimSpec` that matches the shot duration. Cut-rhythm is implied by the shot count.

- [ ] **Step 1: Write the failing test**

Use the existing `tests/conftest.py` fixtures for `AssetDatabase` and `EmbeddingService` if available; otherwise stub them. Pattern: build a tiny in-memory database with 5 fake assets, a 1-segment brief, and a 2-shot plan; assert the selector returns 2 distinct assets in segment_assets[0].assets.

```python
# tests/pipeline/test_asset_selector_per_shot.py
from unittest.mock import MagicMock
import numpy as np
from src.pipeline.asset_selector import AssetSelector
from src.pipeline.brief_processor import ScriptSegment, StyleConfig
from src.pipeline.shot_planner import Shot, ShotPlan
from src.assets.database import AssetRecord

def _fake_asset(uid, dur=5.0):
    return AssetRecord(
        id=uid, file_path=f"/tmp/{uid}.mp4", duration_seconds=dur,
        content_embedding=np.random.RandomState(hash(uid) & 0xffff).randn(1152).astype(np.float32),
        style_embedding=None, metadata={}, tags=[],
    )

def test_select_uses_shot_plan_when_provided():
    import uuid
    a1, a2, a3 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    fake_db = MagicMock()
    fake_db.search_by_content.side_effect = lambda **kw: [_fake_asset(a1), _fake_asset(a2), _fake_asset(a3)]
    fake_db.get_keyframes_for_assets.return_value = {}
    fake_emb = MagicMock()
    fake_emb.embed_text.side_effect = lambda q: np.random.randn(1152).astype(np.float32)

    seg = ScriptSegment(
        segment_text="hello world", segment_type="hook", target_duration=2.0,
        visual_search_queries=["q"], visual_style_hint="",
    )
    plan = ShotPlan(shots_by_segment={0: [
        Shot(index=0, start_sec=0.0, end_sec=1.0, narration_excerpt="hello", visual_queries=["q1", "q2"]),
        Shot(index=1, start_sec=1.0, end_sec=2.0, narration_excerpt="world", visual_queries=["q3"]),
    ]})

    selector = AssetSelector(top_k_per_query=24)
    result = selector.select(
        segments=[seg], database=fake_db, embedding_service=fake_emb,
        style_config=StyleConfig(consistency=0.5, anchor_mode="none", reference_path=None),
        shot_plan=plan,
    )
    sa = result.segment_assets[0]
    assert len(sa.assets) == 2
    assert len(sa.clip_trim_specs) == 2
    assert sa.clip_trim_specs[0].duration_sec == 1.0
    assert sa.clip_trim_specs[1].duration_sec == 1.0
```

Run: `poetry run pytest tests/pipeline/test_asset_selector_per_shot.py -v`. Expected: FAIL.

- [ ] **Step 2: Add `shot_plan` parameter to `AssetSelector.select`**

In `src/pipeline/asset_selector.py`, find the `select` method (around line 476). Add `shot_plan: ShotPlan | None = None` to the signature. At the top of the per-segment loop, branch:

```python
if shot_plan is not None:
    shots = shot_plan.shots_for_segment(seg_index)
    if shots:
        sa = self._select_for_shot_plan(
            segment=seg, shots=shots, database=database,
            embedding_service=embedding_service, style_anchor=style_anchor,
            style_consistency=style_config.consistency,
            selected_asset_ids=selected_asset_ids, tags=tags,
        )
        segment_assets.append(sa)
        continue
```

Then add the new method below `_select_for_segment`:

```python
def _select_for_shot_plan(
    self,
    segment: ScriptSegment,
    shots: list,  # list[Shot]
    database: AssetDatabase,
    embedding_service: EmbeddingService,
    style_anchor: np.ndarray | None,
    style_consistency: float,
    selected_asset_ids: set[UUID],
    tags: list[str] | None = None,
) -> SegmentAssets:
    """Per-shot retrieval: one clip per shot, trimmed to shot duration."""
    picked: list[AssetRecord] = []
    trim_specs: list[TrimSpec] = []
    used: set[UUID] = set(selected_asset_ids)
    per_content: list[float] = []
    per_style: list[float] = []

    for shot in shots:
        asset, content_score, style_score, anchor_ts = self._select_for_shot(
            shot=shot, database=database, embedding_service=embedding_service,
            style_anchor=style_anchor, style_consistency=style_consistency,
            already_used=used, tags=tags,
        )
        if asset is None:
            continue
        used.add(asset.id)
        picked.append(asset)
        per_content.append(content_score)
        per_style.append(style_score)
        clip_dur = asset.duration_seconds or 0.0
        anchor = anchor_ts if anchor_ts is not None else clip_dur / 2.0
        raw_start = anchor - shot.duration / 2.0
        start = max(0.0, min(max(0.0, clip_dur - shot.duration), raw_start))
        trim_specs.append(TrimSpec(
            start_sec=start, duration_sec=shot.duration, anchor_keyframe_ts=anchor_ts,
        ))

    if not picked:
        raise ValueError(
            f"ShotPlan path picked 0 clips for segment '{segment.segment_text[:40]}'"
        )

    return SegmentAssets(
        segment=segment,
        assets=picked,
        total_duration=sum(t.duration_sec for t in trim_specs),
        needs_trimming=False,
        avg_content_score=sum(per_content) / len(per_content) if per_content else 0.0,
        avg_style_score=sum(per_style) / len(per_style) if per_style else 0.0,
        per_asset_content_scores=per_content,
        per_asset_style_scores=per_style,
        alternatives=[],
        per_alternative_content_scores=[],
        per_alternative_style_scores=[],
        clip_trim_specs=trim_specs,
    )

def _select_for_shot(
    self, shot, database, embedding_service, style_anchor,
    style_consistency, already_used, tags,
):
    """Retrieve top-K for this shot, score, return best unused asset.

    No vision-judge yet — that comes in Task 6/7. This task just establishes
    the per-shot path and proves the harness can wire through a ShotPlan.
    """
    query_embeddings = [embedding_service.embed_text(q) for q in shot.visual_queries]
    candidates = self._fetch_candidates(
        query_embeddings=query_embeddings, database=database,
        limit=self.top_k_per_query, tags=tags,
        segment_target_duration=shot.duration,
    )
    valid = [a for a in candidates.values() if a.content_embedding is not None]
    if not valid:
        return None, 0.0, 0.0, None
    candidate_ids = [a.id for a in valid]
    keyframes_map = database.get_keyframes_for_assets(candidate_ids)

    scored = []
    for a in valid:
        if a.id in already_used:
            continue
        score, anchor_ts = self._score_candidate(
            asset=a, query_embeddings=query_embeddings, style_anchor=style_anchor,
            style_consistency=style_consistency,
            segment_target_duration=shot.duration,
            selected_asset_ids=already_used,
            keyframes=keyframes_map.get(a.id, []),
        )
        scored.append(((score, anchor_ts), a))
    if not scored:
        return None, 0.0, 0.0, None
    scored.sort(key=lambda x: x[0][0], reverse=True)
    (best_score, anchor_ts), best = scored[0]
    return best, best_score, 0.0, anchor_ts
```

Run the test. Expected: PASS.

- [ ] **Step 3: Verify legacy path still works**

```bash
poetry run pytest tests/test_asset_selector.py -v
```

Expected: all existing tests still pass (the new param is optional with `None` default).

- [ ] **Step 4: Commit**

```bash
git add src/pipeline/asset_selector.py tests/pipeline/test_asset_selector_per_shot.py
git commit -m "feat(asset-selector): per-shot retrieval path gated by ShotPlan"
```

---

## Task 5: Wire ShotPlanner into PipelineRunner

**Files:**
- Modify: `src/ui/pipeline_runner.py`
- Modify: `src/config.py`

ShotPlanner runs after voiceover (so it has word timestamps) and before asset selection. Feature-flagged via config.

- [ ] **Step 1: Add config flags**

In `src/config.py` `Settings`:

```python
enable_shot_planner: bool = False
shot_planner_target_seconds: float = 1.5
```

- [ ] **Step 2: Add a `plan_shots` method on PipelineRunner**

Find `select_assets` in `src/ui/pipeline_runner.py`. Above it, add:

```python
def plan_shots(self, processed, voiceover_result):
    """Run ShotPlanner over each segment using its word timestamps."""
    from src.pipeline.shot_planner import ShotPlanner
    from src.pipeline.llm_provider import GeminiProvider
    from src.voiceover.segment_mapper import map_words_to_segments

    seg_vos = map_words_to_segments(
        voiceover_result.word_timestamps,
        [s.segment_text for s in processed.segments],
        voiceover_result.duration_seconds,
    )
    planner = ShotPlanner(
        llm_provider=GeminiProvider(),
        prompt_path="prompts/shot_planner.md",
    )
    pairs = [
        (seg, sv.word_timestamps, sv.duration_seconds)
        for seg, sv in zip(processed.segments, seg_vos)
    ]
    return planner.plan_brief(pairs, target_cut_seconds=settings.shot_planner_target_seconds)
```

- [ ] **Step 3: Pass shot_plan through select_assets**

Update the existing `select_assets` signature to accept an optional `shot_plan=None` and forward it to `AssetSelector.select(..., shot_plan=shot_plan)`.

- [ ] **Step 4: Smoke test the wiring**

Add an integration test that monkeypatches `GeminiProvider.call` to return a canned shot plan, then runs `PipelineRunner.process_brief → generate_voiceover → plan_shots → select_assets` against the existing test fixtures (or a tiny in-memory pipeline). Assert the resulting `SelectionResult` has `clip_trim_specs` matching the shot durations.

Run: `poetry run pytest tests/test_pipeline_runner.py -v`. Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/config.py src/ui/pipeline_runner.py tests/test_pipeline_runner.py
git commit -m "feat(pipeline-runner): plan_shots stage between TTS and selection"
```

---

## Task 6: VisionJudge protocol + Gemini implementation

**Files:**
- Create: `src/pipeline/vision_judge.py`
- Test: `tests/pipeline/test_vision_judge.py`

The judge takes a shot's narration + visual_queries plus N candidate clips (each represented by 1–3 keyframe images) and returns a ranked list with scores.

- [ ] **Step 1: Write the failing test (mock Gemini client)**

```python
# tests/pipeline/test_vision_judge.py
from unittest.mock import MagicMock
from pathlib import Path
from src.pipeline.vision_judge import VisionJudge, JudgeCandidate, JudgeVerdict

def _mk_response(text):
    resp = MagicMock(); resp.text = text
    resp.usage_metadata = MagicMock(prompt_token_count=100, candidates_token_count=20)
    return resp

def test_vision_judge_ranks_candidates(tmp_path):
    img = tmp_path / "frame.jpg"; img.write_bytes(b"\xff\xd8\xff\xd9")  # min jpeg
    fake = MagicMock()
    fake.models.generate_content.return_value = _mk_response(
        '{"verdicts": [{"asset_id": "a", "score": 87, "reason": "matches"}, '
        '{"asset_id": "b", "score": 42, "reason": "off-topic"}]}'
    )
    judge = VisionJudge(genai_client=fake, model="gemini-3-flash-preview")
    cands = [
        JudgeCandidate(asset_id="a", keyframe_paths=[img]),
        JudgeCandidate(asset_id="b", keyframe_paths=[img]),
    ]
    verdicts = judge.rank(
        narration_excerpt="woman scrolling phone",
        visual_queries=["woman holding phone", "hand scrolling app"],
        candidates=cands,
    )
    assert verdicts[0].asset_id == "a"
    assert verdicts[0].score == 87
```

Run. Expected: FAIL.

- [ ] **Step 2: Implement VisionJudge**

```python
# src/pipeline/vision_judge.py
"""Vision-LLM reranker over per-shot top-K candidates."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

JUDGE_SYSTEM_PROMPT = """You are a video editor scoring stock clips for fit to a narration moment.

Input: a narration excerpt (what's being said now), a list of visual queries (what the editor wants on screen), and several candidate clips each represented by one or more keyframe images.

For each candidate, output a score 0-100 and a short reason. Score on:
- Subject match (does the frame show the right subject?)
- Action match (does the frame show the right motion/action?)
- Mood match (does the frame's tone fit the narration?)

Return strict JSON:
{"verdicts": [{"asset_id": "...", "score": 0-100, "reason": "..."}]}

Order the verdicts highest score first.
"""

INPUT_COST_PER_M = 0.30
OUTPUT_COST_PER_M = 2.50


@dataclass
class JudgeCandidate:
    asset_id: str
    keyframe_paths: list[Path]


@dataclass
class JudgeVerdict:
    asset_id: str
    score: int
    reason: str


class VisionJudge:
    """Gemini-based vision reranker."""

    def __init__(self, genai_client, model: str = "gemini-3-flash-preview"):
        self._client = genai_client
        self._model = model
        self.total_cost_usd = 0.0

    def rank(
        self,
        narration_excerpt: str,
        visual_queries: list[str],
        candidates: list[JudgeCandidate],
    ) -> list[JudgeVerdict]:
        if not candidates:
            return []
        from google.genai import types as gtypes

        parts = [gtypes.Part.from_text(text=json.dumps({
            "narration": narration_excerpt,
            "visual_queries": visual_queries,
            "candidates": [{"asset_id": c.asset_id, "n_keyframes": len(c.keyframe_paths)}
                           for c in candidates],
        }))]
        for c in candidates:
            for kf in c.keyframe_paths:
                parts.append(gtypes.Part.from_bytes(
                    data=kf.read_bytes(), mime_type="image/jpeg",
                ))

        resp = self._client.models.generate_content(
            model=self._model,
            contents=[gtypes.Content(role="user", parts=parts)],
            config=gtypes.GenerateContentConfig(
                system_instruction=JUDGE_SYSTEM_PROMPT,
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )

        usage = getattr(resp, "usage_metadata", None)
        if usage is not None:
            self.total_cost_usd += (
                getattr(usage, "prompt_token_count", 0) * INPUT_COST_PER_M
                + getattr(usage, "candidates_token_count", 0) * OUTPUT_COST_PER_M
            ) / 1_000_000

        data = json.loads(resp.text)
        verdicts = [
            JudgeVerdict(asset_id=str(v["asset_id"]), score=int(v["score"]), reason=str(v.get("reason", "")))
            for v in data.get("verdicts", [])
        ]
        verdicts.sort(key=lambda x: x.score, reverse=True)
        return verdicts
```

Run test. Expected: PASS.

- [ ] **Step 3: Add JSON-parse-failure test**

```python
def test_vision_judge_raises_on_bad_json():
    fake = MagicMock()
    fake.models.generate_content.return_value = _mk_response("not json")
    judge = VisionJudge(genai_client=fake)
    import pytest
    with pytest.raises(Exception):
        judge.rank("x", ["q"], [JudgeCandidate(asset_id="a", keyframe_paths=[])])
```

Run. Expected: PASS.

- [ ] **Step 4: Commit**

```bash
git add src/pipeline/vision_judge.py tests/pipeline/test_vision_judge.py
git commit -m "feat(vision-judge): Gemini reranker for per-shot top-K candidates"
```

---

## Task 7: Plug VisionJudge into per-shot selection

**Files:**
- Modify: `src/pipeline/asset_selector.py` — `_select_for_shot` calls judge over top-K
- Modify: `src/config.py` — `enable_vision_judge: bool`
- Modify: `src/ui/pipeline_runner.py` — construct judge and pass into selector
- Test: `tests/pipeline/test_asset_selector_per_shot.py` (extend)

- [ ] **Step 1: Add the config flag and selector arg**

In `src/config.py`:

```python
enable_vision_judge: bool = False
vision_judge_top_k: int = 12
```

In `AssetSelector.__init__`, accept `vision_judge=None` and store it. The judge is the `VisionJudge` instance from Task 6, or a duck-typed mock in tests. `vision_judge_top_k` becomes another constructor arg.

- [ ] **Step 2: Use the judge inside `_select_for_shot`**

After the existing `scored.sort(...)` line, add:

```python
if self._vision_judge is not None and len(scored) >= 2:
    top_k = scored[: self.vision_judge_top_k]
    candidates = []
    for (_, _), asset in top_k:
        kfs = keyframes_map.get(asset.id, [])[:2]  # up to 2 keyframes
        kf_paths = [Path(kf.frame_path) for kf in kfs if kf.frame_path]
        candidates.append(JudgeCandidate(asset_id=str(asset.id), keyframe_paths=kf_paths))
    verdicts = self._vision_judge.rank(
        narration_excerpt=shot.narration_excerpt,
        visual_queries=shot.visual_queries,
        candidates=candidates,
    )
    if verdicts:
        winner_id = verdicts[0].asset_id
        winner_asset = next((a for (_, _), a in top_k if str(a.id) == winner_id), None)
        if winner_asset is not None:
            anchor_ts = next(
                (at for (_, at), a in top_k if str(a.id) == winner_id), None
            )
            return winner_asset, verdicts[0].score / 100.0, 0.0, anchor_ts
```

(Add necessary imports: `from pathlib import Path`, `from src.pipeline.vision_judge import JudgeCandidate`.)

- [ ] **Step 3: Test with a fake judge**

Extend `tests/pipeline/test_asset_selector_per_shot.py`:

```python
def test_per_shot_uses_vision_judge_when_provided():
    # Build the same fixtures as test_select_uses_shot_plan_when_provided
    # but pass vision_judge=fake_judge that picks the second candidate.
    ...
    fake_judge = MagicMock()
    fake_judge.rank.return_value = [
        JudgeVerdict(asset_id=str(a2), score=90, reason=""),
        JudgeVerdict(asset_id=str(a1), score=40, reason=""),
    ]
    selector = AssetSelector(top_k_per_query=24, vision_judge=fake_judge, vision_judge_top_k=12)
    result = selector.select(...)
    assert result.segment_assets[0].assets[0].id == a2
```

Run. Expected: PASS.

- [ ] **Step 4: Wire into PipelineRunner**

In `pipeline_runner.py`, when `settings.enable_vision_judge` is True:

```python
from src.pipeline.vision_judge import VisionJudge
from google import genai
genai_client = genai.Client(api_key=settings.gemini_api_key)
vision_judge = VisionJudge(genai_client=genai_client)
selector = AssetSelector(..., vision_judge=vision_judge)
```

- [ ] **Step 5: Commit**

```bash
git add src/config.py src/pipeline/asset_selector.py src/ui/pipeline_runner.py \
        tests/pipeline/test_asset_selector_per_shot.py
git commit -m "feat(asset-selector): rerank per-shot top-K via VisionJudge"
```

---

## Task 8: Aligned-v1 eval harness variant

**Files:**
- Modify: `eval/alignment/runner.py`
- Modify: `scripts/eval_alignment.py`
- Modify: `eval/alignment/layer1_retrieval.py` — add `make_shot_plan_retrieval_fn`

The harness needs to run the new pipeline, label results as "aligned_v1", and write a separate report.

- [ ] **Step 1: Add a Layer 1 helper that uses the ShotPlanner queries**

In `eval/alignment/layer1_retrieval.py`:

```python
def make_shot_plan_retrieval_fn(
    database, embedding_service, shots_for_line: dict[int, list],  # line_index → list[Shot]
    limit: int = 24, tags: list[str] | None = None,
):
    def _call(query: str, line_index: int = -1) -> list[str]:
        shots = shots_for_line.get(line_index, [])
        if not shots:
            qe = embedding_service.embed_text(query)
            results = database.search_two_stage(qe, limit=limit, filters={"tags": tags} if tags else None)
            return [str(r.id) for r in results]
        # Union per-query top-K with round-robin merge
        per_q_results: list[list[str]] = []
        for shot in shots:
            for q in shot.visual_queries:
                qe = embedding_service.embed_text(q)
                rs = database.search_two_stage(qe, limit=limit, filters={"tags": tags} if tags else None)
                per_q_results.append([str(r.id) for r in rs])
        merged: list[str] = []; seen: set[str] = set()
        for i in range(limit):
            for lst in per_q_results:
                if i < len(lst) and lst[i] not in seen:
                    merged.append(lst[i]); seen.add(lst[i])
        return merged
    return _call
```

Note: this slightly extends the `RetrievalFn` signature with an optional `line_index` kwarg. Update `compute_retrieval_metrics` to pass `line_index=line.line_index` if the function accepts it (use `inspect.signature` to detect).

- [ ] **Step 2: Build `_build_aligned_v1_runner`**

In `scripts/eval_alignment.py`, add a new function that mirrors `_build_pipeline_runner` but enables both flags and runs `plan_shots` between voiceover and selection. It also returns the `ShotPlan` so the harness can report shot-level recall.

```python
def _build_aligned_v1_runner():
    from src.pipeline.brief_processor import CreativeBrief
    from src.ui.pipeline_runner import PipelineRunner
    from src.config import settings as s
    s.enable_shot_planner = True
    s.enable_vision_judge = True

    def _run(brief_dict):
        brief = CreativeBrief(**brief_dict)
        runner = PipelineRunner()
        try:
            processed = runner.process_brief(brief)
            voiceover_result = runner.generate_voiceover(...)  # same as baseline
            shot_plan = runner.plan_shots(processed, voiceover_result)
            selection = runner.select_assets(processed.segments, processed.style_config, shot_plan=shot_plan)
            render_result = runner.prepare_and_render(...)
        finally:
            runner.close()
        return {
            "output_path": render_result.output_path,
            "segment_timelines": ...,  # build from shot_plan + selection like baseline
            "shot_plan": shot_plan,
        }
    return _run
```

- [ ] **Step 3: Add `--variant` flag**

```python
parser.add_argument("--variant", choices=["baseline", "aligned_v1"], default="baseline")
```

In `main`, dispatch to `_build_aligned_v1_runner()` when variant is `aligned_v1`. Default `--out` becomes `reports/{variant}-{date}/`.

- [ ] **Step 4: Run it**

```bash
PYTHONPATH=. .venv/bin/python scripts/eval_alignment.py \
    --variant aligned_v1 --out reports/aligned-v1-2026-04-13
```

Capture: recall@12, Layer 2 overall/semantic/action/beat. Note shot-planner cost and judge cost from the runner.

- [ ] **Step 5: Commit**

```bash
git add eval/alignment/runner.py eval/alignment/layer1_retrieval.py \
        scripts/eval_alignment.py reports/aligned-v1-2026-04-13/
git commit -m "feat(eval): aligned_v1 variant runs ShotPlanner+VisionJudge end-to-end"
```

---

## Task 9: Phase 1 gate decision

**Files:**
- Create: `docs/superpowers/HANDOFF-alignment-phase1-results.md`

- [ ] **Step 1: Compare numbers**

| Metric | Baseline | aligned_v1 | Δ |
|---|---|---|---|
| recall@12 | 0.58 | ? | ? |
| Layer 2 overall | 74.0 | ? | ? |
| Layer 2 semantic | 76.1 | ? | ? |
| Layer 2 action | 63.9 | ? | ? |
| Layer 2 beat | 86.3 | ? | ? |
| ShotPlanner cost | — | $? | — |
| VisionJudge cost | — | $? | — |
| Wall-clock per ad | ? | ? | ? |

- [ ] **Step 2: Apply the gate**

**PASS** if recall@12 ≥ 0.85 AND Layer 2 overall ≥ 89. Write `HANDOFF-alignment-phase1-results.md` declaring Phase 1 done; outline Phase 2 (narration rewrite loop, UI badges, tiered mode toggle).

**PARTIAL** if one of the two passes. Write the handoff with a diagnosis of which step (ShotPlanner queries vs. VisionJudge ranking) is leaving signal on the floor and a one-task spike to address it.

**FAIL** if neither passes. Write the handoff with worst-cases analysis from `reports/aligned-v1-*/report.md` and a decision: (a) escalate to Approach 3 (temporal encoder) per the spec, or (b) revisit the labeled set for systematic labeling errors.

- [ ] **Step 3: Update memory**

Update `~/.claude/projects/.../memory/project_alignment_redesign.md` with Phase 1 result + next-step pointer to the new handoff.

- [ ] **Step 4: Commit**

```bash
git add docs/superpowers/HANDOFF-alignment-phase1-results.md
git commit -m "docs: phase 1 results + gate decision"
```

---

## Risks and gotchas the engineer should know

1. **Word timestamps vs. segment text drift.** `map_words_to_segments` falls back to a proportional split if word matching fails. The ShotPlanner LLM gets these timestamps verbatim, so a fallback split → bad shot boundaries → empty narration excerpts. Log the fallback path loudly when it triggers.
2. **Keyframe paths may be missing.** `KeyframeRecord.frame_path` can be None. The judge tolerates empty `keyframe_paths` (skips the candidate's images), but a shot whose entire top-K has no keyframes effectively bypasses reranking. Detect and log.
3. **Gemini 3 Flash Preview is noisy.** It still returns occasional 503s. The existing `vision_client.py` retry loop is reusable — pull it into `vision_judge.py` if you see flakes.
4. **Gemini cost.** A 30s ad with 4 segments × ~5 shots × 12 candidates × 1 image each ≈ 240 image-tokens per call × ~20 judge calls. Estimate ahead of running. Budget cap: $0.50 per ad in this phase.
5. **`enable_shot_planner` defaults to False.** Don't forget to flip it in the aligned-v1 runner OR the harness will silently run the baseline path.
6. **Existing tests for `_fill_with_cut_rhythm` still need to pass.** The new path is additive; cut-rhythm without a `ShotPlan` is unchanged.
7. **The 12-line labeled set was hand-labeled against a 53-clip pool.** If shot-level retrieval explodes the pool by re-querying with motion-aware terms, some "acceptable" labels may be too narrow. If recall@12 plateaus around 0.7 without obvious cause, re-label 3 worst lines and re-measure before declaring failure.
8. **DB state.** The 5 `/app/...` paths were patched in-place last session. If a fresh ingest re-introduces them, re-run `docker exec creative_pipeline-db-1 psql -c "UPDATE assets SET file_path = REPLACE(file_path, '/app/', '') WHERE file_path LIKE '/app/%'"`.
