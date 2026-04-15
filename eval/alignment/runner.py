"""Harness runner for Phase 0 — glues layers 1, 2, and 4 into a single baseline run."""
from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import yaml

from eval.alignment.layer1_retrieval import (
    compute_retrieval_metrics,
    make_live_retrieval_fn,
)
from eval.alignment.layer2_grader import LineOnScreen, grade_ad
from eval.alignment.layer4_reference import build_reference_comparison
from eval.alignment.types import LabeledLine
from eval.alignment.vision_client import VisionClient

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _split_narration_into_lines(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text.strip()) if p.strip()]
    return parts or [text.strip()]


def build_line_on_screen_timeline(
    narration: str,
    segment_start_sec: float,
    segment_end_sec: float,
    clip_intervals: list[tuple[float, float, str]],
    starting_line_index: int,
) -> list[LineOnScreen]:
    """Split narration into sentences and map each sentence's midpoint to a clip."""
    lines = _split_narration_into_lines(narration)
    if not lines:
        return []

    seg_duration = segment_end_sec - segment_start_sec
    if seg_duration <= 0:
        raise ValueError("segment_end_sec must be > segment_start_sec")

    total_chars = sum(len(l) for l in lines) or 1
    cursor = segment_start_sec
    out: list[LineOnScreen] = []
    for i, line_text in enumerate(lines):
        frac = len(line_text) / total_chars
        line_dur = seg_duration * frac
        midpoint = cursor + line_dur / 2
        cursor += line_dur

        on_screen: str | None = None
        for start, end, asset_id in clip_intervals:
            if start <= midpoint < end:
                on_screen = asset_id
                break
        if on_screen is None and clip_intervals:
            on_screen = clip_intervals[-1][2]

        out.append(LineOnScreen(
            line_index=starting_line_index + i,
            narration=line_text,
            timestamp_sec=midpoint,
            on_screen_asset_id=on_screen,
        ))
    return out


def _load_labeled_set(path: Path) -> list[LabeledLine]:
    data = yaml.safe_load(path.read_text())
    return [LabeledLine(**entry) for entry in data["labeled_lines"]]


def run_baseline(
    brief_path: Path,
    labeled_set_path: Path,
    reference_path: Path,
    out_dir: Path,
    *,
    database,
    embedding_service,
    pipeline_runner,
    vision_client: VisionClient,
    skip_layer2: bool = False,
    variant_label: str = "baseline",
    retrieval_fn_factory=None,
) -> dict:
    """Execute Phase 0 baseline: Layer 1 + generate ad + Layer 2 + Layer 4.

    ``variant_label`` tags the report header and layer4 side-by-side naming.
    ``retrieval_fn_factory`` is an optional callable that takes (database,
    embedding_service, pipeline_result, tags) and returns a RetrievalFn.
    When None, the default live retrieval function is used.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.utcnow().isoformat(timespec="seconds")

    labeled = _load_labeled_set(labeled_set_path)
    brief_dict_for_tags = yaml.safe_load(Path(brief_path).read_text())
    retrieval_tags = brief_dict_for_tags.get("tags") or None

    # Generate the ad first so shot_plan is available for Layer 1 (aligned_v1).
    brief_dict = yaml.safe_load(Path(brief_path).read_text())
    pipeline_result = pipeline_runner(brief_dict)
    output_path = Path(pipeline_result["output_path"])

    # Layer 1 — build retrieval fn (may use shot_plan from pipeline_result).
    if retrieval_fn_factory is not None:
        retrieval_fn = retrieval_fn_factory(
            database=database,
            embedding_service=embedding_service,
            pipeline_result=pipeline_result,
            tags=retrieval_tags,
        )
    else:
        retrieval_fn = make_live_retrieval_fn(
            database, embedding_service, limit=24, tags=retrieval_tags,
        )
    retrieval_metrics = compute_retrieval_metrics(labeled, retrieval_fn)
    logger.info(
        "Layer 1 (smoke test, informational): recall@1=%.2f recall@5=%.2f recall@12=%.2f",
        retrieval_metrics.recall_at_1,
        retrieval_metrics.recall_at_5,
        retrieval_metrics.recall_at_12,
    )
    # Layer 1 is a smoke test, not a gate: the hand-labeled set has one
    # "correct" clip per line while many library clips are editorially
    # acceptable, so a capable judge routinely picks valid-but-unlabeled
    # clips and recall drops. Only a fully-zero recall signals a real
    # retrieval failure (e.g. NaN embeddings, empty candidate pool).
    if retrieval_metrics.recall_at_12 == 0.0 and retrieval_metrics.n_lines > 0:
        logger.error(
            "Layer 1 smoke test failed: recall@12=0.0 across %d lines — "
            "retriever is returning no labeled clips at all. Check embeddings "
            "and candidate pool.",
            retrieval_metrics.n_lines,
        )

    # Timeline
    timeline: list[LineOnScreen] = []
    cursor_line_idx = 0
    for seg in pipeline_result["segment_timelines"]:
        seg_lines = build_line_on_screen_timeline(
            narration=seg["narration_text"],
            segment_start_sec=seg["start_sec"],
            segment_end_sec=seg["end_sec"],
            clip_intervals=seg["clip_intervals"],
            starting_line_index=cursor_line_idx,
        )
        timeline.extend(seg_lines)
        cursor_line_idx += len(seg_lines)

    # Layer 2
    alignment_report = None
    if not skip_layer2:
        alignment_report = grade_ad(
            output_path=output_path,
            lines=timeline,
            vision_client=vision_client,
            variant_name=variant_label,
            frame_dir=out_dir / "frames",
        )
        logger.info(
            "Layer 2: overall=%.1f semantic=%.1f action=%.1f beat=%.1f",
            alignment_report.overall,
            alignment_report.semantic_avg,
            alignment_report.action_avg,
            alignment_report.beat_avg,
        )
    else:
        logger.info("Layer 2: skipped")

    # Layer 4
    comparison = build_reference_comparison(
        generated=output_path,
        reference=reference_path,
        out_dir=out_dir / "reference_comparison",
        variant_name=variant_label,
    )

    # Collect cost breakdown from pipeline result (backward-compat: fall back to $0.00)
    _zero_cost = {
        "shot_planner_usd": 0.0,
        "vision_judge_usd": 0.0,
        "narration_rewriter_usd": 0.0,
        "total_usd": 0.0,
    }
    cost_breakdown: dict = pipeline_result.get("cost_breakdown") or _zero_cost

    report_json: dict = {
        "timestamp": timestamp,
        "variant": variant_label,
        "retrieval_metrics": asdict(retrieval_metrics),
        "reference_comparison": {
            "side_by_side": str(comparison["side_by_side"]),
            "markdown": str(comparison["markdown"]),
        },
        "cost_breakdown": cost_breakdown,
    }
    if alignment_report is not None:
        report_json["alignment_report"] = {
            **asdict(alignment_report),
            "per_line": [asdict(g) for g in alignment_report.per_line],
        }
    (out_dir / "report.json").write_text(json.dumps(report_json, indent=2))

    md_parts = [
        f"# {variant_label} alignment report\n\nTimestamp: {timestamp}\n",
        "## Layer 1 — retrieval smoke test (informational)\n",
        "_Labeled set has one correct clip per line; judge often picks valid-but-unlabeled clips, so low recall does not mean retrieval is broken. Use L2/L4 for quality._\n",
        f"- recall@1: {retrieval_metrics.recall_at_1:.2f}",
        f"- recall@5: {retrieval_metrics.recall_at_5:.2f}",
        f"- recall@12: {retrieval_metrics.recall_at_12:.2f}",
        f"- n_lines: {retrieval_metrics.n_lines}\n",
    ]
    if alignment_report is not None:
        md_parts += [
            "## Layer 2 — vision grader\n",
            f"- overall: {alignment_report.overall:.1f}",
            f"- semantic: {alignment_report.semantic_avg:.1f}",
            f"- action: {alignment_report.action_avg:.1f}",
            f"- beat: {alignment_report.beat_avg:.1f}\n",
            "### Worst moments\n",
        ]
        md_parts += [f"- {t:.1f}s — {r}" for t, r in alignment_report.worst_moments]
        md_parts.append("")
    else:
        md_parts += ["## Layer 2 — skipped\n"]
    md_parts += [
        "## Layer 4 — reference comparison\n",
        f"- side-by-side: `{comparison['side_by_side']}`",
        f"- human markdown: `{comparison['markdown']}`",
        "",
        "## Cost breakdown\n",
        f"- ShotPlanner: ${cost_breakdown['shot_planner_usd']:.4f}",
        f"- VisionJudge: ${cost_breakdown['vision_judge_usd']:.4f}",
        f"- NarrationRewriter: ${cost_breakdown['narration_rewriter_usd']:.4f}",
        f"- **Total**: ${cost_breakdown['total_usd']:.4f}",
    ]
    (out_dir / "report.md").write_text("\n".join(md_parts) + "\n")
    return report_json
