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
) -> dict:
    """Execute Phase 0 baseline: Layer 1 + generate ad + Layer 2 + Layer 4."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.utcnow().isoformat(timespec="seconds")

    # Layer 1
    labeled = _load_labeled_set(labeled_set_path)
    retrieval_fn = make_live_retrieval_fn(database, embedding_service, limit=12)
    retrieval_metrics = compute_retrieval_metrics(labeled, retrieval_fn)
    logger.info(
        "Layer 1: recall@1=%.2f recall@5=%.2f recall@12=%.2f",
        retrieval_metrics.recall_at_1,
        retrieval_metrics.recall_at_5,
        retrieval_metrics.recall_at_12,
    )

    # Generate baseline ad
    brief_dict = yaml.safe_load(Path(brief_path).read_text())
    pipeline_result = pipeline_runner(brief_dict)
    output_path = Path(pipeline_result["output_path"])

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
    alignment_report = grade_ad(
        output_path=output_path,
        lines=timeline,
        vision_client=vision_client,
        variant_name="baseline",
        frame_dir=out_dir / "frames",
    )
    logger.info(
        "Layer 2: overall=%.1f semantic=%.1f action=%.1f beat=%.1f",
        alignment_report.overall,
        alignment_report.semantic_avg,
        alignment_report.action_avg,
        alignment_report.beat_avg,
    )

    # Layer 4
    comparison = build_reference_comparison(
        generated=output_path,
        reference=reference_path,
        out_dir=out_dir / "reference_comparison",
        variant_name="baseline",
    )

    report_json = {
        "timestamp": timestamp,
        "variant": "baseline",
        "retrieval_metrics": asdict(retrieval_metrics),
        "alignment_report": {
            **asdict(alignment_report),
            "per_line": [asdict(g) for g in alignment_report.per_line],
        },
        "reference_comparison": {
            "side_by_side": str(comparison["side_by_side"]),
            "markdown": str(comparison["markdown"]),
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report_json, indent=2))

    (out_dir / "report.md").write_text(
        f"# Baseline alignment report\n\n"
        f"Timestamp: {timestamp}\n\n"
        f"## Layer 1 — retrieval recall\n\n"
        f"- recall@1: {retrieval_metrics.recall_at_1:.2f}\n"
        f"- recall@5: {retrieval_metrics.recall_at_5:.2f}\n"
        f"- recall@12: {retrieval_metrics.recall_at_12:.2f}\n"
        f"- n_lines: {retrieval_metrics.n_lines}\n\n"
        f"## Layer 2 — vision grader\n\n"
        f"- overall: {alignment_report.overall:.1f}\n"
        f"- semantic: {alignment_report.semantic_avg:.1f}\n"
        f"- action: {alignment_report.action_avg:.1f}\n"
        f"- beat: {alignment_report.beat_avg:.1f}\n\n"
        f"### Worst moments\n\n"
        + "\n".join(f"- {t:.1f}s — {r}" for t, r in alignment_report.worst_moments)
        + f"\n\n## Layer 4 — reference comparison\n\n"
        f"- side-by-side: `{comparison['side_by_side']}`\n"
        f"- human markdown: `{comparison['markdown']}`\n"
    )
    return report_json
