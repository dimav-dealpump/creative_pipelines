"""Dataclasses used across the alignment eval harness."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class LabeledLine:
    """A single narration line from the Amazon UGC brief with ground-truth clips."""
    line_index: int
    narration: str
    acceptable_asset_ids: list[str]  # UUIDs (AssetRecord.id is uuid.UUID)
    notes: str = ""


@dataclass
class RetrievalMetrics:
    """Aggregate recall metrics over a labeled set."""
    recall_at_1: float
    recall_at_5: float
    recall_at_12: float
    per_line_hits: dict[int, int]  # line_index -> rank of first hit (0 if none in top-12)
    n_lines: int


@dataclass
class LineGrade:
    """Per-line grade from the Layer 2 vision grader."""
    line_index: int
    narration: str
    on_screen_asset_id: str | None
    timestamp_sec: float
    semantic_score: int  # 0..100
    action_score: int    # 0..100
    beat_score: int      # 0..100
    overall: int         # 0..100, weighted per rubric
    reasoning: str


@dataclass
class AlignmentReport:
    """Full alignment report from Layer 2 over a finished ad."""
    per_line: list[LineGrade]
    overall: float
    semantic_avg: float
    action_avg: float
    beat_avg: float
    worst_moments: list[tuple[float, str]]  # (timestamp_sec, reason)
    variant_name: str
    output_path: str
    metadata: dict = field(default_factory=dict)
