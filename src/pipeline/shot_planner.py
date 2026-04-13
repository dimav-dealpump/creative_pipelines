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
