"""Tests for Layer 1 retrieval recall computation."""
from eval.alignment.layer1_retrieval import compute_retrieval_metrics
from eval.alignment.types import LabeledLine


def _fake_retrieval(fixture: dict[str, list[int]]):
    """Return a callable that looks up retrieval results from a fixture."""
    def _call(query: str) -> list[int]:
        return fixture.get(query, [])
    return _call


class TestComputeRetrievalMetrics:
    def test_perfect_recall(self):
        labeled = [
            LabeledLine(0, "phone in hand", [1, 2]),
            LabeledLine(1, "unboxing",       [3]),
        ]
        retrieval = _fake_retrieval({
            "phone in hand": [1, 99, 98, 97, 96, 95, 94, 93, 92, 91, 90, 89],
            "unboxing":      [3, 88, 87, 86, 85, 84, 83, 82, 81, 80, 79, 78],
        })
        m = compute_retrieval_metrics(labeled, retrieval, k_list=(1, 5, 12))
        assert m.recall_at_1 == 1.0
        assert m.recall_at_5 == 1.0
        assert m.recall_at_12 == 1.0
        assert m.n_lines == 2

    def test_partial_recall(self):
        labeled = [
            LabeledLine(0, "a", [1]),
            LabeledLine(1, "b", [2]),
            LabeledLine(2, "c", [3]),
        ]
        retrieval = _fake_retrieval({
            "a": [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],   # hit at rank 1
            "b": [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0],   # hit at rank 5
            "c": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],   # miss
        })
        m = compute_retrieval_metrics(labeled, retrieval, k_list=(1, 5, 12))
        assert m.recall_at_1 == 1 / 3
        assert m.recall_at_5 == 2 / 3
        assert m.recall_at_12 == 2 / 3

    def test_per_line_hits_record_first_hit_rank(self):
        labeled = [
            LabeledLine(0, "a", [7, 8]),
            LabeledLine(1, "b", [9]),
        ]
        retrieval = _fake_retrieval({
            "a": [0, 0, 8, 7, 0, 0, 0, 0, 0, 0, 0, 0],   # 8 appears at rank 3
            "b": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],   # miss
        })
        m = compute_retrieval_metrics(labeled, retrieval, k_list=(1, 5, 12))
        assert m.per_line_hits[0] == 3   # first hit rank (1-indexed)
        assert m.per_line_hits[1] == 0   # 0 means miss
