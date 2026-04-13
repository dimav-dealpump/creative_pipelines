"""Sanity check that the labeled set YAML loads and has the expected shape."""
from pathlib import Path

import yaml

from eval.alignment.types import LabeledLine

LABELED_SET_PATH = Path("eval/alignment/labeled_set.yaml")


def _load_labeled_set() -> list[LabeledLine]:
    data = yaml.safe_load(LABELED_SET_PATH.read_text())
    return [LabeledLine(**entry) for entry in data["labeled_lines"]]


def test_labeled_set_has_at_least_ten_lines():
    lines = _load_labeled_set()
    assert len(lines) >= 10, f"expected >=10 lines, got {len(lines)}"


def test_every_line_has_at_least_two_acceptable_assets():
    lines = _load_labeled_set()
    for line in lines:
        assert len(line.acceptable_asset_ids) >= 2, (
            f"line {line.line_index} has <2 acceptable assets"
        )


def test_line_indices_are_sequential():
    lines = _load_labeled_set()
    for i, line in enumerate(lines):
        assert line.line_index == i, (
            f"expected line_index {i}, got {line.line_index}"
        )
