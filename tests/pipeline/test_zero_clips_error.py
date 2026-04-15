"""ZeroClipsError carries segment_id and is a ValueError subclass."""
from __future__ import annotations
import pytest
from src.pipeline.asset_selector import ZeroClipsError


class TestZeroClipsError:
    def test_is_value_error_subclass(self):
        err = ZeroClipsError(segment_id="abc-123", segment_text="Show the product")
        assert isinstance(err, ValueError)

    def test_segment_id_attribute(self):
        err = ZeroClipsError(segment_id="seg-007", segment_text="x")
        assert err.segment_id == "seg-007"

    def test_message_contains_text_preview(self):
        err = ZeroClipsError(segment_id="x", segment_text="A" * 50)
        assert "A" * 40 in str(err)
        assert "A" * 41 not in str(err)  # truncated at 40

    def test_caught_by_value_error_handler(self):
        with pytest.raises(ValueError):
            raise ZeroClipsError("s", "t")
