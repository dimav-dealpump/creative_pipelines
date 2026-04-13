"""Tests for Layer 4 reference comparison helper."""
import subprocess
from pathlib import Path

import pytest

from eval.alignment.layer4_reference import build_reference_comparison


@pytest.fixture
def fake_ad(tmp_path) -> Path:
    out = tmp_path / "ad.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=blue:s=128x256:d=2",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)],
        check=True, capture_output=True,
    )
    return out


@pytest.fixture
def fake_reference(tmp_path) -> Path:
    out = tmp_path / "reference.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=red:s=128x256:d=2",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)],
        check=True, capture_output=True,
    )
    return out


def test_builds_side_by_side_and_markdown(fake_ad, fake_reference, tmp_path):
    out_dir = tmp_path / "comparison"
    result = build_reference_comparison(
        generated=fake_ad,
        reference=fake_reference,
        out_dir=out_dir,
        variant_name="baseline",
    )
    assert result["side_by_side"].exists()
    assert result["side_by_side"].suffix == ".mp4"
    assert result["markdown"].exists()
    content = result["markdown"].read_text()
    assert "baseline" in content
    assert "Same league?" in content
