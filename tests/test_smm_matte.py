import os
from pathlib import Path

import pytest

from smm.source_prep.matte import matte_speaker, MatteError


@pytest.mark.skipif(
    os.environ.get("RUN_RVM") != "1",
    reason="set RUN_RVM=1 to run RVM smoke test (downloads torch.hub model)",
)
def test_matte_speaker_smoke(tmp_path):
    src = Path("assets/full_sample.mp4")
    if not src.exists():
        pytest.skip(f"{src} missing — cannot smoke test matter")
    out = tmp_path / "matted.mov"
    matte_speaker(src=src, out=out, force=True)
    assert out.exists()
    assert out.stat().st_size > 1_000_000   # non-trivial output


def test_matte_speaker_skips_when_cached(tmp_path):
    """If out exists and force=False, returns immediately without touching torch."""
    out = tmp_path / "fake_matted.mov"
    out.write_bytes(b"x" * 100)
    # Should not raise even though no source / no torch — cache hit short-circuits.
    matte_speaker(src=Path("/nonexistent.mp4"), out=out, force=False)
    assert out.read_bytes() == b"x" * 100


def test_matte_speaker_missing_source_raises(tmp_path):
    out = tmp_path / "missing.mov"
    with pytest.raises(MatteError):
        matte_speaker(src=Path("/nonexistent.mp4"), out=out, force=True)
