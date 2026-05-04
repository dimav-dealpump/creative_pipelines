"""Real-API smoke for smm.heygen.client.render(). Opt-in via RUN_EXTERNAL=1.

Costs HeyGen credits — keep the script ~1 s. Requires:
  HEYGEN_API_KEY in env or PROJECT_ROOT/.env
  HEYGEN_TEST_AVATAR_ID, HEYGEN_TEST_VOICE_ID env vars (your dev avatar/voice)

Runs through the same code path as production, against the real endpoint.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

requires_external = pytest.mark.skipif(
    os.environ.get("RUN_EXTERNAL") != "1",
    reason="set RUN_EXTERNAL=1 to run real-API smoke test",
)
requires_ffprobe = pytest.mark.skipif(
    shutil.which("ffprobe") is None,
    reason="ffprobe not installed",
)


@requires_external
@requires_ffprobe
def test_render_short_script(tmp_path):
    avatar_id = os.environ.get("HEYGEN_TEST_AVATAR_ID")
    voice_id = os.environ.get("HEYGEN_TEST_VOICE_ID")
    if not avatar_id or not voice_id:
        pytest.skip("set HEYGEN_TEST_AVATAR_ID and HEYGEN_TEST_VOICE_ID")

    from smm.heygen import HeygenArtifacts, render
    from smm.heygen.srt import parse_srt

    out_dir = tmp_path / "real-smoke"
    art = render(
        script="One two three.",
        avatar_id=avatar_id,
        voice_id=voice_id,
        out_dir=out_dir,
    )

    assert isinstance(art, HeygenArtifacts)
    assert art.video_path == out_dir / "source.mp4"
    assert art.srt_path == out_dir / "source.srt"
    assert art.video_path.is_file() and art.video_path.stat().st_size > 1000
    assert art.srt_path.is_file() and art.srt_path.stat().st_size > 0
    assert 0.5 <= art.duration_s <= 30.0
    cues = parse_srt(art.srt_path)
    assert len(cues) >= 1
