"""End-to-end smoke test: render the fixture brief and check the output mp4
has the expected duration + dimensions.

Slow: triggers RVM matter unless the cached MOV exists. Gated by RUN_SMOKE=1.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

requires_smoke = pytest.mark.skipif(
    os.environ.get("RUN_SMOKE") != "1",
    reason="set RUN_SMOKE=1 to run end-to-end render smoke test",
)
requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)


@requires_smoke
@requires_ffmpeg
def test_render_smoke(tmp_path):
    src = Path("assets/full_sample.mp4")
    if not src.exists():
        pytest.skip(f"{src} missing")

    # Use the fixture brief but override out path
    brief = Path("tests/fixtures/smm/sample_brief.yaml")
    out = tmp_path / "smoke.mp4"

    # Project quirk: the source layout requires PYTHONPATH=src for the CLI.
    project_root = Path(__file__).resolve().parent.parent.parent
    env = {**os.environ, "PYTHONPATH": str(project_root / "src")}

    r = subprocess.run(
        ["python", "-m", "smm", "render", str(brief), "-o", str(out)],
        capture_output=True, text=True, env=env, cwd=str(project_root),
    )
    assert r.returncode == 0, f"render failed: {r.stderr}"
    assert out.exists()

    # ffprobe sanity: 1080x1920, ~5+ seconds (fixture brief covers cues 1-2 of full_sample.srt)
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", str(out),
    ]))
    video_stream = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert video_stream["width"] == 1080
    assert video_stream["height"] == 1920
    duration = float(info["format"]["duration"])
    assert duration > 4.0   # at least the first two cues
