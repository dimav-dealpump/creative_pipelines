"""Layer 4 — reference comparison against Amazon UGC reference."""
from __future__ import annotations

import subprocess
from pathlib import Path


def build_reference_comparison(
    generated: Path,
    reference: Path,
    out_dir: Path,
    variant_name: str,
) -> dict[str, Path]:
    """Produce a side-by-side mp4 and a markdown stub for human judgment."""
    out_dir.mkdir(parents=True, exist_ok=True)
    side_by_side = out_dir / f"{variant_name}_vs_reference.mp4"

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(generated),
            "-i", str(reference),
            "-filter_complex",
            "[0:v]scale=540:960,setsar=1[a];"
            "[1:v]scale=540:960,setsar=1[b];"
            "[a][b]hstack=inputs=2[v]",
            "-map", "[v]",
            "-map", "0:a?",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest",
            str(side_by_side),
        ],
        check=True, capture_output=True,
    )

    markdown = out_dir / f"{variant_name}_vs_reference.md"
    markdown.write_text(
        f"# Reference comparison — {variant_name}\n\n"
        f"- Generated: `{generated}`\n"
        f"- Reference: `{reference}`\n"
        f"- Side-by-side: `{side_by_side.name}`\n\n"
        "## Human review\n\n"
        "- Same league? ( ) yes / ( ) no\n"
        "- Semantic alignment (A > B / tie / B > A):\n"
        "- Motion/action (A > B / tie / B > A):\n"
        "- Beat/timing (A > B / tie / B > A):\n\n"
        "### Notes\n\n"
    )
    return {"side_by_side": side_by_side, "markdown": markdown}
