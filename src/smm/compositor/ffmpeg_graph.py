"""Compositor: Brief + matted speaker + overlay PNGs → final reel.

The filter graph is a single ffmpeg `filter_complex` pass. Brief-driven —
state specs come from the Brief's segments + SRT cues, replacing the
hardcoded SEGMENTS in scripts/build_color_combos_ffmpeg.py.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from smm.brief import Brief
from smm.heygen.srt import SrtCue, cue_range_to_seconds
from smm.overlays.compose_state import StateSpec


def brief_to_state_specs(brief: Brief, srt_cues: list[SrtCue]) -> list[StateSpec]:
    """Brief.segments + SRT cues → flat list of StateSpec (halfA, halfB, ..., outro)."""
    specs: list[StateSpec] = []
    for seg in brief.segments:
        s, e = cue_range_to_seconds(seg.cue_range, srt_cues)
        mid = (s + e) / 2
        specs.append(StateSpec(
            kind="halfA", start_s=s, end_s=mid,
            base=seg.base, contrast=seg.halves[0].contrast,
            adj=seg.halves[0].adj,
        ))
        specs.append(StateSpec(
            kind="halfB", start_s=mid, end_s=e,
            base=seg.base, contrast=seg.halves[1].contrast,
            adj=seg.halves[1].adj,
        ))
    if brief.outro is not None:
        s, e = cue_range_to_seconds(brief.outro.cue_range, srt_cues)
        specs.append(StateSpec(
            kind="outro", start_s=s, end_s=e,
            base=None, contrast=None, adj=None,
        ))
    return specs


def build_filter_complex(
    state_specs: list[StateSpec],
    *,
    transition_s: float = 0.4,
    blur_sigma: float = 24,
    fps: int = 25,
) -> str:
    """Pure: state specs → filter_complex string. Snapshot-tested."""
    if not state_specs:
        raise ValueError("state_specs is empty; nothing to compose")
    half = transition_s / 2
    n = len(state_specs)
    filters: list[str] = [
        f"[0:v]gblur=sigma={blur_sigma},fps={fps},format=yuva420p[bg]"
    ]

    def _slot(st: StateSpec) -> tuple[float, float, float]:
        start_vis = max(0.0, st.start_s - half)
        end_vis = st.end_s + half
        return start_vis, end_vis, end_vis - start_vis

    # Back-overlay PNGs: inputs 2..2+N-1
    for i, st in enumerate(state_specs):
        in_idx = 2 + i
        start_vis, _, dur = _slot(st)
        fade_in = "" if st.start_s <= 0.001 else \
            f"fade=t=in:st=0:d={transition_s}:alpha=1,"
        fade_out = f"fade=t=out:st={dur - transition_s:.3f}:d={transition_s}:alpha=1"
        filters.append(
            f"[{in_idx}:v]format=rgba,{fade_in}{fade_out},"
            f"setpts=PTS+{start_vis:.3f}/TB[b{i}]"
        )

    # Front-overlay PNGs: inputs 2+N..2+2N-1
    for i, st in enumerate(state_specs):
        in_idx = 2 + n + i
        start_vis, _, dur = _slot(st)
        fade_in = "" if st.start_s <= 0.001 else \
            f"fade=t=in:st=0:d={transition_s}:alpha=1,"
        fade_out = f"fade=t=out:st={dur - transition_s:.3f}:d={transition_s}:alpha=1"
        filters.append(
            f"[{in_idx}:v]format=rgba,{fade_in}{fade_out},"
            f"setpts=PTS+{start_vis:.3f}/TB[f{i}]"
        )

    # Chain back overlays onto bg
    cur = "bg"
    for i, st in enumerate(state_specs):
        nxt = f"vb{i}"
        en_start, en_end, _ = _slot(st)
        filters.append(
            f"[{cur}][b{i}]overlay="
            f"enable='between(t,{en_start:.3f},{en_end:.3f})':format=auto[{nxt}]"
        )
        cur = nxt

    # Speaker on top of cards
    filters.append(f"[{cur}][1:v]overlay=format=auto[withSpk]")
    cur = "withSpk"

    # Front overlays on top of speaker
    for i, st in enumerate(state_specs):
        nxt = f"vf{i}" if i < n - 1 else "vout"
        en_start, en_end, _ = _slot(st)
        filters.append(
            f"[{cur}][f{i}]overlay="
            f"enable='between(t,{en_start:.3f},{en_end:.3f})':format=auto[{nxt}]"
        )
        cur = nxt

    return ";".join(filters)


def compose(
    *,
    brief: Brief,
    srt_cues: list[SrtCue],
    matted_speaker: Path,
    back_overlays: list[Path],
    front_overlays: list[Path],
    out: Path,
    transition_s: float = 0.4,
    blur_sigma: float = 24,
    fps: int = 25,
) -> Path:
    """Run the ffmpeg compositor for a Brief + pre-rendered overlay PNGs.

    `back_overlays[i]` and `front_overlays[i]` correspond to state i in
    `brief_to_state_specs(brief, srt_cues)`.
    """
    state_specs = brief_to_state_specs(brief, srt_cues)
    if len(back_overlays) != len(state_specs) or len(front_overlays) != len(state_specs):
        raise ValueError(
            f"overlay count mismatch: {len(state_specs)} states vs "
            f"{len(back_overlays)} back / {len(front_overlays)} front"
        )

    inputs: list[str] = ["-i", brief.source.artifacts.video_path,
                         "-i", str(matted_speaker)]
    half = transition_s / 2
    for st, p in zip(state_specs, back_overlays):
        dur = (st.end_s + half) - max(0.0, st.start_s - half)
        inputs += ["-loop", "1", "-t", f"{dur:.3f}", "-i", str(p)]
    for st, p in zip(state_specs, front_overlays):
        dur = (st.end_s + half) - max(0.0, st.start_s - half)
        inputs += ["-loop", "1", "-t", f"{dur:.3f}", "-i", str(p)]

    fc = build_filter_complex(state_specs, transition_s=transition_s,
                              blur_sigma=blur_sigma, fps=fps)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-stats",
        *inputs,
        "-filter_complex", fc,
        "-map", "[vout]", "-map", "0:a:0",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        str(out),
    ]
    subprocess.run(cmd, check=True)
    return out
