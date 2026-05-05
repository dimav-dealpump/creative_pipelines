"""Compositor: Brief + matted speaker + overlay PNGs → final reel.

The filter graph is a single ffmpeg `filter_complex` pass. Brief-driven —
state specs come from the Brief's segments + SRT cues, replacing the
hardcoded SEGMENTS in scripts/build_color_combos_ffmpeg.py.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from smm.brief import Brief
from smm.compositor import sfx as _sfx_module
from smm.heygen.srt import SrtCue, cue_range_to_seconds
from smm.overlays.compose_state import StateSpec
from smm.paths import SFX_DIR


class CompositorError(RuntimeError):
    """Raised by compose() on configuration / library failures."""


@dataclass(frozen=True)
class FilterInputs:
    """Maps ffmpeg `-i` positions to filter-graph stream tags.

    All indices are 0-based ffmpeg input positions, matching the order
    the corresponding `-i` flags appear in the argv produced by
    `build_compose_argv`.
    """
    bg_idx: int                    # clean source video (used for blurred bg + audio)
    speaker_idx: int               # matted speaker MOV (RGBA)
    back_idxs: tuple[int, ...]     # back-overlay PNGs, one per state
    front_idxs: tuple[int, ...]    # front-overlay PNGs, one per state
    sfx_idxs: tuple[int, ...] = ()  # whoosh samples, one per state-boundary; empty = SFX off

    def __post_init__(self) -> None:
        # All indices must be non-negative ints
        all_idxs = (
            self.bg_idx, self.speaker_idx,
            *self.back_idxs, *self.front_idxs, *self.sfx_idxs,
        )
        for idx in all_idxs:
            if not isinstance(idx, int) or isinstance(idx, bool):
                raise TypeError(
                    f"FilterInputs indices must be int (not bool); got {idx!r}"
                )
            if idx < 0:
                raise ValueError(
                    f"FilterInputs indices must be non-negative; got {idx}"
                )
        # No duplicates — every -i position is consumed by exactly one stream tag
        if len(set(all_idxs)) != len(all_idxs):
            raise ValueError(
                f"FilterInputs contains duplicate input indices: {all_idxs!r}"
            )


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
    inputs: FilterInputs,
    *,
    transition_s: float = 0.4,
    blur_sigma: float = 24,
    fps: int = 25,
    sfx_volume_db: float = -10.0,
) -> str:
    """Pure: state specs + input-index map → filter_complex string. Snapshot-tested."""
    if not state_specs:
        raise ValueError("state_specs is empty; nothing to compose")
    if len(inputs.back_idxs) != len(state_specs) or len(inputs.front_idxs) != len(state_specs):
        raise ValueError(
            f"input-index map mismatch: {len(state_specs)} states vs "
            f"{len(inputs.back_idxs)} back / {len(inputs.front_idxs)} front"
        )
    half = transition_s / 2
    n = len(state_specs)
    if inputs.sfx_idxs and len(inputs.sfx_idxs) != n - 1:
        raise ValueError(
            f"sfx_idxs count mismatch: {n} states expects "
            f"{n - 1} boundaries; got {len(inputs.sfx_idxs)}"
        )
    filters: list[str] = [
        f"[{inputs.bg_idx}:v]gblur=sigma={blur_sigma},fps={fps},format=yuva420p[bg]"
    ]

    def _slot(st: StateSpec) -> tuple[float, float, float]:
        start_vis = max(0.0, st.start_s - half)
        end_vis = st.end_s + half
        return start_vis, end_vis, end_vis - start_vis

    # Back-overlay PNGs
    for i, st in enumerate(state_specs):
        in_idx = inputs.back_idxs[i]
        start_vis, _, dur = _slot(st)
        fade_in = "" if st.start_s <= 0.001 else \
            f"fade=t=in:st=0:d={transition_s}:alpha=1,"
        fade_out = f"fade=t=out:st={dur - transition_s:.3f}:d={transition_s}:alpha=1"
        filters.append(
            f"[{in_idx}:v]format=rgba,{fade_in}{fade_out},"
            f"setpts=PTS+{start_vis:.3f}/TB[b{i}]"
        )

    # Front-overlay PNGs
    for i, st in enumerate(state_specs):
        in_idx = inputs.front_idxs[i]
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
    filters.append(f"[{cur}][{inputs.speaker_idx}:v]overlay=format=auto[withSpk]")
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

    # SFX audio chain — only when sfx_idxs is populated.
    # Boundary i is the transition from state_specs[i] to state_specs[i+1],
    # at time state_specs[i+1].start_s. The visual cross-fade spans
    # [start_s - transition_s/2, start_s + transition_s/2]; we delay each
    # whoosh by `start_s - transition_s/2` so its leading edge coincides with
    # the visual fade-in start (peak whoosh ≈ visual midpoint), rather than
    # firing at the visual midpoint and trailing it. Clamped to >= 0 so the
    # earliest possible boundary still produces a valid adelay.
    if inputs.sfx_idxs:
        sfx_stream_tags: list[str] = []
        for i, sfx_in_idx in enumerate(inputs.sfx_idxs):
            boundary_time_s = max(0.0, state_specs[i + 1].start_s - half)
            boundary_ms = int(round(boundary_time_s * 1000))
            tag = f"s{i}"
            filters.append(
                f"[{sfx_in_idx}:a]"
                f"adelay={boundary_ms}|{boundary_ms},"
                f"volume={sfx_volume_db:.1f}dB[{tag}]"
            )
            sfx_stream_tags.append(tag)
        # normalize=0 disables amix's default 1/N divide. Otherwise N inputs
        # (1 bg + K sfx) attenuate the VO by ~20·log10(N) dB — for K=3 boundaries
        # that's ~-12 dB, audible as "VO got quieter when SFX turned on."
        # Per-stream volume is the only level control we want to expose.
        amix_inputs = [f"[{inputs.bg_idx}:a:0]"] + [f"[{t}]" for t in sfx_stream_tags]
        filters.append(
            f"{''.join(amix_inputs)}"
            f"amix=inputs={len(sfx_stream_tags) + 1}:normalize=0:dropout_transition=0[aout]"
        )

    return ";".join(filters)


def build_compose_argv(
    *,
    brief: Brief,
    state_specs: list[StateSpec],
    matted_speaker: Path,
    back_overlays: list[Path],
    front_overlays: list[Path],
    out: Path,
    transition_s: float = 0.4,
    blur_sigma: float = 24,
    fps: int = 25,
    sfx_paths: list[Path] | None = None,
    sfx_volume_db: float = -10.0,
) -> tuple[list[str], FilterInputs]:
    """Pure: build the full ffmpeg argv + matching input-index map.

    No subprocess invocation. The returned argv can be passed to
    subprocess.run; the FilterInputs documents which `-i` position
    each stream came from.
    """
    if len(back_overlays) != len(state_specs) or len(front_overlays) != len(state_specs):
        raise ValueError(
            f"overlay count mismatch: {len(state_specs)} states vs "
            f"{len(back_overlays)} back / {len(front_overlays)} front"
        )

    sfx_paths = list(sfx_paths) if sfx_paths is not None else []
    if sfx_paths and len(sfx_paths) != len(state_specs) - 1:
        raise ValueError(
            f"sfx_paths count mismatch: {len(state_specs)} states expects "
            f"{len(state_specs) - 1} boundaries; got {len(sfx_paths)}"
        )

    half = transition_s / 2
    args: list[str] = ["-i", brief.source.artifacts.video_path,
                       "-i", str(matted_speaker)]
    bg_idx = 0
    speaker_idx = 1

    back_idxs: list[int] = []
    next_idx = 2
    for st, p in zip(state_specs, back_overlays):
        dur = (st.end_s + half) - max(0.0, st.start_s - half)
        args += ["-loop", "1", "-t", f"{dur:.3f}", "-i", str(p)]
        back_idxs.append(next_idx)
        next_idx += 1

    front_idxs: list[int] = []
    for st, p in zip(state_specs, front_overlays):
        dur = (st.end_s + half) - max(0.0, st.start_s - half)
        args += ["-loop", "1", "-t", f"{dur:.3f}", "-i", str(p)]
        front_idxs.append(next_idx)
        next_idx += 1

    # SFX inputs use bare -i (no -loop / -t): the audio file plays once on
    # its own timeline and adelay in the filter graph positions it at the
    # boundary time. Overlays need -loop 1 -t <dur> because PNGs become
    # finite video streams.
    sfx_idxs: list[int] = []
    for p in sfx_paths:
        args += ["-i", str(p)]
        sfx_idxs.append(next_idx)
        next_idx += 1

    inputs = FilterInputs(
        bg_idx=bg_idx, speaker_idx=speaker_idx,
        back_idxs=tuple(back_idxs), front_idxs=tuple(front_idxs),
        sfx_idxs=tuple(sfx_idxs),
    )
    fc = build_filter_complex(
        state_specs, inputs,
        transition_s=transition_s, blur_sigma=blur_sigma, fps=fps,
        sfx_volume_db=sfx_volume_db,
    )

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-stats",
        *args,
        "-filter_complex", fc,
        "-map", "[vout]",
        "-map", "[aout]" if sfx_paths else f"{bg_idx}:a:0",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        str(out),
    ]
    return cmd, inputs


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
    sfx_dir: Path | None = None,
) -> Path:
    """Run the ffmpeg compositor for a Brief + pre-rendered overlay PNGs.

    ``back_overlays[i]`` and ``front_overlays[i]`` correspond to state i in
    ``brief_to_state_specs(brief, srt_cues)``.

    When ``brief.compositor.sfx.enabled``: enumerate whoosh samples from
    ``sfx_dir`` (default: ``SFX_DIR``) and mix one per state-boundary. Hard-fails
    with ``CompositorError`` if the library is missing or empty.
    """
    state_specs = brief_to_state_specs(brief, srt_cues)
    sfx_paths: list[Path] | None = None
    if brief.compositor.sfx.enabled and len(state_specs) > 1:
        try:
            library = _sfx_module.list_sfx_library(sfx_dir or SFX_DIR)
        except _sfx_module.SfxLibraryError as e:
            raise CompositorError(
                f"SFX requested in brief but library is unavailable: {e}"
            ) from e
        sfx_paths = [
            _sfx_module.pick_sample_for_boundary(library, i)
            for i in range(len(state_specs) - 1)
        ]
    cmd, _ = build_compose_argv(
        brief=brief, state_specs=state_specs,
        matted_speaker=matted_speaker,
        back_overlays=back_overlays, front_overlays=front_overlays,
        sfx_paths=sfx_paths,
        sfx_volume_db=brief.compositor.sfx.volume_db,
        out=out, transition_s=transition_s, blur_sigma=blur_sigma, fps=fps,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True)
    return out
