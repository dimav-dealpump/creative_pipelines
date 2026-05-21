"""Compositor: Brief + matted speaker + overlay PNGs → final reel.

The filter graph is a single ffmpeg `filter_complex` pass. Brief-driven —
state specs come from the Brief's segments + SRT cues, replacing the
hardcoded SEGMENTS in scripts/build_color_combos_ffmpeg.py.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from smm.brief import Brief, TransitionsConfig
from smm.compositor import sfx as _sfx_module
from smm.heygen.srt import SrtCue, cue_range_to_seconds
from smm.overlays.compose_state import StateSpec
from smm.paths import SFX_DIR


class CompositorError(RuntimeError):
    """Raised by compose() on configuration / library failures."""


# FB7 outro template Phase A duration. The clothes_clip is a fixed 1.5 s
# white-bg clothes flatlay; Phase B (chroma'd quiz) starts at `outro.start_s
# + PHASE_A_DURATION_S`. (Referenced from the outro-captions filter where
# we clip caption windows to the Phase B sub-range so no captions paint
# during the clothes phase.) Defined as a constant rather than a brief
# field because the clothes clip duration is fixed by the asset on disk.
PHASE_A_DURATION_S: float = 1.5


@dataclass(frozen=True)
class FilterInputs:
    """Maps ffmpeg `-i` positions to filter-graph stream tags.

    Sentinel `-1` in a layer index tuple means "this state doesn't have
    this layer" — outro states have `left_card_idxs[i] == -1` (etc.),
    non-outro states have `outro_clothes_idxs[i] == -1` and
    `outro_quiz_idxs[i] == -1`. Sentinels are validated in
    build_filter_complex against the corresponding StateSpec.kind.

    `outro_clothes_idxs` and `outro_quiz_idxs` are outro-only (positive
    index for outro states, -1 for non-outro states); they index the
    per-outro-state clothes / quiz video clips wired by Tasks 5-8.
    """
    bg_idx: int
    speaker_idx: int
    left_card_idxs: tuple[int, ...]
    right_card_idxs: tuple[int, ...]
    caption_idxs: tuple[int, ...]
    models_row_idxs: tuple[int, ...]
    outro_clothes_idxs: tuple[int, ...] = ()
    outro_quiz_idxs: tuple[int, ...] = ()
    sfx_idxs: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        layer_idxs = (
            *self.left_card_idxs, *self.right_card_idxs,
            *self.caption_idxs, *self.models_row_idxs,
            *self.outro_clothes_idxs, *self.outro_quiz_idxs,
        )
        all_idxs = (self.bg_idx, self.speaker_idx, *layer_idxs, *self.sfx_idxs)
        for idx in all_idxs:
            if not isinstance(idx, int) or isinstance(idx, bool):
                raise TypeError(
                    f"FilterInputs indices must be int (not bool); got {idx!r}"
                )
        if self.bg_idx < 0 or self.speaker_idx < 0:
            raise ValueError(
                f"bg_idx and speaker_idx must be non-negative; "
                f"got bg={self.bg_idx}, speaker={self.speaker_idx}"
            )
        for idx in self.sfx_idxs:
            if idx < 0:
                raise ValueError(f"sfx_idxs entries must be non-negative; got {idx}")
        # Layer idxs may be -1 (sentinel); other negatives are invalid
        for idx in layer_idxs:
            if idx < -1:
                raise ValueError(
                    f"layer indices must be -1 (sentinel) or non-negative; got {idx}"
                )
        # No duplicates among non-sentinel idxs
        non_sentinel = [i for i in all_idxs if i >= 0]
        if len(set(non_sentinel)) != len(non_sentinel):
            raise ValueError(
                f"FilterInputs contains duplicate input indices: {non_sentinel!r}"
            )


def brief_to_state_specs(brief: Brief, srt_cues: list[SrtCue]) -> list[StateSpec]:
    """Brief.segments + SRT cues → flat list of StateSpec (halfA, halfB, ..., outro).

    A segment with a single half emits ONE state (kind=``halfA``) spanning the
    full cue range. A segment with two halves emits TWO states split at the
    midpoint (kinds=``halfA``, ``halfB``).
    """
    specs: list[StateSpec] = []
    for seg in brief.segments:
        s, e = cue_range_to_seconds(seg.cue_range, srt_cues)
        if len(seg.halves) == 1:
            specs.append(StateSpec(
                kind="halfA", start_s=s, end_s=e,
                base=seg.base, contrast=seg.halves[0].contrast,
                adj=seg.halves[0].adj,
            ))
        else:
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


def _filter_alpha_fade_prep(
    in_idx: int, out_tag: str, *,
    start_vis: float, dur: float, transition_s: float,
    suppress_in_fade: bool = False,
) -> str:
    """Prep substring for the alpha-fade factory.

    Output substring shape:
      [in_idx:v]format=rgba,(fade_in,)?fade_out,setpts=PTS+start_vis/TB[out_tag]

    Called by `_filter_alpha_fade` (the alpha_fade factory entry in
    `_TRANSITION_FACTORIES`).
    """
    fade_in = "" if suppress_in_fade else f"fade=t=in:st=0:d={transition_s}:alpha=1,"
    fade_out = f"fade=t=out:st={dur - transition_s:.3f}:d={transition_s}:alpha=1"
    return (
        f"[{in_idx}:v]format=rgba,{fade_in}{fade_out},"
        f"setpts=PTS+{start_vis:.3f}/TB[{out_tag}]"
    )


@dataclass(frozen=True)
class TransitionGraph:
    """Per-element-per-state filter pieces produced by a transition factory.

    `prep` is appended to the prep section of build_filter_complex.
    `overlay_x_expr` and `overlay_y_expr` populate the overlay step's
    `x=<expr>` and `y=<expr>` for this layer's enable window. `enable`
    is the `between(t,…)` expression for the overlay's enable= clause.
    """
    prep: str
    prep_tag: str
    overlay_x_expr: str
    overlay_y_expr: str
    enable: str


def _filter_alpha_fade(
    in_idx: int, state_idx: int, *,
    start_vis: float, end_vis: float, dur: float, transition_s: float,
    suppress_in_fade: bool = False,
    tag_prefix: str = "lay",
) -> TransitionGraph:
    """Alpha cross-fade factory. Preserves today's exact behavior."""
    out_tag = f"{tag_prefix}{state_idx}"
    prep = _filter_alpha_fade_prep(
        in_idx=in_idx, out_tag=out_tag,
        start_vis=start_vis, dur=dur, transition_s=transition_s,
        suppress_in_fade=suppress_in_fade,
    )
    return TransitionGraph(
        prep=prep,
        prep_tag=f"[{out_tag}]",
        overlay_x_expr="0",
        overlay_y_expr="0",
        enable=f"between(t,{start_vis:.3f},{end_vis:.3f})",
    )


def _filter_slide_left(
    in_idx: int, state_idx: int, *,
    start_vis: float, end_vis: float, dur: float, transition_s: float,
    canvas_w: int,
    suppress_in_fade: bool = False,  # kept for signature symmetry; unused (slides have no fade)
    tag_prefix: str = "lay",
) -> TransitionGraph:
    """Slide-left factory (exit-only).

    Layer is in place at x=0 throughout [start_vis, end_vis-transition_s],
    then exits from x=0 to x=-W over [end_vis-transition_s, end_vis]. No
    entry animation — layer appears in place at start_vis.
    """
    out_tag = f"{tag_prefix}{state_idx}"
    prep = (
        f"[{in_idx}:v]format=rgba,setpts=PTS+{start_vis:.3f}/TB[{out_tag}]"
    )
    out_start = end_vis - transition_s
    x_expr = (
        f"if(gt(t,{out_start:.3f}),"
        f"-{canvas_w}*(t-{out_start:.3f})/{transition_s},"
        f"0)"
    )
    return TransitionGraph(
        prep=prep,
        prep_tag=f"[{out_tag}]",
        overlay_x_expr=x_expr,
        overlay_y_expr="0",
        enable=f"between(t,{start_vis:.3f},{end_vis:.3f})",
    )


def _filter_slide_right(
    in_idx: int, state_idx: int, *,
    start_vis: float, end_vis: float, dur: float, transition_s: float,
    canvas_w: int,
    suppress_in_fade: bool = False,
    tag_prefix: str = "lay",
) -> TransitionGraph:
    """Slide-right factory (exit-only).

    Mirror of slide_left across the canvas y-axis. Holds at x=0, then exits
    to x=+W over [end_vis-transition_s, end_vis].
    """
    out_tag = f"{tag_prefix}{state_idx}"
    prep = (
        f"[{in_idx}:v]format=rgba,setpts=PTS+{start_vis:.3f}/TB[{out_tag}]"
    )
    out_start = end_vis - transition_s
    x_expr = (
        f"if(gt(t,{out_start:.3f}),"
        f"{canvas_w}*(t-{out_start:.3f})/{transition_s},"
        f"0)"
    )
    return TransitionGraph(
        prep=prep,
        prep_tag=f"[{out_tag}]",
        overlay_x_expr=x_expr,
        overlay_y_expr="0",
        enable=f"between(t,{start_vis:.3f},{end_vis:.3f})",
    )


def _filter_slide_down(
    in_idx: int, state_idx: int, *,
    start_vis: float, end_vis: float, dur: float, transition_s: float,
    canvas_h: int,
    suppress_in_fade: bool = False,
    tag_prefix: str = "lay",
) -> TransitionGraph:
    """Slide-down factory (exit-only).

    Layer holds at y=0 throughout [start_vis, end_vis-transition_s], then
    exits to y=+H (off bottom) over [end_vis-transition_s, end_vis]. No
    entry animation — matches FB6's "appear in place, slide off bottom"
    intent.
    """
    out_tag = f"{tag_prefix}{state_idx}"
    prep = (
        f"[{in_idx}:v]format=rgba,setpts=PTS+{start_vis:.3f}/TB[{out_tag}]"
    )
    out_start = end_vis - transition_s
    y_expr = (
        f"if(gt(t,{out_start:.3f}),"
        f"{canvas_h}*(t-{out_start:.3f})/{transition_s},"
        f"0)"
    )
    return TransitionGraph(
        prep=prep,
        prep_tag=f"[{out_tag}]",
        overlay_x_expr="0",
        overlay_y_expr=y_expr,
        enable=f"between(t,{start_vis:.3f},{end_vis:.3f})",
    )


_TRANSITION_FACTORIES: dict[str, object] = {
    "alpha_fade": _filter_alpha_fade,
    "slide_left": _filter_slide_left,
    "slide_right": _filter_slide_right,
    "slide_down": _filter_slide_down,
}


def build_filter_complex(
    state_specs: list[StateSpec],
    inputs: FilterInputs,
    *,
    transitions: "TransitionsConfig | None" = None,
    transition_s: float = 0.6,
    blur_sigma: float = 24,
    fps: int = 25,
    sfx_volume_db: float = -10.0,
    canvas_size: tuple[int, int] = (1080, 1920),
    # Task 8 tunables: Phase A speaker PiP
    phase_a_pip_pct: float = 0.25,
    # Task 7 tunables: Phase B quiz overlay
    phase_b_quiz_pct: float = 0.22,
    corner_margin_px: int = 32,
    chroma_similarity: float = 0.10,
    chroma_blend: float = 0.06,
    outro_caption_srt_path: str | None = None,
) -> str:
    """Pure: state specs + input-index map + transitions config → filter_complex string.

    Phase 2 (T6): dispatches each element layer through `_TRANSITION_FACTORIES`
    keyed by the per-element kind from `transitions` (left_card, right_card,
    model_row, caption, segment_boundary). Passing `transitions=None` defaults
    all elements to alpha_fade.
    """
    if not state_specs:
        raise ValueError("state_specs is empty; nothing to compose")

    n = len(state_specs)
    for name, idxs in (
        ("left_card_idxs", inputs.left_card_idxs),
        ("right_card_idxs", inputs.right_card_idxs),
        ("caption_idxs", inputs.caption_idxs),
        ("models_row_idxs", inputs.models_row_idxs),
    ):
        if len(idxs) != n:
            raise ValueError(
                f"input-index map mismatch: {n} states vs {len(idxs)} {name}"
            )
    if inputs.sfx_idxs and len(inputs.sfx_idxs) != n - 1:
        raise ValueError(
            f"sfx_idxs count mismatch: {n} states expects {n - 1} boundaries; "
            f"got {len(inputs.sfx_idxs)}"
        )
    if inputs.outro_clothes_idxs and len(inputs.outro_clothes_idxs) != n:
        raise ValueError(
            f"input-index map mismatch: {n} states vs "
            f"{len(inputs.outro_clothes_idxs)} outro_clothes_idxs"
        )
    if inputs.outro_quiz_idxs and len(inputs.outro_quiz_idxs) != n:
        raise ValueError(
            f"input-index map mismatch: {n} states vs "
            f"{len(inputs.outro_quiz_idxs)} outro_quiz_idxs"
        )

    # Validate sentinel placement: outro states must have non-outro layers as -1.
    for i, st in enumerate(state_specs):
        is_outro = st.kind == "outro"
        for name, idxs, expected_sentinel in (
            ("left_card", inputs.left_card_idxs, is_outro),
            ("right_card", inputs.right_card_idxs, is_outro),
            ("caption", inputs.caption_idxs, is_outro),
            ("models_row", inputs.models_row_idxs, is_outro),
        ):
            if expected_sentinel and idxs[i] != -1:
                raise ValueError(
                    f"state {i} ({st.kind}): {name}_idxs[{i}] should be -1 sentinel; "
                    f"got {idxs[i]}"
                )
            if not expected_sentinel and idxs[i] < 0:
                raise ValueError(
                    f"state {i} ({st.kind}): {name}_idxs[{i}] must be a real input "
                    f"index; got {idxs[i]}"
                )
        if inputs.outro_clothes_idxs:
            if (not is_outro) and inputs.outro_clothes_idxs[i] != -1:
                raise ValueError(
                    f"state {i} ({st.kind}): outro_clothes_idxs[{i}] should be -1 sentinel; "
                    f"got {inputs.outro_clothes_idxs[i]}"
                )
            if is_outro and inputs.outro_clothes_idxs[i] < 0:
                raise ValueError(
                    f"state {i} ({st.kind}): outro_clothes_idxs[{i}] must be a real input "
                    f"index; got {inputs.outro_clothes_idxs[i]}"
                )
        if inputs.outro_quiz_idxs:
            if (not is_outro) and inputs.outro_quiz_idxs[i] != -1:
                raise ValueError(
                    f"state {i} ({st.kind}): outro_quiz_idxs[{i}] should be -1 sentinel; "
                    f"got {inputs.outro_quiz_idxs[i]}"
                )
            if is_outro and inputs.outro_quiz_idxs[i] < 0:
                raise ValueError(
                    f"state {i} ({st.kind}): outro_quiz_idxs[{i}] must be a real input "
                    f"index; got {inputs.outro_quiz_idxs[i]}"
                )

    # Calculate Phase A windows for per-phase speaker positioning (Task 8).
    # Each outro state contributes a [start_s, start_s + 1.5] Phase A window.
    outro_phase_a_windows: list[tuple[float, float]] = [
        (s.start_s, s.start_s + 1.5)
        for s in state_specs if s.kind == "outro"
    ]

    half = transition_s / 2

    def _slot(st: StateSpec) -> tuple[float, float, float]:
        start_vis = max(0.0, st.start_s - half)
        end_vis = st.end_s + half
        return start_vis, end_vis, end_vis - start_vis

    filters: list[str] = [
        f"[{inputs.bg_idx}:v]gblur=sigma={blur_sigma},fps={fps},format=yuva420p[bg]"
    ]

    # Per-element transition dispatch (Phase 2: reads per-element kind from transitions).
    if transitions is None:
        transitions = TransitionsConfig()  # all-alpha_fade defaults

    layer_specs_dispatch: list[tuple[str, tuple[int, ...], str]] = [
        # (tag_prefix, idxs, transition_kind)
        ("lc", inputs.left_card_idxs, transitions.left_card),
        ("rc", inputs.right_card_idxs, transitions.right_card),
        ("cap", inputs.caption_idxs, transitions.caption),
        ("mr", inputs.models_row_idxs, transitions.model_row),
    ]
    # NOTE: outro_clothes/quiz layers are NOT dispatched via the transition-factory
    # pipeline; Tasks 6-8 will emit inline filter strings (chromakey, setpts, scale)
    # for them directly.

    # Track per-(prefix, state_idx) → TransitionGraph for the overlay chain
    layer_graphs: dict[tuple[str, int], TransitionGraph] = {}

    for tag_prefix, idxs, kind in layer_specs_dispatch:
        factory = _TRANSITION_FACTORIES[kind]
        for i, st in enumerate(state_specs):
            in_idx = idxs[i]
            if in_idx < 0:
                continue
            start_vis, end_vis, dur = _slot(st)
            kwargs: dict = dict(
                in_idx=in_idx, state_idx=i,
                start_vis=start_vis, end_vis=end_vis, dur=dur,
                transition_s=transition_s,
                suppress_in_fade=(st.start_s <= 0.001),
                tag_prefix=tag_prefix,
            )
            if kind in ("slide_left", "slide_right"):
                kwargs["canvas_w"] = canvas_size[0]
            elif kind == "slide_down":
                kwargs["canvas_h"] = canvas_size[1]
            tg = factory(**kwargs)  # type: ignore[operator]
            filters.append(tg.prep)
            layer_graphs[(tag_prefix, i)] = tg

    # Z-order chain: bg → lc → rc → speaker → cap → mr → vout
    cur = "bg"

    def _overlay_chain_directional(
        tag_prefix: str, idxs: tuple[int, ...], cur_tag: str, last: bool,
    ) -> str:
        nonlocal filters
        for i, _st in enumerate(state_specs):
            if idxs[i] < 0:
                continue
            tg = layer_graphs[(tag_prefix, i)]
            nxt = f"v{tag_prefix}{i}"
            xy_clause = ""
            if tg.overlay_x_expr != "0" or tg.overlay_y_expr != "0":
                xy_clause = f":x='{tg.overlay_x_expr}':y='{tg.overlay_y_expr}'"
            filters.append(
                f"[{cur_tag}]{tg.prep_tag}overlay="
                f"enable='{tg.enable}'{xy_clause}:format=auto[{nxt}]"
            )
            cur_tag = nxt
        if last:
            last_filter = filters[-1]
            filters[-1] = last_filter.rsplit(f"[{cur_tag}]", 1)[0] + "[vout]"
            cur_tag = "vout"
        return cur_tag

    # bg → left_card layers
    cur = _overlay_chain_directional("lc", inputs.left_card_idxs, cur, last=False)
    # → right_card
    cur = _overlay_chain_directional("rc", inputs.right_card_idxs, cur, last=False)
    # → outro_clothes (Phase A: full-canvas clothes flatlay, gated by enable=)
    #   No setpts prep — input timestamps already shifted by -itsoffset at argv level.
    #   Chain: bg → lc → rc → outro_clothes → speaker → cap → mr → vout
    if inputs.outro_clothes_idxs and any(idx >= 0 for idx in inputs.outro_clothes_idxs):
        for i, idx in enumerate(inputs.outro_clothes_idxs):
            if idx < 0:
                continue  # non-outro state, no clothes overlay
            st = state_specs[i]
            phase_a_end = st.start_s + 1.5
            next_cur = f"clothes_{i}"
            filters.append(
                f"[{cur}][{idx}:v]"
                f"overlay=x=0:y=0:enable='between(t,{st.start_s},{phase_a_end})'"
                f":format=auto[{next_cur}]"
            )
            cur = next_cur
    # → outro_quiz (Phase B: chroma-keyed quiz clip, top-left corner)
    #   No setpts prep — input timestamps already shifted by -itsoffset at argv level.
    #   Chain: ... → outro_clothes → quiz → speaker → cap → mr → vout
    if inputs.outro_quiz_idxs and any(idx >= 0 for idx in inputs.outro_quiz_idxs):
        for i, idx in enumerate(inputs.outro_quiz_idxs):
            if idx < 0:
                continue  # non-outro state, no quiz overlay
            st = state_specs[i]
            state_dur = st.end_s - st.start_s
            phase_b_start = st.start_s + 1.5
            phase_b_end = phase_b_start + min(3.701, max(0.0, state_dur - 1.5))
            quiz_in_tag = f"quiz_v_{i}"
            filters.append(
                f"[{idx}:v]"
                f"scale=iw*{phase_b_quiz_pct}:-2,"
                f"chromakey=green:{chroma_similarity}:{chroma_blend}"
                f"[{quiz_in_tag}]"
            )
            next_cur = f"quiz_{i}"
            filters.append(
                f"[{cur}][{quiz_in_tag}]"
                f"overlay=x={corner_margin_px}:y={corner_margin_px}"
                f":enable='between(t,{phase_b_start},{phase_b_end})'"
                f":format=auto[{next_cur}]"
            )
            cur = next_cur
    # → speaker (Task 8: split into PiP for Phase A, full-size elsewhere)
    #   Chain: ... → quiz → speaker_main → speaker_pip → cap → mr → vout
    if outro_phase_a_windows:
        # Split the speaker stream so we can use it in two overlays.
        filters.append(
            f"[{inputs.speaker_idx}:v]split=2[speaker_main][speaker_to_pip]"
        )
        # Scale the PiP branch to phase_a_pip_pct of canvas width. The speaker
        # stream is already canvas-sized so `iw` equals canvas width; using `iw`
        # avoids the "W is undefined in scale" error ffmpeg raises (the W/H
        # constants are valid inside `overlay` but NOT inside `scale`).
        filters.append(
            f"[speaker_to_pip]scale=iw*{phase_a_pip_pct}:-2[speaker_pip]"
        )
        # speaker_main: full-size overlay, enabled everywhere EXCEPT Phase A windows.
        excludes = "*".join(
            f"(1-between(t,{a},{b}))" for a, b in outro_phase_a_windows
        )
        filters.append(
            f"[{cur}][speaker_main]"
            f"overlay=format=auto:enable='{excludes}'[withSpkMain]"
        )
        cur = "withSpkMain"
        # speaker_pip: small PiP overlay, enabled ONLY during Phase A windows.
        pip_enable = "+".join(
            f"between(t,{a},{b})" for a, b in outro_phase_a_windows
        )
        filters.append(
            f"[{cur}][speaker_pip]"
            f"overlay=x=W-w-{corner_margin_px}:y=H-h-{corner_margin_px}"
            f":enable='{pip_enable}'[withSpkPip]"
        )
        cur = "withSpkPip"
    else:
        # No outro states: unconditional full-size speaker overlay (original behavior).
        filters.append(f"[{cur}][{inputs.speaker_idx}:v]overlay=format=auto[withSpk]")
        cur = "withSpk"
    # → Phase B speech-synced captions, rendered via libass on a pre-baked ASS
    # file. The ASS file contains ONLY cues that fall inside each outro state's
    # Phase B window (clothes Phase A is excluded by the builder in compose()),
    # so the `ass` filter renders captions during the quiz clip but not during
    # the clothes clip. Explicit PlayResX/PlayResY=1080/1920 keeps the bottom-
    # anchored MarginV in real pixels (avoids the libass auto-scale surprise
    # that subtitles+SRT would hit). Style is yellow-highlight bold with 4 px
    # black outline.
    if outro_phase_a_windows and outro_caption_srt_path:
        _ass_esc = (
            outro_caption_srt_path
            .replace("\\", "\\\\")
            .replace(":", "\\:")
            .replace("'", r"\'")
        )
        next_cur = "outro_subs"
        filters.append(f"[{cur}]ass='{_ass_esc}'[{next_cur}]")
        cur = next_cur
    # → caption
    cur = _overlay_chain_directional("cap", inputs.caption_idxs, cur, last=False)
    # → models_row (final layer)
    cur = _overlay_chain_directional("mr", inputs.models_row_idxs, cur, last=True)

    # SFX audio chain (unchanged from sub-spec 06 v1).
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
    left_card_overlays: list[Path],
    right_card_overlays: list[Path],
    caption_overlays: list[Path],
    models_row_overlays: list[Path],
    outro_clothes_overlays: list[Path] | None = None,
    outro_quiz_overlays: list[Path] | None = None,
    out: Path,
    transition_s: float = 0.6,
    blur_sigma: float = 24,
    fps: int = 25,
    sfx_paths: list[Path] | None = None,
    sfx_volume_db: float = -10.0,
    outro_caption_srt_path: str | None = None,
    speedup: float = 1.0,
) -> tuple[list[str], FilterInputs]:
    """Pure: build ffmpeg argv + matching FilterInputs.

    Each per-element overlay list has length len(state_specs); for states
    where the layer doesn't apply (e.g. cards/caption/models_row on an outro
    state), the list entry's path is recorded but skipped — FilterInputs marks
    the slot with sentinel -1 so the filter graph skips it.
    """
    n = len(state_specs)
    for name, lst in (
        ("left_card_overlays", left_card_overlays),
        ("right_card_overlays", right_card_overlays),
        ("caption_overlays", caption_overlays),
        ("models_row_overlays", models_row_overlays),
    ):
        if len(lst) != n:
            raise ValueError(
                f"overlay count mismatch: {n} states vs {len(lst)} {name}"
            )
    if outro_clothes_overlays is not None and len(outro_clothes_overlays) != n:
        raise ValueError(
            f"overlay count mismatch: {n} states vs "
            f"{len(outro_clothes_overlays)} outro_clothes_overlays"
        )
    if outro_quiz_overlays is not None and len(outro_quiz_overlays) != n:
        raise ValueError(
            f"overlay count mismatch: {n} states vs "
            f"{len(outro_quiz_overlays)} outro_quiz_overlays"
        )
    sfx_paths = list(sfx_paths) if sfx_paths is not None else []
    if sfx_paths and len(sfx_paths) != n - 1:
        raise ValueError(
            f"sfx_paths count mismatch: {n} states expects {n - 1} boundaries; "
            f"got {len(sfx_paths)}"
        )

    half = transition_s / 2
    args: list[str] = ["-i", brief.source.artifacts.video_path,
                       "-i", str(matted_speaker)]
    bg_idx = 0
    speaker_idx = 1
    next_idx = 2

    def _emit_layer_inputs(overlays: list[Path], skip_for_kind: str | None) -> tuple[int, ...]:
        nonlocal next_idx
        idxs: list[int] = []
        for st, p in zip(state_specs, overlays):
            if skip_for_kind is not None and (
                (skip_for_kind == "outro" and st.kind == "outro") or
                (skip_for_kind == "non-outro" and st.kind != "outro")
            ):
                idxs.append(-1)
                continue
            dur = (st.end_s + half) - max(0.0, st.start_s - half)
            args.extend(["-loop", "1", "-t", f"{dur:.3f}", "-i", str(p)])
            idxs.append(next_idx)
            next_idx += 1
        return tuple(idxs)

    def _emit_video_overlay_inputs(
        overlays: list[Path],
        *,
        phase_offset_s: float,
        phase_duration_s: float,
    ) -> tuple[int, ...]:
        """Emit `-itsoffset {start} -t {dur} -i {clip}` for outro-state video clips.

        Non-outro states are skipped (sentinel -1). Unlike PNG overlays, video
        clips must not use `-loop 1` — they are shifted in the timeline with
        `-itsoffset` so their first frame lands at the correct output time, and
        bounded with `-t` so ffmpeg stops decoding past the phase window.

        `phase_offset_s` is added to the state's start_s:
          - 0.0 for clothes (Phase A, starts at outro_start)
          - 1.5 for quiz (Phase B, starts at outro_start + 1.5 s)

        `phase_duration_s` bounds the input decode window:
          - 1.5 for clothes (clip's natural duration)
          - 3.701 for quiz (clip's natural duration; the enable= clause in
            build_filter_complex further clamps to the outro's remaining time)
        """
        nonlocal next_idx
        idxs: list[int] = []
        for st, p in zip(state_specs, overlays):
            if st.kind != "outro":
                idxs.append(-1)
                continue
            offset = st.start_s + phase_offset_s
            args.extend([
                "-itsoffset", f"{offset:.3f}",
                "-t", f"{phase_duration_s:.3f}",
                "-i", str(p),
            ])
            idxs.append(next_idx)
            next_idx += 1
        return tuple(idxs)

    left_card_idxs = _emit_layer_inputs(left_card_overlays, skip_for_kind="outro")
    right_card_idxs = _emit_layer_inputs(right_card_overlays, skip_for_kind="outro")
    caption_idxs = _emit_layer_inputs(caption_overlays, skip_for_kind="outro")
    models_row_idxs = _emit_layer_inputs(models_row_overlays, skip_for_kind="outro")

    outro_clothes_idxs: tuple[int, ...] = ()
    outro_quiz_idxs: tuple[int, ...] = ()
    if outro_clothes_overlays is not None:
        outro_clothes_idxs = _emit_video_overlay_inputs(
            outro_clothes_overlays, phase_offset_s=0.0, phase_duration_s=1.5,
        )
    if outro_quiz_overlays is not None:
        outro_quiz_idxs = _emit_video_overlay_inputs(
            outro_quiz_overlays, phase_offset_s=1.5, phase_duration_s=3.701,
        )

    sfx_idxs: list[int] = []
    for p in sfx_paths:
        args.extend(["-i", str(p)])
        sfx_idxs.append(next_idx)
        next_idx += 1

    inputs = FilterInputs(
        bg_idx=bg_idx, speaker_idx=speaker_idx,
        left_card_idxs=left_card_idxs,
        right_card_idxs=right_card_idxs,
        caption_idxs=caption_idxs,
        models_row_idxs=models_row_idxs,
        outro_clothes_idxs=outro_clothes_idxs,
        outro_quiz_idxs=outro_quiz_idxs,
        sfx_idxs=tuple(sfx_idxs),
    )
    ot = brief.compositor.outro_template
    fc = build_filter_complex(
        state_specs, inputs,
        transitions=brief.compositor.transitions,
        transition_s=transition_s, blur_sigma=blur_sigma, fps=fps,
        sfx_volume_db=sfx_volume_db,
        phase_a_pip_pct=ot.phase_a_pip_pct,
        phase_b_quiz_pct=ot.phase_b_quiz_pct,
        corner_margin_px=ot.corner_margin_px,
        chroma_similarity=ot.chroma_similarity,
        chroma_blend=ot.chroma_blend,
        outro_caption_srt_path=outro_caption_srt_path,
    )

    # Global reel speedup (opt-in, default 1.0 = no-op so the emitted graph
    # and argv stay byte-identical to the pre-feature output). Applied as a
    # post-process on the assembled filter_complex + -map targets; never
    # inside build_filter_complex (keeps all baseline fixtures green).
    # Mirrors format-2's proven setpts=PTS/SPEED + atempo=SPEED mechanism.
    v_map = "[vout]"
    a_map = "[aout]" if sfx_paths else f"{bg_idx}:a:0"
    if speedup != 1.0:
        fc = fc + f";[vout]setpts=PTS/{speedup:g}[voutspd]"
        v_map = "[voutspd]"
        if sfx_paths:
            # SFX on: [aout] (the amix) exists in fc — retime it.
            fc = fc + f";[aout]atempo={speedup:g}[aoutspd]"
        else:
            # SFX off: no audio filter exists; audio is the raw bg stream.
            # Inject an atempo so the retimed map target is valid.
            fc = fc + f";[{bg_idx}:a:0]atempo={speedup:g}[aoutspd]"
        a_map = "[aoutspd]"

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-stats",
        *args,
        "-filter_complex", fc,
        "-map", v_map,
        "-map", a_map,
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
    left_card_overlays: list[Path],
    right_card_overlays: list[Path],
    caption_overlays: list[Path],
    models_row_overlays: list[Path],
    outro_clothes_overlays: list[Path] | None = None,
    outro_quiz_overlays: list[Path] | None = None,
    out: Path,
    transition_s: float = 0.6,
    blur_sigma: float = 24,
    fps: int = 25,
    sfx_dir: Path | None = None,
    speedup: float = 1.0,
) -> Path:
    """Run the ffmpeg compositor for a Brief + per-element overlay PNGs.

    Each `<element>_overlays[i]` corresponds to state i in
    ``brief_to_state_specs(brief, srt_cues)``. For states where a layer
    doesn't apply (cards/caption/models_row on outro, outro_clothes/quiz on
    non-outro), FilterInputs marks the slot with sentinel -1 so the filter
    graph skips it.

    SFX behavior is unchanged from sub-spec 06 v1.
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
    # Build Phase B caption ASS: filter the full SRT to only cues that overlap
    # with the Phase B window of each outro state (Phase A = endcard_clothes,
    # Phase B = endcard_quiz). Split each cue's text into 3-word chunks
    # distributing time evenly, and emit ASS events with the yellow-highlight
    # TikTok-caption style (yellow text, 4 px black outline, bold,
    # bottom-anchored). ffmpeg's `ass` filter renders each chunk at its own
    # timestamp; clothes-phase cues are CLIPPED OUT so no captions appear
    # during the clothes flatlay.
    outro_caption_srt_path: str | None = None
    if brief.outro is not None:
        phase_b_cues: list[SrtCue] = []
        for s in state_specs:
            if s.kind != "outro":
                continue
            pb_start = s.start_s + PHASE_A_DURATION_S
            pb_end = s.end_s
            for c in srt_cues:
                # Clip to Phase B window so nothing renders during the
                # endcard_clothes (Phase A) overlay. Cues whose intersection
                # with Phase B is empty are dropped.
                clipped_start = max(c.start_s, pb_start)
                clipped_end = min(c.end_s, pb_end)
                if clipped_end > clipped_start:
                    phase_b_cues.append(SrtCue(
                        index=c.index,
                        start_s=clipped_start,
                        end_s=clipped_end,
                        text=c.text,
                    ))
        if phase_b_cues:
            import tempfile
            def _fmt_ass_ts(t: float) -> str:
                # ASS uses H:MM:SS.cs (centiseconds, 2 digits)
                cs = int(round((t - int(t)) * 100))
                if cs == 100:
                    t = float(int(t) + 1)
                    cs = 0
                tt = int(t)
                h = tt // 3600
                m = (tt % 3600) // 60
                s_ = tt % 60
                return f"{h}:{m:02d}:{s_:02d}.{cs:02d}"
            # 3 words per phrase → phrase-by-phrase pacing for ~1s phrases on
            # a ~5s cue. Time is distributed evenly within each clipped cue.
            CHUNK_WORDS = 3
            events: list[str] = []
            for c in phase_b_cues:
                words = c.text.split()
                if not words:
                    continue
                chunks: list[str] = [
                    " ".join(words[i : i + CHUNK_WORDS])
                    for i in range(0, len(words), CHUNK_WORDS)
                ]
                cue_dur = max(0.0, c.end_s - c.start_s)
                slice_dur = cue_dur / max(1, len(chunks))
                for i, chunk_text in enumerate(chunks):
                    cs = c.start_s + i * slice_dur
                    ce = c.start_s + (i + 1) * slice_dur if i < len(chunks) - 1 else c.end_s
                    safe_text = chunk_text.replace("{", "(").replace("}", ")")
                    events.append(
                        f"Dialogue: 0,{_fmt_ass_ts(cs)},{_fmt_ass_ts(ce)},"
                        f"Default,,0,0,0,,{safe_text}"
                    )
            ass_header = (
                "[Script Info]\n"
                "ScriptType: v4.00+\n"
                "PlayResX: 1080\n"
                "PlayResY: 1920\n"
                "ScaledBorderAndShadow: yes\n"
                "\n"
                "[V4+ Styles]\n"
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
                "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
                "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
                "Alignment, MarginL, MarginR, MarginV, Encoding\n"
                # PrimaryColour &H0000FFFF = yellow (BBGGRR=00FFFF). Outline
                # &H00000000 = black. BorderStyle=1 (outline+shadow), Outline=4,
                # Shadow=0. Alignment=2 (bottom-center). MarginV=300 (px from
                # bottom at PlayResY=1920).
                "Style: Default,Arial Black,72,&H0000FFFF,&H000000FF,&H00000000,"
                "&H00000000,-1,0,0,0,100,100,0,0,1,4,0,2,60,60,300,1\n"
                "\n"
                "[Events]\n"
                "Format: Layer, Start, End, Style, Name, MarginL, MarginR, "
                "MarginV, Effect, Text\n"
            )
            tmp = tempfile.NamedTemporaryFile(
                mode="w", suffix=".ass", delete=False, encoding="utf-8",
            )
            tmp.write(ass_header)
            tmp.write("\n".join(events) + "\n")
            tmp.close()
            outro_caption_srt_path = tmp.name
    cmd, _ = build_compose_argv(
        brief=brief, state_specs=state_specs,
        matted_speaker=matted_speaker,
        left_card_overlays=left_card_overlays,
        right_card_overlays=right_card_overlays,
        caption_overlays=caption_overlays,
        models_row_overlays=models_row_overlays,
        outro_clothes_overlays=outro_clothes_overlays,
        outro_quiz_overlays=outro_quiz_overlays,
        sfx_paths=sfx_paths,
        sfx_volume_db=brief.compositor.sfx.volume_db,
        out=out, transition_s=transition_s, blur_sigma=blur_sigma, fps=fps,
        outro_caption_srt_path=outro_caption_srt_path,
        speedup=speedup,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(cmd, check=True)
    finally:
        # Always clean up the ASS temp file — success or compose failure.
        if outro_caption_srt_path:
            Path(outro_caption_srt_path).unlink(missing_ok=True)
    return out
