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


@dataclass(frozen=True)
class FilterInputs:
    """Maps ffmpeg `-i` positions to filter-graph stream tags.

    Sentinel `-1` in a layer index tuple means "this state doesn't have
    this layer" — non-outro states have `cta_idxs[i] == -1`, outro states
    have `left_card_idxs[i] == -1` (etc.). Sentinels are validated in
    build_filter_complex against the corresponding StateSpec.kind.

    FB7 endcard layers (mockup, hero) follow the same rule: outro states
    have positive indices; non-outro states have -1.
    """
    bg_idx: int
    speaker_idx: int
    left_card_idxs: tuple[int, ...]
    right_card_idxs: tuple[int, ...]
    caption_idxs: tuple[int, ...]
    models_row_idxs: tuple[int, ...]
    cta_idxs: tuple[int, ...]
    endcard_mockup_idxs: tuple[int, ...] = ()
    endcard_hero_idxs: tuple[int, ...] = ()
    sfx_idxs: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        layer_idxs = (
            *self.left_card_idxs, *self.right_card_idxs,
            *self.caption_idxs, *self.models_row_idxs, *self.cta_idxs,
            *self.endcard_mockup_idxs, *self.endcard_hero_idxs,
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
        ("cta_idxs", inputs.cta_idxs),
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
    if inputs.endcard_mockup_idxs and len(inputs.endcard_mockup_idxs) != n:
        raise ValueError(
            f"input-index map mismatch: {n} states vs "
            f"{len(inputs.endcard_mockup_idxs)} endcard_mockup_idxs"
        )
    if inputs.endcard_hero_idxs and len(inputs.endcard_hero_idxs) != n:
        raise ValueError(
            f"input-index map mismatch: {n} states vs "
            f"{len(inputs.endcard_hero_idxs)} endcard_hero_idxs"
        )

    # Validate sentinel placement: outro states must have non-outro layers as -1,
    # and non-outro states must have cta as -1.
    for i, st in enumerate(state_specs):
        is_outro = st.kind == "outro"
        for name, idxs, expected_sentinel in (
            ("left_card", inputs.left_card_idxs, is_outro),
            ("right_card", inputs.right_card_idxs, is_outro),
            ("caption", inputs.caption_idxs, is_outro),
            ("models_row", inputs.models_row_idxs, is_outro),
            ("cta", inputs.cta_idxs, not is_outro),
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
        if inputs.endcard_mockup_idxs:
            if (not is_outro) and inputs.endcard_mockup_idxs[i] != -1:
                raise ValueError(
                    f"state {i} ({st.kind}): endcard_mockup_idxs[{i}] should be -1 sentinel; "
                    f"got {inputs.endcard_mockup_idxs[i]}"
                )
            if is_outro and inputs.endcard_mockup_idxs[i] < 0:
                raise ValueError(
                    f"state {i} ({st.kind}): endcard_mockup_idxs[{i}] must be a real input "
                    f"index; got {inputs.endcard_mockup_idxs[i]}"
                )
        if inputs.endcard_hero_idxs:
            if (not is_outro) and inputs.endcard_hero_idxs[i] != -1:
                raise ValueError(
                    f"state {i} ({st.kind}): endcard_hero_idxs[{i}] should be -1 sentinel; "
                    f"got {inputs.endcard_hero_idxs[i]}"
                )
            if is_outro and inputs.endcard_hero_idxs[i] < 0:
                raise ValueError(
                    f"state {i} ({st.kind}): endcard_hero_idxs[{i}] must be a real input "
                    f"index; got {inputs.endcard_hero_idxs[i]}"
                )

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
        ("cta", inputs.cta_idxs, transitions.segment_boundary),
    ]
    if inputs.endcard_mockup_idxs:
        layer_specs_dispatch.append(
            ("endcard_mockup", inputs.endcard_mockup_idxs, transitions.segment_boundary)
        )
    if inputs.endcard_hero_idxs:
        layer_specs_dispatch.append(
            ("endcard_hero", inputs.endcard_hero_idxs, transitions.segment_boundary)
        )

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

    # Z-order chain: bg → left_card → right_card → speaker → caption → models_row → cta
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
    # → speaker
    filters.append(f"[{cur}][{inputs.speaker_idx}:v]overlay=format=auto[withSpk]")
    cur = "withSpk"
    # → caption
    cur = _overlay_chain_directional("cap", inputs.caption_idxs, cur, last=False)
    # → models_row
    cur = _overlay_chain_directional("mr", inputs.models_row_idxs, cur, last=False)
    # → endcard_mockup (if present)
    if inputs.endcard_mockup_idxs and any(idx >= 0 for idx in inputs.endcard_mockup_idxs):
        cur = _overlay_chain_directional(
            "endcard_mockup", inputs.endcard_mockup_idxs, cur, last=False,
        )
    # → endcard_hero (if present)
    if inputs.endcard_hero_idxs and any(idx >= 0 for idx in inputs.endcard_hero_idxs):
        cur = _overlay_chain_directional(
            "endcard_hero", inputs.endcard_hero_idxs, cur, last=False,
        )
    # → cta (final layer; rename last tag to vout)
    if any(idx >= 0 for idx in inputs.cta_idxs):
        cur = _overlay_chain_directional("cta", inputs.cta_idxs, cur, last=True)
    else:
        # No outro state — rename the last produced overlay's output to vout.
        last_filter = filters[-1]
        filters[-1] = last_filter.rsplit(f"[{cur}]", 1)[0] + "[vout]"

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
    cta_overlays: list[Path],
    endcard_mockup_overlays: list[Path] | None = None,
    endcard_hero_overlays: list[Path] | None = None,
    out: Path,
    transition_s: float = 0.6,
    blur_sigma: float = 24,
    fps: int = 25,
    sfx_paths: list[Path] | None = None,
    sfx_volume_db: float = -10.0,
) -> tuple[list[str], FilterInputs]:
    """Pure: build ffmpeg argv + matching FilterInputs.

    Each per-element overlay list has length len(state_specs); for states
    where the layer doesn't apply (e.g. cta on a non-outro state), the
    list entry's path is recorded but skipped — FilterInputs marks the
    slot with sentinel -1 so the filter graph skips it.
    """
    n = len(state_specs)
    for name, lst in (
        ("left_card_overlays", left_card_overlays),
        ("right_card_overlays", right_card_overlays),
        ("caption_overlays", caption_overlays),
        ("models_row_overlays", models_row_overlays),
        ("cta_overlays", cta_overlays),
    ):
        if len(lst) != n:
            raise ValueError(
                f"overlay count mismatch: {n} states vs {len(lst)} {name}"
            )
    if endcard_mockup_overlays is not None and len(endcard_mockup_overlays) != n:
        raise ValueError(
            f"overlay count mismatch: {n} states vs "
            f"{len(endcard_mockup_overlays)} endcard_mockup_overlays"
        )
    if endcard_hero_overlays is not None and len(endcard_hero_overlays) != n:
        raise ValueError(
            f"overlay count mismatch: {n} states vs "
            f"{len(endcard_hero_overlays)} endcard_hero_overlays"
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

    left_card_idxs = _emit_layer_inputs(left_card_overlays, skip_for_kind="outro")
    right_card_idxs = _emit_layer_inputs(right_card_overlays, skip_for_kind="outro")
    caption_idxs = _emit_layer_inputs(caption_overlays, skip_for_kind="outro")
    models_row_idxs = _emit_layer_inputs(models_row_overlays, skip_for_kind="outro")
    cta_idxs = _emit_layer_inputs(cta_overlays, skip_for_kind="non-outro")

    endcard_mockup_idxs: tuple[int, ...] = ()
    endcard_hero_idxs: tuple[int, ...] = ()
    if endcard_mockup_overlays is not None:
        endcard_mockup_idxs = _emit_layer_inputs(
            endcard_mockup_overlays, skip_for_kind="non-outro",
        )
    if endcard_hero_overlays is not None:
        endcard_hero_idxs = _emit_layer_inputs(
            endcard_hero_overlays, skip_for_kind="non-outro",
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
        cta_idxs=cta_idxs,
        endcard_mockup_idxs=endcard_mockup_idxs,
        endcard_hero_idxs=endcard_hero_idxs,
        sfx_idxs=tuple(sfx_idxs),
    )
    fc = build_filter_complex(
        state_specs, inputs,
        transitions=brief.compositor.transitions,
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
    left_card_overlays: list[Path],
    right_card_overlays: list[Path],
    caption_overlays: list[Path],
    models_row_overlays: list[Path],
    cta_overlays: list[Path],
    endcard_mockup_overlays: list[Path] | None = None,
    endcard_hero_overlays: list[Path] | None = None,
    out: Path,
    transition_s: float = 0.6,
    blur_sigma: float = 24,
    fps: int = 25,
    sfx_dir: Path | None = None,
) -> Path:
    """Run the ffmpeg compositor for a Brief + per-element overlay PNGs.

    Each `<element>_overlays[i]` corresponds to state i in
    ``brief_to_state_specs(brief, srt_cues)``. For states where a layer
    doesn't apply (cta on non-outro, cards/caption/models_row on outro),
    pass any path; FilterInputs marks the slot with sentinel -1 so the
    filter graph skips it.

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
    cmd, _ = build_compose_argv(
        brief=brief, state_specs=state_specs,
        matted_speaker=matted_speaker,
        left_card_overlays=left_card_overlays,
        right_card_overlays=right_card_overlays,
        caption_overlays=caption_overlays,
        models_row_overlays=models_row_overlays,
        cta_overlays=cta_overlays,
        endcard_mockup_overlays=endcard_mockup_overlays,
        endcard_hero_overlays=endcard_hero_overlays,
        sfx_paths=sfx_paths,
        sfx_volume_db=brief.compositor.sfx.volume_db,
        out=out, transition_s=transition_s, blur_sigma=blur_sigma, fps=fps,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True)
    return out
