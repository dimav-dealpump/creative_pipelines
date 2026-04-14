"""Step 3 helper widgets — clip cards, replacement panel, per-clip transitions."""
from __future__ import annotations

import streamlit as st


# ---------------------------------------------------------------------------
# Judge score badge helper (pure function — no Streamlit; unit-testable)
# ---------------------------------------------------------------------------

def _judge_score_badge(score: float | None, threshold: float = 0.65) -> tuple[str, str]:
    """Return ``(label, color)`` for a judge score badge.

    Tiers:
      - score >= 0.85                 → green  ("High confidence")
      - threshold <= score < 0.85     → orange ("Moderate")
      - 0 <= score < threshold        → red    ("Low confidence — review")
      - score is None                 → gray   ("No judge / Fast tier")
    """
    if score is None:
        return "no judge", "gray"
    if score >= 0.85:
        return f"{score:.2f}", "green"
    if score >= threshold:
        return f"{score:.2f}", "orange"
    return f"{score:.2f}", "red"


# ---------------------------------------------------------------------------
# Clip card
# ---------------------------------------------------------------------------

def _estimate_voiceover_slice(
    segment_text: str,
    clip_durations: list[float],
    clip_index: int,
) -> str:
    """Estimate which portion of the voiceover text plays during a given clip."""
    words = segment_text.split()
    if not words or not clip_durations:
        return ""
    total_dur = sum(clip_durations)
    if total_dur <= 0:
        return ""
    # Calculate word boundaries for each clip based on duration proportion
    start_word = 0
    for i in range(clip_index):
        frac = clip_durations[i] / total_dur
        start_word += round(frac * len(words))
    frac = clip_durations[clip_index] / total_dur
    end_word = start_word + round(frac * len(words))
    # Clamp
    start_word = min(start_word, len(words))
    end_word = min(end_word, len(words))
    if start_word >= end_word:
        return ""
    return " ".join(words[start_word:end_word])


def render_clip_card(
    asset,
    content_score: float,
    style_score: float,
    clip_key: str,
    voiceover_slice: str = "",
    shot: "Shot | None" = None,
    judge_score: float | None = None,
    judge_review_threshold: float = 0.65,
) -> bool:
    """Render a single clip card with video preview and scores.

    Returns True when the Replace button is clicked.

    Phase 2c additions (all optional, default preserves pre-2c behavior):
    - ``shot``: when set, renders a ``🎬 Shot: "..."`` narration excerpt caption.
    - ``judge_score``: when set, appends a colored judge badge to the scores line.
    - ``judge_review_threshold``: score below this triggers a ``⚠️`` warning caption.
    """
    col_video, col_info = st.columns([1, 3])
    with col_video:
        try:
            st.video(asset.file_path)
        except Exception:
            st.caption(f"[{asset.filename}]")
    with col_info:
        if voiceover_slice:
            st.markdown(f':blue["{voiceover_slice}"]')
        if shot is not None:
            excerpt = shot.narration_excerpt[:60]
            if len(shot.narration_excerpt) > 60:
                excerpt += "…"
            st.caption(f'🎬 Shot: "{excerpt}"')
        st.caption(f"{asset.filename}")
        dur = asset.duration_seconds or 0.0
        label, color = _judge_score_badge(judge_score, judge_review_threshold)
        st.caption(
            f"Duration: {dur:.1f}s  ·  "
            f"Content: {content_score:.2f}  ·  "
            f"Style: {style_score:.2f}  ·  "
            f"Judge: :{color}[{label}]"
        )
        if judge_score is not None and judge_score < judge_review_threshold:
            st.caption(
                "⚠️ Judge confidence below threshold — review this clip before rendering."
            )
        replace_clicked = st.button("Replace", key=f"replace_{clip_key}")
    return replace_clicked


# ---------------------------------------------------------------------------
# Replacement helpers
# ---------------------------------------------------------------------------

def _do_replacement(
    selection,
    segment_index: int,
    clip_index: int,
    new_asset,
    duration_override: float | None = None,
) -> None:
    """Swap a clip via the pipeline runner and rerun."""
    runner = st.session_state["pipeline_runner"]
    query_embeddings = selection.query_embeddings_per_segment[segment_index]
    style_anchor = selection.style_anchor_embedding

    updated = runner.replace_clip_in_selection(
        selection,
        segment_index,
        clip_index,
        new_asset,
        query_embeddings,
        style_anchor,
        duration_override=duration_override,
    )
    st.session_state["selection_result"] = updated
    st.rerun()


def render_replacement_panel(
    segment_index: int,
    clip_index: int,
    sa,
    selection,
) -> None:
    """Show alternative / search tabs for replacing a clip."""
    # Header with close button
    col_header, col_close = st.columns([6, 1])
    with col_header:
        st.markdown("**Replace clip**")
    with col_close:
        if st.button("✕", key=f"close_panel_{segment_index}_{clip_index}"):
            st.session_state[f"replacing_seg{segment_index}"] = None
            st.rerun()

    # Capture the ORIGINAL clip duration at initial selection time — this is
    # what the voiceover-slice estimate is anchored to. Fall back to the
    # current asset's duration if the list isn't populated (backward-compat).
    if clip_index < len(sa.initial_clip_durations) and sa.initial_clip_durations[clip_index] > 0:
        original_duration = sa.initial_clip_durations[clip_index]
    else:
        current_asset = sa.assets[clip_index]
        original_duration = current_asset.duration_seconds or 0.0

    tab_alt, tab_search = st.tabs(["Alternatives", "Search"])

    # --- Alternatives tab ---
    with tab_alt:
        if clip_index < len(sa.alternatives) and sa.alternatives[clip_index]:
            alts = sa.alternatives[clip_index]
            alt_cs = (
                sa.per_alternative_content_scores[clip_index]
                if clip_index < len(sa.per_alternative_content_scores)
                else []
            )
            alt_ss = (
                sa.per_alternative_style_scores[clip_index]
                if clip_index < len(sa.per_alternative_style_scores)
                else []
            )
            for k, alt_asset in enumerate(alts):
                c_score = alt_cs[k] if k < len(alt_cs) else 0.0
                s_score = alt_ss[k] if k < len(alt_ss) else 0.0
                col_v, col_d = st.columns([1, 2])
                with col_v:
                    try:
                        st.video(alt_asset.file_path)
                    except Exception:
                        st.caption(f"[{alt_asset.filename}]")
                with col_d:
                    st.markdown(f"**{alt_asset.filename}**")
                    dur = alt_asset.duration_seconds or 0.0
                    st.caption(
                        f"Duration: {dur:.1f}s  ·  "
                        f"Content: {c_score:.2f}  ·  "
                        f"Style: {s_score:.2f}"
                    )
                    btn_col1, btn_col2 = st.columns(2)
                    with btn_col1:
                        if st.button(
                            f"Use full ({dur:.1f}s)",
                            key=f"alt_full_{segment_index}_{clip_index}_{k}",
                        ):
                            _do_replacement(
                                selection, segment_index, clip_index, alt_asset,
                            )
                    with btn_col2:
                        if dur > original_duration > 0:
                            if st.button(
                                f"Match ({original_duration:.1f}s)",
                                key=f"alt_match_{segment_index}_{clip_index}_{k}",
                            ):
                                _do_replacement(
                                    selection, segment_index, clip_index, alt_asset,
                                    duration_override=original_duration,
                                )
        else:
            st.info("No pre-computed alternatives available for this clip.")

    # --- Search tab ---
    with tab_search:
        search_key = f"search_{segment_index}_{clip_index}"
        query = st.text_input("Search query", key=f"{search_key}_q")
        if st.button("Search", key=f"{search_key}_btn"):
            if query.strip():
                runner = st.session_state["pipeline_runner"]
                results = runner.search_assets_with_scores(query.strip())
                st.session_state[f"{search_key}_results"] = results
            else:
                st.warning("Enter a search query.")

        results = st.session_state.get(f"{search_key}_results")
        if results:
            for r_idx, (r_asset, r_score) in enumerate(results):
                col_v, col_d = st.columns([1, 2])
                with col_v:
                    try:
                        st.video(r_asset.file_path)
                    except Exception:
                        st.caption(f"[{r_asset.filename}]")
                with col_d:
                    st.markdown(f"**{r_asset.filename}**")
                    dur = r_asset.duration_seconds or 0.0
                    st.caption(f"Duration: {dur:.1f}s  ·  Content: {r_score:.2f}")
                    btn_col1, btn_col2 = st.columns(2)
                    with btn_col1:
                        if st.button(
                            f"Use full ({dur:.1f}s)",
                            key=f"{search_key}_full_{r_idx}",
                        ):
                            _do_replacement(
                                selection, segment_index, clip_index, r_asset,
                            )
                    with btn_col2:
                        if dur > original_duration > 0:
                            if st.button(
                                f"Match ({original_duration:.1f}s)",
                                key=f"{search_key}_match_{r_idx}",
                            ):
                                _do_replacement(
                                    selection, segment_index, clip_index, r_asset,
                                    duration_override=original_duration,
                                )


# ---------------------------------------------------------------------------
# Per-clip transition row
# ---------------------------------------------------------------------------

def render_clip_transition_row(
    global_clip_index: int,
    default_transition: str,
    show_selectors: bool,
) -> dict | None:
    """Render a transition indicator or selector between clips.

    Returns ``{"clip_index": global_clip_index, "transition": selected}`` when
    an override is chosen, or *None* when no override is active.
    """
    overrides = st.session_state.get("clip_transition_overrides") or []
    current = default_transition
    for ov in overrides:
        if ov and ov.get("clip_index") == global_clip_index:
            current = ov["transition"]
            break

    if not show_selectors:
        st.caption(f"↕ {current}")
        return {"clip_index": global_clip_index, "transition": current} if current != default_transition else None

    # Full selector — reuse generate.py's helper with a string key to avoid
    # collisions with the segment-level selectors.
    from src.ui.views.generate import _render_transition_selector

    selected = _render_transition_selector(
        index=f"clip_{global_clip_index}",
        default_transition=default_transition,
    )
    if selected is not None:
        return {"clip_index": global_clip_index, "transition": selected}
    return None


# ---------------------------------------------------------------------------
# Segment-level clip renderer
# ---------------------------------------------------------------------------

def render_segment_clips(
    segment_index: int,
    sa,
    selection,
    default_transition: str | None,
    global_clip_offset: int,
) -> list[dict]:
    """Render all clips for one segment with cards, replacement, transitions.

    Returns a list of clip-transition override dicts (may be empty).
    """
    clip_overrides: list[dict] = []

    # Phase 2c: rewritten segment badge
    if (
        sa.rewritten_segments is not None
        and segment_index in sa.rewritten_segments
    ):
        st.markdown(
            "🔄 **Rewritten**",
            help="Narration for this segment was rewritten to improve clip availability.",
        )

    # Show segment context: voiceover text and search queries
    st.markdown(f"*{sa.segment.segment_text}*")
    queries = ", ".join(sa.segment.visual_search_queries)
    st.caption(f"Search queries: {queries}")

    # "Customize transitions" checkbox — only when >1 clip and a default is set
    show_trans = False
    if len(sa.assets) > 1 and default_transition is not None:
        show_trans = st.checkbox(
            "Customize clip transitions",
            key=f"seg_{segment_index}_custom_trans",
        )

    replacing_key = f"replacing_seg{segment_index}"

    # Pre-compute clip durations for voiceover slicing
    clip_durations = [a.duration_seconds or 0.0 for a in sa.assets]

    for j, asset in enumerate(sa.assets):
        cs = sa.per_asset_content_scores[j] if j < len(sa.per_asset_content_scores) else 0.0
        ss = sa.per_asset_style_scores[j] if j < len(sa.per_asset_style_scores) else 0.0
        clip_key = f"s{segment_index}_c{j}"
        is_replacing = st.session_state.get(replacing_key) == j
        vo_slice = _estimate_voiceover_slice(sa.segment.segment_text, clip_durations, j)

        # Phase 2c: extract shot and judge score for badge/excerpt rendering
        from src.config import settings as _settings
        shot = (
            sa.shots[j]
            if sa.shots is not None and j < len(sa.shots)
            else None
        )
        judge_score = (
            sa.per_asset_judge_scores[j]
            if sa.per_asset_judge_scores and j < len(sa.per_asset_judge_scores)
            else None
        )

        if is_replacing:
            # Side-by-side: clip card on left, replacement panel on right
            col_left, col_right = st.columns([2, 3])
            with col_left:
                replace_clicked = render_clip_card(
                    asset, cs, ss, clip_key,
                    voiceover_slice=vo_slice,
                    shot=shot,
                    judge_score=judge_score,
                    judge_review_threshold=_settings.judge_review_threshold,
                )
            with col_right:
                render_replacement_panel(segment_index, j, sa, selection)
        else:
            replace_clicked = render_clip_card(
                asset, cs, ss, clip_key,
                voiceover_slice=vo_slice,
                shot=shot,
                judge_score=judge_score,
                judge_review_threshold=_settings.judge_review_threshold,
            )

        if replace_clicked:
            # Toggle: click again to collapse
            if is_replacing:
                st.session_state[replacing_key] = None
            else:
                st.session_state[replacing_key] = j
            st.rerun()

        # Transition row between clips (not after the last one)
        if j < len(sa.assets) - 1 and default_transition is not None:
            global_idx = global_clip_offset + j
            ov = render_clip_transition_row(global_idx, default_transition, show_trans)
            if ov is not None:
                clip_overrides.append(ov)

    # Score legend
    st.caption(
        "**Content Score** — how well the clip matches the segment's search query (higher = better match). "
        "**Style Score** — how visually similar the clip is to the style anchor (higher = more consistent look). "
        "Both are tech scores from 0 to 1."
    )

    return clip_overrides
