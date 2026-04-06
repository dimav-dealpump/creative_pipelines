"""Asset Search page — semantic search with scores and video previews."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.ui.pipeline_runner import PipelineRunner


def _get_runner() -> PipelineRunner:
    return st.session_state["pipeline_runner"]


def _score_color(score: float) -> str:
    """Return a color string based on similarity score thresholds."""
    if score >= 0.7:
        return "green"
    if score >= 0.4:
        return "orange"
    return "red"


def render_search_page() -> None:
    """Main entry point for the Asset Search page."""
    st.title("Asset Search")
    st.caption("Search ingested assets by text query. Results ranked by content similarity.")

    runner = _get_runner()

    # --- Search controls ---
    query = st.text_input(
        "Search query",
        key="search_query",
        placeholder="e.g. person walking on beach at sunset",
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        result_count = st.select_slider(
            "Results", options=[10, 20, 30, 50], value=30, key="search_result_count",
        )
    with col2:
        tags_input = st.text_input(
            "Tags filter (optional)", key="search_tags", placeholder="fashion,beauty",
        )

    tags = [t.strip() for t in tags_input.split(",") if t.strip()] if tags_input else None

    search_clicked = st.button("Search", key="search_btn")

    # Only re-execute search on explicit button click; otherwise show cached results
    if search_clicked:
        if not query.strip():
            st.warning("Enter a search query.")
            return
        with st.spinner("Searching..."):
            try:
                results = runner.search_assets_with_scores(
                    query.strip(), tags=tags, limit=result_count,
                )
            except Exception as e:
                st.error(f"Search failed: {e}")
                return
        st.session_state["search_results"] = results
    else:
        results = st.session_state.get("search_results")

    if not results:
        st.info("No matching assets found.")
        return

    st.markdown(f"**{len(results)} results** for: _{query.strip()}_")
    st.markdown("---")

    # --- Render results ---
    for i, (asset, score) in enumerate(results):
        color = _score_color(score)
        col_video, col_info = st.columns([1, 1])

        with col_video:
            video_path = Path(asset.file_path)
            if video_path.exists():
                st.video(str(video_path))
            else:
                st.warning(f"File not found: {asset.file_path}")

        with col_info:
            st.markdown(
                f"### :{color}[{score:.3f}]",
            )
            st.write(f"**{asset.filename}**")
            st.write(f"Duration: {asset.duration_seconds or 0:.1f}s")
            st.write(
                f"Resolution: {asset.resolution_w or '?'}x{asset.resolution_h or '?'}"
            )
            tags_display = ", ".join(asset.tags) if asset.tags else "none"
            st.write(f"Tags: {tags_display}")

        if i < len(results) - 1:
            st.markdown("---")
