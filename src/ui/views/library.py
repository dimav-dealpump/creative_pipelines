"""Asset Library page — browse clips, source videos, upload/ingest."""
from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path

import streamlit as st

from src.ui.pipeline_runner import PipelineRunner

logger = logging.getLogger(__name__)


def _get_runner() -> PipelineRunner:
    return st.session_state["pipeline_runner"]


def _render_scene_clips_tab() -> None:
    """Scene Clips tab: search + paginated list."""
    runner = _get_runner()

    col1, col2 = st.columns([3, 1])
    with col1:
        st.text_input(
            "Semantic search", key="lib_search_query",
            placeholder="e.g. person using laptop outdoors",
        )
    with col2:
        st.text_input(
            "Tags filter", key="lib_search_tags", placeholder="fashion,beauty",
        )

    if st.button("Search", key="lib_search_btn"):
        st.session_state["lib_clips_page"] = 1

    search_query = st.session_state.get("lib_search_query", "").strip()
    tags_filter = [
        t.strip()
        for t in st.session_state.get("lib_search_tags", "").split(",")
        if t.strip()
    ]

    if search_query:
        try:
            assets = runner.search_assets(
                search_query, tags=tags_filter or None, limit=50,
            )
        except Exception as e:
            st.error(f"Search failed: {e}")
            return
    else:
        page = st.session_state.get("lib_clips_page", 1)
        assets = runner.list_assets(page=page, page_size=20)

    if not assets:
        st.info("No assets found.")
        return

    for asset in assets:
        tags_display = ", ".join(asset.tags) if asset.tags else "none"
        header = (
            f"{asset.filename} — {asset.duration_seconds or 0:.1f}s — "
            f"[{tags_display}]"
        )
        with st.expander(header):
            if search_query:
                video_path = Path(asset.file_path)
                if video_path.exists():
                    st.video(str(video_path))
            col_a, col_b = st.columns(2)
            with col_a:
                st.write(f"**Scene type:** {asset.scene_type or 'N/A'}")
                st.write(f"**Duration:** {asset.duration_seconds or 0:.1f}s")
                st.write(f"**Resolution:** {asset.resolution_w}x{asset.resolution_h}")
            with col_b:
                st.write(f"**Source video:** {asset.source_video_id or 'N/A'}")
                if asset.start_sec is not None:
                    st.write(
                        f"**Timestamps:** {asset.start_sec:.1f}s – "
                        f"{asset.end_sec:.1f}s"
                    )
                st.write(f"**Tags:** {tags_display}")

    # Pagination (only for non-search mode)
    if not search_query:
        page = st.session_state.get("lib_clips_page", 1)
        col_l, col_m, col_r = st.columns([1, 2, 1])
        with col_l:
            if page > 1 and st.button("← Previous"):
                st.session_state["lib_clips_page"] = page - 1
                st.rerun()
        with col_m:
            st.write(f"Page {page}")
        with col_r:
            if len(assets) == 20 and st.button("Next →"):
                st.session_state["lib_clips_page"] = page + 1
                st.rerun()


def _render_source_videos_tab() -> None:
    """Source Videos tab: list with expand to see scenes."""
    runner = _get_runner()

    try:
        videos = runner.list_source_videos()
    except Exception as e:
        st.error(f"Failed to load source videos: {e}")
        return

    if not videos:
        st.info("No source videos ingested yet.")
        return

    for video in videos:
        ingested = (
            video.ingested_at.strftime("%Y-%m-%d %H:%M")
            if video.ingested_at else "unknown"
        )
        header = (
            f"{video.filename} — {video.duration_seconds or 0:.0f}s — "
            f"{video.scene_count} scenes — {ingested}"
        )
        with st.expander(header):
            if video.id:
                scenes = runner.get_scenes_for_source(video.id)
                if scenes:
                    scene_rows = [
                        {
                            "Filename": s.filename,
                            "Duration": f"{s.duration_seconds or 0:.1f}s",
                            "Scene Index": s.scene_index,
                        }
                        for s in scenes
                    ]
                    st.table(scene_rows)
                else:
                    st.write("No scene clips found.")

            st.markdown("**Re-ingest with new threshold:**")
            threshold = st.slider(
                "Threshold", 10.0, 50.0, 27.0, step=1.0,
                key=f"reingest_thresh_{video.id}",
            )
            if st.button("Re-ingest", key=f"reingest_btn_{video.id}"):
                try:
                    with st.spinner("Re-ingesting..."):
                        result = runner.reingest_source(video.id, threshold)
                    st.success(f"Re-ingested: {result.scene_count} scenes")
                    st.rerun()
                except Exception as e:
                    st.error(f"Re-ingest failed: {e}")


def _render_upload_section() -> None:
    """Upload / ingest section."""
    runner = _get_runner()

    st.subheader("Upload Assets")

    upload_mode = st.radio(
        "Ingest mode",
        ["Single Video", "Directory", "Pre-cut Clips"],
        horizontal=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        scene_type = st.text_input("Scene type (optional)", key="ingest_scene_type")
    with col2:
        tags_str = st.text_input(
            "Tags (comma-separated, optional)", key="ingest_tags",
        )

    tags = (
        [t.strip() for t in tags_str.split(",") if t.strip()]
        if tags_str else []
    )

    if upload_mode == "Single Video":
        uploaded = st.file_uploader(
            "Upload video", type=["mp4", "mov", "avi", "mkv", "webm"],
        )
        threshold = st.slider(
            "Scene detection threshold", 10.0, 50.0, 27.0, step=1.0,
        )

        if uploaded and st.button("Ingest"):
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    suffix=f"_{uploaded.name}", delete=False,
                ) as tmp:
                    tmp.write(uploaded.read())
                    tmp_path = Path(tmp.name)
                with st.spinner("Ingesting video..."):
                    result = runner.ingest_file(
                        tmp_path,
                        scene_type=scene_type or None,
                        tags=tags or None,
                        threshold=threshold,
                    )
                if result.skipped:
                    st.warning("Video already ingested (skipped).")
                else:
                    st.success(
                        f"Ingested: {result.scene_count} scenes detected"
                    )
            except Exception as e:
                st.error(f"Ingest failed: {e}")
            finally:
                if tmp_path and tmp_path.exists():
                    tmp_path.unlink()

    elif upload_mode == "Directory":
        dir_path = st.text_input(
            "Directory path", placeholder="/path/to/videos/",
        )
        threshold = st.slider(
            "Scene detection threshold", 10.0, 50.0, 27.0,
            step=1.0, key="dir_thresh",
        )

        if dir_path and st.button("Ingest Directory"):
            path = Path(dir_path)
            if not path.is_dir():
                st.error(f"Not a valid directory: {dir_path}")
            else:
                try:
                    with st.spinner("Ingesting directory..."):
                        results = runner.ingest_directory(
                            path,
                            scene_type=scene_type or None,
                            tags=tags or None,
                            threshold=threshold,
                        )
                    total_scenes = sum(
                        r.scene_count for r in results if not r.skipped
                    )
                    skipped = sum(1 for r in results if r.skipped)
                    st.success(
                        f"Ingested {len(results) - skipped} videos "
                        f"({total_scenes} scenes). Skipped: {skipped}"
                    )
                except Exception as e:
                    st.error(f"Directory ingest failed: {e}")

    elif upload_mode == "Pre-cut Clips":
        uploaded_files = st.file_uploader(
            "Upload pre-cut clips",
            type=["mp4", "mov", "avi", "mkv", "webm"],
            accept_multiple_files=True,
        )

        if uploaded_files and st.button("Ingest Clips"):
            tmp_dir = None
            try:
                tmp_dir = Path(tempfile.mkdtemp(prefix="precut_"))
                for f in uploaded_files:
                    (tmp_dir / f.name).write_bytes(f.read())
                with st.spinner("Ingesting pre-cut clips..."):
                    asset_ids = runner.ingest_precut_clips(
                        tmp_dir, tags=tags or None,
                    )
                st.success(f"Ingested {len(asset_ids)} clips")
            except Exception as e:
                st.error(f"Pre-cut ingest failed: {e}")
            finally:
                if tmp_dir and tmp_dir.exists():
                    shutil.rmtree(tmp_dir, ignore_errors=True)


def _render_storage_stats() -> None:
    """Storage stats at bottom."""
    runner = _get_runner()
    try:
        stats = runner.get_storage_stats()
        col1, col2, col3 = st.columns(3)
        col1.metric("Originals", f"{stats.get('originals_size_gb', 0):.2f} GB")
        col2.metric("Scenes", f"{stats.get('scenes_size_gb', 0):.2f} GB")
        col3.metric("Total", f"{stats.get('total_size_gb', 0):.2f} GB")
    except Exception as e:
        st.caption(f"Could not load storage stats: {e}")


def render_library_page() -> None:
    """Main entry point for the Asset Library page."""
    st.title("Asset Library")

    tab1, tab2 = st.tabs(["Scene Clips", "Source Videos"])

    with tab1:
        _render_scene_clips_tab()

    with tab2:
        _render_source_videos_tab()

    st.markdown("---")
    _render_upload_section()

    st.markdown("---")
    _render_storage_stats()
