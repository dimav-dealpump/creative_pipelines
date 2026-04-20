"""Asset Library page — browse clips, source videos, upload/ingest."""
from __future__ import annotations

import logging
import shutil
import tempfile
from io import BytesIO
from pathlib import Path

import streamlit as st

from src.config import settings as _settings
from src.ui.pipeline_runner import PipelineRunner

logger = logging.getLogger(__name__)


def _get_runner() -> PipelineRunner:
    return st.session_state["pipeline_runner"]


def _resolve_asset_video_path(file_path: str, filename: str) -> Path | None:
    """Resolve a stored asset file_path to an existing on-disk path, or None.

    Ingest stores ``file_path`` using whatever ``settings.assets_dir`` was set to
    at ingest time — ``./assets`` (relative) for local runs or ``/app/assets``
    (absolute) inside the container. A Streamlit container whose CWD differs
    from the ingest CWD would get FileNotFound on relative entries, so try a
    few candidates anchored on the currently-configured assets_dir before
    giving up.
    """
    p = Path(file_path)
    if p.is_absolute() and p.exists():
        return p.resolve()

    assets_dir = Path(_settings.assets_dir).resolve()
    candidates = [
        assets_dir.parent / file_path,      # e.g. /app + "assets/scenes/x.mp4"
        Path.cwd() / file_path,             # relative to current working dir
        assets_dir / "scenes" / filename,   # last-resort filename lookup
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return None


@st.cache_data(show_spinner=False)
def _thumbnail_png_bytes(path_str: str, mtime: float) -> bytes | None:
    """Extract first-frame PNG bytes for a video, cached by (path, mtime).

    Returns None on any extraction failure so the grid can render a placeholder.
    """
    from src.assets.embeddings import extract_frames
    try:
        frames = extract_frames(Path(path_str), num_frames=1)
        if not frames:
            return None
        buf = BytesIO()
        frames[0].save(buf, format="PNG")
        return buf.getvalue()
    except Exception as exc:
        logger.warning("Thumbnail extraction failed for %s: %s", path_str, exc)
        return None


def _list_characters_with_counts(runner: PipelineRunner):
    """Return list of (CharacterRecord, clip_count), sorted by count desc."""
    chars = runner.database.list_characters()
    out = []
    for c in chars:
        n = len(runner.database.get_assets_for_character(c.id))
        out.append((c, n))
    out.sort(key=lambda t: t[1], reverse=True)
    return out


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
                resolved = _resolve_asset_video_path(asset.file_path, asset.filename)
                if resolved:
                    st.video(str(resolved))
                else:
                    st.warning(f"File missing on disk: {asset.file_path}")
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

            # Character assignment row
            char_links = runner.database.get_characters_for_asset(asset.id)
            current_char = char_links[0][0] if char_links else None
            current_label = (
                f"{current_char.name} ({char_links[0][1]:.2f})"
                if current_char else "— unassigned —"
            )
            st.write(f"**Character:** {current_label}")

            all_chars = runner.database.list_characters()
            options = ["— unassigned —"] + [c.name for c in all_chars] + ["+ Create new"]
            current_idx = 0
            if current_char:
                try:
                    current_idx = 1 + [c.id for c in all_chars].index(current_char.id)
                except ValueError:
                    current_idx = 0
            picked = st.selectbox(
                "Assign character",
                options=options,
                index=current_idx,
                key=f"char_pick_{asset.id}",
            )
            if picked == "+ Create new":
                new_name = st.text_input(
                    "New character name", key=f"new_char_name_{asset.id}",
                    placeholder="e.g. Sarah",
                )
                if st.button("Create + assign", key=f"new_char_btn_{asset.id}") and new_name.strip():
                    from src.assets.database import CharacterRecord
                    if current_char:
                        runner.database.unlink_asset_from_character(asset.id, current_char.id)
                    new_id = runner.database.insert_character(
                        CharacterRecord(name=new_name.strip(), source_type="real")
                    )
                    runner.database.link_asset_to_character(asset.id, new_id, confidence=1.0)
                    st.success(f"Created '{new_name.strip()}' and assigned this clip.")
                    st.rerun()
            elif picked == "— unassigned —":
                if current_char and st.button("Unassign", key=f"unassign_btn_{asset.id}"):
                    runner.database.unlink_asset_from_character(asset.id, current_char.id)
                    st.rerun()
            else:
                # Picked an existing character
                idx = options.index(picked) - 1  # subtract "— unassigned —"
                target_char = all_chars[idx]
                if (current_char is None or current_char.id != target_char.id) and st.button(
                    f"Assign to {target_char.name}", key=f"assign_btn_{asset.id}"
                ):
                    if current_char:
                        runner.database.unlink_asset_from_character(asset.id, current_char.id)
                    runner.database.link_asset_to_character(asset.id, target_char.id, confidence=1.0)
                    st.rerun()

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


def _render_characters_tab() -> None:
    """Characters tab: grid of detected characters + detail view (rename, delete, merge)."""
    runner = _get_runner()
    chars_with_counts = _list_characters_with_counts(runner)

    if not chars_with_counts:
        st.info(
            "No characters yet. Run an ingest with face detection enabled — "
            "the system will auto-cluster recurring faces into 'Unknown Character' "
            "rows you can rename here."
        )
        return

    st.caption(f"{len(chars_with_counts)} character(s). Click a card to inspect or edit.")

    # Grid
    cols_per_row = 3
    for i in range(0, len(chars_with_counts), cols_per_row):
        cols = st.columns(cols_per_row)
        for col, (c, count) in zip(cols, chars_with_counts[i:i + cols_per_row]):
            with col:
                emoji = "👤" if c.source_type == "real" else ("🤖" if c.source_type == "ai_avatar" else "❓")
                st.markdown(f"### {emoji} {c.name}")
                st.caption(f"{c.source_type} · {count} clip{'s' if count != 1 else ''}")
                if st.button("Inspect", key=f"inspect_{c.id}"):
                    st.session_state["_inspect_character_id"] = str(c.id)
                    st.rerun()

    inspect_id = st.session_state.get("_inspect_character_id")
    if inspect_id:
        st.markdown("---")
        _render_character_detail(runner, inspect_id, chars_with_counts)


def _render_character_detail(runner: PipelineRunner, char_id_str: str, chars_with_counts) -> None:
    """Editable detail view for one character: rename, source_type, delete, merge."""
    import uuid as _uuid
    char_id = _uuid.UUID(char_id_str)
    char = runner.database.get_character(char_id)
    if char is None:
        st.warning("Character no longer exists.")
        st.session_state["_inspect_character_id"] = None
        return

    st.subheader(f"Character: {char.name}")
    if st.button("← Back to grid"):
        st.session_state["_inspect_character_id"] = None
        st.rerun()

    col_l, col_r = st.columns(2)
    with col_l:
        new_name = st.text_input("Name", value=char.name, key=f"edit_name_{char_id}")
    with col_r:
        types = ["real", "ai_avatar", "unknown"]
        new_source_type = st.radio(
            "Source type", options=types,
            index=types.index(char.source_type) if char.source_type in types else 2,
            key=f"edit_type_{char_id}",
            horizontal=True,
        )

    if st.button("Save changes", key=f"save_{char_id}"):
        runner.database.update_character(char_id, name=new_name, source_type=new_source_type)
        st.success("Saved.")
        st.rerun()

    # Linked clips — thumbnail grid with click-to-play + per-clip Unassign.
    st.markdown("**Linked clips**")
    asset_pairs = runner.database.get_assets_for_character(char_id)
    if not asset_pairs:
        st.caption("No clips linked.")
    else:
        st.caption(
            f"{len(asset_pairs)} clip(s), highest-confidence first. "
            "Click ▶ Play to preview full video; Unassign removes a misclustered clip."
        )

        # Inline preview for the currently-selected clip.
        play_key = f"_play_asset_{char_id}"
        playing_id = st.session_state.get(play_key)
        if playing_id:
            playing = next(
                (a for (a, _) in asset_pairs if str(a.id) == playing_id), None,
            )
            if playing is not None:
                resolved = _resolve_asset_video_path(playing.file_path, playing.filename)
                if resolved:
                    st.video(str(resolved))
                    c_info, c_close = st.columns([5, 1])
                    with c_info:
                        st.caption(
                            f"{playing.filename} — "
                            f"{playing.duration_seconds or 0:.2f}s — "
                            f"{(playing.start_sec or 0):.1f}s–{(playing.end_sec or 0):.1f}s"
                        )
                    with c_close:
                        if st.button("Close", key=f"close_preview_{char_id}"):
                            st.session_state.pop(play_key, None)
                            st.rerun()
                else:
                    st.warning(f"File missing on disk: {playing.file_path}")

        # Thumbnail grid — 3 columns.
        shown = asset_pairs[:50]
        cols_per_row = 3
        for row_start in range(0, len(shown), cols_per_row):
            cols = st.columns(cols_per_row)
            for col, (asset, conf) in zip(
                cols, shown[row_start : row_start + cols_per_row]
            ):
                with col:
                    resolved = _resolve_asset_video_path(asset.file_path, asset.filename)
                    if resolved:
                        thumb = _thumbnail_png_bytes(
                            str(resolved), resolved.stat().st_mtime
                        )
                        if thumb:
                            st.image(thumb, use_container_width=True)
                        else:
                            st.caption("(no thumbnail)")
                    else:
                        st.caption("⚠ file missing on disk")

                    display_name = (
                        asset.filename[:28] + "…"
                        if len(asset.filename) > 28 else asset.filename
                    )
                    st.caption(
                        f"**{display_name}**  \n"
                        f"conf {conf:.2f} • {asset.duration_seconds or 0:.1f}s"
                    )
                    bc1, bc2 = st.columns(2)
                    with bc1:
                        if st.button(
                            "▶ Play",
                            key=f"play_{char_id}_{asset.id}",
                            disabled=(resolved is None),
                            use_container_width=True,
                        ):
                            st.session_state[play_key] = str(asset.id)
                            st.rerun()
                    with bc2:
                        if st.button(
                            "Unassign",
                            key=f"char_detail_unassign_{char_id}_{asset.id}",
                            use_container_width=True,
                        ):
                            runner.database.unlink_asset_from_character(asset.id, char_id)
                            if st.session_state.get(play_key) == str(asset.id):
                                st.session_state.pop(play_key, None)
                            st.success(f"Unassigned {asset.filename}.")
                            st.rerun()

        if len(asset_pairs) > 50:
            st.caption(f"… and {len(asset_pairs) - 50} more (not shown).")

    # Face samples count (thumbnails deferred)
    samples = runner.database.get_face_samples(char_id)
    st.markdown(f"**Face samples:** {len(samples)}")

    st.markdown("---")
    st.markdown("**Danger zone**")

    # Merge into another
    other_chars = [(c, n) for (c, n) in chars_with_counts if c.id != char_id]
    if other_chars:
        merge_options = ["—"] + [f"{c.name} ({n} clips) [{str(c.id)[:8]}]" for (c, n) in other_chars]
        merge_pick = st.selectbox(
            "Merge into another character",
            options=merge_options,
            key=f"merge_pick_{char_id}",
        )
        if merge_pick != "—":
            idx = merge_options.index(merge_pick) - 1
            target_char, _ = other_chars[idx]
            confirm_key = f"merge_confirm_{char_id}"
            if st.button(f"Confirm merge → {target_char.name}", key=confirm_key, type="primary"):
                new_count = runner.database.merge_characters(char_id, target_char.id)
                st.success(f"Merged. {target_char.name} now has {new_count} clips.")
                st.session_state["_inspect_character_id"] = str(target_char.id)
                st.rerun()

    # Delete
    delete_key = f"delete_{char_id}"
    confirm_key = f"delete_confirm_{char_id}"
    if not st.session_state.get(confirm_key):
        if st.button("Delete character", key=delete_key):
            st.session_state[confirm_key] = True
            st.rerun()
    else:
        st.warning("This unlinks all clips and deletes face samples for this character.")
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("✓ Confirm delete", key=f"confirm_yes_{char_id}", type="primary"):
                runner.database.delete_character(char_id)
                st.session_state["_inspect_character_id"] = None
                st.session_state[confirm_key] = False
                st.success("Deleted.")
                st.rerun()
        with col_b:
            if st.button("Cancel", key=f"confirm_no_{char_id}"):
                st.session_state[confirm_key] = False
                st.rerun()


def render_library_page() -> None:
    """Main entry point for the Asset Library page."""
    st.title("Asset Library")

    tab1, tab2, tab3 = st.tabs(["Scene Clips", "Source Videos", "Characters"])

    with tab1:
        _render_scene_clips_tab()

    with tab2:
        _render_source_videos_tab()

    with tab3:
        _render_characters_tab()

    st.markdown("---")
    _render_upload_section()

    st.markdown("---")
    _render_storage_stats()
