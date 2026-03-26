"""Streamlit app entry point — page config, sidebar, routing."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

# Ensure the project root is on sys.path so `src.*` imports work
# when Streamlit runs this file directly.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st  # noqa: E402

from src.ui.pipeline_runner import PipelineRunner  # noqa: E402
from src.ui.state import init_state  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class _ManagedRunner(PipelineRunner):
    """PipelineRunner with __del__ for st.cache_resource cleanup."""

    def __del__(self) -> None:
        self.close()


@st.cache_resource
def get_runner() -> _ManagedRunner:
    """Create a singleton PipelineRunner (cached across reruns, auto-cleanup)."""
    return _ManagedRunner()


def main() -> None:
    st.set_page_config(
        page_title="Creative Pipeline",
        page_icon="🎬",
        layout="wide",
    )

    # Initialize session state
    init_state(st.session_state)

    # Store runner in session state for pages to access
    if st.session_state.get("pipeline_runner") is None:
        st.session_state["pipeline_runner"] = get_runner()

    runner: PipelineRunner = st.session_state["pipeline_runner"]

    # Page navigation
    page = st.sidebar.radio(
        "Navigation", ["Generate Ad", "Asset Library"], label_visibility="collapsed",
    )

    # --- Sidebar settings ---
    st.sidebar.markdown("---")
    st.sidebar.header("Pipeline Settings")

    st.sidebar.selectbox("Platform", ["meta", "tiktok", "youtube_shorts"], key="platform")
    st.sidebar.selectbox("Caption Style", runner.get_caption_presets(), key="caption_style")

    voice_names = list(runner.get_voice_options().keys())
    st.sidebar.selectbox("Voice", voice_names, key="voice_name")

    st.sidebar.slider("Target Duration (s)", 15, 60, 30, key="duration_target")
    st.sidebar.slider(
        "Style Consistency", 0.0, 1.0, 0.4, step=0.05, key="style_consistency",
    )
    st.sidebar.selectbox(
        "Anchor Mode", ["first_clip", "reference_clip", "average"], key="anchor_mode",
    )

    if st.session_state.get("anchor_mode") == "reference_clip":
        st.sidebar.text_input("Reference Video Path", key="reference_path")

    st.sidebar.text_input("Tags (comma-separated)", key="tags_input")

    transition_options = ["None"] + runner.get_transition_types()
    st.sidebar.selectbox("Transition", transition_options, key="transition")

    if st.session_state.get("transition", "None") != "None":
        st.sidebar.slider(
            "Transition Duration (s)", 0.1, 2.0, 0.5, step=0.1, key="transition_duration",
        )

    # --- Route to page ---
    if page == "Generate Ad":
        from src.ui.pages.generate import render_generate_page
        render_generate_page()
    elif page == "Asset Library":
        from src.ui.pages.library import render_library_page
        render_library_page()


main()
