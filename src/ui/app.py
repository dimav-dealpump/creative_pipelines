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

from src.config import PipelineTier  # noqa: E402
from src.pipeline.intermediates import cleanup_stale_intermediates  # noqa: E402
from src.ui.pipeline_runner import PipelineRunner, get_voice_meta, TTS_MODEL_OPTIONS  # noqa: E402
from src.ui.state import init_state  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class _ManagedRunner(PipelineRunner):
    """PipelineRunner with __del__ for st.cache_resource cleanup."""

    def __init__(self, tier: PipelineTier = PipelineTier.FAST) -> None:
        self._tier = tier
        super().__init__(tier=tier)

    def __del__(self) -> None:
        self.close()


@st.cache_resource
def get_runner(tier: str = PipelineTier.FAST.value) -> _ManagedRunner:
    """Create a PipelineRunner for the given tier (cached per-tier)."""
    return _ManagedRunner(tier=PipelineTier(tier))


ALLOWED_DOMAIN = "dealpump.co"


def _require_auth() -> None:
    """Block access for unauthenticated or non-domain users."""
    if not st.user.is_logged_in:
        st.title("Creative Pipeline")
        st.markdown("Sign in with your **@dealpump.co** Google account to continue.")
        st.login("google")
        st.stop()

    email = st.user.get("email", "")
    if not email.endswith(f"@{ALLOWED_DOMAIN}"):
        st.error(f"Access restricted to @{ALLOWED_DOMAIN} accounts.")
        st.logout()
        st.stop()


def main() -> None:
    st.set_page_config(
        page_title="Creative Pipeline",
        page_icon="🎬",
        layout="wide",
    )

    _require_auth()

    # Initialize session state
    init_state(st.session_state)

    # Store runner in session state for pages to access
    selected_tier = st.session_state.get("pipeline_tier", PipelineTier.FAST.value)
    st.session_state["pipeline_runner"] = get_runner(tier=selected_tier)
    if st.session_state.get("_first_load") is None:
        cleanup_stale_intermediates()
        st.session_state["_first_load"] = True

    runner: PipelineRunner = st.session_state["pipeline_runner"]

    # Page navigation
    page = st.sidebar.radio(
        "Navigation", ["Generate Ad", "Asset Library", "Asset Search"],
        label_visibility="collapsed",
    )

    # --- Sidebar settings ---
    st.sidebar.markdown("---")
    st.sidebar.header("Pipeline Settings")

    st.sidebar.selectbox("Platform", ["meta", "tiktok", "youtube_shorts"], key="platform")
    st.sidebar.selectbox("Caption Style", runner.get_caption_presets(), key="caption_style")

    voice_names = list(runner.get_voice_options().keys())
    _default_voice = next((i for i, n in enumerate(voice_names) if "Sarah" in n), 0)
    st.sidebar.selectbox("Voice", voice_names, index=_default_voice, key="voice_name")

    _voice_meta = get_voice_meta(st.session_state.get("voice_name", voice_names[0]))
    if _voice_meta:
        st.sidebar.caption(_voice_meta["description"])
        if _voice_meta.get("preview_url"):
            st.sidebar.audio(_voice_meta["preview_url"])

    tts_models = list(runner.get_tts_model_options().keys())
    st.sidebar.selectbox("TTS Model", tts_models, key="tts_model_name")

    voice_style_names = list(runner.get_voice_style_options().keys())
    _is_v3 = TTS_MODEL_OPTIONS.get(
        st.session_state.get("tts_model_name", "Eleven V3 (latest)"), ""
    ) == "eleven_v3"
    st.sidebar.selectbox(
        "Voice Style",
        voice_style_names,
        key="voice_style_name",
        disabled=not _is_v3,
    )
    if not _is_v3:
        st.sidebar.caption("Voice styles require Eleven V3")

    st.sidebar.slider("Target Duration (s)", 15, 60, 30, key="duration_target")
    st.sidebar.slider(
        "Style Consistency", 0.0, 1.0, 0.4, step=0.05, key="style_consistency",
    )
    st.sidebar.selectbox(
        "Anchor Mode", ["first_clip", "reference_clip", "average"], key="anchor_mode",
    )

    if st.session_state.get("anchor_mode") == "reference_clip":
        st.sidebar.text_input("Reference Video Path", key="reference_path")

    # --- Quality Tier selector ---
    _TIER_OPTIONS: dict[str, str] = {
        "Fast (default)": PipelineTier.FAST.value,
        "Aligned (higher quality, slower)": PipelineTier.ALIGNED.value,
    }
    _tier_label = st.sidebar.radio(
        "Quality Tier",
        list(_TIER_OPTIONS.keys()),
        index=0,
        key="pipeline_tier_label",
        help="Aligned mode adds ~60-90s per ad via shot planning and vision-based clip reranking.",
    )
    selected_tier = _TIER_OPTIONS[_tier_label]
    st.session_state["pipeline_tier"] = selected_tier

    if selected_tier == PipelineTier.ALIGNED.value:
        st.sidebar.info(
            "Aligned mode makes ~5-15 Gemini vision calls per ad. "
            "Estimated cost: **$0.02-0.05 per ad**."
        )
    # --- end Quality Tier ---

    st.sidebar.text_input("Tags (comma-separated)", key="tags_input")

    # --- Route to page ---
    if page == "Generate Ad":
        from src.ui.views.generate import render_generate_page
        render_generate_page()
    elif page == "Asset Library":
        from src.ui.views.library import render_library_page
        render_library_page()
    elif page == "Asset Search":
        from src.ui.views.search import render_search_page
        render_search_page()


main()
