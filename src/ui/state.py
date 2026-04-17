"""Session state helpers for the Streamlit UI."""
from __future__ import annotations

from typing import Any

from src.config import PipelineTier

# Default values for all session state keys
_DEFAULTS: dict[str, Any] = {
    "wizard_step": 1,
    "creative_brief": None,
    "processed_brief": None,
    "edited_segments": None,
    "selection_result": None,
    "render_result": None,
    "running": False,
    "lib_clips_page": 1,
    "lib_search_query": "",
    "lib_search_tags": "",
    "generated_video_id": None,
    "intermediate_id": None,
    "_editing_captions": False,
    "pipeline_tier": PipelineTier.FAST.value,  # "fast"
    "selected_character_id": None,
    "character_consistency": False,
}

# Keys to clear when resetting to a given step
_CLEAR_FROM_STEP: dict[int, list[str]] = {
    1: ["creative_brief", "processed_brief", "edited_segments",
        "selection_result", "render_result", "download_video_bytes", "generated_video_id",
        "intermediate_id", "_editing_captions"],
    2: ["selection_result", "render_result", "download_video_bytes", "generated_video_id",
        "intermediate_id", "_editing_captions"],
    3: ["render_result", "download_video_bytes", "generated_video_id", "intermediate_id",
        "_editing_captions"],
}


def init_state(state: dict) -> None:
    """Initialize session state with defaults. Preserves existing values."""
    for key, default in _DEFAULTS.items():
        if key not in state:
            state[key] = default


def reset_to_step(state: dict, step: int) -> None:
    """Reset wizard to a given step, clearing downstream state."""
    state["wizard_step"] = step
    state["running"] = False
    for key in _CLEAR_FROM_STEP.get(step, []):
        state[key] = None
