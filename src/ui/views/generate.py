"""Generate Ad page — 4-step wizard with human checkpoints."""
from __future__ import annotations

import logging
import random
import time
from pathlib import Path

import streamlit as st

from src.captions.ass_generator import (
    CAPTION_PRESETS, CAPTION_FONTS, CaptionStyle, rgb_hex_to_ass, ass_to_rgb_hex,
)
from src.ffmpeg.music_mixer import DEFAULT_MUSIC_DIR, probe_duration, discover_music
from src.pipeline.llm_provider import LLMOverloadedError
from src.ffmpeg.transitions import CURATED_TRANSITIONS, TRANSITION_CATEGORIES
from src.ui.pipeline_runner import (
    CreativeBrief, PipelineRunner, ScriptSegment, StyleConfig,
    VOICE_OPTIONS, TTS_MODEL_OPTIONS, VOICE_STYLE_OPTIONS,
    recompute_segment_budgets,
)
from src.ui.state import reset_to_step
from src.voiceover.segment_mapper import map_words_to_segments

_TRANSITION_GIF_DIR = Path(__file__).resolve().parent.parent / "static" / "transitions"

_POSITION_MAP = {"Bottom": "bottom", "Center": "center", "Top": "top"}
_POSITION_REVERSE = {v: k for k, v in _POSITION_MAP.items()}

logger = logging.getLogger(__name__)


def _get_runner() -> PipelineRunner:
    return st.session_state["pipeline_runner"]


def _cleanup_render() -> None:
    """Delete the rendered video file if it exists and hasn't been approved."""
    if st.session_state.get("_video_approved"):
        return  # user approved this video, keep it
    result = st.session_state.get("render_result")
    if result and hasattr(result, "output_path") and result.output_path.exists():
        try:
            result.output_path.unlink()
            logger.info("Cleaned up rendered video: %s", result.output_path)
        except OSError:
            logger.debug("Failed to delete %s", result.output_path, exc_info=True)
    st.session_state["_video_approved"] = False


def _parse_tags() -> list[str]:
    raw = st.session_state.get("tags_input", "")
    return [t.strip() for t in raw.split(",") if t.strip()]


# ---------------------------------------------------------------------------
# Generation pipeline orchestrator — extracted so unit tests can assert the
# ordering of runner calls (process_brief happens in Step 1; this helper
# picks up with the edited processed_for_selection and runs the
# pre-TTS script-aware rewrite → VO → aligned selection sequence).
# ---------------------------------------------------------------------------

def _run_generation_pipeline(
    runner,
    processed_for_selection,
    brief,
    full_script: str,
    voice_id: str,
    output_dir: Path,
    tts_model: str,
    progress_callback=None,
):
    """Run the post-edit generation sequence.

    Order: run_script_aware_rewrite → generate_voiceover → run_aligned_selection.
    The script-aware rewrite may mutate ``processed_for_selection.segments``
    in place; ``flagged_segment_ids`` from the rewrite result are threaded
    into the selection call so downstream review markers end up on the
    matching SegmentAssets.

    ``full_script`` is passed to TTS verbatim — callers must rebuild it
    from ``processed_for_selection.segments`` AFTER any Streamlit-side
    edits but BEFORE invoking this helper if they want rewrites to
    influence the spoken script.

    Returns: (selection, vo_result, processed_out, shot_plan, script_aware_result)
    """
    script_aware_result = runner.run_script_aware_rewrite(
        processed_for_selection, brief,
    )
    vo_result = runner.generate_voiceover(
        full_script=full_script,
        voice_id=voice_id,
        output_dir=output_dir,
        model_id=tts_model,
    )
    selection, vo_result, processed_out, shot_plan = runner.run_aligned_selection(
        processed_for_selection, vo_result, brief,
        progress_callback=progress_callback,
        flagged_segment_ids=script_aware_result.flagged_segment_ids,
    )
    return selection, vo_result, processed_out, shot_plan, script_aware_result


# ---------------------------------------------------------------------------
# Form persistence — Streamlit removes widget keys when widgets aren't
# rendered, so we save/restore form values in _form (step 1) and
# _form_segments (step 2) dicts that persist across step navigation.
# ---------------------------------------------------------------------------

def _save_step1_form() -> None:
    """Persist step 1 widget values."""
    st.session_state["_form"] = {
        "brief_mode": st.session_state.get("brief_mode", "Structured"),
        "verbatim_mode": st.session_state.get("verbatim_mode", False),
        "script_aware_mode": st.session_state.get("script_aware_mode", False),
        "hook_text": st.session_state.get("hook_text", ""),
        "body_text": st.session_state.get("body_text", ""),
        "cta_text": st.session_state.get("cta_text", ""),
        "brief_freeform": st.session_state.get("brief_freeform", ""),
        "creative_direction": st.session_state.get("creative_direction", ""),
        "default_transition": st.session_state.get("default_transition", "Random"),
        "transition_duration": st.session_state.get("transition_duration", 0.3),
        "music_track": st.session_state.get("music_track", "None"),
        "music_volume": st.session_state.get("music_volume", 20),
        "music_duck": st.session_state.get("music_duck", True),
        "music_loop": st.session_state.get("music_loop", True),
        "music_fade": st.session_state.get("music_fade", 2.0),
        "music_trim_start": st.session_state.get("music_trim_start", 0.0),
        "music_trim_end": st.session_state.get("music_trim_end", None),
        "cut_rhythm_enabled": st.session_state.get("cut_rhythm_enabled", False),
        "cut_rhythm_value": st.session_state.get("cut_rhythm_value", 1.0),
        "caption_font_name": st.session_state.get("caption_font_name"),
        "caption_font_size": st.session_state.get("caption_font_size"),
        "caption_position": _POSITION_MAP.get(
            st.session_state.get("caption_position_display", "Bottom"), "bottom"
        ),
        "caption_text_color": rgb_hex_to_ass(
            st.session_state.get("caption_text_color_picker", "#FFFFFF")
        ) if st.session_state.get("caption_text_color_picker") else None,
        "caption_outline_color": rgb_hex_to_ass(
            st.session_state.get("caption_outline_color_picker", "#000000")
        ) if st.session_state.get("caption_outline_color_picker") else None,
        "caption_outline_width": st.session_state.get("caption_outline_width"),
        "caption_animation": "word" if st.session_state.get("caption_animation_radio") == "Word highlight" else "none",
        "caption_highlight_color": rgb_hex_to_ass(
            st.session_state.get("caption_highlight_color_picker", "#FFFF00")
        ) if st.session_state.get("caption_highlight_color_picker") else None,
        "caption_use_box": st.session_state.get("caption_use_box", False),
        "caption_back_color": rgb_hex_to_ass(
            st.session_state.get("caption_back_color_picker", "#000000")
        ) if st.session_state.get("caption_back_color_picker") else None,
    }


def _save_step2_form() -> None:
    """Persist step 2 widget values (segment edits)."""
    segments = st.session_state.get("processed_brief")
    if not segments:
        return
    char_on = bool(
        st.session_state.get("character_consistency")
        and st.session_state.get("selected_character_id")
    )
    saved = []
    for i in range(len(segments.segments)):
        entry = {
            "text": st.session_state.get(f"seg_text_{i}", ""),
            "queries": st.session_state.get(f"seg_queries_{i}", ""),
            "duration": st.session_state.get(f"seg_duration_{i}", 5.0),
            "style_hint": st.session_state.get(f"seg_style_{i}", ""),
        }
        # Only persist requires_character while character mode is on. When off,
        # _seg_form_val falls back to the LLM pre-fill on seg.requires_character.
        if char_on:
            entry["requires_character"] = st.session_state.get(
                f"seg_requires_char_{i}",
                segments.segments[i].requires_character,
            )
        saved.append(entry)
    st.session_state["_form_segments"] = saved


def _form_val(key: str, default: str = "") -> str:
    """Get a saved step 1 form value."""
    return st.session_state.get("_form", {}).get(key, default)


def _seg_form_val(idx: int, key: str, fallback):
    """Get a saved step 2 segment form value."""
    segs = st.session_state.get("_form_segments") or []
    if idx < len(segs):
        return segs[idx].get(key, fallback)
    return fallback


def _render_caption_form(
    preset_key: str = "bold_white",
    defaults: dict | None = None,
    key_prefix: str = "",
) -> None:
    """Render caption customization widgets.

    Args:
        preset_key: Caption preset to use as baseline.
        defaults: Override dict of saved form values (same keys as _form caption fields).
        key_prefix: Prefix for widget keys to avoid collisions (e.g. "reedit_").
    """
    _preset = CAPTION_PRESETS.get(preset_key, CaptionStyle.BOLD_WHITE)

    def _val(key: str, default):
        if defaults is not None:
            return defaults.get(key, default)
        return _form_val(key, default)

    _font_names = list(CAPTION_FONTS.keys())
    _saved_font = _val("caption_font_name", _preset.font_name)
    _font_idx = _font_names.index(_saved_font) if _saved_font in _font_names else 0
    st.selectbox(
        "Font", _font_names, index=_font_idx,
        key=f"{key_prefix}caption_font_name",
    )

    st.slider(
        "Font size", 24, 100,
        value=int(_val("caption_font_size", _preset.font_size)),
        step=2,
        key=f"{key_prefix}caption_font_size",
    )

    _saved_pos = _val("caption_position", _preset.position)
    _pos_display = _POSITION_REVERSE.get(_saved_pos, "Center")
    st.select_slider(
        "Position",
        options=["Bottom", "Center", "Top"],
        value=_pos_display,
        key=f"{key_prefix}caption_position_display",
    )

    st.color_picker(
        "Text color",
        value=ass_to_rgb_hex(_val("caption_text_color", _preset.primary_color)),
        key=f"{key_prefix}caption_text_color_picker",
    )

    st.color_picker(
        "Outline color",
        value=ass_to_rgb_hex(_val("caption_outline_color", _preset.outline_color)),
        key=f"{key_prefix}caption_outline_color_picker",
    )

    st.slider(
        "Outline width", 0, 6,
        value=int(_val("caption_outline_width", _preset.outline_width)),
        key=f"{key_prefix}caption_outline_width",
    )

    _saved_anim = _val("caption_animation", _preset.animation)
    _anim_display = "Word highlight" if _saved_anim == "word" else "None"
    _anim_options = ["Word highlight", "None"]
    _cap_animation = st.radio(
        "Animation", _anim_options,
        index=_anim_options.index(_anim_display),
        horizontal=True,
        key=f"{key_prefix}caption_animation_radio",
    )

    if _cap_animation == "Word highlight":
        _default_hl = _preset.highlight_color or _preset.primary_color
        st.color_picker(
            "Highlight color",
            value=ass_to_rgb_hex(_val("caption_highlight_color", _default_hl)),
            key=f"{key_prefix}caption_highlight_color_picker",
        )

    _cap_use_box = st.checkbox(
        "Background box",
        value=bool(_val("caption_use_box", _preset.border_style == 3)),
        key=f"{key_prefix}caption_use_box",
    )
    if _cap_use_box:
        st.color_picker(
            "Box color",
            value=ass_to_rgb_hex(_val("caption_back_color", _preset.back_color)),
            key=f"{key_prefix}caption_back_color_picker",
        )


def _build_caption_style_from_widgets(
    preset_key: str = "bold_white",
    key_prefix: str = "",
) -> CaptionStyle:
    """Build a CaptionStyle from current widget values."""
    _preset = CAPTION_PRESETS.get(preset_key, CaptionStyle.BOLD_WHITE)
    p = key_prefix

    font_name = st.session_state.get(f"{p}caption_font_name", _preset.font_name)
    font_size = st.session_state.get(f"{p}caption_font_size", _preset.font_size)
    position = _POSITION_MAP.get(
        st.session_state.get(f"{p}caption_position_display", "Center"), "center"
    )
    text_color = rgb_hex_to_ass(
        st.session_state.get(f"{p}caption_text_color_picker", "#FFFFFF")
    ) if st.session_state.get(f"{p}caption_text_color_picker") else _preset.primary_color
    outline_color = rgb_hex_to_ass(
        st.session_state.get(f"{p}caption_outline_color_picker", "#000000")
    ) if st.session_state.get(f"{p}caption_outline_color_picker") else _preset.outline_color
    outline_width = st.session_state.get(f"{p}caption_outline_width", _preset.outline_width)
    animation = "word" if st.session_state.get(f"{p}caption_animation_radio") == "Word highlight" else "none"
    highlight_color = rgb_hex_to_ass(
        st.session_state.get(f"{p}caption_highlight_color_picker", "#FFFF00")
    ) if st.session_state.get(f"{p}caption_highlight_color_picker") else None
    use_box = st.session_state.get(f"{p}caption_use_box", False)
    back_color = rgb_hex_to_ass(
        st.session_state.get(f"{p}caption_back_color_picker", "#000000")
    ) if (use_box and st.session_state.get(f"{p}caption_back_color_picker")) else (
        "&H00000000" if not use_box else _preset.back_color
    )

    return CaptionStyle(
        font_name=font_name,
        font_size=font_size,
        primary_color=text_color,
        highlight_color=highlight_color,
        outline_color=outline_color,
        back_color=back_color,
        outline_width=outline_width,
        border_style=3 if use_box else 1,
        shadow_depth=_preset.shadow_depth,
        bold=_preset.bold,
        position=position,
        margin_v=_preset.margin_v,
        margin_l=_preset.margin_l,
        margin_r=_preset.margin_r,
        animation=animation,
    )



def _navigate_to(step: int) -> None:
    """Navigate to a step — read-only browsing, no state clearing.

    Saves current form values before switching so they survive
    Streamlit's widget key cleanup.
    """
    current = st.session_state.get("wizard_step", 1)
    # Save form values from the step we're leaving
    if current == 1:
        _save_step1_form()
    elif current == 2:
        _save_step2_form()
    st.session_state["wizard_step"] = step
    st.rerun()


# ---------------------------------------------------------------------------
# Caption style resolver
# ---------------------------------------------------------------------------

def _resolve_caption_style() -> str | CaptionStyle:
    """Return preset key if no overrides, or a custom CaptionStyle if user customized."""
    preset_key = st.session_state.get("caption_style", "big_center_highlight")
    preset = CAPTION_PRESETS.get(preset_key, CaptionStyle.BOLD_WHITE)
    form = st.session_state.get("_form", {})

    # Check if any caption override differs from preset
    font_name = form.get("caption_font_name")
    font_size = form.get("caption_font_size")
    position = form.get("caption_position")
    text_color = form.get("caption_text_color")
    outline_color = form.get("caption_outline_color")
    outline_width = form.get("caption_outline_width")
    animation = form.get("caption_animation")
    highlight_color = form.get("caption_highlight_color")
    use_box = form.get("caption_use_box")
    back_color = form.get("caption_back_color")

    has_override = any([
        font_name is not None and font_name != preset.font_name,
        font_size is not None and font_size != preset.font_size,
        position is not None and position != preset.position,
        text_color is not None and text_color != preset.primary_color,
        outline_color is not None and outline_color != preset.outline_color,
        outline_width is not None and outline_width != preset.outline_width,
        animation is not None and animation != preset.animation,
        highlight_color is not None and highlight_color != preset.highlight_color,
        use_box is not None and (use_box != (preset.border_style == 3)),
        back_color is not None and use_box and back_color != preset.back_color,
    ])

    if not has_override:
        return preset_key

    return CaptionStyle(
        font_name=font_name if font_name is not None else preset.font_name,
        font_size=font_size if font_size is not None else preset.font_size,
        primary_color=text_color if text_color is not None else preset.primary_color,
        highlight_color=highlight_color if highlight_color is not None else preset.highlight_color,
        outline_color=outline_color if outline_color is not None else preset.outline_color,
        back_color=back_color if (use_box and back_color is not None) else ("&H00000000" if use_box is not None and not use_box else preset.back_color),
        outline_width=outline_width if outline_width is not None else preset.outline_width,
        border_style=(3 if use_box else 1) if use_box is not None else preset.border_style,
        shadow_depth=preset.shadow_depth,
        bold=preset.bold,
        position=position if position is not None else preset.position,
        margin_v=preset.margin_v,
        margin_l=preset.margin_l,
        margin_r=preset.margin_r,
        animation=animation if animation is not None else preset.animation,
    )


# ---------------------------------------------------------------------------
# Brief builder
# ---------------------------------------------------------------------------

def _build_brief() -> CreativeBrief:
    """Build CreativeBrief from current session state / sidebar values."""
    voice_name = st.session_state.get("voice_name", next(iter(VOICE_OPTIONS), "Sarah - Mature, Reassuring, Confident · W"))
    voice_id = VOICE_OPTIONS.get(voice_name, next(iter(VOICE_OPTIONS.values()), "EXAVITQu4vr4xnSDxMaL"))

    tts_model_name = st.session_state.get("tts_model_name", "Eleven V3 (latest)")
    tts_model = TTS_MODEL_OPTIONS.get(tts_model_name, "eleven_v3")

    voice_style_name = st.session_state.get("voice_style_name", "Auto (LLM decides)")
    voice_style = VOICE_STYLE_OPTIONS.get(voice_style_name, "auto") if tts_model == "eleven_v3" else "auto"

    default_transition = st.session_state.get("default_transition", "Random")
    if default_transition == "None":
        default_transition = None
    elif default_transition == "Random":
        default_transition = "random"

    ref_path = st.session_state.get("reference_path", "")
    reference_path = Path(ref_path) if ref_path else None

    tags = _parse_tags()

    kwargs = dict(
        platform=st.session_state.get("platform", "meta"),
        duration_target=st.session_state.get("duration_target", 30),
        style_consistency=st.session_state.get("style_consistency", 0.05),
        style_anchor_mode=st.session_state.get("anchor_mode", "first_clip"),
        style_reference_path=reference_path,
        default_transition=default_transition,
        default_transition_duration=st.session_state.get("transition_duration", 0.3),
        transition_overrides=st.session_state.get("transition_overrides"),
    )

    # Background music
    music_track = st.session_state.get("music_track", "None")
    music_path = None
    if music_track == "Random":
        available = discover_music()
        if available:
            music_path = random.choice(available)
    elif music_track not in ("None", None):
        music_path = DEFAULT_MUSIC_DIR / f"{music_track}.mp3"
        if not music_path.exists():
            music_path = None

    kwargs["background_music_path"] = music_path
    kwargs["music_volume"] = st.session_state.get("music_volume", 20) / 100.0
    kwargs["music_fade_in"] = st.session_state.get("music_fade", 2.0)
    kwargs["music_fade_out"] = st.session_state.get("music_fade", 2.0)
    kwargs["music_loop"] = st.session_state.get("music_loop", True)
    kwargs["music_duck"] = st.session_state.get("music_duck", True)
    kwargs["music_trim_start"] = st.session_state.get("music_trim_start", 0.0)
    kwargs["music_trim_end"] = st.session_state.get("music_trim_end", None)

    # Fast-cut mode (opt-in)
    if st.session_state.get("cut_rhythm_enabled", False):
        kwargs["target_cut_duration"] = float(
            st.session_state.get("cut_rhythm_value", 1.0)
        )
    else:
        kwargs["target_cut_duration"] = None

    kwargs.update(
        voice_id=voice_id,
        tts_model=tts_model,
        voice_style=voice_style,
        caption_style=_resolve_caption_style(),
        tags=tags,
    )

    if st.session_state.get("brief_mode") == "Free-form":
        kwargs["brief_text"] = st.session_state.get("brief_freeform", "")
        kwargs["creative_direction"] = st.session_state.get("creative_direction", "")
    else:
        kwargs["hook_text"] = st.session_state.get("hook_text", "")
        kwargs["body_text"] = st.session_state.get("body_text", "")
        kwargs["cta_text"] = st.session_state.get("cta_text", "")
        kwargs["creative_direction"] = st.session_state.get("creative_direction", "")

    # Character consistency
    if st.session_state.get("character_consistency") and st.session_state.get("selected_character_id"):
        kwargs["character_consistency"] = True
        kwargs["character_id"] = st.session_state["selected_character_id"]

    kwargs["verbatim"] = bool(st.session_state.get("verbatim_mode", False))
    kwargs["script_aware_rewrite"] = bool(st.session_state.get("script_aware_mode", False))

    return CreativeBrief(**kwargs)


# ---------------------------------------------------------------------------
# Step 1: Brief Input
# ---------------------------------------------------------------------------

def _render_character_picker() -> None:
    """Checkbox + dropdown for character consistency. Persists to session_state."""
    runner = _get_runner()
    try:
        chars = runner.database.list_characters()
    except Exception as exc:
        st.caption(f"Character data unavailable: {exc}")
        return

    if not chars:
        st.caption(
            "💡 No characters detected yet — ingest some footage to enable character "
            "consistency."
        )
        return

    enabled = st.checkbox(
        "Keep consistent character across the ad",
        value=bool(st.session_state.get("character_consistency", False)),
        key="character_consistency",
        help=(
            "When on, person-featuring segments preferentially use clips of your "
            "chosen character. The pipeline falls back to generic clips if no "
            "character clip is a good content match for a given segment."
        ),
    )
    if not enabled:
        st.session_state["selected_character_id"] = None
        return

    # Build options sorted by clip count desc
    char_with_counts = [(c, len(runner.database.get_assets_for_character(c.id))) for c in chars]
    char_with_counts.sort(key=lambda t: t[1], reverse=True)
    labels = [f"{c.name} — {n} clip{'s' if n != 1 else ''}" for (c, n) in char_with_counts]

    saved_id = st.session_state.get("selected_character_id")
    saved_idx = 0
    if saved_id:
        for i, (c, _) in enumerate(char_with_counts):
            if str(c.id) == str(saved_id):
                saved_idx = i
                break

    pick_idx = st.selectbox(
        "Character",
        options=list(range(len(labels))),
        index=saved_idx,
        format_func=lambda i: labels[i],
        key="character_picker",
    )
    chosen_char, chosen_count = char_with_counts[pick_idx]
    st.session_state["selected_character_id"] = chosen_char.id

    if chosen_count < 10:
        st.warning(
            f"Limited footage for **{chosen_char.name}** ({chosen_count} clips) — "
            "some scenes may fall back to generic clips."
        )


def _render_step1() -> None:
    st.header("Step 1: Creative Brief")

    from src.config import PipelineTier

    _TIER_OPTIONS: dict[str, str] = {
        "Fast (default)": PipelineTier.FAST.value,
        "Aligned (higher quality, slower)": PipelineTier.ALIGNED.value,
    }
    _tier_label = st.radio(
        "Quality Tier",
        list(_TIER_OPTIONS.keys()),
        index=0,
        key="pipeline_tier_label",
        horizontal=True,
        help="Aligned mode adds ~60-90s per ad via shot planning and vision-based clip reranking.",
    )
    selected_tier = _TIER_OPTIONS[_tier_label]
    st.session_state["pipeline_tier"] = selected_tier

    if selected_tier == PipelineTier.ALIGNED.value:
        st.info(
            "Aligned mode makes ~5-15 Gemini vision calls per ad. "
            "Estimated cost: **$0.02-0.05 per ad**."
        )

    st.markdown("---")

    modes = ["Structured", "Free-form"]
    default_mode = _form_val("brief_mode", "Structured")
    mode_idx = modes.index(default_mode) if default_mode in modes else 0
    st.radio("Input mode", modes, index=mode_idx, key="brief_mode", horizontal=True)

    verbatim_on = st.checkbox(
        "Verbatim script (keep my words exactly)",
        value=bool(st.session_state.get("verbatim_mode", False)),
        key="verbatim_mode",
        help=(
            "Use hook/body/CTA text exactly as written. The LLM adds V3 "
            "audio tags and visual search queries but does not change any "
            "spoken word. Requires V3 TTS model."
        ),
    )
    if verbatim_on and st.session_state.get("brief_mode") == "Free-form":
        st.info(
            "Verbatim mode uses structured hook/body/CTA inputs. "
            "Switching to Structured mode."
        )
        st.session_state["brief_mode"] = "Structured"

    st.checkbox(
        "Script-aware assembly (rewrite weak segments before TTS)",
        value=bool(st.session_state.get("script_aware_mode", False)),
        key="script_aware_mode",
        help=(
            "Before generating audio, check whether the library has strong "
            "matches for each segment. Segments with weak coverage are "
            "rewritten toward concepts the library can actually show. "
            "Adds ~2-5 s and a few cents per brief. Off by default."
        ),
    )

    if st.session_state.get("brief_mode") == "Free-form" and not st.session_state.get("verbatim_mode", False):
        st.text_area(
            "Brief text",
            value=_form_val("brief_freeform"),
            placeholder="Describe your ad concept in a few sentences...",
            key="brief_freeform",
            height=150,
        )
    else:
        _vm = bool(st.session_state.get("verbatim_mode", False))
        st.text_input(
            "Hook", value=_form_val("hook_text"),
            placeholder=("Exact hook text" if _vm else "Grab attention in 3 seconds"),
            key="hook_text",
        )
        st.text_area(
            "Body", value=_form_val("body_text"),
            placeholder=("Exact body text" if _vm else "Main message, benefits, proof points"),
            key="body_text", height=100,
        )
        st.text_input(
            "CTA", value=_form_val("cta_text"),
            placeholder=("Exact CTA text" if _vm else "Shop now / Learn more / Download"),
            key="cta_text",
        )

    st.text_area(
        "Creative Direction",
        value=_form_val("creative_direction"),
        placeholder="e.g. Warm tones, fast cuts, lifestyle feel",
        key="creative_direction",
        height=80,
    )

    # Character consistency
    _render_character_picker()

    # Default transition
    transition_options = ["None", "Random"] + CURATED_TRANSITIONS
    saved_transition = _form_val("default_transition", "Random")
    default_idx = transition_options.index(saved_transition) if saved_transition in transition_options else 0

    col_trans, col_gif = st.columns([3, 1])
    with col_trans:
        st.selectbox(
            "Default Transition",
            transition_options,
            index=default_idx,
            key="default_transition",
        )
    with col_gif:
        current_trans = st.session_state.get("default_transition", "Random")
        if current_trans not in ("None", "Random"):
            _show_transition_gif(current_trans, width=80)

    if st.session_state.get("default_transition", "Random") != "None":
        st.slider(
            "Transition Duration (s)",
            0.1, 2.0,
            value=float(_form_val("transition_duration", 0.3)),
            step=0.1,
            key="transition_duration",
        )

        if current_trans != "Random" and st.checkbox(
            "Browse all transitions", key="step1_show_all_transitions"
        ):
            grid_pick = _render_all_transitions_grid("step1", current_trans)
            if grid_pick is not None:
                st.session_state["default_transition"] = grid_pick
                st.rerun()

    # Background music
    st.markdown("---")
    st.subheader("Background Music")

    available_music = discover_music()
    music_names = [p.stem for p in available_music]
    music_options = ["None", "Random"] + music_names

    saved_music = _form_val("music_track", "None")
    music_idx = music_options.index(saved_music) if saved_music in music_options else 0

    st.selectbox("Track", music_options, index=music_idx, key="music_track")

    current_music = st.session_state.get("music_track", "None")

    # Reset trim if track changed
    prev_track = st.session_state.get("_prev_music_track")
    if prev_track != current_music:
        st.session_state["music_trim_start"] = 0.0
        st.session_state["music_trim_end"] = None
        form = st.session_state.get("_form")
        if form:
            form["music_trim_start"] = 0.0
            form["music_trim_end"] = None
        st.session_state["_prev_music_track"] = current_music

    if current_music not in ("None", None):
        # Show audio preview for specific tracks (not "Random")
        if current_music != "Random":
            preview_path = DEFAULT_MUSIC_DIR / f"{current_music}.mp3"
            if preview_path.exists():
                st.audio(str(preview_path))

                try:
                    # Cache duration to avoid ffprobe on every rerun
                    cache_key = f"_track_dur_{current_music}"
                    if cache_key not in st.session_state:
                        st.session_state[cache_key] = probe_duration(preview_path)
                    track_dur = st.session_state[cache_key]
                    mins = int(track_dur // 60)
                    secs = int(track_dur % 60)
                    st.caption(f"Track duration: {mins}:{secs:02d}")

                    saved_start = float(_form_val("music_trim_start", 0.0))
                    saved_end_raw = _form_val("music_trim_end", None)
                    saved_end = float(saved_end_raw) if saved_end_raw is not None else track_dur

                    # Clamp saved values to track duration
                    saved_start = min(saved_start, track_dur)
                    saved_end = min(saved_end, track_dur)
                    if saved_end <= saved_start:
                        saved_end = track_dur

                    trim_start, trim_end = st.slider(
                        "Use portion (seconds)",
                        min_value=0.0,
                        max_value=track_dur,
                        value=(saved_start, saved_end),
                        step=1.0,
                        key="music_trim_range",
                    )

                    # Display formatted times
                    def _fmt(s: float) -> str:
                        return f"{int(s)//60}:{int(s)%60:02d}"
                    st.caption(f"Selected: {_fmt(trim_start)} — {_fmt(trim_end)}")

                    # Store as separate keys for _build_brief and form persistence
                    st.session_state["music_trim_start"] = trim_start
                    st.session_state["music_trim_end"] = trim_end if trim_end < track_dur else None
                except (RuntimeError, FileNotFoundError, OSError):
                    logger.debug("Trim slider unavailable", exc_info=True)

        # Music controls
        st.slider(
            "Volume (%)",
            0, 100,
            value=int(_form_val("music_volume", 20)),
            step=5,
            key="music_volume",
        )
        st.checkbox("Auto-duck under voiceover", value=bool(_form_val("music_duck", True)), key="music_duck")
        st.checkbox("Loop if shorter than video", value=bool(_form_val("music_loop", True)), key="music_loop")
        st.slider(
            "Fade in/out (s)",
            0.0, 5.0,
            value=float(_form_val("music_fade", 2.0)),
            step=0.5,
            key="music_fade",
        )

    # Pacing: opt-in fast-cut mode
    st.markdown("---")
    st.subheader("Pacing")
    st.checkbox(
        "Fast-cut mode (UGC style)",
        value=bool(_form_val("cut_rhythm_enabled", False)),
        key="cut_rhythm_enabled",
        help=(
            "Override default clip playback to cut every N seconds. "
            "Each clip is trimmed around its best-matching keyframe."
        ),
    )
    if st.session_state.get("cut_rhythm_enabled", False):
        st.slider(
            "Seconds per cut",
            min_value=0.3,
            max_value=5.0,
            value=float(_form_val("cut_rhythm_value", 1.0)),
            step=0.1,
            key="cut_rhythm_value",
        )

    # Caption customization
    st.markdown("---")
    st.subheader("Caption Customization")

    _preset_key = st.session_state.get("caption_style", "big_center_highlight")
    _preset = CAPTION_PRESETS.get(_preset_key, CaptionStyle.BOLD_WHITE)

    with st.expander("Customize captions"):
        _render_caption_form(preset_key=_preset_key)

    # Caption preview — reads live widget values from session state
    _pv_color = st.session_state.get("caption_text_color_picker") or ass_to_rgb_hex(_preset.primary_color)
    _pv_font = st.session_state.get("caption_font_name") or _preset.font_name
    _pv_size = st.session_state.get("caption_font_size") or _preset.font_size
    _pv_outline = st.session_state.get("caption_outline_color_picker") or ass_to_rgb_hex(_preset.outline_color)
    _pv_outline_w = st.session_state.get("caption_outline_width")
    _pv_outline_w = _pv_outline_w if _pv_outline_w is not None else _preset.outline_width
    _pv_display_size = max(16, min(40, _pv_size // 2))
    _pv_bold = "bold" if _preset.bold == -1 else "normal"
    _pv_shadow = f"-1px -1px 0 {_pv_outline}, 1px -1px 0 {_pv_outline}, -1px 1px 0 {_pv_outline}, 1px 1px 0 {_pv_outline}" if _pv_outline_w > 0 else "none"
    _pv_use_box = st.session_state.get("caption_use_box", _preset.border_style == 3)
    _pv_bg = st.session_state.get("caption_back_color_picker", "#000000") if _pv_use_box else "transparent"
    _pv_bg_style = f"background:{_pv_bg}; padding:4px 12px; border-radius:4px; display:inline-block;" if _pv_use_box else ""
    st.markdown(
        f'<div style="text-align:center; padding:16px 20px; '
        f'background:#1a1a2e; border-radius:8px; margin:8px 0;">'
        f'<div style="{_pv_bg_style}">'
        f'<span style="color:{_pv_color}; font-size:{_pv_display_size}px; '
        f'font-family:\'{_pv_font}\', sans-serif; font-weight:{_pv_bold}; '
        f'text-shadow:{_pv_shadow}; letter-spacing:0.5px;">'
        f'This is how your captions look</span></div></div>',
        unsafe_allow_html=True,
    )

    if st.button("Process Brief", disabled=st.session_state.get("running", False)):
        runner = _get_runner()

        if runner.asset_count() == 0:
            st.warning(
                "No assets in database. Go to Asset Library to ingest videos first."
            )
            return

        try:
            st.session_state["running"] = True
            _save_step1_form()
            # Clean up old render before starting fresh
            _cleanup_render()
            brief = _build_brief()

            max_retries = 3
            retry_delay = 5  # seconds
            for attempt in range(1, max_retries + 1):
                try:
                    with st.spinner("Processing brief..."):
                        processed = runner.process_brief(brief)
                    break
                except LLMOverloadedError:
                    if attempt == max_retries:
                        raise
                    msg = st.empty()
                    for sec in range(retry_delay, 0, -1):
                        msg.warning(
                            f"Gemini API overloaded. "
                            f"Retrying in {sec}s… (attempt {attempt}/{max_retries})"
                        )
                        time.sleep(1)
                    msg.empty()

            st.session_state["creative_brief"] = brief
            st.session_state["processed_brief"] = processed
            # Clear ALL downstream — new brief invalidates everything
            st.session_state["edited_segments"] = None
            st.session_state["selection_result"] = None
            st.session_state["render_result"] = None
            st.session_state["download_video_bytes"] = None
            st.session_state["_form_segments"] = None
            st.session_state["transition_overrides"] = None
            st.session_state["voiceover_result"] = None
            # Also purge stale step 2/3 widget keys so they don't
            # conflict with the new segment count
            for key in list(st.session_state.keys()):
                if key.startswith(("seg_text_", "seg_queries_",
                                   "seg_duration_", "seg_style_",
                                   "trans_sel_", "trans_more_", "trans_grid_")):
                    del st.session_state[key]
            st.session_state["wizard_step"] = 2
            st.rerun()
        except Exception as e:
            st.error(f"Brief processing failed: {e}")
        finally:
            st.session_state["running"] = False


# ---------------------------------------------------------------------------
# Step 2: Review & Edit Segments
# ---------------------------------------------------------------------------

def _render_step2() -> None:
    processed = st.session_state.get("processed_brief")
    if not processed:
        st.warning("No processed brief. Go back to Step 1 and process a brief first.")
        return

    st.header("Step 2: Review & Edit Segments")
    segments = processed.segments

    char_consistency_on = bool(
        st.session_state.get("character_consistency")
        and st.session_state.get("selected_character_id")
    )

    edited = []
    for i, seg in enumerate(segments):
        # Per-segment header with character badge
        saved_req_char = _seg_form_val(i, "requires_character", seg.requires_character)
        badge = "👤 Character" if saved_req_char else "🎬 Generic"
        with st.expander(
            f"{seg.segment_type.upper()} — {seg.target_duration:.1f}s   ·   {badge}",
            expanded=True,
        ):
            # Use saved form values if available, otherwise fall back to segment data
            text = st.text_area(
                "Voiceover text",
                value=_seg_form_val(i, "text", seg.segment_text),
                key=f"seg_text_{i}",
                height=80,
            )
            queries = st.text_area(
                "Visual search queries (one per line)",
                value=_seg_form_val(i, "queries", "\n".join(seg.visual_search_queries)),
                key=f"seg_queries_{i}",
                height=80,
            )
            duration = st.number_input(
                "Target duration (s)",
                value=_seg_form_val(i, "duration", seg.target_duration),
                min_value=1.0,
                max_value=30.0,
                step=0.5,
                key=f"seg_duration_{i}",
            )
            style_hint = st.text_input(
                "Visual style hint",
                value=_seg_form_val(i, "style_hint", seg.visual_style_hint),
                key=f"seg_style_{i}",
            )
            # Streamlit ignores `value=` once a key exists in session_state,
            # so pre-clear the key when character mode is off. This makes the
            # displayed checkbox match runtime (character retrieval is skipped
            # unless the user opted in via Step 1).
            if not char_consistency_on:
                st.session_state[f"seg_requires_char_{i}"] = False
            requires_character = st.checkbox(
                "Use character footage for this segment",
                value=bool(saved_req_char) and char_consistency_on,
                key=f"seg_requires_char_{i}",
                help=(
                    "When character consistency is enabled in Step 1, the chosen "
                    "character is preferred for this segment. Toggle off to keep this "
                    "segment generic regardless of brief settings."
                ),
                disabled=not char_consistency_on,
            )
            edited.append({
                "text": text,
                "queries": queries,
                "duration": duration,
                "style_hint": style_hint,
                "type": seg.segment_type,
                "requires_character": requires_character and char_consistency_on,
            })

    # Full script preview
    full_script = " ".join(e["text"] for e in edited)
    st.subheader("Full Script Preview")
    st.text(full_script)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Back to Brief"):
            _navigate_to(1)
    with col2:
        if st.button(
            "Select Assets", disabled=st.session_state.get("running", False),
        ):
            # Validate
            for i, e in enumerate(edited):
                query_list = [
                    q.strip() for q in e["queries"].split("\n") if q.strip()
                ]
                if not e["text"].strip():
                    st.error(f"Segment {i + 1} has empty voiceover text.")
                    return
                if not query_list:
                    st.error(f"Segment {i + 1} has no search queries.")
                    return
                if e["duration"] <= 0:
                    st.error(f"Segment {i + 1} has invalid duration.")
                    return

            runner = _get_runner()
            if runner.asset_count() == 0:
                st.warning(
                    "No assets in database. Go to Asset Library to ingest videos first."
                )
                return

            try:
                st.session_state["running"] = True
                _save_step2_form()

                updated_segments = []
                for e in edited:
                    query_list = [
                        q.strip() for q in e["queries"].split("\n") if q.strip()
                    ]
                    updated_segments.append(ScriptSegment(
                        segment_text=e["text"],
                        segment_type=e["type"],
                        target_duration=e["duration"],
                        visual_search_queries=query_list,
                        visual_style_hint=e["style_hint"],
                        requires_character=bool(e.get("requires_character", False)),
                    ))

                brief = st.session_state["creative_brief"]
                style_config = StyleConfig(
                    consistency=brief.style_consistency,
                    anchor_mode=brief.style_anchor_mode,
                    reference_path=brief.style_reference_path,
                    tags=brief.tags,
                )

                # Build a fresh ProcessedBrief with the user's edits rather than
                # mutating the session-cached object in place: selection may fail,
                # and we don't want partial edits stuck in session state.
                from dataclasses import replace as _dc_replace
                processed_for_selection = _dc_replace(
                    processed,
                    segments=list(updated_segments),
                    full_script=" ".join(e["text"] for e in edited),
                    style_config=style_config,
                )

                # Pre-TTS script-aware rewrite: mutates
                # processed_for_selection.segments in place when library
                # coverage is weak. Safe no-op when the feature flag is
                # off (brief.script_aware_rewrite + settings toggle).
                with st.spinner("Checking script-library coverage..."):
                    script_aware_result = runner.run_script_aware_rewrite(
                        processed_for_selection, brief,
                    )

                # Compose TTS script from (possibly rewritten) segments so
                # the voiceover reflects any rewrites.
                full_script_for_tts = " ".join(
                    seg.segment_text for seg in processed_for_selection.segments
                )

                with st.spinner("Generating voiceover..."):
                    vo_result = runner.generate_voiceover(
                        full_script=full_script_for_tts,
                        voice_id=brief.voice_id,
                        output_dir=Path("output"),
                        model_id=brief.tts_model,
                    )

                # Override segment durations with real voiceover durations
                segment_texts = [
                    seg.segment_text for seg in processed_for_selection.segments
                ]
                segment_voiceovers = map_words_to_segments(
                    vo_result.word_timestamps,
                    segment_texts,
                    vo_result.duration_seconds,
                )
                vo_durations = [sv.duration_seconds for sv in segment_voiceovers]
                _budget_warnings = recompute_segment_budgets(
                    list(processed_for_selection.segments), vo_durations,
                )
                if _budget_warnings:
                    for w in _budget_warnings:
                        logger.info(
                            "VO overshoot: segment '%s' target %.1fs -> VO %.1fs (+%.1fs)",
                            w["segment_type"], w["original"], w["actual_vo"], w["overshoot"],
                        )
                st.session_state["_budget_warnings"] = _budget_warnings

                with st.status("Running aligned selection...", expanded=True) as status:
                    def _on_progress(stage: str, detail: str | None = None) -> None:
                        label = f"{stage}: {detail}" if detail else stage
                        status.update(label=label)
                        st.write(label)

                    selection, vo_result, processed, _shot_plan = runner.run_aligned_selection(
                        processed_for_selection, vo_result, brief,
                        progress_callback=_on_progress,
                        flagged_segment_ids=script_aware_result.flagged_segment_ids,
                    )
                    status.update(label="Selection complete!", state="complete")

                # Persist returned objects — processed/vo_result may have been
                # updated by the rewrite loop (ALIGNED tier).
                st.session_state["voiceover_result"] = vo_result
                st.session_state["edited_segments"] = edited
                st.session_state["selection_result"] = selection
                st.session_state["processed_brief"] = processed
                # Clear render since assets changed
                st.session_state["render_result"] = None
                st.session_state["download_video_bytes"] = None
                st.session_state["wizard_step"] = 3
                st.rerun()
            except Exception as e:
                st.error(f"Asset selection failed: {e}")
            finally:
                st.session_state["running"] = False


# ---------------------------------------------------------------------------
# Step 3: Transition selector helpers
# ---------------------------------------------------------------------------

def _show_transition_gif(name: str, width: int = 80) -> None:
    """Display an animated transition GIF using base64-encoded HTML."""
    import base64
    gif = _TRANSITION_GIF_DIR / f"{name}.gif"
    if gif.exists():
        b64 = base64.b64encode(gif.read_bytes()).decode()
        st.markdown(
            f'<img src="data:image/gif;base64,{b64}" width="{width}">',
            unsafe_allow_html=True,
        )
    else:
        st.caption(f"[{name}]")


def _render_transition_selector(
    index: int | str,
    default_transition: str,
) -> str | None:
    """Render a transition selector row between two scenes.

    Returns the selected transition name if overridden, or None if default.
    """
    # Get current override if any
    overrides = st.session_state.get("transition_overrides") or []
    current = default_transition
    for ov in overrides:
        if ov["index"] == index:
            current = ov["transition"]
            break

    is_overridden = current != default_transition

    col_gif, col_select, col_more = st.columns([1, 2, 1])

    with col_gif:
        _show_transition_gif(current, width=80)

    with col_select:
        options = ["(default)"] + CURATED_TRANSITIONS + ["none"]
        if current == default_transition and not is_overridden:
            sel_idx = 0
        elif current in options:
            sel_idx = options.index(current)
        else:
            sel_idx = 0

        display_idx = index + 1 if isinstance(index, int) else index
        label = f"Transition {display_idx}"
        if is_overridden:
            label = f"Transition {display_idx} (customized)"

        selected = st.selectbox(
            label,
            options,
            index=sel_idx,
            key=f"trans_sel_{index}",
        )

    with col_more:
        show_all = st.checkbox("All", key=f"trans_more_{index}")

    # "All transitions" expandable grid
    if show_all:
        grid_selection = _render_all_transitions_grid(index, current)
        if grid_selection is not None:
            # Persist grid selection so it survives Streamlit reruns
            st.session_state[f"trans_sel_{index}"] = grid_selection
            selected = grid_selection

    # Resolve selection
    if selected == "(default)":
        return None  # no override
    return selected


def _render_all_transitions_grid(index: int | str, current: str) -> str | None:
    """Show full categorized transition grid with GIF previews.

    Returns the selected transition name if a button was clicked, else None.
    """
    selected = None
    for category, names in TRANSITION_CATEGORIES.items():
        st.caption(category)
        cols = st.columns(min(len(names), 5))
        for j, name in enumerate(names):
            col = cols[j % min(len(names), 5)]
            with col:
                _show_transition_gif(name, width=60)
                is_current = name == current
                if st.button(
                    name,
                    key=f"trans_grid_{index}_{name}",
                    type="primary" if is_current else "secondary",
                ):
                    selected = name
    return selected


# ---------------------------------------------------------------------------
# Step 3: Review Assets & Render
# ---------------------------------------------------------------------------

def _render_step3() -> None:
    selection = st.session_state.get("selection_result")
    if not selection:
        st.warning("No assets selected. Go back to Step 2 and select assets first.")
        return

    st.header("Step 3: Review Selected Assets")

    # Style coherence
    score = selection.style_coherence_score
    if score > 0.7:
        st.success(f"Style Coherence: {score:.2f} (good)")
    elif score > 0.5:
        st.warning(f"Style Coherence: {score:.2f} (mixed)")
    else:
        st.error(f"Style Coherence: {score:.2f} (inconsistent)")
    st.caption(
        "**Style Coherence** — tech score (0-1) measuring how visually consistent "
        "the selected clips look together. Higher = more uniform color/lighting/mood."
    )

    # Detect asset reuse across segments
    _asset_segments: dict[str, list[str]] = {}
    for sa in selection.segment_assets:
        for asset in sa.assets:
            aid = str(asset.id) if asset.id else asset.filename
            _asset_segments.setdefault(aid, []).append(sa.segment.segment_type.upper())
    reused = {k: v for k, v in _asset_segments.items() if len(v) > 1}
    if reused:
        reuse_msgs = []
        for aid, segs in reused.items():
            fname = aid[:12]
            for sa in selection.segment_assets:
                for a in sa.assets:
                    if (str(a.id) if a.id else a.filename) == aid:
                        fname = a.filename
                        break
            reuse_msgs.append(f"**{fname}** appears in {', '.join(segs)}")
        st.warning(
            f"**{len(reused)} clip(s) reused across segments** — "
            "this may make the video feel repetitive. "
            "Try increasing style consistency or adding tags to get more variety.\n\n"
            + "\n".join(f"- {m}" for m in reuse_msgs)
        )

    # Per-segment assets with transition selectors between segments
    segment_assets = selection.segment_assets
    # Read default transition from the saved brief (Step 1 widget keys are
    # removed when Step 1 is not rendered, so we can't rely on session_state)
    brief = st.session_state.get("creative_brief")
    default_transition = brief.default_transition if brief else None

    from src.ui.views.step3_helpers import render_segment_clips

    transition_selections: list[dict | None] = []
    all_clip_overrides: list[dict] = []
    global_clip_offset = 0

    # Resolve character name once for header rendering
    _char_name = None
    if brief and getattr(brief, "character_consistency", False) and getattr(brief, "character_id", None):
        try:
            _char_record = _get_runner().database.get_character(brief.character_id)
            if _char_record:
                _char_name = _char_record.name
        except Exception:
            _char_name = None

    for i, sa in enumerate(segment_assets):
        seg = sa.segment
        # Build segment header — append character name and/or fallback indicator
        char_suffix = ""
        if _char_name and getattr(seg, "requires_character", False):
            char_suffix = f"   ·   👤 {_char_name}"
        if getattr(sa, "fallback_used", False):
            char_suffix += "   ·   ⚠ Fallback (no suitable character clip)"
        with st.expander(
            f"{seg.segment_type.upper()} — {sa.total_duration:.1f}s / "
            f"{seg.target_duration:.1f}s target — {len(sa.assets)} clips{char_suffix}",
            expanded=True,
        ):
            if getattr(sa, "fallback_used", False) and _char_name:
                st.caption(
                    f"⚠ No clip of **{_char_name}** matched this segment well — "
                    "filled with generic clips instead."
                )
            clip_ovs = render_segment_clips(
                segment_index=i,
                sa=sa,
                selection=selection,
                default_transition=default_transition,
                global_clip_offset=global_clip_offset,
            )
            all_clip_overrides.extend(clip_ovs)

        global_clip_offset += len(sa.assets)

        # Transition selector between this segment and the next (KEEP AS-IS)
        if i < len(segment_assets) - 1 and default_transition is not None:
            selected = _render_transition_selector(
                index=i,
                default_transition=default_transition,
            )
            transition_selections.append(
                {"index": i, "transition": selected} if selected else None
            )

    # Save overrides to session state
    overrides = [s for s in transition_selections if s is not None]
    st.session_state["transition_overrides"] = overrides if overrides else None
    st.session_state["clip_transition_overrides"] = all_clip_overrides if all_clip_overrides else None

    # Re-selection controls
    st.subheader("Adjust & Re-select")
    col_a, col_b = st.columns(2)
    with col_a:
        new_consistency = st.slider(
            "Style Consistency",
            0.0, 1.0,
            value=st.session_state.get("style_consistency", 0.05),
            step=0.05, key="reselect_consistency",
        )
    with col_b:
        new_tags = st.text_input(
            "Tags",
            value=st.session_state.get("tags_input", ""),
            key="reselect_tags",
        )

    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("Back to Segments"):
            _navigate_to(2)
    with col2:
        if st.button(
            "Re-select Assets", disabled=st.session_state.get("running", False),
        ):
            try:
                st.session_state["running"] = True
                _cleanup_render()
                brief = st.session_state["creative_brief"]
                processed = st.session_state["processed_brief"]

                parsed_tags = [t.strip() for t in new_tags.split(",") if t.strip()]
                style_config = StyleConfig(
                    consistency=new_consistency,
                    anchor_mode=brief.style_anchor_mode,
                    reference_path=brief.style_reference_path,
                    tags=parsed_tags,
                )
                # Use a fresh ProcessedBrief with the new style_config rather
                # than mutating the session-cached copy before a fallible call.
                from dataclasses import replace as _dc_replace
                processed_for_selection = _dc_replace(processed, style_config=style_config)

                vo_result = st.session_state.get("voiceover_result")
                with st.spinner("Re-selecting assets..."):
                    runner = _get_runner()
                    selection, vo_result, processed, _shot_plan = runner.run_aligned_selection(
                        processed_for_selection, vo_result, brief,
                    )
                # Persist returned objects — processed/vo_result may have been
                # updated by the rewrite loop (ALIGNED tier).
                st.session_state["selection_result"] = selection
                st.session_state["voiceover_result"] = vo_result
                st.session_state["processed_brief"] = processed
                st.session_state["render_result"] = None
                st.session_state["download_video_bytes"] = None
                st.rerun()
            except Exception as e:
                st.error(f"Re-selection failed: {e}")
            finally:
                st.session_state["running"] = False
    with col3:
        if st.button(
            "Render Video",
            disabled=st.session_state.get("running", False),
            type="primary",
        ):
            try:
                st.session_state["running"] = True
                _cleanup_render()  # delete old render before creating new one
                runner = _get_runner()
                processed = st.session_state["processed_brief"]
                brief = st.session_state["creative_brief"]

                with st.status("Rendering...", expanded=True) as status:
                    st.write("Composing video...")
                    st.write("Generating voiceover...")
                    st.write("Creating captions...")
                    st.write("Mixing audio...")
                    vo_result = st.session_state.get("voiceover_result")
                    brief.clip_transition_overrides = st.session_state.get("clip_transition_overrides")
                    result = runner.prepare_and_render(
                        processed, selection, brief, voiceover_result=vo_result,
                    )
                    status.update(label="Render complete!", state="complete")

                st.session_state["render_result"] = result
                st.session_state["intermediate_id"] = result.intermediate_id
                st.session_state["download_video_bytes"] = None
                # Track the generated video
                try:
                    brief = st.session_state["creative_brief"]
                    selection = st.session_state["selection_result"]
                    tracking = runner.build_tracking_record(brief, selection, result)
                    gv_id = runner.database.insert_generated_video(tracking)
                    st.session_state["generated_video_id"] = gv_id
                    logger.info("Tracked generated video: %s", gv_id)
                except Exception:
                    logger.exception("Failed to track generated video")
                st.session_state["wizard_step"] = 4
                st.rerun()
            except Exception as e:
                st.error(f"Rendering failed: {e}")
            finally:
                st.session_state["running"] = False


# ---------------------------------------------------------------------------
# Step 4: Results
# ---------------------------------------------------------------------------

def _render_step4() -> None:
    result = st.session_state.get("render_result")
    if not result:
        st.warning("No render result. Go back to Step 3 and render first.")
        return

    st.header("Step 4: Results")

    selection = st.session_state["selection_result"]

    # Video player
    if result.output_path.exists():
        st.video(str(result.output_path))
        _budget_warnings = st.session_state.get("_budget_warnings", [])
        if _budget_warnings:
            for w in _budget_warnings:
                st.warning(
                    f"Segment **{w['segment_type']}** voiceover ({w['actual_vo']:.1f}s) exceeded "
                    f"target ({w['original']:.1f}s) by {w['overshoot']:.1f}s. "
                    "Video may have been padded with a frozen frame — consider adding more library material."
                )
    else:
        st.error(f"Output file not found: {result.output_path}")

    # Segment breakdown
    st.subheader("Segment Breakdown")
    breakdown_rows = []
    for sa in selection.segment_assets:
        breakdown_rows.append({
            "Type": sa.segment.segment_type.upper(),
            "Duration": f"{sa.total_duration:.1f}s",
            "Clips": len(sa.assets),
            "Avg Content": f"{sa.avg_content_score:.2f}",
            "Avg Style": f"{sa.avg_style_score:.2f}",
        })
    st.table(breakdown_rows)
    st.caption(
        "**Avg Content** — average relevance of clips to the script. "
        "**Avg Style** — average visual consistency with the style anchor. "
        "Tech scores from 0 to 1; higher is better."
    )

    # Download — cache the video bytes so they aren't re-read on every rerun
    if result.output_path.exists():
        if not st.session_state.get("download_video_bytes"):
            st.session_state["download_video_bytes"] = result.output_path.read_bytes()
        st.download_button(
            "Download Video",
            data=st.session_state["download_video_bytes"],
            file_name=result.output_path.name,
            mime="video/mp4",
        )

    runner = st.session_state["pipeline_runner"]

    # Approve / Reject / Edit Captions / Edit Music / Start New
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        if st.button("Approve"):
            logger.info("Ad APPROVED: %s", result.output_path)
            st.session_state["_video_approved"] = True
            # Clean up intermediate on approve
            inter_id = st.session_state.get("intermediate_id")
            if inter_id:
                runner.delete_intermediate(inter_id, result.output_path.parent)
                st.session_state["intermediate_id"] = None
            st.success(f"Ad approved! Saved at `{result.output_path}`")
            gv_id = st.session_state.get("generated_video_id")
            if gv_id:
                try:
                    runner.database.update_generated_video_status(gv_id, "approved")
                except Exception:
                    logger.exception("Failed to update tracking status")
    with col2:
        if st.button("Reject"):
            logger.info("Ad REJECTED: %s", result.output_path)
            gv_id = st.session_state.get("generated_video_id")
            if gv_id:
                try:
                    runner.database.update_generated_video_status(gv_id, "rejected")
                except Exception:
                    logger.exception("Failed to update tracking status")
            # Clean up intermediate on reject
            inter_id = st.session_state.get("intermediate_id")
            if inter_id:
                runner.delete_intermediate(inter_id, result.output_path.parent)
                st.session_state["intermediate_id"] = None
            _cleanup_render()
            st.session_state["render_result"] = None
            st.session_state["download_video_bytes"] = None
            st.warning("Ad rejected and video deleted.")
            st.session_state["wizard_step"] = 3
            st.rerun()
    with col3:
        _has_intermediate = st.session_state.get("intermediate_id") is not None
        if st.button("Edit Captions", disabled=not _has_intermediate):
            st.session_state["_editing_captions"] = True
            st.session_state["_editing_music"] = False
            st.rerun()
    with col4:
        if st.button("Start New"):
            # Clean up intermediate on start new
            inter_id = st.session_state.get("intermediate_id")
            if inter_id:
                runner.delete_intermediate(inter_id, result.output_path.parent)
            _cleanup_render()
            reset_to_step(st.session_state, 1)
            st.session_state["_form"] = None
            st.session_state["_form_segments"] = None
            st.session_state["_editing_captions"] = False
            st.session_state["_editing_music"] = False
            st.rerun()
    with col5:
        _has_intermediate = st.session_state.get("intermediate_id") is not None
        if st.button("Edit Music", disabled=not _has_intermediate):
            st.session_state["_editing_music"] = True
            st.session_state["_editing_captions"] = False
            st.rerun()

    # Caption re-edit section
    if st.session_state.get("_editing_captions"):
        st.markdown("---")
        st.subheader("Edit Caption Style")

        _preset_key = st.session_state.get("caption_style", "big_center_highlight")

        with st.expander("Caption settings", expanded=True):
            _render_caption_form(preset_key=_preset_key, key_prefix="reedit_")

        if st.button("Apply New Captions"):
            new_style = _build_caption_style_from_widgets(
                preset_key=_preset_key, key_prefix="reedit_",
            )
            inter_id = st.session_state["intermediate_id"]

            with st.spinner("Re-burning captions..."):
                try:
                    runner.reburn_captions(
                        intermediate_id=inter_id,
                        caption_style=new_style,
                        output_path=result.output_path,
                    )
                    # Clear cached video bytes so player refreshes
                    st.session_state["download_video_bytes"] = None
                    st.session_state["_editing_captions"] = False
                    st.success("Captions updated!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Caption re-burn failed: {e}")
                    logger.exception("Caption re-burn failed")

    if st.session_state.get("_editing_music"):
        st.markdown("---")
        st.subheader("Edit Music")

        available_music = discover_music()
        music_names = [p.stem for p in available_music]
        music_options = ["None", "Random"] + music_names

        current = st.session_state.get("music_track", "None")
        music_idx = music_options.index(current) if current in music_options else 0
        st.selectbox("Track", music_options, index=music_idx, key="reedit_music_track")

        reedit_track = st.session_state.get("reedit_music_track", "None")

        if reedit_track not in ("None", None):
            if reedit_track != "Random":
                preview_path = DEFAULT_MUSIC_DIR / f"{reedit_track}.mp3"
                if preview_path.exists():
                    st.audio(str(preview_path))

            st.slider(
                "Volume (%)", 0, 100,
                value=int(st.session_state.get("music_volume", 20)),
                step=5, key="reedit_music_volume",
            )
            st.checkbox(
                "Auto-duck under voiceover",
                value=bool(st.session_state.get("music_duck", True)),
                key="reedit_music_duck",
            )
            st.checkbox(
                "Loop if shorter than video",
                value=bool(st.session_state.get("music_loop", True)),
                key="reedit_music_loop",
            )
            st.slider(
                "Fade in/out (s)", 0.0, 5.0,
                value=float(st.session_state.get("music_fade", 2.0)),
                step=0.5, key="reedit_music_fade",
            )

        _music_btn_label = "Remove Music" if st.session_state.get("reedit_music_track", "None") in ("None", None) else "Apply New Music"
        if st.button(_music_btn_label):
            inter_id = st.session_state["intermediate_id"]
            runner = st.session_state["pipeline_runner"]

            track_name = st.session_state.get("reedit_music_track", "None")
            if track_name == "Random":
                track_path = random.choice(available_music) if available_music else None
            elif track_name not in ("None", None):
                track_path = DEFAULT_MUSIC_DIR / f"{track_name}.mp3"
            else:
                track_path = None

            volume = st.session_state.get("reedit_music_volume", 20) / 100.0
            duck = st.session_state.get("reedit_music_duck", True)
            loop = st.session_state.get("reedit_music_loop", True)
            fade = st.session_state.get("reedit_music_fade", 2.0)
            caption_style = st.session_state.get("caption_style_obj")
            if caption_style is None:
                caption_style = CAPTION_PRESETS.get(
                    st.session_state.get("caption_style", "big_center_highlight")
                )

            with st.spinner("Re-mixing music..."):
                try:
                    runner.remux_music(
                        intermediate_id=inter_id,
                        music_path=track_path,
                        music_volume=volume,
                        music_duck=duck,
                        music_loop=loop,
                        music_fade_in=fade,
                        music_fade_out=fade,
                        music_trim_start=0.0,
                        music_trim_end=None,
                        caption_style=caption_style,
                        output_path=result.output_path,
                    )
                    st.session_state["download_video_bytes"] = None
                    st.session_state["_editing_music"] = False
                    st.session_state["music_track"] = track_name
                    st.session_state["music_volume"] = st.session_state.get("reedit_music_volume", 20)
                    st.session_state["music_duck"] = st.session_state.get("reedit_music_duck", True)
                    st.session_state["music_loop"] = st.session_state.get("reedit_music_loop", True)
                    st.session_state["music_fade"] = st.session_state.get("reedit_music_fade", 2.0)
                    st.success("Music updated!")
                    st.rerun()
                except FileNotFoundError as e:
                    st.error(str(e))
                except Exception as e:
                    st.error(f"Music re-mix failed: {e}")
                    logger.exception("Music re-mix failed")


# ---------------------------------------------------------------------------
# Page entry point
# ---------------------------------------------------------------------------

def render_generate_page() -> None:
    """Main entry point for the Generate Ad page."""
    step = st.session_state.get("wizard_step", 1)

    # Step navigation — any step with data is clickable, current is bold
    step_labels = ["Brief Input", "Review Segments", "Review Assets", "Results"]
    # Determine which steps have data and can be navigated to
    step_has_data = {
        1: True,  # always available
        2: st.session_state.get("processed_brief") is not None,
        3: st.session_state.get("selection_result") is not None,
        4: st.session_state.get("render_result") is not None,
    }
    cols = st.columns(len(step_labels))
    for i, (col, label) in enumerate(zip(cols, step_labels), 1):
        if i == step:
            col.markdown(f"**{i}. {label}** ←")
        elif step_has_data[i]:
            if col.button(f"{i}. {label}", key=f"nav_step_{i}"):
                _navigate_to(i)
        else:
            col.markdown(f":gray[{i}. {label}]")

    st.markdown("---")

    if step == 1:
        _render_step1()
    elif step == 2:
        _render_step2()
    elif step == 3:
        _render_step3()
    elif step == 4:
        _render_step4()
