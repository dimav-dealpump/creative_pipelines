# Streamlit UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a Streamlit web interface with a multi-step ad generation wizard and an asset library browser.

**Architecture:** Thin UI orchestration layer (`src/ui/pipeline_runner.py`) calls existing pipeline components (BriefProcessor, AssetSelector, Stage1Pipeline, AssetIngestor) directly. Session state holds intermediate results between wizard steps. New DB methods added for paginated listing.

**Tech Stack:** Streamlit ≥1.30.0, existing pipeline modules

**Spec:** `docs/superpowers/specs/2026-03-26-streamlit-ui-design.md`

---

### Task 1: Add database listing methods and streamlit dependency

**Context:** The UI needs paginated asset listing and source video listing. `AssetDatabase` currently has no `list_assets` or `list_source_videos` method. Also need to add streamlit to dependencies and `make ui` target.

**Files:**
- Modify: `src/assets/database.py` (add `list_assets`, `list_source_videos`)
- Modify: `pyproject.toml` (add streamlit dependency)
- Modify: `Makefile` (add `ui` target)
- Test: `tests/test_database.py`

- [ ] **Step 1: Write failing tests for list_assets and list_source_videos**

In the existing test file, add tests (they need a real DB or mocked cursor — follow the existing test patterns in the file):

```python
class TestListMethods:
    """Tests for paginated listing methods."""

    def test_list_assets_returns_paginated_results(self, db, sample_assets):
        """list_assets returns assets ordered by created_at desc, with offset/limit."""
        results = db.list_assets(page=1, page_size=10)
        assert isinstance(results, list)
        assert len(results) <= 10
        for r in results:
            assert isinstance(r, AssetRecord)

    def test_list_assets_page_2(self, db, sample_assets):
        """Page 2 returns offset results."""
        page1 = db.list_assets(page=1, page_size=2)
        page2 = db.list_assets(page=2, page_size=2)
        if len(page1) == 2 and len(page2) > 0:
            assert page1[0].id != page2[0].id

    def test_list_source_videos(self, db, sample_source_video):
        """list_source_videos returns all source videos ordered by ingested_at desc."""
        results = db.list_source_videos()
        assert isinstance(results, list)
        for r in results:
            assert isinstance(r, SourceVideoRecord)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_database.py::TestListMethods -v`
Expected: FAIL (method does not exist)

- [ ] **Step 3: Implement list_assets and list_source_videos**

Add to `src/assets/database.py` in the CRUD — assets section:

```python
def list_assets(self, page: int = 1, page_size: int = 20) -> list[AssetRecord]:
    """Return assets paginated, ordered by created_at descending."""
    offset = (page - 1) * page_size
    with self._conn() as conn:
        cur = conn.cursor()
        cur.execute(
            f"SELECT {self._ASSET_COLS} FROM assets "
            "ORDER BY created_at DESC "
            "LIMIT %s OFFSET %s;",
            (page_size, offset),
        )
        return [self._row_to_asset(row) for row in cur.fetchall()]
```

Add to CRUD — source videos section:

```python
def list_source_videos(self) -> list[SourceVideoRecord]:
    """Return all source videos ordered by ingested_at descending."""
    with self._conn() as conn:
        cur = conn.cursor()
        cur.execute(
            f"SELECT {self._SOURCE_VIDEO_COLS} FROM source_videos "
            "ORDER BY ingested_at DESC;"
        )
        return [self._row_to_source_video(row) for row in cur.fetchall()]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_database.py::TestListMethods -v`
Expected: PASS

- [ ] **Step 5: Add streamlit dependency and Makefile target**

In `pyproject.toml`, add under `[tool.poetry.dependencies]`:
```
streamlit = ">=1.30.0"
```

In `Makefile`, add after the `clean` target (before Docker section):
```makefile
ui:
	poetry run streamlit run src/ui/app.py
```

Update `.PHONY` line to include `ui`.

- [ ] **Step 6: Run poetry lock to update lockfile**

Run: `poetry lock --no-update` (or `poetry install` if lock doesn't exist)

- [ ] **Step 7: Commit**

```bash
git add src/assets/database.py tests/test_database.py pyproject.toml Makefile
git commit -m "feat: add list_assets/list_source_videos DB methods, streamlit dep, make ui"
```

---

### Task 2: Create session state helpers (`src/ui/state.py`)

**Context:** All UI pages share session state for the wizard flow and library pagination. This module provides typed init/reset/getter functions so pages don't manipulate `st.session_state` directly with raw string keys.

**Files:**
- Create: `src/ui/state.py`
- Test: `tests/test_ui_state.py`

- [ ] **Step 1: Write failing tests for state helpers**

```python
"""Tests for src/ui/state.py session state helpers."""
import pytest
from unittest.mock import MagicMock, patch


class TestStateHelpers:
    """Test session state initialization and reset."""

    @patch("streamlit.session_state", new_callable=dict)
    def test_init_state_sets_defaults(self, mock_state):
        from src.ui.state import init_state
        init_state(mock_state)
        assert mock_state["wizard_step"] == 1
        assert mock_state["creative_brief"] is None
        assert mock_state["processed_brief"] is None
        assert mock_state["edited_segments"] is None
        assert mock_state["selection_result"] is None
        assert mock_state["render_result"] is None
        assert mock_state["running"] is False
        assert mock_state["lib_clips_page"] == 1
        assert mock_state["lib_search_query"] == ""
        assert mock_state["lib_search_tags"] == ""

    @patch("streamlit.session_state", new_callable=dict)
    def test_init_state_preserves_existing(self, mock_state):
        from src.ui.state import init_state
        mock_state["wizard_step"] = 3
        init_state(mock_state)
        assert mock_state["wizard_step"] == 3

    @patch("streamlit.session_state", new_callable=dict)
    def test_reset_to_step1_clears_downstream(self, mock_state):
        from src.ui.state import init_state, reset_to_step
        init_state(mock_state)
        mock_state["processed_brief"] = "something"
        mock_state["selection_result"] = "something"
        mock_state["render_result"] = "something"
        reset_to_step(mock_state, 1)
        assert mock_state["wizard_step"] == 1
        assert mock_state["processed_brief"] is None
        assert mock_state["edited_segments"] is None
        assert mock_state["selection_result"] is None
        assert mock_state["render_result"] is None

    @patch("streamlit.session_state", new_callable=dict)
    def test_reset_to_step2_clears_selection_and_render(self, mock_state):
        from src.ui.state import init_state, reset_to_step
        init_state(mock_state)
        mock_state["processed_brief"] = "keep"
        mock_state["selection_result"] = "clear"
        reset_to_step(mock_state, 2)
        assert mock_state["wizard_step"] == 2
        assert mock_state["processed_brief"] == "keep"
        assert mock_state["selection_result"] is None
        assert mock_state["render_result"] is None

    @patch("streamlit.session_state", new_callable=dict)
    def test_reset_to_step3_clears_render_only(self, mock_state):
        from src.ui.state import init_state, reset_to_step
        init_state(mock_state)
        mock_state["selection_result"] = "keep"
        mock_state["render_result"] = "clear"
        reset_to_step(mock_state, 3)
        assert mock_state["wizard_step"] == 3
        assert mock_state["selection_result"] == "keep"
        assert mock_state["render_result"] is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_ui_state.py -v`
Expected: FAIL (module does not exist)

- [ ] **Step 3: Implement state.py**

```python
"""Session state helpers for the Streamlit UI."""
from __future__ import annotations

from typing import Any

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
}

# Keys to clear when resetting to a given step
_CLEAR_FROM_STEP: dict[int, list[str]] = {
    1: ["creative_brief", "processed_brief", "edited_segments", "selection_result", "render_result"],
    2: ["selection_result", "render_result"],
    3: ["render_result"],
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_ui_state.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/ui/state.py tests/test_ui_state.py
git commit -m "feat(ui): add session state helpers"
```

---

### Task 3: Create pipeline runner (`src/ui/pipeline_runner.py`)

**Context:** Thin orchestration layer that wraps pipeline components. Handles lazy initialization, resource lifecycle, and exposes all operations needed by both UI pages. Replicates Stage2Pipeline's clip preparation and render brief construction logic.

**Files:**
- Create: `src/ui/pipeline_runner.py`
- Test: `tests/test_pipeline_runner.py`

**Key references:**
- `src/pipeline/stage2.py:150-265` — `_prepare_clips` and `_build_render_brief` logic to replicate
- `src/pipeline/stage2.py:95-148` — `render()` flow without the monolithic orchestration
- `src/assets/database.py` — all DB methods used
- `src/assets/ingest.py:411-455` — `ingest_precut_clips` takes `dir_path: Path`

- [ ] **Step 1: Write failing tests**

```python
"""Tests for src/ui/pipeline_runner.py."""
import pytest
from unittest.mock import MagicMock, patch, PropertyMock
from pathlib import Path


class TestPipelineRunnerInit:
    """Test lazy initialization."""

    def test_creates_without_error(self):
        with patch("src.ui.pipeline_runner.AssetDatabase"), \
             patch("src.ui.pipeline_runner.EmbeddingService"), \
             patch("src.ui.pipeline_runner.BriefProcessor"), \
             patch("src.ui.pipeline_runner.AssetSelector"), \
             patch("src.ui.pipeline_runner.Stage1Pipeline"), \
             patch("src.ui.pipeline_runner.AssetIngestor"):
            from src.ui.pipeline_runner import PipelineRunner
            runner = PipelineRunner()
            assert runner is not None


class TestOptionAccessors:
    """Test UI option list methods."""

    def test_get_caption_presets(self):
        with patch("src.ui.pipeline_runner.AssetDatabase"), \
             patch("src.ui.pipeline_runner.EmbeddingService"), \
             patch("src.ui.pipeline_runner.BriefProcessor"), \
             patch("src.ui.pipeline_runner.AssetSelector"), \
             patch("src.ui.pipeline_runner.Stage1Pipeline"), \
             patch("src.ui.pipeline_runner.AssetIngestor"):
            from src.ui.pipeline_runner import PipelineRunner
            runner = PipelineRunner()
            presets = runner.get_caption_presets()
            assert "bold_white" in presets
            assert "yellow_highlight" in presets

    def test_get_transition_types(self):
        with patch("src.ui.pipeline_runner.AssetDatabase"), \
             patch("src.ui.pipeline_runner.EmbeddingService"), \
             patch("src.ui.pipeline_runner.BriefProcessor"), \
             patch("src.ui.pipeline_runner.AssetSelector"), \
             patch("src.ui.pipeline_runner.Stage1Pipeline"), \
             patch("src.ui.pipeline_runner.AssetIngestor"):
            from src.ui.pipeline_runner import PipelineRunner
            runner = PipelineRunner()
            types = runner.get_transition_types()
            assert "dissolve" in types
            assert "fade" in types

    def test_get_voice_options(self):
        with patch("src.ui.pipeline_runner.AssetDatabase"), \
             patch("src.ui.pipeline_runner.EmbeddingService"), \
             patch("src.ui.pipeline_runner.BriefProcessor"), \
             patch("src.ui.pipeline_runner.AssetSelector"), \
             patch("src.ui.pipeline_runner.Stage1Pipeline"), \
             patch("src.ui.pipeline_runner.AssetIngestor"):
            from src.ui.pipeline_runner import PipelineRunner
            runner = PipelineRunner()
            voices = runner.get_voice_options()
            assert "Test Voice" in voices
            assert voices["Test Voice"] == "8PPRuSWFeWFHOif8A4dJ"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_pipeline_runner.py -v`
Expected: FAIL (module does not exist)

- [ ] **Step 3: Implement pipeline_runner.py**

```python
"""Thin orchestration layer for the Streamlit UI.

Wraps pipeline components, handles lazy init and resource lifecycle.
Replicates clip preparation and render brief construction from Stage2Pipeline
so the UI can call each step independently with human checkpoints.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path
from uuid import UUID

from src.assets.database import AssetDatabase, AssetRecord, SourceVideoRecord
from src.assets.embeddings import EmbeddingService
from src.assets.ingest import AssetIngestor
from src.captions.ass_generator import CAPTION_PRESETS
from src.config import settings
from src.ffmpeg.transitions import TransitionEffect, TransitionType, get_available_transitions
from src.pipeline.asset_selector import AssetSelector, SegmentAssets, SelectionResult
from src.pipeline.brief_processor import (
    BriefProcessor, CreativeBrief, ProcessedBrief, ScriptSegment, StyleConfig,
)
from src.pipeline.stage1 import RenderBrief, RenderResult, Stage1Pipeline

logger = logging.getLogger(__name__)

VOICE_OPTIONS: dict[str, str] = {
    "Test Voice": "8PPRuSWFeWFHOif8A4dJ",
}


class PipelineRunner:
    """Thin orchestration layer for the Streamlit UI."""

    def __init__(self) -> None:
        self.database = AssetDatabase(settings.database_url)
        self.embedding_service = EmbeddingService()
        self.brief_processor = BriefProcessor()
        self.asset_selector = AssetSelector()
        self.stage1 = Stage1Pipeline()
        self.ingestor = AssetIngestor(
            db=self.database,
            embedding_service=self.embedding_service,
            assets_dir=settings.assets_dir,
        )

    def close(self) -> None:
        try:
            self.database.close()
        except Exception:
            logger.debug("Error closing database", exc_info=True)

    # --- Generate Ad steps ---

    def process_brief(self, brief: CreativeBrief) -> ProcessedBrief:
        return self.brief_processor.process(brief)

    def select_assets(
        self, segments: list[ScriptSegment], style_config: StyleConfig,
    ) -> SelectionResult:
        return self.asset_selector.select(
            segments, style_config, self.database, self.embedding_service,
        )

    def prepare_and_render(
        self,
        processed: ProcessedBrief,
        selection: SelectionResult,
        brief: CreativeBrief,
    ) -> RenderResult:
        """Prepare clips (trim if needed) and render via Stage1Pipeline.

        Replicates Stage2Pipeline._prepare_clips and _build_render_brief logic.
        Auto-generates unique output path.
        """
        # Auto-generate unique output path
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = Path(f"output/ad_{timestamp}.mp4")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        temp_dir = Path(tempfile.mkdtemp(prefix="ui_render_"))
        try:
            clip_paths = self._prepare_clips(selection.segment_assets, temp_dir)

            # Build transition
            transition = None
            if brief.transition:
                try:
                    tt = TransitionType(brief.transition.lower())
                except ValueError:
                    raise ValueError(
                        f"Unknown transition '{brief.transition}'."
                    ) from None
                transition = TransitionEffect(name=tt, duration=brief.transition_duration)

            # Build caption style
            caption_style = CAPTION_PRESETS.get(brief.caption_style)
            if caption_style is None:
                raise ValueError(f"Unknown caption_style '{brief.caption_style}'.")

            render_brief = RenderBrief(
                script_text=processed.full_script,
                clip_paths=clip_paths,
                voice_id=brief.voice_id,
                caption_style=caption_style,
                resolution=(processed.platform_specs.width, processed.platform_specs.height),
                transition=transition,
                output_path=output_path,
            )

            result = self.stage1.render(render_brief)
            shutil.rmtree(temp_dir, ignore_errors=True)
            return result
        except Exception:
            logger.warning("Render failed — temp files at %s", temp_dir)
            raise

    def _prepare_clips(
        self, segment_assets_list: list[SegmentAssets], temp_dir: Path,
    ) -> list[Path]:
        """Collect and trim clips for all segments. Mirrors Stage2Pipeline._prepare_clips."""
        all_clips: list[Path] = []

        for seg_idx, sa in enumerate(segment_assets_list):
            if not sa.assets:
                raise ValueError(f"Segment {seg_idx} has no assets")

            if not sa.needs_trimming:
                for asset in sa.assets:
                    clip_path = Path(asset.file_path)
                    if not clip_path.exists():
                        raise FileNotFoundError(f"Clip missing: {clip_path}")
                    all_clips.append(clip_path)
                continue

            assets = list(sa.assets)
            for asset in assets:
                if asset.duration_seconds is None:
                    raise ValueError(
                        f"Cannot trim segment {seg_idx}: asset '{asset.filename}' "
                        f"has no duration_seconds"
                    )
            overshoot = sa.total_duration - sa.segment.target_duration

            while len(assets) > 1 and overshoot >= assets[-1].duration_seconds:
                overshoot -= assets[-1].duration_seconds
                assets.pop()

            for asset in assets[:-1]:
                clip_path = Path(asset.file_path)
                if not clip_path.exists():
                    raise FileNotFoundError(f"Clip missing: {clip_path}")
                all_clips.append(clip_path)

            last = assets[-1]
            last_path = Path(last.file_path)
            if not last_path.exists():
                raise FileNotFoundError(f"Clip missing: {last_path}")

            if overshoot > 0:
                trimmed_dur = last.duration_seconds - overshoot
                if trimmed_dur <= 0:
                    raise ValueError(
                        f"Cannot trim segment {seg_idx}: overshoot exceeds clip duration"
                    )
                trimmed_path = temp_dir / f"seg{seg_idx}_trimmed_{last.filename}"
                result = subprocess.run(
                    ["ffmpeg", "-y", "-i", str(last_path),
                     "-t", f"{trimmed_dur:.3f}", "-c", "copy", str(trimmed_path)],
                    capture_output=True, text=True,
                )
                if result.returncode != 0:
                    raise RuntimeError(f"ffmpeg trim failed: {result.stderr}")
                all_clips.append(trimmed_path)
            else:
                all_clips.append(last_path)

        return all_clips

    # --- Asset Library ---

    def search_assets(
        self, query: str, tags: list[str] | None = None, limit: int = 20,
    ) -> list[AssetRecord]:
        embedding = self.embedding_service.embed_text(query)
        filters = {"tags": tags} if tags else None
        return self.database.search_by_content(embedding, limit=limit, filters=filters)

    def list_assets(self, page: int = 1, page_size: int = 20) -> list[AssetRecord]:
        return self.database.list_assets(page=page, page_size=page_size)

    def list_source_videos(self) -> list[SourceVideoRecord]:
        return self.database.list_source_videos()

    def get_scenes_for_source(self, source_id: UUID) -> list[AssetRecord]:
        return self.database.get_scenes_for_source(source_id)

    def ingest_file(
        self, video_path: Path, scene_type: str | None = None,
        tags: list[str] | None = None, source: str | None = None,
        threshold: float = 27.0,
    ):
        return self.ingestor.ingest_file(
            video_path, scene_type=scene_type, tags=tags,
            source=source, scene_threshold=threshold,
        )

    def ingest_directory(
        self, dir_path: Path, scene_type: str | None = None,
        tags: list[str] | None = None, source: str | None = None,
        threshold: float = 27.0,
    ):
        return self.ingestor.ingest_directory(
            dir_path, scene_type=scene_type, tags=tags,
            source=source, scene_threshold=threshold,
        )

    def ingest_precut_clips(
        self, dir_path: Path, tags: list[str] | None = None,
        source: str | None = None,
    ):
        return self.ingestor.ingest_precut_clips(
            dir_path, tags=tags, source=source,
        )

    def reingest_source(self, source_id: UUID, threshold: float = 27.0):
        return self.ingestor.reingest_source(source_id, scene_threshold=threshold)

    def get_storage_stats(self) -> dict:
        return self.ingestor.get_storage_stats()

    # --- UI option lists ---

    def get_caption_presets(self) -> list[str]:
        return list(CAPTION_PRESETS.keys())

    def get_transition_types(self) -> list[str]:
        return get_available_transitions()

    def get_voice_options(self) -> dict[str, str]:
        return dict(VOICE_OPTIONS)

    def asset_count(self) -> int:
        return self.database.count()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_pipeline_runner.py -v`
Expected: PASS

- [ ] **Step 5: Run full test suite**

Run: `poetry run pytest`
Expected: All existing tests still pass

- [ ] **Step 6: Commit**

```bash
git add src/ui/pipeline_runner.py tests/test_pipeline_runner.py
git commit -m "feat(ui): add pipeline runner orchestration layer"
```

---

### Task 4: Create Streamlit app entry point (`src/ui/app.py`)

**Context:** The main Streamlit app that sets page config, initializes session state and PipelineRunner, renders the sidebar, and routes to pages. Uses `st.cache_resource` for PipelineRunner lifecycle.

**Files:**
- Create: `src/ui/app.py`
- Create: `src/ui/pages/__init__.py`

- [ ] **Step 1: Create pages directory**

```bash
mkdir -p src/ui/pages
touch src/ui/pages/__init__.py
```

- [ ] **Step 2: Implement app.py**

```python
"""Streamlit app entry point — page config, sidebar, routing."""
from __future__ import annotations

import logging

import streamlit as st

from src.ui.pipeline_runner import PipelineRunner
from src.ui.state import init_state

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@st.cache_resource
def get_runner() -> PipelineRunner:
    """Create a singleton PipelineRunner (cached across reruns)."""
    return PipelineRunner()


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
    page = st.sidebar.radio("Navigation", ["Generate Ad", "Asset Library"], label_visibility="collapsed")

    # --- Sidebar settings (shared) ---
    st.sidebar.markdown("---")
    st.sidebar.header("Pipeline Settings")

    st.sidebar.selectbox("Platform", ["meta", "tiktok", "youtube_shorts"], key="platform")
    st.sidebar.selectbox("Caption Style", runner.get_caption_presets(), key="caption_style")

    voice_names = list(runner.get_voice_options().keys())
    st.sidebar.selectbox("Voice", voice_names, key="voice_name")

    st.sidebar.slider("Target Duration (s)", 15, 60, 30, key="duration_target")
    st.sidebar.slider("Style Consistency", 0.0, 1.0, 0.4, step=0.05, key="style_consistency")
    st.sidebar.selectbox(
        "Anchor Mode", ["first_clip", "reference_clip", "average"], key="anchor_mode",
    )

    if st.session_state.get("anchor_mode") == "reference_clip":
        st.sidebar.text_input("Reference Video Path", key="reference_path")

    st.sidebar.text_input("Tags (comma-separated)", key="tags_input")

    transition_options = ["None"] + runner.get_transition_types()
    st.sidebar.selectbox("Transition", transition_options, key="transition")

    if st.session_state.get("transition", "None") != "None":
        st.sidebar.slider("Transition Duration (s)", 0.1, 2.0, 0.5, step=0.1, key="transition_duration")

    # --- Route to page ---
    if page == "Generate Ad":
        from src.ui.pages.generate import render_generate_page
        render_generate_page()
    elif page == "Asset Library":
        from src.ui.pages.library import render_library_page
        render_library_page()


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Verify app loads without error**

Run: `poetry run python -c "from src.ui.app import main; print('import ok')"`
Expected: `import ok` (won't actually run Streamlit, just verifies imports)

- [ ] **Step 4: Commit**

```bash
git add src/ui/app.py src/ui/pages/__init__.py
git commit -m "feat(ui): add Streamlit app entry point with sidebar"
```

---

### Task 5: Implement Generate Ad page (`src/ui/pages/generate.py`)

**Context:** The 4-step wizard: Brief Input → Review Segments → Review Assets → Results. This is the largest task. Each step renders conditionally based on `wizard_step` in session state.

**Files:**
- Create: `src/ui/pages/generate.py`

**Key references:**
- `src/pipeline/brief_processor.py:22-63` — CreativeBrief fields and validation
- `src/pipeline/brief_processor.py:67-73` — ScriptSegment fields
- `src/pipeline/asset_selector.py:21-40` — SegmentAssets and SelectionResult fields
- `src/ui/state.py` — session state keys and reset logic
- `src/ui/pipeline_runner.py` — PipelineRunner methods and VOICE_OPTIONS

- [ ] **Step 1: Implement generate.py with all 4 steps**

```python
"""Generate Ad page — 4-step wizard with human checkpoints."""
from __future__ import annotations

import logging
from pathlib import Path

import streamlit as st

from src.pipeline.brief_processor import CreativeBrief, ScriptSegment, StyleConfig
from src.ui.pipeline_runner import PipelineRunner, VOICE_OPTIONS
from src.ui.state import reset_to_step

logger = logging.getLogger(__name__)


def _get_runner() -> PipelineRunner:
    return st.session_state["pipeline_runner"]


def _parse_tags() -> list[str]:
    raw = st.session_state.get("tags_input", "")
    return [t.strip() for t in raw.split(",") if t.strip()]


def _build_brief() -> CreativeBrief:
    """Build CreativeBrief from current session state / sidebar values."""
    voice_name = st.session_state.get("voice_name", "Test Voice")
    voice_id = VOICE_OPTIONS.get(voice_name, "8PPRuSWFeWFHOif8A4dJ")

    transition = st.session_state.get("transition", "None")
    if transition == "None":
        transition = None

    ref_path = st.session_state.get("reference_path", "")
    reference_path = Path(ref_path) if ref_path else None

    tags = _parse_tags()

    kwargs = dict(
        platform=st.session_state.get("platform", "meta"),
        duration_target=st.session_state.get("duration_target", 30),
        style_consistency=st.session_state.get("style_consistency", 0.4),
        style_anchor_mode=st.session_state.get("anchor_mode", "first_clip"),
        style_reference_path=reference_path,
        transition=transition,
        transition_duration=st.session_state.get("transition_duration", 0.5),
        voice_id=voice_id,
        caption_style=st.session_state.get("caption_style", "bold_white"),
        tags=tags,
    )

    # Build based on input mode
    if st.session_state.get("brief_mode") == "Free-form":
        kwargs["brief_text"] = st.session_state.get("brief_freeform", "")
        kwargs["creative_direction"] = st.session_state.get("creative_direction", "")
    else:
        kwargs["hook_text"] = st.session_state.get("hook_text", "")
        kwargs["body_text"] = st.session_state.get("body_text", "")
        kwargs["cta_text"] = st.session_state.get("cta_text", "")
        kwargs["creative_direction"] = st.session_state.get("creative_direction", "")

    return CreativeBrief(**kwargs)


def _render_step1() -> None:
    """Step 1: Brief Input."""
    st.header("Step 1: Creative Brief")

    st.radio("Input mode", ["Structured", "Free-form"], key="brief_mode", horizontal=True)

    if st.session_state.get("brief_mode") == "Free-form":
        st.text_area(
            "Brief text",
            placeholder="Describe your ad concept in a few sentences...",
            key="brief_freeform",
            height=150,
        )
    else:
        st.text_input("Hook", placeholder="Grab attention in 3 seconds", key="hook_text")
        st.text_area("Body", placeholder="Main message, benefits, proof points", key="body_text", height=100)
        st.text_input("CTA", placeholder="Shop now / Learn more / Download", key="cta_text")

    st.text_area(
        "Creative Direction",
        placeholder="e.g. Warm tones, fast cuts, lifestyle feel",
        key="creative_direction",
        height=80,
    )

    if st.button("Process Brief", disabled=st.session_state.get("running", False)):
        runner = _get_runner()

        # Check asset library
        if runner.asset_count() == 0:
            st.warning("No assets in database. Go to Asset Library to ingest videos first.")
            return

        try:
            st.session_state["running"] = True
            brief = _build_brief()
            with st.spinner("Processing brief..."):
                processed = runner.process_brief(brief)
            st.session_state["creative_brief"] = brief
            st.session_state["processed_brief"] = processed
            st.session_state["wizard_step"] = 2
            st.rerun()
        except Exception as e:
            st.error(f"Brief processing failed: {e}")
        finally:
            st.session_state["running"] = False


def _render_step2() -> None:
    """Step 2: Review & Edit Segments."""
    st.header("Step 2: Review & Edit Segments")

    processed = st.session_state["processed_brief"]
    segments = processed.segments

    edited = []
    for i, seg in enumerate(segments):
        with st.expander(f"{seg.segment_type.upper()} — {seg.target_duration:.1f}s", expanded=True):
            text = st.text_area(
                "Voiceover text", value=seg.segment_text,
                key=f"seg_text_{i}", height=80,
            )
            queries = st.text_area(
                "Visual search queries (one per line)",
                value="\n".join(seg.visual_search_queries),
                key=f"seg_queries_{i}", height=80,
            )
            duration = st.number_input(
                "Target duration (s)", value=seg.target_duration,
                min_value=1.0, max_value=30.0, step=0.5,
                key=f"seg_duration_{i}",
            )
            style_hint = st.text_input(
                "Visual style hint", value=seg.visual_style_hint,
                key=f"seg_style_{i}",
            )
            edited.append({
                "text": text, "queries": queries, "duration": duration,
                "style_hint": style_hint, "type": seg.segment_type,
            })

    # Full script preview
    full_script = " ".join(e["text"] for e in edited)
    st.subheader("Full Script Preview")
    st.text(full_script)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Back to Brief"):
            reset_to_step(st.session_state, 1)
            st.rerun()
    with col2:
        if st.button("Select Assets", disabled=st.session_state.get("running", False)):
            # Validate
            for i, e in enumerate(edited):
                query_list = [q.strip() for q in e["queries"].split("\n") if q.strip()]
                if not e["text"].strip():
                    st.error(f"Segment {i+1} has empty voiceover text.")
                    return
                if not query_list:
                    st.error(f"Segment {i+1} has no search queries.")
                    return
                if e["duration"] <= 0:
                    st.error(f"Segment {i+1} has invalid duration.")
                    return

            try:
                st.session_state["running"] = True
                # Build updated segments
                updated_segments = []
                for e in edited:
                    query_list = [q.strip() for q in e["queries"].split("\n") if q.strip()]
                    updated_segments.append(ScriptSegment(
                        segment_text=e["text"],
                        segment_type=e["type"],
                        target_duration=e["duration"],
                        visual_search_queries=query_list,
                        visual_style_hint=e["style_hint"],
                    ))

                brief = st.session_state["creative_brief"]
                style_config = StyleConfig(
                    consistency=brief.style_consistency,
                    anchor_mode=brief.style_anchor_mode,
                    reference_path=brief.style_reference_path,
                    tags=brief.tags,
                )

                with st.spinner("Selecting assets..."):
                    runner = _get_runner()
                    selection = runner.select_assets(updated_segments, style_config)

                st.session_state["edited_segments"] = edited
                st.session_state["selection_result"] = selection
                # Update processed brief with edited segments
                processed.segments[:] = updated_segments
                processed.full_script = " ".join(e["text"] for e in edited)
                st.session_state["wizard_step"] = 3
                st.rerun()
            except Exception as e:
                st.error(f"Asset selection failed: {e}")
            finally:
                st.session_state["running"] = False


def _render_step3() -> None:
    """Step 3: Review Assets & Render."""
    st.header("Step 3: Review Selected Assets")

    selection = st.session_state["selection_result"]

    # Style coherence
    score = selection.style_coherence_score
    if score > 0.7:
        st.success(f"Style Coherence: {score:.2f} (good)")
    elif score > 0.5:
        st.warning(f"Style Coherence: {score:.2f} (mixed)")
    else:
        st.error(f"Style Coherence: {score:.2f} (inconsistent)")

    # Per-segment assets
    for sa in selection.segment_assets:
        seg = sa.segment
        with st.expander(
            f"{seg.segment_type.upper()} — {sa.total_duration:.1f}s / {seg.target_duration:.1f}s target — {len(sa.assets)} clips",
            expanded=True,
        ):
            rows = []
            for j, asset in enumerate(sa.assets):
                cs = sa.per_asset_content_scores[j] if j < len(sa.per_asset_content_scores) else 0.0
                ss = sa.per_asset_style_scores[j] if j < len(sa.per_asset_style_scores) else 0.0
                source_name = ""
                if asset.source_video_id:
                    # Just show the source_video_id for now (no extra DB call)
                    source_name = str(asset.source_video_id)[:8]
                rows.append({
                    "Filename": asset.filename,
                    "Duration": f"{asset.duration_seconds or 0:.1f}s",
                    "Content Score": f"{cs:.2f}",
                    "Style Score": f"{ss:.2f}",
                    "Source": source_name,
                })
            if rows:
                st.table(rows)

    # Re-selection controls
    st.subheader("Adjust & Re-select")
    reselect_col1, reselect_col2 = st.columns(2)
    with reselect_col1:
        new_consistency = st.slider(
            "Style Consistency", 0.0, 1.0,
            value=st.session_state.get("style_consistency", 0.4),
            step=0.05, key="reselect_consistency",
        )
    with reselect_col2:
        new_tags = st.text_input("Tags", value=st.session_state.get("tags_input", ""), key="reselect_tags")

    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("Back to Segments"):
            reset_to_step(st.session_state, 2)
            st.rerun()
    with col2:
        if st.button("Re-select Assets", disabled=st.session_state.get("running", False)):
            try:
                st.session_state["running"] = True
                brief = st.session_state["creative_brief"]
                processed = st.session_state["processed_brief"]

                parsed_tags = [t.strip() for t in new_tags.split(",") if t.strip()]
                style_config = StyleConfig(
                    consistency=new_consistency,
                    anchor_mode=brief.style_anchor_mode,
                    reference_path=brief.style_reference_path,
                    tags=parsed_tags,
                )

                with st.spinner("Re-selecting assets..."):
                    runner = _get_runner()
                    selection = runner.select_assets(processed.segments, style_config)
                st.session_state["selection_result"] = selection
                st.rerun()
            except Exception as e:
                st.error(f"Re-selection failed: {e}")
            finally:
                st.session_state["running"] = False
    with col3:
        if st.button("Render Video", disabled=st.session_state.get("running", False), type="primary"):
            try:
                st.session_state["running"] = True
                runner = _get_runner()
                processed = st.session_state["processed_brief"]
                brief = st.session_state["creative_brief"]

                with st.status("Rendering...", expanded=True) as status:
                    st.write("Composing video...")
                    st.write("Generating voiceover...")
                    st.write("Creating captions...")
                    st.write("Mixing audio...")
                    result = runner.prepare_and_render(processed, selection, brief)
                    status.update(label="Render complete!", state="complete")

                st.session_state["render_result"] = result
                st.session_state["wizard_step"] = 4
                st.rerun()
            except Exception as e:
                st.error(f"Rendering failed: {e}")
            finally:
                st.session_state["running"] = False


def _render_step4() -> None:
    """Step 4: Results."""
    st.header("Step 4: Results")

    result = st.session_state["render_result"]
    selection = st.session_state["selection_result"]

    # Video player
    if result.output_path.exists():
        st.video(str(result.output_path))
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

    # Download
    if result.output_path.exists():
        with open(result.output_path, "rb") as f:
            st.download_button(
                "Download Video",
                data=f.read(),
                file_name=result.output_path.name,
                mime="video/mp4",
            )

    # Approve / Reject
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("Approve"):
            logger.info("Ad APPROVED: %s", result.output_path)
            st.success("Ad approved!")
    with col2:
        if st.button("Reject"):
            logger.info("Ad REJECTED: %s", result.output_path)
            st.warning("Ad rejected.")
    with col3:
        if st.button("Start New"):
            reset_to_step(st.session_state, 1)
            st.rerun()


def render_generate_page() -> None:
    """Main entry point for the Generate Ad page."""
    step = st.session_state.get("wizard_step", 1)

    # Progress indicator
    steps = ["Brief Input", "Review Segments", "Review Assets", "Results"]
    cols = st.columns(len(steps))
    for i, (col, label) in enumerate(zip(cols, steps), 1):
        if i < step:
            col.markdown(f"~~{i}. {label}~~")
        elif i == step:
            col.markdown(f"**{i}. {label}** ←")
        else:
            col.markdown(f"{i}. {label}")

    st.markdown("---")

    if step == 1:
        _render_step1()
    elif step == 2:
        _render_step2()
    elif step == 3:
        _render_step3()
    elif step == 4:
        _render_step4()
```

- [ ] **Step 2: Verify imports work**

Run: `poetry run python -c "from src.ui.pages.generate import render_generate_page; print('ok')"`
Expected: `ok`

- [ ] **Step 3: Commit**

```bash
git add src/ui/pages/generate.py
git commit -m "feat(ui): add Generate Ad page with 4-step wizard"
```

---

### Task 6: Implement Asset Library page (`src/ui/pages/library.py`)

**Context:** Two-tab page for browsing scene clips and source videos, plus upload/ingest section and storage stats.

**Files:**
- Create: `src/ui/pages/library.py`

**Key references:**
- `src/assets/database.py` — AssetRecord, SourceVideoRecord fields
- `src/assets/ingest.py:411-455` — `ingest_precut_clips` takes `dir_path: Path`
- `src/ui/pipeline_runner.py` — all asset library methods

- [ ] **Step 1: Implement library.py**

```python
"""Asset Library page — browse clips, source videos, upload/ingest."""
from __future__ import annotations

import logging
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

    # Search section
    col1, col2 = st.columns([3, 1])
    with col1:
        query = st.text_input("Semantic search", key="lib_search_query",
                              placeholder="e.g. person using laptop outdoors")
    with col2:
        tags_str = st.text_input("Tags filter", key="lib_search_tags",
                                 placeholder="fashion,beauty")

    if st.button("Search", key="lib_search_btn"):
        st.session_state["lib_clips_page"] = 1

    search_query = st.session_state.get("lib_search_query", "").strip()
    tags_filter = [t.strip() for t in st.session_state.get("lib_search_tags", "").split(",") if t.strip()]

    if search_query:
        try:
            assets = runner.search_assets(search_query, tags=tags_filter or None, limit=50)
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
        header = f"{asset.filename} — {asset.duration_seconds or 0:.1f}s — [{tags_display}]"
        with st.expander(header):
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"**Scene type:** {asset.scene_type or 'N/A'}")
                st.write(f"**Duration:** {asset.duration_seconds or 0:.1f}s")
                st.write(f"**Resolution:** {asset.resolution_w}x{asset.resolution_h}")
            with col2:
                st.write(f"**Source video:** {asset.source_video_id or 'N/A'}")
                if asset.start_sec is not None:
                    st.write(f"**Timestamps:** {asset.start_sec:.1f}s – {asset.end_sec:.1f}s")
                st.write(f"**Tags:** {tags_display}")

    # Pagination (only for non-search mode)
    if not search_query:
        page = st.session_state.get("lib_clips_page", 1)
        col1, col2, col3 = st.columns([1, 2, 1])
        with col1:
            if page > 1 and st.button("← Previous"):
                st.session_state["lib_clips_page"] = page - 1
                st.rerun()
        with col2:
            st.write(f"Page {page}")
        with col3:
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
        ingested = video.ingested_at.strftime("%Y-%m-%d %H:%M") if video.ingested_at else "unknown"
        header = (
            f"{video.filename} — {video.duration_seconds or 0:.0f}s — "
            f"{video.scene_count} scenes — {ingested}"
        )
        with st.expander(header):
            # Child scenes
            if video.id:
                scenes = runner.get_scenes_for_source(video.id)
                if scenes:
                    scene_rows = [
                        {"Filename": s.filename, "Duration": f"{s.duration_seconds or 0:.1f}s",
                         "Scene Index": s.scene_index}
                        for s in scenes
                    ]
                    st.table(scene_rows)
                else:
                    st.write("No scene clips found.")

            # Re-ingest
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

    # Common optional fields
    col1, col2 = st.columns(2)
    with col1:
        scene_type = st.text_input("Scene type (optional)", key="ingest_scene_type")
    with col2:
        tags_str = st.text_input("Tags (comma-separated, optional)", key="ingest_tags")

    tags = [t.strip() for t in tags_str.split(",") if t.strip()] if tags_str else []

    if upload_mode == "Single Video":
        uploaded = st.file_uploader("Upload video", type=["mp4", "mov", "avi", "mkv", "webm"])
        threshold = st.slider("Scene detection threshold", 10.0, 50.0, 27.0, step=1.0)

        if uploaded and st.button("Ingest"):
            try:
                with tempfile.NamedTemporaryFile(suffix=f"_{uploaded.name}", delete=False) as tmp:
                    tmp.write(uploaded.read())
                    tmp_path = Path(tmp.name)
                with st.spinner("Ingesting video..."):
                    result = runner.ingest_file(
                        tmp_path, scene_type=scene_type or None,
                        tags=tags or None, threshold=threshold,
                    )
                if result.skipped:
                    st.warning(f"Video already ingested (skipped).")
                else:
                    st.success(f"Ingested: {result.scene_count} scenes detected")
            except Exception as e:
                st.error(f"Ingest failed: {e}")

    elif upload_mode == "Directory":
        dir_path = st.text_input("Directory path", placeholder="/path/to/videos/")
        threshold = st.slider("Scene detection threshold", 10.0, 50.0, 27.0, step=1.0, key="dir_thresh")

        if dir_path and st.button("Ingest Directory"):
            path = Path(dir_path)
            if not path.is_dir():
                st.error(f"Not a valid directory: {dir_path}")
            else:
                try:
                    with st.spinner("Ingesting directory..."):
                        results = runner.ingest_directory(
                            path, scene_type=scene_type or None,
                            tags=tags or None, threshold=threshold,
                        )
                    total_scenes = sum(r.scene_count for r in results if not r.skipped)
                    skipped = sum(1 for r in results if r.skipped)
                    st.success(f"Ingested {len(results) - skipped} videos ({total_scenes} scenes). Skipped: {skipped}")
                except Exception as e:
                    st.error(f"Directory ingest failed: {e}")

    elif upload_mode == "Pre-cut Clips":
        uploaded_files = st.file_uploader(
            "Upload pre-cut clips", type=["mp4", "mov", "avi", "mkv", "webm"],
            accept_multiple_files=True,
        )

        if uploaded_files and st.button("Ingest Clips"):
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
```

- [ ] **Step 2: Verify imports work**

Run: `poetry run python -c "from src.ui.pages.library import render_library_page; print('ok')"`
Expected: `ok`

- [ ] **Step 3: Commit**

```bash
git add src/ui/pages/library.py
git commit -m "feat(ui): add Asset Library page with search, browse, upload"
```

---

### Task 7: Manual smoke test and final cleanup

**Context:** Verify the app launches, all imports resolve, and navigation works. Fix any issues found.

**Files:**
- Possibly modify: any file from tasks 1–6 if fixes needed

- [ ] **Step 1: Run full test suite**

Run: `poetry run pytest -v`
Expected: All tests pass (existing + new)

- [ ] **Step 2: Run linter**

Run: `poetry run ruff check src/ui/ tests/test_ui_state.py tests/test_pipeline_runner.py`
Expected: No errors (fix any that appear)

- [ ] **Step 3: Verify Streamlit app imports cleanly**

Run: `poetry run python -c "from src.ui.app import main; print('Streamlit app imports OK')"`
Expected: `Streamlit app imports OK`

- [ ] **Step 4: Verify make ui target exists**

Run: `make -n ui`
Expected: Shows the streamlit run command

- [ ] **Step 5: Commit any fixes**

```bash
git add src/ui/ tests/test_ui_state.py tests/test_pipeline_runner.py
git commit -m "fix(ui): address lint and import issues from smoke test"
```
