import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from src.pipeline.intermediates import (
    save_intermediate,
    load_intermediate,
    delete_intermediate,
    cleanup_stale_intermediates,
)
from src.voiceover.elevenlabs_tts import WordTimestamp
from src.captions.ass_generator import CaptionStyle


def _make_timestamps() -> list[WordTimestamp]:
    return [
        WordTimestamp(word="hello", start_ms=0, end_ms=500),
        WordTimestamp(word="world", start_ms=500, end_ms=1000),
    ]


class TestSaveIntermediate:
    def test_saves_video_and_metadata(self, tmp_path: Path) -> None:
        intermediates_dir = tmp_path / ".intermediates"
        pre_caption_video = tmp_path / "mixed.mp4"
        pre_caption_video.write_bytes(b"fake video data")
        timestamps = _make_timestamps()
        style = CaptionStyle.BOLD_WHITE
        output_path = tmp_path / "final.mp4"

        render_id = save_intermediate(
            pre_caption_video=pre_caption_video,
            word_timestamps=timestamps,
            caption_style=style,
            output_path=output_path,
            intermediates_dir=intermediates_dir,
        )

        inter_dir = intermediates_dir / render_id
        assert inter_dir.exists()
        assert (inter_dir / "pre_caption.mp4").exists()
        assert (inter_dir / "pre_caption.mp4").read_bytes() == b"fake video data"

        meta = json.loads((inter_dir / "metadata.json").read_text())
        assert len(meta["word_timestamps"]) == 2
        assert meta["word_timestamps"][0]["word"] == "hello"
        assert meta["output_path"] == str(output_path)
        assert "created_at" in meta

    def test_render_id_format(self, tmp_path: Path) -> None:
        intermediates_dir = tmp_path / ".intermediates"
        video = tmp_path / "mixed.mp4"
        video.write_bytes(b"data")

        render_id = save_intermediate(
            pre_caption_video=video,
            word_timestamps=_make_timestamps(),
            caption_style=CaptionStyle(),
            output_path=tmp_path / "out.mp4",
            intermediates_dir=intermediates_dir,
        )

        parts = render_id.split("_")
        assert len(parts) == 3
        assert len(parts[0]) == 8
        assert len(parts[1]) == 6
        assert len(parts[2]) == 4


class TestLoadIntermediate:
    def test_loads_metadata_and_paths(self, tmp_path: Path) -> None:
        intermediates_dir = tmp_path / ".intermediates"
        video = tmp_path / "mixed.mp4"
        video.write_bytes(b"video data")
        style = CaptionStyle(font_size=72)

        render_id = save_intermediate(
            pre_caption_video=video,
            word_timestamps=_make_timestamps(),
            caption_style=style,
            output_path=tmp_path / "final.mp4",
            intermediates_dir=intermediates_dir,
        )

        result = load_intermediate(render_id, intermediates_dir)

        assert result["pre_caption_video"] == intermediates_dir / render_id / "pre_caption.mp4"
        assert len(result["word_timestamps"]) == 2
        assert result["word_timestamps"][0].word == "hello"
        assert result["word_timestamps"][0].start_ms == 0
        assert result["output_path"] == str(tmp_path / "final.mp4")

    def test_missing_intermediate_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_intermediate("nonexistent_id", tmp_path / ".intermediates")


class TestDeleteIntermediate:
    def test_deletes_directory(self, tmp_path: Path) -> None:
        intermediates_dir = tmp_path / ".intermediates"
        video = tmp_path / "mixed.mp4"
        video.write_bytes(b"data")

        render_id = save_intermediate(
            pre_caption_video=video,
            word_timestamps=_make_timestamps(),
            caption_style=CaptionStyle(),
            output_path=tmp_path / "out.mp4",
            intermediates_dir=intermediates_dir,
        )

        assert (intermediates_dir / render_id).exists()
        delete_intermediate(render_id, intermediates_dir)
        assert not (intermediates_dir / render_id).exists()

    def test_missing_intermediate_is_noop(self, tmp_path: Path) -> None:
        delete_intermediate("nonexistent", tmp_path / ".intermediates")


class TestCleanupStaleIntermediates:
    def test_deletes_old_entries(self, tmp_path: Path) -> None:
        intermediates_dir = tmp_path / ".intermediates"
        video = tmp_path / "mixed.mp4"
        video.write_bytes(b"data")

        render_id = save_intermediate(
            pre_caption_video=video,
            word_timestamps=_make_timestamps(),
            caption_style=CaptionStyle(),
            output_path=tmp_path / "out.mp4",
            intermediates_dir=intermediates_dir,
        )

        meta_path = intermediates_dir / render_id / "metadata.json"
        meta = json.loads(meta_path.read_text())
        meta["created_at"] = (datetime.now() - timedelta(hours=7)).isoformat()
        meta_path.write_text(json.dumps(meta))

        deleted = cleanup_stale_intermediates(intermediates_dir, max_age_hours=6.0)
        assert deleted == 1
        assert not (intermediates_dir / render_id).exists()

    def test_keeps_fresh_entries(self, tmp_path: Path) -> None:
        intermediates_dir = tmp_path / ".intermediates"
        video = tmp_path / "mixed.mp4"
        video.write_bytes(b"data")

        render_id = save_intermediate(
            pre_caption_video=video,
            word_timestamps=_make_timestamps(),
            caption_style=CaptionStyle(),
            output_path=tmp_path / "out.mp4",
            intermediates_dir=intermediates_dir,
        )

        deleted = cleanup_stale_intermediates(intermediates_dir, max_age_hours=6.0)
        assert deleted == 0
        assert (intermediates_dir / render_id).exists()

    def test_empty_dir_returns_zero(self, tmp_path: Path) -> None:
        deleted = cleanup_stale_intermediates(tmp_path / ".intermediates", max_age_hours=6.0)
        assert deleted == 0
