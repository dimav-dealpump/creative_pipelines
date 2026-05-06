"""Merge consecutive SRT cues when the first doesn't end with terminal punctuation.

HeyGen sometimes splits one spoken sentence across two SRT cues (e.g.
"Ruby red + purple looks" / "bold."). The v1 brief contract requires every
segment to span exactly one cue, so the LLM extractor either emits an
invalid multi-cue segment or drops the second fragment.

This script joins fragment pairs (and chains of three+) into one cue:
    cue_i = (i.start_s, j.end_s, i.text + " " + j.text)
where j is the first cue whose text ends in `.!?`. Cue indices are
re-sequenced 1..N to keep the SRT well-formed.

Usage:
    python scripts/merge_srt_fragments.py <path/to/trimmed.srt>

Mutates the file in place. Idempotent: a fully-terminated SRT is unchanged.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from repo root: `python scripts/merge_srt_fragments.py …`
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smm.heygen.srt import SrtCue, parse_srt, write_srt


_TERMINAL = (".", "!", "?")


def merge_fragments(cues: list[SrtCue]) -> list[SrtCue]:
    """Join fragment chains until each surviving cue ends with .!? or is the last cue."""
    merged: list[SrtCue] = []
    buf_text: str | None = None
    buf_start: float | None = None
    for cue in cues:
        text = cue.text.strip()
        if buf_text is None:
            buf_text = text
            buf_start = cue.start_s
        else:
            buf_text = f"{buf_text} {text}"
        if text.endswith(_TERMINAL):
            merged.append(SrtCue(
                index=len(merged) + 1,
                start_s=buf_start,  # type: ignore[arg-type]
                end_s=cue.end_s,
                text=buf_text,
            ))
            buf_text = None
            buf_start = None
    # Flush a trailing fragment chain that never terminated
    if buf_text is not None:
        merged.append(SrtCue(
            index=len(merged) + 1,
            start_s=buf_start,  # type: ignore[arg-type]
            end_s=cues[-1].end_s,
            text=buf_text,
        ))
    return merged


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("srt", type=Path)
    args = p.parse_args()
    cues = parse_srt(args.srt)
    merged = merge_fragments(cues)
    write_srt(merged, args.srt)
    print(f"merged {len(cues)} → {len(merged)} cues at {args.srt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
