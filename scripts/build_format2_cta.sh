#!/usr/bin/env bash
# Build assets/smm/format2_cta.mp4 by cropping the outro tail of a finished
# format-1 reel. Output is the static CTA clip that smm.format2.compositor
# .append_cta concatenates onto every format-2 reel.
#
# Source: output/reel_blush_pink.mp4 (production format-1 reel; user prefers
# the speaker take in this reel over output/full_color_combos_reel.mp4 —
# "model is better a bit", 2026-05-21). Note this reel was rendered before
# the endcard_quiz_cropped switch, so its Phase B uses the full multi-screen
# endcard_quiz.mp4 (~3.7 s) rather than the cropped variant (~2.1 s).
#
# Output codec params MUST match compose_reel's output spec so the downstream
# concat in append_cta is bit-clean:
#   video: h264 yuv420p 1080x1920 25fps crf=18 preset=medium
#   audio: aac 48kHz stereo 192k
#
# CROP WINDOW: 6.07 s starting at 36.65 s, empirically the start of the
# blush_pink outro composition (Phase A clothes flatlay first frame; last-
# segment caption is still mid-fade at this point, mirroring the equivalent
# point in full_color_combos_reel.mp4 at t=28.20 s).
#
# Re-run this script whenever the canonical format-1 outro changes.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${REPO_ROOT}/output/reel_blush_pink.mp4"
DST="${REPO_ROOT}/assets/smm/format2_cta.mp4"
START=36.65
DURATION=6.07

if [[ ! -f "$SRC" ]]; then
  echo "ERROR: source reel not found: $SRC" >&2
  echo "       Render or restore the blush_pink reel before re-running this script." >&2
  exit 1
fi

mkdir -p "$(dirname "$DST")"
TMP="${DST}.tmp"

# -ss BEFORE -i = fast seek (keyframe-snap); we re-encode anyway so accuracy
# is preserved by the decoder.
ffmpeg -y -hide_banner -loglevel error \
  -ss "$START" -i "$SRC" -t "$DURATION" \
  -map 0:v:0 -map 0:a:0 \
  -c:v libx264 -pix_fmt yuv420p -crf 18 -preset medium -r 25 \
  -c:a aac -b:a 192k -ar 48000 -ac 2 \
  -fflags +genpts \
  -movflags +faststart \
  -f mp4 \
  "$TMP"

mv "$TMP" "$DST"

echo "wrote $DST"
ffprobe -v error -show_entries format=duration -of default=nk=1:nw=1 "$DST"
