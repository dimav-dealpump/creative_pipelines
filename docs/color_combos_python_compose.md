# Color-Combos compositing — Python frame-loop approach

This document captures the design of `scripts/build_color_combos.py`, the
**first** working pipeline for the "Color Combos" reel. It is preserved here
for reference even though the production path moved to an ffmpeg-native
approach (see `scripts/build_color_combos_ffmpeg.py`).

> Why keep both? The Python loop is a useful debugging fallback when the
> ffmpeg filter graph misbehaves on a new asset, and it documents the layer
> stack we want ffmpeg to reproduce.

## What it produces

`assets/composite_color_combos.mp4` — a 1080×1920 @ 25fps reel composited
from `assets/full_sample.mp4` plus Pantone cards plus model cutouts, driven
by per-segment timing in `assets/full_sample_text.srt`.

## Layer stack (back → front)

1. **Blurred backdrop** — `gblur sigma=24` over `full_sample.mp4`
2. **Pantone card pair** — base color (left, slight CCW rotation) + active
   contrast color (right, slight CW rotation), partially occluded by the
   speaker silhouette
3. **RVM-matted speaker** — full-frame cutout from `full_sample.mp4`,
   alpha-composited so cards behind her body are masked
4. **Caption pill** — `{BASE} + {CONTRAST}` on a colored pill matching the
   base hex, with `feels {adj}` in white below
5. **4-model cutout row** — bottom band, 4 of the 10 cutouts in
   `assets/smm/models/cutouts/` chosen per-segment

## State machine

Each main SRT segment is split into two halves so we can show both contrast
combinations the script names. The outro (lines 7+8) is a single state.

```
SEGMENTS = [
    (0.000,  4.356, "red",    "black", "bold",    "cream",    "elegant"),
    (4.356,  8.712, "pink",   "white", "soft",    "navy",     "refined"),
    (8.712, 13.416, "blue",   "white", "fresh",   "brown",    "expensive"),
    (13.416, 18.295, "yellow", "white", "bright",  "black",    "powerful"),
    (18.295, 23.000, "gray",   "black", "minimal", "burgundy", "rich"),
    (23.000, 27.878, "purple", "white", "dreamy",  "black",    "dramatic"),
]
OUTRO = (27.878, 33.802)
```

This yields **13 states**: 6 segments × 2 halves + 1 outro.

For each state, two RGBA overlay images are pre-rendered (PIL):

- `back` — Pantone card pair (placed *behind* the speaker)
- `front` — caption pill + model row (placed *in front* of the speaker)

State boundaries are crossfaded over `TRANSITION_S = 0.4` seconds. The
function `state_at(t)` returns `(state_idx, blend_to_next)` so the loop can
linearly blend the current and next states' overlays during the transition
window.

## Per-frame compositing

Pseudocode of the inner loop (see `main()` in the script):

```python
for i in range(num_frames):
    t = i / FPS
    src_rgb  = read_frame(src_proc)            # full_sample raw
    bg_rgb   = read_frame(bg_proc)             # full_sample with gblur

    # RVM matting (recurrent state preserved across frames)
    fgr, pha, *rec = model(src_t, *rec, downsample=0.25)
    speaker_rgba = stack(fgr*255, pha*255)

    # Pick state(s) and blend overlays
    idx, w_next = state_at(t)
    back  = blend(backs_np[idx],  backs_np[idx+1],  w_next)
    front = blend(fronts_np[idx], fronts_np[idx+1], w_next)

    # Composite back-to-front
    frame = composite(bg_rgb,    back)         # cards over blurred bg
    frame = composite(frame,     speaker_rgba) # speaker in front of cards
    frame = composite(frame,     front)        # caption + models on top
    write_frame(enc_proc, frame)
```

The encoder is a third ffmpeg subprocess that consumes raw RGB frames and
writes h264. A final `ffmpeg` pass muxes the original audio.

## Wallclock cost

On Apple Silicon (MPS):

- RVM/mobilenetv3 forward pass dominates (~12 fps in the pure-matting
  script, ~10 fps when compositing is interleaved)
- Total: **~83 seconds for 33.8s of source** (≈ 2.5× slower than realtime)

## Why this approach was rebuilt as ffmpeg-native

- **Performance** — ffmpeg's filter graph runs the compositing portion at
  many-times-realtime; the Python loop does it at ~10 fps
- **Idiom** — the rest of the pipeline already uses ffmpeg via
  `src/ffmpeg/composer.py`; doing compositing in Python introduces a foreign
  pattern
- **Composability** — once the matted speaker is a standalone MOV with
  alpha, any number of downstream compositors can consume it without
  re-running RVM

The matting step legitimately stays in Python (RVM is a Torch model).
Everything else moves to ffmpeg. See `scripts/build_color_combos_ffmpeg.py`
for the production pipeline.

## Files

| Role | Path |
|------|------|
| Composition script (Python loop) | `scripts/build_color_combos.py` |
| Pantone card generator | `scripts/generate_pantone_card.py` |
| Pantone color dataset | `assets/smm/pantone_colors.json` |
| Pre-generated cards | `assets/smm/combo_cards/card_*.png` |
| Model cutouts (RVM) | `assets/smm/models/cutouts/*.png` |
| SRT timing | `assets/full_sample_text.srt` |
| Output | `assets/composite_color_combos.mp4` |
