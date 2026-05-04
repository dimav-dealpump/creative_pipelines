# Color-Combos compositing — ffmpeg-native pipeline

Full ffmpeg structure for `scripts/build_color_combos_ffmpeg.py`. The script
generates the command below from the SRT segment list at runtime.

## Pipeline stages

```
   ┌──────────────────────────────────────────────────────────────────────┐
   │ Step 1 — Matting (Python+RVM, in-memory frame stream, no PNG sequence) │
   │                                                                      │
   │   ffmpeg(decode RGB) → Python(RVM) → ffmpeg(encode ProRes 4444+α)   │
   │                                                                      │
   │   Cached at assets/full_sample_matted.mov; rebuild with               │
   │   --rebuild-matte; delete after run with --no-cache.                 │
   └──────────────────────────────────────────────────────────────────────┘
   ┌──────────────────────────────────────────────────────────────────────┐
   │ Step 2 — Overlay PNG pre-render (PIL, one PNG per state, 26 total)    │
   │                                                                      │
   │   For each of 13 states: render <state>_back.png + <state>_front.png  │
   │   into assets/smm/combo_overlays/                                    │
   └──────────────────────────────────────────────────────────────────────┘
   ┌──────────────────────────────────────────────────────────────────────┐
   │ Step 3 — Compositing (pure ffmpeg filter_complex, no Python frames)  │
   │                                                                      │
   │   28 inputs → big filter graph → libx264 mp4. ~24s for 33.8s output. │
   └──────────────────────────────────────────────────────────────────────┘
```

**Where Python frames are still touched:** only Step 1 (RVM is a torch model,
ffmpeg can't run it natively). Each frame lives ~50ms in a numpy buffer
between two ffmpeg subprocesses; nothing is saved as PNG sequence.

**Where Python frames are NOT touched:** Step 3 — the actual compositing of
backdrop + cards + speaker + caption + models is all ffmpeg `overlay`,
`fade`, `gblur`, `setpts` filters in a single `filter_complex` graph.

## Step-3 ffmpeg command (generated at runtime)

The 28 inputs:

- `[0]` — clean source (used for blurred backdrop + audio mux)
- `[1]` — RVM-matted speaker (alpha)
- `[2..14]` — 13 back-overlay PNGs (Pantone cards)
- `[15..27]` — 13 front-overlay PNGs (caption + model row)

```
ffmpeg -y -loglevel error -stats \
  -i assets/full_sample.mp4 \
  -i assets/full_sample_matted.mov \
  -loop 1 -t 2.378 -i assets/smm/combo_overlays/state_00_back.png \
  -loop 1 -t 2.578 -i assets/smm/combo_overlays/state_01_back.png \
  ... (11 more back PNGs) ...
  -loop 1 -t 2.378 -i assets/smm/combo_overlays/state_00_front.png \
  ... (12 more front PNGs) ...
  -filter_complex "
    # ---- 1) Blurred backdrop ----
    [0:v]gblur=sigma=24,fps=25,format=yuva420p[bg];

    # ---- 2) Each overlay PNG: alpha-fade in/out, then setpts to put it on the
    #          correct slot in the output timeline (start_visible..end_visible).
    [2:v]format=rgba,fade=t=out:st=1.978:d=0.4:alpha=1,setpts=PTS+0.000/TB[b0];
    [3:v]format=rgba,fade=t=in:st=0:d=0.4:alpha=1,fade=t=out:st=2.178:d=0.4:alpha=1,setpts=PTS+1.978/TB[b1];
    ... (11 more back overlays) ...

    [15:v]format=rgba,fade=t=out:st=1.978:d=0.4:alpha=1,setpts=PTS+0.000/TB[f0];
    [16:v]format=rgba,fade=t=in:st=0:d=0.4:alpha=1,fade=t=out:st=2.178:d=0.4:alpha=1,setpts=PTS+1.978/TB[f1];
    ... (11 more front overlays) ...

    # ---- 3) Chain back overlays onto bg (cards behind speaker) ----
    [bg][b0]overlay=enable='between(t,0.000,2.378)':format=auto[vb0];
    [vb0][b1]overlay=enable='between(t,1.978,4.556)':format=auto[vb1];
    ... etc, one overlay per state ...

    # ---- 4) Speaker (alpha-aware) on top of cards ----
    [vb12][1:v]overlay=format=auto[withSpk];

    # ---- 5) Chain front overlays onto speaker (caption + models in front) ----
    [withSpk][f0]overlay=enable='between(t,0.000,2.378)':format=auto[vf0];
    ... etc ...
    [vf11][f12]overlay=enable='between(t,27.678,34.002)':format=auto[vout];
  " \
  -map "[vout]" -map "0:a:0" \
  -c:v libx264 -pix_fmt yuv420p -crf 18 -preset fast \
  -c:a aac -b:a 192k -shortest \
  assets/composite_color_combos_v2.mp4
```

## Filter-graph cheatsheet

| Filter | Why |
|--------|-----|
| `gblur=sigma=24` | Soften the original car-interior backdrop |
| `format=yuva420p` / `format=rgba` | Force alpha-aware pixel format so subsequent overlays composite correctly instead of accidentally flattening |
| `fade=t=in/out:st=...:d=0.4:alpha=1` | Crossfade overlays at state boundaries. `alpha=1` makes the fade affect the alpha channel, not the RGB values, so it produces a true cross-dissolve rather than a fade-to-black |
| `setpts=PTS+offset/TB` | Time-shift each overlay onto its slot in the output timeline. Replaces the simpler `-itsoffset` because that doesn't combine well with `fade` (the fade window starts before the offset, so the overlay is already invisible by the time it appears) |
| `overlay=enable='between(t,a,b)':format=auto` | Composite overlay onto main; `enable` window prevents pulling overlay frames outside its slot; `format=auto` keeps alpha through the chain |

## Performance

| Stage | Wall time (M-series Mac, MPS) |
|-------|------|
| Matting (RVM, 845 frames) | ~50s (cached after first run) |
| Overlay pre-render (PIL, 26 PNGs) | <1s |
| ffmpeg compositing | ~24s |
| **Total fresh run** | **~75s** for 33.8s output |
| **Total subsequent run (cached matte)** | **~25s** |

## Why the structure looks the way it does

- **One big `filter_complex` instead of multiple ffmpeg passes.** Avoids
  re-encoding intermediate buffers — h264 only happens once at the end.
- **PNG inputs with `-loop 1 -t <dur>`** instead of pre-rendering an
  overlay video stream — much cheaper than encoding a full 1080×1920 RGBA
  video for each overlay state.
- **`setpts` instead of `-itsoffset`** — see "Filter-graph cheatsheet".
- **`overlay`'s `enable=` clause** — without it, ffmpeg would try to
  pull overlay frames at every output time, which would smear the overlay
  across the entire timeline.
- **Audio passes straight through `-map 0:a:0`** — no filtering on the
  audio chain, just mux from the original.

## Files

| Role | Path |
|------|------|
| Compositor script | `scripts/build_color_combos_ffmpeg.py` |
| Python-loop reference | `scripts/build_color_combos.py` (kept for reference, see `docs/color_combos_python_compose.md`) |
| Pantone card PNGs | `assets/smm/combo_cards/card_*.png` |
| Pre-rendered overlays | `assets/smm/combo_overlays/state_*.png` |
| Matted speaker (cache) | `assets/full_sample_matted.mov` (1.9 GB ProRes 4444 — delete with `--no-cache` after one-shot runs) |
| SRT timing | `assets/full_sample_text.srt` |
| Output | `assets/composite_color_combos_v2.mp4` |

---

# Roadmap — planned extensions

Captured 2026-04-29 for next-session discussion. Each item below is sized
loosely; the goal is to have enough detail that we can prioritize and
sequence them when we resume.

## R1. HeyGen as the speaker source (with SRT)

**Goal:** replace the manual `assets/full_sample.mp4` upload with an
auto-rendered HeyGen avatar speaking the script for that reel, plus the
SRT file as a sidecar.

**Implementation:**
- `POST /v3/videos` with:
  ```json
  {
    "type": "avatar",
    "avatar_id": "<look_id>",
    "voice_id": "<voice_id>",
    "script": "<full color-combos VO>",
    "output_format": "mp4",
    "resolution": "1080p",
    "aspect_ratio": "9:16",
    "caption": { "file_format": "srt" }    // sidecar, NOT burned in
  }
  ```
- VERIFIED 2026-05-04 via `scripts/probe_heygen_srt.py`: the v3 retrieve
  endpoint (`GET /v3/videos/{video_id}`) returns both `video_url` AND a
  separate `subtitle_url` (NOT `caption_url`) when `caption.file_format`
  is set without `caption.style: "default"`. ASR fallback is no longer
  needed for v1.
- Drop the matting step entirely if HeyGen produces transparent WebM
  (only possible once we have an `avatar_4`-engine avatar — see
  `project_heygen_transparent_avatar.md`). Until then, RVM matting
  remains downstream of HeyGen render.
- New script slot: `scripts/render_color_combos_source.py` that takes
  the SRT-derived script + avatar_id + voice_id, calls HeyGen v3,
  polls, downloads `<work_id>/source.mp4` + `<work_id>/source.srt`.

**Open questions for next session:**
- Which avatar(s) to use for these reels? Sophie, Lara, one of the Jen
  variants?
- Do we want HeyGen to drive the script (we author the VO) or to lip-sync
  to an existing audio file we generate elsewhere (ElevenLabs, etc.)?

## R2. Silence trimming on the speaker source

**Status:** implemented 2026-05-04 (sub-spec 03, merge commit `00eb4cc`).
See `src/smm/source_prep/silence_trim.py` and `src/smm/specs/03-silence-trim.md`.
Adopted approach (a) (pre-cut + re-time). Defaults match this design doc:
`-30 dB / 0.4 s`. Tunable via `threshold_db` / `min_silence_s` kwargs;
hard-fails if removed ratio exceeds `max_remove_ratio` (default 0.5).
Open-question on tail silence resolved as: trim aggressively (no `keep_tail_ms`).

**Implementation:**
- Detect silence: `ffmpeg -i src.mp4 -af silencedetect=n=-30dB:d=0.4 -f null -`
  emits start/end timestamps for each silence region on stderr — parse
  with a small regex pass.
- Build a "speech regions" list = inverse of silence regions.
- Two ways to apply:
  - **(a) Pre-cut + re-time:** concat the speech regions into
    `assets/full_sample_trimmed.mp4`, then re-time the SRT cue
    timestamps to match the new timeline. Compositor consumes the
    trimmed source. Cleanest, but requires SRT re-timing.
  - **(b) `select` + `aselect` filters in compositor:** keep one source,
    use `select='between(t,...)+between(t,...)+...'` to skip silent
    frames inline. Heavier filter graph, but no SRT re-timing.
- Recommendation: **(a)** — clearer pipeline boundary, easier to debug,
  the SRT re-timing is mechanical (offset_after_cut = offset_before_cut
  − cumulative_silence_before_cut).

**Open questions:**
- Threshold: -30 dB / 0.4 s minimum silence is the typical default;
  may need tuning for HeyGen avatars (their "silence" might have very
  faint room tone or breath samples). Verify on a sample.
- Do we want to keep ANY silence (e.g., 100 ms at the very end of a
  segment for a beat) or trim aggressively?

## R3. Bigger model row (≈ 4/9 of frame)

**Goal:** make the model cutouts far more prominent — currently they
occupy ~360w × 540h with 28% overlap. The reference videos show much
larger model figures.

**Sizing options to clarify next session:**
- **(a) 4/9 of frame width per model** = 480 px wide; 4 models can't fit
  side-by-side at 1080 width without ~58% overlap (which crowds out
  faces). Probably too much.
- **(b) 4/9 of frame height per model** = ~853 px tall; with proportional
  width (~570 wide), 4 in a row need ~70% overlap. Very dense — likely
  the look the user wanted, but each face is partially hidden by the
  next model.
- **(c) 4/9 of total row area** ≈ 4/9 × 1080 × 1920 / 4 per model
  ≈ 460 × 920. ~50% overlap to fit. Reasonable middle ground.
- **(d) Just bigger but everyone visible:** 460w × 700h, 35% overlap →
  fits in 1080 cleanly with all 4 faces showing.

**Implementation:** edit `models_row_overlap()` in
`scripts/build_color_combos_ffmpeg.py`:
```python
slot_w, slot_h = 460, 700      # was (360, 540)
overlap = 0.35                 # was 0.28
y_top = H - slot_h - 60        # adjust vertical placement to keep
                               # model faces visible above the bottom edge
```
Caption position will need to move up since the bigger model row will
collide with `feels {adj}` text — change caption `y` from 920 to 700–800
and verify it doesn't sit on the speaker's face.

**Open question:** which sizing option (a–d)? My pick if pressed: (d).

## R4. Per-segment color-matched models (Gemini API)

**Goal:** today the 4 model cutouts in each segment are **random** from
our 10. Instead, **show models actually wearing the segment's colors** —
e.g., for "RED + BLACK", four models in red + black outfits.

**Two implementation paths:**

**Path 4a — Curated cutouts per color combo (cheap, no ML):**
- Build a hand-curated library of cutouts categorized by dominant color.
- Manual taxonomy: tag each cutout with `{primary_color, secondary_color}`.
- Per segment, query `cutouts WHERE primary IN [base, contrast_a]`.
- Cost: zero per render. Effort: one-time tagging + sourcing more cutouts.

**Path 4b — Recolor existing cutouts via Gemini (flexible, costs $):**
- Use Gemini 2.x image edit / Imagen 3 to recolor a single source cutout
  to match the segment's combo.
- Prompt template: `"Recolor this person's outfit to {base} top with
  {contrast} accents. Preserve the pose, face, hair, body, and
  background transparency. Photorealistic, fashion editorial style."`
- Cache: `assets/smm/models/recolored/{base}_{contrast}_{src_idx}.png`
- 6 segments × 2 halves × 4 models = 48 generations per reel.
  At ~$0.04/image with Imagen 3 → ~$2/reel. Cache aggressively across
  reels (same base+contrast pair always returns the same recolors).
- Quality risk: Gemini may not preserve alpha/cutout edges; might need
  re-RVM the recolored outputs.

**Recommendation:** start with **4a** for the next 2-3 reels (simpler,
proves the concept), pivot to **4b** if curated library bloat or
diversity becomes a problem.

**Open questions:**
- How big does the curated library need to be? Even at 4a, we need
  multiple cutouts per color combo to avoid the same models repeating
  across reels.
- Should cutouts include outfit-color metadata in `AssetRecord.metadata`
  JSONB (matches existing pattern in `src/assets/database.py`)?

## R5. Transition variety + transition SFX

**Goal:** replace the uniform 0.4 s alpha crossfade with varied
transitions per segment boundary (slide, zoom-in, glitch, light-leak —
matching the reference video's mid-segment effect at ~10 s) plus a
synced "whoosh" SFX on each transition.

**Implementation:**

**Visual transitions:**
- For overlay-to-overlay: build a small palette of transition presets,
  each a short filter chain applied in place of the current
  `fade=alpha=1`:
  - `slide_left` — `setpts=PTS+offset/TB` combined with
    horizontal motion via `crop` + `pad` or `overlay='if(...)'` math
  - `zoom_in` — `zoompan` with start/end zoom levels over the
    transition window
  - `light_leak` — overlay a short pre-rendered light-streak PNG
    sequence (the reference video uses something like this at ~10 s)
- For full-frame transitions (e.g., between segment 6 and outro):
  use `xfade` filter natively — many built-in presets
  (`fadeblack`, `wipeleft`, `circleopen`, `pixelize`, `dissolve`).
- Keep current alpha crossfade as the default; add a `transition` field
  on each state in `SEGMENTS` to specify per-boundary style.

**Transition SFX:**
- Add `assets/smm/sfx/whoosh_*.mp3` library (3–5 short whoosh / swipe
  samples). Source: pixabay SFX (CC0).
- In compositor, mix each SFX into the audio chain at its segment
  boundary timestamp:
  ```
  -i assets/smm/sfx/whoosh_01.mp3
  ...
  -filter_complex "
    ...
    [N:a]adelay=2178|2178,volume=0.5[s1];
    [N+1:a]adelay=4356|4356,volume=0.5[s2];
    ...
    [0:a][s1][s2]...amix=inputs=K:dropout_transition=0[aout]
  " -map [aout]
  ```
- One SFX per segment boundary = ~6 mixes. Volume around -8 to -12 dB
  below VO so it doesn't fight the speech.

**Open questions:**
- Which transition style for which boundary? Probably a default
  (alpha crossfade) for mid-segment A→B and a more dramatic one
  (light-leak / zoom) at full segment boundaries.
- Source the SFX pack — anything specific in mind, or is "tiktok-style
  whoosh" a fine starting point?

## Suggested sequencing

If we tackle these in order:

1. **R3 (bigger model row)** — trivial code change, big visual impact, no
   external deps. Knock this out first and re-render to validate.
2. ~~**R2 (silence trimming)**~~ — **DONE 2026-05-04 (`00eb4cc`).** sub-spec 03.
3. ~~**R1 (HeyGen source)**~~ — **DONE 2026-05-04 (`234f082`).** sub-spec 02.
4. **R5 (transitions + SFX)** — polish layer. Worth doing once the rest
   is locked.
5. **R4 (color-matched models)** — most impact creatively, biggest
   ML/asset-curation lift. Decide between 4a (curate) and 4b (Gemini)
   based on how often we plan to use this template.

**Updated end-state (2026-05-04):** R1 + R2 done; remaining work is R3 (compositor extension), R4 (sub-spec 05), R5 (sub-spec 06 extension), and the orchestrator (sub-spec 07) that wires extract + heygen + silence-trim into a single CLI.
