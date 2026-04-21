# TODO

## Pipeline Features

- [x] **Verbatim mode for brief processor (2026-04-20)** — opt-in `CreativeBrief.verbatim=True` preserves user words exactly while LLM adds V3 audio tags + `visual_search_queries`. Post-hoc drift check hard-fails on any word or punctuation change. CLI `--verbatim` flag + Streamlit checkbox. Design: `docs/superpowers/specs/2026-04-20-verbatim-brief-mode-design.md`.
- [x] **Script-aware assembly — Option D (2026-04-21, on feature branch)** — opt-in pre-TTS rewrite loop detects script segments with weak library coverage and rewrites them using top-K captions of near-miss candidates. Composable with FAST or ALIGNED via `CreativeBrief.script_aware_rewrite`. Phase A embedding-threshold ships on flag; Phase B LLM coverage judge is built but ships off (enable via `settings.enable_script_aware_judge`). Smoke on Findies TryOn: 4/4 weak segments rewritten, 3/4 scores improved, ~$0.002/brief. Threshold calibrated to 0.18 (SigLIP sims on this library cluster 0.12–0.22). Design: `docs/superpowers/specs/2026-04-21-script-aware-assembly-design.md`, ADR-014, branch `feature/script-aware-assembly` (unmerged).

## Validated

- [x] **Cut rhythm control (2026-04-13)** — end-to-end on `test_amazon_ugc` fixture vs reference `assets/938_Amazon_UGC__A1_Video_MS_OP_Meta_9x16.mp4` (29 scenes, mean 1.13s, median 0.87s):
  - **Scene-count / pacing (PySceneDetect threshold=20):**
    - baseline (no flag): 24 scenes, mean 1.43s, median 1.41s — distinctly slower than reference
    - `--cut-rhythm 1.0`: 38 scenes, mean **1.01s**, median 1.02s — matches reference mean
    - `--cut-rhythm 0.8`: 42 scenes, mean 0.94s, median **0.83s** — matches reference median
    - Scene count 1.6–1.75× baseline (plan predicted ~2×, directionally correct)
  - **Caption sync** (from `output/.intermediates/*/metadata.json` word timestamps): last-word end trails video end by +0.11s on all three (intentional CTA silence), strict monotonic order, zero overlaps, word rate ~2.5–2.6 wps consistent across runs. Cut-rhythm variation does not desync captions.
  - **Visual coherence** (42-frame 1fps montages inspected): all three on-topic UGC fashion content, no jarring jumps, no broken/black frames, no glitches; baseline shows visibly longer holds than variants. `--cut-rhythm 0.8` has the most variety and best matches the Amazon reference feel.
  - **File integrity:** all outputs decode clean (`ffmpeg -v error`), AAC 44.1kHz audio intact, no crashes.
  - **Verdict:** For closest "Amazon UGC feel" match, use `--cut-rhythm 0.8` (median pacing nearly identical to reference).
  - **Unrelated observations:** (a) source clips have burned-in social handles that show through — asset curation issue, not cut-rhythm; (b) each brief-processor run produces a slightly different voiceover due to LLM variation, expected.
