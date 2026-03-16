# ADR-002: Two-pass approach for xfade transitions

**Status:** Accepted

**Date:** 2026-03-16

**Context:** VideoComposer needs to support xfade transitions between clips. The xfade filter requires inputs with identical timebase, frame rate, and resolution. Two approaches exist: (1) embed normalization in a single massive filter_complex, or (2) normalize clips to temp files first, then build an xfade-only filter_complex.

**Decision:** Use a two-pass approach: first normalize each clip to a temp file (reusing existing `_normalize_clip`), then build a `filter_complex` chain of `xfade`/`concat` filters on the normalized files. Audio is always stripped in the transition path (`-an`) because the pipeline overlays TTS voiceover later.

**Consequences:**

- Reuses existing normalization code — no duplication.
- Each ffmpeg invocation is simpler and easier to debug (the logged command is shorter and reproducible).
- Temp files consume disk space temporarily (~2x input size), acceptable for our clip sizes.
- Two ffmpeg invocations per composition instead of one — marginal performance cost vs. much simpler code.
- When `transitions=None`, the original concat-demuxer path is used unchanged (full backward compatibility).
