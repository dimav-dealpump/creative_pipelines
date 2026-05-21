# Architecture Decision Records

An Architecture Decision Record (ADR) captures a single architectural decision along with its context and consequences. ADRs are numbered sequentially and are append-only -- once accepted, an ADR is never modified (it can only be superseded by a later ADR that references it).

## How to read them

Each ADR follows a fixed format:

- **Status** -- one of Accepted, Superseded, or Deprecated.
- **Date** -- when the decision was made.
- **Context** -- the forces and constraints that motivated the decision.
- **Decision** -- what was decided.
- **Consequences** -- what follows, both positive and negative.

## Index

| ADR | Title | Status |
|---|---|---|
| [001](001-subprocess-over-ffmpeg-python.md) | Use raw subprocess over ffmpeg-python | Accepted |
| [ADR-002](002-xfade-two-pass.md) | Two-pass approach for xfade transitions | Accepted |
| [ADR-003](003-transition-overlap-compensation.md) | Compensate for video/voiceover duration mismatch | Accepted |
| [ADR-004](004-per-transition-selection.md) | Per-transition type selection | Accepted |
| [ADR-005](005-voiceover-driven-duration.md) | Voiceover-driven segment durations | Accepted |
| [ADR-006](006-background-music.md) | Background music | Accepted |
| [ADR-007](007-elevenlabs-v3-model-support.md) | ElevenLabs V3 model support | Accepted |
| [ADR-008](008-caption-re-editing.md) | Post-generation caption re-editing via intermediate storage | Accepted |
| [ADR-009](009-multi-vector-keyframe-embeddings.md) | Multi-Vector Keyframe Embeddings | Accepted |
| [ADR-010](010-shot-list-vision-judge-alignment.md) | Shot List + Vision Judge Alignment | Accepted |
| [ADR-011](011-music-re-editing.md) | Post-generation music re-editing via extended intermediate storage | Accepted |
| [ADR-012](012-character-consistency.md) | Character Consistency for UGC-Style Ads | Accepted |
| [ADR-013](013-caption-hybrid-retrieval.md) | Dense-Caption Hybrid Retrieval | Accepted |
| [ADR-014](014-script-aware-assembly.md) | Script-Aware Assembly (Option D) | Accepted |
| [ADR-015](015-smm-palette-expansion.md) | SMM Palette Expansion + Synonyms Retirement | Accepted |
| [ADR-016](016-smm-reel-speedup-graph-postprocess.md) | SMM standard-reel speedup as filter-graph post-process | Accepted |
| [ADR-017](017-smm-format2-speed-brief-field.md) | SMM format-2 reel speed as a per-brief field | Accepted |
