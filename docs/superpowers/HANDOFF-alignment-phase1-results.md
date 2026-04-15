# Alignment Phase 1 Results — RETIRED

Phase 1 (and all subsequent Phase 2a/2b/2c/2d) are complete and merged to `main` as of 2026-04-15. The recall/L2 numbers in this doc's original version (L2 83.7, recall@12 0.75) have been superseded.

**IMPORTANT:** The Phase 2a "L2 89.1" measurement quoted in some downstream docs was a measurement artifact from a bug that made aligned_v1 silently fall back to the non-shot-plan path. The bug was fixed (commit `75e70d8`) and exposed by deterministic runs. Current honest baseline is ~82.0 on Amazon UGC.

For current state:
- `docs/ARCHITECTURE.md` — aligned-tier architecture
- `docs/adr/010-shot-list-vision-judge-alignment.md` — ADR with Phase 2d amendment
- `~/.claude/.../memory/project_alignment_redesign.md`
- `~/.claude/.../memory/project_library_specific_quality.md` — why L2 depends on library curation
