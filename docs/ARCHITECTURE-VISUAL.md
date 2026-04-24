# Architecture Visualization

> **Companion to [ARCHITECTURE.md](ARCHITECTURE.md).** This doc is the diagram-first entry point. Cross-reference for prose descriptions and ADR links.
>
> **Interactive version:** `docs/architecture/index.html` — open with `python -m http.server 8000 -d docs/architecture` then visit `http://localhost:8000`.
>
> **Static single-file summary:** [architecture-overview.svg](architecture/architecture-overview.svg).

## Table of Contents

- [Conventions](#conventions)
- [Tech View](#tech-view)
  - [T1 — System Context](#t1--system-context)
  - [T2 — Containers](#t2--containers)
  - [T3a — Component: `src/pipeline/`](#t3a--component-srcpipeline)
  - [T3b — Component: render path](#t3b--component-render-path-srcffmpeg--srccaptions)
  - [T3c — Component: asset library](#t3c--component-asset-library-srcassets)
  - [T3d — Component: UI + CLI entry points](#t3d--component-ui--cli-entry-points)
- [Business / Domain View](#business--domain-view)
  - [D1 — Ad-generation value stream](#d1--ad-generation-value-stream)
  - [D2 — Asset-library value stream](#d2--asset-library-value-stream)
  - [D3 — FAST vs ALIGNED decision](#d3--fast-vs-aligned-decision)
- [Data Model](#data-model)
  - [M1 — ER diagram](#m1--er-diagram)
- [Coverage & Validation](#coverage--validation)
  - [Table A — Module coverage](#table-a--module-coverage)
  - [Table B — External-surface coverage](#table-b--external-surface-coverage)

## Conventions

- **Node links:** Every node representing a code symbol has a Mermaid `click` directive pointing at the source file. In GitHub rendering these are clickable; in IDEs they render as plain text.
- **Naming:** `PascalCase` for components matching class/function names; `ALL-CAPS` for external services; `db/` prefix for tables; `ctr/` prefix for containers.
- **Path convention:** All paths are relative to this document (`../src/...`).
- **Source of truth:** Spec at [`superpowers/specs/2026-04-24-architecture-visualization-design.md`](superpowers/specs/2026-04-24-architecture-visualization-design.md).

## Tech View

<!-- T1–T3d diagrams inserted in Tasks 2–7 -->

## Business / Domain View

<!-- D1–D3 diagrams inserted in Tasks 8–10 -->

## Data Model

<!-- M1 diagram inserted in Task 11 -->

## Coverage & Validation

<!-- Tables A and B inserted in Tasks 13–14 -->
