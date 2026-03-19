"""Compare content vs style embeddings — do they capture different signals?"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.assets.embeddings import (
    STYLE_VECTOR_DIM,
    HSV_HISTOGRAM_DIM,
    EmbeddingService,
)

service = EmbeddingService()
clips = sorted(Path("assets").glob("*.mp4"))
names = [c.stem for c in clips]
short = [n[:30] for n in names]

print(f"Embedding {len(clips)} clips...\n")
embeddings = {}
for clip in clips:
    embeddings[clip.stem] = service.embed_asset(clip)

# --- Build both similarity matrices ---
n = len(names)
content_sim = np.zeros((n, n))
style_sim = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        content_sim[i, j] = float(np.dot(
            embeddings[names[i]].content_embedding,
            embeddings[names[j]].content_embedding,
        ))
        style_sim[i, j] = float(np.dot(
            embeddings[names[i]].style_embedding,
            embeddings[names[j]].style_embedding,
        ))

# --- Correlation between content and style similarities ---
# Extract upper triangle (excluding diagonal)
triu_idx = np.triu_indices(n, k=1)
content_flat = content_sim[triu_idx]
style_flat = style_sim[triu_idx]
correlation = float(np.corrcoef(content_flat, style_flat)[0, 1])

print("=" * 80)
print("CONTENT vs STYLE — are they measuring different things?")
print("=" * 80)
print(f"\n  Pearson correlation between content and style similarities: {correlation:.4f}")
print(f"  (0.0 = completely independent, 1.0 = identical signals)")
print()

# --- Pairs where content and style disagree most ---
pairs = []
for i in range(n):
    for j in range(i + 1, n):
        pairs.append((names[i], names[j], content_sim[i, j], style_sim[i, j]))

print("-" * 80)
print("SIMILAR CONTENT, DIFFERENT STYLE (same subject, different look)")
print("-" * 80)
pairs_by_diff = sorted(pairs, key=lambda x: x[2] - x[3], reverse=True)
for a, b, cs, ss in pairs_by_diff[:5]:
    print(f"  content={cs:+.4f}  style={ss:.4f}  gap={cs-ss:+.4f}"
          f"  {a[:35]} <-> {b[:35]}")

print()
print("-" * 80)
print("SIMILAR STYLE, DIFFERENT CONTENT (different subject, same look)")
print("-" * 80)
pairs_by_diff2 = sorted(pairs, key=lambda x: x[3] - x[2], reverse=True)
for a, b, cs, ss in pairs_by_diff2[:5]:
    print(f"  content={cs:+.4f}  style={ss:.4f}  gap={ss-cs:+.4f}"
          f"  {a[:35]} <-> {b[:35]}")

# --- Inspect style vector internals for a few clips ---
print()
print("=" * 80)
print("STYLE VECTOR BREAKDOWN (histogram vs stats)")
print("=" * 80)

for name in names:
    sv = embeddings[name].style_embedding
    # Before normalization, histogram part vs stats part magnitudes
    hist_part = sv[:HSV_HISTOGRAM_DIM]
    stats_part = sv[HSV_HISTOGRAM_DIM:]
    hist_energy = float(np.linalg.norm(hist_part))
    stats_energy = float(np.linalg.norm(stats_part))

    # Decode some stats (they're normalized as part of the full vector,
    # but relative values within stats_part are meaningful)
    # Stats order: brightness_mean, brightness_std, sat_mean, sat_std,
    #              contrast, 15x dominant colors, color_diversity
    raw = stats_part / stats_energy if stats_energy > 0 else stats_part
    brightness = raw[0]
    sat = raw[2]
    contrast = raw[4]
    diversity = raw[-1]

    print(f"\n  {name[:50]}")
    print(f"    histogram energy: {hist_energy:.4f}  |  stats energy: {stats_energy:.4f}"
          f"  |  ratio: {hist_energy / max(stats_energy, 1e-9):.2f}")
    print(f"    brightness≈{brightness:.3f}  saturation≈{sat:.3f}"
          f"  contrast≈{contrast:.3f}  diversity≈{diversity:.3f}")

# --- Per-pair: style-only similarity (just histogram) vs stats-only ---
print()
print("=" * 80)
print("HISTOGRAM-ONLY vs STATS-ONLY similarity (top 5 most different)")
print("=" * 80)

hist_pairs = []
for i in range(n):
    for j in range(i + 1, n):
        h_i = embeddings[names[i]].style_embedding[:HSV_HISTOGRAM_DIM]
        h_j = embeddings[names[j]].style_embedding[:HSV_HISTOGRAM_DIM]
        s_i = embeddings[names[i]].style_embedding[HSV_HISTOGRAM_DIM:]
        s_j = embeddings[names[j]].style_embedding[HSV_HISTOGRAM_DIM:]
        # Cosine sim on sub-vectors
        h_sim = float(np.dot(h_i, h_j) / (np.linalg.norm(h_i) * np.linalg.norm(h_j) + 1e-9))
        s_sim = float(np.dot(s_i, s_j) / (np.linalg.norm(s_i) * np.linalg.norm(s_j) + 1e-9))
        hist_pairs.append((names[i], names[j], h_sim, s_sim))

hist_pairs.sort(key=lambda x: abs(x[2] - x[3]), reverse=True)
for a, b, hs, ss in hist_pairs[:5]:
    print(f"  hist={hs:.4f}  stats={ss:.4f}  gap={abs(hs-ss):.4f}"
          f"  {a[:30]} <-> {b[:30]}")
