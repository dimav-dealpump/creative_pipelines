"""Manual test: embed all assets, test text search + style similarity matrix."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from src.assets.embeddings import EmbeddingService

service = EmbeddingService()
clips = sorted(Path("assets").glob("*.mp4"))

print(f"Found {len(clips)} clips\n")

# --- Embed all clips ---
embeddings = {}
for clip in clips:
    name = clip.stem
    t0 = time.monotonic()
    emb = service.embed_asset(clip)
    elapsed = time.monotonic() - t0
    embeddings[name] = emb
    print(f"  {name[:50]:<50s}  content={emb.content_embedding.shape}  "
          f"style={emb.style_embedding.shape}  {elapsed:.1f}s")

names = list(embeddings.keys())
print()

# --- Text search ---
queries = [
    "smartphone online shopping",
    "fashion outfit clothes",
    "black friday sale discount",
    "woman talking to camera",
    "person holding phone",
    "product unboxing review",
]

print("=" * 80)
print("TEXT SEARCH (SigLIP 2 cosine similarity)")
print("=" * 80)
for query in queries:
    text_vec = service.embed_text(query)
    scores = [
        (name, float(np.dot(text_vec, embeddings[name].content_embedding)))
        for name in names
    ]
    scores.sort(key=lambda x: x[1], reverse=True)
    print(f"\n  Query: \"{query}\"")
    for rank, (name, score) in enumerate(scores[:5], 1):
        print(f"    {rank}. {name[:55]:<55s}  {score:+.4f}")

# --- Style similarity matrix ---
print()
print("=" * 80)
print("STYLE SIMILARITY MATRIX")
print("=" * 80)

short_names = [n[:25] for n in names]
header = "                           " + "  ".join(f"{sn[:10]:>10s}" for sn in short_names)
print(header)
for i, name_i in enumerate(names):
    row = f"  {short_names[i]:<25s}"
    for j, name_j in enumerate(names):
        sim = service.style_similarity(
            embeddings[name_i].style_embedding,
            embeddings[name_j].style_embedding,
        )
        row += f"  {sim:10.3f}"
    print(row)

# --- Find most/least similar style pairs ---
print()
print("Most similar style pairs:")
pairs = []
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        sim = service.style_similarity(
            embeddings[names[i]].style_embedding,
            embeddings[names[j]].style_embedding,
        )
        pairs.append((names[i], names[j], sim))
pairs.sort(key=lambda x: x[2], reverse=True)
for a, b, sim in pairs[:5]:
    print(f"  {sim:.4f}  {a[:40]} <-> {b[:40]}")
print("\nLeast similar style pairs:")
for a, b, sim in pairs[-3:]:
    print(f"  {sim:.4f}  {a[:40]} <-> {b[:40]}")
