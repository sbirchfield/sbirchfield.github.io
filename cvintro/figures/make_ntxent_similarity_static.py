"""Generate ntxent_similarity_static.png: a diagram of the NT-Xent loss's
batch structure, for the lesson 50 notebook's "The contrastive loss
(NT-XEnt)" section (cell id 8e40ab55), placed right before the code cell
that implements nt_xent_loss (cell d609aa38).

The lesson's prose describes this abstractly: "for a batch of N images,
produce 2N embeddings; each embedding's one positive is the other view of
the same image, the other 2N-2 are negatives; treat this as a
classification problem over cosine similarities." This diagram makes that
concrete with a small illustrative N=4 batch (8x8 similarity grid):
diagonal cells are excluded (an embedding is never compared to itself),
the one true positive-pair cell in each row is highlighted green, and
every other cell is a negative.

This is a generic conceptual illustration with illustrative similarity
values, not this lesson's actual trained embeddings.

Run from anywhere:
    python make_ntxent_similarity_static.py
Output:
    ntxent_similarity_static.png  (written next to this script)
"""
import os

import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
import matplotlib.pyplot as plt

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PNG = os.path.join(OUT_DIR, "ntxent_similarity_static.png")

TEXT_COLOR = "#222222"
DIM_COLOR = "#777777"
POS_COLOR = "#2e9e44"
EXCL_COLOR = "#8a8f98"

N = 4
labels = [f"img {i + 1}\nview {v}" for i in range(N) for v in "AB"]
order = [0, 2, 4, 6, 1, 3, 5, 7]  # group all "view A"s then all "view B"s, matching z = cat([z1, z2])
labels = [labels[i] for i in order]

rng = np.random.default_rng(7)
sim = rng.uniform(0.05, 0.4, (2 * N, 2 * N))
sim = (sim + sim.T) / 2
for i in range(2 * N):
    sim[i, i] = 1.0
for i in range(N):
    sim[i, i + N] = sim[i + N, i] = rng.uniform(0.75, 0.92)

fig, ax = plt.subplots(figsize=(8.6, 8.1), dpi=140)
cmap = plt.get_cmap("Blues")
ax.imshow(sim, cmap=cmap, vmin=0, vmax=1)

for i in range(2 * N):
    for j in range(2 * N):
        if i == j:
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="white", edgecolor=EXCL_COLOR,
                                    hatch="////", linewidth=0.8, zorder=2))
            ax.text(j, i, "x", ha="center", va="center", fontsize=9, color=EXCL_COLOR, zorder=3)
        elif j == (i + N) % (2 * N):
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="none", edgecolor=POS_COLOR,
                                    linewidth=3.0, zorder=3))
            ax.text(j, i, f"{sim[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color=POS_COLOR, fontweight="bold", zorder=4)
        else:
            ax.text(j, i, f"{sim[i, j]:.2f}", ha="center", va="center", fontsize=7.3,
                    color="#3a3a3a", zorder=3)

ax.set_xticks(range(2 * N))
ax.set_yticks(range(2 * N))
ax.set_xticklabels(labels, fontsize=7.6, color=TEXT_COLOR)
ax.set_yticklabels(labels, fontsize=7.6, color=TEXT_COLOR)
ax.tick_params(length=0)
ax.set_xlim(-0.5, 2 * N - 0.5)
ax.set_ylim(2 * N - 0.5, -0.5)

for spine in ax.spines.values():
    spine.set_visible(False)
ax.set_xticks(np.arange(-0.5, 2 * N, 1), minor=True)
ax.set_yticks(np.arange(-0.5, 2 * N, 1), minor=True)
ax.grid(which="minor", color="white", linewidth=1.2)

ax.set_title("cosine similarity over $2N$ embeddings ($N=4$ images)",
              fontsize=12.5, fontweight="bold", color=TEXT_COLOR, pad=14)
ax.text(1.0, -0.14, "row = anchor embedding", ha="left", va="bottom", transform=ax.transAxes,
        fontsize=8.8, color=TEXT_COLOR)

legend_y = -0.22
ax.add_patch(FancyBboxPatch((0.0, legend_y - 0.02), 0.022, 0.022, transform=ax.transAxes,
                             boxstyle="square,pad=0", facecolor="none", edgecolor=POS_COLOR,
                             linewidth=2.2, clip_on=False))
ax.text(0.04, legend_y, "true positive — the other view of the same image (target for cross-entropy)",
        transform=ax.transAxes, ha="left", va="center", fontsize=8.6, color=TEXT_COLOR)
ax.add_patch(Rectangle((0.0, legend_y - 0.09), 0.022, 0.022, transform=ax.transAxes,
                        facecolor="white", edgecolor=EXCL_COLOR, hatch="////", linewidth=0.8, clip_on=False))
ax.text(0.04, legend_y - 0.08, "excluded — an embedding is never compared to itself",
        transform=ax.transAxes, ha="left", va="center", fontsize=8.6, color=TEXT_COLOR)
ax.add_patch(Rectangle((0.0, legend_y - 0.16), 0.022, 0.022, transform=ax.transAxes,
                        facecolor=cmap(0.25), edgecolor="none", clip_on=False))
ax.text(0.04, legend_y - 0.15, r"negative — every other one of the $2N{-}2$ embeddings",
        transform=ax.transAxes, ha="left", va="center", fontsize=8.6, color=TEXT_COLOR)

fig.subplots_adjust(left=0.18, right=0.97, top=0.9, bottom=0.2)
fig.savefig(OUT_PNG, bbox_inches="tight")
plt.close(fig)
print(f"Saved {OUT_PNG}")
