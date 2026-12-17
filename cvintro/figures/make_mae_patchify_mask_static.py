"""Generate mae_patchify_mask_static.png: a static two-panel diagram of the
lesson 49 notebook's "Patchify and randomly mask" section (cell id ec6180a0)
-- the same 16x16 circle image split into its 4x4 grid of 4x4 patches, shown
once intact (left) and once with 75% of patches hidden (right, the same
mask ratio used throughout the rest of the lesson's demos).

The point this figure exists to make concrete: a hidden patch is not noised,
blurred, or zeroed -- it simply never reaches the encoder. The right panel
draws hidden patches as flat gray with no pixel content at all, with a
visible grid line around every patch so "16 patches total" reads as a
literal grid, not just a stated number.

Run from anywhere:
    python make_mae_patchify_mask_static.py
Output:
    mae_patchify_mask_static.png  (written next to this script)
"""
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PNG = os.path.join(OUT_DIR, "mae_patchify_mask_static.png")

IMG = 16
PATCH = 4
N_SIDE = IMG // PATCH  # 4

VISIBLE_EDGE = "#2e9e44"
HIDDEN_FACE = "#c9ccd1"
HIDDEN_EDGE = "#8a8f98"
GRID_COLOR = "#ffffff"
TEXT_COLOR = "#222222"
DIM_COLOR = "#777777"


def make_circle(cx=8, cy=8, r2=9, size=IMG):
    img = np.zeros((size, size), dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    img[((xx - cx) ** 2 + (yy - cy) ** 2) <= r2] = 1.0
    return img


# Same hidden/visible split used in the lesson's own mask_ratio=0.75 demo:
# 4 of 16 patches visible. Chosen by hand (not torch's RNG) for a spread
# that reads clearly at a glance rather than clustering in one corner.
HIDDEN_PATCHES = set(range(N_SIDE * N_SIDE)) - {1, 6, 9, 14}
VISIBLE_PATCHES = set(range(N_SIDE * N_SIDE)) - HIDDEN_PATCHES
assert len(HIDDEN_PATCHES) == 12 and len(VISIBLE_PATCHES) == 4


def patch_bounds(idx):
    row, col = divmod(idx, N_SIDE)
    return col * PATCH, row * PATCH


def draw_panel(ax, img, hide, title):
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, extent=(0, IMG, IMG, 0), zorder=1)
    for idx in range(N_SIDE * N_SIDE):
        x0, y0 = patch_bounds(idx)
        if hide and idx in HIDDEN_PATCHES:
            ax.add_patch(Rectangle((x0, y0), PATCH, PATCH, facecolor=HIDDEN_FACE,
                                     edgecolor=HIDDEN_EDGE, linewidth=1.2, zorder=2))
        else:
            ax.add_patch(Rectangle((x0, y0), PATCH, PATCH, facecolor="none",
                                     edgecolor=VISIBLE_EDGE if hide else GRID_COLOR,
                                     linewidth=1.6 if hide else 1.0, zorder=2))
    ax.set_xlim(0, IMG); ax.set_ylim(IMG, 0)
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True); spine.set_color("#999999")
    ax.set_title(title, fontsize=11, fontweight="bold", color=TEXT_COLOR, pad=10)


fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.4), dpi=140)

img = make_circle()
draw_panel(axes[0], img, hide=False, title="16 patches, all visible")
draw_panel(axes[1], img, hide=True, title="75% hidden (4 of 16 visible)")

axes[0].text(IMG / 2, IMG + 1.6, "what patchify() produces", ha="center",
              fontsize=8.5, color=DIM_COLOR, style="italic")
axes[1].text(IMG / 2, IMG + 1.6, "what the encoder actually sees", ha="center",
              fontsize=8.5, color=DIM_COLOR, style="italic")

handles = [
    Rectangle((0, 0), 1, 1, facecolor="none", edgecolor=VISIBLE_EDGE, linewidth=1.6, label="visible patch"),
    Rectangle((0, 0), 1, 1, facecolor=HIDDEN_FACE, edgecolor=HIDDEN_EDGE, linewidth=1.2, label="hidden patch\n(not shown to encoder at all)"),
]
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8.8,
            bbox_to_anchor=(0.5, -0.02))

fig.suptitle("Patchify, then hide most patches entirely", fontsize=14,
             fontweight="bold", color=TEXT_COLOR, y=1.0)
fig.subplots_adjust(left=0.03, right=0.97, top=0.84, bottom=0.14, wspace=0.12)

fig.savefig(OUT_PNG, bbox_inches="tight")
plt.close(fig)
print(f"Saved {OUT_PNG}")
