"""Generate mae_architecture_static.png: a static box-and-arrow diagram of
the lesson 49 notebook's MAEEncoder/MAEDecoder/MAE classes (cell id
adb05664), the masked-autoencoder analog of lesson 48's
autoencoder_architecture_static.png hourglass figure.

Lesson 48's figure pinches a 2D spatial map down to a narrow vector and
back up. This lesson's asymmetry is a different shape entirely: a SEQUENCE
LENGTH asymmetry, not a spatial one. Box width here tracks token count, not
pixel resolution, so the figure's real content is this -- the encoder box
is drawn dramatically narrower than the decoder box, because the encoder
only ever processes the 4 visible tokens (mask_ratio=0.75 throughout this
lesson's main demos), while the mask token gets inserted only afterward,
widening the sequence back to all 16 positions before the decoder ever
runs. That's the one sentence this whole lesson rests on: the encoder
never wastes computation on a token it's going to discard anyway.

Shapes match the notebook's own MAEEncoder/MAEDecoder exactly (16 total
patches, 4 visible at mask_ratio=0.75, embed_dim=32, decoder_dim=16).

Run from anywhere:
    python make_mae_architecture_static.py
Output:
    mae_architecture_static.png  (written next to this script)
"""
import os

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path
import matplotlib.pyplot as plt

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PNG = os.path.join(OUT_DIR, "mae_architecture_static.png")

PATCH_FACE = "#eafaf1"
PATCH_EDGE = "#2e9e44"
VIS_FACE = "#e8eef7"
VIS_EDGE = "#3a6fb0"
ENC_FACE = "#e8eef7"
ENC_EDGE = "#3a6fb0"
FULL_FACE = "#fdebd3"
FULL_EDGE = "#e07b00"
DEC_FACE = "#fdebd3"
DEC_EDGE = "#e07b00"
OUT_FACE = "#eafaf1"
OUT_EDGE = "#2e9e44"
TEXT_COLOR = "#222222"
ARROW_COLOR = "#555555"
DIM_COLOR = "#777777"

# (title, sub, n_tokens, face, edge)
STAGES = [
    ("16 patches", "(1, 16, 16)", 16, PATCH_FACE, PATCH_EDGE),
    ("visible patches", "(1, 4, 16)", 4, VIS_FACE, VIS_EDGE),
    ("encoder", "Transformer, 2 layers", 4, ENC_FACE, ENC_EDGE),
    ("+ mask tokens", "(1, 16, 16)", 16, FULL_FACE, FULL_EDGE),
    ("decoder", "Transformer, 1 layer", 16, DEC_FACE, DEC_EDGE),
    ("predicted patches", "(1, 16, 16)", 16, OUT_FACE, OUT_EDGE),
]

OPS = [
    "random mask\n(keep 25%)",
    "linear embed\n+ pos. encoding",
    "insert learned\nmask token",
    "linear embed\n+ pos. encoding",
    "linear\nprediction head",
]

SCALE = 0.11
MIN_W = 0.55
H = 1.3


def box_size(n_tokens):
    return max(MIN_W, SCALE * n_tokens), H


TITLE_Y = 1.35


def box(ax, x, y, w, h, title, sub, face, edge):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                  boxstyle="round,pad=0.02,rounding_size=0.05",
                                  facecolor=face, edgecolor=edge, linewidth=1.6, zorder=2))
    ax.text(x, y + TITLE_Y, title, ha="center", va="bottom", fontsize=10,
             color=TEXT_COLOR, fontweight="bold", zorder=3)
    ax.text(x, y - h / 2 - 0.16, sub, ha="center", va="top", fontsize=8.3,
             color=DIM_COLOR, style="italic", zorder=3)


SHRINK = 0.04


def arrow(ax, p1, p2, label=None):
    p1 = (p1[0] + SHRINK, p1[1])
    p2 = (p2[0] - SHRINK, p2[1])
    mid_x = (p1[0] + p2[0]) / 2
    c1, c2 = (mid_x, p1[1]), (mid_x, p2[1])
    path = Path([p1, c1, c2, p2], [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
    ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=11,
                                   color=ARROW_COLOR, lw=1.3, zorder=1))
    if label:
        mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
        ax.text(mx, my + TITLE_Y + 0.42, label, ha="center", va="bottom", fontsize=7.8,
                 color=ARROW_COLOR, style="italic", zorder=4, linespacing=1.3)


fig, ax = plt.subplots(figsize=(14.5, 5.8), dpi=140)

GAP = 1.55
centers = []
x = 0.4
sizes = []
for title, sub, n, face, edge in STAGES:
    w, h = box_size(n)
    sizes.append((w, h))
    x += w / 2
    centers.append(x)
    x += w / 2 + GAP

y0 = 2.0
for (title, sub, n, face, edge), cx, (w, h) in zip(STAGES, centers, sizes):
    box(ax, cx, y0, w, h, title, sub, face, edge)

for i, op in enumerate(OPS):
    w_l, h_l = sizes[i]
    w_r, h_r = sizes[i + 1]
    arrow(ax, (centers[i] + w_l / 2, y0), (centers[i + 1] - w_r / 2, y0), op)

ax.text(centers[2], y0 - sizes[2][1] / 2 - 0.62,
         "encoder only ever sees 4 of 16 tokens -- masked\npatches never enter it, in any form",
         ha="center", va="top", fontsize=8.3, color=ENC_EDGE, style="italic")
ax.text(centers[4], y0 - sizes[4][1] / 2 - 0.62,
         "decoder sees all 16 -- loss is computed\nonly on the 12 that were masked",
         ha="center", va="top", fontsize=8.3, color=DEC_EDGE, style="italic")

ax.set_xlim(-0.2, x - GAP + 0.3)
ax.set_ylim(y0 - 2.0, y0 + TITLE_Y + 1.3)
ax.axis("off")
fig.suptitle("Masked autoencoder: narrow encoder, wide decoder", fontsize=14,
             fontweight="bold", color=TEXT_COLOR, y=0.97)
fig.text(0.5, 0.875, "box width tracks token count -- the encoder processes a much shorter "
          "sequence than the decoder, not a narrower one",
          ha="center", fontsize=9.5, color=DIM_COLOR)
fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.08)

fig.savefig(OUT_PNG)
plt.close(fig)
print(f"Saved {OUT_PNG}")
