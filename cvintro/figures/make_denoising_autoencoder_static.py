"""Generate denoising_autoencoder_static.png: a static box diagram of the
lesson 48 notebook's denoising-autoencoder section (cell id 94a0ccaa) --
clean image -> add noise -> noisy image -> encoder -> bottleneck -> decoder
-> reconstruction, with the loss arrow drawn from the CLEAN image (not the
noisy one) down to the reconstruction.

Exists specifically because this training setup has a real, easy-to-miss
asymmetry: the noisy image is what the network SEES (it flows through
encoder/decoder), but the clean image is what the network is GRADED
against -- the noisy image itself never appears on the loss's side of the
diagram at all. Drawing the noisy-image box with no outgoing edge to the
loss, and the clean-image box with two outgoing edges (one feeding the
noise step, one feeding the loss) makes that asymmetry visible instead of
only stated in prose.

Run from anywhere:
    python make_denoising_autoencoder_static.py
Output:
    denoising_autoencoder_static.png  (written next to this script)
"""
import os

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path
import matplotlib.pyplot as plt

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PNG = os.path.join(OUT_DIR, "denoising_autoencoder_static.png")

CLEAN_FACE = "#eafaf1"
CLEAN_EDGE = "#2e9e44"
NOISY_FACE = "#fdebd3"
NOISY_EDGE = "#e07b00"
NET_FACE = "#e8eef7"
NET_EDGE = "#3a6fb0"
Z_FACE = "#f6e0e0"
Z_EDGE = "#c0392b"
RECON_FACE = "#eafaf1"
RECON_EDGE = "#2e9e44"
TEXT_COLOR = "#222222"
ARROW_COLOR = "#555555"
LOSS_COLOR = "#8e44ad"
DIM_COLOR = "#777777"


def box(ax, x, y, w, h, title, sub, face, edge, fontsize=10.5):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                  boxstyle="round,pad=0.02,rounding_size=0.06",
                                  facecolor=face, edgecolor=edge, linewidth=1.8, zorder=2))
    ax.text(x, y + 0.14, title, ha="center", va="center", fontsize=fontsize,
             color=TEXT_COLOR, fontweight="bold", zorder=3)
    if sub:
        ax.text(x, y - 0.32, sub, ha="center", va="center", fontsize=8,
                 color=DIM_COLOR, zorder=3)


def straight_arrow(ax, p1, p2, color=ARROW_COLOR, lw=1.6, label=None, label_dy=0.3):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=13,
                                   color=color, lw=lw, zorder=1,
                                   shrinkA=2, shrinkB=2))
    if label:
        mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
        ax.text(mx, my + label_dy, label, ha="center", va="center", fontsize=8.2,
                 color=color, style="italic", zorder=4)


def curved_arrow(ax, p1, p2, rad, color, lw, label=None, label_pos=0.5, label_dy=0.0):
    con = f"arc3,rad={rad}"
    arr = FancyArrowPatch(p1, p2, connectionstyle=con, arrowstyle="-|>", mutation_scale=13,
                            color=color, lw=lw, zorder=1, linestyle=(0, (5, 3)),
                            shrinkA=4, shrinkB=4)
    ax.add_patch(arr)
    if label:
        # Approximate midpoint of a quadratic-ish arc for label placement.
        mx = p1[0] + (p2[0] - p1[0]) * label_pos
        my = (p1[1] + p2[1]) / 2 + rad * abs(p2[0] - p1[0]) * 0.5 + label_dy
        ax.text(mx, my, label, ha="center", va="center", fontsize=8.6,
                 color=color, style="italic", fontweight="bold", zorder=4)


fig, ax = plt.subplots(figsize=(12.6, 2.6), dpi=140)

Y = 1.0
CLEAN = (1.0, Y)
NOISY = (3.3, Y)
ENC = (5.3, Y)
Z = (7.0, Y)
DEC = (8.7, Y)
RECON = (10.8, Y)

box(ax, *CLEAN, 1.7, 1.2, "clean image", "X", CLEAN_FACE, CLEAN_EDGE)
box(ax, *NOISY, 1.7, 1.2, "noisy image", "X + noise", NOISY_FACE, NOISY_EDGE)
box(ax, *ENC, 1.5, 1.0, "encoder", None, NET_FACE, NET_EDGE, fontsize=10)
box(ax, *Z, 0.6, 0.6, "z", None, Z_FACE, Z_EDGE, fontsize=10.5)
ax.text(Z[0], Z[1] - 0.52, "bottleneck", ha="center", va="center", fontsize=8,
         color=DIM_COLOR, zorder=3)
box(ax, *DEC, 1.5, 1.0, "decoder", None, NET_FACE, NET_EDGE, fontsize=10)
box(ax, *RECON, 1.9, 1.2, "reconstruction", "X_hat", RECON_FACE, RECON_EDGE)

straight_arrow(ax, (CLEAN[0] + 0.85, Y), (NOISY[0] - 0.85, Y), label="add noise", label_dy=0.75)
straight_arrow(ax, (NOISY[0] + 0.85, Y), (ENC[0] - 0.75, Y))
straight_arrow(ax, (ENC[0] + 0.75, Y), (Z[0] - 0.3, Y))
straight_arrow(ax, (Z[0] + 0.3, Y), (DEC[0] - 0.75, Y))
straight_arrow(ax, (DEC[0] + 0.75, Y), (RECON[0] - 0.95, Y))

ax.set_xlim(-0.2, 12.1)
ax.set_ylim(Y - 0.9, Y + 1.0)
ax.axis("off")
fig.suptitle("Denoising autoencoder: sees noisy, graded against clean", fontsize=14,
             fontweight="bold", color=TEXT_COLOR, y=0.98)
fig.subplots_adjust(left=0.02, right=0.98, top=0.8, bottom=0.02)

fig.savefig(OUT_PNG)
plt.close(fig)
print(f"Saved {OUT_PNG}")
