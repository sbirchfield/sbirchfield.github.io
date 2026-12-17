"""Generate three_paradigms_static.png: a schematic 3-panel comparison of
the three self-supervised pretraining paradigms covered in this part of the
course -- contrastive learning (Lesson self_supervised_learning),
self-distillation / DINO (Lesson dino_self_distillation), and masked
reconstruction / MAE (this lesson, 49) -- for the "Three self-supervised
paradigms, one shared pattern" section (cell id ca9d4625).

This is a generic conceptual illustration, not this lesson's actual pixel
data or trained models (like lesson 48's pca_vs_autoencoder_manifold_static.
png). Each panel draws the one sentence the lesson's own prose uses to
distinguish the three: "contrastive learning destroys identity across
augmented views and asks the network to recover it; self-distillation
destroys the teacher's certainty and asks the student to match it anyway;
masked reconstruction destroys most of the image outright and asks the
network to fill in the rest."

Run from anywhere:
    python make_three_paradigms_static.py
Output:
    three_paradigms_static.png  (written next to this script)
"""
import os

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import matplotlib.pyplot as plt

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PNG = os.path.join(OUT_DIR, "three_paradigms_static.png")

TEXT_COLOR = "#222222"
DIM_COLOR = "#777777"
ARROW_COLOR = "#555555"

CONTRASTIVE_COLOR = "#3a6fb0"
DISTILL_COLOR = "#8e44ad"
MASK_COLOR = "#e07b00"

PANEL_TITLES = [
    ("Masked reconstruction (MAE)", MASK_COLOR, "destroys most of the image,\nfills in what's missing"),
    ("Contrastive learning", CONTRASTIVE_COLOR, "destroys identity across\naugmented views, recovers it"),
    ("Self-distillation (DINO)", DISTILL_COLOR, "destroys the teacher's certainty,\nasks the student to match it"),
]


def net_box(ax, x, y, w, h, color, label):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                  boxstyle="round,pad=0.015,rounding_size=0.04",
                                  facecolor="white", edgecolor=color, linewidth=1.8, zorder=3))
    ax.text(x, y, label, ha="center", va="center", fontsize=8.3, color=color,
             fontweight="bold", zorder=4)


def arrow(ax, p1, p2, color=ARROW_COLOR, lw=1.4, style="-|>", ls="solid"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=11,
                                   color=color, lw=lw, zorder=2, linestyle=ls,
                                   shrinkA=2, shrinkB=2))


def panel_contrastive(ax, color):
    img1 = Rectangle((-1.6, 0.35), 1.1, 0.9, facecolor="#eafaf1", edgecolor="#2e9e44", linewidth=1.6, zorder=2)
    img2 = Rectangle((-1.6, -1.25), 1.1, 0.9, facecolor="#eafaf1", edgecolor="#2e9e44", linewidth=1.6, zorder=2)
    other = Rectangle((-1.6, -2.85), 1.1, 0.9, facecolor="#fdebd3", edgecolor="#e07b00", linewidth=1.6, zorder=2)
    for r, lbl in [(img1, "view A"), (img2, "view B"), (other, "other\nimage")]:
        ax.add_patch(r)
        ax.text(r.get_x() + r.get_width() / 2, r.get_y() + r.get_height() / 2, lbl,
                 ha="center", va="center", fontsize=7, color=TEXT_COLOR, linespacing=1.3)
    net_box(ax, 0.2, -0.8, 0.9, 2.8, color, "encoder\n(shared\nweights)")
    for r in (img1, img2, other):
        arrow(ax, (r.get_x() + r.get_width(), r.get_y() + 0.45), (-0.25, -0.8 + (r.get_y() + 0.45 + 0.8) * 0))
    z1 = Circle((2.0, 0.55), 0.22, facecolor="white", edgecolor="#2e9e44", linewidth=1.8, zorder=3)
    z2 = Circle((2.0, -0.95), 0.22, facecolor="white", edgecolor="#2e9e44", linewidth=1.8, zorder=3)
    z3 = Circle((2.0, -2.3), 0.22, facecolor="white", edgecolor="#e07b00", linewidth=1.8, zorder=3)
    for z in (z1, z2, z3):
        ax.add_patch(z)
    arrow(ax, (0.65, -0.8), (1.78, 0.55))
    arrow(ax, (0.65, -0.8), (1.78, -0.95))
    arrow(ax, (0.65, -0.8), (1.78, -2.3))
    arrow(ax, (2.22, 0.55), (2.22, -0.75), color="#2e9e44", lw=1.6, style="<|-|>")
    arrow(ax, (2.4, 0.35), (2.4, -2.1), color="#e07b00", lw=1.3, style="-", ls=(0, (3, 2)))
    ax.text(2.85, -0.2, "pull\ntogether", ha="left", va="center", fontsize=7.2, color="#2e9e44", style="italic")
    ax.text(2.85, -1.6, "push\napart", ha="left", va="center", fontsize=7.2, color="#e07b00", style="italic")
    ax.set_xlim(-2.1, 3.7)
    ax.set_ylim(-3.4, 1.5)


def panel_distill(ax, color):
    img = Rectangle((-1.8, -0.45), 0.9, 0.9, facecolor="#eafaf1", edgecolor="#2e9e44", linewidth=1.6, zorder=2)
    ax.add_patch(img)
    ax.text(img.get_x() + 0.45, img.get_y() + 0.45, "view", ha="center", va="center", fontsize=7.2, color=TEXT_COLOR)
    net_box(ax, -0.1, 1.0, 1.25, 1.15, "#555555", "teacher\n(EMA, frozen\ngrad)")
    net_box(ax, -0.1, -1.0, 1.15, 1.0, color, "student\n(trained)")
    arrow(ax, (-1.35, 0.1), (-0.65, 0.75))
    arrow(ax, (-1.35, -0.1), (-0.6, -0.85))
    dist_t = [0.72, 0.5, 0.22]
    dist_s = [0.3, 0.45, 0.55]
    bx = 1.3
    for i, (dt, ds) in enumerate(zip(dist_t, dist_s)):
        y_t = 1.0 - 0.3 + i * 0.3
        ax.add_patch(Rectangle((bx, y_t - 0.08), dt, 0.16, facecolor="#aaaaaa", edgecolor="none", zorder=2))
        y_s = -1.0 - 0.3 + i * 0.3
        ax.add_patch(Rectangle((bx, y_s - 0.08), ds, 0.16, facecolor=color, alpha=0.55, edgecolor="none", zorder=2))
    arrow(ax, (0.55, 1.0), (bx - 0.05, 1.0))
    arrow(ax, (0.5, -1.0), (bx - 0.05, -1.0))
    ax.annotate("", xy=(bx + 0.9, -1.0), xytext=(bx + 0.9, 1.0),
                 arrowprops=dict(arrowstyle="<->", color=DISTILL_COLOR, lw=1.6, linestyle=(0, (3, 2))))
    ax.text(bx + 1.15, 0.0, "match\n(KL loss)", ha="left", va="center", fontsize=7.2,
             color=DISTILL_COLOR, style="italic")
    ax.text(bx, 1.42, "teacher's output\ndistribution", ha="left", va="bottom", fontsize=6.6, color=DIM_COLOR)
    ax.text(bx, -1.6, "student's output\ndistribution", ha="left", va="top", fontsize=6.6, color=DIM_COLOR)
    ax.set_xlim(-2.1, 3.4)
    ax.set_ylim(-1.9, 1.9)


def panel_mask(ax, color):
    size, n = 1.7, 4
    cell = size / n
    x0, y0 = -1.95, -size / 2
    hidden = {0, 1, 2, 3, 4, 7, 8, 9, 11, 12, 13, 15}
    rng = np.random.default_rng(3)
    shade = rng.uniform(0.15, 0.85, n * n)
    for idx in range(n * n):
        r, c = divmod(idx, n)
        x = x0 + c * cell
        y = y0 + (n - 1 - r) * cell
        if idx in hidden:
            ax.add_patch(Rectangle((x, y), cell, cell, facecolor="#c9ccd1", edgecolor="#8a8f98", linewidth=0.8, zorder=2))
        else:
            g = shade[idx]
            ax.add_patch(Rectangle((x, y), cell, cell, facecolor=(g, g, g), edgecolor="#2e9e44", linewidth=1.3, zorder=2))
    net_box(ax, 0.1, 0, 1.0, 2.0, color, "encoder\n+\ndecoder")
    arrow(ax, (x0 + size + 0.1, 0), (-0.42, 0))
    out_x0 = 1.35
    for idx in range(n * n):
        r, c = divmod(idx, n)
        x = out_x0 + c * cell
        y = y0 + (n - 1 - r) * cell
        if idx in hidden:
            g = 0.3 + 0.4 * shade[idx]
            ax.add_patch(Rectangle((x, y), cell, cell, facecolor=(g, g, g), edgecolor=color, linewidth=1.4, zorder=2))
        else:
            g = shade[idx]
            ax.add_patch(Rectangle((x, y), cell, cell, facecolor=(g, g, g), edgecolor="#2e9e44", linewidth=1.0, zorder=2))
    arrow(ax, (0.62, 0), (out_x0 - 0.1, 0))
    ax.text(out_x0 + size / 2, y0 - 0.3, "predicted\n(loss on gray cells only)", ha="center", va="top",
             fontsize=6.6, color=color, style="italic")
    ax.text(x0 + size / 2, y0 - 0.3, "masked input", ha="center", va="top", fontsize=6.6, color=DIM_COLOR)
    ax.set_xlim(-2.2, 3.5)
    ax.set_ylim(-1.5, 1.3)


fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.0), dpi=140)

for ax, (title, color, sub), panel_fn in zip(
        axes, PANEL_TITLES, [panel_mask, panel_contrastive, panel_distill]):
    panel_fn(ax, color)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=12.5, fontweight="bold", color=color, pad=14)
    ax.text(0.5, -0.1, sub, transform=ax.transAxes, ha="center", va="top",
             fontsize=9, color=TEXT_COLOR, style="italic", linespacing=1.4)

fig.suptitle("Three self-supervised paradigms, one shared pattern", fontsize=15,
             fontweight="bold", color=TEXT_COLOR, y=1.0)
fig.subplots_adjust(left=0.02, right=0.98, top=0.82, bottom=0.14, wspace=0.28)

fig.savefig(OUT_PNG, bbox_inches="tight")
plt.close(fig)
print(f"Saved {OUT_PNG}")
