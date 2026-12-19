"""Generate contrastive_pull_push_static.png: a standalone diagram for the
lesson 50 notebook's "Two views, one identity" section (cell id 7217b778),
placed right after the code cell that already shows two real augmented
views of the same 4 toy images (cell a6b9347d).

That code cell makes "two augmented views" concrete with real pixels. What
it can't show is what happens *after* the encoder: the embeddings of the
two views of the same image get pulled together, while the embedding of a
different image gets pushed apart. This diagram completes that picture,
using the lesson's own plus/circle shape motif so it reads as a
continuation of the notebook's own toy data, not a generic stand-in.

This is a generic conceptual illustration, not this lesson's actual
pixel data or trained embeddings.

Run from anywhere:
    python make_contrastive_pull_push_static.py
Output:
    contrastive_pull_push_static.png  (written next to this script)
"""
import os

from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import matplotlib.pyplot as plt

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PNG = os.path.join(OUT_DIR, "contrastive_pull_push_static.png")

TEXT_COLOR = "#222222"
DIM_COLOR = "#777777"
ARROW_COLOR = "#555555"
ENCODER_COLOR = "#3a6fb0"
SAME_COLOR = "#2e9e44"
OTHER_COLOR = "#e07b00"


def arrow(ax, p1, p2, color=ARROW_COLOR, lw=1.4, style="-|>", ls="solid"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=12,
                                  color=color, lw=lw, zorder=2, linestyle=ls,
                                  shrinkA=2, shrinkB=2))


def plus_icon(ax, cx, cy, s, color):
    ax.add_patch(Rectangle((cx - s * 0.5, cy - s * 0.15), s, s * 0.3, facecolor=color, edgecolor="none", zorder=4))
    ax.add_patch(Rectangle((cx - s * 0.15, cy - s * 0.5), s * 0.3, s, facecolor=color, edgecolor="none", zorder=4))


def circle_icon(ax, cx, cy, s, color):
    ax.add_patch(Circle((cx, cy), s * 0.45, facecolor=color, edgecolor="none", zorder=4))


def view_box(ax, cx, cy, s, icon_fn, color, skew=0.0):
    box = FancyBboxPatch((cx - s / 2, cy - s / 2), s, s,
                          boxstyle="round,pad=0.01,rounding_size=0.03",
                          facecolor="#fafafa", edgecolor=DIM_COLOR, linewidth=1.1,
                          zorder=3, transform=ax.transData)
    ax.add_patch(box)
    icon_fn(ax, cx + skew, cy, s * 0.6, color)


fig, ax = plt.subplots(figsize=(11.5, 6.0), dpi=140)

# --- source images (left) ---
plus_icon(ax, -5.2, 1.4, 0.75, SAME_COLOR)
ax.add_patch(Rectangle((-5.57, 1.03), 0.75, 0.75, facecolor="none", edgecolor=DIM_COLOR, linewidth=1.1, zorder=3))
circle_icon(ax, -5.2, -1.6, 0.6, OTHER_COLOR)
ax.add_patch(Rectangle((-5.57, -1.97), 0.75, 0.75, facecolor="none", edgecolor=DIM_COLOR, linewidth=1.1, zorder=3))
ax.text(-5.2, 2.0, "image A", ha="center", va="bottom", fontsize=8.3, color=TEXT_COLOR)
ax.text(-5.2, -2.55, "image B", ha="center", va="top", fontsize=8.3, color=TEXT_COLOR)

# --- augment step ---
ax.text(-3.85, 0.3, "augment\n(flip, rotate,\nnoise)", ha="center", va="center", fontsize=7.3,
        color=DIM_COLOR, style="italic", linespacing=1.3)
arrow(ax, (-4.75, 1.55), (-3.15, 2.35))
arrow(ax, (-4.75, 1.25), (-3.15, 0.55))
arrow(ax, (-4.75, -1.6), (-3.15, -1.6))

# --- view boxes ---
view_box(ax, -2.6, 2.35, 0.95, plus_icon, SAME_COLOR, skew=0.08)
view_box(ax, -2.6, 0.55, 0.95, plus_icon, SAME_COLOR, skew=-0.1)
view_box(ax, -2.6, -1.6, 0.95, circle_icon, OTHER_COLOR)
ax.text(-2.6, 2.95, "view A1", ha="center", va="bottom", fontsize=7.6, color=SAME_COLOR)
ax.text(-2.6, 0.02, "view A2", ha="center", va="top", fontsize=7.6, color=SAME_COLOR)
ax.text(-2.6, -2.3, "view B", ha="center", va="top", fontsize=7.6, color=OTHER_COLOR)

# --- shared encoder ---
enc = FancyBboxPatch((-0.95, -2.45), 1.5, 5.3,
                      boxstyle="round,pad=0.02,rounding_size=0.06",
                      facecolor="white", edgecolor=ENCODER_COLOR, linewidth=2.0, zorder=3)
ax.add_patch(enc)
ax.text(-0.2, 0.1, "Encoder\n(shared\nweights)", ha="center", va="center", fontsize=9,
        color=ENCODER_COLOR, fontweight="bold", linespacing=1.3, zorder=4)

for y_src in (2.35, 0.55, -1.6):
    arrow(ax, (-2.12, y_src), (-0.98, 0.1 + (y_src - 0.1) * 0.15))

# --- embedding space ---
z_a1 = (2.4, 1.1)
z_a2 = (2.9, 0.4)
z_b = (2.1, -2.0)
arrow(ax, (0.58, 1.0), (z_a1[0] - 0.3, z_a1[1] + 0.15))
arrow(ax, (0.58, -0.6), (z_a2[0] - 0.4, z_a2[1] + 0.1))
arrow(ax, (0.58, -1.9), (z_b[0] - 0.4, z_b[1] + 0.25))

ax.add_patch(Circle(z_a1, 0.28, facecolor="white", edgecolor=SAME_COLOR, linewidth=2.0, zorder=4))
ax.add_patch(Circle(z_a2, 0.28, facecolor="white", edgecolor=SAME_COLOR, linewidth=2.0, zorder=4))
ax.add_patch(Circle(z_b, 0.28, facecolor="white", edgecolor=OTHER_COLOR, linewidth=2.0, zorder=4))
ax.text(*z_a1, "z(A1)", ha="center", va="center", fontsize=6.6, color=SAME_COLOR, zorder=5)
ax.text(*z_a2, "z(A2)", ha="center", va="center", fontsize=6.6, color=SAME_COLOR, zorder=5)
ax.text(*z_b, "z(B)", ha="center", va="center", fontsize=6.6, color=OTHER_COLOR, zorder=5)

arrow(ax, (z_a1[0] + 0.2, z_a1[1] - 0.22), (z_a2[0] - 0.05, z_a2[1] + 0.26),
      color=SAME_COLOR, lw=1.8, style="<|-|>")
ax.text(3.55, 0.95, "pull\ntogether", ha="left", va="center", fontsize=8.2, color=SAME_COLOR,
        style="italic", linespacing=1.3)

arrow(ax, (z_a2[0] - 0.05, z_a2[1] - 0.3), (z_b[0] + 0.1, z_b[1] + 0.28),
      color=OTHER_COLOR, lw=1.5, style="-", ls=(0, (3, 2)))
ax.text(3.55, -0.8, "push\napart", ha="left", va="center", fontsize=8.2, color=OTHER_COLOR,
        style="italic", linespacing=1.3)

ax.text(2.55, 2.0, "embedding space", ha="center", va="bottom", fontsize=9, color=TEXT_COLOR,
        fontweight="bold")

ax.set_xlim(-6.1, 4.6)
ax.set_ylim(-3.1, 3.1)
ax.set_aspect("equal")
ax.axis("off")

fig.suptitle("Two views, one identity: pulling and pushing in embedding space", fontsize=13.5,
             fontweight="bold", color=TEXT_COLOR, y=0.98)
fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.03)

fig.savefig(OUT_PNG, bbox_inches="tight")
plt.close(fig)
print(f"Saved {OUT_PNG}")
