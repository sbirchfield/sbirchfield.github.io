"""Generate mae_real_example_static.png: a real-photograph MAE example,
built from img/dog_MAE.png -- a crop of Figure 4 from He et al., 2021
("Masked Autoencoders Are Scalable Vision Learners"), reproduced here for
educational commentary with attribution, not as this lesson's own trained
model (the toy MAE elsewhere in this lesson is 16x16 plus/circle shapes;
this is the real thing, at real scale).

img/dog_MAE.png is the paper's three panels side by side with no gap:
masked input, the model's reconstruction, and the original ground truth,
each exactly 1/3 of the image width. This script crops those three panels
back apart and re-composes them into this lesson's own box-and-arrow
visual language: a solid arrow for the actual generative step (masked
input -> MAE -> reconstruction), and a separate, visually distinct dashed
comparison for the evaluation step (reconstruction vs. ground truth) --
making explicit that the ground-truth panel is never an input to the
model, only something the reconstruction is checked against afterward.

Run from anywhere:
    python make_mae_real_example_static.py
Output:
    mae_real_example_static.png  (written next to this script)
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch
from PIL import Image

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PNG = os.path.join(OUT_DIR, "mae_real_example_static.png")
SRC_PNG = os.path.join(OUT_DIR, "..", "img", "dog_MAE.png")

TEXT_COLOR = "#222222"
DIM_COLOR = "#777777"
FLOW_COLOR = "#3a6fb0"
COMPARE_COLOR = "#999999"

src = Image.open(SRC_PNG).convert("RGB")
W, H = src.size
third = W // 3
# The middle and right panels each bleed a few columns of the previous
# panel's background color at their left edge; trim those on crop.
bounds = [(0, third), (third + 5, 2 * third), (2 * third + 1, 3 * third)]
panels = [np.array(src.crop((x0, 0, x1, H))) for x0, x1 in bounds]
titles = ["masked input\n(25% of patches visible)", "MAE reconstruction", "ground truth"]

fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), dpi=140)
for ax, panel, title in zip(axes, panels, titles):
    ax.imshow(panel)
    ax.axis("off")
    ax.set_title(title, fontsize=11, color=TEXT_COLOR, pad=10)

fig.subplots_adjust(left=0.02, right=0.98, top=0.78, bottom=0.03, wspace=0.45)
fig.canvas.draw()


def panel_edge_in_fig(ax, side):
    bbox = ax.get_position()
    y = (bbox.y0 + bbox.y1) / 2
    x = bbox.x1 if side == "right" else bbox.x0
    return x, y


r0 = panel_edge_in_fig(axes[0], "right")
l1 = panel_edge_in_fig(axes[1], "left")
r1 = panel_edge_in_fig(axes[1], "right")
l2 = panel_edge_in_fig(axes[2], "left")

flow_arrow = FancyArrowPatch(r0, l1, transform=fig.transFigure,
                              arrowstyle="-|>", mutation_scale=22,
                              color=FLOW_COLOR, lw=2.2, zorder=5)
fig.patches.append(flow_arrow)
fig.text((r0[0] + l1[0]) / 2, r0[1] + 0.07, "MAE", ha="center", va="bottom",
         fontsize=10, color=FLOW_COLOR, fontweight="bold")

compare_arrow = FancyArrowPatch(r1, l2, transform=fig.transFigure,
                                 arrowstyle="<|-|>", mutation_scale=18,
                                 color=COMPARE_COLOR, lw=1.6, linestyle="--", zorder=5)
fig.patches.append(compare_arrow)
fig.text((r1[0] + l2[0]) / 2, r1[1] + 0.07, "compare", ha="center", va="bottom",
         fontsize=9.5, color=COMPARE_COLOR, style="italic")

fig.suptitle("MAE reconstruction of a real photograph", fontsize=14, fontweight="bold",
             color=TEXT_COLOR, y=0.99)
fig.text(0.5, 0.90,
         "Figure adapted from He et al., 2021, Masked Autoencoders Are Scalable Vision Learners, Figure 4",
         ha="center", fontsize=8.8, color=DIM_COLOR, style="italic")

fig.savefig(OUT_PNG)
plt.close(fig)
print(f"Saved {OUT_PNG}")
