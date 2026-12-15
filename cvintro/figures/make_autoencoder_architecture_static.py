"""Generate autoencoder_architecture_static.png: a static box-and-arrow
diagram of the lesson 48 notebook's Encoder/Decoder/Autoencoder classes,
one box per stage with every tensor's shape labeled -- the autoencoder
analog of lesson 47's vit_architecture_diagram.png.

Box width AND height are drawn proportional to each stage's actual spatial
resolution (16 -> 8 -> 4 -> bottleneck -> 4 -> 8 -> 16), so the figure
itself visibly pinches into an hourglass shape at the bottleneck -- the
single idea this whole lesson rests on -- rather than just asserting it in
a caption. The bottleneck box is deliberately NOT drawn to the same spatial
scale (it's a flat 8-number vector, not a spatial map); it's drawn as a
narrow vertical bar, smaller in footprint than every neighboring box, so
it reads unambiguously as "the narrow point" rather than just another
spatial map, with its true shape given only in the text below it.

Shapes match the notebook's own Encoder/Decoder exactly (cell id f2908ac6:
bottleneck=8, 16x16 grayscale input).

Run from anywhere:
    python make_autoencoder_architecture_static.py
Output:
    autoencoder_architecture_static.png  (written next to this script)
"""
import os

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path
import matplotlib.pyplot as plt

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PNG = os.path.join(OUT_DIR, "autoencoder_architecture_static.png")

ENC_FACE = "#e8eef7"
DEC_FACE = "#fdebd3"
IO_FACE = "#eafaf1"
Z_FACE = "#f6e0e0"
EDGE_ENC = "#3a6fb0"
EDGE_DEC = "#e07b00"
EDGE_IO = "#2e9e44"
EDGE_Z = "#c0392b"
TEXT_COLOR = "#222222"
ARROW_COLOR = "#555555"
DIM_COLOR = "#777777"

# (title, shape_text, spatial_side, face, edge) -- spatial_side drives the
# box's drawn size; the bottleneck's is a fixed small square, not a real
# spatial extent, since z is a flat vector.
STAGES = [
    ("input image", "(1, 1, 16, 16)", 16, IO_FACE, EDGE_IO),
    ("encoder conv 1", "(1, 8, 8, 8)", 8, ENC_FACE, EDGE_ENC),
    ("encoder conv 2", "(1, 16, 4, 4)", 4, ENC_FACE, EDGE_ENC),
    ("z (bottleneck)", "(1, 8)", None, Z_FACE, EDGE_Z),
    ("fc + reshape", "(1, 16, 4, 4)", 4, DEC_FACE, EDGE_DEC),
    ("decoder conv 1", "(1, 8, 8, 8)", 8, DEC_FACE, EDGE_DEC),
    ("reconstruction", "(1, 1, 16, 16)", 16, IO_FACE, EDGE_IO),
]

OPS = [
    "Conv2d(1,8,3)\n+ReLU+Pool(2)",
    "Conv2d(8,16,3)\n+ReLU+Pool(2)",
    "flatten\n+Linear(256,8)",
    "Linear(8,256)\n+reshape",
    "Upsample(2x)\n+Conv2d(16,8,3)+ReLU",
    "Upsample(2x)\n+Conv2d(8,1,3)+sigmoid",
]

SCALE = 0.145
Z_WIDTH = 0.26
Z_HEIGHT = 0.95


def box_size(spatial_side):
    if spatial_side is None:
        return Z_WIDTH, Z_HEIGHT
    s = SCALE * spatial_side
    return s, s


TITLE_Y = 1.75  # fixed height for every box title, well above the tallest
                 # box (side=16 -> half-height 1.16) so titles never collide
                 # with the op labels drawn even higher above the arrows


def box(ax, x, y, w, h, title, dim, face, edge):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                  boxstyle="round,pad=0.02,rounding_size=0.05",
                                  facecolor=face, edgecolor=edge, linewidth=1.6, zorder=2))
    ax.text(x, y + TITLE_Y, title, ha="center", va="bottom", fontsize=10,
             color=TEXT_COLOR, fontweight="bold", zorder=3)
    ax.text(x, y - h / 2 - 0.14, dim, ha="center", va="top", fontsize=8.5,
             color=DIM_COLOR, style="italic", zorder=3)


SHRINK = 0.05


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
        ax.text(mx, my + TITLE_Y + 0.52, label, ha="center", va="bottom", fontsize=7.8,
                 color=ARROW_COLOR, style="italic", zorder=4, linespacing=1.3)


fig, ax = plt.subplots(figsize=(15.5, 6.6), dpi=140)

GAP = 1.75
centers = []
x = 0.4
sizes = []
for title, dim, side, face, edge in STAGES:
    w, h = box_size(side)
    sizes.append((w, h))
    x += w / 2
    centers.append(x)
    x += w / 2 + GAP

y0 = 2.4
for (title, dim, side, face, edge), cx, (w, h) in zip(STAGES, centers, sizes):
    box(ax, cx, y0, w, h, title, dim, face, edge)

for i, op in enumerate(OPS):
    w_l, h_l = sizes[i]
    w_r, h_r = sizes[i + 1]
    arrow(ax, (centers[i] + w_l / 2, y0), (centers[i + 1] - w_r / 2, y0), op)

ax.text(centers[3], y0 - sizes[3][1] / 2 - 0.62,
         "the pinch: 256 real-valued pixels forced through\njust 8 numbers, then expanded back out",
         ha="center", va="top", fontsize=8.3, color=EDGE_Z, style="italic")

ax.set_xlim(-0.2, x - GAP + 0.3)
ax.set_ylim(y0 - 3.1, y0 + TITLE_Y + 1.5)
ax.axis("off")
fig.suptitle("Autoencoder: Encoder squeezes, Decoder expands", fontsize=14,
             fontweight="bold", color=TEXT_COLOR, y=0.97)
fig.text(0.5, 0.905, "box size tracks each stage's actual spatial resolution -- "
          "watch the image pinch down to 8 numbers, then widen back out",
          ha="center", fontsize=9.5, color=DIM_COLOR)
fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.03)

fig.savefig(OUT_PNG)
plt.close(fig)
print(f"Saved {OUT_PNG}")
