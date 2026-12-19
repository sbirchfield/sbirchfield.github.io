"""Generate simclr_augmentations_static.png: a real-photograph companion to
the lesson 50 notebook's "Two views, one identity" section, in the spirit
of the SimCLR paper's own augmentation-family figure (<a href="../references.
html#chen-2020-simclr">Chen et al., 2020</a>, Figure 4) -- but built from one
of this course's own photographs (img/dog_looking.jpg, also used in Lesson
11's Gaussian pyramid demo -- same Unsplash attribution carried over, see
the notebook cell right after this figure), not a reproduction of the
paper's own figure, since real SimCLR augmentations (random-resized crop,
color jitter, grayscale, Gaussian blur) are richer than this lesson's own
toy augment() function (flip/rotate/pixel-noise only, cell a6b9347d) --
this figure makes that real-scale augmentation family concrete on a real
photo, the same way mae_real_example_static.png (lesson 49) used a real
photo to show real-scale masking.

This is a generic illustration of the augmentation family -- these exact
parameter values aren't used by the lesson's own toy pipeline.

Run from anywhere:
    python make_simclr_augmentations_static.py
Output:
    simclr_augmentations_static.png  (written next to this script)
"""
import os

import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

FIG_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_PATH = os.path.join(FIG_DIR, "..", "img", "dog_looking.jpg")
OUT_PNG = os.path.join(FIG_DIR, "simclr_augmentations_static.png")

TEXT_COLOR = "#222222"

img = np.asarray(Image.open(IMG_PATH).convert("RGB")).astype(np.float32) / 255.0
H, W = img.shape[:2]
side = min(H, W)
y0, x0 = (H - side) // 2, (W - side) // 2
img = img[y0:y0 + side, x0:x0 + side]  # square crop, no resizing distortion below


def to_u8(x):
    return np.clip(x, 0, 1)


def crop_and_resize(x, rng, scale=0.55):
    s = int(side * scale)
    cy = rng.integers(0, side - s)
    cx = rng.integers(0, side - s)
    sub = x[cy:cy + s, cx:cx + s]
    return cv2.resize(sub, (side, side), interpolation=cv2.INTER_LINEAR)


def color_jitter(x, rng):
    out = x.copy()
    for c in range(3):
        out[:, :, c] = out[:, :, c] * rng.uniform(0.6, 1.5) + rng.uniform(-0.15, 0.15)
    gray = out.mean(axis=2, keepdims=True)
    out = gray + (out - gray) * rng.uniform(0.3, 1.8)  # saturation
    return to_u8(out)


def color_drop(x):
    gray = x @ np.array([0.299, 0.587, 0.114])
    return np.stack([gray] * 3, axis=-1)


def rotate(x, angle):
    M = cv2.getRotationMatrix2D((side / 2, side / 2), angle, 1.0)
    return cv2.warpAffine(x, M, (side, side), borderMode=cv2.BORDER_REFLECT)


def cutout(x, rng, frac=0.3):
    out = x.copy()
    s = int(side * frac)
    cy = rng.integers(0, side - s)
    cx = rng.integers(0, side - s)
    out[cy:cy + s, cx:cx + s] = 0.5
    return out


def gaussian_noise(x, rng, sigma=0.12):
    return to_u8(x + rng.normal(0, sigma, x.shape))


def gaussian_blur(x, ksize=9):
    return cv2.GaussianBlur(x, (ksize, ksize), 0)


rng = np.random.default_rng(4)
panels = [
    ("original", img),
    ("crop & resize", crop_and_resize(img, np.random.default_rng(1))),
    ("color jitter", color_jitter(img, np.random.default_rng(2))),
    ("grayscale", color_drop(img)),
    ("rotate 25°", rotate(img, 25)),
    ("cutout", cutout(img, np.random.default_rng(3))),
    ("Gaussian noise", gaussian_noise(img, np.random.default_rng(5))),
    ("Gaussian blur", gaussian_blur(img)),
]

fig, axes = plt.subplots(2, 4, figsize=(11.5, 6.1), dpi=140)
for ax, (title, panel) in zip(axes.flat, panels):
    ax.imshow(to_u8(panel))
    ax.set_title(title, fontsize=10.5, color=TEXT_COLOR, pad=6)
    ax.axis("off")

fig.suptitle("SimCLR's augmentation family, on a real photograph", fontsize=15,
             fontweight="bold", color=TEXT_COLOR, y=0.98)
fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.06, wspace=0.12, hspace=0.3)

fig.savefig(OUT_PNG, bbox_inches="tight")
plt.close(fig)
print(f"Saved {OUT_PNG}")
