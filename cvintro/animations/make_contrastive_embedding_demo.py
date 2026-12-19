"""Generate contrastive_embedding_demo.gif: an animated companion to the
lesson 50 notebook's contrastive-training cell (cell id d609aa38), placed
right after it. Trains the lesson's own CNN Encoder with its own
nt_xent_loss (reused verbatim: out_dim=16, a small Conv-Pool-Conv-GlobalPool
CNN, seed=0, 200 steps, lr=0.01, batch_size=64, same make_image/make_
dataset/augment) on the same 500-image unlabeled dataset (seed=5), and
snapshots the encoder's state at several points during training.

At each snapshot, a linear probe is trained with the lesson's OWN probe
methodology (cell 421b2a1b's make_noisy_dataset + 8 labeled train examples,
reused verbatim) and evaluated on the same 150-image noisy test set that
the printed accuracy below is computed from. Crucially, the scatter plot
shows exactly THIS test set, projected onto that same probe's own learned
decision axis (x) plus a variance direction orthogonal to it (y, for visual
spread only). A dashed vertical line marks the probe's actual decision
boundary. This way the picture and the printed number can never disagree:
any point that looks like it's on the "wrong" side of the line is, in fact,
one of the probe's mistakes, and the fraction on the correct side always
matches the reported accuracy.

Points are colored by the true shape label (plus vs. circle) purely for
visualization -- exactly as the lesson's own caveat about this synthetic
dataset's labels states, the contrastive loss itself never sees them.
Smoothly interpolates between snapshots (18 steps each, eased) so the
clustering reads as something that happens continuously, not a slideshow.

Run from anywhere:
    python make_contrastive_embedding_demo.py
Output:
    contrastive_embedding_demo.gif  (written next to this script)
"""
import copy
import io
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from PIL import Image

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_GIF = os.path.join(OUT_DIR, "contrastive_embedding_demo.gif")

TEXT_COLOR = "#222222"
DIM_COLOR = "#777777"
PLUS_COLOR = "#2e9e44"
CIRCLE_COLOR = "#e07b00"
BOUNDARY_COLOR = "#999999"


# --- reused verbatim from the lesson 50 notebook (cells a6b9347d, d609aa38, 421b2a1b) ---
def make_image(shape_type, cx, cy, size=16):
    img = np.zeros((size, size), dtype=np.float32)
    if shape_type == 'plus':
        img[cy - 1:cy + 1, cx - 3:cx + 3] = 1.0
        img[cy - 3:cy + 3, cx - 1:cx + 1] = 1.0
    else:
        yy, xx = np.mgrid[0:size, 0:size]
        img[((xx - cx) ** 2 + (yy - cy) ** 2) <= 9] = 1.0
    return img


def make_dataset(rng_local, n, position_range=(4, 12)):
    imgs, labels = [], []
    for _ in range(n):
        shape_type = rng_local.choice(['plus', 'circle'])
        cx, cy = rng_local.integers(*position_range), rng_local.integers(*position_range)
        imgs.append(make_image(shape_type, cx, cy))
        labels.append(0 if shape_type == 'plus' else 1)
    return np.array(imgs, dtype=np.float32), np.array(labels, dtype=np.int64)


def make_noisy_dataset(rng_local, n, noise=0.35, position_range=(4, 12)):
    imgs, labels = [], []
    for _ in range(n):
        shape_type = rng_local.choice(['plus', 'circle'])
        cx, cy = rng_local.integers(*position_range), rng_local.integers(*position_range)
        img = make_image(shape_type, cx, cy)
        img = np.clip(img + rng_local.normal(0, noise, img.shape), 0, 1).astype(np.float32)
        imgs.append(img)
        labels.append(0 if shape_type == 'plus' else 1)
    return np.array(imgs, dtype=np.float32), np.array(labels, dtype=np.int64)


def augment(img, rng_local):
    if rng_local.random() < 0.5:
        img = np.fliplr(img).copy()
    angle = rng_local.uniform(-20, 20)
    M = cv2.getRotationMatrix2D((8, 8), angle, 1.0)
    img = cv2.warpAffine(img, M, (16, 16))
    return np.clip(img + rng_local.normal(0, 0.1, img.shape), 0, 1).astype(np.float32)


class Encoder(nn.Module):
    def __init__(self, out_dim=16):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 8, 5, padding=2), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 5, padding=2), nn.ReLU(),
            nn.AdaptiveMaxPool2d(1),
        )
        self.proj = nn.Linear(16, out_dim)

    def forward(self, x):
        return self.proj(self.conv(x).flatten(1))


def nt_xent_loss(z1, z2, temperature=0.5):
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    z = torch.cat([z1, z2], dim=0)
    sim = z @ z.T / temperature
    N = z1.shape[0]
    mask = torch.eye(2 * N, dtype=torch.bool)
    sim.masked_fill_(mask, float('-inf'))
    targets = torch.cat([torch.arange(N, 2 * N), torch.arange(0, N)])
    return F.cross_entropy(sim, targets)


# --- train, snapshotting the encoder at several points ---
rng = np.random.default_rng(5)
X_unlabeled, y_unlabeled = make_dataset(rng, 500)

SNAPSHOT_STEPS = [0, 5, 15, 30, 60, 100, 150, 200]

torch.manual_seed(0)
encoder = Encoder()
opt = torch.optim.Adam(encoder.parameters(), lr=0.01)
aug_rng = np.random.default_rng(100)

snapshots = {}
if 0 in SNAPSHOT_STEPS:
    snapshots[0] = copy.deepcopy(encoder.state_dict())

n = len(X_unlabeled)
for epoch in range(1, 201):
    idx = np.random.default_rng(epoch - 1).permutation(n)[:64]
    batch = X_unlabeled[idx]
    view1 = np.stack([augment(im, aug_rng) for im in batch])
    view2 = np.stack([augment(im, aug_rng) for im in batch])
    z1 = encoder(torch.tensor(view1).unsqueeze(1))
    z2 = encoder(torch.tensor(view2).unsqueeze(1))
    loss = nt_xent_loss(z1, z2)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if epoch in SNAPSHOT_STEPS:
        snapshots[epoch] = copy.deepcopy(encoder.state_dict())

# --- the lesson's own probe data: the scatter plot below shows exactly this
# test set, so "how separated the points look" and "the printed accuracy"
# are always talking about the same points, evaluated the same way ---
probe_rng = np.random.default_rng(11)
X_probe_train, y_probe_train = make_noisy_dataset(probe_rng, 8)
X_probe_test, y_probe_test = make_noisy_dataset(probe_rng, 150)
Xpt = torch.tensor(X_probe_train).unsqueeze(1)
Xpte = torch.tensor(X_probe_test).unsqueeze(1)
y_viz = y_probe_test


def train_probe(enc, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        feat_train = enc(Xpt)
    probe = nn.Linear(feat_train.shape[1], 2)
    opt_p = torch.optim.Adam(probe.parameters(), lr=0.05)
    ytr = torch.tensor(y_probe_train)
    for _ in range(300):
        opt_p.zero_grad()
        loss_p = F.cross_entropy(probe(feat_train), ytr)
        loss_p.backward()
        opt_p.step()
    return probe


eval_encoder = Encoder()
coords_by_step = {}
boundary_by_step = {}
acc_by_step = {}
for step in SNAPSHOT_STEPS:
    eval_encoder.load_state_dict(snapshots[step])
    eval_encoder.eval()
    with torch.no_grad():
        feat_test = eval_encoder(Xpte).numpy()

    probe = train_probe(eval_encoder, seed=0)
    with torch.no_grad():
        preds = probe(torch.tensor(feat_test)).argmax(1).numpy()
    acc_by_step[step] = float((preds == y_probe_test).mean())

    # Project onto the probe's OWN decision axis (x) -- the exact linear
    # combination of features it uses to decide plus-vs-circle -- plus a
    # variance direction orthogonal to it (y, for visual spread only).
    w = (probe.weight[1] - probe.weight[0]).detach().numpy()
    b = (probe.bias[1] - probe.bias[0]).item()
    w_norm = np.linalg.norm(w)
    w_hat = w / w_norm

    mean = feat_test.mean(axis=0)
    centered = feat_test - mean
    resid = centered - np.outer(centered @ w_hat, w_hat)
    U, S, Vt = np.linalg.svd(resid, full_matrices=False)
    v_hat = Vt[0] - (Vt[0] @ w_hat) * w_hat
    v_hat /= np.linalg.norm(v_hat)

    coords_by_step[step] = np.stack([centered @ w_hat, centered @ v_hat], axis=1)
    # decision boundary w . feat + b = 0, rewritten in (x, y) coordinates:
    # w . feat + b = w_norm * x + (w . mean + b), independent of y
    boundary_by_step[step] = -(w @ mean + b) / w_norm

all_xy = np.concatenate(list(coords_by_step.values()), axis=0)
pad_x = 0.12 * (all_xy[:, 0].max() - all_xy[:, 0].min())
pad_y = 0.12 * (all_xy[:, 1].max() - all_xy[:, 1].min())
xlim = (all_xy[:, 0].min() - pad_x, all_xy[:, 0].max() + pad_x)
ylim = (all_xy[:, 1].min() - pad_y, all_xy[:, 1].max() + pad_y)


def ease(t):
    return t * t * (3 - 2 * t)  # smoothstep


def render(xy, step_label, acc, boundary_x):
    fig, ax = plt.subplots(figsize=(6.2, 5.9), dpi=130)
    colors = np.where(y_viz == 0, PLUS_COLOR, CIRCLE_COLOR)
    if xlim[0] < boundary_x < xlim[1]:
        ax.axvline(boundary_x, color=BOUNDARY_COLOR, linewidth=1.3, linestyle=(0, (5, 3)), zorder=2)
    ax.scatter(xy[:, 0], xy[:, 1], c=colors, s=46, edgecolors="white", linewidths=0.6, zorder=3)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("the probe's own decision axis (dashed line = its decision boundary)",
                  fontsize=8.3, color=DIM_COLOR)
    for spine in ax.spines.values():
        spine.set_color("#cccccc")
    fig.suptitle("Embedding space during contrastive training", fontsize=12.5,
                 fontweight="bold", color=TEXT_COLOR, y=0.975)
    fig.text(0.5, 0.92, step_label, ha="center", fontsize=10.5, color=DIM_COLOR)
    ax.text(0.5, -0.08, f"linear probe accuracy: {acc:.0%}  (random-feature baseline: ~50%)",
            transform=ax.transAxes, ha="center", va="top", fontsize=9.5,
            color=PLUS_COLOR if acc > 0.6 else DIM_COLOR, fontweight="bold")
    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PLUS_COLOR,
               markeredgecolor="white", markersize=8, label="plus"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CIRCLE_COLOR,
               markeredgecolor="white", markersize=8, label="circle"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=9, frameon=False)
    fig.text(0.5, 0.05,
              "color = true shape label, shown only for visualization -- never used during training",
              ha="center", fontsize=7.6, color=DIM_COLOR, style="italic")
    fig.text(0.5, 0.015,
              "points on the \"wrong\" side of the dashed line are exactly the probe's errors",
              ha="center", fontsize=7.6, color=DIM_COLOR, style="italic")
    fig.subplots_adjust(left=0.04, right=0.97, top=0.86, bottom=0.22)
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


HOLD = 14
BETWEEN = 16
frames = []
for i, step in enumerate(SNAPSHOT_STEPS):
    label = "random initialization (step 0)" if step == 0 else f"training step {step} / 200"
    frames += [render(coords_by_step[step], label, acc_by_step[step], boundary_by_step[step])] * HOLD
    if i < len(SNAPSHOT_STEPS) - 1:
        step_next = SNAPSHOT_STEPS[i + 1]
        xy0, xy1 = coords_by_step[step], coords_by_step[step_next]
        acc0, acc1 = acc_by_step[step], acc_by_step[step_next]
        b0, b1 = boundary_by_step[step], boundary_by_step[step_next]
        for k in range(1, BETWEEN):
            t = ease(k / BETWEEN)
            xy = xy0 + (xy1 - xy0) * t
            acc = acc0 + (acc1 - acc0) * t
            boundary_x = b0 + (b1 - b0) * t
            frames.append(render(xy, f"training step {step} → {step_next} / 200", acc, boundary_x))

frames += [frames[-1]] * HOLD

frames[0].save(
    OUT_GIF,
    save_all=True,
    append_images=frames[1:],
    duration=45,
    loop=0,
)
print(f"Saved {OUT_GIF} ({len(frames)} frames)")
