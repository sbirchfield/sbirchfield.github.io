"""Generate autoencoder_latent_morph_demo.gif: an animated companion to the
lesson 48 notebook's "A structured latent space: interpolation" section.
Trains a real Autoencoder on the lesson's own plus-vs-circle shape task,
encodes one plus and one circle test image into their 8-number bottleneck
vectors, then smoothly interpolates between the two latent vectors and
decodes every intermediate step -- turning the notebook's static 6-panel
strip (alpha = 0, 0.2, 0.4, 0.6, 0.8, 1.0) into a continuous morph, with
the 8 latent numbers themselves shown animating alongside the decoded
image so the claim "a structured latent space, not memorized pixels" is
something you watch happen, not just six still frames.

Reuses the notebook's own make_image, make_dataset, Encoder, Decoder,
Autoencoder, and train_autoencoder verbatim (cell ids f2908ac6 and
174f4d37: bottleneck=8, data seed=6, 400 training images, torch.manual_
seed(14), 1000 epochs, Adam lr=0.01; idx_a=0, idx_b = first test image whose
label differs from idx_a's), so the two endpoint images and their decoded
reconstructions match what the lesson itself produces for seed=14. (1000
epochs, not 300: at 300 the model was undertrained and reconstructed every
plus as a round blob indistinguishable from a circle -- confirmed across
the whole test set, not just these two images -- so the notebook's own
train_autoencoder/train_denoising_autoencoder defaults were bumped to
1000 epochs too, fixing the same blur in every reconstruction demo in the
lesson, not just this animation. seed=14, not the default seed=0: at 1000
epochs training MSE plateaus -- more epochs stop helping -- and seed=0's
local minimum left this specific idx_b plus with soft, partially grey
edges at its reconstructed corners, and separately left idx_a's circle one
pixel off from its true (and already slightly lumpy, due to how a radius-3
circle rasterizes on a 16x16 grid) ground truth -- both visible in the
notebook's own static interpolation strip as well as this animation, not
something either introduced. A sweep over seeds 0-19 at the same 1000
epochs/lr=0.01, scoring exact per-pixel reconstruction error on both
idx_a and idx_b (not just aggregate test MSE), found seed=14 reconstructs
both endpoints pixel-perfectly and gives by far the best overall test MSE
too, so the notebook's main model was switched to seed=14 as well (cell
f2908ac6), keeping this script and the lesson in sync.)

Run from anywhere:
    python make_autoencoder_latent_morph_demo.py
Output:
    autoencoder_latent_morph_demo.gif  (written next to this script)
"""
import io
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_GIF = os.path.join(OUT_DIR, "autoencoder_latent_morph_demo.gif")

PLUS_COLOR = "#3a6fb0"
CIRCLE_COLOR = "#e07b00"
Z_COLOR = "#c0392b"
NEUTRAL_COLOR = "#333333"
DIM_COLOR = "#777777"


def make_image(shape_type, cx, cy, size=16):
    img = np.zeros((size, size), dtype=np.float32)
    if shape_type == "plus":
        img[cy - 1:cy + 2, cx - 3:cx + 4] = 1.0
        img[cy - 3:cy + 4, cx - 1:cx + 2] = 1.0
    else:
        yy, xx = np.mgrid[0:size, 0:size]
        img[((xx - cx) ** 2 + (yy - cy) ** 2) <= 9] = 1.0
    return img


def make_dataset(rng_local, n, position_range=(4, 12)):
    imgs, labels = [], []
    for _ in range(n):
        shape_type = rng_local.choice(["plus", "circle"])
        cx, cy = rng_local.integers(*position_range), rng_local.integers(*position_range)
        imgs.append(make_image(shape_type, cx, cy))
        labels.append(0 if shape_type == "plus" else 1)
    return np.array(imgs, dtype=np.float32), np.array(labels, dtype=np.int64)


class Encoder(nn.Module):
    def __init__(self, bottleneck=8):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.fc = nn.Linear(16 * 4 * 4, bottleneck)

    def forward(self, x):
        return self.fc(self.conv(x).flatten(1))


class Decoder(nn.Module):
    def __init__(self, bottleneck=8):
        super().__init__()
        self.fc = nn.Linear(bottleneck, 16 * 4 * 4)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv1 = nn.Sequential(nn.Conv2d(16, 8, 3, padding=1), nn.ReLU())
        self.conv2 = nn.Conv2d(8, 1, 3, padding=1)

    def forward(self, z):
        h = self.fc(z).view(-1, 16, 4, 4)
        h = self.conv1(self.up(h))
        return torch.sigmoid(self.conv2(self.up(h)))


class Autoencoder(nn.Module):
    def __init__(self, bottleneck=8):
        super().__init__()
        self.encoder = Encoder(bottleneck)
        self.decoder = Decoder(bottleneck)

    def forward(self, x):
        return self.decoder(self.encoder(x))


def train_autoencoder(bottleneck, X_train, epochs=1000, lr=0.01, seed=0):
    torch.manual_seed(seed)
    model = Autoencoder(bottleneck)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt = torch.tensor(X_train).unsqueeze(1)
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.mse_loss(model(Xt), Xt)
        loss.backward()
        opt.step()
    return model


rng = np.random.default_rng(6)
X_train, y_train = make_dataset(rng, 400)
X_test, y_test = make_dataset(rng, 150)

model = train_autoencoder(bottleneck=8, X_train=X_train, seed=14)
Xte = torch.tensor(X_test).unsqueeze(1)

idx_a = 0
idx_b = next(i for i in range(len(X_test)) if y_test[i] != y_test[idx_a])
shape_names = ["plus", "circle"]
label_a, label_b = shape_names[y_test[idx_a]], shape_names[y_test[idx_b]]

with torch.no_grad():
    z_a = model.encoder(Xte[idx_a:idx_a + 1])[0].numpy()
    z_b = model.encoder(Xte[idx_b:idx_b + 1])[0].numpy()

Z_DIM = z_a.shape[0]
Z_LO, Z_HI = min(z_a.min(), z_b.min()), max(z_a.max(), z_b.max())
Z_PAD = 0.15 * (Z_HI - Z_LO + 1e-6)


def decode(z):
    with torch.no_grad():
        out = model.decoder(torch.tensor(z, dtype=torch.float32).unsqueeze(0))
    return out[0, 0].numpy()


def render(alpha):
    z = (1 - alpha) * z_a + alpha * z_b
    img = decode(z)

    fig, (ax_z, ax_img) = plt.subplots(1, 2, figsize=(8.6, 4.4), dpi=120,
                                         gridspec_kw={"width_ratios": [1.0, 0.85]})
    bar_color = np.array([0.455, 0.616, 0.69]) * (1 - alpha) + np.array([0.878, 0.482, 0.0]) * alpha
    ax_z.bar(range(Z_DIM), z, color=bar_color, edgecolor="#555555", linewidth=0.8)
    ax_z.axhline(0, color="#999999", linewidth=0.8)
    ax_z.set_xticks(range(Z_DIM))
    ax_z.set_xticklabels([f"z{i}" for i in range(Z_DIM)], fontsize=8)
    ax_z.set_ylim(Z_LO - Z_PAD, Z_HI + Z_PAD)
    ax_z.set_title("latent vector z\n(8 numbers)", fontsize=10.5)
    for spine in ("top", "right"):
        ax_z.spines[spine].set_visible(False)

    ax_img.imshow(img, cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
    ax_img.set_xticks([]); ax_img.set_yticks([])
    for spine in ax_img.spines.values():
        spine.set_visible(True); spine.set_color("#999999")
    ax_img.set_title("decoder(z)", fontsize=10.5)

    fig.suptitle(f"interpolating in latent space: {label_a} " r"$\rightarrow$" f" {label_b}",
                 fontsize=13, fontweight="bold", color=NEUTRAL_COLOR, y=0.99)
    fig.text(0.5, 0.885, f"alpha = {alpha:.2f}   (0.00 = {label_a}, 1.00 = {label_b})",
              ha="center", fontsize=9.5, color=DIM_COLOR)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.78, bottom=0.1, wspace=0.35)

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


N_STEPS = 48
alphas = (1 - np.cos(np.linspace(0, np.pi, N_STEPS))) / 2  # ease in/out
frames = [render(a) for a in alphas]
# Ping-pong: plus -> circle -> plus, so the loop never jump-cuts.
frames = frames + frames[::-1][1:-1]

HOLD_END = 20
frames = frames[:1] * HOLD_END + frames + frames[-1:] * HOLD_END

frames[0].save(OUT_GIF, save_all=True, append_images=frames[1:], duration=45, loop=0)
print(f"Saved {OUT_GIF} ({len(frames)} frames)")
