"""Generate mae_reconstruction_demo.gif: an animated companion to the lesson
49 notebook's "How much can be reconstructed from how little?" section.
Trains the real MAE(mask_ratio=0.75) model on the lesson's own plus/circle
shape task, then cycles through several test images, each time showing the
original, what the encoder actually saw (75% of patches hidden, drawn flat
gray), and the model's reconstruction -- turning the notebook's single
static idx=7 example (cell id 34ad594b) into a small gallery that makes the
point generalize past one hand-picked image.

Reuses the notebook's own patchify/unpatchify, MAEEncoder, MAEDecoder, MAE,
and train_mae verbatim (cell ids ec6180a0 and adb05664: 16x16 images, 4x4
patches, data seed=6, 400 training images, mask_ratio=0.75, torch.manual_
seed(0), 600 epochs, Adam lr=0.001), so every reconstruction shown here
matches what the lesson's own mae_models[0.75] produces.

Run from anywhere:
    python make_mae_reconstruction_demo.py
Output:
    mae_reconstruction_demo.gif  (written next to this script)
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
OUT_GIF = os.path.join(OUT_DIR, "mae_reconstruction_demo.gif")

IMG = 16
PATCH = 4
N_PATCHES = (IMG // PATCH) ** 2
PATCH_DIM = PATCH * PATCH
MASK_RATIO = 0.75

TEXT_COLOR = "#222222"
DIM_COLOR = "#777777"
MASK_COLOR = "#e07b00"


def patchify(img, patch_size=PATCH):
    B, C, H, W = img.shape
    P = patch_size
    patches = img.unfold(2, P, P).unfold(3, P, P)
    patches = patches.contiguous().view(B, C, -1, P, P).permute(0, 2, 1, 3, 4)
    return patches.reshape(B, -1, C * P * P)


def unpatchify(patches, patch_size=PATCH, img_size=IMG):
    B, N, D = patches.shape
    P = patch_size
    n_side = img_size // P
    x = patches.view(B, n_side, n_side, P, P).permute(0, 1, 3, 2, 4).contiguous()
    return x.view(B, 1, img_size, img_size)


def positional_encoding(T, D):
    pos = torch.arange(T).unsqueeze(1).float()
    i = torch.arange(D).unsqueeze(0).float()
    angle_rates = 1.0 / (10000 ** (2 * (i // 2) / D))
    angles = pos * angle_rates
    pe = torch.zeros(T, D)
    pe[:, 0::2] = torch.sin(angles[:, 0::2])
    pe[:, 1::2] = torch.cos(angles[:, 1::2])
    return pe


def random_masking(x, mask_ratio, generator=None):
    B, N, D = x.shape
    n_visible = max(1, int(N * (1 - mask_ratio)))
    noise = torch.rand(B, N, generator=generator)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_keep = ids_shuffle[:, :n_visible]
    ids_mask = ids_shuffle[:, n_visible:]
    x_visible = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, D))
    return x_visible, ids_keep, ids_mask


def make_image(shape_type, cx, cy, size=IMG):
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


class MAEEncoder(nn.Module):
    def __init__(self, patch_dim=PATCH_DIM, embed_dim=32, n_heads=4, n_layers=2):
        super().__init__()
        self.embed = nn.Linear(patch_dim, embed_dim)
        self.register_buffer("pe", positional_encoding(N_PATCHES, embed_dim))
        layer = nn.TransformerEncoderLayer(embed_dim, n_heads, dim_feedforward=embed_dim * 2,
                                            batch_first=True, dropout=0.0)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)

    def forward(self, x_visible, ids_keep):
        tok = self.embed(x_visible) + self.pe[ids_keep]
        return self.encoder(tok)


class MAEDecoder(nn.Module):
    def __init__(self, embed_dim=32, decoder_dim=16, patch_dim=PATCH_DIM, n_heads=4, n_layers=1):
        super().__init__()
        self.embed = nn.Linear(embed_dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        self.register_buffer("pe", positional_encoding(N_PATCHES, decoder_dim))
        layer = nn.TransformerEncoderLayer(decoder_dim, n_heads, dim_feedforward=decoder_dim * 2,
                                            batch_first=True, dropout=0.0)
        self.decoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.pred = nn.Linear(decoder_dim, patch_dim)
        self.decoder_dim = decoder_dim

    def forward(self, encoded_visible, ids_keep, ids_mask):
        B, n_mask = ids_mask.shape
        vis_tok = self.embed(encoded_visible) + self.pe[ids_keep]
        mask_tok = self.mask_token.expand(B, n_mask, -1) + self.pe[ids_mask]
        full = torch.zeros(B, N_PATCHES, self.decoder_dim)
        full = full.scatter(1, ids_keep.unsqueeze(-1).expand(-1, -1, self.decoder_dim), vis_tok)
        full = full.scatter(1, ids_mask.unsqueeze(-1).expand(-1, -1, self.decoder_dim), mask_tok)
        return self.pred(self.decoder(full))


class MAE(nn.Module):
    def __init__(self, mask_ratio=0.5, embed_dim=32, decoder_dim=16):
        super().__init__()
        self.mask_ratio = mask_ratio
        self.encoder = MAEEncoder(embed_dim=embed_dim)
        self.decoder = MAEDecoder(embed_dim=embed_dim, decoder_dim=decoder_dim)

    def forward(self, img, generator=None):
        patches = patchify(img)
        x_visible, ids_keep, ids_mask = random_masking(patches, self.mask_ratio, generator=generator)
        encoded = self.encoder(x_visible, ids_keep)
        pred = self.decoder(encoded, ids_keep, ids_mask)
        D = patches.shape[-1]
        pred_masked = torch.gather(pred, 1, ids_mask.unsqueeze(-1).expand(-1, -1, D))
        target_masked = torch.gather(patches, 1, ids_mask.unsqueeze(-1).expand(-1, -1, D))
        loss = F.mse_loss(pred_masked, target_masked)
        return loss, pred, ids_mask, ids_keep, patches


def train_mae(mask_ratio, Xt, epochs=600, lr=0.001, seed=0):
    torch.manual_seed(seed)
    model = MAE(mask_ratio=mask_ratio)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        loss, *_ = model(Xt)
        loss.backward()
        opt.step()
    return model


rng = np.random.default_rng(6)
X_train, y_train = make_dataset(rng, 400)
X_test, y_test = make_dataset(rng, 150)
Xt = torch.tensor(X_train).unsqueeze(1)
Xte = torch.tensor(X_test).unsqueeze(1)

model = train_mae(MASK_RATIO, Xt, seed=0)

with torch.no_grad():
    _, pred, ids_mask, ids_keep, patches = model(Xte, generator=torch.Generator().manual_seed(42))

masked_view = patches.clone()
masked_view[torch.arange(len(patches)).unsqueeze(1), ids_mask] = 0.5
recon_view = patches.clone()
recon_view[torch.arange(len(patches)).unsqueeze(1), ids_mask] = pred[torch.arange(len(patches)).unsqueeze(1), ids_mask]

orig_imgs = unpatchify(patches)[:, 0].numpy()
masked_imgs = unpatchify(masked_view)[:, 0].numpy()
recon_imgs = unpatchify(recon_view)[:, 0].numpy()

# A handful of test images, mixing both shapes, that show the pattern clearly.
shape_names = ["plus", "circle"]
DEMO_IDX = []
seen = set()
for i in range(len(y_test)):
    if y_test[i] not in seen:
        DEMO_IDX.append(i)
        seen.add(y_test[i])
    if len(seen) == 2:
        break
extra = [i for i in range(len(y_test)) if i not in DEMO_IDX][:4]
DEMO_IDX += extra
DEMO_IDX = DEMO_IDX[:6]


def render(idx):
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.1), dpi=130)
    titles = ["original", "what the encoder sees\n(75% hidden)", "reconstructed"]
    for ax, im, title in zip(axes, [orig_imgs[idx], masked_imgs[idx], recon_imgs[idx]], titles):
        ax.imshow(im, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=9.5, color=TEXT_COLOR)
        ax.axis("off")
        for spine in ax.spines.values():
            spine.set_visible(True)
    fig.suptitle(f"shape: {shape_names[y_test[idx]]}  (test image #{idx})", fontsize=10.5,
                 fontweight="bold", color=MASK_COLOR, y=1.0)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.78, bottom=0.02, wspace=0.12)

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


HOLD = 26
frames = []
for idx in DEMO_IDX:
    frame = render(idx)
    frames += [frame] * HOLD

frames[0].save(OUT_GIF, save_all=True, append_images=frames[1:], duration=45, loop=0)
print(f"Saved {OUT_GIF} ({len(frames)} frames, {len(DEMO_IDX)} examples)")
