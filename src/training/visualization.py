import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
import torch
from PIL import Image


def to_uint8(img: torch.Tensor) -> np.ndarray:
    return (img.detach().clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)


def save_image(img: torch.Tensor, path):
    Image.fromarray(to_uint8(img)).save(path)


def save_loss_curve(history, path, title="Training loss"):
    fig, ax = plt.subplots(figsize=(5, 3.2), dpi=120)
    ax.plot([h["step"] for h in history], [h["loss"] for h in history], lw=1.2)
    ax.set_yscale("log"); ax.set_xlabel("iteration"); ax.set_ylabel("loss")
    ax.set_title(title); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


@torch.no_grad()
def save_ellipses(model, H, W, path, n_sigma=2.0, background=None):
    """Draw each Gaussian as its n-sigma ellipse, filled with its colour and
    alpha = opacity. Shows *where* and *what shape* the primitives became."""
    means = model.means.cpu().numpy()
    scale = model.scale().cpu().numpy()
    theta = model.theta.cpu().numpy()
    op = model.opacity().cpu().numpy()
    col = model.color().cpu().numpy()
    fig, ax = plt.subplots(figsize=(5, 5 * H / W), dpi=120)
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_aspect("equal")
    ax.set_facecolor("black" if background is None else background)
    # draw back-to-front so index 0 (front-most) ends up on top
    for i in reversed(range(len(means))):
        e = Ellipse(means[i], 2 * n_sigma * scale[i, 0], 2 * n_sigma * scale[i, 1],
                    angle=math.degrees(theta[i]), facecolor=col[i],
                    alpha=float(np.clip(op[i], 0.05, 1.0)), edgecolor="0.5", lw=0.3)
        ax.add_patch(e)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{len(means)} Gaussians ({n_sigma:g}σ ellipses)")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def save_side_by_side(images, labels, path):
    fig, axes = plt.subplots(1, len(images), figsize=(3.2 * len(images), 3.5), dpi=120)
    for ax, im, lb in zip(np.atleast_1d(axes), images, labels):
        ax.imshow(to_uint8(im)); ax.set_title(lb, fontsize=9); ax.axis("off")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
