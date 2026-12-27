"""Fit N anisotropic 2D Gaussians to one RGB image.

Usage:
    python train.py
    python train.py --num_gaussians 500 --init feature
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from src.gaussian.gs2d import Gaussian2D
from src.rendering.gs_eval import pixel_grid
from src.training.losses import combined_loss
from src.training.metrics import psnr, ssim_metric
from src.training.visualization import (save_ellipses, save_image,
                                         save_loss_curve, save_side_by_side)


# config settings
def load_config():
    """Read the YAML config, then let command-line flags override it."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/gs2d.yaml")
    parser.add_argument("--image")
    parser.add_argument("--size", type=int)
    parser.add_argument("--num_gaussians", type=int)
    parser.add_argument("--init")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--lambda_dssim", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--out_dir")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    for key, value in vars(args).items():
        if key != "config" and value is not None:
            cfg[key] = value
    return cfg

def load_target(name, size):
    """Load an image file (or a skimage sample by name) as [H, W, 3] in [0, 1]."""
    if Path(name).exists():
        img = Image.open(name).convert("RGB")
    else:
        from skimage import data
        img = Image.fromarray(getattr(data, name)()).convert("RGB")
    img = img.resize((size, size), Image.LANCZOS)
    return torch.from_numpy(np.array(img)).float() / 255.0

# model and optimizer
def build_model(cfg, target):
    H, W = target.shape[:2]
    generator = torch.Generator().manual_seed(cfg["seed"])
    return Gaussian2D.initialize(
        n=cfg["num_gaussians"],
        H=H,
        W=W,
        target=target,
        mode=cfg["init"],
        init_opacity=cfg["init_opacity"],
        generator=generator,
    )


def build_optimizer(model, learning_rates):
    """one learning rate per parameter 
    (positions are in pixels, others are logits/log-scales, so they need very different step sizes)."""
    groups = []
    for name, lr in learning_rates.items():
        groups.append({"params": [getattr(model, name)], "lr": lr})
    return torch.optim.Adam(groups)


# training loop 
def train(model, optimizer, target, bg, pixels, cfg, out_dir):
    H, W = target.shape[:2]
    history = []
    start = time.time()

    for step in range(1, cfg["iterations"] + 1):
        # forward -> loss -> backward -> update
        pred, _, _ = model.render(H, W, bg, pixels)
        loss = combined_loss(pred, target, cfg["lambda_dssim"])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # logging
        if step == 1 or step % cfg["log_every"] == 0:
            record = {
                "step": step,
                "loss": loss.item(),
                "psnr": psnr(pred, target),
                "time_s": round(time.time() - start, 2),
            }
            history.append(record)
            print(f"step {step:5d} | loss {record['loss']:.4f} | "
                  f"PSNR {record['psnr']:.2f} dB | {record['time_s']:.1f}s")

        # snapshots
        if step % cfg["snapshot_every"] == 0:
            save_image(pred, out_dir / "snapshots" / f"{step:05d}.png")

    train_time = time.time() - start
    return history, train_time


@torch.no_grad()
def render_image(model, target, bg, pixels):
    H, W = target.shape[:2]
    image, _, transmittance = model.render(H, W, bg, pixels)
    return image, transmittance


def save_results(model, target, init_image, final_image, transmittance,
                 history, train_time, cfg, out_dir):
    H, W = target.shape[:2]
    final_psnr = psnr(final_image, target)

    # images
    save_image(final_image, out_dir / "render.png")
    save_ellipses(model, H, W, out_dir / "ellipses_final.png")
    save_loss_curve(history, out_dir / "loss.png",
                    title=f"N={model.num}, init={cfg['init']}")
    save_side_by_side([target, init_image, final_image],
                      ["target", "initialisation", f"fit ({final_psnr:.2f} dB)"],
                      out_dir / "comparison.png")

    # numbers
    metrics = {
        "num_gaussians": model.num,
        "init": cfg["init"],
        "iterations": cfg["iterations"],
        "psnr": final_psnr,
        "ssim": ssim_metric(final_image, target),
        "train_time_s": round(train_time, 1),
        "ms_per_iter": round(1000 * train_time / cfg["iterations"], 1),
        "mean_opacity": model.opacity().mean().item(),
        "mean_background_transmittance": transmittance.mean().item(),
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump({"metrics": metrics, "history": history}, f, indent=1)

    # model
    torch.save(model.state_dict(), out_dir / "gaussians.pt")
    return metrics


def main(cfg):
    torch.manual_seed(cfg["seed"])
    out_dir = Path(cfg["out_dir"])
    (out_dir / "snapshots").mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f)

    # data
    target = load_target(cfg["image"], cfg["size"])
    H, W = target.shape[:2]
    bg = torch.tensor(cfg["background"], dtype=torch.float32)
    pixels = pixel_grid(H, W)                     # built once, reused every step
    save_image(target, out_dir / "target.png")

    # model
    model = build_model(cfg, target)
    optimizer = build_optimizer(model, cfg["lr"])
    init_image, _ = render_image(model, target, bg, pixels)
    save_image(init_image, out_dir / "init.png")
    save_ellipses(model, H, W, out_dir / "ellipses_init.png")

    # train
    history, train_time = train(model, optimizer, target, bg, pixels, cfg, out_dir)

    # results
    final_image, transmittance = render_image(model, target, bg, pixels)
    metrics = save_results(model, target, init_image, final_image, transmittance,
                           history, train_time, cfg, out_dir)
    print(json.dumps(metrics, indent=1))
    return metrics


if __name__ == "__main__":
    main(load_config())