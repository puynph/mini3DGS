import torch 
from src.gaussian.gs2d import Gaussian2D
from src.rendering.gs_eval import pixel_grid
from src.training.losses import combined_loss

import numpy as np
from PIL import Image
from pathlib import Path

def load_target(name, size):
    p = Path(name)
    if p.exists():
        img = Image.open(p).convert("RGB")
    else:
        from skimage import data
        img = Image.fromarray(getattr(data, name)()).convert("RGB")
    img = img.resize((size, size), Image.LANCZOS)
    return torch.from_numpy(np.array(img)).float() / 255.0


target = load_target("astronaut", 128)
H, W = target.shape[:2]
lrs = {"means": 1e-2, "log_scale": 1e-2, "theta": 1e-2, "opacity_logit": 1e-2, "color_logit": 1e-2}
model = Gaussian2D.initialize(100, H, W, target)
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
pixels = pixel_grid(H, W)
bg = torch.zeros(3)

for step in range(200): 
    pred, _, _ = model.render(H, W, bg, pixels)
    loss = combined_loss(pred, target, lambda_=0.5)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 20 == 0:
        print(f"step {step}: loss = {loss.item():.6f}")