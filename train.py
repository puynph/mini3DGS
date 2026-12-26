import torch 
from src.gaussian.gs2d import Gaussian2D
from src.rendering.gs_eval import pixel_grid
from src.training.losses import combined_loss

H = W = 64
target = torch.rand(H, W, 3)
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