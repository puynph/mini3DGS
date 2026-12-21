import torch 
from src.training.losses import ssim

@torch.no_grad()
def psnr(pred, target): 
    mse = torch.mean((pred - target) ** 2).clamp(min=1e-10)
    return float(10 * torch.log10(1 / mse))

@torch.no_grad()
def ssim_metric(pred, target):
    return float(ssim(pred, target))