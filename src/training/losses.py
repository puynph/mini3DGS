import torch 
import torch.nn.functional as F

def l1_loss(pred, target): 
    return torch.mean(torch.abs(pred - target))

def window(size=11, sigma=1.5, channel=3, device=None, dtype=None): 
    """Create a 2D Gaussian window for SSIM computation."""
    coords = torch.arange(size, dtype=dtype, device=device) - (size-1) // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g /= g.sum() 
    window_2d = g.unsqueeze(1) @ g.unsqueeze(0)
    return window_2d.expand(channel, 1, size, size)
    
def ssim(pred, target, window_size=11): 
    x = pred.permute(2, 0, 1).unsqueeze(0)  # [1, C, H, W]
    y = target.permute(2, 0, 1).unsqueeze(0)  # [1, C, H, W]
    channel = x.shape[1]
    w = window(window_size, channel=channel, device=x.device, dtype=x.dtype)
    pad = window_size // 2
    mu_x = F.conv2d(x, w, padding=pad, groups=channel)
    mu_y = F.conv2d(y, w, padding=pad, groups=channel)
    mu_x2 = mu_x ** 2
    mu_y2 = mu_y ** 2   
    sxx = F.conv2d(x * x, w, padding=pad, groups=channel) - mu_x2
    syy = F.conv2d(y * y, w, padding=pad, groups=channel) - mu_y2
    sxy = F.conv2d(x * y, w, padding=pad, groups=channel) - mu_x * mu_y
    C1 = 0.01 ** 2 
    C2 = 0.03 ** 2
    ssim_map = ((2 * mu_x * mu_y + C1) * (2 * sxy + C2)) / ((mu_x2 + mu_y2 + C1) * (sxx + syy + C2))
    return ssim_map.mean()

def dssim(pred, target, window_size=11):
    """Mean DSSIM (Wang et al., 2004) over a batch of images."""
    return (1 - ssim(pred, target, window_size)) / 2

def combined_loss(pred, target, lambda_=0.5, window_size=11):
    """Weighted combination of L1 loss and DSSIM."""
    l1 = l1_loss(pred, target)
    if lambda_ <= 0:              # pure L1: skip SSIM computation
        return l1
    dssim_value = dssim(pred, target, window_size)
    return (1 - lambda_) * l1 + lambda_ * dssim_value