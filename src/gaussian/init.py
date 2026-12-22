import math

import torch
import torch.nn.functional as F                       

def inverse_sigmoid(x: torch.Tensor) -> torch.Tensor:
    """Inverse of the sigmoid function."""
    x = x.clamp(1e-4, 1 - 1e-4)                      
    return torch.log(x / (1 - x))

def image_gradient(image: torch.Tensor) -> torch.Tensor:
    """
    Gradient magnitude of an RGB image using the Sobel operator on grey scale.
    Args:
        image: RGB image [H, W, 3] in [0, 1].
    Returns:
        Gradient magnitude [H, W].
    """
    gray = 0.2989 * image[..., 0] + 0.5870 * image[..., 1] + 0.1140 * image[..., 2]
    gray = gray[None, None]                          # [1, 1, H, W]

    sobel_x = torch.tensor([[1, 0, -1],
                            [2, 0, -2],
                            [1, 0, -1]], dtype=image.dtype, device=image.device)[None, None]
    sobel_y = sobel_x.transpose(-1, -2)

    # FIX : replicate the border  
    gray = F.pad(gray, (1, 1, 1, 1), mode="replicate")
    grad_x = F.conv2d(gray, sobel_x)
    grad_y = F.conv2d(gray, sobel_y)

    return torch.sqrt(grad_x ** 2 + grad_y ** 2)[0, 0]   # [H, W] 

def init_position(n: int, image: torch.Tensor, flat_floor: float = 0.1,
                  generator=None) -> torch.Tensor:   
    """Positions [n, 2] as (x, y), concentrated on edges and texture.

    3D analogue: SfM points, which only exist where images have distinctive,
    high-contrast features.
      1. feature strength per pixel = gradient magnitude
      2. sampling probability = strength + floor (so flat regions stay reachable)
      3. draw n distinct pixels
      4. flat index -> (x, y), jittered inside the pixel
    """
    H, W = image.shape[:2]
    strength = image_gradient(image).reshape(-1)                    
    weights = strength + flat_floor * strength.mean() + 1e-8
    idx = torch.multinomial(weights, n, replacement=False, generator=generator)
    rows, cols = idx // W, idx % W
    xy = torch.stack([cols, rows], dim=-1).to(image.dtype)
    return xy + torch.rand(n, 2, generator=generator, dtype=image.dtype)


def init_color(positions: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
    """Colour logits [n, 3] = colour of the pixel that contains each position."""
    H, W = image.shape[:2] 
    x = positions[:, 0].floor().long().clamp(0, W - 1)
    y = positions[:, 1].floor().long().clamp(0, H - 1)
    return inverse_sigmoid(image[y, x])


def knn_mean_distance(positions: torch.Tensor, k: int) -> torch.Tensor:
    """Mean distance from each point to its k nearest other points, [n]."""
    d = torch.cdist(positions, positions)
    d.fill_diagonal_(float("inf"))
    return torch.topk(d, k, dim=1, largest=False).values.mean(dim=1)


def init_scale(positions: torch.Tensor, k: int = 1, noise: float = 0.1,
               min_scale: float = 0.3, generator=None) -> torch.Tensor:   
    """Log-scales [n, 2]: isotropic, = mean distance to the k nearest neighbours."""
    dist = knn_mean_distance(positions, k).clamp(min=min_scale)
    log_scale = torch.log(dist)[:, None].repeat(1, 2)
    # FIX 8: randn_like(..., generator=) is not accepted by older PyTorch versions
    return log_scale + noise * torch.randn(log_scale.shape, generator=generator,
                                           dtype=log_scale.dtype)


def init_rotation(n: int, generator=None) -> torch.Tensor:
    """Random angles in [0, pi). An ellipse at theta and theta + pi is the same shape."""
    return math.pi * torch.rand(n, generator=generator)


def init_opacity(n: int, value: float = 0.5) -> torch.Tensor:
    return inverse_sigmoid(torch.full((n,), value))

def init_gaussians_2d(n: int, H: int, W: int, image: torch.Tensor = None,
                    opacity: float = 0.5, knn_k: int = 1, generator=None) -> dict:
    """Raw parameters for Gaussian2D(**params).

    Keys match the model's parameter names (and the lr keys in the config):
    means, log_scale, theta, opacity_logit, color_logit.
    """
    positions = init_position(n, image, generator=generator)
    color_logit = init_color(positions, image) 
    return {
        "means": positions.float(),
        "log_scale": init_scale(positions, k=knn_k, generator=generator).float(),
        "theta": init_rotation(n, generator=generator).float(),
        "opacity_logit": init_opacity(n, opacity).float(),
        "color_logit": color_logit.float(),
    }