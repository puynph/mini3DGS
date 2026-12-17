"""
Evaluate 2D Gaussians splatted over pixels. 
G(x) = exp(-0.5 * (x - mu)^T * Sigma^-1 * (x - mu))

This evaluation is later used for fron-to-back compositing
"""

import torch
from src.gaussian.covariance import covariance_2d_inv

def pixel_grid(height: int, width: int, device: torch.device) -> torch.Tensor:
    """
    Returns a grid of pixel coordinates for an image of given height and width.
    The coordinates are in the range [0, width-1] and [0, height-1].
    Args:
        height (int): The height of the image.
        width (int): The width of the image.
        device (torch.device): The device to create the tensor on.
    Returns:
        torch.Tensor: A tensor of shape [height, width, 2] containing pixel coordinates.
    """
    y = torch.arange(0, height, device=device) + 0.5
    x = torch.arange(0, width, device=device) + 0.5
    grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
    return torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)  # [height, width, 2]

def evaluate_gaussian(mu: torch.Tensor, sigma: torch.Tensor, 
                      pixel_coords: torch.Tensor) -> torch.Tensor:

    """
    Evaluate a 2D Gaussian function at given pixel coordinates.
    mu : [N, 2] - Mean of the Gaussian
    sigma : [N, 2, 2] - Covariance matrix of the Gaussian   
    pixel_coords : [H*W, 2] - Pixel coordinates to evaluate the Gaussian at
    Returns: [N, H*W] - Evaluated Gaussian values at each pixel for each Gaussian
    """
    conic = covariance_2d_inv(sigma)  # [N, 2, 2]
    d = pixel_coords.unsqueeze(0) - mu.unsqueeze(1)  # [N, H*W, 2]
    dx, dy = d[:, :, 0], d[:, :, 1]  # [N, H*W]
    A = conic[:, 0, 0]  # [N]
    B = conic[:, 0, 1]  # [N]       
    C = conic[:, 1, 1]  # [N]
    mahalanobis = A.unsqueeze(1) * dx**2 + 2.0 * B.unsqueeze(1) * dx * dy + C.unsqueeze(1) * dy**2  # [N, H*W]
    return torch.exp(-0.5 * mahalanobis)  # [N, H*W]
