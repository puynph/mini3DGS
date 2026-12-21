import math 
import torch

def inverse_sigmoid(x: torch.Tensor) -> torch.Tensor:
    """Inverse of the sigmoid function."""
    return torch.log(x / (1 - x))

def image_gradient(image: torch.Tensor) -> torch.Tensor:
    """
    Calculate the gradient magnitude of an RGB image. 
    calculate horizontal and vertical gradients in grey scale using sobel operator 
    Args:
        image (torch.Tensor): Input RGB image of shape [H, W, 3].
    Returns:
        torch.Tensor: Gradient magnitude of the image of shape [H, W].
    """
    # Convert RGB image to grayscale
    gray_image = 0.2989 * image[..., 0] + 0.5870 * image[..., 1] + 0.1140 * image[..., 2]
    gray_image = gray_image.unsqueeze(0).unsqueeze(0)  # Add batch and channel dimensions

    # Define Sobel kernels for horizontal and vertical gradients
    sobel_x = torch.tensor([[1, 0, -1],
                                [2, 0, -2],
                                [1, 0, -1]], dtype=image.dtype, device=image.device).unsqueeze(0).unsqueeze(0)
    sobel_y = torch.tensor([[1, 2, 1],
                                [0, 0, 0],
                                [-1, -2, -1]], dtype=image.dtype, device=image.device).unsqueeze(0).unsqueeze(0)

    # Compute gradients using convolution
    grad_x = nn.functional.conv2d(gray_image, sobel_x, padding=1)
    grad_y = nn.functional.conv2d(gray_image, sobel_y, padding=1)

    # Calculate gradient magnitude
    gradient_magnitude = torch.sqrt(grad_x ** 2 + grad_y ** 2).squeeze()  # Remove batch and channel dimensions

    return gradient_magnitude

def init_position(N: int, image: torch.Tensor, generator=None) -> torch.Tensor:
    """Positions [n, 2] as (x, y), concentrated on edges and texture.

    3D analogue: SfM points. Structure-from-Motion only finds points where
    the images have distinctive, high-contrast features, so 3DGS starts with
    Gaussians on edges and texture. Here we do the same in one image:

      1. measure "feature strength" per pixel = gradient magnitude
      2. turn it into a sampling probability (plus a floor, so that flat
         regions such as sky still receive some Gaussians)
      3. draw n distinct pixels from that distribution
      4. convert each flat index to (x, y) and jitter it inside its pixel
    """
    H, W = image.shape[:2]

    # 1. feature strength per pixel
    strength = image_gradient_magnitude(image).reshape(-1)          # [H*W]

    # 2. probability ∝ strength + floor   (multinomial normalises it for us)
    weights = strength + flat_floor * strength.mean() + 1e-8

    # 3. sample n different pixels (no two Gaussians start on the same pixel)
    idx = torch.multinomial(weights, n, replacement=False, generator=generator)

    # 4. flat index -> (row, col) -> (x, y), plus a random offset in [0, 1)
    rows, cols = idx // W, idx % W
    xy = torch.stack([cols, rows], dim=-1).float()
    return xy + torch.rand(n, 2, generator=generator)

def init_color(positions: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
    """Colors [n, 3] sampled from the image at the given positions."""
    H, W = image.shape[:2]
    # round positions to nearest pixel and clamp to image bounds
    x = positions[:, 0].round().clamp(0, W - 1).long()
    y = positions[:, 1].round().clamp(0, H - 1).long()
    return inverse_sigmoid(image[y, x])  # [n, 3]

def knn_mean_distance(positions: torch.Tensor, k: int) -> torch.Tensor:
    """Distance to the k-th nearest neighbor for each position."""
    # Compute pairwise distances
    diff = torch.cdist(positions, positions)  # [N, N]
    diff.fill_diagonal_(float('inf'))  # Ignore self-distance
    # Get the k-th nearest neighbor distance
    nearest = torch.topk(diff, k, largest=False).values  # [N, k]
    return nearest.mean(dim=1)  # [N]

def init_scale(positions: torch.Tensor, image: torch.Tensor, k: int = 1, noise: float = 0.1, 
                min_scale: float = 0.3, generator=None) -> torch.Tensor:
    n = positions.shape[0]
    dist = knn_mean_distance(positions, k).clamp(min=min_scale)  # [N]
    # same on both axes, so scale is isotropic
    scale = dist.unsqueeze(-1).repeat(1, 2)  # [N, 2]
    log_scale = torch.log(scale)  # [N, 2]
    # add noise to log_scale        
    return log_scale + noise * torch.randn_like(log_scale, generator=generator)

def init_rotation(n: int, generator=None) -> torch.Tensor:
    """Random rotation angles in radians."""
    return 2 * math.pi * torch.rand(n, generator=generator)

def init_opacity(n: int, value: float = 0.5) -> torch.Tensor:
    return inverse_sigmoid(torch.full((n,), value))

def init_gaussians_2d(n: int, H: int, W: int, image: torch.Tensor, generator=None) -> dict:
    """Initialize 2D Gaussians for a given image."""
    positions = init_position(n, image, generator=generator)
    colors = init_color(positions, image)
    scale = init_scale(positions, image, generator=generator)
    theta = init_rotation(n, generator=generator)
    opacity = init_opacity(n)
    return {
        'means': positions.float(),
        'scale': scale.float(),
        'theta': theta.float(),
        'opacity': opacity.float(),
        'color': colors.float()
    }