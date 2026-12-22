import torch
import torch.nn as nn

from src.gaussian.covariance import covariance_2d
from src.gaussian.init import init_gaussians_2d
from src.rendering.compositing import alpha_composit
from src.rendering.gs_eval import evaluate_gaussian, pixel_grid


class Gaussian2D(nn.Module):
    """N anisotropic 2D Gaussians.

    Stored (raw, trainable)       Used (activated)
      means         [N, 2]  ->  means (pixels, x y)
      log_scale     [N, 2]  ->  scale()   = exp(log_scale)
      theta         [N]     ->  theta (radians)
      opacity_logit [N]     ->  opacity() = sigmoid(opacity_logit)
      color_logit   [N, 3]  ->  color()   = sigmoid(color_logit)

    The raw names must differ from the method names: a parameter called
    `scale` and a method called `scale()` cannot both exist on one module.
    """

    def __init__(self, means, log_scale, theta, opacity_logit, color_logit):
        super().__init__()
        self.means = nn.Parameter(means)
        self.log_scale = nn.Parameter(log_scale)
        self.theta = nn.Parameter(theta)
        self.opacity_logit = nn.Parameter(opacity_logit)
        self.color_logit = nn.Parameter(color_logit)

    @property
    def num(self) -> int:
        return self.means.shape[0]

    def scale(self):
        return torch.exp(self.log_scale)

    def opacity(self):
        return torch.sigmoid(self.opacity_logit)  # [N] per Gaussian

    def color(self):
        return torch.sigmoid(self.color_logit)

    def covariance(self):
        return covariance_2d(self.scale(), self.theta)

    def render(self, H, W, bg=None, pixels=None):
        """Returns image [H, W, 3], weights [N, H*W], T_final [H, W]."""
        dev, dt = self.means.device, self.means.dtype
        if pixels is None:
            pixels = pixel_grid(H, W, device=dev, dtype=dt)
        if bg is None:
            bg = torch.zeros(3, dtype=dt, device=dev)
        cov = self.covariance()
        G = evaluate_gaussian(self.means, cov, pixels)  # [N, P]
        alpha = self.opacity().unsqueeze(-1) * G         # [N, P]
        rgb, weights, T_final = alpha_composit(alpha, self.color(), bg)
        # During rendering, pixels are flattened into a list of coordinates
        return rgb.reshape(H, W, 3), weights, T_final.reshape(H, W)

    @classmethod
    def initialize(cls, n: int, H: int, W: int, target=None,
                   init_opacity: float = 0.5, knn_k: int = 1, generator=None):
        """2D adaptation of 3D Gaussian initialization."""
        params = init_gaussians_2d(n, H, W, target, opacity=init_opacity,
                                   knn_k=knn_k, generator=generator)
        return cls(**params)
