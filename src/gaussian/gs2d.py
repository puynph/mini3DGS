import torch
import torch.nn as nn


class Gaussian2D(nn.Module): 
    def __init__(self, means, scale, theta, opacity, color):
        super().init__()
        self.means = nn.Parameter(means)
        self.scale = nn.Parameter(scale)
        self.theta = nn.Parameter(theta)
        self.opacity = nn.Parameter(opacity)
        self.color = nn.Parameter(color)

    @property
    def num(self) -> int:
        return self.means.shape[0]

    def scale(self):
        return torch.exp(self.scale)

    def opacity(self):
        return torch.sigmoid(self.opacity) # [N] per Gaussian

    def color(self):
        return torch.sigmoid(self.color)

    def covariance(self):
        return covariance_2d(self.scale(), self.theta)

    def render(self, H, W, pixels=None, bg=None):
        dev, dt = self.means.device, self.means.dtype
        if pixels is None:
            pixels = pixel_grid(H, W, device=dev, dtype=dt)
        if bg is None:
            bg = torch.zeros(3, dtype=dt, device=dev)
        cov = self.covariance()
        G = evaluate_gaussian(self.means, cov, pixels) # [N, P]
        alpha = self.opacity().unsqueeze(-1) * G # [N, P]
        rgb, weights, T_final = alpha_composit(alpha, self.color(), bg)
        # During rendering, pixels are flattened into a list of coordinates
        return rgb.reshape(H, W, 3), weights, T_final.reshape(H, W) 

    @classmethod
    def initialize(cls, )

    def initialize(cls, n: int, H: int, W: int, target=None, mode: str = "random",
                   init_opacity: float = 0.5, knn_k: int = 1, generator=None):
        """2D adaptation for 3D Gaussian initialization."""
        params = initialize_gaussians_2d(n, H, W, target, mode, init_opacity,
                                         knn_k, generator)
        return cls(**params)