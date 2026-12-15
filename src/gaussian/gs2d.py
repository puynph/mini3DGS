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
        return torch.sigmoid(self.opacity)

    def color(self):
        return torch.sigmoid(self.color)

    def covariance(self):
        return covariance_2d(self.scale(), self.theta)