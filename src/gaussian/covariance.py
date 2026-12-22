"""
Covariance matrix for 2D Gaussians.
sigma = RSS'R'
Optimization of the covariance matrix is done by optimizing scale and theta, where scale is the log of the standard deviation and theta is the rotation angle.
"""
import torch

def rotation_2d(theta: torch.Tensor) -> torch.Tensor:
    """
    Returns a 2D rotation matrix for the given angle theta.
    Args:
        theta (torch.Tensor): The rotation angle in radians.
    Returns:
        torch.Tensor: A 2x2 rotation matrix. [N, 2, 2] 
    """
    cos = torch.cos(theta)
    sin = torch.sin(theta)
    return torch.stack([torch.stack([cos, -sin], dim=-1), 
                        torch.stack([sin, cos], dim=-1)], dim=-2)

def covariance_2d(scale: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """
    Computes the covariance matrix for a 2D Gaussian given scale and theta.
    scale [N, 2]
    """
    R = rotation_2d(theta)
    # R @ diag(s) scales the COLUMNS of R, so scale must broadcast along the last
    # dimension: [N, 1, 2]. (scale.unsqueeze(-1) = [N, 2, 1] scaled the rows,
    RS = R * scale.unsqueeze(-2)  # [N, 2, 2]
    return RS @ RS.transpose(-1, -2)  # [N, 2, 2]

def covariance_2d_inv(cov: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Computes the inverse of the covariance matrix for a 2D Gaussian.
    cov [N, 2, 2]
    """
    a, b, c = cov[:, 0, 0], cov[:, 0, 1], cov[:, 1, 1] # symmetric matrix
    det = a * c - b * b # [N]
    det = torch.clamp(det, min=eps)
    conic = torch.stack([torch.stack([c, -b], dim=-1), torch.stack([-b, a], dim=-1)], dim=-2)
    return conic / det.unsqueeze(-1).unsqueeze(-1) # [N, 2, 2]