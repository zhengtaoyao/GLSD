"""
Manifold mathematics for hyperspherical latent space.

Implements SLERP interpolation, geodesic distance, exponential/logarithmic maps,
parallel transport, and Jacobi field curvature regularization on the unit
hypersphere S^{d-1}.

The key insight: reasoning latent states normalized to unit norm live on a
hypersphere. Geodesic (great-circle) interpolation preserves this structure,
whereas naive Euclidean interpolation collapses states toward the origin.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor


# --------------------------------------------------------------------------- #
# Projection helpers
# --------------------------------------------------------------------------- #

def project_to_sphere(x: Tensor, eps: float = 1e-8) -> Tensor:
    """Project vectors onto the unit hypersphere S^{d-1}.
    
    Args:
        x: Tensor of shape (..., d).
        eps: Small constant to avoid division by zero.
    
    Returns:
        Normalized tensor on the unit sphere.
    """
    return F.normalize(x, p=2, dim=-1, eps=eps)


def is_on_sphere(x: Tensor, atol: float = 1e-5) -> Tensor:
    """Check if vectors lie on the unit sphere (per-vector boolean mask)."""
    norms = x.norm(p=2, dim=-1)
    return (norms - 1.0).abs() < atol


# --------------------------------------------------------------------------- #
# Geodesic distance
# --------------------------------------------------------------------------- #

def geodesic_distance(x: Tensor, y: Tensor, eps: float = 1e-7) -> Tensor:
    """Geodesic (great-circle) distance on S^{d-1}.
    
    d(x, y) = arccos(clamp(<x, y>, -1+eps, 1-eps))
    
    Args:
        x, y: Unit vectors of shape (..., d).
    
    Returns:
        Scalar or batch of geodesic distances.
    """
    dot = (x * y).sum(dim=-1)
    dot = dot.clamp(-1.0 + eps, 1.0 - eps)
    return torch.acos(dot)


# --------------------------------------------------------------------------- #
# SLERP  (Spherical Linear intERPolation)
# --------------------------------------------------------------------------- #

def slerp(x: Tensor, y: Tensor, t: Tensor | float, eps: float = 1e-7) -> Tensor:
    """Spherical linear interpolation between x and y on S^{d-1}.
    
    slerp(x, y, t) = sin((1-t)θ)/sin(θ) · x  +  sin(tθ)/sin(θ) · y
    
    Falls back to linear interpolation when θ ≈ 0 (x ≈ y).
    
    Args:
        x, y: Unit vectors of shape (..., d).
        t: Interpolation parameter in [0, 1]. Scalar or broadcastable tensor.
        eps: Threshold below which we fall back to lerp.
    
    Returns:
        Interpolated unit vector(s) on S^{d-1}.
    """
    if isinstance(t, (int, float)):
        t = torch.tensor(t, dtype=x.dtype, device=x.device)
    
    # Ensure t has compatible shape  (..., 1) for broadcasting
    while t.dim() < x.dim():
        t = t.unsqueeze(-1)
    
    dot = (x * y).sum(dim=-1, keepdim=True).clamp(-1.0 + eps, 1.0 - eps)
    theta = torch.acos(dot)                      # (..., 1)
    sin_theta = torch.sin(theta)                  # (..., 1)
    
    # Fallback mask for nearly-coincident vectors
    small = (sin_theta.abs() < eps)
    
    # Safe computation
    safe_sin = torch.where(small, torch.ones_like(sin_theta), sin_theta)
    coeff_x = torch.sin((1.0 - t) * theta) / safe_sin
    coeff_y = torch.sin(t * theta) / safe_sin
    
    # Fallback to linear interpolation + renormalize
    result = torch.where(small, (1.0 - t) * x + t * y, coeff_x * x + coeff_y * y)
    return project_to_sphere(result)


# --------------------------------------------------------------------------- #
# Exponential and Logarithmic Maps
# --------------------------------------------------------------------------- #

def log_map(x: Tensor, y: Tensor, eps: float = 1e-7) -> Tensor:
    """Logarithmic map at x: tangent vector v such that exp_x(v) = y.
    
    log_x(y) = θ / sin(θ) · (y - cos(θ) · x)
    where θ = arccos(<x, y>).
    
    The result is a tangent vector at x (perpendicular to x).
    
    Args:
        x, y: Unit vectors of shape (..., d).
    
    Returns:
        Tangent vector v at x pointing toward y.
    """
    dot = (x * y).sum(dim=-1, keepdim=True).clamp(-1.0 + eps, 1.0 - eps)
    theta = torch.acos(dot)
    
    # Project y onto tangent space at x
    y_perp = y - dot * x
    y_perp_norm = y_perp.norm(p=2, dim=-1, keepdim=True).clamp(min=eps)
    
    # Scale by geodesic distance
    v = theta * y_perp / y_perp_norm
    
    # Handle degenerate case (x ≈ y)
    small = (theta.abs() < eps)
    v = torch.where(small, torch.zeros_like(v), v)
    return v


def exp_map(x: Tensor, v: Tensor, eps: float = 1e-7) -> Tensor:
    """Exponential map at x: move along tangent vector v on the sphere.
    
    exp_x(v) = cos(‖v‖) · x + sin(‖v‖) · v/‖v‖
    
    Args:
        x: Base point on S^{d-1}, shape (..., d).
        v: Tangent vector at x (perpendicular to x), shape (..., d).
    
    Returns:
        Point on the sphere reached by following the geodesic.
    """
    v_norm = v.norm(p=2, dim=-1, keepdim=True).clamp(min=eps)
    
    result = torch.cos(v_norm) * x + torch.sin(v_norm) * (v / v_norm)
    
    # Handle zero tangent vector
    small = (v_norm < eps)
    result = torch.where(small, x, result)
    return project_to_sphere(result)


# --------------------------------------------------------------------------- #
# Parallel Transport
# --------------------------------------------------------------------------- #

def parallel_transport(v: Tensor, x: Tensor, y: Tensor, eps: float = 1e-7) -> Tensor:
    """Parallel transport of tangent vector v from T_x S to T_y S.
    
    Uses the Schild's ladder approximation for the hypersphere, which
    for the sphere has a closed form:
    
    PT_{x→y}(v) = v - <log_x(y), v> / θ² · (log_x(y) + log_y(x))
    
    Args:
        v: Tangent vector at x, shape (..., d).
        x: Source point on S^{d-1}.
        y: Target point on S^{d-1}.
    
    Returns:
        Parallel-transported tangent vector at y.
    """
    log_xy = log_map(x, y, eps=eps)
    log_yx = log_map(y, x, eps=eps)
    theta_sq = (log_xy * log_xy).sum(dim=-1, keepdim=True).clamp(min=eps**2)
    
    inner = (log_xy * v).sum(dim=-1, keepdim=True)
    transported = v - (inner / theta_sq) * (log_xy + log_yx)
    
    # Project to ensure tangent to y
    transported = transported - (transported * y).sum(dim=-1, keepdim=True) * y
    return transported


# --------------------------------------------------------------------------- #
# Geodesic Flow Matching Utilities
# --------------------------------------------------------------------------- #

def geodesic_interpolation(x0: Tensor, x1: Tensor, t: Tensor | float) -> Tensor:
    """Geodesic interpolation for flow-matching on S^{d-1}.
    
    This is the manifold-respecting counterpart to linear interpolation
    x_t = (1-t)*x0 + t*x1 used in standard flow matching.
    
    Args:
        x0: Source point on the sphere (noise), shape (..., d).
        x1: Target point on the sphere (data), shape (..., d).
        t: Interpolation parameter in [0, 1].
    
    Returns:
        Point on the geodesic from x0 to x1 at time t.
    """
    return slerp(x0, x1, t)


def geodesic_velocity(x0: Tensor, x1: Tensor, t: Tensor | float,
                      eps: float = 1e-7) -> Tensor:
    """Velocity of the geodesic path at time t (tangent vector at x_t).
    
    For slerp(x0, x1, t), the velocity is:
    v_t = θ · [-cos((1-t)θ)·x0 + cos(tθ)·x1] / sin(θ)
    
    This is the regression target for geodesic flow matching.
    
    Args:
        x0: Source points on S^{d-1}, shape (..., d).
        x1: Target points on S^{d-1}, shape (..., d).
        t: Time parameter in [0, 1].
    
    Returns:
        Velocity tangent vector at x_t = slerp(x0, x1, t).
    """
    if isinstance(t, (int, float)):
        t = torch.tensor(t, dtype=x0.dtype, device=x0.device)
    while t.dim() < x0.dim():
        t = t.unsqueeze(-1)
    
    dot = (x0 * x1).sum(dim=-1, keepdim=True).clamp(-1.0 + eps, 1.0 - eps)
    theta = torch.acos(dot)
    sin_theta = torch.sin(theta).clamp(min=eps)
    
    # Derivatives of slerp coefficients
    # d/dt [sin((1-t)θ)/sin(θ)] = -θ·cos((1-t)θ)/sin(θ)
    # d/dt [sin(tθ)/sin(θ)]     =  θ·cos(tθ)/sin(θ)
    v = theta * (-torch.cos((1.0 - t) * theta) * x0 + torch.cos(t * theta) * x1) / sin_theta
    
    # Handle degenerate case  
    small = (sin_theta < eps)
    v = torch.where(small, x1 - x0, v)
    return v


def euclidean_velocity(x0: Tensor, x1: Tensor, t: Tensor | float) -> Tensor:
    """Velocity for standard Euclidean (linear) flow matching.
    
    For linear interpolation x_t = (1-t)*x0 + t*x1, velocity is constant:
    v = x1 - x0
    
    This is the baseline regression target.
    """
    return x1 - x0


# --------------------------------------------------------------------------- #
# Curvature / Jacobi Field Regularization
# --------------------------------------------------------------------------- #

def jacobi_field_deviation(x0: Tensor, x1: Tensor, t: Tensor | float,
                           perturbation: Optional[Tensor] = None,
                           eps: float = 1e-7) -> Tensor:
    """Compute Jacobi field deviation along geodesic as curvature measure.
    
    On S^{d-1} with constant sectional curvature K=1, the Jacobi equation
    gives a deviation measure |J(t)| = sin(θ·t)/sin(θ) · |J(0)| for
    perpendicular perturbations. Large deviations indicate geodesic instability.
    
    We compute a scalar curvature-stability measure for regularization:
    R = θ² · mean_t[ |sin(tθ)/sin(θ)|² ]
    
    High R → geodesic passes near the antipode where trajectories diverge.
    
    Args:
        x0: Source points on S^{d-1}, shape (B, d).
        x1: Target points on S^{d-1}, shape (B, d).
        t: Time parameter or batch of times.
        perturbation: Optional perturbation direction.
    
    Returns:
        Scalar curvature-stability penalty per sample, shape (B,).
    """
    dot = (x0 * x1).sum(dim=-1).clamp(-1.0 + eps, 1.0 - eps)
    theta = torch.acos(dot)                       # (B,)
    
    if isinstance(t, (int, float)):
        t = torch.tensor(t, dtype=x0.dtype, device=x0.device)
    
    sin_theta = torch.sin(theta).clamp(min=eps)
    
    # Jacobi magnification factor
    jacobi_mag = torch.sin(t * theta) / sin_theta
    
    # Curvature penalty: θ² × |J(t)/J(0)|²
    penalty = theta ** 2 * jacobi_mag ** 2
    return penalty


def curvature_regularizer(x0: Tensor, x1: Tensor, n_samples: int = 8,
                          eps: float = 1e-7) -> Tensor:
    """Monte-Carlo curvature regularization over random time samples.
    
    Penalizes geodesic pairs whose Jacobi fields are large (near-antipodal
    source-target pairs), encouraging the drafter to avoid proposing
    latent blocks far from the current state in spherical distance.
    
    Loss_curv = E_t[ θ² · sin²(tθ) / sin²(θ) ]
    
    Args:
        x0: Source latent states on S^{d-1}, shape (B, d).
        x1: Target latent states on S^{d-1}, shape (B, d).
        n_samples: Number of MC time samples.
    
    Returns:
        Mean curvature penalty (scalar).
    """
    B = x0.shape[0]
    device = x0.device
    
    # Sample random times in (0, 1)
    t_samples = torch.rand(n_samples, device=device)
    
    penalties = []
    for t in t_samples:
        p = jacobi_field_deviation(x0, x1, t, eps=eps)   # (B,)
        penalties.append(p)
    
    penalties = torch.stack(penalties, dim=0)   # (n_samples, B)
    return penalties.mean()


# --------------------------------------------------------------------------- #
# Uniform sampling on S^{d-1}
# --------------------------------------------------------------------------- #

def sample_uniform_sphere(shape: tuple[int, ...], dim: int,
                          device: torch.device | str = "cpu",
                          dtype: torch.dtype = torch.float32) -> Tensor:
    """Sample points uniformly on S^{d-1}.
    
    Uses the standard trick: sample from N(0, I_d), then normalize.
    
    Args:
        shape: Batch shape, e.g. (B,).
        dim: Ambient dimension d.
        device: Torch device.
        dtype: Torch dtype.
    
    Returns:
        Tensor of shape (*shape, dim) on the unit sphere.
    """
    x = torch.randn(*shape, dim, device=device, dtype=dtype)
    return project_to_sphere(x)


def sample_von_mises_fisher(mu: Tensor, kappa: float,
                            n_samples: int = 1) -> Tensor:
    """Sample from the von Mises-Fisher distribution on S^{d-1}.
    
    Uses rejection sampling. For the drafter noise process:
    instead of uniform noise, we can start from a vMF concentrated
    around the current state for warm-start speculation.
    
    Args:
        mu: Mean direction, shape (d,) or (B, d).
        kappa: Concentration parameter (>0). Higher = more concentrated.
        n_samples: Number of samples per mean direction.
    
    Returns:
        Samples of shape (n_samples, *mu.shape[:-1], d) on the sphere.
    """
    if mu.dim() == 1:
        mu = mu.unsqueeze(0)
    
    B, d = mu.shape
    device, dtype = mu.device, mu.dtype
    
    # Householder reflection to align e_d with mu
    # For simplicity, we use rejection sampling in the tangent space
    samples = []
    for _ in range(n_samples):
        # Sample in tangent space at mu with vMF-like concentration
        # Then map via exp_map
        v = torch.randn(B, d, device=device, dtype=dtype)
        # Project out the mu component to get tangent vector
        v = v - (v * mu).sum(dim=-1, keepdim=True) * mu
        # Scale by 1/sqrt(kappa) for concentration control
        v = v / math.sqrt(max(kappa, 1e-8))
        sample = exp_map(mu, v)
        samples.append(sample)
    
    return torch.stack(samples, dim=0)   # (n_samples, B, d)
