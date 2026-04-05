"""
Geodesic utilities for flow matching on the unit hypersphere.

Provides:
- SLERP-based geodesic interpolation for flow matching
- Geodesic velocity fields (regression targets)
- Jacobi field curvature regularization
- Sphere-projected noise schedules
- Tangent-space vector field operations

This module implements the core mathematical contribution: replacing
Euclidean linear interpolation x_t = (1-t)x_0 + t·x_1 with geodesic
(great-circle) interpolation on S^{d-1}, which preserves the norm of
latent reasoning states and avoids the midpoint-collapse artifact.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from src.utils.manifold import (
    project_to_sphere,
    slerp,
    geodesic_distance,
    log_map,
    exp_map,
    geodesic_velocity,
    euclidean_velocity,
    curvature_regularizer,
    sample_uniform_sphere,
)


class InterpolationType(Enum):
    """Interpolation type for flow matching."""
    EUCLIDEAN = "euclidean"
    GEODESIC = "geodesic"


def sample_noise_on_sphere(shape: tuple[int, ...], dim: int,
                           device: torch.device, dtype: torch.dtype = torch.float32) -> Tensor:
    """Sample noise points uniformly on S^{d-1} for flow matching source distribution."""
    return sample_uniform_sphere(shape, dim, device, dtype)


def compute_flow_target(
    x0: Tensor,
    x1: Tensor,
    t: Tensor,
    interpolation: InterpolationType = InterpolationType.GEODESIC,
) -> tuple[Tensor, Tensor]:
    """Compute interpolated point and velocity target for flow matching.
    
    This is the core training target computation. Given:
    - x0: noise samples (source distribution on S^{d-1})
    - x1: data samples (target latent blocks on S^{d-1})
    - t: interpolation time in [0, 1]
    
    Returns:
    - x_t: interpolated point at time t
    - v_t: velocity at x_t (the regression target for the drafter)
    
    For GEODESIC mode:
        x_t = slerp(x0, x1, t)
        v_t = d/dt[slerp(x0, x1, t)]  (tangent vector at x_t)
    
    For EUCLIDEAN mode:
        x_t = (1-t)*x0 + t*x1
        v_t = x1 - x0  (constant velocity field)
    
    Args:
        x0: Source points on S^{d-1}, shape (B, d).
        x1: Target points on S^{d-1}, shape (B, d).
        t: Time parameter, shape (B,) or scalar.
        interpolation: Type of interpolation.
    
    Returns:
        (x_t, v_t) tuple.
    """
    if interpolation == InterpolationType.GEODESIC:
        x_t = slerp(x0, x1, t)
        v_t = geodesic_velocity(x0, x1, t)
    else:
        # Euclidean baseline
        if isinstance(t, (int, float)):
            t_expand = torch.tensor(t, dtype=x0.dtype, device=x0.device)
        else:
            t_expand = t
        while t_expand.dim() < x0.dim():
            t_expand = t_expand.unsqueeze(-1)
        
        x_t = (1.0 - t_expand) * x0 + t_expand * x1
        v_t = euclidean_velocity(x0, x1, t)
        
        # Project x_t back to sphere so training matches inference
        # (inference does project_to_sphere after each ODE step)
        x_t = project_to_sphere(x_t)
    
    return x_t, v_t


def flow_matching_loss(
    predicted_velocity: Tensor,
    target_velocity: Tensor,
    interpolation: InterpolationType = InterpolationType.GEODESIC,
    x_t: Optional[Tensor] = None,
) -> Tensor:
    """Compute flow matching loss.
    
    For geodesic flow matching, we use the tangent-space MSE at x_t:
    L = ||v_pred - v_target||² 
    
    For proper manifold loss, we should measure distance in the tangent
    space at x_t, but for S^{d-1} the ambient MSE is equivalent up to
    a constant when both vectors are tangent to the sphere at x_t.
    
    Args:
        predicted_velocity: Model output, shape (B, d).
        target_velocity: Regression target, shape (B, d).
        interpolation: Interpolation type (for future manifold-aware variants).
        x_t: Current point on sphere (for tangent projection).
    
    Returns:
        Mean flow matching loss (scalar).
    """
    if interpolation == InterpolationType.GEODESIC and x_t is not None:
        # Project both velocities to tangent space at x_t for clean comparison
        predicted_velocity = project_to_tangent(predicted_velocity, x_t)
        target_velocity = project_to_tangent(target_velocity, x_t)
    
    loss = F.mse_loss(predicted_velocity, target_velocity, reduction="mean")
    return loss


def project_to_tangent(v: Tensor, x: Tensor) -> Tensor:
    """Project vector v onto the tangent space at x on S^{d-1}.
    
    T_x S^{d-1} = {v : <v, x> = 0}
    π_x(v) = v - <v, x> · x
    
    Args:
        v: Vectors to project, shape (..., d).
        x: Base point on S^{d-1}, shape (..., d).
    
    Returns:
        Tangent vectors at x.
    """
    return v - (v * x).sum(dim=-1, keepdim=True) * x


def geodesic_flow_step(
    x_t: Tensor,
    velocity: Tensor,
    dt: float,
) -> Tensor:
    """Take one geodesic flow step: move from x_t in direction velocity by dt.
    
    Uses the exponential map: x_{t+dt} = exp_{x_t}(dt · v_t)
    
    Args:
        x_t: Current point on S^{d-1}, shape (B, d).
        velocity: Tangent vector at x_t, shape (B, d).
        dt: Step size.
    
    Returns:
        Updated point on S^{d-1}.
    """
    # Project velocity to tangent space (safety)
    v_tangent = project_to_tangent(velocity, x_t)
    return exp_map(x_t, dt * v_tangent)


def euclidean_flow_step(
    x_t: Tensor,
    velocity: Tensor,
    dt: float,
    project: bool = True,
) -> Tensor:
    """Take one Euclidean flow step with optional sphere projection.
    
    x_{t+dt} = normalize(x_t + dt · v_t)
    
    Args:
        x_t: Current point, shape (B, d).
        velocity: Velocity vector, shape (B, d).
        dt: Step size.
        project: Whether to project back to sphere.
    
    Returns:
        Updated point (on sphere if project=True).
    """
    x_new = x_t + dt * velocity
    if project:
        x_new = project_to_sphere(x_new)
    return x_new


def ode_solve_on_sphere(
    x0: Tensor,
    velocity_fn,
    n_steps: int = 50,
    interpolation: InterpolationType = InterpolationType.GEODESIC,
) -> Tensor:
    """Solve the flow ODE on S^{d-1} from time 0 to time 1.
    
    Integrates dx/dt = v_θ(x_t, t) from t=0 to t=1 using midpoint method.
    
    Args:
        x0: Starting points (noise), shape (B, d).
        velocity_fn: callable(x_t, t) -> v_t.
        n_steps: Number of ODE solver steps.
        interpolation: Controls whether to use exp_map or Euler steps.
    
    Returns:
        x_1: Final points (generated data), shape (B, d).
    """
    dt = 1.0 / n_steps
    x_t = x0
    
    for i in range(n_steps):
        t = i / n_steps
        t_tensor = torch.tensor(t, dtype=x0.dtype, device=x0.device)
        
        # Midpoint method for better accuracy
        v_t = velocity_fn(x_t, t_tensor)
        
        if interpolation == InterpolationType.GEODESIC:
            # Half step
            x_mid = geodesic_flow_step(x_t, v_t, dt / 2)
            t_mid = torch.tensor(t + dt / 2, dtype=x0.dtype, device=x0.device)
            v_mid = velocity_fn(x_mid, t_mid)
            # Full step with midpoint velocity
            x_t = geodesic_flow_step(x_t, v_mid, dt)
        else:
            x_mid = euclidean_flow_step(x_t, v_t, dt / 2)
            t_mid = torch.tensor(t + dt / 2, dtype=x0.dtype, device=x0.device)
            v_mid = velocity_fn(x_mid, t_mid)
            x_t = euclidean_flow_step(x_t, v_mid, dt)
    
    return project_to_sphere(x_t)


def compute_curvature_loss(
    x0: Tensor,
    x1: Tensor,
    n_mc_samples: int = 8,
    weight: float = 0.01,
) -> Tensor:
    """Compute Jacobi field curvature regularization loss.
    
    Penalizes near-antipodal source-target pairs that lead to unstable
    geodesics with large Jacobi field deviations.
    
    Args:
        x0: Source points on S^{d-1}, shape (B, d).
        x1: Target points on S^{d-1}, shape (B, d).
        n_mc_samples: Monte Carlo time samples.
        weight: Loss weight.
    
    Returns:
        Weighted curvature penalty (scalar).
    """
    return weight * curvature_regularizer(x0, x1, n_samples=n_mc_samples)
