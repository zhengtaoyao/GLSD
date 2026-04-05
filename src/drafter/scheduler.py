"""
Noise and flow schedules for the latent drafter.

Provides time-scheduling strategies for flow matching:
- Linear schedule (standard)
- Cosine schedule (slower near endpoints for quality)
- Sigmoid schedule (sharp transition)
- Logit-normal sampling (better coverage of middle timesteps)
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Optional

import torch
from torch import Tensor


class ScheduleType(Enum):
    """Time sampling schedule for flow matching training."""
    UNIFORM = "uniform"
    LOGIT_NORMAL = "logit_normal"
    COSINE = "cosine"
    BETA = "beta"


def sample_timesteps(
    batch_size: int,
    schedule: ScheduleType = ScheduleType.UNIFORM,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    **kwargs,
) -> Tensor:
    """Sample training timesteps according to the given schedule.
    
    Args:
        batch_size: Number of timesteps to sample.
        schedule: Scheduling strategy.
        device: Torch device.
        dtype: Torch dtype.
        **kwargs: Schedule-specific parameters.
    
    Returns:
        Timesteps in [0, 1], shape (batch_size,).
    """
    if schedule == ScheduleType.UNIFORM:
        return torch.rand(batch_size, device=device, dtype=dtype)
    
    elif schedule == ScheduleType.LOGIT_NORMAL:
        # Logit-normal: sample z ~ N(μ, σ²), then t = sigmoid(z)
        # Concentrates samples near t=0.5, away from endpoints
        mu = kwargs.get("mu", 0.0)
        sigma = kwargs.get("sigma", 1.0)
        z = torch.randn(batch_size, device=device, dtype=dtype) * sigma + mu
        return torch.sigmoid(z)
    
    elif schedule == ScheduleType.COSINE:
        # Cosine schedule: t = 0.5 * (1 - cos(πu)) for u ~ Uniform(0,1)
        u = torch.rand(batch_size, device=device, dtype=dtype)
        return 0.5 * (1.0 - torch.cos(math.pi * u))
    
    elif schedule == ScheduleType.BETA:
        # Beta distribution: concentrates near endpoints for better
        # learning of noise injection/removal
        alpha = kwargs.get("alpha", 2.0)
        beta_param = kwargs.get("beta", 2.0)
        # Use torch's built-in beta sampling
        dist = torch.distributions.Beta(alpha, beta_param)
        return dist.sample((batch_size,)).to(device=device, dtype=dtype)
    
    else:
        return torch.rand(batch_size, device=device, dtype=dtype)


class NoiseSchedule:
    """Noise schedule for the flow-matching process.
    
    Defines how noise level σ(t) varies with time t ∈ [0, 1].
    At t=0: fully noisy (σ=1).
    At t=1: fully clean (σ=0).
    
    For geodesic flow matching, the noise schedule controls how
    we interpolate between the noise distribution and the data
    distribution on the sphere.
    """
    
    def __init__(
        self,
        schedule_type: str = "linear",
        s_min: float = 0.0,
        s_max: float = 1.0,
    ):
        self.schedule_type = schedule_type
        self.s_min = s_min
        self.s_max = s_max
    
    def sigma(self, t: Tensor) -> Tensor:
        """Noise level at time t.
        
        Args:
            t: Time in [0, 1].
        
        Returns:
            Noise level σ(t).
        """
        if self.schedule_type == "linear":
            return self.s_max * (1.0 - t) + self.s_min * t
        elif self.schedule_type == "cosine":
            return self.s_max * torch.cos(0.5 * math.pi * t) + self.s_min
        elif self.schedule_type == "quadratic":
            return self.s_max * (1.0 - t) ** 2 + self.s_min
        else:
            return 1.0 - t
    
    def dsigma_dt(self, t: Tensor) -> Tensor:
        """Derivative of noise level w.r.t. time.
        
        Args:
            t: Time in [0, 1].
        
        Returns:
            dσ/dt at time t.
        """
        if self.schedule_type == "linear":
            return torch.full_like(t, self.s_min - self.s_max)
        elif self.schedule_type == "cosine":
            return -self.s_max * 0.5 * math.pi * torch.sin(0.5 * math.pi * t)
        elif self.schedule_type == "quadratic":
            return -2.0 * self.s_max * (1.0 - t)
        else:
            return torch.full_like(t, -1.0)
    
    def snr(self, t: Tensor) -> Tensor:
        """Signal-to-noise ratio at time t.
        
        SNR(t) = (1 - σ(t))² / σ(t)²
        """
        s = self.sigma(t).clamp(min=1e-8)
        signal = (1.0 - s)
        return (signal / s) ** 2
