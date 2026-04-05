"""
Flow matching training and inference for the latent drafter.

Implements:
1. Geodesic flow matching on S^{d-1} (proposed method)
2. Euclidean flow matching baseline
3. Training loop integration with curvature regularization
4. ODE-based inference (sampling) with configurable solvers

The training objective is:
    L_FM = E_{t, x_0~q_noise, x_1~q_data} [ ||v_θ(x_t, t, c) - v_target(x_0, x_1, t)||² ]

where:
- Geodesic: x_t = slerp(x_0, x_1, t), v_target = d/dt[slerp]
- Euclidean: x_t = (1-t)x_0 + t·x_1, v_target = x_1 - x_0
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.drafter.dit import LatentDiTDrafter, DiTConfig
from src.drafter.geodesic import (
    InterpolationType,
    compute_flow_target,
    flow_matching_loss,
    project_to_tangent,
    geodesic_flow_step,
    euclidean_flow_step,
    ode_solve_on_sphere,
    compute_curvature_loss,
    sample_noise_on_sphere,
)
from src.drafter.scheduler import sample_timesteps, ScheduleType, NoiseSchedule
from src.utils.manifold import project_to_sphere, sample_uniform_sphere


@dataclass
class FlowMatchingConfig:
    """Configuration for flow matching training."""
    interpolation: str = "geodesic"           # "geodesic" or "euclidean"
    time_schedule: str = "logit_normal"        # Time sampling schedule
    n_ode_steps: int = 50                      # ODE solver steps at inference
    curvature_reg_weight: float = 0.01         # Jacobi field regularization weight
    curvature_reg_samples: int = 8             # MC samples for curvature reg
    use_curvature_reg: bool = True             # Whether to use curvature reg
    velocity_clamp: float = 10.0               # Clamp velocity magnitude
    noise_schedule: str = "linear"             # Noise schedule type


class FlowMatchingDrafter(nn.Module):
    """Flow matching wrapper around the DiT drafter.
    
    Handles:
    - Constructing training targets (interpolation + velocity)
    - Computing the training loss
    - ODE-based inference to generate new latent blocks
    
    Args:
        dit: The DiT drafter backbone.
        config: Flow matching configuration.
    """
    
    def __init__(self, dit: LatentDiTDrafter, config: FlowMatchingConfig):
        super().__init__()
        self.dit = dit
        self.config = config
        self.interpolation = InterpolationType(config.interpolation)
        self.time_schedule = ScheduleType(config.time_schedule)
        self.noise_schedule = NoiseSchedule(config.noise_schedule)
    
    def compute_training_loss(
        self,
        target_latents: Tensor,
        context_latents: Optional[Tensor] = None,
        context_mask: Optional[Tensor] = None,
    ) -> dict[str, Tensor]:
        """Compute flow matching training loss.
        
        Args:
            target_latents: Ground truth latent blocks on S^{d-1}.
                Shape (B, latent_dim) or (B, K, latent_dim).
            context_latents: Conditioning context latents.
                Shape (B, M, latent_dim).
            context_mask: Context padding mask.
        
        Returns:
            Dictionary with loss components.
        """
        single_block = (target_latents.dim() == 2)
        if single_block:
            target_latents = target_latents.unsqueeze(1)
        
        B, K, D = target_latents.shape
        device = target_latents.device
        
        # Sample noise on the sphere
        x0 = sample_noise_on_sphere((B, K), D, device, target_latents.dtype)
        x1 = target_latents   # (B, K, D) - data
        
        # Sample timesteps
        t = sample_timesteps(B, self.time_schedule, device, target_latents.dtype)
        
        # Compute interpolated points and velocity targets per block
        x_t_list, v_target_list = [], []
        for k in range(K):
            x_t_k, v_t_k = compute_flow_target(x0[:, k], x1[:, k], t, self.interpolation)
            x_t_list.append(x_t_k)
            v_target_list.append(v_t_k)
        
        x_t = torch.stack(x_t_list, dim=1)           # (B, K, D)
        v_target = torch.stack(v_target_list, dim=1)  # (B, K, D)
        
        # Predict velocity with DiT
        v_pred = self.dit(x_t, t, context_latents, context_mask)   # (B, K, D)
        
        # Clamp predictions for stability
        v_pred = v_pred.clamp(-self.config.velocity_clamp, self.config.velocity_clamp)
        
        # Flow matching loss
        losses = {}
        
        if self.interpolation == InterpolationType.GEODESIC:
            # Project to tangent space for proper manifold loss
            x_t_flat = x_t.reshape(B * K, D)
            v_pred_flat = v_pred.reshape(B * K, D)
            v_target_flat = v_target.reshape(B * K, D)
            
            v_pred_tang = project_to_tangent(v_pred_flat, x_t_flat)
            v_target_tang = project_to_tangent(v_target_flat, x_t_flat)
            
            losses["fm"] = F.mse_loss(v_pred_tang, v_target_tang)
        else:
            losses["fm"] = F.mse_loss(v_pred, v_target)
        
        # Curvature regularization (geodesic mode only)
        if (self.config.use_curvature_reg 
            and self.interpolation == InterpolationType.GEODESIC):
            x0_flat = x0.reshape(B * K, D)
            x1_flat = x1.reshape(B * K, D)
            losses["curvature"] = compute_curvature_loss(
                x0_flat, x1_flat,
                n_mc_samples=self.config.curvature_reg_samples,
                weight=self.config.curvature_reg_weight,
            )
        else:
            losses["curvature"] = torch.tensor(0.0, device=device)
        
        losses["total"] = losses["fm"] + losses["curvature"]
        
        return losses
    
    @torch.no_grad()
    def generate(
        self,
        context_latents: Optional[Tensor] = None,
        context_mask: Optional[Tensor] = None,
        num_blocks: Optional[int] = None,
        n_ode_steps: Optional[int] = None,
        batch_size: int = 1,
    ) -> Tensor:
        """Generate new latent blocks via ODE integration.
        
        Starting from noise on S^{d-1}, integrates the learned velocity
        field v_θ from t=0 to t=1 to produce clean latent blocks.
        
        Args:
            context_latents: Conditioning context, (B, M, latent_dim).
            context_mask: Context mask, (B, M).
            num_blocks: Number of blocks to generate (default: config value).
            n_ode_steps: ODE solver steps (default: config value).
            batch_size: Batch size if no context provided.
        
        Returns:
            Generated latent blocks on S^{d-1}, (B, K, latent_dim).
        """
        was_training = self.dit.training
        self.dit.eval()
        
        K = num_blocks or self.dit.config.num_predict_blocks
        D = self.dit.config.latent_dim
        steps = n_ode_steps or self.config.n_ode_steps
        
        if context_latents is not None:
            B = context_latents.shape[0]
            device = context_latents.device
            dtype = context_latents.dtype
        else:
            B = batch_size
            device = next(self.dit.parameters()).device
            dtype = next(self.dit.parameters()).dtype
        
        # Sample initial noise on the sphere
        x_t = sample_noise_on_sphere((B, K), D, device, dtype)
        
        # ODE integration from t=0 to t=1
        dt = 1.0 / steps
        
        for i in range(steps):
            t_val = i / steps
            t = torch.full((B,), t_val, device=device, dtype=dtype)
            
            # Predict velocity
            v = self.dit(x_t, t, context_latents, context_mask)
            
            if self.interpolation == InterpolationType.GEODESIC:
                # Midpoint method with geodesic steps
                x_mid = torch.stack([
                    geodesic_flow_step(x_t[:, k], project_to_tangent(v[:, k], x_t[:, k]), dt / 2)
                    for k in range(K)
                ], dim=1)
                
                t_mid = torch.full((B,), t_val + dt / 2, device=device, dtype=dtype)
                v_mid = self.dit(x_mid, t_mid, context_latents, context_mask)
                
                x_t = torch.stack([
                    geodesic_flow_step(x_t[:, k], project_to_tangent(v_mid[:, k], x_t[:, k]), dt)
                    for k in range(K)
                ], dim=1)
            else:
                # Midpoint method with Euclidean steps
                x_mid = x_t + (dt / 2) * v
                t_mid = torch.full((B,), t_val + dt / 2, device=device, dtype=dtype)
                v_mid = self.dit(x_mid, t_mid, context_latents, context_mask)
                x_t = x_t + dt * v_mid
                x_t = project_to_sphere(x_t.reshape(B * K, D)).reshape(B, K, D)
        
        result = project_to_sphere(x_t.reshape(B * K, D)).reshape(B, K, D)
        if was_training:
            self.dit.train()
        return result


def create_flow_matching_drafter(
    drafter_size: str = "base",
    latent_dim: int = 256,
    num_predict_blocks: int = 4,
    interpolation: str = "geodesic",
    use_curvature_reg: bool = True,
) -> FlowMatchingDrafter:
    """Factory to create a complete flow matching drafter.
    
    Args:
        drafter_size: "small", "base", or "large".
        latent_dim: Latent space dimension.
        num_predict_blocks: Blocks to predict in parallel.
        interpolation: "geodesic" or "euclidean".
        use_curvature_reg: Whether to use Jacobi regularization.
    
    Returns:
        FlowMatchingDrafter ready for training/inference.
    """
    from src.drafter.dit import create_drafter
    
    dit = create_drafter(drafter_size, latent_dim, num_predict_blocks)
    
    fm_config = FlowMatchingConfig(
        interpolation=interpolation,
        use_curvature_reg=use_curvature_reg and (interpolation == "geodesic"),
    )
    
    return FlowMatchingDrafter(dit, fm_config)
