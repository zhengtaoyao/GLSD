"""
Loss functions for the latent reasoning codec.

Includes reconstruction losses (cross-entropy, label-smoothed),
KL divergence for the vMF-VAE, and auxiliary losses for training stability.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def reconstruction_loss(
    logits: Tensor,
    target: Tensor,
    pad_token_id: int = 0,
    label_smoothing: float = 0.0,
) -> Tensor:
    """Cross-entropy reconstruction loss with optional label smoothing.
    
    Args:
        logits: (B, T, V) predicted token logits.
        target: (B, T) ground truth token IDs.
        pad_token_id: Token ID to ignore in loss computation.
        label_smoothing: Label smoothing factor.
    
    Returns:
        Scalar reconstruction loss.
    """
    B, T, V = logits.shape
    loss = F.cross_entropy(
        logits.reshape(B * T, V),
        target.reshape(B * T),
        ignore_index=pad_token_id,
        label_smoothing=label_smoothing,
        reduction="mean",
    )
    return loss


def vmf_kl_divergence(kappa: Tensor, latent_dim: int) -> Tensor:
    """KL divergence between vMF(μ, κ) and uniform prior on S^{d-1}.
    
    Uses the Bessel function ratio approximation for numerical stability.
    
    Args:
        kappa: (B,) or (B, 1) concentration parameters.
        latent_dim: Dimension d of the latent space.
    
    Returns:
        Mean KL divergence (scalar).
    """
    if kappa.dim() > 1:
        kappa = kappa.squeeze(-1)
    
    d = latent_dim
    half_d = d / 2.0
    
    # Approximation: KL ≈ κ · A_d(κ) + C_d(κ)
    # where A_d(κ) = I_{d/2}(κ) / I_{d/2-1}(κ) is the mean resultant length
    # For large d, A_d(κ) ≈ κ / (κ + d - 1)
    A_d = kappa / (kappa + d - 1.0)
    
    # KL ≈ κ·A_d + (d/2 - 1)·log(κ) - log(I_{d/2-1}(κ)) + const
    # Simplified: κ·A_d - (d-1)/2·log(1 - A_d²) (for moderate kappa)
    kl = kappa * A_d - 0.5 * (d - 1) * torch.log1p(-A_d ** 2 + 1e-10)
    
    return kl.mean().clamp(min=0.0)


def commitment_loss(z: Tensor, z_target: Tensor) -> Tensor:
    """Commitment loss to keep encoder output close to codebook (for VQ variants).
    
    Args:
        z: Encoder output, (B, d).
        z_target: Target (e.g., nearest codebook entry), (B, d).
    
    Returns:
        Mean squared distance.
    """
    return F.mse_loss(z, z_target.detach())


def latent_smoothness_loss(z_sequence: Tensor) -> Tensor:
    """Encourage smooth transitions between consecutive latent blocks.
    
    Penalizes large geodesic jumps between adjacent latent blocks
    in a reasoning trace, which aids drafter prediction.
    
    Args:
        z_sequence: (B, N, d) latent block sequence on S^{d-1}.
    
    Returns:
        Mean geodesic distance between consecutive blocks.
    """
    if z_sequence.shape[1] < 2:
        return torch.tensor(0.0, device=z_sequence.device)
    
    z_prev = z_sequence[:, :-1]   # (B, N-1, d)
    z_next = z_sequence[:, 1:]    # (B, N-1, d)
    
    # Geodesic distance
    dot = (z_prev * z_next).sum(dim=-1).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    dist = torch.acos(dot)        # (B, N-1)
    
    return dist.mean()


def codec_loss(
    logits: Tensor,
    target: Tensor,
    kappa: Optional[Tensor] = None,
    z_sequence: Optional[Tensor] = None,
    latent_dim: int = 256,
    pad_token_id: int = 0,
    label_smoothing: float = 0.0,
    kl_weight: float = 0.01,
    smoothness_weight: float = 0.001,
) -> dict[str, Tensor]:
    """Combined codec training loss.
    
    Args:
        logits: (B, T, V) reconstructed token logits.
        target: (B, T) ground truth token IDs.
        kappa: Optional vMF concentration for KL.
        z_sequence: Optional latent sequence for smoothness regularization.
        latent_dim: Latent space dimension.
        pad_token_id: Padding token ID.
        label_smoothing: Label smoothing for cross-entropy.
        kl_weight: Weight for KL divergence term.
        smoothness_weight: Weight for latent smoothness.
    
    Returns:
        Dictionary of loss components and total loss.
    """
    losses = {}
    
    # Reconstruction loss
    losses["recon"] = reconstruction_loss(logits, target, pad_token_id, label_smoothing)
    
    # KL divergence (VAE mode)
    if kappa is not None:
        losses["kl"] = vmf_kl_divergence(kappa, latent_dim)
    else:
        losses["kl"] = torch.tensor(0.0, device=logits.device)
    
    # Latent smoothness
    if z_sequence is not None:
        losses["smoothness"] = latent_smoothness_loss(z_sequence)
    else:
        losses["smoothness"] = torch.tensor(0.0, device=logits.device)
    
    # Total
    losses["total"] = (
        losses["recon"]
        + kl_weight * losses["kl"]
        + smoothness_weight * losses["smoothness"]
    )
    
    return losses
