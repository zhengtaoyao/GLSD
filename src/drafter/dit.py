"""
Diffusion Transformer (DiT) drafter for latent speculative decoding.

A lightweight (~100-300M parameter) transformer that predicts future latent
reasoning blocks conditioned on the prompt state and accepted latent history.
The model outputs a velocity field v_θ(x_t, t, c) for flow matching,
where x_t lives on S^{d-1} and c is the conditioning context.

Architecture:
    - Adaptive layer norm (adaLN) conditioning on timestep t
    - Cross-attention to prompt/history latent context
    - Sinusoidal + learnable timestep embeddings
    - Optional multi-block parallel prediction head
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from einops import rearrange, repeat


@dataclass
class DiTConfig:
    """Configuration for the DiT drafter model."""
    latent_dim: int = 256           # Dimension of latent vectors on S^{d-1}
    d_model: int = 768              # Transformer hidden dimension
    n_heads: int = 12               # Number of attention heads
    n_layers: int = 12              # Number of transformer blocks
    d_ff: int = 3072                # Feed-forward hidden dim
    dropout: float = 0.1            # Dropout rate
    max_context_blocks: int = 64    # Maximum context blocks
    num_predict_blocks: int = 4     # How many future blocks to predict in parallel
    time_embed_dim: int = 256       # Timestep embedding dimension
    use_adaln: bool = True          # Use adaptive layer norm
    use_cross_attn: bool = True     # Cross-attend to context
    
    @property
    def num_params_approx(self) -> int:
        """Approximate parameter count."""
        # Rough estimate
        attn_params = 4 * self.d_model ** 2 * self.n_layers
        ff_params = 2 * self.d_model * self.d_ff * self.n_layers
        embed_params = self.latent_dim * self.d_model * 2
        return attn_params + ff_params + embed_params


class SinusoidalTimestepEmbedding(nn.Module):
    """Sinusoidal timestep embedding (as in Transformer / DDPM)."""
    
    def __init__(self, dim: int, max_period: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_period = max_period
    
    def forward(self, t: Tensor) -> Tensor:
        """
        Args:
            t: Timestep values, shape (...,).
        
        Returns:
            Embeddings, shape (..., dim).
        """
        half_dim = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half_dim, device=t.device, dtype=t.dtype)
            / half_dim
        )
        # Reshape for broadcasting
        while freqs.dim() < t.dim() + 1:
            freqs = freqs.unsqueeze(0)
        
        args = t.unsqueeze(-1) * freqs
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class TimestepEmbedder(nn.Module):
    """Timestep embedder: sinusoidal + MLP projection."""
    
    def __init__(self, time_embed_dim: int, d_model: int):
        super().__init__()
        self.sinusoidal = SinusoidalTimestepEmbedding(time_embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(time_embed_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
    
    def forward(self, t: Tensor) -> Tensor:
        return self.mlp(self.sinusoidal(t))


class AdaLNModulation(nn.Module):
    """Adaptive Layer Normalization modulation (as in DiT).
    
    Produces scale (γ) and shift (β) parameters from conditioning signal.
    """
    
    def __init__(self, d_model: int, n_modulations: int = 6):
        super().__init__()
        self.n_modulations = n_modulations
        self.proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, n_modulations * d_model),
        )
    
    def forward(self, c: Tensor) -> list[Tensor]:
        """
        Args:
            c: Conditioning vector, shape (B, d_model).
        
        Returns:
            List of n_modulations tensors, each (B, d_model).
        """
        modulations = self.proj(c)
        return modulations.chunk(self.n_modulations, dim=-1)


class DiTBlock(nn.Module):
    """Diffusion Transformer block with adaLN conditioning.
    
    Pre-norm transformer block where layer norm parameters are
    modulated by the timestep embedding (adaptive layer norm).
    """
    
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        use_adaln: bool = True,
        use_cross_attn: bool = True,
    ):
        super().__init__()
        self.use_adaln = use_adaln
        self.use_cross_attn = use_cross_attn
        
        # Self-attention
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=not use_adaln)
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        
        # Cross-attention (optional)
        if use_cross_attn:
            self.norm_cross = nn.LayerNorm(d_model, elementwise_affine=not use_adaln)
            self.cross_attn = nn.MultiheadAttention(
                d_model, n_heads, dropout=dropout, batch_first=True
            )
        
        # Feed-forward
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=not use_adaln)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        
        # adaLN modulation
        if use_adaln:
            n_mod = 6 if not use_cross_attn else 9
            self.adaln = AdaLNModulation(d_model, n_modulations=n_mod)
    
    def forward(
        self,
        x: Tensor,
        t_emb: Tensor,
        context: Optional[Tensor] = None,
        context_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Args:
            x: Input sequence, shape (B, N, d_model).
            t_emb: Timestep embedding, shape (B, d_model).
            context: Context for cross-attention, shape (B, M, d_model).
            context_mask: Context attention mask.
        
        Returns:
            Output sequence, shape (B, N, d_model).
        """
        if self.use_adaln:
            modulations = self.adaln(t_emb)
            if self.use_cross_attn:
                gamma1, beta1, alpha1, gamma_c, beta_c, alpha_c, gamma2, beta2, alpha2 = modulations
            else:
                gamma1, beta1, alpha1, gamma2, beta2, alpha2 = modulations
        
        # Self-attention with adaLN
        h = self.norm1(x)
        if self.use_adaln:
            h = h * (1 + gamma1.unsqueeze(1)) + beta1.unsqueeze(1)
        h_attn, _ = self.self_attn(h, h, h)
        if self.use_adaln:
            x = x + alpha1.unsqueeze(1) * h_attn
        else:
            x = x + h_attn
        
        # Cross-attention (if applicable)
        if self.use_cross_attn and context is not None:
            h = self.norm_cross(x)
            if self.use_adaln:
                h = h * (1 + gamma_c.unsqueeze(1)) + beta_c.unsqueeze(1)
            h_cross, _ = self.cross_attn(h, context, context, key_padding_mask=context_mask)
            if self.use_adaln:
                x = x + alpha_c.unsqueeze(1) * h_cross
            else:
                x = x + h_cross
        
        # Feed-forward with adaLN
        h = self.norm2(x)
        if self.use_adaln:
            h = h * (1 + gamma2.unsqueeze(1)) + beta2.unsqueeze(1)
        h_ff = self.ff(h)
        if self.use_adaln:
            x = x + alpha2.unsqueeze(1) * h_ff
        else:
            x = x + h_ff
        
        return x


class LatentDiTDrafter(nn.Module):
    """Diffusion Transformer drafter for latent speculative decoding.
    
    Given the current noisy latent state x_t and conditioning context
    (prompt state + accepted latent history), predicts the velocity
    field v_θ(x_t, t, c) for flow matching.
    
    Can predict multiple future blocks in parallel.
    
    Args:
        config: DiTConfig with model hyperparameters.
    """
    
    def __init__(self, config: DiTConfig):
        super().__init__()
        self.config = config
        
        # Input projection: latent → d_model
        self.input_proj = nn.Sequential(
            nn.Linear(config.latent_dim, config.d_model),
            nn.GELU(),
            nn.Linear(config.d_model, config.d_model),
        )
        
        # Timestep embedder
        self.time_embed = TimestepEmbedder(config.time_embed_dim, config.d_model)
        
        # Context encoder for prompt + history latents
        self.context_proj = nn.Sequential(
            nn.Linear(config.latent_dim, config.d_model),
            nn.GELU(),
            nn.Linear(config.d_model, config.d_model),
        )
        self.context_pos = nn.Embedding(config.max_context_blocks, config.d_model)
        
        # Block position embedding for multi-block prediction
        self.block_pos = nn.Embedding(config.num_predict_blocks, config.d_model)
        
        # Transformer backbone
        self.blocks = nn.ModuleList([
            DiTBlock(
                d_model=config.d_model,
                n_heads=config.n_heads,
                d_ff=config.d_ff,
                dropout=config.dropout,
                use_adaln=config.use_adaln,
                use_cross_attn=config.use_cross_attn,
            )
            for _ in range(config.n_layers)
        ])
        
        # Final layer norm
        self.final_norm = nn.LayerNorm(config.d_model)
        
        # Output projection: d_model → latent_dim (velocity prediction)
        self.output_proj = nn.Sequential(
            nn.Linear(config.d_model, config.d_model),
            nn.GELU(),
            nn.Linear(config.d_model, config.latent_dim),
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with small values for output layers."""
        for module in [self.output_proj]:
            if isinstance(module, nn.Sequential):
                # Zero-init last linear layer for residual-friendly init
                nn.init.zeros_(module[-1].weight)
                if module[-1].bias is not None:
                    nn.init.zeros_(module[-1].bias)
    
    def forward(
        self,
        x_t: Tensor,
        t: Tensor,
        context_latents: Optional[Tensor] = None,
        context_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Predict velocity field for flow matching.
        
        Args:
            x_t: Noisy latent blocks, shape (B, K, latent_dim) or (B, latent_dim).
                K = num_predict_blocks (multi-block) or 1 (single-block).
            t: Timestep values, shape (B,) in [0, 1].
            context_latents: Accepted history latents, shape (B, M, latent_dim).
            context_mask: Boolean mask for context, shape (B, M).
                True = padding / should be masked.
        
        Returns:
            Predicted velocity, shape matching x_t.
        """
        single_block = (x_t.dim() == 2)
        if single_block:
            x_t = x_t.unsqueeze(1)   # (B, 1, latent_dim)
        
        B, K, D = x_t.shape
        
        # Project input latents
        h = self.input_proj(x_t)     # (B, K, d_model)
        
        # Add block position embeddings
        block_positions = torch.arange(K, device=x_t.device)
        h = h + self.block_pos(block_positions).unsqueeze(0)
        
        # Timestep embedding
        t_emb = self.time_embed(t)   # (B, d_model)
        
        # Prepare context
        context = None
        if context_latents is not None and self.config.use_cross_attn:
            M = context_latents.shape[1]
            context = self.context_proj(context_latents)   # (B, M, d_model)
            ctx_positions = torch.arange(M, device=x_t.device)
            context = context + self.context_pos(ctx_positions).unsqueeze(0)
        
        # Apply transformer blocks
        for block in self.blocks:
            h = block(h, t_emb, context=context, context_mask=context_mask)
        
        h = self.final_norm(h)
        
        # Output velocity prediction
        velocity = self.output_proj(h)   # (B, K, latent_dim)
        
        if single_block:
            velocity = velocity.squeeze(1)   # (B, latent_dim)
        
        return velocity
    
    def get_num_params(self) -> int:
        """Get total number of parameters."""
        return sum(p.numel() for p in self.parameters())


def create_drafter(
    size: str = "base",
    latent_dim: int = 256,
    num_predict_blocks: int = 4,
) -> LatentDiTDrafter:
    """Factory function to create drafter models of different sizes.
    
    Args:
        size: "small" (~100M), "base" (~200M), or "large" (~300M).
        latent_dim: Latent space dimension.
        num_predict_blocks: Number of blocks to predict in parallel.
    
    Returns:
        LatentDiTDrafter model.
    """
    configs = {
        "small": DiTConfig(
            latent_dim=latent_dim,
            d_model=512,
            n_heads=8,
            n_layers=8,
            d_ff=2048,
            num_predict_blocks=num_predict_blocks,
        ),
        "base": DiTConfig(
            latent_dim=latent_dim,
            d_model=768,
            n_heads=12,
            n_layers=12,
            d_ff=3072,
            num_predict_blocks=num_predict_blocks,
        ),
        "large": DiTConfig(
            latent_dim=latent_dim,
            d_model=1024,
            n_heads=16,
            n_layers=12,
            d_ff=4096,
            num_predict_blocks=num_predict_blocks,
        ),
    }
    
    config = configs.get(size, configs["base"])
    return LatentDiTDrafter(config)
