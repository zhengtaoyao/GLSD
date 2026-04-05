"""
Latent VAE for reasoning block encoding/decoding.

Maps fixed-length token blocks into normalized latent vectors on S^{d-1}
(the unit hypersphere) and reconstructs the original token blocks from
these latent vectors.

Architecture:
    Encoder: Token embeddings → Transformer encoder → MLP → L2-normalize → z ∈ S^{d-1}
    Decoder: z → MLP → Transformer decoder → Token logits

The VAE variant adds a von Mises-Fisher (vMF) prior on the sphere instead
of the standard Gaussian used in Euclidean VAEs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from einops import rearrange

from src.utils.manifold import project_to_sphere


@dataclass
class CodecOutput:
    """Output from the latent codec."""
    z: Tensor                          # Latent vectors on S^{d-1}, (B, latent_dim)
    z_mean: Optional[Tensor] = None    # vMF mean direction (VAE mode)
    z_kappa: Optional[Tensor] = None   # vMF concentration (VAE mode)
    logits: Optional[Tensor] = None    # Reconstructed token logits, (B, block_size, vocab_size)
    loss_recon: Optional[Tensor] = None
    loss_kl: Optional[Tensor] = None
    loss_total: Optional[Tensor] = None


class TransformerBlock(nn.Module):
    """Standard pre-norm transformer block."""
    
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
    
    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        # Pre-norm self-attention
        h = self.norm1(x)
        h, _ = self.attn(h, h, h, attn_mask=mask)
        x = x + h
        # Pre-norm FFN
        x = x + self.ff(self.norm2(x))
        return x


class BlockEncoder(nn.Module):
    """Encode a token block into a latent vector on S^{d-1}.
    
    Args:
        vocab_size: Vocabulary size.
        block_size: Number of tokens per block.
        d_model: Transformer hidden dimension.
        n_heads: Number of attention heads.
        n_layers: Number of transformer layers.
        latent_dim: Dimension of the latent space.
        d_ff: Feed-forward dimension.
        dropout: Dropout rate.
        use_vae: Whether to produce vMF parameters (mean + kappa) for VAE.
    """
    
    def __init__(
        self,
        vocab_size: int,
        block_size: int = 32,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 4,
        latent_dim: int = 256,
        d_ff: int = 2048,
        dropout: float = 0.1,
        use_vae: bool = True,
        pool_mode: str = "mean",  # "mean" or "concat"
    ):
        super().__init__()
        self.use_vae = use_vae
        self.latent_dim = latent_dim
        self.pool_mode = pool_mode
        
        # Token embedding + positional encoding
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(block_size, d_model)
        self.embed_drop = nn.Dropout(dropout)
        
        # Transformer encoder
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        
        # Pooling + projection to latent space
        if pool_mode == "concat":
            pool_input_dim = block_size * d_model
        else:
            pool_input_dim = d_model
        self.pool_proj = nn.Linear(pool_input_dim, d_model)
        
        if use_vae:
            # vMF parameters: mean direction + concentration
            self.to_mean = nn.Linear(d_model, latent_dim)
            self.to_log_kappa = nn.Linear(d_model, 1)
        else:
            # Deterministic projection
            self.to_latent = nn.Linear(d_model, latent_dim)
    
    def forward(self, token_ids: Tensor) -> tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
        """Encode a block of tokens into latent space.
        
        Args:
            token_ids: (B, block_size) token IDs.
        
        Returns:
            z: (B, latent_dim) latent vectors on S^{d-1}.
            z_mean: (B, latent_dim) vMF mean (VAE mode only).
            z_kappa: (B, 1) vMF concentration (VAE mode only).
        """
        B, T = token_ids.shape
        
        # Embed tokens
        positions = torch.arange(T, device=token_ids.device).unsqueeze(0)
        x = self.token_embed(token_ids) + self.pos_embed(positions)
        x = self.embed_drop(x)
        
        # Apply transformer layers
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        
        # Pooling over sequence
        if self.pool_mode == "concat":
            pooled = x.reshape(B, -1)           # (B, block_size * d_model)
        else:
            pooled = x.mean(dim=1)              # (B, d_model)
        pooled = F.gelu(self.pool_proj(pooled))
        
        if self.use_vae:
            # vMF parameterization
            z_mean = self.to_mean(pooled)    # (B, latent_dim)
            z_mean = project_to_sphere(z_mean)   # Normalize to unit sphere
            log_kappa = self.to_log_kappa(pooled)  # (B, 1)
            kappa = F.softplus(log_kappa) + 1.0    # Ensure kappa > 1
            
            # Sample from vMF using reparameterization trick
            z = self._sample_vmf(z_mean, kappa.squeeze(-1))
            return z, z_mean, kappa
        else:
            z = self.to_latent(pooled)
            z = project_to_sphere(z)
            return z, None, None
    
    def _sample_vmf(self, mu: Tensor, kappa: Tensor, eps: float = 1e-7) -> Tensor:
        """Sample from vMF distribution using rejection sampling approximation.
        
        For high kappa (concentrated), uses the Wood (1994) algorithm.
        For the reparameterization trick, we use a tangent-space approximation.
        
        Args:
            mu: Mean direction, (B, d).
            kappa: Concentration, (B,).
        
        Returns:
            Samples on S^{d-1}, (B, d).
        """
        B, d = mu.shape
        device = mu.device
        
        # Tangent-space reparameterization (Appendix of Davidson et al. 2018)
        # Sample w ~ some distribution on [-1, 1]
        # Then construct the sample via Householder reflection
        
        # Simplified: sample noise in tangent plane, scale by 1/sqrt(kappa)
        noise = torch.randn(B, d, device=device, dtype=mu.dtype)
        # Project out component along mu
        noise = noise - (noise * mu).sum(dim=-1, keepdim=True) * mu
        noise = noise / noise.norm(p=2, dim=-1, keepdim=True).clamp(min=eps)
        
        # Scale by inverse concentration
        scale = 1.0 / kappa.unsqueeze(-1).clamp(min=1.0)
        
        # Move along tangent direction
        z = mu + scale * noise
        z = project_to_sphere(z)
        return z


class BlockDecoder(nn.Module):
    """Decode a latent vector into token logits for a block.
    
    Args:
        vocab_size: Vocabulary size.
        block_size: Number of tokens per block.
        d_model: Transformer hidden dimension.
        n_heads: Number of attention heads.
        n_layers: Number of transformer layers.
        latent_dim: Dimension of the latent space.
        d_ff: Feed-forward dimension.
        dropout: Dropout rate.
    """
    
    def __init__(
        self,
        vocab_size: int,
        block_size: int = 32,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 4,
        latent_dim: int = 256,
        d_ff: int = 2048,
        dropout: float = 0.1,
        multi_memory: bool = False,
    ):
        super().__init__()
        self.block_size = block_size
        self.vocab_size = vocab_size
        self.multi_memory = multi_memory
        
        # Project latent vector to memory for cross-attention
        if multi_memory:
            # block_size separate memory vectors for richer decoding
            mem_dim = d_model * block_size
            self._mem_size = block_size
        else:
            # Single memory vector (original architecture)
            mem_dim = d_model
            self._mem_size = 1
        self.latent_proj = nn.Sequential(
            nn.Linear(latent_dim, mem_dim),
            nn.GELU(),
            nn.Linear(mem_dim, mem_dim),
        )
        
        # Learned position queries for autoregressive-style decoding
        self.pos_queries = nn.Embedding(block_size, d_model)
        self.query_drop = nn.Dropout(dropout)
        
        # Transformer decoder (cross-attends to latent)
        self.layers = nn.ModuleList([
            CrossAttentionBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        
        # Output projection to vocab
        self.to_logits = nn.Linear(d_model, vocab_size, bias=False)
    
    def forward(self, z: Tensor) -> Tensor:
        """Decode latent vector into block token logits.
        
        Args:
            z: (B, latent_dim) latent vectors on S^{d-1}.
        
        Returns:
            logits: (B, block_size, vocab_size) token logits.
        """
        B = z.shape[0]
        
        # Project latent to memory for cross-attention
        memory = self.latent_proj(z)                # (B, mem_dim)
        if self.multi_memory:
            memory = memory.reshape(B, self._mem_size, -1)  # (B, block_size, d_model)
        else:
            memory = memory.unsqueeze(1)            # (B, 1, d_model)
        
        # Position queries
        positions = torch.arange(self.block_size, device=z.device)
        queries = self.pos_queries(positions).unsqueeze(0).expand(B, -1, -1)
        queries = self.query_drop(queries)
        
        # Transformer decoder with causal mask
        causal_mask = torch.triu(
            torch.ones(self.block_size, self.block_size, device=z.device),
            diagonal=1,
        ).bool()
        
        x = queries
        for layer in self.layers:
            x = layer(x, memory, self_attn_mask=causal_mask)
        
        x = self.norm(x)
        logits = self.to_logits(x)   # (B, block_size, vocab_size)
        return logits


class CrossAttentionBlock(nn.Module):
    """Transformer block with self-attention + cross-attention to latent."""
    
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        # Self-attention
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        # Cross-attention to latent memory
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        # FFN
        self.norm3 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
    
    def forward(
        self,
        x: Tensor,
        memory: Tensor,
        self_attn_mask: Optional[Tensor] = None,
    ) -> Tensor:
        # Self-attention (causal)
        h = self.norm1(x)
        h, _ = self.self_attn(h, h, h, attn_mask=self_attn_mask)
        x = x + h
        # Cross-attention to latent
        h = self.norm2(x)
        h, _ = self.cross_attn(h, memory, memory)
        x = x + h
        # FFN
        x = x + self.ff(self.norm3(x))
        return x


class LatentReasoningCodec(nn.Module):
    """Full latent reasoning codec: encoder + decoder with spherical latents.
    
    Encodes reasoning token blocks into normalized latent vectors on S^{d-1}
    and decodes them back. Optionally uses a vMF-VAE formulation with a
    uniform prior on the sphere.
    
    Args:
        vocab_size: Vocabulary size (from the target LLM's tokenizer).
        block_size: Number of tokens per reasoning block.
        d_model: Internal transformer dimension.
        n_heads: Number of attention heads.
        n_encoder_layers: Encoder transformer layers.
        n_decoder_layers: Decoder transformer layers.
        latent_dim: Latent space dimension.
        d_ff: Feed-forward hidden dimension.
        dropout: Dropout rate.
        use_vae: Whether to use VAE (vMF) or deterministic AE.
        kl_weight: Weight for KL divergence in VAE loss.
    """
    
    def __init__(
        self,
        vocab_size: int = 32000,
        block_size: int = 32,
        d_model: int = 512,
        n_heads: int = 8,
        n_encoder_layers: int = 4,
        n_decoder_layers: int = 4,
        latent_dim: int = 256,
        d_ff: int = 2048,
        dropout: float = 0.1,
        use_vae: bool = True,
        kl_weight: float = 0.01,
        tie_weights: bool = False,
        pool_mode: str = "mean",
    ):
        super().__init__()
        self.use_vae = use_vae
        self.kl_weight = kl_weight
        self.latent_dim = latent_dim
        self.block_size = block_size
        self.vocab_size = vocab_size
        
        self.encoder = BlockEncoder(
            vocab_size=vocab_size,
            block_size=block_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_encoder_layers,
            latent_dim=latent_dim,
            d_ff=d_ff,
            dropout=dropout,
            use_vae=use_vae,
            pool_mode=pool_mode,
        )
        
        self.decoder = BlockDecoder(
            vocab_size=vocab_size,
            block_size=block_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_decoder_layers,
            latent_dim=latent_dim,
            d_ff=d_ff,
            dropout=dropout,
            multi_memory=(pool_mode == "concat"),
        )
        
        # Tie decoder output weights with encoder embeddings
        if tie_weights:
            self.decoder.to_logits.weight = self.encoder.token_embed.weight
    
    def encode(self, token_ids: Tensor) -> tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
        """Encode token block(s) into latent space.
        
        Args:
            token_ids: (B, block_size) or (B, num_blocks, block_size) token IDs.
        
        Returns:
            z, z_mean, z_kappa (latter two only if use_vae=True).
        """
        if token_ids.dim() == 3:
            B, N, T = token_ids.shape
            token_ids = rearrange(token_ids, "b n t -> (b n) t")
            z, z_mean, z_kappa = self.encoder(token_ids)
            z = rearrange(z, "(b n) d -> b n d", b=B)
            if z_mean is not None:
                z_mean = rearrange(z_mean, "(b n) d -> b n d", b=B)
            if z_kappa is not None:
                z_kappa = rearrange(z_kappa, "(b n) k -> b n k", b=B)
            return z, z_mean, z_kappa
        return self.encoder(token_ids)
    
    def decode(self, z: Tensor) -> Tensor:
        """Decode latent vector(s) into token logits.
        
        Args:
            z: (B, latent_dim) or (B, N, latent_dim) latent vectors.
        
        Returns:
            logits: (B, block_size, vocab_size) or (B, N, block_size, vocab_size).
        """
        if z.dim() == 3:
            B, N, D = z.shape
            z_flat = rearrange(z, "b n d -> (b n) d")
            logits = self.decoder(z_flat)
            logits = rearrange(logits, "(b n) t v -> b n t v", b=B)
            return logits
        return self.decoder(z)
    
    def forward(
        self,
        token_ids: Tensor,
        compute_loss: bool = True,
    ) -> CodecOutput:
        """Full forward pass: encode → sample → decode.
        
        Args:
            token_ids: (B, block_size) token IDs for a reasoning block.
            compute_loss: Whether to compute reconstruction + KL losses.
        
        Returns:
            CodecOutput with latent vectors, logits, and losses.
        """
        z, z_mean, z_kappa = self.encode(token_ids)
        logits = self.decode(z)
        
        output = CodecOutput(z=z, z_mean=z_mean, z_kappa=z_kappa, logits=logits)
        
        if compute_loss:
            output.loss_recon = self._reconstruction_loss(logits, token_ids)
            
            if self.use_vae and z_kappa is not None:
                output.loss_kl = self._vmf_kl_divergence(z_kappa)
            else:
                output.loss_kl = torch.tensor(0.0, device=token_ids.device)
            
            output.loss_total = output.loss_recon + self.kl_weight * output.loss_kl
        
        return output
    
    def _reconstruction_loss(self, logits: Tensor, target: Tensor) -> Tensor:
        """Cross-entropy reconstruction loss.
        
        Args:
            logits: (B, block_size, vocab_size).
            target: (B, block_size) token IDs.
        """
        B, T, V = logits.shape
        return F.cross_entropy(
            logits.reshape(B * T, V),
            target.reshape(B * T),
            reduction="mean",
        )
    
    def _vmf_kl_divergence(self, kappa: Tensor) -> Tensor:
        """KL divergence between vMF(μ, κ) and uniform on S^{d-1}.
        
        KL[vMF(μ,κ) || Uniform] = κ·I_{d/2}(κ)/I_{d/2-1}(κ)
                                   + (d/2-1)·log(κ) - log(I_{d/2-1}(κ))
                                   + const
        
        For simplicity, we use the approximation:
        KL ≈ κ - (d-1)/2 · log(1 + κ²/(d-1))
        which is tight for large d.
        
        Args:
            kappa: (B, 1) concentration parameters.
        """
        d = self.latent_dim
        kappa = kappa.squeeze(-1)   # (B,)
        
        # Approximation for high-dimensional vMF KL
        kl = kappa - 0.5 * (d - 1) * torch.log1p(kappa ** 2 / (d - 1))
        return kl.mean().clamp(min=0.0)
