#!/usr/bin/env python3
"""
Train the latent DiT drafter with flow matching.

Trains the flow-matching drafter to predict future latent reasoning blocks
conditioned on prompt state and accepted history. Supports both geodesic
(proposed) and Euclidean (baseline) flow matching.

Usage:
    # Geodesic flow matching (proposed)
    python scripts/train_drafter.py \
        --interpolation geodesic \
        --codec_checkpoint outputs/codec/codec_best.pt \
        --drafter_size base \
        --epochs 30

    # Euclidean baseline
    python scripts/train_drafter.py \
        --interpolation euclidean \
        --no_curvature_reg \
        --codec_checkpoint outputs/codec/codec_best.pt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.codec.latent_vae import LatentReasoningCodec
from src.drafter.dit import DiTConfig, LatentDiTDrafter, create_drafter
from src.drafter.flow_matching import (
    FlowMatchingDrafter,
    FlowMatchingConfig,
    create_flow_matching_drafter,
)
from src.data.reasoning_dataset import SyntheticReasoningDataset, create_dataloader
from src.data.gsm8k import load_gsm8k
from src.utils.logging import get_logger, MetricTracker, Timer, log_gpu_memory
from src.utils.distributed import (
    get_parameter_count,
    save_checkpoint,
    load_checkpoint,
)
from src.utils.manifold import project_to_sphere


logger = get_logger("train_drafter")


def parse_args():
    parser = argparse.ArgumentParser(description="Train flow-matching drafter")
    
    # Drafter model
    parser.add_argument("--drafter_size", type=str, default="base",
                        choices=["small", "base", "large"])
    parser.add_argument("--latent_dim", type=int, default=256)
    parser.add_argument("--num_predict_blocks", type=int, default=4)
    
    # Flow matching
    parser.add_argument("--interpolation", type=str, default="geodesic",
                        choices=["geodesic", "euclidean"])
    parser.add_argument("--time_schedule", type=str, default="logit_normal",
                        choices=["uniform", "logit_normal", "cosine", "beta"])
    parser.add_argument("--ode_steps", type=int, default=50)
    parser.add_argument("--curvature_reg_weight", type=float, default=0.01)
    parser.add_argument("--no_curvature_reg", action="store_true")
    
    # Codec
    parser.add_argument("--codec_checkpoint", type=str, required=False,
                        help="Path to trained codec checkpoint")
    parser.add_argument("--codec_vocab_size", type=int, default=32000)
    parser.add_argument("--block_size", type=int, default=32)
    parser.add_argument("--codec_d_model", type=int, default=512)
    parser.add_argument("--codec_n_heads", type=int, default=8)
    parser.add_argument("--codec_n_encoder_layers", type=int, default=4)
    parser.add_argument("--codec_n_decoder_layers", type=int, default=4)
    parser.add_argument("--codec_d_ff", type=int, default=2048)
    parser.add_argument("--codec_no_vae", action="store_true", default=False)
    parser.add_argument("--codec_tie_weights", action="store_true", default=False)
    parser.add_argument("--codec_pool_mode", type=str, default="mean",
                        choices=["mean", "concat"])
    
    # Data
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="synthetic",
                        choices=["synthetic", "gsm8k", "model_generated"])
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--model_data_path", type=str, default=None,
                        help="Path to model-generated data (.pt) for model_generated dataset")
    
    # Training
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    
    # Infrastructure
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--mixed_precision", action="store_true", default=True)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--output_dir", type=str, default="outputs/drafter")
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    
    return parser.parse_args()


def build_drafter(args) -> FlowMatchingDrafter:
    """Build the flow-matching drafter."""
    return create_flow_matching_drafter(
        drafter_size=args.drafter_size,
        latent_dim=args.latent_dim,
        num_predict_blocks=args.num_predict_blocks,
        interpolation=args.interpolation,
        use_curvature_reg=not args.no_curvature_reg,
    )


def load_codec(args) -> LatentReasoningCodec:
    """Load pretrained codec for encoding training data."""
    codec = LatentReasoningCodec(
        vocab_size=args.codec_vocab_size,
        block_size=args.block_size,
        latent_dim=args.latent_dim,
        d_model=args.codec_d_model,
        n_heads=args.codec_n_heads,
        n_encoder_layers=args.codec_n_encoder_layers,
        n_decoder_layers=args.codec_n_decoder_layers,
        d_ff=args.codec_d_ff,
        use_vae=not getattr(args, 'codec_no_vae', False),
        tie_weights=getattr(args, 'codec_tie_weights', False),
        pool_mode=getattr(args, 'codec_pool_mode', 'mean'),
    )
    
    if args.codec_checkpoint and Path(args.codec_checkpoint).exists():
        checkpoint = load_checkpoint(args.codec_checkpoint, codec)
        logger.info(f"Loaded codec from {args.codec_checkpoint} "
                     f"(epoch {checkpoint.get('epoch', '?')})")
    else:
        logger.warning("No codec checkpoint provided. Using random codec (for testing only).")
    
    codec.eval()
    for p in codec.parameters():
        p.requires_grad = False
    
    return codec


def encode_dataset_to_latents(
    codec: LatentReasoningCodec,
    dataloader: DataLoader,
    device: str,
) -> list[dict]:
    """Pre-encode dataset into latent blocks for drafter training.
    
    Returns list of dicts with:
    - "latent_blocks": (N, latent_dim) tensor of latent block vectors
    - "num_blocks": number of blocks
    - "prompt_latents": (P, latent_dim) encoded prompt blocks (or None)
    - "num_prompt_blocks": number of prompt latent blocks
    """
    codec.eval()
    encoded_data = []
    block_size = codec.block_size
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Encoding to latents"):
            blocks = batch["blocks"].to(device)       # (B, max_blocks, block_size)
            block_mask = batch["block_mask"].to(device)  # (B, max_blocks)
            prompt_ids = batch.get("prompt_ids")          # (B, max_prompt_len) or None
            prompt_mask = batch.get("prompt_mask")        # (B, max_prompt_len) or None
            
            B = blocks.shape[0]
            
            for i in range(B):
                valid_blocks = blocks[i][block_mask[i]]   # (n, block_size)
                if valid_blocks.shape[0] < 2:
                    continue
                
                z, _, _ = codec.encode(valid_blocks)   # (n, latent_dim)
                z = project_to_sphere(z)
                
                # Also encode prompt tokens into latent blocks
                prompt_z = None
                num_prompt_blocks = 0
                if prompt_ids is not None and prompt_mask is not None:
                    valid_prompt = prompt_ids[i][prompt_mask[i]]  # (P_tokens,)
                    if valid_prompt.shape[0] >= block_size:
                        # Split prompt into blocks of block_size
                        n_prompt_blocks = valid_prompt.shape[0] // block_size
                        prompt_blocks = valid_prompt[:n_prompt_blocks * block_size].reshape(
                            n_prompt_blocks, block_size
                        ).to(device)
                        prompt_z_raw, _, _ = codec.encode(prompt_blocks)
                        prompt_z = project_to_sphere(prompt_z_raw).cpu()
                        num_prompt_blocks = n_prompt_blocks
                
                encoded_data.append({
                    "latent_blocks": z.cpu(),
                    "num_blocks": z.shape[0],
                    "prompt_latents": prompt_z,
                    "num_prompt_blocks": num_prompt_blocks,
                })
    
    logger.info(f"Encoded {len(encoded_data)} traces into latent space")
    return encoded_data


class LatentBlockDataset(torch.utils.data.Dataset):
    """Dataset of pre-encoded latent block sequences for drafter training.
    
    Each sample provides:
    - context_latents: (M, latent_dim) context blocks (prompt blocks + history)
    - target_latents: (K, latent_dim) target blocks to predict
    """
    
    def __init__(
        self,
        encoded_data: list[dict],
        num_predict_blocks: int = 4,
        max_context_blocks: int = 16,
    ):
        self.data = encoded_data
        self.num_predict_blocks = num_predict_blocks
        self.max_context_blocks = max_context_blocks
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> dict:
        item = self.data[idx]
        latents = item["latent_blocks"]   # (N, D)
        N = latents.shape[0]
        K = self.num_predict_blocks
        
        # Get prompt latents if available
        prompt_latents = item.get("prompt_latents")  # (P, D) or None
        
        if N <= K:
            # Not enough blocks - use first as context, rest as targets
            context = latents[:1]
            targets = latents[1:] if N > 1 else latents[:1]
        else:
            # Random split point
            max_start = N - K
            split = torch.randint(1, max(2, max_start + 1), (1,)).item()
            
            # Context: blocks before split
            ctx_start = max(0, split - self.max_context_blocks)
            context = latents[ctx_start:split]
            
            # Targets: K blocks after split
            targets = latents[split:split + K]
        
        # Pad targets if needed
        if targets.shape[0] < K:
            pad = torch.zeros(K - targets.shape[0], targets.shape[1])
            targets = torch.cat([targets, pad], dim=0)
            target_mask = torch.cat([
                torch.ones(min(N - 1, K)),
                torch.zeros(K - min(N - 1, K)),
            ]).bool()
        else:
            targets = targets[:K]
            target_mask = torch.ones(K).bool()
        
        # Prepend prompt latent blocks to context for prompt conditioning.
        # This lets the drafter know WHAT question is being solved.
        if prompt_latents is not None and prompt_latents.shape[0] > 0:
            # Limit prompt blocks (keep last few to fit in max_context)
            max_prompt = max(1, self.max_context_blocks // 2)  # Reserve half for history
            if prompt_latents.shape[0] > max_prompt:
                prompt_latents = prompt_latents[-max_prompt:]
            context = torch.cat([prompt_latents, context], dim=0)
        
        return {
            "context_latents": context,
            "target_latents": targets,
            "target_mask": target_mask,
            "num_context": context.shape[0],
        }


def collate_latent_blocks(batch: list[dict]) -> dict:
    """Collate latent block samples."""
    max_ctx = max(b["num_context"] for b in batch)
    K = batch[0]["target_latents"].shape[0]
    D = batch[0]["target_latents"].shape[1]
    B = len(batch)
    
    context = torch.zeros(B, max_ctx, D)
    context_mask = torch.ones(B, max_ctx).bool()  # True = masked
    targets = torch.zeros(B, K, D)
    target_mask = torch.zeros(B, K).bool()
    
    for i, b in enumerate(batch):
        nc = b["num_context"]
        context[i, :nc] = b["context_latents"]
        context_mask[i, :nc] = False   # Not masked
        targets[i] = b["target_latents"]
        target_mask[i] = b["target_mask"]
    
    return {
        "context_latents": context,
        "context_mask": context_mask,
        "target_latents": targets,
        "target_mask": target_mask,
    }


def train_one_epoch(
    drafter: FlowMatchingDrafter,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    scaler: torch.amp.GradScaler,
    epoch: int,
    args,
    global_step: int,
) -> tuple[dict, int]:
    """Train drafter for one epoch."""
    drafter.train()
    tracker = MetricTracker()
    device = args.device
    
    for batch_idx, batch in enumerate(dataloader):
        context = batch["context_latents"].to(device)
        context_mask = batch["context_mask"].to(device)
        targets = batch["target_latents"].to(device)
        
        # Ensure on sphere
        targets = project_to_sphere(targets.reshape(-1, targets.shape[-1])).reshape(targets.shape)
        context = project_to_sphere(context.reshape(-1, context.shape[-1])).reshape(context.shape)
        
        # Forward pass
        use_amp = args.mixed_precision and args.device == "cuda"
        with torch.amp.autocast("cuda", enabled=use_amp):
            losses = drafter.compute_training_loss(
                target_latents=targets,
                context_latents=context,
                context_mask=context_mask,
            )
        
        loss = losses["total"]
        
        # Backward
        optimizer.zero_grad()
        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(drafter.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(drafter.parameters(), args.grad_clip)
            optimizer.step()
        
        # Track
        tracker.update("loss", loss.item())
        tracker.update("fm_loss", losses["fm"].item())
        tracker.update("curv_loss", losses["curvature"].item())
        
        global_step += 1
        
        if global_step % args.log_every == 0:
            logger.info(
                f"Epoch {epoch} | Step {global_step} | "
                f"Loss={tracker.avg('loss'):.4f} | "
                f"FM={tracker.avg('fm_loss'):.4f} | "
                f"Curv={tracker.avg('curv_loss'):.4f}"
            )
    
    return tracker.summary(), global_step


def main():
    args = parse_args()
    
    torch.manual_seed(args.seed)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    
    # Load tokenizer if needed
    tokenizer = None
    if args.backbone:
        from transformers import AutoTokenizer
        from src.models.backbone import SUPPORTED_BACKBONES
        model_name = SUPPORTED_BACKBONES.get(args.backbone, args.backbone)
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        args.codec_vocab_size = len(tokenizer)
    
    # Load codec
    codec = load_codec(args).to(args.device)
    
    # Build raw dataset and encode to latents
    if args.dataset == "model_generated":
        # Import ModelGeneratedDataset from train_codec
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "train_codec", str(Path(__file__).parent / "train_codec.py")
        )
        tc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tc)
        raw_dataset = tc.ModelGeneratedDataset(
            data_path=args.model_data_path,
            block_size=args.block_size,
        )
    elif args.dataset == "synthetic":
        raw_dataset = SyntheticReasoningDataset(
            num_samples=args.max_samples or 5000,
            tokenizer=tokenizer,
            block_size=args.block_size,
        )
    else:
        raw_dataset = load_gsm8k("train", tokenizer, args.block_size, max_samples=args.max_samples)
    
    raw_loader = create_dataloader(raw_dataset, batch_size=64, shuffle=False)
    encoded_data = encode_dataset_to_latents(codec, raw_loader, args.device)
    
    # Build latent dataset
    latent_dataset = LatentBlockDataset(
        encoded_data,
        num_predict_blocks=args.num_predict_blocks,
    )
    latent_loader = DataLoader(
        latent_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_latent_blocks,
        num_workers=args.num_workers,
        drop_last=True,
    )
    
    # Build drafter
    drafter = build_drafter(args).to(args.device)
    param_count = get_parameter_count(drafter)
    logger.info(f"Drafter parameters: {param_count}")
    logger.info(f"Interpolation: {args.interpolation}")
    logger.info(f"Curvature reg: {not args.no_curvature_reg}")
    
    # Optimizer
    optimizer = optim.AdamW(
        drafter.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01,
    )
    
    use_amp = args.mixed_precision and args.device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    
    # Training loop
    logger.info(f"Starting drafter training: {args.interpolation} flow matching, {args.epochs} epochs")
    global_step = 0
    best_loss = float("inf")
    
    for epoch in range(1, args.epochs + 1):
        with Timer(f"Epoch {epoch}", logger):
            epoch_metrics, global_step = train_one_epoch(
                drafter, latent_loader, optimizer, scaler,
                epoch, args, global_step,
            )
        
        scheduler.step()
        logger.info(f"Epoch {epoch}: {epoch_metrics}")
        
        if args.device == "cuda":
            log_gpu_memory(logger)
        
        # Save checkpoint
        if epoch % args.save_every == 0 or epoch == args.epochs:
            save_checkpoint(
                drafter, optimizer, epoch, global_step,
                output_dir / f"drafter_{args.interpolation}_epoch_{epoch}.pt",
                extra={"metrics": epoch_metrics, "interpolation": args.interpolation},
            )
        
        epoch_loss = epoch_metrics.get("loss", float("inf"))
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            save_checkpoint(
                drafter, optimizer, epoch, global_step,
                output_dir / f"drafter_{args.interpolation}_best.pt",
                extra={"metrics": epoch_metrics, "interpolation": args.interpolation},
            )
    
    logger.info(f"Training complete. Best loss: {best_loss:.4f}")


if __name__ == "__main__":
    main()
