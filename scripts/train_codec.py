#!/usr/bin/env python3
"""
Train the latent reasoning codec (VAE/AE).

Trains the encoder-decoder that maps reasoning token blocks to/from
normalized latent vectors on S^{d-1}.

Usage:
    python scripts/train_codec.py --config configs/codec/vae_small.yaml
    
    # With overrides:
    python scripts/train_codec.py \
        --backbone qwen2.5-7b \
        --block_size 32 \
        --latent_dim 256 \
        --epochs 20 \
        --batch_size 64 \
        --lr 1e-4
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

from src.codec.latent_vae import LatentReasoningCodec, CodecOutput
from src.codec.losses import codec_loss
from src.data.reasoning_dataset import (
    SyntheticReasoningDataset,
    ReasoningTraceDataset,
    create_dataloader,
)
from src.data.gsm8k import load_gsm8k
from src.utils.logging import get_logger, MetricTracker, Timer, log_gpu_memory
from src.utils.distributed import (
    get_parameter_count,
    save_checkpoint,
    load_checkpoint,
    is_main_process,
)


logger = get_logger("train_codec")


def parse_args():
    parser = argparse.ArgumentParser(description="Train latent reasoning codec")
    
    # Model
    parser.add_argument("--vocab_size", type=int, default=32000)
    parser.add_argument("--block_size", type=int, default=32)
    parser.add_argument("--latent_dim", type=int, default=256)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--n_encoder_layers", type=int, default=4)
    parser.add_argument("--n_decoder_layers", type=int, default=4)
    parser.add_argument("--d_ff", type=int, default=2048)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--use_vae", action="store_true", default=True)
    parser.add_argument("--no_vae", action="store_true")
    parser.add_argument("--kl_weight", type=float, default=0.01)
    parser.add_argument("--tie_weights", action="store_true", default=False,
                        help="Tie encoder embeddings with decoder output layer")
    parser.add_argument("--pool_mode", type=str, default="mean",
                        choices=["mean", "concat"],
                        help="Encoder pooling mode: mean or concat")
    
    # Data
    parser.add_argument("--backbone", type=str, default=None,
                        help="Backbone name for tokenizer (e.g., qwen2.5-7b)")
    parser.add_argument("--dataset", type=str, default="synthetic",
                        choices=["synthetic", "gsm8k", "math500", "model_generated"])
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--model_data_path", type=str, default=None,
                        help="Path to model-generated data (.pt) for model_generated dataset")
    
    # Training
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=500)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--smoothness_weight", type=float, default=0.001)
    parser.add_argument("--latent_noise", type=float, default=0.0,
                        help="Noise std to add to latent during training (denoising AE)")
    
    # Infrastructure
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--mixed_precision", action="store_true", default=True)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--output_dir", type=str, default="outputs/codec")
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from checkpoint (path to .pt file)")
    
    return parser.parse_args()


def build_codec(args) -> LatentReasoningCodec:
    """Build the codec model."""
    use_vae = args.use_vae and not args.no_vae
    return LatentReasoningCodec(
        vocab_size=args.vocab_size,
        block_size=args.block_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_encoder_layers=args.n_encoder_layers,
        n_decoder_layers=args.n_decoder_layers,
        latent_dim=args.latent_dim,
        d_ff=args.d_ff,
        dropout=args.dropout,
        use_vae=use_vae,
        kl_weight=args.kl_weight,
        tie_weights=getattr(args, 'tie_weights', False),
        pool_mode=getattr(args, 'pool_mode', 'mean'),
    )


def build_dataset(args, tokenizer=None):
    """Build training dataset."""
    if args.dataset == "synthetic":
        return SyntheticReasoningDataset(
            num_samples=args.max_samples or 5000,
            tokenizer=tokenizer,
            block_size=args.block_size,
        )
    elif args.dataset == "gsm8k":
        return load_gsm8k(
            split="train",
            tokenizer=tokenizer,
            block_size=args.block_size,
            max_samples=args.max_samples,
        )
    elif args.dataset == "model_generated":
        return ModelGeneratedDataset(
            data_path=args.model_data_path,
            block_size=args.block_size,
        )
    else:
        return SyntheticReasoningDataset(
            num_samples=args.max_samples or 5000,
            tokenizer=tokenizer,
            block_size=args.block_size,
        )


class ModelGeneratedDataset(torch.utils.data.Dataset):
    """Dataset of model-generated responses, blockized for codec training.
    
    Each sample includes both prompt and response tokens split into blocks.
    This ensures the codec learns the model's output distribution.
    """
    
    def __init__(self, data_path: str, block_size: int = 4, max_blocks: int = 128):
        import torch as _torch
        self.data = _torch.load(data_path, weights_only=False)
        self.block_size = block_size
        self.max_blocks = max_blocks
        logger.info(f"Loaded {len(self.data)} model-generated samples from {data_path}")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        prompt_ids = item["prompt_ids"]     # (T_prompt,)
        response_ids = item["response_ids"]  # (T_response,)
        
        # Combine prompt + response and split into blocks
        all_ids = torch.cat([prompt_ids, response_ids])
        n_blocks = min(len(all_ids) // self.block_size, self.max_blocks)
        
        if n_blocks == 0:
            # Fallback: use just response
            n_blocks = min(len(response_ids) // self.block_size, self.max_blocks)
            all_ids = response_ids
        
        if n_blocks == 0:
            blocks = torch.zeros(1, self.block_size, dtype=torch.long)
            return {"blocks": blocks, "num_blocks": 0,
                    "prompt_ids": prompt_ids[:16], "block_mask": torch.zeros(1, dtype=torch.bool)}
        
        blocks = all_ids[:n_blocks * self.block_size].reshape(n_blocks, self.block_size)
        
        return {
            "blocks": blocks,
            "num_blocks": n_blocks,
            "block_mask": torch.ones(n_blocks, dtype=torch.bool),
            "prompt_ids": prompt_ids,
        }
    
    @staticmethod
    def collate_fn(batch):
        max_blocks = max(b["num_blocks"] for b in batch)
        if max_blocks == 0:
            max_blocks = 1
        block_size = batch[0]["blocks"].shape[-1]
        B = len(batch)
        
        blocks = torch.zeros(B, max_blocks, block_size, dtype=torch.long)
        block_mask = torch.zeros(B, max_blocks, dtype=torch.bool)
        
        for i, b in enumerate(batch):
            n = min(b["num_blocks"], max_blocks)
            if n > 0:
                blocks[i, :n] = b["blocks"][:n]
                block_mask[i, :n] = True
        
        return {"blocks": blocks, "block_mask": block_mask}


def train_one_epoch(
    codec: LatentReasoningCodec,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    scaler: torch.amp.GradScaler,
    epoch: int,
    args,
    global_step: int,
) -> tuple[dict, int]:
    """Train for one epoch."""
    codec.train()
    tracker = MetricTracker()
    device = args.device
    
    for batch_idx, batch in enumerate(dataloader):
        blocks = batch["blocks"].to(device)       # (B, max_blocks, block_size)
        block_mask = batch["block_mask"].to(device)  # (B, max_blocks)
        
        # Flatten valid blocks for codec training
        B, N, T = blocks.shape
        valid_blocks = blocks[block_mask]          # (num_valid, block_size)
        
        if valid_blocks.shape[0] == 0:
            continue
        
        # Forward pass with mixed precision
        use_amp = args.mixed_precision and args.device == "cuda"
        with torch.amp.autocast("cuda", enabled=use_amp):
            # If latent_noise > 0, train as denoising AE:
            # encode → add noise → re-project to sphere → decode
            if args.latent_noise > 0:
                z, z_mean, z_kappa = codec.encode(valid_blocks)
                noise = torch.randn_like(z) * args.latent_noise
                z_noisy = z + noise
                # Re-project to unit sphere
                z_noisy = z_noisy / (z_noisy.norm(dim=-1, keepdim=True) + 1e-8)
                logits = codec.decode(z_noisy)
                # Manual loss computation
                loss_recon = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    valid_blocks.reshape(-1),
                    reduction="mean",
                )
                if codec.use_vae and z_kappa is not None:
                    loss_kl = codec._vmf_kl_divergence(z_kappa)
                else:
                    loss_kl = torch.tensor(0.0, device=device)
                loss = loss_recon + codec.kl_weight * loss_kl
                
                class _FakeOutput:
                    pass
                output = _FakeOutput()
                output.loss_total = loss
                output.loss_recon = loss_recon
                output.loss_kl = loss_kl
            else:
                output = codec(valid_blocks, compute_loss=True)
        
        loss = output.loss_total
        
        # Backward pass
        optimizer.zero_grad()
        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(codec.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(codec.parameters(), args.grad_clip)
            optimizer.step()
        
        # Track metrics
        tracker.update("loss", loss.item())
        tracker.update("loss_recon", output.loss_recon.item())
        tracker.update("loss_kl", output.loss_kl.item())
        
        global_step += 1
        
        if global_step % args.log_every == 0:
            logger.info(
                f"Epoch {epoch} | Step {global_step} | "
                f"Loss={tracker.avg('loss'):.4f} | "
                f"Recon={tracker.avg('loss_recon'):.4f} | "
                f"KL={tracker.avg('loss_kl'):.4f}"
            )
    
    return tracker.summary(), global_step


def main():
    args = parse_args()
    
    # Seed
    torch.manual_seed(args.seed)
    
    # Output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Device
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
        logger.warning("CUDA not available, using CPU")
    
    # Tokenizer (if using real backbone)
    tokenizer = None
    if args.backbone:
        from transformers import AutoTokenizer
        from src.models.backbone import SUPPORTED_BACKBONES
        model_name = SUPPORTED_BACKBONES.get(args.backbone, args.backbone)
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        args.vocab_size = len(tokenizer)
    
    # Build codec
    codec = build_codec(args).to(args.device)
    param_count = get_parameter_count(codec)
    logger.info(f"Codec parameters: {param_count}")
    
    # Build dataset
    dataset = build_dataset(args, tokenizer)
    if isinstance(dataset, ModelGeneratedDataset):
        dataloader = DataLoader(
            dataset, batch_size=args.batch_size, shuffle=True,
            collate_fn=ModelGeneratedDataset.collate_fn,
            num_workers=args.num_workers, drop_last=True,
        )
    else:
        dataloader = create_dataloader(
            dataset, batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    
    # Optimizer
    optimizer = optim.AdamW(
        codec.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    
    # Resume from checkpoint if specified
    start_epoch = 1
    global_step = 0
    best_loss = float("inf")
    if args.resume and Path(args.resume).exists():
        ckpt = load_checkpoint(args.resume, codec, optimizer)
        start_epoch = ckpt.get('epoch', 0) + 1
        global_step = ckpt.get('step', 0)
        metrics = ckpt.get('metrics', {})
        best_loss = metrics.get('loss', float("inf"))
        logger.info(f"Resumed from {args.resume} (epoch {start_epoch - 1}, step {global_step}, best_loss {best_loss:.4f})")
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01,
    )
    
    # Mixed precision scaler
    use_amp = args.mixed_precision and args.device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    
    # Training loop
    logger.info(f"Starting codec training for {args.epochs} epochs (from epoch {start_epoch})")
    
    for epoch in range(start_epoch, args.epochs + 1):
        with Timer(f"Epoch {epoch}", logger):
            epoch_metrics, global_step = train_one_epoch(
                codec, dataloader, optimizer, scaler,
                epoch, args, global_step,
            )
        
        scheduler.step()
        
        # Log epoch summary
        logger.info(f"Epoch {epoch} summary: {epoch_metrics}")
        
        if args.device == "cuda":
            log_gpu_memory(logger)
        
        # Save checkpoint
        if epoch % args.save_every == 0 or epoch == args.epochs:
            save_checkpoint(
                codec, optimizer, epoch, global_step,
                output_dir / f"codec_epoch_{epoch}.pt",
                extra={"metrics": epoch_metrics},
            )
        
        # Save best model
        epoch_loss = epoch_metrics.get("loss", float("inf"))
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            save_checkpoint(
                codec, optimizer, epoch, global_step,
                output_dir / "codec_best.pt",
                extra={"metrics": epoch_metrics},
            )
    
    logger.info(f"Training complete. Best loss: {best_loss:.4f}")
    logger.info(f"Checkpoints saved to {output_dir}")


if __name__ == "__main__":
    main()
