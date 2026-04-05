"""
Distributed training utilities: FSDP wrapping, mixed precision, checkpointing.
"""

from __future__ import annotations

import os
import functools
from typing import Optional, Any
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    CPUOffload,
)
from torch.distributed.fsdp.wrap import (
    size_based_auto_wrap_policy,
    transformer_auto_wrap_policy,
)


def setup_distributed(backend: str = "nccl") -> tuple[int, int, int]:
    """Initialize distributed process group.
    
    Returns:
        (rank, local_rank, world_size)
    """
    if not dist.is_initialized():
        dist.init_process_group(backend=backend)
    
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = dist.get_world_size()
    
    torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size


def cleanup_distributed():
    """Tear down distributed process group."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process() -> bool:
    """Check if current process is rank 0."""
    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def get_mixed_precision_policy(dtype: str = "bf16") -> MixedPrecision:
    """Get FSDP mixed precision policy.
    
    Args:
        dtype: "bf16", "fp16", or "fp32".
    """
    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    compute_dtype = dtype_map.get(dtype, torch.bfloat16)
    
    return MixedPrecision(
        param_dtype=compute_dtype,
        reduce_dtype=compute_dtype,
        buffer_dtype=compute_dtype,
    )


def wrap_with_fsdp(
    model: torch.nn.Module,
    sharding_strategy: str = "FULL_SHARD",
    mixed_precision: str = "bf16",
    cpu_offload: bool = False,
    auto_wrap_min_params: int = 1_000_000,
    transformer_layer_cls: Optional[set] = None,
) -> FSDP:
    """Wrap a model with FSDP for distributed training.
    
    Args:
        model: PyTorch module to wrap.
        sharding_strategy: FSDP sharding strategy name.
        mixed_precision: Mixed precision dtype string.
        cpu_offload: Whether to offload parameters to CPU.
        auto_wrap_min_params: Minimum params for auto-wrapping.
        transformer_layer_cls: Optional set of transformer layer classes.
    
    Returns:
        FSDP-wrapped model.
    """
    strategy_map = {
        "FULL_SHARD": ShardingStrategy.FULL_SHARD,
        "SHARD_GRAD_OP": ShardingStrategy.SHARD_GRAD_OP,
        "NO_SHARD": ShardingStrategy.NO_SHARD,
    }
    strategy = strategy_map.get(sharding_strategy, ShardingStrategy.FULL_SHARD)
    mp_policy = get_mixed_precision_policy(mixed_precision)
    
    if transformer_layer_cls is not None:
        auto_wrap_policy = functools.partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls=transformer_layer_cls,
        )
    else:
        auto_wrap_policy = functools.partial(
            size_based_auto_wrap_policy,
            min_num_params=auto_wrap_min_params,
        )
    
    return FSDP(
        model,
        sharding_strategy=strategy,
        mixed_precision=mp_policy,
        cpu_offload=CPUOffload(offload_params=cpu_offload),
        auto_wrap_policy=auto_wrap_policy,
        device_id=torch.cuda.current_device(),
    )


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    path: str | Path,
    extra: Optional[dict] = None,
):
    """Save a training checkpoint (FSDP-aware).
    
    Args:
        model: The model (possibly FSDP-wrapped).
        optimizer: The optimizer.
        epoch: Current epoch number.
        step: Current global step.
        path: Path to save the checkpoint.
        extra: Extra metadata to save.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # For non-distributed or rank 0
    if is_main_process():
        state = {
            "epoch": epoch,
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }
        if extra:
            state.update(extra)
        torch.save(state, path)


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = "cpu",
) -> dict:
    """Load a training checkpoint.
    
    Returns:
        The full checkpoint dict with metadata.
    """
    path = Path(path)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint


def get_parameter_count(model: torch.nn.Module) -> dict[str, int]:
    """Count total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}
