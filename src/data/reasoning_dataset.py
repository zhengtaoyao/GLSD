"""
Dataset for training the latent codec and drafter on reasoning traces.

Loads chain-of-thought reasoning traces, tokenizes them, segments into
fixed-length blocks, and provides batched training data.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Optional, Any

import torch
from torch import Tensor
from torch.utils.data import Dataset, DataLoader

from src.codec.block_tokenizer import BlockTokenizer, BlockizedTrace


class ReasoningTraceDataset(Dataset):
    """Dataset of reasoning traces for codec/drafter training.
    
    Each sample is a dict with:
    - "prompt": The original question/problem
    - "reasoning": The chain-of-thought reasoning trace
    - "answer": The final answer
    
    The dataset tokenizes and blockizes traces on-the-fly.
    
    Args:
        traces: List of trace dicts.
        tokenizer: HuggingFace tokenizer.
        block_size: Tokens per block.
        max_blocks: Maximum blocks per trace.
        max_length: Maximum total token length.
    """
    
    def __init__(
        self,
        traces: list[dict[str, str]],
        tokenizer: Any,
        block_size: int = 32,
        max_blocks: int = 64,
        max_length: int = 2048,
    ):
        self.traces = traces
        self.tokenizer = tokenizer
        self.block_tokenizer = BlockTokenizer(
            block_size=block_size,
            pad_token_id=tokenizer.pad_token_id or 0,
            max_blocks=max_blocks,
        )
        self.max_length = max_length
        self.block_size = block_size
    
    def __len__(self) -> int:
        return len(self.traces)
    
    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        trace = self.traces[idx]
        
        # Tokenize
        prompt_text = trace.get("prompt", "")
        reasoning_text = trace.get("reasoning", trace.get("solution", ""))
        
        prompt_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        reasoning_ids = self.tokenizer.encode(reasoning_text, add_special_tokens=False)
        
        # Truncate if needed
        total_ids = prompt_ids + reasoning_ids
        if len(total_ids) > self.max_length:
            total_ids = total_ids[:self.max_length]
            reasoning_ids = total_ids[len(prompt_ids):]
        
        # Blockize reasoning trace
        blockized = self.block_tokenizer.blockize(
            reasoning_ids, prompt_length=0,
        )
        
        # Convert to tensors
        blocks_tensor = blockized.to_tensor()   # (num_blocks, block_size)
        
        return {
            "blocks": blocks_tensor,
            "num_blocks": blockized.num_blocks,
            "prompt_ids": torch.tensor(prompt_ids, dtype=torch.long),
        }
    
    @staticmethod
    def collate_fn(batch: list[dict]) -> dict[str, Tensor]:
        """Custom collation for variable-length traces."""
        max_blocks = max(b["num_blocks"] for b in batch)
        block_size = batch[0]["blocks"].shape[-1]
        B = len(batch)
        
        # Pad blocks to max_blocks
        blocks = torch.zeros(B, max_blocks, block_size, dtype=torch.long)
        block_mask = torch.zeros(B, max_blocks, dtype=torch.bool)
        
        # Pad prompts
        max_prompt_len = max(b["prompt_ids"].shape[0] for b in batch)
        prompt_ids = torch.zeros(B, max_prompt_len, dtype=torch.long)
        prompt_mask = torch.zeros(B, max_prompt_len, dtype=torch.bool)
        
        for i, b in enumerate(batch):
            n = b["num_blocks"]
            blocks[i, :n] = b["blocks"]
            block_mask[i, :n] = True
            
            pl = b["prompt_ids"].shape[0]
            prompt_ids[i, :pl] = b["prompt_ids"]
            prompt_mask[i, :pl] = True
        
        return {
            "blocks": blocks,           # (B, max_blocks, block_size)
            "block_mask": block_mask,    # (B, max_blocks)
            "prompt_ids": prompt_ids,    # (B, max_prompt_len)
            "prompt_mask": prompt_mask,  # (B, max_prompt_len)
        }


class SyntheticReasoningDataset(Dataset):
    """Synthetic reasoning dataset for development and testing.
    
    Generates fake reasoning traces using simple arithmetic.
    Useful for debugging the pipeline without downloading real data.
    
    Args:
        num_samples: Number of synthetic samples.
        tokenizer: HuggingFace tokenizer.
        block_size: Tokens per block.
        min_steps: Minimum reasoning steps.
        max_steps: Maximum reasoning steps.
    """
    
    def __init__(
        self,
        num_samples: int = 1000,
        tokenizer: Any = None,
        block_size: int = 32,
        min_steps: int = 3,
        max_steps: int = 10,
    ):
        self.num_samples = num_samples
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.min_steps = min_steps
        self.max_steps = max_steps
        
        # Pre-generate samples
        self.samples = [self._generate_sample(i) for i in range(num_samples)]
    
    def _generate_sample(self, seed: int) -> dict:
        rng = random.Random(seed)
        
        # Generate a multi-step arithmetic problem
        num_steps = rng.randint(self.min_steps, self.max_steps)
        result = rng.randint(1, 100)
        steps = [f"Start with {result}."]
        
        for _ in range(num_steps):
            op = rng.choice(["+", "-", "*"])
            operand = rng.randint(1, 20)
            if op == "+":
                result += operand
                steps.append(f"Add {operand} to get {result}.")
            elif op == "-":
                result -= operand
                steps.append(f"Subtract {operand} to get {result}.")
            else:
                result *= operand
                steps.append(f"Multiply by {operand} to get {result}.")
        
        return {
            "prompt": f"What is the result of the following operations? {steps[0]}",
            "reasoning": " ".join(steps[1:]),
            "answer": str(result),
        }
    
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        sample = self.samples[idx]
        
        if self.tokenizer is None:
            # Dummy tokenization for testing
            prompt_ids = list(range(1, 50))
            reasoning_ids = list(range(50, 50 + self.block_size * 4))
        else:
            prompt_ids = self.tokenizer.encode(
                sample["prompt"], add_special_tokens=False,
            )
            reasoning_ids = self.tokenizer.encode(
                sample["reasoning"], add_special_tokens=False,
            )
        
        # Pad reasoning to multiple of block_size
        pad_len = (self.block_size - len(reasoning_ids) % self.block_size) % self.block_size
        pad_id = self.tokenizer.pad_token_id if self.tokenizer else 0
        reasoning_ids = reasoning_ids + [pad_id] * pad_len
        
        # Create blocks
        num_blocks = len(reasoning_ids) // self.block_size
        blocks = torch.tensor(reasoning_ids, dtype=torch.long).reshape(num_blocks, self.block_size)
        
        return {
            "blocks": blocks,
            "num_blocks": num_blocks,
            "prompt_ids": torch.tensor(prompt_ids, dtype=torch.long),
        }


def _reasoning_collate_fn(batch: list[dict]) -> dict[str, Tensor]:
    """Shared collation for ReasoningTraceDataset and SyntheticReasoningDataset."""
    return ReasoningTraceDataset.collate_fn(batch)


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 16,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> DataLoader:
    """Create a DataLoader with appropriate settings."""
    collate = getattr(dataset, 'collate_fn', None)
    if collate is None and isinstance(dataset, (ReasoningTraceDataset, SyntheticReasoningDataset)):
        collate = _reasoning_collate_fn
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate,
        drop_last=True,
    )
