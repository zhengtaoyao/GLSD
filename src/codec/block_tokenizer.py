"""
Block tokenizer: segment chain-of-thought reasoning traces into fixed-length
token blocks for the latent autoencoder.

The block tokenizer takes a reasoning trace (list of token IDs) and splits it
into non-overlapping blocks of a fixed size. Each block becomes one latent
vector in the codec's latent space.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
from torch import Tensor
from transformers import PreTrainedTokenizer


@dataclass
class ReasoningBlock:
    """A single block of reasoning tokens."""
    token_ids: list[int]
    block_idx: int
    is_padded: bool = False
    pad_length: int = 0


@dataclass  
class BlockizedTrace:
    """A full reasoning trace segmented into blocks."""
    blocks: list[ReasoningBlock]
    prompt_ids: list[int]
    original_length: int
    block_size: int
    num_blocks: int
    
    def to_tensor(self, device: str | torch.device = "cpu") -> Tensor:
        """Convert all blocks to a (num_blocks, block_size) tensor."""
        return torch.tensor(
            [b.token_ids for b in self.blocks],
            dtype=torch.long,
            device=device,
        )


class BlockTokenizer:
    """Segment reasoning traces into fixed-length token blocks.
    
    Given a tokenized reasoning trace, this class:
    1. Optionally separates the prompt prefix from the reasoning suffix.
    2. Splits the reasoning portion into non-overlapping blocks of `block_size` tokens.
    3. Pads the last block if needed.
    4. Can reconstruct the original trace from blocks.
    
    Args:
        block_size: Number of tokens per block.
        pad_token_id: Token ID used for padding incomplete blocks.
        max_blocks: Maximum number of blocks to keep (truncate if exceeded).
        include_prompt: Whether to include prompt tokens in the first block(s).
    """
    
    def __init__(
        self,
        block_size: int = 32,
        pad_token_id: int = 0,
        max_blocks: int = 64,
        include_prompt: bool = False,
    ):
        self.block_size = block_size
        self.pad_token_id = pad_token_id
        self.max_blocks = max_blocks
        self.include_prompt = include_prompt
    
    def blockize(
        self,
        token_ids: list[int],
        prompt_length: int = 0,
    ) -> BlockizedTrace:
        """Segment a token sequence into blocks.
        
        Args:
            token_ids: Full token sequence (prompt + reasoning).
            prompt_length: Number of tokens belonging to the prompt prefix.
                If 0, the entire sequence is treated as reasoning.
        
        Returns:
            BlockizedTrace with segmented blocks.
        """
        if self.include_prompt or prompt_length == 0:
            reasoning_ids = token_ids
            prompt_ids = []
        else:
            prompt_ids = token_ids[:prompt_length]
            reasoning_ids = token_ids[prompt_length:]
        
        original_length = len(reasoning_ids)
        
        # Split into blocks
        blocks = []
        for i in range(0, len(reasoning_ids), self.block_size):
            chunk = reasoning_ids[i : i + self.block_size]
            is_padded = len(chunk) < self.block_size
            pad_length = self.block_size - len(chunk)
            
            if is_padded:
                chunk = chunk + [self.pad_token_id] * pad_length
            
            blocks.append(ReasoningBlock(
                token_ids=chunk,
                block_idx=len(blocks),
                is_padded=is_padded,
                pad_length=pad_length,
            ))
        
        # Truncate if too many blocks
        if len(blocks) > self.max_blocks:
            blocks = blocks[: self.max_blocks]
        
        return BlockizedTrace(
            blocks=blocks,
            prompt_ids=prompt_ids,
            original_length=original_length,
            block_size=self.block_size,
            num_blocks=len(blocks),
        )
    
    def deblockize(
        self,
        trace: BlockizedTrace,
        strip_padding: bool = True,
    ) -> list[int]:
        """Reconstruct token sequence from blocks.
        
        Args:
            trace: BlockizedTrace to reconstruct.
            strip_padding: Whether to remove padding from the last block.
        
        Returns:
            Reconstructed token ID list.
        """
        tokens = list(trace.prompt_ids)
        
        for block in trace.blocks:
            if strip_padding and block.is_padded:
                tokens.extend(block.token_ids[: self.block_size - block.pad_length])
            else:
                tokens.extend(block.token_ids)
        
        return tokens
    
    def batch_blockize(
        self,
        batch_token_ids: list[list[int]],
        prompt_lengths: Optional[list[int]] = None,
    ) -> list[BlockizedTrace]:
        """Blockize a batch of token sequences.
        
        Args:
            batch_token_ids: List of token sequences.
            prompt_lengths: Optional list of prompt lengths per sequence.
        
        Returns:
            List of BlockizedTrace objects.
        """
        if prompt_lengths is None:
            prompt_lengths = [0] * len(batch_token_ids)
        
        return [
            self.blockize(ids, pl)
            for ids, pl in zip(batch_token_ids, prompt_lengths)
        ]
    
    def collate_blocks(
        self,
        traces: list[BlockizedTrace],
        device: str | torch.device = "cpu",
    ) -> tuple[Tensor, Tensor]:
        """Collate multiple traces into a batched tensor.
        
        Pads to the maximum number of blocks in the batch.
        
        Returns:
            blocks: (B, max_num_blocks, block_size) tensor of token IDs.
            mask: (B, max_num_blocks) boolean mask (True = valid block).
        """
        max_num_blocks = max(t.num_blocks for t in traces)
        B = len(traces)
        
        blocks = torch.full(
            (B, max_num_blocks, self.block_size),
            fill_value=self.pad_token_id,
            dtype=torch.long,
            device=device,
        )
        mask = torch.zeros(B, max_num_blocks, dtype=torch.bool, device=device)
        
        for i, trace in enumerate(traces):
            n = trace.num_blocks
            blocks[i, :n] = trace.to_tensor(device)
            mask[i, :n] = True
        
        return blocks, mask
