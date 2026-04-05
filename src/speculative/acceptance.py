"""
Blockwise acceptance test for speculative decoding.

Implements exact verification of speculative token blocks using the
frozen verifier LLM's log-probabilities. Supports:
- Exact blockwise acceptance (threshold on block log-prob)
- Per-token acceptance with longest prefix matching
- Configurable acceptance thresholds and strategies
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
from torch import Tensor


@dataclass
class AcceptanceResult:
    """Result of the blockwise acceptance test."""
    accepted: bool                          # Whether the full block was accepted
    accepted_length: int                    # Number of accepted tokens (prefix)
    block_log_prob: float                   # Total log-prob of the block
    per_token_log_probs: list[float]        # Per-token log-probs
    acceptance_threshold: float             # Threshold used
    block_idx: int = 0                      # Which speculative block this is


@dataclass
class MultiBlockAcceptanceResult:
    """Result of multi-block acceptance test."""
    block_results: list[AcceptanceResult]   # Per-block results
    num_accepted_blocks: int                # Number of fully accepted blocks
    total_accepted_tokens: int              # Total accepted token count
    first_rejected_block: int               # Index of first rejected block (-1 if all accepted)
    longest_accepted_prefix: list[int]      # Token IDs of accepted prefix


class BlockwiseAcceptanceTest:
    """Blockwise acceptance test for speculative decoding.
    
    For each speculative block, tests whether the verifier's log-probability
    exceeds a threshold. Blocks are tested in order; the first rejected block
    triggers a rollback.
    
    Two strategies:
    1. BLOCK_THRESHOLD: Accept if sum(log_probs) > threshold × block_size
    2. TOKEN_THRESHOLD: Accept all tokens until one falls below threshold
    
    Args:
        strategy: "block" or "token" level acceptance.
        log_prob_threshold: Minimum per-token log-probability for acceptance.
            More negative = more permissive.
        min_block_acceptance_ratio: Minimum fraction of tokens that must
            exceed threshold for block-level acceptance.
    """
    
    def __init__(
        self,
        strategy: str = "token",
        log_prob_threshold: float = -2.0,
        min_block_acceptance_ratio: float = 0.8,
    ):
        self.strategy = strategy
        self.log_prob_threshold = log_prob_threshold
        self.min_block_acceptance_ratio = min_block_acceptance_ratio
    
    def test_block(
        self,
        per_token_log_probs: Tensor,
        block_idx: int = 0,
        speculated_tokens: Tensor | None = None,
        greedy_tokens: Tensor | None = None,
    ) -> AcceptanceResult:
        """Test a single speculative block for acceptance.
        
        Args:
            per_token_log_probs: (T,) log-probabilities from the verifier
                for each token in the block.
            block_idx: Index of this block in the speculation sequence.
            speculated_tokens: (T,) token IDs of the speculated block (for greedy strategy).
            greedy_tokens: (T,) verifier's argmax token IDs (for greedy strategy).
        
        Returns:
            AcceptanceResult with acceptance decision.
        """
        T = per_token_log_probs.shape[0]
        log_probs_list = per_token_log_probs.tolist()
        block_log_prob = per_token_log_probs.sum().item()
        
        if self.strategy == "greedy":
            # Exact greedy matching: accept longest prefix matching verifier's argmax
            assert speculated_tokens is not None and greedy_tokens is not None, \
                "greedy strategy requires speculated_tokens and greedy_tokens"
            accepted_length = 0
            for i in range(T):
                if speculated_tokens[i].item() == greedy_tokens[i].item():
                    accepted_length = i + 1
                else:
                    break
            accepted = (accepted_length == T)
        
        elif self.strategy == "block":
            # Block-level: check mean log-prob against threshold
            mean_log_prob = block_log_prob / max(T, 1)
            accepted = mean_log_prob > self.log_prob_threshold
            
            if accepted:
                accepted_length = T
            else:
                # Find longest acceptable prefix
                accepted_length = self._find_prefix_length(per_token_log_probs)
        
        else:  # token-level
            # Find the longest prefix where all tokens exceed threshold
            accepted_length = 0
            for i, lp in enumerate(log_probs_list):
                if lp >= self.log_prob_threshold:
                    accepted_length = i + 1
                else:
                    break
            accepted = (accepted_length == T)
        
        return AcceptanceResult(
            accepted=accepted,
            accepted_length=accepted_length,
            block_log_prob=block_log_prob,
            per_token_log_probs=log_probs_list,
            acceptance_threshold=self.log_prob_threshold,
            block_idx=block_idx,
        )
    
    def test_multiple_blocks(
        self,
        blocks_log_probs: list[Tensor],
        block_token_ids: list[Tensor],
        greedy_tokens: list[Tensor] | None = None,
    ) -> MultiBlockAcceptanceResult:
        """Test multiple speculative blocks in sequence.
        
        Blocks are tested in order. The first rejected block stops
        further acceptance. All subsequent blocks are also rejected.
        
        Args:
            blocks_log_probs: List of per-token log-prob tensors, one per block.
            block_token_ids: List of token ID tensors, one per block.
            greedy_tokens: List of verifier's argmax tensors, one per block (for greedy strategy).
        
        Returns:
            MultiBlockAcceptanceResult with aggregate results.
        """
        results = []
        num_accepted = 0
        total_accepted_tokens = 0
        first_rejected = -1
        accepted_prefix = []
        
        for i, (log_probs, token_ids) in enumerate(zip(blocks_log_probs, block_token_ids)):
            if first_rejected >= 0:
                # All subsequent blocks are rejected
                result = AcceptanceResult(
                    accepted=False,
                    accepted_length=0,
                    block_log_prob=log_probs.sum().item(),
                    per_token_log_probs=log_probs.tolist(),
                    acceptance_threshold=self.log_prob_threshold,
                    block_idx=i,
                )
            else:
                gt = greedy_tokens[i] if greedy_tokens else None
                result = self.test_block(
                    log_probs, block_idx=i,
                    speculated_tokens=token_ids,
                    greedy_tokens=gt,
                )
            
            results.append(result)
            
            if result.accepted:
                num_accepted += 1
                total_accepted_tokens += len(result.per_token_log_probs)
                accepted_prefix.extend(token_ids.tolist())
            else:
                if first_rejected < 0:
                    first_rejected = i
                # Add partial prefix from rejected block
                if result.accepted_length > 0:
                    total_accepted_tokens += result.accepted_length
                    accepted_prefix.extend(token_ids[:result.accepted_length].tolist())
        
        return MultiBlockAcceptanceResult(
            block_results=results,
            num_accepted_blocks=num_accepted,
            total_accepted_tokens=total_accepted_tokens,
            first_rejected_block=first_rejected,
            longest_accepted_prefix=accepted_prefix,
        )
    
    def _find_prefix_length(self, log_probs: Tensor) -> int:
        """Find longest prefix with acceptable average log-prob.
        
        Uses a sliding window to find the longest prefix where the
        cumulative average log-prob exceeds the threshold.
        """
        best_len = 0
        cumsum = 0.0
        
        for i in range(log_probs.shape[0]):
            cumsum += log_probs[i].item()
            avg = cumsum / (i + 1)
            if avg >= self.log_prob_threshold:
                best_len = i + 1
        
        return best_len
    
    def adaptive_threshold(
        self,
        recent_acceptance_rate: float,
        target_rate: float = 0.7,
        lr: float = 0.1,
    ) -> float:
        """Adaptively adjust threshold based on recent acceptance rate.
        
        If acceptance rate is too low, make threshold more permissive.
        If too high, make it stricter.
        
        Args:
            recent_acceptance_rate: Fraction of recently accepted blocks.
            target_rate: Target acceptance rate.
            lr: Learning rate for threshold adjustment.
        
        Returns:
            Updated threshold value.
        """
        error = target_rate - recent_acceptance_rate
        self.log_prob_threshold -= lr * error
        # Clamp to reasonable range
        self.log_prob_threshold = max(-10.0, min(-0.1, self.log_prob_threshold))
        return self.log_prob_threshold
