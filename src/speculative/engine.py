"""
Main speculative decoding engine: proposes, verifies, and manages latent blocks.

This is the central inference module that orchestrates:
1. Latent block proposal via the flow-matching drafter
2. Block decoding via the codec
3. Parallel verification via the frozen verifier
4. Acceptance testing and rollback management
5. Iterative generation until completion

Pipeline per step:
    prompt → [codec.encode(history)] → drafter.generate(context) → [codec.decode(blocks)]
    → verifier.verify(prefix, decoded_blocks) → acceptance_test → accept/rollback
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import torch
from torch import Tensor

from src.codec.latent_vae import LatentReasoningCodec
from src.drafter.flow_matching import FlowMatchingDrafter
from src.speculative.verifier import SpeculativeVerifier
from src.speculative.acceptance import BlockwiseAcceptanceTest, MultiBlockAcceptanceResult
from src.speculative.rollback import RollbackManager
from src.utils.manifold import project_to_sphere
from src.utils.logging import get_logger, MetricTracker, Timer

logger = get_logger(__name__)


def _find_first_eos(tokens: Tensor, eos_ids: list[int]) -> int:
    """Find the position of the first EOS token in a 1-D tensor.
    
    Returns the index of the first EOS token,  or -1 if none found.
    """
    if not eos_ids:
        return -1
    mask = torch.zeros_like(tokens, dtype=torch.bool)
    for eid in eos_ids:
        mask |= (tokens == eid)
    if mask.any():
        return mask.nonzero(as_tuple=True)[0][0].item()
    return -1


@dataclass
class SpeculativeDecodingConfig:
    """Configuration for the speculative decoding engine."""
    max_new_tokens: int = 512            # Maximum total new tokens to generate
    num_speculative_blocks: int = 4      # Blocks to speculate per step
    block_size: int = 32                 # Tokens per block
    acceptance_strategy: str = "greedy"  # "greedy", "block", or "token"
    log_prob_threshold: float = -3.0     # Acceptance threshold (for block/token strategy)
    ode_steps: int = 50                  # ODE solver steps for drafter
    temperature: float = 0.0             # Verifier temperature (0 = greedy)
    max_rollbacks: int = 200             # Max rollbacks before fallback to AR
    adaptive_threshold: bool = False     # Adaptively adjust acceptance threshold
    early_stop_on_eos: bool = True       # Stop on EOS token
    use_kv_cache: bool = True            # Use KV-cache for efficient verification
    verbose: bool = False                # Detailed logging


@dataclass
class GenerationResult:
    """Result of speculative generation."""
    output_ids: Tensor                      # Generated token IDs
    output_text: Optional[str] = None       # Decoded text
    num_tokens: int = 0                     # Number of generated tokens
    wall_time: float = 0.0                  # Wall-clock time in seconds
    num_verifier_calls: int = 0             # Total forward passes through verifier
    num_drafter_calls: int = 0              # Total drafter generation calls
    num_rollbacks: int = 0                  # Total rollbacks
    tokens_per_second: float = 0.0          # Token throughput
    avg_accepted_blocks: float = 0.0        # Average blocks accepted per speculation
    avg_accepted_tokens: float = 0.0        # Average tokens accepted per speculation
    rollback_stats: Optional[dict] = None   # Detailed rollback statistics
    memory_peak_gb: float = 0.0             # Peak GPU memory usage


class SpeculativeDecodingEngine:
    """Main engine for latent speculative decoding.
    
    Orchestrates the full speculative decoding pipeline:
    1. Use the drafter to generate future latent blocks on S^{d-1}
    2. Decode latent blocks into token sequences via the codec
    3. Verify decoded tokens in parallel using the frozen verifier
    4. Accept or reject based on the acceptance test
    5. Handle rollback and correction on rejection
    
    Args:
        codec: Latent reasoning codec (encoder + decoder).
        drafter: Flow-matching latent drafter.
        verifier: Frozen verifier LLM wrapper.
        config: Engine configuration.
    """
    
    def __init__(
        self,
        codec: LatentReasoningCodec,
        drafter: FlowMatchingDrafter,
        verifier: SpeculativeVerifier,
        config: SpeculativeDecodingConfig,
    ):
        self.codec = codec
        self.drafter = drafter
        self.verifier = verifier
        self.config = config
        
        self.acceptance_test = BlockwiseAcceptanceTest(
            strategy=config.acceptance_strategy,
            log_prob_threshold=config.log_prob_threshold,
        )
        
        self.rollback_manager = RollbackManager(
            codec=codec,
            block_size=config.block_size,
        )
        
        self.metrics = MetricTracker()
        self.strategy_is_greedy = config.acceptance_strategy == "greedy"
    
    @torch.no_grad()
    def generate(
        self,
        prompt_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        max_new_tokens: Optional[int] = None,
    ) -> GenerationResult:
        """Generate tokens using latent speculative decoding.
        
        Uses KV-cache to avoid re-processing the prefix on each verification.
        
        Args:
            prompt_ids: (B, T_prompt) prompt token IDs. B must be 1 for now.
            attention_mask: (B, T_prompt) attention mask.
            max_new_tokens: Override for max new tokens.
        
        Returns:
            GenerationResult with generated tokens and statistics.
        """
        max_tokens = max_new_tokens or self.config.max_new_tokens
        B = prompt_ids.shape[0]
        assert B == 1, "Batch size > 1 not yet supported for speculative generation."
        
        device = prompt_ids.device
        start_time = time.perf_counter()
        
        # Initialize state
        current_prefix = prompt_ids.clone()
        latent_history = []        # List of accepted latent vectors
        total_new_tokens = 0
        num_verifier_calls = 0
        num_drafter_calls = 0
        num_rollbacks_count = 0
        
        # Get ALL EOS token IDs from the model's generation config.
        # Some models (e.g. Qwen2.5) have multiple EOS tokens.
        gen_cfg = getattr(self.verifier.backbone.model, 'generation_config', None)
        if gen_cfg is not None and hasattr(gen_cfg, 'eos_token_id') and gen_cfg.eos_token_id is not None:
            eos_ids = gen_cfg.eos_token_id
            if isinstance(eos_ids, int):
                eos_ids = [eos_ids]
        else:
            tok_eos = self.verifier.backbone.tokenizer.eos_token_id
            eos_ids = [tok_eos] if tok_eos is not None else []
        
        self.rollback_manager.reset_stats()
        
        # Encode prompt tokens into latent blocks for drafter conditioning.
        # This gives the drafter information about WHAT question is being solved.
        prompt_latent_blocks = self._encode_prompt_latents(prompt_ids, device)
        
        # Initialize KV-cache for the prompt
        use_cache = self.config.use_kv_cache
        if use_cache:
            self.verifier.prefill_prompt(prompt_ids, attention_mask)
            cached_prefix_len = prompt_ids.shape[1]
        
        # Warm start: generate initial blocks using AR to build drafter context.
        # The drafter needs real encoded answer blocks as context (not prompt tokens).
        warm_start_blocks = self.config.num_speculative_blocks  # 4 blocks of context
        warm_start_tokens = warm_start_blocks * self.config.block_size
        if warm_start_tokens > 0 and warm_start_tokens < max_tokens:
            # Use sequential AR generation that builds KV cache incrementally.
            # This avoids numerical divergence from a parallel re-prefill.
            if use_cache:
                warm_ids = self.verifier.generate_ar_with_cache(
                    num_tokens=warm_start_tokens,
                    temperature=self.config.temperature,
                )
                cached_prefix_len = self.verifier._cached_seq_len
            else:
                warm_ids = self.verifier.generate_correction(
                    prefix_ids=current_prefix,
                    num_tokens=warm_start_tokens,
                    temperature=self.config.temperature,
                )
            num_verifier_calls += 1
            if warm_ids.shape[1] > 0:
                current_prefix = torch.cat([current_prefix, warm_ids], dim=1)
                total_new_tokens = current_prefix.shape[1] - prompt_ids.shape[1]
                
                # Encode the warm-start blocks as initial latent history
                for b in range(warm_start_blocks):
                    start = b * self.config.block_size
                    end = start + self.config.block_size
                    if end <= warm_ids.shape[1]:
                        block_ids = warm_ids[:, start:end]
                        z, _, _ = self.codec.encode(block_ids)
                        latent_history.append(z)
                
                # Check for EOS in warm-start tokens
                if self.config.early_stop_on_eos and eos_ids:
                    new_tokens = current_prefix[0, prompt_ids.shape[1]:]
                    eos_pos = _find_first_eos(new_tokens, eos_ids)
                    if eos_pos >= 0:
                        total_new_tokens = eos_pos + 1
                        current_prefix = current_prefix[:, :prompt_ids.shape[1] + total_new_tokens]
                        wall_time = time.perf_counter() - start_time
                        tokens_per_second = total_new_tokens / max(wall_time, 1e-8)
                        output_text = None
                        if self.verifier.backbone.tokenizer is not None:
                            output_ids = current_prefix[0, prompt_ids.shape[1]:]
                            output_text = self.verifier.backbone.tokenizer.decode(
                                output_ids, skip_special_tokens=True,
                            )
                        return GenerationResult(
                            output_ids=current_prefix[:, prompt_ids.shape[1]:],
                            output_text=output_text,
                            num_tokens=total_new_tokens,
                            wall_time=wall_time,
                            num_verifier_calls=num_verifier_calls,
                            num_drafter_calls=num_drafter_calls,
                            num_rollbacks=num_rollbacks_count,
                            tokens_per_second=tokens_per_second,
                        )
        
        while total_new_tokens < max_tokens:
            if num_rollbacks_count >= self.config.max_rollbacks:
                if self.config.verbose:
                    logger.warning("Max rollbacks reached, falling back to AR.")
                # Fall back to AR for remaining tokens.
                # Use sequential cache-aware generation when cache is available
                # to keep numerical consistency with the tokens generated so far.
                remaining = max_tokens - total_new_tokens
                if use_cache and self.verifier._kv_cache is not None:
                    fallback_ids = self.verifier.generate_ar_with_cache(
                        num_tokens=remaining,
                        temperature=self.config.temperature,
                    )
                    cached_prefix_len = self.verifier._cached_seq_len
                else:
                    fallback_ids = self.verifier.generate_correction(
                        prefix_ids=current_prefix,
                        num_tokens=remaining,
                        temperature=self.config.temperature,
                    )
                num_verifier_calls += 1
                if fallback_ids.shape[1] > 0:
                    current_prefix = torch.cat([current_prefix, fallback_ids], dim=1)
                    total_new_tokens = current_prefix.shape[1] - prompt_ids.shape[1]
                    # Trim at EOS if present
                    if self.config.early_stop_on_eos and eos_ids:
                        new_tokens = current_prefix[0, prompt_ids.shape[1]:]
                        eos_pos = _find_first_eos(new_tokens, eos_ids)
                        if eos_pos >= 0:
                            total_new_tokens = eos_pos + 1
                            current_prefix = current_prefix[:, :prompt_ids.shape[1] + total_new_tokens]
                break
            
            # Step 1: Prepare context for drafter
            context_latents, context_mask = self._prepare_context(
                current_prefix, latent_history, device,
                prompt_latent_blocks=prompt_latent_blocks,
            )
            
            # Step 2: Generate speculative latent blocks with drafter
            with Timer("drafter_generate"):
                speculated_latents = self.drafter.generate(
                    context_latents=context_latents,
                    context_mask=context_mask,
                    num_blocks=self.config.num_speculative_blocks,
                    n_ode_steps=self.config.ode_steps,
                    batch_size=B,
                )   # (B, K, latent_dim)
            num_drafter_calls += 1
            
            # Step 3: Decode latent blocks into token sequences
            decoded_logits = self.codec.decode(speculated_latents)   # (B, K, block_size, V)
            speculated_token_ids = decoded_logits.argmax(dim=-1)     # (B, K, block_size)
            
            # Split into list of blocks
            K = speculated_token_ids.shape[1]
            block_list = [speculated_token_ids[:, k] for k in range(K)]
            
            # Step 4: Verify all blocks
            if use_cache:
                # Forward only new tokens since cache + speculated tokens
                new_since_cache = current_prefix[:, cached_prefix_len:]
                per_block_log_probs, per_block_greedy, full_lp, new_cache = (
                    self.verifier.verify_blocks_cached(
                        new_tokens_since_cache=new_since_cache,
                        speculated_blocks=block_list,
                    )
                )
            else:
                per_block_log_probs, per_block_greedy, _ = self.verifier.verify_blocks(
                    prefix_ids=current_prefix,
                    speculated_blocks=block_list,
                )
                new_cache = None
            num_verifier_calls += 1
            
            # Step 5: Run acceptance test (with greedy tokens for exact matching)
            acceptance_result = self.acceptance_test.test_multiple_blocks(
                blocks_log_probs=[lp.squeeze(0) for lp in per_block_log_probs],
                block_token_ids=[bid.squeeze(0) for bid in block_list],
                greedy_tokens=[gt.squeeze(0) for gt in per_block_greedy],
            )
            
            # Step 6: Handle acceptance / rollback with inline correction
            # In greedy mode, use verifier's own greedy tokens as correction
            # instead of a separate generate_correction call
            if acceptance_result.first_rejected_block < 0:
                # All blocks accepted!
                updated_prefix, accepted_latents, _ = self.rollback_manager.process_acceptance(
                    acceptance_result, block_list, current_prefix,
                )
                current_prefix = updated_prefix
                total_new_tokens = current_prefix.shape[1] - prompt_ids.shape[1]
                
                # Use the original drafted latents instead of re-encoding
                for k in range(K):
                    latent_history.append(speculated_latents[:, k])
                
                # Update cache to include all accepted tokens
                if use_cache and new_cache is not None:
                    self.verifier.update_cache(new_cache, current_prefix.shape[1])
                    cached_prefix_len = current_prefix.shape[1]
                
                if self.config.verbose:
                    logger.info(
                        f"All {K} blocks accepted. "
                        f"Total tokens: {total_new_tokens}"
                    )
            else:
                # Some blocks rejected — rollback + inline correction
                num_rollbacks_count += 1
                
                # For greedy strategy: use verifier's argmax token at the first
                # rejection point as the inline correction (1 token). This avoids
                # an expensive separate generate_correction call.
                # For block/token strategy: generate a full correction block.
                
                accepted_tokens = acceptance_result.longest_accepted_prefix
                
                if self.strategy_is_greedy:
                    # Inline correction: append accepted tokens + 1 correction token
                    # The correction token is the verifier's greedy choice at the
                    # first rejected position
                    first_rej_block = acceptance_result.first_rejected_block
                    first_rej_result = acceptance_result.block_results[first_rej_block]
                    n_accepted_in_block = first_rej_result.accepted_length
                    
                    # Get the verifier's greedy token at the rejection point
                    correction_token = per_block_greedy[first_rej_block].squeeze(0)[n_accepted_in_block]
                    
                    # Build the corrected prefix
                    if len(accepted_tokens) > 0:
                        acc_tensor = torch.tensor(
                            [accepted_tokens], device=device, dtype=current_prefix.dtype,
                        )
                        current_prefix = torch.cat([current_prefix, acc_tensor], dim=1)
                    
                    # Append the single correction token
                    corr_tensor = correction_token.view(1, 1).to(device=device, dtype=current_prefix.dtype)
                    current_prefix = torch.cat([current_prefix, corr_tensor], dim=1)
                    total_new_tokens = current_prefix.shape[1] - prompt_ids.shape[1]
                    
                    # Trim the cache from the verify call to keep only the
                    # accepted portion, then process the correction token
                    # through the model to extend the cache incrementally.
                    # This avoids numerical divergence from a full re-prefill.
                    if use_cache and new_cache is not None:
                        n_new_since = new_since_cache.shape[1] if new_since_cache.shape[1] > 0 else 0
                        total_spec_keep = first_rej_block * self.config.block_size + n_accepted_in_block
                        keep_len = cached_prefix_len + n_new_since + total_spec_keep
                        self.verifier.update_cache(new_cache, keep_len)
                        self.verifier._cached_seq_len = keep_len
                        # Re-derive _last_prompt_logit: the logit that predicts
                        # the correction token is at index n_new_since +
                        # total_spec_keep in the all_logits tensor. But we only
                        # have per_block data. Instead, forward the correction
                        # token through the model to get the exact next logit.
                        self.verifier.forward_correction_token(corr_tensor)
                        cached_prefix_len = self.verifier._cached_seq_len
                    
                    # Update latent history for accepted full blocks
                    n_accepted_full = acceptance_result.num_accepted_blocks
                    for k in range(n_accepted_full):
                        latent_history.append(speculated_latents[:, k])
                    
                    # Update rollback stats
                    self.rollback_manager.stats.update(acceptance_result, self.config.block_size)
                    
                else:
                    # Block/token strategy: generate full correction block
                    if len(accepted_tokens) > 0:
                        acc_tensor = torch.tensor(
                            [accepted_tokens], device=device, dtype=current_prefix.dtype,
                        )
                        correction_prefix = torch.cat([current_prefix, acc_tensor], dim=1)
                    else:
                        correction_prefix = current_prefix
                    
                    # Update cache before correction
                    if use_cache and new_cache is not None:
                        keep_len = correction_prefix.shape[1]
                        self.verifier.update_cache(new_cache, keep_len)
                        cached_prefix_len = keep_len
                    
                    correction_ids = self.verifier.generate_correction(
                        prefix_ids=correction_prefix,
                        num_tokens=self.config.block_size,
                        temperature=self.config.temperature,
                    )
                    num_verifier_calls += 1
                    
                    updated_prefix, accepted_latents, correction_latent = (
                        self.rollback_manager.process_acceptance(
                            acceptance_result, block_list, current_prefix,
                            correction_ids=correction_ids,
                        )
                    )
                    current_prefix = updated_prefix
                    total_new_tokens = current_prefix.shape[1] - prompt_ids.shape[1]
                    
                    n_accepted = acceptance_result.num_accepted_blocks
                    for k in range(n_accepted):
                        latent_history.append(speculated_latents[:, k])
                    if correction_latent is not None:
                        latent_history.append(correction_latent)
                    
                    # Reset cache after correction
                    if use_cache:
                        self.verifier.prefill_prompt(current_prefix)
                        cached_prefix_len = current_prefix.shape[1]
                
                if self.config.verbose:
                    logger.info(
                        f"Rejected at block {acceptance_result.first_rejected_block}. "
                        f"Accepted {acceptance_result.total_accepted_tokens} tokens. "
                        f"Total tokens: {total_new_tokens}"
                    )
                
                # Adaptive threshold (for non-greedy strategies)
                if self.config.adaptive_threshold and not self.strategy_is_greedy:
                    recent_rate = acceptance_result.num_accepted_blocks / K
                    self.acceptance_test.adaptive_threshold(recent_rate)
            
            # Check for EOS in the generated tokens
            if self.config.early_stop_on_eos and eos_ids:
                new_tokens = current_prefix[0, prompt_ids.shape[1]:]
                eos_pos = _find_first_eos(new_tokens, eos_ids)
                if eos_pos >= 0:
                    total_new_tokens = eos_pos + 1
                    current_prefix = current_prefix[:, :prompt_ids.shape[1] + total_new_tokens]
                    break
        
        # Compute final statistics
        wall_time = time.perf_counter() - start_time
        tokens_per_second = total_new_tokens / max(wall_time, 1e-8)
        
        # Peak memory
        memory_peak = 0.0
        if torch.cuda.is_available():
            memory_peak = torch.cuda.max_memory_allocated() / 1e9
        
        rollback_stats = self.rollback_manager.get_stats()
        
        # Decode text
        output_text = None
        if self.verifier.backbone.tokenizer is not None:
            output_ids = current_prefix[0, prompt_ids.shape[1]:]
            output_text = self.verifier.backbone.tokenizer.decode(
                output_ids, skip_special_tokens=True,
            )
        
        return GenerationResult(
            output_ids=current_prefix[:, prompt_ids.shape[1]:],
            output_text=output_text,
            num_tokens=total_new_tokens,
            wall_time=wall_time,
            num_verifier_calls=num_verifier_calls,
            num_drafter_calls=num_drafter_calls,
            num_rollbacks=num_rollbacks_count,
            tokens_per_second=tokens_per_second,
            avg_accepted_blocks=rollback_stats["avg_accepted_blocks"],
            avg_accepted_tokens=rollback_stats["avg_accepted_tokens"],
            rollback_stats=rollback_stats,
            memory_peak_gb=memory_peak,
        )
    
    def _prepare_context(
        self,
        prefix_ids: Tensor,
        latent_history: list[Tensor],
        device: torch.device,
        prompt_latent_blocks: Optional[Tensor] = None,
    ) -> tuple[Optional[Tensor], Optional[Tensor]]:
        """Prepare conditioning context for the drafter.
        
        Combines prompt latent blocks and accepted latent history into
        a context tensor for cross-attention.
        
        Args:
            prefix_ids: Current prefix token IDs.
            latent_history: List of accepted latent vectors.
            device: Torch device.
            prompt_latent_blocks: (B, P, latent_dim) encoded prompt blocks.
        
        Returns:
            context_latents: (B, M, latent_dim) or None.
            context_mask: (B, M) or None.
        """
        parts = []
        
        # Add prompt latent blocks first (for prompt conditioning)
        if prompt_latent_blocks is not None:
            parts.append(prompt_latent_blocks)
        
        if len(latent_history) == 0 and len(parts) == 0:
            # No history and no prompt blocks — encode the prefix directly
            T = prefix_ids.shape[1]
            if T >= self.config.block_size:
                last_block = prefix_ids[:, -self.config.block_size:]
                z, _, _ = self.codec.encode(last_block)
                return z.unsqueeze(1), None   # (B, 1, latent_dim)
            return None, None
        
        if len(latent_history) > 0:
            # Stack latent history
            max_ctx = self.drafter.dit.config.max_context_blocks
            # Reserve space for prompt blocks
            prompt_blocks_count = prompt_latent_blocks.shape[1] if prompt_latent_blocks is not None else 0
            max_history = max(1, max_ctx - prompt_blocks_count)
            history = latent_history[-max_history:]
            parts.append(torch.stack(history, dim=1))
        
        if len(parts) == 0:
            return None, None
        
        context = torch.cat(parts, dim=1)  # (B, P + M, latent_dim)
        return context, None
    
    @torch.no_grad()
    def _encode_prompt_latents(self, prompt_ids: Tensor, device: torch.device) -> Optional[Tensor]:
        """Encode prompt tokens into latent blocks using the codec.
        
        Splits the prompt into blocks of block_size and encodes each
        through the codec encoder, giving the drafter information about
        what question is being solved.
        
        Args:
            prompt_ids: (B, T_prompt) prompt token IDs.
            device: Torch device.
        
        Returns:
            prompt_latents: (B, P, latent_dim) or None if prompt too short.
        """
        from src.utils.manifold import project_to_sphere
        
        T = prompt_ids.shape[1]
        bs = self.config.block_size
        
        if T < bs:
            return None
        
        n_blocks = T // bs
        # Take the last few blocks (most informative part of the prompt)
        max_prompt_blocks = 8  # Limit prompt blocks
        if n_blocks > max_prompt_blocks:
            # Use last max_prompt_blocks blocks
            start = T - max_prompt_blocks * bs
            prompt_tokens = prompt_ids[:, start:]
            n_blocks = max_prompt_blocks
        else:
            prompt_tokens = prompt_ids[:, :n_blocks * bs]
        
        # Reshape into blocks
        blocks = prompt_tokens.reshape(prompt_ids.shape[0], n_blocks, bs)
        
        # Encode each block through the codec
        all_latents = []
        for b in range(n_blocks):
            z, _, _ = self.codec.encode(blocks[:, b])  # (B, latent_dim)
            z = project_to_sphere(z)
            all_latents.append(z)
        
        return torch.stack(all_latents, dim=1)  # (B, n_blocks, latent_dim)


class BaselineGreedyDecoder:
    """Baseline greedy/AR decoder for comparison.
    
    Standard autoregressive decoding without speculation.
    """
    
    def __init__(self, verifier: SpeculativeVerifier):
        self.verifier = verifier
    
    @torch.no_grad()
    def generate(
        self,
        prompt_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ) -> GenerationResult:
        """Generate tokens via standard AR decoding."""
        start_time = time.perf_counter()
        
        output_ids = self.verifier.backbone.generate_tokens(
            input_ids=prompt_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        
        wall_time = time.perf_counter() - start_time
        num_tokens = output_ids.shape[1]
        
        output_text = None
        if self.verifier.backbone.tokenizer is not None:
            output_text = self.verifier.backbone.tokenizer.decode(
                output_ids[0], skip_special_tokens=True,
            )
        
        memory_peak = 0.0
        if torch.cuda.is_available():
            memory_peak = torch.cuda.max_memory_allocated() / 1e9
        
        return GenerationResult(
            output_ids=output_ids,
            output_text=output_text,
            num_tokens=num_tokens,
            wall_time=wall_time,
            num_verifier_calls=1,
            num_drafter_calls=0,
            num_rollbacks=0,
            tokens_per_second=num_tokens / max(wall_time, 1e-8),
            avg_accepted_blocks=0.0,
            avg_accepted_tokens=0.0,
            rollback_stats=None,
            memory_peak_gb=memory_peak,
        )
