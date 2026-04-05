"""
Verifier wrapper for speculative decoding.

Wraps the frozen LLM backbone with speculative-decoding-specific
verification logic: computing per-block log-probabilities, managing
KV-cache for efficient verification, and generating corrections.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from src.models.backbone import VerifierBackbone, BackboneConfig


class SpeculativeVerifier:
    """Verifier for speculative decoding using a frozen LLM.
    
    Efficiently verifies speculative token blocks by:
    1. Pre-computing prompt KV cache (prefill)
    2. Computing log-probabilities for speculated tokens using KV cache
    3. Splitting log-probs into per-block segments 
    4. Using the acceptance test to determine which blocks to keep
    5. Trimming the cache on rollback
    
    Args:
        backbone: The frozen LLM backbone.
        block_size: Token block size (must match the codec).
    """
    
    def __init__(self, backbone: VerifierBackbone, block_size: int = 32):
        self.backbone = backbone
        self.block_size = block_size
        self._kv_cache = None
        self._cached_seq_len = 0
        self._last_prompt_logit = None  # Logit for predicting first token after cached prefix
    
    def reset_cache(self):
        """Reset the KV cache."""
        self._kv_cache = None
        self._cached_seq_len = 0
        self._last_prompt_logit = None

    @torch.no_grad()
    def generate_ar_with_cache(
        self,
        num_tokens: int,
        temperature: float = 0.0,
    ) -> Tensor:
        """Generate tokens auto-regressively while maintaining the KV cache.

        Unlike generate_correction (which delegates to model.generate and
        discards the KV cache), this method extends the existing cache one
        token at a time so that the cache state is always consistent with
        sequential AR decoding.  This avoids numerical divergence from
        re-prefilling the cache in parallel.

        Must be called after prefill_prompt().

        Args:
            num_tokens: Number of tokens to generate.
            temperature: Sampling temperature (0 = deterministic greedy).

        Returns:
            generated_ids: (B, num_tokens) newly generated token IDs.
        """
        assert self._kv_cache is not None, (
            "Must call prefill_prompt() before generate_ar_with_cache()"
        )

        eos_id = self.backbone.tokenizer.eos_token_id
        # Also check generation config for multiple EOS tokens
        gen_cfg = getattr(self.backbone.model, 'generation_config', None)
        if gen_cfg is not None and hasattr(gen_cfg, 'eos_token_id') and gen_cfg.eos_token_id is not None:
            eos_ids = gen_cfg.eos_token_id
            if isinstance(eos_ids, int):
                eos_ids = {eos_ids}
            else:
                eos_ids = set(eos_ids)
        else:
            eos_ids = {eos_id} if eos_id is not None else set()
        device = self._last_prompt_logit.device

        tokens: list[Tensor] = []
        for _ in range(num_tokens):
            # Greedy decode
            if temperature == 0.0:
                next_token = self._last_prompt_logit.argmax(dim=-1)  # (B,)
            else:
                probs = torch.softmax(self._last_prompt_logit / temperature, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)

            next_token_2d = next_token.unsqueeze(1)  # (B, 1)
            tokens.append(next_token_2d)

            # Check EOS (support multiple EOS token IDs)
            if eos_ids and next_token.item() in eos_ids:
                break

            outputs = self.backbone.model(
                input_ids=next_token_2d,
                past_key_values=self._kv_cache,
                use_cache=True,
            )

            self._kv_cache = outputs.past_key_values
            self._last_prompt_logit = outputs.logits[:, -1]  # (B, V)
            self._cached_seq_len += 1

        return torch.cat(tokens, dim=1)  # (B, num_tokens)

    @torch.no_grad()
    def forward_correction_token(self, token: Tensor) -> None:
        """Process a single correction token through the model to extend the KV
        cache.

        After trimming the cache following a rejected speculation, this method
        feeds the chosen correction token so that the cache and
        ``_last_prompt_logit`` are consistent for the next verify call.

        Args:
            token: (B, 1) correction token ID.
        """
        assert self._kv_cache is not None, "KV cache must exist"

        outputs = self.backbone.model(
            input_ids=token,
            past_key_values=self._kv_cache,
            use_cache=True,
        )

        self._kv_cache = outputs.past_key_values
        self._last_prompt_logit = outputs.logits[:, -1]
        self._cached_seq_len += 1
    
    @torch.no_grad()
    def prefill_prompt(self, prompt_ids: Tensor, attention_mask: Optional[Tensor] = None):
        """Pre-compute and cache the prompt's KV values.
        
        Must be called before verify_blocks_cached() in the generation loop.
        
        Args:
            prompt_ids: (B, T_prompt) prompt token IDs.
            attention_mask: (B, T_prompt) attention mask.
        """
        last_logit, cache = self.backbone.prefill(prompt_ids, attention_mask)
        self._kv_cache = cache
        self._cached_seq_len = prompt_ids.shape[1]
        self._last_prompt_logit = last_logit  # (B, V)
    
    @torch.no_grad()
    def verify_blocks_cached(
        self,
        new_tokens_since_cache: Tensor,
        speculated_blocks: list[Tensor],
    ) -> tuple[list[Tensor], Tensor, tuple]:
        """Verify speculative blocks using cached KV from the prompt.
        
        Instead of re-processing the full prefix, this uses the cached KV
        and only forwards the new tokens + speculated tokens.
        
        Args:
            new_tokens_since_cache: (B, T_new) tokens accepted since cache was built.
                Can be empty (T_new=0) if no tokens accepted yet.
            speculated_blocks: List of K tensors, each (B, block_size).
        
        Returns:
            per_block_log_probs: List of K tensors, each (B, block_size).
            full_log_probs: (B, T_forward-1) log-probs for forwarded tokens.
            updated_cache: Updated KV cache including all forwarded tokens.
        """
        assert self._kv_cache is not None, "Must call prefill_prompt() first"
        
        # Concatenate new tokens + speculated tokens
        all_speculated = torch.cat(speculated_blocks, dim=1)  # (B, K * block_size)
        
        if new_tokens_since_cache.shape[1] > 0:
            forward_input = torch.cat([new_tokens_since_cache, all_speculated], dim=1)
            n_new = new_tokens_since_cache.shape[1]
        else:
            forward_input = all_speculated
            n_new = 0
        
        T_forward = forward_input.shape[1]
        
        # Build position IDs starting from cached position
        if hasattr(self._kv_cache, 'get_seq_length'):
            cached_len = self._kv_cache.get_seq_length()
        elif isinstance(self._kv_cache, (tuple, list)) and len(self._kv_cache) > 0:
            first_layer = self._kv_cache[0]
            if isinstance(first_layer, (tuple, list)):
                cached_len = first_layer[0].shape[2]
            else:
                cached_len = getattr(first_layer, 'key_cache', first_layer).shape[2] if hasattr(first_layer, 'key_cache') else self._cached_seq_len
        else:
            cached_len = self._cached_seq_len
        
        position_ids = torch.arange(
            cached_len, cached_len + T_forward,
            device=forward_input.device, dtype=torch.long,
        ).unsqueeze(0).expand(forward_input.shape[0], -1)
        
        # Build attention mask covering full sequence (cached + new)
        full_attn_len = cached_len + T_forward
        attention_mask = torch.ones(
            forward_input.shape[0], full_attn_len,
            device=forward_input.device, dtype=torch.long,
        )
        
        # Forward pass with cache
        outputs = self.backbone.model(
            input_ids=forward_input,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=self._kv_cache,
            use_cache=True,
        )
        
        # outputs.logits: (B, T_forward, V)
        # We also need the last cached logit to evaluate the first new token
        # The last_prompt_logit predicts the first token after the cached prefix
        
        # Build log_probs for evaluating the new tokens
        # For token at position i in forward_input:
        #   - Its log_prob comes from logits at position i-1 (or last_prompt_logit if i=0)
        
        B = forward_input.shape[0]
        V = outputs.logits.shape[-1]
        
        # Prepend the last cached logit for continuity
        if self._last_prompt_logit is not None:
            all_logits = torch.cat([
                self._last_prompt_logit.unsqueeze(1),  # (B, 1, V)
                outputs.logits,                         # (B, T_forward, V)
            ], dim=1)  # (B, T_forward+1, V)
        else:
            # Fallback: should not happen if prefill_prompt was called
            # Use the non-cached verify_blocks path instead
            import warnings
            warnings.warn("_last_prompt_logit is None in verify_blocks_cached; "
                         "results may be inaccurate. Call prefill_prompt first.")
            # Shift logits: logits[:, i] predicts position i+1, so we can only
            # evaluate tokens 1..T_forward (missing log-prob for token 0)
            all_logits = torch.cat([
                outputs.logits[:, :1],  # rough fallback: reuse first logit
                outputs.logits,
            ], dim=1)
        
        # Log probs: logits[i] predicts token[i] in forward_input
        log_probs = torch.log_softmax(all_logits[:, :T_forward], dim=-1)
        
        # Gather log probs for actual tokens
        token_log_probs = log_probs.gather(
            dim=-1,
            index=forward_input.unsqueeze(-1),
        ).squeeze(-1)  # (B, T_forward)
        
        # Compute verifier's greedy choices (argmax at each position)
        greedy_tokens = all_logits[:, :T_forward].argmax(dim=-1)  # (B, T_forward)
        
        # Split into per-block log-probs and greedy tokens
        per_block_log_probs = []
        per_block_greedy = []
        for k in range(len(speculated_blocks)):
            start = n_new + k * self.block_size
            end = start + self.block_size
            block_lp = token_log_probs[:, start:end]
            block_greedy = greedy_tokens[:, start:end]
            per_block_log_probs.append(block_lp)
            per_block_greedy.append(block_greedy)
        
        # Save the last output logit for the next verify call
        # outputs.logits[:, -1] predicts the token AFTER the last forwarded position
        self._last_prompt_logit = outputs.logits[:, -1]  # (B, V)
        
        return per_block_log_probs, per_block_greedy, token_log_probs, outputs.past_key_values
    
    def update_cache(self, new_cache: tuple, keep_length: int):
        """Update the KV cache after acceptance, trimming rejected token KV.
        
        Args:
            new_cache: Cache from the last verify_blocks_cached call.
            keep_length: Total sequence length to keep (prompt + accepted tokens).
        """
        self._kv_cache = self.backbone.trim_cache(new_cache, keep_length)
        self._cached_seq_len = keep_length
        # We don't update _last_prompt_logit here; it will be set from
        # the verify call's logits in the engine loop.
    
    @torch.no_grad()
    def verify_blocks(
        self,
        prefix_ids: Tensor,
        speculated_blocks: list[Tensor],
        attention_mask: Optional[Tensor] = None,
    ) -> tuple[list[Tensor], list[Tensor], Tensor]:
        """Verify multiple speculative blocks in one forward pass (no cache).
        
        Concatenates all speculated blocks with the prefix and runs a
        single forward pass through the verifier to get all log-probs.
        This is the fallback when KV cache is not used.
        
        Args:
            prefix_ids: (B, T_prefix) accepted prefix token IDs.
            speculated_blocks: List of K tensors, each (B, block_size).
            attention_mask: Optional attention mask for the prefix.
        
        Returns:
            per_block_log_probs: List of K tensors, each (B, block_size).
            per_block_greedy: List of K tensors, each (B, block_size) argmax tokens.
            full_log_probs: (B, T_total - 1) full sequence log-probs.
        """
        # Concatenate all speculated blocks
        all_speculated = torch.cat(speculated_blocks, dim=1)   # (B, K * block_size)
        full_sequence = torch.cat([prefix_ids, all_speculated], dim=1)
        
        # Build attention mask
        if attention_mask is None:
            full_mask = torch.ones_like(full_sequence)
        else:
            spec_mask = torch.ones(
                prefix_ids.shape[0], all_speculated.shape[1],
                device=prefix_ids.device, dtype=attention_mask.dtype,
            )
            full_mask = torch.cat([attention_mask, spec_mask], dim=1)
        
        # Single forward pass — get full logits for argmax
        assert self.backbone._loaded, "Model not loaded. Call .load() first."
        
        outputs = self.backbone.model(
            input_ids=full_sequence,
            attention_mask=full_mask,
        )
        
        # Compute log-probs
        all_log_probs = torch.log_softmax(outputs.logits[:, :-1], dim=-1)
        target_ids = full_sequence[:, 1:]
        full_log_probs = all_log_probs.gather(
            dim=-1, index=target_ids.unsqueeze(-1),
        ).squeeze(-1)
        
        # Greedy tokens (argmax at each position)
        full_greedy = outputs.logits[:, :-1].argmax(dim=-1)  # (B, T-1)
        
        # Split into per-block log-probs and greedy tokens
        T_prefix = prefix_ids.shape[1]
        per_block_log_probs = []
        per_block_greedy = []
        
        for k in range(len(speculated_blocks)):
            start = T_prefix - 1 + k * self.block_size
            end = start + self.block_size
            block_lp = full_log_probs[:, start:end]   # (B, block_size)
            block_greedy = full_greedy[:, start:end]    # (B, block_size)
            per_block_log_probs.append(block_lp)
            per_block_greedy.append(block_greedy)
        
        return per_block_log_probs, per_block_greedy, full_log_probs
    
    @torch.no_grad()
    def generate_correction(
        self,
        prefix_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        num_tokens: Optional[int] = None,
        temperature: float = 0.0,
    ) -> Tensor:
        """Generate correction tokens after rejection.
        
        When a speculative block is rejected, the verifier generates
        the correct continuation autoregressively.
        
        Args:
            prefix_ids: (B, T) accepted prefix (up to rejection point).
            attention_mask: (B, T) attention mask.
            num_tokens: Number of correction tokens to generate.
                Default: one block_size worth.
            temperature: Generation temperature (0 = greedy).
        
        Returns:
            correction_ids: (B, num_tokens) corrected token IDs.
        """
        if num_tokens is None:
            num_tokens = self.block_size
        
        return self.backbone.generate_tokens(
            input_ids=prefix_ids,
            attention_mask=attention_mask,
            max_new_tokens=num_tokens,
            temperature=temperature,
        )
    
    @torch.no_grad()
    def get_prompt_representation(
        self,
        prompt_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Extract prompt hidden states for drafter conditioning.
        
        Args:
            prompt_ids: (B, T) prompt token IDs.
            attention_mask: (B, T) attention mask.
        
        Returns:
            prompt_hidden: (B, T, d_model) last-layer hidden states.
        """
        return self.backbone.get_hidden_states(
            prompt_ids, attention_mask, layer=-1
        )
