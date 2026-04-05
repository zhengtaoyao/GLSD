"""
LLM backbone loading and management utilities.

Supports loading frozen verifier LLMs (Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct)
with efficient memory management for speculative decoding.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
    BitsAndBytesConfig,
)


@dataclass
class BackboneConfig:
    """Configuration for loading an LLM backbone."""
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    dtype: str = "bfloat16"
    device_map: str = "auto"
    load_in_8bit: bool = False
    load_in_4bit: bool = False
    trust_remote_code: bool = True
    attn_implementation: str = "sdpa"   # "sdpa", "flash_attention_2", "eager"
    max_length: int = 4096
    use_cache: bool = True


# Map of supported backbones
SUPPORTED_BACKBONES = {
    "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen2.5-3b": "Qwen/Qwen2.5-3B-Instruct",
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "llama3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",
    "llama3.1-70b": "meta-llama/Llama-3.1-70B-Instruct",
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.3",
}


class VerifierBackbone(nn.Module):
    """Frozen LLM backbone for verification in speculative decoding.
    
    Wraps a HuggingFace causal LM with utilities for:
    - Computing log-probabilities for verification
    - Generating correction tokens when speculation fails
    - Efficient batched inference with KV-cache management
    
    The backbone is always frozen (no gradient computation).
    """
    
    def __init__(self, config: BackboneConfig):
        super().__init__()
        self.config = config
        
        self.tokenizer: PreTrainedTokenizer = None
        self.model: PreTrainedModel = None
        self._loaded = False
    
    def load(self):
        """Load the model and tokenizer."""
        if self._loaded:
            return
        
        # Determine dtype
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        torch_dtype = dtype_map.get(self.config.dtype, torch.bfloat16)
        
        # Quantization config
        quantization_config = None
        if self.config.load_in_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        elif self.config.load_in_8bit:
            quantization_config = BitsAndBytesConfig(load_in_8bit=True)
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            trust_remote_code=self.config.trust_remote_code,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        # Load model
        load_kwargs = {
            "pretrained_model_name_or_path": self.config.model_name,
            "dtype": torch_dtype,
            "device_map": self.config.device_map,
            "trust_remote_code": self.config.trust_remote_code,
            "attn_implementation": self.config.attn_implementation,
            "use_cache": self.config.use_cache,
        }
        if quantization_config is not None:
            load_kwargs["quantization_config"] = quantization_config
        
        self.model = AutoModelForCausalLM.from_pretrained(**load_kwargs)
        
        # Freeze all parameters
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
        
        self._loaded = True
    
    @torch.no_grad()
    def compute_log_probs(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        past_key_values: Optional[tuple] = None,
        return_cache: bool = False,
    ) -> Tensor | tuple[Tensor, tuple]:
        """Compute per-token log probabilities.
        
        Args:
            input_ids: (B, T) token IDs.
            attention_mask: (B, T) attention mask. When using past_key_values,
                this should cover the FULL sequence length (cached + new).
            past_key_values: Optional KV cache from a previous forward pass.
            return_cache: If True, also return the updated past_key_values.
        
        Returns:
            If return_cache is False:
                log_probs: (B, T-1) log probabilities for each next token.
                    When using cache, T is the length of input_ids (new tokens only).
            If return_cache is True:
                (log_probs, past_key_values) tuple.
        """
        assert self._loaded, "Model not loaded. Call .load() first."
        
        # Build position_ids when using cache
        position_ids = None
        if past_key_values is not None:
            # Determine cached sequence length from the cache
            if hasattr(past_key_values, 'get_seq_length'):
                # DynamicCache (newer transformers)
                cached_len = past_key_values.get_seq_length()
            elif isinstance(past_key_values, (tuple, list)) and len(past_key_values) > 0:
                first_layer = past_key_values[0]
                if isinstance(first_layer, (tuple, list)):
                    cached_len = first_layer[0].shape[2]
                else:
                    cached_len = first_layer.key_cache.shape[2] if hasattr(first_layer, 'key_cache') else 0
            else:
                cached_len = 0
            
            seq_len = input_ids.shape[1]
            position_ids = torch.arange(
                cached_len, cached_len + seq_len,
                device=input_ids.device, dtype=torch.long,
            ).unsqueeze(0).expand(input_ids.shape[0], -1)
        
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=return_cache,
        )
        
        # Log softmax over vocabulary
        log_probs = torch.log_softmax(outputs.logits[:, :-1], dim=-1)
        
        # Gather log probs for actual next tokens
        target_ids = input_ids[:, 1:]   # (B, T-1)
        token_log_probs = log_probs.gather(
            dim=-1,
            index=target_ids.unsqueeze(-1),
        ).squeeze(-1)   # (B, T-1)
        
        if return_cache:
            return token_log_probs, outputs.past_key_values
        return token_log_probs
    
    @torch.no_grad()
    def prefill(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
    ) -> tuple[Tensor, tuple]:
        """Run a prefill forward pass and return the last-position logits + KV cache.
        
        Used to initialize KV cache for the prompt before speculative decoding.
        
        Args:
            input_ids: (B, T) prompt token IDs.
            attention_mask: (B, T) attention mask.
        
        Returns:
            last_logits: (B, V) logits for predicting the next token after the prompt.
            past_key_values: KV cache from this forward pass.
        """
        assert self._loaded, "Model not loaded. Call .load() first."
        
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
        )
        
        return outputs.logits[:, -1], outputs.past_key_values
    
    @torch.no_grad()
    def compute_block_log_prob(
        self,
        prefix_ids: Tensor,
        block_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute the total log probability of a token block given a prefix.
        
        Args:
            prefix_ids: (B, T_prefix) prefix token IDs.
            block_ids: (B, T_block) speculative block token IDs.
            attention_mask: Optional attention mask for concatenated sequence.
        
        Returns:
            block_log_prob: (B,) total log probability of the block.
        """
        # Concatenate prefix and block
        full_ids = torch.cat([prefix_ids, block_ids], dim=1)
        
        if attention_mask is None:
            attention_mask = torch.ones_like(full_ids)
        
        token_log_probs = self.compute_log_probs(full_ids, attention_mask)
        
        # Sum log probs only for the block tokens
        T_prefix = prefix_ids.shape[1]
        block_log_probs = token_log_probs[:, T_prefix - 1:]   # (B, T_block)
        
        return block_log_probs.sum(dim=-1)   # (B,)
    
    @torch.no_grad()
    def generate_tokens(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> Tensor:
        """Generate tokens autoregressively (for correction after rejection).
        
        Args:
            input_ids: (B, T) prefix token IDs.
            attention_mask: (B, T) attention mask.
            max_new_tokens: Maximum tokens to generate.
            temperature: Sampling temperature (0 = greedy).
            top_p: Nucleus sampling threshold.
        
        Returns:
            generated_ids: (B, max_new_tokens) newly generated token IDs.
        """
        assert self._loaded, "Model not loaded. Call .load() first."
        
        if temperature == 0.0:
            do_sample = False
        else:
            do_sample = True
        
        outputs = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=top_p if do_sample else None,
            # Override model-default repetition_penalty (e.g. Qwen2.5's 1.05)
            # so that AR baseline uses raw greedy logits, matching the logits
            # seen by the speculative verifier during verification.
            repetition_penalty=1.0,
        )
        
        # Return only new tokens
        return outputs[:, input_ids.shape[1]:]
    
    @torch.no_grad()
    def get_hidden_states(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        layer: int = -1,
    ) -> Tensor:
        """Extract hidden states from a specific layer.
        
        Useful for extracting prompt representations for drafter conditioning.
        
        Args:
            input_ids: (B, T) token IDs.
            attention_mask: (B, T) attention mask.
            layer: Which layer's hidden state to return (-1 = last).
        
        Returns:
            hidden_states: (B, T, d_model) hidden states.
        """
        assert self._loaded, "Model not loaded. Call .load() first."
        
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        
        return outputs.hidden_states[layer]
    
    @property
    def vocab_size(self) -> int:
        if self.tokenizer is not None:
            return len(self.tokenizer)
        return 32000  # Default
    
    @property  
    def device(self) -> torch.device:
        if self.model is not None:
            return next(self.model.parameters()).device
        return torch.device("cpu")
    
    @staticmethod
    def trim_cache(past_key_values: tuple, keep_length: int) -> tuple:
        """Trim KV cache to keep only the first `keep_length` positions.
        
        Used after speculative verification to discard cached KV for
        rejected tokens.
        
        Args:
            past_key_values: KV cache (tuple of layer caches).
            keep_length: Number of positions to keep.
        
        Returns:
            Trimmed KV cache.
        """
        if past_key_values is None:
            return None
        
        # Handle DynamicCache (newer transformers)
        if hasattr(past_key_values, 'crop'):
            past_key_values.crop(keep_length)
            return past_key_values
        
        if hasattr(past_key_values, 'key_cache'):
            # DynamicCache without crop method
            for i in range(len(past_key_values.key_cache)):
                past_key_values.key_cache[i] = past_key_values.key_cache[i][:, :, :keep_length]
                past_key_values.value_cache[i] = past_key_values.value_cache[i][:, :, :keep_length]
            # Update internal bookkeeping to match trimmed cache size
            if hasattr(past_key_values, '_seen_tokens'):
                past_key_values._seen_tokens = keep_length
            return past_key_values
        
        # Standard tuple-of-tuples format
        trimmed = []
        for layer_cache in past_key_values:
            if isinstance(layer_cache, (tuple, list)):
                k, v = layer_cache[0], layer_cache[1]
                trimmed.append((k[:, :, :keep_length], v[:, :, :keep_length]))
            else:
                trimmed.append(layer_cache)
        return tuple(trimmed)


def load_backbone(
    name: str,
    dtype: str = "bfloat16",
    load_in_4bit: bool = False,
    device_map: str = "auto",
) -> VerifierBackbone:
    """Convenience function to load a named backbone.
    
    Args:
        name: Short name (e.g., "qwen2.5-7b") or full HF model path.
        dtype: Precision string.
        load_in_4bit: Whether to use 4-bit quantization.
        device_map: Device map strategy.
    
    Returns:
        Loaded VerifierBackbone.
    """
    model_name = SUPPORTED_BACKBONES.get(name, name)
    
    config = BackboneConfig(
        model_name=model_name,
        dtype=dtype,
        load_in_4bit=load_in_4bit,
        device_map=device_map,
    )
    
    backbone = VerifierBackbone(config)
    backbone.load()
    return backbone
