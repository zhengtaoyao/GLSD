#!/usr/bin/env python3
"""
Run speculative decoding for a single prompt or batch.

Usage:
    python scripts/run_speculative_decoding.py \
        --backbone qwen2.5-7b \
        --codec_checkpoint outputs/codec/codec_best.pt \
        --drafter_checkpoint outputs/drafter/drafter_geodesic_best.pt \
        --prompt "What is 234 + 567?"
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.codec.latent_vae import LatentReasoningCodec
from src.drafter.flow_matching import create_flow_matching_drafter
from src.models.backbone import load_backbone
from src.speculative.verifier import SpeculativeVerifier
from src.speculative.engine import (
    SpeculativeDecodingEngine,
    SpeculativeDecodingConfig,
)
from src.utils.logging import get_logger
from src.utils.distributed import load_checkpoint

logger = get_logger("spec_decode")


def parse_args():
    parser = argparse.ArgumentParser(description="Run GLSD speculative decoding")
    parser.add_argument("--backbone", type=str, default="qwen2.5-7b")
    parser.add_argument("--codec_checkpoint", type=str, default=None)
    parser.add_argument("--drafter_checkpoint", type=str, default=None)
    parser.add_argument("--interpolation", type=str, default="geodesic",
                        choices=["geodesic", "euclidean"])
    parser.add_argument("--drafter_size", type=str, default="base")
    parser.add_argument("--latent_dim", type=int, default=256)
    parser.add_argument("--block_size", type=int, default=32)
    parser.add_argument("--num_speculative_blocks", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--prompt", type=str,
                        default="What is 234 + 567? Let me think step by step.")
    parser.add_argument("--prompts_file", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
        logger.warning("CUDA not available, using CPU")
    
    logger.info(f"Loading backbone: {args.backbone}")
    backbone = load_backbone(args.backbone, load_in_4bit=args.load_in_4bit)
    
    # Build codec
    codec = LatentReasoningCodec(
        vocab_size=backbone.vocab_size,
        block_size=args.block_size,
        latent_dim=args.latent_dim,
    ).to(args.device)
    
    if args.codec_checkpoint and Path(args.codec_checkpoint).exists():
        load_checkpoint(args.codec_checkpoint, codec)
    codec.eval()
    
    # Build drafter
    drafter = create_flow_matching_drafter(
        drafter_size=args.drafter_size,
        latent_dim=args.latent_dim,
        num_predict_blocks=args.num_speculative_blocks,
        interpolation=args.interpolation,
    ).to(args.device)
    
    if args.drafter_checkpoint and Path(args.drafter_checkpoint).exists():
        load_checkpoint(args.drafter_checkpoint, drafter)
    drafter.eval()
    
    # Build verifier + engine
    verifier = SpeculativeVerifier(backbone, block_size=args.block_size)
    config = SpeculativeDecodingConfig(
        max_new_tokens=args.max_new_tokens,
        num_speculative_blocks=args.num_speculative_blocks,
        block_size=args.block_size,
    )
    engine = SpeculativeDecodingEngine(codec, drafter, verifier, config)
    
    # Collect prompts
    prompts = []
    if args.prompts_file:
        with open(args.prompts_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    prompts.append(line)
    else:
        prompts = [args.prompt]
    
    # Run inference
    logger.info(f"Running speculative decoding ({args.interpolation}) on {len(prompts)} prompt(s)")
    
    for i, prompt in enumerate(prompts):
        logger.info(f"\n{'='*60}")
        logger.info(f"Prompt {i+1}/{len(prompts)}: {prompt[:100]}...")
        
        # Tokenize prompt
        tokenizer = backbone.tokenizer
        encoded = tokenizer(prompt, return_tensors="pt")
        prompt_ids = encoded["input_ids"].to(args.device)
        attention_mask = encoded.get("attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(args.device)
        
        start = time.perf_counter()
        result = engine.generate(
            prompt_ids=prompt_ids,
            attention_mask=attention_mask,
            max_new_tokens=args.max_new_tokens,
        )
        elapsed = time.perf_counter() - start
        
        # Compute derived stats
        acceptance_rate = 0.0
        if result.num_drafter_calls > 0:
            acceptance_rate = result.avg_accepted_blocks / args.num_speculative_blocks
        
        print(f"\n--- Result ---")
        print(f"Output: {result.output_text}")
        print(f"Tokens: {result.num_tokens}")
        print(f"Time: {elapsed:.2f}s")
        print(f"Throughput: {result.tokens_per_second:.1f} tok/s")
        print(f"Acceptance rate: {acceptance_rate:.2%}")
        print(f"Verifier calls: {result.num_verifier_calls}")
        print(f"Drafter calls: {result.num_drafter_calls}")
        
        if args.verbose:
            print(f"Rollbacks: {result.num_rollbacks}")
            print(f"Avg accepted blocks: {result.avg_accepted_blocks:.2f}")
            print(f"Avg accepted tokens: {result.avg_accepted_tokens:.1f}")
            print(f"Peak memory: {result.memory_peak_gb:.1f} GB")


if __name__ == "__main__":
    main()
