#!/usr/bin/env python3
"""
Run speculative decoding inference and evaluation.

Usage:
    # Evaluate GLSD geodesic on GSM8K
    python scripts/evaluate.py \
        --backbone qwen2.5-7b \
        --codec_checkpoint outputs/codec/codec_best.pt \
        --drafter_checkpoint outputs/drafter/drafter_geodesic_best.pt \
        --benchmark gsm8k \
        --interpolation geodesic

    # Compare all methods
    python scripts/evaluate.py \
        --backbone qwen2.5-7b \
        --benchmark gsm8k \
        --compare_all
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.codec.latent_vae import LatentReasoningCodec
from src.drafter.flow_matching import FlowMatchingDrafter, create_flow_matching_drafter
from src.models.backbone import load_backbone, VerifierBackbone, BackboneConfig
from src.speculative.verifier import SpeculativeVerifier
from src.speculative.engine import (
    SpeculativeDecodingEngine,
    SpeculativeDecodingConfig,
    BaselineGreedyDecoder,
)
from src.eval.evaluator import EvaluationHarness
from src.data.gsm8k import load_gsm8k_eval
from src.data.math500 import load_math500_eval
from src.data.countdown import load_countdown_eval
from src.utils.logging import get_logger
from src.utils.distributed import load_checkpoint

logger = get_logger("evaluate")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate GLSD speculative decoding")
    
    # Model
    parser.add_argument("--backbone", type=str, default="qwen2.5-7b")
    parser.add_argument("--codec_checkpoint", type=str, default=None)
    parser.add_argument("--drafter_checkpoint", type=str, default=None,
                        help="Drafter checkpoint (used for --interpolation mode and geodesic in --compare_all)")
    parser.add_argument("--drafter_euclidean_checkpoint", type=str, default=None,
                        help="Euclidean drafter checkpoint for --compare_all mode")
    parser.add_argument("--interpolation", type=str, default="geodesic",
                        choices=["geodesic", "euclidean"])
    parser.add_argument("--drafter_size", type=str, default="base")
    parser.add_argument("--latent_dim", type=int, default=256)
    parser.add_argument("--block_size", type=int, default=32)
    parser.add_argument("--num_speculative_blocks", type=int, default=4)
    parser.add_argument("--ode_steps", type=int, default=50,
                        help="ODE solver steps for drafter (default 10 for fast inference)")
    parser.add_argument("--max_rollbacks", type=int, default=200,
                        help="Max rollbacks before falling back to AR")
    parser.add_argument("--acceptance_strategy", type=str, default="greedy",
                        choices=["block", "token", "greedy"],
                        help="Acceptance strategy: greedy (exact match), block (mean log-prob), or token (per-token)")
    parser.add_argument("--log_prob_threshold", type=float, default=-3.0,
                        help="Log-prob acceptance threshold (more negative = more permissive)")
    parser.add_argument("--use_kv_cache", action="store_true", default=True,
                        help="Use KV-cache for efficient verification")
    
    # Codec architecture (must match trained codec)
    parser.add_argument("--codec_d_model", type=int, default=512)
    parser.add_argument("--codec_n_heads", type=int, default=8)
    parser.add_argument("--codec_n_encoder_layers", type=int, default=6)
    parser.add_argument("--codec_n_decoder_layers", type=int, default=6)
    parser.add_argument("--codec_d_ff", type=int, default=2048)
    parser.add_argument("--codec_no_vae", action="store_true", default=False)
    parser.add_argument("--codec_tie_weights", action="store_true", default=False)
    parser.add_argument("--codec_pool_mode", type=str, default="mean",
                        choices=["mean", "concat"])
    
    # Benchmark
    parser.add_argument("--benchmark", type=str, default="gsm8k",
                        choices=["gsm8k", "math500", "countdown", "all"])
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    
    # Evaluation mode
    parser.add_argument("--compare_all", action="store_true",
                        help="Compare GLSD-geodesic, GLSD-euclidean, and AR baseline")
    
    # Infrastructure
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--output_dir", type=str, default="outputs/eval")
    
    return parser.parse_args()


def load_eval_data(args, tokenizer):
    """Load evaluation benchmark data."""
    benchmarks = {}
    
    if args.benchmark in ("gsm8k", "all"):
        benchmarks["gsm8k"] = load_gsm8k_eval(tokenizer, args.max_samples)
    
    if args.benchmark in ("math500", "all"):
        benchmarks["math500"] = load_math500_eval(tokenizer, args.max_samples)
    
    if args.benchmark in ("countdown", "all"):
        benchmarks["countdown"] = load_countdown_eval(tokenizer, n_problems=args.max_samples or 500)
    
    return benchmarks


def build_speculative_engine(
    args,
    backbone: VerifierBackbone,
    interpolation: str = "geodesic",
    drafter_checkpoint_override: str | None = None,
) -> SpeculativeDecodingEngine:
    """Build a complete speculative decoding engine."""
    # Build codec
    codec = LatentReasoningCodec(
        vocab_size=backbone.vocab_size,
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
        load_checkpoint(args.codec_checkpoint, codec)
        logger.info(f"Loaded codec from {args.codec_checkpoint}")
    
    codec = codec.to(args.device)
    codec.eval()
    
    # Build drafter
    drafter = create_flow_matching_drafter(
        drafter_size=args.drafter_size,
        latent_dim=args.latent_dim,
        num_predict_blocks=args.num_speculative_blocks,
        interpolation=interpolation,
    )
    
    ckpt = drafter_checkpoint_override or args.drafter_checkpoint
    if ckpt and Path(ckpt).exists():
        load_checkpoint(ckpt, drafter)
        logger.info(f"Loaded drafter ({interpolation}) from {ckpt}")
    
    drafter = drafter.to(args.device)
    drafter.eval()
    
    # Build verifier
    verifier = SpeculativeVerifier(backbone, block_size=args.block_size)
    
    # Build engine
    config = SpeculativeDecodingConfig(
        max_new_tokens=args.max_new_tokens,
        num_speculative_blocks=args.num_speculative_blocks,
        block_size=args.block_size,
        ode_steps=args.ode_steps,
        max_rollbacks=args.max_rollbacks,
        acceptance_strategy=getattr(args, 'acceptance_strategy', 'greedy'),
        log_prob_threshold=getattr(args, 'log_prob_threshold', -3.0),
        use_kv_cache=getattr(args, 'use_kv_cache', True),
    )
    
    return SpeculativeDecodingEngine(codec, drafter, verifier, config)


def main():
    args = parse_args()
    
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    
    # Load backbone
    logger.info(f"Loading verifier backbone: {args.backbone}")
    backbone = load_backbone(
        args.backbone,
        load_in_4bit=args.load_in_4bit,
    )
    
    # Load evaluation data
    benchmarks = load_eval_data(args, backbone.tokenizer)
    logger.info(f"Loaded benchmarks: {list(benchmarks.keys())}")
    
    # Build evaluation engines
    engines = {}
    
    if args.compare_all:
        # Build all methods
        engines["AR-greedy"] = BaselineGreedyDecoder(
            SpeculativeVerifier(backbone, args.block_size),
        )
        engines["GLSD-euclidean"] = build_speculative_engine(
            args, backbone, "euclidean",
            drafter_checkpoint_override=args.drafter_euclidean_checkpoint,
        )
        engines["GLSD-geodesic"] = build_speculative_engine(
            args, backbone, "geodesic",
        )
    else:
        engines[f"GLSD-{args.interpolation}"] = build_speculative_engine(
            args, backbone, args.interpolation,
        )
    
    # Run evaluation
    harness = EvaluationHarness(output_dir=args.output_dir)
    results = harness.run_full_evaluation(
        engines=engines,
        benchmarks=benchmarks,
        max_new_tokens=args.max_new_tokens,
    )
    
    logger.info("Evaluation complete. Results saved to " + str(args.output_dir))


if __name__ == "__main__":
    main()
