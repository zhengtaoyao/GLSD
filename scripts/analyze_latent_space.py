#!/usr/bin/env python3
"""
Latent Space Analysis for GLSD Paper.

Analyzes:
1. Cosine similarity between drafter-predicted and codec-encoded latents
2. Voronoi boundary distances (how close latents are to decision boundaries)
3. Token-level acceptance probability distribution
4. Geodesic vs Euclidean latent quality comparison
5. Position-wise acceptance within speculated blocks

Usage:
    python scripts/analyze_latent_space.py \
        --backbone qwen2.5-7b \
        --codec_checkpoint outputs/codec_v8_concat/codec_best.pt \
        --drafter_geo_checkpoint outputs/drafter_v5_geodesic_v8/drafter_geodesic_best.pt \
        --drafter_euc_checkpoint outputs/drafter_v5_euclidean_v8/drafter_euclidean_best.pt \
        --max_samples 100 \
        --output_dir outputs/latent_analysis
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import json
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.codec.latent_vae import LatentReasoningCodec
from src.drafter.flow_matching import create_flow_matching_drafter
from src.models.backbone import load_backbone, SUPPORTED_BACKBONES
from src.speculative.verifier import SpeculativeVerifier
from src.speculative.engine import SpeculativeDecodingEngine, SpeculativeDecodingConfig
from src.speculative.acceptance import BlockwiseAcceptanceTest
from src.data.gsm8k import load_gsm8k_eval
from src.utils.manifold import project_to_sphere, geodesic_distance
from src.utils.logging import get_logger
from src.utils.distributed import load_checkpoint

logger = get_logger("latent_analysis")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="qwen2.5-7b")
    parser.add_argument("--codec_checkpoint", required=True)
    parser.add_argument("--drafter_geo_checkpoint", required=True)
    parser.add_argument("--drafter_euc_checkpoint", required=True)
    parser.add_argument("--block_size", type=int, default=4)
    parser.add_argument("--latent_dim", type=int, default=256)
    parser.add_argument("--ode_steps", type=int, default=20)
    parser.add_argument("--max_samples", type=int, default=100)
    parser.add_argument("--load_in_4bit", action="store_true", default=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", default="outputs/latent_analysis")
    return parser.parse_args()


def load_codec(args, vocab_size):
    codec = LatentReasoningCodec(
        vocab_size=vocab_size,
        block_size=args.block_size,
        latent_dim=args.latent_dim,
        d_model=512, n_heads=8,
        n_encoder_layers=6, n_decoder_layers=6,
        d_ff=2048, use_vae=False,
        tie_weights=True, pool_mode='concat',
    )
    load_checkpoint(args.codec_checkpoint, codec)
    codec = codec.to(args.device).eval()
    return codec


def load_drafters(args):
    drafter_geo = create_flow_matching_drafter(
        drafter_size="base", latent_dim=args.latent_dim,
        num_predict_blocks=4, interpolation="geodesic",
    )
    load_checkpoint(args.drafter_geo_checkpoint, drafter_geo)
    drafter_geo = drafter_geo.to(args.device).eval()
    
    drafter_euc = create_flow_matching_drafter(
        drafter_size="base", latent_dim=args.latent_dim,
        num_predict_blocks=4, interpolation="euclidean",
    )
    load_checkpoint(args.drafter_euc_checkpoint, drafter_euc)
    drafter_euc = drafter_euc.to(args.device).eval()
    
    return drafter_geo, drafter_euc


@torch.no_grad()
def analyze_single_sample(backbone, codec, drafter_geo, drafter_euc, prompt_ids, args):
    """Analyze latent space properties for a single sample."""
    device = args.device
    prompt_ids = prompt_ids.to(device)
    
    # Generate AR reference
    ar_output = backbone.generate_tokens(
        prompt_ids, max_new_tokens=256, temperature=0.0,
    )
    
    if ar_output.shape[1] < args.block_size * 2:
        return None  # Too short
    
    # Split AR output into blocks and encode
    n_blocks = ar_output.shape[1] // args.block_size
    ar_blocks = ar_output[:, :n_blocks * args.block_size].reshape(1, n_blocks, args.block_size)
    
    ar_latents = []
    for b in range(n_blocks):
        z, _, _ = codec.encode(ar_blocks[:, b])
        z = project_to_sphere(z)
        ar_latents.append(z)
    ar_latents = torch.stack(ar_latents, dim=1)  # (1, n_blocks, latent_dim)
    
    # Encode prompt blocks for drafter context
    T_prompt = prompt_ids.shape[1]
    n_prompt_blocks = T_prompt // args.block_size
    prompt_latents = []
    if n_prompt_blocks > 0:
        for b in range(min(n_prompt_blocks, 8)):
            start = T_prompt - (min(n_prompt_blocks, 8) - b) * args.block_size
            end = start + args.block_size
            z, _, _ = codec.encode(prompt_ids[:, start:end])
            z = project_to_sphere(z)
            prompt_latents.append(z)
    
    results = {
        "n_ar_blocks": n_blocks,
        "n_ar_tokens": ar_output.shape[1],
        "geo": {"cosine_sims": [], "geodesic_dists": [], "token_matches": [], "position_matches": []},
        "euc": {"cosine_sims": [], "geodesic_dists": [], "token_matches": [], "position_matches": []},
        "voronoi": {"nearest_neighbor_dists": [], "second_nearest_dists": []},
    }
    
    # For each position, draft blocks and compare to AR latents
    for start_block in range(0, n_blocks - 4, 2):  # Step by 2 for speed
        # Build context: prompt latents + accepted history
        context_parts = []
        if prompt_latents:
            context_parts.append(torch.stack(prompt_latents, dim=1))
        if start_block > 0:
            context_parts.append(ar_latents[:, :start_block])
        
        if context_parts:
            context = torch.cat(context_parts, dim=1)
        else:
            context = ar_latents[:, :1]
        
        target_latents = ar_latents[:, start_block:start_block + 4]  # Ground truth
        
        # Draft with geodesic
        try:
            geo_pred = drafter_geo.generate(
                context_latents=context, context_mask=None,
                num_blocks=4, n_ode_steps=args.ode_steps, batch_size=1,
            )
            if torch.isnan(geo_pred).any():
                continue
        except Exception as e:
            logger.warning(f"Geodesic drafter error at block {start_block}: {e}")
            continue
        
        # Draft with euclidean
        try:
            euc_pred = drafter_euc.generate(
                context_latents=context, context_mask=None,
                num_blocks=4, n_ode_steps=args.ode_steps, batch_size=1,
            )
            if torch.isnan(euc_pred).any():
                continue
        except Exception as e:
            logger.warning(f"Euclidean drafter error at block {start_block}: {e}")
            continue
        
        for k in range(min(4, target_latents.shape[1])):
            target_z = target_latents[:, k]  # (1, latent_dim)
            
            # Geodesic drafter analysis
            geo_z = geo_pred[:, k]
            cos_sim_geo = F.cosine_similarity(geo_z, target_z, dim=-1).item()
            geo_dist = geodesic_distance(geo_z, target_z).item()
            
            # Decode both and compare tokens
            geo_tokens = codec.decode(geo_z.unsqueeze(1)).argmax(dim=-1).squeeze()  # (block_size,)
            target_tokens = ar_blocks[:, start_block + k].squeeze()
            geo_match = (geo_tokens == target_tokens).float().tolist()
            
            results["geo"]["cosine_sims"].append(cos_sim_geo)
            results["geo"]["geodesic_dists"].append(geo_dist)
            results["geo"]["token_matches"].append(sum(geo_match) / len(geo_match))
            results["geo"]["position_matches"].append(geo_match)
            
            # Euclidean drafter analysis
            euc_z = euc_pred[:, k]
            cos_sim_euc = F.cosine_similarity(euc_z, target_z, dim=-1).item()
            euc_dist = geodesic_distance(euc_z, target_z).item()
            
            euc_tokens = codec.decode(euc_z.unsqueeze(1)).argmax(dim=-1).squeeze()
            euc_match = (euc_tokens == target_tokens).float().tolist()
            
            results["euc"]["cosine_sims"].append(cos_sim_euc)
            results["euc"]["geodesic_dists"].append(euc_dist)
            results["euc"]["token_matches"].append(sum(euc_match) / len(euc_match))
            results["euc"]["position_matches"].append(euc_match)
    
    # Voronoi analysis: measure how close codec latents are to each other
    # This tells us how sharp the Voronoi boundaries are in latent space
    if n_blocks >= 3:
        for i in range(n_blocks):
            dists = []
            for j in range(n_blocks):
                if i != j:
                    d = geodesic_distance(ar_latents[:, i], ar_latents[:, j]).item()
                    dists.append(d)
            dists.sort()
            if len(dists) >= 2:
                results["voronoi"]["nearest_neighbor_dists"].append(dists[0])
                results["voronoi"]["second_nearest_dists"].append(dists[1])
    
    return results


def aggregate_results(all_results):
    """Aggregate per-sample results into summary statistics."""
    agg = {}
    
    for drafter_type in ["geo", "euc"]:
        cos_sims = []
        geo_dists = []
        token_matches = []
        position_matches_by_pos = {i: [] for i in range(4)}
        
        for r in all_results:
            cos_sims.extend(r[drafter_type]["cosine_sims"])
            geo_dists.extend(r[drafter_type]["geodesic_dists"])
            token_matches.extend(r[drafter_type]["token_matches"])
            for pm in r[drafter_type]["position_matches"]:
                for i, m in enumerate(pm):
                    if i < 4:
                        position_matches_by_pos[i].append(m)
        
        agg[drafter_type] = {
            "cosine_sim_mean": float(np.mean(cos_sims)) if cos_sims else 0,
            "cosine_sim_std": float(np.std(cos_sims)) if cos_sims else 0,
            "cosine_sim_median": float(np.median(cos_sims)) if cos_sims else 0,
            "geodesic_dist_mean": float(np.mean(geo_dists)) if geo_dists else 0,
            "geodesic_dist_std": float(np.std(geo_dists)) if geo_dists else 0,
            "token_match_mean": float(np.mean(token_matches)) if token_matches else 0,
            "token_match_std": float(np.std(token_matches)) if token_matches else 0,
            "position_match_rates": {
                f"pos_{i}": float(np.mean(position_matches_by_pos[i]))
                if position_matches_by_pos[i] else 0
                for i in range(4)
            },
            "n_comparisons": len(cos_sims),
        }
    
    # Voronoi analysis
    nn_dists = []
    sn_dists = []
    for r in all_results:
        nn_dists.extend(r["voronoi"]["nearest_neighbor_dists"])
        sn_dists.extend(r["voronoi"]["second_nearest_dists"])
    
    agg["voronoi"] = {
        "nearest_neighbor_dist_mean": float(np.mean(nn_dists)) if nn_dists else 0,
        "nearest_neighbor_dist_std": float(np.std(nn_dists)) if nn_dists else 0,
        "second_nearest_dist_mean": float(np.mean(sn_dists)) if sn_dists else 0,
        "second_nearest_dist_std": float(np.std(sn_dists)) if sn_dists else 0,
        "boundary_margin_mean": float(np.mean([s - n for n, s in zip(nn_dists, sn_dists)])) if nn_dists else 0,
    }
    
    return agg


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load models
    logger.info(f"Loading backbone: {args.backbone}")
    backbone = load_backbone(args.backbone, load_in_4bit=args.load_in_4bit)
    
    logger.info("Loading codec...")
    codec = load_codec(args, backbone.vocab_size)
    
    logger.info("Loading drafters...")
    drafter_geo, drafter_euc = load_drafters(args)
    
    # Load GSM8K data
    eval_data = load_gsm8k_eval(backbone.tokenizer, args.max_samples)
    
    logger.info(f"Analyzing {len(eval_data)} samples...")
    
    all_results = []
    for i, item in enumerate(tqdm(eval_data, desc="Analyzing")):
        prompt_ids = item["prompt_ids"]  # Already (1, T) from tokenizer
        try:
            result = analyze_single_sample(
                backbone, codec, drafter_geo, drafter_euc, prompt_ids, args
            )
            if result is not None:
                all_results.append(result)
        except Exception as e:
            logger.warning(f"Sample {i} failed: {e}")
            continue
        
        if (i + 1) % 20 == 0:
            logger.info(f"Processed {i+1}/{len(eval_data)} samples, {len(all_results)} valid")
    
    # Aggregate
    summary = aggregate_results(all_results)
    
    # Print summary
    print("\n" + "=" * 60)
    print("LATENT SPACE ANALYSIS SUMMARY")
    print("=" * 60)
    
    for dtype in ["geo", "euc"]:
        name = "Geodesic" if dtype == "geo" else "Euclidean"
        d = summary[dtype]
        print(f"\n--- {name} Drafter ---")
        print(f"  Cosine Similarity: {d['cosine_sim_mean']:.4f} ± {d['cosine_sim_std']:.4f}")
        print(f"  Geodesic Distance: {d['geodesic_dist_mean']:.4f} ± {d['geodesic_dist_std']:.4f}")
        print(f"  Token Match Rate:  {d['token_match_mean']:.4f} ± {d['token_match_std']:.4f}")
        print(f"  Position-wise Match Rates:")
        for pos, rate in d["position_match_rates"].items():
            print(f"    {pos}: {rate:.4f}")
    
    v = summary["voronoi"]
    print(f"\n--- Voronoi Analysis ---")
    print(f"  Nearest Neighbor Dist:  {v['nearest_neighbor_dist_mean']:.4f} ± {v['nearest_neighbor_dist_std']:.4f}")
    print(f"  2nd Nearest Dist:       {v['second_nearest_dist_mean']:.4f} ± {v['second_nearest_dist_std']:.4f}")
    print(f"  Boundary Margin:        {v['boundary_margin_mean']:.4f}")
    
    # Save
    with open(output_dir / "latent_analysis.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    # Save raw per-sample data
    with open(output_dir / "per_sample_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    
    logger.info(f"Results saved to {output_dir}")


if __name__ == "__main__":
    main()
