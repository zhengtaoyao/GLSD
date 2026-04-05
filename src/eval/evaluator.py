"""
Main evaluation harness for benchmarking GLSD against baselines.

Runs evaluation on GSM8K, MATH-500, and Countdown benchmarks with:
- GLSD geodesic speculative decoding (proposed)
- GLSD Euclidean speculative decoding (ablation baseline)
- Vanilla AR greedy decoding (baseline)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional, Any

import torch
from tqdm import tqdm

from src.speculative.engine import (
    SpeculativeDecodingEngine,
    SpeculativeDecodingConfig,
    BaselineGreedyDecoder,
    GenerationResult,
)
from src.eval.metrics import (
    compute_metrics,
    extract_numerical_answer,
    format_metrics_table,
    BenchmarkMetrics,
)
from src.utils.logging import get_logger, Timer

logger = get_logger(__name__)


class EvaluationHarness:
    """Main evaluation harness for all benchmarks and methods.
    
    Args:
        output_dir: Directory to save evaluation results.
    """
    
    def __init__(self, output_dir: str | Path = "outputs/eval"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def evaluate_method(
        self,
        method_name: str,
        engine: SpeculativeDecodingEngine | BaselineGreedyDecoder,
        eval_data: list[dict],
        max_new_tokens: int = 512,
        benchmark_name: str = "gsm8k",
    ) -> BenchmarkMetrics:
        """Evaluate a single method on a benchmark dataset.
        
        Args:
            method_name: Name of the method (for logging/saving).
            engine: Speculative decoding engine or baseline decoder.
            eval_data: List of eval samples with prompt_ids and answers.
            max_new_tokens: Maximum tokens to generate per sample.
            benchmark_name: Name of the benchmark.
        
        Returns:
            BenchmarkMetrics for this method.
        """
        logger.info(f"Evaluating {method_name} on {benchmark_name} ({len(eval_data)} samples)")
        
        results = []
        
        for i, sample in enumerate(tqdm(eval_data, desc=f"{method_name}")):
            prompt_ids = sample["prompt_ids"]
            if prompt_ids.dim() == 1:
                prompt_ids = prompt_ids.unsqueeze(0)
            
            # Move to device
            device = self._get_device(engine)
            prompt_ids = prompt_ids.to(device)
            
            # Generate
            try:
                gen_result = engine.generate(
                    prompt_ids=prompt_ids,
                    max_new_tokens=max_new_tokens,
                )
            except Exception as e:
                logger.warning(f"Error on sample {i}: {e}")
                gen_result = GenerationResult(
                    output_ids=torch.tensor([[]], dtype=torch.long),
                    output_text="",
                    wall_time=0.0,
                )
            
            # Extract predicted answer
            output_text = gen_result.output_text or ""
            predicted_answer = extract_numerical_answer(output_text) or ""
            
            result = {
                "id": sample.get("id", str(i)),
                "predicted_answer": predicted_answer,
                "ground_truth": sample.get("answer", ""),
                "output_text": output_text,
                "num_tokens": gen_result.num_tokens,
                "wall_time": gen_result.wall_time,
                "tokens_per_second": gen_result.tokens_per_second,
                "num_verifier_calls": gen_result.num_verifier_calls,
                "num_drafter_calls": gen_result.num_drafter_calls,
                "num_rollbacks": gen_result.num_rollbacks,
                "avg_accepted_blocks": gen_result.avg_accepted_blocks,
                "avg_accepted_tokens": gen_result.avg_accepted_tokens,
                "memory_peak_gb": gen_result.memory_peak_gb,
                "rollback_stats": gen_result.rollback_stats,
            }
            results.append(result)
        
        # Compute metrics
        metrics = compute_metrics(results)
        
        # Save results
        save_path = self.output_dir / f"{benchmark_name}_{method_name}_results.json"
        with open(save_path, "w") as f:
            json.dump({
                "method": method_name,
                "benchmark": benchmark_name,
                "metrics": metrics.to_dict(),
                "per_sample": results,
            }, f, indent=2, default=str)
        
        logger.info(
            f"{method_name} on {benchmark_name}: "
            f"Accuracy={metrics.exact_match*100:.1f}%, "
            f"TPS={metrics.mean_tokens_per_second:.1f}, "
            f"Latency={metrics.mean_latency_s:.2f}s"
        )
        
        return metrics
    
    def run_full_evaluation(
        self,
        engines: dict[str, Any],
        benchmarks: dict[str, list[dict]],
        max_new_tokens: int = 512,
    ) -> dict[str, dict[str, BenchmarkMetrics]]:
        """Run evaluation across all methods and benchmarks.
        
        Args:
            engines: {method_name: engine} mapping.
            benchmarks: {benchmark_name: eval_data} mapping.
            max_new_tokens: Max tokens per sample.
        
        Returns:
            Nested dict: {benchmark: {method: metrics}}.
        """
        all_results = {}
        
        for bench_name, eval_data in benchmarks.items():
            logger.info(f"\n{'='*60}\nBenchmark: {bench_name}\n{'='*60}")
            
            bench_results = {}
            for method_name, engine in engines.items():
                metrics = self.evaluate_method(
                    method_name=method_name,
                    engine=engine,
                    eval_data=eval_data,
                    max_new_tokens=max_new_tokens,
                    benchmark_name=bench_name,
                )
                bench_results[method_name] = metrics
            
            # Print comparison table
            table = format_metrics_table(bench_results, title=f"Results: {bench_name}")
            logger.info(table)
            
            all_results[bench_name] = bench_results
        
        # Save aggregate results
        self._save_aggregate(all_results)
        
        return all_results
    
    def _save_aggregate(self, all_results: dict):
        """Save aggregate results across all benchmarks."""
        summary = {}
        for bench, methods in all_results.items():
            summary[bench] = {
                method: metrics.to_dict()
                for method, metrics in methods.items()
            }
        
        save_path = self.output_dir / "aggregate_results.json"
        with open(save_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
    
    def _get_device(self, engine: Any) -> torch.device:
        """Get the device from an engine."""
        if isinstance(engine, SpeculativeDecodingEngine):
            return next(engine.codec.parameters()).device
        elif isinstance(engine, BaselineGreedyDecoder):
            return engine.verifier.backbone.device
        return torch.device("cpu")


class AblationEvaluator:
    """Run ablation studies varying key hyperparameters.
    
    Ablations:
    1. Latent dimension: {64, 128, 256, 512}
    2. Block size: {16, 32, 64}
    3. Number of speculative blocks: {1, 2, 4, 8}
    4. Geodesic vs Euclidean interpolation
    5. With/without curvature regularization
    6. Backbone choice
    """
    
    def __init__(self, harness: EvaluationHarness):
        self.harness = harness
    
    def run_interpolation_ablation(
        self,
        geodesic_engine: SpeculativeDecodingEngine,
        euclidean_engine: SpeculativeDecodingEngine,
        eval_data: list[dict],
        benchmark_name: str = "gsm8k",
    ) -> dict[str, BenchmarkMetrics]:
        """Compare geodesic vs Euclidean interpolation."""
        results = {}
        
        results["geodesic"] = self.harness.evaluate_method(
            "geodesic", geodesic_engine, eval_data, benchmark_name=benchmark_name,
        )
        results["euclidean"] = self.harness.evaluate_method(
            "euclidean", euclidean_engine, eval_data, benchmark_name=benchmark_name,
        )
        
        return results
    
    def run_block_size_ablation(
        self,
        create_engine_fn,
        eval_data: list[dict],
        block_sizes: list[int] = [16, 32, 64],
        benchmark_name: str = "gsm8k",
    ) -> dict[str, BenchmarkMetrics]:
        """Ablate over block size."""
        results = {}
        
        for bs in block_sizes:
            engine = create_engine_fn(block_size=bs)
            name = f"block_size_{bs}"
            results[name] = self.harness.evaluate_method(
                name, engine, eval_data, benchmark_name=benchmark_name,
            )
        
        return results
