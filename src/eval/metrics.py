"""
Evaluation metrics for speculative decoding on reasoning benchmarks.

Reports: exact match accuracy, verifier calls, accepted block length,
wall-clock latency, token throughput, rollback statistics, memory usage.
"""

from __future__ import annotations

import re
import math
from typing import Optional
from dataclasses import dataclass, field

import numpy as np


@dataclass
class BenchmarkMetrics:
    """Aggregated metrics for a benchmark evaluation run."""
    # Accuracy
    exact_match: float = 0.0
    num_correct: int = 0
    num_total: int = 0
    
    # Throughput
    mean_tokens_per_second: float = 0.0
    median_tokens_per_second: float = 0.0
    
    # Latency
    mean_latency_s: float = 0.0
    median_latency_s: float = 0.0
    p95_latency_s: float = 0.0
    
    # Speculation efficiency
    mean_verifier_calls: float = 0.0
    mean_drafter_calls: float = 0.0
    mean_accepted_blocks: float = 0.0
    mean_accepted_tokens: float = 0.0
    
    # Rollback
    mean_rollbacks: float = 0.0
    rollback_rate: float = 0.0
    speculation_efficiency: float = 0.0
    
    # Resource usage
    peak_memory_gb: float = 0.0
    mean_tokens_generated: float = 0.0
    
    # Per-sample details
    per_sample: list[dict] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "per_sample"}


def _extract_boxed(text: str) -> Optional[str]:
    """Extract content from \\boxed{...} with balanced brace matching."""
    pattern = r"\\boxed\{"
    for m in re.finditer(pattern, text):
        start = m.end()
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            return text[start : i - 1].strip()
    return None


def extract_numerical_answer(text: str) -> Optional[str]:
    """Extract the final numerical answer from generated text.
    
    Tries multiple extraction patterns:
    1. #### <number>  (GSM8K format)
    2. \\boxed{<answer>}  (MATH format)
    3. "The answer is <number>"
    4. Last number in the text
    """
    # GSM8K format
    match = re.search(r"####\s*(-?[\d,]+\.?\d*)", text)
    if match:
        return match.group(1).replace(",", "")
    
    # MATH boxed format (balanced braces)
    boxed = _extract_boxed(text)
    if boxed is not None:
        return boxed
    
    # "The answer is X" pattern — capture number, strip trailing period
    match = re.search(r"[Tt]he (?:final )?answer is[:\s]*(-?[\d,]+\.?\d*)", text)
    if match:
        ans = match.group(1).replace(",", "")
        # Strip trailing dot if no decimals follow
        if ans.endswith("."):
            ans = ans[:-1]
        return ans
    
    # Last number in text
    numbers = re.findall(r"-?[\d,]+\.?\d*", text)
    if numbers:
        ans = numbers[-1].replace(",", "")
        if ans.endswith("."):
            ans = ans[:-1]
        return ans
    
    return None


def normalize_answer(answer: str) -> str:
    """Normalize an answer string for comparison."""
    if answer is None:
        return ""
    answer = str(answer).strip()
    answer = answer.replace(",", "")
    answer = answer.replace(" ", "")
    # Handle fractions
    answer = re.sub(r"\\frac\{(\d+)\}\{(\d+)\}", r"\1/\2", answer)
    # Remove trailing zero decimals
    if "." in answer:
        answer = answer.rstrip("0").rstrip(".")
    return answer


def check_answer(predicted: str, ground_truth: str) -> bool:
    """Check if predicted answer matches ground truth.
    
    Tries string matching first, then numerical comparison.
    """
    pred_norm = normalize_answer(predicted)
    gt_norm = normalize_answer(ground_truth)
    
    # Exact string match
    if pred_norm == gt_norm:
        return True
    
    # Numerical comparison
    try:
        pred_num = float(pred_norm.replace("/", "÷"))
    except (ValueError, ZeroDivisionError):
        try:
            # Handle fractions
            if "/" in pred_norm:
                parts = pred_norm.split("/")
                pred_num = float(parts[0]) / float(parts[1])
            else:
                return False
        except (ValueError, ZeroDivisionError):
            return False
    
    try:
        gt_num = float(gt_norm.replace("/", "÷"))
    except (ValueError, ZeroDivisionError):
        try:
            if "/" in gt_norm:
                parts = gt_norm.split("/")
                gt_num = float(parts[0]) / float(parts[1])
            else:
                return False
        except (ValueError, ZeroDivisionError):
            return False
    
    # Allow small numerical tolerance
    return abs(pred_num - gt_num) < 1e-4


def compute_metrics(
    results: list[dict],
) -> BenchmarkMetrics:
    """Compute aggregate metrics from per-sample results.
    
    Each result dict should have:
    - "predicted_answer": str
    - "ground_truth": str  
    - "wall_time": float
    - "num_tokens": int
    - "tokens_per_second": float
    - "num_verifier_calls": int
    - "num_drafter_calls": int
    - "num_rollbacks": int
    - "avg_accepted_blocks": float
    - "avg_accepted_tokens": float
    - "memory_peak_gb": float
    
    Returns:
        Aggregated BenchmarkMetrics.
    """
    if len(results) == 0:
        return BenchmarkMetrics()
    
    n = len(results)
    
    # Accuracy
    correct = sum(
        1 for r in results
        if check_answer(r.get("predicted_answer", ""), r.get("ground_truth", ""))
    )
    
    # Throughput
    tps = [r.get("tokens_per_second", 0.0) for r in results]
    
    # Latency
    latencies = [r.get("wall_time", 0.0) for r in results]
    
    # Speculation stats
    verifier_calls = [r.get("num_verifier_calls", 0) for r in results]
    drafter_calls = [r.get("num_drafter_calls", 0) for r in results]
    rollbacks = [r.get("num_rollbacks", 0) for r in results]
    accepted_blocks = [r.get("avg_accepted_blocks", 0.0) for r in results]
    accepted_tokens = [r.get("avg_accepted_tokens", 0.0) for r in results]
    tokens_generated = [r.get("num_tokens", 0) for r in results]
    memory = [r.get("memory_peak_gb", 0.0) for r in results]
    
    # Total speculation steps for rollback rate
    total_drafter = sum(drafter_calls)
    total_rollbacks = sum(rollbacks)
    
    metrics = BenchmarkMetrics(
        exact_match=correct / n,
        num_correct=correct,
        num_total=n,
        mean_tokens_per_second=np.mean(tps),
        median_tokens_per_second=np.median(tps),
        mean_latency_s=np.mean(latencies),
        median_latency_s=np.median(latencies),
        p95_latency_s=np.percentile(latencies, 95),
        mean_verifier_calls=np.mean(verifier_calls),
        mean_drafter_calls=np.mean(drafter_calls),
        mean_accepted_blocks=np.mean(accepted_blocks),
        mean_accepted_tokens=np.mean(accepted_tokens),
        mean_rollbacks=np.mean(rollbacks),
        rollback_rate=total_rollbacks / max(total_drafter, 1),
        peak_memory_gb=max(memory) if memory else 0.0,
        mean_tokens_generated=np.mean(tokens_generated),
        per_sample=results,
    )
    
    # Compute speculation efficiency
    total_saved = sum((r.get("rollback_stats") or {}).get("tokens_saved", 0) for r in results)
    total_wasted = sum((r.get("rollback_stats") or {}).get("tokens_wasted", 0) for r in results)
    total_spec = total_saved + total_wasted
    metrics.speculation_efficiency = total_saved / max(total_spec, 1)
    
    return metrics


def format_metrics_table(
    metrics_dict: dict[str, BenchmarkMetrics],
    title: str = "Results",
) -> str:
    """Format multiple benchmark results as a text table.
    
    Args:
        metrics_dict: {method_name: BenchmarkMetrics} for each method.
        title: Table title.
    
    Returns:
        Formatted string table.
    """
    lines = [f"\n{'='*80}", f"  {title}", f"{'='*80}"]
    
    header = f"{'Method':<25} {'Acc%':>6} {'TPS':>8} {'Lat(s)':>8} {'VCalls':>7} {'RBRate':>7} {'SpecEff':>8} {'Mem(GB)':>8}"
    lines.append(header)
    lines.append("-" * 80)
    
    for name, m in metrics_dict.items():
        line = (
            f"{name:<25} "
            f"{m.exact_match*100:>6.1f} "
            f"{m.mean_tokens_per_second:>8.1f} "
            f"{m.mean_latency_s:>8.2f} "
            f"{m.mean_verifier_calls:>7.1f} "
            f"{m.rollback_rate:>7.3f} "
            f"{m.speculation_efficiency:>8.3f} "
            f"{m.peak_memory_gb:>8.1f}"
        )
        lines.append(line)
    
    lines.append("=" * 80)
    return "\n".join(lines)
