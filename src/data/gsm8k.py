"""
GSM8K benchmark data loader.

Grade School Math 8K: math word problems with step-by-step solutions.
Used first to train the codec on reasoning traces, then to evaluate
the speculative decoding system.
"""

from __future__ import annotations

import re
import json
from typing import Optional, Any

from datasets import load_dataset

from src.data.reasoning_dataset import ReasoningTraceDataset


def extract_answer_gsm8k(solution: str) -> str:
    """Extract the final numerical answer from a GSM8K solution.
    
    GSM8K answers are formatted as: "#### <number>"
    """
    match = re.search(r"####\s*(.+)", solution)
    if match:
        return match.group(1).strip().replace(",", "")
    return ""


def load_gsm8k(
    split: str = "train",
    tokenizer: Optional[Any] = None,
    block_size: int = 32,
    max_blocks: int = 64,
    max_samples: Optional[int] = None,
) -> ReasoningTraceDataset | list[dict]:
    """Load GSM8K dataset.
    
    Args:
        split: "train" or "test".
        tokenizer: HuggingFace tokenizer. If None, returns raw dicts.
        block_size: Token block size for the codec.
        max_blocks: Max blocks per trace.
        max_samples: Limit number of samples (for debugging).
    
    Returns:
        ReasoningTraceDataset if tokenizer provided, else list of dicts.
    """
    dataset = load_dataset("openai/gsm8k", "main", split=split)
    
    traces = []
    for i, item in enumerate(dataset):
        if max_samples and i >= max_samples:
            break
        
        question = item["question"]
        answer_text = item["answer"]
        final_answer = extract_answer_gsm8k(answer_text)
        
        # Split into reasoning and answer
        reasoning = answer_text.split("####")[0].strip()
        
        traces.append({
            "prompt": f"Question: {question}\nLet's solve this step by step.\n",
            "reasoning": reasoning,
            "answer": final_answer,
            "id": f"gsm8k_{split}_{i}",
        })
    
    if tokenizer is not None:
        return ReasoningTraceDataset(
            traces=traces,
            tokenizer=tokenizer,
            block_size=block_size,
            max_blocks=max_blocks,
        )
    return traces


def load_gsm8k_eval(
    tokenizer: Any,
    max_samples: Optional[int] = None,
) -> list[dict]:
    """Load GSM8K test set for evaluation.
    
    Returns a list of dicts with prompt_ids and ground truth answer.
    """
    raw = load_gsm8k("test", tokenizer=None, max_samples=max_samples)
    
    eval_data = []
    for item in raw:
        prompt_ids = tokenizer.encode(item["prompt"], return_tensors="pt")
        eval_data.append({
            "prompt_ids": prompt_ids,
            "prompt_text": item["prompt"],
            "answer": item["answer"],
            "id": item["id"],
        })
    
    return eval_data
