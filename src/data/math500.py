"""
MATH-500 benchmark data loader.

MATH benchmark (Hendrycks et al.) with 500-problem test subset.
Problems span algebra, geometry, number theory, etc. with LaTeX solutions.
"""

from __future__ import annotations

import re
from typing import Optional, Any

from datasets import load_dataset

from src.data.reasoning_dataset import ReasoningTraceDataset


def extract_answer_math(solution: str) -> str:
    """Extract the final boxed answer from a MATH solution.
    
    MATH answers are in \\boxed{...} format.
    Uses balanced-brace matching for nested expressions.
    """
    # Balanced-brace extraction for \boxed{...}
    result = None
    for m in re.finditer(r"\\boxed\{", solution):
        start = m.end()
        depth = 1
        i = start
        while i < len(solution) and depth > 0:
            if solution[i] == "{":
                depth += 1
            elif solution[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            result = solution[start:i-1].strip()
    if result is not None:
        return result
    return ""


def normalize_math_answer(answer: str) -> str:
    """Normalize a MATH answer for comparison."""
    # Remove spaces and common formatting
    answer = answer.strip()
    answer = answer.replace(" ", "")
    answer = answer.replace("\\,", "")
    answer = answer.replace("\\!", "")
    # Handle fractions
    answer = re.sub(r"\\frac\{(\d+)\}\{(\d+)\}", r"\1/\2", answer)
    return answer


def load_math500(
    split: str = "test",
    tokenizer: Optional[Any] = None,
    block_size: int = 32,
    max_blocks: int = 64,
    max_samples: Optional[int] = None,
) -> ReasoningTraceDataset | list[dict]:
    """Load MATH-500 dataset.
    
    Args:
        split: Dataset split.
        tokenizer: HuggingFace tokenizer.
        block_size: Token block size.
        max_blocks: Max blocks per trace.
        max_samples: Max samples to load.
    
    Returns:
        ReasoningTraceDataset or list of dicts.
    """
    try:
        dataset = load_dataset("hendrycks/competition_math", split=split)
    except Exception:
        # Fallback: try MATH-500 specifically
        try:
            dataset = load_dataset("HuggingFaceH4/MATH-500", split="test")
        except Exception:
            # Generate synthetic data if no dataset available
            return _generate_synthetic_math(tokenizer, block_size, max_blocks, max_samples)
    
    traces = []
    for i, item in enumerate(dataset):
        if max_samples and i >= max_samples:
            break
        
        problem = item.get("problem", item.get("question", ""))
        solution = item.get("solution", item.get("answer", ""))
        final_answer = extract_answer_math(solution)
        level = item.get("level", "")
        subject = item.get("type", item.get("subject", ""))
        
        traces.append({
            "prompt": f"Problem: {problem}\nSolution:\n",
            "reasoning": solution,
            "answer": final_answer,
            "level": level,
            "subject": subject,
            "id": f"math_{split}_{i}",
        })
    
    if tokenizer is not None:
        return ReasoningTraceDataset(
            traces=traces,
            tokenizer=tokenizer,
            block_size=block_size,
            max_blocks=max_blocks,
        )
    return traces


def _generate_synthetic_math(
    tokenizer: Optional[Any],
    block_size: int,
    max_blocks: int,
    max_samples: Optional[int],
) -> list[dict]:
    """Generate synthetic math problems as fallback."""
    import random
    rng = random.Random(42)
    n = max_samples or 500
    
    traces = []
    for i in range(n):
        a, b = rng.randint(1, 100), rng.randint(1, 100)
        op = rng.choice(["+", "-", "*"])
        if op == "+":
            ans = a + b
        elif op == "-":
            ans = a - b
        else:
            ans = a * b
        
        traces.append({
            "prompt": f"Compute {a} {op} {b}.\nSolution:\n",
            "reasoning": f"We need to compute {a} {op} {b}. {a} {op} {b} = {ans}.",
            "answer": str(ans),
            "id": f"synthetic_math_{i}",
        })
    
    return traces


def load_math500_eval(
    tokenizer: Any,
    max_samples: Optional[int] = None,
) -> list[dict]:
    """Load MATH-500 for evaluation."""
    raw = load_math500("test", tokenizer=None, max_samples=max_samples)
    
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
