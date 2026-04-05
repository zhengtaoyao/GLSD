"""
Countdown game benchmark data loader.

Countdown: A symbolic reasoning task where given a target number and a set of
numbers, find arithmetic operations to reach the target. This tests
compositional/symbolic reasoning capabilities.
"""

from __future__ import annotations

import random
import itertools
from typing import Optional, Any

from src.data.reasoning_dataset import ReasoningTraceDataset


def generate_countdown_problem(
    rng: random.Random,
    n_numbers: int = 6,
    large_pool: list[int] | None = None,
    small_pool: list[int] | None = None,
) -> dict:
    """Generate a Countdown numbers game problem.
    
    Args:
        rng: Random number generator.
        n_numbers: Number of available numbers.
        large_pool: Pool of large numbers.
        small_pool: Pool of small numbers.
    
    Returns:
        Dict with problem, solution, and answer.
    """
    if large_pool is None:
        large_pool = [25, 50, 75, 100]
    if small_pool is None:
        small_pool = list(range(1, 11)) * 2
    
    # Choose numbers
    n_large = rng.randint(0, min(4, n_numbers))
    n_small = n_numbers - n_large
    
    numbers = rng.sample(large_pool, n_large) + rng.sample(small_pool, n_small)
    rng.shuffle(numbers)
    
    # Generate target by applying random operations
    target, steps = _generate_solvable_target(rng, numbers)
    
    # Format problem
    numbers_str = ", ".join(str(n) for n in numbers)
    prompt = (
        f"Using the numbers [{numbers_str}], reach the target {target}. "
        f"You may use +, -, *, / and each number at most once.\n"
        f"Solution:\n"
    )
    
    reasoning = " ".join(steps) + f" The answer is {target}."
    
    return {
        "prompt": prompt,
        "reasoning": reasoning,
        "answer": str(target),
        "numbers": numbers,
        "target": target,
    }


def _generate_solvable_target(
    rng: random.Random,
    numbers: list[int],
    max_steps: int = 4,
) -> tuple[int, list[str]]:
    """Generate a target that is solvable with the given numbers.
    
    Uses forward generation: apply random operations to produce a target.
    """
    available = list(numbers)
    steps = []
    
    n_ops = rng.randint(2, min(max_steps, len(available) - 1))
    
    for _ in range(n_ops):
        if len(available) < 2:
            break
        
        # Pick two numbers
        idx1, idx2 = rng.sample(range(len(available)), 2)
        a, b = available[idx1], available[idx2]
        
        # Pick operation (avoid division by zero, negative results)
        ops = ["+", "-", "*"]
        if b != 0 and a % b == 0:
            ops.append("/")
        
        op = rng.choice(ops)
        
        if op == "+":
            result = a + b
        elif op == "-":
            result = max(a, b) - min(a, b)
            a, b = max(a, b), min(a, b)
        elif op == "*":
            result = a * b
        else:
            result = a // b
        
        steps.append(f"{a} {op} {b} = {result}.")
        
        # Remove used numbers, add result
        for idx in sorted([idx1, idx2], reverse=True):
            available.pop(idx)
        available.append(result)
    
    target = available[-1]
    # Ensure target is in a reasonable range
    orig_target = target
    target = max(100, min(999, abs(target)))
    if target != orig_target:
        # Replace last step with corrected target
        if steps:
            steps[-1] = steps[-1].rsplit("=", 1)[0] + f"= {target}."
    
    return target, steps


def load_countdown(
    n_problems: int = 500,
    tokenizer: Optional[Any] = None,
    block_size: int = 32,
    max_blocks: int = 32,
    seed: int = 42,
) -> ReasoningTraceDataset | list[dict]:
    """Generate Countdown benchmark problems.
    
    Args:
        n_problems: Number of problems to generate.
        tokenizer: HuggingFace tokenizer.
        block_size: Token block size.
        max_blocks: Max blocks per trace.
        seed: Random seed.
    
    Returns:
        ReasoningTraceDataset or list of dicts.
    """
    rng = random.Random(seed)
    
    traces = []
    for i in range(n_problems):
        problem = generate_countdown_problem(rng)
        problem["id"] = f"countdown_{i}"
        traces.append(problem)
    
    if tokenizer is not None:
        return ReasoningTraceDataset(
            traces=traces,
            tokenizer=tokenizer,
            block_size=block_size,
            max_blocks=max_blocks,
        )
    return traces


def load_countdown_eval(
    tokenizer: Any,
    n_problems: int = 500,
    seed: int = 42,
) -> list[dict]:
    """Load Countdown for evaluation."""
    raw = load_countdown(n_problems, tokenizer=None, seed=seed)
    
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
