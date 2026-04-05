"""
Logging utilities with rich formatting and W&B integration.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any, Optional

import torch
from rich.console import Console
from rich.logging import RichHandler
from rich.progress import Progress, SpinnerColumn, TimeElapsedColumn


console = Console()


def get_logger(
    name: str,
    level: int = logging.INFO,
    log_file: Optional[str | Path] = None,
) -> logging.Logger:
    """Create a logger with rich console + optional file output.
    
    Args:
        name: Logger name.
        level: Logging level.
        log_file: Optional path for file logging.
    
    Returns:
        Configured logger.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    if not logger.handlers:
        # Rich console handler
        rich_handler = RichHandler(
            console=console,
            show_time=True,
            show_path=False,
            markup=True,
        )
        rich_handler.setLevel(level)
        logger.addHandler(rich_handler)
        
        # File handler
        if log_file is not None:
            log_file = Path(log_file)
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(str(log_file))
            file_handler.setLevel(level)
            formatter = logging.Formatter(
                "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
            )
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
    
    return logger


class Timer:
    """Context manager for timing code blocks."""
    
    def __init__(self, name: str = "", logger: Optional[logging.Logger] = None):
        self.name = name
        self.logger = logger
        self.elapsed: float = 0.0
    
    def __enter__(self):
        self.start = time.perf_counter()
        return self
    
    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self.start
        if self.logger:
            self.logger.info(f"[bold]{self.name}[/bold]: {self.elapsed:.3f}s")


class MetricTracker:
    """Track running statistics for metrics."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self._sum: dict[str, float] = {}
        self._count: dict[str, int] = {}
        self._history: dict[str, list[float]] = {}
    
    def update(self, name: str, value: float, n: int = 1):
        """Update metric with new value."""
        if name not in self._sum:
            self._sum[name] = 0.0
            self._count[name] = 0
            self._history[name] = []
        self._sum[name] += value * n
        self._count[name] += n
        self._history[name].append(value)
    
    def avg(self, name: str) -> float:
        """Get running average of a metric."""
        if name not in self._count or self._count[name] == 0:
            return 0.0
        return self._sum[name] / self._count[name]
    
    def last(self, name: str) -> float:
        """Get last recorded value."""
        if name not in self._history or len(self._history[name]) == 0:
            return 0.0
        return self._history[name][-1]
    
    def summary(self) -> dict[str, float]:
        """Get summary of all tracked metrics."""
        return {name: self.avg(name) for name in self._sum}
    
    def history(self, name: str) -> list[float]:
        """Get full history for a metric."""
        return self._history.get(name, [])


def log_gpu_memory(logger: logging.Logger, prefix: str = ""):
    """Log current GPU memory usage."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        max_allocated = torch.cuda.max_memory_allocated() / 1e9
        logger.info(
            f"{prefix}GPU Memory: "
            f"allocated={allocated:.2f}GB, "
            f"reserved={reserved:.2f}GB, "
            f"peak={max_allocated:.2f}GB"
        )


def format_metrics(metrics: dict[str, Any], precision: int = 4) -> str:
    """Format a dictionary of metrics into a readable string."""
    parts = []
    for k, v in metrics.items():
        if isinstance(v, float):
            parts.append(f"{k}={v:.{precision}f}")
        else:
            parts.append(f"{k}={v}")
    return " | ".join(parts)
