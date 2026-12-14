"""Wall-clock measurement helpers."""
from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Callable, Dict

import numpy as np


class Timer:
    def __init__(self):
        self.elapsed = 0.0

    def __enter__(self):
        self._t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self._t


def benchmark(fn: Callable[[], object], repeats: int = 20, warmup: int = 3) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    times = np.array(times)
    return {"mean": float(times.mean()), "std": float(times.std()), "median": float(np.median(times)),
            "p95": float(np.quantile(times, 0.95))}
