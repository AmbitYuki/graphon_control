"""Line-delimited JSON metric logging."""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, Optional


class MetricLogger:
    def __init__(self, run_dir: Optional[str] = None, stream=None, filename: str = "metrics.jsonl"):
        self.stream = sys.stdout if stream is None else stream
        self.path = None
        if run_dir:
            os.makedirs(run_dir, exist_ok=True)
            self.path = os.path.join(run_dir, filename)
        self.start = time.time()

    def log(self, row: Dict[str, float], echo: bool = True) -> None:
        row = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in row.items()}
        if self.path:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
        if echo and self.stream is not None:
            parts = [f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()
                     if k in ("iter", "return", "r_hat", "grad_norm", "lmax", "budget_excess")]
            self.stream.write(" ".join(parts) + "\n")
            self.stream.flush()
