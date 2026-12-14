"""Checkpoints and result files."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, List

import numpy as np


def _jsonable(obj: Any):
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return str(obj)


def save_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=_jsonable)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def save_checkpoint(path: str, theta: np.ndarray, config: Any, history: List[Dict[str, float]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    keys = sorted({k for row in history for k in row}) if history else []
    table = {k: np.array([row.get(k, np.nan) for row in history], dtype=float) for k in keys}
    np.savez(path, theta=theta, config=json.dumps(config, default=_jsonable), **{f"hist_{k}": v for k, v in table.items()})


def load_checkpoint(path: str) -> Dict[str, Any]:
    data = np.load(path, allow_pickle=False)
    history = {k[5:]: data[k] for k in data.files if k.startswith("hist_")}
    return {"theta": data["theta"], "config": json.loads(str(data["config"])), "history": history}
