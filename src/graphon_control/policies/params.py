"""Parameter layout: dictionaries of named arrays <-> flat vectors, with an optional leading batch axis."""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, Mapping, Tuple

import numpy as np

from ..nn import Parameter, Tensor


class ParamLayout:
    def __init__(self, shapes: Mapping[str, Tuple[int, ...]]):
        self.shapes = OrderedDict(shapes)
        self.sizes = OrderedDict((k, int(np.prod(v))) for k, v in self.shapes.items())
        self.size = int(sum(self.sizes.values()))
        offsets, o = {}, 0
        for k, sz in self.sizes.items():
            offsets[k] = (o, o + sz)
            o += sz
        self.offsets = offsets

    def flatten(self, params: Mapping[str, np.ndarray]) -> np.ndarray:
        return np.concatenate([np.asarray(params[k]).reshape(-1) for k in self.shapes])

    def unflatten(self, vec: np.ndarray) -> Dict[str, np.ndarray]:
        """(p,) -> arrays with leading axis 1."""
        return {k: vec[a:b].reshape((1,) + self.shapes[k]) for k, (a, b) in self.offsets.items()}

    def unflatten_batch(self, mat: np.ndarray) -> Dict[str, np.ndarray]:
        """(B, p) -> arrays with leading axis B."""
        return {k: mat[:, a:b].reshape((mat.shape[0],) + self.shapes[k]) for k, (a, b) in self.offsets.items()}

    def to_tensors(self, params: Mapping[str, np.ndarray], requires_grad: bool = True) -> Dict[str, Tensor]:
        return {k: (Parameter(v.copy(), name=k) if requires_grad else Tensor(v.copy())) for k, v in params.items()}

    def gradient_vector(self, tensors: Mapping[str, Tensor]) -> np.ndarray:
        parts = []
        for k in self.shapes:
            g = tensors[k].grad
            parts.append(np.zeros(self.sizes[k]) if g is None else g.reshape(-1))
        return np.concatenate(parts)

    def group_slices(self, prefix: str) -> np.ndarray:
        idx = [np.arange(a, b) for k, (a, b) in self.offsets.items() if k.startswith(prefix)]
        return np.concatenate(idx) if idx else np.zeros(0, dtype=int)
