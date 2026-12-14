import numpy as np
import pytest

from graphon_control.core import CouplingKernel, interval, radial_kernel, sample_dense_wiring, sample_wiring, zeta
from graphon_control.core.wiring import calibrated_constant, min_degree, operator_error


@pytest.mark.parametrize("kind,width", [("exponential", 0.2), ("hat", 0.3), ("gaussian", 0.15), ("cosine", 0.25)])
def test_coupling_lipschitz_bound(kind, width):
    k = CouplingKernel(kind, width)
    d = np.linspace(0, 1, 4001)
    v = k.profile(d)
    assert np.isclose(v[0], 1.0)
    assert np.max(np.abs(np.diff(v) / np.diff(d))) <= k.lipschitz * (1 + 1e-3)


def test_radial_kernel_properties(rng):
    e = rng.normal(size=(1, 12, 3))
    w = radial_kernel(e, e, 0.8, 0.7)[0]
    assert np.allclose(w, w.T)
    assert np.all(np.abs(w) <= 0.7 + 1e-9)
    assert np.allclose(np.diag(w), 0.7, atol=1e-5)


def test_wiring_is_unbiased(rng):
    n = 24
    w = np.cos(np.linspace(0, 3, n))[:, None] * np.sin(np.linspace(0, 2, n))[None, :]
    acc = np.mean([sample_dense_wiring(w, 6, rng) for _ in range(3000)], axis=0)
    assert np.max(np.abs(acc - w)) < 0.12


def test_sparse_wiring_matches_dense_statistics(rng):
    w = rng.uniform(-1, 1, size=(40, 40))
    sw = sample_wiring(w, 10, rng)
    assert sw.matrix.shape == (40, 40) and sw.edges < 40 * 40
    assert np.all(np.sign(sw.to_dense()[sw.to_dense() != 0]) == np.sign(w[sw.to_dense() != 0]))


def test_zeta_monotone_and_degree_rule():
    assert zeta(256, 8) > zeta(256, 64) > zeta(256, 256)
    assert zeta(4096, 64) > zeta(256, 64)
    d = min_degree(1024, 0.5, 1.0)
    assert d is not None and zeta(1024, d) <= 0.5 < zeta(1024, d - 1)
    assert min_degree(64, 0.01, 1.0) is None


def test_operator_error_decreases_with_degree(rng):
    n = 192
    w = np.exp(-np.abs(np.subtract.outer(np.arange(n), np.arange(n))) / 30.0)
    errs = [np.mean([operator_error(w, sample_dense_wiring(w, d, rng)) for _ in range(3)]) for d in (4, 16, 64)]
    assert errs[0] > errs[1] > errs[2]
    assert all(e < zeta(n, d) for e, d in zip(errs, (4, 16, 64)))


def test_calibrated_constant_covers_observations():
    degrees = np.array([8, 16, 32])
    errors = np.array([0.2, 0.14, 0.1])
    c = calibrated_constant(errors, 256, degrees)
    assert np.all(c * zeta(256, degrees) >= errors - 1e-12)
