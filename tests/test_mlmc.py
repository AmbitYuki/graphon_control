import numpy as np
import pytest

from graphon_control.plants import make_plant
from graphon_control.rl.mlmc import MLMCConfig, MultilevelGradient


class FakeEvaluator:
    """Returns J_n(theta) = -|theta|^2 + c eta_n sin(sum theta): smooth objective with an O(eta_n) level bias."""

    def __init__(self, space, c: float = 0.5):
        self.space, self.c, self.module_steps = space, c, 0.0

    def returns(self, thetas, inst, wirings=None, **kw):
        thetas = np.atleast_2d(thetas)
        eta = self.space.cell_diameter(inst.n)
        self.module_steps += thetas.shape[0] * inst.n ** 2
        return -np.sum(thetas ** 2, axis=1) + self.c * eta * np.sin(thetas.sum(axis=1))

    def level_cost(self, n):
        return float(n * n)


@pytest.fixture()
def estimator():
    plant = make_plant("myriapod", horizon=10)
    cfg = MLMCConfig(n0=8, ratio=2, max_levels=3, samples=(400, 200, 100, 50), sigma=0.05, morphs_per_level=2)
    return MultilevelGradient(FakeEvaluator(plant.space), plant.spec.family, plant.space, cfg, np.random.default_rng(0))


def test_antithetic_estimator_is_unbiased_for_quadratics(estimator):
    theta = np.array([0.3, -0.2, 0.5])
    grads = [estimator.estimate(theta, 0, (1500,)).gradient for _ in range(4)]
    mean = np.mean(grads, axis=0)
    # d/dtheta of -|theta|^2 plus the level-0 bias term c eta_0 cos(sum theta)
    eta0 = estimator.eta(8)
    expected = -2 * theta + 0.5 * eta0 * np.cos(theta.sum()) * np.ones(3)
    assert np.allclose(mean, expected, atol=0.12)


def test_telescoping_recovers_fine_level_gradient(estimator):
    theta = np.array([0.3, -0.2, 0.5])
    est = estimator.estimate(theta, 3, (3000, 1500, 1000, 800))
    eta3 = estimator.eta(estimator.sizes[3])
    expected = -2 * theta + 0.5 * eta3 * np.cos(theta.sum()) * np.ones(3)
    assert np.allclose(est.gradient, expected, atol=0.2)


def test_level_variance_decays(estimator):
    theta = np.array([0.3, -0.2, 0.5])
    est = estimator.estimate(theta, 3, (300, 300, 300, 300))
    v = est.variances
    assert v[1] < 0.2 * v[0] and v[2] < v[1] and v[3] < v[2]


def test_uncoupled_levels_have_larger_variance():
    plant = make_plant("myriapod", horizon=10)
    common = dict(n0=8, ratio=2, max_levels=2, samples=(300, 300, 300), sigma=0.05, morphs_per_level=2)
    theta = np.array([0.3, -0.2, 0.5])
    var = {}
    for coupled in (True, False):
        e = MultilevelGradient(FakeEvaluator(plant.space), plant.spec.family, plant.space,
                               MLMCConfig(coupled=coupled, **common), np.random.default_rng(1))
        var[coupled] = e.estimate(theta, 2).variances[2]
    assert var[False] > 5 * var[True]


def test_reallocation_follows_variance_over_cost(estimator):
    theta = np.array([0.3, -0.2, 0.5])
    est = estimator.estimate(theta, 3, (200, 100, 50, 25))
    alloc = estimator.reallocate(est)
    assert alloc[0] >= alloc[1] >= alloc[2] >= alloc[3] >= 1


def test_refinement_rule(estimator):
    theta = np.array([0.3, -0.2, 0.5])
    est = estimator.estimate(theta, 1, (100, 50))
    big = estimator.needs_refinement(est, c_hat=1e6, tau_b=0.2, lmax=1)
    small = estimator.needs_refinement(est, c_hat=1e-9, tau_b=0.2, lmax=1)
    assert big and not small
    assert not estimator.needs_refinement(est, c_hat=1e6, tau_b=0.2, lmax=3)


def test_empirical_constant_is_order_one(estimator):
    est = estimator.estimate(np.array([0.3, -0.2, 0.5]), 2, (200, 200, 200))
    assert 0.02 < estimator.empirical_constant(est) <= 0.5


def test_module_steps_are_accounted(estimator):
    est = estimator.estimate(np.zeros(3), 1, (20, 10))
    assert est.module_steps > 0
