import numpy as np
import pytest

from graphon_control.core import grid_placement
from graphon_control.plants import REGISTRY, make_plant, rollout
from graphon_control.plants.perturbations import HybridContactPlant, NearestNeighbourPlant

TABLE = {"myriapod": (0.08, 0.05, 0.04), "softarm": (0.10, 0.04, 0.06), "formation": (0.03, 0.035, 0.015),
         "platoon": (0.02, 0.03, 0.01)}


@pytest.mark.parametrize("name", list(REGISTRY))
def test_plants_build(name):
    p = make_plant(name)
    sp = p.spec
    assert sp.A0.shape == (sp.d_s, sp.d_s) and sp.B0.shape == (sp.d_s, sp.d_a)
    assert p.space.q in (1, 2, 3)


@pytest.mark.parametrize("name", list(TABLE))
def test_constants_match_table(name):
    p = make_plant(name)
    c = p.constants()
    ls, la, kg = TABLE[name]
    assert abs(np.linalg.norm(p.spec.A0, 2) - 0.85 * ls) < 1e-9
    assert c.L_F_s <= ls + 1e-9 and c.L_F_a <= la + 1e-9
    assert abs(c.k_max * c.L_G - kg) < 1e-9


def test_coupling_matches_double_sum(plant, rng):
    n = 12
    coords = plant.space.sample(n, rng)
    k = plant.coupling_matrix(coords)
    s = rng.normal(size=(2, n, plant.d_s)) * 0.3
    got = plant.coupling(s, k)
    sp = plant.spec
    phi = np.tanh(s @ sp.phi_matrix.T)
    ref = np.zeros_like(s)
    for b in range(2):
        for i in range(n):
            acc = sum(k[i, j] * (phi[b, j] - phi[b, i]) for j in range(n)) / n
            ref[b, i] = sp.gamma @ acc
    assert np.allclose(got, ref)


def test_step_respects_state_bound_and_reward_range(plant, rng):
    n = 8
    inst = plant.spec.family.sample(rng).instantiate(grid_placement(plant.space, n))
    s = rng.normal(size=(1, n, plant.d_s)) * 10
    s2 = plant.step(s, np.ones((1, n, plant.d_a)) * 5, inst.xi[None], plant.coupling_matrix(inst.coords))
    assert np.all(np.linalg.norm(s2, axis=-1) <= plant.spec.s_max + 1e-9)
    r = plant.reward(s2, np.zeros((1, n, plant.d_a)))
    assert np.all((r > 0) & (r <= 1))


def test_step_tensor_agrees_with_step(plant, rng):
    from graphon_control.nn import Tensor
    n = 6
    inst = plant.spec.family.sample(rng).instantiate(grid_placement(plant.space, n))
    s = rng.normal(size=(2, n, plant.d_s)) * 0.2
    a = rng.normal(size=(2, n, plant.d_a)) * 0.3
    k = plant.coupling_matrix(inst.coords)
    assert np.allclose(plant.step(s, a, inst.xi[None], k), plant.step_tensor(s, Tensor(a), inst.xi[None], k).data)


def test_action_effect_is_affine(plant, rng):
    n = 5
    inst = plant.spec.family.sample(rng).instantiate(grid_placement(plant.space, n))
    k = plant.coupling_matrix(inst.coords)
    s = np.zeros((1, n, plant.d_s))
    f = lambda a: plant.step(s, a, inst.xi[None], k)
    a = rng.normal(size=(1, n, plant.d_a)) * 0.2
    assert np.allclose(f(2 * a) - f(0 * a), 2 * (f(a) - f(0 * a)))


def test_open_loop_radius_and_defaults():
    d = make_plant("platoon").spec.certificate_defaults()
    assert d["rho_open"] < d["theta"] < 1.0 and d["r_min"] > 0


def test_perturbed_plants_run(plant, rng):
    inst = plant.spec.family.sample(rng).instantiate(grid_placement(plant.space, 8))
    for variant in (HybridContactPlant(plant.spec), NearestNeighbourPlant(plant.spec)):
        k = variant.coupling_matrix(inst.coords)
        s = variant.step(inst.s0[None], np.zeros((1, 8, plant.d_a)), inst.xi[None], k)
        assert np.all(np.isfinite(s))
    nn_k = NearestNeighbourPlant(plant.spec).coupling_matrix(inst.coords)
    assert (nn_k > 0).sum(axis=1).max() == 2
