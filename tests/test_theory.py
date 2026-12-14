import numpy as np
import pytest

from graphon_control.theory import cost_exponents, fit_loglog_slope, grid_exponents, placement_bound, transfer_constants
from graphon_control.theory import multilevel as ml
from graphon_control.theory.constants import PolicyConstants
from graphon_control.plants import make_plant
from graphon_control.theory.transfer import sparse_bound, two_size_bound, wiring_term


def policy_consts(**kw):
    base = dict(L_enc_s=1.0, L_enc_xi=0.5, L_enc_x=0.5, L_dec_h=1.0, L_dec_xi=0.5, L_dec_x=0.5, norm_U=[0.6, 0.6, 0.6],
                norm_V=[0.55, 0.55, 0.55], L_W=2.0, R_W=1.0, L_beta=0.5, beta_max=1.0, R0=2.0)
    base.update(kw)
    return PolicyConstants(**base)


def test_policy_constants_formulas():
    c = policy_consts()
    assert np.isclose(c.Lambda(0.0), 1.15 ** 3)
    assert np.isclose(c.L_Pi(), 1.15 ** 3)
    assert c.Lambda(1.0) > c.Lambda(0.0)
    R = c.activation_bounds()
    assert np.isclose(R[1], 1.15 * R[0] + 1.0)
    assert c.kappa_Pi_zeta(1.0) > 0 and c.kappa_Pi_eta(1.0, 0.0) > 0


def test_closed_loop_constants():
    plant = make_plant("myriapod")
    pc = policy_consts()
    tc = transfer_constants(plant.constants(), pc, plant.delta, plant.horizon)
    pcn = plant.constants()
    assert np.isclose(tc.L_cl, pcn.L_F_s + pcn.L_F_a * pc.L_Pi() + 2 * pcn.k_max * pcn.L_G)
    assert np.isclose(tc.amplification, np.exp(tc.L_cl * plant.delta * plant.horizon))
    assert tc.C_H > 0 and tc.C_H_plus >= tc.C_H and tc.C_H_zeta > 0


def test_constants_grow_with_budget_and_horizon():
    plant = make_plant("myriapod")
    lo = transfer_constants(plant.constants(), policy_consts(norm_U=[0.3] * 3, norm_V=[0.3] * 3), plant.delta, plant.horizon)
    hi = transfer_constants(plant.constants(), policy_consts(), plant.delta, plant.horizon)
    assert hi.C_H > lo.C_H and hi.amplification > lo.amplification
    long = transfer_constants(plant.constants(), policy_consts(), plant.delta, 2 * plant.horizon)
    assert long.C_H > hi.C_H


def test_contraction_variant_is_smaller_when_rate_large():
    plant = make_plant("myriapod")
    tc = transfer_constants(plant.constants(), policy_consts(), plant.delta, plant.horizon, contraction_rate=0.5)
    assert tc.C_H_con is not None and tc.C_H_con < tc.C_H


def test_bounds_scale_linearly_in_eta():
    plant = make_plant("myriapod")
    tc = transfer_constants(plant.constants(), policy_consts(), plant.delta, plant.horizon)
    assert np.isclose(placement_bound(tc, 0.02), 2 * placement_bound(tc, 0.01))
    assert np.isclose(two_size_bound(tc, 0.01, 0.02), tc.C_H * 0.03)
    assert sparse_bound(tc, 0.01, 1024, 2) is None
    assert sparse_bound(tc, 0.01, 1024, 1024) is not None
    assert wiring_term(tc, 1024, 64) > wiring_term(tc, 1024, 256)


def test_fit_loglog_slope():
    n = np.array([8, 16, 32, 64, 128])
    s, se, _ = fit_loglog_slope(n, 3.0 * n ** -1.5)
    assert abs(s + 1.5) < 1e-9 and se < 1e-9


@pytest.mark.parametrize("q,single,multi", [(1, 4.0, 2.0), (2, 6.0, 4.0), (3, 8.0, 6.0)])
def test_cost_exponents(q, single, multi):
    e = grid_exponents(q)
    assert np.isclose(e.single_level, single) and np.isclose(e.multilevel, multi)
    assert np.isclose(e.speedup, 2.0)
    assert e.log_power == (2 if q == 1 else 0)


def test_cost_exponent_regimes():
    assert cost_exponents(1.0, 1.0).multilevel == 2.0 and cost_exponents(1.0, 1.0).log_power == 0
    assert cost_exponents(0.5, 2.0).multilevel > 2.0


def test_allocation_and_costs():
    v, c = np.array([1.0, 0.1, 0.01]), np.array([1.0, 4.0, 16.0])
    n = ml.optimal_allocation(v, c, 0.01)
    assert n[0] > n[1] > n[2] >= 1
    assert ml.multilevel_cost(v, c, 0.01) < ml.single_level_cost(1.0, 16.0, 0.01)
    alloc = ml.allocation_for_budget(v, c, 1000.0)
    assert abs(np.sum(alloc * c) - 1000.0) / 1000.0 < 0.3


def test_variance_and_bias_bounds_scale():
    assert np.isclose(ml.variance_bound(10, 0.05, 1.0, 0.1, 0.2) / ml.variance_bound(10, 0.05, 1.0, 0.05, 0.1), 4.0)
    assert np.isclose(ml.bias_bound(10, 0.05, 2.0, 0.1), 2 * ml.bias_bound(10, 0.05, 1.0, 0.1))
