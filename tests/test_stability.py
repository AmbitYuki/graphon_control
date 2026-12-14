import numpy as np
import pytest

from graphon_control.core import grid_placement, linalg
from graphon_control.plants import make_plant
from graphon_control.rl.certificate import (CertificateComputer, CertificateConfig, finite_difference_jacobian,
                                            fourier_certificate, solve_operating_point)
from graphon_control.theory import stability as st
from graphon_control.policies.graphon import BoundPolicy, GraphonNetwork, GraphonSpec


def test_smin_gradient_matches_finite_difference(rng):
    m = rng.normal(size=(6, 6)) * 0.3
    z = 0.9 * np.exp(0.7j)
    s, g = linalg.smin_gradient(z, m)
    for _ in range(4):
        i, j = rng.integers(0, 6, size=2)
        e = np.zeros_like(m)
        e[i, j] = 1e-6
        fd = (linalg.smin(z, m + e) - linalg.smin(z, m - e)) / 2e-6
        assert abs(fd - g[i, j]) < 1e-6


def test_power_bound_from_resolvent(rng):
    m = rng.normal(size=(8, 8)) * 0.25
    m = m / max(1.0, 1.05 * np.max(np.abs(np.linalg.eigvals(m)))) * 0.9
    theta = 0.97
    r, _ = linalg.contour_smin(m, theta, 256)
    norms = st.power_norms(m, 40)
    bound = theta ** (np.arange(41) + 1) / r
    assert np.all(norms <= bound + 1e-9)


def test_block_circulant_symbols(rng):
    n, d = 8, 2
    blocks = rng.normal(size=(n, d, d)) * 0.2
    big = np.zeros((n * d, n * d))
    for i in range(n):
        for j in range(n):
            big[i * d:(i + 1) * d, j * d:(j + 1) * d] = blocks[(i - j) % n]
    symbols = linalg.block_circulant_symbols(blocks, np.arange(n))
    ev_big = np.linalg.eigvals(big)
    ev_sym = np.concatenate([np.linalg.eigvals(s) for s in symbols])
    assert np.allclose(np.sort(np.abs(ev_big)), np.sort(np.abs(ev_sym)), atol=1e-8)
    assert np.allclose(np.sort(ev_big.real), np.sort(ev_sym.real), atol=1e-8)
    assert np.allclose(st.symbol_power_norms(symbols, 5), st.power_norms(big, 5))


def test_certificate_logic():
    cert = st.Certificate(0.2, 0.2, 0.3, 0.05, 16, 0.98, 0.5, 0.5)
    assert cert.r_lower == pytest.approx(0.15)
    assert cert.certifies(0.1) and not cert.certifies(0.16)
    sizes = [4, 8, 16, 32]
    eta = lambda n: 1.0 / n
    assert st.certified_sizes(cert, sizes, eta) == [16, 32]
    assert st.smallest_certified_size(cert, sizes, eta) == 16
    assert np.all(np.isinf(cert.power_bound(np.arange(3), 0.5)))


def test_operating_point_solves_fixed_point(plant, tiny_network, theta, rng):
    morph = plant.spec.family.sample(rng)
    inst = morph.instantiate(grid_placement(plant.space, 4))
    pol = BoundPolicy(tiny_network, tiny_network.layout.unflatten(theta), inst)
    from graphon_control.plants.sim import one_step_map
    f = one_step_map(plant, pol, inst)
    s = solve_operating_point(f, np.zeros(4 * plant.d_s))
    assert np.linalg.norm(f(s) - s) < 1e-8
    jac = finite_difference_jacobian(f, s)
    assert jac.shape == (24, 24)


def test_certificate_gradient_matches_finite_difference(plant, tiny_network, theta, rng):
    morph = plant.spec.family.sample(rng)
    comp = CertificateComputer(plant, tiny_network, CertificateConfig(n_ref=4, contour_points=32, theta=0.9998))
    res = comp.compute(theta, morph)
    s_star = res.operating_point
    key = "r_glob" if res.minimiser == "global" else "r_loc"
    f = lambda th: getattr(comp.compute(th, morph, with_gradient=False, s_star=s_star).certificate, key)
    idx = rng.choice(theta.size, 6, replace=False)
    scale = np.max(np.abs(res.gradient)) + 1e-12
    for i in idx:
        e = np.zeros_like(theta)
        e[i] = 1e-5
        fd = (f(theta + e) - f(theta - e)) / 2e-5
        assert abs(fd - res.gradient[i]) < 0.15 * scale


def test_certificate_fields_are_consistent(plant, tiny_network, theta, rng):
    comp = CertificateComputer(plant, tiny_network, CertificateConfig(n_ref=4, contour_points=16, theta=0.9998))
    c = comp.compute(theta, plant.spec.family.sample(rng), with_gradient=False).certificate
    assert c.r_hat == min(c.r_glob, c.r_loc) and c.omega_ref >= 0 and c.n_ref == 4


def test_fourier_certificate_on_ring():
    plant = make_plant("platoon", horizon=20)
    sp = plant.spec
    net = GraphonNetwork(GraphonSpec(sp.d_s, sp.d_a, sp.xi_dim, 1, d_h=6, layers=2, enc_hidden=6, dec_hidden=6, embed_hidden=6))
    rng = np.random.default_rng(3)
    theta = net.init(rng)
    morph = sp.family.sample(rng)
    radius, symbols = fourier_certificate(plant, net, theta, morph, theta=0.9995, n_fine=32, modes=8)
    assert symbols.shape[1:] == (2, 2) and radius >= 0
    inst = morph.instantiate(grid_placement(plant.space, 32))
    from graphon_control.plants.sim import one_step_map
    f = one_step_map(plant, BoundPolicy(net, net.layout.unflatten(theta), inst), inst)
    s = solve_operating_point(f, np.zeros(64))
    jac = finite_difference_jacobian(f, s)
    sym_ev = np.sort(np.abs(np.concatenate([np.linalg.eigvals(x) for x in linalg.block_circulant_symbols(
        jac[:, :2].reshape(32, 2, 2), np.arange(32))])))
    assert np.allclose(sym_ev, np.sort(np.abs(np.linalg.eigvals(jac))), atol=1e-6)
