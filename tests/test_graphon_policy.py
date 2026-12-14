import numpy as np
import pytest

from graphon_control.core import grid_placement, sample_wiring
from graphon_control.nn import Tensor
from graphon_control.plants import rollout
from graphon_control.policies.graphon import BoundPolicy, GraphonNetwork, GraphonSpec, init_params, param_shapes
from graphon_control.theory import policy_constants


def make_inst(plant, rng, n):
    morph = plant.spec.family.sample(rng)
    return morph.instantiate(grid_placement(plant.space, n))


def test_layout_roundtrip(tiny_network, theta):
    params = tiny_network.layout.unflatten(theta)
    assert set(params) == set(param_shapes(tiny_network.spec))
    back = tiny_network.layout.flatten({k: v[0] for k, v in params.items()})
    assert np.array_equal(back, theta)
    batch = tiny_network.layout.unflatten_batch(np.stack([theta, theta + 1.0]))
    assert batch["U0"].shape[0] == 2


def test_batched_equals_single(plant, tiny_network, theta, rng):
    inst = make_inst(plant, rng, 12)
    thetas = np.stack([theta, theta + 0.05 * rng.normal(size=theta.shape)])
    s = rng.normal(size=(2, 12, plant.d_s)) * 0.3
    batch = BoundPolicy(tiny_network, tiny_network.layout.unflatten_batch(thetas), inst).act(s)
    for b in range(2):
        single = BoundPolicy(tiny_network, tiny_network.layout.unflatten(thetas[b]), inst).act(s[b:b + 1])
        assert np.allclose(batch[b], single[0])


def test_tensor_forward_matches_numpy(plant, tiny_network, theta, rng):
    inst = make_inst(plant, rng, 10)
    params = tiny_network.layout.unflatten(theta)
    s = rng.normal(size=(3, 10, plant.d_s)) * 0.3
    ref = tiny_network.forward(tiny_network.prepare(params, inst.xi, inst.coords), s)
    ten = tiny_network.layout.to_tensors(params, True)
    out = tiny_network.forward(tiny_network.prepare(ten, inst.xi, inst.coords), s)
    assert isinstance(out, Tensor) and np.allclose(out.data, ref)
    out.sum().backward()
    assert all(t.grad is not None for k, t in ten.items() if not k.startswith(("eb1", "bb")) or True)


def test_spectral_caps_enforce_budget(plant, rng):
    sp = plant.spec
    for budget in ("spectral", "none"):
        net = GraphonNetwork(GraphonSpec(sp.d_s, sp.d_a, sp.xi_dim, 1, d_h=8, layers=2, enc_hidden=8, dec_hidden=8,
                                         embed_hidden=8, budget=budget))
        params = init_params(net.spec, rng)
        for k in params:
            if k.startswith(("U", "V")) and k[1:].isdigit():
                params[k] = params[k] * 8.0
        batch = {k: v[None] for k, v in params.items()}
        c = policy_constants(net, batch, cond_bound=2.0)
        if budget == "spectral":
            assert max(c.layer_norms()) <= net.spec.lambda_max + 1e-9
        else:
            assert max(c.layer_norms()) > net.spec.lambda_max


def test_empirical_lipschitz_below_constant(plant, tiny_network, theta, rng):
    inst = make_inst(plant, rng, 16)
    pol = BoundPolicy(tiny_network, tiny_network.layout.unflatten(theta), inst)
    c = policy_constants(tiny_network, tiny_network.layout.unflatten(theta), cond_bound=2.0)
    worst = 0.0
    for _ in range(40):
        s = rng.normal(size=(1, 16, plant.d_s)) * 0.5
        d = rng.normal(size=s.shape) * 0.05
        da = np.sqrt(np.mean(np.sum((pol.act(s + d) - pol.act(s)) ** 2, axis=-1)))
        ds = np.sqrt(np.mean(np.sum(d ** 2, axis=-1)))
        worst = max(worst, da / ds)
    assert worst <= c.L_Pi() + 1e-9


def test_sparse_wiring_policy_approaches_dense(plant, tiny_network, theta, rng):
    inst = make_inst(plant, rng, 64)
    params = tiny_network.layout.unflatten(theta)
    dense = BoundPolicy(tiny_network, params, inst)
    s = rng.normal(size=(1, 64, plant.d_s)) * 0.4
    err = []
    for d in (4, 64):
        w = [sample_wiring(np.asarray(m)[0], d, rng) for m in dense.prepared.W]
        err.append(np.abs(BoundPolicy(tiny_network, params, inst, w).act(s) - dense.act(s)).mean())
    assert err[1] <= err[0]


def test_lowrank_kernel_bounded(plant, rng):
    sp = plant.spec
    net = GraphonNetwork(GraphonSpec(sp.d_s, sp.d_a, sp.xi_dim, 1, d_h=8, layers=2, enc_hidden=8, dec_hidden=8,
                                     embed_hidden=8, kernel="lowrank", rank=4))
    inst = make_inst(plant, rng, 20)
    pol = BoundPolicy(net, net.layout.unflatten(net.init(rng)), inst)
    for w in pol.kernel_matrices():
        assert np.all(np.abs(w) <= 1.0 + 1e-9)
    assert np.all(np.isfinite(pol.act(inst.s0[None])))


def test_same_parameters_run_at_every_size(plant, tiny_network, theta, rng):
    morph = plant.spec.family.sample(rng)
    params = tiny_network.layout.unflatten(theta)
    returns = []
    for n in (8, 16, 64):
        inst = morph.instantiate(grid_placement(plant.space, n))
        returns.append(rollout(plant, BoundPolicy(tiny_network, params, inst), inst, horizon=20).returns[0])
    assert np.all(np.isfinite(returns)) and np.ptp(returns) < 0.5


def test_action_bound(plant, tiny_network, theta, rng):
    inst = make_inst(plant, rng, 8)
    a = BoundPolicy(tiny_network, tiny_network.layout.unflatten(theta), inst).act(rng.normal(size=(1, 8, plant.d_s)) * 5)
    assert np.all(np.abs(a) <= tiny_network.spec.a_max + 1e-9)
