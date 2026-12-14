import numpy as np
import pytest

from graphon_control.nn import Tensor
from graphon_control.plants import make_plant, rollout
from graphon_control.core import grid_placement
from graphon_control.policies.actor import ActorCritic, DeepSetsCritic, GraphonActor, Obs
from graphon_control.policies.baselines import BASELINES, build_actor_critic
from graphon_control.policies.baselines.common import distance_buckets, knn_adjacency, sinusoidal_encoding
from graphon_control.policies.graphon import GraphonNetwork, GraphonSpec
from graphon_control.rl.ppo import ActorPolicy, PPOConfig, PPOTrainer, VectorEnv, compute_gae


@pytest.fixture()
def obs(rng):
    return Obs(rng.normal(size=(3, 9, 6)) * 0.3, rng.normal(size=(3, 9, 2)), rng.random((3, 9, 1)))


@pytest.mark.parametrize("name", BASELINES)
def test_baseline_forward_backward(name, obs, rng):
    ac = build_actor_critic(name, 6, 2, 3, rng, hidden=16, depth=2, heads=2)
    mean = ac.actor.mean(obs)
    assert mean.shape == (3, 9, 2)
    loss = (mean * mean).sum() + ac.critic(obs).sum()
    loss.backward()
    with_grad = [p for p in ac.parameters() if p.grad is not None]
    assert len(with_grad) >= len(ac.parameters()) - 1
    assert all(np.all(np.isfinite(p.grad)) for p in with_grad)


@pytest.mark.parametrize("name", BASELINES)
def test_baselines_handle_variable_module_counts(name, rng):
    ac = build_actor_critic(name, 6, 2, 3, rng, hidden=16, depth=1, heads=2)
    for n in (4, 13):
        o = Obs(rng.normal(size=(2, n, 6)), rng.normal(size=(2, n, 2)), rng.random((2, n, 1)))
        assert ac.actor.mean(o).shape == (2, n, 2)


@pytest.mark.parametrize("name", ["metamorph", "swat", "modumorph", "urma"])
def test_permutation_equivariance_of_transformers(name, rng):
    ac = build_actor_critic(name, 6, 2, 3, rng, hidden=16, depth=1, heads=2)
    for p in ac.actor.parameters():
        p.data += 0.05 * rng.normal(size=p.data.shape)
    o = Obs(rng.normal(size=(1, 7, 6)), rng.normal(size=(1, 7, 2)), rng.random((1, 7, 1)))
    perm = rng.permutation(7)
    op = Obs(o.s[:, perm], o.xi[:, perm], o.coords[:, perm])
    a, b = ac.actor.mean(o).data, ac.actor.mean(op).data
    assert np.allclose(a[:, perm], b, atol=1e-8)


def test_knn_adjacency_and_buckets(rng):
    c = rng.random((2, 10, 2))
    adj = knn_adjacency(c, 3)
    assert np.allclose(adj.sum(-1), 1.0) and np.all(np.diagonal(adj, axis1=1, axis2=2) == 0)
    assert distance_buckets(c, 6).max() <= 5
    assert sinusoidal_encoding(c, 8).shape == (2, 10, 8)


def test_spectral_gnn_has_bounded_weights(rng):
    ac = build_actor_critic("shared_gnn_sn", 6, 2, 3, rng, hidden=16, depth=2)
    for p in ac.actor.parameters():
        p.data *= 5.0
    lin = ac.actor.embed
    assert np.linalg.norm(lin.effective_weight().data, 2) <= 1.0 + 1e-9


def test_gae_matches_recursion(rng):
    r = rng.normal(size=(6, 4))
    v = rng.normal(size=(6, 4))
    last = rng.normal(size=4)
    adv, ret = compute_gae(r, v, last, 0.9, 0.8)
    ref = np.zeros_like(r)
    nxt_adv = np.zeros(4)
    for t in reversed(range(6)):
        nv = last if t == 5 else v[t + 1]
        nxt_adv = r[t] + 0.9 * nv - v[t] + 0.9 * 0.8 * nxt_adv
        ref[t] = nxt_adv
    assert np.allclose(adv, ref) and np.allclose(ret, ref + v)


def test_vector_env_and_actor_policy(plant, rng):
    env = VectorEnv(plant, plant.spec.family, 8, 4, rng)
    o = env.reset()
    assert o.s.shape == (4, 8, plant.d_s)
    o2, r = env.step(np.zeros((4, 8, plant.d_a)))
    assert r.shape == (4,) and np.all(r > 0)
    ac = build_actor_critic("metamorph", plant.d_s, plant.d_a, 3, rng, hidden=16, depth=1, heads=2)
    inst = plant.spec.family.sample(rng).instantiate(grid_placement(plant.space, 8))
    res = rollout(plant, ActorPolicy(ac, inst), inst, horizon=10)
    assert np.isfinite(res.returns[0])


def test_ppo_updates_change_parameters_and_stay_finite(plant, rng):
    ac = build_actor_critic("metamorph", plant.d_s, plant.d_a, 3, rng, hidden=16, depth=1, heads=2)
    before = ac.actor.flat_parameters().copy()
    hist = PPOTrainer(plant, ac, PPOConfig(iterations=2, num_envs=6, rollout_len=6, epochs=2, minibatch=16,
                                           sizes=(8,), log_every=0)).train()
    assert not np.allclose(before, ac.actor.flat_parameters())
    assert all(np.isfinite(h["policy_loss"]) and np.isfinite(h["value_loss"]) for h in hist)


def test_ppo_trains_graphon_actor(plant, rng):
    sp = plant.spec
    net = GraphonNetwork(GraphonSpec(sp.d_s, sp.d_a, sp.xi_dim, 1, d_h=6, layers=1, enc_hidden=6, dec_hidden=6, embed_hidden=6))
    actor = GraphonActor(net, net.init(rng))
    ac = ActorCritic(actor, DeepSetsCritic(6 + 3, 16, rng), sp.d_a)
    theta0 = actor.theta().copy()
    PPOTrainer(plant, ac, PPOConfig(iterations=2, num_envs=6, rollout_len=6, epochs=2, minibatch=16, sizes=(8,),
                                    log_every=0)).train()
    assert actor.theta().shape == theta0.shape and not np.allclose(actor.theta(), theta0)


def test_gaussian_log_prob_and_entropy():
    from graphon_control.nn import functional as F
    mean = Tensor(np.zeros((2, 3, 2)))
    logp = F.gaussian_log_prob(np.zeros((2, 3, 2)), mean, Tensor(np.zeros(2)))
    assert np.allclose(logp.data, -np.log(2 * np.pi))
    assert np.isclose(F.gaussian_entropy(Tensor(np.zeros(2))).data, np.log(2 * np.pi * np.e))
