import os

import numpy as np
import pytest

from graphon_control.config import build_all, load_config, parse_overrides
from graphon_control.core import grid_placement
from graphon_control.eval import build_variants
from graphon_control.plants import rollout
from graphon_control.rl import (CertifiedMultilevelTrainer, Deployer, MLMCConfig, ReturnEvaluator, TrainConfig,
                                budget_penalty)
from graphon_control.policies.graphon import GraphonNetwork, GraphonSpec
from graphon_control.rl.certificate import CertificateComputer, CertificateConfig
from graphon_control.utils.io import load_checkpoint

SMOKE = os.path.join(os.path.dirname(__file__), "..", "configs", "experiments", "smoke.yaml")


def test_config_loading_and_overrides():
    cfg = load_config(SMOKE, parse_overrides(["train.lr=1e-3", "train.mlmc.sigma=0.1", "env=platoon"]))
    assert cfg["train"]["lr"] == 1e-3 and cfg["train"]["mlmc"]["sigma"] == 0.1 and cfg["env"] == "platoon"
    assert cfg["train"]["mlmc"]["n0"] == 8


@pytest.mark.parametrize("env", ["myriapod", "softarm", "formation", "formation3d", "platoon"])
def test_build_all_environments(env):
    cfg = load_config(SMOKE, {"env": env})
    plant, net, tcfg = build_all(cfg)
    assert net.num_parameters > 0 and tcfg.mlmc.ratio == plant.spec.level_ratio


def test_return_evaluator_batches(plant, tiny_network, theta, rng):
    ev = ReturnEvaluator(plant, tiny_network, 15, max_batch=3)
    inst = plant.spec.family.sample(rng).instantiate(grid_placement(plant.space, 8))
    thetas = np.stack([theta + 0.01 * i for i in range(7)])
    out = ev.returns(thetas, inst)
    assert out.shape == (7,) and ev.module_steps == 7 * 15 * 64
    assert np.isclose(out[0], ev.returns(theta, inst)[0])


def test_budget_penalty_zero_inside_budget_positive_outside(plant, rng):
    sp = plant.spec
    kw = dict(d_h=6, layers=2, enc_hidden=6, dec_hidden=6, embed_hidden=6)
    capped = GraphonNetwork(GraphonSpec(sp.d_s, sp.d_a, sp.xi_dim, 1, **kw))
    assert budget_penalty(capped, capped.init(rng))[0] == 0.0
    free = GraphonNetwork(GraphonSpec(sp.d_s, sp.d_a, sp.xi_dim, 1, budget="none", **kw))
    theta = free.init(rng)
    p = free.layout.unflatten(theta)
    p["U0"] = p["U0"] @ np.diag([6.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    theta = free.layout.flatten({k: v[0] for k, v in p.items()})
    val, grad = budget_penalty(free, theta)
    assert val > 0 and np.linalg.norm(grad) > 0
    step = theta - 0.05 * grad / np.linalg.norm(grad)
    assert budget_penalty(free, step)[0] < val


def test_trainer_runs_and_checkpoints(tmp_path):
    cfg = load_config(SMOKE, {"output": str(tmp_path), "train": {"iterations": 4, "checkpoint_every": 2}})
    plant, net, tcfg = build_all(cfg)
    res = CertifiedMultilevelTrainer(plant, net, tcfg, str(tmp_path)).train()
    assert len(res.history) == 4 and np.all(np.isfinite(res.theta))
    ck = load_checkpoint(str(tmp_path / "final.npz"))
    assert np.allclose(ck["theta"], res.theta) and "return" in ck["history"]
    assert (tmp_path / "ckpt_2.npz").exists() and (tmp_path / "metrics.jsonl").exists()


def test_trainer_improves_return_with_strong_actuation():
    from graphon_control.plants import make_plant
    plant = make_plant("myriapod", horizon=80, authority=40.0)
    sp = plant.spec
    net = GraphonNetwork(GraphonSpec(sp.d_s, sp.d_a, sp.xi_dim, 1, d_h=3, layers=1, enc_hidden=3, dec_hidden=3,
                                     embed_hidden=2, embed_dim=1))
    cfg = TrainConfig(iterations=40, lr=0.05, lambda_c=0.0, lambda_L=0.0, log_every=0, refine=False,
                      mlmc=MLMCConfig(n0=8, max_levels=0, samples=(48,), sigma=0.1, morphs_per_level=1), seed=0)
    tr = CertifiedMultilevelTrainer(plant, net, cfg)
    ev = ReturnEvaluator(plant, net, 80)
    insts = [sp.family.sample(np.random.default_rng(s)).instantiate(grid_placement(plant.space, 16)) for s in range(6)]
    before = np.mean([ev.returns(tr.theta, i)[0] for i in insts])
    tr.train()
    assert np.mean([ev.returns(tr.theta, i)[0] for i in insts]) > before + 1.0


def test_trainer_refinement_adds_levels():
    cfg = load_config(SMOKE, {"train": {"iterations": 3, "tau_b": 1e-9, "probe_every": 1}})
    plant, net, tcfg = build_all(cfg)
    res = CertifiedMultilevelTrainer(plant, net, tcfg).train()
    assert res.lmax == tcfg.mlmc.max_levels


def test_ablation_variants():
    cfg = load_config(SMOKE)
    plant, net, tcfg = build_all(cfg)
    v = build_variants(tcfg, net.spec, 32)
    assert set(v) == {"full", "no_stability", "no_budget", "no_regularizers", "single_resolution", "uncoupled",
                      "fixed_levels", "low_rank", "ppo"}
    assert v["no_stability"].train.lambda_c == 0 and v["no_budget"].spec.budget == "none"
    assert v["single_resolution"].train.mlmc.max_levels == 0 and v["single_resolution"].train.mlmc.n0 == 32
    assert not v["uncoupled"].train.mlmc.coupled and v["low_rank"].spec.kernel == "lowrank"
    assert v["fixed_levels"].train.initial_levels == tcfg.mlmc.max_levels and v["ppo"].optimiser == "ppo"


def test_deployer_dense_sparse_and_warnings(plant, tiny_network, theta, rng):
    from graphon_control.theory import policy_constants, transfer_constants
    pc = policy_constants(tiny_network, tiny_network.layout.unflatten(theta), 2.0)
    tc = transfer_constants(plant.constants(), pc, plant.delta, plant.horizon)
    comp = CertificateComputer(plant, tiny_network, CertificateConfig(n_ref=4, contour_points=16, theta=0.9998))
    morph = plant.spec.family.sample(rng)
    cert = comp.compute(theta, morph, with_gradient=False).certificate
    dep = Deployer(plant, tiny_network, theta, cert, tc)
    inst = morph.instantiate(grid_placement(plant.space, 32))
    pol, rep = dep.deploy(inst)
    assert rep.degree is None and rep.certified in (True, False)
    pol2, rep2 = dep.deploy(inst, degree=8, rng=rng)
    assert rep2.degree == 8 and rep2.edges > 0 and rep2.edges < 2 * 32 * 32
    small = morph.instantiate(grid_placement(plant.space, 4))
    _, rep3 = dep.deploy(small)
    assert (not rep3.certified) == bool(rep3.warnings)
    _, rep4 = dep.deploy(inst, eps_w=1e-3)
    assert rep4.degree == 32 and any("dense" in w for w in rep4.warnings)
