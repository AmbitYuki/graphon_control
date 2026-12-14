import json

import numpy as np
import pytest

from graphon_control.eval import (EvalConfig, SpecialistBank, degree_selection, drift_per_octave, evaluate_sizes,
                                  mean_drift, placement_gap_curve, sample_morphologies, wiring_gap_curve,
                                  zero_shot_transfer)
from graphon_control.eval.latency import latency_table
from graphon_control.eval.mlmc_study import cost_curves, fit_cost_exponent, level_study
from graphon_control.eval.protocol import normalised
from graphon_control.eval.report import to_markdown, to_csv
from graphon_control.eval.robustness import bound_violations, gap_curve, settings
from graphon_control.eval.scaling import richardson_limit
from graphon_control.eval.sensitivity import GRIDS, apply_override
from graphon_control.eval.stability import perturbation_decay, reference_size_study, spectral_radius
from graphon_control.policies.graphon import BoundPolicy
from graphon_control.rl import TrainConfig
from graphon_control.utils import stats as st
from graphon_control.utils.timing import benchmark


def test_holm_and_welch(rng):
    p = np.array([0.01, 0.04, 0.03])
    adj = st.holm(p)
    assert np.allclose(adj, [0.03, 0.06, 0.06])
    a, b = rng.normal(0, 1, 50), rng.normal(2, 1, 50)
    assert st.welch(a, b)[1] < 1e-6
    res = st.compare_methods({"ours": list(b), "x": list(a), "y": list(b + 0.01)}, "ours")
    assert res["x"]["significant"] and not res["y"]["significant"]


def test_bootstrap_interval_contains_mean(rng):
    x = rng.normal(5, 1, 200)
    lo, hi = st.bootstrap_ci(x)
    assert lo < x.mean() < hi


def test_drift_definition():
    d = drift_per_octave({64: 90.0, 128: 88.0, 256: 85.0})
    assert d == {"64->128": 2.0, "128->256": 3.0}
    m = mean_drift([{64: 90, 128: 88}, {64: 90, 128: 86}])
    assert m["64->128"]["mean"] == 3.0 and m["64->128"]["std"] > 0


def test_specialist_bank_roundtrip(tmp_path, plant):
    bank = SpecialistBank(str(tmp_path / "bank.json"))
    bank.put("myriapod", 8, 25.0)
    bank.put("myriapod", 8, 20.0)
    bank.save()
    again = SpecialistBank(str(tmp_path / "bank.json"))
    assert again.get("myriapod", 8) == 25.0
    assert again.get("myriapod", 16, plant) == plant.horizon
    assert json.load(open(tmp_path / "bank.json"))["myriapod"]["8"] == 25.0


def test_evaluate_and_normalise(plant, tiny_network, theta):
    params = tiny_network.layout.unflatten(theta)
    cfg = EvalConfig(n_morphs=3, horizon=10)
    out = evaluate_sizes(plant, lambda inst: BoundPolicy(tiny_network, params, inst), [8, 16], cfg)
    assert out[8].shape == (3,)
    norm = normalised(out, {8: 10.0, 16: 10.0})
    assert np.allclose(norm[8], 10.0 * out[8])


def test_zero_shot_transfer_structure(plant, tiny_network, theta):
    params = tiny_network.layout.unflatten(theta)
    params2 = tiny_network.layout.unflatten(theta * 0.5)
    methods = {"ours": lambda inst: BoundPolicy(tiny_network, params, inst),
               "other": lambda inst: BoundPolicy(tiny_network, params2, inst)}
    res = zero_shot_transfer(plant, methods, SpecialistBank(), EvalConfig(n_morphs=3, horizon=8),
                             sizes={"seen": [8], "interp": [12], "extrap": [64]})
    table = res.table()
    assert set(table["ours"]) == {"seen", "interp", "extrap", "all"}
    margins = res.margin_over_best_baseline("ours")
    assert set(margins) == {8, 12, 64}
    assert "other" in res.significance("ours")


def test_richardson_is_exact_for_first_order_error():
    etas = {16: 1 / 16, 32: 1 / 32}
    vals = {n: 5.0 + 3.0 * e for n, e in etas.items()}
    assert abs(richardson_limit(vals, etas) - 5.0) < 1e-12


def test_gap_curve_and_bound(plant, tiny_network, theta):
    from graphon_control.theory import policy_constants, transfer_constants
    morphs = sample_morphologies(plant, 2, 0)
    pc = policy_constants(tiny_network, tiny_network.layout.unflatten(theta), 2.0)
    tc = transfer_constants(plant.constants(), pc, plant.delta, 20)
    g = placement_gap_curve(plant, tiny_network, theta, morphs, [4, 8, 16], 64, "warped", 20, tc)
    assert g.mean[0] > g.mean[-1] and g.slope < 0
    assert np.all(g.bound >= g.mean) and np.all(g.tightness >= 1)


def test_wiring_gap_and_degree_selection(plant, tiny_network, theta):
    morphs = sample_morphologies(plant, 3, 1)
    w = wiring_gap_curve(plant, tiny_network, theta, morphs, 32, [4, 16, 32], 2, 15)
    assert w["gap_percent"].shape == (3, 3, 2) and np.all(np.diff(w["zeta"]) < 0)
    sel = degree_selection(plant, tiny_network, theta, 32, morphs[0], morphs[1:], [50.0, 10.0], [4, 16, 32], draws=2, horizon=15)
    assert len(sel.oracle) == len(sel.calibrated) == len(sel.success) == 2


def test_level_study_and_cost_curves(plant, tiny_network, theta):
    st_ = level_study(plant, tiny_network, theta, 2, samples=12, horizon=15)
    assert st_.variance.shape == (3,) and st_.alpha_hat > 0
    cc = cost_curves(st_, np.geomspace(0.5, 0.05, 5), [], 100, 0.05)
    assert np.all(cc["multi"] > 0) and np.all(cc["single"] > 0)
    assert fit_cost_exponent(np.geomspace(0.5, 0.05, 5), cc["multi"]) > 0


def test_stability_diagnostics(plant, tiny_network, theta, rng):
    morph = plant.spec.family.sample(rng)
    params = tiny_network.layout.unflatten(theta)
    r = perturbation_decay(plant, lambda inst: BoundPolicy(tiny_network, params, inst), morph, 8)
    assert set(r) == {"stable", "ratio", "saturated"}
    assert 0.5 < spectral_radius(plant, tiny_network, theta, morph, 8) < 1.1
    rows = reference_size_study(plant, tiny_network, theta, morph, [4, 8], [4, 8, 16, 32], 0.9998, 16)
    assert all(r.omega_ref > 0 and np.isfinite(r.r_hat) for r in rows)


def test_robustness_settings(plant, tiny_network, theta):
    ss = settings("myriapod")
    assert [s.name for s in ss] == ["assumptions_hold", "hybrid_contact", "per_module_noise", "iid_placement",
                                    "nearest_neighbour"]
    assert ss[-1].predicted_slope is None
    morphs = sample_morphologies(plant, 2, 0)
    r = gap_curve(ss[0], plant, tiny_network, theta, morphs, [4, 8, 16], 64, 15)
    assert r["slope"] < 0
    assert bound_violations([1.0, 5.0], [2.0, 2.0], [4, 8]) == [8]


def test_sensitivity_overrides():
    from graphon_control.policies.graphon import GraphonSpec
    cfg = TrainConfig()
    spec = GraphonSpec(6, 2, 2, 1)
    c, _, extra = apply_override(cfg, spec, "sigma", 0.1)
    assert c.mlmc.sigma == 0.1
    assert apply_override(cfg, spec, "lambda_c", 0.0)[0].lambda_c == 0.0
    assert apply_override(cfg, spec, "r_min", 2.0)[2]["r_min_scale"] == 2.0
    assert set(GRIDS) == {"ratio", "sigma", "n0", "lambda_c", "r_min", "tau_init"}


def test_latency_and_reports(plant, tiny_network, theta, rng):
    morph = plant.spec.family.sample(rng)
    t = latency_table(plant, tiny_network, theta, morph, [8, 16], [4], repeats=2)
    assert set(t) == {"dense", "D=4"} and t["dense"][8] > 0
    md = to_markdown(["a", "b"], [[1, 2.5], [3, 4.0]])
    assert md.count("\n") == 3 and "2.5" in md
    assert to_csv(["a"], [[1]]).startswith("a")
    assert benchmark(lambda: None, repeats=3, warmup=1)["mean"] >= 0
