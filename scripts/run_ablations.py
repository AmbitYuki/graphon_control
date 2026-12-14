"""Train and evaluate the ablation variants."""
import os

import numpy as np
from _common import base_parser, resolve

from graphon_control.config import build_plant, build_spec, build_train_config
from graphon_control.eval import EvalConfig, build_variants, evaluate_sizes, sample_morphologies
from graphon_control.eval.report import to_markdown
from graphon_control.policies.actor import ActorCritic, DeepSetsCritic, GraphonActor
from graphon_control.policies.graphon import BoundPolicy, GraphonNetwork
from graphon_control.rl import CertifiedMultilevelTrainer
from graphon_control.rl.ppo import ActorPolicy, PPOTrainer
from graphon_control.config import build_ppo_config


def main():
    p = base_parser(__doc__)
    p.add_argument("--variants", nargs="+", default=None)
    args = p.parse_args()
    cfg = resolve(args)
    plant = build_plant(cfg)
    sp = plant.spec
    variants = build_variants(build_train_config(cfg, plant), build_spec(cfg, plant), max(sp.training_sizes))
    names = args.variants or list(variants)
    ecfg = EvalConfig(cfg["eval"]["n_morphs"], cfg.get("horizon"), seed=cfg["seed"])
    morphs = sample_morphologies(plant, ecfg.n_morphs, ecfg.seed)
    rows = []
    for name in names:
        v = variants[name]
        net = GraphonNetwork(v.spec)
        if v.optimiser == "ppo":
            rng = np.random.default_rng(cfg["seed"])
            model = ActorCritic(GraphonActor(net, net.init(rng)),
                                DeepSetsCritic(sp.d_s + sp.xi_dim + sp.space.q, 64, rng), sp.d_a)
            PPOTrainer(plant, model, build_ppo_config(cfg, plant)).train()
            factory = lambda inst, m=model: ActorPolicy(m, inst)
        else:
            res = CertifiedMultilevelTrainer(plant, net, v.train, os.path.join(cfg["output"], name)).train()
            params = net.layout.unflatten(res.theta)
            factory = lambda inst, n_=net, p_=params: BoundPolicy(n_, p_, inst)
        raw = evaluate_sizes(plant, factory, list(sp.extrap_sizes), ecfg, morphs)
        rows.append([name, v.description, float(np.mean([r.mean() for r in raw.values()]))])
    print(to_markdown(["variant", "description", "mean extrapolation return"], rows))


if __name__ == "__main__":
    main()
