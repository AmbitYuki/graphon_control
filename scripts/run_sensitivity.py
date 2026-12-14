"""One-factor sensitivity sweeps of the training hyperparameters."""
import numpy as np
from _common import base_parser, resolve

from graphon_control.config import build_plant, build_spec, build_train_config
from graphon_control.eval import EvalConfig, evaluate_sizes, sample_morphologies
from graphon_control.eval.report import to_markdown
from graphon_control.eval.sensitivity import GRIDS, sweep
from graphon_control.policies.graphon import BoundPolicy, GraphonNetwork
from graphon_control.rl import CertifiedMultilevelTrainer


def main():
    p = base_parser(__doc__)
    p.add_argument("--parameters", nargs="+", default=["sigma", "lambda_c"])
    args = p.parse_args()
    cfg = resolve(args)
    plant = build_plant(cfg)
    spec, tcfg = build_spec(cfg, plant), build_train_config(cfg, plant)
    ecfg = EvalConfig(cfg["eval"]["n_morphs"], cfg.get("horizon"), seed=cfg["seed"])
    morphs = sample_morphologies(plant, ecfg.n_morphs, ecfg.seed)

    def run(c, s, extra):
        net = GraphonNetwork(s)
        res = CertifiedMultilevelTrainer(plant, net, c).train()
        params = net.layout.unflatten(res.theta)
        raw = evaluate_sizes(plant, lambda inst: BoundPolicy(net, params, inst), list(plant.spec.extrap_sizes), ecfg, morphs)
        return float(np.mean([r.mean() for r in raw.values()]))

    for key in args.parameters:
        rows = sweep(tcfg, spec, key, run)
        print(f"\n{key}")
        print(to_markdown(["value", "mean extrapolation return"], rows))


if __name__ == "__main__":
    main()
