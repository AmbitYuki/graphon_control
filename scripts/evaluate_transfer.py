"""Zero-shot transfer of a graphon checkpoint across module counts."""
import numpy as np
from _common import base_parser, resolve

from graphon_control.config import build_all
from graphon_control.eval import EvalConfig, SpecialistBank, evaluate_sizes, sample_morphologies
from graphon_control.eval.report import to_markdown
from graphon_control.eval.transfer import size_groups
from graphon_control.policies.graphon import BoundPolicy
from graphon_control.utils.io import load_checkpoint


def main():
    p = base_parser(__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--bank", default=None)
    args = p.parse_args()
    cfg = resolve(args)
    plant, network, _ = build_all(cfg)
    theta = load_checkpoint(args.checkpoint)["theta"]
    params = network.layout.unflatten(theta)
    groups = size_groups(plant)
    sizes = [n for g in groups.values() for n in g]
    ecfg = EvalConfig(cfg["eval"]["n_morphs"], cfg.get("horizon"), seed=cfg["seed"])
    raw = evaluate_sizes(plant, lambda inst: BoundPolicy(network, params, inst), sizes, ecfg)
    bank = SpecialistBank(args.bank)
    rows = []
    for g, ns in groups.items():
        for n in ns:
            rows.append([g, n, 100.0 * raw[n].mean() / bank.get(plant.spec.name, n, plant), raw[n].std()])
    print(to_markdown(["group", "n", "normalised return (%)", "std (raw)"], rows))


if __name__ == "__main__":
    main()
