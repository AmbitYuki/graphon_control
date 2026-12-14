"""Latency of dense and sparse policy evaluation versus the number of modules."""
import numpy as np
from _common import base_parser, resolve

from graphon_control.config import build_all
from graphon_control.eval.latency import latency_table
from graphon_control.eval.report import to_markdown


def main():
    p = base_parser(__doc__)
    p.add_argument("--sizes", nargs="+", type=int, default=[64, 256, 1024])
    p.add_argument("--degrees", nargs="+", type=int, default=[32, 64])
    args = p.parse_args()
    cfg = resolve(args)
    plant, network, _ = build_all(cfg)
    rng = np.random.default_rng(cfg["seed"])
    theta = network.init(rng)
    morph = plant.spec.family.sample(rng)
    sizes = [n for n in args.sizes if plant.space.is_grid_size(n)]
    table = latency_table(plant, network, theta, morph, sizes, args.degrees)
    print(to_markdown(["policy"] + [f"n={n} (ms)" for n in sizes],
                      [[k] + [v.get(n, float("nan")) for n in sizes] for k, v in table.items()]))


if __name__ == "__main__":
    main()
