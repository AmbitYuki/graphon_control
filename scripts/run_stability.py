"""Reference-size study of the certificate and perturbation-decay test across deployment sizes."""
import numpy as np
from _common import base_parser, resolve

from graphon_control.config import build_all
from graphon_control.eval.report import to_markdown
from graphon_control.eval.stability import reference_size_study, stable_fraction
from graphon_control.policies.graphon import BoundPolicy
from graphon_control.utils.io import load_checkpoint


def main():
    p = base_parser(__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--n-refs", nargs="+", type=int, default=[8, 16, 32])
    p.add_argument("--sizes", nargs="+", type=int, default=[4, 8, 16, 32, 64, 128])
    args = p.parse_args()
    cfg = resolve(args)
    plant, network, _ = build_all(cfg)
    theta = load_checkpoint(args.checkpoint)["theta"]
    params = network.layout.unflatten(theta)
    decay = plant.spec.certificate_defaults()["theta"]
    rng = np.random.default_rng(cfg["seed"])
    morphs = [plant.spec.family.sample(rng) for _ in range(cfg["eval"]["n_morphs"])]
    rows = reference_size_study(plant, network, theta, morphs[0], args.n_refs, args.sizes, decay)
    print(to_markdown(["n_ref", "r_hat", "omega_ref", "lower", "first certified", "#certified", "seconds"],
                      [[r.n_ref, r.r_hat, r.omega_ref, r.lower, r.first_certified, r.num_certified, r.seconds]
                       for r in rows]))
    sizes = [n for n in args.sizes if plant.space.is_grid_size(n)]
    frac = [[n, stable_fraction(plant, lambda m: (lambda inst: BoundPolicy(network, params, inst)), morphs[:5], n)]
            for n in sizes]
    print(to_markdown(["n", "stable fraction"], frac))


if __name__ == "__main__":
    main()
