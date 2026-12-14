"""Compute the stability certificate of a trained policy and list the certified deployment sizes."""
import numpy as np
from _common import base_parser, resolve

from graphon_control.config import build_all
from graphon_control.rl.certificate import CertificateComputer, CertificateConfig
from graphon_control.theory.stability import certified_sizes
from graphon_control.utils.io import load_checkpoint


def main():
    p = base_parser(__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sizes", nargs="+", type=int, default=[4, 8, 16, 32, 64, 128, 256, 512, 1024])
    p.add_argument("--n-ref", type=int, default=16)
    p.add_argument("--theta", type=float, default=None)
    p.add_argument("--points", type=int, default=256)
    args = p.parse_args()
    cfg = resolve(args)
    plant, network, _ = build_all(cfg)
    theta = load_checkpoint(args.checkpoint)["theta"]
    decay = args.theta if args.theta else plant.spec.certificate_defaults()["theta"]
    sizes = [n for n in args.sizes if plant.space.is_grid_size(n)]
    morph = plant.spec.family.sample(np.random.default_rng(cfg["seed"]))
    res = CertificateComputer(plant, network, CertificateConfig(args.n_ref, decay, args.points)).compute(
        theta, morph, with_gradient=False)
    c = res.certificate
    print(f"theta={decay:.5f}  r_hat={c.r_hat:.4g} (global {c.r_glob:.4g}, local {c.r_loc:.4g})  "
          f"omega_ref={c.omega_ref:.4g}  lower bound={c.r_lower:.4g}")
    print("certified sizes:", certified_sizes(c, sizes, plant.space.cell_diameter))


if __name__ == "__main__":
    main()
