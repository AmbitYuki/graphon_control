"""Placement gap versus n, wiring gap versus D and degree selection for a checkpoint."""
import numpy as np
from _common import base_parser, resolve

from graphon_control.config import build_all
from graphon_control.eval import degree_selection, placement_gap_curve, sample_morphologies, wiring_gap_curve
from graphon_control.eval.report import to_markdown
from graphon_control.theory import policy_constants, transfer_constants
from graphon_control.utils.io import load_checkpoint, save_json


def main():
    p = base_parser(__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sizes", nargs="+", type=int, default=[4, 8, 16, 32, 64, 128])
    p.add_argument("--ref-size", type=int, default=512)
    p.add_argument("--kind", default="centered")
    p.add_argument("--wiring-n", type=int, default=0)
    p.add_argument("--degrees", nargs="+", type=int, default=[8, 16, 32, 64])
    args = p.parse_args()
    cfg = resolve(args)
    plant, network, _ = build_all(cfg)
    theta = load_checkpoint(args.checkpoint)["theta"]
    morphs = sample_morphologies(plant, cfg["eval"]["n_morphs"], cfg["seed"])
    pc = policy_constants(network, network.layout.unflatten(theta), cond_bound=2.0)
    tc = transfer_constants(plant.constants(), pc, plant.delta, plant.horizon)
    gap = placement_gap_curve(plant, network, theta, morphs, args.sizes, args.ref_size, args.kind, cfg.get("horizon"), tc)
    rows = [[n, m, s, b] for n, m, s, b in zip(gap.sizes, gap.mean, gap.std, gap.bound)]
    print(to_markdown(["n", "gap", "std", "certified bound"], rows))
    print(f"fitted slope {gap.slope:.3f} +- {gap.slope_se:.3f}; C_H = {tc.C_H:.3g}, amplification = {tc.amplification:.3g}")
    if args.wiring_n:
        w = wiring_gap_curve(plant, network, theta, morphs[:5], args.wiring_n, args.degrees, 3, cfg.get("horizon"))
        print(to_markdown(["D", "gap (%)", "zeta"], [[d, g, z] for d, g, z in zip(w["degrees"], w["mean"], w["zeta"])]))
        print(f"wiring slope in D: {w['slope']:.3f}")


if __name__ == "__main__":
    main()
