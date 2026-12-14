"""Gap decay under violations of the assumptions of the theory."""
import numpy as np
from _common import base_parser, resolve

from graphon_control.config import build_all
from graphon_control.eval import sample_morphologies
from graphon_control.eval.report import to_markdown
from graphon_control.eval.robustness import gap_curve, settings
from graphon_control.utils.io import load_checkpoint


def main():
    p = base_parser(__doc__)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--sizes", nargs="+", type=int, default=[8, 16, 32, 64, 128])
    p.add_argument("--ref-size", type=int, default=512)
    args = p.parse_args()
    cfg = resolve(args)
    plant, network, _ = build_all(cfg)
    theta = load_checkpoint(args.checkpoint)["theta"] if args.checkpoint else network.init(np.random.default_rng(cfg["seed"]))
    morphs = sample_morphologies(plant, cfg["eval"]["n_morphs"], cfg["seed"])
    rows = []
    for s in settings(cfg["env"]):
        r = gap_curve(s, plant, network, theta, morphs, args.sizes, args.ref_size, cfg.get("horizon"), cfg["seed"])
        rows.append([s.name, s.predicted_slope if s.predicted_slope is not None else "none", r["slope"], r["slope_se"]])
    print(to_markdown(["setting", "predicted slope", "fitted slope", "se"], rows))


if __name__ == "__main__":
    main()
