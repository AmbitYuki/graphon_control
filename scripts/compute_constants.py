"""Plant, policy and transfer constants of Theorems 1-2 for a parameter vector."""
import numpy as np
from _common import base_parser, resolve

from graphon_control.config import build_all
from graphon_control.eval.report import to_markdown
from graphon_control.theory import policy_constants, transfer_constants
from graphon_control.utils.io import load_checkpoint


def main():
    p = base_parser(__doc__)
    p.add_argument("--checkpoint", default=None)
    args = p.parse_args()
    cfg = resolve(args)
    plant, network, _ = build_all(cfg)
    theta = load_checkpoint(args.checkpoint)["theta"] if args.checkpoint else network.init(np.random.default_rng(cfg["seed"]))
    pc = policy_constants(network, network.layout.unflatten(theta), cond_bound=2.0)
    tc = transfer_constants(plant.constants(), pc, plant.delta, plant.horizon)
    print(to_markdown(["constant", "value"], sorted(plant.constants().as_dict().items())))
    print(to_markdown(["constant", "value"], sorted(tc.as_dict().items())))
    print("layer norms:", np.round(pc.layer_norms(), 4), " L_Pi <=", round(pc.L_Pi(), 4))


if __name__ == "__main__":
    main()
