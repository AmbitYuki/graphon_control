"""Level statistics, decay rates and cost exponents of the multilevel estimator."""
import numpy as np
from _common import base_parser, resolve

from graphon_control.config import build_all
from graphon_control.eval.mlmc_study import cost_curves, fit_cost_exponent, level_study
from graphon_control.eval.report import to_markdown
from graphon_control.theory import grid_exponents
from graphon_control.utils.io import load_checkpoint


def main():
    p = base_parser(__doc__)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--levels", type=int, default=3)
    p.add_argument("--samples", type=int, default=32)
    args = p.parse_args()
    cfg = resolve(args)
    plant, network, tcfg = build_all(cfg)
    theta = load_checkpoint(args.checkpoint)["theta"] if args.checkpoint else network.init(np.random.default_rng(cfg["seed"]))
    st = level_study(plant, network, theta, args.levels, tcfg.mlmc.n0, args.samples, tcfg.mlmc.sigma, cfg["seed"],
                     cfg.get("horizon"))
    print(to_markdown(["n", "|delta|", "V_l (coupled)", "V (uncoupled)", "cost"],
                      [[n, b, v, u, c] for n, b, v, u, c in zip(st.sizes, st.bias, st.variance, st.unc_variance, st.cost)]))
    eps = np.geomspace(st.bias[1], st.bias[-1], 8)
    cc = cost_curves(st, eps, [], network.num_parameters, tcfg.mlmc.sigma)
    q = plant.space.q
    th = grid_exponents(q)
    print(f"alpha_hat={st.alpha_hat:.2f} (theory {1.0 / q:.2f}), beta_hat={st.beta_hat:.2f} (theory {2.0 / q:.2f})")
    print(f"single-level exponent {fit_cost_exponent(eps, cc['single']):.2f} (theory {th.single_level:.1f}); "
          f"multilevel {fit_cost_exponent(eps, cc['multi']):.2f} (theory {th.multilevel:.1f})")


if __name__ == "__main__":
    main()
