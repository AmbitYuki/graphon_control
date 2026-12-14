"""Train a graphon policy with Algorithm 1 (certificate-regularised multilevel optimisation)."""
import os

from _common import base_parser, resolve

from graphon_control.config import build_all
from graphon_control.rl import CertifiedMultilevelTrainer
from graphon_control.utils.io import save_json


def main():
    args = base_parser(__doc__).parse_args()
    cfg = resolve(args)
    plant, network, train_cfg = build_all(cfg)
    out = cfg["output"]
    os.makedirs(out, exist_ok=True)
    save_json(os.path.join(out, "config.json"), cfg)
    trainer = CertifiedMultilevelTrainer(plant, network, train_cfg, run_dir=out)
    print(f"{plant.spec.name}: {network.num_parameters} parameters, theta={trainer.theta_decay:.5f}, "
          f"r_min={trainer.r_min:.3g}")
    res = trainer.train()
    print(f"finished: lmax={res.lmax}, module-steps={res.module_steps:.3g}, final return={res.history[-1]['return']:.3f}")


if __name__ == "__main__":
    main()
