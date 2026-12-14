"""Train a morphology-generalist baseline (or the PPO graphon ablation) with PPO."""
import os

import numpy as np
from _common import base_parser, resolve

from graphon_control.config import build_plant, build_ppo_config, build_spec, load_config
from graphon_control.policies.actor import ActorCritic, DeepSetsCritic, GraphonActor
from graphon_control.policies.baselines import BASELINES, build_actor_critic
from graphon_control.policies.graphon import GraphonNetwork
from graphon_control.rl.ppo import PPOTrainer
from graphon_control.utils.io import save_checkpoint


def main():
    p = base_parser(__doc__)
    p.add_argument("--arch", default="metamorph", choices=list(BASELINES) + ["graphon"])
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--depth", type=int, default=3)
    args = p.parse_args()
    cfg = resolve(args)
    plant = build_plant(cfg)
    sp = plant.spec
    rng = np.random.default_rng(cfg["seed"])
    desc = sp.xi_dim + sp.space.q
    if args.arch == "graphon":
        net = GraphonNetwork(build_spec(cfg, plant))
        model = ActorCritic(GraphonActor(net, net.init(rng)), DeepSetsCritic(sp.d_s + desc, 64, rng), sp.d_a)
    else:
        model = build_actor_critic(args.arch, sp.d_s, sp.d_a, desc, rng, args.hidden, args.depth,
                                   periodic=sp.space.periodic)
    hist = PPOTrainer(plant, model, build_ppo_config(cfg, plant), cfg["output"]).train()
    out = os.path.join(cfg["output"], f"{args.arch}.npz")
    save_checkpoint(out, model.actor.flat_parameters() if hasattr(model.actor, "flat_parameters") else np.zeros(1),
                    {"arch": args.arch}, hist)
    print(f"{args.arch}: {model.num_parameters()} parameters, final mean reward {hist[-1]['mean_reward']:.4f}")


if __name__ == "__main__":
    main()
