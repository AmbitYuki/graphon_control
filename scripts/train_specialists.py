"""Train per-size PPO specialists and store the normalisers J_spec(n)."""
from _common import base_parser, resolve

from graphon_control.config import build_plant
from graphon_control.eval.normalization import SpecialistBank, train_specialist


def main():
    p = base_parser(__doc__)
    p.add_argument("--sizes", nargs="+", type=int, default=None)
    p.add_argument("--iterations", type=int, default=400)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--bank", default="runs/specialists.json")
    args = p.parse_args()
    cfg = resolve(args)
    plant = build_plant(cfg)
    sp = plant.spec
    sizes = args.sizes or sorted(set(sp.training_sizes) | set(sp.interp_sizes) | set(sp.extrap_sizes))
    bank = SpecialistBank(args.bank)
    for n in sizes:
        score = train_specialist(sp.name, n, "metamorph", args.iterations, args.seeds)
        bank.put(sp.name, n, score)
        bank.save()
        print(f"{sp.name} n={n}: J_spec={score:.3f}")


if __name__ == "__main__":
    main()
