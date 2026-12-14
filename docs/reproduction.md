# Reproducing the appendix tables

All commands are run from the repository root with `PYTHONPATH=src` (the scripts set it themselves).

| Table / figure | Command |
|---|---|
| Training (Alg. 1) | `python scripts/train_graphon.py --config configs/experiments/train_graphon.yaml` |
| Baselines | `python scripts/train_baseline.py --config configs/envs/myriapod.yaml --arch metamorph` |
| Specialists J_spec(n) | `python scripts/train_specialists.py --config configs/envs/myriapod.yaml` |
| Zero-shot transfer (per-size tables) | `python scripts/evaluate_transfer.py --checkpoint runs/myriapod/graphon/final.npz --bank runs/specialists.json` |
| Constants (tab:consts) | `python scripts/compute_constants.py --checkpoint ...` |
| Placement gap, wiring gap, degree | `python scripts/run_scaling.py --checkpoint ... --wiring-n 1024` |
| Stability, reference sizes | `python scripts/run_stability.py --checkpoint ...` |
| Certificate and certified sizes | `python scripts/certify.py --checkpoint ... --n-ref 16` |
| Multilevel levels and exponents | `python scripts/run_mlmc_study.py --checkpoint ...` |
| Ablations | `python scripts/run_ablations.py --config configs/envs/myriapod.yaml` |
| Sensitivity | `python scripts/run_sensitivity.py --parameters sigma lambda_c` |
| Beyond the assumptions | `python scripts/run_robustness.py --checkpoint ...` |
| Latency | `python scripts/run_latency.py --sizes 64 256 1024 --degrees 32 64` |

Overrides use dotted keys: `--set train.lr=1e-3 train.mlmc.sigma=0.1 horizon=100`.

`python experiments/reproduce.py --scale reduced --env myriapod` executes the whole chain on a small configuration.
