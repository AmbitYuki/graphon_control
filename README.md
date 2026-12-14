<div align="center">

# graphon-control

**Certified graphon policies for modular control**

One parameter vector, any number of modules — with a transfer bound, a stability certificate and a multilevel trainer.

[![Python](https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/backend-NumPy%20%2B%20SciPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Tests](https://img.shields.io/badge/tests-139%20passing-2da44e)](tests)
[![Docs](https://img.shields.io/badge/docs-design%20%C2%B7%20equation%20map-0969da)](docs)

**English** · [简体中文](README_zh.md)

<img src="docs/assets/overview.png" alt="One graphon policy, many finite instances" width="100%">

</div>

---

## Contents

- [Idea](#idea)
- [Highlights](#highlights)
- [Installation](#installation)
- [Quick start](#quick-start)
- [What the diagnostics look like](#what-the-diagnostics-look-like)
- [Benchmarks and baselines](#benchmarks-and-baselines)
- [Architecture](#architecture)
- [Theory in code](#theory-in-code)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Testing](#testing)
- [Design notes and scope](#design-notes-and-scope)
- [Citation](#citation)

## Idea

A modular robot, a vehicle platoon or a formation is a *family* of systems that differ in the number and arrangement
of their modules. Instead of learning one network per size, a **graphon policy** defines a single continuum controller
on a latent role space Ω: every layer aggregates neighbours through a learned kernel,

$$
h_{\ell+1}(x)=\sigma\Big(U_\ell h_\ell(x)+\int_\Omega W_\ell(x,y)\,V_\ell h_\ell(y)\,dy+\beta_\ell(x)\Big),
$$

and an instance with $n$ modules evaluates the same kernels at the coordinates of its modules. Because the object being
trained is the continuum policy, three questions have quantitative answers:

| Question | Answer in this repository |
|---|---|
| How far is the return of an $n$-module instance from the continuum limit? | placement bound $C_H\,\eta_n$ (Theorem 1) |
| What does sparse communication with expected degree $D$ cost? | wiring term $C_H^{\zeta}\,\zeta_n(D)$, $\zeta_n(D)\sim\sqrt{\log n / D}$ (Theorem 2) |
| For which sizes is the closed loop provably stable? | resolvent margin $\hat r$ of one reference loop, certified for all $n$ with $\omega_n+\omega_{n_{\rm ref}}<\hat r$ (Theorem 3, Proposition 1) |

<div align="center">
<img src="docs/assets/workflow.png" alt="Train, certify, deploy" width="100%">
</div>

## Highlights

- **Size-free policy.** One parameter vector runs unchanged at every module count; deployment needs only module
  coordinates and morphology features.
- **Computable theory.** Policy constants, closed-loop constants, transfer and wiring bounds, stability certificates and
  multilevel cost exponents are implemented as functions and verified against simulation in the tests.
- **Certificate-regularised training.** Coupled multilevel antithetic gradients, a differentiable resolvent-margin
  penalty (exact singular-vector gradient through the closed-loop Jacobian) and an operator-norm budget.
- **Sparse deployment.** Random wiring with expected degree $D$, degree rules (oracle, calibrated, certified) and an
  explicit report of the edges, accuracy parameter and certification status of every deployment.
- **Complete evaluation suite.** Zero-shot transfer with specialist normalisation, scaling laws, stability studies,
  multilevel exponents, ablations, sensitivity sweeps, assumption-violation tests and latency benchmarks.
- **Self-contained.** NumPy and SciPy only. A small reverse-mode autodiff engine, six baseline architectures and PPO are
  included.

## Installation

```bash
git clone https://github.com/<user>/graphon-control.git
cd graphon-control
pip install -e .[test]
make test        # 139 tests
make smoke       # train + certify on a tiny configuration
```

Python 3.9 or newer. No GPU is required.

## Quick start

```python
import numpy as np
from graphon_control.core import grid_placement
from graphon_control.plants import make_plant
from graphon_control.policies.graphon import GraphonNetwork, GraphonSpec
from graphon_control.rl import CertifiedMultilevelTrainer, Deployer, MLMCConfig, TrainConfig

plant = make_plant("myriapod", horizon=100)
sp = plant.spec
network = GraphonNetwork(GraphonSpec(sp.d_s, sp.d_a, sp.xi_dim, plant.space.q, d_h=32, layers=3))

cfg = TrainConfig(iterations=200, mlmc=MLMCConfig(n0=8, max_levels=2, samples=(64, 16, 4)))
theta = CertifiedMultilevelTrainer(plant, network, cfg).train().theta        # Algorithm 1

morph = sp.family.sample(np.random.default_rng(0))
inst = morph.instantiate(grid_placement(plant.space, 256))                   # a 256-module instance
policy, report = Deployer(plant, network, theta).deploy(inst, degree=64)     # Algorithm 3, sparse wiring
print(report.edges, report.zeta_value, report.certified)
```

`report.certified` is `None` unless a stability certificate is passed to `Deployer(..., certificate=...)`; with one, the
report states whether the deployment size is covered and warns otherwise.

Command line, with dotted overrides:

```bash
python scripts/train_graphon.py   --config configs/envs/platoon.yaml --set train.iterations=500
python scripts/certify.py         --config configs/envs/platoon.yaml --checkpoint runs/platoon/final.npz --n-ref 16
python scripts/run_scaling.py     --config configs/envs/myriapod.yaml --checkpoint runs/myriapod/final.npz --wiring-n 256
```

## What the diagnostics look like

The figures below are produced by [`docs/make_readme_figures.py`](docs/make_readme_figures.py) with the package's own
tools on a randomly initialised policy. They illustrate what each diagnostic measures; they are not trained benchmark
results.

<div align="center">
<img src="docs/assets/diagnostics.png" alt="Transfer gap, wiring error and multilevel variance" width="100%">
</div>

- **Closed-loop transfer.** For a warped (admissible but asymmetric) placement the return gap decays with slope
  ≈ −1, matching $\eta_n=1/n$; a centered placement converges faster, so the bound is sharp for unfavourable placements
  and pessimistic for regular ones.
- **Sparse wiring.** The operator error of the sampled wiring decays with $D$ and stays below $\zeta_n(D)$.
- **Multilevel coupling.** Level terms of the coupled estimator have a variance several orders of magnitude below the
  independent estimator, which is what makes the coarse levels worth their cost.

<div align="center">
<img src="docs/assets/certificate.png" alt="Certified deployment sizes" width="70%">
</div>

A reference loop of sufficient size certifies a staircase of deployment sizes; too coarse a reference certifies nothing
(`n_ref = 4, 8` above), which is why the reference size is a parameter of the algorithm.

## Benchmarks and baselines

Plants are low-dimensional surrogates with kernel coupling $G(s_i,s_j)=\Gamma(\phi(s_j)-\phi(s_i))$; their Lipschitz
constants are calibrated to the tabulated values (`PlantSpec`, `ModularPlant.constants`).

| Plant | Role space | $(d_s,d_a)$ | $\Delta$ | $H$ | Coupling kernel | Training / interpolated / extrapolated sizes |
|---|---|---|---|---|---|---|
| `myriapod` | $[0,1]$ | (6, 2) | 0.025 | 400 | exponential, 0.2 | 8, 16, 32 / 12, 24 / 64 … 512 |
| `softarm` | $[0,1]$ | (4, 1) | 0.05 | 200 | hat, 0.3 | 8, 16, 32 / 12, 24 / 64 … 512 |
| `formation` | $[0,1]^2$ | (4, 2) | 0.05 | 300 | Gaussian, 0.15 | 16, 36, 64 / 25, 49 / 144 … 1024 |
| `formation3d` | $[0,1]^3$ | (6, 3) | 0.05 | 200 | Gaussian, 0.2 | 27, 64, 125 |
| `platoon` | $\mathbb T^1$ | (2, 1) | 0.1 | 500 | cosine taper, 0.25 | 8, 16, 32 / – / 4, 64 … 512 |

| Baseline | Token mixing |
|---|---|
| Shared-GNN, Shared-GNN+SN | k-NN message passing, optional spectral normalisation |
| MetaMorph | plain attention over module tokens |
| SWAT | distance-bucket attention bias, positional encodings |
| AnyMorph | morphology encoder, conditioned decoding |
| ModuMorph | FiLM modulation by the morphology embedding, adjacency bias |
| URMA | per-module encoders, attention pooling, shared core |

All baselines share the Gaussian head and DeepSets critic of `policies/actor.py` and are trained with PPO.

## Architecture

<div align="center">
<img src="docs/assets/architecture.png" alt="Package architecture" width="100%">
</div>

```
configs/                 YAML configurations (environments, methods, experiments)
docs/                    design notes, equation-to-code map, reproduction guide, README figures
experiments/reproduce.py end-to-end driver with scales smoke | reduced | full
scripts/                 command-line entry points
src/graphon_control/
├── nn/                  autograd Tensor, modules, attention, optimisers, gradient checks
├── core/                role spaces, placements, morphology fields, kernels, sparse wiring, spectral tools
├── plants/              kernel-coupled plant, five benchmarks, assumption-violating variants, simulator
├── policies/            graphon policy, actor/critic, baselines
├── theory/              constants, transfer bounds, stability certificates, cost exponents
├── rl/                  multilevel estimator, certificate, trainer, deployment, PPO
├── eval/                protocol, transfer, scaling laws, stability, MLMC study, ablations, robustness, latency
└── utils/               checkpoints, logging, seeding, timing, statistics
tests/                   unit, property and end-to-end tests
```

## Theory in code

| Statement | Implementation |
|---|---|
| Placement transfer, Theorem 1 | `theory.transfer.placement_bound`, `eval.scaling.placement_gap_curve` |
| Sparse wiring accuracy, Theorem 2 | `core.wiring.zeta`, `sample_wiring`, `min_degree`; `eval.scaling.degree_selection` |
| Scale-uniform stability, Theorem 3 and Proposition 1 | `rl.certificate.CertificateComputer`, `theory.stability.Certificate` |
| Fourier symbols, Corollary 1 | `rl.certificate.fourier_certificate`, `core.linalg.block_circulant_symbols` |
| Coupled multilevel estimator, Proposition 3 | `rl.mlmc.MultilevelGradient`, `theory.multilevel` |
| Algorithms 1–3 | `rl.trainer`, `rl.certificate`, `rl.deploy` |

The complete table is in [`docs/equation_map.md`](docs/equation_map.md).

## Reproducing the experiments

```bash
python experiments/reproduce.py --scale smoke   --env myriapod    # seconds
python experiments/reproduce.py --scale reduced --env myriapod    # minutes
python experiments/reproduce.py --scale full    --env myriapod    # configuration of the paper
```

| Study | Entry point |
|---|---|
| Training, baselines, specialists | `train_graphon.py`, `train_baseline.py`, `train_specialists.py` |
| Zero-shot transfer | `evaluate_transfer.py` |
| Constants, placement and wiring laws, degree rules | `compute_constants.py`, `run_scaling.py` |
| Certificates and stability | `certify.py`, `run_stability.py` |
| Multilevel exponents | `run_mlmc_study.py` |
| Ablations, sensitivity | `run_ablations.py`, `run_sensitivity.py` |
| Beyond the assumptions, latency | `run_robustness.py`, `run_latency.py` |

Details per table: [`docs/reproduction.md`](docs/reproduction.md).

## Testing

```bash
make test
```

The suite covers gradient correctness of the autodiff engine, geometry and placement invariants, kernel Lipschitz
bounds, unbiasedness of the sampled wiring, plant constants, batched/Tensor/NumPy agreement of the policy, the
empirical Lipschitz constant against its certified bound, the closed-loop constants, finite-difference agreement of the
certificate gradient, the resolvent power bound, block-circulant symbols, the multilevel estimator on a synthetic
objective, training end to end, deployment and every evaluation module.

## Design notes and scope

- The contour radius ϑ and the stability margin $r_{\min}$ default to values relative to the open-loop contraction of
  each plant, because with the tabulated plant constants the absolute values 0.98 and 0.25 cannot hold simultaneously
  (see [`docs/design.md`](docs/design.md)). Explicit values can be passed.
- `make_plant(..., authority=a)` rescales the actuation; `a = 1` reproduces the tabulated constants.
- The paper-scale budgets (4096 environments, 6000 iterations, five seeds, per-size specialists) are configuration
  options and are not executed by the tests.
- Benchmark plants are surrogates built to satisfy the assumptions; they are not the original simulators.

## Citation

If you use this code, please cite the accompanying paper:

```bibtex
@article{graphon_control,
  title   = {<paper title>},
  author  = {<authors>},
  journal = {<venue>},
  year    = {<year>}
}
```

## License

Add a `LICENSE` file before publishing (MIT or Apache-2.0 are common choices for research code).
