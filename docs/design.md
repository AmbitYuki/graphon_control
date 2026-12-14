# Design notes

## Execution model

The package depends on NumPy and SciPy only. Gradient-based components (baseline policies, PPO and the
certificate gradient) run on the reverse-mode engine in `graphon_control.nn`; the graphon policy itself is written
once against the array-namespace dispatch in `nn/ops.py`, so the same `GraphonNetwork.forward` evaluates

* ndarrays whose parameters carry a leading batch axis, used for the perturbed parameter vectors
  `Theta +- sigma u` of the zeroth-order estimator (one batched rollout per level), and
* `Tensor`s, used by PPO and by the gradient of the certificate.

Parameters always have an explicit leading axis (size 1 or B), so broadcasting between per-sample parameters, batched
states and per-environment morphologies needs no case distinctions.

## Instances and levels

A `Morphology` is a pair of Lipschitz fields (xi, s_0) on the role space. `Morphology.instantiate(placement)` evaluates
them at module coordinates, hence all instances of one morphology are consistent samples of one continuum object.
Levels use nested cell-centred grids with n_l = n_0 r^l, r = s^q. Coupled level pairs share the parameter perturbation and
the continuum fields; only the placement differs.

## Plant calibration

Each benchmark plant is built from normalised blocks so that the spectral norms equal the constants of the paper
(`L_F^s`, `L_F^a`, `k_max L_G`; the morphology-dependent part is bounded by 15% of each constant). The coupling is
separable, `G(s_i, s_j) = Gamma (phi(s_j) - phi(s_i))`, which makes the interaction term a matrix product and keeps
rollouts at O(n^2 d) per step. `make_plant(..., authority=a)` rescales the actuation matrices; `a = 1` reproduces the
tabulated constants.

## Certificate

`CertificateComputer.compute` follows Algorithm 2: operating point by damped Newton iteration, Jacobian by central
differences, local blocks from the decoupled loop (kernel and physical coupling switched off, all modules perturbed
simultaneously), Lipschitz estimates `L_P`, `L_Q` from sampled pairs, resolvent margins on `M` contour points. The
gradient of `r_hat` with respect to `Theta` uses the exact singular-vector gradient `-Re(conj(u) v^T)` with respect to the
Jacobian and differentiates the central-difference columns of the closed loop through the Tensor forward pass; the
operating point is held fixed. `tests/test_stability.py` checks the result against finite differences of `r_hat`.

### Contour radius and margin defaults

The paper reports a contour radius of 0.98 and a margin of 0.25. With the tabulated plant constants the one-step map can
contract by at most `Delta * L_cl` per step, so these absolute values cannot hold simultaneously for every plant. The
code therefore resolves `theta` and `r_min` relative to the open-loop contraction of the plant
(`PlantSpec.certificate_defaults`): `theta` lies halfway between the open-loop spectral radius and 1, and `r_min` is half
of the open-loop resolvent margin. Both can be set explicitly (`train.theta_decay`, `train.r_min`).

## Multilevel estimator

`MultilevelGradient.level_term` draws `u` uniformly on the sphere, evaluates `J_{n_l}` and `J_{n_{l-1}}` at
`Theta +- sigma u` and returns `p / (2 sigma) u (delta^+ - delta^-)`. With `coupled=False` the two levels use independent
directions (ablation). The refinement rule needs `C_hat`; at the current top level it is not observable, so the trainer
probes the next level every `probe_every` iterations with a small coupled sample.

## Baselines

All baselines act on module tokens `[s_i, xi_i, x_i]` and share the Gaussian head and the DeepSets critic of
`policies/actor.py`. They differ in the token mixer: k-NN message passing (Shared-GNN, optionally spectrally
normalised), plain attention (MetaMorph), distance-bucket attention biases and positional encodings (SWAT), a
morphology encoder with conditioned decoding (AnyMorph), FiLM modulation by the morphology embedding with an adjacency
bias (ModuMorph) and per-module encoders with attention pooling (URMA).

## Scope

Compute budgets of the paper (4096 parallel environments, 6000 training iterations, five seeds, per-size specialists)
are expressed as configuration but are not run by the test suite. `experiments/reproduce.py --scale smoke|reduced|full`
selects the scale.
