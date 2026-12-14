# Map from the paper to the code

| Paper | Object | Location |
|---|---|---|
| Sec. 3.1, role space, cells, eta_n | `RoleSpace.cell_diameter`, `level_sizes`, `parent_index` | `core/roles.py` |
| Assumption 2 (equitable placement) | `grid_placement` (centered, left, warped, jittered), `random_placement` | `core/placement.py` |
| Morphology xi, initial profile s_0 | `RandomFourierField`, `MorphologyFamily`, `Morphology.instantiate` | `core/morphology.py` |
| Plant, Eq. (plant), F, G, K, ell | `ModularPlant.step`, `coupling`, `reward`, `step_tensor` | `plants/base.py` |
| Assumption 1 constants | `ModularPlant.constants` -> `PlantConstants` | `plants/base.py` |
| Benchmarks (Table envs) | `myriapod`, `softarm`, `formation`, `formation3d`, `platoon` | `plants/library.py` |
| Eq. (graphon-policy), encoder, layers, decoder | `GraphonNetwork.prepare`, `forward` | `policies/graphon.py` |
| Eq. (kernel), radial kernel with embedding | `radial_kernel`, `GraphonNetwork.kernel_matrix` | `core/kernels.py`, `policies/graphon.py` |
| Low-rank kernel (ablation) | `lowrank_kernel`, `GraphonSpec(kernel="lowrank")` | `core/kernels.py` |
| Spectral parametrisation, budget Lambda_max | `_cap`, `GraphonSpec.budget` | `policies/graphon.py` |
| Eq. (LPi), (kPieta), (kPizeta) | `PolicyConstants.L_Pi`, `kappa_Pi_eta`, `kappa_Pi_zeta` | `theory/constants.py` |
| Eq. (Lcl), (keta), (kzeta), (CH), (CHcon), (CHzeta) | `transfer_constants` -> `TransferConstants` | `theory/constants.py` |
| Theorem 1 (placement transfer) | `placement_bound`, `two_size_bound`, `placement_gap_curve` | `theory/transfer.py`, `eval/scaling.py` |
| Theorem 2, sparse wiring, zeta_n(D) | `zeta`, `sample_wiring`, `min_degree`, `sparse_bound` | `core/wiring.py`, `theory/transfer.py` |
| Lemma (centred wiring), operator error | `operator_error`, `wiring_gap_curve` | `core/wiring.py`, `eval/scaling.py` |
| Theorem 3 (scale-uniform stability) | `Certificate`, `omega`, `power_bound` | `theory/stability.py` |
| Corollary 1 (Fourier symbols) | `block_circulant_symbols`, `fourier_radius`, `fourier_certificate` | `core/linalg.py`, `theory/stability.py`, `rl/certificate.py` |
| Proposition 1 (reference-size certificate) | `Certificate.certifies`, `smallest_certified_size`, `reference_size_study` | `theory/stability.py`, `eval/stability.py` |
| Algorithm 2 (certificate and gradient) | `CertificateComputer.compute` | `rl/certificate.py` |
| Eq. (gl), antithetic coupled estimator | `MultilevelGradient.level_term`, `estimate` | `rl/mlmc.py` |
| Proposition 2/3 (variance, bias, costs) | `variance_bound`, `bias_bound`, `cost_exponents`, `allocation_for_budget` | `theory/multilevel.py` |
| Refinement rule (tau_b) | `MultilevelGradient.needs_refinement`, `CertifiedMultilevelTrainer.probe_constant` | `rl/mlmc.py`, `rl/trainer.py` |
| Algorithm 1 (training) | `CertifiedMultilevelTrainer.step`, `train` | `rl/trainer.py` |
| Operator-norm penalty lambda_L | `budget_penalty` | `rl/regularizers.py` |
| Algorithm 3 (deployment), degree rule | `Deployer.deploy`, `select_degree` | `rl/deploy.py` |
| Baselines | `SharedGNN`, `MetaMorph`, `SWAT`, `AnyMorph`, `ModuMorph`, `URMA` | `policies/baselines/` |
| PPO (baselines, specialists, PPO ablation) | `PPOTrainer`, `compute_gae` | `rl/ppo.py` |
| Specialist normalisation J_spec(n) | `SpecialistBank`, `train_specialist` | `eval/normalization.py` |
| Zero-shot transfer tables, drift table | `zero_shot_transfer`, `drift_per_octave` | `eval/transfer.py`, `eval/drift.py` |
| Welch t-test, Holm correction | `welch`, `holm`, `compare_methods` | `utils/stats.py` |
| Tables gap, wire, degree | `placement_gap_curve`, `wiring_gap_curve`, `degree_selection` | `eval/scaling.py` |
| Tables stab, ref | `perturbation_decay`, `reference_size_study` | `eval/stability.py` |
| Tables levels, mlmc-grid, mlmc-exp | `level_study`, `cost_curves`, `fit_cost_exponent` | `eval/mlmc_study.py` |
| Table ablation | `build_variants` | `eval/ablations.py` |
| Table sens | `GRIDS`, `apply_override`, `sweep` | `eval/sensitivity.py` |
| Table robust | `settings`, `gap_curve` | `eval/robustness.py` |
| Table latency | `latency_table` | `eval/latency.py` |
