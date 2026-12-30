# Task 007 — paired Radon reparameterization study (proposed)

## Scientific question and scope

Can the frozen five-component PDP expose differences between two representations of the same real-data posterior? PDP (Posterior Difficulty Profile, formerly VDP) uses the frozen v0.1 estimators and legacy schema. This is a second case study alongside Eight Schools (Task 003), not an autonomous controller test. Use the existing Minnesota Radon dataset (919 observations, 85 counties) and the two 90-dimensional posteriorDB 1.0.0 targets:

- `radon_mn-radon_hierarchical_intercept_centered` (CP)
- `radon_mn-radon_hierarchical_intercept_noncentered` (NCP)

They use the same observation model and priors. For county intercepts $\alpha_j$, CP uses $\alpha_j\sim N(\mu_\alpha,\sigma_\alpha^2)$; NCP uses $z_j\sim N(0,1)$, $\alpha_j=\mu_\alpha+\sigma_\alpha z_j$. With the same remaining unconstrained coordinates, the log density difference NCP − CP at mapped points is $85\log\sigma_\alpha$, up to a parameter-independent constant; test the difference and transformed gradients at fixed, non-fitting preflight points. Hash both unmodified Stan programs and identical data. Gorinova, Moore and Hoffman (2020), [Automatic Reparameterisation of Probabilistic Programs](https://proceedings.mlr.press/v119/gorinova20a.html), studied Radon and Eight Schools; their exact prior choices differ, so this is not a literal replication. See [posteriorDB](https://proceedings.mlr.press/v258/magnusson25a.html) for the benchmark.

## Preflight and run design

Reuse the Task 006 exact-AD BridgeStan backend, CPU float64, single-threaded BLAS, clamp, estimators and raw schema. Engineering checks precede any fitting: exact model dimensions and transformations, directional-gradient and exact-AD HVP check at three points, and paired density/gradient identity checks. Compilation timeout 300 s/model. Independent preflight ceiling 1,024 TEU/model plus 64 TEU for equivalence (2,112 TEU total). Gate the paired study on both models and identity checks passing. Record all engineering failures without replacing targets or silently changing backend.

Factorial design (2 parameterizations × 2 constant Adam base learning rates 0.001 and 0.0001 × 4 dispersed roots). Freeze roots 0,1,2,3 and original Task 006 initialization/stream derivation: independent N(0,1) means and N(0,0.25²) raw log-scales in each representation, using identical numeric arrays and training RNGs across pairs. This deliberately matches the initialization *policy*, not the initial scientific-coordinate distributions, which cannot in general be matched by two diagonal Gaussian families under this nonlinear transform. Do not claim the parameterization effect is isolated from this policy. Log mapped initial scientific means for interpretation, without using them to adapt the starts. The Adam moments and training stream persist across checkpoints; reverse-KL Gaussian MFVI with analytic entropy, 64 samples/update, betas 0.9 and 0.999, epsilon 1e-8, scale clamp [-12,8]. Final horizons 250, 1,000, 5,000, 10,000 shared-prefix updates. Do not rerun short prefixes. No model-specific tuning, learning-rate selection, warm starts, new diagnostic axes, or retries. Model diagnostics use only unnormalized target/derivatives.

Reuse Task 006 initial independent 1,024-sample ELBO for each seed and its independent checkpoint screening. Each endpoint: G=256 gradients, S=1,024 importance weights, J=8 points, R=16 Hessian probes, 200 bootstrap resamples; optimizer R-hat/drift uses the second half of the stored trace. Record raw per-seed estimates, uncertainty, warnings, failure ledger and optimizer status. Compute max rank/folded R-hat, median dependence, median Pareto k, median curvature variation, max pairwise symmetric KL/d. Only plot finite complete four-root polygons, using unchanged Task 005/006 monotone axes $u/(1+u)$, with $u=\max(\hat R-1,0)$ or $u=\max(\text{raw},0)$. Do not rank polygon areas or insert zeros where diagnostics fail; report incomplete panels and raw values. Separate plots by learning rate, overlay CP/NCP at each checkpoint. Show independent ELBO/SE and raw ESS alongside the PDP; require density equivalence first for cross-representation ELBO interpretation. Diagnostic values and MFVI family are parameterization-dependent; optimizer R-hat is not MCMC convergence.

## Computational budget (prospective)

One target-evaluation unit (TEU) per scalar log-density evaluation, gradient evaluation, or HVP; charge native combined value/gradient as 2, combined value/gradient/negative-HVP as 4. At each checkpoint per arm (four roots) the diagnostic ceiling is 8,192 TEU. Initial independent ELBO costs 4,096 TEU/arm. Training costs 512 TEU per one-step advancement of all four roots. No budget reallocation. Main study uses four arms:

| Horizon | Cumulative TEU ceiling per arm |
|---:|---:|
| 250 | 140,288 |
| 1,000 | 532,480 |
| 5,000 | 2,588,672 |
| 10,000 | 5,156,864 |

Total main hard ceiling: 20,627,456 TEU; 16 trajectories and 64 fit endpoints, 16 PDP profiles. Including preflight: 20,629,568 maximum TEU. Independent wall limit 1,800 s/arm (2 hours combined arm time); retain completed prefixes and all interrupted batch reservations, no retry and no reallocations. Record actual elapsed time and native counts separately. Freeze executable source SHA, pinned data/manifests, preflight hash, configurations, seeds, environment and quota schedule before the first optimization step.

## Evaluation and interpretation

Neither target has pinned posteriorDB reference draws. Mark independent posterior accuracy as `reference_unavailable`; do not infer posterior approximation quality from the spider polygon or ELBO alone. Scientific-coordinate samples transform NCP intercepts back to (\alpha) before comparing endpoints. An independently validated NUTS reference and its own fixed evaluation budget would be a separately reviewed follow-up, not a training input, and is not included in the ceiling here. No claims of controller effectiveness, intrinsic target complexity or a preferred parameterization are authorized by this protocol alone. Compare both representations throughout all planned checkpoints; report all missing/failed estimates even if no complete paired plot results.

## Review and execution

Prepare on a review branch. Approve this protocol and frozen runner before fitting; do not overwrite Task 003 or Task 006 records. Archive the preflight, raw endpoint states, all per-fit diagnostics, quota journal, profiles table, paired radar plots and reproducibility instructions.
