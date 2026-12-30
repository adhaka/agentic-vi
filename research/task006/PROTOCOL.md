# Task 006 — paper-informed MFVI diagnostic atlas extension (proposed revision)

**Status: proposed for review; no new fits authorized by this document.** Preserve Task 005 and VDP v0.1. The user requested a small real-data extension, paper-informed defaults, failures logged rather than repaired, and complete radar charts only. This revision makes the requested changes explicit before execution, as required by AGENTS.md.

## Targets

Retain posteriorDB release 1.0.0 (commit `5f3bdb64799058fd76bcab0d3fb42f7f4b8f309a`), original full data and Stan definitions. These new targets were selected from metadata, without fitting or consulting reference draws. Three add distinct observed-data domains; one adds a historical NES survey wave. The smallest previously executable target is a fixed matched historical anchor, not a held-out test.

| Posterior identifier | Expected unconstrained d | Observed data | Pinned reference draws |
|---|---:|---|---|
| wells_data-wells_dist | 2 | Bangladesh household drinking-water decisions; logistic regression | absent |
| radon_mn-radon_pooled | 3 | Minnesota radon measurements; pooled regression | absent |
| seeds_data-seeds_stanified_model | 26 | Crowder seed germination; hierarchical binomial logistic model | absent |
| nes1996-nes | 10 | National Election Study, 1996 | available, passing metadata checks |
| kilpisjarvi_mod-kilpisjarvi | 3 | Existing temperature regression anchor | available, passing metadata checks |

Archive exact target metadata, hashes and measured dimensions. Wells, radon and seeds lack reference posterior names in this release; their VDP remains estimable directly from the unnormalized density. Mark their independent reference accuracy `reference_unavailable`, never zero or a success. Reference availability is not a training input, target replacement condition, or radar eligibility criterion. The NES and historical anchor have the original Task 005 independent reference mapping and evaluator, run only after fits are fixed.

## Single controlled intervention

Campbell, Huggins, Kim and Margossian, [Large-scale empirical tuning and comparison of default optimizers for variational inference](https://arxiv.org/abs/2606.07841), §§4.1–4.3, recommend an optimizer portfolio consisting of Adam at 1e-3 and 1e-4, DoWG at 1, Lion at 1e-5, and SAA-LBFGS at 1e-8. Use **the two published Adam learning rates** as fixed paired arms, not a tuned sweep; no changes to family, reverse KL, gradient estimator, seeds, initialization, Adam moments, clamp, or diagnostic definitions from Task 005. The other three optimizers belong to the subsequent controller-comparison milestone. This is a deliberately bounded adaptation of their findings, not an implementation of their five-method ensemble or a replication of their time-based/subsampling benchmark.

Four roots (0,1,2,3) per target and setting; common root-specific initialization and training RNG streams across settings; independent across roots. Keep 64 MC draws/update, shared 250/1,000-update trajectory prefixes, and the existing VDP windows and sample sizes. The matched anchor offers a comparison to Task 005's 0.03 setting, although the historical run lacks the new initial-ELBO diagnostic. Do not select settings by reference accuracy, claim 1,000 steps is sufficient, or retune after failures. These are development targets, not a held-out generalization claim.

## Failure ledger (paper-inspired)

Distinguish engineering gate failure, fit failure, diagnostic unavailability, and reference unavailability. Keep every planned target × setting × seed × checkpoint in a ledger with explicit stage, code, error/warnings, steps, cost, time, any valid output, and unavailable fields. Never replace a failed target, silently reduce data, fix it on the fly, or reallocate budget. The immutable Task 005 exact AD HVP preflight gate remains; conditional optional HVP support would require another revision. For new targets without reference draws, validate model dimension, parameter transforms and derivatives without requiring reference-name mapping; record absent reference separately.

Adopt the paper's hard/soft ELBO failure categories, expressed for **maximizing** ELBO. Let E0,s0 and Et,st be independently estimated ELBOs and MC standard errors at initialization and each checkpoint, using 1,024 fresh samples per estimate. Use one fixed initial sample stream per root (separate from training and checkpoint streams, common across settings); use the existing checkpoint importance sample and ELBO SE. Log the paper-style outcome as a separate field, not a VDP component:

- hard: interrupted by runtime/memory/budget before the planned checkpoint, numerical target/gradient exception, nonfinite objective, or Et + st < E0 - s0;
- soft (includes hard): Et - st < E0 + s0, i.e. no demonstrated improvement under the paper's one-SE comparison; also mark exact equality as no demonstrated improvement (declared conservative tie handling);
- improvement: no hard failure and Et - st > E0 + s0;
- unevaluable: required initial/checkpoint ELBO or its SE is unavailable for another reason; log why. A diagnostic-only failure is not automatically an optimizer failure.

These are descriptive optimizer screening rules, not calibrated posterior-quality or statistical-convergence guarantees. Hard and soft may be recorded as exclusive labels (hard takes precedence); report aggregate soft-inclusive-hard counts too. Keep gradient RMS, ESS/Pareto k, agreement and all other original VDP evidence irrespective of ELBO failure classification.

## Compute and audit

Reuse the previous exact Stan/BridgeStan environment, backend contract, TEU ledger and HVP charges (4 TEU/triple). Freeze code, manifest, seeds, versions and preflight before fitting. Modify the preflight manifest code only in Task 006 for optional references; retain checks, separate ledger and 1,024 TEU per target maximum. Set a 300-second compilation timeout per target and a 300-second main wall cap per target/setting, checking before batches and enforcing a process timeout with a partial-result/failure ledger; do not retry failed fits. Record elapsed time separately.

Each target/setting: 528,384 TEU for Task 005 shared-prefix training plus diagnostics, plus 4 x 1,024 = 4,096 TEU for initial independent ELBOs. Cumulative limit at 250 updates = 140,288 TEU; final = 532,480 TEU. Total main ceiling 5 x 2 x 532,480 = 5,324,800 TEU; separate preflight 5,120; end-to-end ceiling 5,329,920 TEU, 40 trajectories, 80 planned fitted endpoints, 20 planned profiles. Initialization evaluations and failed/denied calls count under the existing atomic metering policy. No added calibration or agent actions. Reference evaluation after fitting is independent and reported separately; its target-call cost, if any, must not be hidden. Compare matched budgets and report actual consumed TEU and runtime. All original tests plus new initial-ELBO budget, RNG isolation, optional reference, failure-classification, and visualization missingness tests must pass before fitting.

## Results and plots

Keep every planned row, all per-seed raw records, reproducible hashes, the terminal failure ledger and raw diagnostic values. A radar polygon is eligible only when all four planned fits reached that checkpoint and all five existing aggregated components are finite; no missing-to-zero conversion, no imputation, no exclusion merely because a value looks unfavorable. Render no blank or incomplete polygon. Retain the Task 005 monotone axis transforms; these are **not calibrated** difficulty scores. In each figure disclose the number of eligible/planned profiles and link the full table/ledger; never imply that complete means accurate or converged. Do not compare polygon areas. No new diagnostic axes or manuscript effectiveness claims.

As a presentation-only preview, [complete-only Task 005 atlas](task005_complete.svg) shows the six eligible historical checkpoints. [Full historical profile table](../task005/evidence/profiles.csv) and [original report](../task005/REPORT.md) retain the fourteen excluded checkpoints and explain failed/missing measurements. No prior results have been modified or rerun.

Review this revision before implementing and running the experiment. Freeze the implementation and preflight on the review branch before inspecting any candidate-fit outcomes.
