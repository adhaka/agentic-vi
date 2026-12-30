# Task 006 — paper-informed paired MFVI pilot

**Result:** all 40 optimizer trajectories met their fixed update budgets, and both settings showed ELBO improvement at the final checkpoint. Nevertheless, all ten target/setting pairs exhibited severe remaining importance-weight degeneracy and optimizer-iterate disagreement. A data-independent smaller default step size did not resolve Task 005's convergence problem at this budget. Only 10 of 20 planned VDP profiles have all five finite axes.

## Frozen design

[Approved protocol (PR #9)](PROTOCOL.md), [frozen manifest and RNG streams](evidence/freeze.json), [preflight](evidence/preflight.json), and [32 passing unit tests](evidence/tests.log). Source commit `261d56a006f5ff822c0873b2d36aef1339f0526c`; posteriorDB release 1.0.0, unchanged full-data models; same Task 005 reverse-KL Gaussian MFVI, four dispersed roots, 64 samples/update, 250 and 1,000 shared-prefix checkpoints, same five VDP estimators. Adam learning rates 0.001 and 0.0001 are two members of the Campbell et al. (2026) [recommended portfolio](https://arxiv.org/abs/2606.07841), not the full ensemble or a replication of their time-based benchmark. Initial independent ELBOs and RNG records are byte-identical across matched settings on all five targets. No fitting retry, target replacement, per-model tuning, reference-draw access during optimization, or budget reallocation.

| Target | d | Reference draws | Complete VDP at 250 / 1,000, Adam 0.001 | Complete VDP at 250 / 1,000, Adam 0.0001 |
|---|---:|---|---|---|
| wells_data-wells_dist | 2 | unavailable | no / yes | no / no |
| radon_mn-radon_pooled | 3 | unavailable | yes / yes | yes / yes |
| seeds_data-seeds_stanified_model | 26 | unavailable | yes / yes | yes / yes |
| nes1996-nes | 10 | available | no / yes | no / no |
| kilpisjarvi_mod-kilpisjarvi (matched anchor) | 3 | available | no / no | no / no |

All five preflight gates passed. Three distinct new data domains lack reference draws in the pinned release; this does not preclude VDP but precludes the independent marginal accuracy evaluation. NES 1996 adds another observed survey wave, not an independent application domain relative to Task 005.

## Complete-only diagnostic atlas

![Adam 0.001, complete VDP profiles](evidence/atlas_adam_1e-3.svg)

![Adam 0.0001, complete VDP profiles](evidence/atlas_adam_1e-4.svg)

The six and four plotted polygons, respectively, were selected mechanically by the predeclared completeness rule. The other ten checkpoints remain in the full [profile table](evidence/profiles.csv). Axes use the historical monotone display transforms; they are not calibrated difficulty scores. Do not rank by polygon area. The 0.0001 radar layout was adjusted after analysis only to separate its header lines; the raw data, transforms and eligible checkpoints did not change.

### Final checkpoint raw values (1,000 updates)

| Target | Adam lr | Max rank/folded R-hat | Median dependence | Median Pareto k | Median geometry | Max pair KL/d | Median raw ESS / 1,024 | Median W1/ref SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Wells | 0.001 | 4.567 | 0.102 | 164.7 | 0.881 | 1.890 | 1.000 | — |
| Wells | 0.0001 | 4.567 | — | 132.6 | — | 3.379 | 1.000 | — |
| Radon | 0.001 | 4.567 | 0.667 | 77.3 | 0.746 | 3.291 | 1.000 | — |
| Radon | 0.0001 | 4.567 | 0.601 | 108.4 | 0.823 | 3.487 | 1.009 | — |
| Seeds | 0.001 | 4.567 | 0.647 | 8.54 | 0.372 | 2.793 | 1.409 | — |
| Seeds | 0.0001 | 4.567 | 0.417 | 28.41 | 0.760 | 1.447 | 1.000 | — |
| NES 1996 | 0.001 | 4.567 | 0.816 | 134.9 | 0.835 | 2.289 | 1.000 | 12.61 |
| NES 1996 | 0.0001 | 4.567 | 0.816 | — | 0.873 | 1.702 | 1.000 | 15.35 |
| Kilpisjarvi | 0.001 | 4.567 | 0.713 | — | 0.852 | 3.006 | 1.000 | 26.13 |
| Kilpisjarvi | 0.0001 | 4.567 | 0.634 | — | 0.878 | 3.463 | 1.000 | 43.53 |

Dashes denote missing or unavailable measurements (never zeros). W1 is the median across four seeds of the mean empirical marginal 1-Wasserstein distance normalized by reference SD across matching constrained scientific scalar coordinates. Thirty-two endpoints were evaluated on the two reference-available targets, with 208 valid coordinate comparisons and no mapping failures; 48 endpoints are explicitly `reference_unavailable`. Evaluation used 10,000 fresh samples per endpoint, reference draws are finite Monte Carlo samples, and no new target density or derivatives were called.

## Failures: retain, do not repair

| Arm | Checkpoint | Improvement | Soft failure | Hard failure | Unevaluable |
|---|---:|---:|---:|---:|---:|
| Adam 0.001 | 250 | 20 | 0 | 0 | 0 |
| Adam 0.001 | 1,000 | 20 | 0 | 0 | 0 |
| Adam 0.0001 | 250 | 3 | 17 | 0 | 0 |
| Adam 0.0001 | 1,000 | 20 | 0 | 0 | 0 |

The ELBO categories follow the approved paper-inspired independent one-MC-SE comparison to initialization. All hard/soft labels refer to optimizer objective screening, not posterior quality. No fit stopped or failed to reach its checkpoint. The three failed **diagnostic batches** were all Wells root 2: Adam 0.001 at 250, and Adam 0.0001 at both 250 and 1,000; all returned a nonfinite value/derivative from the combined value/gradient/HVP adapter. The failure cannot be localized to a particular primitive from these logs. No retry or substitution took place. Dependence and geometry medians are consequently missing for those three profiles. Separately, nineteen of eighty fit-level Pareto k estimates are undefined; these suppress the Pareto median for seven profiles (all four anchor profiles and three NES profiles). Every failed batch was charged; all warnings and partial diagnostics are preserved in the [80-row failure ledger](evidence/failure_ledger.csv) and [raw archives](evidence/raw_manifest.json).

## Interpretation

- **Objective progress is not convergence.** At 1,000 updates all 40 roots improve their independent ELBO enough to pass the one-SE screen; nevertheless their raw ESS is only 1.000–1.457 of 1,024. All profile maximum rank/folded optimizer R-hat values are exactly the same to displayed precision within each horizon (4.608 at 250; 4.567 at 1,000). This is compatible with separated, nonstationary optimizer traces and rank saturation, not identical posterior geometry, posterior MCMC convergence, or proof of multiple target modes. The persisted gradient and drift evidence provide additional warnings.
- Available median Pareto k estimates range from 8.54 to 164.74. With extreme weight degeneracy, very large estimates are instability signals rather than trustworthy tail-index magnitudes. Low displayed dependence or inter-fit agreement is not sufficient for accuracy. Seeds at Adam 0.001 shows lower geometry and Pareto k at the later horizon but larger pair KL/d; neither improvement alone establishes an adequate approximation.
- On both reference-available targets the 0.001 arm has better median marginal W1/ref SD than the 0.0001 arm at 1,000 updates, but both retain large errors. Worst-seed W1/ref SD is 14.93 versus 17.30 on NES and 36.65 versus 54.42 on the anchor, respectively. The earlier Task 005 anchor's 0.03 Adam setting had median W1/ref SD 12.85; the new settings' 26.13 and 43.53 are worse at identical training-update/sample budgets (the present study adds 4,096 initial-evaluation TEU per setting and uses independently seeded reference-evaluation draws). This is one matched historical comparison, not a universal optimizer ranking. Smaller learning rates likely require more progress time from these starts; no new tests were run to isolate the cause.
- The evidence supports separating objective improvement, optimization stationarity, coverage and geometric flags in the workflow. It does **not** show VDP's incremental decision utility over ELBO plus ESS, a calibrated numerical severity scale, a reliable autonomous policy, or a successful posterior approximation baseline. Do not infer accuracy on the three reference-free targets.

## Computational audit

| Measure | Count |
|---|---:|
| Planned and completed distinct trajectories | 40 / 40 |
| Fitted endpoints | 80 / 80 |
| Complete VDP profiles | 10 / 20 |
| Main TEU | 5,324,800 / 5,324,800 |
| Value evaluations (logical) | 2,723,840 |
| Gradient evaluations (logical) | 2,590,720 |
| Negative HVP evaluations (logical) | 10,240 |
| Curvature triple TEU | 40,960 |
| Preflight TEU | 760 / 5,120 |
| End-to-end TEU | 5,325,560 / 5,329,920 |
| Main batch failures / denied | 3 / 0 |
| Interrupted reservations | 0 |
| Arm wall time (sum) | 559.827 s |
| Preflight wall time (sum) | 195.134 s |
| Independent evaluation wall time | 8.124 s |

Native attempts reconcile to 122,880 value-only, 2,590,720 value+gradient and 10,240 value+HVP calls. The four-TEU combined curvature contract represents approximately 0.77% of main logical TEU, not wall-time equivalence. There was no timeout and no budget overspend.

## Evidence and reproduction

[Full profiles](evidence/profiles.csv); [failure ledger/per-fit summary](evidence/failure_ledger.csv); [independent evaluator](evidence/evaluation.json); [audit](evidence/audit.json); [run index and scope ledgers](evidence/index.json); [raw archive manifest](evidence/raw_manifest.json). The 14 independent tar.gz archives include all 80 endpoint trajectories, 20 profiles, initial evaluations, batch journals and worker logs; extract all parts to the same parent directory. Only byte-identical progress-file duplicates were omitted, and the archive manifest records their original names, equivalent files and hashes. All archive members were checked against raw local files before upload. [EXECUTION.md](EXECUTION.md) describes the reproduction commands. No posterior reference draws or upstream data are copied into Git.

**Next step (for review):** use these documented failure patterns to design a small, predeclared optimizer/initialization intervention or budget-aware baseline comparison, not further target-specific tuning. The full five-method benchmark portfolio and calibration or autonomous intervention remain separate milestones.
