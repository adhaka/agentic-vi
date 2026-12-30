# Task 005 · posteriorDB MFVI diagnostic atlas

**Result: the fixed MFVI probe detects substantial unresolved optimization and coverage problems on all six executable targets.** It is not a successful posterior approximation baseline, and it does not yet demonstrate the causal or incremental usefulness of VDP over simpler diagnostics. Four model rows failed the preregistered preflight and were not fitted.

## Frozen design and execution

The complete protocol, exact inference source (`22a1b2566d78336ddb6ea5d4adf7db1031ef9b11`), versions, source/data/reference hashes, preflight checks and unchanged limits are recorded in [PROTOCOL.md](PROTOCOL.md), [freeze.json](evidence/freeze.json), [preflight.json](evidence/preflight.json), and [test log](evidence/tests.log). All 26 unit tests passed. No oracle values were accessed during training. The four-root optimizer prefix was shared between 250 and 1,000 updates. No Fisher, KSD or TADDAA measure was included. No model-specific tuning or replacement targets were used.

| Target | d | Outcome | Median W1/ref SD, 250 | Median W1/ref SD, 1000 |
|---|---:|---|---:|---:|
| `kilpisjarvi_mod-kilpisjarvi` | 3 | 4/4 roots at both horizons | 13.8 | 12.9 |
| `earnings-logearn_interaction` | 5 | 4/4 roots at both horizons | 30.4 | 32.4 |
| `kidiq-kidscore_interaction` | 5 | 4/4 roots at both horizons | 7.46 | 6.49 |
| `bball_drive_event_0-hmm_drive_0` | 6 | nonfinite combined derivative preflight | — | — |
| `bball_drive_event_1-hmm_drive_1` | 6 | nonfinite combined derivative preflight | — | — |
| `mesquite-logmesquite` | 8 | 4/4 roots at both horizons | 19.6 | 20 |
| `hudson_lynx_hare-lotka_volterra` | 8 | exact AD ODE compilation failed | — | — |
| `nes2000-nes` | 10 | 4/4 roots at both horizons | 5.92 | 5.35 |
| `diamonds-diamonds` | 26 | 4/4 roots at both horizons | 307 | 289 |
| `mcycle_gp-accel_gp` | 66 | nonfinite combined derivative preflight | — | — |

The accuracy metric is the per-fit mean, across corresponding constrained scientific scalar coordinates, of the empirical marginal 1-Wasserstein distance divided by reference SD; the table uses the median of four seeds. All 48 available fitted endpoints were independently evaluated using 10,000 fresh variational draws each, against the pinned 10,000 reference draws. All 456 coordinate-level comparisons were valid. Reference draws are an approximate oracle, not ground truth or inference inputs.

## VDP atlas

![VDP atlas](evidence/atlas.png)

The axes use the preregistered monotone transforms u/(1+u), with u=max(R-hat−1,0) for R-hat, and max(raw,0) otherwise. No axis is a calibrated severity score. The four preflight-failed targets retain both blank profiles. One undefined Pareto estimate is sufficient to suppress the four-seed median axis: 12 profiles were generated, six display all five axes and six have a missing Pareto axis. The other four diagnostics are available on every fitted profile. Missing Pareto estimates are not zero and not evidence of good coverage.

| Target (1,000 updates) | Max rank/folded R-hat | Median dependence | Median Pareto k | Median geometry | Max pair KL/d | Median raw ESS | Median gradient RMS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `kilpisjarvi_mod-kilpisjarvi` | 4.32 | 0.515 | 187 | 0.696 | 1.46 | 1 | 1.23e+06 |
| `earnings-logearn_interaction` | 4.57 | 0.715 | 86.6 | 0.804 | 3.67 | 1 | 3.88e+04 |
| `kidiq-kidscore_interaction` | 4.57 | 0.801 | — | 0.71 | 3.89 | 1 | 3.31e+04 |
| `mesquite-logmesquite` | 4.57 | 0.603 | 4.05 | 0.957 | 10.3 | 1.01 | 6.07 |
| `nes2000-nes` | 4.57 | 0.781 | 12 | 0.734 | 9.44 | 1 | 73.7 |
| `diamonds-diamonds` | 4.57 | 0.434 | — | 0.542 | 1.84 | 1 | 437 |

![Accuracy by budget and seed](evidence/quality_cost.png)

![Diagnostics by budget](evidence/diagnostics_cost.png)

### Interpretation and counterexamples

- All four runs per executable posterior finished exactly 1,000 updates, but this is **not convergence**. Max optimizer R-hat remained 4.32–4.57 at the later checkpoint; standardized gradient medians remained far from zero. The near-identical maximal R-hat values across targets are compatible with separated optimizer traces/rank saturation, not identical geometry and not proven posterior multimodality.
- Raw importance ESS at 1,000 updates was essentially one on all six targets (median 1.00–1.008 out of 1,024). Pareto k is large or undefined; 11 of 48 fit-level Pareto estimates were unavailable. Numerically huge fitted tail shapes are instability warnings rather than precise tail-index estimates. These signals agree with very large independent marginal errors.
- Same-target independent median ELBO improved on all six targets, yet median marginal accuracy improved on only four: earnings and mesquite worsened slightly despite better objective values. On nes2000, mean W1/SD improved while maximum pair KL/d increased from 5.27 to 9.44. The profile therefore provides complementary descriptive warnings, not a validated controller.
- Diamonds had the largest marginal error despite a comparatively lower off-diagonal curvature ratio (0.434) and pair disagreement (1.84 per dimension) at 1,000 updates. Neither low dependence nor similar fitted endpoints demonstrates fit quality. Raw data and markedly concentrated/scaled posteriors may explain the failure of the fixed zero/unit initialization and constant learning rate; this is a hypothesis, not a measured cause. A small, matched optimization intervention should precede family expansion.
- The first combined derivative call was nonfinite on both basketball HMMs and the motorcycle GP. The logs do not separately localize the nonfinite result to the value, gradient or HVP. Lotka–Volterra did not compile in the exact AD HVP configuration (Stan Math `deep_copy_vars`/`fvar<var>` compilation error). These are engineering gates, not evidence that these posteriors are intrinsically difficult or MFVI-intractable.

## Computational audit

| Measure | Count |
|---|---:|
| Planned distinct trajectories | 40 |
| Completed trajectories | 24 |
| Fitted endpoints (both checkpoints) | 48 / 80 |
| Main study TEU | 3,170,304 / 5,283,840 |
| Values | 1,609,728 |
| Gradients | 1,554,432 |
| Negative HVPs | 6,144 |
| Main diagnostic HVP-triple TEU (4 each) | 24,576 |
| Preflight TEU | 924 / 10,240 |
| Total TEU (main + preflight) | 3,171,228 / 5,294,080 |
| Main failed / denied batch calls | 0 / 0 |
| Main inference wall time (including Python startup) | 126.104 s |
| Independent evaluation wall time | 15.339 s |

The HVPs are shared by dependence and geometry; MFVI training, R-hat/drift, importance weights and fit disagreement do not use HVPs. The HVP triple accounts for approximately 0.78% of main TEU, but need for exact second-order autodiff prevented execution on the ODE (and combined derivative preflight failed on three other targets). Logical TEU is not time equivalence. First backend dependency/compile bootstrap took 144.632 s; subsequent model-specific times are recorded in preflight. No full fitted posterior was rerun.

## Evidence and reproduction

- [Raw profile summary](evidence/profiles.csv), [per-fit summary](evidence/per_fit.csv), [full independent evaluator](evidence/evaluation.json), [audit](evidence/audit.json), [run index](evidence/index.json).
- [SVG atlas](evidence/atlas.svg), [heatmap](evidence/heatmap.svg), [individual profiles](evidence/individual/), [accuracy cost curves](evidence/quality_cost.svg), [diagnostic cost curves](evidence/diagnostics_cost.svg).
- [Raw archives](evidence/raw/) contain all 60 profile and trajectory JSON files including fitted parameters, optimizer moments, RNG states, and full diagnostic evidence. The two Diamonds archives are independent tar.gz files; extract both into the same directory. Check [SHA-256 manifest](evidence/raw_archives.sha256) before extraction. No reference draws or model/data copies are committed.
- See [EXECUTION.md](EXECUTION.md) for reproduction. `present.py` was added after the frozen run to improve figure spacing and display the raw-CSV cost curves; this is a presentation-only change, not a refit or alteration to estimators.

**Next decision (proposed, not executed):** consider making the score/HVP subset optional under an explicitly reviewed revision, rather than requiring exact HVP support as a gate for MFVI. Separately test a matched optimization intervention (e.g. data-independent initialization/scaling or an optimizer baseline) and demonstrate whether VDP predicts useful actions beyond ordinary ELBO, ESS and restart disagreement. The current development suite provides descriptive failure evidence, not validated agentic intervention or theory of posterior difficulty.
