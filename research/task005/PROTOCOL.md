# Task 005 · VDP Diagnostic Atlas — execution protocol, revision 1

Status: proposed for review before the main study. The user has selected the ten posteriorDB targets and requested the experiment. Freeze this protocol, source revision, target hashes, backend versions and accounting after the bounded preflight and before any main-study outcomes are inspected. Apply AGENTS.md. Do not change Tasks 001–004, VDP v0.1, the inference objective, family, optimizer, or published artifacts. PR #6 documents the same target suite separately.

## Scientific question

How do the existing VDP components and posterior approximation errors vary across observed-data targets and between early and later fixed-budget MFVI checkpoints? Do not claim that profiling alone validates an intervention policy. The ten targets are a descriptive development suite, not a held-out test of an autonomous agent. References: Magnusson et al. (2025), [posteriorDB](https://proceedings.mlr.press/v258/magnusson25a.html); Campbell et al. (2026), [large-scale default optimizer comparison](https://arxiv.org/abs/2606.07841) ([code](https://github.com/trevorcampbell/defaultvi)). Adopt their independent objective evaluation and reproducibility principles, not their full optimizer sweep or wall-time budget. A future study will compare with their optimizer portfolio.

## Target manifest (fixed before fitting)

Use the original, full-data Stan models, untouched priors, and data from [posteriorDB release 1.0.0](https://github.com/stan-dev/posteriordb/tree/1.0.0), which is the database artifact referenced by PosteriorDB.jl v0.6.0. All listed targets have reference-draw metadata reporting passing quality checks at this release. Pin the release commit and SHA-256 of every Stan model, data, posterior metadata and evaluator reference artifact. Verify actual reference-draw files and parameter mappings; do not silently substitute a different model, version, or posterior. Record unconstrained dimension using BridgeStan and compare with the table.

| Posterior identifier | Unconstrained d | Model / observed data |
|---|---:|---|
| kilpisjarvi_mod-kilpisjarvi | 3 | Correlated temperature regression |
| earnings-logearn_interaction | 5 | Log-linear earnings regression |
| kidiq-kidscore_interaction | 5 | Child cognitive scores; interaction regression |
| bball_drive_event_0-hmm_drive_0 | 6 | Basketball tracking; exponential-emission HMM |
| bball_drive_event_1-hmm_drive_1 | 6 | Basketball tracking; Gaussian-emission HMM |
| mesquite-logmesquite | 8 | Plant biomass regression |
| hudson_lynx_hare-lotka_volterra | 8 | Predator–prey dynamical system |
| nes2000-nes | 10 | Election survey regression |
| diamonds-diamonds | 26 | Multiple-predictor price regression |
| mcycle_gp-accel_gp | 66 | Heteroskedastic Gaussian process |

The temperature predictors were modified in the upstream model/data to increase correlation. The HMMs are related data/model variants, not independent application domains. The motorcycle observations are physical crash-test measurements. Eight Schools remains an archived comparison, not an additional fit. Preserve all ten targets in the report even if preflight or fitting fails.

## Probe and checkpoints

Use CPU float64, single-threaded BLAS, the existing Task 002 MFVI implementation, reverse KL, analytic Gaussian entropy, Adam ascent with constant lr=0.03, existing betas/epsilon and log-scale clamp [-12,8]. Four dispersed starts using zero/unit references and existing roots 0,1,2,3; reuse versioned RNG stream derivation. No reference-based scaling, warm-starts, per-model tuning, candidate filtering or learning-rate sweep. Use 64 MC draws/update, up to 1,000 updates per root. Save endpoint and trajectory at 250 and 1,000. Run training prefix once; take fresh independent diagnostics at both checkpoints, without changing optimizer state or training RNG. Apply existing VDP windows, G=256, S=1024, J=8, R=16, 200 bootstrap resamples. Retain all runs/partial endpoints, explicit status, warnings, and failed/denied call records. No extra Fisher diagnostic or new controller.

## Backend, metering and preflight

Use pinned Stan/BridgeStan through a trusted adapter exposing only opaque target id, unconstrained dimension, and metered value/gradient/negative-Hessian-vector primitives to inference. Use consistent propto=True, jacobian=True for all density calls (Stan includes the constrained-to-unconstrained Jacobian). Derivative signs must match the existing VDP negative Hessian. Check dimensions, transforms, finite values, gradient directional derivatives and HVPs at predetermined test points/directions; validate analytic Gaussian fixtures and existing tests. No reference posterior draws in the probe, initialization, control flow, or preflight. Store references outside the inference inputs; evaluator runs after all endpoints are fixed. Trusted-component isolation, not a security guarantee.

BridgeStan's documented Python HVP call returns a value and a Hessian-vector product but not the gradient. For the existing triple contract, reserve and charge a separate value+gradient call plus a value+HVP call atomically, recording f=2,g=1,h=1 (4 TEU per point/direction). Do not count this as the previous fused 3-TEU triple, silently replace HVPs with dense Hessians/finite differences, cache away repeated charges, or misstate the physical work. If the planned backend cannot provide the requested derivative, issue explicit unsupported/failed status rather than inventing a metric. The implementation and capability checks must substantiate the declared schedule before main execution. TEU is a logical primitive count, not runtime equivalence; report actual native calls and wall time separately.

| Primitive | TEU | Count increments |
|---|---:|---|
| value | 1 | f=1 |
| value+gradient | 2 | f=1,g=1 |
| Task 005 value+gradient+HVP adapter | 4 | f=2,g=1,h=1 |

Hard main-study ceiling: per target training 4×1000×64×2=512,000 TEU; one checkpoint adds 8×256+4×1024+4×8×16×4=8,192 TEU. Cumulative ceilings: 136,192 at 250 updates and 528,384 at 1,000 updates (including both checkpoint diagnostics). Ten targets: 5,283,840 TEU, 40 trajectories, up to 80 endpoints and 20 profiles. Reserve both diagnostic checkpoints upfront; take no unaffordable operation, including retries. No reallocation across targets or seeds. Unused HVP capacity does not fund other diagnostics. Retain failures; no replacement targets or reruns. If 250-step runs are repeated instead of shared, the budget would be exceeded; reuse prefixes by construction.

Preflight has a separate, bounded engineering-check ledger: at most 1,024 TEU per target (10,240 overall), no posterior-fitting outcomes or oracle tuning. Existing analytic unit tests can run separately and report their cost as software validation. Record compiler/install time and peak RSS. Benchmark representative legal primitive calls to estimate runtime, especially Diamonds, Lotka–Volterra, and the GP; if a model cannot be compiled, does not support derivatives, or projected runtime/memory exceeds the environment, stop at the relevant gate, report the reason and preserve its row. Do not use reduced data, altered priors, unmetered derivatives or a different method as a convenience. Main ceiling plus bounded target preflight = 5,294,080 TEU. Set a documented wall-clock limit before the main study, using the preflight estimates and available session limits; report any interrupted run and recover only from a saved exact state within its original allocation.

## Independent accuracy evaluator

After freezing fitted endpoints, use the reference draws from the same pinned release and map fitted Gaussian samples via the Stan constraining transform to corresponding named scientific parameters (exclude generated quantities and redundant transformed parameters; record simplex handling and coordinate names). Use 10,000 fresh seeded variational draws per available endpoint and empirical reference draws. Main descriptive quality metric: mean across named scalar coordinates of empirical marginal 1-Wasserstein distance divided by reference SD; also report standardized mean error, SD ratio and signed 5th/50th/95th percentile errors. Zero/undefined reference SD or mapping failures are explicit missing values; report valid coordinate counts; do not omit a difficult run. Independent evaluation is not training or a deployable quality gate. Do not report exact KL to the unknown posterior or a normalized ELBO; report independent unnormalized ELBO and SE within each target only, with no ranking of absolute ELBO across unrelated targets. Reference Monte Carlo draws are not exact truth. Preserve all seed variability and worst cases.

## Deliverables and audit

- Implement a replayable runner/analysis under research/task005/, with adapter unit tests, fixed manifest, hashes and environment/seed/run metadata; record the source commits and exact reproduction commands.
- Run the full existing test suite plus new meter, derivative, transform/mapping, failure and budget tests before the main study. Check atomic denial and exact cumulative accounting; verify checkpoint diagnostics do not affect the shared optimizer prefix. Test run-status/missing-value behavior rather than fabricating complete profiles.
- Archive profile-level and per-fit raw diagnostics (all five VDP groups), objective/SE, reference accuracy, counts by primitive, wall time, failures and status; manifest for each run. Include audit JSON with reconciled TEU, hashes and run completeness. Keep reference data outside inference artifacts and avoid duplicating upstream archives in Git.
- Produce one atlas with ten small-multiple radar panels, showing both horizons, plus twenty individual radar profiles and a heatmap of all profiles. Use maximum rank/folded R-hat, median dependence, median Pareto k, median geometry, and maximum pairwise symmetric KL per dimension, retaining all original metrics and units in a CSV and table. Freeze visual scales before results: for each axis map u to u/(1+u), where u=max(R-hat−1,0), max(dependence,0), max(k,0), max(geometry,0), max(pairwise symmetric KL/d,0), respectively. These are illustrative monotone display transforms, not calibrated severity scores. Never plot unsupported/undefined diagnostics as zero; leave gaps and annotate missingness. Report raw values beside plots and within-target changes; do not interpret area as difficulty or compare unrelated ELBO magnitudes. Use common plot scaling across the atlas; label the two horizons and four-start summaries. Plot quality and diagnostics against cumulative TEU, with individual seeds and descriptive ranges. Use SVG or PDF plus PNG for review.
- Write research/task005/REPORT.md with the complete target table, examples of concordant and conflicting diagnostic evidence, observed failures, cost and uncertainty; separate hypotheses from observations. If some targets cannot run, distinguish planned from completed profiles and report exactly why. No threshold calibration, automatic selection, optimizer ranking, or claims of universal reliability.
- Commit protocol, implementation, results, figures and audit on research/005-posteriordb-atlas (or a review branch from it); open a PR for review, do not merge. No subsequent tasks or manuscript result claims until the results have been reviewed.
