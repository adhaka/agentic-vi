# Task 004 · What does standardized Fisher divergence add to VDP?

**The strongest result was a more precise estimate of the existing stationarity signal.** At equal sample counts, the residual formula reduced mean absolute error in squared gradient energy on all 156 archived Gaussian endpoints. Separating this energy from the remaining score mismatch also helped explain why a nearly stationary fit can still be poor. Neither component reliably ranked fits by KL error across all targets.

This retrospective study reused all four runs in each of 47 archived profiles. It changed no optimization, evaluator, VDP v0.1 output or decision rule. The endpoints were fixed before scoring. [Frozen design](PROTOCOL.md) · [Per-fit data](evaluation/per_fit.csv) · [Run manifests](results/index.json)

## What the two components measure

Write S = diag(σ) = √D and x = μ + Sε with ε standard normal. For an unnormalized log density ℓ, the score difference in standardized coordinates is r = S∇ℓ(x) + ε because S∇ log q(x) = −ε. Adding a constant to ℓ changes nothing. Under finite second moments, define

    a = E[r]                 b = E[ε ⊙ r]
    A = ‖a‖²                 B = ‖b‖²
    T = A + B                R = E‖r − a − ε ⊙ b‖²
    F_std = E‖r‖² = T + R.

For each coordinate i, the constant 1 and εᵢ are orthonormal in L²(q). Subtracting the projection of rᵢ onto them leaves a residual orthogonal to both. Summing the Pythagorean identities proves the split. R includes cross-coordinate terms and nonlinear responses, even those involving just one coordinate.

Under the usual conditions for differentiating expectations, a = S∇μ ELBO and b = ∇log σ ELBO. This follows from Eε = 0 and Eεᵢ² = 1 in the pathwise derivatives with analytic Gaussian entropy. The population counterpart of VDP's gradient RMS is √(T/(2d)). These derivatives refer to effective, unconstrained parameters. No archived endpoint had a clamp flag.

The residual formula adds zero-mean terms ε and ε²−1 to VDP's two gradient blocks. At an exactly matched Gaussian, r vanishes on every draw while the original sample gradients fluctuate. Elsewhere these terms can reduce or increase sampling variance. Small T only indicates first-order stationarity. R measures mismatch at this q and can change with optimization. Neither quantity has units of nats.

### Gaussian check

For Gaussian target mean m and precision P, put H = SPS. Then

    r = SP(m−μ) + (I−H)ε
    a = SP(m−μ)             b = 1−diag(H)
    R = Σᵢ Σⱼ≠ᵢ Hᵢⱼ².

At the reverse-KL diagonal optimum μ=m, σᵢ²=1/Pᵢᵢ, T vanishes, and R sums squared Gaussian partial correlations over ordered pairs. This recovers the population off-diagonal energy already probed by VDP's standardized curvature calculation. It needs only gradients here. The KL floor instead equals −½ log det H at this optimum. Even away from the optimum, R=0 for independent Gaussian coordinates regardless of the fitting gap.

For example, with unit marginal variances and correlation 0.6, the optimum has σ=0.8 in both coordinates, T=0, F_std=R=0.72 and KL floor ≈0.223 nats jointly. Shrinking both SDs by half divides R by 16 while increasing KL. And the gradient's mean block weights errors by PSP, whereas the KL gap weights them by P. A good estimate of T need not order fits by gap.

## Gaussian endpoints

![For d=100, the two energies coincide on independent targets, separate on correlated targets and decrease together as fitting improves on the ill-conditioned target.](evaluation/gaussian.png)

Each panel shows four starts at four horizons for one target, with separate axis scales. The last panel uses two log axes and the middle panel uses log energy. The exact gap comes from Task 002. Below are Spearman correlations with that gap within each group of 16 endpoints. Horizons share training prefixes. These are descriptive comparisons on single target instances.

| Target | d | VDP gradient RMS | F_std | T | Exact T | R |
|---|---:|---:|---:|---:|---:|---:|
| Independent | 10 | .712 | .965 | .950 | .965 | .097 |
| Independent | 50 | .312 | .965 | .965 | .959 | −.026 |
| Independent | 100 | .376 | .965 | .965 | .965 | −.312 |
| Correlated | 10 | .656 | .374 | .891 | .900 | .021 |
| Correlated | 50 | .471 | .068 | .594 | .521 | −.126 |
| Correlated | 100 | −.071 | −.309 | .026 | .006 | −.326 |
| Ill-conditioned | 10 | .991 | .982 | .994 | .997 | .976 |
| Ill-conditioned | 50 | .897 | .985 | .947 | .924 | .971 |
| Ill-conditioned | 100 | .894 | .968 | .944 | .944 | .959 |

**Sampling versus interpretation.** The rank table compares 4,096 fresh draws with VDP's archived 256. To isolate the estimator, each fresh batch of 256 also supplied both gradient formulas on identical draws. For a vector observation u, we estimated ‖Eu‖² by ‖mean(u)‖² minus the sum of unbiased coordinate variances divided by 256. This equals the average dot product across distinct ordered sample pairs. We applied the same correction to both formulas, computed absolute error against exact T/d per batch and averaged over 16 batches per fit.

| Standard fits | Median error using VDP gradients | Median error using r | Fits with lower error using r |
|---|---:|---:|---:|
| Independent | .002164 | .000158 | 48/48 |
| Correlated | .003106 | .001147 | 48/48 |
| Ill-conditioned | .056238 | .046619 | 48/48 |

The other 12 controls also favored r. This comparison concerns the two estimators of T/d. It leaves the original VDP RMS definition intact. It does not establish uniform variance reduction. For correlated d=100, even exact T ranked the gap poorly. Run 0 at 250 updates had T/d=.00759 and gap/d=.00805, while at 3,000 updates it had larger T/d=.01645 and smaller gap/d=.00455.

**What persists at stationarity?** At d=100 the exact optimum values of R/d were 0, .4614 and 2.3441 for independent, correlated and ill-conditioned targets. The corresponding floors per dimension were 0, .2228 and .7231 nats. At 3,000 steps the median estimated R/d values were approximately 0, .4646 and 2.3639. At 250 steps the ill-conditioned median was 28.23 despite the same floor. The distinction matters most when considering a family change early in optimization.

For the correlated d=10 controls, median T/d was 12.44 after five steps, .117 for the high learning rate, .0125 for the common start and .00630 for the standard 250-step runs. Median R/d was 4.43, .514, .465 and .474 respectively. The exact optimum R/d was .467 throughout. We retained all four budget-limited runs.

**Numerical checks.** Across 156 Gaussian endpoints the median absolute errors per dimension for F_std, T and R were .00128, .000352 and .00127. The largest errors all occurred on ill-conditioned d=10, run 3 at 250 updates. F_std/d was 86.92 (MC SE 2.37) versus 84.19 exact. R/d was 59.22 (SE .94) versus 58.02. On independent targets 23 signed R estimates fell below zero, all within .00024 per dimension of zero. Truncation would bias these summaries. Rank variation in R there is sampling noise.

The archived VDP off-diagonal energy per dimension had median absolute error .00863 on standard correlated fits and .314 on ill-conditioned fits, compared with .00100 and .0186 for R/d. On independent fits the curvature estimate was effectively exact. The two diagnostics used different budgets and primitives. The data do not establish greater computational efficiency.

## Eight Schools

Four-fit medians in native coordinates. Each column is summarized separately, so median T and median R need not sum to median F_std. KL is joint reverse KL in nats from the independent Task 003 evaluator.

| Form | Updates | KL | F_std/d | T/d | R/d |
|---|---:|---:|---:|---:|---:|
| Centered | 250 | 7.141 | 12.230 | 3.025 | 9.205 |
| Centered | 500 | 5.900 | 4.432 | .960 | 3.471 |
| Centered | 1,000 | 4.681 | 1.507 | .199 | 1.308 |
| Centered | 3,000 | 2.447 | .549 | .0105 | .541 |
| Non-centered | 250 | .326 | .333 | .0167 | .323 |
| Non-centered | 500 | .307 | .305 | .00746 | .297 |
| Non-centered | 1,000 | .331 | .131 | .0159 | .115 |
| Non-centered | 3,000 | .323 | .339 | .00927 | .330 |

Non-centering gave lower KL, F_std and R in all 16 paired comparisons. T favored it in 13, archived gradient RMS in 15, and VDP off-diagonal energy in 15. At 3,000 updates both forms had similar median T/d despite very different KL. R retained a group difference. The nonlinear change of variables also changes the attainable family and the metric. These ranks cannot establish a coordinate-independent advantage or an irreducible floor.

Within the non-centered arm at 1,000 updates, run 1 had **lower** F_std/d than run 2 (.103 ± .004 versus .238 ± .058) yet **higher** KL (.408 versus .298). Run 1 had the larger T/d (.0547 versus .00714). A single total hid this distinction. Uncertainty can also dominate comparisons. Centered run 3 at 250 updates reached F_std/d of 386 ± 107. Non-centered run 3 at 3,000 updates had R/d of .676 ± .399. The ± values are one descriptive batch SE. Rare large scores can make these estimates unreliable.

## Implication and reproducibility

Retain the split as an exploratory, gradient-only cross-check. The clearest next test would compute both formulas on the same existing gradient-check draws in a separately reviewed study, then measure incremental value on held-out targets. The current evidence supports no new stopping threshold, model selector or VDP revision.

All 26 tests passed. The [audit](evaluation/audit.json) reconciled 770,048 values and 770,048 gradients, zero HVPs and zero failed or denied calls. Added cost was 1,540,096 TEU. Including the 47 archived profiles once gives 28,911,616 TEU, excluding prior smoke checks. Scoring took 3.87 s after imports with peak process RSS 184.5 MiB. The [raw files](results/) include seed tuples, input hashes, coordinate means and SEs, batch energies, timing, budgets and Gaussian references. CSV suffix `_d` indicates division by dimension. SEs use the sample SD of 16 independent batch estimates divided by four, conditional on the fitted parameters.

Source for scoring was frozen at `f41153c`. From the repository root, use the Task 002 environment with CPU PyTorch (versions in the results index). Choose unused output paths. To audit without new calls, substitute `research/task004/results` for the first analysis argument and skip the study command.

```bash
source /workspace/.venvs/agentic-vi/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=/workspace/.cache/matplotlib
python -m unittest discover -s tests -v
python -m research.task004.study /workspace/scratch/fisher-new
python -m research.task004.analyze /workspace/scratch/fisher-new /workspace/scratch/fisher-analysis
```
