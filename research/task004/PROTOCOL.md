# Task 004 · Standardized Fisher diagnostics, revision 1

This is a retrospective endpoint study on development data at main
`4ea2afb15c16a4d9e1ee265c34919c368ec8fc93`. Freeze this design and code
before collecting scores. No new fits, training changes, stopping rules,
tuning, held-out claims or edits to VDP v0.1.

## Inputs and questions

Use every Task 002 profile (nine archived Gaussians at 250, 500, 1000 and
3000 updates plus short, unstable and common controls) and every Task 003
profile (both Eight Schools forms at those four horizons). Read all four
endpoints, including partial ones, in archive order. Preserve run IDs, actual
steps and status. Reuse earlier initialization, training histories, diagnostics
and independent evaluations by reference. Horizons share training prefixes.

1. Does score mismatch distinguish within-family stationarity from remaining
   discrepancy? Check Gaussian formulas at all 156 endpoints, exact reverse-KL
   optima and deliberately displaced synthetic fixtures. Compare against
   archived gradient RMS, noise RMS and standardized off-diagonal curvature
   energy. On the 144 standard Gaussian fits compare Spearman ranks against
   gap/d *within* each target and dimension across 16 fits. Report the nine
   correlations, with ties averaged. Compare absolute errors of energy
   estimates against exact energies at 256 draws, using the same fresh
   samples for both gradient formulas. Keep controls separate.
2. Does residual energy track family limitations? Compare with Gaussian
   floor/d at the optimum and after fitting. Check whether a fixed floor can
   coexist with changing residual energy. Examine Eight Schools four-fit
   medians by form and horizon, paired rankings against joint KL, individual
   reversals and Monte Carlo uncertainty. KL for this model has no known
   diagonal optimum here. No cross-form invariance assumed.

## Estimands and cost

Let S=diag(exp(effective_lambda)), x=mu+S epsilon, epsilon iid standard
normal, r=S grad log p(x)+epsilon. At each endpoint estimate a=E r,
b=E(epsilon ⊙ r), F_std=E||r||², A=||a||², B=||b||², T=A+B,
R=F_std−T. Report energies jointly and per dimension. Use off-sample
products within each batch for squared means (subtract the sum of sample
variances divided by batch size from squared sample means). Keep signed
estimates even if negative. Compare the same correction on VDP's
h=(S grad log p, 1+epsilon ⊙ S grad log p). The archived gradient RMS
itself remains uncorrected. Report means and descriptive SE across 16
independent batches of 256 for each endpoint, including paired differences
through subtraction before SE calculation. Compare batch mean absolute
errors for gradient energies. No independence assumption across archived
fits, no significance test, no threshold.

Use one CPU thread per numerical library, float64, NumPy PCG64 seeded by
SeedSequence([4, task number, zero-based profile index within task, run ID]).
Task 002 uses results/index.json order. Task 003 uses its own index order.
Use the unchanged trusted providers and VDP Budget.value_grad via its scope.
One batch call costs 512 TEU. Each fit gets 8192 TEU, no transfers or
repeat attempts. Across 188 fits the ceiling is 1,540,096 additional TEU.
Record failures and actual charges. Report the original profile costs once
per profile separately. Exact formulas, archive reads and unit fixtures
are evaluation or validation only. The diagnostic receives only fitted
parameters, RNG and scoped primitives. No oracle feedback.
