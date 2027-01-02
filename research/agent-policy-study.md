# Can a diagnostic-guided agent improve VI under a fixed budget?

Proposed study for review. The Radon example on page 8 of the [working paper](report/agentic_vi_report.tex) illustrates a decision. It supplies no evidence about the effect of taking that action.

## What the comparison can tell us

| Policy | Evidence available | Decision rule |
| --- | --- | --- |
| Fixed diagnostic policy | Full posterior difficulty profile (PDP) | Prespecified rules, priorities and tie breaks |
| ELBO-only agent | Independent ELBO history and its Monte Carlo uncertainty | Frozen agent model and decision procedure |
| Full-PDP agent | Same ELBO evidence plus all five axes and per-run diagnostics | Same agent model and decision procedure |

All policies see execution status, available actions, prior actions and remaining budget. The two agents differ only in diagnostic access. Their comparison tests the value of the added evidence. Comparing the full-PDP agent with the fixed policy tests whether agent decisions add value given the same evidence.

## How a decision works

1. Start with four dispersed fits. Keep initialization and gradient sampling streams separate. Preserve every attempt and its cost.
2. Check each run for nonfinite updates, within-run split R-hat, late drift, gradient uncertainty and independent ELBO trends. Log missing evidence. Use controlled examples to calibrate the screen before freezing it. Keep divergent, unresolved and interrupted runs in reliability counts. Only stable fits contribute to screened approximation summaries.
3. Compare stable fits using distances and pooled split R-hat. If fewer than two qualify, mark agreement unavailable. The current archived four-run statistic remains separate. A future screened estimator needs validation for each eligible run count.
4. Identify plausible failure modes and a competing explanation. Use the action table on page 8 to select one affordable test. The executor enforces the reviewed menu and reserves its worst-case cost, including reassessment. Keep reference data and evaluator outputs inaccessible to the agent.
5. Check the prediction against fresh estimates. Return one eligible fit if it passes the common deployable checks. Otherwise continue within budget or abstain with a reason. The executor applies common checks without exposing hidden diagnostics to the ELBO-only agent.

For each decision record the target identifier, seed and checkpoint, affected runs, observed values and uncertainty, competing explanations, action and settings, expected change, reserved and actual cost, new evidence, and disposition. Record denied actions and failures too.

## Before evaluation

- Use development controls with known optima, forced drift, numerical instability and multiple stable solutions. Test whether the screen confuses stable disagreement with divergence. Include shared-start and shared-noise controls to separate initialization effects from gradient noise.
- Freeze targets, transformations, evaluator, quality tolerances, paired seeds, repetitions, stopping rules, action implementations, model version, prompts, sampling settings, decision limits and cost accounting. Keep previously inspected Radon cases in development.
- Use equal end-to-end target evaluation ceilings. Charge training, diagnostics, independent checks, failed calls, retries and final selection. Allow each policy to spend saved diagnostic cost on fitting. Report target calls by type, wall time, peak memory, agent calls, tokens and monetary cost separately.
- Score each target and seed by whether the returned fit meets prespecified reference tolerances for posterior means, scales and tail quantiles. The evaluator alone sees the references. Average over seeds within each target, then weight targets equally. Report paired differences with intervals resampling targets together across policies. Show individual targets and worst cases.
- Separate accurate returns, inaccurate returns, abstentions and execution failures. Include all four outcomes in the primary denominator. Report false acceptance among returned fits and the fraction of cases with a return. A policy that always abstains earns zero successes.
