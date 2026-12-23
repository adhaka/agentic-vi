# Agentic VI — literature notes

Companion to the [living report](agentic_vi_report.tex). These notes record references for the manuscript's motivation and future decision-making framework; they do not amend VDP v0.1, authorize experiments, or assert validated control policies.

## Inference-error decomposition

Cremer, C., Li, X., and Duvenaud, D. (2018). **Inference Suboptimality in Variational Autoencoders.** ICML, PMLR 80, 1078–1086. [Paper](https://proceedings.mlr.press/v80/cremer18a.html).

- Sections 3.1–3.5 distinguish variational-family error from amortization error and estimate their contributions using per-observation optimization and evidence estimates.
- For our non-amortized, fixed-target reverse-KL setting, the corresponding decomposition is total KL = optimal-in-family KL + optimization suboptimality (the optimal ELBO minus the attained ELBO). This distinction motivates Task 001 and diagnostic interpretation.
- The quantities proposed for the Fisher diagnostic study are potential proxies, not an exact decomposition of KL error.
- Our setting does not presume access to the normalizing constant or an optimal variational solution. Accordingly, benchmarking with analytic or numerical references must be separated from the deployed inference controller.

## Bayesian orchestration and computational resource allocation

Papamarkou, T., Alquier, P., Bauer, M., et al. (2026). **Position: agentic AI orchestration should be Bayes-consistent.** ICML 2026 (acceptance reported on arXiv), arXiv:2605.00742v2. [Paper](https://arxiv.org/abs/2605.00742).

- Sections 2, 4.3 and 5, and Appendix B motivate a probabilistic decision layer that uses uncertain observations, estimates reliability, and selects or stops tool calls based on anticipated benefit and cost. Correlated observations and misspecified evidence models require care; exact multi-step information-value calculations may be too costly.
- Application to Agentic VI (our proposed direction): use VDP observations to maintain a belief about current inference failure mechanisms and the consequences of candidate interventions. The available tools may include optimizer continuation, reparameterization, changing the variational family or objective, additional exploration, and stopping. An LLM need not implement the belief update.
- A controller would select only actions that fit the remaining target-evaluation budget, and should consider both expected improvement in inference quality and the information gained by diagnostic measurements. The budget should include diagnostics; wall-clock and controller overhead should be reported separately.
- A future observation model must be validated on held-out targets, accounting for shared draws, trajectories, and related profiles. Diagnostic magnitudes are not probabilities of failure and should not be interpreted as calibrated without evidence. Distinct failure mechanisms can coexist.
- The position paper supplies conceptual motivation, not evidence that a Bayesian controller already works for VI. Our first baseline should remain a transparent rule-based policy after studying diagnostic usefulness; a probabilistic controller is a longer-term research direction.

## Scope

Retain the frozen five-component VDP and the narrow Fisher-diagnostic investigation. The future control layer should be evaluated against fixed-budget optimization and simpler intervention policies using independently assessed posterior quality, costs, and calibration. No new experiments or changes to the report's current version are implied by this literature note.
