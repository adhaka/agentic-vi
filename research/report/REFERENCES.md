# Agentic and Automated Black-Box Variational Inference — literature notes

Companion to the [living report](agentic_vi_report.tex). These notes record references for the manuscript's motivation and future decision-making framework; they do not amend VDP v0.1, authorize experiments, or assert validated control policies.

## Methodological foundation: Bayesian workflow

Gelman, A., Vehtari, A., Simpson, D., et al. (2020). **Bayesian Workflow.** arXiv:2011.01808. [Paper](https://arxiv.org/abs/2011.01808).

- Bayesian workflow treats applied statistical analysis as an iterative process involving fitting, checking, validation and troubleshooting rather than a single inference call.
- Our project specializes this philosophy to the computational inference stage for a fixed posterior. The MFVI probe and VDP produce diagnostic evidence; a future controller would interpret that evidence and select affordable interventions, then reassess the result.
- This is not a proposal to automate the entire model-building or scientific workflow. The inference controller receives no reference posterior or normalizing constant and must preserve the intended target under any valid reparameterization.

## Automated reparameterization

Gorinova, M., Moore, D., and Hoffman, M. (2020). **Automatic Reparameterisation of Probabilistic Programs.** ICML, PMLR 119, 3648–3657. [Paper](https://proceedings.mlr.press/v119/gorinova20a.html).

- Variationally Inferred Parameterisation (VIP) searches a continuous family of parameterizations, including centered and non-centered representations. It is an important precedent for our Eight Schools comparison.
- Our longer-term question is whether diagnostics can inform the selection of reparameterization versus optimization, family or objective changes, after charging the cost of the probe and intervention. This is distinct from claiming automatic reparameterization itself as novel.
- VIP is a candidate comparator in future budget-matched studies, not an additional experiment authorized here.

## Inference-error decomposition

Cremer, C., Li, X., and Duvenaud, D. (2018). **Inference Suboptimality in Variational Autoencoders.** ICML, PMLR 80, 1078–1086. [Paper](https://proceedings.mlr.press/v80/cremer18a.html).

- Sections 3.1–3.5 distinguish variational-family error from amortization error and estimate their contributions using per-observation optimization and evidence estimates.
- For our non-amortized, fixed-target reverse-KL setting, the corresponding decomposition is total KL = optimal-in-family KL + optimization suboptimality (the optimal ELBO minus the attained ELBO). This distinction motivates Task 001 and diagnostic interpretation.
- The quantities proposed for the Fisher diagnostic study are potential proxies, not an exact decomposition of KL error.
- Our setting does not presume access to the normalizing constant or an optimal variational solution. Accordingly, benchmarking with analytic or numerical references must be separated from the deployed inference controller.

## Default optimizers and budget-matched baselines

Campbell, T., Huggins, J. H., Kim, K., and Margossian, C. C. (2026). **Large-scale empirical tuning and comparison of default optimizers for variational inference.** arXiv:2606.07841. [Paper](https://arxiv.org/abs/2606.07841) · [Author's publication page](https://jhhuggins.org/publication/vi-optimizer-comparison/).

- The study evaluates 56 stochastic optimization algorithms on 1,092 inference optimization problems and reports that a five-optimizer ensemble is a robust default across its benchmark. Individual methods have complementary strengths; no single method consistently dominates.
- This is a key comparator for our proposed adaptive optimizer selection. Our question is whether a diagnostic-driven controller can obtain competitive approximation quality using a shared hard budget, rather than always launching the entire portfolio. Future comparisons must charge all optimization runs and diagnostic evaluations, distinguish total compute from parallel elapsed time, and evaluate posterior accuracy separately from objective improvement.
- The optimizer benchmark also motivates studying diagnostic signatures across problems with different conditioning, dimensions and variational families. Keep the current fixed-Adam VDP protocol and Task 004 unchanged; a portfolio comparison belongs to a separately preregistered study.

Andersen, M., Bersson, E., and Broderick, T. (2026). **The Curious Case of the Default Settings: Evaluating Default Performance of Variational Inference Software.** arXiv:2608.01403. [Paper](https://arxiv.org/abs/2608.01403).

- The authors examine default VI configurations in PyMC, NumPyro and TensorFlow Probability using simple analytic benchmarks. They report that even one-dimensional conjugate models can yield biased posterior summaries under some defaults, with initialization and transformations differing across implementations.
- This reinforces our distinction between optimization or implementation failure and approximation-family error: an apparently simple target need not yield an accurate default fit. Neither convergence evidence alone nor a default configuration is a certificate of approximation quality.
- Future budget-matched comparisons should document software versions, optimizer settings, initialization, transformations and gradient-sample counts. Analytical targets offer useful controls for diagnosing failures; their reference solutions remain evaluator-only. This paper motivates our diagnostic-driven workflow, not a change to the frozen VDP or current experiments.

## Bayesian orchestration and computational resource allocation

Papamarkou, T., Alquier, P., Bauer, M., et al. (2026). **Position: agentic AI orchestration should be Bayes-consistent.** ICML 2026 (acceptance reported on arXiv), arXiv:2605.00742v2. [Paper](https://arxiv.org/abs/2605.00742).

- Sections 2, 4.3 and 5, and Appendix B motivate a probabilistic decision layer that uses uncertain observations, estimates reliability, and selects or stops tool calls based on anticipated benefit and cost. Correlated observations and misspecified evidence models require care; exact multi-step information-value calculations may be too costly.
- Application to Agentic VI (our proposed direction): use VDP observations to maintain a belief about current inference failure mechanisms and the consequences of candidate interventions. The available tools may include optimizer continuation, reparameterization, changing the variational family or objective, additional exploration, and stopping. An LLM need not implement the belief update.
- A controller would select only actions that fit the remaining target-evaluation budget, and should consider both expected improvement in inference quality and the information gained by diagnostic measurements. The budget should include diagnostics; wall-clock and controller overhead should be reported separately.
- A future observation model must be validated on held-out targets, accounting for shared draws, trajectories, and related profiles. Diagnostic magnitudes are not probabilities of failure and should not be interpreted as calibrated without evidence. Distinct failure mechanisms can coexist.
- The position paper supplies conceptual motivation, not evidence that a Bayesian controller already works for VI. Our first baseline should remain a transparent rule-based policy after studying diagnostic usefulness; a probabilistic controller is a longer-term research direction.

## Scope

Retain the frozen five-component VDP and the narrow Fisher-diagnostic investigation. The future control layer should be evaluated against fixed-budget optimization and simpler intervention policies using independently assessed posterior quality, costs, and calibration. No new experiments or changes to the report's current version are implied by this literature note.
