# Agentic and Automated Black-Box Variational Inference

*Towards a Diagnostic-Driven, Budget-Constrained Bayesian Workflow*

**Research scope:** diagnostic-driven, budget-constrained automation of variational inference  
**Initial implementation:** mean-field Gaussian VI (MFVI), reverse-KL / ELBO training  
**Language:** Python + PyTorch

Inspired by [Bayesian Workflow](https://arxiv.org/abs/2011.01808) (Gelman et al., 2020), we aim to automate the computational inference part of an iterative fit–diagnose–refine process for a fixed posterior. The Posterior Difficulty Profile (PDP) is intended to inform choices of optimizer, parameterization, variational family, divergence and stopping under a hard target-evaluation budget. [Automatic Reparameterisation of Probabilistic Programs](https://proceedings.mlr.press/v119/gorinova20a.html) (Gorinova et al., 2020) is a particularly relevant precedent for one such intervention. We do not seek to automate all statistical model construction, checking or scientific interpretation.

PDP was originally called the Variational Difficulty Profile (VDP). The name change does not alter the five components, frozen diagnostic definitions, or existing `agentic_vi.vdp` and `vdp/0.1` interfaces. See the [PDP specification](PDP.md).

The repository and Python package names remain `agentic-vi` and `agentic_vi`. See the [living research report](research/report/) and [literature notes](research/report/REFERENCES.md).

## Run the diagnostic workflow

[Stan and PyTorch quick start](WORKFLOW.md) · Four dispersed starts, per-run screening, budgeted follow-ups, and a decision report. The default policy uses experimental tolerances and can abstain.

## 1. What this first milestone does

This repository establishes a controlled baseline on synthetic multivariate Gaussian targets, for which the exact posterior is known.

It:
- optimizes a diagonal Gaussian approximation using the reparameterization trick;
- maximizes the ELBO using Monte Carlo samples;
- evaluates the result using exact `KL(q || p)` and moment errors;
- records the seed, configuration, runtime, and metrics in JSON.

For a Gaussian target `p = N(m, Σ)`, the reverse-KL-optimal diagonal Gaussian has
`mu_i = m_i` and `var_i = 1 / (Σ^{-1})_ii`. These are generally **not** the
marginal variances `Σ_ii`. This makes correlated Gaussian targets a useful
first test of mean-field limitations.

## 2. Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -e .
python run_baseline.py --dimension 10 --target correlated --seed 0
```

Run a small seed sweep:

```bash
python run_baseline.py --dimension 10 --target correlated --seeds 0 1 2 3 4
```

## 3. Repository boundaries

- `agentic_vi/algorithms/mfvi.py`: the initial algorithm implementation.
- `agentic_vi/targets.py`: synthetic target definitions.
- `agentic_vi/evaluation.py`: independent metrics and exact Gaussian KL.
- `run_baseline.py`: experiment entry point.
- `protocol.yaml`: initial fixed experiment protocol.

In the eventual autonomous loop, the agent may propose changes to algorithm code.
The target definitions, evaluator, protocol, and held-out benchmark suite should be
read-only to the agent. Keep version-control commits for every accepted change.

## 4. Initial success criteria

Do not declare MFVI successful merely because its ELBO increases. For each run,
inspect:
- finite parameters and metrics;
- convergence behavior;
- exact `KL(q || p)` on the Gaussian test target;
- mean and variance errors;
- variability across seeds.

The exact KL is an evaluation metric available only because this initial target is
synthetic and normalized. For general Bayesian models, the normalizing constant
is unknown; the project will need a portfolio of diagnostics rather than exact KL.

## 5. Important scope limitation

Tasks 001–003 establish a baseline and a diagnostic probe, not a validated autonomous inference agent or evidence of a new VI algorithm. The initial benchmark uses a single variational family, divergence and optimizer. We will validate the usefulness of the diagnostics before expanding the intervention space; the scientific contribution is to be demonstrated, not assumed.

## Task 001 research baseline

[Research charter and analytical reference](RESEARCH.md) · [Scientific report and reproduction commands](research/task001/REPORT.md) · [Roadmap](ROADMAP.md) · [Decisions](DECISIONS.md)

Schema 2 reports the exact post-update ELBO, irreducible mean-field KL, excess optimization KL, and separate errors for posterior marginal variances and optimal mean-field variances. Historical reports used the last pre-update Monte Carlo training estimate for `final_elbo`. Use the canonical metric names in DECISIONS.md for new analyses.

## Task 002 · Posterior Difficulty Profile

The four-run probe uses metered log densities, gradients and negative-Hessian-vector products. It records optimization, local curvature, importance-weight and between-fit diagnostics. The research dependencies and reproduction commands are in the [Task 002 scientific report](research/task002/REPORT.md). The [frozen protocol](research/task002/PROTOCOL.md) defines the study matrix and charge convention.

## Task 003 · Eight Schools

The [scientific report](research/task003/REPORT.md) compares centered and non-centered diagonal Gaussian fits under matched PDP budgets. It includes an independent quadrature reference, common-coordinate accuracy comparisons, and reproduction commands.
