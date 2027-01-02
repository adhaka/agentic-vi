# Run the Posterior Difficulty Profile on a model

This experimental workflow starts four diagonal Gaussian fits and checks the five PDP axes. A fixed local policy or a trusted decision callback proposes one action at a time. The executor checks eligibility and cost, records the prediction before running the action, then recomputes the diagnostics. It returns a provisional fit or abstains.

**The default tolerances are illustrative.** They are not calibrated for VI, and passing them does not establish accuracy. Use separate development controls to set tolerances appropriate to the inference task. The workflow does not use a reference posterior, and it has not been validated as an autonomous discovery system.

## Quick start

From the repository or extracted source bundle, use Python 3.11 or 3.12 on Linux or macOS. Run only trusted models and callbacks. Each command requires a new output directory.

```bash
python -m pip install -e '.[vdp]'
python -m agentic_vi.workflow --torch examples.pdp.location:log_density --dim 2 \
    --steps 250 --budget 300000 --output runs/torch
```

Open `runs/torch/report.md` for the decision history and `runs/torch/report.json` for the results. For an estimate in Python, read `result["fit"]`. An abstention sets this field to null. The matching Stan example needs BridgeStan, make and a C++17 compiler.

```bash
python -m pip install -e '.[vdp,stan]'
python -m agentic_vi.workflow --stan examples/pdp/location.stan \
    --data examples/pdp/location.json --steps 250 --budget 300000 --output runs/stan
```

BridgeStan may download its matching toolchain on first use. To use an existing installation, point `BRIDGESTAN` to the extracted BridgeStan source directory. The adapter passes `BRIDGESTAN_AD_HESSIAN=true` when compiling. Supply a compiled `*_model.so` instead of a source file to reuse it. Rebuild stale libraries if the data declarations, model or compiler flags change. The adapter checks for exact automatic differentiation Hessian actions to avoid charging finite differences as one action.

Both examples use a standard normal prior and a unit-noise observation for each of two locations. The exact posterior means are 1 and −0.5 and standard deviations are 1/√2. Only the tests use these answers.

## Your model

```python
from agentic_vi.workflow import Config, Gates, checkpoint_cost, run, torch_target

# Replace this import with a function that closes over your observed data.
from examples.pdp.location import log_density

model = torch_target(log_density, dimension=2, name="location-data-v1")
config = Config(steps=250, lr=0.03, batch=64)
cost = checkpoint_cost(model, config)
result = run(model, config=config, budget=4 * cost, output="runs/analysis",
             gates=Gates(), seed=1, max_actions=2)
print(result["outcome"], result["stop_reason"], result["fit"])
```

- **Torch.** Supply a differentiable, deterministic log joint including prior and any transformation Jacobians. It receives a CPU float64 tensor of shape (batch, dimension) and returns (batch,). Points must be independent across rows. For a single vector to scalar function use `batched=False` or `--single` with a vmap-compatible callable. Use full data and disable dropout. A prediction-only neural network needs a log joint wrapper. Choose a target name that identifies the model and data version.
- **Stan.** Replace the model definition with `from agentic_vi.workflow import stan_target` and `model = stan_target("model.stan", "data.json", name="my-model-v1")`. A data mapping or a constructed BridgeStan model also works. The adapter uses unconstrained coordinates with Jacobians and omits additive constants. Compare ELBO differences only for consistent density conventions. Returned locations and standard deviations are on this unconstrained scale. Transform draws with the model's parameter constraints before interpreting them.
- **Reparameterization.** Pass `alternative=other_target` in Python to make a second representation available for geometry or dependence warnings. You must establish that both representations describe the same posterior, including Jacobians. Use distinct names, the same backend and dimension. Numerical initial values are paired, which need not give the same scientific initialization. The returned fit identifies its active target.
- **Initial values.** Optional `center` and positive `scale` accept scalars or vectors. Means start at center plus scale times independent standard normal noise. Log standard deviations start at log scale plus normal noise with standard deviation 0.25. Separate deterministic streams drive initialization, training and each diagnostic.

## What happens at a checkpoint

1. Fit by constant-rate Adam using a pathwise estimate of the reverse-KL objective, maximizing the ELBO with analytic entropy. Gradients are unbiased under the usual differentiation and integrability conditions inside the log-scale bounds. Clipping to [-12, 8] changes the effective objective at the boundary. Flag clamped endpoints. Training gradients can have high variance.
2. Split the final half of the stored iterates into equal early and late blocks. For each mean and log scale use the larger rank-normalized and folded split R-hat. Within-run ranks use two blocks. Pooled ranks are recomputed over all retained blocks. Quantiles, coordinate values and degeneracy flags are preserved. A pooled warning can reflect distinct stable solutions. The workflow never treats this alone as proof of divergence or multimodality.
3. Check independent gradients at the endpoint and a two-point ELBO change using fresh draws at the midpoint and endpoint. This is a noisy check of movement. A single spike does not establish divergence. Retain the completed trajectories and measurements even after exclusion.
4. Calculate screened medians only over stable runs. With at least two eligible fits, report all eligible symmetric KL distances per dimension and recomputed pooled R-hat. The other three axes measure scaled off-diagonal curvature, importance weight quality and curvature variation. Raw unscreened measurements remain in diagnostics.json.
5. The fixed policy tries a continuation for unfinished training or replays the starts at half the rate for large residuals or a falling ELBO. Continuation preserves Adam moments, update number and training RNG. Under stable disagreement, the policy tests shared training noise across different starts, repeating with a second stream if affordable. These controls cannot establish independent agreement and never produce an accepted fit.
6. For stable fits with poor weights it can refit with independent Student t coordinates, six degrees of freedom, standardized to unit variance. Scale is the marginal standard deviation. Symmetric KL for Gaussian pairs is analytic. Student pairs use 64- and 128-node Gauss–Jacobi quadrature and flag inconsistent estimates. These computations use no target evaluations. Changing the family may worsen a fit. Recheck all axes.
7. For selection, the controller conservatively requires all four independent starts and no outstanding profile flags. It returns the fit with the smallest summed symmetric KL to the others, with ties broken by run order. Otherwise it continues within limits or abstains. Each action can be tried once except the two shared-noise controls. The reported directional check is descriptive and never replaces the criteria for acceptance.

### Example screening tolerances

Use `Gates(...)` or `--gates path.json` for overrides. For example, `{"within": 1.15, "drift": 0.12}`. Freeze settings before evaluating new targets.

| Quantity | Default warning |
|---|---|
| Maximum within-run R-hat | Above 1.20 |
| Maximum absolute late drift | Above 0.20 for standardized means or log scales |
| Standardized gradient RMS | Above both 0.15 and twice the RMS standard error |
| Absolute ELBO change | Above both 0.02 times dimension and twice the combined standard error |
| Maximum screened pooled R-hat or pair KL per dimension | Above 1.25 or 0.10 nats respectively |
| Tail coverage | Relative ESS below 0.10 or Pareto k above min(0.7, 1 − 1/log10(S)) |
| Dependence or geometry | Above 0.50 |

A nonfinite optimizer update counts as divergence. Backend errors and unavailable stability evidence count as unknown. Finite runs with stability warnings are provisionally unconverged. All three are excluded from approximation summaries. Flag a divergence as a reason to investigate initialization sensitivity. Missing tail or curvature diagnostics preclude acceptance. No threshold here is an MCMC convergence guarantee.

## Using an agent

The default needs no service, API key or network. A Python callback can connect a trusted agent to the executor via `policy=decide` or `--policy mymodule:decide`. This example illustrates the interface.

```python
def decide(context):
    options = context["actions"]
    if "extend" in options:
        return {"action": "extend", "reason": "Training may still be moving",
                "prediction": "Late drift and absolute ELBO change fall"}
    action = next(iter(options))
    return {"action": action, "reason": options[action]["hypothesis"],
            "prediction": options[action]["prediction"]}
```

The callback receives a copy of the diagnostic and decision history, tolerances, remaining budget and affordable choices with costs. It receives no model object or evaluator reference. It returns strings for action, reason and prediction. A malformed response, exception or disallowed action causes abstention. The executor records before/after evidence for custom predictions, without automatically judging arbitrary prose. A callback runs in the same process, so this interface is not a security sandbox. No external model is called by default.

## Accounting and records

A fresh four-start round costs at most `4 * (2 * steps * batch + 2 * G + 2 * S + c * J * R)` target units. The two S batches cover the midpoint and endpoint ELBOs. Torch uses c=3. BridgeStan uses c=4 because a gradient call and a Hessian-vector call both evaluate the density. A failed batch still consumes its reservation. Continuation charges only new updates plus fresh diagnostics. A replay charges the current full horizon. This differs from the original one-ELBO checkpoint in the research archive. Compilation, policy calls and wall time are outside the target ledger.

- `plan.json` records settings, revision and model metadata. Use `revision=` for a source snapshot outside Git.
- Each `round-*/` holds a pre-execution reservation, budget ledger and full diagnostic data, per-start compressed traces, and the decision made before any follow-up. Continuation trace files contain the additional segment including the shared boundary state.
- `report.json` and `report.md` record screening, decisions and observations. Total runtime and process peak resident memory are recorded in JSON. Outputs may contain sensitive model and parameter information.

For the focused tests run `python -m unittest discover -s tests -p test_workflow.py -v`. To include the native comparison, set `PDP_STAN_LIBRARY` to the compiled location_model.so. The tests force some policy branches with synthetic settings that should not be used for inference.
