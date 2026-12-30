# Task 007 execution and audit

Protocol approved by PR #11 (merge 5ece3c474359b4751beaf356dad7bba4f721a1fd). Both pinned Stan models passed exact-AD derivative, transform and CP/NCP Jacobian/gradient identity checks (reviewed preflight). The runner verifies the exact preflight/data/model hashes, source hashes and frozen design before fitting. Prior Task 005/006 estimator and training sources are unchanged. In isolated Task 007 workers only, the budget schedule used by the historical checkpoint profile and journal recovery is extended to the approved four horizons.

The four arm processes each use single-threaded BLAS and have the same 1,800-second deadline. They can run concurrently to reduce elapsed calendar time (summed wall cap stays 7,200 s); concurrent per-arm wall times are descriptive rather than an isolated hardware benchmark. The four roots within an arm are advanced in deterministic order at each planned checkpoint. No retries, no reallocation, no reference posterior samples. At initialization and planned checkpoints, analytic means in the common scientific coordinates are recorded for descriptive interpretation, not initialization or decisions.

## Run

From the repository root, activate the original pinned Python environment (BridgeStan 2.6.2), ensure the reviewed built libraries and preflight are present and verify they match the stored hashes. Run the tests and archive their log. The freeze command requires a clean checkout and records exact file hashes, seeds, quotas, environment and source tree before fitting.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m research.task007.run --build /path/to/verified-build --bridge /path/to/bridgestan-2.6.2 --freeze /path/to/new-freeze.json --prepare-freeze --public-commit <published-equivalent-source-commit>
python -m research.task007.run --build /path/to/verified-build --bridge /path/to/bridgestan-2.6.2 --freeze /path/to/new-freeze.json --out /path/to/fresh-results
python -m research.task007.analyze --results /path/to/fresh-results --output /path/to/analysis
```

For a new machine, regenerate the engineering preflight with the approved script and verify the resulting models and checks before freezing a new execution; compiled binary hashes are machine-specific. Do not silently substitute the new preflight into this run.

Each root's start state, incremental 25-update chunks (`.npz`, including every post-update state, pre-update gradient and objective, optimizer moments and RNG state), and progress JSON are persisted atomically. An interrupted or failed batch is retained in the reservation journal and charged using the historical conservative recovery procedure; the last persisted chunk is evidence, not a resumption/retry instruction. Profiles are emitted at the four planned horizons. Only complete four-root five-axis profiles are plotted; the CSV and per-fit ledger retain all planned rows and missing axes.

`analyze --snapshot` permits explicitly provisional, separate-output inspection during a running study; only a terminal index authorizes the final analysis. No external posterior reference evaluation is performed.
