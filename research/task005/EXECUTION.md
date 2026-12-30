# Task 005 execution notes (v1)

The experiment uses the five existing VDP components only. Fisher-score diagnostics, KSD and TADDAA are **not** included. Preserve all failed targets and seed trajectories; do not tune model-specific settings. The implementation uses native BridgeStan 2.6.2 with stanc3 v2.36.0, GNU C++ 14.2, `BRIDGESTAN_AD_HESSIAN=true O=1 -j1` (default finite-difference HVP is forbidden). Separate value+gradient and value+HVP calls are reserved and charged at 4 TEU. The original source, model/data/reference hashes, native library hash and preflight ledger identify the execution. The initial BridgeStan dependencies and first C++ compilation can take several minutes. Frozen protocol is [PROTOCOL.md](PROTOCOL.md).

From the repository root, an environment with Python 3.12, CPU Torch 2.6.0, the pinned `research/task002/requirements.txt`, and BridgeStan 2.6.2 is used. Download the BridgeStan **release source bundle**, not an empty source checkout, and obtain stanc3 v2.36.0. Clone posteriorDB tag 1.0.0 (commit `5f3bdb64799058fd76bcab0d3fb42f7f4b8f309a`). Set CPU threads to one.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m research.task005.preflight --pdb /path/to/posteriordb --bridgestan /path/to/bridgestan-2.6.2 --work /path/to/build
# Review preflight.json before the main study. Create freeze.json with exact
# source_commit, preflight_sha256, main_limit=5283840, and a declared wall_seconds.
python -m research.task005.run --build /path/to/build --bridgestan /path/to/bridgestan-2.6.2 --freeze freeze.json --out /path/to/new-results
python -m research.task005.evaluate --pdb /path/to/posteriordb --bridgestan /path/to/bridgestan-2.6.2 --build /path/to/build --results /path/to/new-results
python -m research.task005.analyze --results /path/to/new-results
```

Preflight evaluates fixed test points, checks central differences against exact AD for validation only, checks transforms and reference coordinate metadata (not reference values), and measures legal primitive calls. Exit gates are explicit. The runner persists optimizer moments and training RNG separately from diagnostic draws at both horizons. The checkpoint test checks exact agreement with the original probe on a controlled Gaussian. The evaluator accesses reference draws only after all available endpoints have been frozen. The full logical main budget is 5,283,840 TEU; failed batches still consume their reserved TEU. No replacement targets or reruns. Radar transforms are illustrative and omit missing axes.
