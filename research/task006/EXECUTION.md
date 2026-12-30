# Task 006 reproducibility

Approved revised protocol: [PROTOCOL.md](PROTOCOL.md), merged in PR #9. Preserve Task 005. The inference runner uses the original Task 005 Trajectory and checkpoint_profile functions and the original VDP estimators; it adds initial independent ELBOs, two fixed learning rates, a scoped reservation journal, process timeout and per-fit failure ledger. No evaluator draws are opened during inference.

From the frozen inference source checkout, use the Task 005 environment (Python 3.12, BridgeStan 2.6.2, exact AD HVP build flags, posteriorDB release 1.0.0). Run the unit suite and preflight; the latter records optional reference status and checks exact dimensions, transforms and directional derivatives. Freeze the source, seed/arm settings, preflight hash and environment prior to the first fit. All calls are charged in TEU; a process interrupted inside a batch reserves the entire batch conservatively and preserves the last completed raw state, with native call count for that batch unknown. The persisted trajectory cadence is 25 updates (plus both planned endpoints), without extra target evaluations.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m research.task006.preflight --pdb /path/to/posteriordb --bridgestan /path/to/bridgestan-2.6.2 --work /path/to/new-build
# Create freeze.json with the inspected preflight SHA-256, exact source commit,
# main_limit=5324800 and wall_seconds_per_arm=300, and archive before fitting.
python -m research.task006.run --build /path/to/new-build --bridgestan /path/to/bridgestan-2.6.2 --freeze freeze.json --out /path/to/new-results
python -m research.task006.analyze --pdb /path/to/posteriordb --bridgestan /path/to/bridgestan-2.6.2 --build /path/to/new-build --results /path/to/new-results
```

Per-arm output directories contain independent initial ELBO/SE and RNG seed, full saved per-seed trajectories and RNG/optimizer states at planned checkpoints, diagnostic records, reservation journal and worker log. The 25-update progress file is overwritten atomically; it is retained for interruption recovery, not used to retry. The independent evaluator uses the same reference transform and marginal Wasserstein/S.D. metric as Task 005. Reference-free targets have no accuracy comparison. The raw failure ledger contains all 80 planned rows whether or not a fit completed, and the profiles table contains all 20 planned profiles. Complete-only figures have identical prior display transforms and exclude only noneligible profiles.
