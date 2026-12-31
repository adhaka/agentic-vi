# Task 007: approved interruption-only continuation (30 December 2026)

The original shared-prefix execution was interrupted after completing all four 5,000-update profiles and one 10,000-update fit in each arm. At the first inspection after the interruption no workers were active; the precise cause is unknown. All original files and reservation journals are preserved. In each arm root 1 had an unfinished batch reservation; there were also completed-but-unpersisted updates after the last 25-update state chunk. Those reservations and completed calls remain charged, even though their optimizer-state changes were lost.

The project owner explicitly approved **exactly 4,992 additional target-evaluation units (TEU)** to replay the 39 lost updates and finish the planned 10,000-step fits. No other change to the original protocol, training/diagnostic parameters, root streams, or allocations is authorized. This is a documented departure from the no-retry clause of the original Task 007 protocol, not a silently extended original experiment. After restoring the saved Adam state, previously persisted steps and all completed profiles are reused verbatim. Replay uses exactly the same random stream. The original missing reservation's physical native calls are unknown; TEU accounting conservatively charges the complete reservation. The original 1,800-second arm wall cap was protected by allowing **840 seconds** for the continuation, after conservatively allowing 960 seconds for the initial execution (the source index was approximately 927 seconds old when no workers were observed). The original actual elapsed wall duration is not known exactly.

| Arm | Saved updates by roots 0–3 | Lost updates | Extra TEU | Amended ceiling |
|---|---|---:|---:|---:|
| CP 0.001 | 10000, 9250, 5000, 5000 | 1 | 128 | 5156992 |
| CP 0.0001 | 10000, 9600, 5000, 5000 | 14 | 1792 | 5158656 |
| NCP 0.001 | 10000, 9100, 5000, 5000 | 14 | 1792 | 5158656 |
| NCP 0.0001 | 10000, 8500, 5000, 5000 | 10 | 1280 | 5158144 |
| Total | | 39 | 4992 | 20632448 |

From the unchanged frozen-source checkout (original source commit `f78427ff74ecb215773de83845c429c2356557e1`, public equivalent `c3bd92987e4044fdfa50bc85989cc75640cdfbf8`), use its original pinned environment and verified build. The new recovery source belongs to a separate presentation/continuation checkout; use its absolute path below. The audit-only mode performs **no target calls**. It verifies all four original profiles' earlier endpoints, chunk continuity, starts, moments, RNG state, exact original freeze, and the sum of the allowed per-scope remaining quotas plus the interruption charges.

```
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD"
python /path/to/continuation/checkout/research/task007/resume.py --original /path/to/original-results --out /path/to/new-continuation-results --build /path/to/verified-build --bridge /path/to/bridgestan-2.6.2 --freeze /path/to/original-freeze.json --audit-only
python /path/to/continuation/checkout/research/task007/resume.py --original /path/to/original-results --out /path/to/new-continuation-results --build /path/to/verified-build --bridge /path/to/bridgestan-2.6.2 --freeze /path/to/original-freeze.json --authorize-extra 4992
```

The first command validates the original evidence. The second copies the original evidence into a fresh output directory and stores the audit plan and independent continuation journals, without modifying original files. The combined ledger counts both executions. The recovery source passed a deterministic Gaussian fixture: 5,000 saved updates plus 50 recovered updates match all states, objectives, gradients, Adam moments and RNG state of the uninterrupted 5,050-step fit bit-for-bit. The same historical Adam method and PDP estimator are called in the real continuation. Analyze only after the terminal index is written; never use partial polygons or treat their areas as calibrated scores.
