# Task 007: Minnesota Radon shared-prefix PDP results

Completed 30 December 2026. All 16 trajectories and all 64 planned fit endpoints completed at 250, 1,000, 5,000 and 10,000 Adam updates. 16 profile files are present; 15 have all five axes. No MCMC reference draws are available for this exact target pair, so posterior accuracy has not been evaluated. The exact-AD BridgeStan preflight established the paired target density/gradient mapping. CPU float64, 64 samples per update, four roots per arm. See `PROTOCOL.md` and `CONTINUATION.md` for the frozen design and owner-approved recovery amendment.

## Final checkpoint, raw axes

All quantities are diagnostic estimates from the MFVI probes or optimization traces. Median ELBO and raw importance ESS over four seeds; max optimizer R-hat, median dependence, Pareto k and geometry, max pairwise symmetric KL / dimension (90). No imputation for an undefined estimate.

| Parameterization | Adam lr | Optimizer R-hat | Dependence | Pareto k | Geometry | Pair KL/d | Median ELBO | Median raw ESS / 1024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CP | 0.001 | 4.425 | 0.137 | 7.781 | 0.563 | 15.899 | -1161.743 | 1.103 |
| NCP | 0.001 | 4.548 | 0.380 | 24.245 | 0.824 | 1.452 | -1581.882 | 1.956 |
| CP | 0.0001 | 4.548 | 0.178 | 34.197 | 0.788 | 1.784 | -8851.678 | 1.000 |
| NCP | 0.0001 | 4.548 | 0.514 | undefined | 0.918 | 1.479 | -24671.990 | 1.000 |

- Higher learning rate produced substantially better median ELBO in both representations and lower curvature dependence/geometry estimates. CP's median ELBO is higher at both learning rates. These are descriptive MFVI outcomes under the matched numeric initialization policy; there is no reference accuracy conclusion or universal parameterization recommendation.
- At 0.001, CP displays lower dependence, Pareto k and geometry but substantially worse cross-start agreement (max symmetrized KL/d), which increases across checkpoints. This cross-axis contrast is informative even when neither fit is adequate.
- Optimizer R-hat remains above 4.4 for every final profile. It is an optimizer trajectory statistic, not MCMC convergence or evidence of multimodality. All importance ESS values are very small relative to 1,024 samples (medians roughly 1–2); the fitted approximations are not reliable importance proposals.
- NCP / 0.0001 / root 2 has an undefined Pareto fit, raw ESS 1, and independent ELBO -16,259,425.927. That root's objective screening remains soft (no demonstrated one-SE improvement). No other final root has a non-improvement screening outcome. The NCP polygon at 10,000 and 0.0001 is intentionally omitted. A dimensionless monotone transform is used for spider display, not a calibrated severity or area score.

## Audit and preservation

Original main cap 20,627,456 TEU; exactly 4,992 additional TEU approved to account for 39 charged-but-unpersisted updates, resulting in **20,632,448 TEU**, the exact combined charged total. Each original reservation remains charged conservatively, including uncertainty about the physical native calls in the interrupted batch. All four original profiles at each of the first three horizons and all 4,658 original raw chunks were compared byte-for-byte with the continuation copies. The original journals are unchanged. The actual elapsed wall duration of the interrupted workers is unknown; the final checkpoint's elapsed column denotes continuation only. All 39 tests passed, including bit-for-bit restoration of a synthetic optimization trace. Each arm has its own archived detailed profiles, both quota journals, endpoint chunks, starts, and terminal ledger. The full 6,400 individual optimizer-update chunk files remain in the execution workspace, with their ordered hash digest recorded in the archive manifest; they are not duplicated in Git history.

## Outputs

- `evidence/profiles.csv`: all 16 planned profile rows, including missing axes.
- `evidence/failure_ledger.csv`: 64 fit rows. Every flagged metric and objective screening outcome is retained.
- `evidence/radon_pdp_adam_1e-3.svg`: all eight complete profiles, both parameterizations at four horizons.
- `evidence/radon_pdp_adam_1e-4.svg`: seven complete profiles, missing final NCP polygon expressly annotated.
- `evidence/audit.json`, `evidence/continuation-plan.json`, `evidence/continuation-tests.log`: computational cost, approval accounting, and tests.
- `evidence/endpoint_archive_manifest.json`: SHA-256 verified endpoint archives and original raw trace digests.

This is evidence for a diagnostic-guided research workflow, not evidence that an autonomous controller improves inference. A validated posterior reference and controller benchmark are separate future tasks.
