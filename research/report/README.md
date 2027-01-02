# Agentic and Automated Black-Box Variational Inference

*Towards a Diagnostic-Driven, Budget-Constrained Bayesian Workflow*

Current version **0.1.9 (2 January 2027)** covers Tasks 001–003, Task 007 and the exploratory Radon follow-up. Page 8 illustrates a decision on Radon and proposes a matched comparison of a fixed policy, an ELBO-only agent and a full-PDP agent. See the [study design](../agent-policy-study.md). These proposed rules have yet to be validated. New probe and checkpoint outputs include per-run split R-hat. The original results tables label the pooled maximum explicitly and retain every start.

Appendix C reports within-run maxima and pooled coordinate summaries from 44 archived Gaussian and Eight Schools trajectories. The [full table](evidence/rhat.csv) gives the median, 95th percentile and maximum over variational coordinates for each run and each four-run pool. Regenerate it from the repository root with `python -m research.report.rhat_summary` in the project environment. The script verifies trajectory chunk hashes and compares every pooled coordinate with the archived values. The Radon 0.005 summary provides only the pooled maximum.

The Radon tables on page 7 use [matched profiles](evidence/radon/matched_profiles.csv), the [per-seed ledger](evidence/radon/failure_ledger.csv) and [pairwise distances](evidence/radon/pairs.csv). The ledger covers the 0.005 follow-up. The distances are the per-dimension values from the two final 10,000-update profiles for that step size. Missing Pareto estimates remain blank. A completed fit does not imply convergence.

The authoritative editable report is [agentic_vi_report.tex](agentic_vi_report.tex). It is self-contained, including the TikZ radar chart, and needs no external figure files. Compile it with a standard TeX Live or MacTeX installation:

```sh
cd research/report
latexmk -pdf agentic_vi_report.tex
```

Alternatively, run `pdflatex agentic_vi_report.tex` twice. The revised source was compiled successfully to a ten-page PDF. The compiled PDF is a derived artifact; source is tracked here.

For additional references and their relevance to the research roadmap, see [literature notes](REFERENCES.md).

## Maintenance

- Update the version, date, and scope when reviewed research milestones are added.
- Keep mathematical definitions, data provenance, computational accounting, experimental findings, and limitations together.
- Preserve the frozen protocols and original task reports; do not replace raw evidence with the summary.
- The radar chart is descriptive and uses axis-specific visual scales, not calibrated difficulty scores. Its data come from Task 003's archived per-fit results.
- Record future revisions as separate commits for human review. No new experiments are authorized by editing this report.

[Task 001](../task001/REPORT.md) · [Task 002](../task002/REPORT.md) · [Task 003](../task003/REPORT.md) · [PDP specification](../../PDP.md)
