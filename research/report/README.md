# Agentic and Automated Black-Box Variational Inference

*Towards a Diagnostic-Driven, Budget-Constrained Bayesian Workflow*

Current version **0.1.7 (31 December 2026)** covers Tasks 001–003, Task 007 and the exploratory Radon follow-up. It retains the five PDP axes and proposes a within-run split R-hat check alongside the existing pooled diagnostic, limiting approximation statistics to stable runs while counting every attempted start for reliability. These proposed rules have yet to be validated. New probe and checkpoint outputs include per-run split R-hat. The archived tables still use pooled R-hat and all original starts.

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
