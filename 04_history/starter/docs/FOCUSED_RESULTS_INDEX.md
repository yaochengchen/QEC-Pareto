# Focused results index — starter package

## Read first

- [Project onboarding](PROJECT_ONBOARDING_DIALOGUE.md)
- [English manuscript PDF](PAPER1_FOCUSED_DRAFT_EN.pdf)
- [Editable English LaTeX](PAPER1_FOCUSED_DRAFT_EN.tex)
- [Package README](../README.md)

## Main results

- `results/focused/analysis.json`: concise pool and front summary.
- `results/focused/main_table.md`: principal workflow table.
- `results/focused/fronts.json`: empirical fronts for the two separately reported pools.
- `results/focused/decision_rules.json`: fixed-preference and weight-scan selections.
- `results/focused/threshold_staircases.csv`: threshold-to-minimum-known-cost decisions.
- `results/focused/representatives.json` and `representative_certificates.json`: deterministic representative codes and certificates.
- `results/focused/flow_summary.csv` and `paired_differences.json`: exploratory 30-seed workflow summaries.

## Figures and code

- `figures/focused_fronts.*`: empirical fronts and deterministic representatives.
- `figures/focused_decisions.*`: weight and reliability-threshold decisions.
- `figures/focused_flow_validation.*`: feasibility and paired-HV comparisons.
- `src/qecpareto/`: evaluation, exact analysis, Pareto, and decision utilities.
- `configs/focused_analysis.json`: frozen focused-analysis configuration.
- `tests/`: 56 included unit tests.

The 270 compact `*.json.gz` run summaries are retained. The 270 much larger `*_trace.csv.gz` files are intentionally omitted from this starter package, so full trace validation requires the separate complete archive.
