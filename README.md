# QEC-Pareto

Research materials for **Gauge-Free Pareto Design and Bound-Certified Selection of Quantum CSS Codes** by Jiapei Zhuang, Xingyao Wu and Yaocheng Chen.

[Read the manuscript](manuscript/main.pdf) · [Numerical tables](artifacts/tables/) · [Figure previews](artifacts/figures/) · [Selection results](artifacts/analysis/overview.csv)

The v35 study compares CSS codes under a finite check-weight budget. The noisy-syndrome analysis selects a code and a redundancy level from a finite evaluated set. Each observed cost in each cell receives one vote. These budgets are correlated decisions. They are not independent trials.

## Reproduce the analyses

Use a fresh Python 3.11–3.13 environment. Run from the repository root. Dependency installation needs access to a package index. The analyses use local data.

```sh
python -m pip install -r requirements.txt
python reproduce.py --verify
python reproduce.py
python reproduce.py --figures --trace
```

The first run with `--verify` checks the release against SHA256SUMS. The default run computes the statistics from stored CPU summaries, certified menus and GPU evaluations and exports numeric CSVs to `build/analysis/` and `build/tables/`. The last command repeats these steps, traces retained candidates back to compressed CPU runs, and redraws the five manuscript figures in a temporary working copy. It saves PDF and PNG files in `build/figures/`. No GPU is required for this analysis workflow. The experiments themselves have separate dependencies and resource requirements.

## Contents

| Path | Contents |
| --- | --- |
| [manuscript](manuscript/) | v35 PDF, LaTeX, references.tex, unchanged Quantum class and five figure PDFs. Compile main.tex twice with pdfLaTeX from this directory. |
| [artifacts/analysis](artifacts/analysis/) | Main and sensitivity statistics, per-budget decisions, seed checks, thresholds and source provenance. |
| [artifacts/tables](artifacts/tables/) | Tables 1–8 as numeric CSV files plus the original tabular environments extracted from main.tex. Table 1 has separate rows for each k. |
| [artifacts/figures](artifacts/figures/) | PNG renderings of the five manuscript PDFs. |
| [analysis](analysis/) | Paired tests, menu tracing, measurement-noise analysis, shortlist and uniqueness checks, and table generation. Files in original/ retain the old archive paths and are provided for provenance only. |
| [02_raw/cpu](02_raw/cpu/) | 2,208 original compressed runs, comprising 1,200 main, 108 tuning and 900 sensitivity runs. CPU_STATUS.json maps portable filenames to original names and hashes. |
| [02_raw/early](02_raw/early/) | 722 early pilot, comparison, confirmatory and smoke runs. |
| [measurement_noise/results_gpu_ds](measurement_noise/results_gpu_ds/) | Eight original JSONL shards with 6,184 records, including 5,644 S3 evaluations used for joint selection. |
| [results](results/) | Campaign summaries, protocols, validation data, certified fronts, and diagnostic plots. |
| [03_versions](03_versions/) | Archived CPU v0.3.2 through v0.3.6 and GPU v1 through v5 source snapshots. |
| [04_history](04_history/) | Early source, analyses, historical plotting scripts, figures and tables. Some historical scripts expect the original archive layout. |
| [code/qecpareto_server](code/qecpareto_server/) | Latest archived CPU code, tests, configurations, run and collection scripts. |
| [measurement_noise](measurement_noise/) | GPU implementation, input menus, run scripts and original analysis. |
| [paper](paper/) | Historical figure and sensitivity code, representative codes and pooled menus. |

### Figure and table sources

- Figures 1, 4 and 5 use [make_v33_figures.py](output/manuscript_v33_revised/make_v33_figures.py). Figures 2 and 3 use [make_fig2.py](docs/rewrite_v2_figures/fig2/make_fig2.py) and [make_fig3.py](docs/rewrite_v2_figures/fig3/make_fig3.py). The filenames reflect the original plotting version. All five figure PDFs were retained in v35. Font and PDF metadata can vary across installations.
- Tables 1–4 use the search budgets, certified fronts, threshold decisions and paired tests. Tables 5–6 use the original and shortlist comparisons. Table 7 uses the five sensitivity summaries and reports unadjusted p-values. Table 8 uses average ranks for ties. The original figure script retains its historical plotting constants. Use the table CSVs for numerical work.
- The shortlist and seed-removal checks are post hoc analyses. The unique-optimum test is restricted to feasible evaluated pairs. A failure to separate intervals leaves the ordering unresolved.

### Original runs and limitations

Use the [v0.3.3 main-search snapshot](03_versions/cpu/v0.3.3/) and [v0.3.5 sensitivity snapshot](03_versions/cpu/v0.3.5/) for the corresponding CPU runs. Consult the bundled README_SERVER.md and protocol files in those directories. GPU jobs use the [v5 code](measurement_noise/code/) and require a suitable CUDA environment. Run original experiments in a separate copy to protect the stored outputs.

The independent v0.3.1 tuning source snapshot was unavailable. All 108 tuning results and their summaries are included. No later snapshot is presented as the exact tuning code. The CPU transfer tar and redundant archive containers are omitted. The individual compressed data files are preserved. The current manuscript uses references.tex directly.


## License

- **Code** (all source files, including `*.py`, `*.sh`, `*.cmd`, CUDA sources and configuration scripts): [MIT License](LICENSE).
- **Data, figures, tables and manuscript text** (including `02_raw/`, `results/`, `measurement_noise/results_gpu_ds/`, `artifacts/` and the figure, CSV, JSON/JSONL and PDF files elsewhere in the repository): [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE-CC-BY-4.0).
- The Quantum journal LaTeX class in `manuscript/` retains its own license notice.

Copyright (c) 2026 Jiapei Zhuang, Xingyao Wu, Yaocheng Chen. When reusing the data or figures, please cite the accompanying paper.
