# QEC Pareto Paper 1 — starter package

This compact package is only intended to provide an initial overview of the project. No review, implementation, or other action is expected from the recipient at this stage.

## Suggested reading order

1. `docs/PROJECT_ONBOARDING_DIALOGUE.md` — project background and terminology.
2. `docs/PAPER1_FOCUSED_DRAFT_EN.pdf` — current focused manuscript.
3. `docs/FOCUSED_RESULTS_INDEX.md` — a short guide to the included results and code.
4. `docs/PAPER1_FOCUSED_DRAFT_EN.tex` — editable manuscript source, if useful.

## Project in one paragraph

The project studies constrained CSS quantum-code design with two separate objectives: decoder-defined logical block failure probability `P_D` and a basis-invariant pure-type check-participation cost `B_*`. The main contribution is the formulation and post-hoc use of empirical Pareto sets, rather than a new solver or a claim of globally optimal or newly discovered codes. Under the fixed small-instance setting, the recoverable pools have 1, 2, and 8 empirical front points at `n=10,12,14`; workflow comparisons remain exploratory and have no universal winner.

## What is included

- The onboarding document and English manuscript in PDF and LaTeX.
- The three main figures and focused machine-readable results.
- Source code, frozen configuration, and 56 tests.
- The 270 compact run summaries used to recover final archives.

## Deliberate limitation of this starter package

The 270 per-query trace files are intentionally omitted. They account for almost all of the full package size and are mainly useful for detailed budget, query-continuity, and archive auditing. Consequently, this starter package is suitable for reading the paper, inspecting final results, and understanding the code, but `scripts/analyze_focused.py` will not complete its full trace-validation pass here. The unchanged `results/focused/source_inventory.json` still records the omitted trace paths and original hashes for provenance. The complete trace-bearing archive can be shared later if needed.

## Optional local setup

No setup is required for reading. To run the included unit tests on Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-tested.txt
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

`FILE_MANIFEST_SHA256.txt` authenticates every other file in the package.
