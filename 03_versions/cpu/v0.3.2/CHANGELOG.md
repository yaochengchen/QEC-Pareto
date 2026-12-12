# qecpareto_server changelog

## v0.3.2 (2026-10-16)
- certify_fronts.py: exact pre-filter on the search-time W=4 brackets (drops codes that cannot be on
  the certified front), parallel re-scoring (--workers, default cpu/4 capped at 32). n=40 cells now take
  minutes instead of hours. collect.sh passes the worker count (2nd argument, default 24).
- summarize_grid.py: initialisation labels normalised to walk:n / walk:2n (the figure step crashed on
  the raw walk lengths); line-style lookup robust to any number of inits. No change to search code.

## v0.3.1 (2026-10-15)
Shell scripts no longer activate a venv (use the active conda env); README updated accordingly. No code change.

## v0.3.0 (2026-10-15)
First server package. Based on the 2026-10-14 starter package plus the week-1 changes
(docs/CHANGES_WEEK1.md): components.py, failure.py, fast exact B_*, truncated evaluator mode,
signal_sa, sparse walk initialisation, run_grid / summarize_grid / certify_fronts scripts,
phase-A protocol, draft main protocol. 67 tests.
