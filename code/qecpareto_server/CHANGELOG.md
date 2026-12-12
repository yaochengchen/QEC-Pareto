# qecpareto_server changelog

## v0.3.6 (2026-10-16)
summarize_grid.py and certify_fronts.py: the pooled-front and bracket-dominance filters were O(N^2) in pure
Python (hours for the ~15k-code n=40 pools of the 80k runs); replaced by O(N log N) sort-and-scan filters,
checked against brute force. collect_night.sh now prints progress. No change to search code or results.

## v0.3.5 (2026-10-16)
run_grid.py reads `decoder_p` from the protocol. Overnight sensitivity protocols replace the week-3 ones:
night_A (n=40, 80k, 3 signals, 30 seeds), night_B (lambda 0.3 / 3), night_C (p = 0.001 / 0.03); `run_night.sh`,
`collect_night.sh`.

## v0.3.4 (2026-10-16, superseded)
Week-3 sensitivity protocols: `week3_lambda03.yaml`, `week3_lambda3.yaml` (penalty weight 0.3 / 3,
n=20,30 k=2, 3 signals, 10 seeds) and `week3_longbudget.yaml` (n=40, 80k queries, decoder-aware vs
Perlin, 10 seeds); `run_week3.sh`, `collect_week3.sh`. No code change.

## v0.3.3 (2026-10-16)
Frozen main protocol `configs/signal_ablation_protocol.yaml` (decided from phase A: init uniform;
budget 20k at n=20/30, 40k at n=40, 5k at n=14; all 8 cells; 5 arms; 30 seeds; 1200 runs) and
`run_main.sh`. Draft protocol removed. No change to search or analysis code.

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
