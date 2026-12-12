# Week-1 changes to `qecpareto` (2026-10-15)

Base: `QEC_Pareto_Paper1_Collaborator_Starter_20261014`. All 56 original tests still pass; 11 new tests added (67 total).

## New modules

### `components.py` — basis-invariant component constraint
`components(code)` returns the finest coordinate decomposition of a CSS code: the connected components of the union of the fundamental-circuit graphs of RREF(H_X) and RREF(H_Z) (matroid components; Oxley Prop. 4.3.2). Unlike the Tanner graph of one generator matrix, this does not depend on the chosen generators (tested: a direct sum rewritten with mixed generators has a connected Tanner graph but identical components). Each component reports `n_c, r_X,c, r_Z,c, k_c`. `trivial_component_count(code)` counts components with `k_c = 0` (frozen qubits, Bell-type pairs, any stabilizer-state factor). Verified against exhaustive set-partition search on n ≤ 8 codes.

### `failure.py` — truncated DML failure with certified remainder
`truncated_failure(code, W=4, p_num=1, p_den=100)` applies the degenerate-ML rule to all error patterns of weight ≤ W (C(n,W) patterns, no 2^n enumeration) using exact integer masses a^w (b−a)^(W−w), so coset decisions do not depend on floating-point order; exact ties are broken toward the smaller coset representative and counted. Returns per-sector and block `F_w` (number of weight-w errors decoded wrongly), `p_hat`, and the deterministic bracket

    p_hat ≤ P_D ≤ p_hat + tail_W,   tail_W = Pr[weight > W].

With W = n the lower bound equals the exact rational DML failure of `exact.py` to 1e-13 (tested on Steane and random n = 10 codes); brackets hold and shrink monotonically in W (tested at n = 12). Cost at n = 40, W = 4: 65 ms per block.

### Fast exact `minimum_weight_basis` (`gf2.py`)
Same greedy matroid algorithm, same candidate order (weight, value), but ordered with `np.lexsort` and visited only until the rank is reached. Bit-identical to the previous implementation on 300 random subgroups (n ≤ 20); 10 ms at rank 19 instead of 0.6 s. `span_array` limit raised to 2^26.

## Changed modules

- `code.py`: n ≤ 64 (rows are 64-bit integers); exact dimensions are guarded in `Evaluator` instead.
- `evaluate.py`: new `protection_mode="truncated"` (and `truncation_weight`, default 4) sets `f_protect` from `p_hat` with the same normalisation as the `decoded` mode; `Metrics` gains `trivial_components`, `f_coeff`, `p_hat`, `p_hat_upper`, `tail` (defaulted, so old results still deserialise). Enumeration guard is now `max(n−r_X, n−r_Z, r_X, r_Z) ≤ 26`. Full exact evaluation (spectrum, B_*, P̂_4, components) at n = 40, k = 2: 0.14 s.
- `search.py`: `violation()` adds the number of zero-logical components (`logical_components=True` default; metrics without the field are unaffected, so legacy code paths and tests are unchanged). New method `signal_sa` with `signal ∈ {truncated, distance, perlin}`: one decomposition-SA kernel, objectives (R, f_check) over the same 9 preference weights, same constraint penalty `penalty_weight · violation` for every signal. `reliability_signal()` maps −d and the Perlin (d, m) energy to [0, 1] with the same step 1/(n−1) per unit of d. Trace rows gain `p_hat, F2, F3, trivial_components`; summaries record `signal, penalty_weight, logical_components, truncation_weight`.

## Scripts

- `scripts/run_signal_pilot.py` — pilot of the ablation (n = 10, 12, 14; k = 2; 30 confirmatory seeds; budget 5000; arms: three `signal_sa` signals plus the legacy single-objective `distance_sa` and `perlin_sa`).
- `scripts/analyze_signal_pilot.py` — per-cell HV, feasibility, conditional min-B_* at p_hat ≤ 0.008, paired sign-flip tests with Holm correction, pooled certified fronts, figure.
- `scripts/validate_truncated.py` — P̂_4 and its bracket against the exact 2^n DML decoder on the pilot pool plus n = 16, 20 codes; discordant-pair counts for P̂_4 and for F_2 alone; figure.
- `scripts/smoke_large_n.py` — single-seed `signal_sa` runs at n = 30 / 40.

## Results in this package

- `results/pilot_signal_ablation/` — 450 run summaries, `pilot_summary.md`, `pilot_analysis.json`, `pilot_fronts.*`.
- `results/validation_truncated/` — `validation_W4.json`, `validation_W4.*` figure.
- `results/week1_smoke/` — n = 30 and n = 40 single runs (budget 3000).

## Anchor
[[20,4,4]] (Perlin et al. App. F.1): d = 4, m = 10, B_* = 112 (RREF row-weight sum 124), no trivial components, F = (0, 0, 30, 2120, 9578), P̂_4 = 4.3674e−3 ≤ P_D = 4.3700e−3 ≤ 4.3701e−3.
