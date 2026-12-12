# Paper 1 front codes under one round of measurement noise (p = 0.01)

| cell | q | codes | Spearman t=0 | survive t=0 | dropped loss med/max | cc-choice regret t=0 med/max | joint-vs-cc regret med / frac>1.5 / max | Spearman t=r | best code cc rank | best P_ds(t=r) / median |
|---|---|---|---|---|---|---|---|---|---|---|
| n14_k2 | 0.01 | 13 | 0.91 | 6/13 | 1.06/1.07 | 1.00/1.07 | 2.01 / 0.62 / 3.4 | 0.63 | 3 | 7.2e-03 / 1.7e-02 |
| n14_k2 | 0.005 | 13 | 0.91 | 6/13 | 1.05/1.06 | 1.00/1.06 | 1.74 / 0.62 / 2.5 | 0.65 | 3 | 6.3e-03 / 1.1e-02 |
| n14_k4 | 0.01 | 4 | 1.00 | 4/4 | 1.00/1.00 | 1.00/1.00 | 1.02 / 0.16 / 1.7 | 0.40 | 3 | 1.3e-02 / 1.8e-02 |
| n14_k4 | 0.005 | 4 | 1.00 | 4/4 | 1.00/1.00 | 1.00/1.00 | 1.01 / 0.11 / 1.5 | 0.40 | 3 | 1.3e-02 / 1.5e-02 |
| n20_k2 | 0.01 | 36 | 0.95 | 13/36 | 1.06/1.18 | 1.04/1.18 | 1.61 / 0.60 / 9.0 | 0.89 | 2 | 3.6e-03 / 3.7e-02 |
| n20_k2 | 0.005 | 36 | 0.95 | 14/36 | 1.06/1.18 | 1.04/1.18 | 1.61 / 0.52 / 8.8 | 0.90 | 2 | 2.1e-03 / 2.0e-02 |
| n20_k4 | 0.01 | 40 | 0.97 | 24/40 | 1.06/1.50 | 1.00/1.50 | 1.39 / 0.38 / 3.2 | 0.81 | 3 | 8.9e-03 / 5.2e-02 |
| n20_k4 | 0.005 | 40 | 0.97 | 25/40 | 1.06/1.47 | 1.00/1.47 | 1.27 / 0.26 / 2.7 | 0.83 | 3 | 7.5e-03 / 3.1e-02 |
| n30_k2 | 0.01 | 61 | 0.97 | 22/61 | 1.14/1.46 | 1.04/1.46 | 1.58 / 0.55 / 11.8 | 0.91 | 3 | 2.2e-03 / 6.0e-02 |
| n30_k2 | 0.005 | 61 | 0.97 | 23/61 | 1.15/1.49 | 1.04/1.49 | 1.64 / 0.56 / 12.5 | 0.93 | 3 | 9.8e-04 / 3.1e-02 |
| n30_k4 | 0.01 | 76 | 0.96 | 24/76 | 1.13/1.70 | 1.05/1.70 | 1.59 / 0.56 / 12.1 | 0.89 | 7 | 2.8e-03 / 3.3e-02 |
| n30_k4 | 0.005 | 76 | 0.96 | 23/76 | 1.13/1.74 | 1.05/1.74 | 1.63 / 0.56 / 9.6 | 0.90 | 7 | 1.8e-03 / 1.7e-02 |
| n40_k2 | 0.01 | 117 | 0.97 | 39/117 | 1.12/1.93 | 1.05/1.93 | 1.64 / 0.55 / 20.4 | 0.93 | 3 | 1.3e-03 / 6.1e-02 |
| n40_k2 | 0.005 | 117 | 0.97 | 39/117 | 1.12/2.06 | 1.05/2.06 | 1.70 / 0.55 / 26.1 | 0.93 | 3 | 4.4e-04 / 3.1e-02 |
| n40_k4 | 0.01 | 130 | 0.98 | 31/130 | 1.11/2.13 | 1.07/2.13 | 1.62 / 0.54 / 49.3 | 0.93 | 9 | 7.2e-04 / 6.5e-02 |
| n40_k4 | 0.005 | 130 | 0.98 | 33/130 | 1.12/2.27 | 1.07/2.27 | 1.71 / 0.61 / 51.1 | 0.94 | 9 | 3.4e-04 / 3.3e-02 |

Columns: Spearman rank correlation between code-capacity P_D and P_ds; number of code-capacity front points that remain non-dominated in (B_*, P_ds) with the basis only; for dropped points, P_ds relative to the best cheaper point (median/max); regret of choosing the code by code capacity at each cost budget, basis only; regret of choosing the code by code capacity and then the best redundancy that fits, against the joint optimum over (code, t), per budget (median, fraction of budgets above 1.5, max); full redundancy t = r: Spearman, code-capacity rank of the best code, best and median P_ds.
