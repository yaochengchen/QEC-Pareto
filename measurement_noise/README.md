# measurement_noise — Section 6 of the paper (one-round data–syndrome noise on GPUs)

- `code/gpu_ds_overnight.py` — truncated degenerate-ML failure under one noisy syndrome round (data error p, measurement error q),
  with the same certified bracket as the code-capacity objective; q = 0 reduces exactly to Paper 1's P̂_W (validated on all 477
  front codes to 3e-13). One process per GPU (`run.sh`), resumable, self-tests on start. Needs numpy + torch/CUDA.
  Input: `certified_fronts.json` of the main run (copy it next to the script, or point the script at `../../results/main_signal_ablation/`).
- `code/summarize.py` — merges the shard files into `results_gpu_ds/summary.md`.
- `results_gpu_ds/results_shard*.jsonl` — all 6184 evaluations (stage S3cc validation, S3 front codes × t ∈ {0,1,2,4,8,r} × q ∈ {0.01, 0.005}, W = 6;
  S2 bivariate-bicycle codes [[72,12,6]], [[90,8,10]], [[108,8,10]] at W = 4, 5; S1 timing). One JSON object per line with
  p_hat, upper, F_X, F_Z, cost (measured weight), B_*, cc_p_lower, ...
- `analysis/regret.py` — the analysis behind Section 6 / Figure 5: ranking survival, front thinning, budget-allocation regret.
  `python regret.py ../results_gpu_ds .` rewrites `measurement_noise_summary.md`, `measurement_noise.json`, `fig_measurement_noise.*`
  (the paper's `figures/fig5_measurement_noise.pdf` is this figure).
