# gpu_ds overnight run

    unzip gpu_ds_overnight.zip -d gpu_ds && cd gpu_ds
    bash run.sh 0          # GPU id; runs in the background, log in run.log

- Self-test first (~seconds): [[20,4,4]] code-capacity value from Paper 1 and an exact brute-force check of the measurement-noise model. If it prints FAIL the script stops.
- Results: `results_gpu_ds/results.jsonl` (one line per computation, resumable: re-running skips finished keys).
- Stages: S3 = all Paper 1 certified front codes (477) with min-weight basis + t extra low-weight checks, q = p and p/2;
  S2 = BB [[72,12,6]], [[90,8,10]], [[108,8,10]] basis vs redundant rows; S1 = [[72,12,6]] code-capacity GPU timing W = 4/5/6.
- Cases too large for GPU memory are logged as "skipped" and the run continues. Cap: env `DS_MAX_PATTERNS` (default 6e8).
- Send back: `results_gpu_ds/results.jsonl` and `run.log`.
