# gpu_ds v4 — measurement-noise (data-syndrome) truncated DML on 8 GPUs

    unzip gpu_ds_overnight_v4.zip -d gpu_ds && cd gpu_ds
    bash run.sh                    # all 8 GPUs; or e.g.  bash run.sh 0,1,2,3  for a subset
    tail -n 2 logs/shard*.log      # progress
    python summarize.py            # after all shards print "done" -> results_gpu_ds/summary.md

- Quick look: every GPU first runs a small representative tier (212 jobs, ~3 % of the work: every 10th front code, t = 0/4/r, q = p; BB72 basis vs all rows; timing). Each log prints `QUICK TIER DONE` when its share is finished; then run `python summarize.py` for the preliminary verdict and decide whether to let the rest continue (kill with `pkill -f gpu_ds_overnight`; re-running `run.sh` later resumes).
- One process per GPU, jobs split largest-first round-robin (6184 jobs). Resumable: re-running `run.sh` with the
  same GPU count skips finished jobs. Each shard writes `results_gpu_ds/results_shard<i>.jsonl`.
- Every process starts with a self-test (Paper 1 [[20,4,4]] value + brute-force check of the noise model) and stops if it fails.
- Jobs: S3cc = code-capacity re-computation of all 477 certified Paper 1 front codes (must match the certified P_D;
  summarize.py prints PASS/CHECK); S3 = the same codes with min-weight basis + t extra low-weight checks, q = p, p/2, W = 6;
  S2 = BB [[72,12,6]], [[90,8,10]], [[108,8,10]], basis + t redundant rows, W = 4, 5; S1 = [[72,12,6]] code-capacity timing.
- Largest job ≈ 9e8 patterns per sector (~50 GB GPU memory). Out-of-memory jobs are logged as "skipped", the run continues.
- Send back: `results_gpu_ds/summary.md`, `results_gpu_ds/results_shard*.jsonl`, `logs/`.
