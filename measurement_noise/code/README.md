# gpu_ds v5 — measurement-noise (data-syndrome) truncated DML on 8 GPUs

    unzip gpu_ds_overnight_v5.zip -d gpu_ds && cd gpu_ds        # inside your conda env

    # 1) quick look (212 jobs, ~3 % of the work; expected minutes)
    bash run.sh quick
    tail -n 1 logs/quick_shard*.log        # wait until all 8 end with "shard i done"
    python summarize.py                    # -> results_gpu_ds/summary.md  (send this back)

    # 2) long run, only if the quick look is worth it (skips what quick already did)
    bash run.sh full
    tail -n 1 logs/full_shard*.log
    python summarize.py

- GPU subset: `bash run.sh quick 0,1,2,3`. Stop everything: `pkill -f gpu_ds_overnight`; re-running resumes.
- Each process self-tests first (Paper 1 [[20,4,4]] value + brute-force check of the noise model) and stops on FAIL.
- Quick tier: every 10th Paper 1 front code (code capacity + t = 0/4/r extra checks, q = p), BB72 basis vs all rows, BB90 W=4, timing W=4/5.
- Full: all 477 front codes × t ∈ {0,1,2,4,8,r} × q ∈ {p, p/2} (W = 6), BB72/90/108 (W = 4, 5), timing W = 6.
- Out-of-memory jobs are logged as "skipped" and the run continues.
