"""Week-1 pilot of the signal ablation: n in {10,12,14}, k=2, three signals,
30 confirmatory seeds, budget 5000, truncated-DML evaluator (W=4), with the
d>=3 and logical-component constraints.  Writes one compact JSON.GZ per run.

Usage: python scripts/run_signal_pilot.py [--workers N] [--cases 10,12,14] [--budget 5000]
"""
import argparse, gzip, json, os, time
from multiprocessing import Pool
from qecpareto.evaluate import Evaluator
from qecpareto.search import search

SEEDS = [1009 + 37 * i for i in range(30)]
SIGNALS = ("truncated", "distance", "perlin")
LEGACY = ("distance_sa", "perlin_sa")   # single-objective workflows: all chains on the pure signal
OUT = "results/pilot_signal_ablation"


def one(job):
    n, k, seed, signal, budget = job
    path = f"{OUT}/n{n}_k{k}_b{budget}_{signal}_s{seed}.json.gz"
    if os.path.exists(path):
        return path, None
    rx = (n - k) // 2
    e = Evaluator(n, rx, n - k - rx, protection_mode="truncated", truncation_weight=4)
    t = time.perf_counter()
    if signal in LEGACY:
        r = search(e, signal, seed, budget=budget, bank_size=48)
    else:
        r = search(e, "signal_sa", seed, budget=budget, signal=signal, bank_size=48)
    payload = {
        "summary": r.summary,
        "application": [{"code": c.as_dict(), "metrics": m.as_dict()} for c, m in r.application.items],
        "protected": [{"code": c.as_dict(), "metrics": m.as_dict()} for c, m in r.protected.items],
        "bank": [{"code": c.as_dict(), "metrics": m.as_dict()} for c, m in r.bank],
        "trace_tail": r.trace[-1],
    }
    with gzip.open(path, "wt") as f:
        json.dump(payload, f)
    return path, time.perf_counter() - t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cases", default="10,12,14")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--budget", type=int, default=5000)
    ap.add_argument("--seeds", type=int, default=30)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    jobs = [(int(n), a.k, s, sig, a.budget) for n in a.cases.split(",")
            for sig in SIGNALS + LEGACY for s in SEEDS[:a.seeds]]
    tic = time.perf_counter()
    with Pool(a.workers) as pool:
        for i, (path, sec) in enumerate(pool.imap_unordered(one, jobs), 1):
            if sec is not None:
                print(f"[{i}/{len(jobs)}] {os.path.basename(path)} {sec:.1f}s", flush=True)
    print(f"done {len(jobs)} runs in {time.perf_counter()-tic:.0f}s")
