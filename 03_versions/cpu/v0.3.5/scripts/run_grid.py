"""Run a grid of signal_sa / legacy searches described by a YAML protocol.

    python scripts/run_grid.py configs/week2_phaseA.yaml [--workers N] [--dry-run]

The protocol lists cases (n, k), arms, inits, seeds and budget.  One compact
JSON.GZ per run is written to the protocol's ``out`` directory; existing files
are skipped, so the command can be re-run to resume.  Each worker uses one
BLAS thread.  Peak memory per worker at n = 40 is about 300 MB.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, gzip, json, platform, sys, time
from multiprocessing import Pool
import yaml

LEGACY = ("distance_sa", "perlin_sa")


def run_name(job):
    n, k, seed, arm, init, budget = job
    return f"n{n}_k{k}_b{budget}_{arm}_{init.replace(':', '-')}_s{seed}.json.gz"


def one(args):
    job, out, truncation_weight, penalty_weight, decoder_p = args
    from qecpareto.evaluate import Evaluator
    from qecpareto.search import search
    n, k, seed, arm, init, budget = job
    path = os.path.join(out, run_name(job))
    if os.path.exists(path):
        return path, None
    rx = (n - k) // 2
    e = Evaluator(n, rx, n - k - rx, protection_mode="truncated", truncation_weight=truncation_weight,
                  decoder_p=decoder_p)
    t = time.perf_counter()
    # init is "uniform", "walk" (4n CNOTs) or "walk:<expr in n>", e.g. "walk:2*n".
    kind, _, expr = init.partition(":")
    kw = dict(budget=budget, bank_size=48, init=kind,
              walk=None if not expr else int(round(eval(expr, {"__builtins__": {}}, {"n": n}))))
    if arm in LEGACY:
        r = search(e, arm, seed, **kw)
    else:
        r = search(e, "signal_sa", seed, signal=arm, penalty_weight=penalty_weight, **kw)
    payload = {
        "summary": r.summary,
        "application": [{"code": c.as_dict(), "metrics": m.as_dict()} for c, m in r.application.items],
        "protected": [{"code": c.as_dict(), "metrics": m.as_dict()} for c, m in r.protected.items],
        "bank": [{"code": c.as_dict(), "metrics": m.as_dict()} for c, m in r.bank],
        "host": platform.node(), "python": sys.version.split()[0],
        "qecpareto_version": __import__("qecpareto").__version__,
    }
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt") as f:
        json.dump(payload, f)
    os.replace(tmp, path)
    return path, time.perf_counter() - t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    with open(a.protocol) as f:
        P = yaml.safe_load(f)
    out = P["out"]
    os.makedirs(out, exist_ok=True)
    jobs = [(int(c["n"]), int(c["k"]), int(s), arm, init, int(c.get("budget", P["budget"])))
            for c in P["cases"] for arm in P["arms"] for init in P["inits"] for s in P["seeds"]]
    # Largest instances first so the tail of the pool is short.
    jobs.sort(key=lambda j: (-j[0], -j[1]))
    print(f"{len(jobs)} runs -> {out}; workers={a.workers}; "
          f"{sum(1 for j in jobs if os.path.exists(os.path.join(out, run_name(j))))} already done", flush=True)
    if a.dry_run:
        sys.exit(0)
    with open(os.path.join(out, "protocol_used.yaml"), "w") as f:
        yaml.safe_dump(P, f, sort_keys=False)
    tic = time.perf_counter()
    args = [(j, out, int(P.get("truncation_weight", 4)), float(P.get("penalty_weight", 1.0)),
             float(P.get("decoder_p", 0.01))) for j in jobs]
    done = 0
    with Pool(a.workers) as pool:
        for path, sec in pool.imap_unordered(one, args):
            done += 1
            if sec is not None:
                print(f"[{done}/{len(jobs)}] {os.path.basename(path)} {sec:.0f}s "
                      f"(elapsed {time.perf_counter()-tic:.0f}s)", flush=True)
    print(f"done {len(jobs)} runs in {time.perf_counter()-tic:.0f}s")
