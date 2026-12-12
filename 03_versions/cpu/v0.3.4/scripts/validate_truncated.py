"""Validate the truncated-DML objective against the exact 2^n DML decoder.

Pool: every application/bank code of the pilot runs (n=10,12,14) plus codes
collected from short signal_sa runs at n=16 and n=20.  For each code: exact
P_D (decoder.logical_failure, p=0.01), truncated P_hat_W and its certified
upper bound, F_2.  Reports bracket violations (must be zero), discordant
ordered pairs for ranking by P_hat_W versus exact P_D and by F_2 alone, and
writes a figure.

Usage: python scripts/validate_truncated.py [--W 4] [--extra-n 16,20] [--extra-budget 600]
"""
import argparse, glob, gzip, json, os, time
from itertools import combinations
import numpy as np
from qecpareto.code import CSSCode
from qecpareto.decoder import logical_failure
from qecpareto.failure import truncated_failure
from qecpareto.evaluate import Evaluator
from qecpareto.search import search

ap = argparse.ArgumentParser()
ap.add_argument("--W", type=int, default=4)
ap.add_argument("--pilot", default="results/pilot_signal_ablation")
ap.add_argument("--extra-n", default="16,20")
ap.add_argument("--extra-budget", type=int, default=600)
ap.add_argument("--max-per-n", type=int, default=400)
ap.add_argument("--out", default="results/validation_truncated")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

pool = {}  # n -> {key: CSSCode}
for path in glob.glob(f"{a.pilot}/*.json.gz"):
    with gzip.open(path, "rt") as f:
        d = json.load(f)
    for group in ("application", "bank"):
        for x in d[group]:
            c = CSSCode.from_dict(x["code"])
            pool.setdefault(c.n, {})[c.key] = c
for n in [int(v) for v in a.extra_n.split(",") if v]:
    rx = (n - 2) // 2
    for seed, signal in [(1, "truncated"), (2, "distance"), (3, "perlin"), (4, "truncated")]:
        r = search(Evaluator(n, rx, n - 2 - rx, protection_mode="truncated", truncation_weight=a.W),
                   "signal_sa", seed, budget=a.extra_budget, signal=signal, bank_size=96)
        for c, _ in r.application.items + r.bank:
            pool.setdefault(n, {})[c.key] = c

rows = []
for n in sorted(pool):
    codes = list(pool[n].values())
    rng = np.random.default_rng(n)
    if len(codes) > a.max_per_n:
        codes = [codes[i] for i in rng.choice(len(codes), a.max_per_n, replace=False)]
    tic = time.perf_counter()
    for c in codes:
        exact = logical_failure(c, [.01])[0]["p_L"]
        t = truncated_failure(c, W=a.W)
        rows.append({"n": n, "key": c.key, "P_D": exact, "p_hat": t["p_hat"], "upper": t["upper"],
                     "tail": t["tail"], "F1": t["F"][1], "F2": t["F"][2], "F3": t["F"][3] if len(t["F"]) > 3 else None})
    print(f"n={n}: {len(codes)} codes, {time.perf_counter()-tic:.0f}s", flush=True)

summary = {}
for n in sorted(pool):
    R = [r for r in rows if r["n"] == n]
    viol = sum(1 for r in R if not (r["p_hat"] <= r["P_D"] + 1e-13 and r["P_D"] <= r["upper"] + 1e-13))
    dis_hat = dis_f2 = tie_f2 = total = total3 = 0
    for x, y in combinations(R, 2):
        if abs(x["P_D"] - y["P_D"]) < 1e-13:
            continue
        total += 1
        s = np.sign(x["P_D"] - y["P_D"])
        if np.sign(x["p_hat"] - y["p_hat"]) != s:
            dis_hat += 1
        if x["F1"] or y["F1"]:
            continue             # F_2 is the leading coefficient only for d >= 3 codes
        total3 += 1
        f = np.sign(x["F2"] - y["F2"])
        if f == 0:
            tie_f2 += 1          # F_2 alone cannot separate the pair
        elif f != s:
            dis_f2 += 1          # strict reversal
    rel = [(r["upper"] - r["p_hat"]) / r["P_D"] for r in R]
    summary[n] = {"codes": len(R), "bracket_violations": viol, "ordered_pairs": total,
                  "discordant_p_hat": dis_hat, "d3_pairs": total3, "d3_codes": sum(1 for r in R if not r["F1"]),
                  "discordant_F2_strict": dis_f2, "F2_ties": tie_f2,
                  "max_relative_gap": float(max(rel)), "median_relative_gap": float(np.median(rel))}
    print(n, summary[n])
with open(f"{a.out}/validation_W{a.W}.json", "w") as f:
    json.dump({"W": a.W, "p": 0.01, "summary": summary, "rows": rows}, f, default=list)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ns = sorted(pool)
fig, axes = plt.subplots(1, len(ns), figsize=(3.4 * len(ns), 3.3), squeeze=False)
for ax, n in zip(axes[0], ns):
    R = [r for r in rows if r["n"] == n]
    x = np.array([r["P_D"] for r in R]); lo = np.array([r["p_hat"] for r in R]); hi = np.array([r["upper"] for r in R])
    ax.plot([x.min(), x.max()], [x.min(), x.max()], color="#999", lw=.8)
    ax.errorbar(x, lo, yerr=[np.zeros_like(x), hi - lo], fmt=".", ms=3, lw=.5, color="#1b6ca8", alpha=.6)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title(f"n={n}: {summary[n]['discordant_p_hat']}/{summary[n]['ordered_pairs']} discordant")
    ax.set_xlabel("exact DML $P_D$"); ax.set_ylabel(rf"$\hat P_{a.W}$ (bar: certified upper bound)")
fig.tight_layout()
fig.savefig(f"{a.out}/validation_W{a.W}.png", dpi=160); fig.savefig(f"{a.out}/validation_W{a.W}.pdf")
print("written", a.out)
