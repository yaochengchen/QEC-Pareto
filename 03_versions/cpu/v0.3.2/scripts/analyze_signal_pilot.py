"""Summarise the signal-ablation pilot: per-cell HV, feasibility, threshold
cost, paired sign-flip tests, pooled fronts and a front figure.

Usage: python scripts/analyze_signal_pilot.py [results/pilot_signal_ablation]
"""
import glob, gzip, json, os, sys
from collections import defaultdict
import numpy as np
from qecpareto.pareto import hypervolume

SRC = sys.argv[1] if len(sys.argv) > 1 else "results/pilot_signal_ablation"
SIGNALS = ("truncated", "distance", "perlin", "distance_sa", "perlin_sa")
THRESHOLD = 0.008  # reliability threshold for the conditional min-B_* metric


def sign_flip_p(diff, draws=100000, seed=20261015):
    diff = np.asarray(diff, dtype=float)
    if not len(diff) or np.allclose(diff, 0):
        return 1.0
    rng = np.random.default_rng(seed)
    observed = abs(diff.mean())
    flips = rng.choice([-1.0, 1.0], size=(draws, len(diff)))
    null = np.abs((flips * diff).mean(axis=1))
    return float((np.sum(null >= observed - 1e-15) + 1) / (draws + 1))


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


runs = defaultdict(dict)   # (n,k,budget,signal) -> seed -> payload
for path in sorted(glob.glob(f"{SRC}/*.json.gz")):
    with gzip.open(path, "rt") as f:
        d = json.load(f)
    s = d["summary"]
    runs[(s["n"], s["k"], s["budget"], s["signal"] or s["method"])][s["seed"]] = d

cells = sorted({(n, k, b) for n, k, b, _ in runs})
report = {"cells": {}, "tests": [], "pooled_fronts": {}}
lines = ["| n | k | budget | signal | runs | feasible | mean appHV | sd | min B* (p_hat<=%.3f) | mean B* at threshold |" % THRESHOLD,
         "|---|---|---|---|---|---|---|---|---|---|"]
for n, k, b in cells:
    cell = {}
    for sig in SIGNALS:
        rs = runs.get((n, k, b, sig), {})
        if not rs:
            continue
        hv = {seed: d["summary"]["application_hv"] for seed, d in rs.items()}
        feas = sum(1 for d in rs.values() if d["summary"]["application_success"])
        thr = []
        for d in rs.values():
            cands = [x["metrics"]["check_total"] for x in d["application"] if x["metrics"]["p_hat"] <= THRESHOLD]
            thr.append(min(cands) if cands else None)
        have = [x for x in thr if x is not None]
        cell[sig] = {"hv": hv, "feasible": feas, "runs": len(rs), "threshold_B": thr}
        lines.append(f"| {n} | {k} | {b} | {sig} | {len(rs)} | {feas}/{len(rs)} | {np.mean(list(hv.values())):.4f} | "
                     f"{np.std(list(hv.values()), ddof=1) if len(hv) > 1 else 0:.4f} | {min(have) if have else '-'} | "
                     f"{np.mean(have) if have else float('nan'):.1f} ({len(have)}/{len(thr)}) |")
    report["cells"][f"n{n}_k{k}_b{b}"] = {sig: {"mean_hv": float(np.mean(list(v["hv"].values()))),
                                                "feasible": v["feasible"], "runs": v["runs"]} for sig, v in cell.items()}
    # paired tests: truncated minus each baseline
    for base in ("distance", "perlin", "distance_sa", "perlin_sa"):
        if "truncated" in cell and base in cell:
            common = sorted(set(cell["truncated"]["hv"]) & set(cell[base]["hv"]))
            diff = [cell["truncated"]["hv"][s] - cell[base]["hv"][s] for s in common]
            wins = sum(x > 1e-12 for x in diff); losses = sum(x < -1e-12 for x in diff)
            report["tests"].append({"cell": f"n{n}_k{k}_b{b}", "comparison": f"truncated - {base}",
                                    "seeds": len(diff), "mean_diff": float(np.mean(diff)),
                                    "wins": wins, "ties": len(diff) - wins - losses, "losses": losses,
                                    "p_raw": sign_flip_p(diff)})
    # pooled front over every archive point of every signal (certified feasible points only)
    pts = {}
    for sig in SIGNALS:
        for d in runs.get((n, k, b, sig), {}).values():
            for x in d["application"]:
                key = (x["metrics"]["p_hat"], x["metrics"]["check_total"])
                pts.setdefault(key, {"signals": set(), "code": x["code"], "d": x["metrics"]["d"],
                                     "F": x["metrics"]["f_coeff"], "upper": x["metrics"]["p_hat_upper"]})
                pts[key]["signals"].add(sig)
    front = []
    for (p, B), info in sorted(pts.items()):
        if any(q <= p and C <= B and (q, C) != (p, B) for q, C in pts):
            continue
        front.append({"p_hat": p, "p_hat_upper": info["upper"], "B_star": B, "d": info["d"], "F": info["F"],
                      "found_by": sorted(info["signals"]), "code": info["code"]})
    report["pooled_fronts"][f"n{n}_k{k}_b{b}"] = front
    report.setdefault("all_points", {})[f"n{n}_k{k}_b{b}"] = {sig: sorted({(x["metrics"]["p_hat"], x["metrics"]["check_total"])
                                                                           for d in runs.get((n, k, b, sig), {}).values()
                                                                           for x in d["application"]}) for sig in SIGNALS}

if report["tests"]:
    adj = holm([t["p_raw"] for t in report["tests"]])
    for t, a in zip(report["tests"], adj):
        t["p_holm"] = float(a)
lines += ["", "| cell | comparison | seeds | mean diff | W/T/L | p (sign-flip) | p (Holm) |", "|---|---|---|---|---|---|---|"]
for t in report["tests"]:
    lines.append(f"| {t['cell']} | {t['comparison']} | {t['seeds']} | {t['mean_diff']:+.4f} | "
                 f"{t['wins']}/{t['ties']}/{t['losses']} | {t['p_raw']:.4f} | {t.get('p_holm', float('nan')):.4f} |")
lines += ["", "Pooled certified fronts (p_hat, B_*, d, found_by):"]
for cell, front in report["pooled_fronts"].items():
    lines.append(f"- {cell}: " + "; ".join(f"({f['p_hat']:.5f}, {f['B_star']}, d={f['d']}, {'+'.join(f['found_by'])})" for f in front))

os.makedirs(SRC, exist_ok=True)
with open(f"{SRC}/pilot_summary.md", "w") as f:
    f.write("\n".join(lines) + "\n")
with open(f"{SRC}/pilot_analysis.json", "w") as f:
    json.dump(report, f, indent=1, default=list)
print("\n".join(lines))

# figure
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(cells), figsize=(4.2 * len(cells), 3.6), squeeze=False)
    colors = {"truncated": "#1b6ca8", "distance": "#d1495b", "perlin": "#edae49",
              "distance_sa": "#7a1f2b", "perlin_sa": "#8a6d1f"}
    for ax, (n, k, b) in zip(axes[0], cells):
        key = f"n{n}_k{k}_b{b}"
        for sig in SIGNALS:
            pts = report["all_points"][key][sig]
            if pts:
                ax.scatter([B for _, B in pts], [p for p, _ in pts], s=10, alpha=.35, color=colors[sig], label=sig)
        fr = report["pooled_fronts"][key]
        ax.step([f["B_star"] for f in fr], [f["p_hat"] for f in fr], where="post", color="k", lw=1.2, label="pooled front")
        ax.set_title(f"n={n}, k={k}, budget={b}")
        ax.set_xlabel("$B_*$"); ax.set_ylabel(r"$\hat P_4(0.01)$")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{SRC}/pilot_fronts.png", dpi=160)
    fig.savefig(f"{SRC}/pilot_fronts.pdf")
    print("figure written")
except Exception as exc:  # matplotlib optional
    print("no figure:", exc)
