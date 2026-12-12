"""Summarise a run_grid result directory (phase A tuning or the main run).

    python scripts/summarize_grid.py results/week2_phaseA

Writes <dir>/summary.md, <dir>/summary.json (compact: per-run final numbers,
HV checkpoint curves, paired tests, pooled fronts) and <dir>/hv_curves.png,
<dir>/fronts.png.  summary.json is the file to send back for analysis.
"""
import glob, gzip, json, os, sys
from collections import defaultdict
import numpy as np

SRC = sys.argv[1].rstrip("/\\")
THRESHOLDS = {10: .008, 12: .008, 14: .008, 20: .004, 30: .002, 40: .001}   # P_hat thresholds for min-B_* metric


def sign_flip_p(diff, draws=100000, seed=20261015):
    diff = np.asarray(diff, dtype=float)
    if len(diff) < 2 or np.allclose(diff, 0):
        return 1.0
    rng = np.random.default_rng(seed)
    null = np.abs((rng.choice([-1., 1.], size=(draws, len(diff))) * diff).mean(axis=1))
    return float((np.sum(null >= abs(diff.mean()) - 1e-15) + 1) / (draws + 1))


def holm(p):
    p = np.asarray(p, dtype=float); order = np.argsort(p); out = np.empty(len(p)); run = 0.
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i]); out[i] = min(1., run)
    return out


runs = defaultdict(dict)
per_run = []
for path in sorted(glob.glob(os.path.join(SRC, "*.json.gz"))):
    with gzip.open(path, "rt") as f:
        d = json.load(f)
    s = d["summary"]
    arm = s["signal"] or s["method"]
    init = s.get("init", "uniform")
    if s.get("walk"):
        ratio = s["walk"] / s["n"]
        init += ":n" if abs(ratio - 1) < 1e-9 else (f":{ratio:g}n" if abs(ratio - round(ratio)) < 1e-9 else f":{s['walk']}")
    key = (s["n"], s["k"], s["budget"], arm, init)
    runs[key][s["seed"]] = d
    per_run.append({"n": s["n"], "k": s["k"], "budget": s["budget"], "arm": arm, "init": init, "seed": s["seed"],
                    "hv": s["application_hv"], "feasible": s["application_success"], "points": s["application_points"],
                    "max_d": s["max_d"], "seconds": s["seconds"], "unique_codes": s["unique_codes"],
                    "curve": [(c["query"], c["application_hv"]) for c in s["checkpoints"]],
                    "application": [(x["metrics"]["p_hat"], x["metrics"]["check_total"], x["metrics"]["d"],
                                     x["metrics"]["f_coeff"]) for x in d["application"]]})

cells = sorted({k[:3] for k in runs})
arms = sorted({k[3] for k in runs}); inits = sorted({k[4] for k in runs})
lines = ["| n | k | budget | init | arm | runs | feasible | mean HV | sd | HV@25% | HV@50% | HV@75% | min B* (P_hat<=thr) | mean sec |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
report = {"source": SRC, "cells": [], "tests": [], "fronts": {}, "runs": per_run}
for n, k, b in cells:
    thr = THRESHOLDS.get(n, .004)
    for init in inits:
        hv_by_arm = {}
        for arm in arms:
            rs = runs.get((n, k, b, arm, init))
            if not rs:
                continue
            hv = {sd: d["summary"]["application_hv"] for sd, d in rs.items()}
            hv_by_arm[arm] = hv
            feas = sum(d["summary"]["application_success"] for d in rs.values())
            frac = {}
            for q in (.25, .5, .75):
                vals = []
                for d in rs.values():
                    cps = d["summary"]["checkpoints"]
                    target = q * d["summary"]["budget"]
                    vals.append(max((c["application_hv"] for c in cps if c["query"] <= target), default=0.))
                frac[q] = np.mean(vals)
            mins = [min((x["metrics"]["check_total"] for x in d["application"] if x["metrics"]["p_hat"] <= thr), default=None)
                    for d in rs.values()]
            have = [m for m in mins if m is not None]
            secs = np.mean([d["summary"]["seconds"] for d in rs.values()])
            lines.append(f"| {n} | {k} | {b} | {init} | {arm} | {len(rs)} | {feas}/{len(rs)} | {np.mean(list(hv.values())):.4f} | "
                         f"{np.std(list(hv.values()), ddof=1) if len(hv) > 1 else 0:.4f} | {frac[.25]:.4f} | {frac[.5]:.4f} | {frac[.75]:.4f} | "
                         f"{min(have) if have else '-'} ({len(have)}/{len(mins)}) | {secs:.0f} |")
            report["cells"].append({"n": n, "k": k, "budget": b, "init": init, "arm": arm, "runs": len(rs), "feasible": feas,
                                    "mean_hv": float(np.mean(list(hv.values()))), "hv_fraction": {str(q): float(v) for q, v in frac.items()},
                                    "min_B_at_threshold": min(have) if have else None, "threshold": thr, "mean_seconds": float(secs)})
        if "truncated" in hv_by_arm:
            for base, hv in hv_by_arm.items():
                if base == "truncated":
                    continue
                common = sorted(set(hv) & set(hv_by_arm["truncated"]))
                diff = [hv_by_arm["truncated"][s] - hv[s] for s in common]
                report["tests"].append({"cell": f"n{n}_k{k}_b{b}", "init": init, "comparison": f"truncated - {base}",
                                        "seeds": len(diff), "mean_diff": float(np.mean(diff)) if diff else None,
                                        "wins": int(sum(x > 1e-12 for x in diff)), "losses": int(sum(x < -1e-12 for x in diff)),
                                        "p_raw": sign_flip_p(diff)})
    # pooled front over all arms/inits of this cell
    pts = {}
    for arm in arms:
        for init in inits:
            for d in runs.get((n, k, b, arm, init), {}).values():
                for x in d["application"]:
                    key = (x["metrics"]["p_hat"], x["metrics"]["check_total"])
                    e = pts.setdefault(key, {"found_by": set(), "code": x["code"], "d": x["metrics"]["d"], "F": x["metrics"]["f_coeff"]})
                    e["found_by"].add(f"{arm}/{init}")
    front = []
    best_p = float("inf")
    for (p, B), e in sorted(pts.items(), key=lambda kv: (kv[0][1], kv[0][0])):   # by B, then p
        if p < best_p:               # first (lowest p) point at a new cost level that beats everything cheaper
            front.append({"p_hat": p, "B_star": B, "d": e["d"], "F": e["F"], "found_by": sorted(e["found_by"]), "code": e["code"]})
            best_p = p
    report["fronts"][f"n{n}_k{k}_b{b}"] = front
if report["tests"]:
    for t, a in zip(report["tests"], holm([t["p_raw"] for t in report["tests"]])):
        t["p_holm"] = float(a)
lines += ["", "| cell | init | comparison | seeds | mean diff | W/L | p | p (Holm) |", "|---|---|---|---|---|---|---|---|"]
for t in report["tests"]:
    lines.append(f"| {t['cell']} | {t['init']} | {t['comparison']} | {t['seeds']} | {t['mean_diff']:+.4f} | {t['wins']}/{t['losses']} | "
                 f"{t['p_raw']:.4f} | {t.get('p_holm', 1):.4f} |")
lines += ["", "Pooled fronts (p_hat, B_*, d) — uncertified (search-time W):"]
for cell, fr in report["fronts"].items():
    lines.append(f"- {cell} ({len(fr)} points): " + "; ".join(f"({f['p_hat']:.2e}, {f['B_star']}, d={f['d']})" for f in fr[:12]) + (" ..." if len(fr) > 12 else ""))
with open(os.path.join(SRC, "summary.md"), "w") as f:
    f.write("\n".join(lines) + "\n")
with open(os.path.join(SRC, "summary.json"), "w") as f:
    json.dump(report, f, default=list)
print("\n".join(lines))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    palette = {"truncated": "#1b6ca8", "distance": "#d1495b", "perlin": "#edae49", "distance_sa": "#7a1f2b", "perlin_sa": "#8a6d1f"}
    styles = {init: ["-", "--", ":", "-."][i % 4] for i, init in enumerate(inits)}
    fig, axes = plt.subplots(1, len(cells), figsize=(4 * len(cells), 3.4), squeeze=False)
    for ax, (n, k, b) in zip(axes[0], cells):
        for arm in arms:
            for init in inits:
                rs = runs.get((n, k, b, arm, init))
                if not rs:
                    continue
                qs = sorted({c["query"] for d in rs.values() for c in d["summary"]["checkpoints"]})
                mean = [np.mean([max((c["application_hv"] for c in d["summary"]["checkpoints"] if c["query"] <= q), default=0.)
                                 for d in rs.values()]) for q in qs]
                ax.plot(qs, mean, color=palette.get(arm, "k"), ls=styles[init], lw=1.2, label=f"{arm} / {init}")
        ax.set_title(f"n={n}, k={k}"); ax.set_xlabel("queries"); ax.set_ylabel("mean application HV")
    axes[0][0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(SRC, "hv_curves.png"), dpi=150)
    fig, axes = plt.subplots(1, len(cells), figsize=(4 * len(cells), 3.4), squeeze=False)
    for ax, (n, k, b) in zip(axes[0], cells):
        for arm in arms:
            P = [(x["metrics"]["check_total"], x["metrics"]["p_hat"]) for init in inits
                 for d in runs.get((n, k, b, arm, init), {}).values() for x in d["application"]]
            if P:
                ax.scatter(*zip(*P), s=6, alpha=.3, color=palette.get(arm, "k"), label=arm)
        fr = report["fronts"][f"n{n}_k{k}_b{b}"]
        if fr:
            ax.step([f["B_star"] for f in fr], [f["p_hat"] for f in fr], where="post", color="k", lw=1)
        ax.set_yscale("log"); ax.set_title(f"n={n}, k={k}"); ax.set_xlabel("$B_*$"); ax.set_ylabel(r"$\hat P_W$")
    axes[0][0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(SRC, "fronts.png"), dpi=150)
    print("figures written")
except Exception as exc:
    print("no figures:", exc)
