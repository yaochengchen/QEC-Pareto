"""Measurement-noise robustness and check-budget allocation, from the gpu_ds shards.

    python regret.py <results_gpu_ds dir> <out dir>

For every Paper 1 certified front code (stage S3) the GPU run evaluated the truncated DML
failure P_ds under one round of data-syndrome noise (data error rate p = 0.01, measurement
error rate q in {p, p/2}) for the minimum-weight basis plus t extra lowest-weight stabilizers,
t in {0, 1, 2, 4, 8, r}, at W = 6, with the certified bracket.  This script computes, per cell
and q:

  A. basis only (t = 0): Spearman(P_cc, P_ds); how many code-capacity front points stay
     non-dominated in (cost, P_ds); the loss of the dropped points relative to the cheaper
     point that dominates them; the regret of "choose the code by code capacity" per cost budget.
  B. with redundancy: regret of "choose the code by code capacity within the budget, then the
     best t that fits" against the joint optimum over (code, t), per cost budget.
  C. full redundancy (t = r): Spearman(P_cc, P_ds), code-capacity rank of the best code,
     best / median P_ds.

Outputs: <out>/measurement_noise_summary.md, measurement_noise.json, fig_measurement_noise.pdf.
"""
import glob, json, os, sys
from collections import defaultdict
import numpy as np

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
rows = []
for path in sorted(glob.glob(os.path.join(src, "results_shard*.jsonl"))):
    for line in open(path):
        r = json.loads(line)
        if r.get("status") == "ok" and r.get("stage") == "S3":
            rows.append(r)
cells = sorted({r["cell"] for r in rows}, key=lambda c: (int(c[1:3]), c))
qs = sorted({r["q"] for r in rows}, reverse=True)
P = defaultdict(dict)      # (cell, q) -> (idx, t) -> row
for r in rows:
    P[(r["cell"], r["q"])][(r["idx"], r["t"])] = r


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def front_mask(cost, p):
    """non-dominated (minimise both); returns boolean mask."""
    order = np.lexsort((p, cost))
    keep = np.zeros(len(cost), bool); best = np.inf
    for i in order:
        if p[i] < best:
            keep[i] = True; best = p[i]
    return keep


report, lines = {}, ["# Paper 1 front codes under one round of measurement noise (p = 0.01)\n"]
lines.append("| cell | q | codes | Spearman t=0 | survive t=0 | dropped loss med/max | cc-choice regret t=0 med/max | joint-vs-cc regret med / frac>1.5 / max | Spearman t=r | best code cc rank | best P_ds(t=r) / median |")
lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
for cell in cells:
    for q in qs:
        D = P[(cell, q)]
        idxs = sorted({i for i, _ in D})
        r_full = max(t for _, t in D)
        pcc = np.array([D[(i, 0)]["cc_p_lower"] for i in idxs])
        B = np.array([D[(i, 0)]["B_star"] for i in idxs], float)
        p0 = np.array([D[(i, 0)]["p_hat"] for i in idxs])
        # A
        sp0 = spearman(pcc, p0)
        keep = front_mask(B, p0)
        loss = []
        for j, i in enumerate(idxs):
            if keep[j]:
                continue
            others = np.ones(len(idxs), bool); others[j] = False
            dom = p0[(B <= B[j]) & (p0 <= p0[j]) & others].min()
            loss.append(p0[j] / dom)
        budgets = np.unique(B)
        reg0 = []
        for b in budgets:
            ok = B <= b
            chosen = np.flatnonzero(ok)[np.argmin(pcc[ok])]
            reg0.append(p0[chosen] / p0[ok].min())
        # B
        opts = [(D[(i, t)]["cost"], D[(i, t)]["p_hat"], i, t) for (i, t) in D]
        cost_all = np.array([o[0] for o in opts], float); p_all = np.array([o[1] for o in opts])
        code_all = np.array([o[2] for o in opts])
        budgets2 = np.unique(cost_all)
        regj = []
        for b in budgets2:
            ok = cost_all <= b
            if not ok.any():
                continue
            joint = p_all[ok].min()
            okc = B <= b
            if not okc.any():
                continue
            chosen = idxs[np.flatnonzero(okc)[np.argmin(pcc[okc])]]
            mine = (code_all == chosen) & ok
            regj.append(p_all[mine].min() / joint)
        regj = np.array(regj)
        # C
        pr = np.array([D[(i, r_full)]["p_hat"] for i in idxs])
        spr = spearman(pcc, pr)
        best = int(np.argmin(pr)); ccrank = int(np.argsort(np.argsort(pcc))[best]) + 1
        rec = {"codes": len(idxs), "r": r_full, "spearman_t0": sp0, "survive_t0": int(keep.sum()),
               "dropped_loss_median": float(np.median(loss)) if loss else None, "dropped_loss_max": float(max(loss)) if loss else None,
               "cc_choice_regret_t0_median": float(np.median(reg0)), "cc_choice_regret_t0_max": float(max(reg0)),
               "joint_regret_median": float(np.median(regj)), "joint_regret_frac_gt_1p5": float((regj > 1.5).mean()),
               "joint_regret_max": float(regj.max()), "spearman_tr": spr, "best_code_cc_rank": ccrank,
               "best_p_tr": float(pr.min()), "median_p_tr": float(np.median(pr)), "median_p_t0": float(np.median(p0)),
               "median_ratio_t0_over_cc": float(np.median(p0 / pcc)),
               "median_ratio_tr_over_t0": float(np.median(pr / p0))}
        report[f"{cell}|q{q}"] = rec
        lines.append(f"| {cell} | {q:g} | {len(idxs)} | {sp0:.2f} | {int(keep.sum())}/{len(idxs)} | "
                     f"{(np.median(loss) if loss else 1):.2f}/{(max(loss) if loss else 1):.2f} | "
                     f"{np.median(reg0):.2f}/{max(reg0):.2f} | {np.median(regj):.2f} / {(regj > 1.5).mean():.2f} / {regj.max():.1f} | "
                     f"{spr:.2f} | {ccrank} | {pr.min():.1e} / {np.median(pr):.1e} |")
lines.append("\nColumns: Spearman rank correlation between code-capacity P_D and P_ds; number of code-capacity front points that remain non-dominated in (B_*, P_ds) with the basis only; for dropped points, P_ds relative to the best cheaper point (median/max); regret of choosing the code by code capacity at each cost budget, basis only; regret of choosing the code by code capacity and then the best redundancy that fits, against the joint optimum over (code, t), per budget (median, fraction of budgets above 1.5, max); full redundancy t = r: Spearman, code-capacity rank of the best code, best and median P_ds.")
open(os.path.join(out, "measurement_noise_summary.md"), "w").write("\n".join(lines) + "\n")
json.dump(report, open(os.path.join(out, "measurement_noise.json"), "w"), indent=1)
print("\n".join(lines))

# ---------------- figure (q = p), four cells ----------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
from matplotlib.lines import Line2D
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.linewidth": 0.6, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
                     "axes.grid": True, "axes.axisbelow": True, "pdf.fonttype": 42})
C0, CR, CJ = "#2a78d6", "#eb6834", "#1baf7a"
q = qs[0]
show = [c for c in ("n20_k2", "n30_k2", "n40_k2", "n40_k4") if c in cells]
fig, axes = plt.subplots(2, len(show), figsize=(7.0, 3.9))
for j, cell in enumerate(show):
    D = P[(cell, q)]
    idxs = sorted({i for i, _ in D}); r_full = max(t for _, t in D)
    pcc = np.array([D[(i, 0)]["cc_p_lower"] for i in idxs])
    p0 = np.array([D[(i, 0)]["p_hat"] for i in idxs]); pr = np.array([D[(i, r_full)]["p_hat"] for i in idxs])
    ax = axes[0, j]
    ax.scatter(pcc, p0, s=8, color=C0, lw=0, alpha=.8)
    ax.scatter(pcc, pr, s=8, color=CR, marker="s", lw=0, alpha=.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    n_, k_ = cell[1:3], cell[-1]
    ax.set_title(f"$n={int(n_)}$, $k={k_}$ ({len(idxs)} codes)", pad=3)
    ax.set_xlabel("code-capacity $P_D$")
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0), numticks=6)); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=4)); ax.yaxis.set_minor_formatter(NullFormatter())
    opts = [(D[(i, t)]["cost"], D[(i, t)]["p_hat"], i) for (i, t) in D]
    cost_all = np.array([o[0] for o in opts], float); p_all = np.array([o[1] for o in opts]); code_all = np.array([o[2] for o in opts])
    B = np.array([D[(i, 0)]["B_star"] for i in idxs], float)
    xs, joint_c, cc_c = [], [], []
    for b in np.unique(cost_all):
        ok = cost_all <= b; okc = B <= b
        if not ok.any() or not okc.any():
            continue
        chosen = idxs[np.flatnonzero(okc)[np.argmin(pcc[okc])]]
        xs.append(b); joint_c.append(p_all[ok].min()); cc_c.append(p_all[(code_all == chosen) & ok].min())
    ax = axes[1, j]
    ax.step(xs, cc_c, where="post", color=C0, lw=1.1)
    ax.step(xs, joint_c, where="post", color=CJ, lw=1.1)
    ax.set_yscale("log"); ax.set_xlabel("check budget")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=4)); ax.yaxis.set_minor_formatter(NullFormatter())
axes[0, 0].set_ylabel("$P_{ds}$ at $q=p$"); axes[1, 0].set_ylabel("best $P_{ds}$ within budget")
fig.legend(handles=[Line2D([], [], marker="o", color=C0, ls="", ms=4, label="basis only ($t=0$)"),
                    Line2D([], [], marker="s", color=CR, ls="", ms=4, label="full redundancy ($t=r$)"),
                    Line2D([], [], color=C0, lw=1.1, label="code chosen by code capacity, then best $t$"),
                    Line2D([], [], color=CJ, lw=1.1, label="joint best (code, $t$)")],
           loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(pad=0.4, rect=(0, 0.06, 1, 1))
fig.savefig(os.path.join(out, "fig_measurement_noise.pdf")); fig.savefig(os.path.join(out, "fig_measurement_noise.png"), dpi=150)
print("figure written")
