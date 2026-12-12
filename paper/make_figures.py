"""Paper 1 figures and tables from the frozen main run + week-1 validation.

Run from anywhere:  python paper/make_figures.py   (needs the qecpareto package installed:
  cd code/qecpareto_server && pip install -e .)
Inputs (read-only): ../results/main_signal_ablation/{summary.json, certified_fronts.json},
  ../results/week1_pilot_and_validation/validation_truncated/validation_W4.json, union_fronts_n40.json
Outputs: figures/*.pdf, tables/*.tex, numbers.json, representative_codes.json.
The sensitivity table (tables/tab_sensitivity.tex) and union_fronts_n40.json are built from
../results/sensitivity by make_sensitivity.py.
"""
import json, os, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

MAIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "main_signal_ablation")
VAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "week1_pilot_and_validation", "validation_truncated", "validation_W4.json")
OUT = os.path.dirname(os.path.abspath(__file__))
os.makedirs(f"{OUT}/figures", exist_ok=True); os.makedirs(f"{OUT}/tables", exist_ok=True)

# fixed categorical assignment (validated palette), fixed order, marker as secondary encoding
ARMS = ["truncated", "perlin", "distance", "perlin_sa", "distance_sa"]
LABEL = {"truncated": r"decoder-aware $\hat P_4$", "perlin": r"Perlin $(d,m)$", "distance": r"distance $-d$",
         "perlin_sa": r"Perlin single-objective", "distance_sa": r"distance single-objective"}
COLOR = {"truncated": "#2a78d6", "perlin": "#eb6834", "distance": "#1baf7a", "perlin_sa": "#eda100", "distance_sa": "#e87ba4"}
MARK = {"truncated": "o", "perlin": "s", "distance": "^", "perlin_sa": "D", "distance_sa": "v"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.linewidth": 0.6, "xtick.color": "#555", "ytick.color": "#555",
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.grid": True, "axes.axisbelow": True,
                     "pdf.fonttype": 42})

S = json.load(open(f"{MAIN}/summary.json"))
C = json.load(open(f"{MAIN}/certified_fronts.json"))
V = json.load(open(VAL))
CELLS = [(14, 2), (14, 4), (20, 2), (20, 4), (30, 2), (30, 4), (40, 2), (40, 4)]
runs = defaultdict(list)
for r in S["runs"]:
    runs[(r["n"], r["k"], r["arm"])].append(r)
budget = {(n, k): runs[(n, k, "truncated")][0]["budget"] for n, k in CELLS}
numbers = {}

# ---------- Figure 1: validation of the truncated objective ----------
from matplotlib.ticker import LogLocator, NullFormatter
fig, axes = plt.subplots(1, 5, figsize=(7.0, 1.9))
for ax, n in zip(axes, [10, 12, 14, 16, 20]):
    R = [r for r in V["rows"] if r["n"] == n]
    x = np.array([r["P_D"] for r in R]); lo = np.array([r["p_hat"] for r in R]); hi = np.array([r["upper"] for r in R])
    lim = (x.min() * 0.8, x.max() * 1.25)
    ax.plot(lim, lim, color="#bbb", lw=0.6, zorder=1)
    ax.vlines(x, lo, hi, color=COLOR["truncated"], lw=0.5, alpha=0.5, zorder=2)
    ax.scatter(x, lo, s=4, color=COLOR["truncated"], lw=0, alpha=0.7, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    s = V["summary"][str(n)]
    ax.set_title(f"$n={n}$ ({s['discordant_p_hat']}/{s['ordered_pairs']//1000}k reversed)", pad=3, fontsize=7.5)
    ax.set_xlabel("exact DML $P_D$")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(base=10, numticks=4))
        axis.set_minor_formatter(NullFormatter())
axes[0].set_ylabel(r"$\hat P_4$ (bar: certified bracket)")
fig.tight_layout(pad=0.4)
fig.savefig(f"{OUT}/figures/fig1_validation.pdf"); plt.close(fig)
numbers["validation"] = V["summary"]

# ---------- Figure 2: certified fronts ----------
fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.9))
for ax, (n, k) in zip(axes.ravel(), CELLS):
    fr = C[f"n{n}_k{k}"]["front"]
    xs = [f["B_star"] for f in fr]; ys = [f["p_lower"] for f in fr]
    ax.step(xs + [xs[-1] + 2], ys + [ys[-1]], where="post", color="#444", lw=0.7, zorder=2)
    for f in fr:
        arm = f["found_by"][0]
        ax.scatter(f["B_star"], f["p_lower"], s=11, color=COLOR[arm], marker=MARK[arm], lw=0, zorder=3)
    ax.set_yscale("log")
    ax.set_title(f"$n={n}$, $k={k}$ ({len(fr)} pts)", pad=3)
    if n == 20 and k == 4:
        ax.scatter([112], [4.370e-3], s=28, facecolor="none", edgecolor="#222", lw=0.8, zorder=4)
        ax.annotate("[[20,4,4]]", (112, 4.370e-3), xytext=(-36, 8), textcoords="offset points", fontsize=6.5)
        ax.set_xlim(52, 118)
    ax.axvline(3 * n, color="#bbb", lw=0.6, ls=":", zorder=1)
for ax in axes[1]:
    ax.set_xlabel("$B_*$")
for ax in axes[:, 0]:
    ax.set_ylabel("$P_D$ (certified lower bound)")
handles = [Line2D([], [], marker=MARK[a], color=COLOR[a], ls="", ms=4, label=LABEL[a]) for a in ARMS]
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(pad=0.4, rect=(0, 0.05, 1, 1))
fig.savefig(f"{OUT}/figures/fig2_fronts.pdf"); plt.close(fig)
numbers["fronts"] = {cell: {"points": len(v["front"]), "B_min": v["front"][0]["B_star"], "B_max": v["front"][-1]["B_star"],
                            "P_max": v["front"][0]["p_lower"], "P_min": v["front"][-1]["p_lower"],
                            "pool": v["pool"], "candidates": v["candidates"],
                            "found_by": {a: sum(1 for f in v["front"] if f["found_by"][0] == a) for a in ARMS}}
                     for cell, v in C.items()}

# ---------- Figure 3: HV versus queries ----------
fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.7))
for ax, (n, k) in zip(axes.ravel(), CELLS):
    b = budget[(n, k)]
    for arm in ARMS:
        rs = runs[(n, k, arm)]
        qs = np.array(sorted({q for r in rs for q, _ in r["curve"]}))
        mean = np.array([np.mean([max((h for qq, h in r["curve"] if qq <= q), default=0.) for r in rs]) for q in qs])
        ax.plot(qs / 1000, mean, color=COLOR[arm], lw=1.1, label=LABEL[arm])
        ax.plot(qs[-1] / 1000, mean[-1], marker=MARK[arm], color=COLOR[arm], ms=3.5, lw=0)
    ax.set_title(f"$n={n}$, $k={k}$, budget {b//1000}k", pad=3)
    lo = min(np.mean([r["hv"] for r in runs[(n, k, a)]]) for a in ARMS)
    hi = max(np.mean([r["hv"] for r in runs[(n, k, a)]]) for a in ARMS)
    ax.set_ylim(lo - 0.25 * (hi - lo) - 0.01, hi + 0.15 * (hi - lo) + 0.005)
for ax in axes[1]:
    ax.set_xlabel("queries (thousands)")
for ax in axes[:, 0]:
    ax.set_ylabel("mean constrained HV")
fig.legend(handles=[Line2D([], [], color=COLOR[a], marker=MARK[a], ms=3.5, lw=1.1, label=LABEL[a]) for a in ARMS],
           loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(pad=0.4, rect=(0, 0.05, 1, 1))
fig.savefig(f"{OUT}/figures/fig3_hv_curves.pdf"); plt.close(fig)

# ---------- Figure 4: paired per-seed differences ----------
fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.4), sharey=False)
rng = np.random.default_rng(0)
for ax, (n, k) in zip(axes.ravel(), CELLS):
    base = {r["seed"]: r["hv"] for r in runs[(n, k, "truncated")]}
    for i, arm in enumerate(ARMS[1:]):
        d = np.array([base[r["seed"]] - r["hv"] for r in runs[(n, k, arm)]])
        x = i + rng.uniform(-0.18, 0.18, len(d))
        ax.scatter(x, d, s=5, color=COLOR[arm], marker=MARK[arm], lw=0, alpha=0.75)
        ax.hlines(d.mean(), i - 0.3, i + 0.3, color="#222", lw=0.9)
    ax.axhline(0, color="#999", lw=0.6)
    ax.set_xticks(range(4)); ax.set_xticklabels(["P", "D", "P1", "D1"])
    ax.set_title(f"$n={n}$, $k={k}$", pad=3)
for ax in axes[:, 0]:
    ax.set_ylabel(r"$\Delta$HV (decoder-aware $-$ arm)")
fig.tight_layout(pad=0.4)
fig.savefig(f"{OUT}/figures/fig4_paired.pdf"); plt.close(fig)

# ---------- Tables ----------
cells_info = {}
for c in S["cells"]:
    cells_info[(c["n"], c["k"], c["arm"])] = c
tests = {(t["cell"], t["comparison"]): t for t in S["tests"]}
rows = []
for n, k in CELLS:
    b = budget[(n, k)]
    line = [f"{n}", f"{k}", f"{b//1000}k"]
    for arm in ARMS:
        c = cells_info[(n, k, arm)]
        hv = [r["hv"] for r in runs[(n, k, arm)]]
        feas = c["feasible"]
        s = f"{np.mean(hv):.4f}" + (f" ({feas}/30)" if feas < 30 else "")
        line.append(s)
    rows.append(" & ".join(line) + r" \\")
with open(f"{OUT}/tables/tab_hv.tex", "w") as f:
    f.write("\n".join(rows) + "\n\\bottomrule\n")

rows = []
for n, k in CELLS:
    cell = f"n{n}_k{k}_b{budget[(n, k)]}"
    line = [f"{n}", f"{k}"]
    for arm in ARMS[1:]:
        t = tests[(cell, f"truncated - {arm}")]
        p = t["p_holm"]
        ps = "$<10^{-3}$" if p < 1e-3 else f"{p:.3f}"
        line.append(f"{t['mean_diff']:+.4f} & {t['wins']}/{t['losses']} & {ps}")
    rows.append(" & ".join(line) + r" \\")
with open(f"{OUT}/tables/tab_tests.tex", "w") as f:
    f.write("\n".join(rows) + "\n\\bottomrule\n")

# threshold costs table: min B* over seeds among archive points with p_hat <= thr
rows = []
for n, k in CELLS:
    line = [f"{n}", f"{k}", f"{cells_info[(n, k, 'truncated')]['threshold']:g}"]
    for arm in ARMS:
        c = cells_info[(n, k, arm)]
        line.append("--" if c["min_B_at_threshold"] is None else str(c["min_B_at_threshold"]))
    rows.append(" & ".join(line) + r" \\")
with open(f"{OUT}/tables/tab_threshold.tex", "w") as f:
    f.write("\n".join(rows) + "\n\\bottomrule\n")

# ordering at budget fractions
stab = {}
for n, k in CELLS:
    b = budget[(n, k)]; stab[f"n{n}_k{k}"] = {}
    for q in (0.25, 0.5, 0.75, 1.0):
        vals = {}
        for arm in ARMS[:3]:
            rs = runs[(n, k, arm)]
            vals[arm] = float(np.mean([max((h for qq, h in r["curve"] if qq <= q * b), default=0.) for r in rs]))
        stab[f"n{n}_k{k}"][str(q)] = vals
numbers["stability"] = stab
numbers["tests"] = S["tests"]
numbers["cells"] = S["cells"]
json.dump(numbers, open(f"{OUT}/numbers.json", "w"), indent=1)
print("done")

# ---------- post-hoc thresholds for the k=4 cells (protocol thresholds infeasible there) ----------
POSTHOC = {(14, 4): 0.0125, (20, 4): 0.0100}
rows = []
for n, k in CELLS:
    thr = cells_info[(n, k, "truncated")]["threshold"]
    tag = ""
    if (n, k) in POSTHOC:
        thr = POSTHOC[(n, k)]; tag = "$^\\dagger$"
    line = [f"{n}", f"{k}", f"{thr:g}{tag}"]
    for arm in ARMS:
        mins = []
        for r in runs[(n, k, arm)]:
            c = [B for p, B, d, F in r["application"] if p <= thr]
            if c:
                mins.append(min(c))
        line.append(str(min(mins)) if mins else "--")
    rows.append(" & ".join(line) + r" \\")
with open(f"{OUT}/tables/tab_threshold.tex", "w") as f:
    f.write("\n".join(rows) + "\n\\bottomrule\n")

# ---------- representative certified codes ----------
from qecpareto.code import CSSCode
from qecpareto.evaluate import Evaluator
U = json.load(open(f"{OUT}/union_fronts_n40.json"))
rep_rows, mat_rows, reps = [], [], {}
for n, k in CELLS:
    cell = f"n{n}_k{k}"
    fr = U[cell]["front"] if n == 40 else C[cell]["front"]
    picks = [("lowest cost", fr[0]), ("middle", fr[len(fr) // 2]), ("lowest failure", fr[-1])]
    rx = (n - k) // 2
    ev = Evaluator(n, rx, n - k - rx, protection_mode="spectrum")
    for role, r in picks:
        c = CSSCode.from_dict(r["code"])
        m = ev(c)
        key = f"{cell}_{role.replace(' ', '_')}"
        reps[key] = {"n": n, "k": k, "role": role, "B_star": r["B_star"], "p_lower": r["p_lower"], "p_upper": r["p_upper"],
                     "d": m.d, "multiplicity": m.multiplicity, "max_generator_weight": max(r["gx_weights"] + r["gz_weights"]),
                     "found_by": r["found_by"], "hx_hex": [f"{v:x}" for v in c.hx], "hz_hex": [f"{v:x}" for v in c.hz],
                     "HX": c.as_dict()["HX"], "HZ": c.as_dict()["HZ"]}
        pu = "" if n <= 20 else f" & {r['p_upper']:.3e}"
        rep_rows.append(f"{n} & {k} & {role} & {r['B_star']} & {m.d} & {m.multiplicity} & {max(r['gx_weights'] + r['gz_weights'])} & "
                        f"{r['p_lower']:.3e} & {r['p_upper']:.3e} & {r['found_by'][0].replace('_', ' ')} \\\\")
        if n <= 20:
            gx, gz = [f"{v:x}" for v in c.hx], [f"{v:x}" for v in c.hz]
            mat_rows.append(f"$\\code{{{n}}}{{{k}}}{{{m.d}}}$, {role}, $\\BS={r['B_star']}$: "
                            f"$H_X$ = \\texttt{{{' '.join(gx)}}}; $H_Z$ = \\texttt{{{' '.join(gz)}}}")
with open(f"{OUT}/tables/tab_representatives.tex", "w") as f:
    f.write("\n".join(rep_rows) + "\n\\bottomrule\n")
with open(f"{OUT}/tables/matrices.tex", "w") as f:
    f.write("\\begin{itemize}\n" + "\n".join(f"\\item {r}" for r in mat_rows) + "\n\\end{itemize}\n")
json.dump(reps, open(f"{OUT}/representative_codes.json", "w"), indent=1)
print("representatives done")
