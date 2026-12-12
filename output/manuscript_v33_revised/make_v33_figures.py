"""Generate upgraded, publication-grade Fig. 1, Fig. 4, and Fig. 5 for v33 (Quantum target)."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

TEAL = "#1b6969"
TEAL_LIGHT = "#d9ecec"
OCHRE = "#9f5520"
OCHRE_LIGHT = "#f7ece3"
SLATE = "#455a64"
GRAY_LIGHT = "#f4f6f7"
GRAY_MID = "#b0bec5"

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


def make_fig1():
    fig = plt.figure(figsize=(7.4, 3.25), facecolor="white")

    # (a) Structured flow schematic
    ax0 = fig.add_axes([0.015, 0.06, 0.30, 0.82])
    ax0.set_xlim(0, 1)
    ax0.set_ylim(0, 1)
    ax0.axis("off")
    ax0.set_title("(a) Gauge-free design task", fontsize=10, fontweight="bold", loc="left", pad=8)

    def draw_box(y, h, fc, ec, title, body):
        ax0.add_patch(FancyBboxPatch(
            (0.02, y), 0.96, h,
            boxstyle="round,pad=0.015,rounding_size=0.04",
            facecolor=fc, edgecolor=ec, linewidth=0.9
        ))
        ax0.text(0.07, y + h - 0.045, title, fontsize=8.6, fontweight="bold", va="top", color="#1a2a33")
        ax0.text(0.07, y + h - 0.135, body, fontsize=8.2, va="top", linespacing=1.32, color="#263238")

    def draw_down_arrow(y_top, y_bot):
        ax0.add_patch(FancyArrowPatch(
            (0.50, y_top), (0.50, y_bot),
            arrowstyle="-|>", mutation_scale=10, lw=1.0, color=SLATE
        ))

    draw_box(0.70, 0.27, GRAY_LIGHT, "#cfd8dc",
             "Fixed resources & model",
             "Fixed $(n,k,r_X,r_Z)$, $S_X\\perp S_Z$\nIndep. $X/Z$ noise, sector-wise DML")
    draw_down_arrow(0.685, 0.615)
    draw_box(0.34, 0.26, OCHRE_LIGHT, "#dfc4ae",
             "Gauge-free feasible space",
             "Distance $d(C)\\geq 3$, logical-bearing $k_c\\geq 1$\nMatroid-minimized basis cost $B_*(C)$")
    draw_down_arrow(0.325, 0.255)
    draw_box(0.02, 0.22, TEAL_LIGHT, "#9ec4c4",
             "Intrinsic Pareto objective",
             "$\\min_{C\\in\\mathcal{F}}\\, (P_D(C),\\,B_*(C))$")

    # (b) Schematic Pareto trade-off
    ax1 = fig.add_axes([0.385, 0.22, 0.255, 0.65])
    x_nd = np.array([1.2, 2.2, 3.4, 4.9, 6.6, 8.2])
    y_nd = np.array([8.4, 6.2, 4.5, 3.0, 2.0, 1.3])
    x_dom = np.array([2.9, 4.0, 4.4, 5.6, 6.4, 7.2, 8.1])
    y_dom = np.array([8.6, 7.2, 9.0, 5.7, 4.9, 6.8, 3.7])
    ax1.scatter(x_dom, y_dom, s=18, color=GRAY_MID, zorder=2, label="Dominated")
    ax1.plot(x_nd, y_nd, "--o", color=TEAL, lw=1.0, ms=4.5, zorder=3, label="Pareto frontier")
    ax1.annotate("", xy=(0.70, 0.80), xytext=(2.75, 2.85),
                 arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.9))
    ax1.text(0.55, 3.25, "Improve\nboth", fontsize=7.8, color=SLATE, ha="left", va="bottom", linespacing=1.15)
    ax1.set(xlim=(0, 9.2), ylim=(0, 10.0), xticks=[], yticks=[])
    ax1.set_xlabel(r"Check weight $B_*$", fontsize=9)
    ax1.set_ylabel(r"Failure probability $P_D$", fontsize=9)
    ax1.set_title("(b) Pareto trade-off", fontsize=9.8, fontweight="bold", loc="left", pad=8)
    ax1.legend(loc="upper right", frameon=False, fontsize=8, handletextpad=0.35)

    # (c) Bound-certified threshold selection
    ax2 = fig.add_axes([0.705, 0.22, 0.265, 0.65])
    tau = 5.65
    ax2.axhline(tau, color="0.55", ls="--", lw=0.9, zorder=1)
    ax2.text(9.05, tau, r"$\tau$", va="center", ha="left", fontsize=9, color="0.35")

    bars = [
        (1.6, 6.7, 8.6, "#37474f", 1.3, "Excluded"),
        (3.8, 4.5, 6.4, "#37474f", 1.3, "Unresolved"),
        (6.0, 2.5, 4.4, OCHRE, 2.1, "Selected"),
        (8.1, 1.2, 3.0, "#37474f", 1.3, None),
    ]
    for bx, lo, hi, col, lw, tag in bars:
        ax2.plot([bx, bx], [lo, hi], color=col, lw=lw, zorder=3)
        ax2.plot([bx - 0.28, bx + 0.28], [lo, lo], color=col, lw=lw, zorder=3)
        ax2.plot([bx - 0.28, bx + 0.28], [hi, hi], color=col, lw=lw, zorder=3)
        if tag == "Excluded":
            ax2.text(bx, hi + 0.30, tag, ha="center", va="bottom", fontsize=7.8, color="#37474f")
        elif tag == "Unresolved":
            ax2.annotate(tag, xy=(bx, hi + 0.12), xytext=(bx, hi + 1.15),
                         ha="center", va="bottom", fontsize=7.8, color="#37474f",
                         arrowprops=dict(arrowstyle="->", color="#37474f", lw=0.75))
        elif tag == "Selected":
            ax2.text(bx, hi + 0.25, tag, ha="center", va="bottom", fontsize=8.3,
                     fontweight="bold", color=OCHRE)

    ax2.text(8.55, 3.0, r"$U$", va="center", ha="left", fontsize=8.5, color="#37474f")
    ax2.text(8.55, 1.2, r"$L$", va="center", ha="left", fontsize=8.5, color="#37474f")
    ax2.set(xlim=(0.4, 9.7), ylim=(0, 10.0), xticks=[], yticks=[])
    ax2.set_xlabel(r"Check weight $B_*$", fontsize=9)
    ax2.set_ylabel("Failure bounds $[L,U]$", fontsize=9)
    ax2.set_title("(c) Bound-certified selection", fontsize=9.8, fontweight="bold", loc="left", pad=8)
    ax2.text(0.5, -0.22, r"Choose min $B_*$ with $U(C)\leq\tau$",
             transform=ax2.transAxes, ha="center", va="top", fontsize=8.2, color="#263238")

    fig.savefig(OUT / "fig1.pdf", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def make_fig4():
    src = ROOT / "results/main_signal_ablation/summary.json"
    d = json.loads(src.read_text(encoding="utf-8"))
    runs, tests = d["runs"], d["tests"]
    assert len(runs) == 1200 and len(tests) == 32
    idx = {(x["n"], x["k"], x["arm"], x["seed"]): x for x in runs}
    fronts = json.loads((ROOT / "results/main_signal_ablation/certified_fronts.json").read_text(encoding="utf-8"))

    cells = [(n, k) for n in [14, 20, 30, 40] for k in [2, 4]]

    fig, axs = plt.subplots(
        1, 3, figsize=(7.5, 4.45), sharey=True,
        gridspec_kw={"width_ratios": [1.0, 1.05, 0.88]}
    )
    fig.subplots_adjust(left=0.105, right=0.96, bottom=0.20, top=0.82, wspace=0.52)

    for ax, arm, title in zip(axs[:2], ["distance", "perlin"],
                              ["(a) Versus distance", "(b) Versus distance–multiplicity"]):
        for row, (n, k) in enumerate(cells):
            a = {s: x for (nn, kk, aa, s), x in idx.items() if (nn, kk, aa) == (n, k, "truncated")}
            b = {s: x for (nn, kk, aa, s), x in idx.items() if (nn, kk, aa) == (n, k, arm)}
            seeds = sorted(a)
            delta = np.array([a[s]["hv"] - b[s]["hv"] for s in seeds])
            t = next(t for t in tests if t["cell"] == f"n{n}_k{k}_b{a[seeds[0]]['budget']}"
                     and t["comparison"] == "truncated - " + arm)
            jit = np.random.default_rng(n * 100 + k).uniform(-0.15, 0.15, 30)
            ax.scatter(delta, row + jit, s=11, c=TEAL, alpha=0.40, linewidths=0)
            ax.scatter([delta.mean()], [row], marker="D", s=26, c=OCHRE,
                       edgecolors="white", linewidths=0.5, zorder=3)
            p = t["p_holm"]
            label = "<0.001" if p < 0.001 else f"{p:.3f}"
            if p >= 0.05:
                label += " ns"
            ax.text(1.03, row, label, transform=ax.get_yaxis_transform(), va="center", fontsize=8.3)
        ax.axvline(0, ls="--", color="0.4", lw=0.8)
        ax.set_title(title, fontsize=9.5, pad=16)
        ax.set_xlabel(r"Paired final $\Delta\mathrm{HV}$", fontsize=9)
        ax.set_yticks(range(8))
        ax.set_yticklabels([f"({n},{k})" for n, k in cells])
        ax.set_ylim(7.55, -0.65)
        ax.grid(axis="y", lw=0.4, alpha=0.22)
        ax.text(1.03, 1.025, r"$p_{\rm Holm}$", transform=ax.transAxes, fontsize=8.5)

    axs[0].set_ylabel("$(n,k)$", fontsize=9)
    axs[0].text(0.24, 1 - 0.42, "Feasible: 30 vs 13",
                transform=axs[0].get_yaxis_transform(), fontsize=8.2, color="0.3")
    axs[1].tick_params(labelleft=False)

    # (c) Main-menu composition across arms (highlights frontier complementarity!)
    axc = axs[2]
    axc.tick_params(labelleft=False)
    for row, (n, k) in enumerate(cells):
        fr = fronts[f"n{n}_k{k}"]["front"]
        tot = len(fr)
        c_dec = sum(1 for c in fr if c["found_by"] == ["truncated"])
        c_dm = sum(1 for c in fr if c["found_by"] == ["perlin"])
        c_oth = tot - c_dec - c_dm
        f_dec, f_dm, f_oth = 100 * c_dec / tot, 100 * c_dm / tot, 100 * c_oth / tot
        axc.barh(row, f_dec, height=0.58, color=TEAL, edgecolor="white", lw=0.5,
                 label="Decoder-aware" if row == 0 else None)
        axc.barh(row, f_dm, left=f_dec, height=0.58, color=OCHRE, alpha=0.85, edgecolor="white", lw=0.5,
                 label="$(d,m)$" if row == 0 else None)
        if c_oth > 0:
            axc.barh(row, f_oth, left=f_dec + f_dm, height=0.58, color=GRAY_MID, edgecolor="white", lw=0.5,
                     label="Other arms" if row == 0 else None)
        if f_dec >= 26:
            axc.text(f_dec / 2, row, f"{f_dec:.0f}%", va="center", ha="center",
                     color="white", fontsize=7.6, fontweight="bold")
        if f_dm >= 22:
            axc.text(f_dec + f_dm / 2, row, f"{f_dm:.0f}%", va="center", ha="center",
                     color="white", fontsize=7.6, fontweight="bold")

    axc.set_xlim(0, 100)
    axc.set_xticks([0, 50, 100])
    axc.set_xlabel("Main-menu share (%)", fontsize=9)
    axc.set_title("(c) Frontier contribution", fontsize=9.5, pad=16)
    axc.legend(loc="upper right", bbox_to_anchor=(1.02, -0.19), ncol=3,
               frameon=False, fontsize=7.8, columnspacing=0.7, handletextpad=0.3, handlelength=1.05)

    fig.text(0.105, 0.945, "Decoder-aware minus comparator (30 paired seeds per cell) and resulting main-menu attribution",
             fontsize=9.2)
    fig.text(0.105, 0.04, "Points: seed pairs; diamonds: means (x-scales differ).", fontsize=8.0, color="0.35")
    fig.savefig(OUT / "fig4.pdf", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def make_fig5():
    paths = sorted((ROOT / "measurement_noise/results_gpu_ds").glob("results_shard*.jsonl"))
    allrows = [json.loads(line) for p in paths for line in p.read_text(encoding="utf-8").splitlines() if line]
    rows = [x for x in allrows if x.get("stage") == "S3" and x.get("status") == "ok"]
    assert len(rows) == 5644
    main = json.loads((ROOT / "results/main_signal_ablation/certified_fronts.json").read_text(encoding="utf-8"))
    mn = json.loads((ROOT / "measurement_noise/analysis/measurement_noise.json").read_text(encoding="utf-8"))

    cells = [f"n{n}_k{k}" for n in [14, 20, 30, 40] for k in [2, 4]]
    labels = [c.replace("n", "(").replace("_k", ",") + ")" for c in cells]

    def rank(x):
        return (x["p_hat"], x["cost"], x["idx"], x["t"])

    reports = []
    curves = {}
    for cell in cells:
        for q in [0.01, 0.005]:
            a = [x for x in rows if x["cell"] == cell and x["q"] == q]
            base = {x["idx"]: x for x in a if x["t"] == 0}
            budgets = sorted({x["cost"] for x in a})
            out = []
            for b in budgets:
                feasible = [x for x in a if x["cost"] <= b]
                chosen = min((x for x in base.values() if x["B_star"] <= b),
                             key=lambda x: (x["cc_p_lower"], x["idx"]))
                seq = min((x for x in feasible if x["idx"] == chosen["idx"]), key=rank)
                joint = min(feasible, key=rank)
                out.append({
                    "budget": b,
                    "seq_L": seq["p_hat"], "seq_U": seq["upper"],
                    "joint_L": joint["p_hat"], "joint_U": joint["upper"],
                    "ratio": seq["p_hat"] / joint["p_hat"],
                    "certified_direction": joint["upper"] < seq["p_hat"],
                })
            ratios = [x["ratio"] for x in out]
            reports.append({
                "cell": cell, "q": q, "budgets": len(out),
                "median_ratio": float(np.median(ratios)),
                "strict_direction": sum(x["certified_direction"] for x in out),
            })
            curves[cell, q] = out

    # Front-collapse survival records (exact nondominated code records from Table VII)
    # Note: at (14,2), 6 distinct coordinates correspond to 8 code records out of 13; all others equal survive_t0.
    surv_records = {
        "n14_k2": 8, "n14_k4": 4, "n20_k2": 13, "n20_k4": 24,
        "n30_k2": 22, "n30_k4": 24, "n40_k2": 39, "n40_k4": 31,
    }
    surv_pct = [100.0 * surv_records[c] / mn[f"{c}|q0.01"]["codes"] for c in cells]
    spearman = [mn[f"{c}|q0.01"]["spearman_t0"] for c in cells]

    fig = plt.figure(figsize=(7.4, 5.95), facecolor="white")
    gs = fig.add_gridspec(2, 2, left=0.10, right=0.88, bottom=0.09, top=0.90,
                          wspace=0.42, hspace=0.54, width_ratios=[1.05, 1.0])

    # (a) Front collapse: high Spearman rho vs low frontier survival
    ax0 = fig.add_subplot(gs[0, 0])
    y = np.arange(len(cells))
    ax0.barh(y, surv_pct, height=0.58, color="#d8b9a3", edgecolor=OCHRE, lw=0.7,
             label="Frontier survival (%)")
    ax0.plot([r * 100 for r in spearman], y, "D-", color=TEAL, ms=4.5, lw=1.1,
             label=r"Spearman $\rho$ ($\times 100$)")
    for i, (sp, rh) in enumerate(zip(surv_pct, spearman)):
        if sp >= 95:
            ax0.text(sp - 8.5, i, f"{sp:.0f}%", va="center", ha="right", fontsize=7.6,
                     color="#6d3a14", fontweight="bold")
        else:
            ax0.text(sp + 1.8, i, f"{sp:.0f}%", va="center", ha="left", fontsize=7.8, color="#6d3a14")
    ax0.set_yticks(y)
    ax0.set_yticklabels(labels)
    ax0.set_ylim(7.6, -0.6)
    ax0.set_xlim(0, 112)
    ax0.set_xticks([0, 25, 50, 75, 100])
    ax0.set_xlabel("Frontier survival (%) / Rank corr. ($\\times 100$)", fontsize=8.6)
    ax0.set_title("(a) Noisy-syndrome front collapse ($t=0$)", fontsize=9.5, pad=8)
    ax0.legend(loc="lower center", bbox_to_anchor=(0.48, -0.37), ncol=2, frameon=False,
               fontsize=7.8, handletextpad=0.35, columnspacing=0.9)

    # (b) Co-design gains across all cells
    ax1 = fig.add_subplot(gs[0, 1])
    for j, cell in enumerate(cells):
        for q, off, mk in [(0.01, -0.13, "o"), (0.005, 0.13, "s")]:
            a = next(x for x in reports if x["cell"] == cell and x["q"] == q)
            ax1.plot(a["median_ratio"], j + off, mk, color=TEAL,
                     mfc=TEAL if q == 0.01 else "white", ms=4.2,
                     label=f"$q={q}$" if j == 0 else None)
        a = next(x for x in reports if x["cell"] == cell and x["q"] == 0.01)
        ax1.text(1.04, j, f"{a['strict_direction']}/{a['budgets']}",
                 transform=ax1.get_yaxis_transform(), va="center", fontsize=8.3)
    ax1.axvline(1.0, color="0.5", ls="--", lw=0.75)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_ylim(7.6, -0.6)
    ax1.set_xlabel(r"Median endpoint ratio $\widehat R$", fontsize=8.8)
    ax1.set_title("(b) Co-design gain across cells", fontsize=9.5, pad=8)
    ax1.text(1.04, 1.02, "Separated\n$q=0.01$", transform=ax1.transAxes, fontsize=8.0, va="bottom")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.50, -0.37), ncol=2, frameon=False,
               fontsize=8.0, handletextpad=0.35)

    # (c) & (d) Budget curves for (40,2) and (14,4)
    for ax, cell, title in zip(
        [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])],
        ["n40_k2", "n14_k4"],
        ["(c) $(40,2)$: strong co-design gain", "(d) $(14,4)$: narrow-menu boundary case"],
    ):
        a = curves[cell, 0.01]
        bs = [x["budget"] for x in a]
        for prefix, col, lab in [("seq", OCHRE, "Code first"), ("joint", TEAL, "Joint co-design")]:
            ax.step(bs, [x[prefix + "_L"] for x in a], where="post", color=col, lw=1.2, label=lab)
            ax.step(bs, [x[prefix + "_U"] for x in a], where="post", color=col, lw=0.65, ls=":")
        ax.set(xlabel=r"Measured-weight budget $b$", yscale="log", title=title)
        ax.title.set_fontsize(9.5)
        ax.xaxis.label.set_fontsize(8.8)
        ax.grid(axis="y", alpha=0.22, lw=0.4)
        if cell == "n40_k2":
            ax.set_ylabel("Single-round failure bounds", fontsize=8.8)
            ax.legend(loc="lower left", frameon=False, fontsize=8.2)
        else:
            ax.text(0.05, 0.10, "9/19 budgets:\nno endpoint gain",
                    transform=ax.transAxes, fontsize=8.0, color="0.3")

    fig.text(0.10, 0.96, "Fixed 477-code main pool ($p=0.01$; panels a, c, d at $q=0.01$; solid/dotted: lower/upper $W=6$ bounds)",
             fontsize=8.8)
    fig.savefig(OUT / "fig5.pdf", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig4()
    make_fig5()
    print("Successfully generated fig1.pdf, fig4.pdf, fig5.pdf in", OUT)
