#!/usr/bin/env python3
"""Merge results_gpu_ds/results_shard*.jsonl and print the key tables (also writes summary.md)."""
import glob, json, os, sys
from collections import defaultdict

out = sys.argv[1] if len(sys.argv) > 1 else "results_gpu_ds"
recs = {}
for path in sorted(glob.glob(os.path.join(out, "results_shard*.jsonl"))):
    for line in open(path):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("status") == "ok" or r["key"] not in recs:
            recs[r["key"]] = r
R = list(recs.values())
lines = []
P = lines.append
ok = [r for r in R if r["status"] == "ok"]
P(f"# GPU data-syndrome run: {len(ok)} ok, {len(R) - len(ok)} skipped\n")
for r in R:
    if r["status"] != "ok":
        P(f"- skipped {r['key']}: {r.get('error')}")

cc = [r for r in ok if r["stage"] == "S3cc"]
if cc:
    worst = max(r["cc_rel_diff"] for r in cc)
    nb = sum(1 for r in cc if not r["B_star_match"])
    P(f"\n## Validation: code capacity vs certified Paper 1 fronts\n{len(cc)} codes, worst relative difference {worst:.2e}, "
      f"B_* mismatches {nb}  -> {'PASS' if worst < 1e-8 and nb == 0 else 'CHECK'}")

s3 = [r for r in ok if r["stage"] == "S3"]
if s3:
    P("\n## S3: Paper 1 fronts under measurement noise (median over front codes of each cell)")
    P("| cell | q | t | median cost | median P_hat | median P_hat / P_cc | max bracket width |")
    P("|---|---|---|---|---|---|---|")
    ccp = {(r["cell"], r["idx"]): r["p_hat"] for r in cc}
    g = defaultdict(list)
    for r in s3:
        g[(r["cell"], r["q"], r["t"])].append(r)
    med = lambda v: sorted(v)[len(v) // 2]
    for (cell, q, t), v in sorted(g.items()):
        ratio = [r["p_hat"] / r["cc_p_lower"] for r in v]
        P(f"| {cell} | {q} | {t} | {med([r['cost'] for r in v])} | {med([r['p_hat'] for r in v]):.3e} | "
          f"{(med(ratio) if ratio else float('nan')):.2f} | {max(r['upper'] - r['p_hat'] for r in v):.1e} |")

s2 = [r for r in ok if r["stage"] == "S2"]
if s2:
    P("\n## S2: BB codes, basis + t redundant rows")
    P("| code | W | q | rows t | cost | P_hat | upper | F_X | sec |")
    P("|---|---|---|---|---|---|---|---|---|")
    for r in sorted(s2, key=lambda r: (r["code"], r["W"], r["q"], r["t_rows"])):
        P(f"| {r['code']} | {r['W']} | {r['q']} | {r['t_rows']} | {r['cost']} | {r['p_hat']:.4e} | {r['upper']:.4e} | {r['F_X']} | {r['seconds']} |")

s1 = [r for r in ok if r["stage"] == "S1"]
if s1:
    P("\n## S1: [[72,12,6]] code capacity GPU timing")
    P("| W | P_hat | upper | patterns/sector | block seconds |")
    P("|---|---|---|---|---|")
    for r in sorted(s1, key=lambda r: r["W"]):
        P(f"| {r['W']} | {r['p_hat']:.4e} | {r['upper']:.4e} | {r['patterns_X']:,} | {r['block_seconds']:.2f} |")

# quick verdict: does measuring extra low-weight checks help? (q = p)
if s3:
    P("\n## Quick verdict: median P_hat(t) / P_hat(t=0) at q = p (per cell; < 1 means redundancy helps)")
    base = {(r["cell"], r["idx"]): r["p_hat"] for r in s3 if r["t"] == 0 and r["q"] == 0.01}
    g2 = defaultdict(list)
    for r in s3:
        if r["q"] == 0.01 and r["t"] > 0 and (r["cell"], r["idx"]) in base:
            g2[(r["cell"], "t=r" if r["t"] == r.get("r") else f"t={r['t']}")].append(r["p_hat"] / base[(r["cell"], r["idx"])])
    for (cell, t), v in sorted(g2.items()):
        P(f"- {cell} {t}: median ratio {sorted(v)[len(v)//2]:.3f} over {len(v)} codes")
    rat = [r["p_hat"] / r["cc_p_lower"] for r in s3 if r["t"] == 0 and r["q"] == 0.01]
    if rat:
        P(f"- measurement noise penalty (basis only, q = p): median P_hat / P_cc = {sorted(rat)[len(rat)//2]:.1f} over {len(rat)} codes")

# novelty-critical check: does the code-capacity front survive measurement noise?
def nondominated(pts):
    """pts: list of (cost, P, tag); returns set of tags not strictly dominated."""
    keep = set()
    for c, p, tag in pts:
        if not any((c2 <= c and p2 <= p) and (c2 < c or p2 < p) for c2, p2, _ in pts):
            keep.add(tag)
    return keep
if s3:
    P("\n## Front reordering under measurement noise (q = p)")
    P("| cell | codes | Spearman(P_cc, P_ds t=0) | cc-front codes still non-dominated (B*, P_ds t=0) | codes on joint front (cost, P_ds) over all t |")
    P("|---|---|---|---|---|")
    by = defaultdict(list)
    for r in s3:
        if r["q"] == 0.01:
            by[r["cell"]].append(r)
    for cell, v in sorted(by.items()):
        t0 = {r["idx"]: r for r in v if r["t"] == 0}
        if len(t0) < 3:
            continue
        idx = sorted(t0)
        a = [t0[i]["cc_p_lower"] for i in idx]; b = [t0[i]["p_hat"] for i in idx]
        rk = lambda x: {i: k for k, i in enumerate(sorted(range(len(x)), key=lambda j: x[j]))}
        ra, rb = rk(a), rk(b); nn = len(idx)
        rho = 1 - 6 * sum((ra[j] - rb[j]) ** 2 for j in range(nn)) / (nn * (nn * nn - 1))
        surv = nondominated([(t0[i]["B_star"], t0[i]["p_hat"], i) for i in idx])
        joint = nondominated([(r["cost"], r["p_hat"], (r["idx"], r["t"])) for r in v])
        jcodes = sorted({i for i, _ in joint})
        P(f"| {cell} | {nn} | {rho:.2f} | {len(surv)}/{nn} | {len(jcodes)} codes, {len(joint)} (code,t) points |")

text = "\n".join(lines)
print(text)
open(os.path.join(out, "summary.md"), "w").write(text + "\n")
