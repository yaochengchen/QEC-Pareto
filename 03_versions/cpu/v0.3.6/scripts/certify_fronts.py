"""Certify pooled fronts of a run_grid result directory.

    python scripts/certify_fronts.py results/week2_phaseA [--W 6] [--workers N]

Only codes that are not already dominated under the search-time W=4 brackets
are re-scored (a W=6 bracket lies inside the W=4 bracket, so that pre-filter
cannot remove a certified front point); re-scoring runs in parallel.

For every cell, the union of all application-archive codes is re-scored:
n <= 20 with the exact 2^n DML decoder (P_D exact), larger n with the
truncated decoder at weight W (default 6; certified bracket
p_hat <= P_D <= p_hat + tail).  B_* is recomputed exactly and the component
constraint re-checked.  The certified front is then recomputed from the
re-scored values and written to <dir>/certified_fronts.json / .md.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, glob, gzip, json, time
from collections import defaultdict
from multiprocessing import Pool
from qecpareto.code import CSSCode
from qecpareto.decoder import logical_failure
from qecpareto.failure import truncated_failure
from qecpareto.gf2 import minimum_weight_basis
from qecpareto.components import trivial_component_count, components

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("--W", type=int, default=6)
ap.add_argument("--exact-up-to", type=int, default=20)
ap.add_argument("--workers", type=int, default=max(1, min(32, (os.cpu_count() or 2) // 4)))
a = ap.parse_args()


def rescore(args):
    code_dict, n, W, exact_up_to = args
    c = CSSCode.from_dict(code_dict)
    if trivial_component_count(c):
        return None
    gx, gz = minimum_weight_basis(c.hx), minimum_weight_basis(c.hz)
    B = sum(v.bit_count() for v in (*gx, *gz))
    if n <= exact_up_to:
        P = logical_failure(c, [.01])[0]["p_L"]
        lo, hi, F, Wu = P, P, None, None
    else:
        t = truncated_failure(c, W=W)
        lo, hi, F, Wu = t["p_hat"], t["upper"], t["F"], W
    return {"code": code_dict, "B_star": B, "p_lower": lo, "p_upper": hi, "F": F, "W": Wu,
            "components": [x["k"] for x in components(c)],
            "gx_weights": sorted(v.bit_count() for v in gx), "gz_weights": sorted(v.bit_count() for v in gz)}


pool = defaultdict(dict)
for path in glob.glob(os.path.join(a.src, "*.json.gz")):
    with gzip.open(path, "rt") as f:
        d = json.load(f)
    s = d["summary"]
    for x in d["application"]:
        m = x["metrics"]
        key = (x["code"]["n"], tuple(x["code"]["hx_int"]), tuple(x["code"]["hz_int"]))
        e = pool[(s["n"], s["k"])].setdefault(key, {"code": x["code"], "found_by": set(), "search_p_hat": m["p_hat"],
                                                   "lo4": m["p_hat"], "hi4": m["p_hat_upper"], "B": m["check_total"]})
        e["found_by"].add(s["signal"] or s["method"])

def bracket_front(items, lo, hi, B):
    """O(N log N) non-dominated filter with brackets: item e is dominated iff some o has
    hi(o) <= lo(e) and B(o) <= B(e) with one inequality strict."""
    order = sorted(range(len(items)), key=lambda i: (B(items[i]), hi(items[i])))
    keep, best_hi_below, i = [], float("inf"), 0
    while i < len(order):
        j = i
        while j < len(order) and B(items[order[j]]) == B(items[order[i]]):
            j += 1
        group = order[i:j]
        group_min_hi = min(hi(items[g]) for g in group)
        for g in group:
            e = items[g]
            if best_hi_below <= lo(e) or group_min_hi < lo(e):
                continue
            keep.append(e)
        best_hi_below = min(best_hi_below, group_min_hi)
        i = j
    return keep


out, lines = {}, []
for (n, k), codes in sorted(pool.items()):
    tic = time.perf_counter()
    entries = list(codes.values())
    # exact pre-filter on the search-time (W=4) brackets
    cand = bracket_front(entries, lambda e: e["lo4"], lambda e: e["hi4"], lambda e: e["B"])
    print(f"n={n}, k={k}: {len(entries)} pooled codes, {len(cand)} candidates after W=4 pre-filter; re-scoring with {a.workers} workers", flush=True)
    with Pool(a.workers) as pw:
        scored = pw.map(rescore, [(e["code"], n, a.W, a.exact_up_to) for e in cand], chunksize=1)
    rows = []
    for e, r in zip(cand, scored):
        if r is None:
            continue
        r["search_p_hat"] = e["search_p_hat"]; r["found_by"] = sorted(e["found_by"])
        rows.append(r)
    # certified dominance: point i is dominated if some j has p_upper_j <= p_lower_i and B_j <= B_i (strict somewhere)
    front = bracket_front(rows, lambda r: r["p_lower"], lambda r: r["p_upper"], lambda r: r["B_star"])
    front.sort(key=lambda r: (r["B_star"], r["p_lower"]))
    out[f"n{n}_k{k}"] = {"pool": len(entries), "candidates": len(rows), "front": front}
    lines.append(f"## n={n}, k={k}: {len(entries)} pooled codes, {len(rows)} candidates re-scored, {len(front)} certified front points "
                 f"({'exact DML' if n <= a.exact_up_to else f'W={a.W} bracket'}; {time.perf_counter()-tic:.0f}s)")
    lines.append("| B_* | P_D lower | P_D upper | d-ish F | found by |")
    lines.append("|---|---|---|---|---|")
    for r in front:
        lines.append(f"| {r['B_star']} | {r['p_lower']:.4e} | {r['p_upper']:.4e} | {r['F']} | {','.join(r['found_by'])} |")
    print(lines[-len(front) - 3], flush=True)
with open(os.path.join(a.src, "certified_fronts.json"), "w") as f:
    json.dump(out, f)
with open(os.path.join(a.src, "certified_fronts.md"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("written", os.path.join(a.src, "certified_fronts.{json,md}"))
