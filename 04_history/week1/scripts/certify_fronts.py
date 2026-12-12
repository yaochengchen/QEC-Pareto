"""Certify pooled fronts of a run_grid result directory.

    python scripts/certify_fronts.py results/week2_phaseA [--W 6]

For every cell, the union of all application-archive codes is re-scored:
n <= 20 with the exact 2^n DML decoder (P_D exact), larger n with the
truncated decoder at weight W (default 6; certified bracket
p_hat <= P_D <= p_hat + tail).  B_* is recomputed exactly and the component
constraint re-checked.  The certified front is then recomputed from the
re-scored values and written to <dir>/certified_fronts.json / .md.
"""
import argparse, glob, gzip, json, os, time
from collections import defaultdict
from qecpareto.code import CSSCode
from qecpareto.decoder import logical_failure
from qecpareto.failure import truncated_failure
from qecpareto.gf2 import minimum_weight_basis
from qecpareto.components import trivial_component_count, components

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("--W", type=int, default=6)
ap.add_argument("--exact-up-to", type=int, default=20)
a = ap.parse_args()

pool = defaultdict(dict)
for path in glob.glob(os.path.join(a.src, "*.json.gz")):
    with gzip.open(path, "rt") as f:
        d = json.load(f)
    s = d["summary"]
    for x in d["application"]:
        c = CSSCode.from_dict(x["code"])
        pool[(s["n"], s["k"])].setdefault(c.key, {"code": c, "found_by": set(), "search_p_hat": x["metrics"]["p_hat"]})
        pool[(s["n"], s["k"])][c.key]["found_by"].add(s["signal"] or s["method"])

out, lines = {}, []
for (n, k), codes in sorted(pool.items()):
    tic = time.perf_counter()
    rows = []
    for key, e in codes.items():
        c = e["code"]
        if trivial_component_count(c):
            continue
        gx, gz = minimum_weight_basis(c.hx), minimum_weight_basis(c.hz)
        B = sum(v.bit_count() for v in (*gx, *gz))
        if n <= a.exact_up_to:
            P = logical_failure(c, [.01])[0]["p_L"]
            lo, hi, F, W = P, P, None, None
        else:
            t = truncated_failure(c, W=a.W)
            lo, hi, F, W = t["p_hat"], t["upper"], t["F"], a.W
        rows.append({"code": c.as_dict(), "B_star": B, "p_lower": lo, "p_upper": hi, "F": F, "W": W,
                     "search_p_hat": e["search_p_hat"], "found_by": sorted(e["found_by"]),
                     "components": [x["k"] for x in components(c)],
                     "gx_weights": sorted(v.bit_count() for v in gx), "gz_weights": sorted(v.bit_count() for v in gz)})
    # certified dominance: point i is dominated if some j has p_upper_j <= p_lower_i and B_j <= B_i (strict somewhere)
    front = [r for r in rows if not any((o["p_upper"] <= r["p_lower"] and o["B_star"] <= r["B_star"]
                                         and (o["p_upper"] < r["p_lower"] or o["B_star"] < r["B_star"])) for o in rows)]
    front.sort(key=lambda r: (r["B_star"], r["p_lower"]))
    out[f"n{n}_k{k}"] = {"pool": len(rows), "front": front}
    lines.append(f"## n={n}, k={k}: {len(rows)} feasible pooled codes, {len(front)} certified front points "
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
