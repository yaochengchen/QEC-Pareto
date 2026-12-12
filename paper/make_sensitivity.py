"""Build tables/tab_sensitivity.tex and union_fronts_n40.json from ../results/sensitivity and ../results/main_signal_ablation."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "results")
A = json.load(open(f"{R}/sensitivity/night_A_n40_80k/certified_fronts.json"))
M = json.load(open(f"{R}/main_signal_ablation/certified_fronts.json"))


def bracket_front(rows):
    order = sorted(rows, key=lambda r: (r["B_star"], r["p_upper"]))
    keep, best, i = [], float("inf"), 0
    while i < len(order):
        j = i
        while j < len(order) and order[j]["B_star"] == order[i]["B_star"]:
            j += 1
        g = order[i:j]; gmin = min(r["p_upper"] for r in g)
        for r in g:
            if best <= r["p_lower"] or gmin < r["p_lower"]:
                continue
            keep.append(r)
        best = min(best, gmin); i = j
    return keep


union = {}
for cell in ("n40_k2", "n40_k4"):
    rows = {}
    for src, C in (("40k", M), ("80k", A)):
        for r in C[cell]["front"]:
            key = (r["code"]["n"], tuple(r["code"]["hx_int"]), tuple(r["code"]["hz_int"]))
            rr = dict(r); rr["source"] = src; rows.setdefault(key, rr)
    union[cell] = {"front": bracket_front(list(rows.values())), "pool_40k": len(M[cell]["front"]), "pool_80k": len(A[cell]["front"])}
json.dump(union, open(f"{HERE}/union_fronts_n40.json", "w"))

label = {"night_A_n40_80k": "budget $80\\,000$", "night_B_lambda03": "$\\lambda=0.3$", "night_B_lambda30": "$\\lambda=3$",
         "night_C_p0001": "$p=0.001$", "night_C_p003": "$p=0.03$"}
rows = []
for name in label:
    S = json.load(open(f"{R}/sensitivity/{name}/summary.json"))
    cells = {(c["n"], c["k"], c["arm"]): c for c in S["cells"]}
    tests = {(t["cell"], t["comparison"]): t for t in S["tests"]}
    for (n, k) in sorted({(c["n"], c["k"]) for c in S["cells"]}):
        b = [c["budget"] for c in S["cells"] if c["n"] == n][0]
        hv = lambda a: cells[(n, k, a)]["mean_hv"]
        def fmt(t):
            p = t["p_raw"]; ps = "$<10^{-3}$" if p < 1e-3 else f"{p:.3f}"
            return f"{t['mean_diff']:+.4f} & {t['wins']}/{t['losses']} & {ps}"
        tp = tests[(f"n{n}_k{k}_b{b}", "truncated - perlin")]; td = tests[(f"n{n}_k{k}_b{b}", "truncated - distance")]
        rows.append(f"{label[name]} & {n} & {k} & {hv('truncated'):.4f} & {hv('perlin'):.4f} & {hv('distance'):.4f} & {fmt(tp)} & {fmt(td)} \\\\")
os.makedirs(f"{HERE}/tables", exist_ok=True)
open(f"{HERE}/tables/tab_sensitivity.tex", "w").write("\n".join(rows) + "\n\\bottomrule\n")
print("sensitivity table and union fronts written")
