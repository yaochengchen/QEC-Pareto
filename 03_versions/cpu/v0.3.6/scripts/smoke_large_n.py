"""Single-seed smoke runs of signal_sa at n=30/40 (feasibility of search at scale)."""
import sys, time, json, gzip
from qecpareto.evaluate import Evaluator
from qecpareto.search import search
n, k, budget, signal = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
r = (n - k) // 2
e = Evaluator(n, r, n - k - r, protection_mode="truncated")
t = time.perf_counter()
res = search(e, "signal_sa", 1009, budget=budget, signal=signal, bank_size=48)
s = res.summary
print(f"n={n} k={k} {signal} budget={budget}: {time.perf_counter()-t:.0f}s appHV={s['application_hv']:.4f} "
      f"pts={s['application_points']} max_d={s['max_d']}")
for c, m in res.application.items:
    print(f"   p_hat={m.p_hat:.3e} [{m.p_hat_upper:.3e}] B*={m.check_total} d={m.d} m={m.multiplicity} F={m.f_coeff}")
print("checkpoints (query, appHV):", [(c['query'], round(c['application_hv'], 4)) for c in s['checkpoints'][::5]])
with gzip.open(f"results/week1_smoke/n{n}_k{k}_{signal}_b{budget}.json.gz", "wt") as f:
    json.dump({"summary": s, "application": [{"code": c.as_dict(), "metrics": m.as_dict()} for c, m in res.application.items]}, f)
