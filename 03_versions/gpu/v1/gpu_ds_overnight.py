#!/usr/bin/env python3
"""Overnight GPU run: truncated degenerate-ML failure with measurement (data-syndrome) noise.

Model (one noisy syndrome round, "strict" data-syndrome model), per CSS sector:
  data error e in F2^n, each bit with prob p; measured check set M (m rows, may be redundant,
  m >= rank); each measured bit flipped with prob q. Observed syndrome s' = M e + f.
  The decoder sees s' and must return the class of e, class(e) = (S_basis e, L e)
  (true syndrome w.r.t. a basis of the full check space + logical class).
  Failure = any residual that is not a stabilizer. Truncated ML over all fault patterns
  (e, f) with |e| + |f| <= W gives  P_hat <= P <= P_hat + tail  (same bracket as qecpareto.failure).
  q = 0 and no measurement columns reduces exactly to Paper 1's code-capacity P_hat_W.
Block failure = 1 - (1 - P_X)(1 - P_Z) (independent sectors).

Stages (results appended to <out>/results.jsonl, resumable: finished keys are skipped):
  S0 selftest  ([[20,4,4]] code capacity vs Paper 1 value; brute force on a tiny code)  - aborts on failure
  S3 Paper 1 certified front codes: min-weight basis + t extra lowest-weight stabilizers
  S2 bivariate-bicycle codes [[72,12,6]], [[90,8,10]], [[108,8,10]]: basis rows vs + redundant rows
  S1 code-capacity GPU timing on [[72,12,6]] W = 4, 5, 6

Usage:  python gpu_ds_overnight.py --fronts certified_fronts.json --out results_gpu_ds [--device cuda:0]
Needs: python >= 3.10, numpy, torch (CUDA). Nothing else.
"""
import argparse, itertools, json, math, os, sys, time
import numpy as np
import torch

P_DATA = 0.01
Q_LIST = (0.01, 0.005)
MAX_PATTERNS = float(os.environ.get("DS_MAX_PATTERNS", 6e8))


# ----------------------------------------------------------------------------- GF(2) (numpy)
def rref(M):
    A = (np.asarray(M, dtype=np.uint8) & 1).copy()
    rows, cols = A.shape
    piv, r = [], 0
    for c in range(cols):
        if r == rows:
            break
        nz = np.nonzero(A[r:, c])[0]
        if nz.size == 0:
            continue
        p = r + nz[0]
        if p != r:
            A[[r, p]] = A[[p, r]]
        mask = A[:, c].astype(bool)
        mask[r] = False
        A[mask] ^= A[r]
        piv.append(c)
        r += 1
    return A[:r], piv


def rank(M):
    return len(rref(M)[1]) if len(M) else 0


def nullspace(M):
    M = np.asarray(M, dtype=np.uint8)
    n = M.shape[1]
    R, piv = rref(M)
    ps = set(piv)
    free = [c for c in range(n) if c not in ps]
    N = np.zeros((len(free), n), dtype=np.uint8)
    for i, f in enumerate(free):
        N[i, f] = 1
        for j, p in enumerate(piv):
            N[i, p] = R[j, f]
    return N


def complement_basis(big, small):
    cur = rref(small)[0]
    out = []
    for row in big:
        test = np.vstack([cur, row[None]])
        if rank(test) > cur.shape[0]:
            cur = rref(test)[0]
            out.append(row)
    return np.array(out, dtype=np.uint8).reshape(-1, big.shape[1])


def independent_rows(H):
    """First maximal set of independent rows of H, in order."""
    out, cur = [], np.zeros((0, H.shape[1]), np.uint8)
    for row in H:
        test = np.vstack([cur, row[None]])
        if rank(test) > cur.shape[0]:
            cur = test
            out.append(row)
    return np.array(out, dtype=np.uint8)


def ints_to_mat(rows, n):
    return np.array([[(int(r) >> j) & 1 for j in range(n)] for r in rows], dtype=np.uint8)


def mat_to_ints(M):
    return [int(sum(1 << j for j in np.nonzero(r)[0])) for r in M]


def logicals(Hx, Hz):
    """Lx spans ker(Hz)/row(Hx) (X logicals); Lz spans ker(Hx)/row(Hz) (Z logicals)."""
    return complement_basis(nullspace(Hz), Hx), complement_basis(nullspace(Hx), Hz)


def sorted_span(H):
    """All nonzero elements of row(H) sorted by (weight, value); needs rank <= ~24."""
    B = rref(H)[0]
    r, n = B.shape
    assert r <= 24 and n <= 63
    rows = np.array(mat_to_ints(B), dtype=np.uint64)
    vals = np.zeros(1, np.uint64)
    for v in rows:
        vals = np.concatenate([vals, vals ^ v])
    vals = vals[1:]
    w = np.bitwise_count(vals)
    o = np.lexsort((vals, w))
    return vals[o], w[o]


def min_basis_plus_extra(H, t):
    """Minimum-weight basis (matroid greedy) followed by the t lowest-weight remaining words."""
    n = H.shape[1]
    vals, w = sorted_span(H)
    r = rank(H)
    piv, chosen, rest = {}, [], []
    for v in vals:
        x = int(v)
        orig = x
        while x:
            b = x & -x
            if b in piv:
                x ^= piv[b]
            else:
                piv[b] = x
                chosen.append(orig)
                break
        if not x:
            rest.append(orig)
        if len(chosen) == r and len(rest) >= t:
            break
    return ints_to_mat(chosen + rest[:t], n)


# ----------------------------------------------------------------------------- BB codes
def bb_code(l, m, A_terms, B_terms):
    def shift(k):
        return np.roll(np.eye(k, dtype=np.int64), 1, axis=1)
    x = np.kron(shift(l), np.eye(m, dtype=np.int64))
    y = np.kron(np.eye(l, dtype=np.int64), shift(m))
    def poly(terms):
        M = np.zeros((l * m, l * m), np.int64)
        for a, b in terms:
            M ^= (np.linalg.matrix_power(x, a % l) @ np.linalg.matrix_power(y, b % m)) % 2
        return M.astype(np.uint8)
    A, B = poly(A_terms), poly(B_terms)
    Hx, Hz = np.hstack([A, B]), np.hstack([B.T, A.T])
    assert not ((Hx.astype(np.int64) @ Hz.T.astype(np.int64)) % 2).any()
    return Hx, Hz


BB = {  # Bravyi et al., Nature 627, 778 (2024)
    "BB72_12_6": (6, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]),
    "BB90_8_10": (15, 3, [(9, 0), (0, 1), (0, 2)], [(0, 0), (2, 0), (7, 0)]),
    "BB108_8_10": (9, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]),
}


# ----------------------------------------------------------------------------- GPU core
def col_ints(M):
    M = np.asarray(M, dtype=np.uint8)
    assert M.shape[0] <= 63, "key needs <= 63 bits"
    return [int(sum(int(M[i, j]) << i for i in range(M.shape[0]))) for j in range(M.shape[1])]


def n_patterns(N, W):
    return sum(math.comb(N, w) for w in range(W + 1))


def sector_ds(Hmeas, Hfull, L, p, q, W, dev):
    """Truncated ML failure of one sector. Hmeas: measured rows; Hfull: full check matrix;
    L: opposite-type logicals (identify the logical class of an error)."""
    n = Hmeas.shape[1]
    m = Hmeas.shape[0]
    Sb = independent_rows(Hfull)
    r, k = Sb.shape[0], L.shape[0]
    assert r + k <= 63 and m <= 63
    with_meas = q > 0
    obs_cols = col_ints(Hmeas)
    cls_cols = [a | (b << r) for a, b in zip(col_ints(Sb), col_ints(L))]
    is_data = [1] * n
    if with_meas:
        obs_cols += [1 << i for i in range(m)]
        cls_cols += [0] * m
        is_data += [0] * m
    N = len(obs_cols)
    npat = n_patterns(N, W)
    if npat > MAX_PATTERNS:
        raise MemoryError(f"{npat:.3g} patterns > DS_MAX_PATTERNS")
    co = torch.tensor(obs_cols, dtype=torch.int64, device=dev)
    cc = torch.tensor(cls_cols, dtype=torch.int64, device=dev)
    cd = torch.tensor(is_data, dtype=torch.int64, device=dev)
    last = torch.full((1,), -1, dtype=torch.int64, device=dev)
    obs = torch.zeros(1, dtype=torch.int64, device=dev)
    cls = torch.zeros(1, dtype=torch.int64, device=dev)
    a = torch.zeros(1, dtype=torch.int64, device=dev)
    O, C, A, Wt = [obs], [cls], [a.to(torch.int8)], [torch.zeros(1, dtype=torch.int8, device=dev)]
    for w in range(1, W + 1):
        cnt = (N - 1 - last)
        tot = int(cnt.sum())
        if tot == 0:
            break
        idx = torch.repeat_interleave(torch.arange(len(last), device=dev), cnt)
        start = torch.cumsum(cnt, 0) - cnt
        off = torch.arange(tot, device=dev) - torch.repeat_interleave(start, cnt)
        j = last[idx] + 1 + off
        del off, start, cnt
        obs = obs[idx] ^ co[j]
        cls = cls[idx] ^ cc[j]
        a = a[idx] + cd[j]
        last = j
        del idx
        O.append(obs); C.append(cls); A.append(a.to(torch.int8))
        Wt.append(torch.full((len(obs),), w, dtype=torch.int8, device=dev))
    del last, obs, cls, a
    obs = torch.cat(O); cls = torch.cat(C); a = torch.cat(A).to(torch.int64); wt = torch.cat(Wt).to(torch.int64)
    del O, C, A, Wt
    b = wt - a
    lp = a * math.log(p) + (n - a) * math.log1p(-p)
    if with_meas:
        lp = lp + b * math.log(q) + (m - b) * math.log1p(-q)
    mass = torch.exp(lp.to(torch.float64))
    del lp, b
    # lexicographic sort by (obs, cls)
    o1 = torch.sort(cls, stable=True).indices
    obs, cls, mass, wt = obs[o1], cls[o1], mass[o1], wt[o1]
    o2 = torch.sort(obs, stable=True).indices
    obs, cls, mass, wt = obs[o2], cls[o2], mass[o2], wt[o2]
    del o1, o2
    new = torch.ones(len(obs), dtype=torch.bool, device=dev)
    new[1:] = (obs[1:] != obs[:-1]) | (cls[1:] != cls[:-1])
    gid = torch.cumsum(new.to(torch.int64), 0) - 1
    G = int(gid[-1]) + 1
    gmass = torch.zeros(G, dtype=torch.float64, device=dev).index_add_(0, gid, mass)
    gobs = obs[new]
    del cls
    snew = torch.ones(G, dtype=torch.bool, device=dev)
    snew[1:] = gobs[1:] != gobs[:-1]
    sid = torch.cumsum(snew.to(torch.int64), 0) - 1
    S = int(sid[-1]) + 1
    smax = torch.zeros(S, dtype=torch.float64, device=dev).scatter_reduce_(0, sid, gmass, "amax", include_self=False)
    ismax = gmass == smax[sid]
    big = torch.full((S,), G, dtype=torch.int64, device=dev)
    win = big.scatter_reduce_(0, sid, torch.where(ismax, torch.arange(G, device=dev), G), "amin", include_self=True)
    winner = torch.zeros(G, dtype=torch.bool, device=dev)
    winner[win] = True
    fail = ~winner[gid]
    F = torch.bincount(wt[fail], minlength=W + 1)[: W + 1].tolist()
    p_hat = float(mass.sum() - smax.sum())
    mm = m if with_meas else 0
    covered = sum(math.comb(n, x) * math.comb(mm, y) * p ** x * (1 - p) ** (n - x) *
                  (q ** y * (1 - q) ** (mm - y) if with_meas else (1.0 if y == 0 else 0.0))
                  for x in range(W + 1) for y in range(W + 1 - x))
    tail = max(0.0, 1.0 - covered)
    return dict(p_hat=max(0.0, p_hat), tail=tail, F=F, patterns=int(len(mass)), syndromes=S)


def block_ds(Hx, Hz, Mx, Mz, p, q, W, dev, Lx=None, Lz=None):
    """X errors: measured Z checks Mz, full Hz, class via Lz.  Z errors: Mx, Hx, Lx."""
    if Lx is None:
        Lx, Lz = logicals(Hx, Hz)
    x = sector_ds(Mz, Hz, Lz, p, q, W, dev)
    z = sector_ds(Mx, Hx, Lx, p, q, W, dev)
    lo = 1 - (1 - x["p_hat"]) * (1 - z["p_hat"])
    hi = 1 - (1 - min(1, x["p_hat"] + x["tail"])) * (1 - min(1, z["p_hat"] + z["tail"]))
    return dict(p_hat=lo, upper=hi, tail_sector=x["tail"], F_X=x["F"], F_Z=z["F"],
                patterns_sector=x["patterns"], cost=int(Mx.sum() + Mz.sum()), m_x=int(Mx.shape[0]), m_z=int(Mz.shape[0]))


# ----------------------------------------------------------------------------- self-tests
def brute_force_sector(Hmeas, Hfull, L, p, q):
    """Independent pure-Python exact ML over all (e, f): returns failure probability."""
    n, m = Hmeas.shape[1], Hmeas.shape[0]
    Sb = independent_rows(Hfull)
    post = {}
    for e in itertools.product((0, 1), repeat=n):
        e = np.array(e, np.uint8)
        pe = np.prod(np.where(e == 1, p, 1 - p))
        se = tuple((Hmeas @ e) % 2)
        cl = (tuple((Sb @ e) % 2), tuple((L @ e) % 2))
        for f in itertools.product((0, 1), repeat=m):
            f = np.array(f, np.uint8)
            pf = np.prod(np.where(f == 1, q, 1 - q))
            s = tuple(np.array(se, np.uint8) ^ f)
            d = post.setdefault(s, {})
            d[cl] = d.get(cl, 0.0) + pe * pf
    return 1.0 - sum(max(d.values()) for d in post.values())


def selftest(dev):
    # 1) code capacity, Paper 1 anchor [[20,4,4]]: P_hat_4 = 4.367355e-3, F = (0,0,30,2120,9578)
    hx = [807169, 477186, 895236, 81672, 187664, 587296, 432960, 1034112]
    hz = [870401, 413954, 890116, 81672, 260112, 643872, 436032, 974464]
    Hx, Hz = ints_to_mat(hx, 20), ints_to_mat(hz, 20)
    r = block_ds(Hx, Hz, Hx, Hz, 0.01, 0.0, 4, dev)
    F = [a + b for a, b in zip(r["F_X"], r["F_Z"])]
    ok1 = abs(r["p_hat"] - 4.367355e-3) < 2e-9 and F == [0, 0, 30, 2120, 9578]
    print(f"[selftest] [[20,4,4]] code capacity P_hat_4={r['p_hat']:.6e} F={F}  {'OK' if ok1 else 'FAIL'}", flush=True)
    # 2) data-syndrome model vs brute force on Steane + one redundant check, W = N (exact)
    h = ints_to_mat([0b1010101, 0b1100110, 0b1111000], 7)
    hr = np.vstack([h, (h[0] ^ h[1])[None]])
    Lx, Lz = logicals(h, h)
    ok2 = True
    for M in (h, hr):
        for q in (0.01, 0.05):
            g = sector_ds(M, h, Lz, 0.03, q, 7 + M.shape[0], dev)["p_hat"]
            bf = brute_force_sector(M, h, Lz, 0.03, q)
            good = abs(g - bf) < 1e-12
            ok2 &= good
            print(f"[selftest] Steane m={M.shape[0]} q={q}: gpu {g:.10e} brute {bf:.10e}  {'OK' if good else 'FAIL'}", flush=True)
    if not (ok1 and ok2):
        sys.exit("selftest failed - not running the experiments")


# ----------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fronts", default="certified_fronts.json")
    ap.add_argument("--out", default="results_gpu_ds")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--stages", default="S0,S3,S2,S1")
    args = ap.parse_args()
    dev = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "results.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                done.add(json.loads(line)["key"])
            except Exception:
                pass
    fout = open(path, "a")
    print(f"device {dev}: {torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'}; torch {torch.__version__}", flush=True)

    def run(key, fn, meta):
        if key in done:
            return
        t = time.time()
        try:
            res = fn()
            status = "ok"
        except (MemoryError, torch.cuda.OutOfMemoryError, RuntimeError) as e:
            res, status = {"error": str(e)[:300]}, "skipped"
            torch.cuda.empty_cache()
        rec = dict(key=key, status=status, seconds=round(time.time() - t, 3), **meta, **res)
        fout.write(json.dumps(rec) + "\n")
        fout.flush()
        done.add(key)
        msg = f"p_hat={res['p_hat']:.4e} upper={res['upper']:.4e} cost={res['cost']}" if status == "ok" else res["error"]
        print(f"{key}: {msg}  [{rec['seconds']}s]", flush=True)

    stages = args.stages.split(",")
    if "S0" in stages:
        selftest(dev)

    if "S3" in stages:
        fronts = json.load(open(args.fronts))
        for cell, obj in fronts.items():
            for i, ent in enumerate(obj["front"]):
                c = ent["code"]
                n = c["n"]
                Hx, Hz = ints_to_mat(c["hx_int"], n), ints_to_mat(c["hz_int"], n)
                Lx, Lz = logicals(Hx, Hz)
                r = min(Hx.shape[0], Hz.shape[0])
                for t in sorted({0, 1, 2, 4, 8, r}):
                    Mx, Mz = min_basis_plus_extra(Hx, t), min_basis_plus_extra(Hz, t)
                    for q in Q_LIST:
                        W = 5
                        meta = dict(stage="S3", cell=cell, idx=i, n=n, k=c["k"], t=t, p=P_DATA, q=q, W=W,
                                    B_star=ent["B_star"], cc_p_lower=ent["p_lower"], cc_p_upper=ent["p_upper"],
                                    found_by=ent.get("found_by"))
                        run(f"S3|{cell}|{i}|t{t}|q{q}|W{W}",
                            lambda: block_ds(Hx, Hz, Mx, Mz, P_DATA, q, W, dev, Lx, Lz), meta)

    if "S2" in stages:
        for name, (l, m_, A, B) in BB.items():
            Hx, Hz = bb_code(l, m_, A, B)
            Lx, Lz = logicals(Hx, Hz)
            bx, bz = independent_rows(Hx), independent_rows(Hz)
            # redundant rows = rows of H not chosen as the basis
            def extra(H, Bm):
                chosen = {tuple(r) for r in Bm}
                return np.array([r for r in H if tuple(r) not in chosen], np.uint8)
            ex, ez = extra(Hx, bx), extra(Hz, bz)
            red = ex.shape[0]
            for W in (4, 5):
                for q in Q_LIST:
                    for t in sorted({0, 1, 2, 3, red}):
                        Mx = np.vstack([bx, ex[:t]]) if t else bx
                        Mz = np.vstack([bz, ez[:t]]) if t else bz
                        meta = dict(stage="S2", code=name, n=Hx.shape[1], t=t, redundant_available=red, p=P_DATA, q=q, W=W)
                        run(f"S2|{name}|t{t}|q{q}|W{W}",
                            lambda: block_ds(Hx, Hz, Mx, Mz, P_DATA, q, W, dev, Lx, Lz), meta)

    if "S1" in stages:
        Hx, Hz = bb_code(*BB["BB72_12_6"])
        Lx, Lz = logicals(Hx, Hz)
        bx, bz = independent_rows(Hx), independent_rows(Hz)
        for W in (4, 5, 6):
            meta = dict(stage="S1", code="BB72_12_6", p=P_DATA, q=0.0, W=W)
            def f():
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t = time.time()
                res = block_ds(Hx, Hz, bx, bz, P_DATA, 0.0, W, dev, Lx, Lz)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                res["gpu_seconds_block"] = time.time() - t
                return res
            run(f"S1|BB72|cc|W{W}", f, meta)
    print("done", flush=True)


if __name__ == "__main__":
    main()
