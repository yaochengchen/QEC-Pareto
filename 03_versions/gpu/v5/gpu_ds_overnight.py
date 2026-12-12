#!/usr/bin/env python3
"""Overnight GPU run: truncated degenerate-ML failure with measurement (data-syndrome) noise.

Model (one noisy syndrome round, "strict" data-syndrome model), per CSS sector:
  data error e in F2^n, each bit flipped with prob p; measured check set M (m rows, may be
  redundant, m >= rank); each measured bit flipped with prob q. Observed syndrome s' = M e + f.
  The decoder sees s' and returns a class of e, class(e) = (S_basis e, L e) = true syndrome
  w.r.t. a basis of the full check space + logical class. Failure = residual not a stabilizer.
  Truncated ML over all fault patterns (e, f) with |e| + |f| <= W gives
      P_hat <= P <= P_hat + tail      (same bracket as qecpareto.failure).
  q = 0 (no measurement columns) reduces exactly to Paper 1's code-capacity P_hat_W.
Block failure = 1 - (1 - P_X)(1 - P_Z) (independent sectors).

Jobs (one JSON line each in <out>/results_shard<i>.jsonl; resumable, finished keys are skipped):
  S3cc  Paper 1 certified front codes, code capacity, W = 6 (n >= 30) or W = n (n <= 20):
        must reproduce the certified P_D (validation of this code on 477 codes).
  S3    the same codes, measured set = min-weight basis + t extra lowest-weight stabilizers,
        q in {p, p/2}, W = 6.
  S2    BB [[72,12,6]], [[90,8,10]], [[108,8,10]]: basis rows + t of the redundant rows, W = 4, 5.
  S1    [[72,12,6]] code capacity W = 4, 5, 6 (GPU timing).

Usage (one process per GPU):
  python gpu_ds_overnight.py --shard I --nshards 8 --device cuda:0   (with CUDA_VISIBLE_DEVICES=I)
  run.sh starts all 8.  summarize.py merges the shard files.
Needs numpy and torch with CUDA.
"""
import argparse, glob, itertools, json, math, os, sys, time
import numpy as np
import torch

P_DATA = 0.01
Q_LIST = (0.01, 0.005)
MAX_PATTERNS = float(os.environ.get("DS_MAX_PATTERNS", 1.0e9))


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
    """First maximal set of independent rows of H, in order (indices)."""
    idx, cur = [], np.zeros((0, H.shape[1]), np.uint8)
    for i, row in enumerate(H):
        test = np.vstack([cur, row[None]])
        if rank(test) > cur.shape[0]:
            cur = test
            idx.append(i)
    return idx


def ints_to_mat(rows, n):
    return np.array([[(int(r) >> j) & 1 for j in range(n)] for r in rows], dtype=np.uint8).reshape(-1, n)


def mat_to_ints(M):
    return [int(sum(1 << int(j) for j in np.nonzero(r)[0])) for r in M]


def logicals(Hx, Hz):
    """Lx spans ker(Hz)/row(Hx) (X logicals); Lz spans ker(Hx)/row(Hz) (Z logicals)."""
    return complement_basis(nullspace(Hz), Hx), complement_basis(nullspace(Hx), Hz)


def min_basis_plus_extra(H, t):
    """Minimum-weight basis of row(H) (matroid greedy over the full span, sorted by
    (weight, value)) followed by the t lowest-weight remaining span elements."""
    n = H.shape[1]
    B = rref(H)[0]
    r = B.shape[0]
    assert r <= 24 and n <= 63
    vals = np.zeros(1, np.uint64)
    for v in mat_to_ints(B):
        vals = np.concatenate([vals, vals ^ np.uint64(v)])
    vals = vals[1:]
    w = np.bitwise_count(vals)
    vals = vals[np.lexsort((vals, w))]
    piv, chosen, rest = {}, [], []
    for v in vals:
        x = orig = int(v)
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
    assert len(chosen) == r and len(rest) >= t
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


BB = {  # Bravyi et al., Nature 627, 778 (2024); (n, k) checked at load time
    "BB72_12_6": ((6, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]), 72, 12),
    "BB90_8_10": ((15, 3, [(9, 0), (0, 1), (0, 2)], [(0, 0), (2, 0), (7, 0)]), 90, 8),
    "BB108_8_10": ((9, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]), 108, 8),
}


# ----------------------------------------------------------------------------- GPU core
def col_ints(M):
    M = np.asarray(M, dtype=np.uint8)
    assert M.shape[0] <= 63, "key needs <= 63 bits"
    return [int(sum(int(M[i, j]) << i for i in range(M.shape[0]))) for j in range(M.shape[1])]


def n_patterns(N, W):
    return sum(math.comb(N, w) for w in range(min(W, N) + 1))


def sector_ds(Hmeas, Hfull, L, p, q, W, dev):
    """Truncated ML failure of one sector.
    Hmeas: measured rows (subset/combination of row(Hfull)); Hfull: check matrix of this sector;
    L: opposite-type logicals (they identify the logical class of an error)."""
    n, m = Hmeas.shape[1], Hmeas.shape[0]
    Sb = Hfull[independent_rows(Hfull)]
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
    W = min(W, N)
    npat = n_patterns(N, W)
    if npat > MAX_PATTERNS:
        raise MemoryError(f"{npat:.3g} patterns > DS_MAX_PATTERNS={MAX_PATTERNS:.3g}")
    co = torch.tensor(obs_cols, dtype=torch.int64, device=dev)
    cc = torch.tensor(cls_cols, dtype=torch.int64, device=dev)
    cd = torch.tensor(is_data, dtype=torch.int8, device=dev)
    # enumerate all patterns of weight <= W into preallocated arrays
    OBS = torch.empty(npat, dtype=torch.int64, device=dev)
    CLS = torch.empty(npat, dtype=torch.int64, device=dev)
    A = torch.empty(npat, dtype=torch.int8, device=dev)    # number of data faults
    WT = torch.empty(npat, dtype=torch.int8, device=dev)   # total faults
    OBS[0] = 0; CLS[0] = 0; A[0] = 0; WT[0] = 0
    pos = 1
    last = torch.full((1,), -1, dtype=torch.int64, device=dev)
    obs = torch.zeros(1, dtype=torch.int64, device=dev)
    cls = torch.zeros(1, dtype=torch.int64, device=dev)
    a = torch.zeros(1, dtype=torch.int8, device=dev)
    for w in range(1, W + 1):
        cnt = N - 1 - last
        tot = int(cnt.sum())
        assert tot == math.comb(N, w)
        idx = torch.repeat_interleave(torch.arange(len(last), device=dev), cnt)
        start = torch.cumsum(cnt, 0) - cnt
        j = torch.arange(tot, device=dev)
        j -= torch.repeat_interleave(start, cnt)
        j += last[idx] + 1
        del start, cnt
        obs = obs[idx] ^ co[j]
        cls = cls[idx] ^ cc[j]
        a = a[idx] + cd[j]
        del idx
        last = j
        OBS[pos:pos + tot] = obs
        CLS[pos:pos + tot] = cls
        A[pos:pos + tot] = a
        WT[pos:pos + tot] = w
        pos += tot
    assert pos == npat
    del last, obs, cls, a, j
    # lexicographic sort by (obs, cls): stable sort by cls, then stable sort by obs
    perm = torch.sort(CLS, stable=True).indices
    tmp = OBS[perm]
    perm2 = torch.sort(tmp, stable=True).indices
    del tmp
    perm = perm[perm2]
    del perm2
    OBS = OBS[perm]; CLS = CLS[perm]; A = A[perm]; WT = WT[perm]
    del perm
    # probability of each pattern from a lookup table over (data faults, measurement faults)
    mm = m if with_meas else 0
    tab = torch.zeros((W + 1) * (W + 1), dtype=torch.float64, device=dev)
    for x in range(W + 1):
        for y in range(W + 1 - x):
            if y > 0 and not with_meas:
                continue
            val = p ** x * (1 - p) ** (n - x)
            if with_meas:
                val *= q ** y * (1 - q) ** (mm - y)
            tab[x * (W + 1) + y] = val
    mass = tab[A.to(torch.int64) * (W + 1) + (WT - A).to(torch.int64)]
    del A
    new = torch.ones(npat, dtype=torch.bool, device=dev)
    new[1:] = (OBS[1:] != OBS[:-1]) | (CLS[1:] != CLS[:-1])
    del CLS
    gid = torch.cumsum(new, 0) - 1
    G = int(gid[-1]) + 1
    gmass = torch.zeros(G, dtype=torch.float64, device=dev).index_add_(0, gid, mass)
    del mass
    gobs = OBS[new]
    del OBS, new
    snew = torch.ones(G, dtype=torch.bool, device=dev)
    snew[1:] = gobs[1:] != gobs[:-1]
    sid = torch.cumsum(snew, 0) - 1
    S = int(sid[-1]) + 1
    smax = torch.zeros(S, dtype=torch.float64, device=dev).scatter_reduce_(0, sid, gmass, "amax", include_self=False)
    ismax = gmass == smax[sid]
    cand = torch.where(ismax, torch.arange(G, device=dev), torch.full_like(sid, G))
    win = torch.full((S,), G, dtype=torch.int64, device=dev).scatter_reduce_(0, sid, cand, "amin", include_self=True)
    winner = torch.zeros(G, dtype=torch.bool, device=dev)
    winner[win] = True
    ties = int((torch.zeros(S, dtype=torch.int64, device=dev).index_add_(0, sid, ismax.to(torch.int64)) > 1).sum())
    p_hat = float(gmass[~winner].sum())          # losing-class mass: no cancellation
    fail = ~winner[gid]
    F = torch.bincount(WT[fail].to(torch.int64), minlength=W + 1)[: W + 1].tolist()
    covered = sum(math.comb(n, x) * math.comb(mm, y) * float(tab[x * (W + 1) + y])
                  for x in range(W + 1) for y in range(W + 1 - x) if (y == 0 or with_meas))
    tail = max(0.0, 1.0 - covered)
    return dict(p_hat=p_hat, tail=tail, F=F, patterns=npat, syndromes=S, ties=ties, W_used=W)


def block_ds(Hx, Hz, Mx, Mz, p, q, W, dev, Lx, Lz):
    """X errors: measured Z checks Mz, full Hz, class via Lz.  Z errors: Mx, Hx, Lx."""
    x = sector_ds(Mz, Hz, Lz, p, q, W, dev)
    z = sector_ds(Mx, Hx, Lx, p, q, W, dev)
    lo = 1 - (1 - x["p_hat"]) * (1 - z["p_hat"])
    hi = 1 - (1 - min(1, x["p_hat"] + x["tail"])) * (1 - min(1, z["p_hat"] + z["tail"]))
    return dict(p_hat=lo, upper=hi, p_X=x["p_hat"], p_Z=z["p_hat"], tail_X=x["tail"], tail_Z=z["tail"],
                F_X=x["F"], F_Z=z["F"], ties=x["ties"] + z["ties"], patterns_X=x["patterns"],
                patterns_Z=z["patterns"], W_used=x["W_used"],
                cost=int(Mx.sum() + Mz.sum()), m_x=int(Mx.shape[0]), m_z=int(Mz.shape[0]))


# ----------------------------------------------------------------------------- self-tests
def brute_force_sector(Hmeas, Hfull, L, p, q, W=None):
    """Independent pure-Python truncated ML (W=None: exact) over all (e, f)."""
    n, m = Hmeas.shape[1], Hmeas.shape[0]
    Sb = Hfull[independent_rows(Hfull)]
    W = n + m if W is None else W
    post = {}
    for e in itertools.product((0, 1), repeat=n):
        e = np.array(e, np.uint8)
        if e.sum() > W:
            continue
        pe = float(np.prod(np.where(e == 1, p, 1 - p)))
        se = (Hmeas @ e) % 2
        cl = (tuple((Sb @ e) % 2), tuple((L @ e) % 2))
        for f in itertools.product((0, 1), repeat=m):
            f = np.array(f, np.uint8)
            if e.sum() + f.sum() > W:
                continue
            pf = float(np.prod(np.where(f == 1, q, 1 - q)))
            s = tuple(se ^ f)
            d = post.setdefault(s, {})
            d[cl] = d.get(cl, 0.0) + pe * pf
    total = sum(sum(d.values()) for d in post.values())
    return total - sum(max(d.values()) for d in post.values())


def selftest(dev):
    ok = True
    # 1) code capacity, Paper 1 anchor [[20,4,4]]: P_hat_4 = 4.367355e-3, F = (0,0,30,2120,9578)
    hx = [807169, 477186, 895236, 81672, 187664, 587296, 432960, 1034112]
    hz = [870401, 413954, 890116, 81672, 260112, 643872, 436032, 974464]
    Hx, Hz = ints_to_mat(hx, 20), ints_to_mat(hz, 20)
    Lx, Lz = logicals(Hx, Hz)
    r = block_ds(Hx, Hz, Hx, Hz, 0.01, 0.0, 4, dev, Lx, Lz)
    F = [a + b for a, b in zip(r["F_X"], r["F_Z"])]
    good = abs(r["p_hat"] - 4.367355e-3) < 2e-9 and F == [0, 0, 30, 2120, 9578]
    ok &= good
    print(f"[selftest] [[20,4,4]] code capacity P_hat_4={r['p_hat']:.7e} F={F}  {'OK' if good else 'FAIL'}", flush=True)
    # 2) measurement-noise model vs independent brute force (exact and truncated)
    h = ints_to_mat([0b1010101, 0b1100110, 0b1111000], 7)
    hr = np.vstack([h, (h[0] ^ h[1])[None], (h[1] ^ h[2])[None]])
    _, Lz7 = logicals(h, h)
    for M in (h, hr):
        for q in (0.01, 0.05):
            for W in (None, 3):
                WW = 7 + M.shape[0] if W is None else W
                g = sector_ds(M, h, Lz7, 0.03, q, WW, dev)["p_hat"]
                bf = brute_force_sector(M, h, Lz7, 0.03, q, W)
                good = abs(g - bf) <= 1e-12 * max(1.0, abs(bf))
                ok &= good
                print(f"[selftest] Steane m={M.shape[0]} q={q} W={WW}: gpu {g:.12e} brute {bf:.12e}  {'OK' if good else 'FAIL'}", flush=True)
    # 3) [[20,4,4]] Z-sector with one redundant row, W = 3, vs brute force
    M = np.vstack([Hx, (Hx[0] ^ Hx[1])[None]])
    g = sector_ds(M, Hx, Lx, 0.01, 0.01, 3, dev)["p_hat"]
    bf = brute_force_sector(M, Hx, Lx, 0.01, 0.01, 3)
    good = abs(g - bf) <= 1e-12 * max(1.0, abs(bf))
    ok &= good
    print(f"[selftest] [[20,4,4]] m=9 q=0.01 W=3: gpu {g:.12e} brute {bf:.12e}  {'OK' if good else 'FAIL'}", flush=True)
    if not ok:
        sys.exit("selftest failed - not running the experiments")


# ----------------------------------------------------------------------------- job list
def build_jobs(fronts):
    """Deterministic list of (key, cost_estimate, spec). Same on every shard."""
    jobs = []
    for cell, obj in fronts.items():
        for i, ent in enumerate(obj["front"]):
            c = ent["code"]
            n, r = c["n"], min(len(c["hx_int"]), len(c["hz_int"]))
            Wcc = n if n <= 20 else 6
            jobs.append((f"S3cc|{cell}|{i}|W{Wcc}", n_patterns(n, Wcc),
                         dict(stage="S3cc", cell=cell, idx=i, t=0, q=0.0, W=Wcc)))
            for t in sorted({0, 1, 2, 4, 8, r}):
                for q in Q_LIST:
                    m = r + t
                    jobs.append((f"S3|{cell}|{i}|t{t}|q{q}|W6", n_patterns(n + m, 6),
                                 dict(stage="S3", cell=cell, idx=i, t=t, q=q, W=6, r=r)))
    for name, (_, n, k) in BB.items():
        rows = n // 2
        for W in (4, 5):
            for q in Q_LIST:
                for t in ("0", "1", "2", "3", "all"):
                    est = n_patterns(n + rows, W)
                    jobs.append((f"S2|{name}|t{t}|q{q}|W{W}", est,
                                 dict(stage="S2", code=name, t=t, q=q, W=W)))
    for W in (4, 5, 6):
        jobs.append((f"S1|BB72|cc|W{W}", n_patterns(72, W), dict(stage="S1", code="BB72_12_6", q=0.0, W=W)))
    return jobs


def tier(spec):
    """0 = quick look (every GPU does these first, ~10 % of the work), 1 = everything else."""
    st = spec["stage"]
    if st == "S1":
        return 0 if spec["W"] <= 5 else 1
    if st == "S2":
        if spec["q"] == Q_LIST[0] and spec["t"] in ("0", "all"):
            if spec["code"] == "BB72_12_6" or (spec["code"] == "BB90_8_10" and spec["W"] == 4):
                return 0
        return 1
    if spec["idx"] % 10:
        return 1
    if st == "S3cc":
        return 0
    return 0 if spec["q"] == Q_LIST[0] and spec["t"] in (0, 4, spec["r"]) else 1


def shard_jobs(jobs, shard, nshards):
    """Quick-look tier first; inside a tier largest-first round robin over the GPUs."""
    out = []
    for tr in (0, 1):
        sel = [j for j in jobs if tier(j[2]) == tr]
        sel.sort(key=lambda j: (-j[1], j[0]))
        out += [j for pos, j in enumerate(sel) if pos % nshards == shard]
    return out


# ----------------------------------------------------------------------------- driver
_cache = {}


def front_code(fronts, cell, idx):
    key = ("front", cell, idx)
    if key not in _cache:
        ent = fronts[cell]["front"][idx]
        c = ent["code"]
        n = c["n"]
        Hx, Hz = ints_to_mat(c["hx_int"], n), ints_to_mat(c["hz_int"], n)
        Lx, Lz = logicals(Hx, Hz)
        assert Lx.shape[0] == c["k"] == Lz.shape[0]
        _cache[key] = (ent, Hx, Hz, Lx, Lz)
    return _cache[key]


def bb(name):
    key = ("bb", name)
    if key not in _cache:
        spec, n, k = BB[name]
        Hx, Hz = bb_code(*spec)
        Lx, Lz = logicals(Hx, Hz)
        assert Hx.shape[1] == n and Lx.shape[0] == k == Lz.shape[0], name
        _cache[key] = (Hx, Hz, Lx, Lz)
    return _cache[key]


def execute(spec, fronts, dev):
    st = spec["stage"]
    if st in ("S3cc", "S3"):
        ent, Hx, Hz, Lx, Lz = front_code(fronts, spec["cell"], spec["idx"])
        Mx, Mz = min_basis_plus_extra(Hx, spec["t"]), min_basis_plus_extra(Hz, spec["t"])
        res = block_ds(Hx, Hz, Mx, Mz, P_DATA, spec["q"], spec["W"], dev, Lx, Lz)
        base = int(Mx[:Hx.shape[0]].sum() + Mz[:Hz.shape[0]].sum())   # weight of the min-weight bases
        res.update(n=ent["code"]["n"], k=ent["code"]["k"], B_star=ent["B_star"], basis_weight=base,
                   B_star_match=(base == ent["B_star"]), cc_p_lower=ent["p_lower"], cc_p_upper=ent["p_upper"],
                   found_by=ent.get("found_by"))
        if st == "S3cc":
            res["cc_rel_diff"] = abs(res["p_hat"] - ent["p_lower"]) / ent["p_lower"]
        return res
    if st == "S2":
        Hx, Hz, Lx, Lz = bb(spec["code"])
        ix, iz = independent_rows(Hx), independent_rows(Hz)
        ex = [i for i in range(Hx.shape[0]) if i not in set(ix)]
        ez = [i for i in range(Hz.shape[0]) if i not in set(iz)]
        t = len(ex) if spec["t"] == "all" else int(spec["t"])
        Mx, Mz = Hx[ix + ex[:t]], Hz[iz + ez[:t]]
        res = block_ds(Hx, Hz, Mx, Mz, P_DATA, spec["q"], spec["W"], dev, Lx, Lz)
        res.update(n=Hx.shape[1], t_rows=t, redundant_available=len(ex))
        return res
    if st == "S1":
        Hx, Hz, Lx, Lz = bb(spec["code"])
        Mx, Mz = Hx[independent_rows(Hx)], Hz[independent_rows(Hz)]
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.time()
        res = block_ds(Hx, Hz, Mx, Mz, P_DATA, 0.0, spec["W"], dev, Lx, Lz)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        res["block_seconds"] = time.time() - t0
        return res
    raise ValueError(st)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fronts", default="certified_fronts.json")
    ap.add_argument("--out", default="results_gpu_ds")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="run only the first N jobs of this shard (testing)")
    ap.add_argument("--list", action="store_true", help="print this shard's jobs and exit")
    ap.add_argument("--quick", action="store_true", help="run only the quick-look tier, then exit")
    args = ap.parse_args()
    dev = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)
    fronts = json.load(open(args.fronts))
    jobs = shard_jobs(build_jobs(fronts), args.shard, args.nshards)
    if args.quick:
        jobs = [j for j in jobs if tier(j[2]) == 0]
    if args.limit:
        jobs = jobs[: args.limit]
    if args.list:
        for key, est, _ in jobs:
            print(f"{est:14.0f}  {key}")
        print(f"{len(jobs)} jobs in shard {args.shard}/{args.nshards}")
        return
    done = set()
    for path in glob.glob(os.path.join(args.out, "results_shard*.jsonl")):
        for line in open(path):
            try:
                rec = json.loads(line)
                if rec.get("status") == "ok":
                    done.add(rec["key"])
            except Exception:
                pass
    out = open(os.path.join(args.out, f"results_shard{args.shard}.jsonl"), "a")
    name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    print(f"shard {args.shard}/{args.nshards} on {dev} ({name}), torch {torch.__version__}, "
          f"{len(jobs)} jobs, {sum(1 for j in jobs if j[0] in done)} already done", flush=True)
    selftest(dev)
    t_start = time.time()
    n_quick = sum(1 for j in jobs if tier(j[2]) == 0)
    for jn, (key, est, spec) in enumerate(jobs):
        if jn == n_quick:
            print(f"==== QUICK TIER DONE on shard {args.shard} after {time.time() - t_start:.0f}s "
                  f"(run python summarize.py now for the preliminary look) ====", flush=True)
        if key in done:
            continue
        t = time.time()
        try:
            res, status = execute(spec, fronts, dev), "ok"
        except (MemoryError, torch.cuda.OutOfMemoryError) as e:
            res, status = {"error": f"{type(e).__name__}: {str(e)[:200]}"}, "skipped"
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            res, status = {"error": f"OOM: {str(e)[:200]}"}, "skipped"
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        rec = dict(key=key, status=status, tier=tier(spec), seconds=round(time.time() - t, 3), est_patterns=est, **spec, **res)
        out.write(json.dumps(rec) + "\n")
        out.flush()
        msg = (f"P={res['p_hat']:.4e} up={res['upper']:.4e} cost={res['cost']}" if status == "ok" else res["error"])
        print(f"[{jn + 1}/{len(jobs)} {time.time() - t_start:.0f}s] {key}: {msg} ({rec['seconds']}s)", flush=True)
    print(f"shard {args.shard} done in {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
