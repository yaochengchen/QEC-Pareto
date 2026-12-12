"""Truncated degenerate-ML failure probability with a certified remainder.

For one CSS sector with stabilizer space S and check matrix H, let M(s, c) be
the probability mass of error patterns with syndrome s in logical coset c,
and M_W(s, c) the same mass restricted to patterns of weight <= W.  The exact
DML sector failure is  P = 1 - sum_s max_c M(s, c).  Define the truncated
failure  P_W = sum_{w<=W} Pr[weight w] - sum_s max_c M_W(s, c),  i.e. the
failure of the ML rule applied to the weight-<=W truncation, restricted to
weight-<=W errors.  Since M_W <= M and sum_{s,c} (M - M_W) = tail_W, where
tail_W = Pr[weight > W],

        P_W  <=  P  <=  P_W + tail_W          (exact, deterministic).

With W = n the two coincide.  All decisions use exact integer masses
(p = a/b rational, coefficient a^w (b-a)^(W-w)), so results are independent
of floating-point summation order; exact ties between cosets are broken
toward the smaller coset representative and counted.

F_w = number of weight-w errors that the truncated rule decodes wrongly; the
low-noise expansion of the sector failure is  P = sum_w F_w p^w (1-p)^(n-w)
+ (terms from weight > W).  For d >= 3 codes F_1 = 0 and F_2 is the leading
coefficient.  Cost is O(C(n, W) * (r + m)) vector operations and no 2^n
enumeration.
"""
from functools import lru_cache
from itertools import combinations
from math import comb
import numpy as np
from .gf2 import rref


@lru_cache(maxsize=16)
def error_patterns(n, W):
    """All patterns of weight <= W as uint64, with their weights (int64)."""
    if not 0 <= W <= n <= 64:
        raise ValueError("Require 0 <= W <= n <= 64")
    pats = [0]
    for w in range(1, W + 1):
        pats.extend(sum(1 << j for j in supp) for supp in combinations(range(n), w))
    arr = np.array(pats, dtype=np.uint64)
    return arr, np.bitwise_count(arr).astype(np.int64)


def integer_coefficients(n, W, p_num, p_den):
    """Exact integer mass coefficients; int64 when safe, Python ints otherwise."""
    coef = [p_num ** w * (p_den - p_num) ** (W - w) for w in range(W + 1)]
    if max(coef) * sum(comb(n, w) for w in range(W + 1)) < 2 ** 62:
        return np.array(coef, dtype=np.int64)
    return np.array(coef, dtype=object)


def sector_truncated_failure(code, pauli, W=4, p_num=1, p_den=100):
    if pauli not in {"X", "Z"}:
        raise ValueError("Sector must be X or Z")
    if not 0 < p_num < p_den:
        raise ValueError("Require 0 < p < 1")
    n = code.n
    stabilizers, checks = (code.hx, code.hz) if pauli == "X" else (code.hz, code.hx)
    stabilizers = rref(stabilizers)
    pats, wt = error_patterns(n, W)
    rem = pats.copy()
    for row in stabilizers:
        pivot = np.uint64(row & -row)
        rem ^= np.where(rem & pivot, np.uint64(row), np.uint64(0))
    syn = np.zeros(len(pats), dtype=np.int64)
    for j, row in enumerate(checks):
        syn |= (np.bitwise_count(pats & np.uint64(row)).astype(np.int64) & 1) << j
    order = np.lexsort((rem, syn))
    s, r, w = syn[order], rem[order], wt[order]
    new_group = np.empty(len(s), dtype=bool)
    new_group[0] = True
    new_group[1:] = (s[1:] != s[:-1]) | (r[1:] != r[:-1])
    gid = np.cumsum(new_group) - 1
    groups = int(gid[-1]) + 1
    counts = np.zeros((groups, W + 1), dtype=np.int64)
    np.add.at(counts, (gid, w), 1)
    coef = integer_coefficients(n, W, p_num, p_den)
    mass = counts @ coef if coef.dtype != object else counts.astype(object) @ coef
    group_syn = s[new_group]
    new_seg = np.empty(groups, dtype=bool)
    new_seg[0] = True
    new_seg[1:] = group_syn[1:] != group_syn[:-1]
    seg_start = np.flatnonzero(new_seg)
    seg_id = np.cumsum(new_seg) - 1
    seg_max = np.maximum.reduceat(mass, seg_start)
    is_max = mass == seg_max[seg_id]
    win = np.minimum.reduceat(np.where(is_max, np.arange(groups), groups), seg_start)
    winner = np.zeros(groups, dtype=bool)
    winner[win] = True
    ties = int((np.add.reduceat(is_max.astype(np.int64), seg_start) > 1).sum())
    F = counts[~winner].sum(axis=0)
    p = p_num / p_den
    ws = np.arange(W + 1)
    term = p ** ws * (1 - p) ** (n - ws)
    p_hat = float(F @ term)
    mass_W = float(np.array([comb(n, k) for k in range(W + 1)], dtype=float) @ term)
    tail = max(0.0, 1.0 - mass_W)
    return {"F": tuple(int(x) for x in F), "p_hat": p_hat, "tail": tail,
            "upper": min(1.0, p_hat + tail), "ties": ties, "groups": groups,
            "syndromes": int(len(seg_start)), "W": W, "p": p}


def truncated_failure(code, W=4, p_num=1, p_den=100):
    """Block-level truncated failure with certified lower/upper bounds on P_D."""
    x = sector_truncated_failure(code, "X", W, p_num, p_den)
    z = sector_truncated_failure(code, "Z", W, p_num, p_den)
    lower = 1 - (1 - x["p_hat"]) * (1 - z["p_hat"])
    upper = 1 - (1 - x["upper"]) * (1 - z["upper"])
    F = tuple(a + b for a, b in zip(x["F"], z["F"]))
    return {"p_hat": lower, "upper": min(1.0, upper), "tail": max(x["tail"], z["tail"]),
            "F": F, "F_X": x["F"], "F_Z": z["F"], "ties": x["ties"] + z["ties"],
            "W": W, "p": x["p"], "channel": "independent X/Z Bernoulli per qubit",
            "decoder": f"degenerate ML truncated to error weight <= {W}"}
