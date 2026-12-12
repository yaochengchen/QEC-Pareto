"""GF(2) algebra. Bit j of an integer denotes physical qubit j.

RREF uses ascending (least-significant-bit first) pivots. No floating point
linear algebra is used anywhere in this module.
"""
from itertools import combinations
import numpy as np


def rref(rows):
    a = [int(x) for x in rows if int(x)]
    if not a:
        return ()
    pos = 0
    for j in range(max(a).bit_length()):
        p = next((i for i in range(pos, len(a)) if (a[i] >> j) & 1), None)
        if p is None:
            continue
        a[pos], a[p] = a[p], a[pos]
        for i in range(len(a)):
            if i != pos and (a[i] >> j) & 1:
                a[i] ^= a[pos]
        pos += 1
        if pos == len(a):
            break
    return tuple(a[:pos])


def reduce_word(word, basis):
    x = int(word)
    for row in basis:
        if x & (row & -row):
            x ^= row
    return x


def nullspace(rows, n):
    a = rref(rows)
    pivots = {x & -x for x in a}
    result = []
    for j in range(n):
        b = 1 << j
        if b in pivots:
            continue
        v = b
        for row in a:
            if row & b:
                v ^= row & -row
        result.append(v)
    return tuple(result)


def span_array(basis, max_dimension=20):
    if len(basis) > max_dimension:
        raise ValueError(f"Exact enumeration dimension {len(basis)} exceeds {max_dimension}")
    values = np.empty(1 << len(basis), dtype=np.uint64)
    values[0] = 0
    size = 1
    for row in basis:
        values[size:2*size] = values[:size] ^ np.uint64(row)
        size *= 2
    return values


def weight_histogram(values, n):
    return np.bincount(np.bitwise_count(values).astype(np.int64), minlength=n+1)


def insert_independent(word, pivots):
    x = int(word)
    while x:
        b = x & -x
        if b in pivots:
            x ^= pivots[b]
        else:
            pivots[b] = x
            return True
    return False


def minimum_weight_basis(rows):
    """Exact minimum-total and minimum-bottleneck basis of one CSS subgroup.

    Enumerates ALL nonzero subgroup elements, then applies the classical
    linear-matroid greedy algorithm. Exponential in subgroup rank; this is
    neither a new matroid theorem nor a polynomial-time distance algorithm.
    """
    basis = rref(rows)
    candidates = sorted((int(x) for x in span_array(basis) if x),
                        key=lambda x: (x.bit_count(), x))
    pivots, chosen = {}, []
    for v in candidates:
        if insert_independent(v, pivots):
            chosen.append(v)
            if len(chosen) == len(basis):
                break
    return tuple(chosen)


def all_subspaces(n, rank):
    """Tiny-instance exhaustive oracle, only intended for n <= 6."""
    if n > 6:
        raise ValueError("all_subspaces is restricted to tiny verification cases")
    found = set()
    for rows in combinations(range(1, 1 << n), rank):
        b = rref(rows)
        if len(b) == rank:
            found.add(b)
    return sorted(found)
