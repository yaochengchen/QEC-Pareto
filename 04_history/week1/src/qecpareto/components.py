"""Basis-invariant decomposition of a CSS code into coordinate components.

A CSS code (S_X, S_Z) decomposes over a partition P of the qubits when both
row spaces are direct sums of their restrictions to the blocks of P.  The
finest such partition is the join of the connected-component partitions of
the two column matroids M(S_X) and M(S_Z).  The components of a matroid are
recovered from the fundamental circuits of any basis (Oxley, Matroid Theory,
Prop. 4.3.2 and its proof): with the RREF basis, pivot column i is joined to
every non-pivot column that carries a 1 in row i.  Loops (zero columns) and
coloops (pivots whose row has no other entry) are singleton components.

Unlike the Tanner graph of a particular generator matrix, this partition does
not depend on the chosen generators: a direct sum written with mixed
generators has a connected Tanner graph but the same matroid components.

A component with n_c qubits and restricted ranks r_{X,c}, r_{Z,c} encodes
k_c = n_c - r_{X,c} - r_{Z,c} logical qubits.  A component with k_c = 0 is a
pure stabilizer-state factor (a frozen qubit, a Bell-type pair, ...): it
costs checks, protects nothing, and is excluded from the feasible space by
the constraint "every component has k_c >= 1".
"""
from .gf2 import rref


def _find(parent, a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


def _join_rows(parent, rows):
    for row in rows:
        low = row & -row
        pivot = low.bit_length() - 1
        rest = row ^ low
        while rest:
            b = rest & -rest
            ra, rb = _find(parent, pivot), _find(parent, b.bit_length() - 1)
            if ra != rb:
                parent[rb] = ra
            rest ^= b


def components(code):
    """Return the finest coordinate decomposition as a list of dicts.

    Each entry has ``qubits`` (sorted tuple), ``n``, ``rx``, ``rz`` and ``k``.
    The list is ordered by the smallest qubit index of each component.
    """
    hx, hz = rref(code.hx), rref(code.hz)
    parent = list(range(code.n))
    _join_rows(parent, hx)
    _join_rows(parent, hz)
    groups = {}
    for q in range(code.n):
        groups.setdefault(_find(parent, q), []).append(q)
    out = []
    for qubits in sorted(groups.values()):
        mask = sum(1 << q for q in qubits)
        rx = sum(1 for row in hx if row & mask)
        rz = sum(1 for row in hz if row & mask)
        # By construction every RREF row lies inside exactly one component.
        assert all((row & mask) in (0, row) for row in (*hx, *hz))
        out.append({"qubits": tuple(qubits), "n": len(qubits), "rx": rx, "rz": rz,
                    "k": len(qubits) - rx - rz})
    return out


def trivial_component_count(code):
    """Number of components that encode no logical qubit."""
    return sum(1 for c in components(code) if c["k"] == 0)


def has_trivial_component(code):
    return trivial_component_count(code) > 0


def decomposes_over(code, partition):
    """Direct check that both row spaces split along ``partition`` (tiny cases)."""
    hx, hz = rref(code.hx), rref(code.hz)
    total = 0
    for block in partition:
        mask = sum(1 << q for q in block)
        for rows in (hx, hz):
            # dimension of {v in rowspace : supp(v) subset block}
            inside = _restricted_rank(rows, mask, code.n)
            total += inside
    return total == len(hx) + len(hz)


def _restricted_rank(rows, mask, n):
    """Rank of the subspace of span(rows) supported inside ``mask``."""
    # v in span(rows) with v & ~mask == 0  <=>  v in span(rows) ∩ span{e_q : q in mask}
    # dim(A ∩ B) = dim A + dim B - dim(A + B)
    rows = list(rref(rows))
    unit = [1 << q for q in range(n) if (mask >> q) & 1]
    return len(rows) + len(unit) - len(rref(rows + unit))
