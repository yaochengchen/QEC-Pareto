"""Exact rational DML objectives and canonical tiny-space enumeration."""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations

from .gf2 import reduce_word


def exact_sector_failure(code, pauli: str, p_numerator: int = 1, p_denominator: int = 100) -> Fraction:
    """Return the exact DML sector failure probability for rational Bernoulli p."""
    if pauli not in {"X", "Z"}:
        raise ValueError("Sector must be X or Z")
    if not 0 <= p_numerator < p_denominator:
        raise ValueError("Require 0 <= p < 1")
    stabilizers, checks = (code.hx, code.hz) if pauli == "X" else (code.hz, code.hx)
    masses: dict[tuple[int, int], int] = {}
    complement = p_denominator - p_numerator
    for error in range(1 << code.n):
        representative = reduce_word(error, stabilizers)
        syndrome = 0
        for index, check in enumerate(checks):
            syndrome |= (((error & check).bit_count() & 1) << index)
        weight = error.bit_count()
        mass = (p_numerator ** weight) * (complement ** (code.n - weight))
        key = (syndrome, representative)
        masses[key] = masses.get(key, 0) + mass
    best: dict[int, int] = {}
    for (syndrome, _), mass in masses.items():
        best[syndrome] = max(best.get(syndrome, 0), mass)
    denominator = p_denominator ** code.n
    return Fraction(denominator - sum(best.values()), denominator)


def exact_block_failure(code, p_numerator: int = 1, p_denominator: int = 100) -> Fraction:
    """Exact independent-X/Z block failure under sector-wise degenerate ML."""
    failure_x = exact_sector_failure(code, "X", p_numerator, p_denominator)
    failure_z = exact_sector_failure(code, "Z", p_numerator, p_denominator)
    return failure_x + failure_z - failure_x * failure_z


def rref_subspaces(n: int, rank: int):
    """Yield every rank-``rank`` binary subspace once in ascending-pivot RREF."""
    if not 0 <= rank <= n:
        raise ValueError("Invalid subspace rank")
    for pivots in combinations(range(n), rank):
        pivot_set = set(pivots)
        free_slots = [
            (row_index, column)
            for row_index, pivot in enumerate(pivots)
            for column in range(pivot + 1, n)
            if column not in pivot_set
        ]
        base = [1 << pivot for pivot in pivots]
        for assignment in range(1 << len(free_slots)):
            rows = base.copy()
            for bit, (row_index, column) in enumerate(free_slots):
                if (assignment >> bit) & 1:
                    rows[row_index] |= 1 << column
            yield tuple(rows)

