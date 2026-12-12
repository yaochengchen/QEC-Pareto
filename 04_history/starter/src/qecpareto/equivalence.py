"""Exact CSS equivalence under qubit permutations and optional X/Z duality."""

from __future__ import annotations

from collections import Counter

import networkx as nx

from .code import CSSCode
from .gf2 import rref, span_array


def permute_word(word: int, permutation_old_to_new: tuple[int, ...]) -> int:
    """Move bit ``old`` to ``permutation_old_to_new[old]``."""
    if sorted(permutation_old_to_new) != list(range(len(permutation_old_to_new))):
        raise ValueError("Permutation must contain every qubit exactly once")
    result = 0
    for old, new in enumerate(permutation_old_to_new):
        if (int(word) >> old) & 1:
            result |= 1 << new
    return result


def permute_code(code: CSSCode, permutation_old_to_new: tuple[int, ...]) -> CSSCode:
    if len(permutation_old_to_new) != code.n:
        raise ValueError("Permutation length differs from code length")
    return CSSCode(
        code.n,
        tuple(permute_word(row, permutation_old_to_new) for row in code.hx),
        tuple(permute_word(row, permutation_old_to_new) for row in code.hz),
    )


def _weight_spectrum(rows: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    return tuple(sorted(Counter(int(x).bit_count() for x in span_array(rows) if x).items()))


def _incidence_graph(code: CSSCode) -> nx.Graph:
    """Basis-invariant graph using every nonzero X/Z stabilizer element."""
    graph = nx.Graph()
    for qubit in range(code.n):
        graph.add_node(("q", qubit), kind="q")
    for kind, rows in (("x", code.hx), ("z", code.hz)):
        for raw in span_array(rows):
            word = int(raw)
            if not word:
                continue
            node = (kind, word)
            graph.add_node(node, kind=kind)
            for qubit in range(code.n):
                if (word >> qubit) & 1:
                    graph.add_edge(node, ("q", qubit))
    return graph


def _direct_witness(source: CSSCode, target: CSSCode) -> dict | None:
    if source.n != target.n or len(source.hx) != len(target.hx) or len(source.hz) != len(target.hz):
        return None
    if _weight_spectrum(source.hx) != _weight_spectrum(target.hx):
        return None
    if _weight_spectrum(source.hz) != _weight_spectrum(target.hz):
        return None
    matcher = nx.algorithms.isomorphism.GraphMatcher(
        _incidence_graph(source),
        _incidence_graph(target),
        node_match=nx.algorithms.isomorphism.categorical_node_match("kind", None),
    )
    for mapping in matcher.isomorphisms_iter():
        permutation = tuple(mapping[("q", old)][1] for old in range(source.n))
        witness = {
            "permutation_old_to_new": list(permutation),
            "dual_swap": False,
            "representation": "colored incidence graph of all nonzero stabilizer elements",
        }
        if verify_witness(source, target, witness):
            return witness
    return None


def equivalence_witness(source: CSSCode, target: CSSCode, allow_dual: bool = False) -> dict | None:
    """Return an independently verifiable permutation/duality certificate."""
    direct = _direct_witness(source, target)
    if direct is not None or not allow_dual:
        return direct
    if len(source.hx) != len(target.hz) or len(source.hz) != len(target.hx):
        return None
    swapped_target = CSSCode(target.n, target.hz, target.hx)
    dual = _direct_witness(source, swapped_target)
    if dual is None:
        return None
    dual["dual_swap"] = True
    if not verify_witness(source, target, dual):
        raise AssertionError("Graph isomorphism produced an invalid dual witness")
    return dual


def verify_witness(source: CSSCode, target: CSSCode, witness: dict) -> bool:
    try:
        permutation = tuple(map(int, witness["permutation_old_to_new"]))
        transformed = permute_code(source, permutation)
    except (KeyError, TypeError, ValueError):
        return False
    if bool(witness.get("dual_swap", False)):
        transformed = CSSCode(transformed.n, transformed.hz, transformed.hx)
    return transformed == target


def decomposition_certificate(code: CSSCode) -> dict | None:
    """Find an exact nontrivial qubit bipartition that separates both subgroups."""
    full = (1 << code.n) - 1
    # Require qubit zero on the left to visit each unordered bipartition once.
    for left in range(1, full):
        if not (left & 1):
            continue
        right = full ^ left
        if not right:
            continue
        x_left = len(rref(row & left for row in code.hx))
        x_right = len(rref(row & right for row in code.hx))
        if x_left + x_right != len(code.hx):
            continue
        z_left = len(rref(row & left for row in code.hz))
        z_right = len(rref(row & right for row in code.hz))
        if z_left + z_right != len(code.hz):
            continue
        return {
            "left_mask": left,
            "right_mask": right,
            "left_qubits": [j for j in range(code.n) if (left >> j) & 1],
            "right_qubits": [j for j in range(code.n) if (right >> j) & 1],
            "x_rank_total": len(code.hx),
            "x_rank_left": x_left,
            "x_rank_right": x_right,
            "z_rank_total": len(code.hz),
            "z_rank_left": z_left,
            "z_rank_right": z_right,
            "criterion": "rank(R|S)+rank(R|S_complement)=rank(R) for X and Z",
        }
    return None
