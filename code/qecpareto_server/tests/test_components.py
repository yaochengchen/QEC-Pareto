import unittest
from itertools import combinations
import numpy as np
from qecpareto.code import CSSCode, random_css, steane, perlin_20_4_4
from qecpareto.components import components, trivial_component_count, decomposes_over


def set_partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for smaller in set_partitions(rest):
        for i, block in enumerate(smaller):
            yield smaller[:i] + [[first] + block] + smaller[i + 1:]
        yield [[first]] + smaller


def finest_decomposition(code):
    best = None
    for part in set_partitions(list(range(code.n))):
        if decomposes_over(code, part):
            if best is None or len(part) > len(best):
                best = part
    return sorted(tuple(sorted(b)) for b in best)


def direct_sum(a, b):
    hx = tuple(a.hx) + tuple(x << a.n for x in b.hx)
    hz = tuple(a.hz) + tuple(z << a.n for z in b.hz)
    return CSSCode(a.n + b.n, hx, hz)


class Components(unittest.TestCase):
    def test_matches_exhaustive_partition_search(self):
        rng = np.random.default_rng(31)
        cases = [steane()]
        for n, rx, rz in [(6, 2, 2), (7, 2, 3), (7, 3, 3), (8, 3, 3)]:
            cases += [random_css(n, rx, rz, rng) for _ in range(6)]
        for c in cases:
            got = sorted(comp["qubits"] for comp in components(c))
            self.assertEqual(got, finest_decomposition(c))

    def test_frozen_qubit_and_bell_pair_are_trivial_components(self):
        s = steane()
        frozen = CSSCode(8, s.hx + (1 << 7,), s.hz)          # qubit 7 frozen in |+>
        comps = components(frozen)
        self.assertEqual([c["k"] for c in comps], [1, 0])
        self.assertEqual(trivial_component_count(frozen), 1)
        padded = CSSCode(9, s.hx + (0b11 << 7,), s.hz + (0b11 << 7,))   # Bell-pair factor
        self.assertEqual(trivial_component_count(padded), 1)
        self.assertEqual(trivial_component_count(s), 0)
        self.assertEqual(trivial_component_count(perlin_20_4_4()), 0)

    def test_direct_sum_of_real_codes_is_allowed_and_basis_invariant(self):
        s = steane()
        two = direct_sum(s, s)
        self.assertEqual([c["k"] for c in components(two)], [1, 1])
        self.assertEqual(trivial_component_count(two), 0)
        # Mixed generators give a connected Tanner graph but the same components.
        mixed = CSSCode(14, (two.hx[0] ^ two.hx[3], two.hx[1] ^ two.hx[4], *two.hx[2:]),
                        (two.hz[0] ^ two.hz[5], *two.hz[1:]))
        self.assertEqual(mixed, two)
        self.assertEqual(components(mixed), components(two))

    def test_component_logical_counts_sum_to_k(self):
        rng = np.random.default_rng(7)
        for _ in range(20):
            c = random_css(12, 5, 5, rng)
            comps = components(c)
            self.assertEqual(sum(x["k"] for x in comps), c.k)
            self.assertEqual(sum(x["n"] for x in comps), c.n)
            self.assertTrue(all(x["k"] >= 0 for x in comps))


if __name__ == "__main__":
    unittest.main()
