import unittest
from fractions import Fraction

import numpy as np

from qecpareto.code import random_css, steane
from qecpareto.decoder import logical_failure, sector_failure
from qecpareto.exact import (
    exact_block_failure,
    exact_sector_failure,
    rref_subspaces,
)
from qecpareto.gf2 import all_subspaces
from qecpareto.scalarization import classify_weighted_sum, exact_pareto_indices


class ExactMultiobjectiveCorrectness(unittest.TestCase):
    def test_exact_sector_and_block_failure_match_independent_oracle(self):
        codes = [steane(), random_css(6, 2, 2, np.random.default_rng(171))]
        for code in codes:
            for pauli in ("X", "Z"):
                exact = exact_sector_failure(code, pauli, 1, 100)
                floating = sector_failure(code, pauli, [0.01])[0]
                self.assertAlmostEqual(float(exact), floating, places=14)
            block = exact_block_failure(code, 1, 100)
            self.assertAlmostEqual(
                float(block), logical_failure(code, [0.01])[0]["p_L"], places=14
            )

    def test_rref_subspace_generator_matches_tiny_oracle(self):
        generated = list(rref_subspaces(6, 2))
        self.assertEqual(len(generated), 651)
        self.assertEqual(set(generated), set(all_subspaces(6, 2)))

    def test_exact_pareto_indices_keep_tradeoffs_only(self):
        points = [
            (Fraction(0), Fraction(4)),
            (Fraction(1), Fraction(3)),
            (Fraction(2), Fraction(2)),
            (Fraction(2), Fraction(3)),
            (Fraction(4), Fraction(0)),
        ]
        self.assertEqual(exact_pareto_indices(points), [0, 1, 2, 4])

    def test_supported_weak_and_unsupported_certificates(self):
        points = [
            (Fraction(0), Fraction(5)),
            (Fraction(1), Fraction(4)),
            (Fraction(2), Fraction(3)),
            (Fraction(3), Fraction(5, 2)),
            (Fraction(5), Fraction(0)),
        ]
        labels = [item["classification"] for item in classify_weighted_sum(points)]
        self.assertEqual(
            labels,
            ["supported", "weakly_supported", "weakly_supported", "unsupported", "supported"],
        )


if __name__ == "__main__":
    unittest.main()
