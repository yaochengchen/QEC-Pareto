import unittest

import numpy as np

from qecpareto.code import CSSCode, random_css, steane
from qecpareto.equivalence import (
    decomposition_certificate,
    equivalence_witness,
    permute_code,
    verify_witness,
)


class EquivalenceCorrectness(unittest.TestCase):
    def test_row_operations_do_not_change_equivalence(self):
        code = steane()
        changed = CSSCode(
            code.n,
            (code.hx[0] ^ code.hx[1], code.hx[1], code.hx[2]),
            (code.hz[0], code.hz[1] ^ code.hz[2], code.hz[2]),
        )
        witness = equivalence_witness(code, changed)
        self.assertIsNotNone(witness)
        self.assertFalse(witness["dual_swap"])
        self.assertTrue(verify_witness(code, changed, witness))

    def test_random_qubit_permutation_recovers_a_certificate(self):
        rng = np.random.default_rng(20261010)
        for n, rx, rz in ((7, 3, 3), (10, 4, 4)):
            code = random_css(n, rx, rz, rng)
            old_to_new = tuple(map(int, rng.permutation(n)))
            changed = permute_code(code, old_to_new)
            witness = equivalence_witness(code, changed)
            self.assertIsNotNone(witness)
            self.assertTrue(verify_witness(code, changed, witness))
            self.assertEqual(sorted(witness["permutation_old_to_new"]), list(range(n)))

    def test_dual_swap_is_optional_and_certified(self):
        code = random_css(8, 2, 4, np.random.default_rng(91))
        dual = CSSCode(code.n, code.hz, code.hx)
        self.assertIsNone(equivalence_witness(code, dual, allow_dual=False))
        witness = equivalence_witness(code, dual, allow_dual=True)
        self.assertIsNotNone(witness)
        self.assertTrue(witness["dual_swap"])
        self.assertTrue(verify_witness(code, dual, witness))

    def test_non_equivalent_codes_are_rejected(self):
        # Same n and subgroup ranks, but incompatible X-stabilizer support spectra.
        left = CSSCode(6, (0b000011, 0b001100), (0b110000,))
        right = CSSCode(6, (0b000001, 0b000110), (0b111000,))
        self.assertIsNone(equivalence_witness(left, right, allow_dual=False))

    def test_rank_separation_finds_decomposition_and_rejects_steane(self):
        decomposable = CSSCode(6, (0b000011, 0b001100), (0b110000,))
        certificate = decomposition_certificate(decomposable)
        self.assertIsNotNone(certificate)
        self.assertEqual(
            certificate["x_rank_left"] + certificate["x_rank_right"],
            len(decomposable.hx),
        )
        self.assertEqual(
            certificate["z_rank_left"] + certificate["z_rank_right"],
            len(decomposable.hz),
        )
        self.assertIsNone(decomposition_certificate(steane()))


if __name__ == "__main__":
    unittest.main()
