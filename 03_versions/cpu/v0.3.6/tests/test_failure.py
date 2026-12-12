import unittest, time
import numpy as np
from qecpareto.code import random_css, steane, perlin_20_4_4
from qecpareto.failure import truncated_failure, sector_truncated_failure
from qecpareto.exact import exact_sector_failure, exact_block_failure
from qecpareto.decoder import logical_failure


class TruncatedFailure(unittest.TestCase):
    def test_full_weight_equals_exact_rational_dml(self):
        rng = np.random.default_rng(21)
        for c in [steane(), *(random_css(10, 4, 4, rng) for _ in range(4))]:
            for pauli in "XZ":
                got = sector_truncated_failure(c, pauli, W=c.n)["p_hat"]
                self.assertAlmostEqual(got, float(exact_sector_failure(c, pauli)), places=13)
            self.assertAlmostEqual(truncated_failure(c, W=c.n)["p_hat"],
                                   float(exact_block_failure(c)), places=13)
            self.assertAlmostEqual(truncated_failure(c, W=c.n)["p_hat"],
                                   logical_failure(c, [.01])[0]["p_L"], places=12)

    def test_bounds_bracket_exact_and_tighten_with_W(self):
        rng = np.random.default_rng(22)
        for c in [random_css(12, 5, 5, rng) for _ in range(6)]:
            exact = float(exact_block_failure(c))
            previous_gap = None
            for W in (2, 3, 4, 5):
                t = truncated_failure(c, W=W)
                self.assertLessEqual(t["p_hat"], exact + 1e-14)
                self.assertGreaterEqual(t["upper"], exact - 1e-14)
                gap = t["upper"] - t["p_hat"]
                if previous_gap is not None:
                    self.assertLessEqual(gap, previous_gap + 1e-14)
                previous_gap = gap

    def test_leading_coefficients(self):
        s = steane()
        t = truncated_failure(s, W=3)
        self.assertEqual(t["F"][0], 0)
        self.assertEqual(t["F"][1], 0)          # d = 3: all weight-1 errors corrected
        self.assertGreater(t["F"][2], 0)        # d = 3 implies failing weight-2 errors
        # Steane: 7 weight-3 logicals per sector, each gives 3 failing weight-2 errors.
        self.assertEqual(t["F_X"][2], 21)
        self.assertEqual(t["F_Z"][2], 21)
        p = perlin_20_4_4()
        t = truncated_failure(p, W=3)
        self.assertEqual(t["F"][1], 0)
        self.assertGreater(t["F"][2], 0)        # d = 4 still fails some weight-2 errors

    def test_n40_runs_fast(self):
        from qecpareto.code import CSSCode
        rng = np.random.default_rng(40)
        c = random_css(40, 19, 19, rng)
        tic = time.perf_counter()
        t = truncated_failure(c, W=4)
        self.assertLess(time.perf_counter() - tic, 5.0)
        self.assertEqual(t["F"][1], 0)
        self.assertLess(t["tail"], 1e-4)


if __name__ == "__main__":
    unittest.main()
