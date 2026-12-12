import math
import unittest

import numpy as np

from qecpareto.code import random_css
from qecpareto.evaluate import Evaluator
from qecpareto.gf2 import rref
from qecpareto.perlin import (
    greedy_reduce_rows,
    memory_temperature,
    paper_aligned_search,
    published_energy,
    target_uphill_temperature,
)


class PerlinAlignedCorrectness(unittest.TestCase):
    def test_published_energy(self):
        self.assertAlmostEqual(published_energy(distance=4, multiplicity=5), math.log(5) / math.log(1000) - 4)

    def test_target_uphill_temperature_hits_requested_acceptance(self):
        deltas = [0.1, 0.2, -0.5, 0.4]
        target = 0.03
        temperature = target_uphill_temperature(deltas, target)
        observed = sum(math.exp(-delta / temperature) for delta in (0.1, 0.2, 0.4)) / 3
        self.assertAlmostEqual(observed, target, places=10)
        self.assertEqual(target_uphill_temperature([-1.0, 0.0], target), 1.0)

    def test_log_temperature_memory_uses_published_mu(self):
        self.assertAlmostEqual(memory_temperature(0.01, 1.0, 0.5), 0.1)

    def test_greedy_reduction_preserves_row_space(self):
        rows = (0b11110, 0b10111, 0b01111)
        reduced = greedy_reduce_rows(rows)
        self.assertEqual(rref(reduced), rref(rows))
        self.assertLessEqual(sum(row.bit_count() for row in reduced), sum(row.bit_count() for row in rows))

    def test_truncated_search_charges_and_rejects_dry_run(self):
        first = paper_aligned_search(Evaluator(6, 2, 2), seed=19, budget=80, epoch_size=12)
        second = paper_aligned_search(Evaluator(6, 2, 2), seed=19, budget=80, epoch_size=12)
        self.assertEqual(first["summary"]["queries"], 80)
        self.assertEqual(first["summary"]["dry_run_queries"], 12)
        self.assertTrue(all(not row["accepted"] for row in first["trace"] if row["phase"] == "dry_run"))
        comparable = lambda result: [
            {key: value for key, value in row.items() if key != "elapsed_seconds"}
            for row in result["trace"]
        ]
        self.assertEqual(comparable(first), comparable(second))
        self.assertEqual(first["summary"]["temperature_memory_mu"], 0.5)

    def test_shared_initial_pool_is_fully_charged_and_best_energy_starts_chain(self):
        rng = np.random.default_rng(411)
        pool = [random_css(6, 2, 2, rng) for _ in range(4)]
        result = paper_aligned_search(
            Evaluator(6, 2, 2), seed=41, budget=50, epoch_size=8, initial_pool=pool
        )
        self.assertEqual(result["summary"]["initial_pool_queries"], 4)
        self.assertEqual(sum(row["phase"] == "initial_pool" for row in result["trace"]), 4)
        energies = [published_energy(Evaluator(6, 2, 2)(code).d, Evaluator(6, 2, 2)(code).multiplicity) for code in pool]
        expected = pool[min(range(len(pool)), key=lambda index: energies[index])]
        self.assertEqual(result["annealing_start_code"]["hx_int"], list(expected.hx))


if __name__ == "__main__":
    unittest.main()
