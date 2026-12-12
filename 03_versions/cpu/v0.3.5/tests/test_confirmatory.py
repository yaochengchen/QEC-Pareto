import unittest

from qecpareto.evaluate import Evaluator
from qecpareto.search import search


class ConfirmatoryCorrectness(unittest.TestCase):
    def test_epsilon_constraint_sa_respects_shared_budget(self):
        result = search(Evaluator(6, 2, 2), "epsilon_sa", seed=17, budget=80)
        self.assertEqual(result.summary["queries"], 80)
        self.assertEqual(len(result.trace), 80)

    def test_frozen_repair_prefix_matches_paid_distance_sa(self):
        # V1 seed 23 has a deterministic first d>=3 hit at query 626 under
        # pure distance SA; held-out confirmatory seeds are not assumed to hit.
        common = dict(seed=23, budget=1500)
        baseline = search(Evaluator(10, 4, 4, protection_mode="decoded"), "distance_sa", **common)
        repaired = search(
            Evaluator(10, 4, 4, protection_mode="decoded"),
            "nsga2_mutation",
            constraint_mode="feasibility_first",
            feasibility_repair=True,
            repair_prefix_method="distance_sa",
            **common,
        )
        first_feasible = next(index for index, row in enumerate(baseline.trace) if row["d"] >= 3) + 1
        keys = ["d", "B_min", "p_L_reference", "accepted"]
        self.assertEqual(
            [[row[key] for key in keys] for row in baseline.trace[:first_feasible]],
            [[row[key] for key in keys] for row in repaired.trace[:first_feasible]],
        )
        self.assertEqual(repaired.summary["repair_queries"], first_feasible - 24)
        self.assertEqual(repaired.summary["queries"], 1500)
        self.assertEqual(repaired.summary["repair_prefix_method"], "distance_sa")


if __name__ == "__main__":
    unittest.main()
