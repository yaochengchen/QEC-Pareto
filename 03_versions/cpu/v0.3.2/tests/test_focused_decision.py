"""Pure geometry checks for finite-pool analysis, not quantum-code evidence."""

import unittest
from fractions import Fraction

from qecpareto.decision import (
    as_fraction_point,
    group_objective_duplicates,
    linear_normalize,
    nondominated_groups,
    positive_weight_certificates,
    select_representative_indices,
    threshold_staircase,
    weighted_sum_ties,
)


class FocusedDecisionTests(unittest.TestCase):
    def test_as_fraction_point_uses_decimal_string_for_floats_and_requires_two_values(self):
        self.assertEqual(
            as_fraction_point((1, "0.125")),
            (Fraction(1), Fraction(1, 8)),
        )
        self.assertEqual(as_fraction_point((0.1, 0.2)), (Fraction("0.1"), Fraction("0.2")))
        for point in ((1,), (1, 2, 3)):
            with self.assertRaises(ValueError):
                as_fraction_point(point)

    def test_duplicate_groups_are_exact_sorted_and_keep_original_indices(self):
        points = [(2, 3), (1, "0.5"), (2, 3), (1, Fraction(1, 2))]
        groups = group_objective_duplicates(points)
        self.assertEqual(
            groups,
            [
                {"point": (Fraction(1), Fraction(1, 2)), "indices": (1, 3)},
                {"point": (Fraction(2), Fraction(3)), "indices": (0, 2)},
            ],
        )

    def test_nondominated_groups_keep_duplicates_and_handle_empty_input(self):
        points = [(1, 4), (2, 3), (1, 4), (3, 5), (4, 1)]
        self.assertEqual(
            nondominated_groups(points),
            [
                {"point": (Fraction(1), Fraction(4)), "indices": (0, 2)},
                {"point": (2, 3), "indices": (1,)},
                {"point": (4, 1), "indices": (4,)},
            ],
        )
        self.assertEqual(nondominated_groups([]), [])

    def test_positive_weight_certificates_cover_supported_isolated_and_unsupported(self):
        # Hand-built points test geometry only; they are not quantum-code evidence.
        points = [(0, 3), (Fraction(3, 2), Fraction(3, 2)), (3, 0), (1, Fraction(5, 2))]
        certificates = positive_weight_certificates(points)
        by_point = {item["point"]: item for item in certificates}
        self.assertEqual(by_point[(Fraction(0), Fraction(3))]["classification"], "supported")
        self.assertEqual(
            by_point[(Fraction(3, 2), Fraction(3, 2))]["classification"],
            "isolated_tie",
        )
        self.assertEqual(
            by_point[(Fraction(3, 2), Fraction(3, 2))]["original_classification"],
            "weakly_supported",
        )
        self.assertEqual(by_point[(Fraction(3), Fraction(0))]["classification"], "supported")
        self.assertEqual(by_point[(Fraction(1), Fraction(5, 2))]["classification"], "unsupported")
        self.assertEqual(
            by_point[(Fraction(3, 2), Fraction(3, 2))]["lambda_interval"],
            (Fraction(1, 2), Fraction(1, 2)),
        )

    def test_endpoint_only_weight_optima_are_not_positive_weight_support(self):
        # These dominated points tie only at lambda=0 or lambda=1, respectively.
        points = [(0, 0), (1, 0), (0, 1)]
        by_point = {item["point"]: item for item in positive_weight_certificates(points)}
        self.assertEqual(by_point[(Fraction(1), Fraction(0))]["classification"], "unsupported")
        self.assertEqual(by_point[(Fraction(0), Fraction(1))]["classification"], "unsupported")

    def test_weighted_sum_returns_all_exact_ties_and_rejects_invalid_lambdas(self):
        points = [(0, 3), (Fraction(3, 2), Fraction(3, 2)), (3, 0), (0, 3)]
        results = weighted_sum_ties(points, [Fraction(1, 2), Fraction(0), Fraction(1)])
        self.assertEqual(
            results[0]["groups"],
            [
                {"point": (Fraction(0), Fraction(3)), "indices": (0, 3)},
                {"point": (Fraction(3, 2), Fraction(3, 2)), "indices": (1,)},
                {"point": (Fraction(3), Fraction(0)), "indices": (2,)},
            ],
        )
        self.assertEqual(results[1]["groups"][0]["indices"], (2,))
        self.assertEqual(results[2]["groups"][0]["indices"], (0, 3))
        for invalid in ([Fraction(-1, 10)], [Fraction(11, 10)]):
            with self.assertRaises(ValueError):
                weighted_sum_ties(points, invalid)

    def test_threshold_staircase_keeps_exact_ties_and_marks_infeasible_thresholds(self):
        points = [(Fraction(1, 10), 5), (Fraction(1, 5), 3), (Fraction(1, 5), 3), (Fraction(1, 2), 1)]
        results = threshold_staircase(points, [Fraction(0), Fraction(1, 5), Fraction(1, 2)])
        self.assertEqual(results[0]["feasible"], False)
        self.assertIsNone(results[0]["min_B"])
        self.assertEqual(results[1]["feasible"], True)
        self.assertEqual(results[1]["min_B"], Fraction(3))
        self.assertEqual(results[1]["point"], (Fraction(1, 5), Fraction(3)))
        self.assertEqual(results[1]["indices"], (1, 2))
        self.assertEqual(results[2]["min_B"], Fraction(1))
        empty = threshold_staircase([], [Fraction(0), Fraction(1)])
        self.assertTrue(all(not item["feasible"] for item in empty))

    def test_threshold_cost_tie_break_uses_lower_failure_rate(self):
        points = [(Fraction(1, 5), 3), (Fraction(1, 10), 3), (Fraction(1, 10), 3)]
        result = threshold_staircase(points, [Fraction(1, 5)])[0]
        self.assertEqual(result["min_B"], Fraction(3))
        self.assertEqual(result["point"], (Fraction(1, 10), Fraction(3)))
        self.assertEqual(result["indices"], (1, 2))

    def test_representatives_choose_endpoints_and_only_choose_middle_with_three_points(self):
        points = [(1, 4), (2, 3), (3, 2), (4, 1), (2, 3)]
        selected = select_representative_indices(points)
        self.assertEqual(selected, {"lowest_P": 0, "lowest_B": 3, "middle": 2})
        self.assertEqual(select_representative_indices([(1, 2)]), {"lowest_P": 0, "lowest_B": 0})
        self.assertEqual(select_representative_indices([(1, 3), (2, 2)]), {"lowest_P": 0, "lowest_B": 1})

    def test_linear_normalization_is_exact_and_preserves_geometry(self):
        # The original axes receive different positive scales and nonzero shifts.
        points = [(10, 4), (13, Fraction(-1, 2)), (16, -5), (12, Fraction(5, 2))]
        normalized = linear_normalize(points, (10, 16), (-5, 4))
        self.assertEqual(
            normalized,
            [(Fraction(0), Fraction(1)), (Fraction(1, 2), Fraction(1, 2)),
             (Fraction(1), Fraction(0)), (Fraction(1, 3), Fraction(5, 6))],
        )
        self.assertEqual(
            [item["indices"] for item in nondominated_groups(points)],
            [item["indices"] for item in nondominated_groups(normalized)],
        )
        original_classes = {
            index: item["classification"]
            for item in positive_weight_certificates(points)
            for index in item["indices"]
        }
        normalized_classes = {
            index: item["classification"]
            for item in positive_weight_certificates(normalized)
            for index in item["indices"]
        }
        self.assertEqual(original_classes, normalized_classes)
        for bounds in (((1, 1), (0, 3)), ((0, 3), (2, 2)), ((1, 0), (0, 3))):
            with self.assertRaises(ValueError):
                linear_normalize(points, bounds[0], bounds[1])
        with self.assertRaises(ValueError):
            linear_normalize([(17, 0)], (10, 16), (-5, 4))


if __name__ == "__main__":
    unittest.main()
