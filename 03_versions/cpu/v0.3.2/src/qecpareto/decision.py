"""Exact finite-pool Pareto, weighted-sum, and threshold decisions."""

from __future__ import annotations

from fractions import Fraction
from typing import Iterable, Sequence

from .scalarization import classify_weighted_sum

Point = tuple[Fraction, Fraction]
PointGroup = dict[str, object]


def _fraction(value: object) -> Fraction:
    """Convert supported scalar inputs without exposing binary float tails."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, (int, float, str)):
        return Fraction(str(value))
    raise TypeError(f"Unsupported fraction value: {type(value).__name__}")


def as_fraction_point(point: Sequence[object]) -> Point:
    """Return a two-objective point with exact rational coordinates."""
    try:
        if len(point) != 2:
            raise ValueError("An objective point must have exactly two coordinates")
    except TypeError as error:
        raise ValueError("An objective point must be a two-item sequence") from error
    return _fraction(point[0]), _fraction(point[1])


def group_objective_duplicates(points: Iterable[Sequence[object]]) -> list[PointGroup]:
    """Group exactly equal points, retaining source indices in point order."""
    grouped: dict[Point, list[int]] = {}
    for index, raw_point in enumerate(points):
        grouped.setdefault(as_fraction_point(raw_point), []).append(index)
    return [
        {"point": point, "indices": tuple(grouped[point])}
        for point in sorted(grouped)
    ]


def nondominated_groups(points: Iterable[Sequence[object]]) -> list[PointGroup]:
    """Return distinct nondominated groups for two-objective minimization."""
    groups = group_objective_duplicates(points)
    front = []
    for group in groups:
        point = group["point"]
        if not any(
            other["point"] != point
            and other["point"][0] <= point[0]
            and other["point"][1] <= point[1]
            for other in groups
        ):
            front.append(group)
    return front


def positive_weight_certificates(points: Iterable[Sequence[object]]) -> list[dict[str, object]]:
    """Classify each distinct point by exact positive weighted-sum support.

    An ``unsupported`` certificate may still carry an inverted or endpoint-
    degenerate ``lambda_interval`` from the underlying inequalities. Callers
    must use ``classification`` to decide support; only a nonempty open
    interval or an interior isolated tie counts as positive-weight support.
    """
    groups = group_objective_duplicates(points)
    raw_certificates = classify_weighted_sum([group["point"] for group in groups])
    results = []
    for group, certificate in zip(groups, raw_certificates):
        original = certificate["classification"]
        lower_upper = certificate["lambda_interval"]
        interval = None
        if lower_upper is not None:
            interval = tuple(
                Fraction(value["numerator"], value["denominator"])
                for value in lower_upper
            )
        results.append(
            {
                "point": group["point"],
                "indices": group["indices"],
                "classification": "isolated_tie" if original == "weakly_supported" else original,
                "original_classification": original,
                "lambda_interval": interval,
            }
        )
    return results


def weighted_sum_ties(
    points: Iterable[Sequence[object]], lambdas: Iterable[object]
) -> list[dict[str, object]]:
    """Return all distinct minimizers and duplicate indices for each weight."""
    groups = group_objective_duplicates(points)
    results = []
    for raw_lambda in lambdas:
        weight = _fraction(raw_lambda)
        if not 0 <= weight <= 1:
            raise ValueError("A weighted-sum lambda must lie in [0, 1]")
        if not groups:
            results.append({"lambda": weight, "minimum_value": None, "groups": []})
            continue
        values = [
            weight * group["point"][0] + (1 - weight) * group["point"][1]
            for group in groups
        ]
        minimum = min(values)
        results.append(
            {
                "lambda": weight,
                "minimum_value": minimum,
                "groups": [group for group, value in zip(groups, values) if value == minimum],
            }
        )
    return results


def threshold_staircase(
    points: Iterable[Sequence[object]], thresholds: Iterable[object]
) -> list[dict[str, object]]:
    """For each P threshold, report the least B and deterministic P tie-break."""
    groups = group_objective_duplicates(points)
    results = []
    for raw_threshold in thresholds:
        threshold = _fraction(raw_threshold)
        feasible = [group for group in groups if group["point"][0] <= threshold]
        if not feasible:
            results.append(
                {"threshold": threshold, "feasible": False, "min_B": None, "point": None, "indices": ()}
            )
            continue
        minimum_b = min(group["point"][1] for group in feasible)
        tied = [group for group in feasible if group["point"][1] == minimum_b]
        selected = min(tied, key=lambda group: group["point"][0])
        results.append(
            {
                "threshold": threshold,
                "feasible": True,
                "min_B": minimum_b,
                "point": selected["point"],
                "indices": selected["indices"],
            }
        )
    return results


def select_representative_indices(
    front_points: Iterable[Sequence[object]],
) -> dict[str, int]:
    """Select deterministic low-P, low-B, and (if available) middle representatives."""
    groups = nondominated_groups(front_points)
    if not groups:
        return {}
    ordered = sorted(groups, key=lambda group: (group["point"][0], -group["point"][1]))
    representatives = {
        "lowest_P": ordered[0]["indices"][0],
        "lowest_B": min(ordered, key=lambda group: group["point"][1])["indices"][0],
    }
    if len(ordered) >= 3:
        representatives["middle"] = ordered[len(ordered) // 2]["indices"][0]
    return representatives


def linear_normalize(
    points: Iterable[Sequence[object]],
    x_bounds: Sequence[object],
    y_bounds: Sequence[object],
) -> list[Point]:
    """Normalize points exactly using fixed, inclusive external coordinate bounds."""
    try:
        if len(x_bounds) != 2 or len(y_bounds) != 2:
            raise ValueError("Each coordinate bound must contain a lower and upper value")
    except TypeError as error:
        raise ValueError("Coordinate bounds must be two-item sequences") from error
    x_min, x_max = map(_fraction, x_bounds)
    y_min, y_max = map(_fraction, y_bounds)
    if x_min >= x_max or y_min >= y_max:
        raise ValueError("Normalization bounds must have positive span")
    normalized = []
    for raw_point in points:
        x, y = as_fraction_point(raw_point)
        if not x_min <= x <= x_max or not y_min <= y <= y_max:
            raise ValueError("Point lies outside the fixed normalization bounds")
        normalized.append(((x - x_min) / (x_max - x_min), (y - y_min) / (y_max - y_min)))
    return normalized
