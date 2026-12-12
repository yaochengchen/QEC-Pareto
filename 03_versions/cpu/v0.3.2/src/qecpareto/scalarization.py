"""Exact two-objective Pareto and positive weighted-sum certificates."""

from __future__ import annotations

from fractions import Fraction


def exact_pareto_indices(points) -> list[int]:
    """Indices of distinct nondominated points for exact minimization."""
    canonical = [(Fraction(x), Fraction(y)) for x, y in points]
    kept = []
    seen = set()
    for index, point in enumerate(canonical):
        if point in seen:
            continue
        seen.add(point)
        dominated = any(
            other[0] <= point[0]
            and other[1] <= point[1]
            and (other[0] < point[0] or other[1] < point[1])
            for other in canonical
        )
        if not dominated:
            kept.append(index)
    return kept


def _fraction_payload(value: Fraction) -> dict:
    return {
        "numerator": value.numerator,
        "denominator": value.denominator,
        "decimal": float(value),
    }


def classify_weighted_sum(points) -> list[dict]:
    """Classify points by exact optimality for lambda*x+(1-lambda)*y.

    `supported` means an open interval of strictly positive weights,
    `weakly_supported` means one isolated lambda in (0,1), and `unsupported`
    means no strictly positive weight pair makes the point globally optimal.
    """
    canonical = [(Fraction(x), Fraction(y)) for x, y in points]
    results = []
    for point in canonical:
        lower, upper = Fraction(0), Fraction(1)
        feasible = True
        for other in canonical:
            coefficient = (point[0] - point[1]) - (other[0] - other[1])
            bound = other[1] - point[1]
            if coefficient > 0:
                upper = min(upper, bound / coefficient)
            elif coefficient < 0:
                lower = max(lower, bound / coefficient)
            elif bound < 0:
                feasible = False
                break
        lower = max(lower, Fraction(0))
        upper = min(upper, Fraction(1))
        if not feasible or lower > upper:
            classification = "unsupported"
        elif lower < upper and upper > 0 and lower < 1:
            classification = "supported"
        elif lower == upper and 0 < lower < 1:
            classification = "weakly_supported"
        else:
            classification = "unsupported"
        results.append({
            "classification": classification,
            "lambda_interval": [_fraction_payload(lower), _fraction_payload(upper)]
            if feasible else None,
            "positive_weights_required": True,
            "inequality": "lambda*x + (1-lambda)*y is globally minimal",
        })
    return results

