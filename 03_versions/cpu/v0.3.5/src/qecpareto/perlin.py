"""Paper-aligned CPU implementation of Perlin et al. arXiv:2607.19574v1."""

from __future__ import annotations

import math
import time

import numpy as np

from .code import CSSCode, random_css
from .gf2 import minimum_weight_basis, span_array
from .pareto import Archive, hypervolume


def published_energy(distance: int, multiplicity: int, p: float = 1e-3) -> float:
    if distance < 1 or multiplicity < 1 or not 0 < p < 1:
        raise ValueError("Invalid distance, multiplicity, or p")
    return math.log(multiplicity) / math.log(1 / p) - distance


def target_uphill_temperature(deltas, target: float, fallback: float = 1.0) -> float:
    """Solve mean(exp(-delta/T))=target over strictly uphill proposals."""
    if not 0 < target < 1:
        raise ValueError("Target acceptance must lie in (0,1)")
    positive = [float(delta) for delta in deltas if delta > 0]
    if not positive:
        return float(fallback)
    low = 1e-15
    high = max(1.0, max(positive))

    def acceptance(temperature):
        return sum(math.exp(-min(745.0, delta / temperature)) for delta in positive) / len(positive)

    while acceptance(high) < target:
        high *= 2
    for _ in range(100):
        middle = (low + high) / 2
        if acceptance(middle) < target:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def memory_temperature(target_temperature: float, previous_temperature: float, mu: float = 0.5) -> float:
    if target_temperature <= 0 or previous_temperature <= 0 or not 0 <= mu < 1:
        raise ValueError("Temperatures must be positive and 0 <= mu < 1")
    return math.exp((1 - mu) * math.log(target_temperature) + mu * math.log(previous_temperature))


def greedy_reduce_rows(rows: tuple[int, ...]) -> tuple[int, ...]:
    """One sequential sweep of the paper's Eq. 47 generator reduction."""
    current = list(map(int, rows))
    for index, row in enumerate(tuple(current)):
        others = tuple(current[:index] + current[index + 1 :])
        candidates = [row ^ int(combination) for combination in span_array(others)]
        current[index] = min(candidates, key=lambda value: (value.bit_count(), value))
    return tuple(current)


def paper_aligned_search(
    evaluator,
    seed: int,
    budget: int,
    epoch_size: int = 40,
    target_initial: float = 1e-2,
    target_final: float = 1e-4,
    mu: float = 0.5,
    initial_code: CSSCode | None = None,
    initial_pool: list[CSSCode] | None = None,
) -> dict:
    """Adaptive SA with a charged rejected dry run and run-level query budget.

    `epoch_size=40` is the explicitly truncated fair-budget variant. Passing
    `epoch_size=10000` enables the paper-schedule pilot control logic.
    """
    if budget < 2 or epoch_size < 1:
        raise ValueError("Budget and epoch size are too small")
    if initial_code is not None and initial_pool is not None:
        raise ValueError("Specify initial_code or initial_pool, not both")
    rng = np.random.default_rng(seed)
    if initial_pool is None and initial_code is None:
        initial_rng = np.random.default_rng(seed + 2039)
        initial_code = random_css(evaluator.n, evaluator.rx, evaluator.rz, initial_rng)
    pool = list(initial_pool) if initial_pool is not None else [initial_code]
    if not pool:
        raise ValueError("Initial pool cannot be empty")
    if len(pool) >= budget:
        raise ValueError("Budget must exceed the initial pool size")
    archive, application = Archive(), Archive()
    trace = []
    started = time.perf_counter()

    def assess(code, phase, accepted=False, temperature=None, target=None):
        metric = evaluator(code)
        archive.add(code, metric)
        if metric.d >= 3:
            application.add(code, metric)
        trace.append({
            "query": len(trace) + 1,
            "phase": phase,
            "accepted": bool(accepted),
            "temperature": temperature,
            "target_uphill_acceptance": target,
            "d": metric.d,
            "m": metric.multiplicity,
            "energy": published_energy(metric.d, metric.multiplicity),
            "B_star": metric.check_total,
            "P_D": metric.p_L_reference,
            "code_key": [code.n, list(code.hx), list(code.hz)],
            "elapsed_seconds": time.perf_counter() - started,
        })
        return metric

    pool_metrics = [assess(code, "initial_pool", accepted=True) for code in pool]
    start_index = min(
        range(len(pool)),
        key=lambda index: published_energy(pool_metrics[index].d, pool_metrics[index].multiplicity),
    )
    current, current_metric = pool[start_index], pool_metrics[start_index]
    dry_count = min(epoch_size, budget - len(trace))
    deltas = []
    for _ in range(dry_count):
        candidate = current.mutate(rng)
        metric = assess(candidate, "dry_run", accepted=False)
        deltas.append(published_energy(metric.d, metric.multiplicity) - published_energy(current_metric.d, current_metric.multiplicity))
    remaining = budget - len(trace)
    epoch_count = math.ceil(remaining / epoch_size) if remaining else 0
    targets = np.geomspace(target_initial, target_final, max(1, epoch_count))
    if epoch_count:
        temperature = target_uphill_temperature(deltas, float(targets[0]))
        for epoch in range(epoch_count):
            target = float(targets[epoch])
            target_temperature = target_uphill_temperature(deltas, target)
            temperature = memory_temperature(target_temperature, temperature, mu)
            next_deltas = []
            for _ in range(min(epoch_size, budget - len(trace))):
                candidate = current.mutate(rng)
                metric = evaluator(candidate)
                delta = published_energy(metric.d, metric.multiplicity) - published_energy(current_metric.d, current_metric.multiplicity)
                accepted = delta <= 0 or rng.random() < math.exp(-min(745.0, delta / temperature))
                # Record the already-computed metric without a second evaluator query.
                archive.add(candidate, metric)
                if metric.d >= 3:
                    application.add(candidate, metric)
                trace.append({
                    "query": len(trace) + 1,
                    "phase": "anneal",
                    "accepted": bool(accepted),
                    "temperature": temperature,
                    "target_uphill_acceptance": target,
                    "d": metric.d,
                    "m": metric.multiplicity,
                    "energy": published_energy(metric.d, metric.multiplicity),
                    "B_star": metric.check_total,
                    "P_D": metric.p_L_reference,
                    "code_key": [candidate.n, list(candidate.hx), list(candidate.hz)],
                    "elapsed_seconds": time.perf_counter() - started,
                })
                next_deltas.append(delta)
                if accepted:
                    current, current_metric = candidate, metric
            deltas = next_deltas
    greedy_hx = greedy_reduce_rows(current.hx)
    greedy_hz = greedy_reduce_rows(current.hz)
    greedy_code = CSSCode(current.n, greedy_hx, greedy_hz)
    greedy_total = sum(row.bit_count() for row in (*greedy_hx, *greedy_hz))
    exact_total = sum(row.bit_count() for row in (*minimum_weight_basis(current.hx), *minimum_weight_basis(current.hz)))
    elapsed = time.perf_counter() - started
    return {
        "summary": {
            "method": "paper_aligned_truncated" if epoch_size < 10000 else "paper_schedule_pilot",
            "source": "Perlin, Steinberg, Criger, arXiv:2607.19574v1, Methods 3.1-3.5",
            "seed": seed,
            "n": evaluator.n,
            "k": evaluator.n - evaluator.rx - evaluator.rz,
            "budget": budget,
            "queries": evaluator.queries,
            "computations": evaluator.computations,
            "cache_hits": evaluator.cache_hits,
            "epoch_size": epoch_size,
            "initial_pool_queries": len(pool),
            "dry_run_queries": dry_count,
            "temperature_memory_mu": mu,
            "target_uphill_acceptance": [target_initial, target_final],
            "application_hv": hypervolume(application.points()),
            "application_success": bool(application.items),
            "application_points": len(application.items),
            "greedy_generator_total_weight": greedy_total,
            "exact_B_star": exact_total,
            "greedy_equals_exact_B_star": greedy_total == exact_total,
            "elapsed_seconds": elapsed,
            "alignment_limit": "truncated epoch/query schedule unless method=paper_schedule_pilot; not a reproduction of K=1e3 or 1e4",
        },
        "initial_pool": [code.as_dict() for code in pool],
        "annealing_start_code": current.as_dict() if not trace else pool[start_index].as_dict(),
        "final_code_before_greedy": current.as_dict(),
        "final_code_after_greedy": greedy_code.as_dict(),
        "archive": [{"code": code.as_dict(), "metrics": metric.as_dict()} for code, metric in archive.items],
        "application_archive": [{"code": code.as_dict(), "metrics": metric.as_dict()} for code, metric in application.items],
        "trace": trace,
    }

