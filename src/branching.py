"""Core Measure & Conquer branching-number and recurrence utilities."""
from __future__ import annotations

import math
from typing import Iterator, Tuple


def branching_number(a: float, b: float, tol: float = 1e-13) -> float:
    """Solve x^{-a} + x^{-b} = 1 for the unique root x > 1 (tau(a, b)).

    Uses exact monotonic bisection on log(x) for numerical stability to machine precision.
    """
    if a <= 0.0 or b <= 0.0:
        return float("inf")
    if math.isinf(a) and math.isinf(b):
        return 1.0
    if math.isinf(a) or math.isinf(b):
        return 1.0

    # Bracket ln(x): at ln(x) = ln(2)/max(a,b), sum >= 1; at ln(x) = ln(2)/min(a,b), sum <= 1.
    lo = math.log(2.0) / max(a, b)
    hi = math.log(2.0) / min(a, b)
    # Safeguard brackets
    while math.exp(-lo * a) + math.exp(-lo * b) < 1.0:
        lo *= 0.5
    while math.exp(-hi * a) + math.exp(-hi * b) > 1.0:
        hi *= 2.0

    for _ in range(100):
        mid = 0.5 * (lo + hi)
        val = math.exp(-mid * a) + math.exp(-mid * b)
        if val > 1.0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol:
            break
    return math.exp(0.5 * (lo + hi))


def exponent_base2(base: float) -> float:
    """Convert exponential base c (O*(c^n)) to base-2 exponent alpha = log2(c) (O*(2^{alpha n}))."""
    if not math.isfinite(base) or base <= 0.0:
        return float("inf")
    return math.log2(base)


def compositions(total: int, parts: int) -> Iterator[Tuple[int, ...]]:
    """Yield all tuples of `parts` non-negative integers summing to `total`."""
    if parts == 1:
        yield (total,)
        return
    for x in range(total + 1):
        for rest in compositions(total - x, parts - 1):
            yield (x,) + rest


def weighted_partitions(target: int, max_weight: int) -> Iterator[Tuple[int, ...]]:
    """Yield all tuples (p_1, ..., p_{max_weight}) with sum_{h=1}^{max_weight} h * p_h = target."""
    def _rec(rem: int, h: int, tail: Tuple[int, ...]) -> Iterator[Tuple[int, ...]]:
        if h == 1:
            yield (rem,) + tail
            return
        for cnt in range(rem // h + 1):
            yield from _rec(rem - h * cnt, h - 1, (cnt,) + tail)

    yield from _rec(target, max_weight, ())
