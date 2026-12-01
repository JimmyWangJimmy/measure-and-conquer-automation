"""Automated Measure & Conquer search and global optimization algorithms.

Implements four independent optimizers over arbitrary measure parameterizations:
  1. Quasiconvex Epigraph Bisection + Symmetrized Ellipsoid Cutting-Plane Method
  2. Adaptive Multi-Start Pattern Search (coordinate + normalized random directions)
  3. Nelder-Mead Simplex (derivative-free direct search)
  4. Differential Evolution (DE/rand/1/bin population heuristic)
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np


@dataclass
class OptimizationResult:
    method: str
    best_x: np.ndarray
    best_base: float
    best_exponent: float
    worst_label: str
    evaluations: int
    wall_time_sec: float
    history: List[float]


def quasiconvex_ellipsoid(
    eval_vg: Callable[[np.ndarray, float], Tuple[float, np.ndarray, str]],
    x0: np.ndarray,
    lo_base: float = 1.205,
    hi_base: float = 1.235,
    bisect_steps: int = 34,
    max_ellipsoid_iters: int = 2000,
    init_radius: float = 0.25,
) -> OptimizationResult:
    """Exact global quasiconvex minimization via epigraph bisection + symmetrized ellipsoid method."""
    t0 = time.perf_counter()
    K = len(x0)
    evals = 0
    best_x = np.array(x0, dtype=float)
    best_lbl = ""
    history: List[float] = []

    def check_feasible(base: float) -> Tuple[bool, np.ndarray, str]:
        nonlocal evals
        xc = np.array(x0, dtype=float)
        P = np.eye(K, dtype=float) * (init_radius ** 2)
        for _ in range(max_ellipsoid_iters):
            v, g, lbl = eval_vg(xc, base)
            evals += 1
            if v <= 1.0:
                return True, xc, lbl
            quad = float(g @ P @ g)
            if quad <= 1e-26:
                break
            gt = (P @ g) / math.sqrt(quad)
            xc = xc - (1.0 / (K + 1.0)) * gt
            P = (K * K / (K * K - 1.0)) * (P - (2.0 / (K + 1.0)) * np.outer(gt, gt))
            P = 0.5 * (P + P.T)
        return False, xc, ""

    lo, hi = lo_base, hi_base
    for _ in range(bisect_steps):
        mid = 0.5 * (lo + hi)
        ok, xf, lbl = check_feasible(mid)
        if ok:
            hi = mid
            best_x = xf
            best_lbl = lbl
        else:
            lo = mid
        history.append(hi)

    dt = time.perf_counter() - t0
    return OptimizationResult(
        method="quasiconvex_ellipsoid",
        best_x=best_x,
        best_base=hi,
        best_exponent=math.log2(hi),
        worst_label=best_lbl,
        evaluations=evals,
        wall_time_sec=dt,
        history=history,
    )


def pattern_search(
    objective: Callable[[np.ndarray], Tuple[float, str]],
    x0: np.ndarray,
    bounds: List[Tuple[float, float]],
    init_step: float = 0.03,
    min_step: float = 1e-7,
    n_random_dirs: int = 24,
    seed: int = 0,
) -> OptimizationResult:
    """Adaptive coordinate + random-direction pattern search."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    K = len(x0)
    lo_b = np.array([b[0] for b in bounds], dtype=float)
    hi_b = np.array([b[1] for b in bounds], dtype=float)

    x = np.clip(np.array(x0, dtype=float), lo_b, hi_b)
    best_v, best_lbl = objective(x)
    evals = 1
    history = [best_v]
    step = init_step

    while step >= min_step:
        improved = False
        dirs: List[np.ndarray] = []
        for i in range(K):
            e = np.zeros(K, dtype=float)
            e[i] = 1.0
            dirs.append(e)
            dirs.append(-e)
        dirs.append(np.ones(K) / math.sqrt(K))
        dirs.append(-np.ones(K) / math.sqrt(K))
        for _ in range(n_random_dirs):
            r = rng.standard_normal(K)
            nr = float(np.linalg.norm(r))
            if nr > 1e-12:
                dirs.append(r / nr)

        for d in dirs:
            cand = np.clip(x + step * d, lo_b, hi_b)
            v, lbl = objective(cand)
            evals += 1
            if v < best_v - 1e-12:
                best_v, best_lbl, x = v, lbl, cand
                improved = True
                history.append(best_v)
        if not improved:
            step *= 0.5

    dt = time.perf_counter() - t0
    return OptimizationResult(
        method="pattern_search",
        best_x=x,
        best_base=best_v,
        best_exponent=math.log2(best_v) if math.isfinite(best_v) else float("inf"),
        worst_label=best_lbl,
        evaluations=evals,
        wall_time_sec=dt,
        history=history,
    )


def nelder_mead(
    objective: Callable[[np.ndarray], Tuple[float, str]],
    x0: np.ndarray,
    bounds: List[Tuple[float, float]],
    init_scale: float = 0.02,
    max_iters: int = 800,
    tol: float = 1e-10,
) -> OptimizationResult:
    """Pure-NumPy Nelder-Mead simplex optimizer with box projection."""
    t0 = time.perf_counter()
    K = len(x0)
    lo_b = np.array([b[0] for b in bounds], dtype=float)
    hi_b = np.array([b[1] for b in bounds], dtype=float)

    simplex = [np.clip(np.array(x0, dtype=float), lo_b, hi_b)]
    for i in range(K):
        pt = simplex[0].copy()
        pt[i] = np.clip(pt[i] + init_scale, lo_b[i], hi_b[i])
        if abs(pt[i] - simplex[0][i]) < 1e-9:
            pt[i] = np.clip(pt[i] - init_scale, lo_b[i], hi_b[i])
        simplex.append(pt)

    vals = []
    lbls = []
    for pt in simplex:
        v, lbl = objective(pt)
        vals.append(v)
        lbls.append(lbl)
    evals = K + 1
    history = [min(vals)]

    for _ in range(max_iters):
        order = np.argsort(vals)
        simplex = [simplex[i] for i in order]
        vals = [vals[i] for i in order]
        lbls = [lbls[i] for i in order]
        history.append(vals[0])
        if vals[-1] - vals[0] < tol and np.max(np.linalg.norm(np.array(simplex) - simplex[0], axis=1)) < 1e-9:
            break

        centroid = np.mean(simplex[:-1], axis=0)
        # Reflection
        xr = np.clip(centroid + 1.0 * (centroid - simplex[-1]), lo_b, hi_b)
        vr, lr = objective(xr)
        evals += 1
        if vals[0] <= vr < vals[-2]:
            simplex[-1], vals[-1], lbls[-1] = xr, vr, lr
            continue
        if vr < vals[0]:
            # Expansion
            xe = np.clip(centroid + 2.0 * (xr - centroid), lo_b, hi_b)
            ve, le = objective(xe)
            evals += 1
            if ve < vr:
                simplex[-1], vals[-1], lbls[-1] = xe, ve, le
            else:
                simplex[-1], vals[-1], lbls[-1] = xr, vr, lr
            continue
        # Contraction
        xc = np.clip(centroid + 0.5 * (simplex[-1] - centroid), lo_b, hi_b)
        vc, lc = objective(xc)
        evals += 1
        if vc < vals[-1]:
            simplex[-1], vals[-1], lbls[-1] = xc, vc, lc
            continue
        # Shrink
        for i in range(1, K + 1):
            simplex[i] = np.clip(simplex[0] + 0.5 * (simplex[i] - simplex[0]), lo_b, hi_b)
            vals[i], lbls[i] = objective(simplex[i])
            evals += 1

    order = np.argsort(vals)
    dt = time.perf_counter() - t0
    best_v = vals[order[0]]
    return OptimizationResult(
        method="nelder_mead",
        best_x=simplex[order[0]],
        best_base=best_v,
        best_exponent=math.log2(best_v) if math.isfinite(best_v) else float("inf"),
        worst_label=lbls[order[0]],
        evaluations=evals,
        wall_time_sec=dt,
        history=history,
    )


def differential_evolution(
    objective: Callable[[np.ndarray], Tuple[float, str]],
    bounds: List[Tuple[float, float]],
    pop_size: int = 24,
    generations: int = 120,
    F: float = 0.6,
    CR: float = 0.85,
    seed: int = 0,
    seed_population: Optional[List[np.ndarray]] = None,
) -> OptimizationResult:
    """Pure-NumPy Differential Evolution (DE/rand/1/bin) global heuristic."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    K = len(bounds)
    lo_b = np.array([b[0] for b in bounds], dtype=float)
    hi_b = np.array([b[1] for b in bounds], dtype=float)

    pop = rng.uniform(lo_b, hi_b, size=(pop_size, K))
    # Ensure initial population respects monotone ordering for degree weights
    for i in range(pop_size):
        if seed_population is not None and i < len(seed_population):
            pop[i] = np.clip(seed_population[i], lo_b, hi_b)
        else:
            pop[i] = np.sort(pop[i])

    vals = np.empty(pop_size, dtype=float)
    lbls: List[str] = [""] * pop_size
    for i in range(pop_size):
        vals[i], lbls[i] = objective(pop[i])
    evals = pop_size
    best_idx = int(np.argmin(vals))
    history = [float(vals[best_idx])]

    for _ in range(generations):
        for i in range(pop_size):
            idxs = [j for j in range(pop_size) if j != i]
            a, b, c = rng.choice(idxs, size=3, replace=False)
            mutant = np.clip(pop[a] + F * (pop[b] - pop[c]), lo_b, hi_b)
            cross = rng.random(K) < CR
            cross[int(rng.integers(0, K))] = True
            trial = np.where(cross, mutant, pop[i])
            vt, lt = objective(trial)
            evals += 1
            if vt < vals[i]:
                pop[i] = trial
                vals[i] = vt
                lbls[i] = lt
                if vt < vals[best_idx]:
                    best_idx = i
        history.append(float(vals[best_idx]))

    dt = time.perf_counter() - t0
    best_v = float(vals[best_idx])
    return OptimizationResult(
        method="differential_evolution",
        best_x=pop[best_idx].copy(),
        best_base=best_v,
        best_exponent=math.log2(best_v) if math.isfinite(best_v) else float("inf"),
        worst_label=lbls[best_idx],
        evaluations=evals,
        wall_time_sec=dt,
        history=history,
    )
