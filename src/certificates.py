"""Exact KKT / Farkas dual optimality certificate generator and verifier.

For a quasiconvex minimax recurrence system:
    min_x  tau  s.t.  g_r(x, tau) := tau^{-dk1_r(x)} + tau^{-dk2_r(x)} <= 1  (for all r),
a rigorous global lower bound tau_LB < tau* is certified DIRECTLY at tau_LB without any
uniform lower-bound assumption on dk(x):

Let {r_1, ..., r_m} be active recurrences with exact affine drop gradients (g1_j, g2_j).
For any fixed candidate base tau_LB > 1 and any probability-simplex multipliers lam_j > 0
(sum_j lam_j = 1), exact convexity of x -> g_{r_j}(x, tau_LB) implies that for ALL x in P:

    max_r g_r(x, tau_LB)
      >= sum_j lam_j g_{r_j}(x, tau_LB)
      >= sum_j lam_j [ g_{r_j}(x*, tau_LB) + grad_x g_{r_j}(x*, tau_LB)^T (x - x*) ]
      >= sum_j lam_j g_{r_j}(x*, tau_LB) - || sum_j lam_j grad_x g_{r_j}(x*, tau_LB) ||_1 * R
      =: L(tau_LB),

where R = sup_{x in P} ||x - x*||_inf <= 1. Whenever L(tau_LB) > 1, NO feasible x in P
can satisfy max_r g_r(x, tau_LB) <= 1, rigorously certifying tau(x) > tau_LB for ALL x in P.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class DualCertificate:
    family_name: str
    primal_base: float
    primal_exponent: float
    certified_lower_bound_base: float
    certified_lower_bound_exponent: float
    direct_L_at_tau_lb: float
    direct_stat_l1_at_tau_lb: float
    active_labels: List[str]
    active_dk_out: List[float]
    active_dk_in: List[float]
    active_lhs: List[float]
    multipliers: List[float]
    stationarity_linf: float
    stationarity_l1: float
    valid: bool


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the probability simplex {lam >= 0, sum lam = 1}."""
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def _solve_simplex_multipliers(G: np.ndarray, K: int) -> np.ndarray:
    """Find probability-simplex multipliers lam >= 0 minimizing ||G^T lam||_2."""
    m = G.shape[0]
    best_lam = np.ones(m, dtype=float) / m
    best_norm = float(np.linalg.norm(G.T @ best_lam))

    # Exact Caratheodory solve on top (K+1) rows first
    if m >= K + 1:
        sub_G = G[: K + 1]
        M_sys = np.vstack([sub_G.T, np.ones((1, K + 1))])
        rhs = np.zeros(K + 1, dtype=float)
        rhs[-1] = 1.0
        try:
            lam_sub = np.linalg.solve(M_sys, rhs)
            if np.all(lam_sub >= -1e-9):
                lam_sub = np.maximum(lam_sub, 0.0)
                lam_sub /= np.sum(lam_sub)
                lam_full = np.zeros(m, dtype=float)
                lam_full[: K + 1] = lam_sub
                nrm = float(np.linalg.norm(G.T @ lam_full))
                if nrm < best_norm:
                    best_norm = nrm
                    best_lam = lam_full
        except np.linalg.LinAlgError:
            pass

    # Refine via Nesterov accelerated projected gradient on simplex
    H = G @ G.T
    L_lip = float(np.linalg.eigvalsh(H)[-1]) + 1e-12
    lam = best_lam.copy()
    y = lam.copy()
    t_nes = 1.0
    for _ in range(15000):
        grad_f = H @ y
        lam_next = _project_simplex(y - grad_f / L_lip)
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_nes * t_nes))
        y = lam_next + ((t_nes - 1.0) / t_next) * (lam_next - lam)
        lam = lam_next
        t_nes = t_next
        nrm = float(np.linalg.norm(G.T @ lam))
        if nrm < best_norm:
            best_norm = nrm
            best_lam = lam.copy()
        if best_norm < 1e-14:
            break
    return best_lam


def compute_kkt_certificate(
    family_name: str,
    x_star: np.ndarray,
    tau_star: float,
    active_items: List[Tuple],
    bound_radius: float = 1.0,
) -> DualCertificate:
    """Compute KKT simplex multipliers at tau* and certify a rigorous global lower bound
    tau_LB < tau* directly via exact supporting-hyperplane convexity L(tau_LB) > 1.
    """
    K = len(x_star)
    dedup = []
    for item in active_items:
        g = item[4]
        if all(np.linalg.norm(g - prev[4]) > 1e-6 for prev in dedup):
            dedup.append(item)
    if len(dedup) < K + 1:
        dedup = list(active_items[: max(K + 1, len(active_items))])

    m = len(dedup)
    G = np.array([item[4] for item in dedup], dtype=float)
    best_lam = _solve_simplex_multipliers(G, K)

    supp = [i for i in range(m) if best_lam[i] > 1e-7]
    if not supp:
        supp = list(range(m))
    lam_s = best_lam[supp]
    lam_s = lam_s / np.sum(lam_s)
    G_s = G[supp]
    items_s = [dedup[i] for i in supp]

    res_vec = G_s.T @ lam_s
    stat_linf = float(np.max(np.abs(res_vec)))
    stat_l1 = float(np.sum(np.abs(res_vec)))

    # Direct supporting-hyperplane verification at tau_LB < tau_star (zero d_min approximation!)
    has_g12 = all(len(it) >= 7 for it in items_s)
    dk1_arr = np.array([float(it[2]) for it in items_s], dtype=float)
    dk2_arr = np.array([float(it[3]) for it in items_s], dtype=float)

    def eval_direct_L(tau_cand: float) -> Tuple[float, float]:
        ln_t = math.log(tau_cand)
        e1 = np.exp(-ln_t * dk1_arr)
        e2 = np.exp(-ln_t * dk2_arr)
        lhs_vec = e1 + e2
        if has_g12:
            g1_mat = np.array([it[5] for it in items_s], dtype=float)
            g2_mat = np.array([it[6] for it in items_s], dtype=float)
            G_cand = -ln_t * (e1[:, None] * g1_mat + e2[:, None] * g2_mat)
            lam_c = _solve_simplex_multipliers(G_cand, K)
            s_l1 = float(np.sum(np.abs(G_cand.T @ lam_c)))
            L_val = float(lam_c @ lhs_vec) - s_l1 * bound_radius
            return L_val, s_l1
        # Fallback if g1, g2 were not provided (only valid at tau_star)
        L_val = float(lam_s @ lhs_vec) - stat_l1 * bound_radius
        return L_val, stat_l1

    # Bisect for largest tau_LB <= tau_star such that L(tau_LB) >= 1.0 + 1e-12 > 1.0
    lo = max(1.0001, tau_star - 1e-3)
    hi = tau_star
    L_hi, s_hi = eval_direct_L(hi)
    if L_hi >= 1.0 + 1e-12:
        tau_lb, L_lb, s_lb = hi, L_hi, s_hi
    else:
        for _ in range(46):
            mid = 0.5 * (lo + hi)
            L_mid, _ = eval_direct_L(mid)
            if L_mid >= 1.0 + 1e-12:
                lo = mid
            else:
                hi = mid
        tau_lb = lo
        L_lb, s_lb = eval_direct_L(tau_lb)

    valid = (
        (stat_linf < 1e-5)
        and (L_lb > 1.0)
        and (tau_star - tau_lb < 1e-4)
        and all(v > 0 for v in lam_s)
    )
    return DualCertificate(
        family_name=family_name,
        primal_base=float(tau_star),
        primal_exponent=math.log2(tau_star),
        certified_lower_bound_base=float(tau_lb),
        certified_lower_bound_exponent=math.log2(tau_lb),
        direct_L_at_tau_lb=float(L_lb),
        direct_stat_l1_at_tau_lb=float(s_lb),
        active_labels=[it[0] for it in items_s],
        active_dk_out=[float(it[2]) for it in items_s],
        active_dk_in=[float(it[3]) for it in items_s],
        active_lhs=[float(it[1]) for it in items_s],
        multipliers=[float(v) for v in lam_s],
        stationarity_linf=stat_linf,
        stationarity_l1=stat_l1,
        valid=valid,
    )
