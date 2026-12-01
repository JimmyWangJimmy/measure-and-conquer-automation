"""Exact KKT / Farkas dual optimality certificate generator and verifier.

For a quasiconvex minimax recurrence system:
    min_x  tau  s.t.  g_r(x, tau) := tau^{-dk1_r(x)} + tau^{-dk2_r(x)} <= 1  (for all r),
a dual certificate at (x*, tau*) consists of:
  - A subset of active recurrences {r_1, ..., r_m} with g_{r_j}(x*, tau*) >= 1 - eps_act,
  - Strictly positive dual multipliers lambda_1, ..., lambda_m > 0 with sum_j lambda_j = 1,
  - Stationarity: || sum_j lambda_j * grad_x g_{r_j}(x*, tau*) ||_inf <= eps_stat.

By convexity of x -> g_r(x, tau*) for fixed tau*:
    for ANY x in R^K,
    max_r g_r(x, tau*) >= sum_j lambda_j g_{r_j}(x, tau*)
                       >= sum_j lambda_j [ g_{r_j}(x*, tau*) + grad g_{r_j}(x*, tau*)^T (x - x*) ].
If g_{r_j}(x*, tau*) >= 1 - delta and ||sum_j lambda_j grad g_{r_j}(x*, tau*)||_1 <= eps_stat,
then for every x in [0, 1]^K:
    max_r g_r(x, tau*) >= 1 - delta - eps_stat * ||x - x*||_inf >= 1 - delta - eps_stat,
yielding an explicit, independently verifiable certified global lower bound tau_LB!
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
    n = len(v)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def compute_kkt_certificate(
    family_name: str,
    x_star: np.ndarray,
    tau_star: float,
    active_items: List[Tuple[str, float, float, float, np.ndarray]],
    bound_radius: float = 1.0,
) -> DualCertificate:
    """Find probability-simplex dual multipliers lambda >= 0 minimizing ||G^T lambda||_2^2.

    Uses exact active-set linear solve when m = K + 1 (Caratheodory minimal basis),
    with projected gradient / Frank-Wolfe fallback for arbitrary m >= K + 1.
    """
    K = len(x_star)
    # Deduplicate near-identical gradients (keeping highest LHS)
    dedup = []
    for item in active_items:
        lbl, lhs, dk1, dk2, g = item
        if all(np.linalg.norm(g - prev[4]) > 1e-6 for prev in dedup):
            dedup.append(item)
    if len(dedup) < K + 1:
        # Take all items if dedup reduced too much
        dedup = list(active_items[: max(K + 1, len(active_items))])

    # Try exact linear system on top (K+1) linearly independent active rows first:
    m = len(dedup)
    G = np.array([item[4] for item in dedup], dtype=float)  # shape (m, K)

    best_lam: np.ndarray = np.ones(m, dtype=float) / m
    best_norm = float(np.linalg.norm(G.T @ best_lam))

    # If m >= K + 1, try exact solve on top K+1 rows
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

    # Refine via accelerated projected gradient on simplex to minimize 0.5 ||G^T lam||_2^2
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
        if best_norm < 1e-13:
            break

    # Keep only support with multiplier > 1e-7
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

    # Compute rigorous certified lower bound tau_LB:
    # At any candidate tau_lb < tau_star, by convexity:
    #   min_{x in [0,1]^K} max_r g_r(x, tau_lb) >= sum_j lam_j g_{r_j}(x*, tau_lb) - ||sum_j lam_j grad g_{r_j}(x*, tau_lb)||_1 * bound_radius
    # Wait: even simpler, evaluate at tau_star directly and bisect for largest tau_lb where certified LHS > 1.0!
    def certified_min_lhs(tau_cand: float) -> float:
        ln_t = math.log(tau_cand)
        # Recompute exact g_r(x*, tau_cand) and exact grad at tau_cand:
        # Note: grad_x g_r(x*, tau_cand) is scaled cleanly relative to tau_star only if we know a1, a2;
        # Using our exact monotonicity of g_r(x, tau) in tau:
        # For any tau_cand <= tau_star:
        #   g_r(x, tau_cand) = tau_cand^{-dk1} + tau_cand^{-dk2}
        #                    = (tau_star/tau_cand)^{dk1} tau_star^{-dk1} + (tau_star/tau_cand)^{dk2} tau_star^{-dk2}
        #                    >= (tau_star/tau_cand)^{min(dk1, dk2)} * g_r(x, tau_star)!
        # Let d_min = min_j min(dk1_j, dk2_j) > 0:
        d_min = min(min(it[2], it[3]) for it in items_s)
        lhs_at_star = sum(lam_s[idx] * items_s[idx][1] for idx in range(len(items_s))) - stat_l1 * bound_radius
        return ((tau_star / tau_cand) ** d_min) * lhs_at_star

    # Largest tau_lb <= tau_star such that certified_min_lhs(tau_lb) >= 1.0:
    d_min = min(min(it[2], it[3]) for it in items_s)
    lhs_at_star = sum(lam_s[idx] * items_s[idx][1] for idx in range(len(items_s))) - stat_l1 * bound_radius
    if lhs_at_star >= 1.0:
        tau_lb = tau_star
    elif lhs_at_star > 0.0:
        tau_lb = tau_star * (lhs_at_star ** (1.0 / d_min))
    else:
        tau_lb = 1.0

    valid = (stat_linf < 1e-5) and (tau_star - tau_lb < 1e-4) and all(v > 0 for v in lam_s)
    return DualCertificate(
        family_name=family_name,
        primal_base=float(tau_star),
        primal_exponent=math.log2(tau_star),
        certified_lower_bound_base=float(tau_lb),
        certified_lower_bound_exponent=math.log2(tau_lb),
        active_labels=[it[0] for it in items_s],
        active_dk_out=[float(it[2]) for it in items_s],
        active_dk_in=[float(it[3]) for it in items_s],
        active_lhs=[float(it[1]) for it in items_s],
        multipliers=[float(v) for v in lam_s],
        stationarity_linf=stat_linf,
        stationarity_l1=stat_l1,
        valid=valid,
    )
