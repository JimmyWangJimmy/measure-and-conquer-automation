"""Exact KKT / Farkas dual optimality certificate generator with rigorous
rational + 50-digit outward-rounded interval arithmetic verification.

For a quasiconvex minimax recurrence system:
    min_x  tau  s.t.  g_r(x, tau) := tau^{-dk1_r(x)} + tau^{-dk2_r(x)} <= 1  (for all r),
a rigorously verified global lower bound tau_LB < tau* is proved using:
  1. An exact rational witness x_rat in Q^K,
  2. An exact rational lower-bound target tau_LB in Q (strictly below tau*),
  3. Exact rational probability-simplex multipliers lam_j = p_j / Q in Q_{>0} with sum_j p_j = Q,
  4. Outward-rounded 50-digit Decimal interval arithmetic bounding exp(-dk * ln(tau_LB))
     and its gradient with explicit +/- 10^{-40} transcendental guard bands, certifying:

        L_lo(tau_LB) := sum_j lam_j g_{r_j}^lo(x_rat, tau_LB)
                        - sum_i max(|grad_sum_i^lo|, |grad_sum_i^hi|) * R  >  1,

     where R = sup_{x in P} ||x - x_rat||_inf <= 1.
Because the bound holds under outward-rounded interval arithmetic with exact rational
multipliers summing identically to 1, it is immune to IEEE-754 floating-point cancellation.
"""
from __future__ import annotations

import decimal
import math
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import List, Tuple

import numpy as np


@dataclass
class DualCertificate:
    family_name: str
    primal_base: float
    primal_exponent: float
    certified_lower_bound_base: float
    certified_lower_bound_exponent: float
    certified_lower_bound_rational: str
    rational_witness_x: List[str]
    rational_multipliers_num: List[int]
    rational_multipliers_den: int
    interval_L_lo: str
    interval_stat_l1_hi: str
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


def _frac_to_dec_interval(q: Fraction, ctx_lo: decimal.Context, ctx_hi: decimal.Context) -> Tuple[Decimal, Decimal]:
    num, den = Decimal(q.numerator), Decimal(q.denominator)
    return ctx_lo.divide(num, den), ctx_hi.divide(num, den)


def _mul_interval(a: Tuple[Decimal, Decimal], b: Tuple[Decimal, Decimal],
                  ctx_lo: decimal.Context, ctx_hi: decimal.Context) -> Tuple[Decimal, Decimal]:
    lo_prods = [ctx_lo.multiply(a[i], b[j]) for i in (0, 1) for j in (0, 1)]
    hi_prods = [ctx_hi.multiply(a[i], b[j]) for i in (0, 1) for j in (0, 1)]
    return min(lo_prods), max(hi_prods)


def _add_interval(a: Tuple[Decimal, Decimal], b: Tuple[Decimal, Decimal],
                  ctx_lo: decimal.Context, ctx_hi: decimal.Context) -> Tuple[Decimal, Decimal]:
    return ctx_lo.add(a[0], b[0]), ctx_hi.add(a[1], b[1])


def verify_rational_interval_certificate(
    x_fracs: List[Fraction],
    tau_lb_frac: Fraction,
    lam_nums: List[int],
    lam_den: int,
    a1_rows: List[List[Fraction]],
    c1_vals: List[Fraction],
    a2_rows: List[List[Fraction]],
    c2_vals: List[Fraction],
    bound_radius: Fraction = Fraction(1, 1),
) -> Tuple[bool, Decimal, Decimal]:
    """Rigorously verify L(tau_LB) > 1 using 50-digit outward-rounded Decimal interval arithmetic.

    Every arithmetic operation uses directed rounding (ROUND_FLOOR / ROUND_CEILING), and every
    transcendental call (ln, exp) adds an explicit conservative +/- 10^{-40} guard band on top
    of 50-digit Decimal evaluation.
    """
    assert sum(lam_nums) == lam_den and all(p > 0 for p in lam_nums)
    K = len(x_fracs)
    m = len(lam_nums)

    ctx_lo = decimal.Context(prec=50, rounding=decimal.ROUND_FLOOR)
    ctx_hi = decimal.Context(prec=50, rounding=decimal.ROUND_CEILING)
    ctx_mid = decimal.Context(prec=50, rounding=decimal.ROUND_HALF_EVEN)
    guard = Decimal("1e-40")

    # Enclosure for ln(tau_LB)
    t_lo, t_hi = _frac_to_dec_interval(tau_lb_frac, ctx_lo, ctx_hi)
    ln_lo = ctx_lo.subtract(ctx_mid.ln(t_lo), guard)
    ln_hi = ctx_hi.add(ctx_mid.ln(t_hi), guard)
    ln_iv = (ln_lo, ln_hi)

    sum_g_lo = Decimal(0)
    grad_sum_iv: List[Tuple[Decimal, Decimal]] = [(Decimal(0), Decimal(0)) for _ in range(K)]

    for j in range(m):
        lam_q = Fraction(lam_nums[j], lam_den)
        lam_iv = _frac_to_dec_interval(lam_q, ctx_lo, ctx_hi)

        # Exact rational drops dk1, dk2 at rational witness x_fracs
        dk1_q = c1_vals[j] + sum(a1_rows[j][i] * x_fracs[i] for i in range(K))
        dk2_q = c2_vals[j] + sum(a2_rows[j][i] * x_fracs[i] for i in range(K))
        dk1_iv = _frac_to_dec_interval(dk1_q, ctx_lo, ctx_hi)
        dk2_iv = _frac_to_dec_interval(dk2_q, ctx_lo, ctx_hi)

        # Enclosures for exp(-dk1 * ln(tau_LB)) and exp(-dk2 * ln(tau_LB))
        p1_iv = _mul_interval(dk1_iv, ln_iv, ctx_lo, ctx_hi)
        p2_iv = _mul_interval(dk2_iv, ln_iv, ctx_lo, ctx_hi)
        # Since exp(-u) is decreasing in u: lower bound at p_hi, upper bound at p_lo
        e1_lo = ctx_lo.subtract(ctx_mid.exp(-p1_iv[1]), guard)
        e1_hi = ctx_hi.add(ctx_mid.exp(-p1_iv[0]), guard)
        e2_lo = ctx_lo.subtract(ctx_mid.exp(-p2_iv[1]), guard)
        e2_hi = ctx_hi.add(ctx_mid.exp(-p2_iv[0]), guard)
        e1_iv = (e1_lo, e1_hi)
        e2_iv = (e2_lo, e2_hi)

        g_lo = ctx_lo.add(e1_lo, e2_lo)
        sum_g_lo = ctx_lo.add(sum_g_lo, ctx_lo.multiply(lam_iv[0], g_lo))

        # Gradient coordinate i: -lam_j * ln(tau_LB) * (e1 * a1_i + e2 * a2_i)
        neg_lam_ln = _mul_interval(lam_iv, (-ln_iv[1], -ln_iv[0]), ctx_lo, ctx_hi)
        for i in range(K):
            a1_iv = _frac_to_dec_interval(a1_rows[j][i], ctx_lo, ctx_hi)
            a2_iv = _frac_to_dec_interval(a2_rows[j][i], ctx_lo, ctx_hi)
            t1 = _mul_interval(e1_iv, a1_iv, ctx_lo, ctx_hi)
            t2 = _mul_interval(e2_iv, a2_iv, ctx_lo, ctx_hi)
            inner = _add_interval(t1, t2, ctx_lo, ctx_hi)
            contrib = _mul_interval(neg_lam_ln, inner, ctx_lo, ctx_hi)
            grad_sum_iv[i] = _add_interval(grad_sum_iv[i], contrib, ctx_lo, ctx_hi)

    # Upper bound on ||sum_j lam_j grad g_j||_1
    stat_l1_hi = Decimal(0)
    for lo_v, hi_v in grad_sum_iv:
        abs_hi = max(abs(lo_v), abs(hi_v))
        stat_l1_hi = ctx_hi.add(stat_l1_hi, abs_hi)

    _, R_hi = _frac_to_dec_interval(bound_radius, ctx_lo, ctx_hi)
    L_lo = ctx_lo.subtract(sum_g_lo, ctx_hi.multiply(stat_l1_hi, R_hi))
    return (L_lo > Decimal(1)), L_lo, stat_l1_hi


def _quantize_simplex_rational(lam: np.ndarray, den: int = 10**9) -> List[int]:
    """Round probability simplex vector to exact positive integers summing identically to `den`."""
    raw = lam * den
    ints = np.floor(raw).astype(int)
    ints = np.maximum(ints, 1)
    diff = den - int(np.sum(ints))
    if diff > 0:
        order = np.argsort(-(raw - np.floor(raw)))
        for idx in order[:diff]:
            ints[idx] += 1
    elif diff < 0:
        order = np.argsort(raw - np.floor(raw))
        for idx in order:
            if diff == 0:
                break
            if ints[idx] > 1:
                ints[idx] -= 1
                diff += 1
    assert int(np.sum(ints)) == den and all(v > 0 for v in ints)
    return [int(v) for v in ints]


def compute_kkt_certificate(
    family_name: str,
    x_star: np.ndarray,
    tau_star: float,
    active_items: List[Tuple],
    bound_radius: float = 1.0,
) -> DualCertificate:
    """Compute KKT simplex multipliers at tau* and certify a rigorous rational + 50-digit
    outward-rounded interval arithmetic global lower bound tau_LB < tau* with L_lo(tau_LB) > 1.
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

    # Construct exact rational witness x_rat (10-decimal rational) and exact affine rows (a1, c1, a2, c2)
    x_fracs = [Fraction(round(float(v) * 10**10), 10**10) for v in x_star]
    has_g12 = all(len(it) >= 7 for it in items_s)
    dk1_arr = np.array([float(it[2]) for it in items_s], dtype=float)
    dk2_arr = np.array([float(it[3]) for it in items_s], dtype=float)

    # Infer exact rational affine coefficients (a1, c1, a2, c2) from exact integer/half-integer gradients
    def _to_exact_half_int(v: float) -> Fraction:
        return Fraction(int(round(2.0 * v)), 2)

    a1_rows: List[List[Fraction]] = []
    c1_vals: List[Fraction] = []
    a2_rows: List[List[Fraction]] = []
    c2_vals: List[Fraction] = []
    if has_g12:
        for it in items_s:
            g1, g2 = it[5], it[6]
            a1_r = [_to_exact_half_int(float(v)) for v in g1]
            a2_r = [_to_exact_half_int(float(v)) for v in g2]
            c1_f = float(it[2]) - float(g1 @ x_star)
            c2_f = float(it[3]) - float(g2 @ x_star)
            c1_q = _to_exact_half_int(c1_f)
            c2_q = _to_exact_half_int(c2_f)
            # Verify exact affine reconstruction to < 1e-9
            assert abs(float(c1_q) - c1_f) < 1e-8 and abs(float(c2_q) - c2_f) < 1e-8
            a1_rows.append(a1_r)
            c1_vals.append(c1_q)
            a2_rows.append(a2_r)
            c2_vals.append(c2_q)

    # Choose a clean 9-decimal rational tau_LB strictly below tau_star (visible gap ~1e-8)
    # and verify L_lo(tau_LB) > 1 rigorously in 50-digit outward-rounded interval arithmetic!
    lam_den = 10**9
    tau_lb_int = int(math.floor(tau_star * 10**8))  # strictly <= tau_star at 8th decimal place
    if tau_lb_int / 10**8 >= tau_star - 1e-9:
        tau_lb_int -= 1
    tau_lb_frac = Fraction(tau_lb_int, 10**8)

    interval_ok = False
    L_lo_dec = Decimal(0)
    stat_l1_hi_dec = Decimal(1)
    lam_nums = _quantize_simplex_rational(lam_s, lam_den)

    if has_g12:
        g1_mat = np.array([it[5] for it in items_s], dtype=float)
        g2_mat = np.array([it[6] for it in items_s], dtype=float)
        for shift in (0, 1, 5, 10, 50, 100):
            cand_frac = Fraction(tau_lb_int - shift, 10**8)
            cand_f = float(cand_frac)
            ln_t = math.log(cand_f)
            e1 = np.exp(-ln_t * dk1_arr)
            e2 = np.exp(-ln_t * dk2_arr)
            G_c = -ln_t * (e1[:, None] * g1_mat + e2[:, None] * g2_mat)
            lam_c = _solve_simplex_multipliers(G_c, K)
            cand_nums = _quantize_simplex_rational(lam_c, lam_den)
            ok_iv, L_lo_c, s_hi_c = verify_rational_interval_certificate(
                x_fracs, cand_frac, cand_nums, lam_den,
                a1_rows, c1_vals, a2_rows, c2_vals,
                Fraction(bound_radius).limit_denominator(10**6),
            )
            if ok_iv:
                tau_lb_frac = cand_frac
                lam_nums = cand_nums
                L_lo_dec = L_lo_c
                stat_l1_hi_dec = s_hi_c
                interval_ok = True
                break

    tau_lb_f = float(tau_lb_frac)
    valid = (
        interval_ok
        and (L_lo_dec > Decimal(1))
        and (tau_lb_f < tau_star)
        and (tau_star - tau_lb_f < 1e-4)
        and all(v > 0 for v in lam_nums)
    )
    return DualCertificate(
        family_name=family_name,
        primal_base=float(tau_star),
        primal_exponent=math.log2(tau_star),
        certified_lower_bound_base=tau_lb_f,
        certified_lower_bound_exponent=math.log2(tau_lb_f),
        certified_lower_bound_rational=f"{tau_lb_frac.numerator}/{tau_lb_frac.denominator}",
        rational_witness_x=[f"{q.numerator}/{q.denominator}" for q in x_fracs],
        rational_multipliers_num=lam_nums,
        rational_multipliers_den=lam_den,
        interval_L_lo=f"{L_lo_dec:.15f}",
        interval_stat_l1_hi=f"{stat_l1_hi_dec:.3e}",
        active_labels=[it[0] for it in items_s],
        active_dk_out=[float(it[2]) for it in items_s],
        active_dk_in=[float(it[3]) for it in items_s],
        active_lhs=[float(it[1]) for it in items_s],
        multipliers=[v / lam_den for v in lam_nums],
        stationarity_linf=stat_linf,
        stationarity_l1=stat_l1,
        valid=valid,
    )
