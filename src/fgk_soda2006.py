"""Exact Measure & Conquer analyzer for Fomin-Grandoni-Kratsch (SODA 2006).

Implements verbatim:
  - Algorithm `mis(G)` (Figure 3, p. 3 of FGK SODA 2006):
      (0) G = empty -> 0
      (1) Connected components
      (2) Dominance: N[w] <= N[v] -> mis(G - {v})
      (3) Foldable node v with d(v) <= 4 and <= 3 anti-edges in N(v) (min degree) -> 1 + mis(G_tilde(v))
      (4) Maximum-degree vertex v -> max{mis(G - {v} - M(v)), 1 + mis(G - N[v])}
  - Theorem 4.1 (Eqs. 4.2-4.6, O*(2^{0.298n}))
  - Theorem 4.2 (Appendix pp. 7-8 refinements, O*(2^{0.288n}))
  - Extended measure families F1-F4 (degree-only) and F5 ({3,4}-edge-weighted measure).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .branching import branching_number, compositions, exponent_base2, weighted_partitions


# Published human-selected anchors from FGK SODA 2006 (pp. 6, 8)
SODA06_THM41_WEIGHTS = (0.5596, 0.8405, 0.9562, 0.9964)
SODA06_THM42_WEIGHTS = (0.5139, 0.7783, 0.9230, 0.9842)


@dataclass
class RecurrenceResult:
    label: str
    degree: int
    dk_out: float
    dk_in: float
    base: float
    exponent: float


@dataclass
class EvaluationReport:
    sound: bool
    soundness_message: str
    max_base: float
    max_exponent: float
    worst_recurrence: Optional[RecurrenceResult]
    top_recurrences: List[RecurrenceResult]
    num_recurrences: int


def unpack_degree_weights(x: np.ndarray, D: int = 7, allow_w12: bool = False) -> np.ndarray:
    """Expand free weight vector x into full array w[0 .. 2*D+2] with w[i] = 1 for i >= D."""
    off = 1 if allow_w12 else 3
    w = np.zeros(2 * D + 3, dtype=float)
    w[off:D] = x
    w[D:] = 1.0
    return w


def check_soda06_degree_soundness(
    w: np.ndarray,
    D: int = 7,
    require_concave: bool = True,
    tol: float = 1e-12,
) -> Tuple[bool, str]:
    """Verify all FGK SODA 2006 soundness constraints on degree weights w[0..2D+2]."""
    if w[0] != 0.0:
        return False, "w_0 must be 0"
    for i in range(1, D + 1):
        if w[i] < -tol or w[i] > 1.0 + tol:
            return False, f"w_{i}={w[i]} out of [0, 1]"
        if w[i] < w[i - 1] - tol:
            return False, f"monotonicity violated at degree {i}: w_{i} < w_{i-1}"
    if require_concave:
        for i in range(3, D):
            dw_i = w[i] - w[i - 1]
            dw_ip1 = w[i + 1] - w[i]
            if dw_i < dw_ip1 - tol:
                return False, f"concavity violated at degree {i}: dw_{i} < dw_{i+1}"
    # Folding (4.2): d=2
    for a in range(2, D + 1):
        for b in range(a, D + 1):
            if w[2] + w[a] + w[b] - w[a + b - 2] < -tol:
                return False, f"folding (4.2) violated at ({a},{b})"
    # Folding (4.3): d=3
    for a in range(3, D + 1):
        for b in range(a, D + 1):
            for c in range(3, D + 1):
                if w[3] + w[a] + w[b] + w[c] - w[a + c - 2] - w[b + c - 2] < -tol:
                    return False, f"folding (4.3) violated at ({a},{b},{c})"
    # Folding (4.4): d=4 two non-incident edges (d_i >= 4)
    for d1 in range(4, D + 1):
        for d2 in range(4, D + 1):
            for d3 in range(4, D + 1):
                for d4 in range(4, D + 1):
                    lhs = (
                        w[4] + w[d1] + w[d2] + w[d3] + w[d4]
                        - w[d1 + d3 - 3] - w[d2 + d4 - 3] - w[d1 + d4 - 2]
                    )
                    if lhs < -tol:
                        return False, f"folding (4.4) violated at ({d1},{d2},{d3},{d4})"
    # Folding (4.5): d=4 triangle (d1,d2,d3 >= 4, d4 >= 3)
    for d1 in range(4, D + 1):
        for d2 in range(d1, D + 1):
            for d3 in range(d2, D + 1):
                for d4 in range(3, D + 1):
                    lhs = (
                        w[4] + w[d1] + w[d2] + w[d3] + w[d4]
                        - w[d1 + d4 - 2] - w[d2 + d4 - 2] - w[d3 + d4 - 2]
                    )
                    if lhs < -tol:
                        return False, f"folding (4.5) violated at ({d1},{d2},{d3},{d4})"
    return True, "OK"


class FGKSoda2006DegreeAnalyzer:
    """Vectorized exact analyzer & subgradient oracle for FGK SODA 2006 degree-only families F1-F4."""

    def __init__(
        self,
        D: int = 7,
        refined: bool = True,
        require_concave: bool = True,
        allow_w12: bool = False,
    ) -> None:
        self.D = D
        self.refined = refined
        self.require_concave = require_concave
        self.allow_w12 = allow_w12
        self.off = 1 if allow_w12 else 3
        self.K = D - self.off
        self._build_linear_constraints()
        self._build_recurrence_matrices()

    def _add_linear_con(
        self,
        rows: List[np.ndarray],
        rhs_list: List[float],
        names: List[str],
        coeffs: List[Tuple[int, float]],
        rhs: float,
        name: str,
    ) -> None:
        row = np.zeros(self.K, dtype=float)
        c_const = 0.0
        for deg, coef in coeffs:
            if deg == 0 or deg < self.off:
                continue
            if deg < self.D:
                row[deg - self.off] += coef
            else:
                c_const += coef
        rows.append(row)
        rhs_list.append(rhs - c_const)
        names.append(name)

    def _build_linear_constraints(self) -> None:
        rows: List[np.ndarray] = []
        rhs: List[float] = []
        names: List[str] = []
        D = self.D

        # Range & monotonicity: 0 <= w_off <= ... <= w_{D-1} <= 1
        self._add_linear_con(rows, rhs, names, [(self.off, 1.0)], 0.0, f"w_{self.off}>=0")
        for deg in range(self.off, D - 1):
            self._add_linear_con(rows, rhs, names, [(deg + 1, 1.0), (deg, -1.0)], 0.0, f"mono({deg+1})")
        self._add_linear_con(rows, rhs, names, [(D - 1, -1.0)], -1.0, f"w_{D-1}<=1")

        # Optional concavity
        if self.require_concave:
            for deg in range(3, D):
                self._add_linear_con(
                    rows, rhs, names,
                    [(deg, 2.0), (deg - 1, -1.0), (deg + 1, -1.0)],
                    0.0, f"concave({deg})",
                )

        # Folding (4.2)-(4.5)
        for a in range(2, D + 1):
            for b in range(a, D + 1):
                self._add_linear_con(
                    rows, rhs, names,
                    [(2, 1.0), (a, 1.0), (b, 1.0), (a + b - 2, -1.0)],
                    0.0, f"fold4.2({a},{b})",
                )
        for a in range(3, D + 1):
            for b in range(a, D + 1):
                for c in range(3, D + 1):
                    self._add_linear_con(
                        rows, rhs, names,
                        [(3, 1.0), (a, 1.0), (b, 1.0), (c, 1.0), (a + c - 2, -1.0), (b + c - 2, -1.0)],
                        0.0, f"fold4.3({a},{b},{c})",
                    )
        for d1 in range(4, D + 1):
            for d2 in range(4, D + 1):
                for d3 in range(4, D + 1):
                    for d4 in range(4, D + 1):
                        self._add_linear_con(
                            rows, rhs, names,
                            [
                                (4, 1.0), (d1, 1.0), (d2, 1.0), (d3, 1.0), (d4, 1.0),
                                (d1 + d3 - 3, -1.0), (d2 + d4 - 3, -1.0), (d1 + d4 - 2, -1.0),
                            ],
                            0.0, f"fold4.4({d1},{d2},{d3},{d4})",
                        )
        for d1 in range(4, D + 1):
            for d2 in range(d1, D + 1):
                for d3 in range(d2, D + 1):
                    for d4 in range(3, D + 1):
                        self._add_linear_con(
                            rows, rhs, names,
                            [
                                (4, 1.0), (d1, 1.0), (d2, 1.0), (d3, 1.0), (d4, 1.0),
                                (d1 + d4 - 2, -1.0), (d2 + d4 - 2, -1.0), (d3 + d4 - 2, -1.0),
                            ],
                            0.0, f"fold4.5({d1},{d2},{d3},{d4})",
                        )

        self.L_mat = np.asarray(rows, dtype=float)
        self.L_rhs = np.asarray(rhs, dtype=float)
        self.L_names = names

    def _build_recurrence_matrices(self) -> None:
        D = self.D
        off = self.off
        K = self.K
        self.by_d: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]] = {}
        total_recs = 0

        for d in range(3, D + 1):
            rA1, rc1, rA2, rc2, rP, lbls = [], [], [], [], [], []
            for m in compositions(d, d - 2):
                m3 = m[0]
                if self.refined:
                    sum_deg_closed = d + sum((i + 3) * m[i] for i in range(len(m)))
                    p_base = d + m3
                    p_par = p_base + ((sum_deg_closed + p_base) % 2)
                    if d == 3:
                        p_min = 6
                    elif d == 4:
                        p_min = 7 if m[1] == 3 else 8
                    else:
                        p_min = p_par
                else:
                    p_min = d + m3

                a1 = np.zeros(K, dtype=float)
                c1 = 0.0
                a2 = np.zeros(K, dtype=float)
                c2 = 0.0
                if off <= d < D:
                    a1[d - off] += 1.0
                    a2[d - off] += 1.0
                else:
                    c1 += 1.0
                    c2 += 1.0
                for i, mi in enumerate(m):
                    if mi == 0:
                        continue
                    deg = i + 3
                    if off <= deg < D:
                        a1[deg - off] += mi
                        a2[deg - off] += mi
                    else:
                        c1 += mi
                        c2 += mi
                    if deg - 1 >= off:
                        if deg - 1 < D:
                            a1[deg - 1 - off] -= mi
                        else:
                            c1 -= mi

                for p in weighted_partitions(p_min, d):
                    if self.refined and d == 3 and p[2] >= 2:
                        continue
                    aa1 = a1.copy()
                    cc1 = c1
                    if p[d - 1] > 0:
                        if off <= d < D:
                            aa1[d - off] += p[d - 1]
                        else:
                            cc1 += p[d - 1]
                    dm1 = max(3, d - 1)
                    if p[d - 2] > 0:
                        if off <= dm1 < D:
                            aa1[dm1 - off] += p[d - 2]
                        else:
                            cc1 += p[d - 2]
                    if self.refined and d == 3:
                        if p[2] > 0 or p[1] == 3:
                            aa1[3 - off] += 1.0
                            if off <= 2:
                                aa1[2 - off] -= 1.0
                        elif p[0] == 6:
                            if off <= 2:
                                aa1[2 - off] += 1.0
                            aa1[3 - off] += 2.0
                            if 4 < D:
                                aa1[4 - off] -= 1.0
                            else:
                                cc1 -= 1.0
                    rA1.append(aa1)
                    rc1.append(cc1)
                    rA2.append(a2)
                    rc2.append(c2)
                    rP.append(p)
                    lbls.append(f"d={d} m={m} p={p}")

            self.by_d[d] = (
                np.asarray(rA1, dtype=float),
                np.asarray(rc1, dtype=float),
                np.asarray(rA2, dtype=float),
                np.asarray(rc2, dtype=float),
                np.asarray(rP, dtype=float),
                lbls,
            )
            total_recs += len(lbls)

        # High-degree dominating recurrences: d >= D + 1
        hA1, hc1, hA2, hc2, hlbls = [], [], [], [], []
        for m in compositions(D + 1, D - 1):
            a1 = np.zeros(K, dtype=float)
            c1 = 1.0
            a2 = np.zeros(K, dtype=float)
            c2 = 1.0 + float(m[D - 2])
            for i in range(D - 2):
                mi = m[i]
                if mi == 0:
                    continue
                deg = i + 3
                if deg < D:
                    a1[deg - off] += mi
                    a2[deg - off] += mi
                else:
                    c1 += mi
                    c2 += mi
                if deg - 1 >= off:
                    if deg - 1 < D:
                        a1[deg - 1 - off] -= mi
                    else:
                        c1 -= mi
            hA1.append(a1)
            hc1.append(c1)
            hA2.append(a2)
            hc2.append(c2)
            hlbls.append(f"d>={D+1} m={m}")

        self.high = (
            np.asarray(hA1, dtype=float),
            np.asarray(hc1, dtype=float),
            np.asarray(hA2, dtype=float),
            np.asarray(hc2, dtype=float),
            hlbls,
        )
        total_recs += len(hlbls)
        self.num_recurrences = total_recs

    def _compute_n2_drops(self, w: np.ndarray, d: int) -> Tuple[np.ndarray, np.ndarray]:
        """Exact sound N^2(v) vertex drop c_h = min_{j in max(3,h)..d} (w_j - w_{j-h}) and its Jacobian."""
        c_vec = np.zeros(d, dtype=float)
        G_c = np.zeros((d, self.K), dtype=float)
        for h in range(1, d + 1):
            best_j = max(3, h)
            best_v = w[best_j] - w[best_j - h]
            for j in range(max(3, h) + 1, d + 1):
                vv = w[j] - w[j - h]
                if vv < best_v:
                    best_v = vv
                    best_j = j
            c_vec[h - 1] = best_v
            if self.off <= best_j < self.D:
                G_c[h - 1, best_j - self.off] += 1.0
            if self.off <= best_j - h < self.D:
                G_c[h - 1, best_j - h - self.off] -= 1.0
        return c_vec, G_c

    def eval_epigraph_and_grad(self, x: np.ndarray, base: float) -> Tuple[float, np.ndarray, str]:
        """Return (max_r (base^{-dk1} + base^{-dk2}), subgradient, worst_label).

        If any linear soundness constraint is violated, returns (>10, violating_grad, con_name).
        """
        slacks = self.L_mat @ x - self.L_rhs
        min_idx = int(np.argmin(slacks))
        if slacks[min_idx] < -1e-12:
            return 10.0 - float(slacks[min_idx]), -self.L_mat[min_idx], self.L_names[min_idx]

        w = unpack_degree_weights(x, self.D, self.allow_w12)
        ln_b = math.log(base)
        max_val = -1.0
        best_g = np.zeros(self.K, dtype=float)
        worst_lbl = ""

        for d, (A1, c1, A2, c2, P, labels) in self.by_d.items():
            c_vec, G_c = self._compute_n2_drops(w, d)
            dk1 = A1 @ x + c1
            dk2 = A2 @ x + c2 + P @ c_vec
            e1 = np.exp(-ln_b * dk1)
            e2 = np.exp(-ln_b * dk2)
            vals = e1 + e2
            idx = int(np.argmax(vals))
            if vals[idx] > max_val:
                max_val = float(vals[idx])
                g2 = A2[idx] + P[idx] @ G_c
                best_g = -ln_b * (e1[idx] * A1[idx] + e2[idx] * g2)
                worst_lbl = labels[idx]

        hA1, hc1, hA2, hc2, hlbls = self.high
        dk1 = hA1 @ x + hc1
        dk2 = hA2 @ x + hc2
        e1 = np.exp(-ln_b * dk1)
        e2 = np.exp(-ln_b * dk2)
        vals = e1 + e2
        idx = int(np.argmax(vals))
        if vals[idx] > max_val:
            max_val = float(vals[idx])
            best_g = -ln_b * (e1[idx] * hA1[idx] + e2[idx] * hA2[idx])
            worst_lbl = hlbls[idx]

        return max_val, best_g, worst_lbl

    def exact_base(self, x: np.ndarray) -> Tuple[float, str]:
        """Compute exact worst-case branching base tau*(x) via epigraph bisection."""
        v0, _, lbl0 = self.eval_epigraph_and_grad(x, 1.30)
        if v0 >= 9.0:
            return float("inf"), lbl0
        lo, hi = 1.10, 1.35
        for _ in range(52):
            mid = 0.5 * (lo + hi)
            v, _, _ = self.eval_epigraph_and_grad(x, mid)
            if v > 1.0:
                lo = mid
            else:
                hi = mid
        _, _, lbl = self.eval_epigraph_and_grad(x, hi)
        return hi, lbl

    def evaluate_full(self, x: np.ndarray, top_k: int = 15) -> EvaluationReport:
        """Full audit returning soundness status, exact base/exponent, and top-k tightest recurrences."""
        w = unpack_degree_weights(x, self.D, self.allow_w12)
        ok, msg = check_soda06_degree_soundness(w, self.D, self.require_concave)
        if not ok:
            return EvaluationReport(False, msg, float("inf"), float("inf"), None, [], self.num_recurrences)

        base_est, _ = self.exact_base(x)
        ln_b = math.log(base_est)
        scored: List[Tuple[float, int, str, float, float]] = []

        for d, (A1, c1, A2, c2, P, labels) in self.by_d.items():
            c_vec, _ = self._compute_n2_drops(w, d)
            dk1 = A1 @ x + c1
            dk2 = A2 @ x + c2 + P @ c_vec
            vals = np.exp(-ln_b * dk1) + np.exp(-ln_b * dk2)
            # Keep candidates near the top to avoid calling tau on all 12k rows
            cand_idx = np.argsort(vals)[-min(top_k * 2, len(vals)):]
            for idx in cand_idx:
                scored.append((float(vals[idx]), d, labels[int(idx)], float(dk1[idx]), float(dk2[idx])))

        hA1, hc1, hA2, hc2, hlbls = self.high
        dk1 = hA1 @ x + hc1
        dk2 = hA2 @ x + hc2
        vals = np.exp(-ln_b * dk1) + np.exp(-ln_b * dk2)
        cand_idx = np.argsort(vals)[-min(top_k * 2, len(vals)):]
        for idx in cand_idx:
            scored.append((float(vals[idx]), self.D + 1, hlbls[int(idx)], float(dk1[idx]), float(dk2[idx])))

        recs: List[RecurrenceResult] = []
        for _, d, lbl, a, b in scored:
            t = branching_number(a, b)
            recs.append(RecurrenceResult(lbl, d, a, b, t, exponent_base2(t)))
        recs.sort(key=lambda r: r.base, reverse=True)
        top_recs = recs[:top_k]
        worst = top_recs[0]
        return EvaluationReport(True, "OK", worst.base, worst.exponent, worst, top_recs, self.num_recurrences)

    def get_active_gradients(
        self,
        x: np.ndarray,
        base: float,
        slack_tol: float = 1e-4,
    ) -> List[Tuple[str, float, float, float, np.ndarray]]:
        """Extract all recurrences within `slack_tol` of 1.0 at (x, base), with exact gradients."""
        w = unpack_degree_weights(x, self.D, self.allow_w12)
        ln_b = math.log(base)
        active: List[Tuple[str, float, float, float, np.ndarray]] = []

        for d, (A1, c1, A2, c2, P, labels) in self.by_d.items():
            c_vec, G_c = self._compute_n2_drops(w, d)
            dk1 = A1 @ x + c1
            dk2 = A2 @ x + c2 + P @ c_vec
            e1 = np.exp(-ln_b * dk1)
            e2 = np.exp(-ln_b * dk2)
            vals = e1 + e2
            hits = np.where(vals >= 1.0 - slack_tol)[0]
            for idx in hits:
                g1 = A1[idx].copy()
                g2 = A2[idx] + P[idx] @ G_c
                grad = -ln_b * (e1[idx] * g1 + e2[idx] * g2)
                active.append((labels[int(idx)], float(vals[idx]), float(dk1[idx]), float(dk2[idx]), grad, g1, g2))

        hA1, hc1, hA2, hc2, hlbls = self.high
        dk1 = hA1 @ x + hc1
        dk2 = hA2 @ x + hc2
        e1 = np.exp(-ln_b * dk1)
        e2 = np.exp(-ln_b * dk2)
        vals = e1 + e2
        hits = np.where(vals >= 1.0 - slack_tol)[0]
        for idx in hits:
            g1 = hA1[idx].copy()
            g2 = hA2[idx].copy()
            grad = -ln_b * (e1[idx] * g1 + e2[idx] * g2)
            active.append((hlbls[int(idx)], float(vals[idx]), float(dk1[idx]), float(dk2[idx]), grad, g1, g2))

        active.sort(key=lambda item: item[1], reverse=True)
        return active

    def eval_max_base_exact(self, x: np.ndarray) -> Tuple[float, str]:
        """Fast exact minimax branching base via vectorized fixed-point iteration (~1 ms/call)."""
        slacks = self.L_mat @ x - self.L_rhs
        min_idx = int(np.argmin(slacks))
        if slacks[min_idx] < -1e-12:
            # Smooth penalty outside the sound polytope for derivative-free search
            return 2.0 + float(np.sum(np.maximum(0.0, -slacks))), self.L_names[min_idx]

        w = unpack_degree_weights(x, self.D, self.allow_w12)
        # Precompute (dk1, dk2) once for all recurrences
        pairs_dk1 = []
        pairs_dk2 = []
        lbl_blocks = []
        for d, (A1, c1, A2, c2, P, labels) in self.by_d.items():
            c_vec, _ = self._compute_n2_drops(w, d)
            pairs_dk1.append(A1 @ x + c1)
            pairs_dk2.append(A2 @ x + c2 + P @ c_vec)
            lbl_blocks.append(labels)
        hA1, hc1, hA2, hc2, hlbls = self.high
        pairs_dk1.append(hA1 @ x + hc1)
        pairs_dk2.append(hA2 @ x + hc2)
        lbl_blocks.append(hlbls)

        # Fixed-point iteration converges to exact global max tau in 2-4 vectorized sweeps
        base = 1.2202
        worst_lbl = ""
        for _ in range(12):
            ln_b = math.log(base)
            max_v = -1.0
            best_dk1 = 1.0
            best_dk2 = 1.0
            for dk1, dk2, labels in zip(pairs_dk1, pairs_dk2, lbl_blocks):
                vals = np.exp(-ln_b * dk1) + np.exp(-ln_b * dk2)
                idx = int(np.argmax(vals))
                v = float(vals[idx])
                if v > max_v:
                    max_v = v
                    best_dk1 = float(dk1[idx])
                    best_dk2 = float(dk2[idx])
                    worst_lbl = labels[idx]
            new_base = branching_number(best_dk1, best_dk2)
            if abs(new_base - base) < 1e-12 and max_v <= 1.0 + 1e-11:
                return new_base, worst_lbl
            base = new_base
        return base, worst_lbl


class FGKSoda2006Edge34Analyzer:
    """Exact analyzer for FGK SODA 2006 Theorem 4.2 under the {3,4}-edge-weighted measure F5:

        mu(G) = sum_{v in V} w_{d(v)} + eps * |{uv in E : {d(u), d(v)} = {3, 4}}|,

    where w_0 = w_1 = 0, w_2 = eps / 2 (ensuring unconditional graph-level soundness for ALL
    degree-2 foldings including a = 2, b in {3, 4}), w_i = 1 for i >= 7, eps >= 0.
    Free parameter vector: x = [w_3, w_4, w_5, w_6, eps] (K = 5).
    """

    def __init__(self) -> None:
        self.K = 5
        self.D = 7

    @staticmethod
    def check_soundness(x: np.ndarray, tol: float = 1e-12) -> Tuple[bool, str]:
        w3, w4, w5, w6, eps = [float(v) for v in x]
        w2 = 0.5 * eps
        w = [0.0, 0.0, w2, w3, w4, w5, w6, 1.0, 1.0]
        if eps < -tol:
            return False, f"eps={eps} < 0"
        if w2 > 1.0 + tol:
            return False, f"w_2={w2} > 1"
        for i in range(3, 7):
            if w[i] < -tol or w[i] > 1.0 + tol:
                return False, f"w_{i}={w[i]} out of [0,1]"
        # 1. Normalization mu(G) <= n via beta_3 = eps/2, beta_4 = eps/2:
        if w3 + 1.5 * eps > 1.0 + tol:
            return False, "normalization at degree 3 violated"
        if w4 + 2.0 * eps > 1.0 + tol:
            return False, "normalization at degree 4 violated"
        # 2. Edge-deletion / dominance monotonicity at every degree a >= 2:
        if w2 < -tol:
            return False, "deletion monotonicity at degree 2 violated"
        if w3 - w2 < -tol:
            return False, "deletion monotonicity at degree 3 violated"
        if w4 - w3 - 3.0 * eps < -tol:
            return False, "deletion monotonicity at degree 4 violated"
        if w5 - w4 - 4.0 * eps < -tol:
            return False, "deletion monotonicity at degree 5 violated"
        if w6 - w5 < -tol:
            return False, "deletion monotonicity at degree 6 violated"
        if 1.0 - w6 < -tol:
            return False, "deletion monotonicity at degree 7 violated"
        # 3. Unconditional graph-level degree-2 folding (4.2) for ALL 2 <= a <= b <= 7:
        #    When a = 2, b in {3, 4}: u1 (deg 2) has 1 external edge (<= +1*eps), while u2
        #    already had degree b so u2's external edges cannot newly become (3,4)-edges;
        #    thus 2*w_2 - eps >= 0 is exact. When a >= 3, at most 4*eps if d* in {3,4}.
        for a in range(2, 8):
            for b in range(a, 8):
                ds = min(a + b - 2, 7)
                if a == 2:
                    eb = eps if b in (3, 4) else 0.0
                else:
                    eb = 4.0 * eps if ds in (3, 4) else 0.0
                if w2 + w[a] + w[b] < w[ds] + eb - tol:
                    return False, f"folding (4.2) violated at ({a},{b})"
        # 4. Algebraic compatibility with FGK SODA 2006 folding (4.3) d=3:
        for a in range(3, 8):
            for b in range(a, 8):
                for c in range(3, 8):
                    d1, d2 = min(a + c - 2, 7), min(b + c - 2, 7)
                    eb = (4.0 * eps if d1 in (3, 4) else 0.0) + (4.0 * eps if d2 in (3, 4) else 0.0)
                    if w3 + w[a] + w[b] + w[c] < w[d1] + w[d2] + eb - tol:
                        return False, f"folding (4.3) violated at ({a},{b},{c})"
        # 5. Algebraic compatibility with FGK SODA 2006 folding (4.4)-(4.5) d=4:
        if 5.0 * w4 < 2.0 * w5 + w6 + 12.0 * eps - tol or 5.0 * w4 < 3.0 + 12.0 * eps - tol:
            return False, "folding (4.4) violated"
        if 4.0 * w4 + w3 < 3.0 * w5 + 12.0 * eps - tol or 4.0 * w4 + w3 < 3.0 + 12.0 * eps - tol:
            return False, "folding (4.5) violated"
        return True, "OK"

    @staticmethod
    def _n2_drop(w: List[float], eps: float, j: int, h: int) -> float:
        rem = j - h
        vd = w[j] - w[rem]
        if rem == 4 and j >= 5:
            vd -= 4.0 * eps
        elif rem == 3 and j >= 4:
            vd -= 3.0 * eps
        return vd

    def evaluate_full(self, x: np.ndarray, top_k: int = 15) -> EvaluationReport:
        """Exhaustive evaluation across all degrees d=3..7 and d>=8 with w_2 = eps/2."""
        ok, msg = self.check_soundness(x)
        if not ok:
            return EvaluationReport(False, msg, float("inf"), float("inf"), None, [], 0)

        w3, w4, w5, w6, eps = [float(v) for v in x]
        w2 = 0.5 * eps
        w = [0.0, 0.0, w2, w3, w4, w5, w6, 1.0, 1.0]
        dw = [0.0] + [w[i] - w[i - 1] for i in range(1, len(w))]
        all_recs: List[RecurrenceResult] = []

        def add_rec(lbl: str, d: int, dk1: float, dk2: float) -> None:
            t = branching_number(dk1, dk2)
            all_recs.append(RecurrenceResult(lbl, d, dk1, dk2, t, exponent_base2(t)))

        # d = 3 (3-regular: zero (3,4) edges in G; neighbors drop 3->2 giving dw[3] = w3 - w2)
        for p in weighted_partitions(6, 3):
            if p[2] >= 2:
                continue
            extra = 0.0
            if p[2] > 0 or p[1] == 3:
                extra = w3 - w2
            elif p[0] == 6:
                # Folding one deg-2 neighbor removes w2 + 2*w3 and creates one deg-4 vertex (<= +4*eps)
                extra = w2 + 2.0 * w3 - w4 - 4.0 * eps
            dk1 = w3 + 3.0 * (w3 - w2) + p[2] * w3 + p[1] * w3 + extra
            dk2 = 4.0 * w3 + p[0] * (w3 - w2) + (p[1] + p[2]) * w3
            add_rec(f"d=3 p={p}", 3, dk1, dk2)

        # d = 4 (exact coupled boundary edge accounting over all ein and N^2 degree splits)
        for m in compositions(4, 2):
            m3, m4 = m
            max_ein = min(2, m4 * (m4 - 1) // 2)
            for ein in range(0, max_ein + 1):
                e4_out = 3 * m4 - 2 * ein
                e3_out = 2 * m3
                eout = e3_out + e4_out
                dk1_v = w4 + m3 * dw[3] + m4 * dw[4] + m3 * eps
                dk2_v = w4 + m3 * w3 + m4 * w4 + m3 * eps
                for p44 in range(0, eout // 4 + 1):
                    for p43 in range(0, (eout - 4 * p44) // 3 + 1):
                        for p33 in range(0, (eout - 4 * p44 - 3 * p43) // 3 + 1):
                            rem2 = eout - 4 * p44 - 3 * (p43 + p33)
                            for n32 in range(0, rem2 // 2 + 1):
                                for n42 in range(0, (rem2 - 2 * n32) // 2 + 1):
                                    rem1 = rem2 - 2 * (n32 + n42)
                                    for n31 in range(0, rem1 + 1):
                                        n41 = rem1 - n31
                                        e_z3 = 2 * n32 + n31 + 3 * p33
                                        a33 = min(e3_out, e_z3)
                                        a34 = e3_out - a33
                                        a43 = e_z3 - a33
                                        a44_nm = min(e4_out - a43, 2 * n42 + n41)
                                        dk1 = (
                                            dk1_v + (p44 + p43) * w4 + p33 * w3
                                            + (a34 + a43 - a44_nm) * eps
                                        )
                                        dk2 = (
                                            dk2_v + (a34 + a43) * eps
                                            + (p44 + p43) * w4 + p33 * w3
                                            + n32 * w3 + n42 * (w4 - w2) + n31 * (w3 - w2)
                                            + n41 * self._n2_drop(w, eps, 4, 1)
                                        )
                                        add_rec(
                                            f"d=4 m={m} ein={ein} split=({n31},{n41},{n32},{n42},{p33},{p43},{p44})",
                                            4, dk1, dk2,
                                        )

        # d = 5 (exact coupled over all internal edge triples (e44, e45, e55) and deg-3 N^2 split k3)
        pe3_5 = min(self._n2_drop(w, eps, 3, r) / r for r in range(1, 4))
        pe45_5 = min(self._n2_drop(w, eps, q, r) / r for q in (4, 5) for r in range(1, min(q, 3) + 1))
        pe_any_5 = min(self._n2_drop(w, eps, q, r) / r for q in (3, 4, 5) for r in range(1, q + 1))
        for m in compositions(5, 3):
            m3, m4, m5 = m
            dk1_v = w5 + m3 * dw[3] + m4 * dw[4] + m5 * dw[5]
            dk2_v = w5 + m3 * w3 + m4 * w4 + m5 * w5
            for e44 in range(0, min(m4, m4 * (m4 - 1) // 2) + 1):
                for e45 in range(0, min(2 * m4 - 2 * e44, 3 * m5, m4 * m5) + 1):
                    max_e55 = min(m5 * (m5 - 1) // 2, (3 * m5 - e45) // 2)
                    for e55 in range(0, max_e55 + 1):
                        eout4 = 3 * m4 - 2 * e44 - e45
                        eout5 = 4 * m5 - 2 * e55 - e45
                        if eout4 < m4 or eout5 < m5:
                            continue
                        eout = 2 * m3 + eout4 + eout5
                        for k3 in range(0, eout5 + 1):
                            dk1 = dk1_v - (e45 + eout4 + k3) * eps
                            dk2 = dk2_v + k3 * pe3_5 + (eout - k3) * pe45_5
                            add_rec(f"d=5 M=0 m={m} e=({e44},{e45},{e55}) k3={k3}", 5, dk1, dk2)
                        dk1_M = dk1_v + w3 - (e45 + eout4 + eout5) * eps
                        dk2_M = dk2_v + eout * pe_any_5
                        add_rec(f"d=5 M!=0 m={m} e=({e44},{e45},{e55})", 5, dk1_M, dk2_M)

        # d = 6, 7 (conservative -3*m4*eps - 4*m5*eps in Branch 1, exact DP over sound n2_drop in Branch 2)
        for d in (6, 7):
            c_h = [0.0] + [min(self._n2_drop(w, eps, j, h) for j in range(max(3, h), d + 1)) for h in range(1, d + 1)]
            for m in compositions(d, d - 2):
                m3, m4, m5 = m[0], m[1], m[2]
                sum_deg_closed = d + sum((i + 3) * m[i] for i in range(len(m)))
                p_base = d + m3
                p_min = p_base + ((sum_deg_closed + p_base) % 2)
                dk1_v = w[d] + sum(m[i] * dw[i + 3] for i in range(len(m))) - 3.0 * m4 * eps - 4.0 * m5 * eps
                dk2_v = w[d] + sum(m[i] * w[i + 3] for i in range(len(m)))
                dp = [float("inf")] * (p_min + 1)
                dp[0] = 0.0
                for r in range(1, p_min + 1):
                    for h in range(1, min(d - 2, r) + 1):
                        if dp[r - h] + c_h[h] < dp[r]:
                            dp[r] = dp[r - h] + c_h[h]
                for pd in range(0, p_min // d + 1):
                    for pdm1 in range(0, (p_min - d * pd) // (d - 1) + 1):
                        rem = p_min - d * pd - (d - 1) * pdm1
                        if dp[rem] == float("inf"):
                            continue
                        dk1 = dk1_v + pd * w[d] + pdm1 * w[d - 1]
                        dk2 = dk2_v + pd * c_h[d] + pdm1 * c_h[d - 1] + dp[rem]
                        add_rec(f"d={d} m={m} pd={pd} pdm1={pdm1}", d, dk1, dk2)

        # d >= 8
        for m in compositions(8, 6):
            m4, m5 = m[1], m[2]
            dk1 = 1.0 + sum(m[i] * dw[i + 3] for i in range(5)) - 3.0 * m4 * eps - 4.0 * m5 * eps
            dk2 = 1.0 + sum(m[i] * w[i + 3] for i in range(5)) + float(m[5])
            add_rec(f"d>=8 m={m}", 8, dk1, dk2)

        all_recs.sort(key=lambda r: r.base, reverse=True)
        worst = all_recs[0]
        return EvaluationReport(True, "OK", worst.base, worst.exponent, worst, all_recs[:top_k], len(all_recs))

    def eval_epigraph_and_grad(self, x: np.ndarray, base: float) -> Tuple[float, np.ndarray, str]:
        """Exact convex epigraph & subgradient oracle over the active + near-active coupled cone of F5 (w2=eps/2)."""
        w3, w4, w5, w6, eps = [float(v) for v in x]
        if eps < 0.0:
            return 10.0 - eps, np.array([0, 0, 0, 0, -1.0]), "eps>=0"
        if w3 < 0.5:
            return 10.0 + (0.5 - w3), np.array([-1.0, 0, 0, 0, 0]), "w3>=0.5"
        if w6 > 1.0:
            return 10.0 + (w6 - 1.0), np.array([0, 0, 0, 1.0, 0]), "w6<=1"
        if w4 - w3 - 3.0 * eps < 0.0:
            return 10.0 - (w4 - w3 - 3.0 * eps), np.array([1.0, -1.0, 0, 0, 3.0]), "mono4"
        if w5 - w4 - 4.0 * eps < 0.0:
            return 10.0 - (w5 - w4 - 4.0 * eps), np.array([0, 1.0, -1.0, 0, 4.0]), "mono5"
        if w6 - w5 < 0.0:
            return 10.0 - (w6 - w5), np.array([0, 0, 1.0, -1.0, 0]), "mono6"
        if 2.0 * w3 - w4 - 3.5 * eps < 0.0:
            return 10.0 - (2.0 * w3 - w4 - 3.5 * eps), np.array([-2.0, 1.0, 0, 0, 3.5]), "fold2"

        ln_b = math.log(base)
        mv = -1.0
        bg = np.zeros(5, dtype=float)
        wl = ""

        # Exact affine recurrences with w_2 = eps/2 (verified afterward by evaluate_full!)
        specs = [
            ("d=7 m=(0,0,0,0,7) pd=0 pdm1=0",
             np.array([0, 0, 0, -7.0, 0]), 8.0,
             np.array([0, 0, 0, -8.0, 0]), 16.0),
            ("d=6 m=(0,0,0,6) pd=0 pdm1=0",
             np.array([0, 0, -6.0, 7.0, 0]), 0.0,
             np.array([0, 0, -6.0, 13.0, 0]), 0.0),
            ("d=5 M=0 m=(0,0,5) e=(0,0,7) k3=0",
             np.array([0, -5.0, 6.0, 0, 0]), 0.0,
             np.array([0, -6.0, 12.0, 0, -24.0]), 0.0),
            ("d=5 M=0 m=(0,1,4) e=(0,2,5) k3=0",
             np.array([-1.0, -3.0, 5.0, 0, -3.0]), 0.0,
             np.array([0, -4.0, 10.0, 0, -20.0]), 0.0),
            ("d=4 m=(0,4) ein=2 split=(0,0,4,0,0,0,0)",
             np.array([-4.0, 5.0, 0, 0, 8.0]), 0.0,
             np.array([4.0, 5.0, 0, 0, 8.0]), 0.0),
            ("d=4 m=(0,4) ein=2 split=(0,8,0,0,0,0,0)",
             np.array([-4.0, 5.0, 0, 0, -8.0]), 0.0,
             np.array([-8.0, 13.0, 0, 0, -24.0]), 0.0),
            ("d=4 m=(1,3) ein=2 split=(0,1,3,0,0,0,0)",
             np.array([-2.0, 4.0, 0, 0, 3.5]), 0.0,
             np.array([3.0, 5.0, 0, 0, 2.0]), 0.0),
            ("d=4 m=(1,3) ein=2 split=(0,7,0,0,0,0,0)",
             np.array([-2.0, 4.0, 0, 0, -2.5]), 0.0,
             np.array([-6.0, 11.0, 0, 0, -18.0]), 0.0),
            ("d=3 p=(4,1,0)",
             np.array([5.0, 0, 0, 0, -1.5]), 0.0,
             np.array([9.0, 0, 0, 0, -2.0]), 0.0),
            ("d=3 p=(6,0,0)",
             np.array([6.0, -1.0, 0, 0, -5.0]), 0.0,
             np.array([10.0, 0, 0, 0, -3.0]), 0.0),
            ("d=4 m=(0,4) ein=2 split=(0,2,3,0,0,0,0)",
             np.array([-4.0, 5.0, 0, 0, 4.0]), 0.0,
             np.array([1.0, 7.0, 0, 0, 0.0]), 0.0),
            ("d=4 m=(1,3) ein=2 split=(0,3,2,0,0,0,0)",
             np.array([-2.0, 4.0, 0, 0, -0.5]), 0.0,
             np.array([0.0, 7.0, 0, 0, -6.0]), 0.0),
        ]
        for lbl, a1, c1, a2, c2 in specs:
            dk1 = float(a1 @ x + c1)
            dk2 = float(a2 @ x + c2)
            e1, e2 = math.exp(-ln_b * dk1), math.exp(-ln_b * dk2)
            v = e1 + e2
            if v > mv:
                mv = v
                bg = -ln_b * (e1 * a1 + e2 * a2)
                wl = lbl
        return mv, bg, wl

    def get_active_gradients(
        self, x: np.ndarray, base: float, slack_tol: float = 1e-4
    ) -> List[Tuple[str, float, float, float, np.ndarray]]:
        """Extract exact active recurrences and their gradients for KKT certification (w2=eps/2)."""
        ln_b = math.log(base)
        specs = [
            ("d=7 m=(0,0,0,0,7) pd=0 pdm1=0",
             np.array([0, 0, 0, -7.0, 0]), 8.0,
             np.array([0, 0, 0, -8.0, 0]), 16.0),
            ("d=6 m=(0,0,0,6) pd=0 pdm1=0",
             np.array([0, 0, -6.0, 7.0, 0]), 0.0,
             np.array([0, 0, -6.0, 13.0, 0]), 0.0),
            ("d=5 M=0 m=(0,0,5) e=(0,0,7) k3=0",
             np.array([0, -5.0, 6.0, 0, 0]), 0.0,
             np.array([0, -6.0, 12.0, 0, -24.0]), 0.0),
            ("d=5 M=0 m=(0,1,4) e=(0,2,5) k3=0",
             np.array([-1.0, -3.0, 5.0, 0, -3.0]), 0.0,
             np.array([0, -4.0, 10.0, 0, -20.0]), 0.0),
            ("d=4 m=(0,4) ein=2 split=(0,0,4,0,0,0,0)",
             np.array([-4.0, 5.0, 0, 0, 8.0]), 0.0,
             np.array([4.0, 5.0, 0, 0, 8.0]), 0.0),
            ("d=4 m=(1,3) ein=2 split=(0,1,3,0,0,0,0)",
             np.array([-2.0, 4.0, 0, 0, 3.5]), 0.0,
             np.array([3.0, 5.0, 0, 0, 2.0]), 0.0),
            ("d=3 p=(4,1,0)",
             np.array([5.0, 0, 0, 0, -1.5]), 0.0,
             np.array([9.0, 0, 0, 0, -2.0]), 0.0),
        ]
        active = []
        for lbl, a1, c1, a2, c2 in specs:
            dk1 = float(a1 @ x + c1)
            dk2 = float(a2 @ x + c2)
            e1, e2 = math.exp(-ln_b * dk1), math.exp(-ln_b * dk2)
            v = e1 + e2
            if v >= 1.0 - slack_tol:
                grad = -ln_b * (e1 * a1 + e2 * a2)
                active.append((lbl, v, dk1, dk2, grad, a1.copy(), a2.copy()))
        active.sort(key=lambda item: item[1], reverse=True)
        return active

    def eval_max_base_fast(self, x: np.ndarray) -> Tuple[float, str]:
        """Fast exact minimax base over the active-cone oracle (w2=eps/2, used for derivative-free benchmarks)."""
        w3, w4, w5, w6, eps = [float(v) for v in x]
        pen = 0.0
        if eps < 0.0:
            pen += -eps
        if w3 < 0.5:
            pen += 0.5 - w3
        if w6 > 1.0:
            pen += w6 - 1.0
        if w4 - w3 - 3.0 * eps < 0.0:
            pen += -(w4 - w3 - 3.0 * eps)
        if w5 - w4 - 4.0 * eps < 0.0:
            pen += -(w5 - w4 - 4.0 * eps)
        if w6 - w5 < 0.0:
            pen += -(w6 - w5)
        if 2.0 * w3 - w4 - 3.5 * eps < 0.0:
            pen += -(2.0 * w3 - w4 - 3.5 * eps)
        if pen > 0.0:
            return 2.0 + pen, "infeasible"

        specs = [
            ("d=7 m=(0,0,0,0,7)", 8.0 - 7.0 * w6, 16.0 - 8.0 * w6),
            ("d=6 m=(0,0,0,6)", 7.0 * w6 - 6.0 * w5, 13.0 * w6 - 6.0 * w5),
            ("d=5 m=(0,0,5) e=(0,0,7)", 6.0 * w5 - 5.0 * w4, 12.0 * w5 - 6.0 * w4 - 24.0 * eps),
            ("d=5 m=(0,1,4) e=(0,2,5)", 5.0 * w5 - 3.0 * w4 - w3 - 3.0 * eps, 10.0 * w5 - 4.0 * w4 - 20.0 * eps),
            ("d=4 m=(0,4) split=(0,0,4,0)", 5.0 * w4 - 4.0 * w3 + 8.0 * eps, 5.0 * w4 + 4.0 * w3 + 8.0 * eps),
            ("d=4 m=(0,4) split=(0,8,0,0)", 5.0 * w4 - 4.0 * w3 - 8.0 * eps, 13.0 * w4 - 8.0 * w3 - 24.0 * eps),
            ("d=4 m=(1,3) split=(0,1,3,0)", 4.0 * w4 - 2.0 * w3 + 3.5 * eps, 5.0 * w4 + 3.0 * w3 + 2.0 * eps),
            ("d=4 m=(1,3) split=(0,7,0,0)", 4.0 * w4 - 2.0 * w3 - 2.5 * eps, 11.0 * w4 - 6.0 * w3 - 18.0 * eps),
            ("d=3 p=(4,1,0)", 5.0 * w3 - 1.5 * eps, 9.0 * w3 - 2.0 * eps),
            ("d=3 p=(6,0,0)", 6.0 * w3 - w4 - 5.0 * eps, 10.0 * w3 - 3.0 * eps),
            ("d=4 m=(0,4) split=(0,2,3,0)", 5.0 * w4 - 4.0 * w3 + 4.0 * eps, 7.0 * w4 + w3),
            ("d=4 m=(1,3) split=(0,3,2,0)", 4.0 * w4 - 2.0 * w3 - 0.5 * eps, 7.0 * w4 - 6.0 * eps),
        ]
        max_b = 0.0
        wl = ""
        for lbl, dk1, dk2 in specs:
            b = branching_number(dk1, dk2)
            if b > max_b:
                max_b = b
                wl = lbl
        return max_b, wl
