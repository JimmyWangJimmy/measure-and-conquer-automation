"""Exact Measure & Conquer analyzer for Fomin-Grandoni-Kratsch (JACM 2009, Section 4).

Implements verbatim:
  - Algorithm `mis(G)` (Figure 4, p. 18 of FGK JACM 2009):
      1. |V(G)| <= 1 -> |V(G)|
      2. Connected components
      3. Dominance: N[w] <= N[v] -> mis(G - {v})
      4. Degree-2 folding only: d(v) = 2 -> 1 + mis(G_tilde(v))
      5. Select vertex v of maximum degree minimizing |E(N(v))|
      6. Return max{mis(G - {v} - M(v)), 1 + mis(G - N[v])}
  - Theorem 4 (Eqs. 2-6, O*(2^{0.295n}))
  - Theorem 5 (Appendix Eqs. 2-9, O*(2^{0.287n}))
"""
from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

from .branching import branching_number, compositions, exponent_base2
from .fgk_soda2006 import EvaluationReport, RecurrenceResult, unpack_degree_weights


# Published human-selected anchors from FGK JACM 2009 (pp. 23, 31)
JACM09_THM4_WEIGHTS = (0.620196, 0.853632, 0.954402, 0.993280)
JACM09_THM5_WEIGHTS = (0.545340, 0.811103, 0.933335, 0.985228)


def check_jacm09_degree_soundness(
    a: np.ndarray,
    D: int = 7,
    require_concave: bool = True,
    tol: float = 1e-12,
) -> Tuple[bool, str]:
    """Verify all FGK JACM 2009 Section 4.3 soundness constraints on degree weights."""
    if a[0] != 0.0:
        return False, "a_0 must be 0"
    for i in range(1, D + 1):
        if a[i] < -tol or a[i] > 1.0 + tol:
            return False, f"a_{i}={a[i]} out of [0, 1]"
        if a[i] < a[i - 1] - tol:
            return False, f"monotonicity violated at degree {i}"
    if require_concave:
        for i in range(3, D):
            if (a[i] - a[i - 1]) < (a[i + 1] - a[i]) - tol:
                return False, f"concavity violated at degree {i}"
    # Degree-2 folding: a_2 + a_{d1} + a_{d2} - a_{d1+d2-2} >= 0
    for d1 in range(2, D + 1):
        for d2 in range(d1, D + 1):
            if a[2] + a[d1] + a[d2] - a[d1 + d2 - 2] < -tol:
                return False, f"deg-2 folding violated at ({d1},{d2})"
    return True, "OK"


class FGKJacm2009DegreeAnalyzer:
    """Exact analyzer & subgradient oracle for FGK JACM 2009 Theorems 4 & 5."""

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
        self.d_start = 4 if refined else 3
        self._build_linear_constraints()
        self._build_cases()

    def _build_linear_constraints(self) -> None:
        rows, rhs, names = [], [], []
        D, off, K = self.D, self.off, self.K

        def add_con(coeffs: List[Tuple[int, float]], r: float, name: str) -> None:
            row = np.zeros(K, dtype=float)
            cc = 0.0
            for deg, coef in coeffs:
                if deg == 0 or deg < off:
                    continue
                if deg < D:
                    row[deg - off] += coef
                else:
                    cc += coef
            rows.append(row)
            rhs.append(r - cc)
            names.append(name)

        add_con([(off, 1.0)], 0.0, f"a_{off}>=0")
        for deg in range(off, D - 1):
            add_con([(deg + 1, 1.0), (deg, -1.0)], 0.0, f"mono({deg+1})")
        add_con([(D - 1, -1.0)], -1.0, f"a_{D-1}<=1")
        if self.require_concave:
            for deg in range(3, D):
                add_con([(deg, 2.0), (deg - 1, -1.0), (deg + 1, -1.0)], 0.0, f"concave({deg})")
        for d1 in range(2, D + 1):
            for d2 in range(d1, D + 1):
                add_con([(2, 1.0), (d1, 1.0), (d2, 1.0), (d1 + d2 - 2, -1.0)], 0.0, f"fold2({d1},{d2})")

        self.L_mat = np.asarray(rows, dtype=float)
        self.L_rhs = np.asarray(rhs, dtype=float)
        self.L_names = names

    def _build_cases(self) -> None:
        D, off, K = self.D, self.off, self.K
        self.low_cases = []
        for d in range(self.d_start, D + 1):
            in_max_M = (d * (d - 2)) // 2
            in_max_noM = in_max_M - 1
            for m in compositions(d, d - 2):
                s = sum((i + 3) * m[i] for i in range(len(m)))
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
                # Case A: M(v) != empty (worst case minimizes out -> maximizes in)
                max_in_M = min(in_max_M, (s - 2 * d - (s % 2)) // 2)
                if max_in_M >= 0:
                    out_M = s - d - 2 * max_in_M
                    self.low_cases.append((d, True, m, max_in_M, out_M, a1, c1, a2, c2))
                # Case B: M(v) == empty
                in_cap = min(in_max_noM, 2) if (self.refined and d == 4) else in_max_noM
                max_in_noM = min(in_cap, (s - 2 * d - (s % 2)) // 2)
                for e_in in range(0, max_in_noM + 1):
                    out_0 = s - d - 2 * e_in
                    if out_0 < d + (s % 2):
                        continue
                    self.low_cases.append((d, False, m, e_in, out_0, a1, c1, a2, c2))

        # High degree d >= D + 1 (Eq. 6)
        high_m = list(compositions(D + 1, D - 1))
        hA1 = np.zeros((len(high_m), K), dtype=float)
        hc1 = np.ones(len(high_m), dtype=float)
        hA2 = np.zeros((len(high_m), K), dtype=float)
        hc2 = np.ones(len(high_m), dtype=float)
        hlbls = []
        for idx, m in enumerate(high_m):
            hc2[idx] += float(m[D - 2])
            for i in range(D - 2):
                mi = m[i]
                if mi == 0:
                    continue
                deg = i + 3
                if deg < D:
                    hA1[idx, deg - off] += mi
                    hA2[idx, deg - off] += mi
                else:
                    hc1[idx] += mi
                    hc2[idx] += mi
                if deg - 1 >= off:
                    if deg - 1 < D:
                        hA1[idx, deg - 1 - off] -= mi
                    else:
                        hc1[idx] -= mi
            hlbls.append(f"d>={D+1} m={m}")
        self.high = (hA1, hc1, hA2, hc2, hlbls)
        self.num_recurrences = len(self.low_cases) + len(high_m) + (5 if self.refined else 0)

        # Build vectorized per-degree tables for fast eval_epigraph_and_grad
        self.vec_noM = {}
        self.vec_M = {}
        for d in range(self.d_start, D + 1):
            nA1, nc1, nA2, nc2, n_out, n_hreq, n_lbls = [], [], [], [], [], [], []
            mA1, mc1, mA2, mc2, m_pd, m_pdm1, m_rem, m_lbls = [], [], [], [], [], [], [], []
            for cd, is_M, m, e_in, out, a1, c1, a2, c2 in self.low_cases:
                if cd != d:
                    continue
                if not is_M:
                    in_bar = d * (d - 1) // 2 - e_in
                    h_req = (d - in_bar + 1) if (2 * in_bar) // d <= 1 else 0
                    nA1.append(a1)
                    nc1.append(c1)
                    nA2.append(a2)
                    nc2.append(c2)
                    n_out.append(out)
                    n_hreq.append(h_req)
                    n_lbls.append(f"d={d} M=0 m={m} in={e_in} out={out}")
                else:
                    for pd in range(0, out // d + 1):
                        for pdm1 in range(0, (out - d * pd) // (d - 1) + 1):
                            rem = out - d * pd - (d - 1) * pdm1
                            mA1.append(a1)
                            mc1.append(c1)
                            mA2.append(a2)
                            mc2.append(c2)
                            m_pd.append(pd)
                            m_pdm1.append(pdm1)
                            m_rem.append(rem)
                            m_lbls.append(f"d={d} M!=0 m={m} in={e_in} out={out} pd={pd} pdm1={pdm1}")
            if nA1:
                self.vec_noM[d] = (
                    np.asarray(nA1, dtype=float),
                    np.asarray(nc1, dtype=float),
                    np.asarray(nA2, dtype=float),
                    np.asarray(nc2, dtype=float),
                    np.asarray(n_out, dtype=int),
                    np.asarray(n_hreq, dtype=int),
                    n_lbls,
                )
            if mA1:
                self.vec_M[d] = (
                    np.asarray(mA1, dtype=float),
                    np.asarray(mc1, dtype=float),
                    np.asarray(mA2, dtype=float),
                    np.asarray(mc2, dtype=float),
                    np.asarray(m_pd, dtype=int),
                    np.asarray(m_pdm1, dtype=int),
                    np.asarray(m_rem, dtype=int),
                    m_lbls,
                )

    def _build_dp(self, a: np.ndarray) -> dict:
        D, off, K = self.D, self.off, self.K
        dp_by_d = {}
        for d in range(self.d_start, D + 1):
            c_h = [0.0] * (d + 1)
            gc_h = [np.zeros(K, dtype=float) for _ in range(d + 1)]
            for h in range(1, d + 1):
                best_j = max(3, h)
                best_v = a[best_j] - a[best_j - h]
                for j in range(max(3, h) + 1, d + 1):
                    vv = a[j] - a[j - h]
                    if vv < best_v:
                        best_v = vv
                        best_j = j
                c_h[h] = best_v
                if off <= best_j < D:
                    gc_h[h][best_j - off] += 1.0
                if off <= best_j - h < D:
                    gc_h[h][best_j - h - off] -= 1.0
            max_out = d * (d - 1)
            dp = [float("inf")] * (max_out + 1)
            dp[0] = 0.0
            dp_g = [np.zeros(K, dtype=float) for _ in range(max_out + 1)]
            for r in range(1, max_out + 1):
                for h in range(1, min(d - 2, r) + 1):
                    if dp[r - h] + c_h[h] < dp[r]:
                        dp[r] = dp[r - h] + c_h[h]
                        dp_g[r] = dp_g[r - h] + gc_h[h]
            dp_by_d[d] = (c_h, gc_h, dp, dp_g)
        return dp_by_d

    def _refined_eqs(self, a: np.ndarray) -> List[Tuple[str, int, float, np.ndarray, float, np.ndarray]]:
        K, off = self.K, self.off

        def vec(pairs: List[Tuple[int, float]]) -> np.ndarray:
            g = np.zeros(K, dtype=float)
            for deg, coef in pairs:
                if off <= deg < self.D:
                    g[deg - off] += coef
            return g

        # Exact Eqs. (7), (8), (9) of FGK JACM 2009 Appendix (supporting arbitrary a_2)
        return [
            ("Eq7a (d=3, M=0)", 3, 4 * a[3] - 3 * a[2], vec([(3, 4), (2, -3)]), 10 * a[3] - 6 * a[2], vec([(3, 10), (2, -6)])),
            ("Eq7b (d=3, 2-mir)", 3, 6 * a[3] - 4 * a[2], vec([(3, 6), (2, -4)]), 8 * a[3] - 4 * a[2], vec([(3, 8), (2, -4)])),
            ("Eq7c (d=3, twin)", 3, 7 * a[3] - 4 * a[2], vec([(3, 7), (2, -4)]), 7 * a[3] - 3 * a[2], vec([(3, 7), (2, -3)])),
            ("Eq8 (d=4, in=3, deg3)", 4, 3 * a[4] - 2 * a[2], vec([(4, 3), (2, -2)]), 4 * a[4] + 4 * a[3] - 3 * a[2], vec([(4, 4), (3, 4), (2, -3)])),
            ("Eq9 (d=4, in=3, deg4)", 4, 3 * a[4] - 2 * a[2], vec([(4, 3), (2, -2)]), 7 * a[4] - a[2], vec([(4, 7), (2, -1)])),
        ]

    def eval_epigraph_and_grad(self, x: np.ndarray, base: float) -> Tuple[float, np.ndarray, str]:
        slacks = self.L_mat @ x - self.L_rhs
        midx = int(np.argmin(slacks))
        if slacks[midx] < -1e-12:
            return 10.0 - float(slacks[midx]), -self.L_mat[midx], self.L_names[midx]

        a = unpack_degree_weights(x, self.D, self.allow_w12)
        ln_b = math.log(base)
        max_val = -1.0
        best_g = np.zeros(self.K, dtype=float)
        worst_lbl = ""

        if self.refined:
            for lbl, _, dk1, g1, dk2, g2 in self._refined_eqs(a):
                e1, e2 = math.exp(-ln_b * dk1), math.exp(-ln_b * dk2)
                if e1 + e2 > max_val:
                    max_val = e1 + e2
                    best_g = -ln_b * (e1 * g1 + e2 * g2)
                    worst_lbl = lbl

        dp_by_d = self._build_dp(a)
        D, off, K = self.D, self.off, self.K

        for d in range(self.d_start, D + 1):
            c_h, gc_h, dp, dp_g = dp_by_d[d]
            dp_arr = np.asarray(dp, dtype=float)
            c_h_arr = np.asarray(c_h, dtype=float)

            # Vectorized M=0 cases
            if d in self.vec_noM:
                nA1, nc1, nA2, nc2, n_out, n_hreq, n_lbls = self.vec_noM[d]
                max_out = len(dp) - 1
                # Precompute tiny lookup table n2_tbl[hreq, out] for hreq in 0..d-1
                n2_tbl = np.full((d + 1, max_out + 1), np.inf, dtype=float)
                n2_tbl[0, :] = dp_arr
                h0_choice = np.zeros((d + 1, max_out + 1), dtype=int)
                for h_req in range(1, d):
                    for out_v in range(max_out + 1):
                        best_v = float("inf")
                        best_h0 = 0
                        for h0 in range(h_req, d - 1):
                            if out_v >= h0 and dp[out_v - h0] + c_h[h0] < best_v:
                                best_v = dp[out_v - h0] + c_h[h0]
                                best_h0 = h0
                        n2_tbl[h_req, out_v] = best_v
                        h0_choice[h_req, out_v] = best_h0
                n2_vals = n2_tbl[n_hreq, n_out]
                valid_mask = np.isfinite(n2_vals)
                if np.any(valid_mask):
                    dk1 = nA1 @ x + nc1
                    dk2 = nA2 @ x + nc2 + np.where(valid_mask, n2_vals, 1e6)
                    e1 = np.exp(-ln_b * dk1)
                    e2 = np.exp(-ln_b * dk2)
                    vals = np.where(valid_mask, e1 + e2, -1.0)
                    idx = int(np.argmax(vals))
                    if vals[idx] > max_val:
                        max_val = float(vals[idx])
                        hr = int(n_hreq[idx])
                        ov = int(n_out[idx])
                        if hr == 0:
                            g2_ex = dp_g[ov]
                        else:
                            h0 = int(h0_choice[hr, ov])
                            g2_ex = dp_g[ov - h0] + gc_h[h0]
                        best_g = -ln_b * (float(e1[idx]) * nA1[idx] + float(e2[idx]) * (nA2[idx] + g2_ex))
                        worst_lbl = n_lbls[idx]

            # Vectorized M!=0 cases
            if d in self.vec_M:
                mA1, mc1, mA2, mc2, m_pd, m_pdm1, m_rem, m_lbls = self.vec_M[d]
                rem_dp = dp_arr[m_rem]
                valid_mask = np.isfinite(rem_dp)
                if np.any(valid_mask):
                    dm1 = max(3, d - 1)
                    mir_a = m_pd * a[d] + m_pdm1 * a[dm1]
                    use_mir = mir_a >= a[3]
                    dk1 = (mA1 @ x + mc1) + np.where(use_mir, mir_a, a[3])
                    dk2 = (mA2 @ x + mc2) + m_pd * c_h_arr[d] + m_pdm1 * c_h_arr[d - 1] + np.where(valid_mask, rem_dp, 1e6)
                    e1 = np.exp(-ln_b * dk1)
                    e2 = np.exp(-ln_b * dk2)
                    vals = np.where(valid_mask, e1 + e2, -1.0)
                    idx = int(np.argmax(vals))
                    if vals[idx] > max_val:
                        max_val = float(vals[idx])
                        g1_ex = np.zeros(K, dtype=float)
                        if bool(use_mir[idx]):
                            if m_pd[idx] > 0 and off <= d < D:
                                g1_ex[d - off] += float(m_pd[idx])
                            if m_pdm1[idx] > 0 and off <= dm1 < D:
                                g1_ex[dm1 - off] += float(m_pdm1[idx])
                        else:
                            g1_ex[3 - off] = 1.0
                        g2_ex = float(m_pd[idx]) * gc_h[d] + float(m_pdm1[idx]) * gc_h[d - 1] + dp_g[int(m_rem[idx])]
                        best_g = -ln_b * (float(e1[idx]) * (mA1[idx] + g1_ex) + float(e2[idx]) * (mA2[idx] + g2_ex))
                        worst_lbl = m_lbls[idx]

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
        a = unpack_degree_weights(x, self.D, self.allow_w12)
        ok, msg = check_jacm09_degree_soundness(a, self.D, self.require_concave)
        if not ok:
            return EvaluationReport(False, msg, float("inf"), float("inf"), None, [], self.num_recurrences)

        dp_by_d = self._build_dp(a)
        recs: List[RecurrenceResult] = []
        if self.refined:
            for lbl, d, dk1, _, dk2, _ in self._refined_eqs(a):
                t = branching_number(dk1, dk2)
                recs.append(RecurrenceResult(lbl, d, dk1, dk2, t, exponent_base2(t)))

        for d, is_M, m, e_in, out, a1, c1, a2, c2 in self.low_cases:
            c_h, _, dp, _ = dp_by_d[d]
            dk1_m = float(a1 @ x + c1)
            dk2_m = float(a2 @ x + c2)
            if is_M:
                for pd in range(0, out // d + 1):
                    for pdm1 in range(0, (out - d * pd) // (d - 1) + 1):
                        rem = out - d * pd - (d - 1) * pdm1
                        if dp[rem] == float("inf"):
                            continue
                        dk1 = dk1_m + max(pd * a[d] + pdm1 * a[max(3, d - 1)], a[3])
                        dk2 = dk2_m + pd * c_h[d] + pdm1 * c_h[d - 1] + dp[rem]
                        t = branching_number(dk1, dk2)
                        recs.append(RecurrenceResult(f"d={d} M!=0 m={m} in={e_in} out={out} pd={pd} pdm1={pdm1}", d, dk1, dk2, t, exponent_base2(t)))
            else:
                in_bar = d * (d - 1) // 2 - e_in
                if (2 * in_bar) // d <= 1:
                    h_req = d - in_bar + 1
                    best_n2 = min((dp[out - h0] + c_h[h0] for h0 in range(h_req, d - 1) if out >= h0), default=float("inf"))
                    if best_n2 == float("inf"):
                        continue
                else:
                    best_n2 = dp[out]
                dk1 = dk1_m
                dk2 = dk2_m + best_n2
                t = branching_number(dk1, dk2)
                recs.append(RecurrenceResult(f"d={d} M=0 m={m} in={e_in} out={out}", d, dk1, dk2, t, exponent_base2(t)))

        hA1, hc1, hA2, hc2, hlbls = self.high
        dk1_h = hA1 @ x + hc1
        dk2_h = hA2 @ x + hc2
        for idx in range(len(hlbls)):
            t = branching_number(float(dk1_h[idx]), float(dk2_h[idx]))
            recs.append(RecurrenceResult(hlbls[idx], self.D + 1, float(dk1_h[idx]), float(dk2_h[idx]), t, exponent_base2(t)))

        recs.sort(key=lambda r: r.base, reverse=True)
        worst = recs[0]
        return EvaluationReport(True, "OK", worst.base, worst.exponent, worst, recs[:top_k], len(recs))

    def get_active_gradients(
        self, x: np.ndarray, base: float, slack_tol: float = 1e-4
    ) -> List[Tuple[str, float, float, float, np.ndarray]]:
        a = unpack_degree_weights(x, self.D, self.allow_w12)
        ln_b = math.log(base)
        dp_by_d = self._build_dp(a)
        active = []
        D, off, K = self.D, self.off, self.K

        if self.refined:
            for lbl, _, dk1, g1, dk2, g2 in self._refined_eqs(a):
                e1, e2 = math.exp(-ln_b * dk1), math.exp(-ln_b * dk2)
                if e1 + e2 >= 1.0 - slack_tol:
                    active.append((lbl, e1 + e2, dk1, dk2, -ln_b * (e1 * g1 + e2 * g2), g1.copy(), g2.copy()))

        for d, is_M, m, e_in, out, a1, c1, a2, c2 in self.low_cases:
            c_h, gc_h, dp, dp_g = dp_by_d[d]
            dk1_m = float(a1 @ x + c1)
            dk2_m = float(a2 @ x + c2)
            if is_M:
                for pd in range(0, out // d + 1):
                    for pdm1 in range(0, (out - d * pd) // (d - 1) + 1):
                        rem = out - d * pd - (d - 1) * pdm1
                        if dp[rem] == float("inf"):
                            continue
                        m_d = pd * a[d] + pdm1 * a[max(3, d - 1)]
                        if m_d >= a[3]:
                            dk1 = dk1_m + m_d
                            g1 = a1.copy()
                            if off <= d < D:
                                g1[d - off] += pd
                            dm1 = max(3, d - 1)
                            if off <= dm1 < D:
                                g1[dm1 - off] += pdm1
                        else:
                            dk1 = dk1_m + a[3]
                            g1 = a1.copy()
                            if off <= 3 < D:
                                g1[3 - off] += 1.0
                        dk2 = dk2_m + pd * c_h[d] + pdm1 * c_h[d - 1] + dp[rem]
                        g2 = a2 + pd * gc_h[d] + pdm1 * gc_h[d - 1] + dp_g[rem]
                        e1, e2 = math.exp(-ln_b * dk1), math.exp(-ln_b * dk2)
                        if e1 + e2 >= 1.0 - slack_tol:
                            active.append(
                                (
                                    f"d={d} M!=0 m={m} in={e_in} out={out} pd={pd} pdm1={pdm1}",
                                    e1 + e2,
                                    dk1,
                                    dk2,
                                    -ln_b * (e1 * g1 + e2 * g2),
                                    g1.copy(),
                                    g2.copy(),
                                )
                            )
            else:
                in_bar = d * (d - 1) // 2 - e_in
                if (2 * in_bar) // d <= 1:
                    h_req = d - in_bar + 1
                    best_n2 = float("inf")
                    best_g2 = np.zeros(K, dtype=float)
                    for h0 in range(h_req, d - 1):
                        if out >= h0 and dp[out - h0] + c_h[h0] < best_n2:
                            best_n2 = dp[out - h0] + c_h[h0]
                            best_g2 = dp_g[out - h0] + gc_h[h0]
                    if best_n2 == float("inf"):
                        continue
                else:
                    best_n2 = dp[out]
                    best_g2 = dp_g[out]
                dk1, dk2 = dk1_m, dk2_m + best_n2
                e1, e2 = math.exp(-ln_b * dk1), math.exp(-ln_b * dk2)
                if e1 + e2 >= 1.0 - slack_tol:
                    g2_tot = a2 + best_g2
                    active.append((f"d={d} M=0 m={m} in={e_in} out={out}", e1 + e2, dk1, dk2, -ln_b * (e1 * a1 + e2 * g2_tot), a1.copy(), g2_tot.copy()))

        hA1, hc1, hA2, hc2, hlbls = self.high
        dk1_h = hA1 @ x + hc1
        dk2_h = hA2 @ x + hc2
        for idx in range(len(hlbls)):
            e1 = math.exp(-ln_b * float(dk1_h[idx]))
            e2 = math.exp(-ln_b * float(dk2_h[idx]))
            if e1 + e2 >= 1.0 - slack_tol:
                active.append(
                    (hlbls[idx], e1 + e2, float(dk1_h[idx]), float(dk2_h[idx]), -ln_b * (e1 * hA1[idx] + e2 * hA2[idx]), hA1[idx].copy(), hA2[idx].copy())
                )

        active.sort(key=lambda item: item[1], reverse=True)
        return active


class FGKJacm2009Edge34Analyzer:
    """Active-cone {3,4}-edge-weighted analyzer for FGK JACM 2009 Theorem 5.

    Tracks the exact coupled {3,4}-edge accounting on the active bottleneck recurrences of
    FGK JACM 2009 Theorem 5 (d=7, d=6, d=5, d=4 M=0 m=(4,0), d=4 M!=0 m=(0,4)) together with
    all soundness constraints, demonstrating why eps* = 0 on JACM 2009 even under the tightest
    valid edge accounting (in sharp contrast to SODA 2006 Theorem 4.2).
    """

    def eval_epigraph_and_grad(self, x: np.ndarray, base: float) -> Tuple[float, np.ndarray, str]:
        """Exact convex epigraph & subgradient oracle over the JACM 2009 Thm 5 active cone."""
        a3, a4, a5, a6, eps = [float(v) for v in x]
        if eps < 0.0:
            return 10.0 - eps, np.array([0, 0, 0, 0, -1.0]), "eps>=0"
        if a3 < 0.0:
            return 10.0 - a3, np.array([-1.0, 0, 0, 0, 0]), "a3>=0"
        if a6 > 1.0:
            return 10.0 + (a6 - 1.0), np.array([0, 0, 0, 1.0, 0]), "a6<=1"
        if a4 - a3 - 3.0 * eps < 0.0:
            return 10.0 - (a4 - a3 - 3.0 * eps), np.array([1.0, -1.0, 0, 0, 3.0]), "mono4"
        if a5 - a4 - 4.0 * eps < 0.0:
            return 10.0 - (a5 - a4 - 4.0 * eps), np.array([0, 1.0, -1.0, 0, 4.0]), "mono5"
        if a6 - a5 < 0.0:
            return 10.0 - (a6 - a5), np.array([0, 0, 1.0, -1.0, 0]), "mono6"
        if 2.0 * a3 - a4 - 4.0 * eps < 0.0:
            return 10.0 - (2.0 * a3 - a4 - 4.0 * eps), np.array([-2.0, 1.0, 0, 0, 4.0]), "fold2"

        ln_b = math.log(base)
        mv = -1.0
        bg = np.zeros(5, dtype=float)
        wl = ""

        # Exact active cone of JACM 2009 Thm 5 (matches FGKJacm2009DegreeAnalyzer to 10+ digits at eps=0):
        #  1. d=7 M=0 m=(0,0,0,0,7) in=14 out=14: no (3,4) edges
        #  2. d=6 M=0 m=(0,0,0,6)   in=10 out=10: h_req=2 => 1 deg-6 drops 6->4 (-4*eps) + 8 drop 6->5
        #  3. d=5 M=0 m=(0,0,5)     in=6  out=8 : h_req=2 => 1 deg-5 drops 5->3 (-3*eps) + 6 drop 5->4 (-24*eps) => -27*eps
        #  4. d=4 M!=0 m=(0,4) in=4 out=4 pd=0 pdm1=1: deg-3 mirror (+3*eps both) + 1 deg-4 N^2 (-1*eps dk1, -3*eps dk2) => (+2*eps, 0)
        #  5. d=4 M=0 m=(4,0) in=2 out=4: 4 (4,3) edges v-N(v) + 4 boundary (3,4) edges (+8*eps in dk1; +8-12=-4*eps in dk2)
        specs = [
            ("d=7 M=0 m=(0,0,0,0,7) in=14 out=14",
             np.array([0, 0, 0, -7.0, 0.0]), 8.0,
             np.array([0, 0, 0, -14.0, 0.0]), 22.0),
            ("d=6 M=0 m=(0,0,0,6) in=10 out=10",
             np.array([0, 0, -6.0, 7.0, 0.0]), 0.0,
             np.array([0, -1.0, -8.0, 16.0, -4.0]), 0.0),
            ("d=5 M=0 m=(0,0,5) in=6 out=8",
             np.array([0, -5.0, 6.0, 0.0, 0.0]), 0.0,
             np.array([-1.0, -6.0, 13.0, 0.0, -27.0]), 0.0),
            ("d=4 M!=0 m=(0,4) in=4 out=4 pd=0 pdm1=1",
             np.array([-3.0, 5.0, 0.0, 0.0, 2.0]), 0.0,
             np.array([0.0, 6.0, 0.0, 0.0, 0.0]), 0.0),
            ("d=4 M=0 m=(4,0) in=2 out=4",
             np.array([4.0, 1.0, 0.0, 0.0, 8.0]), 0.0,
             np.array([0.0, 5.0, 0.0, 0.0, -4.0]), 0.0),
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
