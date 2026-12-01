"""Regression and soundness test suite for Measure & Conquer analyzer and optimizers."""
from __future__ import annotations

import math
import sys
import unittest
from decimal import Decimal
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.branching import branching_number, exponent_base2
from src.certificates import compute_kkt_certificate
from src.fgk_jacm2009 import (
    JACM09_THM4_WEIGHTS,
    JACM09_THM5_WEIGHTS,
    FGKJacm2009DegreeAnalyzer,
)
from src.fgk_soda2006 import (
    SODA06_THM41_WEIGHTS,
    SODA06_THM42_WEIGHTS,
    FGKSoda2006DegreeAnalyzer,
    FGKSoda2006Edge34Analyzer,
)
from src.optimizers import quasiconvex_ellipsoid
from src.soundness import (
    audit_soda06_edge34_measure,
    monte_carlo_graph_stress_test,
    verify_counterexample_g1,
    verify_counterexample_g2,
)


class TestMeasureAndConquerRegression(unittest.TestCase):
    def test_branching_number_known_identities(self) -> None:
        # Fibonacci recurrence (1, 2) -> golden ratio phi = (1 + sqrt(5))/2
        phi = 0.5 * (1.0 + math.sqrt(5.0))
        self.assertAlmostEqual(branching_number(1.0, 2.0), phi, places=11)
        # Symmetric recurrence (k, k) -> 2^{1/k}
        self.assertAlmostEqual(branching_number(4.0, 4.0), 2.0 ** 0.25, places=11)
        self.assertAlmostEqual(exponent_base2(2.0 ** 0.288), 0.288, places=11)

    def test_anchor_soda2006_theorem41(self) -> None:
        analyzer = FGKSoda2006DegreeAnalyzer(D=7, refined=False, require_concave=True)
        rep = analyzer.evaluate_full(np.array(SODA06_THM41_WEIGHTS))
        self.assertTrue(rep.sound)
        self.assertLessEqual(rep.max_exponent, 0.298)
        self.assertAlmostEqual(rep.max_exponent, 0.29784057, places=5)

    def test_anchor_soda2006_theorem42(self) -> None:
        analyzer = FGKSoda2006DegreeAnalyzer(D=7, refined=True, require_concave=True)
        rep = analyzer.evaluate_full(np.array(SODA06_THM42_WEIGHTS))
        self.assertTrue(rep.sound)
        self.assertLessEqual(rep.max_exponent, 0.288)
        self.assertAlmostEqual(rep.max_base, 1.22026580, places=6)
        self.assertAlmostEqual(rep.max_exponent, 0.28719543, places=6)

    def test_anchor_jacm2009_theorem4(self) -> None:
        analyzer = FGKJacm2009DegreeAnalyzer(D=7, refined=False, require_concave=True)
        rep = analyzer.evaluate_full(np.array(JACM09_THM4_WEIGHTS))
        self.assertTrue(rep.sound)
        self.assertLessEqual(rep.max_exponent, 0.295)
        self.assertAlmostEqual(rep.max_exponent, 0.29401328, places=5)

    def test_anchor_jacm2009_theorem5(self) -> None:
        analyzer = FGKJacm2009DegreeAnalyzer(D=7, refined=True, require_concave=True)
        rep = analyzer.evaluate_full(np.array(JACM09_THM5_WEIGHTS))
        self.assertTrue(rep.sound)
        self.assertLessEqual(rep.max_exponent, 0.287)
        self.assertAlmostEqual(rep.max_base, 1.21929006, places=6)
        self.assertAlmostEqual(rep.max_exponent, 0.28604137, places=6)

    def test_soundness_rejects_invalid_measures(self) -> None:
        deg_an = FGKSoda2006DegreeAnalyzer(D=7, refined=True, require_concave=True)
        # Violate folding (4.2)/(4.3): 2*w_3 < w_4 and 3*w_3 + 1 < 2
        rep_bad_fold = deg_an.evaluate_full(np.array([0.30, 0.78, 0.92, 0.98]))
        self.assertFalse(rep_bad_fold.sound)
        # Violate folding (4.4): 5*w_4 < 3
        rep_bad_fold4 = deg_an.evaluate_full(np.array([0.50, 0.55, 0.92, 0.98]))
        self.assertFalse(rep_bad_fold4.sound)
        # Violate monotonicity: w_5 < w_4
        rep_bad_mono = deg_an.evaluate_full(np.array([0.52, 0.85, 0.80, 0.98]))
        self.assertFalse(rep_bad_mono.sound)
        # Violate concavity: dw_5 > dw_4
        rep_bad_conc = deg_an.evaluate_full(np.array([0.52, 0.65, 0.95, 0.98]))
        self.assertFalse(rep_bad_conc.sound)

        # Edge-weighted soundness rejections
        e34 = FGKSoda2006Edge34Analyzer()
        self.assertFalse(e34.check_soundness(np.array([0.51, 0.77, 0.92, 0.98, -0.001]))[0])
        self.assertFalse(e34.check_soundness(np.array([0.51, 0.77, 0.92, 0.98, 0.10]))[0])

    def test_edge34_matches_degree_only_at_eps_zero(self) -> None:
        """Verify that DP-compressed 6,419-rec F5 matches full 13,326-rec F1 at eps=0 across 8 feasible points."""
        deg_an = FGKSoda2006DegreeAnalyzer(D=7, refined=True, require_concave=False)
        e34_an = FGKSoda2006Edge34Analyzer()
        test_pts = [
            np.array([0.51237377, 0.77794354, 0.92277887, 0.98411133]),
            np.array(SODA06_THM42_WEIGHTS),
            np.array([0.520, 0.785, 0.925, 0.985]),
            np.array([0.550, 0.820, 0.940, 0.990]),
            np.array([0.510, 0.775, 0.920, 0.983]),
            np.array([0.530, 0.800, 0.935, 0.988]),
            np.array([0.505, 0.770, 0.918, 0.980]),
            np.array([0.600, 0.850, 0.955, 0.994]),
        ]
        for w_pt in test_pts:
            rep_deg = deg_an.evaluate_full(w_pt)
            rep_e34 = e34_an.evaluate_full(np.append(w_pt, 0.0))
            self.assertTrue(rep_deg.sound and rep_e34.sound)
            self.assertAlmostEqual(rep_deg.max_base, rep_e34.max_base, places=9)

    def test_counterexample_g1_repaired_by_w2_half_eps(self) -> None:
        """Verify that w_2=0 fails on the 24-vertex deg-2 chain graph G_1 while w_2=eps/2 eliminates it."""
        w3, w4, w5, w6, eps = 0.512503, 0.777327, 0.922742, 0.984098, 0.000426
        bad = verify_counterexample_g1(0.0, w3, w4, w5, w6, eps)
        self.assertLess(bad["drop_fold_v"], -0.5 * eps)
        self.assertLess(bad["drop_fold_u1"], -0.5 * eps)
        good = verify_counterexample_g1(0.5 * eps, w3, w4, w5, w6, eps)
        self.assertGreaterEqual(good["drop_fold_v"], -1e-12)
        self.assertGreaterEqual(good["drop_fold_u1"], -1e-12)

    def test_counterexample_g2_soda2006_deg3_folding(self) -> None:
        """Verify explicit 32-vertex dominance-free graph G_2 breaks SODA'06 deg-3 folding even at eps=0."""
        res_pub = verify_counterexample_g2(0.0, *SODA06_THM42_WEIGHTS, 0.0)
        self.assertEqual(res_pub["n_vertices"], 32)
        self.assertEqual(res_pub["n_edges"], 90)
        self.assertEqual(res_pub["min_degree"], 3)
        self.assertTrue(res_pub["dominance_free"])
        self.assertEqual(res_pub["z_degs_before"], [3, 3, 3, 3, 3, 3])
        self.assertEqual(res_pub["z_degs_after"], [4, 4, 4, 4, 4, 4])
        self.assertGreater(res_pub["delta_mu"], 1.0)
        self.assertAlmostEqual(res_pub["delta_mu"], 1.0447, places=4)

        w3, w4, w5, w6, eps = 0.512503, 0.777327, 0.922742, 0.984098, 0.000426
        res_f5 = verify_counterexample_g2(0.5 * eps, w3, w4, w5, w6, eps)
        self.assertGreater(res_f5["delta_mu"], 1.0)

    def test_edge34_strictly_improves_over_degree_only_global_opt(self) -> None:
        deg_an = FGKSoda2006DegreeAnalyzer(D=7, refined=True, require_concave=True)
        res_deg = quasiconvex_ellipsoid(
            deg_an.eval_epigraph_and_grad,
            np.array(SODA06_THM42_WEIGHTS),
            lo_base=1.215,
            hi_base=1.225,
            bisect_steps=34,
        )
        e34_an = FGKSoda2006Edge34Analyzer()
        res_e34 = quasiconvex_ellipsoid(
            e34_an.eval_epigraph_and_grad,
            np.array([0.5125, 0.7774, 0.9227, 0.9841, 0.0004]),
            lo_base=1.218,
            hi_base=1.222,
            bisect_steps=38,
            init_radius=0.08,
        )
        x_e34 = res_e34.best_x
        rep_e34 = e34_an.evaluate_full(x_e34)
        self.assertTrue(rep_e34.sound)
        self.assertLess(rep_e34.max_base, res_deg.best_base - 8e-6)

        # Independent soundness audit (117 scalar inequalities) & sparse+dense Monte Carlo test
        audit = audit_soda06_edge34_measure(*x_e34)
        self.assertTrue(audit.passed)
        self.assertEqual(audit.total_scalar_inequalities, 117)
        mc_ok, _ = monte_carlo_graph_stress_test(*x_e34, n_graphs=200, seed=99)
        self.assertTrue(mc_ok)

        # Exact rational + 50-digit outward-rounded interval KKT dual certificates
        act_deg = deg_an.get_active_gradients(res_deg.best_x, res_deg.best_base, slack_tol=5e-4)
        cert_deg = compute_kkt_certificate("SODA06_F1", res_deg.best_x, res_deg.best_base, act_deg)
        self.assertTrue(cert_deg.valid)
        self.assertGreater(Decimal(cert_deg.interval_L_lo), Decimal(1))
        self.assertEqual(sum(cert_deg.rational_multipliers_num), cert_deg.rational_multipliers_den)
        self.assertGreater(cert_deg.certified_lower_bound_base, rep_e34.max_base)

        act_e34 = e34_an.get_active_gradients(x_e34, rep_e34.max_base, slack_tol=5e-4)
        cert_e34 = compute_kkt_certificate("SODA06_F5_E34", x_e34, rep_e34.max_base, act_e34)
        self.assertTrue(cert_e34.valid)
        self.assertGreater(Decimal(cert_e34.interval_L_lo), Decimal(1))
        self.assertEqual(sum(cert_e34.rational_multipliers_num), cert_e34.rational_multipliers_den)


if __name__ == "__main__":
    unittest.main(verbosity=2)
