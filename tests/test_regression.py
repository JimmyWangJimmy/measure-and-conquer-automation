"""Regression and soundness test suite for Measure & Conquer analyzer and optimizers."""
from __future__ import annotations

import math
import sys
import unittest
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
from src.soundness import audit_soda06_edge34_measure, monte_carlo_graph_stress_test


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
        deg_an = FGKSoda2006DegreeAnalyzer(D=7, refined=True, require_concave=False)
        e34_an = FGKSoda2006Edge34Analyzer()
        w_opt = np.array([0.51237377, 0.77794354, 0.92277887, 0.98411133])
        rep_deg = deg_an.evaluate_full(w_opt)
        rep_e34 = e34_an.evaluate_full(np.append(w_opt, 0.0))
        self.assertTrue(rep_deg.sound and rep_e34.sound)
        self.assertAlmostEqual(rep_deg.max_base, rep_e34.max_base, places=6)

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
        x_e34 = np.array([0.51240060, 0.77729164, 0.92272936, 0.98409312, 0.00043290])
        rep_e34 = e34_an.evaluate_full(x_e34)
        self.assertTrue(rep_e34.sound)
        self.assertLess(rep_e34.max_base, res_deg.best_base - 1e-5)

        # Independent soundness audit & Monte Carlo graph test
        audit = audit_soda06_edge34_measure(*x_e34)
        self.assertTrue(audit.passed)
        mc_ok, _ = monte_carlo_graph_stress_test(*x_e34, n_graphs=150, seed=99)
        self.assertTrue(mc_ok)

        # KKT dual certificates for both F1 and F5
        act_deg = deg_an.get_active_gradients(res_deg.best_x, res_deg.best_base, slack_tol=5e-4)
        cert_deg = compute_kkt_certificate("SODA06_F1", res_deg.best_x, res_deg.best_base, act_deg)
        self.assertTrue(cert_deg.valid)
        self.assertGreater(cert_deg.certified_lower_bound_base, rep_e34.max_base)

        act_e34 = e34_an.get_active_gradients(x_e34, rep_e34.max_base, slack_tol=5e-4)
        cert_e34 = compute_kkt_certificate("SODA06_F5_E34", x_e34, rep_e34.max_base, act_e34)
        self.assertTrue(cert_e34.valid)


if __name__ == "__main__":
    unittest.main(verbosity=2)
