#!/usr/bin/env python3
"""Run all automated Measure & Conquer optimization, certification, soundness,
epsilon-landscape, and multi-start stability experiments.

Writes reproducible JSON datasets under results/:
  - results/optimization_results.json
  - results/eps_landscape.json
  - results/certificates.json
  - results/soundness_audit.json
  - results/stability_results.json
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.branching import exponent_base2
from src.certificates import compute_kkt_certificate
from src.fgk_jacm2009 import (
    JACM09_THM4_WEIGHTS,
    JACM09_THM5_WEIGHTS,
    FGKJacm2009DegreeAnalyzer,
    FGKJacm2009Edge34Analyzer,
)
from src.fgk_soda2006 import (
    SODA06_THM41_WEIGHTS,
    SODA06_THM42_WEIGHTS,
    FGKSoda2006DegreeAnalyzer,
    FGKSoda2006Edge34Analyzer,
)
from src.optimizers import (
    differential_evolution,
    nelder_mead,
    pattern_search,
    quasiconvex_ellipsoid,
)
from src.soundness import (
    audit_soda06_edge34_measure,
    monte_carlo_graph_stress_test,
    verify_counterexample_g1,
    verify_counterexample_g2,
)


def _fmt_rec(r) -> Dict[str, Any]:
    return {
        "label": r.label,
        "degree": int(r.degree),
        "dk_out": float(r.dk_out),
        "dk_in": float(r.dk_in),
        "base": float(r.base),
        "exponent": float(r.exponent),
    }


def run_family_optimizations() -> Dict[str, Any]:
    print("=== [1/5] Running Global Optimization Across All Measure Families ===")
    out: Dict[str, Any] = {}

    # --- A. FGK SODA 2006 Theorem 4.1 ---
    an_s41 = FGKSoda2006DegreeAnalyzer(D=7, refined=False, require_concave=True)
    rep_s41_pub = an_s41.evaluate_full(np.array(SODA06_THM41_WEIGHTS))
    res_s41 = quasiconvex_ellipsoid(
        an_s41.eval_epigraph_and_grad, np.array(SODA06_THM41_WEIGHTS),
        lo_base=1.220, hi_base=1.235, bisect_steps=38,
    )
    rep_s41_opt = an_s41.evaluate_full(res_s41.best_x)
    out["SODA06_Thm4.1_published"] = {
        "weights": list(SODA06_THM41_WEIGHTS),
        "base": rep_s41_pub.max_base,
        "exponent": rep_s41_pub.max_exponent,
        "num_recurrences": rep_s41_pub.num_recurrences,
        "worst": _fmt_rec(rep_s41_pub.worst_recurrence),
    }
    out["SODA06_Thm4.1_F1_opt"] = {
        "weights": [float(v) for v in res_s41.best_x],
        "base": rep_s41_opt.max_base,
        "exponent": rep_s41_opt.max_exponent,
        "num_recurrences": rep_s41_opt.num_recurrences,
        "sound": rep_s41_opt.sound,
        "evaluations": res_s41.evaluations,
        "wall_time_sec": res_s41.wall_time_sec,
        "worst": _fmt_rec(rep_s41_opt.worst_recurrence),
    }
    print(f"  SODA06 Thm4.1: pub={rep_s41_pub.max_base:.8f} -> F1*={rep_s41_opt.max_base:.8f}")

    # --- B. FGK SODA 2006 Theorem 4.2 (Primary Benchmark: F1..F5) ---
    an_f1 = FGKSoda2006DegreeAnalyzer(D=7, refined=True, require_concave=True)
    rep_s42_pub = an_f1.evaluate_full(np.array(SODA06_THM42_WEIGHTS))
    out["SODA06_Thm4.2_published"] = {
        "weights": list(SODA06_THM42_WEIGHTS),
        "base": rep_s42_pub.max_base,
        "exponent": rep_s42_pub.max_exponent,
        "num_recurrences": rep_s42_pub.num_recurrences,
        "worst": _fmt_rec(rep_s42_pub.worst_recurrence),
    }

    family_configs = [
        ("SODA06_Thm4.2_F1_D7_concave", dict(D=7, refined=True, require_concave=True, allow_w12=False),
         np.array(SODA06_THM42_WEIGHTS)),
        ("SODA06_Thm4.2_F2_D7_nonconcave", dict(D=7, refined=True, require_concave=False, allow_w12=False),
         np.array(SODA06_THM42_WEIGHTS)),
        ("SODA06_Thm4.2_F3_D8_extended", dict(D=8, refined=True, require_concave=True, allow_w12=False),
         np.array([0.5124, 0.7779, 0.9228, 0.9841, 0.9990])),
        ("SODA06_Thm4.2_F4_D7_allow_w12", dict(D=7, refined=True, require_concave=False, allow_w12=True),
         np.array([0.0, 0.0, 0.5124, 0.7779, 0.9228, 0.9841])),
    ]
    for name, kwargs, x0 in family_configs:
        an = FGKSoda2006DegreeAnalyzer(**kwargs)
        res = quasiconvex_ellipsoid(
            an.eval_epigraph_and_grad, x0, lo_base=1.215, hi_base=1.225, bisect_steps=38,
            max_ellipsoid_iters=2500,
        )
        rep = an.evaluate_full(res.best_x, top_k=10)
        out[name] = {
            "weights": [float(v) for v in res.best_x],
            "base": rep.max_base,
            "exponent": rep.max_exponent,
            "sound": rep.sound,
            "num_recurrences": rep.num_recurrences,
            "evaluations": res.evaluations,
            "wall_time_sec": res.wall_time_sec,
            "worst": _fmt_rec(rep.worst_recurrence),
            "top_recurrences": [_fmt_rec(r) for r in rep.top_recurrences[:8]],
        }
        print(f"  {name:32s}: base={rep.max_base:.10f} (2^{rep.max_exponent:.8f}n), recs={rep.num_recurrences}, t={res.wall_time_sec:.2f}s")

    # --- C. FGK SODA 2006 Theorem 4.2 Family F5 ({3,4}-edge-weighted) + eps=0 ablation ---
    an_e34 = FGKSoda2006Edge34Analyzer()

    # Ablation control: optimize over F5's finer 6,419-recurrence case split with eps = 0 fixed
    def _eval_e34_eps0(w4vec: np.ndarray, base: float):
        v, g, lbl = an_e34.eval_epigraph_and_grad(np.append(w4vec, 0.0), base)
        return v, g[:4], lbl

    res_e34_eps0 = quasiconvex_ellipsoid(
        _eval_e34_eps0,
        np.array(SODA06_THM42_WEIGHTS),
        lo_base=1.215, hi_base=1.225, bisect_steps=38, max_ellipsoid_iters=2500,
    )
    rep_e34_eps0 = an_e34.evaluate_full(np.append(res_e34_eps0.best_x, 0.0), top_k=6)
    out["SODA06_Thm4.2_F5_eps0_ablation"] = {
        "weights": [float(v) for v in res_e34_eps0.best_x] + [0.0],
        "base": rep_e34_eps0.max_base,
        "exponent": rep_e34_eps0.max_exponent,
        "sound": rep_e34_eps0.sound,
        "num_recurrences": rep_e34_eps0.num_recurrences,
        "evaluations": res_e34_eps0.evaluations,
        "wall_time_sec": res_e34_eps0.wall_time_sec,
        "worst": _fmt_rec(rep_e34_eps0.worst_recurrence),
    }
    print(f"  SODA06_Thm4.2_F5_eps0_ablation  : base={rep_e34_eps0.max_base:.10f} (2^{rep_e34_eps0.max_exponent:.8f}n), recs={rep_e34_eps0.num_recurrences}")

    res_e34 = quasiconvex_ellipsoid(
        an_e34.eval_epigraph_and_grad,
        np.array([0.5124, 0.7775, 0.9227, 0.9841, 0.0004]),
        lo_base=1.218, hi_base=1.222, bisect_steps=40, max_ellipsoid_iters=3000, init_radius=0.08,
    )
    rep_e34 = an_e34.evaluate_full(res_e34.best_x, top_k=12)
    x_e34_round6 = np.round(res_e34.best_x, 6)
    rep_e34_round6 = an_e34.evaluate_full(x_e34_round6, top_k=12)

    out["SODA06_Thm4.2_F5_E34_opt"] = {
        "weights": [float(v) for v in res_e34.best_x],
        "base": rep_e34.max_base,
        "exponent": rep_e34.max_exponent,
        "sound": rep_e34.sound,
        "num_recurrences": rep_e34.num_recurrences,
        "evaluations": res_e34.evaluations,
        "wall_time_sec": res_e34.wall_time_sec,
        "worst": _fmt_rec(rep_e34.worst_recurrence),
        "top_recurrences": [_fmt_rec(r) for r in rep_e34.top_recurrences[:10]],
        "ellipsoid_history": [float(v) for v in res_e34.history],
    }
    out["SODA06_Thm4.2_F5_E34_round6"] = {
        "weights": [float(v) for v in x_e34_round6],
        "base": rep_e34_round6.max_base,
        "exponent": rep_e34_round6.max_exponent,
        "sound": rep_e34_round6.sound,
        "num_recurrences": rep_e34_round6.num_recurrences,
        "worst": _fmt_rec(rep_e34_round6.worst_recurrence),
        "top_recurrences": [_fmt_rec(r) for r in rep_e34_round6.top_recurrences[:10]],
    }
    print(f"  SODA06_Thm4.2_F5_E34_opt        : base={rep_e34.max_base:.10f} (2^{rep_e34.max_exponent:.8f}n), x={np.round(res_e34.best_x, 8)}")
    print(f"  SODA06_Thm4.2_F5_E34_round6     : base={rep_e34_round6.max_base:.10f} (2^{rep_e34_round6.max_exponent:.8f}n), x={x_e34_round6}")

    # --- D. FGK JACM 2009 Theorem 4 ---
    an_j4 = FGKJacm2009DegreeAnalyzer(D=7, refined=False, require_concave=True)
    rep_j4_pub = an_j4.evaluate_full(np.array(JACM09_THM4_WEIGHTS))
    res_j4 = quasiconvex_ellipsoid(
        an_j4.eval_epigraph_and_grad, np.array(JACM09_THM4_WEIGHTS),
        lo_base=1.220, hi_base=1.232, bisect_steps=38,
    )
    rep_j4_opt = an_j4.evaluate_full(res_j4.best_x)
    out["JACM09_Thm4_published"] = {
        "weights": list(JACM09_THM4_WEIGHTS),
        "base": rep_j4_pub.max_base,
        "exponent": rep_j4_pub.max_exponent,
        "num_recurrences": rep_j4_pub.num_recurrences,
        "worst": _fmt_rec(rep_j4_pub.worst_recurrence),
    }
    out["JACM09_Thm4_F1_opt"] = {
        "weights": [float(v) for v in res_j4.best_x],
        "base": rep_j4_opt.max_base,
        "exponent": rep_j4_opt.max_exponent,
        "sound": rep_j4_opt.sound,
        "num_recurrences": rep_j4_opt.num_recurrences,
        "evaluations": res_j4.evaluations,
        "wall_time_sec": res_j4.wall_time_sec,
        "worst": _fmt_rec(rep_j4_opt.worst_recurrence),
    }
    print(f"  JACM09 Thm4  : pub={rep_j4_pub.max_base:.8f} -> F1*={rep_j4_opt.max_base:.8f}")

    # --- E. FGK JACM 2009 Theorem 5 (F1..F5 Contrast) ---
    an_j5 = FGKJacm2009DegreeAnalyzer(D=7, refined=True, require_concave=True)
    rep_j5_pub = an_j5.evaluate_full(np.array(JACM09_THM5_WEIGHTS))
    out["JACM09_Thm5_published"] = {
        "weights": list(JACM09_THM5_WEIGHTS),
        "base": rep_j5_pub.max_base,
        "exponent": rep_j5_pub.max_exponent,
        "num_recurrences": rep_j5_pub.num_recurrences,
        "worst": _fmt_rec(rep_j5_pub.worst_recurrence),
    }
    jacm_configs = [
        ("JACM09_Thm5_F1_D7_concave", dict(D=7, refined=True, require_concave=True, allow_w12=False),
         np.array(JACM09_THM5_WEIGHTS)),
        ("JACM09_Thm5_F2_D7_nonconcave", dict(D=7, refined=True, require_concave=False, allow_w12=False),
         np.array(JACM09_THM5_WEIGHTS)),
        ("JACM09_Thm5_F3_D8_extended", dict(D=8, refined=True, require_concave=True, allow_w12=False),
         np.array([0.5453, 0.8111, 0.9333, 0.9852, 0.9990])),
        ("JACM09_Thm5_F4_D7_allow_w12", dict(D=7, refined=True, require_concave=False, allow_w12=True),
         np.array([0.0, 0.0, 0.5453, 0.8111, 0.9333, 0.9852])),
    ]
    for name, kwargs, x0 in jacm_configs:
        an = FGKJacm2009DegreeAnalyzer(**kwargs)
        res = quasiconvex_ellipsoid(
            an.eval_epigraph_and_grad, x0, lo_base=1.215, hi_base=1.225, bisect_steps=38,
            max_ellipsoid_iters=2500,
        )
        rep = an.evaluate_full(res.best_x, top_k=8)
        out[name] = {
            "weights": [float(v) for v in res.best_x],
            "base": rep.max_base,
            "exponent": rep.max_exponent,
            "sound": rep.sound,
            "num_recurrences": rep.num_recurrences,
            "evaluations": res.evaluations,
            "wall_time_sec": res.wall_time_sec,
            "worst": _fmt_rec(rep.worst_recurrence),
        }
        print(f"  {name:32s}: base={rep.max_base:.10f} (2^{rep.max_exponent:.8f}n), t={res.wall_time_sec:.2f}s")

    # JACM 2009 F5 ({3,4}-edge-weighted) global optimization -> converges to eps* = 0!
    an_je34 = FGKJacm2009Edge34Analyzer()
    res_je34 = quasiconvex_ellipsoid(
        an_je34.eval_epigraph_and_grad,
        np.array([0.5453, 0.8111, 0.9333, 0.9852, 0.0002]),
        lo_base=1.216, hi_base=1.222, bisect_steps=38, max_ellipsoid_iters=2500, init_radius=0.08,
    )
    out["JACM09_Thm5_F5_E34_opt"] = {
        "weights": [float(v) for v in res_je34.best_x],
        "base": res_je34.best_base,
        "exponent": res_je34.best_exponent,
        "evaluations": res_je34.evaluations,
        "wall_time_sec": res_je34.wall_time_sec,
        "worst_label": res_je34.worst_label,
    }
    print(f"  JACM09_Thm5_F5_E34_opt          : base={res_je34.best_base:.10f}, eps*={res_je34.best_x[4]:.2e}")
    return out


def run_eps_landscape(opt_results: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== [2/5] Sweeping Optimal Base tau*(eps) for SODA 2006 vs JACM 2009 ===")
    an_soda = FGKSoda2006Edge34Analyzer()
    an_jacm = FGKJacm2009Edge34Analyzer()
    eps_star_soda = float(opt_results["SODA06_Thm4.2_F5_E34_opt"]["weights"][4])

    eps_grid = sorted(set([round(i * 0.00005, 8) for i in range(21)] + [round(eps_star_soda, 8)]))
    soda_curve: List[Dict[str, Any]] = []
    jacm_curve: List[Dict[str, Any]] = []

    for eps in eps_grid:
        # SODA 2006 fixed-eps optimization
        def eval_s(w4vec: np.ndarray, base: float, _eps: float = eps):
            v, g, lbl = an_soda.eval_epigraph_and_grad(np.append(w4vec, _eps), base)
            return v, g[:4], lbl

        res_s = quasiconvex_ellipsoid(
            eval_s, np.array([0.5124, 0.7775, 0.9227, 0.9841]),
            lo_base=1.2195, hi_base=1.2215, bisect_steps=34, max_ellipsoid_iters=1800, init_radius=0.06,
        )
        rep_s = an_soda.evaluate_full(np.append(res_s.best_x, eps), top_k=3)
        soda_curve.append({
            "eps": float(eps),
            "base": float(rep_s.max_base),
            "exponent": float(rep_s.max_exponent),
            "sound": bool(rep_s.sound),
            "weights": [float(v) for v in res_s.best_x],
            "worst_label": rep_s.worst_recurrence.label if rep_s.worst_recurrence else "",
        })

        # JACM 2009 fixed-eps optimization
        def eval_j(a4vec: np.ndarray, base: float, _eps: float = eps):
            v, g, lbl = an_jacm.eval_epigraph_and_grad(np.append(a4vec, _eps), base)
            return v, g[:4], lbl

        res_j = quasiconvex_ellipsoid(
            eval_j, np.array([0.54535, 0.81110, 0.93334, 0.98523]),
            lo_base=1.2185, hi_base=1.2210, bisect_steps=34, max_ellipsoid_iters=1800, init_radius=0.06,
        )
        jacm_curve.append({
            "eps": float(eps),
            "base": float(res_j.best_base),
            "exponent": float(res_j.best_exponent),
            "weights": [float(v) for v in res_j.best_x],
            "worst_label": res_j.worst_label,
        })

    print(f"  Swept {len(eps_grid)} eps values in [0, {max(eps_grid):.4f}] for both algorithms.")
    return {
        "eps_grid": eps_grid,
        "soda06_thm42_curve": soda_curve,
        "jacm09_thm5_curve": jacm_curve,
    }


def run_certificates(opt_results: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== [3/5] Generating and Verifying Exact KKT / Farkas Dual Certificates ===")
    certs: Dict[str, Any] = {}

    # 1. SODA 2006 Thm 4.2 F1 (Degree-only barrier)
    an_s1 = FGKSoda2006DegreeAnalyzer(D=7, refined=True, require_concave=True)
    x_s1 = np.array(opt_results["SODA06_Thm4.2_F1_D7_concave"]["weights"])
    b_s1 = float(opt_results["SODA06_Thm4.2_F1_D7_concave"]["base"])
    act_s1 = an_s1.get_active_gradients(x_s1, b_s1, slack_tol=2e-4)
    c_s1 = compute_kkt_certificate("SODA06_Thm4.2_F1", x_s1, b_s1, act_s1)
    # Also compute dual-weighted directional derivative dg/deps at eps=0+ for SODA 2006 F1
    # under the repaired w_2 = eps / 2 coupling (d=3 p=(4,1,0) takes (-1.5*eps, -2.0*eps))!
    soda_eps_coeffs = {
        "d=7 m=(0, 0, 0, 0, 7) p=(8, 0, 0, 0, 0, 0, 0)": (0.0, 0.0),
        "d=6 m=(0, 0, 0, 6) p=(6, 0, 0, 0, 0, 0)": (0.0, 0.0),
        "d=5 m=(0, 0, 5) p=(6, 0, 0, 0, 0)": (0.0, -24.0),
        "d=4 m=(0, 4) p=(0, 4, 0, 0)": (8.0, 8.0),
        "d=3 m=(3,) p=(4, 1, 0)": (-1.5, -2.0),
    }
    ln_s1 = math.log(b_s1)
    soda_dg_deps = 0.0
    for lbl, lam, d1, d2 in zip(c_s1.active_labels, c_s1.multipliers, c_s1.active_dk_out, c_s1.active_dk_in):
        if lbl in soda_eps_coeffs:
            c1, c2 = soda_eps_coeffs[lbl]
            soda_dg_deps += lam * (-ln_s1 * (math.exp(-ln_s1 * d1) * c1 + math.exp(-ln_s1 * d2) * c2))
    d_s1 = asdict(c_s1)
    d_s1["dual_directional_dg_deps_at_0"] = float(soda_dg_deps)
    certs["SODA06_Thm4.2_F1"] = d_s1
    print(f"  SODA06 F1 : valid={c_s1.valid}, tau_LB={c_s1.certified_lower_bound_base:.10f} ({c_s1.certified_lower_bound_rational}), L_lo={c_s1.interval_L_lo[:16]}, dg/deps={soda_dg_deps:+.6f}")

    # 2. SODA 2006 Thm 4.2 F5 ({3,4}-edge-weighted)
    an_e34 = FGKSoda2006Edge34Analyzer()
    x_e34 = np.array(opt_results["SODA06_Thm4.2_F5_E34_opt"]["weights"])
    b_e34 = float(opt_results["SODA06_Thm4.2_F5_E34_opt"]["base"])
    act_e34 = an_e34.get_active_gradients(x_e34, b_e34, slack_tol=2e-4)
    c_e34 = compute_kkt_certificate("SODA06_Thm4.2_F5_E34", x_e34, b_e34, act_e34)
    certs["SODA06_Thm4.2_F5_E34"] = asdict(c_e34)
    print(f"  SODA06 F5 : valid={c_e34.valid}, tau_LB={c_e34.certified_lower_bound_base:.10f} ({c_e34.certified_lower_bound_rational}), L_lo={c_e34.interval_L_lo[:16]}, active={len(c_e34.active_labels)}")

    # 3. JACM 2009 Thm 5 F1 (Degree-only barrier + global proof that eps* = 0!)
    an_j5 = FGKJacm2009DegreeAnalyzer(D=7, refined=True, require_concave=True)
    x_j5 = np.array(opt_results["JACM09_Thm5_F1_D7_concave"]["weights"])
    b_j5 = float(opt_results["JACM09_Thm5_F1_D7_concave"]["base"])
    act_j5 = an_j5.get_active_gradients(x_j5, b_j5, slack_tol=2e-4)
    c_j5 = compute_kkt_certificate("JACM09_Thm5_F1", x_j5, b_j5, act_j5)
    jacm_eps_coeffs = {
        "d=7 M=0 m=(0, 0, 0, 0, 7) in=14 out=14": (0.0, 0.0),
        "d=6 M=0 m=(0, 0, 0, 6) in=10 out=10": (0.0, -4.0),
        "d=5 M=0 m=(0, 0, 5) in=6 out=8": (0.0, -27.0),
        "d=4 M!=0 m=(0, 4) in=4 out=4 pd=0 pdm1=1": (2.0, 0.0),
        "d=4 M=0 m=(4, 0) in=2 out=4": (8.0, -4.0),
    }
    ln_j5 = math.log(b_j5)
    jacm_dg_deps = 0.0
    for lbl, lam, d1, d2 in zip(c_j5.active_labels, c_j5.multipliers, c_j5.active_dk_out, c_j5.active_dk_in):
        if lbl in jacm_eps_coeffs:
            c1, c2 = jacm_eps_coeffs[lbl]
            jacm_dg_deps += lam * (-ln_j5 * (math.exp(-ln_j5 * d1) * c1 + math.exp(-ln_j5 * d2) * c2))
    d_j5 = asdict(c_j5)
    d_j5["dual_directional_dg_deps_at_0"] = float(jacm_dg_deps)
    certs["JACM09_Thm5_F1"] = d_j5
    print(f"  JACM09 F1 : valid={c_j5.valid}, tau_LB={c_j5.certified_lower_bound_base:.10f} ({c_j5.certified_lower_bound_rational}), L_lo={c_j5.interval_L_lo[:16]}, dg/deps={jacm_dg_deps:+.6f}")

    # 4. SODA 2006 Thm 4.1 F1
    an_s41 = FGKSoda2006DegreeAnalyzer(D=7, refined=False, require_concave=True)
    x_s41 = np.array(opt_results["SODA06_Thm4.1_F1_opt"]["weights"])
    b_s41 = float(opt_results["SODA06_Thm4.1_F1_opt"]["base"])
    act_s41 = an_s41.get_active_gradients(x_s41, b_s41, slack_tol=2e-4)
    c_s41 = compute_kkt_certificate("SODA06_Thm4.1_F1", x_s41, b_s41, act_s41)
    certs["SODA06_Thm4.1_F1"] = asdict(c_s41)
    print(f"  SODA06 4.1: valid={c_s41.valid}, tau_LB={c_s41.certified_lower_bound_base:.10f} ({c_s41.certified_lower_bound_rational}), L_lo={c_s41.interval_L_lo[:16]}")

    return certs


def run_soundness_audits(opt_results: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== [4/5] Running Independent Soundness Audits & 1,000-Graph Stress Test ===")
    x_opt = opt_results["SODA06_Thm4.2_F5_E34_opt"]["weights"]
    x_r6 = opt_results["SODA06_Thm4.2_F5_E34_round6"]["weights"]

    audit_opt = audit_soda06_edge34_measure(*x_opt)
    audit_r6 = audit_soda06_edge34_measure(*x_r6)
    mc_ok, mc_stats = monte_carlo_graph_stress_test(*x_r6, n_graphs=1000, seed=2026)
    g1_unrepaired = verify_counterexample_g1(0.0, *x_r6)
    g1_repaired = verify_counterexample_g1(0.5 * x_r6[4], *x_r6)
    g2_soda_pub = verify_counterexample_g2(0.0, *SODA06_THM42_WEIGHTS, 0.0)
    g2_f5_r6 = verify_counterexample_g2(0.5 * x_r6[4], *x_r6)

    print(f"  Audit (exact opt) : passed={audit_opt.passed}, scalars={audit_opt.total_scalar_inequalities}, min_slack={audit_opt.min_slack:.6f} ({audit_opt.bottleneck_check})")
    print(f"  Audit (6-dec cert): passed={audit_r6.passed}, scalars={audit_r6.total_scalar_inequalities}, min_slack={audit_r6.min_slack:.6f} ({audit_r6.bottleneck_check})")
    print(
        f"  Monte Carlo (1000 graphs): passed={mc_ok}, max_mu/n={mc_stats['max_mu_over_n']:.6f}, "
        f"min_fold2_all={mc_stats['min_deg2_folding_drop_all']:.6f}, "
        f"fold2_all={int(mc_stats['n_deg2_foldings_tested'])}, fold2_a2={int(mc_stats['n_deg2_foldings_a2_tested'])}"
    )
    print(
        f"  Counterexample G_2 (32v, 90e, deg>=3, dom-free): FGK pub delta_mu={g2_soda_pub['delta_mu']:+.6f}, "
        f"F5 round6 delta_mu={g2_f5_r6['delta_mu']:+.6f}"
    )

    return {
        "exact_opt_audit": asdict(audit_opt),
        "round6_cert_audit": asdict(audit_r6),
        "monte_carlo_1000_graphs": {"passed": bool(mc_ok), "stats": mc_stats},
        "counterexample_g1": {"unrepaired_w2_zero": g1_unrepaired, "repaired_w2_half_eps": g1_repaired},
        "counterexample_g2": {"fgk_soda06_published": g2_soda_pub, "f5_round6": g2_f5_r6},
    }


def _summarize_runs(runs: List[Dict[str, Any]], target_base: float, tol: float = 1e-5) -> Dict[str, Any]:
    bases = np.array([r["base"] for r in runs], dtype=float)
    evals = np.array([r["evaluations"] for r in runs], dtype=float)
    times = np.array([r["wall_time_sec"] for r in runs], dtype=float)
    finite = bases[np.isfinite(bases) & (bases < 1.5)]
    hits = int(np.sum(bases <= target_base + tol))
    return {
        "n_runs": len(runs),
        "n_feasible": int(len(finite)),
        "success_within_1e5": hits,
        "success_rate": float(hits / len(runs)),
        "min_base": float(np.min(finite)) if len(finite) else float("inf"),
        "median_base": float(np.median(finite)) if len(finite) else float("inf"),
        "mean_base": float(np.mean(finite)) if len(finite) else float("inf"),
        "std_base": float(np.std(finite)) if len(finite) else float("inf"),
        "max_base": float(np.max(finite)) if len(finite) else float("inf"),
        "mean_evals": float(np.mean(evals)),
        "mean_wall_time_sec": float(np.mean(times)),
        "bases": [float(b) for b in bases],
    }


def run_stability_benchmarks(opt_results: Dict[str, Any], n_seeds: int = 25) -> Dict[str, Any]:
    print(f"\n=== [5/5] Running {n_seeds}-Seed Multi-Start Stability Benchmarks Across 4 Optimizers ===")
    rng = np.random.default_rng(202604)

    # Generate 25 diverse strictly feasible random starting points in F1 (D=7 concave)
    an_f1 = FGKSoda2006DegreeAnalyzer(D=7, refined=True, require_concave=True)
    nontrivial_rows = np.linalg.norm(an_f1.L_mat, axis=1) > 1e-12
    f1_starts: List[np.ndarray] = []
    while len(f1_starts) < n_seeds:
        w3 = float(rng.uniform(0.505, 0.65))
        w4 = float(rng.uniform(max(w3 + 0.05, 0.70), min(2 * w3 - 0.01, 0.90)))
        w5 = float(rng.uniform(w4 + 0.02, min(w4 + (w4 - w3), 0.97)))
        w6 = float(rng.uniform(w5 + 0.01, min(w5 + (w5 - w4), 0.999)))
        cand = np.array([w3, w4, w5, w6])
        slacks = an_f1.L_mat @ cand - an_f1.L_rhs
        if np.all(slacks >= -1e-12) and np.all(slacks[nontrivial_rows] >= 1e-6):
            f1_starts.append(cand)

    f1_bounds = [(0.50, 0.80), (0.65, 0.95), (0.75, 0.995), (0.85, 1.0)]
    target_f1 = float(opt_results["SODA06_Thm4.2_F1_D7_concave"]["base"])

    f1_runs: Dict[str, List[Dict[str, Any]]] = {
        "quasiconvex_ellipsoid": [],
        "pattern_search": [],
        "nelder_mead": [],
        "differential_evolution": [],
    }
    ellipsoid_f1_trace: List[float] = []

    for seed, x0 in enumerate(f1_starts):
        # 1. Quasiconvex Ellipsoid (sets the per-seed matched wall-clock budget)
        r_el = quasiconvex_ellipsoid(
            an_f1.eval_epigraph_and_grad, x0, lo_base=1.215, hi_base=1.225, bisect_steps=32,
            max_ellipsoid_iters=1400, init_radius=0.25,
        )
        b_el, _ = an_f1.eval_max_base_exact(r_el.best_x)
        budget_f1 = r_el.wall_time_sec
        f1_runs["quasiconvex_ellipsoid"].append({
            "seed": seed, "base": float(b_el), "evaluations": r_el.evaluations, "wall_time_sec": r_el.wall_time_sec
        })
        if seed == 0:
            ellipsoid_f1_trace = [float(v) for v in r_el.history]

        # 2. Adaptive Pattern Search (matched wall-clock budget, multi-restart if stalled)
        r_ps = pattern_search(
            an_f1.eval_max_base_exact, x0, f1_bounds, init_step=0.025, min_step=1e-6,
            n_random_dirs=16, seed=seed, time_budget_sec=budget_f1,
        )
        f1_runs["pattern_search"].append({
            "seed": seed, "base": float(r_ps.best_base), "evaluations": r_ps.evaluations, "wall_time_sec": r_ps.wall_time_sec
        })

        # 3. Nelder-Mead Simplex (matched wall-clock budget, multi-restart if stalled)
        r_nm = nelder_mead(
            an_f1.eval_max_base_exact, x0, f1_bounds, init_scale=0.018, max_iters=600,
            tol=1e-10, seed=seed, time_budget_sec=budget_f1,
        )
        f1_runs["nelder_mead"].append({
            "seed": seed, "base": float(r_nm.best_base), "evaluations": r_nm.evaluations, "wall_time_sec": r_nm.wall_time_sec
        })

        # 4. Differential Evolution (matched wall-clock budget, monotone degree-weight init)
        r_de = differential_evolution(
            an_f1.eval_max_base_exact, f1_bounds, pop_size=24, generations=10000, seed=100 + seed,
            seed_population=[x0], sort_prefix_dims=4, time_budget_sec=budget_f1,
        )
        f1_runs["differential_evolution"].append({
            "seed": seed, "base": float(r_de.best_base), "evaluations": r_de.evaluations, "wall_time_sec": r_de.wall_time_sec
        })

    f1_summary = {m: _summarize_runs(runs, target_f1, tol=1e-5) for m, runs in f1_runs.items()}
    for m, s in f1_summary.items():
        print(f"  F1 {m:22s}: min={s['min_base']:.8f}, med={s['median_base']:.8f}, max={s['max_base']:.8f}, hit@1e-5={s['success_within_1e5']}/{n_seeds}, evals={s['mean_evals']:.0f}, t={s['mean_wall_time_sec']:.2f}s")

    # Now 25-seed matched-budget stability on F5 ({3,4}-edge-weighted, 5D sharp KKT cone!)
    an_f5 = FGKSoda2006Edge34Analyzer()
    target_f5 = float(opt_results["SODA06_Thm4.2_F5_E34_opt"]["base"])
    barrier_f1 = target_f1
    f5_bounds = [(0.50, 0.70), (0.70, 0.90), (0.85, 0.98), (0.94, 1.0), (0.0, 0.005)]
    f5_starts = [np.append(x0, float(rng.uniform(0.0, 0.0015))) for x0 in f1_starts]

    f5_runs: Dict[str, List[Dict[str, Any]]] = {
        "quasiconvex_ellipsoid": [],
        "pattern_search": [],
        "nelder_mead": [],
        "differential_evolution": [],
    }
    for seed, x0 in enumerate(f5_starts):
        r_el = quasiconvex_ellipsoid(
            an_f5.eval_epigraph_and_grad, x0, lo_base=1.218, hi_base=1.224, bisect_steps=36,
            max_ellipsoid_iters=2500, init_radius=0.20,
        )
        rep_el = an_f5.evaluate_full(r_el.best_x, top_k=1)
        budget_f5 = r_el.wall_time_sec
        f5_runs["quasiconvex_ellipsoid"].append({
            "seed": seed, "base": float(rep_el.max_base), "eps": float(r_el.best_x[4]),
            "beat_f1_barrier": bool(rep_el.max_base < barrier_f1 - 1e-6),
            "evaluations": r_el.evaluations, "wall_time_sec": r_el.wall_time_sec,
        })

        r_ps = pattern_search(
            an_f5.eval_max_base_fast, x0, f5_bounds, init_step=0.015, min_step=1e-7,
            n_random_dirs=20, seed=seed, time_budget_sec=budget_f5,
        )
        f5_runs["pattern_search"].append({
            "seed": seed, "base": float(r_ps.best_base), "eps": float(r_ps.best_x[4]),
            "beat_f1_barrier": bool(r_ps.best_base < barrier_f1 - 1e-6),
            "evaluations": r_ps.evaluations, "wall_time_sec": r_ps.wall_time_sec,
        })

        r_nm = nelder_mead(
            an_f5.eval_max_base_fast, x0, f5_bounds, init_scale=0.012, max_iters=800,
            tol=1e-10, seed=seed, time_budget_sec=budget_f5,
        )
        f5_runs["nelder_mead"].append({
            "seed": seed, "base": float(r_nm.best_base), "eps": float(r_nm.best_x[4]),
            "beat_f1_barrier": bool(r_nm.best_base < barrier_f1 - 1e-6),
            "evaluations": r_nm.evaluations, "wall_time_sec": r_nm.wall_time_sec,
        })

        r_de = differential_evolution(
            an_f5.eval_max_base_fast, f5_bounds, pop_size=24, generations=10000, seed=200 + seed,
            seed_population=[x0], sort_prefix_dims=4, time_budget_sec=budget_f5,
        )
        f5_runs["differential_evolution"].append({
            "seed": seed, "base": float(r_de.best_base), "eps": float(r_de.best_x[4]),
            "beat_f1_barrier": bool(r_de.best_base < barrier_f1 - 1e-6),
            "evaluations": r_de.evaluations, "wall_time_sec": r_de.wall_time_sec,
        })

    f5_summary = {}
    for m, runs in f5_runs.items():
        s = _summarize_runs(runs, target_f5, tol=2e-6)
        s["beat_f1_barrier_count"] = int(sum(1 for r in runs if r["beat_f1_barrier"]))
        s["beat_f1_barrier_rate"] = float(s["beat_f1_barrier_count"] / len(runs))
        f5_summary[m] = s
        print(f"  F5 {m:22s}: min={s['min_base']:.8f}, med={s['median_base']:.8f}, beat_F1={s['beat_f1_barrier_count']}/{n_seeds}, hit@2e-6={s['success_within_1e5']}/{n_seeds}, evals={s['mean_evals']:.0f}, t={s['mean_wall_time_sec']:.2f}s")

    return {
        "n_seeds": n_seeds,
        "f1_target_base": target_f1,
        "f5_target_base": target_f5,
        "f1_summary": f1_summary,
        "f5_summary": f5_summary,
        "ellipsoid_f1_convergence_history": ellipsoid_f1_trace,
    }


def main() -> int:
    t0 = time.perf_counter()
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    only_stability = "--only-stability" in sys.argv

    if only_stability and (res_dir / "optimization_results.json").exists():
        opt_results = json.loads((res_dir / "optimization_results.json").read_text(encoding="utf-8"))
        stability = run_stability_benchmarks(opt_results, n_seeds=25)
        (res_dir / "stability_results.json").write_text(json.dumps(stability, indent=2), encoding="utf-8")
        dt = time.perf_counter() - t0
        print(f"\nStability benchmark suite completed cleanly in {dt:.1f}s.")
        return 0

    opt_results = run_family_optimizations()
    (res_dir / "optimization_results.json").write_text(json.dumps(opt_results, indent=2), encoding="utf-8")

    eps_results = run_eps_landscape(opt_results)
    (res_dir / "eps_landscape.json").write_text(json.dumps(eps_results, indent=2), encoding="utf-8")

    certs = run_certificates(opt_results)
    (res_dir / "certificates.json").write_text(json.dumps(certs, indent=2), encoding="utf-8")

    soundness = run_soundness_audits(opt_results)
    (res_dir / "soundness_audit.json").write_text(json.dumps(soundness, indent=2), encoding="utf-8")

    stability = run_stability_benchmarks(opt_results, n_seeds=25)
    (res_dir / "stability_results.json").write_text(json.dumps(stability, indent=2), encoding="utf-8")

    dt = time.perf_counter() - t0
    print(f"\nAll 5 experimental suites completed cleanly in {dt:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
