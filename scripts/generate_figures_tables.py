#!/usr/bin/env python3
"""Generate all publication-grade PDF figures and LaTeX summary tables directly
from results/*.json so that every chart and number in the paper is 100% reproducible.

Outputs:
  - results/figures/fig1_family_comparison.pdf  (copied to paper/figures/)
  - results/figures/fig2_eps_landscape.pdf      (copied to paper/figures/)
  - results/figures/fig3_stability_convergence.pdf (copied to paper/figures/)
  - results/tables_summary.txt
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
FIG_DIR = RES_DIR / "figures"
PAPER_FIG_DIR = ROOT / "paper" / "figures"


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 300,
    })


def make_fig1(opt: dict, certs: dict) -> None:
    """Figure 1: Published FGK SODA 2006 vs Automated Optima across F1..F5 + KKT Barrier."""
    fig, ax = plt.subplots(figsize=(6.8, 3.3))

    labels = [
        "FGK SODA '06\nPublished",
        r"$\mathcal{F}_1$ ($D{=}7$," + "\nconcave)",
        r"$\mathcal{F}_2$ ($D{=}7$," + "\nfree mono.)",
        r"$\mathcal{F}_3$ ($D{=}8$," + "\nextended)",
        r"$\mathcal{F}_4$ ($w_1,w_2$" + "\n" + r"$\geq 0$)",
        r"$\mathcal{F}_5^{\{3,4\}}$" + "\n(6-dec cert.)",
        r"$\mathcal{F}_5^{\{3,4\}}$" + "\n(exact opt.)",
    ]
    keys = [
        "SODA06_Thm4.2_published",
        "SODA06_Thm4.2_F1_D7_concave",
        "SODA06_Thm4.2_F2_D7_nonconcave",
        "SODA06_Thm4.2_F3_D8_extended",
        "SODA06_Thm4.2_F4_D7_allow_w12",
        "SODA06_Thm4.2_F5_E34_round6",
        "SODA06_Thm4.2_F5_E34_opt",
    ]
    bases = [float(opt[k]["base"]) for k in keys]
    barrier = float(certs["SODA06_Thm4.2_F1"]["certified_lower_bound_base"])

    # Plot offset relative to 1.220000 in units of 1e-4 for crisp visual separation
    ref = 1.2200
    deltas = [(b - ref) * 1e4 for b in bases]
    bar_barrier = (barrier - ref) * 1e4

    colors = [
        "#6c757d",  # published
        "#2b5c8f", "#3d72a8", "#4f88c1", "#659ad1",  # F1..F4 degree-only
        "#1b9e77", "#0d7a59",  # F5 edge-weighted
    ]
    x = np.arange(len(labels))
    bars = ax.bar(x, deltas, width=0.64, color=colors, edgecolor="#222222", linewidth=0.6, zorder=3)

    ax.axhline(
        bar_barrier, color="#c0392b", linestyle="--", linewidth=1.35, zorder=4,
        label=rf"Interval-Certified Barrier $\tau_{{\mathrm{{LB}}}}(\mathcal{{M}}_{{\mathrm{{deg}}}}) = {barrier:.8f}$",
    )

    for xi, b, d in zip(x, bases, deltas):
        if xi >= 5:
            # Place F5 labels cleanly inside the top of each green bar so the dashed barrier line never crosses text
            ax.text(xi, d - 0.08, f"{b:.6f}", ha="center", va="top", fontsize=6.6, fontweight="bold", color="white", zorder=5)
        else:
            ax.text(xi, d + 0.06, f"{b:.6f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#111111", zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(r"Branching Base $(\tau - 1.2200) \times 10^{4}$")
    ax.set_ylim(1.55, 3.15)
    ax.set_title("FGK SODA 2006 (Thm. 4.2, Recurrence Model): Degree-Only vs. Edge-Weighted", fontsize=9.4)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95)

    # Annotate strict gap dynamically above the green bars
    gap_e6 = (bases[-1] - barrier) * 1e6
    ax.annotate(
        r"Below $\mathcal{M}_{\mathrm{deg}}$ barrier" + "\n" + rf"(${gap_e6:.2f}\times 10^{{-6}}$)",
        xy=(6, deltas[-1] + 0.03), xytext=(4.12, 2.46),
        arrowprops=dict(arrowstyle="->", color="#0d7a59", lw=1.15, connectionstyle="arc3,rad=-0.15"),
        fontsize=7.7, color="#0d7a59", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#eefaf4", ec="#0d7a59", lw=0.7),
    )

    fig.tight_layout()
    out_path = FIG_DIR / "fig1_family_comparison.pdf"
    fig.savefig(out_path)
    plt.close(fig)


def make_fig2(eps_data: dict, certs: dict) -> None:
    """Figure 2: Two-panel tau*(eps) landscape contrasting SODA 2006 (eps* > 0) vs JACM 2009 (eps* = 0)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=False)

    s_curve = eps_data["soda06_thm42_curve"]
    j_curve = eps_data["jacm09_thm5_curve"]

    eps_s = np.array([p["eps"] for p in s_curve]) * 1e4  # in units of 1e-4
    tau_s = np.array([p["base"] for p in s_curve])
    eps_j = np.array([p["eps"] for p in j_curve]) * 1e4
    tau_j = np.array([p["base"] for p in j_curve])

    s_bar = float(certs["SODA06_Thm4.2_F1"]["certified_lower_bound_base"])
    j_bar = float(certs["JACM09_Thm5_F1"]["certified_lower_bound_base"])
    s_dg = float(certs["SODA06_Thm4.2_F1"]["dual_directional_dg_deps_at_0"])
    j_dg = float(certs["JACM09_Thm5_F1"]["dual_directional_dg_deps_at_0"])

    # Panel A: SODA 2006 Theorem 4.2
    ax1.plot(eps_s, (tau_s - 1.2200) * 1e4, "-o", color="#0d7a59", markersize=3.4, linewidth=1.6, label=r"Optimal $\tau^*(\varepsilon)$")
    ax1.axhline((s_bar - 1.2200) * 1e4, color="#c0392b", linestyle="--", linewidth=1.1, label=r"Degree-only barrier ($\varepsilon=0$)")
    min_i = int(np.argmin(tau_s))
    ax1.scatter([eps_s[min_i]], [(tau_s[min_i] - 1.2200) * 1e4], color="#d95f02", s=48, zorder=5,
                label=rf"Global opt. $\varepsilon^*={eps_s[min_i]*1e-4:.6f}$")
    ax1.fill_between(
        eps_s, (tau_s - 1.2200) * 1e4, (s_bar - 1.2200) * 1e4,
        where=(tau_s < s_bar), color="#1b9e77", alpha=0.18,
    )
    ax1.set_title(r"(a) FGK SODA 2006 (Thm. 4.2): $\varepsilon^* > 0$", fontsize=9.6)
    ax1.set_xlabel(r"Edge weight $\varepsilon \times 10^{4}$")
    ax1.set_ylabel(r"$(\tau^*(\varepsilon) - 1.2200) \times 10^{4}$")
    ax1.set_ylim(1.88, 2.52)
    ax1.text(
        0.04, 0.91,
        rf"KKT slope $\sum \lambda_j \partial_\varepsilon g_j = {s_dg:+.4f} < 0$",
        transform=ax1.transAxes, fontsize=7.4, color="#0d7a59",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#0d7a59", alpha=0.95),
    )
    ax1.legend(loc="upper left", bbox_to_anchor=(0.02, 0.84), fontsize=7.2, frameon=True)

    # Panel B: JACM 2009 Theorem 5
    ax2.plot(eps_j, (tau_j - 1.2190) * 1e4, "-s", color="#2b5c8f", markersize=3.2, linewidth=1.6, label=r"Optimal $\tau^*(\varepsilon)$")
    ax2.axhline((j_bar - 1.2190) * 1e4, color="#c0392b", linestyle="--", linewidth=1.1, label=r"Degree-only barrier ($\varepsilon=0$)")
    ax2.scatter([eps_j[0]], [(tau_j[0] - 1.2190) * 1e4], color="#d95f02", s=48, zorder=5, label=r"Global opt. $\varepsilon^* = 0$")
    ax2.set_title(r"(b) FGK JACM 2009 (Thm. 5): $\varepsilon^* = 0$", fontsize=9.6)
    ax2.set_xlabel(r"Edge weight $\varepsilon \times 10^{4}$")
    ax2.set_ylabel(r"$(\tau^*(\varepsilon) - 1.2190) \times 10^{4}$")
    ax2.text(
        0.04, 0.92,
        rf"KKT slope $\sum \lambda_j \partial_\varepsilon g_j = {j_dg:+.4f} > 0$",
        transform=ax2.transAxes, fontsize=7.6, color="#c0392b",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#c0392b", alpha=0.9),
    )
    ax2.legend(loc="lower right", fontsize=7.4, frameon=True)

    fig.tight_layout()
    out_path = FIG_DIR / "fig2_eps_landscape.pdf"
    fig.savefig(out_path)
    plt.close(fig)


def make_fig3(stab: dict, opt: dict) -> None:
    """Figure 3: Multi-start stability across 4 optimizers (25 seeds each) + Ellipsoid convergence."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.05))

    methods = ["quasiconvex_ellipsoid", "pattern_search", "nelder_mead", "differential_evolution"]
    short_names = ["Quasiconvex\nEllipsoid", "Pattern\nSearch", "Nelder-\nMead", "Differential\nEvolution"]
    colors = ["#0d7a59", "#3d72a8", "#d95f02", "#7570b3"]

    # Panel A: 25-seed excess over F5 global optimum (log scale)
    target_f5 = float(stab["f5_target_base"])
    barrier_f1 = float(stab["f1_target_base"])
    rng = np.random.default_rng(7)

    for idx, (m, col) in enumerate(zip(methods, colors)):
        bases = np.array(stab["f5_summary"][m]["bases"], dtype=float)
        excess = np.maximum(bases - target_f5, 1e-10)
        jitter = rng.uniform(-0.16, 0.16, size=len(excess))
        ax1.scatter(np.full_like(excess, idx) + jitter, excess, color=col, alpha=0.72, s=18, edgecolors="none", zorder=3)
        med = float(np.median(excess))
        ax1.hlines(med, idx - 0.28, idx + 0.28, colors="#111111", linewidths=1.8, zorder=4)

    gap_bar = barrier_f1 - target_f5
    ax1.axhline(gap_bar, color="#c0392b", linestyle="--", linewidth=1.15, zorder=2, label=r"Degree-only barrier $\tau^*_{\mathrm{deg}} - \tau^*_{\{3,4\}}$")
    ax1.set_yscale("log")
    ax1.set_ylim(3e-11, 5e-2)
    ax1.set_xticks(range(len(methods)))
    ax1.set_xticklabels(short_names, fontsize=8.0)
    ax1.set_ylabel(r"Suboptimality Gap $\tau - \tau^*_{\{3,4\}}$ (log)")
    ax1.set_title(r"(a) 25-Seed Equal-Budget Stability on $\mathcal{F}_5^{\{3,4\}}$")
    ax1.legend(loc="upper right", fontsize=7.2, frameon=True)

    # Panel B: Epigraph bisection convergence on F1 and F5
    hist_f1 = np.array(stab["ellipsoid_f1_convergence_history"], dtype=float)
    hist_f5 = np.array(opt["SODA06_Thm4.2_F5_E34_opt"]["ellipsoid_history"], dtype=float)
    t_f1 = float(stab["f1_target_base"])
    t_f5 = float(stab["f5_target_base"])

    ax2.semilogy(
        np.arange(1, len(hist_f1) + 1), np.maximum(hist_f1 - t_f1, 1e-12),
        "-o", markersize=2.6, linewidth=1.4, color="#2b5c8f", label=r"$\mathcal{F}_1$ ($D=7$, 4D)",
    )
    ax2.semilogy(
        np.arange(1, len(hist_f5) + 1), np.maximum(hist_f5 - t_f5, 1e-12),
        "-s", markersize=2.6, linewidth=1.4, color="#0d7a59", label=r"$\mathcal{F}_5^{\{3,4\}}$ (5D)",
    )
    ax2.set_xlabel("Epigraph Bisection Iteration")
    ax2.set_ylabel(r"Upper-Bound Gap $\tau^{(k)} - \tau^*$ (log)")
    ax2.set_title("(b) Quasiconvex Ellipsoid Convergence", fontsize=9.6)
    ax2.set_ylim(1e-12, 2e-2)
    ax2.legend(loc="upper right", fontsize=7.8, frameon=True)

    fig.tight_layout()
    out_path = FIG_DIR / "fig3_stability_convergence.pdf"
    fig.savefig(out_path)
    plt.close(fig)


def write_summary_tables(opt: dict, certs: dict, stab: dict, audit: dict) -> None:
    lines = ["=== Reproducible Paper Numbers Summary ==="]
    for k in [
        "SODA06_Thm4.1_published", "SODA06_Thm4.1_F1_opt",
        "SODA06_Thm4.2_published", "SODA06_Thm4.2_F1_D7_concave",
        "SODA06_Thm4.2_F2_D7_nonconcave", "SODA06_Thm4.2_F3_D8_extended",
        "SODA06_Thm4.2_F4_D7_allow_w12", "SODA06_Thm4.2_F5_eps0_ablation",
        "SODA06_Thm4.2_F5_E34_round6", "SODA06_Thm4.2_F5_E34_opt",
        "JACM09_Thm4_published", "JACM09_Thm4_F1_opt",
        "JACM09_Thm5_published", "JACM09_Thm5_F1_D7_concave",
        "JACM09_Thm5_F2_D7_nonconcave", "JACM09_Thm5_F3_D8_extended",
        "JACM09_Thm5_F4_D7_allow_w12", "JACM09_Thm5_F5_E34_opt",
    ]:
        if k not in opt:
            continue
        rec = opt[k]
        lines.append(f"{k:34s} | base={rec['base']:.10f} | exp={rec['exponent']:.8f} | w={[round(v, 6) for v in rec['weights']]}")
    lines.append("")
    for ck, cv in certs.items():
        dg = cv.get("dual_directional_dg_deps_at_0", None)
        dg_str = f" | dg/deps={dg:+.6f}" if dg is not None else ""
        L_lo = cv.get("interval_L_lo", "")[:18]
        rat = cv.get("certified_lower_bound_rational", "")
        stat_hi = cv.get("interval_stat_l1_hi", "")[:14]
        lines.append(
            f"CERT {ck:20s} | tau_LB={cv['certified_lower_bound_base']:.10f} ({rat}) | L_lo={L_lo} | stat_l1_hi={stat_hi} | valid={cv['valid']}{dg_str}"
        )
    lines.append("")
    for fam in ("f1_summary", "f5_summary"):
        lines.append(f"STABILITY {fam}:")
        for m, s in stab[fam].items():
            extra = f" | beat_F1={s['beat_f1_barrier_count']}/25" if "beat_f1_barrier_count" in s else ""
            lines.append(
                f"  {m:22s} | min={s['min_base']:.8f} | med={s['median_base']:.8f} | max={s['max_base']:.8f} | "
                f"hit={s['success_within_1e5']}/25{extra} | evals={s['mean_evals']:.0f} | t={s['mean_wall_time_sec']:.2f}s"
            )
    lines.append(
        f"\nAUDIT round6 passed={audit['round6_cert_audit']['passed']} scalars={audit['round6_cert_audit']['total_scalar_inequalities']} min_slack={audit['round6_cert_audit']['min_slack']:.6f}"
    )
    lines.append(f"MONTE_CARLO passed={audit['monte_carlo_1000_graphs']['passed']} stats={audit['monte_carlo_1000_graphs']['stats']}")
    if "counterexample_g2" in audit:
        lines.append(f"COUNTEREXAMPLE_G2 {audit['counterexample_g2']}")
    (RES_DIR / "tables_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)

    opt = json.loads((RES_DIR / "optimization_results.json").read_text(encoding="utf-8"))
    eps_data = json.loads((RES_DIR / "eps_landscape.json").read_text(encoding="utf-8"))
    certs = json.loads((RES_DIR / "certificates.json").read_text(encoding="utf-8"))
    stab = json.loads((RES_DIR / "stability_results.json").read_text(encoding="utf-8"))
    audit = json.loads((RES_DIR / "soundness_audit.json").read_text(encoding="utf-8"))

    _setup_style()
    make_fig1(opt, certs)
    make_fig2(eps_data, certs)
    make_fig3(stab, opt)
    write_summary_tables(opt, certs, stab, audit)

    for pdf in FIG_DIR.glob("*.pdf"):
        shutil.copy2(pdf, PAPER_FIG_DIR / pdf.name)

    print("Generated 3 publication-grade PDF figures in results/figures/ and paper/figures/, plus results/tables_summary.txt.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
