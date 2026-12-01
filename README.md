# Automated Measure Optimization, Interval-Certified Dual Bounds, and Edge-Weighted Separation in Measure & Conquer

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24720253.svg)](https://doi.org/10.5281/zenodo.24720253)

**Author:** Jiaming Wang, Tsinghua University (`wang-jm25@mails.tsinghua.edu.cn`, `JimmyWangJimmy@outlook.com`)  
**Preprint (Zenodo DOI):** https://doi.org/10.5281/zenodo.24720253  
**Repository:** https://github.com/JimmyWangJimmy/measure-and-conquer-automation

Reproducible code, experimental datasets, rational/interval KKT optimality certificates, explicit counterexamples ($G_1$, $G_2$), independent soundness audits, and arXiv LaTeX sources accompanying our paper on automating **Measure & Conquer (M&C) measure-function optimization and dual certification** on the fixed Maximum Independent Set (MIS) branching algorithms of **Fomin, Grandoni, and Kratsch (SODA 2006; JACM 2009)**.

## Key Findings

1. **Anchor Reproduction (4/4 Published FGK Benchmarks)**:
   - FGK SODA 2006 Thm. 4.1: published $\le 2^{0.298n}$ $\to$ exact $2^{0.29784057n}$ ($\tau = 1.22930301$).
   - FGK SODA 2006 Thm. 4.2: published $\le 2^{0.288n}$ $\to$ exact $2^{0.28719543n}$ ($\tau = 1.22026580$).
   - FGK JACM 2009 Thm. 4: published $\le 2^{0.295n}$ $\to$ exact $2^{0.29401328n}$ ($\tau = 1.22604615$).
   - FGK JACM 2009 Thm. 5: published $\le 2^{0.287n}$ $\to$ exact $2^{0.28604137n}$ ($\tau = 1.21929006$).
2. **Interval-Certified Dual Barriers Within FGK's Fixed Degree-Only Recurrence Systems ($\mathcal{M}_{\mathrm{deg}}$)**:
   - Using exact rational simplex multipliers $p_j / 10^9$ ($\sum p_j = 10^9$) and 50-digit outward-rounded `Decimal` interval arithmetic (`src/certificates.py`), we certify:
     - **FGK SODA 2006 Thm. 4.2:** $\tau_{\mathrm{LB}} = 24404077/20000000 = 1.22020385$ ($L^{\mathrm{lo}} = 1.00000001087 > 1$), matching $\tau^*_{\mathrm{deg}} = 1.2202038557$ ($O^*(2^{0.28712219n})$) across $\mathcal{F}_1$–$\mathcal{F}_4$ (relaxing concavity, extending saturation to $D=8$ with 70,147 recurrences, and freeing $w_1, w_2 \ge 0$).
     - **FGK JACM 2009 Thm. 5:** $\tau_{\mathrm{LB}} = 121928731/100000000 = 1.21928731$ ($L^{\mathrm{lo}} = 1.00000000718 > 1$), matching $\tau^*_{\mathrm{JACM}} = 1.2192873136$ ($O^*(2^{0.28603812n})$).
3. **Edge-Weighted Separation Within FGK SODA 2006's Algebraic Recurrence Model ($\mathcal{F}_5^{\{3,4\}}$, $w_2 = \varepsilon/2$) and Explicit Counterexamples**:
   - **Graph-level folding scope ($G_2$):** We construct an explicit 32-vertex, 90-edge, minimum-degree-3, dominance-free graph $G_2$ (`verify_counterexample_g2` in `src/soundness.py`) demonstrating that SODA 2006's degree-3 folding increases $\mu$ by $+1.0447$ even under FGK's own published degree-only weights ($\varepsilon = 0$) due to external $N^2(v)$ degree increases from neighbor duplication.
   - **Unconditional degree-2 folding soundness ($G_1$):** Setting $w_2 = \varepsilon/2$ eliminates the adjacent degree-2 folding violation on the 24-vertex chain $G_1$ (`verify_counterexample_g1`) and passes all 117 scalar soundness inequalities (14 categories) and a 1,000-graph sparse+dense stress test (1,535 degree-2 foldings, including 566 adjacent degree-2 pairs).
   - **Certified recurrence separation & $\varepsilon = 0$ ablation:** Within FGK SODA 2006's algebraic recurrence model, $\mathcal{F}_5^{\{3,4\}}$ yields $\tau^*_{\{3,4\}} = 1.2201943835$ ($O^*(2^{0.28711100n})$, $\varepsilon^* = 0.00042563$, interval-certified $\tau_{\mathrm{LB}} = 61009719/50000000 = 1.22019438$) and a 6-decimal witness $(0.512503, 0.777327, 0.922742, 0.984098, 0.000426)$ ($w_2 = 0.000213$) achieving $1.2201946651$ ($-9.47\times 10^{-6}$ past $\mathcal{M}_{\mathrm{deg}}$). Optimizing over the same 6,419-recurrence case split with $\varepsilon = 0$ recovers $1.2202038557$, isolating 100% of the gain to $\varepsilon > 0$.
4. **Structural Regime Contrast (Global Negative Result on FGK JACM 2009 Thm. 5)**:
   - On FGK JACM 2009 Thm. 5, the dual directional slope is $S_\varepsilon = +0.226632 > 0$ (vs. $-0.051689 < 0$ on SODA 2006), proving $\varepsilon^* = 0$ is globally optimal even under the optimistic setting $w_2 = 0$.
5. **Matched-Budget 25-Seed Optimizer Comparison**:
   - Under matched per-seed wall-clock budgets ($4.49\text{ s}$ on 4D $\mathcal{F}_1$; $0.92\text{ s}$ on 5D $\mathcal{F}_5^{\{3,4\}}$), Quasiconvex Ellipsoid (`25/25`, 34,779 epigraph calls) and Differential Evolution (`25/25`, 13,705 objective evals) both solve the 5D problem reliably, whereas multi-restart Pattern Search (`9/25` within $2\times 10^{-6}$, 15,137 evals) and multi-restart Nelder–Mead (`8/25`, 14,369 evals) stall along the 6-facet non-smooth ridge, with Ellipsoid uniquely supplying active subgradients for interval certification.

## Repository Structure

```text
.
├── src/
│   ├── branching.py          # Branching numbers tau(a, b), compositions, partitions
│   ├── fgk_soda2006.py       # FGK SODA 2006 analyzers (Thm 4.1, Thm 4.2, F1-F4, and F5 {3,4}-edge)
│   ├── fgk_jacm2009.py       # FGK JACM 2009 analyzers (Thm 4, Thm 5, F1-F4, and F5 active cone)
│   ├── optimizers.py         # Quasiconvex ellipsoid, multi-restart pattern search & Nelder-Mead, DE
│   ├── certificates.py       # Exact rational + 50-digit outward-rounded interval KKT verifier
│   └── soundness.py          # 117-inequality auditor, counterexamples G1 & G2, 1,000-graph stress test
├── scripts/
│   ├── verify_anchors.py     # Self-check reproducing all 4 published FGK benchmarks
│   ├── run_experiments.py    # Optimization, ablation, eps-landscape, interval KKT, audit & stability suite
│   ├── generate_figures_tables.py  # Publication PDF figures & numeric summary tables
│   └── reproduce_all.py      # One-command full reproduction pipeline
├── tests/
│   └── test_regression.py    # Unit & regression test suite (10 tests, unittest)
├── results/                  # Reproducible JSON datasets, logs, summary tables, and PDF figures
├── paper/                    # arXiv-ready LaTeX source (main.tex, main.bbl, references.bib, figures/, main.pdf)
├── requirements.txt
└── README.md
```

## One-Command Reproduction

```bash
pip install -r requirements.txt
python3 scripts/reproduce_all.py
```

Every number, table, certificate, and figure in `paper/main.tex` is generated directly from `results/*.json` produced by `scripts/reproduce_all.py`.

To compile the LaTeX manuscript (e.g., with `tectonic` or `pdflatex` + `bibtex`):

```bash
cd paper && tectonic main.tex
```

## Citation

```bibtex
@misc{Wang2026MeasureConquer,
  author    = {Jiaming Wang},
  title     = {Automated Measure Optimization, Interval-Certified Dual Bounds, and Edge-Weighted Separation in Measure \& Conquer},
  year      = {2026},
  publisher = {Zenodo},
  version   = {1.0.0},
  doi       = {10.5281/zenodo.24720253},
  url       = {https://doi.org/10.5281/zenodo.24720253}
}
```
