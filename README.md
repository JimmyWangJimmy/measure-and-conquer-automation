# Automating Measure & Conquer: Certified Optimality Barriers and Strict Edge-Weighted Separation on Maximum Independent Set

**Author:** Jiaming Wang (`JimmyWangJimmy@outlook.com`)  
**Repository:** https://github.com/JimmyWangJimmy/measure-and-conquer-automation

Reproducible code, experimental datasets, KKT/Farkas optimality certificates, independent soundness audits, and arXiv LaTeX sources accompanying our paper on automating **Measure & Conquer (M&C) measure-function discovery and certification** on the fixed Maximum Independent Set (MIS) branching algorithms of **Fomin, Grandoni, and Kratsch (SODA 2006; JACM 2009)**.

## Key Scientific Findings

1. **Exact Anchor Reproduction (4/4 Published FGK Benchmarks)**:
   - FGK SODA 2006 Thm. 4.1: published $\le 2^{0.298n}$ $\to$ exact $2^{0.29784057n}$ ($\tau = 1.22930301$).
   - FGK SODA 2006 Thm. 4.2: published $\le 2^{0.288n}$ $\to$ exact $2^{0.28719543n}$ ($\tau = 1.22026580$).
   - FGK JACM 2009 Thm. 4: published $\le 2^{0.295n}$ $\to$ exact $2^{0.29401328n}$ ($\tau = 1.22604615$).
   - FGK JACM 2009 Thm. 5: published $\le 2^{0.287n}$ $\to$ exact $2^{0.28604137n}$ ($\tau = 1.21929006$).
2. **Certified Global Optimality Barrier Across All Degree-Only Measures $\mathcal{M}_{\mathrm{deg}}(\infty)$**:
   - On FGK SODA 2006 Thm. 4.2, relaxing concavity ($\mathcal{F}_2$), extending the cutoff degree ($D=8$, 70,147 recurrences, $\mathcal{F}_3$), and allowing $w_1, w_2 \ge 0$ ($\mathcal{F}_4$) all collapse to the unique KKT-certified global optimum
     $$\tau^*_{\mathrm{deg}} = 1.2202038557 \quad (O^*(2^{0.28712219n})), \qquad \tau_{\mathrm{LB}} = 1.2202038557, \quad \|\sum_j \lambda_j \nabla g_j\|_\infty = 3.09\times 10^{-17}.$$
   - On FGK JACM 2009 Thm. 5, the exact KKT-certified degree-only barrier is $\tau^*_{\mathrm{JACM}} = 1.2192873136$ ($O^*(2^{0.28603812n})$, residual $6.61\times 10^{-17}$).
3. **Strict Separation Beyond $\mathcal{M}_{\mathrm{deg}}(\infty)$ via 1-Parameter $\{3,4\}$-Edge-Weighted Measure ($\mathcal{F}_5^{\{3,4\}}$, $w_2 = \varepsilon/2$)**:
   - Adding a single nonnegative weight $\varepsilon$ on edges with endpoint degrees $\{3,4\}$ paired with $w_2 = \varepsilon/2$ (eliminating the adjacent degree-2 folding violation on $a=2, b\in\{3,4\}$) yields on FGK SODA 2006 Thm. 4.2:
     $$\tau^*_{\{3,4\}} = 1.2201943835 \quad (O^*(2^{0.28711100n})), \qquad \varepsilon^* = 0.00042563,\quad w_2^* = 0.00021282,$$
     and a clean 6-decimal human-verifiable witness $(w_3,w_4,w_5,w_6,\varepsilon)=(0.512503, 0.777327, 0.922742, 0.984098, 0.000426)$ ($w_2 = 0.000213$) achieving $\tau = 1.2201946651$, passing all 117 scalar soundness inequalities (14 audit categories), the explicit 24-vertex degree-2 chain test $G_1$, and a 1,000-graph sparse+dense stress test (1,535 degree-2 foldings, including 566 adjacent degree-2 pairs), strictly beating both FGK's published weights ($\Delta\tau = -7.14\times 10^{-5}$) and the entire degree-only space $\mathcal{M}_{\mathrm{deg}}(\infty)$ ($\Delta\tau = -9.47\times 10^{-6}$).
4. **Structural Regime Contrast (Exact Negative Result on FGK JACM 2009 Thm. 5)**:
   - On FGK JACM 2009 Thm. 5, the first-order KKT directional derivative in $+\varepsilon$ is $+0.226632 > 0$ (vs. $-0.051689 < 0$ on SODA 2006 with $w_2=\varepsilon/2$), globally certifying $\varepsilon^* = 0$ on JACM 2009 due to the change from degree-$\le 4$ folding to degree-2-only folding.
5. **Multi-Start Stability Across 4 Optimizers (25 Random Seeds)**:
   - On the sharp 6-facet KKT cone of $\mathcal{F}_5^{\{3,4\}}$, Quasiconvex Epigraph Bisection + Symmetrized Ellipsoid hits the global optimum on **25/25 (100%)** seeds, whereas Pattern Search (3/25 beat barrier, 3/25 hit), Nelder–Mead (1/25 beat barrier, 0/25 hit), and Differential Evolution (1/25 beat barrier, 0/25 hit) stall at non-smooth KKT ridges.

## Repository Structure

```text
.
├── src/
│   ├── branching.py          # Exact branching numbers tau(a, b), compositions, partitions
│   ├── fgk_soda2006.py       # FGK SODA 2006 analyzers (Thm 4.1, Thm 4.2, F1-F4, and F5 {3,4}-edge)
│   ├── fgk_jacm2009.py       # FGK JACM 2009 analyzers (Thm 4, Thm 5, F1-F4, and F5 active cone)
│   ├── optimizers.py         # Quasiconvex ellipsoid, pattern search, Nelder-Mead, differential evolution
│   ├── certificates.py       # KKT / Farkas dual multiplier solver & rigorous lower bound tau_LB
│   └── soundness.py          # Independent adversarial soundness auditor & 1,000-graph Monte Carlo test
├── scripts/
│   ├── verify_anchors.py     # Self-check reproducing all 4 published FGK benchmarks
│   ├── run_experiments.py    # Full optimization, eps-landscape, KKT certification, audit & stability suite
│   ├── generate_figures_tables.py  # Publication PDF figures & numeric summary tables
│   └── reproduce_all.py      # One-command full reproduction pipeline
├── tests/
│   └── test_regression.py    # Unit & regression test suite (unittest)
├── results/                  # Reproducible JSON datasets, logs, summary tables, and PDF figures
├── paper/                    # arXiv-ready LaTeX source (main.tex, references.bib, figures/, main.pdf)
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
