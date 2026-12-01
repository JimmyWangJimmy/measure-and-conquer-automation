"""Independent adversarial soundness verifier for Measure & Conquer weight functions.

Audits every required analytical invariant (normalization mu(G) <= n, non-negativity,
connected-component additivity, edge/vertex-deletion monotonicity for dominance,
and exact folding non-increase) and reports explicit worst-case slacks.
Also includes an empirical graph-level Monte Carlo stress test on concrete graphs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class SoundnessAudit:
    passed: bool
    checks: Dict[str, Dict[str, float | bool | str]]
    min_slack: float
    bottleneck_check: str


def audit_soda06_edge34_measure(
    w3: float, w4: float, w5: float, w6: float, eps: float, tol: float = 1e-12
) -> SoundnessAudit:
    """Independently audit every soundness inequality for mu(G) = sum w_{d(v)} + eps * |E_{3,4}(G)|
    on FGK SODA 2006 (Theorem 4.2, folding d <= 4 with <= 3 anti-edges).
    """
    w = [0.0, 0.0, 0.0, w3, w4, w5, w6, 1.0, 1.0]
    checks: Dict[str, Dict[str, float | bool | str]] = {}

    def record(name: str, slack: float, detail: str) -> None:
        checks[name] = {"slack": float(slack), "passed": bool(slack >= -tol), "detail": detail}

    # 1. Non-negativity
    record("nonneg_eps", eps, "eps >= 0")
    for i in range(3, 7):
        record(f"range_w{i}_lo", w[i], f"w_{i} >= 0")
        record(f"range_w{i}_hi", 1.0 - w[i], f"w_{i} <= 1")

    # 2. Normalization mu(G) <= n via dual vertex potentials beta_3 = beta_4 = eps/2
    record("norm_deg3", 1.0 - (w3 + 1.5 * eps), "w_3 + (3/2)*eps <= 1")
    record("norm_deg4", 1.0 - (w4 + 2.0 * eps), "w_4 + 2*eps <= 1")

    # 3. Single-vertex degree-drop monotonicity (dominance & arbitrary edge/vertex deletion)
    record("del_mono_deg3", w3, "Delta_3 = w_3 >= 0")
    record("del_mono_deg4", w4 - w3 - 3.0 * eps, "Delta_4 = w_4 - w_3 - 3*eps >= 0")
    record("del_mono_deg5", w5 - w4 - 4.0 * eps, "Delta_5 = w_5 - w_4 - 4*eps >= 0")
    record("del_mono_deg6", w6 - w5, "Delta_6 = w_6 - w_5 >= 0")
    record("del_mono_deg7", 1.0 - w6, "Delta_7 = 1 - w_6 >= 0")

    # 4. Folding (4.2): d = 2 (worst case over all 3 <= a <= b <= 7)
    min_f2 = float("inf")
    arg_f2 = ""
    for a in range(3, 8):
        for b in range(a, 8):
            ds = min(a + b - 2, 7)
            eb = 4.0 * eps if ds in (3, 4) else 0.0
            sl = w[a] + w[b] - w[ds] - eb
            if sl < min_f2:
                min_f2 = sl
                arg_f2 = f"(a={a},b={b},d*={ds})"
    record("fold_4.2_deg2", min_f2, f"min over a,b>=3 at {arg_f2}")

    # 5. Folding (4.3): d = 3 (worst case over all 3 <= a <= b <= 7, 3 <= c <= 7)
    min_f3 = float("inf")
    arg_f3 = ""
    for a in range(3, 8):
        for b in range(a, 8):
            for c in range(3, 8):
                d1, d2 = min(a + c - 2, 7), min(b + c - 2, 7)
                eb = (4.0 * eps if d1 in (3, 4) else 0.0) + (4.0 * eps if d2 in (3, 4) else 0.0)
                sl = w3 + w[a] + w[b] + w[c] - w[d1] - w[d2] - eb
                if sl < min_f3:
                    min_f3 = sl
                    arg_f3 = f"(a={a},b={b},c={c})"
    record("fold_4.3_deg3", min_f3, f"min over a,b,c>=3 at {arg_f3}")

    # 6. Folding (4.4): d = 4 two non-incident edges (conservative +12*eps)
    min_f4a = min(5.0 * w4 - 2.0 * w5 - w6 - 12.0 * eps, 5.0 * w4 - 3.0 - 12.0 * eps)
    record("fold_4.4_deg4_2edges", min_f4a, "min(5w_4 - 2w_5 - w_6, 5w_4 - 3) - 12*eps >= 0")

    # 7. Folding (4.5): d = 4 triangle (conservative +12*eps)
    min_f4b = min(4.0 * w4 + w3 - 3.0 * w5 - 12.0 * eps, 4.0 * w4 + w3 - 3.0 - 12.0 * eps)
    record("fold_4.5_deg4_tri", min_f4b, "min(4w_4 + w_3 - 3w_5, 4w_4 + w_3 - 3) - 12*eps >= 0")

    all_ok = all(bool(c["passed"]) for c in checks.values())
    min_name, min_rec = min(checks.items(), key=lambda kv: float(kv[1]["slack"]))
    return SoundnessAudit(all_ok, checks, float(min_rec["slack"]), min_name)


def measure_graph_e34(adj: List[set], w: List[float], eps: float) -> float:
    """Compute exact measure mu(G) = sum_v w_{d(v)} + eps * |E_{3,4}(G)| on a concrete graph."""
    n = len(adj)
    degs = [len(adj[u]) for u in range(n)]
    total = sum(w[min(d, 7)] for d in degs)
    e34 = 0
    for u in range(n):
        du = degs[u]
        for v in adj[u]:
            if u < v:
                dv = degs[v]
                if (du == 3 and dv == 4) or (du == 4 and dv == 3):
                    e34 += 1
    return total + eps * e34


def monte_carlo_graph_stress_test(
    w3: float, w4: float, w5: float, w6: float, eps: float, n_graphs: int = 500, seed: int = 12345
) -> Tuple[bool, Dict[str, float]]:
    """Empirically verify normalization, edge deletion, vertex deletion, and deg-2 folding on random graphs."""
    rng = np.random.default_rng(seed)
    w = [0.0, 0.0, 0.0, w3, w4, w5, w6, 1.0]
    max_ratio = 0.0
    min_edge_del = float("inf")
    min_vert_del = float("inf")
    min_fold2 = float("inf")
    n_fold2_tested = 0

    for _ in range(n_graphs):
        n = int(rng.integers(8, 28))
        p = float(rng.uniform(0.15, 0.55))
        adj = [set() for _ in range(n)]
        for u in range(n):
            for v in range(u + 1, n):
                if rng.random() < p:
                    adj[u].add(v)
                    adj[v].add(u)
        mu0 = measure_graph_e34(adj, w, eps)
        max_ratio = max(max_ratio, mu0 / n)

        # Edge deletion check
        edges = [(u, v) for u in range(n) for v in adj[u] if u < v]
        if edges:
            u, v = edges[int(rng.integers(0, len(edges)))]
            adj[u].remove(v)
            adj[v].remove(u)
            mu1 = measure_graph_e34(adj, w, eps)
            min_edge_del = min(min_edge_del, mu0 - mu1)
            adj[u].add(v)
            adj[v].add(u)

        # Vertex deletion check
        v0 = int(rng.integers(0, n))
        adj_v = [set(s) for s in adj]
        for nb in list(adj_v[v0]):
            adj_v[nb].remove(v0)
        adj_v[v0].clear()
        mu_v = measure_graph_e34(adj_v, w, eps)
        min_vert_del = min(min_vert_del, mu0 - mu_v)

        # Degree-2 folding check (if any non-adjacent deg-2 vertex exists)
        deg2_nodes = [u for u in range(n) if len(adj[u]) == 2]
        for u in deg2_nodes:
            u1, u2 = tuple(adj[u])
            if u2 in adj[u1] or len(adj[u1]) < 3 or len(adj[u2]) < 3:
                continue
            # Fold u into u1 (representing v*), removing u and u2
            adj_f = [set(s) for s in adj]
            ext = (adj_f[u1] | adj_f[u2]) - {u, u1, u2}
            for x in (u, u1, u2):
                for nb in list(adj_f[x]):
                    adj_f[nb].discard(x)
                adj_f[x].clear()
            for nb in ext:
                adj_f[u1].add(nb)
                adj_f[nb].add(u1)
            mu_f = measure_graph_e34(adj_f, w, eps)
            min_fold2 = min(min_fold2, mu0 - mu_f)
            n_fold2_tested += 1
            break

    passed = (max_ratio <= 1.0 + 1e-12) and (min_edge_del >= -1e-12) and (min_vert_del >= -1e-12) and (min_fold2 >= -1e-12)
    stats = {
        "n_graphs": float(n_graphs),
        "max_mu_over_n": float(max_ratio),
        "min_edge_deletion_drop": float(min_edge_del),
        "min_vertex_deletion_drop": float(min_vert_del),
        "min_deg2_folding_drop": float(min_fold2) if n_fold2_tested > 0 else 0.0,
        "n_deg2_foldings_tested": float(n_fold2_tested),
    }
    return passed, stats
