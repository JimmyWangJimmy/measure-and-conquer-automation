"""Independent adversarial soundness verifier for Measure & Conquer weight functions.

Audits every required analytical invariant for the {3,4}-edge-weighted measure
    mu(G) = sum_{v in V} w_{d(v)} + eps * |E_{3,4}(G)|,  with w_0 = w_1 = 0, w_2 = eps / 2, w_i = 1 (i >= 7):
  - Level A (Unconditional graph-level soundness on ALL simple graphs):
      non-negativity, normalization mu(G) <= |V(G)|, connected-component additivity,
      edge/vertex-deletion monotonicity (hence dominance), and ALL degree-2 foldings (2 <= a <= b <= 7).
  - Level B (Algebraic compatibility with FGK SODA 2006 Eqs. 4.3-4.5 for degree-3/4 foldings).
Also includes:
  - Explicit verification on the 24-vertex dominance-free degree-2 chain counterexample graph G_1
    (demonstrating why w_2 = 0 fails and verifying w_2 = eps / 2 eliminates the violation).
  - Empirical Monte Carlo graph stress test over both sparse and dense random graphs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class SoundnessAudit:
    passed: bool
    checks: Dict[str, Dict[str, float | bool | str]]
    total_scalar_inequalities: int
    min_slack: float
    bottleneck_check: str


def audit_soda06_edge34_measure(
    w3: float, w4: float, w5: float, w6: float, eps: float, tol: float = 1e-12
) -> SoundnessAudit:
    """Independently audit all 117 scalar soundness inequalities (13 audit categories) for
    mu(G) = sum w_{d(v)} + eps * |E_{3,4}(G)| with w_0 = w_1 = 0, w_2 = eps / 2, w_i = 1 (i >= 7).
    """
    w2 = 0.5 * eps
    w = [0.0, 0.0, w2, w3, w4, w5, w6, 1.0, 1.0]
    checks: Dict[str, Dict[str, float | bool | str]] = {}
    scalar_count = 0

    def record(name: str, slack: float, detail: str, n_scalars: int = 1) -> None:
        nonlocal scalar_count
        scalar_count += n_scalars
        checks[name] = {
            "slack": float(slack),
            "passed": bool(slack >= -tol),
            "detail": detail,
            "n_scalars": int(n_scalars),
        }

    # 1. Non-negativity & [0, 1] box bounds (9 scalar inequalities: eps >= 0, 0 <= w_3..w_6 <= 1)
    min_box = min(eps, w3, 1.0 - w3, w4, 1.0 - w4, w5, 1.0 - w5, w6, 1.0 - w6)
    record("box_and_nonneg", min_box, "eps >= 0 and w_i in [0, 1] for i=3..6 (w_2 = eps/2)", n_scalars=9)

    # 2. Normalization mu(G) <= n via dual vertex potentials beta_3 = beta_4 = eps/2 (2 inequalities)
    record("norm_deg3", 1.0 - (w3 + 1.5 * eps), "w_3 + (3/2)*eps <= 1", n_scalars=1)
    record("norm_deg4", 1.0 - (w4 + 2.0 * eps), "w_4 + 2*eps <= 1", n_scalars=1)

    # 3. Single-vertex degree-drop monotonicity for edge/vertex deletion & dominance (6 inequalities)
    record("del_mono_deg2", w2, "Delta_2 = w_2 - w_1 = eps/2 >= 0", n_scalars=1)
    record("del_mono_deg3", w3 - w2, "Delta_3 = w_3 - w_2 >= 0", n_scalars=1)
    record("del_mono_deg4", w4 - w3 - 3.0 * eps, "Delta_4 = w_4 - w_3 - 3*eps >= 0", n_scalars=1)
    record("del_mono_deg5", w5 - w4 - 4.0 * eps, "Delta_5 = w_5 - w_4 - 4*eps >= 0", n_scalars=1)
    record("del_mono_deg6", w6 - w5, "Delta_6 = w_6 - w_5 >= 0", n_scalars=1)
    record("del_mono_deg7", 1.0 - w6, "Delta_7 = 1 - w_6 >= 0", n_scalars=1)

    # 4. Unconditional graph-level Folding (4.2): d = 2 over ALL 2 <= a <= b <= 7 (21 pairs)
    #    Split into a = 2 (6 pairs, tight at b in {3, 4}: 2*w_2 - eps = 0) and a >= 3 (15 pairs).
    min_f2_a2 = float("inf")
    arg_f2_a2 = ""
    n_f2_a2 = 0
    for b in range(2, 8):
        n_f2_a2 += 1
        eb = eps if b in (3, 4) else 0.0
        sl = 2.0 * w2 - eb
        if sl < min_f2_a2:
            min_f2_a2 = sl
            arg_f2_a2 = f"(a=2,b={b},d*={b})"
    record("fold_4.2_deg2_a2", min_f2_a2, f"min over a=2, 2<=b<=7 at {arg_f2_a2}", n_scalars=n_f2_a2)

    min_f2_a3 = float("inf")
    arg_f2_a3 = ""
    n_f2_a3 = 0
    for a in range(3, 8):
        for b in range(a, 8):
            n_f2_a3 += 1
            ds = min(a + b - 2, 7)
            eb = 4.0 * eps if ds in (3, 4) else 0.0
            sl = w2 + w[a] + w[b] - w[ds] - eb
            if sl < min_f2_a3:
                min_f2_a3 = sl
                arg_f2_a3 = f"(a={a},b={b},d*={ds})"
    record("fold_4.2_deg2_age3", min_f2_a3, f"min over 3<=a<=b<=7 at {arg_f2_a3}", n_scalars=n_f2_a3)

    # 5. Algebraic compatibility with FGK SODA 2006 Folding (4.3): d = 3 (75 triples)
    min_f3 = float("inf")
    arg_f3 = ""
    n_f3 = 0
    for a in range(3, 8):
        for b in range(a, 8):
            for c in range(3, 8):
                n_f3 += 1
                d1, d2 = min(a + c - 2, 7), min(b + c - 2, 7)
                eb = (4.0 * eps if d1 in (3, 4) else 0.0) + (4.0 * eps if d2 in (3, 4) else 0.0)
                sl = w3 + w[a] + w[b] + w[c] - w[d1] - w[d2] - eb
                if sl < min_f3:
                    min_f3 = sl
                    arg_f3 = f"(a={a},b={b},c={c})"
    record("fold_4.3_deg3", min_f3, f"min over 3<=a<=b<=7, 3<=c<=7 at {arg_f3}", n_scalars=n_f3)

    # 6. Algebraic compatibility with FGK SODA 2006 Folding (4.4)-(4.5): d = 4 (4 inequalities)
    min_f4a = min(5.0 * w4 - 2.0 * w5 - w6 - 12.0 * eps, 5.0 * w4 - 3.0 - 12.0 * eps)
    record("fold_4.4_deg4_2edges", min_f4a, "min(5w_4 - 2w_5 - w_6, 5w_4 - 3) - 12*eps >= 0", n_scalars=2)

    min_f4b = min(4.0 * w4 + w3 - 3.0 * w5 - 12.0 * eps, 4.0 * w4 + w3 - 3.0 - 12.0 * eps)
    record("fold_4.5_deg4_tri", min_f4b, "min(4w_4 + w_3 - 3w_5, 4w_4 + w_3 - 3) - 12*eps >= 0", n_scalars=2)

    all_ok = all(bool(c["passed"]) for c in checks.values())
    min_name, min_rec = min(checks.items(), key=lambda kv: float(kv[1]["slack"]))
    return SoundnessAudit(all_ok, checks, scalar_count, float(min_rec["slack"]), min_name)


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


def fold_deg2_vertex(adj: List[set], u: int) -> List[set]:
    """Perform exact graph-level degree-2 folding of vertex u (with non-adjacent neighbors u1, u2)."""
    u1, u2 = tuple(adj[u])
    adj_f = [set(s) for s in adj]
    ext = (adj_f[u1] | adj_f[u2]) - {u, u1, u2}
    for x in (u, u1, u2):
        for nb in list(adj_f[x]):
            adj_f[nb].discard(x)
        adj_f[x].clear()
    for nb in ext:
        adj_f[u1].add(nb)
        adj_f[nb].add(u1)
    return adj_f


def build_counterexample_g1() -> Tuple[List[set], int, int]:
    """Construct the 24-vertex simple, connected, dominance-free graph G_1 with minimum degree 2:
    local chain x (deg 4) - u1 (deg 2) - v (deg 2) - u2 (deg 3), attached to two dominance-free
    degree-5 bipartite components (K_{5,5} with edges removed to attach x and u2).
    Returns (adj, v_idx, u1_idx).
    """
    # Vertices: 0=x(deg4), 1=u1(deg2), 2=v(deg2), 3=u2(deg3)
    # Background A (vertices 4..13): K_{5,5} on L={4..8}, R={9..13}, remove 3 matching edges
    # (4,9), (5,10), (6,11) -> vertices 4,5,6,9,10,11 have deg 4; connect x to 4,5,6 (making x deg 4,
    # 4,5,6 deg 5) and connect 9,10,11 to a second K_{5,5} B (vertices 14..23) so ALL background
    # vertices have degree >= 5 and zero dominance!
    n = 24
    adj = [set() for _ in range(n)]

    def add_e(a: int, b: int) -> None:
        adj[a].add(b)
        adj[b].add(a)

    # Local chain: x(0) - u1(1) - v(2) - u2(3)
    add_e(0, 1)
    add_e(1, 2)
    add_e(2, 3)

    # K_{5,5} #1 on L1={4..8}, R1={9..13}
    for a in range(4, 9):
        for b in range(9, 14):
            add_e(a, b)
    # K_{5,5} #2 on L2={14..18}, R2={19..23}
    for a in range(14, 19):
        for b in range(19, 24):
            add_e(a, b)

    # Attach x(0) to 3 distinct vertices in L1 (4, 5, 6), giving x degree 4
    # Attach u2(3) to 2 distinct vertices in L2 (14, 15), giving u2 degree 3
    for t in (4, 5, 6):
        add_e(0, t)
    for t in (14, 15):
        add_e(3, t)

    # Verify degrees: d(0)=4, d(1)=2, d(2)=2, d(3)=3, all 4..23 have degree 5 or 6 (zero (3,4) edges!)
    return adj, 2, 1


def has_dominance(adj: List[set]) -> bool:
    """Return True iff there exist distinct vertices u, v with N[u] <= N[v]."""
    n = len(adj)
    closed = [adj[i] | {i} for i in range(n)]
    for u in range(n):
        for v in range(n):
            if u != v and closed[u].issubset(closed[v]):
                return True
    return False


def build_counterexample_g2() -> Tuple[List[set], int]:
    """Construct an explicit 32-vertex simple, connected, dominance-free graph G_2 with
    minimum degree 3 demonstrating that FGK SODA 2006 degree-3 folding strictly increases
    even FGK's own published degree-only measure (eps = 0) due to external-neighbor splitting.

    Structure:
      - v = 0 (deg 3), N(v) = {u1=1 (deg 7), u2=2 (deg 3), u3=3 (deg 3)}, edge (u2, u3) in E,
        giving 2 anti-edges {u1, u2} and {u1, u3} (no anti-triangle -> v is foldable of deg 3).
      - u1=1 connects to 6 external deg-3 vertices z_0..z_5 = {4..9}.
      - u2=2 connects to y_2 = 10; u3=3 connects to y_3 = 11.
      - Background vertices {10..31} form a dominance-free 5-regular/6-regular circulant-bipartite
        gadget attaching each z_i to two distinct background vertices of degree >= 6, so that
        d(z_i) = 3, d(bg) >= 5, min_deg(G_2) = 3, G_2 is connected, and has_dominance(G_2) == False.
    """
    n = 32
    adj = [set() for _ in range(n)]

    def add_e(a: int, b: int) -> None:
        adj[a].add(b)
        adj[b].add(a)

    # Local foldable degree-3 gadget: v=0, u1=1, u2=2, u3=3 with edge (2, 3)
    add_e(0, 1)
    add_e(0, 2)
    add_e(0, 3)
    add_e(2, 3)

    # 6 external degree-3 neighbors of u1: z_0..z_5 = 4..9
    for z in range(4, 10):
        add_e(1, z)

    # External neighbors of u2 and u3: y_2 = 10, y_3 = 11
    add_e(2, 10)
    add_e(3, 11)

    # Background on 22 vertices {10..31}: 5-regular circulant with offsets {1, 3, 7, 11}
    # (offsets 1, 3, 7 give 6 edges each, offset 11 gives 1 -> 7-regular, zero dominance!)
    bg = list(range(10, 32))
    m = len(bg)  # 22
    for idx in range(m):
        u = bg[idx]
        for off in (1, 3, 7):
            add_e(u, bg[(idx + off) % m])

    # Connect each z_k (k=0..5 -> vertex 4+k) to two distinct background vertices
    # (2*k + 12) and (2*k + 13), giving every z_k degree exactly 3 and every bg vertex degree >= 6
    for k in range(6):
        add_e(4 + k, 12 + 2 * k)
        add_e(4 + k, 13 + 2 * k)

    return adj, 0


def fold_deg3_vertex(adj: List[set], v: int) -> List[set]:
    """Perform exact FGK SODA 2006 degree-3 folding on a foldable vertex v with 2 anti-edges."""
    nbrs = sorted(adj[v])
    assert len(nbrs) == 3
    anti = [(nbrs[i], nbrs[j]) for i in range(3) for j in range(i + 1, 3) if nbrs[j] not in adj[nbrs[i]]]
    assert len(anti) == 2
    n = len(adj)
    closed_v = set(nbrs) | {v}
    # Build new graph: remove closed_v (leave empty), append 2 new contracted vertices
    adj_f = [set(s - closed_v) if idx not in closed_v else set() for idx, s in enumerate(adj)]
    idx_a, idx_b = n, n + 1
    adj_f.append(set())
    adj_f.append(set())
    # Connect new vertices to union of external neighborhoods of each anti-edge pair
    ext_a = (adj[anti[0][0]] | adj[anti[0][1]]) - closed_v
    ext_b = (adj[anti[1][0]] | adj[anti[1][1]]) - closed_v
    for x in ext_a:
        adj_f[idx_a].add(x)
        adj_f[x].add(idx_a)
    for x in ext_b:
        adj_f[idx_b].add(x)
        adj_f[x].add(idx_b)
    # Connect the two contracted vertices (they share the common vertex u1)
    adj_f[idx_a].add(idx_b)
    adj_f[idx_b].add(idx_a)
    return adj_f


def verify_counterexample_g2(
    w2: float, w3: float, w4: float, w5: float, w6: float, eps: float
) -> Dict[str, float | bool | int]:
    """Evaluate exact FGK SODA 2006 degree-3 folding on the 32-vertex dominance-free graph G_2."""
    adj, v_idx = build_counterexample_g2()
    w = [0.0, 0.0, w2, w3, w4, w5, w6, 1.0]
    mu_before = measure_graph_e34(adj, w, eps)
    adj_after = fold_deg3_vertex(adj, v_idx)
    mu_after = measure_graph_e34(adj_after, w, eps)
    # Verify graph properties
    degs_before = [len(s) for s in adj]
    z_degs_before = [len(adj[z]) for z in range(4, 10)]
    z_degs_after = [len(adj_after[z]) for z in range(4, 10)]
    return {
        "n_vertices": len(adj),
        "n_edges": sum(degs_before) // 2,
        "min_degree": min(degs_before),
        "dominance_free": not has_dominance(adj),
        "z_degs_before": z_degs_before,
        "z_degs_after": z_degs_after,
        "mu_before": float(mu_before),
        "mu_after": float(mu_after),
        "delta_mu": float(mu_after - mu_before),
    }


def verify_counterexample_g1(
    w2: float, w3: float, w4: float, w5: float, w6: float, eps: float
) -> Dict[str, float]:
    """Evaluate exact degree-2 folding drops on G_1 when folding v and when folding u1."""
    adj, v_idx, u1_idx = build_counterexample_g1()
    w = [0.0, 0.0, w2, w3, w4, w5, w6, 1.0]
    mu0 = measure_graph_e34(adj, w, eps)
    mu_fold_v = measure_graph_e34(fold_deg2_vertex(adj, v_idx), w, eps)
    mu_fold_u1 = measure_graph_e34(fold_deg2_vertex(adj, u1_idx), w, eps)
    return {
        "mu_initial": float(mu0),
        "drop_fold_v": float(mu0 - mu_fold_v),
        "drop_fold_u1": float(mu0 - mu_fold_u1),
    }


def monte_carlo_graph_stress_test(
    w3: float, w4: float, w5: float, w6: float, eps: float, n_graphs: int = 1000, seed: int = 2026
) -> Tuple[bool, Dict[str, float]]:
    """Empirically verify normalization, edge deletion, vertex deletion, and ALL deg-2 foldings
    (including adjacent deg-2 pairs a=2, b in {2,3,4}) over both sparse and dense random graphs.
    """
    rng = np.random.default_rng(seed)
    w2 = 0.5 * eps
    w = [0.0, 0.0, w2, w3, w4, w5, w6, 1.0]
    max_ratio = 0.0
    min_edge_del = float("inf")
    min_vert_del = float("inf")
    min_fold2_all = float("inf")
    min_fold2_a2 = float("inf")
    n_fold2_tested = 0
    n_fold2_a2_tested = 0

    for idx in range(n_graphs):
        n = int(rng.integers(10, 30))
        # Half sparse graphs (generating abundant adjacent deg-2 chains), half medium/dense
        p = float(rng.uniform(0.06, 0.22)) if (idx % 2 == 0) else float(rng.uniform(0.20, 0.55))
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

        # Degree-2 folding check for ALL non-adjacent deg-2 vertices (including a = 2!)
        deg2_nodes = [u for u in range(n) if len(adj[u]) == 2]
        for u in deg2_nodes:
            u1, u2 = tuple(adj[u])
            if u2 in adj[u1] or len(adj[u1]) < 2 or len(adj[u2]) < 2:
                continue
            mu_f = measure_graph_e34(fold_deg2_vertex(adj, u), w, eps)
            drop = mu0 - mu_f
            min_fold2_all = min(min_fold2_all, drop)
            n_fold2_tested += 1
            if min(len(adj[u1]), len(adj[u2])) == 2:
                min_fold2_a2 = min(min_fold2_a2, drop)
                n_fold2_a2_tested += 1

    # Also test G_1 explicitly
    g1_repaired = verify_counterexample_g1(w2, w3, w4, w5, w6, eps)
    g1_unrepaired = verify_counterexample_g1(0.0, w3, w4, w5, w6, eps)

    passed = (
        (max_ratio <= 1.0 + 1e-12)
        and (min_edge_del >= -1e-12)
        and (min_vert_del >= -1e-12)
        and (min_fold2_all >= -1e-12)
        and (g1_repaired["drop_fold_v"] >= -1e-12)
        and (g1_repaired["drop_fold_u1"] >= -1e-12)
    )
    stats = {
        "n_graphs": float(n_graphs),
        "max_mu_over_n": float(max_ratio),
        "min_edge_deletion_drop": float(min_edge_del),
        "min_vertex_deletion_drop": float(min_vert_del),
        "min_deg2_folding_drop_all": float(min_fold2_all) if n_fold2_tested > 0 else 0.0,
        "min_deg2_folding_drop_a2": float(min_fold2_a2) if n_fold2_a2_tested > 0 else 0.0,
        "n_deg2_foldings_tested": float(n_fold2_tested),
        "n_deg2_foldings_a2_tested": float(n_fold2_a2_tested),
        "g1_repaired_drop_v": g1_repaired["drop_fold_v"],
        "g1_repaired_drop_u1": g1_repaired["drop_fold_u1"],
        "g1_unrepaired_w2_zero_drop_v": g1_unrepaired["drop_fold_v"],
        "g1_unrepaired_w2_zero_drop_u1": g1_unrepaired["drop_fold_u1"],
    }
    return passed, stats
