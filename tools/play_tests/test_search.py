"""Search and planning lab (site/js/play/search-algo.js) against SciPy's Dijkstra and a Python alpha-beta.

The grid graph is rebuilt here from the raw cell costs with the same rule (a move costs the cost of the cell it
enters, times sqrt(2) on a diagonal; a diagonal may not cut past a wall), so SciPy does not reuse JavaScript edges.
"""
import json
import math
import random

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, shortest_path

D4 = [(0, -1), (1, 0), (0, 1), (-1, 0)]
D8 = D4 + [(1, -1), (1, 1), (-1, 1), (-1, -1)]


def graph(g, unit=False):
    W, H, cost = g["W"], g["H"], g["cost"]
    rows, cols, vals = [], [], []
    ok = lambda x, y: 0 <= x < W and 0 <= y < H and cost[y * W + x] > 0
    for y in range(H):
        for x in range(W):
            if not ok(x, y):
                continue
            for dx, dy in (D8 if g["diag"] else D4):
                nx, ny = x + dx, y + dy
                if not ok(nx, ny):
                    continue
                if dx and dy and not (ok(x + dx, y) and ok(x, y + dy)):
                    continue
                rows.append(y * W + x)
                cols.append(ny * W + nx)
                vals.append(1.0 if unit else cost[ny * W + nx] * (math.sqrt(2) if dx and dy else 1.0))
    return csr_matrix((vals, (rows, cols)), shape=(W * H, W * H))


def grids(js):
    out = []
    for gen in ["maze", "obstacles", "rooms", "field", "empty"]:
        for seed in [1, 4]:
            for diag in [False, True]:
                g = js(f"const g = A.generate({gen!r}, 27, 17, {seed}); g.diag = {str(diag).lower()}; A.terrain(g, {seed}, 6); out = g;")
                out.append((f"{gen}/{seed}/{'8' if diag else '4'}", g))
    return out


def runs(js, g, specs):
    return js(f"""const g = {json.dumps(g)}; out = {json.dumps(specs)}.map(([al, h, w]) => {{ const S = A.run(g, al, {{ h, w }}); return {{ found: S.found, cost: S.cost, path: S.path, expanded: S.expanded }}; }});""")


def check_path(g, path, cost, what):
    W, c = g["W"], g["cost"]
    assert path[0] == g["start"] and path[-1] == g["goal"], f"{what}: path must run from start to goal"
    total = 0.0
    for a, b in zip(path, path[1:]):
        dx, dy = b % W - a % W, b // W - a // W
        assert max(abs(dx), abs(dy)) == 1 and (g["diag"] or abs(dx) + abs(dy) == 1), f"{what}: illegal move {a}->{b}"
        assert c[b] > 0, f"{what}: path enters a wall"
        if dx and dy:
            assert c[a + dx] > 0 and c[a + dy * W] > 0, f"{what}: diagonal cuts a corner"
        total += c[b] * (math.sqrt(2) if dx and dy else 1)
    assert abs(total - cost) < 1e-9, f"{what}: reported cost {cost} but the path costs {total}"


def test_ucs_and_admissible_astar_match_scipy_dijkstra(js):
    for name, g in grids(js):
        ref = dijkstra(graph(g), indices=g["start"])[g["goal"]]
        hs = ["euclid", "chebyshev", "octile", "zero"] + ([] if g["diag"] else ["manhattan"])
        specs = [["ucs", "zero", 1]] + [["astar", h, 1] for h in hs]
        res = runs(js, g, specs)
        for (al, h, _), r in zip(specs, res):
            if not np.isfinite(ref):
                assert not r["found"], f"{name}: {al} found a path SciPy says does not exist"
                continue
            assert r["found"], f"{name}: {al}/{h} found no path"
            check_path(g, r["path"], r["cost"], f"{name} {al}/{h}")
            assert abs(r["cost"] - ref) < 1e-9, f"{name}: {al} with {h} costs {r['cost']:.6f}, Dijkstra {ref:.6f}"


def test_bfs_and_bidirectional_find_fewest_moves(js):
    for name, g in grids(js):
        ref = shortest_path(graph(g, unit=True), method="D", unweighted=True, indices=g["start"])[g["goal"]]
        res = runs(js, g, [["bfs", "zero", 1], ["bibfs", "zero", 1]])
        for al, r in zip(["bfs", "bibfs"], res):
            if not np.isfinite(ref):
                assert not r["found"], f"{name}: {al} found a path that does not exist"
                continue
            check_path(g, r["path"], r["cost"], f"{name} {al}")
            assert len(r["path"]) - 1 == ref, f"{name}: {al} used {len(r['path']) - 1} moves, the fewest is {int(ref)}"


def test_weighted_astar_within_w_times_optimal(js):
    for name, g in grids(js):
        ref = dijkstra(graph(g), indices=g["start"])[g["goal"]]
        if not np.isfinite(ref):
            continue
        h = "octile" if g["diag"] else "manhattan"
        ws = [1.5, 2, 3, 5]
        res = runs(js, g, [["astar", h, w] for w in ws])
        for w, r in zip(ws, res):
            check_path(g, r["path"], r["cost"], f"{name} w={w}")
            assert ref - 1e-9 <= r["cost"] <= w * ref + 1e-9, f"{name}: weighted A* w={w} cost {r['cost']:.3f}, bound {w * ref:.3f}"


def test_cost_to_go_and_heuristic_admissibility(js):
    for name, g in grids(js):
        D = np.array([np.inf if isinstance(v, str) else v for v in js(f"out = Array.from(A.costToGo({json.dumps(g)}));")], float)
        ref = dijkstra(graph(g).T.tocsr(), indices=g["goal"])
        assert np.allclose(np.where(np.isfinite(ref), ref, -1), np.where(np.isfinite(D), D, -1)), f"{name}: cost to go differs from Dijkstra on the reversed graph"
        hs = js(f"const g = {json.dumps(g)}; out = Object.keys(A.HEUR).map(k => [k, A.admissible(k, g.diag), Array.from({{ length: g.W * g.H }}, (_, s) => A.hval(g, k, s))]);")
        for k, adm, h in hs:
            h = np.array(h)
            ok = np.isfinite(D)
            under = np.all(h[ok] <= D[ok] + 1e-9)
            if adm:
                assert under, f"{name}: {k} is labelled admissible but overestimates somewhere"
        if g["diag"] and name.split("/")[0] in ("empty", "field"):   # open ground: diagonal moves are usable
            h = np.array(dict((k, hh) for k, _, hh in hs)["manhattan"])
            ok = np.isfinite(D)
            if ok.sum() > 50:
                assert np.any(h[ok] > D[ok] + 1e-9), f"{name}: Manhattan should overestimate somewhere with diagonal moves"


def test_greedy_and_dfs_paths_are_valid_but_not_better_than_optimal(js):
    for name, g in grids(js):
        ref = dijkstra(graph(g), indices=g["start"])[g["goal"]]
        if not np.isfinite(ref):
            continue
        res = runs(js, g, [["greedy", "manhattan", 1], ["dfs", "zero", 1]])
        for al, r in zip(["greedy", "dfs"], res):
            assert r["found"], f"{name}: {al} must find a path when one exists (finite grid, graph search)"
            check_path(g, r["path"], r["cost"], f"{name} {al}")
            assert r["cost"] >= ref - 1e-9, f"{name}: {al} beat the optimum?"


def ab_ref(values, b, d, order="given"):
    """Russell & Norvig ALPHA-BETA-SEARCH on a complete tree (root MAX). Returns value and leaves evaluated."""
    seen = []

    def mm(node_leaves, depth):   # minimax value of the subtree whose leaves are node_leaves
        if depth == d:
            return node_leaves[0]
        k = len(node_leaves) // b
        vals = [mm(node_leaves[i * k:(i + 1) * k], depth + 1) for i in range(b)]
        return max(vals) if depth % 2 == 0 else min(vals)

    def rec(lo, depth, a, be):
        if depth == d:
            seen.append(lo)
            return values[lo]
        k = b ** (d - depth - 1)
        kids = list(range(b))
        if order != "given":
            tv = [mm(values[lo + i * k:lo + (i + 1) * k], depth + 1) for i in kids]
            sign = (1 if depth % 2 == 0 else -1) * (1 if order == "best" else -1)
            kids.sort(key=lambda i: (-sign * tv[i], i))
        mx = depth % 2 == 0
        v = -math.inf if mx else math.inf
        for i in kids:
            cv = rec(lo + i * k, depth + 1, a, be)
            if mx:
                v = max(v, cv)
                if v >= be:
                    return v
                a = max(a, v)
            else:
                v = min(v, cv)
                if v <= a:
                    return v
                be = min(be, v)
        return v

    return rec(0, 0, -math.inf, math.inf), seen, mm(values, 0)


def test_alpha_beta_textbook_tree(js):
    vals = [3, 12, 8, 2, 4, 6, 14, 5, 2]   # Russell & Norvig, Figure 5.5 (Figure 5.2 tree)
    r = js(f"const T = A.tree(3, 2, {vals}); const ab = A.alphabeta(T, {{}}), mm = A.alphabeta(T, {{ prune: false }}); out = {{ ab: ab.value, mm: mm.value, seen: ab.visitedLeaves, all: mm.visitedLeaves }};")
    assert r["ab"] == 3 and r["mm"] == 3, f"the minimax value is 3, got alpha-beta {r['ab']}, minimax {r['mm']}"
    assert sorted(set(range(9)) - set(r["seen"])) == [4, 5], f"alpha-beta should skip exactly the leaves 4 and 6 (positions 4, 5), it evaluated {r['seen']}"
    assert r["all"] == list(range(9)), "plain minimax evaluates every leaf"
    v, seen, _ = ab_ref(vals, 3, 2)
    assert v == r["ab"] and seen == r["seen"], f"Python reference: value {v}, leaves {seen}"


def test_alpha_beta_random_trees_match_reference(js):
    rnd = random.Random(7)
    for b, d in [(2, 3), (2, 4), (3, 3), (3, 2), (2, 5)]:
        for _ in range(12):
            vals = [rnd.randint(-9, 9) for _ in range(b ** d)]
            r = js(f"const T = A.tree({b}, {d}, {vals}); out = ['given', 'best', 'worst'].map(o => {{ const x = A.alphabeta(T, {{ order: o }}); return [x.value, x.visitedLeaves]; }}).concat([[A.minimaxValue(T, 0), []]]);")
            for (val, seen), order in zip(r[:3], ["given", "best", "worst"]):
                v, s, mm = ab_ref(vals, b, d, order)
                assert val == mm == r[3][0], f"b={b} d={d} {order}: alpha-beta value {val}, minimax {mm}"
                assert seen == s, f"b={b} d={d} {order}: evaluated leaves {seen}, reference {s}"
            assert len(r[1][1]) <= len(r[2][1]), "best-first ordering should not evaluate more leaves than worst-first"
