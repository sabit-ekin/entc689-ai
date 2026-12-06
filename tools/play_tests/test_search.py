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


# ---------- the explain modes: Detective (rank, chain, costParts), Storyteller (relax), Guess first (peek), Showdown (compare)
# A Python search with the same rules and the same tie-breaking (priority, then h, then the older entry) replays every
# expansion; the lab's numbers must match it exactly.
SQ2 = math.sqrt(2)
HEUR = {
    "manhattan": lambda dx, dy: dx + dy,
    "euclid": lambda dx, dy: math.sqrt(dx * dx + dy * dy),
    "chebyshev": lambda dx, dy: max(dx, dy),
    "octile": lambda dx, dy: max(dx, dy) + (SQ2 - 1) * min(dx, dy),
    "zero": lambda dx, dy: 0,
}


def nbrs(g, s):
    W, H, cost = g["W"], g["H"], g["cost"]
    ok = lambda x, y: 0 <= x < W and 0 <= y < H and cost[y * W + x] > 0
    x, y, out = s % W, s // W, []
    for dx, dy in (D8 if g["diag"] else D4):
        nx, ny = x + dx, y + dy
        if not ok(nx, ny) or (dx and dy and not (ok(x + dx, y) and ok(x, y + dy))):
            continue
        out.append((ny * W + nx, cost[ny * W + nx] * (SQ2 if dx and dy else 1), bool(dx and dy)))
    return out


def py_search(g, algo, hk="manhattan", w=1.0):
    """Every expansion: the frontier's best six (cell, g), its size in cells, the tie set, and what happened to each neighbour."""
    W, start, goal = g["W"], g["start"], g["goal"]
    n = W * g["H"]
    h = lambda s: HEUR[hk](abs(s % W - goal % W), abs(s // W - goal // W)) if algo in ("greedy", "astar") else 0
    ww = w if algo == "astar" else 1
    key = lambda gg, s: gg if algo == "ucs" else h(s) if algo == "greedy" else gg + ww * h(s)
    G, order, seen = [math.inf] * n, [-1] * n, [False] * n
    # snap rows: (cell, g, entry number, moves); relax rows: (cell, what happened, new g, old g); depth: moves of the cell taken
    R = {"seq": [], "snap": {}, "relax": {}, "cells": {}, "after": {}, "ties": [], "depth": {}, "h": h, "key": key}
    G[start], seen[start] = 0, True
    pushes = 0
    if algo in ("ucs", "greedy", "astar"):
        ent = [(key(0, start), h(start), 0, start, 0.0)]
        live = lambda: sorted(e for e in ent if order[e[3]] < 0 and e[4] == G[e[3]])
        while True:
            lv = live()
            if not lv:
                break
            R["ties"].append(sorted(e[3] for e in lv if abs(e[0] - lv[0][0]) < 1e-9))
            s = lv[0][3]
            R["snap"][s], R["cells"][s] = [(e[3], e[4], None, None) for e in lv[:6]], len(lv)
            order[s] = len(R["seq"]); R["seq"].append(s)
            if s == goal:
                break
            rl = []
            for v, c, _ in nbrs(g, s):
                old, ng = G[v], G[s] + c
                if order[v] >= 0:
                    rl.append((v, "closed", ng, old))
                elif ng < old - 1e-12:
                    rl.append((v, "push" if old == math.inf else "better", ng, old))
                    G[v], seen[v] = ng, True
                    pushes += 1
                    ent.append((key(ng, v), h(v), pushes, v, ng))
                else:
                    rl.append((v, "worse", ng, old))
            R["relax"][s], R["after"][s] = rl, len(live())
    elif algo == "bfs":
        q, head = [(start, 0.0, 0, 0)], 0          # cell, g, entry number, moves
        while head < len(q):
            lv = q[head:]
            R["ties"].append(sorted(e[0] for e in lv if e[3] == lv[0][3]))
            e = q[head]; head += 1; s = e[0]
            R["snap"][s], R["cells"][s] = [(x[0], x[1], x[2], x[3]) for x in lv[:6]], len(lv)
            R["depth"][s] = e[3]
            order[s] = len(R["seq"]); R["seq"].append(s)
            if s == goal:
                break
            rl = []
            for v, c, _ in nbrs(g, s):
                if seen[v]:
                    rl.append((v, "closed" if order[v] >= 0 else "seen", G[s] + c, G[v]))
                    continue
                rl.append((v, "push", G[s] + c, math.inf))
                seen[v], G[v] = True, G[s] + c
                pushes += 1
                q.append((v, G[v], pushes, e[3] + 1))
            R["relax"][s], R["after"][s] = rl, len(q) - head
    else:                                            # depth-first: a stack; a cell may sit on it more than once
        stk = [(start, 0.0, 0, 0)]                   # cell, g, moves, push number
        while True:
            lv = [e for e in reversed(stk) if order[e[0]] < 0]
            if not lv:
                break
            R["ties"].append([lv[0][0]])
            snap, used = [], set()
            for e in lv:
                if e[0] not in used:
                    used.add(e[0])
                    if len(snap) < 6:
                        snap.append((e[0], e[1], e[3], e[2]))
            while True:
                e = stk.pop()
                if order[e[0]] < 0:
                    break
            s = e[0]; G[s] = e[1]
            R["snap"][s], R["cells"][s], R["depth"][s] = snap, len(used), e[2]
            order[s] = len(R["seq"]); R["seq"].append(s)
            if s == goal:
                break
            nb = nbrs(g, s)
            R["relax"][s] = [(v, "closed" if order[v] >= 0 else "again" if seen[v] else "push", G[s] + c, G[v]) for v, c, _ in nb]
            for v, c, _ in reversed(nb):
                if order[v] < 0:
                    seen[v] = True
                    pushes += 1
                    stk.append((v, G[s] + c, e[2] + 1, pushes))
            R["after"][s] = len({x[0] for x in stk if order[x[0]] < 0})
    R["G"] = G
    return R


SPECS = [("bfs", "zero", 1), ("dfs", "zero", 1), ("ucs", "zero", 1), ("greedy", "manhattan", 1), ("astar", None, 1), ("astar", None, 2)]


def explain_runs(js, g):
    specs = [[al, h or ("octile" if g["diag"] else "manhattan"), w] for al, h, w in SPECS]
    res = js(f"""const g = {json.dumps(g)};
out = {json.dumps(specs)}.map(([al, h, w]) => {{
  const S = A.create(g, al, {{ h, w }}), pk = [];
  for (;;) {{ const p = A.peek(S); if (!p) break; pk.push([p.s, p.ties, p.size, p.key, p.depth]); if (!S.step()) break; }}
  const fin = x => (x === Infinity ? null : x);
  return {{ seq: S.seq, peek: pk, G: Array.from(S.G).map(fin), maxCells: S.maxCells, info: S.seq.map(s => {{ const i = S.info[s];
    return [i.frontier.map(e => [e.s, e.g]), i.relax.map(r => [r.s, r.act, r.ng, fin(r.old)]), i.cells, i.cellsAfter, A.rank(S, s).map(r => [r.s, r.g, r.h, r.wh, r.key, r.o, r.depth])]; }}) }};
}});""")
    return specs, res


def test_explain_views_replay_python_search(js):
    """Detective rows (frontier ranking, f = g + w·h), Storyteller relax records and frontier counts, Guess-first peek."""
    for name, g in grids(js):
        specs, res = explain_runs(js, g)
        for (al, hk, w), r in zip(specs, res):
            tag = f"{name} {al}/{hk}/w={w}"
            P = py_search(g, al, hk, w)
            assert r["seq"] == P["seq"], f"{tag}: expansion order differs from the Python replay at #{next((i for i, (a, b) in enumerate(zip(r['seq'], P['seq'])) if a != b), min(len(r['seq']), len(P['seq'])))}"
            # Guess first: peek names the next cell expanded, and its tie set is every frontier cell just as good
            assert [p[0] for p in r["peek"]] == P["seq"], f"{tag}: peek does not predict the next expansion"
            assert [sorted(p[1]) for p in r["peek"]] == P["ties"], f"{tag}: the cells tied with the next one differ"
            # the "cells are waiting" count and the answer's key (priority, or moves for BFS and DFS)
            for (ps, _, size, pkey, pdep), s in zip(r["peek"], P["seq"]):
                assert size == P["cells"][s], f"{tag}: peek says {size} cells wait before {s}, Python {P['cells'][s]}"
                if al in ("ucs", "greedy", "astar"):
                    assert abs(pkey - P["key"](P["G"][s], s)) < 1e-9, f"{tag}: peek key of {s} is {pkey}"
                else:
                    assert pkey is None and pdep == P["depth"][s], f"{tag}: peek at {s}: moves {pdep}, Python {P['depth'][s]}"
            # Showdown's "frontier peak": the most different cells waiting at once
            want_peak = max([1] + list(P["after"].values()))
            assert r["maxCells"] == want_peak, f"{tag}: frontier peak {r['maxCells']}, Python {want_peak}"
            for k, s in enumerate(r["seq"]):
                fr, rl, cells, after, rows = r["info"][k]
                assert [(a, round(b, 9)) for a, b in fr] == [(a, round(b, 9)) for a, b, _, _ in P["snap"][s]], f"{tag}: frontier snapshot at {s}"
                assert cells == P["cells"][s], f"{tag}: frontier size at {s}: {cells}, Python {P['cells'][s]}"
                # Detective: row 0 is the cell taken; the priority is recomputed from g and h
                assert rows and rows[0][0] == s, f"{tag}: the top-ranked row at {s} is not the cell expanded"
                if al in ("bfs", "dfs"):   # these rows show the entry number and the moves from the start
                    got = [(row[5], row[6]) for row in rows]
                    want = [(o, d) for _, _, o, d in P["snap"][s]]
                    assert got == want, f"{tag}: entry numbers and moves at {s}: {got}, Python {want}"
                keys = []
                for c, gg, hh, wh, kk, _, _ in rows:
                    assert abs(hh - P["h"](c)) < 1e-12, f"{tag}: h({c}) = {hh}, Python {P['h'](c)}"
                    if al in ("ucs", "greedy", "astar"):
                        want = gg if al == "ucs" else hh if al == "greedy" else gg + w * hh
                        assert abs(kk - want) < 1e-9 and abs(kk - P["key"](gg, c)) < 1e-9, f"{tag}: priority of {c} is {kk}, want {want}"
                        assert abs(wh - (w if al == "astar" else 1) * hh) < 1e-12, f"{tag}: w·h of {c}"
                        keys.append(kk)
                    else:
                        assert kk is None, f"{tag}: BFS and DFS rows carry no priority"
                assert all(a <= b + 1e-9 for a, b in zip(keys, keys[1:])), f"{tag}: rows at {s} are not sorted by priority"
                # Storyteller: each neighbour's fate, new g = g(n) + c, and the frontier count that adds up
                if s == g["goal"]:
                    assert rl == [] and after == cells - 1
                    continue
                want = P["relax"][s]
                assert [(a, b) for a, b, _, _ in rl] == [(a, b) for a, b, _, _ in want], f"{tag}: relax at {s}: {rl} vs {want}"
                assert all(abs(x[2] - y[2]) < 1e-9 for x, y in zip(rl, want)), f"{tag}: new g values at {s}"
                # the old g in "new 13.0 < old 15.0" (None: not reached yet)
                for x, y in zip(rl, want):
                    assert (x[3] is None and y[3] == math.inf) or (x[3] is not None and abs(x[3] - y[3]) < 1e-9), f"{tag}: old g of {x[0]} at {s}: {x[3]}, Python {y[3]}"
                assert after == P["after"][s], f"{tag}: frontier after {s}: {after}, Python {P['after'][s]}"
                assert after == cells - 1 + sum(1 for _, a, _, _ in rl if a == "push"), f"{tag}: frontier after {s} does not add up"


def test_detective_cost_adds_up(js):
    """The path back to the start, step by step and grouped by terrain: the groups sum to g(n)."""
    for name, g in grids(js):
        ref = dijkstra(graph(g), indices=g["start"])
        res = js(f"""const g = {json.dumps(g)};
out = [['ucs', 'zero'], ['astar', '{'octile' if g['diag'] else 'manhattan'}'], ['greedy', 'manhattan'], ['bfs', 'zero'], ['dfs', 'zero']].map(([al, h]) => {{
  const S = A.run(g, al, {{ h }});
  return S.seq.filter((s, i) => i % 5 === 0 || s === g.goal).map(s => {{ const ch = A.chain(S, s), p = A.costParts(g, ch);
    return [s, ch, p.steps.map(t => [t.c, t.cum]), p.groups.map(q => [q.cost, q.diag, q.unit, q.n, q.total]), p.total, S.G[s]]; }});
}});""")
        for al, rows in zip(["ucs", "astar", "greedy", "bfs", "dfs"], res):
            for s, ch, steps, groups, total, gs in rows:
                tag = f"{name} {al} cell {s}"
                assert ch[0] == g["start"] and ch[-1] == s, f"{tag}: the chain must run from the start to the cell"
                mine = 0.0
                for a, b in zip(ch, ch[1:]):
                    hit = [c for v, c, _ in nbrs(g, a) if v == b]
                    assert hit, f"{tag}: {a} -> {b} is not a legal move"
                    mine += hit[0]
                assert abs(mine - total) < 1e-9, f"{tag}: the chain costs {mine}, costParts says {total}"
                assert abs(total - gs) < 1e-9, f"{tag}: the chain costs {total} but g = {gs}"
                assert abs(sum(q[4] for q in groups) - total) < 1e-9, f"{tag}: the terrain groups do not add up to g"
                assert sum(q[3] for q in groups) == len(ch) - 1, f"{tag}: the groups do not count every move"
                for cost, diag, unit, cnt, tot in groups:
                    assert abs(unit - cost * (SQ2 if diag else 1)) < 1e-12 and abs(tot - cnt * unit) < 1e-9, f"{tag}: group {cost}/{diag}"
                assert abs(steps[-1][1] - total) < 1e-9 if steps else total == 0
                if al == "ucs":
                    assert abs(gs - ref[s]) < 1e-9, f"{tag}: uniform cost expands with g = {gs}, Dijkstra {ref[s]}"


def test_storyteller_slots_follow_the_move_rule(js):
    for name, g in grids(js):
        cells = list(range(0, g["W"] * g["H"], 7))
        res = js(f"const g = {json.dumps(g)}; out = {cells}.map(s => A.slots(g, s).map(q => [q.s, q.why, q.c == null ? null : q.c]));")
        W, H, cost = g["W"], g["H"], g["cost"]
        for s, sl in zip(cells, res):
            assert len(sl) == (8 if g["diag"] else 4), f"{name}: {s} should have one slot per direction"
            opened = [(q[0], q[2]) for q in sl if q[1] is None]
            want = [(v, c) for v, c, _ in nbrs(g, s)]
            assert [(a, round(b, 12)) for a, b in opened] == [(a, round(b, 12)) for a, b in want], f"{name}: open moves out of {s}"
            for (dx, dy), (t, why, _) in zip(D8 if g["diag"] else D4, sl):
                nx, ny = s % W + dx, s // W + dy
                if not (0 <= nx < W and 0 <= ny < H):
                    assert why == "edge" and t == -1, f"{name}: {s} {dx},{dy} is off the grid"
                elif cost[ny * W + nx] == 0:
                    assert why == "wall", f"{name}: {s} {dx},{dy} is a wall"


def test_showdown_counts_add_up(js):
    for name, g in grids(js)[::2]:
        hk = "octile" if g["diag"] else "manhattan"
        pairs = [("ucs", "astar", 1), ("bfs", "greedy", 1), ("astar", "astar", 2), ("bfs", "bibfs", 1)]
        res = js(f"""const g = {json.dumps(g)};
out = {json.dumps(pairs)}.flatMap(([a, b, w]) => [6, 40, 1e9].map(k => {{
  const SA = A.create(g, a, {{ h: '{hk}' }}), SB = A.create(g, b, {{ h: '{hk}', w }});
  // the frontier peak, watched from outside after every step
  const pk = [SA, SB].map(S => S.inFrontier().size);
  for (let i = 0; i < k && SA.step(); i++) pk[0] = Math.max(pk[0], SA.inFrontier().size);
  for (let i = 0; i < k && SB.step(); i++) pk[1] = Math.max(pk[1], SB.inFrontier().size);
  return [A.compare(SA, SB), SA.seq, SB.seq, SA.expanded, SB.expanded, [SA.maxCells, SB.maxCells], pk];
}}));""")
        for cmp, sa, sb, ea, eb, peak, seen_peak in res:
            assert peak == seen_peak, f"{name}: frontier peak {peak}, watched {seen_peak}"
            A_, B_ = set(sa), set(sb)
            assert len(sa) == ea and len(sb) == eb and len(A_) == ea and len(B_) == eb, f"{name}: seq must list each expansion once"
            assert cmp["both"] == len(A_ & B_) and cmp["aOnly"] == len(A_ - B_) and cmp["bOnly"] == len(B_ - A_), f"{name}: overlap counts {cmp}"
            assert cmp["both"] + cmp["aOnly"] == ea and cmp["both"] + cmp["bOnly"] == eb, f"{name}: the bars do not add up to the expansions"
            k = next((i for i, (x, y) in enumerate(zip(sa, sb)) if x != y), -1)
            assert cmp["split"] == k and (k < 0 or (cmp["a"] == sa[k] and cmp["b"] == sb[k])), f"{name}: first difference {cmp['split']}, want {k}"
