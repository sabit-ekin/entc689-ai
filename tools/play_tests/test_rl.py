"""Grid world lab (site/js/play/rl-algo.js) against an independent NumPy model of the same grid.

The grid's transition rule (walls, edges, wind of the column you leave, slip sideways, pits that end the episode
or send you back to the start, reward on entering a cell) is written again here in Python, so the checks do not
reuse the JavaScript transition table. Rewards arrive on entering a cell, so a cell k moves from a +1 goal (with
step reward 0) is worth gamma**(k - 1): the reward comes on the k-th move and is discounted k - 1 times.
"""
import json
import numpy as np

DX, DY = [0, 1, 0, -1], [-1, 0, 1, 0]


def outcomes(g, s, a):
    W, H, t = g["W"], g["H"], g["t"]

    def move(s, d):
        x, y = s % W, s // W
        nx, ny = x + DX[d], y + DY[d]
        if not (0 <= nx < W and 0 <= ny < H) or t[ny * W + nx] == 1:
            nx, ny = x, y
        for _ in range(g["wind"][x]):
            if ny - 1 < 0 or t[(ny - 1) * W + nx] == 1:
                break
            ny -= 1
        return ny * W + nx

    slip = g["slip"]
    tries = [(a, 1.0)] if slip == 0 else [(a, 1 - slip), ((a + 1) % 4, slip / 2), ((a + 3) % 4, slip / 2)]
    res = []
    for d, p in tries:
        s2, r, term = move(s, d), g["step"], False
        if t[s2] == 3:
            r, term = g["r"][s2], True
        elif t[s2] == 2:
            r = g["r"][s2]
            if g["pitReset"]:
                s2 = g["start"]
            else:
                term = True
        res.append((s2, p, r, term))
    return res


def model(g):
    """Non-terminal states, and for each state and action the expected reward and the transition row."""
    n, t = g["W"] * g["H"], g["t"]
    is_state = [t[s] != 1 and not (t[s] == 2 and g["pitReset"]) for s in range(n)]
    term = [is_state[s] and (t[s] == 3 or (t[s] == 2 and not g["pitReset"])) for s in range(n)]
    S = [s for s in range(n) if is_state[s] and not term[s]]
    idx = {s: i for i, s in enumerate(S)}
    m = len(S)
    P = np.zeros((m, 4, m))
    R = np.zeros((m, 4))
    for i, s in enumerate(S):
        for a in range(4):
            for s2, p, r, tm in outcomes(g, s, a):
                R[i, a] += p * r
                if not tm:
                    P[i, a, idx[s2]] += p
    return S, P, R


def full(S, v, n):
    V = np.zeros(n)
    V[S] = v
    return V


def preset(js, key, **over):
    g = js(f"out = A.fromPreset({key!r});")
    g.update(over)
    return g


def test_policy_evaluation_equals_linear_solve(js):
    for key, over in [("rn43", {}), ("maze", {}), ("windy", {"gamma": 0.9}), ("cliff", {"gamma": 0.95}), ("rooms", {"slip": 0.2})]:
        g = preset(js, key, **over)
        S, P, R = model(g)
        gam = g["gamma"]
        pi = np.full((len(S), 4), 0.25)
        Ppi, rpi = np.einsum("ia,iaj->ij", pi, P), (pi * R).sum(1)
        v = np.linalg.solve(np.eye(len(S)) - gam * Ppi, rpi)
        r = js(f"""const g = {json.dumps(g)}; const m = A.build(g), pi = A.randomPolicy(m);
let V = new Float64Array(m.n), d = 1, k = 0; while (d > 1e-12 && k < 200000) {{ const q = A.evalSweep(m, V, pi); V = q.V; d = q.delta; k++; }}
out = {{ sweep: Array.from(V), exact: Array.from(A.evalExact(m, pi)) }};""")
        want = full(S, v, g["W"] * g["H"])
        for name in ("sweep", "exact"):
            err = np.max(np.abs(np.array(r[name]) - want))
            assert err < 1e-7, f"{key} {name}: policy evaluation differs from (I - gamma P_pi)^-1 r_pi by {err:.2e}"


def test_classic_textbook_random_policy(js):
    r = js("""const g = A.fromPreset('classic'); const m = A.build(g); out = Array.from(A.evalExact(m, A.randomPolicy(m)));""")
    want = np.array([[0, -14, -20, -22], [-14, -18, -20, -20], [-20, -20, -18, -14], [-22, -20, -14, 0]], float).ravel()
    err = np.max(np.abs(np.array(r) - want))
    assert err < 1e-9, f"4x4 random policy differs from Sutton & Barto Figure 4.1 by {err:.2e}"


def test_value_iteration_bellman_optimality_and_policy_iteration(js):
    for key, over in [("rn43", {}), ("maze", {}), ("cliff", {}), ("windy", {"slip": 0.1, "gamma": 0.95}), ("rooms", {})]:
        g = preset(js, key, **over)
        S, P, R = model(g)
        r = js(f"""const g = {json.dumps(g)}; const m = A.build(g);
const vi = A.solveVI(m, 1e-13, 200000);
const p1 = A.policyIteration(m, {{}}); let i = 0; while (p1.step() && i < 2000000) i++;
const p2 = A.policyIteration(m, {{ exact: true }}); i = 0; while (p2.step() && i < 100000) i++;
out = {{ vi: Array.from(vi.V), pi: Array.from(p1.V), pix: Array.from(p2.V), it: p2.iter }};""")
        V = np.array(r["vi"])
        v = V[S]
        Q = R + g["gamma"] * P @ v
        err = np.max(np.abs(Q.max(1) - v))
        assert err < 1e-8, f"{key}: value iteration is not a fixed point of the Bellman optimality equation ({err:.2e})"
        for name in ("pi", "pix"):
            e2 = np.max(np.abs(np.array(r[name]) - V))
            assert e2 < 1e-6, f"{key}: policy iteration ({name}) values differ from value iteration by {e2:.2e}"


def test_chain_gives_gamma_powers(js):
    gam = 0.9
    r = js(f"""const g = {{ W: 8, H: 1, t: [0,0,0,0,0,0,0,3], r: [0,0,0,0,0,0,0,1], start: 0, wind: [0,0,0,0,0,0,0,0], slip: 0, step: 0, gamma: {gam}, pitReset: false }};
const m = A.build(g); out = Array.from(A.solveVI(m, 1e-14).V);""")
    for x in range(7):
        k = 7 - x   # moves to the goal
        assert abs(r[x] - gam ** (k - 1)) < 1e-10, f"cell {x} ({k} moves from the goal): V = {r[x]}, expected gamma^(k-1) = {gam ** (k - 1)}"
    assert r[7] == 0, "the goal itself is terminal and must be worth 0"


def test_terminal_states_bootstrap_zero(js):
    r = js("""const g = A.fromPreset('rn43'); const m = A.build(g);
const V = new Float64Array(m.n).fill(5);   // even if V(goal) held garbage, the backup must use 0 for terminal states
const b = A.backup(m, V, 2);                // the cell left of the +1 goal (top row)
const L = A.learner(m, 'q', { eps: 1 }, 4); for (let e = 0; e < 50; e++) L.episode();
const tq = [3, 7].map(s => [0,1,2,3].map(a => L.Q[s * 4 + a]));
const recs = L.last.filter(x => x && x.term);
out = { right: b[1], tq, ok: recs.every(x => x.target === x.r), nrec: recs.length, gamma: g.gamma, slip: g.slip, step: g.step };""")
    gam, slip = r["gamma"], r["slip"]
    want = (1 - slip) * 1 + slip / 2 * (r["step"] + gam * 5) + slip / 2 * (r["step"] + gam * 5)
    assert abs(r["right"]["q"] - want) < 1e-12, f"backup into the goal: {r['right']['q']} vs {want}"
    assert any(t["term"] and t["v"] == 0 for t in r["right"]["terms"]), "the outcome that enters the goal must bootstrap V = 0"
    assert all(v == 0 for row in r["tq"] for v in row), "terminal Q values must stay 0"
    assert r["nrec"] > 0 and r["ok"], "a transition into a terminal state must have target r (no bootstrap)"


def test_sarsa_and_q_learning_targets(js):
    r = js("""out = A.targets([1, 5, 2, 0], -1, 0.9, false, 0, 0.2);""")
    probs = np.array([0.05, 0.85, 0.05, 0.05])
    assert abs(r["sarsa"] - (-1 + 0.9 * 1)) < 1e-12 and abs(r["q"] - (-1 + 0.9 * 5)) < 1e-12, "SARSA uses Q(s',a'), Q-learning max Q(s',.)"
    assert abs(r["exp"] - (-1 + 0.9 * probs @ np.array([1, 5, 2, 0]))) < 1e-12, "expected SARSA uses the epsilon-greedy average"
    # in a real SARSA run, every update moves Q by alpha (target - Q), and the targets differ when a' is not greedy
    r = js("""const g = A.fromPreset('cliff'); const m = A.build(g); const L = A.learner(m, 'sarsa', { eps: 0.3, alpha: 0.5 }, 9);
const recs = []; for (let i = 0; i < 4000; i++) { L.step(); if (L.lastAny) recs.push(L.lastAny); }
const U = [...new Set(recs)];
out = U.slice(0, 2000).map(x => [x.old, x.neu, x.alpha, x.target, x.T.sarsa, x.T.q, x.term ? 1 : 0, x.a2 == null ? -1 : x.a2]);""")
    rows = np.array(r, float)
    assert np.allclose(rows[:, 1], rows[:, 0] + rows[:, 2] * (rows[:, 3] - rows[:, 0])), "Q <- Q + alpha (target - Q) does not hold"
    assert np.allclose(rows[:, 3], rows[:, 4]), "SARSA's target must be r + gamma Q(s', a')"
    differ = np.abs(rows[:, 4] - rows[:, 5]) > 1e-9
    assert differ.sum() > 10, "with exploration, SARSA and Q-learning targets should differ on some transitions"
    assert np.all(rows[:, 4] <= rows[:, 5] + 1e-12), "the Q-learning target (max) can never be below the SARSA target"


def test_q_learning_converges_to_optimal_q(js):
    g = {"W": 4, "H": 3, "t": [0, 0, 0, 3, 0, 1, 0, 2, 0, 0, 0, 0], "r": [0, 0, 0, 1, 0, 0, 0, -1, 0, 0, 0, 0],
         "start": 8, "wind": [0, 0, 0, 0], "slip": 0, "step": -0.04, "gamma": 0.9, "pitReset": False}
    S, P, R = model(g)
    v = np.zeros(len(S))
    for _ in range(5000):
        v = (R + 0.9 * P @ v).max(1)
    Qstar = R + 0.9 * P @ v
    for meth in ("q", "dyna"):
        r = js(f"""const g = {json.dumps(g)}; const m = A.build(g); const L = A.learner(m, {meth!r}, {{ eps: 1, alpha: 0.5, n: 10, maxSteps: 200 }}, 5);
for (let e = 0; e < (L.method === 'dyna' ? 600 : 6000); e++) L.episode(); out = Array.from(L.Q);""")
        Q = np.array(r).reshape(-1, 4)[S]
        err = np.max(np.abs(Q - Qstar))
        assert err < 1e-6, f"{meth}: max |Q - Q*| = {err:.2e} after training with a random behaviour policy"


def test_monte_carlo_first_visit_averages(js):
    r = js("""const g = A.fromPreset('rn43'); const m = A.build(g); const L = A.learner(m, 'mc', { eps: 0.3, maxSteps: 300 }, 11);
const eps = []; let cur = [];
for (let i = 0; i < 20000 && L.ep < 300; i++) { const x = L.step(); cur.push([x.s, x.a, x.r]); if (x.ended) { eps.push(cur); cur = []; } }
out = { eps, Q: Array.from(L.Q), gamma: g.gamma };""")
    gam = r["gamma"]
    tot, cnt = {}, {}
    for ep in r["eps"]:
        G, first = 0.0, {}
        for t, (s, a, _) in enumerate(ep):
            first.setdefault((s, a), t)
        for t in range(len(ep) - 1, -1, -1):
            s, a, rew = ep[t]
            G = rew + gam * G
            if first[(s, a)] == t:
                tot[(s, a)] = tot.get((s, a), 0) + G
                cnt[(s, a)] = cnt.get((s, a), 0) + 1
    Q = np.array(r["Q"]).reshape(-1, 4)
    err = max(abs(Q[s, a] - tot[(s, a)] / cnt[(s, a)]) for (s, a) in tot)
    assert err < 1e-9, f"first-visit Monte Carlo is not the average of first-visit returns ({err:.2e})"


def test_expected_sarsa_uses_the_behaviour_policy(js):
    r = js("""const g = A.fromPreset('maze'); const m = A.build(g);
const L = A.learner(m, 'esarsa', { eps: 0.4, decay: 0.99, alpha: 0.3 }, 2); const chk = [];
for (let i = 0; i < 3000; i++) { const e = L.epsNow(); L.step(); const x = L.lastAny;
  if (!x.term) { const q2 = [0,1,2,3].map(a => (x.s2 === x.s && a === x.a) ? x.old : L.Q[x.s2 * 4 + a]); chk.push([x.target, x.r, e, g.gamma, ...q2]); } }
out = chk;""")
    rows = np.array(r, float)
    for row in rows:
        target, rew, eps, gam, q2 = row[0], row[1], row[2], row[3], row[4:8]
        best = np.flatnonzero(q2 >= q2.max() - 1e-12)
        pi = np.full(4, eps / 4)
        pi[best] += (1 - eps) / len(best)
        assert abs(target - (rew + gam * pi @ q2)) < 1e-9, "expected SARSA target is not r + gamma sum_a pi(a|s') Q(s', a)"


# ---------- the explain modes (Detective, Storyteller, Showdown, Guess first) ----------

def test_backup_parts_add_up(js):
    """Detective / Storyteller (dynamic programming): V(s) = sum_a w(a) [R(a) + gamma F(a)], every part recomputed."""
    for key, over in [("rn43", {}), ("maze", {}), ("cliff", {"slip": 0.1}), ("windy", {"slip": 0.2, "gamma": 0.9}), ("classic", {})]:
        g = preset(js, key, **over)
        S, P, R = model(g)
        r = js(f"""const g = {json.dumps(g)}; const m = A.build(g);
let V = new Float64Array(m.n); for (let i = 0; i < 4; i++) V = A.viSweep(m, V).V;   // values part-way, not yet converged
const acts = new Array(m.n).fill(0); m.S.forEach((s, i) => (acts[s] = (i * 7) % 4)); const det = A.detPolicy(m, acts), rnd = A.randomPolicy(m);
out = {{ V: Array.from(V), rows: m.S.map(s => [A.backupParts(m, V, s, 'max'), A.backupParts(m, V, s, rnd[s]), A.backupParts(m, V, s, det[s])].map(p => ({{ total: p.total, w: p.w, acts: p.acts.map(x => [x.R, x.F, x.q, x.rew, x.fut]) }}))) }};""")
        gam, V = g["gamma"], np.array(r["V"])
        v = V[S]
        for i, s in enumerate(S):
            Q = R[i] + gam * P[i] @ v
            for k, part in enumerate(r["rows"][i]):
                a = np.array(part["acts"])
                assert np.allclose(a[:, 0], R[i], atol=1e-12), f"{key} cell {s}: reward part R(a) differs from sum p r"
                assert np.allclose(a[:, 1], P[i] @ v, atol=1e-12), f"{key} cell {s}: landing value F(a) differs from sum p V(s')"
                assert np.allclose(a[:, 2], Q, atol=1e-12), f"{key} cell {s}: Q(s,a) differs from R + gamma F"
                w = np.array(part["w"])
                assert abs((a[:, 3] + a[:, 4]).sum() - part["total"]) < 1e-12, f"{key} cell {s}: the parts do not add up to V(s)"
                want = Q.max() if k == 0 else w @ Q
                assert abs(part["total"] - want) < 1e-8, f"{key} cell {s}: total {part['total']} vs {want}"
                assert abs(w.sum() - 1) < 1e-12, f"{key} cell {s}: weights must sum to 1"


def test_td_parts_add_up_and_snapshot(js):
    """Detective / Storyteller (learning): every record's target, bootstrap value and the three parts of Q_new.

    For the one-update-per-step methods the Q table is replayed in Python from the records, which checks that the
    record's Q_old and Q(s', .) are the values in the table at that moment (s' can be s after a wall bump)."""
    for meth, key in [("q", "cliff"), ("sarsa", "cliff"), ("esarsa", "maze"), ("q", "rn43"), ("sarsa", "windy")]:
        r = js(f"""const g = A.fromPreset({key!r}); g.slip = Math.max(g.slip, 0.1); const m = A.build(g);
const L = A.learner(m, {meth!r}, {{ eps: 0.3, decay: 0.995, alpha: 0.4 }}, 3); const recs = []; let prev = null;
for (let i = 0; i < 3000; i++) {{ L.step(); const x = L.lastAny; if (x && x !== prev) {{ prev = x; const p = A.tdParts(x, g.gamma);
  recs.push([x.s, x.a, x.s2, x.r, x.term ? 1 : 0, x.old, x.neu, x.alpha, x.target, x.nx, x.eps, x.a2 == null ? -1 : x.a2, ...x.q2, p.keep, p.rew, p.fut, p.total, p.delta, p.step]); }} }}
out = {{ recs, n: m.n, gamma: g.gamma }};""")
        gam, Q = r["gamma"], np.zeros((r["n"], 4))
        for row in r["recs"]:
            s, a, s2, rew, term, old, neu, al, target, nx, eps, a2 = row[:12]
            q2, (keep, rp, fut, tot, delta, step) = np.array(row[12:16]), row[16:22]
            s, a, s2, a2 = int(s), int(a), int(s2), int(a2)
            assert abs(old - Q[s, a]) < 1e-12, f"{meth} {key}: Q_old in the record is not the table's value"
            if not term:
                assert np.allclose(q2, Q[s2], atol=1e-12), f"{meth} {key}: Q(s', .) in the record is not the table before the update"
                if meth == "q":
                    want = q2.max()
                elif meth == "sarsa":
                    want = q2[a2]
                else:
                    best = np.flatnonzero(q2 >= q2.max() - 1e-12)
                    pi = np.full(4, eps / 4)
                    pi[best] += (1 - eps) / len(best)
                    want = pi @ q2
                assert abs(nx - want) < 1e-12, f"{meth} {key}: bootstrap value {nx} vs {want}"
            else:
                assert nx == 0, f"{meth} {key}: a terminal next state must bootstrap 0"
            assert abs(target - (rew + gam * nx)) < 1e-12, f"{meth} {key}: target is not r + gamma x"
            assert abs(keep - (1 - al) * old) < 1e-12 and abs(rp - al * rew) < 1e-12 and abs(fut - al * gam * nx) < 1e-12, f"{meth} {key}: parts"
            assert abs(keep + rp + fut - neu) < 1e-9 and abs(tot - neu) < 1e-9, f"{meth} {key}: (1-a)Q_old + a r + a gamma x = {tot} is not Q_new = {neu}"
            assert abs(delta - (target - old)) < 1e-12 and abs(step - al * (target - old)) < 1e-12, f"{meth} {key}: TD error"
            Q[s, a] = old + al * (target - old)
    # Dyna-Q planning updates and Monte Carlo: the parts still add up and the target is r + gamma x
    for meth in ("dyna", "mc"):
        r = js(f"""const g = A.fromPreset('maze'); const m = A.build(g); const L = A.learner(m, {meth!r}, {{ eps: 0.3, alpha: 0.3, n: 8, maxSteps: 300 }}, 5);
const rows = []; let seen = 0; for (let e = 0; e < 40; e++) {{ L.episode(); L.last.forEach(x => {{ if (x && x.n > seen) {{ const p = A.tdParts(x, g.gamma); rows.push([x.old, x.neu, x.alpha, x.r, x.target, x.nx, p.total, x.kind === 'plan' ? 1 : 0]); }} }}); seen = L.updates; }}
out = {{ rows, gamma: g.gamma }};""")
        rows = np.array(r["rows"], float)
        assert len(rows) > 50, f"{meth}: too few updates to check"
        if meth == "dyna":
            assert rows[:, 7].sum() > 10, "dyna: planning updates should be among the records"
        assert np.allclose(rows[:, 4], rows[:, 3] + r["gamma"] * rows[:, 5], atol=1e-12), f"{meth}: target is not r + gamma x"
        assert np.allclose(rows[:, 6], rows[:, 1], atol=1e-9), f"{meth}: the three parts do not add up to Q_new"
        assert np.allclose(rows[:, 1], rows[:, 0] + rows[:, 2] * (rows[:, 4] - rows[:, 0]), atol=1e-12), f"{meth}: Q_new is not Q_old + alpha delta"


def test_policy_diff_and_guess_answer(js):
    """Showdown: the cells where two learners' greedy actions share nothing; Guess first: the accepted answers."""
    r = js("""const g = A.fromPreset('cliff'); const m = A.build(g);
const a = A.learner(m, 'sarsa', { eps: 0.1, alpha: 0.5 }, 1), b = A.learner(m, 'q', { eps: 0.1, alpha: 0.5 }, 1);
for (let e = 0; e < 400; e++) { a.episode(); b.episode(); }
out = { S: m.S, QA: Array.from(a.Q), QB: Array.from(b.Q), diff: A.policyDiff(m, a.qs, b.qs),
  g1: A.guessAnswer([1, 2, 2, 0]), g2: A.guessAnswer([0, 0, 0, 0]), g3: A.guessAnswer([-3, -1, -2, -5]) };""")
    QA, QB = np.array(r["QA"]).reshape(-1, 4), np.array(r["QB"]).reshape(-1, 4)

    def best(q):
        m = q.max()
        return set(np.flatnonzero(q >= m - 1e-9 * max(1, abs(m))))
    want = [s for s in r["S"] if not (best(QA[s]) & best(QB[s]))]
    assert r["diff"] == want, f"cells where the greedy actions disagree: {r['diff']} vs {want}"
    assert len(want) > 0, "after 400 episodes on the cliff SARSA and Q-learning should disagree somewhere"
    assert r["g1"] == [1, 2] and r["g2"] is None and r["g3"] == [1], "guess answers: ties are all accepted, a four-way tie is no question"


def test_greedy_route_on_the_cliff(js):
    """Showdown reports how many moves each greedy route takes: the optimal route along the edge is the shortest path."""
    r = js("""const g = A.fromPreset('cliff'); const m = A.build(g); const V = A.solveVI(m, 1e-12).V;
const path = A.greedyPath(m, s => A.qRow(m, V, s), g.start, 200); out = { path, W: g.W, H: g.H, t: g.t, start: g.start };""")
    W, H, t = r["W"], r["H"], r["t"]
    goal = t.index(3)
    dist, frontier = {r["start"]: 0}, [r["start"]]
    while frontier:   # breadth-first search over safe cells
        nxt = []
        for s in frontier:
            x, y = s % W, s // W
            for dx, dy in zip(DX, DY):
                nx, ny = x + dx, y + dy
                if 0 <= nx < W and 0 <= ny < H and t[ny * W + nx] in (0, 3) and ny * W + nx not in dist:
                    dist[ny * W + nx] = dist[s] + 1
                    nxt.append(ny * W + nx)
        frontier = nxt
    assert r["path"][-1] == goal and len(r["path"]) - 1 == dist[goal], f"greedy route {len(r['path']) - 1} moves, shortest {dist[goal]}"
