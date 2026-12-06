/* Grid world lab: the algorithms, with no DOM, so tools/check_playgrounds.py can test them in node.
   One transition function (outcomes) feeds both the dynamic programming sweeps and the sampler of the
   learning agents, so the two can never disagree. The page (rl.js) draws and explains from these objects.

   A grid: { W, H, t: [cell type], r: [reward of a terminal cell], start, wind: [per column, 0..2],
             slip, step, gamma, pitReset }
   cell types: 0 empty, 1 wall, 2 pit, 3 goal. Cells are numbered s = y * W + x, y = 0 at the top.
   Actions: 0 up, 1 right, 2 down, 3 left. Rewards arrive on entering a cell: a goal or pit gives its own
   reward, every other cell the step reward. Terminal states are worth 0 (nothing comes after them). */
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const A = factory(node ? require('./pgmath.js') : root.PGM);
  if (node) module.exports = A; else (root.PGA = root.PGA || {}).rl = A;
})(typeof self !== 'undefined' ? self : this, function (M) {
  'use strict';
  const DIRS = [[0, -1], [1, 0], [0, 1], [-1, 0]];
  const ANAME = ['up', 'right', 'down', 'left'];
  const EMPTY = 0, WALL = 1, PIT = 2, GOAL = 3;
  const TIE = 1e-9;

  /* ---------- presets ---------- */
  // map rows: '.' empty, '#' wall, 'P' pit, 'G' goal, 'S' start; rewards: goal/pit reward (or per-cell list)
  const PRESETS = {
    classic: { name: 'Small 4 × 4 classic (Sutton & Barto)', rows: ['G...', '....', '....', '...G'], goal: -1, pit: -1, step: -1, gamma: 1, slip: 0, start: [1, 1],
      note: 'Every move costs −1 and the two shaded corners end the episode. Evaluate the random policy to get the textbook values (−14, −20, −22).' },
    rn43: { name: '4 × 3 world (Russell & Norvig)', rows: ['...G', '.#.P', 'S...'], goal: 1, pit: -1, step: -0.04, gamma: 1, slip: 0.2,
      note: 'Moves go the intended way with probability 0.8 and sideways with 0.1 each. The −1 pit sits next to the +1 goal.' },
    cliff: { name: 'Cliff walking', rows: ['............', '............', '............', 'SPPPPPPPPPPG'], goal: -1, pit: -100, step: -1, gamma: 1, slip: 0, pitReset: true,
      note: 'Each step costs −1; stepping off the cliff costs −100 and sends you back to the start. Compare SARSA with Q-learning.' },
    windy: { name: 'Windy grid world', rows: ['..........', '..........', '..........', 'S......G..', '..........', '..........', '..........'], wind: [0, 0, 0, 1, 1, 1, 2, 2, 1, 0], goal: -1, step: -1, gamma: 1, slip: 0,
      note: 'The wind pushes you up by the number under each column. Each step costs −1.' },
    rooms: { name: 'Four rooms', rows: ['#############', '#.....#.....#', '#.....#.....#', '#...........#', '#.....#.....#', '#.....#.....#', '##.####.....#', '#.....###.###', '#.....#.....#', '#.....#.....#', '#...........#', '#S....#....G#', '#############'], goal: 1, step: 0, gamma: 0.95, slip: 0,
      note: 'Four rooms joined by narrow doors. Only the goal pays (+1); the discount γ makes shorter paths worth more.' },
    maze: { name: 'Maze with traps', rows: ['S.#.....#.', '..#.##.P#.', '.##..#....', '....P#.##.', '.##.##..#.', '.#....#.#.', '.#.##.#P..', '...#....#G'], goal: 1, pit: -1, step: -0.04, gamma: 0.97, slip: 0.1,
      note: 'Pits (−1) line the corridors and moves slip sideways 10% of the time, so the safest path is not always the shortest.' },
    empty: { name: 'Empty 8 × 6 (draw your own)', rows: ['........', '........', '........', '........', '........', 'S......G'], goal: 1, step: -0.04, gamma: 0.95, slip: 0,
      note: 'An empty room: paint walls, pits, goals and wind columns yourself.' }
  };
  function fromPreset(key) {
    const p = PRESETS[key] || PRESETS.classic, H = p.rows.length, W = p.rows[0].length, t = [], r = [];
    let start = -1;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const c = p.rows[y][x], s = y * W + x;
      t.push(c === '#' ? WALL : c === 'P' ? PIT : c === 'G' ? GOAL : EMPTY);
      r.push(c === 'P' ? (p.pit == null ? -1 : p.pit) : c === 'G' ? (p.goal == null ? 1 : p.goal) : 0);
      if (c === 'S') start = s;
    }
    if (p.start) start = p.start[1] * W + p.start[0];
    const g = { W, H, t, r, start, wind: p.wind ? p.wind.slice() : new Array(W).fill(0), slip: p.slip || 0, step: p.step == null ? -0.04 : p.step, gamma: p.gamma == null ? 0.95 : p.gamma, pitReset: !!p.pitReset };
    fixStart(g);
    return g;
  }
  function fixStart(g) {
    if (g.start >= 0 && g.start < g.t.length && g.t[g.start] === EMPTY) return;
    g.start = g.t.findIndex(v => v === EMPTY);
  }
  const clone = g => ({ W: g.W, H: g.H, t: g.t.slice(), r: g.r.slice(), start: g.start, wind: g.wind.slice(), slip: g.slip, step: g.step, gamma: g.gamma, pitReset: g.pitReset });

  // a compact text form of an edited grid for shareable links
  function encode(g) {
    const ch = g.t.map((v, s) => (s === g.start ? 'S' : '.xPG'[v])).join('');   // x: wall (a letter keeps links short)
    const rw = g.t.map((v, s) => (v === PIT || v === GOAL ? +g.r[s].toFixed(2) : null)).filter(v => v !== null).join('_');
    return `${g.W}x${g.H}~${ch}~${g.wind.join('')}~${rw}`;
  }
  function decode(str, base) {
    try {
      const [wh, ch, wind, rw] = String(str).split('~'), [W, H] = wh.split('x').map(Number);
      if (!(W >= 2 && H >= 1 && W <= 20 && H <= 16) || ch.length !== W * H) return null;
      const g = clone(base || fromPreset('empty')); g.W = W; g.H = H; g.t = []; g.r = []; g.start = -1;
      const rs = rw ? rw.split('_').map(Number) : [];
      let k = 0;
      for (let s = 0; s < W * H; s++) {
        const c = ch[s]; g.t.push(c === 'x' || c === '#' ? WALL : c === 'P' ? PIT : c === 'G' ? GOAL : EMPTY);
        g.r.push(c === 'P' || c === 'G' ? (isFinite(rs[k]) ? rs[k++] : (k++, c === 'G' ? 1 : -1)) : 0);
        if (c === 'S') g.start = s;
      }
      g.wind = Array.from({ length: W }, (_, x) => Math.min(2, Math.max(0, +(wind || '')[x] || 0)));
      fixStart(g);
      return g;
    } catch (e) { return null; }
  }

  /* ---------- the transition function ---------- */
  const isTerminal = (g, s) => g.t[s] === GOAL || (g.t[s] === PIT && !g.pitReset);
  // a state is a cell the agent can stand in: not a wall, and not a pit that throws you back to the start
  const isState = (g, s) => g.t[s] !== WALL && !(g.t[s] === PIT && g.pitReset);
  function moveFrom(g, s, d) {
    const x = s % g.W, y = Math.floor(s / g.W);
    let nx = x + DIRS[d][0], ny = y + DIRS[d][1];
    if (nx < 0 || ny < 0 || nx >= g.W || ny >= g.H || g.t[ny * g.W + nx] === WALL) { nx = x; ny = y; }
    // the wind of the column you leave pushes you up, one cell at a time, stopped by walls and the edge
    for (let k = 0; k < (g.wind[x] || 0); k++) { if (ny - 1 < 0 || g.t[(ny - 1) * g.W + nx] === WALL) break; ny--; }
    return ny * g.W + nx;
  }
  // every outcome of taking action a in state s: [{ s2, p, r, term, dir }], duplicates merged
  function outcomes(g, s, a) {
    const slip = g.slip || 0, list = [];
    const tries = slip > 0 ? [[a, 1 - slip], [(a + 1) % 4, slip / 2], [(a + 3) % 4, slip / 2]] : [[a, 1]];
    for (const [d, p] of tries) {
      if (p <= 0) continue;
      let s2 = moveFrom(g, s, d), r = g.step, term = false, fell = false;
      if (g.t[s2] === GOAL) { r = g.r[s2]; term = true; }
      else if (g.t[s2] === PIT) { r = g.r[s2]; if (g.pitReset) { fell = s2; s2 = g.start; } else term = true; }
      const same = list.find(o => o.s2 === s2 && o.r === r && o.term === term && o.fell === fell);
      if (same) { same.p += p; same.dirs.push(d); } else list.push({ s2, p, r, term, fell, dirs: [d] });
    }
    return list;
  }
  // the model the methods share: states, terminal flags and every outcome list
  function build(g) {
    const n = g.W * g.H, S = [], out = new Array(n), active = new Uint8Array(n), term = new Uint8Array(n);
    for (let s = 0; s < n; s++) {
      if (!isState(g, s)) continue;
      active[s] = 1;
      if (isTerminal(g, s)) { term[s] = 1; continue; }
      S.push(s); out[s] = [0, 1, 2, 3].map(a => outcomes(g, s, a));
    }
    return { g, n, S, out, active, term, gamma: g.gamma };
  }

  /* ---------- dynamic programming ---------- */
  // Q(s, a) = Σ_s' p(s'|s,a) [ r + γ V(s') ], with V(terminal) = 0; returns each action's terms too
  function backup(mdp, V, s) {
    const gam = mdp.gamma;
    return mdp.out[s].map(list => {
      const terms = list.map(o => ({ s2: o.s2, p: o.p, r: o.r, term: o.term, fell: o.fell, v: o.term ? 0 : V[o.s2], dirs: o.dirs }));
      return { q: terms.reduce((t, o) => t + o.p * (o.r + gam * o.v), 0), terms };
    });
  }
  const qRow = (mdp, V, s) => backup(mdp, V, s).map(b => b.q);
  function bestSet(qs, tol) { const m = Math.max(...qs), t = tol == null ? TIE * Math.max(1, Math.abs(m)) : tol; const B = []; qs.forEach((q, a) => { if (q >= m - t) B.push(a); }); return B; }
  // one synchronous sweep of policy evaluation: V_{k+1}(s) = Σ_a π(a|s) Q_k(s, a)
  function evalSweep(mdp, V, pi) {
    const V2 = new Float64Array(mdp.n); let delta = 0;
    for (const s of mdp.S) { const q = qRow(mdp, V, s); let v = 0; for (let a = 0; a < 4; a++) v += pi[s][a] * q[a]; V2[s] = v; delta = Math.max(delta, Math.abs(v - V[s])); }
    return { V: V2, delta };
  }
  // one synchronous sweep of value iteration: V_{k+1}(s) = max_a Q_k(s, a)
  function viSweep(mdp, V) {
    const V2 = new Float64Array(mdp.n); let delta = 0;
    for (const s of mdp.S) { const v = Math.max(...qRow(mdp, V, s)); V2[s] = v; delta = Math.max(delta, Math.abs(v - V[s])); }
    return { V: V2, delta };
  }
  // the greedy policy of V, splitting ties evenly
  function greedyPolicy(mdp, V, tol) {
    const pi = new Array(mdp.n).fill(null);
    for (const s of mdp.S) { const B = bestSet(qRow(mdp, V, s), tol); pi[s] = [0, 1, 2, 3].map(a => (B.includes(a) ? 1 / B.length : 0)); }
    return pi;
  }
  function randomPolicy(mdp) { const pi = new Array(mdp.n).fill(null); for (const s of mdp.S) pi[s] = [0.25, 0.25, 0.25, 0.25]; return pi; }
  function detPolicy(mdp, acts) { const pi = new Array(mdp.n).fill(null); for (const s of mdp.S) { const a = acts[s] == null ? 0 : acts[s]; pi[s] = [0, 1, 2, 3].map(k => (k === a ? 1 : 0)); } return pi; }
  // exact evaluation: (I − γ P_π) v = r_π over the non-terminal states (terminal states contribute 0)
  function evalExact(mdp, pi) {
    const S = mdp.S, idx = new Map(S.map((s, i) => [s, i])), m = S.length, A2 = M.zeros(m, m), b = M.zeros(m);
    S.forEach((s, i) => {
      A2[i][i] += 1;
      for (let a = 0; a < 4; a++) { const w = pi[s][a]; if (!w) continue; for (const o of mdp.out[s][a]) { b[i] += w * o.p * o.r; if (!o.term) A2[i][idx.get(o.s2)] -= mdp.gamma * w * o.p; } }
    });
    const v = M.solve(A2, b), V = new Float64Array(mdp.n);
    S.forEach((s, i) => (V[s] = v[i]));
    if (![...v].every(isFinite)) throw new Error('no finite solution');
    return V;
  }
  // the backup of one cell split into what adds up (the explain modes draw these numbers):
  //   V(s) = Σ_a w(a) [ R(a) + γ F(a) ],  R(a) = Σ_s' p r (reward on the move),  F(a) = Σ_s' p V(s') (where you land)
  // w: the policy's weights π(·|s), or 'max' (value iteration: the greedy actions share weight 1, so the sum is max_a Q)
  function backupParts(mdp, V, s, w) {
    const b = backup(mdp, V, s), gam = mdp.gamma, q = b.map(x => x.q);
    if (!Array.isArray(w)) { const B = bestSet(q); w = [0, 1, 2, 3].map(a => (B.includes(a) ? 1 / B.length : 0)); }
    const acts = b.map((x, a) => {
      const R = x.terms.reduce((t, o) => t + o.p * o.r, 0), F = x.terms.reduce((t, o) => t + o.p * o.v, 0);
      return { a, w: w[a], R, F, q: x.q, rew: w[a] * R, fut: w[a] * gam * F, terms: x.terms };
    });
    return { acts, w, q, best: bestSet(q), total: acts.reduce((t, x) => t + x.w * x.q, 0) };
  }
  // one update record split into what adds up: Q_new = (1 − α) Q_old + α r + α γ x, x the value it bootstrapped from
  // (Monte Carlo: the return after that step), so the target is r + γ x and the step is α (target − Q_old)
  function tdParts(rec, gamma) {
    const al = rec.alpha, keep = (1 - al) * rec.old, rew = al * rec.r, fut = al * gamma * rec.nx;
    return { keep, rew, fut, total: keep + rew + fut, delta: rec.target - rec.old, step: al * (rec.target - rec.old) };
  }
  // the cells where two value tables send you different ways: no greedy action in common
  function policyDiff(mdp, qa, qb) {
    const out = [];
    for (const s of mdp.S) { const A1 = bestSet(qa(s)), B1 = bestSet(qb(s)); if (!A1.some(a => B1.includes(a))) out.push(s); }
    return out;
  }
  // the answer of "which way does the policy go here?": the greedy actions of a Q row, or null when all four tie
  function guessAnswer(q) { const B = bestSet(q); return B.length === 4 ? null : B; }
  function solveVI(mdp, tol, maxSweeps) {
    let V = new Float64Array(mdp.n), k = 0, d = Infinity;
    for (; k < (maxSweeps || 100000) && d > (tol || 1e-12); k++) { const r = viSweep(mdp, V); V = r.V; d = r.delta; }
    return { V, sweeps: k, delta: d };
  }
  // policy iteration, one visible move at a time: evaluation sweeps (or one exact solve), then one improvement
  function policyIteration(mdp, o) {
    o = o || {};
    const st = { phase: 'eval', V: new Float64Array(mdp.n), pi: o.pi || randomPolicy(mdp), iter: 0, sweeps: 0, totalSweeps: 0, delta: Infinity, changed: [], tol: o.tol || 1e-9, exact: !!o.exact, done: false, history: [] };
    st.step = function () {
      if (st.done) return false;
      if (st.phase === 'eval') {
        if (st.exact) { try { st.V = evalExact(mdp, st.pi); st.delta = 0; } catch (e) { st.error = 'This policy never reaches a terminal state from some cell, so with γ = 1 its values are infinite.'; st.done = true; return false; } st.sweeps = 1; st.totalSweeps++; st.phase = 'improve'; return true; }
        const r = evalSweep(mdp, st.V, st.pi); st.V = r.V; st.delta = r.delta; st.sweeps++; st.totalSweeps++;
        st.history.push(r.delta);
        if (r.delta < st.tol || st.sweeps >= (o.maxSweeps || 5000)) st.phase = 'improve';
        return true;
      }
      // improvement: act greedily with respect to V_π; keep the old choice wherever it is already among the best
      const nu = new Array(mdp.n).fill(null), changed = [];
      for (const s of mdp.S) {
        const q = qRow(mdp, st.V, s), B = bestSet(q, 1e-7 * Math.max(1, Math.abs(Math.max(...q))));
        const old = st.pi[s], oldSet = [0, 1, 2, 3].filter(a => old[a] > 0);
        const keep = oldSet.every(a => B.includes(a)) && oldSet.length === B.length;
        nu[s] = keep ? old : [0, 1, 2, 3].map(a => (B.includes(a) ? 1 / B.length : 0));
        if (!keep) changed.push(s);
      }
      st.pi = nu; st.changed = changed; st.iter++; st.sweeps = 0;
      if (!changed.length) { st.done = true; st.phase = 'done'; return false; }
      st.phase = 'eval';
      return true;
    };
    return st;
  }

  /* ---------- learning agents ---------- */
  const METHODS = {
    mc: 'Monte Carlo control (first visit)', sarsa: 'SARSA', esarsa: 'Expected SARSA', q: 'Q-learning', dyna: 'Dyna-Q'
  };
  // ε-greedy probabilities over the four actions, ties among the greedy actions split evenly
  function epsGreedy(qs, eps) {
    const B = bestSet(qs, 1e-12);
    return [0, 1, 2, 3].map(a => eps / 4 + (B.includes(a) ? (1 - eps) / B.length : 0));
  }
  function pick(p, u) { let c = 0; for (let a = 0; a < p.length; a++) { c += p[a]; if (u < c) return a; } return p.length - 1; }
  // the three one-step targets for the same transition (s, a, r, s', a'): what each method would bootstrap from
  function targets(Qs2, r, gamma, term, a2, eps) {
    if (term) return { sarsa: r, q: r, exp: r, probs: null };
    const probs = epsGreedy(Qs2, eps);
    return { sarsa: a2 == null ? NaN : r + gamma * Qs2[a2], q: r + gamma * Math.max(...Qs2), exp: r + gamma * probs.reduce((t, p, k) => t + p * Qs2[k], 0), probs };
  }

  function learner(mdp, method, o, seed) {
    o = Object.assign({ alpha: 0.5, eps: 0.1, decay: 1, epsMin: 0, n: 5, q0: 0, maxSteps: 500 }, o || {});
    const g = mdp.g, n = mdp.n, gam = mdp.gamma, rnd = M.rng(seed || 1), plan = M.rng((seed || 1) * 7919 + 13);
    const L = {
      method, o, Q: new Float64Array(n * 4).fill(o.q0), visits: new Uint32Array(n), NSA: new Uint32Array(n * 4),
      ep: 0, s: -1, a: null, t: 0, G: 0, traj: [], trail: [], returns: [], lengths: [], truncated: [], last: new Array(n * 4).fill(null),
      lastAny: null, lastAt: new Array(n).fill(null), hist: new Array(n * 4).fill(null), model: new Map(), seen: [], updates: 0, steps: 0
    };
    for (let s = 0; s < n; s++) if (mdp.term[s]) for (let a = 0; a < 4; a++) L.Q[s * 4 + a] = 0;   // terminal states bootstrap 0
    const qs = s => [L.Q[s * 4], L.Q[s * 4 + 1], L.Q[s * 4 + 2], L.Q[s * 4 + 3]];
    L.qs = qs;
    L.epsNow = () => Math.max(o.epsMin, o.eps * Math.pow(o.decay, L.ep));
    L.probs = s => epsGreedy(qs(s), L.epsNow());
    const act = s => pick(L.probs(s), rnd());
    const sample = (s, a) => { const list = mdp.out[s][a], u = rnd(); let c = 0; for (const x of list) { c += x.p; if (u < c) return x; } return list[list.length - 1]; };
    const remember = (k, v) => { const h = L.hist[k] || (L.hist[k] = []); h.push(v); if (h.length > 160) h.splice(0, h.length - 160); };
    function update(rec) {
      const k = rec.s * 4 + rec.a; rec.old = L.Q[k];
      rec.neu = rec.old + rec.alpha * (rec.target - rec.old);
      L.Q[k] = rec.neu; L.updates++; rec.n = L.updates;
      L.last[k] = rec; L.lastAny = rec; L.lastAt[rec.s] = rec; remember(k, rec.neu);
    }
    L.start = function () { if (g.start < 0 || !mdp.out[g.start]) { L.s = -1; return false; } L.s = g.start; L.t = 0; L.G = 0; L.traj = []; L.trail = [g.start]; L.a = null; L.visits[g.start]++; };
    // one step of the agent in the world; returns what happened
    L.step = function () {
      if (L.s < 0 || !mdp.out[L.s]) { if (L.start() === false) return { ended: true, none: true }; }
      const s = L.s, eps = L.epsNow();
      const a = L.a != null ? L.a : act(s);
      const x = sample(s, a), r = x.r, s2 = x.s2, term = x.term;
      L.t++; L.steps++; L.G += r; L.visits[s2]++; L.NSA[s * 4 + a]++; L.trail.push(s2);
      if (L.trail.length > 400) L.trail.shift();
      const Qs2 = term ? [0, 0, 0, 0] : qs(s2);
      let a2 = null;
      const base = { s, a, r, s2, term, fell: x.fell, ep: L.ep, t: L.t, alpha: o.alpha, eps };
      // every record keeps what it bootstrapped from: q2 = Q(s', ·) before the update (s' can be s), nx = the value used
      if (method === 'sarsa') {
        if (!term) a2 = act(s2);
        const T = targets(Qs2, r, gam, term, a2, eps);
        update(Object.assign(base, { kind: 'sarsa', a2, target: T.sarsa, T, q2: Qs2, nx: term ? 0 : Qs2[a2] }));
      } else if (method === 'q' || method === 'dyna' || method === 'esarsa') {
        const T = targets(Qs2, r, gam, term, null, eps), es = method === 'esarsa';
        const rec = Object.assign(base, { kind: es ? 'esarsa' : 'q', target: es ? T.exp : T.q, T, q2: Qs2, nx: term ? 0 : es ? T.probs.reduce((t, p, k) => t + p * Qs2[k], 0) : Math.max(...Qs2) });
        update(rec);
        if (!term) { a2 = act(s2); rec.a2 = a2; rec.T.sarsa = r + gam * Qs2[a2]; }
        if (method === 'dyna') {
          const k = s * 4 + a;
          if (!L.model.has(k)) L.seen.push(k);
          L.model.set(k, { r, s2, term });
          for (let i = 0; i < o.n; i++) {
            const kk = L.seen[Math.floor(plan() * L.seen.length)], mm = L.model.get(kk), ps = Math.floor(kk / 4), pa = kk % 4;
            const Qp = mm.term ? [0, 0, 0, 0] : qs(mm.s2), tg = mm.term ? mm.r : mm.r + gam * Math.max(...Qp);
            update({ s: ps, a: pa, r: mm.r, s2: mm.s2, term: mm.term, fell: false, ep: L.ep, t: L.t, alpha: o.alpha, eps, kind: 'plan', target: tg, T: targets(Qp, mm.r, gam, mm.term, null, eps), planOf: i + 1, q2: Qp, nx: mm.term ? 0 : Math.max(...Qp) });
          }
          L.lastAny = rec;
        }
      } else {   // Monte Carlo: remember the step; learn when the episode ends
        L.traj.push({ s, a, r });
        if (!term) a2 = act(s2);
      }
      L.a = a2;
      const ended = term || L.t >= o.maxSteps;
      const info = { s, a, r, s2, term, ended, truncated: ended && !term, a2 };
      if (ended) {
        if (method === 'mc') mcLearn(!term);
        L.returns.push(L.G); L.lengths.push(L.t); L.truncated.push(!term);
        L.ep++; L.s = -1; L.a = null; L.lastEp = { G: L.G, t: L.t, truncated: !term };
      } else L.s = s2;
      return info;
    };
    // first-visit Monte Carlo: Q(s,a) ← Q(s,a) + (1/N(s,a)) (G − Q(s,a)), G the return after the first visit.
    // An episode cut off at the step cap still teaches (its returns stop at the cap, which undercounts what would
    // have come next); without this, a greedy policy stuck in a loop would never change. Such updates carry cut: true.
    function mcLearn(cut) {
      const T = L.traj, first = new Map();
      T.forEach((x, t) => { const k = x.s * 4 + x.a; if (!first.has(k)) first.set(k, t); });
      let G = 0;
      for (let t = T.length - 1; t >= 0; t--) {
        const Gn = G;   // the return after this step
        G = T[t].r + gam * G;
        const k = T[t].s * 4 + T[t].a;
        if (first.get(k) !== t) continue;
        L.NSA_mc = L.NSA_mc || new Uint32Array(n * 4);
        L.NSA_mc[k]++;
        update({ s: T[t].s, a: T[t].a, r: T[t].r, s2: t + 1 < T.length ? T[t + 1].s : -1, fell: false, ep: L.ep, t: t + 1, alpha: 1 / L.NSA_mc[k], kind: 'mc', target: G, G, Gn, nx: Gn, q2: null, Nk: L.NSA_mc[k], len: T.length, cut });
      }
    }
    L.episode = function (cap) { let i = 0; do { i++; if (L.step().ended) break; } while (i < (cap || 100000)); };
    L.ok = () => g.start >= 0 && !!mdp.out[g.start];
    L.V = () => { const V = new Float64Array(n); for (const s of mdp.S) V[s] = Math.max(...qs(s)); return V; };
    return L;
  }

  // follow the greedy actions of a value table from the start; stops at a terminal, a repeat, or a cap
  function greedyPath(mdp, qOf, from, cap) {
    const path = [from], seen = new Set([from]); let s = from;
    for (let i = 0; i < (cap || 400); i++) {
      if (!mdp.out[s]) break;
      const q = qOf(s), B = bestSet(q), a = B[0];
      if (a == null || !mdp.out[s][a]) break;
      const list = mdp.out[s][a];
      let best = list[0]; for (const o of list) if (o.p > best.p) best = o;   // the most likely outcome
      const nx = best.fell !== false ? best.fell : best.s2;
      path.push(nx);
      if (best.fell !== false || best.term || seen.has(nx)) break;
      seen.add(nx); s = nx;
    }
    return path;
  }

  return { DIRS, ANAME, EMPTY, WALL, PIT, GOAL, PRESETS, fromPreset, fixStart, clone, encode, decode, isTerminal, isState, moveFrom, outcomes, build, backup, qRow, bestSet, evalSweep, viSweep, greedyPolicy, randomPolicy, detPolicy, evalExact, solveVI, policyIteration, backupParts, tdParts, policyDiff, guessAnswer, METHODS, epsGreedy, pick, targets, learner, greedyPath };
});
