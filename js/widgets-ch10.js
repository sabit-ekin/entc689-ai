/* Chapter 10 simulations (Reinforcement learning, self-study).
     Widgets.c10return  return builder: draw a path in the grid world, set the discount, see every step's discounted reward
     Widgets.c10policy  policy explorer: pick a world and a policy, run episodes, watch the average return approach the expected return
     Widgets.c10sweep   (10.2) policy evaluation, one synchronous sweep at a time
     Widgets.c10vi      (10.2) value iteration with the reward per move and the discount as sliders
     Widgets.c10cliff   (10.3) cliff walking: SARSA and Q-learning learning side by side, greedy routes and reward curves
     Widgets.c10qlearn  (10.3) Q-learning on the slippery grid world: the Q-table filling in, compared with q* of 10.2
     Widgets.c10replay  (10.4) the replay memory: steps go in, a mini-batch comes out, random or the latest in order
     Widgets.c10dqn     (10.4) a small Q-network on a continuous corridor, with experience replay and a target network as switches
     Widgets.c10reinforce (10.5) REINFORCE on a four-armed bandit, 100 runs, with or without a baseline, three step sizes
     Widgets.c10ppo     (10.5) one term of PPO's clipped objective: drag the ratio, flip the advantage, change epsilon
     Widgets.c10hack    (10.6) reward design: a bonus by the goal that the agent hacks, and the same bonus as potential-based shaping
     Widgets.c10sim2real (10.6) a cart controller trained on one simulator or on 12 randomized ones, run on a changed cart
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   The grid world is Section 3.2's (Widgets.c3clib in widgets-ch03c.js: layout, rewards, the deterministic step and the
   seeded generator); this file adds the slippery rule, policies, returns and exact policy evaluation in W.c10lib, which
   node can test:  require('./widgets-ch03c.js'); require('./widgets-ch10.js') */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const L = () => W.c3clib;            // read lazily: the chapter's script files may load in any order

  /* ---------------- pure logic ----------------
     Slippery rule (the same in the Python of Section 10.1): the move goes in the intended direction with probability 0.8
     and in each of the two perpendicular directions with probability 0.1. A move into the wall or the edge leaves the
     agent where it is. The reward depends only on the cell entered: +10 the goal, -10 the pit, -1 any other cell
     (also the cell the agent bumped back into). Entering the goal or the pit ends the episode. */
  const SLIP = [0.8, 0.1, 0.1], MAX_STEPS = 100, GAMMA = 0.9;
  const U = 0, R = 1, D = 2, LF = 3;
  const key = s => s[0] + ',' + s[1];
  function nonTerminal() {
    const { COLS, ROWS, WALL, GOAL, PIT } = L(), out = [];
    for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
      const k = key([c, r]); if (k !== key(WALL) && k !== key(GOAL) && k !== key(PIT)) out.push([c, r]);
    }
    return out;
  }
  // the possible results of action a in state s: [{p, dir, s, r, done, blocked}]
  function outcomes(s, a, slip) {
    const dirs = slip ? [[a, SLIP[0]], [(a + 1) % 4, SLIP[1]], [(a + 3) % 4, SLIP[2]]] : [[a, 1]];
    return dirs.map(([d, p]) => Object.assign({ p, dir: d }, L().step(s, d)));
  }
  // one sampled move: u is a uniform number in [0, 1)
  function slipStep(s, a, slip, u) {
    const d = !slip ? a : u < SLIP[0] ? a : u < SLIP[0] + SLIP[1] ? (a + 1) % 4 : (a + 3) % 4;
    return Object.assign({ dir: d, slipped: d !== a }, L().step(s, d));
  }
  // a policy maps a state key to four action probabilities
  function detPolicy(map) { const P = {}; nonTerminal().forEach(s => { const a = map[key(s)]; P[key(s)] = [0, 1, 2, 3].map(k => (k === a ? 1 : 0)); }); return P; }
  function randomPolicy() { const P = {}; nonTerminal().forEach(s => { P[key(s)] = [0.25, 0.25, 0.25, 0.25]; }); return P; }
  const MIDDLE = { '0,2': R, '1,2': R, '2,2': U, '2,1': U, '2,0': R, '0,1': U, '0,0': R, '1,0': R, '3,2': LF };
  const TOP = { '0,2': U, '0,1': U, '0,0': R, '1,0': R, '2,0': R, '1,2': LF, '2,2': LF, '3,2': LF, '2,1': U };
  function pick(probs, u) { let acc = 0; for (let k = 0; k < 4; k++) { acc += probs[k]; if (u < acc) return k; } return 3; }
  // one episode from the start, at most MAX_STEPS moves (then it is truncated)
  function episode(pol, slip, rnd) {
    let s = L().START.slice(); const steps = [];
    for (let k = 0; k < MAX_STEPS; k++) {
      const a = pick(pol[key(s)], rnd()), o = slipStep(s, a, slip, rnd());
      steps.push({ s, a, dir: o.dir, slipped: o.slipped, ns: o.s, r: o.r, done: o.done, blocked: o.blocked });
      s = o.s; if (o.done) break;
    }
    return steps;
  }
  // the discounted return of a list of rewards R1, R2, ...: G0 = R1 + g R2 + g^2 R3 + ...
  function discounted(rewards, g) { let G = 0; for (let t = rewards.length - 1; t >= 0; t--) G = rewards[t] + g * G; return G; }
  // exact expected return of a policy from every state (iterative policy evaluation; Section 10.2 explains it)
  function evaluate(pol, slip, g = GAMMA, sweeps = 3000) {
    const S = nonTerminal(), V = {}; S.forEach(s => { V[key(s)] = 0; });
    for (let i = 0; i < sweeps; i++) {
      let diff = 0;
      for (const s of S) {
        let v = 0;
        pol[key(s)].forEach((pa, a) => { if (pa) outcomes(s, a, slip).forEach(o => { v += pa * o.p * (o.r + (o.done ? 0 : g * V[key(o.s)])); }); });
        diff = Math.max(diff, Math.abs(v - V[key(s)])); V[key(s)] = v;
      }
      if (diff < 1e-12) break;
    }
    return V;
  }
  /* Section 10.2: dynamic programming. V maps a non-terminal state key to a number (terminal states are worth 0).
     stepR is the reward for entering a plain cell (−1 in the standard world). All sweeps are synchronous: every new
     value is computed from the previous sweep's values, as in the text and the Python of Section 10.2. */
  function zeros() { const V = {}; nonTerminal().forEach(s => { V[key(s)] = 0; }); return V; }
  function qval(V, s, a, slip, g = GAMMA, stepR = -1) {
    let q = 0;
    outcomes(s, a, slip).forEach(o => { q += o.p * ((o.done ? o.r : stepR) + (o.done ? 0 : g * V[key(o.s)])); });
    return q;
  }
  // one synchronous sweep; pol = null means the Bellman optimality backup (value iteration). Returns {V, diff}
  function sweep(V, slip, g = GAMMA, stepR = -1, pol = null) {
    const N = {}; let diff = 0;
    nonTerminal().forEach(s => {
      const k = key(s), qs = [0, 1, 2, 3].map(a => qval(V, s, a, slip, g, stepR));
      N[k] = pol ? pol[k].reduce((acc, pa, a) => acc + pa * qs[a], 0) : Math.max(...qs);
      diff = Math.max(diff, Math.abs(N[k] - V[k]));
    });
    return { V: N, diff };
  }
  // the best actions in s by a one-step look-ahead; ties (within 1e-9) are all returned
  function greedy(V, s, slip, g = GAMMA, stepR = -1) {
    const qs = [0, 1, 2, 3].map(a => qval(V, s, a, slip, g, stepR)), m = Math.max(...qs);
    return { qs, best: qs.map((q, a) => (q >= m - 1e-9 ? a : -1)).filter(a => a >= 0) };
  }
  // sweep until the largest change is below tol (or maxSweeps); returns {V, sweeps}
  function solve(slip, g = GAMMA, stepR = -1, pol = null, tol = 1e-12, maxSweeps = 20000) {
    let V = zeros(), k = 0;
    while (k < maxSweeps) { const r = sweep(V, slip, g, stepR, pol); V = r.V; k++; if (r.diff < tol) break; }
    return { V, sweeps: k };
  }
  // a path drawn by hand: a list of intended moves from the start, deterministic, stops at the goal or the pit
  function walk(moves) {
    let s = L().START.slice(); const steps = [];
    for (const a of moves) { const o = L().step(s, a); steps.push({ s, a, dir: a, ns: o.s, r: o.r, done: o.done, blocked: o.blocked }); s = o.s; if (o.done) break; }
    return steps;
  }
  const PATHS = { short: [R, R, U, U, R], detour: [U, U, R, R, D, D, U, U, R], pit: [R, R, R, U] };

  /* Section 10.3: learning from experience. Q maps a non-terminal state key to four action values. */
  function qStar(slip = true, g = GAMMA, stepR = -1) {
    const V = solve(slip, g, stepR).V, Q = {};
    nonTerminal().forEach(s => { Q[key(s)] = [0, 1, 2, 3].map(a => qval(V, s, a, slip, g, stepR)); });
    return Q;
  }
  const qZeros = () => { const Q = {}; nonTerminal().forEach(s => { Q[key(s)] = [0, 0, 0, 0]; }); return Q; };
  // the index of the largest value, or -1 when the largest is tied
  function argmaxUnique(v) { const m = Math.max(...v), b = v.map((x, i) => (x === m ? i : -1)).filter(i => i >= 0); return b.length === 1 ? b[0] : -1; }
  function randomArgmax(v, rnd) { const m = Math.max(...v), b = v.map((x, i) => (x === m ? i : -1)).filter(i => i >= 0); return b[Math.floor(rnd() * b.length)]; }
  /* one Q-learning episode on the grid world from the start. eps: exploration (1 = random moves); alpha: a number, or
     '1/n' for 1/(number of updates of that value so far); N counts the updates. Returns the steps (as episode()). */
  function qEpisode(Q, N, eps, alpha, slip, rnd, g = GAMMA) {
    let s = L().START.slice(); const steps = [];
    for (let k = 0; k < MAX_STEPS; k++) {
      const ks = key(s), a = rnd() < eps ? Math.floor(rnd() * 4) : randomArgmax(Q[ks], rnd), o = slipStep(s, a, slip, rnd());
      N[ks][a]++;
      const al = alpha === '1/n' ? 1 / N[ks][a] : alpha, target = o.r + (o.done ? 0 : g * Math.max(...Q[key(o.s)]));
      Q[ks][a] += al * (target - Q[ks][a]);
      steps.push({ s, a, dir: o.dir, slipped: o.slipped, ns: o.s, r: o.r, done: o.done, blocked: o.blocked });
      s = o.s; if (o.done) break;
    }
    return steps;
  }
  /* Cliff walking (Sutton and Barto, Example 6.6): 12 x 4 cells, start (0,3), goal (11,3), the cliff (1..10, 3).
     Every move -1; a move into the cliff -100 and back to the start (the episode goes on); gamma = 1. */
  const CLIFF = { W: 12, H: 4, START: [0, 3], GOAL: [11, 3] };
  const isCliff = s => s[1] === 3 && s[0] >= 1 && s[0] <= 10;
  function cliffStep(s, a) {
    const d = L().ACTS[a], n = [Math.min(Math.max(s[0] + d[0], 0), CLIFF.W - 1), Math.min(Math.max(s[1] + d[1], 0), CLIFF.H - 1)];
    if (isCliff(n)) return { s: CLIFF.START.slice(), r: -100, done: false, fell: true };
    return { s: n, r: -1, done: n[0] === CLIFF.GOAL[0] && n[1] === CLIFF.GOAL[1], fell: false };
  }
  const cIdx = s => (s[1] * CLIFF.W + s[0]) * 4;
  // one episode of SARSA ('sarsa') or Q-learning ('q'); Q is a Float64Array of 12 * 4 * 4 values. Returns {sum, falls}
  function cliffEpisode(Q, method, eps, alpha, rnd) {
    const act = s => { const i = cIdx(s), v = [Q[i], Q[i + 1], Q[i + 2], Q[i + 3]]; return rnd() < eps ? Math.floor(rnd() * 4) : randomArgmax(v, rnd); };
    let s = CLIFF.START.slice(), a = act(s), sum = 0, falls = 0;
    for (let k = 0; k < 10000; k++) {
      const o = cliffStep(s, a), a2 = o.done ? 0 : act(o.s), j = cIdx(o.s);
      sum += o.r; falls += o.fell ? 1 : 0;
      const next = o.done ? 0 : method === 'q' ? Math.max(Q[j], Q[j + 1], Q[j + 2], Q[j + 3]) : Q[j + a2];
      Q[cIdx(s) + a] += alpha * (o.r + next - Q[cIdx(s) + a]);
      s = o.s; a = a2; if (o.done) break;
    }
    return { sum, falls };
  }
  // the greedy route from the start (first best action on ties), at most 48 moves
  function cliffGreedy(Q) {
    let s = CLIFF.START.slice(); const path = [s];
    for (let k = 0; k < 48; k++) {
      const i = cIdx(s), v = [Q[i], Q[i + 1], Q[i + 2], Q[i + 3]], o = cliffStep(s, v.indexOf(Math.max(...v)));
      if (o.fell) return { path, ok: false };
      s = o.s; path.push(s); if (o.done) return { path, ok: true };
    }
    return { path, ok: false };
  }
  /* 10.5: REINFORCE on a four-armed bandit (the same rules as tools/figures/fig105.py). Arms with mean rewards
     4.0, 4.4, 4.8, 4.2 and noise of size 1; softmax preferences from 0; the baseline is the average of all earlier
     rewards (0 before the first pull). Returns P(best arm) every 10 pulls and which pulls chose the best arm. */
  const BAND = { MU: [4.0, 4.4, 4.8, 4.2], BEST: 2, T: 1000, EVERY: 10 };
  function gauss(rnd) { let u = 0; while (u === 0) u = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rnd()); }
  function bandRun(alpha, base, rnd) {
    const K = 4, h = [0, 0, 0, 0], p = [0, 0, 0, 0], P = new Float32Array(BAND.T / BAND.EVERY + 1), best = new Uint8Array(BAND.T);
    let avg = 0;
    const soft = () => { const m = Math.max(...h); let z = 0; for (let k = 0; k < K; k++) { p[k] = Math.exp(h[k] - m); z += p[k]; } for (let k = 0; k < K; k++) p[k] /= z; };
    for (let t = 0; t < BAND.T; t++) {
      soft(); if (t % BAND.EVERY === 0) P[t / BAND.EVERY] = p[BAND.BEST];
      let u = rnd(), a = 0; while (a < K - 1 && u >= p[a]) { u -= p[a]; a++; }
      const r = BAND.MU[a] + gauss(rnd), w = alpha * (r - (base ? avg : 0));
      for (let k = 0; k < K; k++) h[k] += w * ((k === a ? 1 : 0) - p[k]);
      avg += (r - avg) / (t + 1); best[t] = a === BAND.BEST ? 1 : 0;
    }
    soft(); P[BAND.T / BAND.EVERY] = p[BAND.BEST];
    return { P, best };
  }

  /* Section 10.6: reward design and sim-to-real. These take a reward function, so qval, sweep and solve keep their signatures. */
  const NEXT = [2, 0];                                   // the cell left of the goal, where the designer pays a bonus
  const isNext = s => s[0] === NEXT[0] && s[1] === NEXT[1];
  // design 'plain' (goal only), 'bonus' (b on every entry into NEXT, bumps included) or 'shaped' (potential Phi = b in NEXT)
  function rewardFn(design, b, stepR = -1, g = GAMMA) {
    const phi = s => (design === 'shaped' && isNext(s) ? b : 0);
    return (s, o) => {
      const base = o.done ? o.r : stepR;
      if (design === 'bonus') return base + (isNext(o.s) ? b : 0);
      if (design === 'shaped') return base + (o.done ? 0 : g * phi(o.s)) - phi(s);
      return base;
    };
  }
  function qvalR(V, s, a, slip, rew, g = GAMMA) {
    let q = 0;
    outcomes(s, a, slip).forEach(o => { q += o.p * (rew(s, o) + (o.done ? 0 : g * V[key(o.s)])); });
    return q;
  }
  // value iteration for a reward function; returns {V, best (all tied best actions per state key), sweeps}
  function solveR(slip, rew, g = GAMMA, tol = 1e-10, maxSweeps = 20000) {
    let V = zeros(), k = 0;
    while (k < maxSweeps) {
      const N = {}; let d = 0;
      nonTerminal().forEach(s => { const kk = key(s); N[kk] = Math.max(...[0, 1, 2, 3].map(a => qvalR(V, s, a, slip, rew, g))); d = Math.max(d, Math.abs(N[kk] - V[kk])); });
      V = N; k++; if (d < tol) break;
    }
    const best = {};
    nonTerminal().forEach(s => { const qs = [0, 1, 2, 3].map(a => qvalR(V, s, a, slip, rew, g)), m = Math.max(...qs); best[key(s)] = qs.map((q, a) => (q >= m - 1e-9 ? a : -1)).filter(a => a >= 0); });
    return { V, best, sweeps: k };
  }
  // one greedy episode (first of tied actions), cut at MAX_STEPS; returns {steps, total (undiscounted), reached}
  function hackEpisode(best, slip, rew, rnd) {
    let s = L().START.slice(), total = 0; const steps = [];
    for (let t = 0; t < MAX_STEPS; t++) {
      const a = best[key(s)][0], o = slipStep(s, a, slip, rnd()), r = rew(s, o);
      steps.push({ s, a, dir: o.dir, ns: o.s, r, done: o.done, blocked: o.blocked, slipped: o.slipped });
      total += r; s = o.s;
      if (o.done) return { steps, total, reached: o.r > 0 };
    }
    return { steps, total, reached: false };
  }
  // the cart of tools/figures/fig106.py: u = clip(k1 (1 - x) - k2 v, +-4), friction 0.5 v, dt 0.02 s, 4 s; delay in steps of 20 ms
  const CART = { DT: 0.02, T: 200, UMAX: 4, FRIC: 0.5, ONE: [80, 17.5], RAND: [23, 8.5] };
  function cartRun(k1, k2, m, delay) {
    let x = 0, v = 0; const buf = new Array(delay).fill(0), xs = [];
    for (let t = 0; t < CART.T; t++) {
      const u = Math.max(-CART.UMAX, Math.min(CART.UMAX, k1 * (1 - x) - k2 * v)); buf.push(u); const ua = buf.shift();
      v = v + (ua - CART.FRIC * v) / m * CART.DT; x = x + v * CART.DT; xs.push(x);
    }
    return { xs, miss: xs.reduce((a, b) => a + Math.abs(b - 1), 0) / xs.length, peak: Math.max(...xs) };
  }
  W.c10lib = { SLIP, MAX_STEPS, GAMMA, U, R, D, LF, key, nonTerminal, outcomes, slipStep, detPolicy, randomPolicy, MIDDLE, TOP, pick, episode, discounted, evaluate, walk, PATHS, zeros, qval, sweep, greedy, solve,
    qStar, qZeros, argmaxUnique, qEpisode, CLIFF, isCliff, cliffStep, cliffEpisode, cliffGreedy, BAND, gauss, bandRun,
    NEXT, rewardFn, qvalR, solveR, hackEpisode, CART, cartRun };
  if (typeof document === 'undefined') { if (typeof module !== 'undefined') module.exports = W.c10lib; return; }

  /* ---------------- shared drawing ---------------- */
  const G = () => root.GD;
  let uid = 0;
  const fmt = (v, d = 2) => (v < -1e-9 ? '−' : '') + Math.abs(v).toFixed(d);
  const sgn = (v, d = 2) => (v > 1e-9 ? '+' : v < -1e-9 ? '−' : '') + Math.abs(v).toFixed(d);
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in root)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.35 });
    io.observe(el); return io;
  }
  if (!document.getElementById('c10-style')) {
    const st = document.createElement('style'); st.id = 'c10-style';
    st.textContent = `
.c10 canvas { width: 100%; display: block; }
.c10 .c10-grid { cursor: pointer; max-width: 27em; margin: 0 auto; }
html.slides .c10 .c10-grid { max-width: 21em; }
.c10-note { font: 400 .84em/1.45 var(--ui); color: var(--ink-2); margin: .45em 0 0; min-height: 4.35em; min-height: 3lh; }
.c10-note b { color: var(--ink); }
.c10-note sup { line-height: 0; }
.c10-lab { font: 700 .72em/1.2 var(--ui); letter-spacing: .06em; text-transform: uppercase; color: var(--ink-2); margin: .55em 0 .25em; }
.c10 .btns { gap: .3em; }
.c10 .btn { padding-left: .65em; padding-right: .65em; }
.c10 .btn[aria-pressed="true"] { outline: 2px solid var(--p-gold); outline-offset: 1px; }
.c10-arrows .btn { min-width: 2.3em; font-weight: 700; }
.c10-chart { margin-top: .5em; }
html.slides .c10-note { font-size: .8em; min-height: 4.35em; min-height: 3lh; }
html.slides .c10-lab { margin: .35em 0 .15em; }
.c10 .c10-wide { max-width: 34em; margin: 0 auto; }
html.slides .c10 .c10-wide { max-width: 30em; }`;
    document.head.appendChild(st);
  }
  // charts are flatter on slides, where height is scarce
  const chartAspect = () => document.documentElement.classList.contains('slides') ? 5.4 : 3.4;
  // the grid: cells, labels and a helper to place things; returns {cs, gx, gy, at(s) -> cell center}
  function drawGrid(ctx, w, h, css, ui) {
    const { COLS, ROWS, START, GOAL, PIT, WALL } = L(), same = (a, b) => a[0] === b[0] && a[1] === b[1];
    const pad = 4, cs = Math.min((w - 2 * pad) / COLS, (h - 2 * pad) / ROWS), gx = (w - cs * COLS) / 2, gy = (h - cs * ROWS) / 2;
    const lfs = Math.max(9, Math.min(12.5, cs * 0.14));
    ctx.font = `700 ${lfs}px ${ui}`; ctx.textBaseline = 'top'; ctx.textAlign = 'left';
    for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
      const x = gx + c * cs, y = gy + r * cs, cell = [c, r];
      let fill = css('--sunk'), stroke = css('--line'), lab = '', col = css('--ink-2');
      if (same(cell, WALL)) { fill = css('--p-slate'); stroke = css('--p-slate'); }
      else if (same(cell, GOAL)) { fill = css('--p-green-soft'); stroke = css('--p-green'); lab = 'goal +10'; col = css('--p-green'); }
      else if (same(cell, PIT)) { fill = css('--p-rose-soft'); stroke = css('--p-rose'); lab = 'pit −10'; col = css('--p-rose'); }
      else if (same(cell, START)) lab = 'start';
      ctx.fillStyle = fill; ctx.strokeStyle = stroke; ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.rect(x + 3, y + 3, cs - 6, cs - 6); ctx.fill(); ctx.stroke();
      if (lab) { ctx.fillStyle = col; ctx.fillText(lab, x + 8, y + 7); }
      if (same(cell, WALL)) { ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillStyle = css('--surface'); ctx.fillText('wall', x + cs / 2, y + cs / 2); ctx.textAlign = 'left'; ctx.textBaseline = 'top'; }
    }
    return { cs, gx, gy, at: s => [gx + (s[0] + 0.5) * cs, gy + (s[1] + 0.5) * cs], cellAt(px, py) { const c = Math.floor((px - gx) / cs), r = Math.floor((py - gy) / cs); return c >= 0 && c < COLS && r >= 0 && r < ROWS ? [c, r] : null; } };
  }
  function arrowHead(ctx, x, y, ux, uy, sz) {
    ctx.beginPath(); ctx.moveTo(x + ux * sz, y + uy * sz); ctx.lineTo(x - uy * sz * 0.75, y + ux * sz * 0.75); ctx.lineTo(x + uy * sz * 0.75, y - ux * sz * 0.75); ctx.closePath(); ctx.fill();
  }
  // a trail of steps; each visit to a cell is nudged a little so repeated visits stay visible
  function drawTrail(ctx, g, steps, css, opt = {}) {
    const ACTS = L().ACTS, gold = css('--p-gold'), rose = css('--p-rose'), seen = {};
    const pos = s => { const k = key(s), n = (seen[k] = (seen[k] || 0) + 1) - 1, [x, y] = g.at(s), o = ((n % 5) - 2) * g.cs * 0.045; return [x + o, y + o]; };
    let p = pos(L().START);
    ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    steps.forEach((st, i) => {
      const alpha = opt.fade ? 0.35 + 0.65 * (i + 1) / steps.length : 1;
      ctx.globalAlpha = alpha;
      const col = st.slipped ? rose : gold; ctx.strokeStyle = ctx.fillStyle = col;
      if (st.blocked) {                        // a bump: a short stub ending in a bar
        const a = ACTS[st.dir], Ls = g.cs * 0.22, x1 = p[0] + a[0] * Ls, y1 = p[1] + a[1] * Ls;
        ctx.lineWidth = 2.2; ctx.setLineDash(st.slipped ? [3, 3] : []);
        ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(x1, y1); ctx.stroke(); ctx.setLineDash([]);
        ctx.beginPath(); ctx.moveTo(x1 - a[1] * 6, y1 - a[0] * 6); ctx.lineTo(x1 + a[1] * 6, y1 + a[0] * 6); ctx.stroke();
        p = pos(st.ns);
      } else {
        const q = pos(st.ns), Lq = Math.hypot(q[0] - p[0], q[1] - p[1]) || 1, ux = (q[0] - p[0]) / Lq, uy = (q[1] - p[1]) / Lq;
        ctx.lineWidth = 3; ctx.setLineDash(st.slipped ? [5, 4] : []);
        ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke(); ctx.setLineDash([]);
        arrowHead(ctx, (p[0] + q[0]) / 2, (p[1] + q[1]) / 2, ux, uy, 5);
        if (opt.numbers) {                       // the step number t beside the arrow
          ctx.globalAlpha = 1; ctx.font = `700 ${Math.max(9, g.cs * 0.11)}px ${css('--ui') || 'sans-serif'}`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
          const mx = (p[0] + q[0]) / 2 - uy * 11, my = (p[1] + q[1]) / 2 + ux * 11;
          ctx.fillStyle = css('--surface'); ctx.beginPath(); ctx.arc(mx, my, 7.5, 0, 7); ctx.fill();
          ctx.fillStyle = css('--ink'); ctx.fillText(String(i), mx, my + 0.5);
        }
        p = q;
      }
    });
    ctx.globalAlpha = 1;
    ctx.fillStyle = gold; ctx.beginPath(); ctx.arc(p[0], p[1], Math.max(6, g.cs * 0.075), 0, 7); ctx.fill();
    ctx.strokeStyle = css('--surface'); ctx.lineWidth = 1.5; ctx.stroke();
  }
  function seg(row, items, value, onPick) {
    row.innerHTML = items.map(([v, t]) => `<button class="btn" type="button" data-v="${v}" aria-pressed="${v === value}">${esc(t)}</button>`).join('');
    const set = v => row.querySelectorAll('[data-v]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.v === v)));
    row.querySelectorAll('[data-v]').forEach(b => { b.onclick = () => { set(b.dataset.v); onPick(b.dataset.v); }; });
    return { set };
  }

  /* ====================================================================
     c10return: draw a path, set the discount, see the return
     ==================================================================== */
  W.c10return = function (el) {
    const id = 'c10r-' + (++uid), lib = W.c10lib, MAXLEN = 16;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Return builder')}</b></div>
      <div class="bench-b c10">
        <div><canvas class="c10-grid" role="img" aria-label="Interactive grid world of 4 by 3 cells: start at the bottom left, a wall in the middle of the left half, the goal worth plus 10 at the top right and the pit worth minus 10 below it. A path drawn from the start is shown as numbered arrows, step 0 first."></canvas><canvas class="c10-chart" role="img" aria-label="Bar chart of the path's rewards by step. A light outline shows each reward as it is; the filled bar shows it multiplied by gamma to the power t."></canvas></div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="${id}-g">Discount γ</label><output for="${id}-g"></output></div><input type="range" id="${id}-g" min="0" max="1" step="0.01" value="0.9"></div>
          <div class="c10-lab">Add a step, or click a neighboring cell</div>
          <div class="btns c10-arrows"><button class="btn" type="button" data-d="0" aria-label="Move up">↑</button><button class="btn" type="button" data-d="1" aria-label="Move right">→</button><button class="btn" type="button" data-d="2" aria-label="Move down">↓</button><button class="btn" type="button" data-d="3" aria-label="Move left">←</button><button class="btn" type="button" data-a="undo">Undo</button><button class="btn" type="button" data-a="clear">Clear</button></div>
          <div class="c10-lab">Or pick a path</div>
          <div class="btns c10-paths"></div>
          <div class="metrics"><div><span>Steps</span><b class="m0">0</b></div><div><span>Sum of rewards</span><b class="m1">0</b></div><div><span>Return G₀</span><b class="m2">0</b></div></div>
          <p class="c10-note" aria-live="polite"></p>
        </div>
      </div>`;
    const $ = q => el.querySelector(q), cv = $('.c10-grid'), ch = $('.c10-chart'), gIn = $(`#${id}-g`), gOut = $(`output[for="${id}-g"]`), note = $('.c10-note');
    let moves = lib.PATHS.short.slice(), geo = null;
    const paths = seg($('.c10-paths'), [['short', 'Short (5)'], ['detour', 'Detour (9)'], ['pit', 'Into the pit']], 'short', v => { moves = lib.PATHS[v].slice(); draw(); });
    const steps = () => lib.walk(moves), gam = () => +gIn.value;
    function draw() {
      if (!cv.offsetParent) return;
      const css = G().css, ui = css('--ui') || 'sans-serif', st = steps(), g = gam(), ended = st.length && st[st.length - 1].done;
      gOut.textContent = g.toFixed(2);
      el.querySelectorAll('[data-d]').forEach(b => { b.disabled = ended || st.length >= MAXLEN; });
      $('[data-a=undo]').disabled = !moves.length;
      // grid and path
      const F = G().fit(cv, 1.42), c = F.ctx; c.clearRect(0, 0, F.w, F.h);
      geo = drawGrid(c, F.w, F.h, css, ui);
      drawTrail(c, geo, st, css, { numbers: true });
      // bars: reward R_{t+1} of step t, plain (outline) and discounted (filled)
      const A = G().fit(ch, chartAspect()), x = A.ctx, w = A.w, h = A.h; x.clearRect(0, 0, w, h);
      const lft = 30, rgt = 6, top = 8, bot = 16, n = Math.max(st.length, 5), bw = (w - lft - rgt) / Math.max(n, 9);
      const y0 = top + (h - top - bot) / 2, sy = (h - top - bot) / 2 / 10, Y = v => y0 - v * sy;
      x.font = `600 10px ${ui}`; x.fillStyle = css('--ink-2'); x.textAlign = 'right'; x.textBaseline = 'middle';
      [10, 0, -10].forEach(v => { x.fillText(v > 0 ? '+10' : v < 0 ? '−10' : '0', lft - 5, Y(v)); });
      x.strokeStyle = css('--line'); x.lineWidth = 1; x.beginPath(); x.moveTo(lft, y0); x.lineTo(w - rgt, y0); x.stroke();
      x.textAlign = 'center'; x.textBaseline = 'top';
      st.forEach((s, t) => {
        const cx = lft + bw * (t + 0.5), bwi = Math.max(3, bw * 0.62), d = s.r * Math.pow(g, t);
        const col = css(s.r > 0 ? '--p-green' : s.r < -1 ? '--p-rose' : '--p-slate');
        x.strokeStyle = col; x.lineWidth = 1.2; x.setLineDash([3, 2]); x.strokeRect(cx - bwi / 2, Math.min(Y(s.r), y0), bwi, Math.abs(Y(s.r) - y0)); x.setLineDash([]);
        x.fillStyle = col; x.fillRect(cx - bwi / 2, Math.min(Y(d), y0), bwi, Math.max(1, Math.abs(Y(d) - y0)));
        x.fillStyle = css('--ink-2'); x.fillText(String(t), cx, h - bot + 3);
      });
      // numbers
      const rs = st.map(s => s.r), G0 = lib.discounted(rs, g), sum = rs.reduce((a, b) => a + b, 0);
      $('.m0').textContent = st.length; $('.m1').textContent = sgn(sum, 0); $('.m2').textContent = sgn(G0, 2);
      const last = st[st.length - 1];
      note.innerHTML = !st.length ? 'An empty path: the return is <b>0</b>. Add a step.'
        : ended ? `The last reward, <b>${sgn(last.r, 0)}</b> at step ${st.length - 1}, counts γ<sup>${st.length - 1}</sup> = <b>${Math.pow(g, st.length - 1).toFixed(3)}</b> of its size: <b>${sgn(last.r * Math.pow(g, st.length - 1), 2)}</b>.`
        : st.length >= MAXLEN ? `The path stops here at ${MAXLEN} steps. It has not ended: an unfinished episode keeps costing −1 per step.`
        : `Not finished yet: the agent is in a plain cell. Each further step costs −1 × γ<sup>t</sup>.`;
      cv.setAttribute('aria-label', `Grid world with a path of ${st.length} steps${ended ? (last.r > 0 ? ' ending at the goal' : ' ending in the pit') : ''}. Discount ${g.toFixed(2)}: sum of rewards ${sum}, return ${G0.toFixed(2)}.`);
    }
    const add = a => { if (moves.length < MAXLEN) { moves = lib.walk(moves).length < moves.length ? moves : moves.concat([a]); paths.set(''); draw(); } };
    el.querySelectorAll('[data-d]').forEach(b => { b.onclick = () => add(+b.dataset.d); });
    $('[data-a=undo]').onclick = () => { moves = moves.slice(0, -1); paths.set(''); draw(); };
    $('[data-a=clear]').onclick = () => { moves = []; paths.set(''); draw(); };
    gIn.addEventListener('input', draw);
    cv.addEventListener('click', e => {
      if (!geo) return;
      const st = steps(); if (st.length && st[st.length - 1].done) return;
      const r = cv.getBoundingClientRect(), cell = geo.cellAt(e.clientX - r.left, e.clientY - r.top); if (!cell) return;
      const at = st.length ? st[st.length - 1].ns : L().START, dx = cell[0] - at[0], dy = cell[1] - at[1];
      const a = L().ACTS.findIndex(q => q[0] === dx && q[1] === dy); if (a >= 0) add(a);
    });
    const off = G().onTheme ? G().onTheme(draw) : null;
    draw();
    return { redraw: draw, onSlide: draw, destroy() { if (typeof off === 'function') off(); } };
  };

  /* ====================================================================
     c10policy: a world, a policy, many episodes; the average return approaches the expected return
     ==================================================================== */
  W.c10policy = function (el) {
    const lib = W.c10lib, SEED = 101;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Policy explorer')}</b></div>
      <div class="bench-b c10">
        <div><canvas class="c10-grid" role="img" aria-label="Grid world with the chosen policy drawn as arrows in every cell and the last episode drawn as a trail. Dashed rose segments are moves where the agent slipped."></canvas><canvas class="c10-chart" role="img" aria-label="Chart of the return of every episode run so far (dots), their running average (solid line) and the policy's exact expected return (dashed line)."></canvas></div>
        <div class="panel">
          <div class="c10-lab">World</div><div class="btns c10-world"></div>
          <div class="c10-lab">Policy (click a cell to turn its arrow)</div><div class="btns c10-pol"></div>
          <div class="btns" style="margin-top:.5em"><button class="btn primary" type="button" data-a="one">Run 1 episode</button><button class="btn" type="button" data-a="many">Run 100</button><button class="btn" type="button" data-a="reset">Reset</button></div>
          <div class="metrics"><div><span>Episodes</span><b class="m0">0</b></div><div><span>Average return</span><b class="m1">–</b></div><div><span>Reached the goal</span><b class="m2">–</b></div></div>
          <p class="c10-note" aria-live="polite"></p>
        </div>
      </div>`;
    const $ = q => el.querySelector(q), cv = $('.c10-grid'), ch = $('.c10-chart'), note = $('.c10-note');
    let slip = false, polName = 'random', own = Object.assign({}, lib.TOP), rnd = null, rets = [], goals = 0, last = null, geo = null, expected = 0;
    const policy = () => polName === 'random' ? lib.randomPolicy() : lib.detPolicy(polName === 'middle' ? lib.MIDDLE : polName === 'top' ? lib.TOP : own);
    function reset() {
      rnd = L().rng(SEED + (slip ? 1 : 0) * 7 + ['random', 'middle', 'top', 'own'].indexOf(polName) * 13);
      rets = []; goals = 0; last = null;
      expected = lib.evaluate(policy(), slip)[lib.key(L().START)];
      draw();
    }
    seg($('.c10-world'), [['det', 'Deterministic'], ['slip', 'Slippery']], 'det', v => { slip = v === 'slip'; reset(); });
    const polSeg = seg($('.c10-pol'), [['random', 'Random'], ['middle', 'Past the pit'], ['top', 'Along the top'], ['own', 'Your own']], 'random', v => { polName = v; reset(); });
    function run(k) {
      const pol = policy();
      for (let i = 0; i < k; i++) {
        const st = lib.episode(pol, slip, rnd), G0 = lib.discounted(st.map(s => s.r), lib.GAMMA);
        rets.push(G0); if (st[st.length - 1].done && st[st.length - 1].r > 0) goals++; last = st;
      }
      draw();
    }
    function draw() {
      if (!cv.offsetParent) return;
      const css = G().css, ui = css('--ui') || 'sans-serif', ACTS = L().ACTS, pol = policy();
      const F = G().fit(cv, 1.42), c = F.ctx; c.clearRect(0, 0, F.w, F.h);
      geo = drawGrid(c, F.w, F.h, css, ui);
      // the policy: one arrow per cell, or four thin ones for the random policy
      c.strokeStyle = c.fillStyle = css('--p-purple'); c.lineCap = 'round';
      lib.nonTerminal().forEach(s => {
        const [cx, cy] = geo.at(s), pr = pol[lib.key(s)], qx = cx + geo.cs * 0.24, qy = cy - geo.cs * 0.22;
        pr.forEach((p, a) => {
          if (!p) return;
          const d = ACTS[a], Ln = geo.cs * (p === 1 ? 0.16 : 0.1);
          c.globalAlpha = p === 1 ? 0.95 : 0.6; c.lineWidth = p === 1 ? 2.6 : 1.6;
          const x0 = qx - (p === 1 ? d[0] * Ln : 0), y0 = qy - (p === 1 ? d[1] * Ln : 0), x1 = qx + d[0] * Ln, y1 = qy + d[1] * Ln;
          c.beginPath(); c.moveTo(x0, y0); c.lineTo(x1, y1); c.stroke(); arrowHead(c, x1, y1, d[0], d[1], p === 1 ? 5 : 3.5);
        });
      });
      c.globalAlpha = 1;
      if (last) drawTrail(c, geo, last, css, { fade: true });
      // chart: returns (dots), running average (line), expected return (dashed)
      const A = G().fit(ch, chartAspect()), x = A.ctx, w = A.w, h = A.h; x.clearRect(0, 0, w, h);
      const lft = 30, rgt = 6, top = 6, bot = 6, lo = -11, hi = 4, Y = v => top + (hi - v) / (hi - lo) * (h - top - bot);
      const n = Math.max(100, rets.length), X = i => lft + (i + 0.5) / n * (w - lft - rgt);
      x.font = `600 10px ${ui}`; x.fillStyle = css('--ink-2'); x.textAlign = 'right'; x.textBaseline = 'middle';
      [0, -10].forEach(v => { x.fillText(v ? '−10' : '0', lft - 5, Y(v)); x.strokeStyle = css('--line'); x.lineWidth = 1; x.beginPath(); x.moveTo(lft, Y(v)); x.lineTo(w - rgt, Y(v)); x.stroke(); });
      x.fillStyle = css('--ink-2'); x.globalAlpha = 0.45;
      rets.forEach((r, i) => { x.beginPath(); x.arc(X(i), Y(Math.max(lo, Math.min(hi, r))), 1.8, 0, 7); x.fill(); });
      x.globalAlpha = 1;
      x.strokeStyle = css('--p-teal'); x.lineWidth = 2; x.setLineDash([6, 4]); x.beginPath(); x.moveTo(lft, Y(expected)); x.lineTo(w - rgt, Y(expected)); x.stroke(); x.setLineDash([]);
      if (rets.length) {
        x.strokeStyle = css('--p-gold'); x.lineWidth = 2.4; x.beginPath(); let s = 0;
        rets.forEach((r, i) => { s += r; const yy = Y(s / (i + 1)); i ? x.lineTo(X(i), yy) : x.moveTo(X(i), yy); }); x.stroke();
      }
      // label at the right end, on the side of the line away from most dots, with a halo so it stays readable
      const lab = `expected ${fmt(expected)}`, ly = Y(expected) + (expected > -6 ? 5 : -5);
      x.font = `700 10.5px ${ui}`; x.textAlign = 'right'; x.textBaseline = expected > -6 ? 'top' : 'bottom';
      x.lineJoin = 'round'; x.lineWidth = 4; x.strokeStyle = css('--surface'); x.strokeText(lab, w - rgt - 4, ly);
      x.fillStyle = css('--p-teal'); x.fillText(lab, w - rgt - 4, ly);
      // numbers and note
      const avg = rets.length ? rets.reduce((a, b) => a + b, 0) / rets.length : null;
      $('.m0').textContent = rets.length; $('.m1').textContent = avg === null ? '–' : fmt(avg); $('.m2').textContent = rets.length ? Math.round(100 * goals / rets.length) + '%' : '–';
      if (!last) note.innerHTML = `Expected return from the start: <b>${fmt(expected)}</b>. Run episodes and watch the average.`;
      else {
        const e = last[last.length - 1], slips = last.filter(s => s.slipped).length, Gl = lib.discounted(last.map(s => s.r), lib.GAMMA);
        const how = e.done ? (e.r > 0 ? `reached the goal in <b>${last.length}</b> steps` : `fell into the pit after <b>${last.length}</b> steps`) : `was stopped after <b>${lib.MAX_STEPS}</b> steps`;
        note.innerHTML = `Last episode: ${how}${slip ? `, with ${slips} slip${slips === 1 ? '' : 's'}` : ''}. Its return: <b>${fmt(Gl)}</b>.`;
      }
    }
    cv.addEventListener('click', e => {
      if (!geo) return;
      const r = cv.getBoundingClientRect(), cell = geo.cellAt(e.clientX - r.left, e.clientY - r.top); if (!cell) return;
      const k = lib.key(cell); if (!lib.nonTerminal().some(s => lib.key(s) === k)) return;
      if (polName !== 'own') { own = Object.assign({}, polName === 'middle' ? lib.MIDDLE : lib.TOP); polName = 'own'; polSeg.set('own'); }
      own[k] = (own[k] + 1) % 4; reset();
    });
    $('[data-a=one]').onclick = () => run(1);
    $('[data-a=many]').onclick = () => run(100);
    $('[data-a=reset]').onclick = reset;
    const off = G().onTheme ? G().onTheme(draw) : null;
    reset();
    return { redraw: draw, onSlide: draw, destroy() { if (typeof off === 'function') off(); } };
  };

  /* ---------------- Section 10.2: values on the grid ----------------
     Each non-terminal cell is tinted green (positive value) or rose (negative), stronger for larger values, and shows
     its value; arrows (opt.acts: state key -> list of actions) are drawn in purple in the lower part of the cell. */
  function drawValues(c, geo, V, css, ui, opt = {}) {
    const ACTS = L().ACTS, scale = opt.scale || 10;
    nonTerminal().forEach(s => {
      const k = key(s), v = V[k], [cx, cy] = geo.at(s), cs = geo.cs, x = cx - cs / 2, y = cy - cs / 2;
      c.globalAlpha = Math.min(1, Math.abs(v) / scale) * 0.5;
      c.fillStyle = css(v >= 0 ? '--p-green' : '--p-rose');
      if (Math.abs(v) > 1e-9) c.fillRect(x + 4, y + 4, cs - 8, cs - 8);
      c.globalAlpha = 1;
      c.fillStyle = css('--ink'); c.textAlign = 'center'; c.textBaseline = 'middle';
      c.font = `700 ${Math.max(10, Math.min(17, cs * 0.17))}px ${ui}`;
      c.fillText(fmt(v, Math.abs(v) >= 100 ? 1 : 2), cx, cy - cs * (opt.acts ? 0.1 : 0));
      if (opt.acts && opt.acts[k]) {
        c.strokeStyle = c.fillStyle = css('--p-purple'); c.lineWidth = 2.4; c.lineCap = 'round';
        const ax = cx, ay = cy + cs * 0.22, Ln = cs * 0.12;
        opt.acts[k].forEach(a => {
          const d = ACTS[a], x1 = ax + d[0] * Ln, y1 = ay + d[1] * Ln;
          c.beginPath(); c.moveTo(ax, ay); c.lineTo(x1, y1); c.stroke(); arrowHead(c, x1, y1, d[0], d[1], 5);
        });
      }
    });
    c.textAlign = 'left'; c.textBaseline = 'top';
  }
  const policyActs = pol => { const A = {}; Object.keys(pol).forEach(k => { A[k] = pol[k].map((p, a) => (p > 0 ? a : -1)).filter(a => a >= 0); }); return A; };

  /* ====================================================================
     c10sweep: iterative policy evaluation, one synchronous sweep at a time
     ==================================================================== */
  W.c10sweep = function (el) {
    const lib = W.c10lib, TOL = 1e-6, CAP = 400;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Policy evaluation')}</b></div>
      <div class="bench-b c10">
        <div><canvas class="c10-grid" role="img" aria-label="Grid world with the current value estimate written in every cell, tinted green for positive and rose for negative values, and the policy's arrows in purple."></canvas><canvas class="c10-chart" role="img" aria-label="Chart of the value of the start cell after each sweep (solid line) and its exact value (dashed line)."></canvas></div>
        <div class="panel">
          <div class="c10-lab">World</div><div class="btns c10-world"></div>
          <div class="c10-lab">Policy</div><div class="btns c10-pol"></div>
          <div class="btns" style="margin-top:.5em"><button class="btn primary" type="button" data-a="one">One sweep</button><button class="btn" type="button" data-a="all">Run to the end</button><button class="btn" type="button" data-a="reset">Reset</button></div>
          <div class="metrics"><div><span>Sweeps</span><b class="m0">0</b></div><div><span>V(start)</span><b class="m1">0</b></div><div><span>Largest change</span><b class="m2">–</b></div></div>
          <p class="c10-note" aria-live="polite"></p>
        </div>
      </div>`;
    const $ = q => el.querySelector(q), cv = $('.c10-grid'), ch = $('.c10-chart'), note = $('.c10-note'), K = lib.key(L().START);
    let slip = false, polName = 'top', V = null, hist = [], diff = null, exact = 0, timer = null;
    const policy = () => polName === 'random' ? lib.randomPolicy() : lib.detPolicy(polName === 'middle' ? lib.MIDDLE : lib.TOP);
    const stop = () => { if (timer) { clearInterval(timer); timer = null; } $('[data-a=all]').textContent = 'Run to the end'; };
    function reset() { stop(); V = lib.zeros(); hist = [0]; diff = null; exact = lib.solve(slip, lib.GAMMA, -1, policy()).V[K]; draw(); }
    function one() { const r = lib.sweep(V, slip, lib.GAMMA, -1, policy()); V = r.V; diff = r.diff; hist.push(V[K]); }
    const done = () => diff !== null && (diff < TOL || hist.length - 1 >= CAP);
    seg($('.c10-world'), [['det', 'Deterministic'], ['slip', 'Slippery']], 'det', v => { slip = v === 'slip'; reset(); });
    seg($('.c10-pol'), [['random', 'Random'], ['top', 'Along the top'], ['middle', 'Past the pit']], 'top', v => { polName = v; reset(); });
    $('[data-a=one]').onclick = () => { stop(); if (!done()) one(); draw(); };
    $('[data-a=reset]').onclick = reset;
    $('[data-a=all]').onclick = () => {
      if (timer) { stop(); return; }
      if (G().reducedMotion()) { while (!done()) one(); draw(); return; }
      $('[data-a=all]').textContent = 'Pause';
      timer = setInterval(() => { if (!cv.offsetParent || done()) { stop(); draw(); return; } one(); draw(); }, 90);
    };
    function draw() {
      if (!cv.offsetParent) return;
      const css = G().css, ui = css('--ui') || 'sans-serif', pol = policy();
      const F = G().fit(cv, 1.42), c = F.ctx; c.clearRect(0, 0, F.w, F.h);
      const geo = drawGrid(c, F.w, F.h, css, ui);
      drawValues(c, geo, V, css, ui, { acts: policyActs(pol) });
      // chart: V(start) by sweep, exact value dashed
      const A = G().fit(ch, chartAspect()), x = A.ctx, w = A.w, h = A.h; x.clearRect(0, 0, w, h);
      const lft = 30, rgt = 6, top = 8, bot = 14, lo = -11, hi = 4, Y = v => top + (hi - v) / (hi - lo) * (h - top - bot);
      const n = Math.max(30, hist.length - 1), X = i => lft + i / n * (w - lft - rgt);
      x.font = `600 10px ${ui}`; x.fillStyle = css('--ink-2'); x.textAlign = 'right'; x.textBaseline = 'middle';
      [0, -10].forEach(v => { x.fillText(v ? '−10' : '0', lft - 5, Y(v)); x.strokeStyle = css('--line'); x.lineWidth = 1; x.beginPath(); x.moveTo(lft, Y(v)); x.lineTo(w - rgt, Y(v)); x.stroke(); });
      x.textAlign = 'center'; x.textBaseline = 'top'; x.fillText(`sweeps (0 to ${n})`, lft + (w - lft - rgt) / 2, h - bot + 2);
      x.strokeStyle = css('--p-teal'); x.lineWidth = 2; x.setLineDash([6, 4]); x.beginPath(); x.moveTo(lft, Y(exact)); x.lineTo(w - rgt, Y(exact)); x.stroke(); x.setLineDash([]);
      x.strokeStyle = css('--p-gold'); x.lineWidth = 2.4; x.beginPath();
      hist.forEach((v, i) => { const yy = Y(Math.max(lo, Math.min(hi, v))); i ? x.lineTo(X(i), yy) : x.moveTo(X(i), yy); }); x.stroke();
      const lab = `exact ${fmt(exact)}`, ly = Y(exact) + (exact > -6 ? 5 : -5);
      x.font = `700 10.5px ${ui}`; x.textAlign = 'right'; x.textBaseline = exact > -6 ? 'top' : 'bottom';
      x.lineJoin = 'round'; x.lineWidth = 4; x.strokeStyle = css('--surface'); x.strokeText(lab, w - rgt - 4, ly);
      x.fillStyle = css('--p-teal'); x.fillText(lab, w - rgt - 4, ly);
      // numbers and note
      const k = hist.length - 1;
      $('.m0').textContent = k; $('.m1').textContent = fmt(V[K]); $('.m2').textContent = diff === null ? '–' : diff < 0.001 ? diff.toExponential(0).replace('-', '−') : fmt(diff, 3);
      note.innerHTML = k === 0 ? 'Every value starts at <b>0</b>. Each sweep recomputes every cell from its neighbors’ values of the sweep before.'
        : done() ? `Converged after <b>${k}</b> sweeps: no value moved by more than 10<sup>−6</sup> in the last sweep. V(start) = <b>${fmt(V[K])}</b>.`
        : `After sweep ${k}: the largest change was <b>${fmt(diff, 3)}</b>. Values near the goal and the pit settle first.`;
      cv.setAttribute('aria-label', `Grid world after ${k} sweeps of policy evaluation. The start cell's value is ${V[K].toFixed(2)}; its exact value is ${exact.toFixed(2)}.`);
    }
    const off = G().onTheme ? G().onTheme(draw) : null;
    reset();
    return { redraw: draw, onSlide: draw, destroy() { stop(); if (typeof off === 'function') off(); } };
  };

  /* ====================================================================
     c10vi: value iteration and the best policy; the reward per move and the discount reshape it
     ==================================================================== */
  W.c10vi = function (el) {
    const lib = W.c10lib, id = 'c10v-' + (++uid), TOL = 1e-9;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Value iteration')}</b></div>
      <div class="bench-b c10">
        <div><canvas class="c10-grid" role="img" aria-label="Grid world with the value of every cell and the best action in purple."></canvas></div>
        <div class="panel">
          <div class="c10-lab">World</div><div class="btns c10-world"></div>
          <div class="ctl"><div class="r"><label for="${id}-c">Reward per move</label><output for="${id}-c"></output></div><input type="range" id="${id}-c" min="-6" max="2" step="0.5" value="-1"></div>
          <div class="ctl"><div class="r"><label for="${id}-g">Discount γ</label><output for="${id}-g"></output></div><input type="range" id="${id}-g" min="0.5" max="0.99" step="0.01" value="0.9"></div>
          <div class="btns" style="margin-top:.5em"><button class="btn primary" type="button" data-a="one">One sweep</button><button class="btn" type="button" data-a="solve">Solve</button><button class="btn" type="button" data-a="zero">Start from zero</button></div>
          <div class="metrics"><div><span>Sweeps</span><b class="m0">0</b></div><div><span>V*(start)</span><b class="m1">0</b></div><div><span>Largest change</span><b class="m2">–</b></div></div>
          <p class="c10-note" aria-live="polite"></p>
        </div>
      </div>`;
    const $ = q => el.querySelector(q), cv = $('.c10-grid'), note = $('.c10-note'), K = lib.key(L().START);
    const cIn = $(`#${id}-c`), gIn = $(`#${id}-g`), cOut = $(`output[for="${id}-c"]`), gOut = $(`output[for="${id}-g"]`);
    let slip = true, V = null, k = 0, diff = null;
    const par = () => [slip, +gIn.value, +cIn.value];
    function zero() { V = lib.zeros(); k = 0; diff = null; draw(); }
    function one() { const r = lib.sweep(V, ...par()); V = r.V; diff = r.diff; k++; }
    function solve() { V = lib.zeros(); k = 0; do { one(); } while (diff >= TOL && k < 20000); draw(); }
    seg($('.c10-world'), [['det', 'Deterministic'], ['slip', 'Slippery']], 'slip', v => { slip = v === 'slip'; solve(); });
    [cIn, gIn].forEach(i => i.addEventListener('input', solve));
    $('[data-a=one]').onclick = () => { one(); draw(); };
    $('[data-a=solve]').onclick = solve;
    $('[data-a=zero]').onclick = zero;
    function draw() {
      if (!cv.offsetParent) return;
      const css = G().css, ui = css('--ui') || 'sans-serif', [sl, g, cR] = par();
      cOut.textContent = sgn(cR, 1); gOut.textContent = g.toFixed(2);
      const F = G().fit(cv, 1.42), c = F.ctx; c.clearRect(0, 0, F.w, F.h);
      const geo = drawGrid(c, F.w, F.h, css, ui), acts = {};
      if (k > 0) lib.nonTerminal().forEach(s => { acts[lib.key(s)] = lib.greedy(V, s, sl, g, cR).best; });
      const scale = Math.max(10, ...Object.values(V).map(Math.abs));
      drawValues(c, geo, V, css, ui, { acts: k > 0 ? acts : null, scale });
      $('.m0').textContent = k; $('.m1').textContent = fmt(V[K], Math.abs(V[K]) >= 100 ? 1 : 2);
      $('.m2').textContent = diff === null ? '–' : diff < 0.001 ? diff.toExponential(0).replace('-', '−') : fmt(diff, 3);
      const solved = diff !== null && diff < TOL, under = acts['3,2'] || [], nearGoal = acts['2,0'] || [];
      let msg;
      if (k === 0) msg = 'All values are <b>0</b>. Press <b>One sweep</b> to back them up one step, or <b>Solve</b>.';
      else if (!solved) msg = `After sweep ${k} the largest change was <b>${fmt(diff, 3)}</b>. The arrows are the greedy policy for the current values.`;
      else if (cR > 0 && !nearGoal.includes(lib.R)) msg = `Each move pays more than ending does, so the best policy <b>never ends the episode</b>${Math.abs(V[K] - cR / (1 - g)) < 1e-6 ? `: V*(start) = ${sgn(cR, 1)}/(1 − γ) = <b>${fmt(V[K], 1)}</b>` : ''}. Section 10.6 returns to this.`;
      else if (under.includes(lib.U)) msg = `Moves cost so much that the best move under the pit is <b>into the pit</b>: −10 once beats a long, costly way round.`;
      else msg = `Solved in <b>${k}</b> sweeps (no change above 10<sup>−9</sup>). The arrows are the optimal policy; tied best moves are all drawn.`;
      note.innerHTML = msg;
      cv.setAttribute('aria-label', `Grid world, ${sl ? 'slippery' : 'deterministic'}, reward per move ${cR}, discount ${g}. After ${k} sweeps the start cell's value is ${V[K].toFixed(2)}.`);
    }
    const off = G().onTheme ? G().onTheme(draw) : null;
    solve();
    return { redraw: draw, onSlide: draw, destroy() { if (typeof off === 'function') off(); } };
  };

  /* ---------------- Section 10.3: learning from experience ---------------- */
  // a small line chart with a fixed frame: series [{pts: [[x, y]...], col}], x either linear or log10
  function lineChart(x, w, h, css, ui, o) {
    const lft = 34, rgt = 8, top = 8, bot = 16, { x0, x1, y0, y1, log } = o;
    const tx = v => (log ? Math.log10(Math.max(v, x0)) : v), X = v => lft + (tx(v) - tx(x0)) / (tx(x1) - tx(x0)) * (w - lft - rgt);
    const Y = v => top + (y1 - Math.max(y0, Math.min(y1, v))) / (y1 - y0) * (h - top - bot);
    x.clearRect(0, 0, w, h); x.font = `600 10px ${ui}`; x.lineWidth = 1;
    o.yt.forEach(v => {
      x.strokeStyle = css('--line'); x.beginPath(); x.moveTo(lft, Y(v)); x.lineTo(w - rgt, Y(v)); x.stroke();
      x.fillStyle = css('--ink-2'); x.textAlign = 'right'; x.textBaseline = 'middle'; x.fillText(fmt(v, o.yd || 0), lft - 5, Y(v));
    });
    x.textAlign = 'center'; x.textBaseline = 'top'; x.fillStyle = css('--ink-2'); x.fillText(o.xlab, lft + (w - lft - rgt) / 2, h - bot + 3);
    o.series.forEach(sr => {
      if (!sr.pts.length) return;
      x.strokeStyle = css(sr.col); x.lineWidth = 2.2; x.beginPath();
      sr.pts.forEach(([a, b], i) => { i ? x.lineTo(X(a), Y(b)) : x.moveTo(X(a), Y(b)); }); x.stroke();
    });
    return { X, Y };
  }

  /* ====================================================================
     c10cliff: SARSA and Q-learning side by side on the cliff
     ==================================================================== */
  W.c10cliff = function (el) {
    const lib = W.c10lib, C = lib.CLIFF, id = 'c10c-' + (++uid), ALPHA = 0.5, RUN = 500, CAP = 2000, SM = 20;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Cliff walking')}</b></div>
      <div class="bench-b c10">
        <div><canvas class="c10-wide" role="img" aria-label="Cliff walking: a 12 by 4 grid, start bottom left, goal bottom right, the cliff between them. The greedy route of each learner is drawn: SARSA in teal, Q-learning in blue."></canvas><canvas class="c10-chart" role="img" aria-label="Chart of the sum of rewards per episode, smoothed over 20 episodes, for SARSA (teal) and Q-learning (blue)."></canvas></div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="${id}-e">Exploration ε</label><output for="${id}-e"></output></div><input type="range" id="${id}-e" min="0" max="0.3" step="0.05" value="0.1"></div>
          <div class="btns" style="margin-top:.5em"><button class="btn primary" type="button" data-a="run">Run ${RUN} episodes</button><button class="btn" type="button" data-a="ten">+10</button><button class="btn" type="button" data-a="reset">Reset</button></div>
          <div class="metrics"><div><span>Episodes</span><b class="m0">0</b></div><div><span style="color:var(--p-teal)">SARSA, last 50</span><b class="m1" style="color:var(--p-teal)">–</b></div><div><span style="color:var(--p-blue)">Q-learning, last 50</span><b class="m2" style="color:var(--p-blue)">–</b></div></div>
          <p class="c10-note" aria-live="polite"></p>
        </div>
      </div>`;
    const $ = q => el.querySelector(q), cv = $('.c10-wide'), ch = $('.c10-chart'), note = $('.c10-note'), eIn = $(`#${id}-e`), eOut = $(`output[for="${id}-e"]`);
    let A = null, timer = null, target = 0;
    const eps = () => +eIn.value;
    function reset() {
      stop();
      A = ['sarsa', 'q'].map((m, i) => ({ m, Q: new Float64Array(C.W * C.H * 4), rnd: L().rng(293 + i * 17 + Math.round(eps() * 100)), sums: [], falls: [] }));
      target = 0; draw();
    }
    function step(k) {
      for (let i = 0; i < k && A[0].sums.length < CAP; i++) A.forEach(a => { const r = lib.cliffEpisode(a.Q, a.m, eps(), ALPHA, a.rnd); a.sums.push(r.sum); a.falls.push(r.falls); });
    }
    const stop = () => { if (timer) { clearInterval(timer); timer = null; } const b = $('[data-a=run]'); if (b) b.textContent = `Run ${RUN} episodes`; };
    $('[data-a=run]').onclick = () => {
      if (timer) { stop(); draw(); return; }
      target = Math.min(CAP, A[0].sums.length + RUN);
      if (G().reducedMotion()) { step(target - A[0].sums.length); draw(); return; }
      $('[data-a=run]').textContent = 'Pause';
      timer = setInterval(() => { if (!cv.offsetParent || A[0].sums.length >= target) { stop(); draw(); return; } step(5); draw(); }, 40);
    };
    $('[data-a=ten]').onclick = () => { stop(); step(10); draw(); };
    $('[data-a=reset]').onclick = reset;
    eIn.addEventListener('input', reset);
    const last = (arr, n) => { const s = arr.slice(-n); return s.length ? s.reduce((a, b) => a + b, 0) / s.length : null; };
    function draw() {
      if (!cv.offsetParent) return;
      const css = G().css, ui = css('--ui') || 'sans-serif';
      eOut.textContent = eps().toFixed(2);
      const F = G().fit(cv, 2.75), c = F.ctx, w = F.w, h = F.h; c.clearRect(0, 0, w, h);
      const cs = Math.min((w - 8) / C.W, (h - 8) / C.H), gx = (w - cs * C.W) / 2, gy = (h - cs * C.H) / 2, at = s => [gx + (s[0] + 0.5) * cs, gy + (s[1] + 0.5) * cs];
      c.lineWidth = 1.2;
      for (let y = 0; y < C.H; y++) for (let x = 0; x < C.W; x++) {
        const cl = lib.isCliff([x, y]), gl = x === C.GOAL[0] && y === C.GOAL[1];
        c.fillStyle = css(cl ? '--p-rose-soft' : gl ? '--p-green-soft' : '--sunk'); c.strokeStyle = css(cl ? '--p-rose' : gl ? '--p-green' : '--line');
        c.beginPath(); c.rect(gx + x * cs + 2, gy + y * cs + 2, cs - 4, cs - 4); c.fill(); c.stroke();
      }
      c.font = `700 ${Math.max(9, Math.min(12, cs * 0.3))}px ${ui}`; c.textAlign = 'center'; c.textBaseline = 'middle';
      c.fillStyle = css('--p-rose'); c.fillText('the cliff: −100, back to the start', gx + 6 * cs, gy + 3.62 * cs);
      const lab = (t, s, col) => { const [px, py] = at(s); c.fillStyle = css(col); c.fillText(t, px, py + cs * 0.3); }; lab('start', C.START, '--ink-2'); lab('goal', C.GOAL, '--p-green');
      // the greedy routes
      const routes = A.map(a => lib.cliffGreedy(a.Q));
      if (A[0].sums.length) routes.forEach((g, i) => {
        const col = css(i ? '--p-blue' : '--p-teal'), off = (i ? 1 : -1) * cs * 0.1;
        c.strokeStyle = c.fillStyle = col; c.lineWidth = 3; c.lineCap = 'round'; c.lineJoin = 'round'; c.setLineDash(g.ok ? [] : [5, 4]);
        c.beginPath(); g.path.forEach((s, k) => { const [px, py] = at(s); k ? c.lineTo(px + off, py + off) : c.moveTo(px + off, py + off); }); c.stroke(); c.setLineDash([]);
        if (g.path.length > 1) {
          const [ax, ay] = at(g.path[g.path.length - 2]), [bx, by] = at(g.path[g.path.length - 1]), Ln = Math.hypot(bx - ax, by - ay) || 1;
          arrowHead(c, bx + off, by + off, (bx - ax) / Ln, (by - ay) / Ln, 6);
        }
      });
      // chart: smoothed sums
      const Ah = G().fit(ch, chartAspect()), n = A[0].sums.length, xm = Math.max(RUN, Math.ceil(n / 100) * 100);
      const sm = arr => arr.map((_, i) => { const s = arr.slice(Math.max(0, i - SM + 1), i + 1); return [i + 1, s.reduce((a, b) => a + b, 0) / s.length]; });
      const P = lineChart(Ah.ctx, Ah.w, Ah.h, css, ui, { x0: 0, x1: xm, y0: -100, y1: 0, yt: [0, -50, -100], xlab: `episodes (0 to ${xm})`, series: [{ pts: sm(A[0].sums), col: '--p-teal' }, { pts: sm(A[1].sums), col: '--p-blue' }] });
      void P;
      // numbers and note
      const s50 = last(A[0].sums, 50), q50 = last(A[1].sums, 50);
      $('.m0').textContent = n; $('.m1').textContent = s50 === null ? '–' : fmt(s50, 1); $('.m2').textContent = q50 === null ? '–' : fmt(q50, 1);
      const len = g => g.path.length - 1, fq = last(A[1].falls, 50), fs = last(A[0].falls, 50);
      let msg;
      if (!n) msg = `Both learners start with every value at <b>0</b>. Press <b>Run ${RUN} episodes</b>.`;
      else if (n < 100) msg = `Early on both fall into the cliff again and again. Their values are still far from right.`;
      else if (eps() === 0) msg = `With <b>ε = 0</b> nothing is random, so the two targets are equal: both learners behave the same way.`;
      else msg = `Greedy routes: SARSA <b>${routes[0].ok ? len(routes[0]) + ' steps' : 'still circling'}</b>, Q-learning <b>${routes[1].ok ? len(routes[1]) + ' steps' : 'still circling'}</b>. Falls per episode, last 50: SARSA ${fs.toFixed(2)}, Q-learning ${fq.toFixed(2)}.`;
      note.innerHTML = msg;
      cv.setAttribute('aria-label', `Cliff walking after ${n} episodes, epsilon ${eps()}. ` + (n ? `SARSA's greedy route: ${routes[0].ok ? len(routes[0]) + ' steps' : 'not yet reaching the goal'}; Q-learning's: ${routes[1].ok ? len(routes[1]) + ' steps' : 'not yet reaching the goal'}.` : 'No episodes yet.'));
    }
    const off = G().onTheme ? G().onTheme(draw) : null;
    reset();
    return { redraw: draw, onSlide: draw, destroy() { stop(); if (typeof off === 'function') off(); } };
  };

  /* ====================================================================
     c10qlearn: Q-learning on the slippery grid world, compared with q* of Section 10.2
     ==================================================================== */
  function drawQ(c, geo, Q, css, ui) {
    nonTerminal().forEach(s => {
      const q4 = Q[key(s)], [cx, cy] = geo.at(s), cs = geo.cs, x = cx - cs / 2 + 3, y = cy - cs / 2 + 3, e = cs - 6, best = argmaxUnique(q4);
      const tri = [[[x, y], [x + e, y]], [[x + e, y], [x + e, y + e]], [[x + e, y + e], [x, y + e]], [[x, y + e], [x, y]]];
      tri.forEach((p, a) => {
        const v = q4[a];
        c.fillStyle = css('--sunk'); c.beginPath(); c.moveTo(p[0][0], p[0][1]); c.lineTo(p[1][0], p[1][1]); c.lineTo(cx, cy); c.closePath(); c.fill();
        if (Math.abs(v) > 1e-9) { c.globalAlpha = Math.min(1, Math.abs(v) / 10) * 0.6 + 0.08; c.fillStyle = css(v > 0 ? '--p-green' : '--p-rose'); c.fill(); c.globalAlpha = 1; }
        c.strokeStyle = css('--surface'); c.lineWidth = 1; c.stroke();
      });
      if (cs >= 58) {
        const fs = Math.max(9, Math.min(12, cs * 0.13));
        c.textAlign = 'center'; c.textBaseline = 'middle';
        [[cx, y + e * 0.2], [x + e * 0.8, cy], [cx, y + e * 0.82], [x + e * 0.2, cy]].forEach(([tx, ty], a) => {
          c.font = `${a === best ? 800 : 500} ${fs}px ${ui}`; c.fillStyle = css('--ink'); c.fillText(fmt(q4[a], 1), tx, ty);
        });
      } else if (best >= 0) {
        const d = L().ACTS[best]; c.fillStyle = css('--p-purple'); arrowHead(c, cx + d[0] * cs * 0.18, cy + d[1] * cs * 0.18, d[0], d[1], 6);
      }
      if (best >= 0) {                                   // the best action: a purple edge on its side of the cell
        const p = tri[best]; c.strokeStyle = css('--p-purple'); c.lineWidth = 3; c.beginPath(); c.moveTo(p[0][0], p[0][1]); c.lineTo(p[1][0], p[1][1]); c.stroke();
      }
    });
    c.textAlign = 'left'; c.textBaseline = 'top';
  }

  W.c10qlearn = function (el) {
    const lib = W.c10lib, END = 20000;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Q-learning')}</b></div>
      <div class="bench-b c10">
        <div><canvas class="c10-grid" role="img" aria-label="Grid world with four triangles in every cell, the learned value of each action, green for positive and rose for negative; a purple edge marks the best action."></canvas><canvas class="c10-chart" role="img" aria-label="Chart, episodes on a log scale, of the average distance between the learned values and q star."></canvas></div>
        <div class="panel">
          <div class="c10-lab">Behavior</div><div class="btns c10-beh"></div>
          <div class="c10-lab">Step size</div><div class="btns c10-alpha"></div>
          <div class="btns" style="margin-top:.5em"><button class="btn primary" type="button" data-a="run">Run to 20,000</button><button class="btn" type="button" data-a="one">+1 episode</button><button class="btn" type="button" data-a="reset">Reset</button><button class="btn" type="button" data-a="star" aria-pressed="false">Show q*</button></div>
          <div class="metrics"><div><span>Episodes</span><b class="m0">0</b></div><div><span>Average |Q − q*|</span><b class="m1">–</b></div><div><span>Best action right</span><b class="m2">–</b></div></div>
          <p class="c10-note" aria-live="polite"></p>
        </div>
      </div>`;
    const $ = q => el.querySelector(q), cv = $('.c10-grid'), ch = $('.c10-chart'), note = $('.c10-note'), QS = lib.qStar();
    let beh = 'rand', alpha = '1/n', Q, N, rnd, n = 0, hist = [], lastEp = null, timer = null, star = false;
    const err = () => { let m = 0; Object.keys(QS).forEach(k => { for (let a = 0; a < 4; a++) m += Math.abs(Q[k][a] - QS[k][a]); }); return m / 36; };
    const right = () => Object.keys(QS).filter(k => lib.argmaxUnique(Q[k]) === lib.argmaxUnique(QS[k])).length;
    function reset() {
      stop(); Q = lib.qZeros(); N = {}; Object.keys(Q).forEach(k => { N[k] = [0, 0, 0, 0]; });
      rnd = L().rng(1003 + (beh === 'rand' ? 0 : 7) + (alpha === '1/n' ? 0 : 13)); n = 0; hist = [[1, err()]]; lastEp = null; draw();
    }
    function run(k) {
      for (let i = 0; i < k && n < END; i++) { lastEp = lib.qEpisode(Q, N, beh === 'rand' ? 1 : 0.2, alpha === '1/n' ? '1/n' : 0.1, true, rnd); n++; }
      hist.push([n, err()]);
    }
    const stop = () => { if (timer) { clearInterval(timer); timer = null; } const b = $('[data-a=run]'); if (b) b.textContent = 'Run to 20,000'; };
    seg($('.c10-beh'), [['rand', 'Random moves'], ['eps', 'ε-greedy, 0.2']], 'rand', v => { beh = v; reset(); });
    seg($('.c10-alpha'), [['n', 'α = 1/n'], ['c', 'α = 0.1']], 'n', v => { alpha = v === 'n' ? '1/n' : 0.1; reset(); });
    $('[data-a=run]').onclick = () => {
      if (timer) { stop(); draw(); return; }
      if (n >= END) return;
      if (G().reducedMotion()) { while (n < END) run(Math.max(1, Math.round(n * 0.05))); lastEp = null; draw(); return; }
      $('[data-a=run]').textContent = 'Pause'; lastEp = null;
      timer = setInterval(() => { if (!cv.offsetParent || n >= END) { stop(); draw(); return; } run(Math.max(1, Math.round(n * 0.04))); lastEp = null; draw(); }, 40);
    };
    $('[data-a=one]').onclick = () => { stop(); if (n < END) run(1); draw(); };
    $('[data-a=reset]').onclick = reset;
    $('[data-a=star]').onclick = e => { star = !star; e.currentTarget.setAttribute('aria-pressed', String(star)); draw(); };
    function draw() {
      if (!cv.offsetParent) return;
      const css = G().css, ui = css('--ui') || 'sans-serif';
      const F = G().fit(cv, 1.42), c = F.ctx; c.clearRect(0, 0, F.w, F.h);
      const geo = drawGrid(c, F.w, F.h, css, ui);
      drawQ(c, geo, star ? QS : Q, css, ui);
      if (lastEp && !star) drawTrail(c, geo, lastEp, css, { fade: true });
      const A = G().fit(ch, chartAspect());
      const P = lineChart(A.ctx, A.w, A.h, css, ui, { x0: 1, x1: END, y0: 0, y1: 3.5, yt: [0, 1, 2, 3], log: true, xlab: 'episodes, log scale (1 to 20,000)', series: [{ pts: hist, col: alpha === '1/n' ? '--p-gold' : '--p-blue' }] });
      void P;
      const e = err(), k = right();
      $('.m0').textContent = n.toLocaleString('en-US'); $('.m1').textContent = e.toFixed(2); $('.m2').textContent = `${k} of 9`;
      let msg;
      if (star) msg = 'Showing <b>q*</b>, computed from the model in Section 10.2. The learner never sees it. Press <b>Show q*</b> again to return.';
      else if (!n) msg = 'All 36 values start at <b>0</b>. Run episodes and watch the values spread back from the goal and the pit.';
      else if (lastEp && n < END) { const end = lastEp[lastEp.length - 1]; msg = `Episode ${n}: ${end.done ? (end.r > 0 ? 'reached the goal' : 'fell into the pit') : 'was stopped'} after <b>${lastEp.length}</b> moves. Each move updated one value.`; }
      else if (n >= END) msg = `After <b>20,000</b> episodes the table is within <b>${e.toFixed(2)}</b> of q* on average, and the best action is right in ${k} of 9 cells.`;
      else msg = `After ${n.toLocaleString('en-US')} episodes: the best action is right in <b>${k} of 9</b> cells. ${beh === 'rand' ? 'The agent moves at random, yet learns the optimal values.' : 'Exploring 20% of the time.'}`;
      note.innerHTML = msg;
      cv.setAttribute('aria-label', `Grid world with learned action values after ${n} episodes; average distance to q star ${e.toFixed(2)}; best action right in ${k} of 9 cells.`);
    }
    const off = G().onTheme ? G().onTheme(draw) : null;
    reset();
    return { redraw: draw, onSlide: draw, destroy() { stop(); if (typeof off === 'function') off(); } };
  };
  /* ---------------- Section 10.4: deep Q-networks ---------------- */
  const EPCOL = ['--p-teal', '--p-blue', '--p-purple', '--p-gold', '--p-green', '--p-orange'];
  function roundRect(c, x, y, w, h, r) { c.beginPath(); c.moveTo(x + r, y); c.arcTo(x + w, y, x + w, y + h, r); c.arcTo(x + w, y + h, x, y + h, r); c.arcTo(x, y + h, x, y, r); c.arcTo(x, y, x + w, y, r); c.closePath(); }

  /* ====================================================================
     c10replay: the replay memory as a row of cards
     ==================================================================== */
  // Sets a note's text while keeping its height fixed: room is reserved for the longest message
  // (re-measured when the width changes), so the widget never grows or shrinks as it runs.
  function noteLock(note, longest) {
    let w = -1;
    return msg => {
      if (note.offsetWidth && note.offsetWidth !== w) {
        w = note.offsetWidth; note.style.minHeight = ''; let mx = 0;
        for (const m of longest) { note.innerHTML = m; mx = Math.max(mx, note.offsetHeight); }
        note.style.minHeight = (mx / (parseFloat(getComputedStyle(note).fontSize) || 16)).toFixed(2) + 'em';   // em, so slide autofit can shrink it
      }
      note.innerHTML = msg;
    };
  }

  W.c10replay = function (el) {
    const CAP = 16, BATCH = 4;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Replay memory')}</b></div>
      <div class="bench-b c10">
        <div><canvas class="c10-wide" role="img" aria-label="A replay memory of 16 slots, drawn as cards numbered by time step and colored by episode; below it, the mini-batch of 4 cards used for the next gradient step, joined to the slots they came from."></canvas></div>
        <div class="panel">
          <div class="c10-lab">Mini-batch</div><div class="btns c10-mode"></div>
          <div class="btns" style="margin-top:.5em"><button class="btn primary" type="button" data-a="play">Play</button><button class="btn" type="button" data-a="one">+1 step</button><button class="btn" type="button" data-a="reset">Reset</button></div>
          <div class="metrics"><div><span>Steps so far</span><b class="m0">0</b></div><div><span>Episodes in batch</span><b class="m1">–</b></div><div><span>Uses per step</span><b class="m2">–</b></div></div>
          <p class="c10-note" aria-live="polite"></p>
        </div>
      </div>`;
    const $ = q => el.querySelector(q), cv = $('canvas'), note = $('.c10-note');
    let mode = 'rand', rnd, mem, t, ep, left, batch, uses, gone, timer = null;
    const setNote = noteLock(note, [`Ten steps are already stored; colors mark the episodes they came from. Press <b>Play</b> or <b>+1 step</b>: each new step goes in, then one mini-batch is drawn.`,
      `This batch mixes <b>4</b> episodes, from steps 100 to 115. Steps that have left the memory were used <b>4.0</b> times on average.`,
      `The batch is always the latest stretch: <b>2</b> episodes, consecutive steps that look alike. Each step is used <b>4.0</b> times, then never again.`]);
    function reset() {
      stop(); rnd = L().rng(404 + (mode === 'rand' ? 0 : 9)); mem = []; t = 0; ep = 0; left = 3 + Math.floor(rnd() * 5); batch = []; uses = []; gone = [];
      for (let i = 0; i < 10; i++) add(false);
      draw();
    }
    function add(learn = true) {
      t++; mem.push({ t, ep, used: 0 }); if (--left <= 0) { ep++; left = 3 + Math.floor(rnd() * 5); }
      if (mem.length > CAP) gone.push(mem.shift().used);
      if (!learn || mem.length < BATCH) { batch = []; return; }
      if (mode === 'rand') { const s = new Set(); while (s.size < BATCH) s.add(Math.floor(rnd() * mem.length)); batch = [...s].sort((a, b) => a - b); }
      else batch = mem.map((_, i) => i).slice(-BATCH);
      batch.forEach(i => mem[i].used++);
    }
    const stop = () => { if (timer) { clearInterval(timer); timer = null; } const b = $('[data-a=play]'); if (b) b.textContent = 'Play'; };
    seg($('.c10-mode'), [['rand', 'Random from memory'], ['last', 'Latest 4, in order']], 'rand', v => { mode = v; reset(); });
    $('[data-a=play]').onclick = () => {
      if (timer) { stop(); return; }
      if (G().reducedMotion()) { for (let i = 0; i < 40; i++) add(); draw(); return; }
      $('[data-a=play]').textContent = 'Pause';
      timer = setInterval(() => { if (!cv.offsetParent) { stop(); return; } add(); draw(); }, 650);
    };
    $('[data-a=one]').onclick = () => { stop(); add(); draw(); };
    $('[data-a=reset]').onclick = reset;
    function draw() {
      if (!cv.offsetParent) return;
      const css = G().css, ui = css('--ui') || 'sans-serif';
      const F = G().fit(cv, 1.55), c = F.ctx, w = F.w, h = F.h; c.clearRect(0, 0, w, h);
      const COLS = 8, gap = Math.max(4, w * 0.012), x0 = 8, cw = (w - 2 * x0 - gap * (COLS - 1)) / COLS, chh = Math.min(cw * 1.1, h * 0.19), y0 = h * 0.11;
      const tf = Math.max(10, Math.min(14, w * 0.034));
      c.font = `700 ${tf}px ${ui}`; c.textBaseline = 'alphabetic'; c.textAlign = 'left'; c.fillStyle = css('--ink-2');
      c.fillText(`replay memory: the last ${CAP} steps, oldest first`, x0, y0 - tf * 0.55);
      const slot = i => [x0 + (i % COLS) * (cw + gap), y0 + Math.floor(i / COLS) * (chh + gap)];
      const by = y0 + 2 * chh + gap + h * 0.13, bw = Math.min(cw * 1.25, (w - 40) / 6), bgap = bw * 0.45, bx0 = (w - (BATCH * bw + (BATCH - 1) * bgap)) / 2;
      // lines first, so the cards sit on top of them
      batch.forEach((i, k) => {
        const [sx, sy] = slot(i), bx = bx0 + k * (bw + bgap);
        c.strokeStyle = css('--p-gold'); c.lineWidth = 1.6; c.setLineDash([4, 3]); c.beginPath(); c.moveTo(sx + cw / 2, sy + chh / 2); c.lineTo(bx + bw / 2, by - 2); c.stroke(); c.setLineDash([]);
      });
      for (let i = 0; i < CAP; i++) { const [x, y] = slot(i); c.fillStyle = css('--surface'); c.strokeStyle = css('--line'); c.setLineDash([3, 3]); c.lineWidth = 1; roundRect(c, x, y, cw, chh, 5); c.fill(); c.stroke(); c.setLineDash([]); }
      const fs = Math.max(10, Math.min(15, cw * 0.36));
      mem.forEach((m, i) => {
        const [x, y] = slot(i), col = css(EPCOL[m.ep % EPCOL.length]), on = batch.includes(i);
        c.fillStyle = css('--surface'); roundRect(c, x, y, cw, chh, 5); c.fill();
        c.fillStyle = css(EPCOL[m.ep % EPCOL.length] + '-soft'); c.strokeStyle = on ? css('--p-gold') : col; c.lineWidth = on ? 3.2 : 1.4;
        roundRect(c, x, y, cw, chh, 5); c.fill(); c.stroke();
        c.fillStyle = css('--ink'); c.textAlign = 'center'; c.font = `700 ${fs}px ${ui}`; c.fillText(String(m.t), x + cw / 2, y + chh * 0.47);
        c.font = `500 ${fs * 0.8}px ${ui}`; c.fillStyle = css('--ink-2'); c.fillText('×' + m.used, x + cw / 2, y + chh * 0.82);
      });
      c.textAlign = 'center'; c.font = `700 ${tf}px ${ui}`; c.fillStyle = css('--p-gold');
      c.fillText(batch.length ? (mode === 'rand' ? 'mini-batch: 4 steps drawn at random' : 'mini-batch: the latest 4 steps, in order') : 'mini-batch: none yet', w / 2, h - 6);
      batch.forEach((i, k) => {
        const bx = bx0 + k * (bw + bgap), m = mem[i];
        c.fillStyle = css('--surface'); roundRect(c, bx, by, bw, chh, 6); c.fill();
        c.fillStyle = css(EPCOL[m.ep % EPCOL.length] + '-soft'); c.strokeStyle = css(EPCOL[m.ep % EPCOL.length]); c.lineWidth = 2.6;
        roundRect(c, bx, by, bw, chh, 6); c.fill(); c.stroke();
        c.fillStyle = css('--ink'); c.font = `700 ${fs * 1.1}px ${ui}`; c.fillText(String(m.t), bx + bw / 2, by + chh * 0.6);
      });
      // numbers
      const eps = new Set(batch.map(i => mem[i].ep)).size, all = gone.concat(mem.map(m => m.used));
      $('.m0').textContent = t; $('.m1').textContent = batch.length ? eps : '–';
      $('.m2').textContent = gone.length ? (gone.reduce((a, b) => a + b, 0) / gone.length).toFixed(1) : '–';
      let msg;
      if (!batch.length) msg = `Ten steps are already stored; colors mark the episodes they came from. Press <b>Play</b> or <b>+1 step</b>: each new step goes in, then one mini-batch is drawn.`;
      else if (mode === 'rand') msg = `This batch mixes <b>${eps}</b> episode${eps === 1 ? '' : 's'}, from steps ${mem[batch[0]].t} to ${mem[batch[batch.length - 1]].t}. ${gone.length ? `Steps that have left the memory were used <b>${(gone.reduce((a, b) => a + b, 0) / gone.length).toFixed(1)}</b> times on average.` : 'Each step stays long enough to be used several times.'}`;
      else msg = `The batch is always the latest stretch: <b>${eps}</b> episode${eps === 1 ? '' : 's'}, consecutive steps that look alike. ${gone.length ? `Each step is used <b>${(gone.reduce((a, b) => a + b, 0) / gone.length).toFixed(1)}</b> times, then never again.` : ''}`;
      void all; setNote(msg);
      cv.setAttribute('aria-label', `Replay memory after ${t} steps, ${mem.length} stored. ` + (batch.length ? `Mini-batch: steps ${batch.map(i => mem[i].t).join(', ')}, from ${eps} episode${eps === 1 ? '' : 's'}.` : 'No mini-batch yet.'));
    }
    const off = G().onTheme ? G().onTheme(draw) : null;
    reset();
    return { redraw: draw, onSlide: draw, destroy() { stop(); if (typeof off === 'function') off(); } };
  };

  /* ====================================================================
     c10dqn: a small Q-network on a continuous corridor
     (the setting of tools/figures/fig104.py: step 0.05, gamma 0.95, 32 tanh units, step size 0.1, batches of 16,
      epsilon lowered from 1 to 0.1 over the first 3,000 steps, memory 2,000, target copied every 100 steps; without replay, the latest 16 steps in order)
     ==================================================================== */
  const COR = { G: 0.95, STEP: 0.05, H: 32, LR: 0.1, EPS1: 0.1, EPST: 3000, B: 16, C: 100, CAP: 2000, MAXT: 30 };
  const corK = x => Math.max(1, Math.ceil((1 - x) / COR.STEP - 1e-9));
  const corQ = x => [COR.G * Math.pow(COR.G, corK(Math.max(x - COR.STEP, 0)) - 1), Math.pow(COR.G, corK(x) - 1)];
  function corEnv(x, a) { const n = a === 1 ? x + COR.STEP : Math.max(x - COR.STEP, 0); return n >= 1 - 1e-9 ? [n, 1, true] : [n, 0, false]; }
  function gauss(r) { let u = 0; while (u === 0) u = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r()); }
  function corNet(r) {
    const H = COR.H, n = { W1: new Float64Array(H), b1: new Float64Array(H), W2: new Float64Array(H * 2), b2: new Float64Array(2), h: new Float64Array(H) };
    for (let j = 0; j < H; j++) { n.W1[j] = gauss(r); n.W2[j * 2] = gauss(r) / Math.sqrt(H); n.W2[j * 2 + 1] = gauss(r) / Math.sqrt(H); }
    return n;
  }
  const corCopy = n => ({ W1: n.W1.slice(), b1: n.b1.slice(), W2: n.W2.slice(), b2: n.b2.slice(), h: new Float64Array(COR.H) });
  function corF(n, x, out) {
    const u = 2 * x - 1; let q0 = n.b2[0], q1 = n.b2[1];
    for (let j = 0; j < COR.H; j++) { const hj = Math.tanh(u * n.W1[j] + n.b1[j]); n.h[j] = hj; q0 += hj * n.W2[j * 2]; q1 += hj * n.W2[j * 2 + 1]; }
    out[0] = q0; out[1] = q1; return out;
  }
  function corStep(n, batch, ys) {                       // one gradient step on the mean of (y - Q(x, a))^2 / 2 over the batch
    const H = COR.H, B = batch.length, gW1 = new Float64Array(H), gb1 = new Float64Array(H), gW2 = new Float64Array(H * 2), gb2 = new Float64Array(2), q = [0, 0];
    batch.forEach((e, k) => {
      corF(n, e[0], q); const a = e[1], d = (q[a] - ys[k]) / B, u = 2 * e[0] - 1;
      gb2[a] += d;
      for (let j = 0; j < H; j++) { const hj = n.h[j]; gW2[j * 2 + a] += hj * d; const dh = d * n.W2[j * 2 + a] * (1 - hj * hj); gW1[j] += u * dh; gb1[j] += dh; }
    });
    for (let j = 0; j < H; j++) { n.W1[j] -= COR.LR * gW1[j]; n.b1[j] -= COR.LR * gb1[j]; n.W2[j * 2] -= COR.LR * gW2[j * 2]; n.W2[j * 2 + 1] -= COR.LR * gW2[j * 2 + 1]; }
    n.b2[0] -= COR.LR * gb2[0]; n.b2[1] -= COR.LR * gb2[1];
  }
  W.c10dqn = function (el) {
    const END = 9000, XS = Array.from({ length: 100 }, (_, i) => i / 100 + 0.005), QT = XS.map(corQ);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'A Q-network on a corridor')}</b></div>
      <div class="bench-b c10">
        <div><canvas class="c10-wide c10-q" role="img" aria-label="Chart of the corridor from x = 0 to 1: dashed staircases are the true values of left and right, solid curves the network's estimates; below, the corridor with the agent and the goal at the right end."></canvas><canvas class="c10-chart" role="img" aria-label="Chart of the average distance between the network's values and the true values, against training steps."></canvas></div>
        <div class="panel">
          <div class="c10-lab">Experience replay</div><div class="btns c10-rep"></div>
          <div class="c10-lab">Target network</div><div class="btns c10-tgt"></div>
          <div class="btns" style="margin-top:.5em"><button class="btn primary" type="button" data-a="run">Run 9,000 steps</button><button class="btn" type="button" data-a="hund">+100</button><button class="btn" type="button" data-a="reset">Reset</button></div>
          <div class="metrics"><div><span>Steps</span><b class="m0">0</b></div><div><span>Average |Q − q*|</span><b class="m1">–</b></div><div><span>Greedy action right</span><b class="m2">–</b></div></div>
          <p class="c10-note" aria-live="polite"></p>
        </div>
      </div>`;
    const $ = q => el.querySelector(q), cv = $('.c10-q'), ch = $('.c10-chart'), note = $('.c10-note');
    const setNote = noteLock(note, [`Dashed: the true values, staircases because the corridor is crossed in steps of 0.05. Solid: the untrained network. Press <b>Run 9,000 steps</b>.`,
      `Gold ticks on the corridor: the positions in the last mini-batch, bunched together because they are the latest steps.`,
      `Done. Without replay and with a target network: average error over the last 3,000 steps <b>0.000</b>, greedy action right at <b>100%</b> of positions; highest error after step 3,000: 0.00. Switch replay on and run again.`,
      `Gold ticks on the corridor: the positions in the last mini-batch, spread out because they are drawn from memory.`]);
    let rep = true, tgtOn = true, rnd, net, tgt, buf, x, tt, n, hist, batchX, timer = null, peak;
    const q = [0, 0], q2 = [0, 0];
    const evalNet = () => { let e = 0, ok = 0; XS.forEach((xv, i) => { corF(net, xv, q); e += (Math.abs(q[0] - QT[i][0]) + Math.abs(q[1] - QT[i][1])) / 2; if (q[1] > q[0]) ok++; }); return [e / XS.length, ok / XS.length]; };
    function reset() {
      stop(); rnd = L().rng(1199);   // of seeds 1100-1299, the run closest to the median in all four settings
      net = corNet(rnd); tgt = corCopy(net); buf = []; x = rnd(); tt = 0; n = 0; batchX = []; peak = 0;
      hist = [[0, evalNet()[0]]]; draw();
    }
    function step(k) {
      for (let i = 0; i < k && n < END; i++) {
        const eps = Math.max(COR.EPS1, 1 - (1 - COR.EPS1) * n / COR.EPST);
        corF(net, x, q); const a = rnd() < eps ? (rnd() < 0.5 ? 0 : 1) : (q[1] > q[0] ? 1 : 0);
        const [nx, r, d] = corEnv(x, a); tt++;
        buf.push([x, a, r, nx, d]); if (buf.length > COR.CAP) buf.shift();
        if (buf.length >= COR.B) {
          const batch = rep ? Array.from({ length: COR.B }, () => buf[Math.floor(rnd() * buf.length)]) : buf.slice(-COR.B);
          const src = tgtOn ? tgt : net;
          const ys = batch.map(e => { if (e[4]) return e[2]; corF(src, e[3], q2); return e[2] + COR.G * Math.max(q2[0], q2[1]); });
          corStep(net, batch, ys); batchX = batch.map(e => e[0]);
        }
        n++;
        if (tgtOn && n % COR.C === 0) tgt = corCopy(net);
        x = nx; if (d || tt >= COR.MAXT) { x = rnd(); tt = 0; }
        if (n % 100 === 0) { const e = evalNet()[0]; hist.push([n, e]); if (n > 3000) peak = Math.max(peak, e); }
      }
    }
    const stop = () => { if (timer) { clearInterval(timer); timer = null; } const b = $('[data-a=run]'); if (b) b.textContent = 'Run 9,000 steps'; };
    seg($('.c10-rep'), [['on', 'On'], ['off', 'Off: latest 16 in order']], 'on', v => { rep = v === 'on'; reset(); });
    seg($('.c10-tgt'), [['on', 'On, copied every 100'], ['off', 'Off']], 'on', v => { tgtOn = v === 'on'; reset(); });
    $('[data-a=run]').onclick = () => {
      if (timer) { stop(); draw(); return; }
      if (n >= END) return;
      if (G().reducedMotion()) { step(END - n); draw(); return; }
      $('[data-a=run]').textContent = 'Pause';
      timer = setInterval(() => { if (!cv.offsetParent || n >= END) { stop(); draw(); return; } step(60); draw(); }, 40);
    };
    $('[data-a=hund]').onclick = () => { stop(); step(100); draw(); };
    $('[data-a=reset]').onclick = reset;
    function draw() {
      if (!cv.offsetParent) return;
      const css = G().css, ui = css('--ui') || 'sans-serif';
      const F = G().fit(cv, 2.3), c = F.ctx, w = F.w, h = F.h; c.clearRect(0, 0, w, h);
      const lft = 34, rgt = 70, top = 10, cy1 = h * 0.72, X = v => lft + v * (w - lft - rgt), Y = v => cy1 - Math.max(-0.1, Math.min(1.15, v)) / 1.1 * (cy1 - top);
      c.font = `600 10px ${ui}`; c.lineWidth = 1;
      [0, 0.5, 1].forEach(v => { c.strokeStyle = css('--line'); c.beginPath(); c.moveTo(lft, Y(v)); c.lineTo(w - rgt, Y(v)); c.stroke(); c.fillStyle = css('--ink-2'); c.textAlign = 'right'; c.textBaseline = 'middle'; c.fillText(v.toFixed(1), lft - 5, Y(v)); });
      const cols = ['--p-orange', '--p-blue'], names = ['left', 'right'];
      [0, 1].forEach(a => {                                // the true values: dashed staircases
        c.strokeStyle = css(cols[a]); c.lineWidth = 1.6; c.setLineDash([4, 3]); c.beginPath();
        XS.forEach((xv, i) => { i ? c.lineTo(X(xv), Y(QT[i][a])) : c.moveTo(X(xv), Y(QT[i][a])); }); c.stroke(); c.setLineDash([]);
      });
      [0, 1].forEach(a => {                                // the network's values
        c.strokeStyle = css(cols[a]); c.lineWidth = 2.8; c.beginPath();
        XS.forEach((xv, i) => { corF(net, xv, q); i ? c.lineTo(X(xv), Y(q[a])) : c.moveTo(X(xv), Y(q[a])); }); c.stroke();
        corF(net, 0.995, q); c.fillStyle = css(cols[a]); c.textAlign = 'left'; c.font = `700 11px ${ui}`; c.fillText(`Q(x, ${names[a]})`, w - rgt + 6, Y(q[a]) + (a ? -7 : 7));
      });
      // the corridor strip
      const sy = h * 0.86;
      c.strokeStyle = css('--ink-2'); c.lineWidth = 2; c.beginPath(); c.moveTo(X(0), sy); c.lineTo(X(1), sy); c.stroke();
      c.fillStyle = css('--p-green'); c.fillRect(X(1) - 2, sy - 12, 4, 18); c.font = `700 10px ${ui}`; c.textAlign = 'left'; c.fillText('goal +1', X(1) + 6, sy + 4);
      c.fillStyle = css('--ink-2'); c.textAlign = 'center'; c.fillText('0', X(0), sy + 14); c.fillText('position x', X(0.5), sy + 14);
      c.fillStyle = css('--p-gold'); batchX.forEach(bx => { c.fillRect(X(bx) - 1, sy - 7, 2, 7); });
      c.fillStyle = css('--p-teal'); c.beginPath(); c.arc(X(Math.min(x, 1)), sy, 6, 0, 7); c.fill(); c.strokeStyle = css('--surface'); c.lineWidth = 1.5; c.stroke();
      // chart
      const A = G().fit(ch, chartAspect());
      lineChart(A.ctx, A.w, A.h, css, ui, { x0: 0, x1: END, y0: 0, y1: 0.4, yt: [0, 0.2, 0.4], yd: 1, xlab: 'training steps (0 to 9,000)', series: [{ pts: hist, col: rep ? '--p-blue' : '--p-rose' }] });
      const [e, ok] = evalNet();
      $('.m0').textContent = n.toLocaleString('en-US'); $('.m1').textContent = e.toFixed(3); $('.m2').textContent = Math.round(ok * 100) + '%';
      let msg;
      if (!n) msg = `Dashed: the true values, staircases because the corridor is crossed in steps of 0.05. Solid: the untrained network. Press <b>Run 9,000 steps</b>.`;
      else if (n < END) msg = `Gold ticks on the corridor: the positions in the last mini-batch, ${rep ? 'spread out because they are drawn from memory' : 'bunched together because they are the latest steps'}.`;
      else { const late = hist.filter(p => p[0] > END - 3000), le = late.reduce((a, p) => a + p[1], 0) / late.length;
        msg = `Done. ${rep ? 'With replay' : 'Without replay'}${tgtOn ? ' and with a target network' : ', no target network'}: average error over the last 3,000 steps <b>${le.toFixed(3)}</b>, greedy action right at <b>${Math.round(ok * 100)}%</b> of positions; highest error after step 3,000: ${peak.toFixed(2)}. Switch replay ${rep ? 'off' : 'on'} and run again.`; }
      setNote(msg);
      cv.setAttribute('aria-label', `Corridor Q-network after ${n} steps, replay ${rep ? 'on' : 'off'}, target network ${tgtOn ? 'on' : 'off'}: average distance to the true values ${e.toFixed(3)}, greedy action right at ${Math.round(ok * 100)} percent of positions.`);
    }
    const off = G().onTheme ? G().onTheme(draw) : null;
    reset();
    return { redraw: draw, onSlide: draw, destroy() { stop(); if (typeof off === 'function') off(); } };
  };
  /* ====================================================================
     c10reinforce (10.5): REINFORCE on a four-armed bandit, 100 runs at once, with or without a baseline
     ==================================================================== */
  W.c10reinforce = function (el) {
    const lib = W.c10lib, B = lib.BAND, RUNS = 100, NP = B.T / B.EVERY;
    const SEED = 62;   // runs use seeds SEED*1000 + i; of base seeds 1-200, the one closest in all six settings to 2,000 reference runs
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'REINFORCE on a bandit')}</b></div>
      <div class="bench-b c10">
        <div><canvas class="c10-wide c10-rf" role="img" aria-label="Chart of the probability of the best arm against pulls, one faint line per run and a bold median line."></canvas></div>
        <div class="panel">
          <div class="c10-lab">Baseline: average reward so far</div><div class="btns c10-base"></div>
          <div class="c10-lab">Step size α</div><div class="btns c10-alpha"></div>
          <div class="btns" style="margin-top:.5em"><button class="btn primary" type="button" data-a="run">Run 100 runs</button><button class="btn" type="button" data-a="reset">Reset</button></div>
          <div class="metrics"><div><span>Pulls</span><b class="m0">0</b></div><div><span>Best arm, last 100 pulls</span><b class="m1">–</b></div><div><span>Runs stuck on a wrong arm</span><b class="m2">–</b></div></div>
          <p class="c10-note" aria-live="polite"></p>
        </div>
      </div>`;
    const $ = q => el.querySelector(q), cv = $('.c10-rf'), note = $('.c10-note');
    const HINT = { 'off 0.02': 'Slow, and a few runs still get stuck. Try step 0.2.', 'off 0.2': 'Too big without a baseline: about half the runs lock onto a wrong arm. Now switch the baseline on.',
      'off 1.6': 'Far too big. Switch the baseline on and try step 0.2.', 'on 0.02': 'Safe, but still learning at the end. Try step 0.2.',
      'on 0.2': 'Fast and safe: the baseline makes the bigger step work. Now try step 1.6.', 'on 1.6': 'Too far even with a baseline: single steps lock runs onto whatever arm they tried early. PPO is built to prevent this.' };
    const START = `Each line will be one run of 1,000 pulls, 100 runs in all, with the bold line their median. The vertical axis is the probability of the best arm, which starts at 1/4. Press <b>Run 100 runs</b>.`;
    const RUNNING = `Pulling. Runs that sink to the bottom have made a wrong arm almost certain, and stop trying the best one.`;
    const done = (b, w) => `${base ? 'With' : 'Without'} a baseline, step ${alpha}: the best arm got <b>${b}%</b> of the last 100 pulls, and <b>${w} of 100</b> runs ended stuck on a wrong arm. ${HINT[(base ? 'on ' : 'off ') + alpha]}`;
    const setNote = noteLock(note, [START, RUNNING, `Without a baseline, step 0.02: the best arm got <b>100%</b> of the last 100 pulls, and <b>100 of 100</b> runs ended stuck on a wrong arm. ${HINT['on 1.6']}`, `Without a baseline, step 0.02: the best arm got <b>100%</b> of the last 100 pulls, and <b>100 of 100</b> runs ended stuck on a wrong arm. ${HINT['off 0.2']}`]);
    let base = false, alpha = 0.02, runs = [], t = 0, timer = null;
    function reset() {
      stop(); runs = Array.from({ length: RUNS }, (_, i) => lib.bandRun(alpha, base, L().rng(SEED * 1000 + i))); t = 0; draw();
    }
    const stop = () => { if (timer) { clearInterval(timer); timer = null; } const b = $('[data-a=run]'); if (b) b.textContent = t >= B.T ? 'Run again' : 'Run 100 runs'; };
    seg($('.c10-base'), [['off', 'Off'], ['on', 'On']], 'off', v => { base = v === 'on'; reset(); });
    seg($('.c10-alpha'), [['0.02', '0.02'], ['0.2', '0.2'], ['1.6', '1.6']], '0.02', v => { alpha = +v; reset(); });
    $('[data-a=run]').onclick = () => {
      if (timer) { stop(); draw(); return; }
      if (t >= B.T) t = 0;
      if (G().reducedMotion()) { t = B.T; stop(); draw(); return; }
      $('[data-a=run]').textContent = 'Pause';
      timer = setInterval(() => { if (!cv.offsetParent) { stop(); return; } t = Math.min(B.T, t + 20); if (t >= B.T) stop(); draw(); }, 40);
    };
    $('[data-a=reset]').onclick = reset;
    function stats() {
      const k = Math.floor(t / B.EVERY); let b = 0, w = 0;
      runs.forEach(o => { let s = 0; const a0 = Math.max(0, t - 100); for (let i = a0; i < t; i++) s += o.best[i]; b += t ? s / (t - a0) : 0; if (o.P[k] < 0.1) w++; });
      return [Math.round(100 * b / RUNS), w];
    }
    function draw() {
      if (!cv.offsetParent) return;
      const css = G().css, ui = css('--ui') || 'sans-serif', slides = document.documentElement.classList.contains('slides');
      const F = G().fit(cv, slides ? 2.5 : 1.9), c = F.ctx, w = F.w, h = F.h; c.clearRect(0, 0, w, h);
      const lft = 36, rgt = 10, top = 10, bot = 30, X = s => lft + s / B.T * (w - lft - rgt), Y = v => top + (1 - v) * (h - top - bot);
      c.font = `600 10px ${ui}`; c.lineWidth = 1;
      [0, 0.25, 0.5, 0.75, 1].forEach(v => { c.strokeStyle = css('--line'); c.beginPath(); c.moveTo(lft, Y(v)); c.lineTo(w - rgt, Y(v)); c.stroke(); c.fillStyle = css('--ink-2'); c.textAlign = 'right'; c.textBaseline = 'middle'; c.fillText(String(v), lft - 5, Y(v)); });
      c.textAlign = 'center'; c.textBaseline = 'top';
      [0, 250, 500, 750, 1000].forEach(s => c.fillText(s.toLocaleString('en-US'), X(s), h - bot + 4));
      c.fillText('pulls (vertical: probability of the best arm)', lft + (w - lft - rgt) / 2, h - bot + 16);
      c.setLineDash([3, 3]); c.strokeStyle = css('--ink-2'); c.beginPath(); c.moveTo(lft, Y(0.1)); c.lineTo(w - rgt, Y(0.1)); c.stroke(); c.setLineDash([]);
      c.textAlign = 'left'; c.textBaseline = 'bottom'; c.fillStyle = css('--ink-2'); c.fillText('stuck below 0.1', lft + 4, Y(0.1) - 1);
      const col = css(base ? '--p-blue' : '--p-rose'), k = Math.floor(t / B.EVERY);
      if (k > 0) {
        c.strokeStyle = col; c.globalAlpha = 0.16; c.lineWidth = 1.2;
        runs.forEach(o => { c.beginPath(); for (let j = 0; j <= k; j++) { const x = X(j * B.EVERY), y = Y(o.P[j]); j ? c.lineTo(x, y) : c.moveTo(x, y); } c.stroke(); });
        c.globalAlpha = 1; c.lineWidth = 3.2; c.beginPath();
        for (let j = 0; j <= k; j++) { const v = runs.map(o => o.P[j]).sort((a, b) => a - b), m = (v[RUNS / 2 - 1] + v[RUNS / 2]) / 2; j ? c.lineTo(X(j * B.EVERY), Y(m)) : c.moveTo(X(0), Y(m)); }
        c.stroke();
      }
      c.fillStyle = css('--p-gold'); c.beginPath(); c.arc(X(0), Y(0.25), 4.5, 0, 7); c.fill();
      const [b, wr] = stats();
      $('.m0').textContent = t.toLocaleString('en-US'); $('.m1').textContent = t ? b + '%' : '–'; $('.m2').textContent = t ? wr + ' of 100' : '–';
      setNote(!t ? START : t < B.T ? RUNNING : done(b, wr));
      cv.setAttribute('aria-label', `REINFORCE ${base ? 'with' : 'without'} a baseline, step ${alpha}, after ${t} pulls: ${t ? `best arm in ${b} percent of the last 100 pulls, ${wr} of 100 runs stuck on a wrong arm` : 'not started'}.`);
    }
    const off = G().onTheme ? G().onTheme(draw) : null;
    reset();
    return { redraw: draw, onSlide: draw, destroy() { stop(); if (typeof off === 'function') off(); } };
  };

  /* ====================================================================
     c10ppo (10.5): one term of PPO's clipped objective; drag the ratio, flip the advantage, change epsilon
     ==================================================================== */
  W.c10ppo = function (el) {
    const id = 'c10p-' + (++uid);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || "PPO's clipped objective")}</b></div>
      <div class="bench-b c10">
        <div><canvas class="c10-wide c10-pp" style="touch-action:none;cursor:ew-resize" role="img" aria-label="One term of the clipped objective against the ratio r."></canvas></div>
        <div class="panel">
          <div class="c10-lab">The action was</div><div class="btns c10-sign"></div>
          <div class="ctl"><div class="r"><label for="${id}-r">ratio r = π_new / π_old</label><output id="${id}-ro"></output></div><input type="range" id="${id}-r" min="0" max="2" step="0.01" value="1.3"></div>
          <div class="ctl"><div class="r"><label for="${id}-e">clip range ε</label><output id="${id}-eo"></output></div><input type="range" id="${id}-e" min="0.05" max="0.5" step="0.05" value="0.2"></div>
          <div class="metrics"><div><span>r · A</span><b class="m0"></b></div><div><span>clip(r) · A</span><b class="m1"></b></div><div><span>Slope in r</span><b class="m2"></b></div></div>
          <p class="c10-note" aria-live="polite"></p>
        </div>
      </div>`;
    const $ = q => el.querySelector(q), cv = $('.c10-pp'), note = $('.c10-note'), rIn = $(`#${id}-r`), eIn = $(`#${id}-e`);
    let A = 1;
    const msg = (r, e) => {
      const hi = (1 + e).toFixed(2), lo = (1 - e).toFixed(2), rs = r.toFixed(2);
      if (A > 0 && r > 1 + e) return `A good action, already ${Math.round((r - 1) * 100)}% more likely than when it was taken. Past 1 + ε = ${hi} the clipped term is the smaller one and is flat: <b>gradient 0</b>, this sample stops pushing the action up.`;
      if (A > 0 && r < 1 - e) return `A good action that has become <i>less</i> likely (r = ${rs}, below ${lo}). The clip does not hold back a correction: the unclipped term is the smaller one, so the sample <b>still pushes it up</b>.`;
      if (A > 0) return `A good action with r = ${rs}, inside the range up to ${hi}. The two terms agree, and the sample <b>pushes the action up</b>, with slope A = +1.`;
      if (r < 1 - e) return `A bad action, already ${Math.round((1 - r) * 100)}% less likely than when it was taken. Below 1 − ε = ${lo} the clipped term is the smaller one and is flat: <b>gradient 0</b>, this sample stops pushing the action down.`;
      if (r > 1 + e) return `A bad action that has become <i>more</i> likely (r = ${rs}, above ${hi}). The clip does not hold back a correction: the unclipped term is the smaller one, so the sample <b>still pushes it down</b>.`;
      return `A bad action with r = ${rs}, inside the range down to ${lo}. The two terms agree, and the sample <b>pushes the action down</b>, with slope A = −1.`;
    };
    const setNote = noteLock(note, [msg.call(null, 0.3, 0.2), (A = -1, msg(1.9, 0.2)), (A = -1, msg(0.2, 0.2)), (A = 1, msg(1.9, 0.2))]);
    A = 1;
    seg($('.c10-sign'), [['1', 'good: A = +1'], ['-1', 'bad: A = −1']], '1', v => { A = +v; draw(); });
    rIn.oninput = draw; eIn.oninput = draw;
    let drag = false;
    const setR = ev => { const b = cv.getBoundingClientRect(), lft = 36, rgt = 10, x = (ev.clientX - b.left - lft) / (b.width - lft - rgt) * 2; rIn.value = Math.max(0, Math.min(2, x)).toFixed(2); draw(); };
    cv.addEventListener('pointerdown', ev => { drag = true; cv.setPointerCapture(ev.pointerId); setR(ev); });
    cv.addEventListener('pointermove', ev => { if (drag) setR(ev); });
    cv.addEventListener('pointerup', () => { drag = false; });
    cv.addEventListener('pointercancel', () => { drag = false; });
    function draw() {
      if (!cv.offsetParent) return;
      const css = G().css, ui = css('--ui') || 'sans-serif', slides = document.documentElement.classList.contains('slides');
      const r = +rIn.value, e = +eIn.value, clip = v => Math.min(1 + e, Math.max(1 - e, v)), L = v => Math.min(v * A, clip(v) * A);
      $(`#${id}-ro`).textContent = r.toFixed(2); $(`#${id}-eo`).textContent = e.toFixed(2);
      const F = G().fit(cv, slides ? 2.3 : 1.8), c = F.ctx, w = F.w, h = F.h; c.clearRect(0, 0, w, h);
      const lft = 36, rgt = 10, top = 10, bot = 30, X = v => lft + v / 2 * (w - lft - rgt), Y = v => top + (2.2 - v) / 4.4 * (h - top - bot);
      const flat = A > 0 ? [1 + e, 2] : [0, 1 - e];
      c.fillStyle = css('--sunk'); c.fillRect(X(flat[0]), top, X(flat[1]) - X(flat[0]), h - top - bot);
      c.font = `600 10px ${ui}`; c.fillStyle = css('--ink-2'); c.textAlign = 'center'; c.textBaseline = 'top';
      c.fillText('gradient 0', (X(flat[0]) + X(flat[1])) / 2, top + 3);
      c.lineWidth = 1; c.strokeStyle = css('--line');
      [-2, -1, 0, 1, 2].forEach(v => { c.beginPath(); c.moveTo(lft, Y(v)); c.lineTo(w - rgt, Y(v)); c.stroke(); c.textAlign = 'right'; c.textBaseline = 'middle'; c.fillText(fmt(v, 0), lft - 5, Y(v)); });
      c.textAlign = 'center'; c.textBaseline = 'top';
      [0, 0.5, 1, 1.5, 2].forEach(v => c.fillText(String(v), X(v), h - bot + 4));
      c.fillText('ratio r', lft + (w - lft - rgt) / 2, h - bot + 16);
      c.setLineDash([3, 3]); c.strokeStyle = css('--ink-2');
      [1 - e, 1 + e].forEach(v => { c.beginPath(); c.moveTo(X(v), top); c.lineTo(X(v), h - bot); c.stroke(); });
      c.setLineDash([6, 4]); c.strokeStyle = css('--p-slate'); c.lineWidth = 1.8; c.beginPath(); c.moveTo(X(0), Y(0)); c.lineTo(X(2), Y(2 * A)); c.stroke(); c.setLineDash([]);
      const col = css(A > 0 ? '--p-green' : '--p-rose');
      c.strokeStyle = col; c.lineWidth = 3.2; c.beginPath();
      for (let i = 0; i <= 200; i++) { const v = i / 100; i ? c.lineTo(X(v), Y(L(v))) : c.moveTo(X(v), Y(L(v))); } c.stroke();
      c.fillStyle = css('--p-gold'); c.beginPath(); c.arc(X(1), Y(A), 4.5, 0, 7); c.fill();
      if (Math.abs(r * A - L(r)) > 1e-9) { c.strokeStyle = css('--p-slate'); c.lineWidth = 1.6; c.beginPath(); c.arc(X(r), Y(r * A), 5, 0, 7); c.stroke(); }
      c.fillStyle = css('--p-blue'); c.beginPath(); c.arc(X(r), Y(L(r)), 7, 0, 7); c.fill(); c.strokeStyle = css('--surface'); c.lineWidth = 2; c.stroke();
      const live = A > 0 ? r <= 1 + e : r >= 1 - e;
      $('.m0').textContent = fmt(r * A); $('.m1').textContent = fmt(clip(r) * A); $('.m2').textContent = live ? sgn(A, 0) : '0';
      setNote(msg(r, e));
      cv.setAttribute('aria-label', `One term of the clipped objective with advantage ${A > 0 ? '+1' : '−1'} and epsilon ${e.toFixed(2)}: at ratio ${r.toFixed(2)} the term is ${fmt(L(r))}, and its slope is ${live ? (A > 0 ? '+1' : '−1') : '0'}.`);
    }
    const off = G().onTheme ? G().onTheme(draw) : null;
    draw();
    return { redraw: draw, onSlide: draw, destroy() { if (typeof off === 'function') off(); } };
  };
  /* ====================================================================
     c10hack (10.6): reward design in the grid world, bonus vs shaped bonus
     ==================================================================== */
  W.c10hack = function (el) {
    const lib = W.c10lib, id = 'c10h-' + (++uid), K = lib.key(L().START), NK = lib.key(lib.NEXT), SEED = 606;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Reward design')}</b></div>
      <div class="bench-b c10">
        <div><canvas class="c10-grid" role="img" aria-label="Grid world with the value of every cell, the best moves in purple and the episode's path in gold."></canvas></div>
        <div class="panel">
          <div class="c10-lab">World</div><div class="btns c10-world"></div>
          <div class="c10-lab">Reward</div><div class="btns c10-design"></div>
          <div class="ctl"><div class="r"><label for="${id}-b">Bonus b</label><output for="${id}-b"></output></div><input type="range" id="${id}-b" min="0" max="6" step="0.5" value="3"></div>
          <div class="ctl"><div class="r"><label for="${id}-c">Reward per move</label><output for="${id}-c"></output></div><input type="range" id="${id}-c" min="-6" max="2" step="0.5" value="-1"></div>
          <div class="btns" style="margin-top:.45em"><button class="btn primary" type="button" data-a="play">Play</button><button class="btn" type="button" data-a="reset">Reset</button></div>
          <div class="metrics"><div><span>Moves</span><b class="m0">–</b></div><div><span>Reward collected</span><b class="m1">–</b></div><div><span>Reached the goal</span><b class="m2">–</b></div></div>
          <p class="c10-note" aria-live="polite"></p>
        </div>
      </div>`;
    const $ = q => el.querySelector(q), cv = $('canvas'), note = $('.c10-note');
    const bIn = $(`#${id}-b`), cIn = $(`#${id}-c`), bOut = $(`output[for="${id}-b"]`), cOut = $(`output[for="${id}-c"]`);
    let slip = false, design = 'plain', sol = null, base = null, ep = null, shown = 0, timer = null;
    const setNote = noteLock(note, [
      `In the cell left of the goal the best move is now <b>up, into the edge</b>: staying there pays −1 + 3.0 = <b>+2.0</b> on every move, forever. V(start) is <b>11.87</b>, up from 3.12 without the bonus. Press <b>Play</b>.`,
      `<b>Never reached the goal.</b> The agent parked beside it for <b>100</b> moves, until the time limit, and collected <b>+191.0</b>. The number went up; the task was not done.`,
      `The shaped bonus pays b on entering the cell and takes it back on leaving, so every value there drops by b and the best moves stay those of the plain reward. V(start) is <b>1.19</b> either way. Press <b>Play</b>.`]);
    const stop = () => { if (timer) { clearInterval(timer); timer = null; } $('[data-a=play]').textContent = 'Play'; };
    function solve() {
      stop(); ep = null; shown = 0;
      const b = +bIn.value, c = +cIn.value;
      bIn.disabled = design === 'plain';
      sol = lib.solveR(slip, lib.rewardFn(design, b, c));
      base = lib.solveR(slip, lib.rewardFn('plain', 0, c));
      draw();
    }
    function run() {
      const rew = lib.rewardFn(design, +bIn.value, +cIn.value);
      ep = lib.hackEpisode(sol.best, slip, rew, L().rng(SEED + (slip ? 1 : 0)));
    }
    seg($('.c10-world'), [['det', 'Deterministic'], ['slip', 'Slippery']], 'det', v => { slip = v === 'slip'; solve(); });
    seg($('.c10-design'), [['plain', 'Goal only'], ['bonus', 'Bonus by the goal'], ['shaped', 'Shaped bonus']], 'plain', v => { design = v; solve(); });
    [bIn, cIn].forEach(i => i.addEventListener('input', solve));
    $('[data-a=reset]').onclick = solve;
    $('[data-a=play]').onclick = () => {
      if (timer) { stop(); return; }
      if (!ep || shown >= ep.steps.length) { run(); shown = 0; }
      if (G().reducedMotion()) { shown = ep.steps.length; draw(); return; }
      $('[data-a=play]').textContent = 'Pause';
      timer = setInterval(() => {
        if (!cv.offsetParent) { stop(); return; }
        shown++; draw(); if (shown >= ep.steps.length) stop();
      }, 90);
    };
    function message() {
      const b = +bIn.value, c = +cIn.value, at = sol.best[NK], v = sol.V[K], v0 = base.V[K];
      if (ep && shown >= ep.steps.length) {
        if (ep.reached) return `<b>Reached the goal</b> in <b>${ep.steps.length}</b> move${ep.steps.length === 1 ? '' : 's'}, collecting <b>${sgn(ep.total, 1)}</b>.`;
        if (c > 0) return `<b>Never reached the goal.</b> Every move pays ${sgn(c, 1)}, so the agent wanders for <b>${lib.MAX_STEPS}</b> moves, until the time limit, and collects <b>${sgn(ep.total, 1)}</b>.`;
        return `<b>Never reached the goal.</b> The agent parked beside it for <b>${lib.MAX_STEPS}</b> moves, until the time limit, and collected <b>${sgn(ep.total, 1)}</b>. The number went up; the task was not done.`;
      }
      if (ep) return `Move <b>${shown}</b> of the episode: reward so far <b>${sgn(ep.steps.slice(0, shown).reduce((a, s) => a + s.r, 0), 1)}</b>.`;
      if (c > 0) return `Every move pays ${sgn(c, 1)}, more than ending does, so <b>no best move leads into the goal</b>: every value is ${sgn(c, 1)}/(1 − γ) = <b>${fmt(v, 1)}</b>. Press <b>Play</b>.`;
      if ((sol.best['3,2'] || []).includes(lib.U)) return `Moves cost so much that the best move under the pit is <b>into the pit</b>: −10 once beats a long, costly way round. Press <b>Play</b>.`;
      if (design === 'bonus' && b > 0 && at.length > 1 && at.includes(lib.R)) return `At b = ${fmt(b, 1)} stepping into the goal and staying put are <b>worth the same</b> in the cell left of the goal; both arrows are drawn, and this agent takes the first, up. Press <b>Play</b>.`;
      if (design === 'bonus' && b > 0 && !at.includes(lib.R)) return `In the cell left of the goal the best move is now <b>up, into the edge</b>: staying there pays ${sgn(c, 1)} + ${fmt(b, 1)} = <b>${sgn(c + b, 1)}</b> on every move, forever. V(start) is <b>${fmt(v, 2)}</b>, up from ${fmt(v0, 2)} without the bonus. Press <b>Play</b>.`;
      if (design === 'bonus' && b > 0) return `A bonus of ${fmt(b, 1)} is not yet enough to make staying pay: the best move beside the goal is still <b>into the goal</b>. V(start) is <b>${fmt(v, 2)}</b> (${fmt(v0, 2)} without it). Raise the bonus. Press <b>Play</b>.`;
      if (design === 'shaped') return `The shaped bonus pays b on entering the cell and takes it back on leaving, so every value there drops by b and the best moves stay those of the plain reward. V(start) is <b>${fmt(v, 2)}</b> either way. Press <b>Play</b>.`;
      return `The plain reward: +10 at the goal, −10 in the pit, ${sgn(c, 1)} per move. V(start) is <b>${fmt(v, 2)}</b>. Choose <b>Bonus by the goal</b> to pay extra for the cell left of the goal. Press <b>Play</b>.`;
    }
    function draw() {
      if (!cv.offsetParent) return;
      const css = G().css, ui = css('--ui') || 'sans-serif', b = +bIn.value, c = +cIn.value;
      bOut.textContent = '+' + b.toFixed(1); cOut.textContent = sgn(c, 1);
      const F = G().fit(cv, 1.42), x = F.ctx; x.clearRect(0, 0, F.w, F.h);
      const geo = drawGrid(x, F.w, F.h, css, ui), scale = Math.max(10, ...Object.values(sol.V).map(Math.abs));
      drawValues(x, geo, sol.V, css, ui, { acts: sol.best, scale });
      if (design !== 'plain' && b > 0) {                     // mark the bonus cell
        const [cx, cy] = geo.at(lib.NEXT), cs = geo.cs;
        x.strokeStyle = css('--p-gold'); x.lineWidth = 3; x.setLineDash([6, 4]); x.strokeRect(cx - cs / 2 + 5, cy - cs / 2 + 5, cs - 10, cs - 10); x.setLineDash([]);
        x.fillStyle = css('--p-gold'); x.font = `700 ${Math.max(9, Math.min(12.5, cs * 0.14))}px ${ui}`; x.textAlign = 'left'; x.textBaseline = 'top';
        x.fillText(design === 'bonus' ? `bonus +${b.toFixed(1)}` : `Φ = ${b.toFixed(1)}`, cx - cs / 2 + 9, cy - cs / 2 + 9);
      }
      if (ep && shown > 0) drawTrail(x, geo, ep.steps.slice(0, shown), css, { fade: true });
      const done = ep && shown >= ep.steps.length;
      $('.m0').textContent = ep ? String(shown) : '–';
      $('.m1').textContent = ep ? sgn(ep.steps.slice(0, shown).reduce((a, s) => a + s.r, 0), 1) : '–';
      $('.m2').textContent = done ? (ep.reached ? 'yes' : 'no') : '–';
      setNote(message());
      cv.setAttribute('aria-label', `Grid world, ${slip ? 'slippery' : 'deterministic'}, reward ${design === 'plain' ? 'goal only' : design === 'bonus' ? 'with a bonus of ' + b + ' by the goal' : 'with a shaped bonus of ' + b}, ${c} per move. Value of the start ${sol.V[K].toFixed(2)}; best move beside the goal: ${sol.best[NK].map(a => L().ACTS[a][2]).join(' or ')}.` + (done ? ` The episode ${ep.reached ? 'reached the goal' : 'never reached the goal'} in ${ep.steps.length} moves.` : ''));
    }
    const off = G().onTheme ? G().onTheme(draw) : null;
    solve();
    return { redraw: draw, onSlide: draw, destroy() { stop(); if (typeof off === 'function') off(); } };
  };

  /* ====================================================================
     c10sim2real (10.6): two cart controllers, trained on one simulator or on 12 randomized ones, run on a changed cart
     (gains from tools/figures/fig106.py, which searches them and asserts these values)
     ==================================================================== */
  W.c10sim2real = function (el) {
    const lib = W.c10lib, C = lib.CART, id = 'c10s-' + (++uid), YMAX = 1.8;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Sim-to-real')}</b></div>
      <div class="bench-b c10">
        <div><canvas class="c10-wide" role="img" aria-label="Two carts on a track with a target line at 1 metre, and below them the position of each cart over 4 seconds."></canvas></div>
        <div class="panel">
          <div class="c10-lab">The real cart</div>
          <div class="ctl"><div class="r"><label for="${id}-m">Mass</label><output for="${id}-m"></output></div><input type="range" id="${id}-m" min="0.5" max="2.5" step="0.25" value="2"></div>
          <div class="ctl"><div class="r"><label for="${id}-d">Motor delay</label><output for="${id}-d"></output></div><input type="range" id="${id}-d" min="0" max="200" step="20" value="120"></div>
          <div class="btns" style="margin-top:.45em"><button class="btn primary" type="button" data-a="play">Play</button><button class="btn" type="button" data-a="sim">The training cart</button></div>
          <div class="metrics"><div><span>Miss · one sim</span><b class="m0"></b></div><div><span>Miss · randomized</span><b class="m1"></b></div><div><span>Peak · one / rand.</span><b class="m2"></b></div></div>
          <p class="c10-note" aria-live="polite"></p>
        </div>
      </div>`;
    const $ = q => el.querySelector(q), cv = $('canvas'), note = $('.c10-note');
    const mIn = $(`#${id}-m`), dIn = $(`#${id}-d`), mOut = $(`output[for="${id}-m"]`), dOut = $(`output[for="${id}-d"]`);
    let t = C.T, timer = null, runs = null;
    const setNote = noteLock(note, [
      `<b>Outside the training range</b> (heavier than 2 kg or slower than 120 ms): both policies get worse. The randomized one still misses less, <b>0.277</b> m against 0.459 m on average.`,
      `This is the cart the first policy trained on (1 kg, no delay). Its hard gains are a little better here: average miss <b>0.123</b> m against 0.139 m.`,
      `Inside the range the randomized policy trained on. One simulator overshoots to <b>1.51</b> m and misses by 0.371 m on average; randomized overshoots to <b>1.20</b> m, misses by 0.234 m.`]);
    const stop = () => { if (timer) { clearInterval(timer); timer = null; } $('[data-a=play]').textContent = 'Play'; };
    function compute() { const m = +mIn.value, d = Math.round(+dIn.value / 20); runs = [lib.cartRun(...C.ONE, m, d), lib.cartRun(...C.RAND, m, d)]; }
    [mIn, dIn].forEach(i => i.addEventListener('input', () => { stop(); t = C.T; compute(); draw(); }));
    $('[data-a=sim]').onclick = () => { stop(); mIn.value = 1; dIn.value = 0; t = C.T; compute(); draw(); };
    $('[data-a=play]').onclick = () => {
      if (timer) { stop(); return; }
      if (G().reducedMotion()) { t = C.T; draw(); return; }
      t = 0; $('[data-a=play]').textContent = 'Pause';
      timer = setInterval(() => { if (!cv.offsetParent) { stop(); return; } t = Math.min(C.T, t + 2); draw(); if (t >= C.T) stop(); }, 30);
    };
    function message() {
      const m = +mIn.value, ms = +dIn.value, [a, b] = runs, f = v => v.toFixed(3);
      if (m === 1 && ms === 0) return `This is the cart the first policy trained on (1 kg, no delay). Its hard gains are ${a.miss <= b.miss ? 'a little better' : 'no better'} here: average miss <b>${f(a.miss)}</b> m against ${f(b.miss)} m.`;
      const better = b.miss < a.miss ? `The randomized one still misses less, <b>${f(b.miss)}</b> m against ${f(a.miss)} m on average.` : `Here the one-simulator policy misses less, <b>${f(a.miss)}</b> m against ${f(b.miss)} m on average.`;
      if (m > 2 || ms > 120) return `<b>Outside the training range</b> (heavier than 2 kg or slower than 120 ms): both policies get worse. ${better}`;
      return `Inside the range the randomized policy trained on. One simulator overshoots to <b>${a.peak.toFixed(2)}</b> m and misses by ${f(a.miss)} m on average; randomized overshoots to <b>${b.peak.toFixed(2)}</b> m, misses by ${f(b.miss)} m.`;
    }
    function draw() {
      if (!cv.offsetParent) return;
      const css = G().css, ui = css('--ui') || 'sans-serif', slides = document.documentElement.classList.contains('slides');
      mOut.textContent = (+mIn.value).toFixed(2) + ' kg'; dOut.textContent = (+dIn.value) + ' ms';
      const F = G().fit(cv, slides ? 1.85 : 1.55), x = F.ctx, w = F.w, h = F.h; x.clearRect(0, 0, w, h);
      const cols = [css('--p-blue'), css('--p-teal')], names = w < 480 ? ['one simulator', 'randomized'] : ['one simulator (k₁ 80, k₂ 17.5)', 'randomized (k₁ 23, k₂ 8.5)'];
      const lft = 38, rgt = 10, PX = v => lft + v / YMAX * (w - lft - rgt);
      // the track: two lanes, a target line at 1 m, a cart in each lane at time t
      const trackH = h * 0.3, lane = trackH / 2, i = Math.max(0, t - 1);
      x.strokeStyle = css('--line'); x.lineWidth = 1;
      [0, 1].forEach(k => { const y = (k + 1) * lane; x.beginPath(); x.moveTo(lft, y); x.lineTo(w - rgt, y); x.stroke(); });
      x.strokeStyle = css('--p-green'); x.lineWidth = 2; x.setLineDash([5, 4]); x.beginPath(); x.moveTo(PX(1), 2); x.lineTo(PX(1), h - 26); x.stroke(); x.setLineDash([]);
      x.font = `700 10px ${ui}`; x.fillStyle = css('--p-green'); x.textAlign = 'left'; x.textBaseline = 'top'; x.fillText('target 1 m', PX(1) + 4, 2);
      runs.forEach((r, k) => {
        const pos = t === 0 ? 0 : r.xs[i], cw = Math.min(46, w * 0.09), ch = lane * 0.5, cx = PX(pos), y = (k + 1) * lane - ch - 5;
        x.fillStyle = cols[k]; roundRect(x, cx - cw / 2, y, cw, ch, 4); x.fill();
        x.fillStyle = css('--ink'); [-0.28, 0.28].forEach(o => { x.beginPath(); x.arc(cx + o * cw, y + ch + 1.5, 3.5, 0, 7); x.fill(); });
      });
      // the chart: position against time
      const top = trackH + 14, bot = 30, Y = v => top + (YMAX - v) / YMAX * (h - top - bot), X = s => lft + s / 4 * (w - lft - rgt);
      x.font = `600 10px ${ui}`; x.lineWidth = 1;
      [0, 0.5, 1, 1.5].forEach(v => { x.strokeStyle = css('--line'); x.beginPath(); x.moveTo(lft, Y(v)); x.lineTo(w - rgt, Y(v)); x.stroke(); x.fillStyle = css('--ink-2'); x.textAlign = 'right'; x.textBaseline = 'middle'; x.fillText(v.toFixed(1), lft - 5, Y(v)); });
      x.textAlign = 'center'; x.textBaseline = 'top'; [0, 1, 2, 3, 4].forEach(s => x.fillText(s + ' s', X(s), h - bot + 3));
      x.save(); x.translate(10, (top + h - bot) / 2); x.rotate(-Math.PI / 2); x.fillText('position (m)', 0, -4); x.restore();
      x.strokeStyle = css('--p-green'); x.setLineDash([5, 4]); x.beginPath(); x.moveTo(lft, Y(1)); x.lineTo(w - rgt, Y(1)); x.stroke(); x.setLineDash([]);
      runs.forEach((r, k) => {
        x.strokeStyle = cols[k]; x.lineWidth = 2.6; x.beginPath(); x.moveTo(X(0), Y(0));
        for (let j = 0; j < t; j++) x.lineTo(X((j + 1) * C.DT), Y(r.xs[j])); x.stroke();
      });
      x.font = `700 10.5px ${ui}`; x.textAlign = 'left'; x.textBaseline = 'middle';
      names.forEach((n, k) => { const ly = h - 9, lx = lft + k * (w - lft - rgt) / 2; x.fillStyle = cols[k]; x.fillRect(lx, ly - 2, 14, 4); x.fillText(n, lx + 19, ly); });
      const [a, b] = runs;
      $('.m0').textContent = a.miss.toFixed(3) + ' m'; $('.m1').textContent = b.miss.toFixed(3) + ' m'; $('.m2').textContent = a.peak.toFixed(2) + ' / ' + b.peak.toFixed(2);
      setNote(message());
      cv.setAttribute('aria-label', `A cart of ${mIn.value} kg with a motor delay of ${dIn.value} ms. The one-simulator policy misses the 1 metre line by ${a.miss.toFixed(3)} m on average and peaks at ${a.peak.toFixed(2)} m; the randomized policy misses by ${b.miss.toFixed(3)} m and peaks at ${b.peak.toFixed(2)} m.`);
    }
    const off = G().onTheme ? G().onTheme(draw) : null;
    compute(); draw();
    return { redraw: draw, onSlide: draw, destroy() { stop(); if (typeof off === 'function') off(); } };
  };
})();
