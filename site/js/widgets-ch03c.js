/* Chapter 3 animations (third file, Section 3.2).
     Widgets.c3rlloop   the reinforcement-learning loop, step by step, on a tiny grid world
     Widgets.c3project  three numbers to two to one: drag the 3-D cloud, then project it onto the best plane and line
     Widgets.c3explore  every pull of a four-armed bandit labeled EXPLORE or EXPLOIT
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   The animation plays once when it first scrolls into view (or when its slide opens), has Replay and
   "Show the end" buttons, and jumps straight to the end state when the reader prefers reduced motion.
   Pure logic lives in W.c3clib so it can be tested with node:  require('./widgets-ch03c.js') */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  /* ---------------- pure logic: a 4 x 3 grid world ----------------
     Cells are [column, row], row 0 at the top. The agent starts bottom left. Entering the goal pays +10 and
     entering the pit -10 (both end the episode); every other move costs -1, also a move into the wall or the
     edge, which leaves the agent where it was. */
  const COLS = 4, ROWS = 3, START = [0, 2], GOAL = [3, 0], PIT = [3, 1], WALL = [1, 1];
  const ACTS = [[0, -1, 'up'], [1, 0, 'right'], [0, 1, 'down'], [-1, 0, 'left']];
  const R_STEP = -1, R_GOAL = 10, R_PIT = -10, MAX_STEPS = 40;
  const SEED = 17, EPISODES = 30, ALPHA = 0.5, GAMMA = 0.9, EPS = 0.2;
  const same = (a, b) => a[0] === b[0] && a[1] === b[1];
  function step(s, a) {
    const n = [s[0] + ACTS[a][0], s[1] + ACTS[a][1]];
    const blocked = n[0] < 0 || n[0] >= COLS || n[1] < 0 || n[1] >= ROWS || same(n, WALL);
    const ns = blocked ? s.slice() : n;
    if (same(ns, GOAL)) return { s: ns, r: R_GOAL, done: true, blocked };
    if (same(ns, PIT)) return { s: ns, r: R_PIT, done: true, blocked };
    return { s: ns, r: R_STEP, done: false, blocked };
  }
  // small seeded generator (mulberry32), so every run of the page shows the same episodes
  function rng(seed) {
    let t = seed >>> 0;
    return () => { t += 0x6D2B79F5; let x = t; x = Math.imul(x ^ (x >>> 15), x | 1); x ^= x + Math.imul(x ^ (x >>> 7), x | 61); return ((x ^ (x >>> 14)) >>> 0) / 4294967296; };
  }
  const idx = s => s[1] * COLS + s[0];
  function greedy(q, rnd) {
    const m = Math.max(...q), b = []; q.forEach((v, i) => { if (v === m) b.push(i); });
    return b.length === 1 ? b[0] : b[Math.floor(rnd() * b.length)];
  }
  // one episode; with learn = true the table Q is updated after every step (Q-learning)
  function episode(Q, eps, rnd, learn) {
    let s = START.slice(); const steps = [];
    for (let k = 0; k < MAX_STEPS; k++) {
      const a = rnd() < eps ? Math.floor(rnd() * 4) : greedy(Q[idx(s)], rnd);
      const o = step(s, a);
      if (learn) {
        const target = o.r + (o.done ? 0 : GAMMA * Math.max(...Q[idx(o.s)]));
        Q[idx(s)][a] += ALPHA * (target - Q[idx(s)][a]);
      }
      steps.push({ s, a, ns: o.s, r: o.r, done: o.done, blocked: o.blocked });
      s = o.s; if (o.done) break;
    }
    return steps;
  }
  // EPISODES tries with epsilon-greedy exploration, then one try that only follows the learned values
  function learn(episodes = EPISODES, seed = SEED) {
    const rnd = rng(seed), Q = Array.from({ length: COLS * ROWS }, () => [0, 0, 0, 0]), all = [];
    for (let e = 0; e < episodes; e++) all.push(episode(Q, EPS, rnd, true));
    const final = episode(Q, 0, rng(1), false);
    const policy = Q.map(q => q.indexOf(Math.max(...q)));
    return { first: all[0], all, final, Q, policy };
  }
  const total = st => st.reduce((t, x) => t + x.r, 0);
  // what the trail shows after step k, phase p: the cells visited (v counts earlier visits of the same
  // cell, so a second pass is drawn a few px apart) and the bumps into the wall or the edge
  function trail(st, k, p) {
    const pts = [{ s: st[0].s, v: 0, t: -1 }], bumps = [], seen = {}; seen[idx(st[0].s)] = 1;
    const last = p >= 2 ? k : k - 1;
    for (let i = 0; i <= last; i++) {
      const x = st[i];
      if (x.blocked) bumps.push({ s: x.s, a: x.a, v: seen[idx(x.s)] - 1, t: i });
      else { const j = idx(x.ns); seen[j] = (seen[j] || 0) + 1; pts.push({ s: x.ns, v: seen[j] - 1, t: i }); }
    }
    return { pts, bumps };
  }
  // positions inside a cell of size cs (pixels from its top-left corner): label at (lx, ly), trail point at
  // (px, py), policy arrow at (qx, qy), agent radius rad. The trail point stays right of the "start" label.
  function geometry(cs, startW) {
    const lx = 8, ly = 7, rad = Math.max(5, cs * 0.12), lh = Math.max(9, Math.min(12, cs * 0.15)) * 1.25;
    const px = Math.max(cs * 0.64, lx + startW + 8), py = Math.max(cs * 0.6, ly + lh + rad + 9);
    return { lx, ly, px, py, qx: cs * 0.24, qy: Math.max(cs * 0.82, py + cs * 0.08 + 7), rad };
  }
  W.c3clib = { COLS, ROWS, START, GOAL, PIT, WALL, ACTS, SEED, EPISODES, step, rng, learn, total, trail, geometry };

  /* ---------------- pure logic: c3project, three numbers to two to one ----------------
     The 60 sensor readings of Section 3.2 (fig32.py, centered, rounded), the principal directions V (rows: the
     first and second directions of largest spread and the normal of the best plane), the quarter of the plane
     each point falls in, and the share of the spread kept by two numbers (keep) and by one (keep1).
     A view is a position pos in [0, 2]: 0 the 3-D cloud seen from the reader's camera (th, ph), 1 the
     projection onto the best plane, seen face on, 2 the projection onto the first direction, a line. */
  const C3P = { P: [[0.421,0.011,0.356],[0.28,0.392,-0.33],[0.032,-0.281,0.813],[-0.271,0.046,-0.509],[0.855,-0.046,0.474],[-0.782,-0.544,0.097],[0.938,0.369,-0.094],[0.628,-0.13,0.454],[-0.815,0.081,-0.403],[0.742,0.467,0.166],[-0.331,-0.212,0.274],[-0.299,0.293,-0.571],[-0.711,-0.19,-0.051],[0.385,-0.018,0.34],[-0.342,0.161,-0.319],[0.447,0.343,-0.179],[0.216,0.24,0.279],[-0.086,0.086,-0.014],[-0.697,-0.253,-0.596],[0.132,0.184,-0.131],[-1.145,-0.307,-0.616],[0.744,-0.036,0.532],[-0.006,0.047,0.0],[0.559,0.213,-0.11],[0.173,0.287,-0.523],[0.138,-0.421,0.733],[0.287,0.382,-0.356],[-0.019,0.208,-0.06],[0.72,0.617,-0.303],[-1.183,-0.155,-0.702],[-0.509,-0.568,0.46],[-0.048,-0.175,0.323],[-1.114,-0.201,-0.588],[-0.433,-0.289,0.179],[0.415,-0.105,0.242],[-0.626,-0.013,-0.449],[-0.234,-0.167,-0.375],[0.296,-0.09,0.782],[0.487,0.418,-0.249],[0.528,0.336,-0.469],[-0.925,-0.591,0.112],[-0.605,-0.405,0.446],[0.22,-0.078,0.355],[-0.018,-0.273,0.699],[0.622,0.359,-0.426],[0.895,0.223,0.203],[-0.659,-0.468,0.481],[0.719,-0.05,0.627],[0.329,0.41,-0.451],[-0.664,-0.506,0.363],[0.914,0.385,0.033],[0.398,0.389,-0.283],[0.395,0.111,-0.016],[-1.004,-0.262,-0.611],[0.004,-0.103,0.042],[0.3,0.005,-0.092],[0.041,0.055,-0.037],[0.379,0.559,-0.376],[-0.004,-0.077,0.251],[-1.108,-0.661,0.172]],
    V: [[0.9247, 0.3448, 0.1614], [0.0191, -0.4654, 0.8849], [0.3802, -0.8152, -0.4369]],
    quad: [3,1,3,0,3,2,1,3,0,1,2,0,2,3,0,1,3,0,0,1,0,3,1,1,1,3,1,1,1,0,2,2,0,2,3,0,0,3,1,1,2,2,3,3,1,3,2,3,1,2,1,1,1,0,2,1,1,1,3,2],
    keep: 0.9831, keep1: 0.6634 };
  const deg = Math.PI / 180, BOX = 1.45, TH0 = -60 * deg, PH0 = 20 * deg;
  const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const matMul = (A, B) => A.map(r => [0, 1, 2].map(j => r[0] * B[0][j] + r[1] * B[1][j] + r[2] * B[2][j]));
  const transp = A => [0, 1, 2].map(i => [A[0][i], A[1][i], A[2][i]]);
  const ease = u => u <= 0 ? 0 : u >= 1 ? 1 : u * u * (3 - 2 * u);
  // camera rows: screen right, screen up, toward the viewer (azimuth th, elevation ph)
  function camera(th, ph) {
    const r = [-Math.sin(th), Math.cos(th), 0], u = [-Math.sin(ph) * Math.cos(th), -Math.sin(ph) * Math.sin(th), Math.cos(ph)];
    return [r, u, cross3(r, u)];
  }
  function rodrigues(k, a) {
    const [x, y, z] = k, c = Math.cos(a), s = Math.sin(a), t = 1 - c;
    return [[c + x * x * t, x * y * t - z * s, x * z * t + y * s], [y * x * t + z * s, c + y * y * t, y * z * t - x * s], [z * x * t - y * s, z * y * t + x * s, c + z * z * t]];
  }
  function axisAngle(R) {
    const a = Math.acos(Math.max(-1, Math.min(1, (R[0][0] + R[1][1] + R[2][2] - 1) / 2))), s = 2 * Math.sin(a);
    if (Math.abs(s) < 1e-9) return { axis: [0, 0, 1], angle: 0 };
    return { axis: [(R[2][1] - R[1][2]) / s, (R[0][2] - R[2][0]) / s, (R[1][0] - R[0][1]) / s], angle: a };
  }
  const CAM1 = [C3P.V[0], C3P.V[1], cross3(C3P.V[0], C3P.V[1])];
  // the camera on the way from the reader's view (u = 0) to the face-on view of the plane (u = 1)
  function turnCam(th, ph, u) {
    const C0 = camera(th, ph); if (u <= 0) return C0; if (u >= 1) return CAM1;
    const T = axisAngle(matMul(CAM1, transp(C0)));
    return matMul(rodrigues(T.axis, u * T.angle), C0);
  }
  const scr = (C, p) => [dot3(C[0], p), dot3(C[1], p), dot3(C[2], p)];
  function view3(pos, th, ph) {
    const u = ease(Math.min(1, pos)), v = ease(pos - 1), C = turnCam(th, ph, u), n = C3P.V[2], d1 = C3P.V[1];
    const pts = C3P.P.map((p, i) => {
      const sd = dot3(p, n), s1 = dot3(p, d1);
      const a = [0, 1, 2].map(j => p[j] - u * sd * n[j]);             // on the way to the plane
      const q = [0, 1, 2].map(j => a[j] - v * s1 * d1[j]);           // on the way to the first direction
      return { from: scr(C, v > 0 ? a : p), c: scr(C, q), quad: C3P.quad[i] };
    });
    const plane = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => scr(C, [0, 1, 2].map(j => a * 1.35 * C3P.V[0][j] + b * 1.05 * (1 - v) * C3P.V[1][j])));
    const corners = []; for (let i = 0; i < 8; i++) corners.push([i & 1 ? BOX : -BOX, i & 2 ? BOX : -BOX, i & 4 ? BOX : -BOX]);
    const edges = []; for (let i = 0; i < 8; i++) for (const b of [1, 2, 4]) if (!(i & b)) edges.push([scr(C, corners[i]), scr(C, corners[i | b])]);
    const labels = [0, 1, 2].map(j => { const p = [-BOX, -BOX, -BOX]; p[j] = BOX * 1.22; return scr(C, p); });
    const fade = Math.max(0, 1 - 2.5 * u);
    // drop lines while moving: onto the plane (first half of the turn) or onto the line (2-D to 1-D)
    const lineAlpha = v > 0 ? 0.8 * Math.sin(Math.PI * v) : 0.8 * Math.sin(Math.PI * Math.min(1, u / 0.6)) * (u < 0.6 ? 1 : 0);
    return { C, u, v, pts, plane, edges, labels, boxAlpha: fade, lineAlpha, zoom: ease((u - 0.4) / 0.6) };
  }
  // the drawing scale: the 3-D view fits the box from any angle (its half diagonal and the axis labels),
  // the flat views fit the plane; the zoom starts after the box has faded and never lets the turning plane,
  // the points or a visible drop line leave the canvas
  function scale3(w, h, top, bottom, pad, F) {
    const fit = (ex, ey) => Math.min((w / 2 - pad) / ex, ((h - top - bottom) / 2 - pad) / ey);
    const R = Math.hypot(BOX, BOX, BOX * 1.22), k0 = fit(R, R), k1 = fit(1.38, 1.08);
    const k = k0 + (k1 - k0) * F.zoom;
    if (F.zoom <= 0) return k;
    let ex = 1e-9, ey = 1e-9;
    for (const q of [...F.plane, ...F.pts.map(p => p.c), ...(F.lineAlpha > 0.05 ? F.pts.map(p => p.from) : [])]) { ex = Math.max(ex, Math.abs(q[0])); ey = Math.max(ey, Math.abs(q[1])); }
    return Math.min(k, fit(ex, ey));
  }
  // shares of the spread kept by the first two and by the first direction, from the embedded points
  function keptSpread() {
    const P = C3P.P, n = P.length, m = [0, 1, 2].map(j => P.reduce((t, p) => t + p[j], 0) / n);
    const A = [0, 1, 2].map(i => [0, 1, 2].map(j => P.reduce((t, p) => t + (p[i] - m[i]) * (p[j] - m[j]), 0) / n));
    for (let it = 0; it < 50; it++) for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
      if (Math.abs(A[p][q]) < 1e-15) continue;
      const th = 0.5 * Math.atan2(2 * A[p][q], A[q][q] - A[p][p]), c = Math.cos(th), s = Math.sin(th);
      for (let k = 0; k < 3; k++) { const a = A[k][p], b = A[k][q]; A[k][p] = c * a - s * b; A[k][q] = s * a + c * b; }
      for (let k = 0; k < 3; k++) { const a = A[p][k], b = A[q][k]; A[p][k] = c * a - s * b; A[q][k] = s * a + c * b; }
    }
    const ev = [A[0][0], A[1][1], A[2][2]].sort((a, b) => b - a), tot = ev[0] + ev[1] + ev[2];
    return { two: (ev[0] + ev[1]) / tot, one: ev[0] / tot };
  }
  const clampPh = ph => Math.max(-80 * deg, Math.min(80 * deg, ph));

  /* ---------------- pure logic: c3explore, explore or exploit on four machines ----------------
     Each pull draws a uniform number; below epsilon it EXPLORES (a machine at random, the best one included),
     otherwise it EXPLOITS (the machine with the highest estimate; ties broken at random). The chosen machine pays
     1 with its true rate, and its estimate becomes the running average of its rewards. Seeded: Reset replays. */
  const XRATES = [0.50, 0.20, 0.70, 0.35], XSEED = 11, XBEST = 2;
  function xNew(seed = XSEED) { return { rnd: rng(seed), Q: [0, 0, 0, 0], N: [0, 0, 0, 0], hist: [] }; }
  function xPull(S, eps) {
    const u = S.rnd(), explore = u < eps;
    let a;
    if (explore) a = Math.floor(S.rnd() * 4);
    else { const m = Math.max(...S.Q), b = []; S.Q.forEach((q, i) => { if (q === m) b.push(i); }); a = b.length === 1 ? b[0] : b[Math.floor(S.rnd() * b.length)]; }
    const r = S.rnd() < XRATES[a] ? 1 : 0;
    S.N[a] += 1; S.Q[a] += (r - S.Q[a]) / S.N[a];
    const rec = { a, r, explore, u, eps, tie: !explore && S.Q.filter(q => q === Math.max(...S.Q)).length > 1 };
    S.hist.push(rec); return rec;
  }
  function xStats(S) {
    const n = S.hist.length; if (!n) return { n: 0, exploreShare: 0, avg: 0, bestShare: 0 };
    let ex = 0, rw = 0, best = 0; for (const h of S.hist) { ex += h.explore; rw += h.r; best += h.a === XBEST; }
    return { n, exploreShare: ex / n, avg: rw / n, bestShare: best / n };
  }
  Object.assign(W.c3clib, { C3P, view3, scale3, keptSpread, turnCam, CAM1, camera, TH0, PH0, clampPh, XRATES, XBEST, xNew, xPull, xStats });
  if (typeof document === 'undefined') { if (typeof module !== 'undefined') module.exports = W.c3clib; return; }

  const G = () => root.GD;
  let uid = 0;
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in root)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.35 });
    io.observe(el); return io;
  }
  if (!document.getElementById('c3c-style')) {
    const st = document.createElement('style'); st.id = 'c3c-style';
    st.textContent = `
.c3c-wrap canvas { width: 100%; display: block; }
.c3c-note { font: 400 .84em/1.45 var(--ui); color: var(--ink-2); margin: .5em 0; }
.c3c-msg { min-height: 4.4em; }
.c3c-msg4 { min-height: 5.9em; }
.c3c-m4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
html.slides .c3c-m4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
html.slides .c3c-m4 span { font-size: .62em; }
html.slides .c3c-msg4 { min-height: 3.2em; margin: .3em 0; font-size: .82em; }
html.slides .c3c-m4 b { white-space: nowrap; font-size: .9em; }   /* keeps "31% / 69%" on one line, so the tiles stay one row tall */
.c3c-playb { min-width: 5em; }
.c3c-note b { color: var(--ink); }
.c3c-loop { display: grid; grid-template-columns: 1fr 1fr; gap: .35em; margin: .2em 0 .6em; }
.c3c-chip { font: 600 .8em/1.3 var(--ui); color: var(--ink-2); border: 1.5px solid var(--line); border-radius: .5em; padding: .3em .5em; background: var(--surface); }
.c3c-chip span { display: block; font-weight: 400; font-size: .92em; }
.c3c-chip.on { color: var(--ink); border-color: var(--p-gold); background: var(--p-gold-soft); }
.c3c-mode { display: flex; gap: .35em; margin-bottom: .5em; flex-wrap: wrap; }
.c3c-mode .btn[aria-pressed="true"] { outline: 2px solid var(--p-gold); outline-offset: 1px; }`;
    document.head.appendChild(st);
  }

  /* ====================================================================
     c3rlloop: state -> action -> environment -> new state and reward, repeated
     ==================================================================== */
  W.c3rlloop = function (el) {
    const id = 'c3c-' + (++uid);
    const R = learn(), EP = { first: R.first, final: R.final };
    const verdict = st => { const e = st[st.length - 1]; return e.done ? (e.r > 0 ? 'reached the goal' : 'fell into the pit') : 'ran out of steps'; };
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'The reinforcement-learning loop')}</b></div>
      <div class="bench-b c3c-wrap">
        <div><canvas class="c3c-grid" role="img" aria-label="A grid of 4 by 3 cells with a wall in the middle, a goal worth plus 10 at the top right and a pit worth minus 10 just below it. An agent starts at the bottom left and moves one cell per step; every move costs 1. On its first try the agent wanders for ${R.first.length} steps and falls into the pit, total reward ${total(R.first)}. After ${EPISODES} tries it walks straight to the goal in ${R.final.length} steps, total reward ${total(R.final)}."></canvas></div>
        <div class="panel">
          <div class="c3c-mode" role="group" aria-label="Which try to show"><button class="btn" data-m="first" aria-pressed="true">First try</button><button class="btn" data-m="final" aria-pressed="false">After ${EPISODES} tries</button></div>
          <div class="c3c-loop" id="${id}-loop">
            <div class="c3c-chip" data-p="0">1 · State<span>where the agent is</span></div>
            <div class="c3c-chip" data-p="1">2 · Action<span>the move it picks</span></div>
            <div class="c3c-chip" data-p="2">3 · Environment<span>moves it, or not</span></div>
            <div class="c3c-chip" data-p="3">4 · Reward<span>one number back</span></div>
          </div>
          <div class="metrics"><div><span>Step</span><b class="m0">–</b></div><div><span>Reward</span><b class="m1">–</b></div><div><span>Total</span><b class="m2">–</b></div></div>
          <p class="c3c-note c3c-msg" aria-live="polite">Every move costs <b>1</b>. The goal pays <b>+10</b>, the pit <b>−10</b>.</p>
          <div class="btns"><button class="btn primary" data-a="play">Replay</button><button class="btn" data-a="end">Show the end</button></div>
        </div>
      </div>`;
    const $ = q => el.querySelector(q), cv = $('.c3c-grid'), chips = [...el.querySelectorAll('.c3c-chip')], note = $('.c3c-note');
    let mode = 'first', frame = 0, raf = 0, last = 0, seen = null;
    const PH = 0.5;                       // seconds per phase (four phases per step)
    const steps = () => EP[mode], nFrames = () => steps().length * 4;
    function info() {
      const st = steps(), f = Math.min(frame, nFrames() - 1), k = Math.floor(f / 4), p = f % 4, x = st[k];
      let tot = 0; for (let i = 0; i < k; i++) tot += st[i].r; if (p === 3) tot += x.r;
      return { st, k, p, x, tot, end: f === nFrames() - 1 };
    }
    function draw() {
      const I = info();
      chips.forEach((c, i) => c.classList.toggle('on', i === I.p));
      $('.m0').textContent = `${I.k + 1} of ${I.st.length}`;
      $('.m1').textContent = I.p === 3 ? (I.x.r > 0 ? '+' : '−') + Math.abs(I.x.r) : '–';
      $('.m2').textContent = (I.tot < 0 ? '−' : '') + Math.abs(I.tot);
      const txt = I.end ? `The agent <b>${verdict(I.st)}</b> after ${I.st.length} steps. Total reward <b>${total(I.st) < 0 ? '−' : '+'}${Math.abs(total(I.st))}</b>.`
        : [`<b>State:</b> the agent sees the cell it is in.`, `<b>Action:</b> it chooses to move <b>${ACTS[I.x.a][2]}</b>.`,
           I.x.blocked ? `<b>Environment:</b> the move hits ${same([I.x.s[0] + ACTS[I.x.a][0], I.x.s[1] + ACTS[I.x.a][1]], WALL) ? 'the wall' : 'the edge'}; the agent stays put.` : `<b>Environment:</b> the agent moves ${ACTS[I.x.a][2]}.`,
           `<b>Reward:</b> ${I.x.r > 0 ? '+' : '−'}${Math.abs(I.x.r)}${I.x.done ? (I.x.r > 0 ? ', the goal' : ', the pit') : ''}.`][I.p];
      note.innerHTML = txt;
      if (!cv.offsetParent) return;
      const F = G().fit(cv, 1.42), ctx = F.ctx, w = F.w, h = F.h, css = n => G().css(n), ui = css('--ui') || 'sans-serif';
      const pad = 6, cs = Math.min((w - 2 * pad) / COLS, (h - 2 * pad) / ROWS), gx = (w - cs * COLS) / 2, gy = (h - cs * ROWS) / 2;
      const lfs = Math.max(9, Math.min(12, cs * 0.15));          // small cell labels, always in the top-left corner
      ctx.clearRect(0, 0, w, h);
      ctx.font = `700 ${lfs}px ${ui}`;
      const startW = ctx.measureText('start').width;
      // the path runs right of and below the cell centers, clear of the corner labels
      const G_ = geometry(cs, startW);
      const P = (s, v) => [gx + s[0] * cs + G_.px + v * 4, gy + s[1] * cs + G_.py + v * 4];
      for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
        const x = gx + c * cs, y = gy + r * cs, cell = [c, r];
        let fill = css('--sunk'), stroke = css('--line'), lab = '', col = css('--ink-2');
        if (same(cell, WALL)) { fill = css('--p-slate'); stroke = css('--p-slate'); }
        else if (same(cell, GOAL)) { fill = css('--p-green-soft'); stroke = css('--p-green'); lab = 'goal +10'; col = css('--p-green'); }
        else if (same(cell, PIT)) { fill = css('--p-rose-soft'); stroke = css('--p-rose'); lab = 'pit −10'; col = css('--p-rose'); }
        else if (same(cell, START)) lab = 'start';
        ctx.fillStyle = fill; ctx.strokeStyle = stroke; ctx.lineWidth = 1.6;
        ctx.beginPath(); ctx.rect(x + 3, y + 3, cs - 6, cs - 6); ctx.fill(); ctx.stroke();
        ctx.textBaseline = 'top';
        if (lab) { ctx.textAlign = 'left'; ctx.fillStyle = col; ctx.fillText(lab, x + G_.lx, y + G_.ly); }
        if (same(cell, WALL)) { ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillStyle = css('--surface'); ctx.fillText('wall', x + cs / 2, y + cs / 2); }
      }
      const T = trail(I.st, I.k, I.p), cur = T.pts[T.pts.length - 1], gold = css('--p-gold');
      const arrowHead = (x1, y1, ux, uy, sz) => { ctx.beginPath(); ctx.moveTo(x1 + ux * sz, y1 + uy * sz); ctx.lineTo(x1 - uy * sz * 0.8, y1 + ux * sz * 0.8); ctx.lineTo(x1 + uy * sz * 0.8, y1 - ux * sz * 0.8); ctx.closePath(); ctx.fill(); };
      // the learned policy, faintly, in each cell's lower-left corner (not in the agent's cell)
      if (mode === 'final') {
        ctx.strokeStyle = ctx.fillStyle = css('--ink-2'); ctx.globalAlpha = 0.4; ctx.lineWidth = 1.5; ctx.lineCap = 'round';
        for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
          const cell = [c, r]; if (same(cell, WALL) || same(cell, GOAL) || same(cell, PIT) || same(cell, cur.s)) continue;
          const a = ACTS[R.policy[r * COLS + c]], L = cs * 0.08, X = gx + c * cs + G_.qx, Y = gy + r * cs + G_.qy;
          ctx.beginPath(); ctx.moveTo(X - a[0] * L, Y - a[1] * L); ctx.lineTo(X + a[0] * L * 0.4, Y + a[1] * L * 0.4); ctx.stroke();
          arrowHead(X + a[0] * L * 0.4, Y + a[1] * L * 0.4, a[0], a[1], L * 0.6);
        }
        ctx.globalAlpha = 1;
      }
      // the trail: thin, rounded, through the (offset) cell centers; older steps fainter
      ctx.lineWidth = 3; ctx.lineJoin = 'round'; ctx.lineCap = 'round'; ctx.strokeStyle = ctx.fillStyle = gold;
      const n = T.pts.length + T.bumps.length, age = i => 0.3 + 0.7 * (i + 1) / Math.max(1, n);
      for (let i = 1; i < T.pts.length; i++) {
        const [x0, y0] = P(T.pts[i - 1].s, T.pts[i - 1].v), [x1, y1] = P(T.pts[i].s, T.pts[i].v);
        ctx.globalAlpha = age(T.pts[i].t);
        ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
        const L = Math.hypot(x1 - x0, y1 - y0), ux = (x1 - x0) / L, uy = (y1 - y0) / L;
        arrowHead((x0 + x1) / 2, (y0 + y1) / 2, ux, uy, 4.5);
      }
      for (const b of T.bumps) {          // a move into the wall or the edge: a short stub ending in a bar
        const a = ACTS[b.a], [x0, y0] = P(b.s, b.v), L = cs * 0.2, x1 = x0 + a[0] * L, y1 = y0 + a[1] * L;
        ctx.globalAlpha = age(b.t); ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.moveTo(x1 - a[1] * 5, y1 - a[0] * 5); ctx.lineTo(x1 + a[1] * 5, y1 + a[0] * 5); ctx.stroke();
      }
      ctx.lineWidth = 3; ctx.globalAlpha = 0.85;
      T.pts.forEach(q => { const [X, Y] = P(q.s, q.v); ctx.beginPath(); ctx.arc(X, Y, 2.6, 0, 7); ctx.fill(); });
      ctx.globalAlpha = 1;
      // the agent: a small token, with a ring for the phase (dashed: observing; colored: the reward)
      const [ax, ay] = P(cur.s, cur.v), rad = G_.rad;
      ctx.fillStyle = gold; ctx.beginPath(); ctx.arc(ax, ay, rad, 0, 7); ctx.fill();
      ctx.strokeStyle = css('--surface'); ctx.lineWidth = 1.5; ctx.stroke();
      if (I.p === 0) { ctx.strokeStyle = gold; ctx.lineWidth = 2; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.arc(ax, ay, rad + 5, 0, 7); ctx.stroke(); ctx.setLineDash([]); }
      if (I.p === 3) { ctx.strokeStyle = css(I.x.r > 0 ? '--p-green' : I.x.r < -1 ? '--p-rose' : '--p-slate'); ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(ax, ay, rad + 5, 0, 7); ctx.stroke(); }
      if (I.p === 1) {               // the chosen action as a short arrow from the agent
        const a = ACTS[I.x.a], L = cs * (I.x.blocked ? 0.2 : 0.3), x0 = ax + a[0] * (rad + 3), y0 = ay + a[1] * (rad + 3), x1 = x0 + a[0] * L, y1 = y0 + a[1] * L;
        ctx.strokeStyle = ctx.fillStyle = gold; ctx.lineWidth = 2.5; ctx.lineCap = 'round';
        ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke(); arrowHead(x1, y1, a[0], a[1], 6);
      }
    }
    const stop = () => { if (raf) cancelAnimationFrame(raf); raf = 0; };
    function play() {
      stop();
      if (G().reducedMotion()) { frame = nFrames() - 1; draw(); return; }
      frame = 0; last = 0; let acc = 0; draw();
      const tick = ts => {
        if (!cv.offsetParent) { stop(); frame = nFrames() - 1; return; }
        if (!last) last = ts;
        acc += (ts - last) / 1000; last = ts;
        if (acc >= PH) { acc = 0; frame = Math.min(nFrames() - 1, frame + 1); draw(); }
        raf = frame < nFrames() - 1 ? requestAnimationFrame(tick) : 0;
      };
      raf = requestAnimationFrame(tick);
    }
    el.querySelectorAll('[data-m]').forEach(b => b.onclick = () => {
      mode = b.dataset.m; el.querySelectorAll('[data-m]').forEach(x => x.setAttribute('aria-pressed', String(x === b))); play();
    });
    $('[data-a=play]').onclick = play;
    $('[data-a=end]').onclick = () => { stop(); frame = nFrames() - 1; draw(); };
    frame = nFrames() - 1; draw();
    seen = whenSeen(el, () => { if (!G().reducedMotion()) play(); });
    return { redraw: draw, onSlide: draw, destroy() { stop(); seen && seen.disconnect(); } };
  };
  /* ====================================================================
     c3project: three numbers to two to one (drag to turn the 3-D view)
     ==================================================================== */
  W.c3project = function (el) {
    const K = keptSpread(), QC = ['--p-teal', '--p-purple', '--p-orange', '--p-blue'];
    const K2 = Math.round(K.two * 100), K1 = Math.round(K.one * 100);
    const INFO = [['3', '100%', `${C3P.P.length} readings of three sensors. <b>Drag</b> to turn the cloud: it lies close to a tilted plane.`],
      ['2', K2 + '%', `Each point dropped onto the best plane: two numbers per point keep ${K2}% of the spread.`],
      ['1', K1 + '%', `Each point dropped onto the first direction: one number keeps ${K1}% of the spread.`]];
    const FOOT = ['three numbers per point', `two numbers keep ${K2}% of the spread`, `one number keeps ${K1}% of the spread`];
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Three numbers to two to one')}</b></div>
      <div class="bench-b c3c-wrap">
        <div><canvas class="c3c-proj" role="img" aria-label="Interactive. ${C3P.P.length} points in the space of three sensors x1, x2 and x3, near a tilted plane, inside a wire box that can be turned by dragging. The 2D button drops the points onto the best plane and turns it to face the viewer: two numbers per point keep ${K2} percent of the spread. The 1D button drops them onto the first direction, a line: one number keeps ${K1} percent."></canvas></div>
        <div class="panel">
          <div class="c3c-mode" role="group" aria-label="Number of dimensions"><button class="btn" data-s="0" aria-pressed="true">3D</button><button class="btn" data-s="1" aria-pressed="false">2D</button><button class="btn" data-s="2" aria-pressed="false">1D</button></div>
          <div class="metrics"><div><span>Numbers per point</span><b class="m0">3</b></div><div><span>Spread kept</span><b class="m1">100%</b></div><div><span>View</span><b class="m2">3D</b></div></div>
          <p class="c3c-note c3c-msg c3c-msg4" aria-live="polite"></p>
          <div class="btns"><button class="btn primary" data-a="play">Replay 3D → 2D → 1D</button></div>
        </div>
      </div>`;
    const $ = q => el.querySelector(q), cv = $('.c3c-proj'), note = $('.c3c-note'), segs = [...el.querySelectorAll('[data-s]')];
    cv.style.touchAction = 'none'; cv.style.cursor = 'grab';
    let pos = 0, target = 0, th = TH0, ph = PH0, raf = 0, last = 0, seen = null, queue = [], spin = 0, hold = 0, drag = null;
    function draw() {
      const at = Math.round(pos), still = Math.abs(pos - at) < 1e-6 && !queue.length;
      $('.m0').textContent = INFO[at][0]; $('.m1').textContent = INFO[at][1]; $('.m2').textContent = ['3D', '2D', '1D'][at];
      segs.forEach((b, i) => b.setAttribute('aria-pressed', String(i === target)));
      note.innerHTML = INFO[at][2];
      cv.style.cursor = still && at === 0 ? 'grab' : 'default';
      if (!cv.offsetParent) return;
      const F = view3(pos, th, ph), Fz = G().fit(cv, 1.5), ctx = Fz.ctx, w = Fz.w, h = Fz.h, css = n => G().css(n), ui = css('--ui') || 'sans-serif';
      const fs = Math.max(12, Math.min(16, w / 28)), top = 6, bottom = fs * 2.4, pad = 10;
      const k = scale3(w, h, top, bottom, pad, F), cx = w / 2, cy = top + (h - top - bottom) / 2;
      const X = q => cx + q[0] * k, Y = q => cy - q[1] * k;
      ctx.clearRect(0, 0, w, h);
      if (F.boxAlpha > 0.01) {          // the wire box and the sensor axes
        ctx.globalAlpha = 0.55 * F.boxAlpha; ctx.strokeStyle = css('--ink-2'); ctx.lineWidth = 1.2;
        ctx.beginPath(); for (const [a, b] of F.edges) { ctx.moveTo(X(a), Y(a)); ctx.lineTo(X(b), Y(b)); } ctx.stroke();
        ctx.globalAlpha = F.boxAlpha; ctx.fillStyle = css('--ink'); ctx.font = `700 ${fs}px ${ui}`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ['x₁', 'x₂', 'x₃'].forEach((t, j) => { const q = F.labels[j]; ctx.fillText(t, Math.min(w - pad - fs, Math.max(pad + fs, X(q))), Math.min(h - bottom - fs / 2, Math.max(top + fs, Y(q)))); });
      }
      // the plane, shrinking to a line in the 1-D step
      ctx.globalAlpha = 1; ctx.fillStyle = css('--p-slate-soft'); ctx.strokeStyle = css('--p-slate'); ctx.lineWidth = 1.6; ctx.setLineDash([7, 5]);
      ctx.beginPath(); F.plane.forEach((q, i) => i ? ctx.lineTo(X(q), Y(q)) : ctx.moveTo(X(q), Y(q))); ctx.closePath();
      ctx.globalAlpha = 0.55; ctx.fill(); ctx.globalAlpha = 1; ctx.stroke(); ctx.setLineDash([]);
      if (F.lineAlpha > 0.01) {
        ctx.lineWidth = 1.5; ctx.globalAlpha = F.lineAlpha;
        for (const p of F.pts) { ctx.strokeStyle = css(QC[p.quad]); ctx.beginPath(); ctx.moveTo(X(p.from), Y(p.from)); ctx.lineTo(X(p.c), Y(p.c)); ctx.stroke(); }
      }
      const order = F.pts.map((p, i) => i).sort((a, b) => F.pts[a].c[2] - F.pts[b].c[2]);
      const zs = F.pts.map(p => p.c[2]), dmin = Math.min(...zs), dmax = Math.max(...zs);
      const r = Math.max(4.5, Math.min(7, w / 80));
      for (const i of order) {
        const p = F.pts[i], dA = 0.5 + 0.5 * (dmax > dmin ? (p.c[2] - dmin) / (dmax - dmin) : 1);
        ctx.globalAlpha = dA + (1 - dA) * F.u * (F.v > 0 ? 1 : 1);
        ctx.fillStyle = css(QC[p.quad]); ctx.beginPath(); ctx.arc(X(p.c), Y(p.c), r, 0, 7); ctx.fill();
        ctx.strokeStyle = css('--surface'); ctx.lineWidth = 1; ctx.stroke();
      }
      ctx.globalAlpha = 1;
      // the caption under the picture, for the view the reader is closest to
      ctx.fillStyle = css(at === 0 ? '--ink-2' : '--p-teal'); ctx.font = `700 ${fs}px ${ui}`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.globalAlpha = 1 - Math.min(1, Math.abs(pos - at) * 2);
      ctx.fillText(FOOT[at], cx, h - bottom / 2); ctx.globalAlpha = 1;
    }
    const stop = () => { if (raf) cancelAnimationFrame(raf); raf = 0; };
    function run() {
      if (raf) return; last = 0;
      const tick = ts => {
        raf = 0;
        if (!cv.offsetParent) { spin = 0; hold = 0; const fin = queue.filter(x => x !== 'w'); if (fin.length) target = fin[fin.length - 1]; queue = []; pos = target; return; }
        const dt = last ? Math.min(0.05, (ts - last) / 1000) : 0; last = ts;
        if (spin > 0) { const d = Math.min(spin, dt); th += d * 14 * deg; spin -= d; }
        else if (pos !== target) { const sp = 1 / 2.2; pos = target > pos ? Math.min(target, pos + dt * sp) : Math.max(target, pos - dt * sp); }
        else if (hold > 0) hold -= dt;
        else if (queue.length) { const nx = queue.shift(); if (nx === 'w') hold = 0.9; else target = nx; }
        draw();
        if (spin > 0 || pos !== target || hold > 0 || queue.length) raf = requestAnimationFrame(tick);
      };
      raf = requestAnimationFrame(tick);
    }
    function go(stage) {
      queue = []; spin = 0; hold = 0;
      if (G().reducedMotion()) { target = pos = stage; draw(); return; }
      target = stage; run(); draw();
    }
    segs.forEach(b => b.onclick = () => go(+b.dataset.s));
    $('[data-a=play]').onclick = () => {
      stop(); spin = 0; hold = 0; th = TH0; ph = PH0;
      if (G().reducedMotion()) { pos = target = 2; draw(); return; }
      pos = target = 0; hold = 0; queue = ['w', 1, 'w', 2]; draw(); run();
    };
    // drag to turn the cloud, only in the 3-D view
    cv.addEventListener('pointerdown', e => {
      if (Math.abs(pos) > 1e-6 || queue.length) return;
      spin = 0; drag = { x: e.clientX, y: e.clientY, th, ph }; cv.setPointerCapture(e.pointerId); cv.style.cursor = 'grabbing';
    });
    cv.addEventListener('pointermove', e => {
      if (!drag) return;
      th = drag.th - (e.clientX - drag.x) * 0.6 * deg; ph = clampPh(drag.ph + (e.clientY - drag.y) * 0.6 * deg); draw();
    });
    const endDrag = () => { drag = null; draw(); };
    cv.addEventListener('pointerup', endDrag); cv.addEventListener('pointercancel', endDrag);
    draw();
    // a gentle turn of the 3-D view when first seen, so the depth shows
    seen = whenSeen(el, () => { if (!G().reducedMotion() && pos === 0 && !drag) { spin = 3; run(); } });
    return { redraw: draw, onSlide: draw, destroy() { stop(); seen && seen.disconnect(); } };
  };

  /* ====================================================================
     c3explore: every pull labeled EXPLORE or EXPLOIT
     ==================================================================== */
  W.c3explore = function (el) {
    const id = 'c3c-' + (++uid), NAMES = ['A', 'B', 'C', 'D'], LAST = 40, AUTO = 200;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Explore or exploit?')}</b></div>
      <div class="bench-b c3c-wrap">
        <div><canvas class="c3c-xc" role="img" aria-label="Four slot machines A to D with their estimated payout rates as bars. Each pull is tagged EXPLORE, a machine chosen at random, or EXPLOIT, the machine that looks best so far. A strip shows the last 40 pulls, purple for explore and gold for exploit, filled when the machine paid."></canvas></div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="${id}e">Exploration rate ε</label><output>0.10</output></div><input id="${id}e" type="range" min="0" max="1" step="0.05" value="0.1"></div>
          <div class="metrics c3c-m4"><div><span>Pulls</span><b class="x0">0</b></div><div><span>Explore / exploit</span><b class="x1">–</b></div><div><span>Average reward</span><b class="x2">–</b></div><div><span>On best machine</span><b class="x3">–</b></div></div>
          <p class="c3c-note c3c-msg c3c-msg4" aria-live="polite"></p>
          <div class="btns"><button class="btn primary c3c-playb" data-a="play">Play</button><button class="btn" data-a="step">Step</button><button class="btn" data-a="reset">Reset</button></div>
          <label class="chk"><input type="checkbox" id="${id}t"> Show the true payout rates</label>
        </div>
      </div>`;
    const $ = q => el.querySelector(q), cv = $('.c3c-xc'), note = $('.c3c-note'), eps = $('#' + id + 'e'), show = $('#' + id + 't'), out = el.querySelector('.ctl output'), playB = $('[data-a=play]');
    let S = xNew(), timer = 0, seen = null;
    const pct = v => Math.round(v * 100) + '%';
    function message() {
      const h = S.hist[S.hist.length - 1];
      if (!h) return 'Press <b>Step</b> or <b>Play</b>. Purple pulls <b>explore</b>, gold pulls <b>exploit</b>.';
      const m = NAMES[h.a], won = h.r ? 'it paid' : 'no coin';
      return h.explore ? `Pull ${S.hist.length}: <b>EXPLORE</b>. Draw ${h.u.toFixed(2)} &lt; ε: random machine ${m}; ${won}.`
        : `Pull ${S.hist.length}: <b>EXPLOIT</b>. Draw ${h.u.toFixed(2)} ≥ ε: best-looking machine ${m}${h.tie ? ' (tie)' : ''}; ${won}.`;
    }
    function draw() {
      const st = xStats(S);
      $('.x0').textContent = st.n; $('.x1').textContent = st.n ? `${pct(st.exploreShare)} / ${pct(1 - st.exploreShare)}` : '–';
      $('.x2').textContent = st.n ? st.avg.toFixed(2) : '–'; $('.x3').textContent = st.n ? pct(st.bestShare) : '–';
      note.innerHTML = message();
      if (!cv.offsetParent) return;
      const F = G().fit(cv, document.documentElement.classList.contains('slides') ? 1.85 : 1.5), ctx = F.ctx, w = F.w, h = F.h, css = n => G().css(n), ui = css('--ui') || 'sans-serif';
      const fs = Math.max(11, Math.min(15, w / 30)), pad = 8, tagH = fs * 2.3, stripH = fs * 4.2;
      const cw = (w - 2 * pad) / 4, y0 = tagH, y1 = h - stripH, last = S.hist[S.hist.length - 1];
      const PURPLE = css('--p-purple'), GOLD = css('--p-gold');
      ctx.clearRect(0, 0, w, h);
      for (let i = 0; i < 4; i++) {
        const x = pad + i * cw, chosen = last && last.a === i, col = chosen ? (last.explore ? PURPLE : GOLD) : css('--line');
        ctx.fillStyle = css('--sunk'); ctx.strokeStyle = col; ctx.lineWidth = chosen ? 3 : 1.4;
        ctx.beginPath(); ctx.roundRect ? ctx.roundRect(x + 4, y0, cw - 8, y1 - y0 - 4, 8) : ctx.rect(x + 4, y0, cw - 8, y1 - y0 - 4); ctx.fill(); ctx.stroke();
        ctx.fillStyle = css('--ink'); ctx.font = `700 ${fs * 1.1}px ${ui}`; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
        ctx.fillText(NAMES[i], x + cw / 2, y0 + 5);
        // the estimate as a bar, 0 to 1
        const bt = y0 + fs * 2, bb = y1 - fs * 2.4, bw = Math.min(cw * 0.38, 34), bx = x + cw / 2 - bw / 2;
        ctx.fillStyle = css('--surface'); ctx.fillRect(bx, bt, bw, bb - bt);
        ctx.strokeStyle = css('--line'); ctx.lineWidth = 1; ctx.strokeRect(bx, bt, bw, bb - bt);
        const q = S.Q[i]; ctx.fillStyle = css('--p-blue'); ctx.fillRect(bx, bb - q * (bb - bt), bw, q * (bb - bt));
        if (show.checked) {             // the true rate as a dashed line across the bar
          const ty = bb - XRATES[i] * (bb - bt); ctx.strokeStyle = css('--p-rose'); ctx.lineWidth = 2.2; ctx.setLineDash([5, 3]);
          ctx.beginPath(); ctx.moveTo(bx - 5, ty); ctx.lineTo(bx + bw + 5, ty); ctx.stroke(); ctx.setLineDash([]);
        }
        ctx.font = `600 ${fs * 0.85}px ${ui}`; ctx.fillStyle = css('--ink-2'); ctx.textBaseline = 'alphabetic';
        ctx.fillText(S.N[i] ? `est. ${q.toFixed(2)}` : 'est. –', x + cw / 2, y1 - fs * 1.25);
        ctx.fillText(`${S.N[i]} pulls`, x + cw / 2, y1 - fs * 0.25 - 4);
        if (show.checked) { ctx.fillStyle = css('--p-rose'); ctx.textBaseline = 'top'; ctx.fillText(`true ${XRATES[i].toFixed(2)}`, x + cw / 2, y0 + fs * 0.85 + 6); }
      }
      // the tag over the chosen machine
      if (last) {
        const t = last.explore ? 'EXPLORE' : 'EXPLOIT', c = last.explore ? PURPLE : GOLD;
        ctx.font = `800 ${fs * 1.05}px ${ui}`; const tw = ctx.measureText(t).width + fs * 1.2, th_ = fs * 1.7;
        const tx = Math.min(w - pad - tw, Math.max(pad, pad + last.a * cw + cw / 2 - tw / 2)), ty = (tagH - th_) / 2 - 1;
        ctx.fillStyle = c; ctx.beginPath(); ctx.roundRect ? ctx.roundRect(tx, ty, tw, th_, th_ / 2) : ctx.rect(tx, ty, tw, th_); ctx.fill();
        ctx.fillStyle = css('--surface'); ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(t, tx + tw / 2, ty + th_ / 2 + 1);
      }
      // the last pulls: purple explore, gold exploit; filled = paid, hollow = no coin
      const sq = Math.min(fs * 0.95, (w - 2 * pad) / LAST - 2), gap = ((w - 2 * pad) - LAST * sq) / (LAST - 1), sy = y1 + fs * 1.0;
      const recent = S.hist.slice(-LAST);
      for (let j = 0; j < LAST; j++) {
        const x = pad + j * (sq + gap), rec = recent[j];
        ctx.lineWidth = 1.5;
        if (!rec) { ctx.strokeStyle = css('--line'); ctx.strokeRect(x + 0.75, sy + 0.75, sq - 1.5, sq - 1.5); continue; }
        const c = rec.explore ? PURPLE : GOLD; ctx.strokeStyle = c; ctx.fillStyle = c;
        if (rec.r) ctx.fillRect(x, sy, sq, sq); else ctx.strokeRect(x + 0.75, sy + 0.75, sq - 1.5, sq - 1.5);
      }
      ctx.font = `600 ${fs * 0.85}px ${ui}`; ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
      const ly = sy + sq + fs * 0.95, ls = fs * 0.75; let lx = pad;
      const items = [['explore', PURPLE, true], ['exploit', GOLD, true], ['filled: it paid', css('--ink-2'), false], ['last 40 pulls', css('--ink-2'), false]];
      for (const [t, c, box] of items) {
        const need = (box ? ls + 4 : 0) + ctx.measureText(t).width;
        if (lx + need > w - pad) break;                 // narrow screens drop the last notes
        if (box) { ctx.fillStyle = c; ctx.fillRect(lx, ly - ls / 2, ls, ls); lx += ls + 4; }
        ctx.fillStyle = c; ctx.fillText(t, lx, ly); lx += ctx.measureText(t).width + fs * 0.9;
      }
    }
    const stopT = () => { if (timer) clearInterval(timer); timer = 0; playB.textContent = 'Play'; };
    function step() { xPull(S, +eps.value); draw(); }
    function play() {
      if (timer) { stopT(); return; }
      if (G().reducedMotion()) { const n = AUTO - (S.hist.length % AUTO); for (let i = 0; i < n; i++) xPull(S, +eps.value); draw(); return; }
      playB.textContent = 'Pause';
      timer = setInterval(() => { if (!cv.offsetParent) { stopT(); return; } step(); }, 280);
    }
    eps.oninput = () => { out.textContent = (+eps.value).toFixed(2); };
    show.onchange = draw;
    playB.onclick = play; $('[data-a=step]').onclick = () => { stopT(); step(); };
    $('[data-a=reset]').onclick = () => { stopT(); S = xNew(); draw(); };
    draw();
    return { redraw: draw, onSlide: draw, destroy() { stopT(); seen && seen.disconnect(); } };
  };
})();
