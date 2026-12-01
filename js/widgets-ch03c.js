/* Chapter 3 animations (third file, Section 3.2).
     Widgets.c3rlloop   the reinforcement-learning loop, step by step, on a tiny grid world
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
})();
