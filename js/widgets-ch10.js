/* Chapter 10 simulations (Reinforcement learning, self-study).
     Widgets.c10return  return builder: draw a path in the grid world, set the discount, see every step's discounted reward
     Widgets.c10policy  policy explorer: pick a world and a policy, run episodes, watch the average return approach the expected return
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
  W.c10lib = { SLIP, MAX_STEPS, GAMMA, U, R, D, LF, key, nonTerminal, outcomes, slipStep, detPolicy, randomPolicy, MIDDLE, TOP, pick, episode, discounted, evaluate, walk, PATHS, zeros, qval, sweep, greedy, solve };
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
html.slides .c10-lab { margin: .35em 0 .15em; }`;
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
})();
