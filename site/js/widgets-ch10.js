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
  // a path drawn by hand: a list of intended moves from the start, deterministic, stops at the goal or the pit
  function walk(moves) {
    let s = L().START.slice(); const steps = [];
    for (const a of moves) { const o = L().step(s, a); steps.push({ s, a, dir: a, ns: o.s, r: o.r, done: o.done, blocked: o.blocked }); s = o.s; if (o.done) break; }
    return steps;
  }
  const PATHS = { short: [R, R, U, U, R], detour: [U, U, R, R, D, D, U, U, R], pit: [R, R, R, U] };
  W.c10lib = { SLIP, MAX_STEPS, GAMMA, U, R, D, LF, key, nonTerminal, outcomes, slipStep, detPolicy, randomPolicy, MIDDLE, TOP, pick, episode, discounted, evaluate, walk, PATHS };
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
.c10 .c10-grid { cursor: pointer; }
.c10-note { font: 400 .84em/1.45 var(--ui); color: var(--ink-2); margin: .45em 0 0; min-height: 4.35em; min-height: 3lh; }
.c10-note b { color: var(--ink); }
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
        <div><canvas class="c10-grid" role="img" aria-label="Interactive grid world of 4 by 3 cells: start at the bottom left, a wall in the middle of the left half, the goal worth plus 10 at the top right and the pit worth minus 10 below it. A path drawn from the start is shown as numbered arrows, step 0 first."></canvas></div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="${id}-g">Discount γ</label><output for="${id}-g"></output></div><input type="range" id="${id}-g" min="0" max="1" step="0.01" value="0.9"></div>
          <div class="c10-lab">Add a step, or click a neighboring cell</div>
          <div class="btns c10-arrows"><button class="btn" type="button" data-d="0" aria-label="Move up">↑</button><button class="btn" type="button" data-d="1" aria-label="Move right">→</button><button class="btn" type="button" data-d="2" aria-label="Move down">↓</button><button class="btn" type="button" data-d="3" aria-label="Move left">←</button><button class="btn" type="button" data-a="undo">Undo</button><button class="btn" type="button" data-a="clear">Clear</button></div>
          <div class="c10-lab">Or pick a path</div>
          <div class="btns c10-paths"></div>
          <canvas class="c10-chart" role="img" aria-label="Bar chart of the path's rewards by step. A light outline shows each reward as it is; the filled bar shows it multiplied by gamma to the power t."></canvas>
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
      const A = G().fit(ch, 3.4), x = A.ctx, w = A.w, h = A.h; x.clearRect(0, 0, w, h);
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
        <div><canvas class="c10-grid" role="img" aria-label="Grid world with the chosen policy drawn as arrows in every cell and the last episode drawn as a trail. Dashed rose segments are moves where the agent slipped."></canvas></div>
        <div class="panel">
          <div class="c10-lab">World</div><div class="btns c10-world"></div>
          <div class="c10-lab">Policy (click a cell to turn its arrow)</div><div class="btns c10-pol"></div>
          <div class="btns" style="margin-top:.5em"><button class="btn primary" type="button" data-a="one">Run 1 episode</button><button class="btn" type="button" data-a="many">Run 100</button><button class="btn" type="button" data-a="reset">Reset</button></div>
          <canvas class="c10-chart" role="img" aria-label="Chart of the return of every episode run so far (dots), their running average (solid line) and the policy's exact expected return (dashed line)."></canvas>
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
      const A = G().fit(ch, 3.4), x = A.ctx, w = A.w, h = A.h; x.clearRect(0, 0, w, h);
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
})();
