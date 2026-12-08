/* Chapter 11 (Transformers and large language models), fifth widget file: Section 11.5 (the transformer block).
   c11block   one block, step by step, on 4 tokens of 8 numbers: post-norm (2017) or pre-norm (GPT-2 onward).
              The matrix shows the real values after each step, with each row's mean and standard deviation.
   c11ln      one token of 8 features through layer norm or RMSNorm. Scale or shift the input: layer norm's
              output does not move; RMSNorm ignores the scale but not the shift.
   c11depth   a deep stack of feed-forward sublayers (d = 32, 16 random tokens, at initialization) with residuals
              only, post-norm or pre-norm: the size of the stream after each block and the weight gradient of each
              block. Same algorithm as tools/figures/fig115.py and the Python cell (a smaller net, another RNG).
   c11params  parameter counts piece by piece for GPT-2 small, BERT-base, LLaMA 7B and GPT-3, or your own L and d.
              W.c11lib5.count is the same formula as count() in fig115.py (node-testable).
   Needs widgets-ch11a.js (.c11-wrap) and widgets-ch11b.js (.c11-seg) first.
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }. Fixed height in every state. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  /* ---------------- shared math ---------------- */
  function rng(seed) {                       // mulberry32 with Box-Muller normals
    let a = seed >>> 0, spare = null;
    const u = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const n = () => {
      if (spare !== null) { const s = spare; spare = null; return s; }
      let x, y, r2; do { x = 2 * u() - 1; y = 2 * u() - 1; r2 = x * x + y * y; } while (r2 >= 1 || r2 === 0);
      const m = Math.sqrt(-2 * Math.log(r2) / r2); spare = y * m; return x * m;
    };
    return { u, n };
  }
  const mat = (r, c, f) => Array.from({ length: r }, (_, i) => Array.from({ length: c }, (_, j) => f(i, j)));
  const mm = (A, B) => A.map(row => B[0].map((_, j) => row.reduce((s, v, k) => s + v * B[k][j], 0)));
  const T_ = A => A[0].map((_, j) => A.map(r => r[j]));
  const add = (A, B) => A.map((r, i) => r.map((v, j) => v + B[i][j]));
  const relu = A => A.map(r => r.map(v => (v > 0 ? v : 0)));
  const mean = v => v.reduce((s, x) => s + x, 0) / v.length;
  const sd = v => { const m = mean(v); return Math.sqrt(mean(v.map(x => (x - m) * (x - m)))); };
  const rmsOf = v => Math.sqrt(mean(v.map(x => x * x)));
  const lnRow = (v, eps) => { const m = mean(v), s = Math.sqrt(mean(v.map(x => (x - m) * (x - m))) + (eps || 0)); return v.map(x => (x - m) / s); };
  const rmsRow = (v, eps) => { const s = Math.sqrt(mean(v.map(x => x * x)) + (eps || 0)); return v.map(x => x / s); };
  const softmaxRow = v => { const m = Math.max.apply(null, v), e = v.map(x => Math.exp(x - m)), s = e.reduce((a, b) => a + b, 0); return e.map(x => x / s); };

  /* ---------------- parameter counts (same as count() in fig115.py) ---------------- */
  function count(o) {
    const L = o.L, d = o.d, V = o.V, P = o.P || 0, glu = !!o.glu, bias = o.bias !== false, norm = o.norm || 'ln', tied = o.tied !== false, extra = o.extra || 0;
    const d_ff = o.d_ff || 4 * d, nw = norm === 'ln' ? 2 * d : d;
    const attn = 4 * d * d + (bias ? 4 * d : 0);
    const ffn = (glu ? 3 : 2) * d * d_ff + (bias ? d_ff + d : 0);
    const norms = 2 * nw, block = attn + ffn + norms, emb = V * d + P * d, head = tied ? 0 : V * d;
    const total = emb + L * block + nw + head + extra;
    return { attn, ffn, norms, block, emb, head, final_norm: nw, extra, L, d, V, P, d_ff, total,
             attn_all: L * attn, ffn_all: L * ffn, norm_all: L * norms + nw, twelve_Ld2: 12 * L * d * d };
  }
  const swigluDff = d => 256 * Math.ceil(Math.floor(2 * 4 * d / 3) / 256);
  const PRESETS = {
    gpt2: { name: 'GPT-2 small', L: 12, d: 768, V: 50257, P: 1024 },
    bert: { name: 'BERT-base', L: 12, d: 768, V: 30522, P: 512, extra: 2 * 768 + 768 * 768 + 768 },
    llama: { name: 'LLaMA 7B', L: 32, d: 4096, V: 32000, P: 0, glu: true, bias: false, norm: 'rms', tied: false, d_ff: swigluDff(4096) },
    gpt3: { name: 'GPT-3', L: 96, d: 12288, V: 50257, P: 2048 }
  };

  /* ---------------- the depth experiment (same algorithm as fig115.py) ---------------- */
  function depthNet(d, n, Lmax, seed) {
    const R = rng(seed);
    const blocks = Array.from({ length: Lmax }, () => ({
      A: mat(d, 4 * d, () => R.n() * Math.sqrt(2 / d)), B: mat(4 * d, d, () => R.n() * Math.sqrt(1 / (4 * d)))
    }));
    const X0 = mat(n, d, () => R.n()), r = Array.from({ length: d }, () => R.n());
    return { d, n, blocks, X0, r };
  }
  function normRows(X) {
    const S = [], Y = X.map(v => { const m = mean(v), s = Math.sqrt(mean(v.map(x => (x - m) * (x - m))) + 1e-5); S.push(s); return v.map(x => (x - m) / s); });
    return { Y, S };
  }
  function normBack(dY, Y, S) {
    return dY.map((dy, i) => { const md = mean(dy), mdy = mean(dy.map((v, k) => v * Y[i][k])); return dy.map((v, k) => (v - md - Y[i][k] * mdy) / S[i]); });
  }
  function depthRun(net, mode, L) {
    const n = net.n;
    let X = net.X0.map(r => r.slice());
    const cache = [], size = [rmsAll(X)];
    for (let l = 0; l < L; l++) {
      const { A, B } = net.blocks[l];
      let U = X, S = null;
      if (mode === 'pre') { const z = normRows(X); U = z.Y; S = z.S; }
      const H = mm(U, A), Aa = relu(H), F = mm(Aa, B);
      if (mode === 'post') { const z = normRows(add(X, F)); cache.push({ U, S: z.S, U2: z.Y, H, Aa }); X = z.Y; }
      else { cache.push({ U, S, U2: null, H, Aa }); X = add(X, F); }
      size.push(rmsAll(X));
    }
    const fin = normRows(X);
    let G = normBack(X.map(() => net.r.map(v => v / n)), fin.Y, fin.S);
    const grads = new Array(L);
    for (let l = L - 1; l >= 0; l--) {
      const { A, B } = net.blocks[l], c = cache[l];
      const dF = mode === 'post' ? normBack(G, c.U2, c.S) : G;
      const gW = mm(T_(c.Aa), dF); grads[l] = Math.sqrt(gW.reduce((s, r) => s + r.reduce((t, v) => t + v * v, 0), 0));
      const dA = mm(dF, T_(B)).map((r, i) => r.map((v, j) => (c.H[i][j] > 0 ? v : 0)));
      const dX = mm(dA, T_(A));
      G = mode === 'pre' ? add(G, normBack(dX, c.U, c.S)) : add(dF, dX);
    }
    return { size, grads };
  }
  function rmsAll(X) { let s = 0, k = 0; X.forEach(r => r.forEach(v => { s += v * v; k++; })); return Math.sqrt(s / k); }

  W.c11lib5 = { rng, count, swigluDff, PRESETS, depthNet, depthRun, lnRow, rmsRow };
  if (typeof document === 'undefined') return;

  const G = () => root.GD;
  const reduced = () => (G() && G().reducedMotion) ? G().reducedMotion() : false;
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in root)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.35 });
    io.observe(el);
    return io;
  }
  const f2 = v => (Math.abs(v) < 5e-3 ? 0 : v).toFixed(2).replace('-', '−');
  const big = v => v >= 1e9 ? (v / 1e9).toFixed(v >= 1e11 ? 1 : 2) + ' billion' : v >= 1e6 ? (v / 1e6).toFixed(1) + ' million' : v.toLocaleString('en-US');
  const comma = v => Math.round(v).toLocaleString('en-US');
  const sci = v => (v >= 1000 ? Math.round(v).toLocaleString('en-US') : v >= 10 ? v.toFixed(1) : v.toFixed(2));

  if (!document.getElementById('c11e-style')) {
    const st = document.createElement('style'); st.id = 'c11e-style';
    st.textContent = `
.c11-bk .row { display: flex; flex-wrap: wrap; gap: .4em .8em; align-items: center; justify-content: space-between; }
.c11-bk .say, .c11-ln .say, .c11-dp .say, .c11-pc .say { font: 400 .82em/1.45 var(--ui); background: var(--sunk); border-radius: 8px; padding: .45em .7em; overflow: hidden; }
.c11-bk .say { height: 4.6em; }
.c11-ln .say, .c11-dp .say { height: 7.4em; }
.c11-pc .say { height: 5.9em; }
.c11-bk .say b, .c11-ln .say b, .c11-dp .say b, .c11-pc .say b { color: var(--ink); }
.c11-bk svg { max-height: 17em; }
.c11-bk .pf, .c11-pc .pf { fill: var(--ps); stroke: var(--pc); stroke-width: 1.4; }
.c11-bk .ps, .c11-pc .ps { stroke: var(--pc); fill: none; }
.c11-bk .pd, .c11-pc .pd { fill: var(--pc); }
.c11-bk .pt, .c11-pc .pt { fill: var(--pc); }
.c11-bk text, .c11-pc text { font: 600 13px var(--ui); fill: var(--ink-2); }
.c11-bk text.ink, .c11-pc text.ink { fill: var(--ink); }
.c11-bk text.sm, .c11-pc text.sm { font-size: 11px; font-weight: 500; }
.c11-bk .on rect { stroke-width: 3.2; }
.c11-bk .off { opacity: .45; }
.c11-ln canvas, .c11-dp canvas { width: 100%; display: block; }
.c11-pc svg { max-height: 8.5em; }
.c11-pc .tot { font: 700 1.5em var(--ui); color: var(--ink); }
.c11-pc .tot small { font: 500 .55em var(--ui); color: var(--ink-2); margin-left: .4em; }
.c11-pc .c11-seg .btn { font-size: .78em; padding: .3em .6em; }
@media (max-width: 640px) { .c11-bk .say { height: 7.6em; } .c11-ln .say, .c11-dp .say { height: 10.4em; } .c11-pc .say { height: 8.6em; } }
`;
    document.head.appendChild(st);
  }

  /* ====================================================================
     c11block: one block, step by step
     ==================================================================== */
  W.c11block = function (el) {
    const WORDS = ['the', 'cat', 'sat', 'down'], d = 8, T = 4;
    const R = rng(1105);
    const means = [1.4, -0.9, 0.3, 2.0], scales = [0.7, 1.5, 1.0, 2.2];
    const X = mat(T, d, (i) => means[i] + scales[i] * R.n());
    const Wq = mat(d, d, () => R.n() / Math.sqrt(d)), Wk = mat(d, d, () => R.n() / Math.sqrt(d)), Wv = mat(d, d, () => R.n() / Math.sqrt(d));
    const W1 = mat(d, 4 * d, () => R.n() * Math.sqrt(2 / d)), W2 = mat(4 * d, d, () => R.n() / Math.sqrt(4 * d));
    const LNm = M => M.map(r => lnRow(r, 1e-5));
    const ATT = M => { const Q = mm(M, Wq), K = mm(M, Wk), V = mm(M, Wv); const P = mm(Q, T_(K)).map(r => softmaxRow(r.map(v => v / Math.sqrt(d)))); return mm(P, V); };
    const FFN = M => mm(relu(mm(M, W1)), W2);
    // pre-norm
    const a1 = LNm(X), A = ATT(a1), H = add(X, A), a2 = LNm(H), F = FFN(a2), Y = add(H, F);
    // post-norm
    const pA = ATT(X), pS = add(X, pA), pH = LNm(pS), pF = FFN(pH), pS2 = add(pH, pF), pY = LNm(pS2);
    const STEPS = {
      pre: [
        { M: X, lab: 'X', box: 'in', say: '<b>Input.</b> Four tokens, eight numbers each: one row per token. The rows have different means and spreads.' },
        { M: a1, lab: 'LN(X)', box: 'ln1', say: '<b>Layer norm, row by row.</b> Every row now has mean 0 and standard deviation 1. X itself is kept for the shortcut.' },
        { M: A, lab: 'MHA(LN(X))', box: 'att', say: '<b>Attention.</b> Each row becomes a weighted average of all four rows (after the value projection): the only step where tokens exchange information.' },
        { M: H, lab: 'H = X + MHA(LN(X))', box: 'add1', say: '<b>Add.</b> The attention output is added to the untouched input X. This sum is the residual stream after the first sublayer.' },
        { M: a2, lab: 'LN(H)', box: 'ln2', say: '<b>Layer norm again,</b> on a copy of H for the feed-forward branch. H itself goes around on the shortcut.' },
        { M: F, lab: 'FFN(LN(H))', box: 'ffn', say: '<b>Feed-forward network.</b> Each row goes through the same small network (8 → 32 → 8), on its own: no mixing between rows.' },
        { M: Y, lab: 'Y = H + FFN(LN(H))', box: 'add2', say: '<b>Add.</b> Y has the same shape as X, 4 × 8, and goes on to the next block. The means and spreads are not fixed: pre-norm never normalizes the stream itself.' }
      ],
      post: [
        { M: X, lab: 'X', box: 'in', say: '<b>Input.</b> Four tokens, eight numbers each: one row per token. The rows have different means and spreads.' },
        { M: pA, lab: 'MHA(X)', box: 'att', say: '<b>Attention</b> on X directly. Each row becomes a weighted average of all four rows (after the value projection).' },
        { M: pS, lab: 'X + MHA(X)', box: 'add1', say: '<b>Add.</b> The shortcut adds X back.' },
        { M: pH, lab: 'H = LN(X + MHA(X))', box: 'ln1', say: '<b>Layer norm after the add:</b> the "Add &amp; Norm" box of the 2017 figure. Every row of H has mean 0 and standard deviation 1.' },
        { M: pF, lab: 'FFN(H)', box: 'ffn', say: '<b>Feed-forward network.</b> Each row goes through the same small network (8 → 32 → 8), on its own.' },
        { M: pS2, lab: 'H + FFN(H)', box: 'add2', say: '<b>Add.</b> The shortcut adds H back.' },
        { M: pY, lab: 'Y = LN(H + FFN(H))', box: 'ln2', say: '<b>Layer norm again.</b> Y leaves the block normalized, row by row, and goes on to the next block.' }
      ]
    };
    const id = 'c11bk-' + (++uid);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'One block, step by step')}</b><span class="mini">4 tokens, d = 8, random weights</span></div>
      <div class="c11-wrap c11-bk">
        <svg viewBox="0 0 720 286" role="img" aria-label="Left: the block as a diagram, with the current step highlighted. Right: the 4 by 8 matrix after that step, colored blue for positive and orange for negative, with the mean and standard deviation of each row."></svg>
        <div class="row">
          <div class="c11-seg" role="group" aria-label="Where the norm goes"><button class="btn" type="button" data-m="post" aria-pressed="true">Post-norm (2017)</button><button class="btn" type="button" data-m="pre" aria-pressed="false">Pre-norm (GPT-2 onward)</button></div>
          <div class="btns"><button class="btn" type="button" data-a="prev">Previous</button><button class="btn" type="button" data-a="next">Next</button><button class="btn primary" type="button" data-a="play">Play</button></div>
        </div>
        <div class="say" aria-live="polite"></div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), say = $('.say'), playB = $('[data-a=play]');
    let mode = 'post', k = 0, timer = 0, seen = null;
    const BOX = { pre: ['in', 'ln1', 'att', 'add1', 'ln2', 'ffn', 'add2', 'out'], post: ['in', 'att', 'add1', 'ln1', 'ffn', 'add2', 'ln2', 'out'] };
    const LABEL = { in: ['X', 'p-slate'], ln1: ['LayerNorm', 'p-gold'], ln2: ['LayerNorm', 'p-gold'], att: ['attention', 'p-purple'], ffn: ['feed-forward', 'p-teal'], add1: ['+', 'p-slate'], add2: ['+', 'p-slate'], out: ['Y', 'p-slate'] };
    function draw() {
      const steps = STEPS[mode], s = steps[k], seq = BOX[mode];
      const p = [];
      // diagram: bottom to top
      const yOf = i => 266 - i * 35, cx = 110;
      const iAdd1 = seq.indexOf('add1'), iAdd2 = seq.indexOf('add2');
      const from1 = mode === 'pre' ? 0 : 0, from2 = mode === 'pre' ? iAdd1 : seq.indexOf('ln1');
      [[from1, iAdd1], [from2, iAdd2]].forEach(([a, b]) => {
        p.push(`<g class="p-slate"><path class="ps" d="M${cx},${yOf(a) - 12} L${cx},${yOf(a) - 15} L${cx + 92},${yOf(a) - 15} L${cx + 92},${yOf(b)} L${cx + 14},${yOf(b)}" style="stroke-width:1.5;opacity:.7"/></g>`);
      });
      for (let i = 0; i < seq.length - 1; i++) p.push(`<line x1="${cx}" y1="${yOf(i) - 12}" x2="${cx}" y2="${yOf(i + 1) + 12}" style="stroke:var(--ink-2);stroke-width:1.5"/>`);
      seq.forEach((b, i) => {
        const [lab, cl] = LABEL[b], y = yOf(i), on = b === s.box || (k === steps.length - 1 && b === 'out');
        const cls = `${cl}${on ? ' on' : ''}`;
        if (b === 'add1' || b === 'add2') p.push(`<g class="${cls}"><circle class="pf" cx="${cx}" cy="${y}" r="12" style="stroke-width:${on ? 3.2 : 1.4}"/><text class="pt" x="${cx}" y="${y + 5}" text-anchor="middle" style="font-size:16px">+</text></g>`);
        else p.push(`<g class="${cls}"><rect class="pf" x="${cx - 62}" y="${y - 12}" width="124" height="24" rx="6"/><text class="pt" x="${cx}" y="${y + 5}" text-anchor="middle">${lab}</text></g>`);
      });
      p.push(`<text class="sm" x="${cx + 98}" y="${yOf(1) + 4}">shortcut</text>`);
      // matrix
      const M = s.M, x0 = 322, y0 = 44, cw = 34, ch = 40;
      p.push(`<text class="ink" x="${x0}" y="22" style="font:700 14px var(--ui)">${esc(s.lab)}</text>`);
      p.push(`<text class="sm" x="${x0 + d * cw + 30}" y="38" text-anchor="middle">mean</text><text class="sm" x="${x0 + d * cw + 86}" y="38" text-anchor="middle">std</text>`);
      M.forEach((row, i) => {
        p.push(`<text class="ink" x="${x0 - 10}" y="${y0 + i * ch + 26}" text-anchor="end">${WORDS[i]}</text>`);
        row.forEach((v, j) => {
          const op = Math.min(0.9, 0.12 + Math.abs(v) / 3.2);
          p.push(`<g class="${v >= 0 ? 'p-blue' : 'p-orange'}"><rect class="pd" x="${x0 + j * cw + 1}" y="${y0 + i * ch + 4}" width="${cw - 2}" height="${ch - 8}" rx="4" style="opacity:${op.toFixed(2)}"/></g>`);
          p.push(`<text class="ink" x="${x0 + j * cw + cw / 2}" y="${y0 + i * ch + 25}" text-anchor="middle" style="font:500 10px var(--mono)">${f2(v).replace('−', '-').replace(/^(-?)0\./, '$1.')}</text>`);
        });
        p.push(`<text class="ink" x="${x0 + d * cw + 30}" y="${y0 + i * ch + 25}" text-anchor="middle" style="font:500 12px var(--mono)">${f2(mean(row))}</text><text class="ink" x="${x0 + d * cw + 86}" y="${y0 + i * ch + 25}" text-anchor="middle" style="font:500 12px var(--mono)">${f2(sd(row))}</text>`);
      });
      p.push(`<text class="sm" x="${x0}" y="${y0 + T * ch + 22}">step ${k + 1} of ${steps.length} · blue positive, orange negative</text>`);
      svg.innerHTML = p.join('');
      say.innerHTML = s.say;
      $('[data-a=prev]').disabled = k === 0;
      $('[data-a=next]').disabled = k === steps.length - 1;
    }
    function stop() { if (timer) { clearInterval(timer); timer = 0; } playB.textContent = k === STEPS[mode].length - 1 ? 'Replay' : 'Play'; }
    function play() {
      stop();
      if (reduced()) { k = STEPS[mode].length - 1; draw(); stop(); return; }
      if (k === STEPS[mode].length - 1) k = 0;
      draw(); playB.textContent = 'Pause';
      timer = setInterval(() => {
        if (!el.offsetParent) { stop(); return; }
        if (k < STEPS[mode].length - 1) { k++; draw(); }
        if (k === STEPS[mode].length - 1) stop();
      }, 1800);
    }
    el.querySelectorAll('[data-m]').forEach(b => b.addEventListener('click', () => {
      mode = b.dataset.m; k = 0; stop();
      el.querySelectorAll('[data-m]').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
      draw(); stop();
    }));
    $('[data-a=prev]').addEventListener('click', () => { stop(); if (k > 0) k--; draw(); stop(); });
    $('[data-a=next]').addEventListener('click', () => { stop(); if (k < STEPS[mode].length - 1) k++; draw(); stop(); });
    playB.addEventListener('click', () => { if (timer) stop(); else play(); });
    draw(); stop();
    let started = false;
    const intro = () => { if (started) return; started = true; if (!reduced()) { k = 0; play(); } };
    seen = whenSeen(el, intro);
    return {
      redraw: draw,
      onSlide() { draw(); if (!started) intro(); },
      destroy() { stop(); if (seen) seen.disconnect(); }
    };
  };

  /* ====================================================================
     c11ln: layer norm and RMSNorm of one token
     ==================================================================== */
  W.c11ln = function (el) {
    const base = [0.8, -0.4, 1.9, 0.2, -1.1, 1.3, 0.5, -0.6], d = base.length;
    const id = 'c11ln-' + (++uid);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Normalize one token')}</b><span class="mini">one token, 8 features</span></div>
      <div class="bench-b c11-ln">
        <div><canvas aria-label="Two bar charts: the eight input features with their mean, and the eight normalized outputs."></canvas></div>
        <div class="panel">
          <div class="c11-seg" role="group" aria-label="Which norm"><button class="btn" type="button" data-m="ln" aria-pressed="true">LayerNorm</button><button class="btn" type="button" data-m="rms" aria-pressed="false">RMSNorm</button></div>
          <div class="ctl"><div class="r"><label for="${id}-s">Multiply every feature by</label><output for="${id}-s"></output></div><input type="range" id="${id}-s" min="0.25" max="4" step="0.25" value="1"></div>
          <div class="ctl"><div class="r"><label for="${id}-b">Add to every feature</label><output for="${id}-b"></output></div><input type="range" id="${id}-b" min="-4" max="4" step="0.5" value="0"></div>
          <div class="metrics"><div><span>Input mean</span><b class="v1">–</b></div><div><span class="m2">Input std</span><b class="v2">–</b></div><div><span>Output moved by</span><b class="v3">–</b></div></div>
          <div class="say" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), cv = $('canvas'), sIn = $(`#${id}-s`), bIn = $(`#${id}-b`), say = $('.say');
    let mode = 'ln';
    function draw() {
      const s = +sIn.value, b = +bIn.value;
      el.querySelector(`output[for="${id}-s"]`).textContent = '× ' + s.toFixed(2);
      el.querySelector(`output[for="${id}-b"]`).textContent = (b >= 0 ? '+ ' : '− ') + Math.abs(b).toFixed(1);
      const x = base.map(v => s * v + b), fn = mode === 'ln' ? lnRow : rmsRow;
      const y = fn(x), y0 = fn(base), moved = Math.max.apply(null, y.map((v, i) => Math.abs(v - y0[i])));
      $('.v1').textContent = f2(mean(x));
      $('.m2').textContent = mode === 'ln' ? 'Input std' : 'Input RMS';
      $('.v2').textContent = f2(mode === 'ln' ? sd(x) : rmsOf(x));
      $('.v3').textContent = f2(moved);
      if (mode === 'ln') say.innerHTML = moved < 5e-3
        ? `<b>Same output.</b> Layer norm subtracts the mean (${f2(mean(x))}) and divides by the standard deviation (${f2(sd(x))}), so multiplying or shifting the whole token changes nothing. Only the <b>pattern</b> of the features survives.`
        : '';
      else say.innerHTML = moved < 5e-3
        ? `<b>Same output for any factor.</b> RMSNorm divides by the root mean square (${f2(rmsOf(x))}) and does <b>not</b> subtract the mean. Now move the second slider.`
        : `<b>The shift changes the output</b> (by up to ${f2(moved)}): RMSNorm does not subtract the mean, so adding ${f2(b)} to every feature tilts the result. It still ignores the factor ×${s.toFixed(2)}. LLaMA uses it: one statistic instead of two.`;
      if (!cv.offsetParent) return;
      const g = G(), slides = document.documentElement.classList.contains('slides');
      const { ctx, w, h } = g.fit(cv, slides ? 1.55 : 1.35);
      ctx.clearRect(0, 0, w, h);
      const ink2 = g.css('--ink-2'), line = g.css('--line'), blue = g.css('--p-blue'), orange = g.css('--p-orange'), teal = g.css('--p-teal'), gold = g.css('--p-gold');
      ctx.font = '500 11px ' + (g.css('--ui') || 'sans-serif');
      const L = 46, Rr = 8, half = (h - 20) / 2;
      function panel(vals, top, hgt, lim, title, colr, lines) {
        const zero = top + hgt / 2, sc = (hgt / 2 - 8) / lim, bw = (w - L - Rr) / d;
        ctx.strokeStyle = line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(L, zero); ctx.lineTo(w - Rr, zero); ctx.stroke();
        ctx.fillStyle = ink2; ctx.textAlign = 'left'; ctx.fillText(title, L + 4, top + 11);
        ctx.textAlign = 'right'; ctx.fillText('+' + lim, L - 4, top + 14); ctx.fillText('0', L - 4, zero + 4); ctx.fillText('−' + lim, L - 4, top + hgt - 4);
        vals.forEach((v, i) => {
          const vv = Math.max(-lim, Math.min(lim, v));
          ctx.fillStyle = colr(v); ctx.globalAlpha = 0.85;
          ctx.fillRect(L + i * bw + bw * 0.18, Math.min(zero, zero - vv * sc), bw * 0.64, Math.abs(vv * sc));
          ctx.globalAlpha = 1;
        });
        (lines || []).forEach(([v, c, dash]) => {
          const yy = zero - Math.max(-lim, Math.min(lim, v)) * sc;
          ctx.strokeStyle = c; ctx.lineWidth = 2; ctx.setLineDash(dash ? [6, 4] : []);
          ctx.beginPath(); ctx.moveTo(L, yy); ctx.lineTo(w - Rr, yy); ctx.stroke(); ctx.setLineDash([]);
        });
      }
      const col = v => (v >= 0 ? blue : orange);
      const inLines = mode === 'ln' ? [[mean(x), gold, true]] : [[rmsOf(x), gold, true], [-rmsOf(x), gold, true]];
      panel(x, 0, half, 12, mode === 'ln' ? 'input (dashed: its mean)' : 'input (dashed: ± its RMS)', col, inLines);
      panel(y, half + 20, half, 3, 'output', () => teal, mode === 'ln' ? [[0, gold, true]] : []);
    }
    el.querySelectorAll('[data-m]').forEach(b => b.addEventListener('click', () => {
      mode = b.dataset.m;
      el.querySelectorAll('[data-m]').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
      draw();
    }));
    sIn.addEventListener('input', draw); bIn.addEventListener('input', draw);
    const offTheme = G() && G().onTheme ? G().onTheme(draw) : null;
    draw();
    return { redraw: draw, onSlide: draw, destroy() { offTheme && offTheme(); } };
  };

  /* ====================================================================
     c11depth: where the norm goes, in a deep stack
     ==================================================================== */
  W.c11depth = function (el) {
    const id = 'c11dp-' + (++uid);
    const NET = depthNet(32, 16, 48, 2024);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Deep stacks')}</b><span class="mini">feed-forward sublayers, d = 32, 16 tokens, at initialization</span></div>
      <div class="bench-b c11-dp">
        <div><canvas aria-label="Two bar charts, one bar per block: the size of the residual stream after the block (log scale), and the size of the block's weight gradient relative to the largest."></canvas></div>
        <div class="panel">
          <div class="c11-seg" role="group" aria-label="Block design"><button class="btn" type="button" data-m="res" aria-pressed="false">Residual only</button><button class="btn" type="button" data-m="post" aria-pressed="true">Post-norm</button><button class="btn" type="button" data-m="pre" aria-pressed="false">Pre-norm</button></div>
          <div class="ctl"><div class="r"><label for="${id}-L">Number of blocks L</label><output for="${id}-L"></output></div><input type="range" id="${id}-L" min="2" max="48" step="1" value="24"></div>
          <div class="metrics"><div><span>Stream size at the end</span><b class="v1">–</b></div><div><span>Gradient, last ÷ first</span><b class="v2">–</b></div><div><span>Blocks</span><b class="v3">–</b></div></div>
          <div class="say" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), cv = $('canvas'), LIn = $(`#${id}-L`), say = $('.say');
    let mode = 'post', res = null;
    function compute() { res = depthRun(NET, mode, +LIn.value); }
    function draw() {
      const L = +LIn.value, { size, grads } = res;
      el.querySelector(`output[for="${id}-L"]`).textContent = L;
      const end = size[L], ratio = grads[L - 1] / grads[0];
      $('.v1').textContent = sci(end) + '×';
      $('.v2').textContent = f2(ratio);
      $('.v3').textContent = L;
      if (mode === 'res') say.innerHTML = `<b>Residual only.</b> Each block adds a correction about as large as the stream itself, so the stream grows by about <b>${Math.pow(end, 1 / L).toFixed(2)}×</b> per block: <b>${sci(end)} times</b> its starting size after ${L} blocks.`;
      else if (mode === 'post') say.innerHTML = `<b>Post-norm.</b> The stream stays at size 1, but the last block's gradient is <b>${f2(ratio)}</b> times the first block's. That imbalance at the start of training is why post-norm needs a warm-up.`;
      else say.innerHTML = `<b>Pre-norm.</b> The stream grows slowly, to <b>${sci(end)}</b> times its start, and the shortcut carries the gradient to every block: last ÷ first = <b>${f2(ratio)}</b>. GPT-2, GPT-3 and LLaMA do this.`;
      if (!cv.offsetParent) return;
      const g = G(), slides = document.documentElement.classList.contains('slides');
      const { ctx, w, h } = g.fit(cv, slides ? 1.55 : 1.3);
      ctx.clearRect(0, 0, w, h);
      const ink2 = g.css('--ink-2'), line = g.css('--line'), c1 = g.css('--p-slate'), c2 = g.css(mode === 'pre' ? '--p-teal' : mode === 'post' ? '--p-purple' : '--p-orange');
      ctx.font = '500 11px ' + (g.css('--ui') || 'sans-serif');
      const Lp = 44, Rp = 6, top1 = 16, h1 = h * 0.42, top2 = top1 + h1 + 30, h2 = h - top2 - 18, bw = (w - Lp - Rp) / 48;
      // top: log10 size, axis from 10^-0.5 to max(2, ceil(log10 max))
      const lmax = Math.max(1, Math.ceil(Math.log10(Math.max.apply(null, size.slice(0, L + 1))) + 0.05)), lmin = -0.5;
      const yv = v => top1 + h1 - (Math.log10(v) - lmin) / (lmax - lmin) * h1;
      ctx.fillStyle = ink2; ctx.textAlign = 'left'; ctx.fillText('size of the stream after each block (log scale)', Lp, top1 - 5);
      ctx.strokeStyle = line; ctx.lineWidth = 1;
      for (let e = 0; e <= lmax; e++) {
        const yy = yv(Math.pow(10, e));
        ctx.beginPath(); ctx.moveTo(Lp, yy); ctx.lineTo(w - Rp, yy); ctx.stroke();
        ctx.textAlign = 'right'; ctx.fillText(e === 0 ? '1' : e <= 3 ? String(Math.pow(10, e)) : '10^' + e, Lp - 4, yy + 4);
      }
      for (let l = 1; l <= L; l++) {
        const v = size[l], yy = yv(v), y1 = top1 + h1;
        ctx.fillStyle = c1; ctx.globalAlpha = 0.75;
        ctx.fillRect(Lp + (l - 1) * bw + bw * 0.15, Math.min(yy, y1), bw * 0.7, Math.abs(y1 - yy));
        ctx.globalAlpha = 1;
      }
      // bottom: gradient relative to the largest
      const gmax = Math.max.apply(null, grads.slice(0, L));
      ctx.fillStyle = ink2; ctx.textAlign = 'left'; ctx.fillText('weight gradient of each block (largest = 1)', Lp, top2 - 6);
      ctx.strokeStyle = line; ctx.beginPath(); ctx.moveTo(Lp, top2 + h2); ctx.lineTo(w - Rp, top2 + h2); ctx.stroke();
      ctx.textAlign = 'right'; ctx.fillText('1', Lp - 4, top2 + 4); ctx.fillText('0', Lp - 4, top2 + h2 + 4);
      for (let l = 0; l < L; l++) {
        const v = grads[l] / gmax;
        ctx.fillStyle = c2; ctx.globalAlpha = 0.85;
        ctx.fillRect(Lp + l * bw + bw * 0.15, top2 + h2 - v * h2, bw * 0.7, v * h2);
        ctx.globalAlpha = 1;
      }
      ctx.fillStyle = ink2; ctx.textAlign = 'left'; ctx.fillText('block 1', Lp, h - 3);
      ctx.textAlign = 'right'; ctx.fillText('block ' + L, Lp + L * bw, h - 3);
    }
    el.querySelectorAll('[data-m]').forEach(b => b.addEventListener('click', () => {
      mode = b.dataset.m;
      el.querySelectorAll('[data-m]').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
      compute(); draw();
    }));
    LIn.addEventListener('input', () => { compute(); draw(); });
    const offTheme = G() && G().onTheme ? G().onTheme(draw) : null;
    compute(); draw();
    return { redraw: draw, onSlide: draw, destroy() { offTheme && offTheme(); } };
  };

  /* ====================================================================
     c11params: count the parameters
     ==================================================================== */
  W.c11params = function (el) {
    const id = 'c11pc-' + (++uid);
    const DS = [256, 512, 768, 1024, 1280, 1600, 2048, 2560, 4096, 5120, 8192, 12288];
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Count the parameters')}</b><span class="mini">exact counts, piece by piece</span></div>
      <div class="c11-wrap c11-pc">
        <div class="c11-seg" role="group" aria-label="Model">${Object.keys(PRESETS).map(k => `<button class="btn" type="button" data-p="${k}" aria-pressed="${k === 'gpt2'}">${PRESETS[k].name}</button>`).join('')}</div>
        <div class="tot"><span class="n">–</span><small class="nm"></small></div>
        <svg viewBox="0 0 720 112" role="img" aria-label="A bar split into embeddings, attention, feed-forward, layer norms and output layer, each labeled with its share."></svg>
        <div class="row" style="display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:.4em 1em">
          <div class="ctl"><div class="r"><label for="${id}-L">Blocks L</label><output for="${id}-L"></output></div><input type="range" id="${id}-L" min="1" max="100" step="1" value="12"></div>
          <div class="ctl"><div class="r"><label for="${id}-d">Width d</label><output for="${id}-d"></output></div><input type="range" id="${id}-d" min="0" max="${DS.length - 1}" step="1" value="2"></div>
        </div>
        <div class="say" aria-live="polite"></div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), LIn = $(`#${id}-L`), dIn = $(`#${id}-d`), say = $('.say');
    let cfg = Object.assign({}, PRESETS.gpt2), custom = false, base = 'gpt2';
    function draw() {
      const c = count(cfg), tot = c.total;
      el.querySelector(`output[for="${id}-L"]`).textContent = cfg.L;
      el.querySelector(`output[for="${id}-d"]`).textContent = cfg.d.toLocaleString('en-US');
      $('.n').textContent = comma(tot);
      $('.nm').textContent = custom ? `(${PRESETS[base].name} with L = ${cfg.L}, d = ${cfg.d.toLocaleString('en-US')})` : `(${PRESETS[base].name}: ${big(tot)})`;
      const parts = [['embeddings', c.emb, 'p-slate'], ['attention', c.attn_all, 'p-purple'], ['feed-forward', c.ffn_all, 'p-teal'], ['norms', c.norm_all + c.extra, 'p-gold'], ['output layer', c.head, 'p-blue']].filter(q => q[1] > 0);
      const p = [];
      let x = 10; const Wd = 700;
      parts.forEach(([nm, v, cl], i) => {
        const wpx = Math.max(2, Wd * v / tot);
        p.push(`<g class="${cl}"><rect class="pf" x="${x.toFixed(1)}" y="8" width="${Math.max(1, wpx - 2).toFixed(1)}" height="40" rx="5"/></g>`);
        x += wpx;
      });
      // legend under the bar
      const lw = 700 / parts.length;
      parts.forEach(([nm, v, cl], i) => {
        const lx = 10 + i * lw;
        p.push(`<g class="${cl}"><rect class="pd" x="${lx}" y="64" width="12" height="12" rx="3"/><text class="pt" x="${lx + 18}" y="75" style="font-weight:700">${nm === 'norms' && c.extra ? 'norms, other' : nm}</text></g>`);
        p.push(`<text class="ink" x="${lx + 18}" y="96" style="font:500 12px var(--mono)">${(100 * v / tot).toFixed(100 * v / tot < 0.1 ? 2 : 1)} %</text>`);
      });
      svg.innerHTML = p.join('');
      const ffnTxt = cfg.glu ? `SwiGLU with d<sub>ff</sub> = ${comma(c.d_ff)}: 3 matrices` : `d<sub>ff</sub> = 4d = ${comma(c.d_ff)}: 2 matrices`;
      say.innerHTML = `One block: <b>${comma(c.block)}</b> (attention ${comma(c.attn)}, feed-forward ${comma(c.ffn)}; ${ffnTxt}). The estimate 12·L·d² = <b>${comma(c.twelve_Ld2)}</b> is ${(100 * c.twelve_Ld2 / tot).toFixed(1)} % of the exact total.${c.head ? ' The output layer has its own V × d matrix (not tied to the embeddings).' : ''}`;
      LIn.value = cfg.L; dIn.value = Math.max(0, DS.indexOf(cfg.d));
    }
    el.querySelectorAll('[data-p]').forEach(b => b.addEventListener('click', () => {
      base = b.dataset.p; cfg = Object.assign({}, PRESETS[base]); custom = false;
      el.querySelectorAll('[data-p]').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
      draw();
    }));
    function fromSliders() {
      cfg = Object.assign({}, PRESETS[base], { L: +LIn.value, d: DS[+dIn.value] });
      if (cfg.glu) cfg.d_ff = swigluDff(cfg.d); else delete cfg.d_ff;
      custom = !(cfg.L === PRESETS[base].L && cfg.d === PRESETS[base].d);
      draw();
    }
    LIn.addEventListener('input', fromSliders); dIn.addEventListener('input', fromSliders);
    draw();
    return { redraw: draw, onSlide: draw };
  };
})();
