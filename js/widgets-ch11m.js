/* Chapter 11 simulations (section 11.13, mixture-of-experts and state-space models).
   c11moerouter  Playground: a top-k router sends 64 tokens to E experts; train it with no balancing, an auxiliary
                 loss or a bias adjustment, and watch the load, the dropped tokens and E·Σ fᵢPᵢ
   c11moessm     Explainer: a linear state-space model stepped through a short sequence, fixed (time-invariant)
                 or selective (step size Δ depends on the input), with its convolution kernel
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   Pure logic lives in W.c11moelib so it can be tested with node. The worked examples and the Python at the end of
   Section 11.13 use the same formulas and numbers. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});

  /* ---------------- top-k gating ---------------- */
  function softmax(l) {
    const m = Math.max.apply(null, l), e = l.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0);
    return e.map(v => v / s);
  }
  // Indices of the k largest values (ties: the lower index first), in decreasing order of value.
  function topk(v, k) {
    return v.map((x, i) => [x, i]).sort((a, b) => b[0] - a[0] || a[1] - b[1]).slice(0, k).map(p => p[1]);
  }
  // Mixtral's gate: softmax over the k largest logits only. Equal to "softmax over all, keep k, renormalize".
  function gate(logits, k, sel) {
    const idx = topk(sel || logits, k), p = softmax(idx.map(i => logits[i]));
    return { idx, g: p };
  }

  /* ---------------- parameter arithmetic (Mixtral 8x7B configuration) ---------------- */
  // d = 4096, expert hidden size 14336 (SwiGLU: three matrices), 32 layers, 32 query heads and 8 key-value heads
  // of size 128, vocabulary 32000, untied input and output embeddings.
  const MIX = { d: 4096, ff: 14336, L: 32, kvh: 8, hd: 128, V: 32000 };
  function mixParams(E, k, c = MIX) {
    const expert = 3 * c.d * c.ff * c.L;                           // one expert, all layers
    const attn = c.L * (2 * c.d * c.d + 2 * c.d * c.kvh * c.hd);   // W_Q, W_O and W_K, W_V
    const emb = 2 * c.V * c.d, router = c.L * c.d * E, norms = c.L * 2 * c.d + c.d;
    const shared = attn + emb + norms;
    return { expert, shared, router, total: shared + router + E * expert, active: shared + router + k * expert };
  }

  /* ---------------- seeded random numbers ---------------- */
  function rng(seed) {
    let a = seed >>> 0;
    const u = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const n = () => { let p = 0; while (p === 0) p = u(); return Math.sqrt(-2 * Math.log(p)) * Math.cos(2 * Math.PI * u()); };
    return { u, n };
  }

  /* ---------------- a toy router ---------------- */
  // 64 tokens are points in the plane. Expert e has a direction u_e (evenly spaced); its router logit for token x is
  // 2.5·(u_e · x) + b_e. b is what the toy "training" changes. In the bias mode (DeepSeek-V3 style) a second bias s
  // is added for choosing the experts only; the gate values still come from the logits without s.
  const NTOK = 64;
  const TUNE = { drift: 0.25, aux: 7, gamma: 0.3 };
  function tokens(seed = 3) {
    const r = rng(seed), X = [];
    for (let i = 0; i < NTOK; i++) X.push([r.n(), r.n()]);
    return X;
  }
  function makeRouter(E, seed = 5) {
    const r = rng(seed + 17 * E), U = [];
    for (let e = 0; e < E; e++) { const a = 2 * Math.PI * e / E + 0.3; U.push([Math.cos(a), Math.sin(a)]); }
    return { E, U, b: U.map(() => 0.15 * r.n()), s: U.map(() => 0) };
  }
  const logitsOf = (R, x) => R.U.map((u, e) => 2.5 * (u[0] * x[0] + u[1] * x[1]) + R.b[e]);
  // Route every token. Capacity per expert = ceil(T·k/E · cf) (Switch Transformer's formula, with k slots per token).
  // Tokens are handled in order; a slot that finds its expert full is dropped (the token skips that expert).
  function route(R, X, k, cf, useBias) {
    const E = R.E, T = X.length, cap = Math.ceil(T * k / E * cf);
    const load = new Array(E).fill(0), want = new Array(E).fill(0), P = new Array(E).fill(0), out = [];
    let dropped = 0;
    X.forEach(x => {
      const l = logitsOf(R, x), p = softmax(l);
      p.forEach((v, e) => { P[e] += v / T; });
      const sel = useBias ? l.map((v, e) => v + R.s[e]) : null;
      const G = gate(l, k, sel), kept = [];
      G.idx.forEach((e, j) => {
        want[e]++;
        if (load[e] < cap) { load[e]++; kept.push([e, G.g[j]]); } else dropped++;
      });
      out.push({ top: G.idx[0], kept, drop: kept.length < k });
    });
    const f = want.map(c => c / (T * k));                              // share of the routed slots (Switch: fᵢ)
    const bal = E * f.reduce((s, fi, e) => s + fi * P[e], 0);          // E·Σ fᵢPᵢ: exactly 1 when the routing is even
    return { cap, load, want, f, P, bal, dropped, dropRate: dropped / (T * k), out };
  }
  // One step of toy training. Rich get richer: an expert that receives more than its share gets more practice, so the
  // router learns to like it more (b_e grows with the extra share). Auxiliary loss: gradient descent on E·Σ fᵢPᵢ with
  // f held fixed, as in the Switch Transformer. Bias: s_e falls by γ for an overloaded expert and rises by γ otherwise.
  function trainStep(R, X, k, cf, mode) {
    const r = route(R, X, k, cf, mode === 'bias'), E = R.E;
    for (let e = 0; e < E; e++) R.b[e] += TUNE.drift * E * (r.f[e] - 1 / E);
    if (mode === 'aux') {
      const grad = new Array(E).fill(0);
      X.forEach(x => {
        const p = softmax(logitsOf(R, x)), fp = p.reduce((s, v, i) => s + r.f[i] * v, 0);
        for (let j = 0; j < E; j++) grad[j] += E * p[j] * (r.f[j] - fp) / X.length;
      });
      for (let e = 0; e < E; e++) R.b[e] -= TUNE.aux * grad[e];
    }
    if (mode === 'bias') {
      const mean = X.length * k / E;
      for (let e = 0; e < E; e++) R.s[e] += r.want[e] > mean ? -TUNE.gamma : TUNE.gamma;
    }
    return r;
  }

  /* ---------------- a diagonal linear state-space model ---------------- */
  // Zero-order hold for a diagonal A (one number per state): ā = exp(ΔA), b̄ = (exp(ΔA) − 1)/A · B.
  function zoh(A, B, dt) { const a = Math.exp(dt * A); return { a, b: (a - 1) / A * B }; }
  // Recurrence h_t = ā h_{t−1} + b̄ x_t, y_t = C h_t, h_0 = 0; scalar state, arrays of per-step ā and b̄ allowed.
  function ssmRun(x, a, b, C) {
    let h = 0; const H = [], Y = [];
    x.forEach((xt, t) => { const at = Array.isArray(a) ? a[t] : a, bt = Array.isArray(b) ? b[t] : b; h = at * h + bt * xt; H.push(h); Y.push(C * h); });
    return { H, Y };
  }
  // Convolution kernel K_j = C ā^j b̄ and y = K * x (causal). Same output as ssmRun when ā, b̄ are constant.
  function ssmKernel(a, b, C, n) { const K = []; for (let j = 0; j < n; j++) K.push(C * Math.pow(a, j) * b); return K; }
  function ssmConv(x, K) { return x.map((_, t) => { let s = 0; for (let j = 0; j <= t; j++) s += K[j] * x[t - j]; return s; }); }
  // The sequence of the Explainer: a few "key" tokens (value to remember) among filler tokens (value 0 or noise).
  const SEQ = [
    { w: 'code', v: 0.2, key: false }, { w: '=', v: 0.1, key: false }, { w: '7', v: 1, key: true },
    { w: 'the', v: 0.1, key: false }, { w: 'cat', v: 0.2, key: false }, { w: 'sat', v: 0.1, key: false },
    { w: 'on', v: 0.1, key: false }, { w: 'a', v: 0.1, key: false }, { w: 'warm', v: 0.2, key: false },
    { w: 'mat', v: 0.1, key: false }, { w: 'and', v: 0.1, key: false }, { w: 'code', v: 0.2, key: false }, { w: '?', v: 0.1, key: false }
  ];
  const SSM_A = -1, SSM_B = 1, SSM_C = 1;
  // Fixed: one Δ for every step. Selective: Δ large on a key token (write it in), tiny on filler (keep the state).
  function ssmSteps(selective) {
    const dt = SEQ.map(s => selective ? (s.key ? 3 : 0.02) : 0.5);
    const d = dt.map(t => zoh(SSM_A, SSM_B, t));
    const x = SEQ.map(s => s.v), run = ssmRun(x, d.map(z => z.a), d.map(z => z.b), SSM_C);
    // keyPart[t]: how much of h_t is still the key token's own contribution, b̄_k x_k ā_{k+1} … ā_t (0 before it).
    const k = SEQ.findIndex(s => s.key), keyPart = [];
    let c = 0;
    x.forEach((_, t) => { c = t === k ? d[t].b * x[t] : t > k ? c * d[t].a : 0; keyPart.push(c); });
    return { dt, a: d.map(z => z.a), b: d.map(z => z.b), x, H: run.H, Y: run.Y, keyPart };
  }

  W.c11moelib = { TUNE, softmax, topk, gate, MIX, mixParams, rng, tokens, makeRouter, logitsOf, route, trainStep, zoh, ssmRun, ssmKernel, ssmConv, SEQ, ssmSteps, NTOK };
  if (typeof document === 'undefined') return;

  /* ---------------- shared DOM helpers ---------------- */
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const reduced = () => (root.GD && root.GD.reducedMotion) ? root.GD.reducedMotion() : false;
  const fmt = (v, d = 2) => v.toFixed(d).replace('-', '−');
  const PAL = ['blue', 'teal', 'gold', 'green', 'purple', 'orange', 'rose', 'slate'];

  if (!document.getElementById('c11moe-style')) {
    const st = document.createElement('style'); st.id = 'c11moe-style';
    st.textContent = `
.c11moe-svg { width: 100%; display: block; }
html.slides .c11moe-svg { max-height: 15em; }
.c11moe-svg text { font: 500 12px var(--ui); fill: var(--ink); }
.c11moe-svg text.sm { font-size: 10.5px; fill: var(--ink-2); }
.c11moe-svg text.b { font-weight: 700; }
.c11moe-svg .ax { stroke: var(--line); stroke-width: 1; }
.c11moe-svg .cap { stroke: var(--ink); stroke-width: 1.6; stroke-dasharray: 5 3; }
.c11moe-seg { display: inline-flex; flex-wrap: wrap; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; margin-bottom: .35em; }
.c11moe-seg button { font: 600 .78em var(--ui); padding: .34em .55em; border: 0; border-right: 1px solid var(--line); background: var(--surface); color: var(--ink); cursor: pointer; }
.c11moe-seg button:last-child { border-right: 0; }
.c11moe-seg button.on { background: var(--p-blue); color: var(--surface); }
.bench p.c11moe-line, html.slides .unit .bench p.c11moe-line { font: 600 .76em var(--mono); color: var(--ink-2); margin: .3em 0; min-height: 2.6em; }
.c11moe-msg { font: 400 .84em/1.45 var(--ui); color: var(--ink); background: var(--sunk); border-radius: 8px; padding: .45em .65em; height: 6.2em; overflow: auto; margin-top: .45em; }
html.slides .c11moe-msg { height: 4.7em; font-size: .8em; }
.c11moe-msg b { color: var(--p-blue); }
.c11moe-pad { padding: .2em .9em .8em; }
.c11moe-top { display: flex; flex-wrap: wrap; gap: .6em; align-items: center; padding: .6em .9em 0; }`;
    document.head.appendChild(st);
  }
  function slider(label, min, max, step, val) {
    const id = 'c11moe-' + (++uid);
    return { id, html: `<div class="ctl"><div class="r"><label for="${id}">${label}</label><output for="${id}">${val}</output></div><input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}"></div>` };
  }

  /* ====================================================================
     c11moerouter: a top-k router, its load, and three ways to balance it
     ==================================================================== */
  W.c11moerouter = function (el) {
    const L = W.c11moelib, X = L.tokens(), STEPS = 60;
    const MODES = { none: 'No balancing', aux: 'Auxiliary loss', bias: 'Bias adjustment' };
    const sE = slider('Experts E', 2, 8, 1, 8), sK = slider('Experts per token k', 1, 4, 1, 2), sC = slider('Capacity factor', 1, 2, 0.25, 1.25);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'A top-k router')}</b><span class="mini">64 tokens; toy training, not a real model</span></div>
      <div class="bench-b">
        <svg class="c11moe-svg" viewBox="0 0 460 260" role="img" aria-label="Left: 64 tokens as dots colored by their first-choice expert; tokens that lost a slot are drawn as rings. Right: tokens sent to each expert, with the capacity as a dashed line."></svg>
        <div class="panel">
          <div class="c11moe-seg" role="group" aria-label="Balancing">${Object.keys(MODES).map(k => `<button type="button" data-m="${k}">${MODES[k]}</button>`).join('')}</div>
          ${sE.html}${sK.html}${sC.html}
          <div class="btns"><button class="btn primary" data-a="train">Train ${STEPS} steps</button><button class="btn" data-a="reset">Reset</button></div>
          <div class="metrics"><div><span>Balance E·Σ fᵢPᵢ</span><b data-o="bal"></b></div><div><span>Dropped slots</span><b data-o="drop"></b></div><div><span>Training step</span><b data-o="step"></b></div></div>
          <p class="c11moe-line" data-o="par"></p>
          <div class="c11moe-msg" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('svg');
    const iE = el.querySelector('#' + sE.id), iK = el.querySelector('#' + sK.id), iC = el.querySelector('#' + sC.id);
    let mode = 'none', R = null, step = 0, timer = 0;
    const out = i => i.previousElementSibling.querySelector('output');
    function settings() {
      const E = +iE.value;
      iK.max = Math.min(4, E); if (+iK.value > E) iK.value = E;
      out(iE).textContent = E; out(iK).textContent = iK.value; out(iC).textContent = (+iC.value).toFixed(2);
      return { E, k: +iK.value, cf: +iC.value };
    }
    function reset() { stop(); const s = settings(); R = L.makeRouter(s.E); step = 0; render(); }
    function render() {
      const s = settings(), r = L.route(R, X, s.k, s.cf, mode === 'bias');
      const sx = v => 120 + v * 36, sy = v => 128 - v * 36;
      let h = `<text class="b" x="10" y="16">Tokens, colored by first choice</text><rect x="10" y="26" width="220" height="220" rx="6" style="fill:var(--sunk);stroke:var(--line)"/>`;
      X.forEach((x, i) => {
        const o = r.out[i], cx = Math.max(16, Math.min(224, sx(x[0]))).toFixed(1), cy = Math.max(32, Math.min(240, sy(x[1]) + 8)).toFixed(1), c = `var(--p-${PAL[o.top]})`;
        h += o.drop ? `<circle cx="${cx}" cy="${cy}" r="4.6" style="fill:var(--surface);stroke:${c};stroke-width:2"/>` : `<circle cx="${cx}" cy="${cy}" r="4.6" style="fill:${c};stroke:var(--surface);stroke-width:1"/>`;
      });
      // bars: slots requested per expert, with capacity
      const X0 = 262, X1 = 452, top = 34, bot = 228, maxv = 64, by = v => bot - v / maxv * (bot - top), bw = (X1 - X0) / s.E;
      h += `<text class="b" x="${X0}" y="16">Slots per expert</text>`;
      [0, 16, 32, 48, 64].forEach(t => { h += `<line class="ax" x1="${X0}" y1="${by(t)}" x2="${X1}" y2="${by(t)}"/><text class="sm" x="${X0 - 4}" y="${by(t) + 4}" text-anchor="end">${t}</text>`; });
      r.want.forEach((w, e) => {
        const x = X0 + e * bw + bw * 0.15, wd = bw * 0.7, kept = Math.min(w, r.cap), c = `var(--p-${PAL[e]})`;
        h += `<rect x="${x.toFixed(1)}" y="${by(kept).toFixed(1)}" width="${wd.toFixed(1)}" height="${(bot - by(kept)).toFixed(1)}" rx="2" style="fill:${c};opacity:.85"/>`;
        if (w > r.cap) h += `<rect x="${x.toFixed(1)}" y="${by(w).toFixed(1)}" width="${wd.toFixed(1)}" height="${(by(r.cap) - by(w)).toFixed(1)}" rx="2" style="fill:var(--surface);stroke:${c};stroke-width:1.5;stroke-dasharray:3 2"/>`;
        h += `<text class="sm" x="${(x + wd / 2).toFixed(1)}" y="${bot + 14}" text-anchor="middle">${e + 1}</text>`;
      });
      h += `<line class="cap" x1="${X0}" y1="${by(r.cap).toFixed(1)}" x2="${X1}" y2="${by(r.cap).toFixed(1)}"/><text class="sm" x="${X1}" y="${(by(r.cap) - 5).toFixed(1)}" text-anchor="end">capacity ${r.cap}</text>`;
      h += `<text class="sm" x="${(X0 + X1) / 2}" y="${bot + 28}" text-anchor="middle">expert (dashed part: dropped)</text>`;
      svg.innerHTML = h;
      el.querySelectorAll('[data-m]').forEach(b => b.classList.toggle('on', b.dataset.m === mode));
      $('[data-o=bal]').textContent = fmt(r.bal); $('[data-o=drop]').textContent = Math.round(100 * r.dropRate) + ' %'; $('[data-o=step]').textContent = step;
      const P = L.mixParams(s.E, s.k);
      $('[data-o=par]').textContent = `With Mixtral-sized experts: ${(P.total / 1e9).toFixed(1)}B total, ${(P.active / 1e9).toFixed(1)}B active per token (${Math.round(100 * P.active / P.total)} %).`;
      const busy = r.want.filter(w => w > 0).length, lo = Math.min.apply(null, r.want), hi = Math.max.apply(null, r.want);
      let msg;
      if (s.k >= s.E) msg = `<b>k = E:</b> every token uses every expert, so there is nothing to choose and nothing to balance. The layer is a dense layer again.`;
      else if (step === 0) msg = `<b>Before training</b> the loads are uneven but close: ${lo} to ${hi} slots per expert (balance ${fmt(r.bal)}; exactly 1 when even). Capacity = ⌈64·${s.k}/${s.E}·${s.cf}⌉ = ${r.cap} slots per expert. Pick a balancing method and press Train.`;
      else if (busy < s.E) msg = `<b>Collapse.</b> Only ${busy} of ${s.E} experts get tokens: an expert that got more tokens trained more, so the router preferred it even more. The idle experts stop learning, and ${Math.round(100 * r.dropRate)} % of the slots overflow and are dropped.`;
      else if (mode === 'none') msg = `<b>Drifting.</b> Every expert still gets tokens, but the loads are spreading apart (${lo} to ${hi} slots, balance ${fmt(r.bal)}). Nothing pulls them back: keep training and watch.`;
      else msg = `<b>Balanced.</b> ${mode === 'aux' ? 'The auxiliary loss E·Σ fᵢPᵢ pushes the router away from busy experts' : 'A per-expert bias, used only to choose experts, is lowered for overloaded experts and raised for idle ones'}: all ${s.E} experts get tokens (${lo} to ${hi} slots each) and ${Math.round(100 * r.dropRate)} % of the slots are dropped.`;
      $('.c11moe-msg').innerHTML = msg;
    }
    function stop() { clearInterval(timer); timer = 0; }
    function train() {
      stop();
      const s = settings();
      if (reduced()) { for (let i = 0; i < STEPS; i++) { L.trainStep(R, X, s.k, s.cf, mode); step++; } render(); return; }
      let n = 0;
      timer = setInterval(() => {
        if (!el.offsetParent) { stop(); return; }
        L.trainStep(R, X, s.k, s.cf, mode); step++; n++; render();
        if (n >= STEPS) stop();
      }, 70);
    }
    el.querySelectorAll('[data-m]').forEach(b => b.onclick = () => { mode = b.dataset.m; reset(); });
    [iE, iK, iC].forEach(i => { i.oninput = reset; });
    $('[data-a=train]').onclick = train;
    $('[data-a=reset]').onclick = reset;
    reset();
    return { redraw() {}, onSlide() {}, destroy() { stop(); } };
  };

  /* ====================================================================
     c11moessm: a linear state-space model, step by step, fixed or selective
     ==================================================================== */
  W.c11moessm = function (el) {
    const L = W.c11moelib, S = L.SEQ, n = S.length, KEY = S.findIndex(s => s.key);
    const RUN = { fixed: L.ssmSteps(false), sel: L.ssmSteps(true) };
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'A state-space model, step by step')}</b><span class="mini">one state number; A = −1, B = C = 1, zero-order hold</span></div>
      <div class="c11moe-top"><div class="c11moe-seg" role="group" aria-label="Step size">
        <button type="button" data-m="fixed">Fixed Δ (time-invariant)</button><button type="button" data-m="sel">Selective Δ (Mamba-style)</button></div></div>
      <div class="c11moe-pad">
        <svg class="c11moe-svg" viewBox="0 0 640 250" role="img" aria-label="Tokens of a sentence across the top, the step size delta for each token, and the state h after each token as a line."></svg>
        <div class="c11moe-msg" aria-live="polite"></div>
        <div class="btns" style="margin-top:.5em"><button class="btn" data-a="back">Back</button><button class="btn" data-a="next">Next</button><button class="btn primary" data-a="play">Play</button><button class="btn" data-a="reset">Reset</button></div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('svg');
    let mode = 'fixed', t = -1, timer = 0;
    const X0 = 70, dx = (630 - X0) / n, cx = i => X0 + dx * (i + 0.5);
    function render() {
      const r = RUN[mode];
      let h = '';
      // row 1: tokens and their input value
      h += `<text class="sm" x="8" y="30">token</text><text class="sm" x="8" y="62">input x</text>`;
      S.forEach((s, i) => {
        const on = i <= t, c = s.key ? 'var(--p-rose)' : 'var(--p-slate)';
        h += `<rect x="${(cx(i) - dx * 0.44).toFixed(1)}" y="14" width="${(dx * 0.88).toFixed(1)}" height="24" rx="5" style="fill:${on ? (s.key ? 'var(--p-rose-soft)' : 'var(--p-slate-soft)') : 'var(--sunk)'};stroke:${on ? c : 'var(--line)'};stroke-width:${i === t ? 2.6 : 1.2}"/>`;
        h += `<text x="${cx(i).toFixed(1)}" y="31" text-anchor="middle" style="opacity:${on ? 1 : 0.45}">${esc(s.w)}</text>`;
        h += `<rect x="${(cx(i) - 6).toFixed(1)}" y="${(70 - s.v * 22).toFixed(1)}" width="12" height="${(s.v * 22).toFixed(1)}" style="fill:${c};opacity:${on ? 0.85 : 0.25}"/>`;
      });
      // row 2: step size Δ (bar height ~ 1 − ā, the share of the state that is overwritten)
      h += `<text class="sm" x="8" y="96">step Δ</text><text class="sm" x="8" y="108">(write)</text>`;
      S.forEach((s, i) => {
        const w = 1 - r.a[i], on = i <= t;
        h += `<rect x="${(cx(i) - 10).toFixed(1)}" y="${(112 - w * 30).toFixed(1)}" width="20" height="${Math.max(1, w * 30).toFixed(1)}" style="fill:var(--p-gold);opacity:${on ? 0.9 : 0.25}"/>`;
        if (on) h += `<text class="sm" x="${cx(i).toFixed(1)}" y="124" text-anchor="middle">${r.dt[i]}</text>`;
      });
      // row 3: the state h_t and the key token's part of it
      const yb = 236, ys = v => yb - v * 90;
      h += `<text class="sm" x="8" y="${ys(0.5)}">state h</text><line class="ax" x1="${X0}" y1="${yb}" x2="630" y2="${yb}"/><line class="ax" x1="${X0}" y1="${ys(1)}" x2="630" y2="${ys(1)}" style="stroke-dasharray:3 3"/><text class="sm" x="${X0 - 4}" y="${ys(1) + 4}" text-anchor="end">1</text><text class="sm" x="${X0 - 4}" y="${yb + 4}" text-anchor="end">0</text>`;
      if (t >= 0) {
        let p = '', q = '';
        for (let i = 0; i <= t; i++) { p += (i ? 'L' : 'M') + cx(i).toFixed(1) + ',' + ys(r.H[i]).toFixed(1); }
        for (let i = KEY; i <= t; i++) { q += (i > KEY ? 'L' : 'M') + cx(i).toFixed(1) + ',' + ys(r.keyPart[i]).toFixed(1); }
        h += `<path d="${p}" style="fill:none;stroke:var(--p-blue);stroke-width:2.6"/>`;
        if (t >= KEY) h += `<path d="${q}" style="fill:none;stroke:var(--p-rose);stroke-width:2;stroke-dasharray:6 4"/>`;
        for (let i = 0; i <= t; i++) h += `<circle cx="${cx(i).toFixed(1)}" cy="${ys(r.H[i]).toFixed(1)}" r="${i === t ? 4.5 : 3}" style="fill:var(--p-blue)"/>`;
        h += `<text class="b" x="${X0 + 6}" y="${ys(1) - 6}" style="fill:var(--p-blue)">h</text><text class="b" x="${X0 + 22}" y="${ys(1) - 6}" style="fill:var(--p-rose)">part of h from “7”</text>`;
      }
      svg.innerHTML = h;
      el.querySelectorAll('[data-m]').forEach(b => b.classList.toggle('on', b.dataset.m === mode));
      let msg;
      if (t < 0) msg = mode === 'fixed' ? `<b>Fixed Δ:</b> every token gets the same step Δ = 0.5, so ā = e<sup>−0.5</sup> = 0.61 and b̄ = 0.39 for every token. The model must remember the “7” until the question at the end. Press Next.` : `<b>Selective Δ:</b> Δ depends on the token. The key “7” gets Δ = 3 (write it in: ā = 0.05), filler words get Δ = 0.02 (keep the state: ā = 0.98). Press Next.`;
      else {
        const s = S[t];
        msg = `Token “${esc(s.w)}”: Δ = ${r.dt[t]}, so ā = ${fmt(r.a[t])} and b̄ = ${fmt(r.b[t])}. h = ${fmt(r.a[t])}·h + ${fmt(r.b[t])}·${s.v} = <b>${fmt(r.H[t], 3)}</b>.`;
        if (t >= KEY) msg += ` The “7” still accounts for <b>${fmt(r.keyPart[t], 3)}</b> of it.`;
        if (t === n - 1) msg += mode === 'fixed' ? ' With one fixed Δ the key has faded: the state is mostly recent filler. A time-invariant model forgets at the same rate whatever it reads.' : ' The state kept the key: filler barely changed it. This is selectivity: the input decides what to write and what to keep.';
      }
      $('.c11moe-msg').innerHTML = msg;
      $('[data-a=back]').disabled = t < 0; $('[data-a=next]').disabled = t >= n - 1;
    }
    function stop() { clearInterval(timer); timer = 0; $('[data-a=play]').textContent = 'Play'; }
    function play() {
      if (timer) { stop(); return; }
      if (reduced()) { t = n - 1; render(); return; }
      if (t >= n - 1) t = -1;
      $('[data-a=play]').textContent = 'Pause';
      timer = setInterval(() => { if (!el.offsetParent) { stop(); return; } t++; render(); if (t >= n - 1) stop(); }, 700);
    }
    el.querySelectorAll('[data-m]').forEach(b => b.onclick = () => { stop(); mode = b.dataset.m; t = -1; render(); });
    $('[data-a=back]').onclick = () => { stop(); t = Math.max(-1, t - 1); render(); };
    $('[data-a=next]').onclick = () => { stop(); t = Math.min(n - 1, t + 1); render(); };
    $('[data-a=play]').onclick = play;
    $('[data-a=reset]').onclick = () => { stop(); t = -1; render(); };
    render();
    return { redraw() {}, onSlide() {}, destroy() { stop(); } };
  };
})();
