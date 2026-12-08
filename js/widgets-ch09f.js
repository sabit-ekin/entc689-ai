/* Chapter 9 simulations (Section 9.8, deploying models).
   c9depquant  Playground: quantize the hidden layer of a tiny classifier to 8, 6, 4, 3 or 2 bits, with one scale
               for the whole layer or one scale per channel; see the weights snap to the grid and the accuracy change
   c9depdrift  Playground: a live sensor stream whose distribution you shift; the population stability index (PSI)
               and the Kolmogorov-Smirnov (KS) statistic of a sliding window against the training data cross an alarm
               line, while the accuracy, measured on labels that arrive late, may or may not move
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   Pure logic lives in W.c9deplib so it can be tested with node:  require('./widgets-ch09f.js') */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});

  /* ---------------- seeded random numbers ---------------- */
  function rng(seed) {
    let a = seed >>> 0;
    const u = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const n = () => { let p = 0; while (p === 0) p = u(); const q = u(); return Math.sqrt(-2 * Math.log(p)) * Math.cos(2 * Math.PI * q); };
    return { u, n };
  }

  /* ---------------- the tiny model of the quantization playground ---------------- */
  // Three classes in 6 dimensions (each class mean is 2.5 along two axes, unit noise). The model is
  // 6 -> 16 ReLU units -> 3 scores: random hidden weights, output layer fitted by least squares (small ridge).
  // Then every hidden channel j is multiplied by c_j (from 1 down to 1/30) and its output column divided by c_j.
  // ReLU(c z) = c ReLU(z) for c > 0, so the float model computes exactly the same function, but the channels now
  // have weight ranges that differ by a factor of 30, as channels of real convolutional layers do.
  const QD = 6, QH = 16, QK = 3, SPREAD = 30;
  function qdata(n, seed) {
    const r = rng(seed), X = [], y = [];
    const M = [[1, 0, 0, 0.5, 0, 0], [0, 1, 0, 0, 0.5, 0], [0, 0, 1, 0, 0, 0.5]].map(m => m.map(v => 2.5 * v));
    for (let i = 0; i < n; i++) { const k = i % QK; X.push(M[k].map(v => v + r.n())); y.push(k); }
    return { X, y };
  }
  function solve(A, B) {               // Gauss-Jordan with partial pivoting; A: n x n, B: n x m
    const n = A.length, M = A.map((row, i) => row.concat(B[i]));
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      const t = M[c]; M[c] = M[p]; M[p] = t;
      for (let r = 0; r < n; r++) { if (r === c) continue; const f = M[r][c] / M[c][c]; for (let k = c; k < M[r].length; k++) M[r][k] -= f * M[c][k]; }
    }
    return M.map((row, i) => row.slice(n).map(v => v / M[i][i]));
  }
  const relu = v => (v > 0 ? v : 0);
  function hidden(W1, b1, x) { return W1.map((w, j) => relu(w.reduce((s, wi, i) => s + wi * x[i], 0) + b1[j])); }
  function buildModel(seed = 7) {
    const r = rng(seed), W1 = [], b1 = [];
    for (let j = 0; j < QH; j++) { W1.push(Array.from({ length: QD }, () => r.n())); b1.push(0.5 * r.n()); }
    const tr = qdata(600, 11), P = QH + 1;
    const A = Array.from({ length: P }, () => new Array(P).fill(0)), B = Array.from({ length: P }, () => new Array(QK).fill(0));
    tr.X.forEach((x, i) => {
      const f = hidden(W1, b1, x).concat([1]);
      for (let a = 0; a < P; a++) { for (let b = 0; b < P; b++) A[a][b] += f[a] * f[b]; B[a][tr.y[i]] += f[a]; }
    });
    for (let a = 0; a < QH; a++) A[a][a] += 1e-3 * tr.X.length;
    const Wt = solve(A, B);
    const order = Array.from({ length: QH }, (_, j) => j);
    for (let i = QH - 1; i > 0; i--) { const k = Math.floor(r.u() * (i + 1)); const t = order[i]; order[i] = order[k]; order[k] = t; }
    const c = order.map(o => Math.pow(SPREAD, -o / (QH - 1)));
    return {
      W1: W1.map((w, j) => w.map(v => v * c[j])), b1: b1.map((v, j) => v * c[j]), c,
      W2: Array.from({ length: QK }, (_, k) => Array.from({ length: QH }, (_, j) => Wt[j][k] / c[j])),
      b2: Array.from({ length: QK }, (_, k) => Wt[QH][k])
    };
  }
  // Symmetric weight quantization: q = round(w / s), clipped to [-(2^(b-1) - 1), 2^(b-1) - 1], w_hat = s q.
  // perChannel: one scale per row (output channel), s_j = max|w_j| / qmax; otherwise one scale for the whole layer.
  function quantize(Wm, bits, perChannel) {
    const qmax = Math.pow(2, bits - 1) - 1, rowMax = Wm.map(r => Math.max.apply(null, r.map(Math.abs))), all = Math.max.apply(null, rowMax);
    const scales = rowMax.map(m => (perChannel ? m : all) / qmax);
    const Q = Wm.map((r, j) => r.map(v => Math.max(-qmax, Math.min(qmax, Math.round(v / scales[j])))));
    return { Q, scales, What: Q.map((r, j) => r.map(q => q * scales[j])), qmax };
  }
  function accuracy(model, W1, data) {
    let ok = 0;
    data.X.forEach((x, i) => {
      const h = hidden(W1, model.b1, x), z = model.W2.map((w, k) => w.reduce((s, wi, j) => s + wi * h[j], 0) + model.b2[k]);
      let best = 0; z.forEach((v, k) => { if (v > z[best]) best = k; });
      if (best === data.y[i]) ok++;
    });
    return ok / data.X.length;
  }
  // Everything the playground shows for one setting.
  function quantReport(model, test, bits, perChannel) {
    const q = quantize(model.W1, bits, perChannel);
    let num = 0, den = 0, zeros = 0, total = 0;
    model.W1.forEach((r, j) => r.forEach((v, i) => { const e = q.What[j][i] - v; num += e * e; den += v * v; total++; if (q.Q[j][i] === 0) zeros++; }));
    const deadChannels = q.Q.filter(r => r.every(v => v === 0)).length;
    return { acc: accuracy(model, q.What, test), relErr: Math.sqrt(num / den), zeros, total, deadChannels, scales: q.scales, What: q.What, qmax: q.qmax,
      bytes: Math.ceil(total * bits / 8) + 4 * q.scales.filter((s, j, a) => perChannel || j === 0).length };
  }

  /* ---------------- drift statistics ---------------- */
  // Bin edges at the reference data's quantiles (equal-frequency bins); the outer bins are open.
  function quantileEdges(ref, bins) {
    const s = ref.slice().sort((a, b) => a - b), e = [];
    for (let k = 1; k < bins; k++) e.push(s[Math.floor(k * s.length / bins)]);
    return e;
  }
  function binFractions(xs, edges) {
    const c = new Array(edges.length + 1).fill(0);
    xs.forEach(x => { let k = 0; while (k < edges.length && x >= edges[k]) k++; c[k]++; });
    return c.map(v => v / xs.length);
  }
  // Population stability index: sum over bins of (a - e) ln(a / e). Empty bins get a small floor (1e-4).
  function psi(expected, actual, eps = 1e-4) {
    return expected.reduce((s, e, k) => { const ee = Math.max(e, eps), aa = Math.max(actual[k], eps); return s + (aa - ee) * Math.log(aa / ee); }, 0);
  }
  // Two-sample Kolmogorov-Smirnov statistic: the largest gap between the two empirical distribution functions.
  function ksStat(a, b) {
    const x = a.slice().sort((p, q) => p - q), y = b.slice().sort((p, q) => p - q);
    let i = 0, j = 0, d = 0;
    while (i < x.length && j < y.length) {
      const v = Math.min(x[i], y[j]);
      while (i < x.length && x[i] <= v) i++;
      while (j < y.length && y[j] <= v) j++;
      d = Math.max(d, Math.abs(i / x.length - j / y.length));
    }
    return d;
  }
  // Large-sample 5% critical value of the two-sample KS statistic: 1.358 sqrt((n + m) / (n m)).
  const ksCrit = (n, m) => 1.358 * Math.sqrt((n + m) / (n * m));

  // The stream: a bearing temperature, N(70, 4) in the training data. A pump fails within 30 days with probability
  // sigmoid((t - theta) / 1.5), theta = 76; the model predicts "fail" when t > 76. Concept drift moves theta to 72:
  // the same temperatures now mean more failures, while the input distribution does not change.
  const S = { mu: 70, sd: 4, theta: 76, thetaDrift: 72, slope: 1.5, perTick: 25, window: 500, nRef: 2000, bins: 10, delay: 12, hist: 80 };
  function makeStream(seed = 3) {
    const r = rng(seed), ref = [];
    for (let i = 0; i < S.nRef; i++) ref.push(S.mu + S.sd * r.n());
    const edges = quantileEdges(ref, S.bins), eRef = binFractions(ref, edges);
    const st = { r, ref, edges, eRef, ticks: [], t: 0 };
    return st;
  }
  // One tick: perTick new readings with mean shift `shift` (deg C) and spread factor `spread`; labels drawn now but
  // only "arrive" `delay` ticks later. Returns the monitor's numbers after the tick.
  function tick(st, shift, spread, concept) {
    const xs = [], ys = [], theta = concept ? S.thetaDrift : S.theta;
    for (let i = 0; i < S.perTick; i++) {
      const x = S.mu + shift + S.sd * spread * st.r.n();
      xs.push(x); ys.push(st.r.u() < 1 / (1 + Math.exp(-(x - theta) / S.slope)) ? 1 : 0);
    }
    st.ticks.push({ xs, ys, t: st.t++ });
    return monitor(st);
  }
  function monitor(st) {
    const need = S.window / S.perTick, recent = st.ticks.slice(-need), live = [].concat.apply([], recent.map(k => k.xs));
    const labeled = st.ticks.slice(0, Math.max(0, st.ticks.length - S.delay)).slice(-need);
    let ok = 0, n = 0;
    labeled.forEach(k => k.xs.forEach((x, i) => { n++; if ((x > S.theta ? 1 : 0) === k.ys[i]) ok++; }));
    const a = binFractions(live, st.edges);
    return { psi: psi(st.eRef, a), ks: ksStat(st.ref, live), crit: ksCrit(st.ref.length, live.length), acc: n ? ok / n : NaN, frac: a, n: live.length };
  }

  W.c9deplib = { rng, qdata, buildModel, quantize, accuracy, quantReport, quantileEdges, binFractions, psi, ksStat, ksCrit, S, makeStream, tick, monitor, QH, QD, SPREAD };
  if (typeof document === 'undefined') return;

  /* ---------------- shared DOM helpers ---------------- */
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const reduced = () => (root.GD && root.GD.reducedMotion) ? root.GD.reducedMotion() : false;
  const pct = v => (100 * v).toFixed(1) + '%';

  if (!document.getElementById('c9dep-style')) {
    const st = document.createElement('style'); st.id = 'c9dep-style';
    st.textContent = `
.c9dep-svg { width: 100%; display: block; }
html.slides .c9dep-svg { max-height: 15em; }
.c9dep-svg text { font: 500 12px var(--ui); fill: var(--ink); }
.c9dep-svg text.sm { font-size: 10.5px; fill: var(--ink-2); }
.c9dep-svg text.b { font-weight: 700; }
.c9dep-svg .ax { stroke: var(--line); stroke-width: 1; fill: none; }
.c9dep-svg .grid { stroke: var(--line); stroke-width: 1; stroke-dasharray: 2 3; }
.c9dep-seg { display: inline-flex; flex-wrap: wrap; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; margin: .1em 0 .35em; }
.c9dep-seg button { font: 600 .8em var(--ui); padding: .34em .6em; border: 0; border-right: 1px solid var(--line); background: var(--surface); color: var(--ink); cursor: pointer; }
.c9dep-seg button:last-child { border-right: 0; }
.c9dep-seg button.on { background: var(--p-blue); color: var(--surface); }
.bench p.c9dep-lab, html.slides .unit .bench p.c9dep-lab { font: 600 .74em var(--ui); color: var(--ink-2); margin: .3em 0 0; }
.c9dep-msg { font: 400 .84em/1.45 var(--ui); color: var(--ink); background: var(--sunk); border-radius: 8px; padding: .45em .65em; height: 5.9em; overflow: auto; margin-top: .4em; }
html.slides .c9dep-msg { height: 4.7em; font-size: .8em; }
.c9dep-msg b { color: var(--p-blue); }
.c9dep-msg b.warn { color: var(--p-rose); }`;
    document.head.appendChild(st);
  }
  function slider(label, min, max, step, val) {
    const id = 'c9dep-' + (++uid);
    return { id, html: `<div class="r"><label for="${id}">${label}</label><output for="${id}">${val}</output></div><input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}">` };
  }

  /* ====================================================================
     c9depquant: quantize the hidden layer, per tensor or per channel
     ==================================================================== */
  W.c9depquant = function (el) {
    const L = W.c9deplib, model = L.buildModel(), test = L.qdata(600, 23), floatAcc = L.accuracy(model, model.W1, test);
    const BITS = [8, 6, 4, 3, 2];
    let bits = 8, perCh = false;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Quantizing a tiny model')}</b><span class="mini">16 hidden channels × 6 weights; 600 test points, 3 classes</span></div>
      <div class="bench-b">
        <svg class="c9dep-svg" viewBox="0 0 440 300" role="img" aria-label="Each row is one channel of the hidden layer. Hollow dots are the float weights, filled dots the quantized ones, tick marks the quantization grid."></svg>
        <div class="panel">
          <p class="c9dep-lab">Bits per weight</p>
          <div class="c9dep-seg" role="group" aria-label="Bits">${BITS.map(b => `<button type="button" data-b="${b}">${b}</button>`).join('')}</div>
          <p class="c9dep-lab">Scale</p>
          <div class="c9dep-seg" role="group" aria-label="Scale"><button type="button" data-c="0">one per layer</button><button type="button" data-c="1">one per channel</button></div>
          <div class="metrics"><div><span>Float accuracy</span><b data-o="f"></b></div><div><span>Quantized</span><b data-o="q"></b></div><div><span>Weights → 0</span><b data-o="z"></b></div></div>
          <div class="c9dep-msg" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('svg');
    const X0 = 96, X1 = 430;
    function render() {
      const R = L.quantReport(model, test, bits, perCh);
      el.querySelectorAll('[data-b]').forEach(b => b.classList.toggle('on', +b.dataset.b === bits));
      el.querySelectorAll('[data-c]').forEach(b => b.classList.toggle('on', +b.dataset.c === (perCh ? 1 : 0)));
      const rowsSorted = model.c.map((c, j) => [c, j]).sort((a, b) => b[0] - a[0]).map(p => p[1]);
      let out = `<text class="b" x="4" y="13">channel</text><text class="sm" x="${X0}" y="13">each row on its own scale: −max … +max of that channel</text>`;
      rowsSorted.forEach((j, k) => {
        const y = 30 + k * 16.4, w = model.W1[j], m = Math.max.apply(null, w.map(Math.abs)), sx = v => X0 + (v / m + 1) / 2 * (X1 - X0);
        const dead = R.What[j].every(v => v === 0);
        out += `<text class="sm" x="4" y="${y + 4}">×${model.c[j] < 0.1 ? model.c[j].toFixed(3) : model.c[j].toFixed(2)}</text>`;
        out += `<line class="ax" x1="${X0}" y1="${y}" x2="${X1}" y2="${y}"/>`;
        const s = R.scales[j];
        const nLev = Math.floor(m / s + 1e-9);
        if (nLev <= 40) for (let q = -nLev; q <= nLev; q++) { const x = sx(q * s); out += `<line x1="${x.toFixed(1)}" y1="${y - 4}" x2="${x.toFixed(1)}" y2="${y + 4}" style="stroke:var(--ink-2);stroke-width:${q === 0 ? 1.6 : 0.8}"/>`; }
        else out += `<rect x="${X0}" y="${y - 3}" width="${X1 - X0}" height="6" style="fill:var(--line);opacity:.5"/>`;
        w.forEach((v, i) => {
          out += `<circle cx="${sx(v).toFixed(1)}" cy="${y}" r="4" style="fill:none;stroke:var(--p-teal);stroke-width:1.4"/>`;
          out += `<circle cx="${sx(R.What[j][i]).toFixed(1)}" cy="${y}" r="2.6" style="fill:${dead ? 'var(--p-rose)' : 'var(--p-blue)'}"/>`;
        });
      });
      out += `<text class="sm" x="${X0}" y="297">hollow: float weight · filled: quantized · ticks: the levels this channel can use</text>`;
      svg.innerHTML = out;
      $('[data-o=f]').textContent = pct(floatAcc); $('[data-o=q]').textContent = pct(R.acc);
      $('[data-o=z]').textContent = R.zeros + ' / ' + R.total;
      const drop = floatAcc - R.acc;
      let msg = `<b>${bits} bits, ${perCh ? 'one scale per channel' : 'one scale for the layer'}.</b> Weight error ${pct(R.relErr)} (root mean square, relative); ${R.bytes} bytes for the layer instead of ${R.total * 4} in 32-bit floats. `;
      if (!perCh && R.deadChannels > 0) msg += `<b class="warn">${R.deadChannels} of 16 channels</b> rounded to all zeros (rose dots): their weights are smaller than half of the layer's step, which the largest channel sets. `;
      if (drop > 0.05) msg += `Accuracy fell by ${(100 * drop).toFixed(1)} points.` + (perCh ? '' : ' Try one scale per channel.');
      else msg += perCh ? 'Every channel gets its own step, so each keeps its levels.' : 'Accuracy barely moves.';
      $('.c9dep-msg').innerHTML = msg;
    }
    el.querySelectorAll('[data-b]').forEach(b => b.onclick = () => { bits = +b.dataset.b; render(); });
    el.querySelectorAll('[data-c]').forEach(b => b.onclick = () => { perCh = b.dataset.c === '1'; render(); });
    render();
    return { redraw() {}, onSlide() {}, destroy() {} };
  };

  /* ====================================================================
     c9depdrift: a live stream, a reference, and two drift statistics
     ==================================================================== */
  W.c9depdrift = function (el) {
    const L = W.c9deplib, S = L.S;
    const s0 = slider('Mean shift (°C)', -6, 8, 0.5, 0), s1 = slider('Spread factor', 0.6, 2, 0.1, 1);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Drift monitor')}</b><span class="mini">bearing temperature; reference: 2,000 training readings; window: last 500 live readings</span></div>
      <div class="bench-b">
        <svg class="c9dep-svg" viewBox="0 0 440 300" role="img" aria-label="Top: histogram of the training readings and of the live window in ten equal-frequency bins. Middle: PSI over time with alarm lines at 0.1 and 0.25. Bottom: accuracy on labels that arrive 12 ticks late."></svg>
        <div class="panel">
          <div class="ctl">${s0.html}</div><div class="ctl">${s1.html}</div>
          <label class="chk"><input type="checkbox" data-a="concept"> Concept drift: same inputs, failures start at 72 °C</label>
          <div class="btns"><button class="btn primary" data-a="run">Start</button><button class="btn" data-a="step">+10 ticks</button><button class="btn" data-a="reset">Reset</button></div>
          <div class="metrics"><div><span>PSI</span><b data-o="psi"></b></div><div><span>KS statistic</span><b data-o="ks"></b></div><div><span>Accuracy (late labels)</span><b data-o="acc"></b></div></div>
          <div class="c9dep-msg" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), i0 = el.querySelector('#' + s0.id), i1 = el.querySelector('#' + s1.id), cc = $('[data-a=concept]');
    let st, hist, timer = 0;
    function reset() { st = L.makeStream(3); hist = []; for (let k = 0; k < 30; k++) hist.push(L.tick(st, 0, 1, false)); }
    function advance(n) {
      for (let k = 0; k < n; k++) { hist.push(L.tick(st, +i0.value, +i1.value, cc.checked)); if (hist.length > S.hist) hist.shift(); }
      render();
    }
    function render() {
      i0.previousElementSibling.querySelector('output').textContent = (+i0.value).toFixed(1);
      i1.previousElementSibling.querySelector('output').textContent = (+i1.value).toFixed(1);
      const m = hist[hist.length - 1];
      // histogram (equal-frequency bins: every reference bar is 0.10)
      let out = `<text class="b" x="4" y="12">Live window vs training data, 10 bins</text>`;
      const bw = 40, hy = 100, hs = v => Math.min(1, v / 0.4) * 78;
      m.frac.forEach((a, k) => {
        const x = 24 + k * bw;
        out += `<rect x="${x}" y="${hy - hs(S.bins ? 1 / S.bins : 0)}" width="${bw - 6}" height="${hs(1 / S.bins)}" style="fill:var(--p-slate-soft);stroke:var(--p-slate);stroke-width:1"/>`;
        out += `<rect x="${x + 6}" y="${hy - hs(a)}" width="${bw - 18}" height="${hs(a)}" style="fill:var(--p-orange);opacity:.75"/>`;
      });
      out += `<line class="ax" x1="20" y1="${hy}" x2="426" y2="${hy}"/><text class="sm" x="24" y="${hy + 12}">colder</text><text class="sm" x="424" y="${hy + 12}" text-anchor="end">hotter</text>`;
      out += `<rect x="250" y="4" width="10" height="9" style="fill:var(--p-slate-soft);stroke:var(--p-slate)"/><text class="sm" x="264" y="12">training</text><rect x="320" y="4" width="10" height="9" style="fill:var(--p-orange);opacity:.75"/><text class="sm" x="334" y="12">live window</text>`;
      // PSI timeline
      const tx = k => 40 + k / (S.hist - 1) * 386, py0 = 204, pyh = 72, py = v => py0 - Math.min(0.6, v) / 0.6 * pyh;
      out += `<text class="b" x="4" y="122">PSI over time</text><line class="ax" x1="40" y1="${py0}" x2="426" y2="${py0}"/>`;
      [[0.1, 'watch 0.1'], [0.25, 'alarm 0.25']].forEach(([v, t]) => { out += `<line class="grid" x1="40" y1="${py(v)}" x2="426" y2="${py(v)}"/><text class="sm" x="36" y="${py(v) + 4}" text-anchor="end">${v}</text><text class="sm" x="424" y="${py(v) - 3}" text-anchor="end">${t}</text>`; });
      out += `<path d="${hist.map((h, k) => (k ? 'L' : 'M') + tx(k).toFixed(1) + ',' + py(h.psi).toFixed(1)).join('')}" style="fill:none;stroke:var(--p-blue);stroke-width:2"/>`;
      // values above the 0.6 top of the axis: an up-pointing marker at the top edge, and the largest value in words
      const over = hist.map((h, k) => [k, h.psi]).filter(p => p[1] > 0.6);
      out += `<text class="sm" x="36" y="${py(0.6) + 4}" text-anchor="end">0.6</text>`;
      if (over.length) {
        out += over.map(p => `<path d="M${tx(p[0]).toFixed(1)},${py(0.6) - 7} l-3.5,6 h7z" style="fill:var(--p-rose)"/>`).join('');
        out += `<text class="sm" x="424" y="122" text-anchor="end" style="fill:var(--p-rose)">▲ off the scale: up to ${Math.max.apply(null, over.map(p => p[1])).toFixed(2)}</text>`;
      }
      // accuracy timeline
      const ay0 = 290, ayh = 62, ay = v => ay0 - (Math.max(0.5, Math.min(1, v)) - 0.5) / 0.5 * ayh;
      out += `<text class="b" x="4" y="220">Accuracy, labels ${S.delay} ticks late</text><line class="ax" x1="40" y1="${ay0}" x2="426" y2="${ay0}"/>`;
      [0.5, 0.75, 1].forEach(v => { out += `<text class="sm" x="36" y="${ay(v) + 4}" text-anchor="end">${v}</text>`; });
      out += `<line class="grid" x1="40" y1="${ay(0.75)}" x2="426" y2="${ay(0.75)}"/>`;
      const okPts = hist.map((h, k) => [k, h.acc]).filter(p => !isNaN(p[1]));
      if (okPts.length) out += `<path d="${okPts.map((p, k) => (k ? 'L' : 'M') + tx(p[0]).toFixed(1) + ',' + ay(p[1]).toFixed(1)).join('')}" style="fill:none;stroke:var(--p-teal);stroke-width:2"/>`;
      svg.innerHTML = out;
      $('[data-o=psi]').textContent = m.psi.toFixed(3); $('[data-o=ks]').textContent = m.ks.toFixed(3); $('[data-o=acc]').textContent = isNaN(m.acc) ? '…' : pct(m.acc);
      let msg;
      if (m.psi >= 0.25) msg = `<b class="warn">Alarm: PSI ${m.psi.toFixed(2)} ≥ 0.25.</b> The inputs no longer look like the training data. Check the sensor first, then whether the accuracy (late labels) has moved.`;
      else if (m.psi >= 0.1) msg = `<b>Watch: PSI ${m.psi.toFixed(2)}.</b> A moderate shift. The KS statistic ${m.ks.toFixed(3)} is ${m.ks > m.crit ? 'above' : 'below'} its 5% critical value ${m.crit.toFixed(3)}.`;
      else if (cc.checked) msg = `<b>Quiet inputs, PSI ${m.psi.toFixed(3)}.</b> Concept drift does not change the inputs, so no input monitor can see it. Only the accuracy, ${S.delay} ticks late, will show it.`;
      else msg = `<b>No alarm: PSI ${m.psi.toFixed(3)}.</b> Even with no drift the PSI is not exactly 0: 500 readings are a sample. The KS statistic ${m.ks.toFixed(3)} ${m.ks > m.crit ? 'exceeds' : 'stays under'} its 5% critical value ${m.crit.toFixed(3)}.`;
      $('.c9dep-msg').innerHTML = msg;
    }
    function stop() { clearInterval(timer); timer = 0; $('[data-a=run]').textContent = 'Start'; }
    function start() {
      if (timer) { stop(); return; }
      if (reduced()) { advance(30); return; }
      $('[data-a=run]').textContent = 'Pause';
      timer = setInterval(() => { if (!el.offsetParent) { stop(); return; } advance(1); }, 350);
    }
    $('[data-a=run]').onclick = start;
    $('[data-a=step]').onclick = () => advance(10);
    $('[data-a=reset]').onclick = () => { stop(); i0.value = 0; i1.value = 1; cc.checked = false; reset(); render(); };
    i0.oninput = i1.oninput = render;
    cc.onchange = render;
    reset(); render();
    return { redraw() {}, onSlide() { stop(); }, destroy() { stop(); } };
  };
})();
