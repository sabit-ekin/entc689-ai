/* Chapter 7 simulations (section 7.8, learning without sharing data).
   c7pvfed  Playground: federated averaging (FedAvg) of logistic regression over four clients whose labels are skewed (non-IID)
   c7pvdp   Playground: differential privacy, randomized response and the Laplace mechanism, 300 releases at a time
   c7pvsgd  Explainer: one step of differentially private SGD (DP-SGD): per-example gradients, clipping, averaging, noise
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   Pure logic lives in W.c7pvlib so it can be tested with node. The numbers quoted in Section 7.8 next to each
   widget come from these functions (the Python cells use NumPy's generator and give different, similar numbers). */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});

  /* ---------------- seeded random numbers ---------------- */
  function rng(seed) {
    let a = seed >>> 0;
    const u = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const n = () => { let p = 0; while (p === 0) p = u(); return Math.sqrt(-2 * Math.log(p)) * Math.cos(2 * Math.PI * u()); };
    return { u, n };
  }

  /* ---------------- federated averaging ---------------- */
  // Four clients (think: four hospitals) with different amounts of data. The task is the same everywhere:
  // class 1 points scatter around (0.8, 0.5), class 0 points around (-0.8, -0.5), unit spread.
  // Non-IID degree h skews the labels: client k keeps class 1 with probability 0.5 + 0.45 h POS[k].
  const SIZES = [90, 40, 120, 50];
  const POS = [1, -1, 1, -1];
  const MU = [[-0.8, -0.5], [0.8, 0.5]];
  function point(r, y) { return { x: [MU[y][0] + r.n(), MU[y][1] + r.n()], y }; }
  function fedData(h, seed = 3) {
    const r = rng(seed);
    return SIZES.map((n, k) => {
      const f1 = 0.5 + 0.45 * h * POS[k], pts = [];
      for (let i = 0; i < n; i++) pts.push(point(r, r.u() < f1 ? 1 : 0));
      return pts;
    });
  }
  // Test data: new points from the same four clients (three times as many), pooled. It is what the federation as a whole sees.
  function fedTest(h, seed = 99) { const out = []; [0, 1, 2].forEach(k => { fedData(h, seed + k).forEach(c => out.push(...c)); }); return out; }
  const sig = z => 1 / (1 + Math.exp(-z));
  const score = (w, x) => w[0] * x[0] + w[1] * x[1] + w[2];
  function grad(w, pts) {
    const g = [0, 0, 0];
    pts.forEach(p => { const e = sig(score(w, p.x)) - p.y; g[0] += e * p.x[0]; g[1] += e * p.x[1]; g[2] += e; });
    return g.map(v => v / pts.length);
  }
  // Local training: `steps` full-batch gradient steps on the client's own data, starting from the global model.
  function localGD(w, pts, steps, lr = 1) {
    w = w.slice();
    for (let s = 0; s < steps; s++) { const g = grad(w, pts); for (let j = 0; j < 3; j++) w[j] -= lr * g[j]; }
    return w;
  }
  // FedAvg weights: n_k / n (weighted) or 1/K (equal).
  function fedWeights(sizes, weighted) { const N = sizes.reduce((a, b) => a + b, 0); return sizes.map(n => weighted ? n / N : 1 / sizes.length); }
  function average(ws, lam) { return [0, 1, 2].map(j => ws.reduce((s, wk, k) => s + lam[k] * wk[j], 0)); }
  // One round: every client trains from the global model, the server averages.
  function fedRound(w, clients, steps, weighted = true, lr = 1) {
    const ws = clients.map(c => localGD(w, c, steps, lr));
    const lam = fedWeights(clients.map(c => c.length), weighted);
    return { w: average(ws, lam), ws };
  }
  function logLoss(w, pts) { let s = 0; pts.forEach(p => { const q = sig(score(w, p.x)); s -= p.y ? Math.log(q + 1e-12) : Math.log(1 - q + 1e-12); }); return s / pts.length; }
  function accuracy(w, pts) { let c = 0; pts.forEach(p => { c += ((score(w, p.x) > 0 ? 1 : 0) === p.y) ? 1 : 0; }); return c / pts.length; }
  // The centralized model: the same logistic regression trained on all clients' data pooled in one place.
  function central(clients) { return localGD([0, 0, 0], [].concat(...clients), 3000, 0.5); }
  // Client drift: the average distance of the client models from the new global model.
  function drift(ws, w, lam) { return ws.reduce((s, wk, k) => s + lam[k] * Math.hypot(wk[0] - w[0], wk[1] - w[1], wk[2] - w[2]), 0); }
  const STEPS = [1, 2, 5, 10, 20, 50, 100];

  /* ---------------- differential privacy: randomized response and Laplace ---------------- */
  // Randomized response with budget eps: answer truthfully with probability p = e^eps / (1 + e^eps), else lie.
  const rrP = eps => Math.exp(eps) / (1 + Math.exp(eps));
  // From the observed fraction of "yes" answers lam, the unbiased estimate of the true fraction.
  const rrEstimate = (lam, p) => (lam - (1 - p)) / (2 * p - 1);
  function rrSurvey(n, pi, eps, r) {
    const p = rrP(eps);
    let yes = 0;
    for (let i = 0; i < n; i++) { const truth = r.u() < pi; const honest = r.u() < p; if (truth === honest) yes++; }
    return rrEstimate(yes / n, p);
  }
  // Laplace noise with scale b, by the inverse of its cumulative distribution.
  function laplace(r, b) { let u = r.u() - 0.5; while (u === -0.5) u = r.u() - 0.5; return -b * Math.sign(u) * Math.log(1 - 2 * Math.abs(u)); }
  // Weekly overtime hours of n employees, each between 0 and 10 (the bound sets the sensitivity).
  function overtime(n, seed = 5) { const r = rng(seed), v = []; for (let i = 0; i < n; i++) v.push(Math.max(0, Math.min(10, 2.5 + 2 * r.n()))); return v; }
  const mean = v => v.reduce((a, b) => a + b, 0) / v.length;
  // Sensitivity of the mean of n values in [0, 10] when one person's value is replaced: 10 / n.
  const meanSens = n => 10 / n;
  function releases(kind, eps, n, seed, reps = 300) {
    const r = rng(seed), out = [];
    if (kind === 'rr') { for (let k = 0; k < reps; k++) out.push(rrSurvey(n, 0.3, eps, r)); return { truth: 0.3, out }; }
    const data = overtime(n), m = mean(data), b = meanSens(n) / eps;
    for (let k = 0; k < reps; k++) out.push(m + laplace(r, b));
    return { truth: m, out, b };
  }
  const sd = v => { const m = mean(v); return Math.sqrt(v.reduce((s, x) => s + (x - m) ** 2, 0) / (v.length - 1)); };

  /* ---------------- DP-SGD ---------------- */
  const norm = g => Math.hypot(...g);
  // Scale a per-example gradient down so its length is at most C.
  const clip = (g, C) => { const s = Math.min(1, C / (norm(g) || 1)); return g.map(v => v * s); };
  // The noisy average gradient of DP-SGD: (sum of clipped gradients + sigma C z) / B, with z standard normal.
  function dpAverage(G, C, sigma, z, B = G.length) {
    const s = G.map(g => clip(g, C)).reduce((a, g) => a.map((v, j) => v + g[j]), new Array(G[0].length).fill(0));
    return s.map((v, j) => (v + sigma * C * z[j]) / B);
  }
  // Six per-example gradients of one mini-batch; the last one comes from an unusual example.
  const BATCH = [[0.6, 0.3], [0.4, 0.5], [0.7, -0.1], [0.5, 0.2], [0.3, 0.4], [2.6, -1.9]];

  W.c7pvlib = { rng, SIZES, POS, fedData, fedTest, sig, grad, localGD, fedWeights, average, fedRound, logLoss, accuracy, central, drift, STEPS,
    rrP, rrEstimate, rrSurvey, laplace, overtime, mean, meanSens, releases, sd, norm, clip, dpAverage, BATCH };
  if (typeof document === 'undefined') return;

  /* ---------------- shared DOM helpers ---------------- */
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const reduced = () => (root.GD && root.GD.reducedMotion) ? root.GD.reducedMotion() : false;
  const fmt = (v, d = 2) => v.toFixed(d).replace('-', '−');
  const CCOL = ['--p-blue', '--p-orange', '--p-teal', '--p-purple'];

  if (!document.getElementById('c7pv-style')) {
    const st = document.createElement('style'); st.id = 'c7pv-style';
    st.textContent = `
.c7pv-svg { width: 100%; display: block; }
html.slides .c7pv-svg { max-height: 15em; }
html.slides .c7pv-svg.sm { max-height: 4.6em; }
.c7pv-svg text { font: 500 12.5px var(--ui); fill: var(--ink); }
.c7pv-svg text.sm { font-size: 11px; fill: var(--ink-2); }
.c7pv-svg text.b { font-weight: 700; }
.c7pv-svg .ax { stroke: var(--line); stroke-width: 1; fill: none; }
.c7pv-svg .guide { stroke: var(--ink-2); stroke-width: 1; stroke-dasharray: 3 3; fill: none; }
.c7pv-seg { display: inline-flex; flex-wrap: wrap; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; margin-bottom: .3em; }
.c7pv-seg button { font: 600 .8em var(--ui); padding: .36em .6em; border: 0; border-right: 1px solid var(--line); background: var(--surface); color: var(--ink); cursor: pointer; }
.c7pv-seg button:last-child { border-right: 0; }
.c7pv-seg button.on { background: var(--p-blue); color: var(--surface); }
.c7pv-msg { font: 400 .84em/1.45 var(--ui); color: var(--ink); background: var(--sunk); border-radius: 8px; padding: .45em .65em; height: 5.9em; overflow: auto; }
html.slides .c7pv-msg { height: 4.7em; font-size: .8em; }
.c7pv-msg.tall { height: 8.6em; }
html.slides .c7pv-msg.tall { height: 6.6em; }
.c7pv-msg b { color: var(--p-blue); }
.c7pv-leg { display: flex; flex-wrap: wrap; gap: .2em .8em; font: 600 .72em var(--ui); color: var(--ink-2); margin: .2em 0; }
.c7pv-leg i { display: inline-block; width: .8em; height: .8em; border-radius: 50%; margin-right: .3em; vertical-align: -.1em; }
.c7pv-pills { display: flex; flex-wrap: wrap; gap: .3em; margin: .1em 0 .4em; }
.c7pv-pills span { font: 700 .7em var(--ui); padding: .28em .6em; border-radius: 999px; border: 1.5px solid var(--line); color: var(--ink-2); }
.c7pv-pills span.done { border-color: var(--p-blue); color: var(--p-blue); }
.c7pv-pills span.on { background: var(--p-blue); border-color: var(--p-blue); color: var(--surface); }
.c7pv-pad { padding: .1em .8em .8em; }
.c7pv-row { display: flex; flex-wrap: wrap; gap: .4em .8em; align-items: center; font: 600 .8em var(--ui); color: var(--ink-2); }`;
    document.head.appendChild(st);
  }
  function slider(label, min, max, step, val) {
    const id = 'c7pv-' + (++uid);
    return { id, html: `<div class="r"><label for="${id}">${label}</label><output for="${id}">${val}</output></div><input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}">` };
  }
  const setOut = (inp, txt) => { inp.previousElementSibling.querySelector('output').textContent = txt; };

  /* ====================================================================
     c7pvfed: federated averaging with non-IID clients
     ==================================================================== */
  W.c7pvfed = function (el) {
    const L = W.c7pvlib, MAXR = 40;
    const sH = slider('Non-IID degree h', 0, 1, 0.1, 1), sE = slider('Local steps per round', 0, L.STEPS.length - 1, 1, 0);
    const cid = 'c7pv-' + (++uid);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Federated averaging')}</b><span class="mini">logistic regression, 4 clients, data never leaves a client</span></div>
      <div class="bench-b">
        <div>
          <svg class="c7pv-svg" data-v="map" viewBox="0 0 400 300" role="img" aria-label="The four clients' data points, the client models' boundaries and the global model's boundary"></svg>
          <div class="c7pv-leg">${L.SIZES.map((n, k) => `<span><i style="background:var(${CCOL[k]})"></i>client ${k + 1} (${n})</span>`).join('')}<span>● class 1 ○ class 0</span></div>
        </div>
        <div class="panel">
          <div class="ctl">${sH.html}</div><div class="ctl">${sE.html}</div>
          <label class="chk"><input type="checkbox" id="${cid}" checked> weight clients by data size</label>
          <div class="btns"><button class="btn" data-a="step">1 round</button><button class="btn primary" data-a="run">Run</button><button class="btn" data-a="reset">Reset</button></div>
          <svg class="c7pv-svg sm" data-v="acc" viewBox="0 0 300 96" role="img" aria-label="Test accuracy of the global model after each round, and of the centralized model"></svg>
          <div class="metrics"><div><span>Test accuracy</span><b data-o="acc"></b></div><div><span>Loss above central</span><b data-o="gap"></b></div><div><span>Client drift</span><b data-o="dr"></b></div></div>
          <div class="c7pv-msg" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), iH = el.querySelector('#' + sH.id), iE = el.querySelector('#' + sE.id), iW = el.querySelector('#' + cid);
    let D, TEST, cen, cenAcc, cenLoss, w, ws, hist, timer = 0;
    const X = v => 20 + (v + 3.5) / 7 * 360, Y = v => 150 - v * 360 / 7;
    function reset() {
      stop();
      D = L.fedData(+iH.value); TEST = L.fedTest(+iH.value); cen = L.central(D); cenAcc = L.accuracy(cen, TEST); cenLoss = L.logLoss(cen, [].concat(...D));
      w = [0, 0, 0]; ws = null; hist = [];
      render();
    }
    function line(wv, style) {
      // boundary w0 x + w1 y + w2 = 0, clipped to the box [-3.5, 3.5]^2
      const P = [];
      if (Math.abs(wv[1]) > 1e-9) [-3.5, 3.5].forEach(x => { const y = -(wv[0] * x + wv[2]) / wv[1]; if (y >= -3.5 && y <= 3.5) P.push([x, y]); });
      if (Math.abs(wv[0]) > 1e-9) [-3.5, 3.5].forEach(y => { const x = -(wv[1] * y + wv[2]) / wv[0]; if (x > -3.5 && x < 3.5) P.push([x, y]); });
      if (P.length < 2) return '';
      return `<line x1="${X(P[0][0]).toFixed(1)}" y1="${Y(P[0][1]).toFixed(1)}" x2="${X(P[1][0]).toFixed(1)}" y2="${Y(P[1][1]).toFixed(1)}" style="${style}"/>`;
    }
    function render() {
      const h = +iH.value, E = L.STEPS[+iE.value];
      setOut(iH, h.toFixed(1)); setOut(iE, E);
      let s = `<rect x="20" y="0" width="360" height="300" style="fill:none;stroke:var(--line)"/>`;
      D.forEach((c, k) => c.forEach(p => {
        const cx = X(Math.max(-3.4, Math.min(3.4, p.x[0]))).toFixed(1), cy = Y(Math.max(-3.4, Math.min(3.4, p.x[1]))).toFixed(1);
        s += p.y ? `<circle cx="${cx}" cy="${cy}" r="3" style="fill:var(${CCOL[k]});opacity:.7"/>` : `<circle cx="${cx}" cy="${cy}" r="2.6" style="fill:none;stroke:var(${CCOL[k]});stroke-width:1.3;opacity:.8"/>`;
      }));
      s += line(cen, 'stroke:var(--ink-2);stroke-width:1.5;stroke-dasharray:2 3');
      if (ws) ws.forEach((wk, k) => { s += line(wk, `stroke:var(${CCOL[k]});stroke-width:2;stroke-dasharray:7 4`); });
      if (hist.length) s += line(w, 'stroke:var(--ink);stroke-width:3.2');
      s += `<text class="sm" x="26" y="16">thick: global model · dashed: client models · dotted: centralized</text>`;
      $('[data-v=map]').innerHTML = s;
      // accuracy over rounds
      const ax = r => 34 + r / MAXR * 258, ay = a => 84 - (a - 0.5) / 0.4 * 74;
      let a = `<line class="ax" x1="34" y1="84" x2="292" y2="84"/><line class="ax" x1="34" y1="8" x2="34" y2="84"/>` +
        `<text class="sm" x="30" y="${ay(0.9) + 4}" text-anchor="end">0.9</text><text class="sm" x="30" y="${ay(0.5) + 4}" text-anchor="end">0.5</text>` +
        `<text class="sm" x="292" y="95" text-anchor="end">round ${MAXR}</text>` +
        `<line x1="34" x2="292" y1="${ay(cenAcc).toFixed(1)}" y2="${ay(cenAcc).toFixed(1)}" style="stroke:var(--ink-2);stroke-dasharray:2 3"/>`;
      if (hist.length) a += `<polyline points="${hist.map((v, i) => ax(i + 1).toFixed(1) + ',' + ay(Math.max(0.5, v.acc)).toFixed(1)).join(' ')}" style="fill:none;stroke:var(--p-blue);stroke-width:2.2"/>`;
      $('[data-v=acc]').innerHTML = a + `<text class="sm" x="40" y="16">test accuracy; dotted: centralized ${fmt(cenAcc, 3)}</text>`;
      const last = hist[hist.length - 1];
      $('[data-o=acc]').textContent = last ? fmt(last.acc, 3) : '–';
      $('[data-o=gap]').textContent = last ? fmt(Math.max(0, last.gap), 3) : '–';
      $('[data-o=dr]').textContent = last ? fmt(last.dr, 2) : '–';
      let msg;
      if (!last) msg = `Each round every client starts from the global model, takes <b>${E}</b> gradient step${E > 1 ? 's' : ''} on its own data and sends back its weights; the server averages them. Press <b>Run</b>.`;
      else {
        const worst = Math.min(...ws.map(wk => L.accuracy(wk, TEST)));
        msg = `Round ${hist.length}: the global model scores <b>${fmt(last.acc, 3)}</b> on new data from the clients (centralized: ${fmt(cenAcc, 3)}). The weakest client model alone scores ${fmt(worst, 3)}. ` +
          (last.dr > 0.6 ? 'The dashed client models disagree a lot: each one chases its own skewed labels (client drift), so the average is pulled away from the centralized answer and its training loss rises above it.'
            : last.dr > 0.2 ? 'The client models drift apart a little between averages.'
              : 'The client models barely move away from the global one: averaging them is close to training on the pooled data.');
      }
      $('.c7pv-msg').innerHTML = msg;
    }
    function step() {
      if (hist.length >= MAXR) return false;
      const r = L.fedRound(w, D, L.STEPS[+iE.value], iW.checked);
      w = r.w; ws = r.ws;
      hist.push({ acc: L.accuracy(w, TEST), gap: L.logLoss(w, [].concat(...D)) - cenLoss, dr: L.drift(ws, w, L.fedWeights(L.SIZES, iW.checked)) });
      return true;
    }
    function stop() { clearInterval(timer); timer = 0; const b = $('[data-a=run]'); if (b) b.textContent = 'Run'; }
    function run() {
      if (timer) { stop(); return; }
      if (hist.length >= MAXR) { w = [0, 0, 0]; ws = null; hist = []; }
      if (reduced()) { while (step()); render(); return; }
      $('[data-a=run]').textContent = 'Pause';
      timer = setInterval(() => { if (!el.offsetParent || !step()) { stop(); render(); return; } render(); }, 160);
    }
    [iH, iE].forEach(i => { i.oninput = reset; });
    iW.onchange = reset;
    $('[data-a=step]').onclick = () => { stop(); step(); render(); };
    $('[data-a=run]').onclick = run;
    $('[data-a=reset]').onclick = reset;
    reset();
    return { redraw() {}, onSlide() {}, destroy() { stop(); } };
  };

  /* ====================================================================
     c7pvdp: randomized response and the Laplace mechanism
     ==================================================================== */
  W.c7pvdp = function (el) {
    const L = W.c7pvlib;
    const NS = [100, 200, 500, 1000, 2000, 5000];
    const sEps = slider('Privacy budget ε', 0.1, 3, 0.1, 1.1), sN = slider('People n', 0, NS.length - 1, 1, 3);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Differential privacy')}</b><span class="mini">300 independent private releases of the same statistic</span></div>
      <div class="bench-b">
        <svg class="c7pv-svg" viewBox="0 0 440 280" role="img" aria-label="Histogram of 300 private releases around the true value"></svg>
        <div class="panel">
          <div class="c7pv-seg" role="group" aria-label="Mechanism"><button type="button" data-m="rr">Randomized response</button><button type="button" data-m="lap">Laplace mean</button></div>
          <div class="ctl">${sEps.html}</div><div class="ctl">${sN.html}</div>
          <div class="btns"><button class="btn" data-a="new">New releases</button></div>
          <div class="metrics"><div><span data-o="l1"></span><b data-o="v1"></b></div><div><span>Spread (sd)</span><b data-o="sd"></b></div><div><span>Odds bound e<sup>ε</sup></span><b data-o="ee"></b></div></div>
          <div class="c7pv-msg" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), iE = el.querySelector('#' + sEps.id), iN = el.querySelector('#' + sN.id);
    let mode = 'rr', seed = 1;
    function render() {
      const eps = +iE.value, n = NS[+iN.value];
      setOut(iE, eps.toFixed(1)); setOut(iN, n);
      el.querySelectorAll('[data-m]').forEach(b => b.classList.toggle('on', b.dataset.m === mode));
      const R = L.releases(mode, eps, n, seed + (mode === 'rr' ? 0 : 1000));
      const lo = mode === 'rr' ? -0.2 : R.truth - 1, hi = mode === 'rr' ? 0.8 : R.truth + 1, NB = 40;
      const bins = new Array(NB).fill(0); let off = 0;
      R.out.forEach(v => { const b = Math.floor((v - lo) / (hi - lo) * NB); if (b < 0 || b >= NB) off++; else bins[b]++; });
      const X = v => 30 + (v - lo) / (hi - lo) * 390, bw = 390 / NB, top = Math.max(30, ...bins);
      let s = `<line class="ax" x1="30" y1="240" x2="420" y2="240"/>`;
      bins.forEach((c, b) => { if (c) s += `<rect x="${(30 + b * bw + 0.5).toFixed(1)}" y="${(240 - c / top * 200).toFixed(1)}" width="${(bw - 1).toFixed(1)}" height="${(c / top * 200).toFixed(1)}" style="fill:var(--p-teal-soft);stroke:var(--p-teal)"/>`; });
      const ticks = mode === 'rr' ? [-0.2, 0, 0.2, 0.4, 0.6, 0.8] : [-1, -0.5, 0, 0.5, 1].map(t => R.truth + t);
      ticks.forEach(t => { s += `<text class="sm" x="${X(t).toFixed(1)}" y="256" text-anchor="middle">${fmt(t, mode === 'rr' ? 1 : 2)}</text>`; });
      s += `<line x1="${X(R.truth).toFixed(1)}" y1="26" x2="${X(R.truth).toFixed(1)}" y2="240" style="stroke:var(--p-rose);stroke-width:2.4"/>` +
        `<text class="b" x="${X(R.truth) + 6}" y="38" style="fill:var(--p-rose)">true ${mode === 'rr' ? 'fraction' : 'mean'} ${fmt(R.truth, 2)}</text>` +
        `<text class="sm" x="225" y="274" text-anchor="middle">${mode === 'rr' ? 'estimated fraction who answer yes truthfully' : 'released mean overtime (hours per week)'}</text>` +
        (off ? `<text class="sm" x="414" y="20" text-anchor="end">${off} of 300 fell off the chart</text>` : '');
      $('svg').innerHTML = s;
      const spread = L.sd(R.out);
      $('[data-o=sd]').textContent = fmt(spread, 3);
      $('[data-o=ee]').textContent = fmt(Math.exp(eps), 2);
      if (mode === 'rr') {
        const p = L.rrP(eps);
        $('[data-o=l1]').textContent = 'P(truthful)'; $('[data-o=v1]').textContent = fmt(p, 3);
        $('.c7pv-msg').innerHTML = `Each of ${n} people tells the truth with probability <b>${fmt(p, 3)}</b> and lies otherwise, so no single "yes" proves anything. The analyst undoes the noise on average: estimate = (fraction of yes − ${fmt(1 - p, 3)}) / ${fmt(2 * p - 1, 3)}. ` +
          (eps < 0.5 ? 'With so small a budget the answers are almost coin flips and the estimates scatter widely.' : 'More people or a larger ε narrows the spread.');
      } else {
        const b = L.meanSens(n) / eps;
        $('[data-o=l1]').textContent = 'Laplace scale b'; $('[data-o=v1]').textContent = fmt(b, 3);
        $('.c7pv-msg').innerHTML = `Each of ${n} values lies in [0, 10] hours, so replacing one person moves the mean by at most the sensitivity Δ = 10/${n} = ${fmt(L.meanSens(n), 3)}. Laplace noise of scale <b>b = Δ/ε = ${fmt(b, 3)}</b> is added to each release. Halve ε and the spread doubles; double n and it halves.`;
      }
    }
    el.querySelectorAll('[data-m]').forEach(b => b.onclick = () => { mode = b.dataset.m; render(); });
    [iE, iN].forEach(i => { i.oninput = render; });
    $('[data-a=new]').onclick = () => { seed++; render(); };
    render();
    return { redraw() {}, onSlide() {}, destroy() {} };
  };

  /* ====================================================================
     c7pvsgd: one DP-SGD step
     ==================================================================== */
  W.c7pvsgd = function (el) {
    const L = W.c7pvlib, G = L.BATCH, C = 1, B = G.length, SIG = [0.5, 1, 2];
    const r = L.rng(21), Z = []; for (let i = 0; i < 80; i++) Z.push([r.n(), r.n()]);
    const raw = G.reduce((a, g) => [a[0] + g[0] / B, a[1] + g[1] / B], [0, 0]);
    const cl = G.map(g => L.clip(g, C));
    const avgC = L.dpAverage(G, C, 0, [0, 0]);
    const avgN = L.dpAverage(G.slice(0, 5), C, 0, [0, 0], B);      // the same batch without the unusual example
    const STEPS = [
      { t: '1 Gradients', cap: () => `<b>One gradient per example.</b> Six examples, six gradient vectors. The last one comes from an unusual example: its length is ${fmt(L.norm(G[5]), 2)}, so it dominates the plain average (black arrow, (${fmt(raw[0])}, ${fmt(raw[1])})). Plain SGD lets one person steer the step.` },
      { t: '2 Clip', cap: () => `<b>Clip each gradient to length C = ${C}.</b> Gradients inside the circle stay as they are; longer ones are scaled down onto it. Now no single example can contribute more than C, whatever its data.` },
      { t: '3 Average', cap: () => `<b>Average the clipped gradients.</b> The average is (${fmt(avgC[0])}, ${fmt(avgC[1])}). The unusual example still counts, but only as much as a gradient of length C can.` },
      { t: '4 Add noise', cap: s => `<b>Add Gaussian noise</b> with standard deviation σC to the sum, that is σC/B = ${fmt(s * C / B, 3)} per coordinate on the average. The cloud shows 80 possible noisy results; the update uses one of them.` },
      { t: '5 Remove one', cap: s => `<b>Remove the unusual example</b> (orange). Its cloud is centered at (${fmt(avgN[0])}, ${fmt(avgN[1])}), at most C/B = ${fmt(C / B, 3)} away. With σ = ${s} the two clouds overlap ${s >= 1 ? 'heavily: from one noisy step you can hardly tell whether that person was in the batch. That is the privacy.' : 'only partly: a careful observer could often tell. Less noise, less privacy.'}` }
    ];
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'One DP-SGD step')}</b><span class="mini">batch of B = ${B}, clipping norm C = ${C}</span></div>
      <div class="bench-b">
        <svg class="c7pv-svg" viewBox="0 0 400 290" role="img" aria-label="Per-example gradient arrows in the plane, the clipping circle and the noisy average"></svg>
        <div class="panel">
          <div class="c7pv-row">noise multiplier σ <div class="c7pv-seg" role="group" aria-label="Noise multiplier">${SIG.map(s => `<button type="button" data-s="${s}">${s}</button>`).join('')}</div></div>
          <div class="c7pv-pills">${STEPS.map((s, i) => `<span data-p="${i}">${s.t}</span>`).join('')}</div>
          <div class="c7pv-msg tall" aria-live="polite"></div>
          <div class="btns" style="margin-top:.5em"><button class="btn" data-a="back">Back</button><button class="btn" data-a="next">Next</button><button class="btn primary" data-a="play">Play</button></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s);
    let step = 0, sigma = 1, timer = 0;
    const X = v => 120 + v * 90, Y = v => 110 - v * 90;
    const arrow = (a, b, style, head = true) => {
      const x1 = X(a[0]), y1 = Y(a[1]), x2 = X(b[0]), y2 = Y(b[1]), ang = Math.atan2(y2 - y1, x2 - x1), len = Math.hypot(x2 - x1, y2 - y1), hl = Math.min(9, len * 0.4);
      const hp = head && len > 2 ? `<path d="M${x2.toFixed(1)},${y2.toFixed(1)} L${(x2 - hl * Math.cos(ang - 0.4)).toFixed(1)},${(y2 - hl * Math.sin(ang - 0.4)).toFixed(1)} L${(x2 - hl * Math.cos(ang + 0.4)).toFixed(1)},${(y2 - hl * Math.sin(ang + 0.4)).toFixed(1)} Z" style="${style.replace(/stroke:/, 'fill:')}"/>` : '';
      return `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" style="${style};fill:none"/>` + hp;
    };
    function render() {
      el.querySelector('.c7pv-seg').querySelectorAll('[data-s]').forEach(b => b.classList.toggle('on', +b.dataset.s === sigma));
      let s = `<line class="ax" x1="${X(-1.2)}" y1="${Y(0)}" x2="${X(3.0)}" y2="${Y(0)}"/><line class="ax" x1="${X(0)}" y1="${Y(1.1)}" x2="${X(0)}" y2="${Y(-1.95)}"/>`;
      if (step >= 1) s += `<circle cx="${X(0)}" cy="${Y(0)}" r="${90 * C}" style="fill:var(--p-teal-soft);fill-opacity:.5;stroke:var(--p-teal);stroke-width:1.6;stroke-dasharray:5 3"/><text class="sm" x="${X(0) + 66}" y="${Y(0) - 70}" style="fill:var(--p-teal)">C = ${C}</text>`;
      G.forEach((g, i) => {
        const col = i === 5 ? '--p-orange' : '--p-blue';
        if (step === 0) s += arrow([0, 0], g, `stroke:var(${col});stroke-width:2`);
        else {
          s += arrow([0, 0], g, `stroke:var(${col});stroke-width:1.2;opacity:.25`, false);
          s += arrow([0, 0], cl[i], `stroke:var(${col});stroke-width:${step >= 2 ? 1.4 : 2};opacity:${step >= 2 ? 0.55 : 1}`);
        }
      });
      if (step === 0) s += arrow([0, 0], raw, 'stroke:var(--ink);stroke-width:3');
      if (step >= 2) s += arrow([0, 0], avgC, 'stroke:var(--ink);stroke-width:3');
      if (step >= 3) {
        const sc = sigma * C / B;
        Z.forEach(z => { s += `<circle cx="${X(avgC[0] + sc * z[0]).toFixed(1)}" cy="${Y(avgC[1] + sc * z[1]).toFixed(1)}" r="2.4" style="fill:var(--p-purple);opacity:.45"/>`; });
        if (step >= 4) Z.forEach(z => { s += `<circle cx="${X(avgN[0] + sc * z[0]).toFixed(1)}" cy="${Y(avgN[1] + sc * z[1]).toFixed(1)}" r="2.4" style="fill:var(--p-orange);opacity:.45"/>`; });
        s += `<text class="sm" x="${X(1.25)}" y="${Y(-1.6)}">purple: noisy average, full batch</text>` + (step >= 4 ? `<text class="sm" x="${X(1.25)}" y="${Y(-1.78)}">orange: without the unusual example</text>` : '');
      }
      s += `<text class="sm" x="${X(-1.15)}" y="${Y(-1.85)}">gradient space (2 weights)</text>`;
      $('svg').innerHTML = s;
      $('.c7pv-msg').innerHTML = STEPS[step].cap(sigma);
      el.querySelectorAll('[data-p]').forEach((p, i) => { p.classList.toggle('on', i === step); p.classList.toggle('done', i < step); });
      $('[data-a=back]').disabled = step === 0; $('[data-a=next]').disabled = step === STEPS.length - 1;
    }
    function stop() { clearInterval(timer); timer = 0; $('[data-a=play]').textContent = 'Play'; }
    function play() {
      if (timer) { stop(); return; }
      if (reduced()) { step = STEPS.length - 1; render(); return; }
      step = step >= STEPS.length - 1 ? 0 : step + 1; render(); $('[data-a=play]').textContent = 'Pause';
      timer = setInterval(() => { if (!el.offsetParent || step >= STEPS.length - 1) { stop(); return; } step++; render(); if (step >= STEPS.length - 1) stop(); }, 2600);
    }
    el.querySelectorAll('[data-s]').forEach(b => b.onclick = () => { sigma = +b.dataset.s; render(); });
    $('[data-a=back]').onclick = () => { stop(); step = Math.max(0, step - 1); render(); };
    $('[data-a=next]').onclick = () => { stop(); step = Math.min(STEPS.length - 1, step + 1); render(); };
    $('[data-a=play]').onclick = play;
    render();
    return { redraw() {}, onSlide() {}, destroy() { stop(); } };
  };
})();
