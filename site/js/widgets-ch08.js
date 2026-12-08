/* Chapter 8 simulations (section 8.3, uncertainty and calibration).
   c8calts  Playground: reliability diagram, expected calibration error (ECE) and log loss of a simulated
            five-class classifier; slide the temperature T or fit it on a validation set
   c8calcp  Playground: split conformal prediction intervals for a regression model; choose alpha, the size of
            the calibration set and the score, and watch the coverage
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   Pure logic lives in W.c8callib so it can be tested with node. */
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

  /* ---------------- a simulated classifier ---------------- */
  // Five classes. Each input gets five logits z (standard normal) and one of them gets a bump of 2 to 12.
  // The true label is drawn from softmax(z / Tstar). With Tstar = 2 the model's own softmax(z) is too sharp
  // (overconfident); with Tstar = 0.6 it is too flat (underconfident). One temperature fixes it by construction;
  // real networks are not this clean.
  const K = 5;
  function softmaxT(z, T) {
    let mx = -Infinity; for (let k = 0; k < z.length; k++) mx = Math.max(mx, z[k] / T);
    const e = z.map(v => Math.exp(v / T - mx)), s = e.reduce((a, b) => a + b, 0);
    return e.map(v => v / s);
  }
  function makeLogits(n, seed, Tstar) {
    const r = rng(seed), Z = [], Y = [];
    for (let i = 0; i < n; i++) {
      const z = []; for (let k = 0; k < K; k++) z.push(r.n());
      const c = Math.floor(r.u() * K); z[c] += 2 + 10 * r.u();
      const p = softmaxT(z, Tstar); let u = r.u(), y = 0, cum = p[0];
      while (u > cum && y < K - 1) { y++; cum += p[y]; }
      Z.push(z); Y.push(y);
    }
    return { Z, Y };
  }
  // Confidence calibration (pooled over predicted classes): confidence = the largest probability, correct = the arg max is the label.
  // M equal-width bins on [0, 1]; a confidence c goes to bin floor(c M) (the top bin includes 1).
  function evaluate(D, T, M = 10) {
    const n = D.Y.length, bins = Array.from({ length: M }, () => ({ n: 0, acc: 0, conf: 0 }));
    let acc = 0, conf = 0, nll = 0;
    for (let i = 0; i < n; i++) {
      const p = softmaxT(D.Z[i], T); let a = 0; for (let k = 1; k < K; k++) if (p[k] > p[a]) a = k;
      const c = p[a], ok = a === D.Y[i] ? 1 : 0, b = Math.min(M - 1, Math.floor(c * M));
      bins[b].n++; bins[b].acc += ok; bins[b].conf += c; acc += ok; conf += c;
      nll -= Math.log(Math.max(1e-12, p[D.Y[i]]));
    }
    let ece = 0;
    bins.forEach(b => { if (b.n) { b.acc /= b.n; b.conf /= b.n; ece += b.n / n * Math.abs(b.acc - b.conf); } });
    return { acc: acc / n, conf: conf / n, ece, nll: nll / n, bins };
  }
  // Temperature scaling: the T that minimizes the log loss (negative log-likelihood) on validation data,
  // found on a grid from 0.25 to 5: first in steps of 0.1, then in steps of 0.01 around the best coarse value
  // (the log loss has a single minimum in T, so the two-stage search finds the same grid point as a full one).
  function fitT(D) {
    let best = 1, bv = Infinity;
    const tryT = T => { const v = evaluate(D, T, 1).nll; if (v < bv) { bv = v; best = T; } };
    for (let t = 25; t <= 500; t += 10) tryT(t / 100);
    const c = Math.round(best * 100);
    for (let t = Math.max(25, c - 10); t <= Math.min(500, c + 10); t++) tryT(t / 100);
    return best;
  }

  /* ---------------- split conformal regression ---------------- */
  // x uniform on [0, 10]; y = 3 + 2 sin(0.6 x) + 0.3 x + noise whose standard deviation grows with x.
  const fTrue = x => 3 + 2 * Math.sin(0.6 * x) + 0.3 * x;
  const sdTrue = x => 0.15 + 0.12 * x;
  function makeReg(n, seed) {
    const r = rng(seed), X = [], Y = [];
    for (let i = 0; i < n; i++) { const x = 10 * r.u(); X.push(x); Y.push(fTrue(x) + sdTrue(x) * r.n()); }
    return { X, Y };
  }
  // least squares on the features 1, t, t^2, ..., t^deg with t = x / 5 - 1 (to keep the system well scaled)
  function polyFit(X, Y, deg) {
    const d = deg + 1, A = Array.from({ length: d }, () => new Array(d).fill(0)), b = new Array(d).fill(0);
    X.forEach((x, i) => { const t = x / 5 - 1, f = []; for (let j = 0; j < d; j++) f.push(Math.pow(t, j)); for (let j = 0; j < d; j++) { b[j] += f[j] * Y[i]; for (let k = 0; k < d; k++) A[j][k] += f[j] * f[k]; } });
    for (let c = 0; c < d; c++) {                      // Gaussian elimination with partial pivoting
      let p = c; for (let r = c + 1; r < d; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
      [A[c], A[p]] = [A[p], A[c]]; [b[c], b[p]] = [b[p], b[c]];
      for (let r = c + 1; r < d; r++) { const m = A[r][c] / A[c][c]; for (let k = c; k < d; k++) A[r][k] -= m * A[c][k]; b[r] -= m * b[c]; }
    }
    const w = new Array(d).fill(0);
    for (let r = d - 1; r >= 0; r--) { let s = b[r]; for (let k = r + 1; k < d; k++) s -= A[r][k] * w[k]; w[r] = s / A[r][r]; }
    return x => { const t = x / 5 - 1; let s = 0; for (let j = d - 1; j >= 0; j--) s = s * t + w[j]; return s; };
  }
  // The (n + 1)-corrected quantile: the ceil((n + 1)(1 - alpha))-th smallest score, or Infinity if that rank is above n.
  function conformalQuantile(scores, alpha) {
    const n = scores.length, k = Math.ceil((n + 1) * (1 - alpha) - 1e-9);
    if (k > n) return Infinity;
    return scores.slice().sort((a, b) => a - b)[Math.max(1, k) - 1];
  }
  // The trained model: a degree-5 polynomial fitted on 200 training points, and a scale model sigma(x) (a straight line fitted to
  // the absolute residuals on the same training points) for the "scaled" score.
  function trainModel(seed = 1) {
    const D = makeReg(200, seed), mu = polyFit(D.X, D.Y, 5);
    const res = D.X.map((x, i) => Math.abs(D.Y[i] - mu(x))), sl = polyFit(D.X, res, 1);
    return { mu, sig: x => Math.max(0.05, sl(x)) };
  }
  // One split-conformal run: calibrate on nCal fresh points, test on nTest fresh points.
  function conformalRun(model, alpha, nCal, mode, seed, nTest = 300) {
    const s = (x, y) => Math.abs(y - model.mu(x)) / (mode === 'scaled' ? model.sig(x) : 1);
    const C = makeReg(nCal, 1000 + seed), T = makeReg(nTest, 5000 + seed);
    const q = conformalQuantile(C.X.map((x, i) => s(x, C.Y[i])), alpha);
    let cov = 0, nl = 0, cl = 0, nr = 0, cr = 0, wsum = 0;
    const pts = T.X.map((x, i) => {
      const half = q * (mode === 'scaled' ? model.sig(x) : 1), ok = Math.abs(T.Y[i] - model.mu(x)) <= half;
      cov += ok; wsum += 2 * half;
      if (x < 5) { nl++; cl += ok; } else { nr++; cr += ok; }
      return { x, y: T.Y[i], ok };
    });
    return { q, cov: cov / nTest, covL: cl / nl, covR: cr / nr, width: wsum / nTest, pts };
  }
  function meanCoverage(model, alpha, nCal, mode, draws = 100) {
    let s = 0; for (let d = 0; d < draws; d++) s += conformalRun(model, alpha, nCal, mode, 7919 * (d + 1), 100).cov;
    return s / draws;
  }

  W.c8callib = { rng, K, softmaxT, makeLogits, evaluate, fitT, fTrue, sdTrue, makeReg, polyFit, conformalQuantile, trainModel, conformalRun, meanCoverage };
  if (typeof document === 'undefined') return;

  /* ---------------- shared DOM helpers ---------------- */
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const pct = v => (100 * v).toFixed(1) + '%';
  if (!document.getElementById('c8cal-style')) {
    const st = document.createElement('style'); st.id = 'c8cal-style';
    st.textContent = `
.c8cal-svg { width: 100%; display: block; }
html.slides .c8cal-svg { max-height: 15em; }
.c8cal-svg text { font: 500 12.5px var(--ui); fill: var(--ink); }
.c8cal-svg text.sm { font-size: 11px; fill: var(--ink-2); }
.c8cal-svg text.b { font-weight: 700; }
.c8cal-svg .ax { stroke: var(--line); stroke-width: 1; fill: none; }
.c8cal-svg .diag { stroke: var(--ink-2); stroke-width: 1.4; stroke-dasharray: 5 4; fill: none; }
.c8cal-svg .bar { fill: var(--p-blue-soft); stroke: var(--p-blue); stroke-width: 1.4; }
.c8cal-svg .gapo { fill: var(--p-rose-soft); stroke: var(--p-rose); stroke-width: 1.2; stroke-dasharray: 3 2; }
.c8cal-svg .gapu { fill: var(--p-gold-soft); stroke: var(--p-gold); stroke-width: 1.2; stroke-dasharray: 3 2; }
.c8cal-svg .cnt { fill: var(--p-slate-soft); stroke: var(--p-slate); stroke-width: 1; }
.c8cal-svg .band { fill: var(--p-blue-soft); stroke: var(--p-blue); stroke-width: 1; opacity: .85; }
.c8cal-svg .mu { fill: none; stroke: var(--ink); stroke-width: 2.2; }
.c8cal-seg { display: inline-flex; flex-wrap: wrap; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; margin-bottom: .3em; }
.c8cal-seg button { font: 600 .8em var(--ui); padding: .36em .6em; border: 0; border-right: 1px solid var(--line); background: var(--surface); color: var(--ink); cursor: pointer; }
.c8cal-seg button:last-child { border-right: 0; }
.c8cal-seg button.on { background: var(--p-blue); color: var(--surface); }
.c8cal-msg { font: 400 .84em/1.45 var(--ui); color: var(--ink); background: var(--sunk); border-radius: 8px; padding: .45em .65em; height: 6.4em; overflow: auto; }
html.slides .c8cal-msg { height: 4.7em; font-size: .8em; }
.c8cal-msg b { color: var(--p-blue); }
.c8cal-sub { font: 600 .76em/1.4 var(--ui); color: var(--ink-2); margin: .1em 0 .3em; height: 2.8em; }
.c8cal-sub span { display: block; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }`;
    document.head.appendChild(st);
  }
  function slider(label, min, max, step, val) {
    const id = 'c8cal-' + (++uid);
    return { id, html: `<div class="r"><label for="${id}">${label}</label><output for="${id}">${val}</output></div><input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}">` };
  }

  /* ====================================================================
     c8calts: reliability diagram + temperature scaling
     ==================================================================== */
  W.c8calts = function (el) {
    const L = W.c8callib;
    const SC = {
      over: { name: 'Overconfident net', Tstar: 2 },
      under: { name: 'Underconfident model', Tstar: 0.6 }
    };
    const data = {};
    const get = k => {                                   // build each scenario when it is first shown
      if (!data[k]) { data[k] = { val: L.makeLogits(2000, 11, SC[k].Tstar), test: L.makeLogits(2000, 12, SC[k].Tstar) }; data[k].Tfit = L.fitT(data[k].val); }
      return data[k];
    };
    const sT = slider('Temperature T', 0.25, 4, 0.01, 1), sM = slider('Bins M', 5, 20, 1, 10);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Reliability diagram and temperature scaling')}</b><span class="mini">simulated 5-class classifier · 2,000 validation and 2,000 test inputs</span></div>
      <div class="bench-b">
        <svg class="c8cal-svg" viewBox="0 0 440 342" role="img" aria-label="Reliability diagram of the test set: accuracy in each confidence bin against the diagonal of perfect calibration, with the number of inputs per bin below"></svg>
        <div class="panel">
          <div class="c8cal-seg" role="group" aria-label="Model">${Object.keys(SC).map(k => `<button type="button" data-m="${k}">${SC[k].name}</button>`).join('')}</div>
          <div class="ctl">${sT.html}</div><div class="ctl">${sM.html}</div>
          <div class="btns"><button class="btn primary" data-a="fit">Fit T on validation</button><button class="btn" data-a="one">T = 1</button></div>
          <div class="metrics"><div><span>Accuracy</span><b data-o="acc"></b></div><div><span>ECE</span><b data-o="ece"></b></div><div><span>Log loss</span><b data-o="nll"></b></div></div>
          <div class="c8cal-msg" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), iT = el.querySelector('#' + sT.id), iM = el.querySelector('#' + sM.id);
    let mk = 'over';
    const X0 = 50, X1 = 420, Y0 = 220, Y1 = 14, sx = v => X0 + v * (X1 - X0), sy = v => Y0 - v * (Y0 - Y1);
    function render() {
      const T = +iT.value, M = +iM.value, D = get(mk), r = L.evaluate(D.test, T, M);
      iT.previousElementSibling.querySelector('output').textContent = T.toFixed(2);
      iM.previousElementSibling.querySelector('output').textContent = M;
      el.querySelectorAll('[data-m]').forEach(b => b.classList.toggle('on', b.dataset.m === mk));
      const w = (X1 - X0) / M, maxN = Math.max(...r.bins.map(b => b.n));
      let g = `<line class="ax" x1="${X0}" y1="${Y0}" x2="${X1}" y2="${Y0}"/><line class="ax" x1="${X0}" y1="${Y0}" x2="${X0}" y2="${Y1}"/>`;
      [0, 0.2, 0.4, 0.6, 0.8, 1].forEach(t => { g += `<text class="sm" x="${sx(t)}" y="${Y0 + 14}" text-anchor="middle">${t}</text><text class="sm" x="${X0 - 6}" y="${sy(t) + 4}" text-anchor="end">${t}</text>`; });
      r.bins.forEach((b, k) => {
        if (!b.n) return;
        const x = X0 + k * w + 1, top = sy(b.acc), mid = sy(b.conf);
        g += `<rect class="bar" x="${x.toFixed(1)}" y="${top.toFixed(1)}" width="${(w - 2).toFixed(1)}" height="${(Y0 - top).toFixed(1)}"/>`;
        if (Math.abs(top - mid) > 0.5) g += `<rect class="${b.acc < b.conf ? 'gapo' : 'gapu'}" x="${x.toFixed(1)}" y="${Math.min(top, mid).toFixed(1)}" width="${(w - 2).toFixed(1)}" height="${Math.abs(top - mid).toFixed(1)}"/>`;
        const h = 44 * Math.sqrt(b.n / maxN);
        g += `<rect class="cnt" x="${x.toFixed(1)}" y="${(300 - h).toFixed(1)}" width="${(w - 2).toFixed(1)}" height="${h.toFixed(1)}"/>`;
      });
      g += `<line class="diag" x1="${sx(0)}" y1="${sy(0)}" x2="${sx(1)}" y2="${sy(1)}"/>`;
      g += `<text class="sm" x="${(X0 + X1) / 2}" y="${Y0 + 28}" text-anchor="middle">confidence (largest probability)</text>`;
      g += `<text class="sm" x="14" y="${(Y0 + Y1) / 2}" transform="rotate(-90 14 ${(Y0 + Y1) / 2})" text-anchor="middle">accuracy in the bin</text>`;
      g += `<text class="sm" x="${X0 - 6}" y="298" text-anchor="end">count</text><line class="ax" x1="${X0}" y1="300" x2="${X1}" y2="300"/>`;
      g += `<rect class="bar" x="${X0}" y="322" width="12" height="12"/><text x="${X0 + 17}" y="333">accuracy</text>` +
        `<rect class="gapo" x="${X0 + 92}" y="322" width="12" height="12"/><text x="${X0 + 109}" y="333">overconfident gap</text>` +
        `<rect class="gapu" x="${X0 + 232}" y="322" width="12" height="12"/><text x="${X0 + 249}" y="333">underconfident</text>`;
      svg.innerHTML = g;
      $('[data-o=acc]').textContent = pct(r.acc); $('[data-o=ece]').textContent = r.ece.toFixed(3); $('[data-o=nll]').textContent = r.nll.toFixed(3);
      const gap = r.conf - r.acc;
      let msg = `Average confidence <b>${pct(r.conf)}</b>, accuracy <b>${pct(r.acc)}</b>. `;
      if (Math.abs(T - D.Tfit) < 0.005) msg += `T = ${D.Tfit.toFixed(2)} was fitted on the validation set (lowest log loss there), and the test diagram follows the diagonal. Accuracy has not changed: dividing logits by T never changes the largest one.`;
      else if (gap > 0.03) msg += `<b>Overconfident:</b> the bars sit below the diagonal, so the model claims more than it delivers. A larger T softens the probabilities.`;
      else if (gap < -0.03) msg += `<b>Underconfident:</b> the bars rise above the diagonal, so the model is right more often than it says. A smaller T sharpens the probabilities.`;
      else msg += `Close to calibrated: confidence and accuracy agree within a few points. Press Fit T to let the validation set choose.`;
      $('.c8cal-msg').innerHTML = msg;
    }
    el.querySelectorAll('[data-m]').forEach(b => b.onclick = () => { mk = b.dataset.m; iT.value = 1; render(); });
    $('[data-a=fit]').onclick = () => { iT.value = get(mk).Tfit; render(); };
    $('[data-a=one]').onclick = () => { iT.value = 1; render(); };
    iT.oninput = render; iM.oninput = render;
    render();
    return { redraw() {}, onSlide() {}, destroy() {} };
  };

  /* ====================================================================
     c8calcp: split conformal prediction intervals
     ==================================================================== */
  W.c8calcp = function (el) {
    const L = W.c8callib, model = L.trainModel(1);
    const sA = slider('Miss rate α', 0.02, 0.5, 0.01, 0.1), sN = slider('Calibration points n', 10, 400, 10, 100);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Split conformal prediction')}</b><span class="mini">degree-5 polynomial trained on 200 points · 300 new test points</span></div>
      <div class="bench-b">
        <svg class="c8cal-svg" viewBox="0 0 440 300" role="img" aria-label="Test points with the model's prediction and the conformal prediction band; points inside the band in teal, outside in rose"></svg>
        <div class="panel">
          <div class="c8cal-seg" role="group" aria-label="Score">${[['abs', 'Same width'], ['scaled', 'Scaled width']].map(m => `<button type="button" data-m="${m[0]}">${m[1]}</button>`).join('')}</div>
          <div class="ctl">${sA.html}</div><div class="ctl">${sN.html}</div>
          <div class="btns"><button class="btn primary" data-a="new">New data</button></div>
          <div class="metrics"><div><span>Coverage, this draw</span><b data-o="cov"></b></div><div><span>Mean of 100 draws</span><b data-o="mean"></b></div><div><span>Average width</span><b data-o="w"></b></div></div>
          <div class="c8cal-sub" data-o="sub"></div>
          <div class="c8cal-msg" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), iA = el.querySelector('#' + sA.id), iN = el.querySelector('#' + sN.id);
    let mode = 'abs', seed = 1;
    const X0 = 40, X1 = 430, Y0 = 270, Y1 = 10, ylo = -2, yhi = 12;
    const sx = v => X0 + v / 10 * (X1 - X0), sy = v => Y0 - (Math.max(ylo, Math.min(yhi, v)) - ylo) / (yhi - ylo) * (Y0 - Y1);
    function render() {
      const a = +iA.value, n = +iN.value;
      iA.previousElementSibling.querySelector('output').textContent = a.toFixed(2);
      iN.previousElementSibling.querySelector('output').textContent = n;
      el.querySelectorAll('[data-m]').forEach(b => b.classList.toggle('on', b.dataset.m === mode));
      const r = L.conformalRun(model, a, n, mode, seed), mean = L.meanCoverage(model, a, n, mode);
      const inf = !isFinite(r.q);
      let g = `<line class="ax" x1="${X0}" y1="${Y0}" x2="${X1}" y2="${Y0}"/><line class="ax" x1="${X0}" y1="${Y0}" x2="${X0}" y2="${Y1}"/>`;
      [0, 2, 4, 6, 8, 10].forEach(t => { g += `<text class="sm" x="${sx(t)}" y="${Y0 + 14}" text-anchor="middle">${t}</text>`; });
      [0, 4, 8, 12].forEach(t => { g += `<text class="sm" x="${X0 - 5}" y="${sy(t) + 4}" text-anchor="end">${t}</text>`; });
      const xs = []; for (let k = 0; k <= 100; k++) xs.push(k / 10);
      const half = x => inf ? 1e3 : r.q * (mode === 'scaled' ? model.sig(x) : 1);
      const up = xs.map(x => `${sx(x).toFixed(1)},${sy(model.mu(x) + half(x)).toFixed(1)}`), dn = xs.slice().reverse().map(x => `${sx(x).toFixed(1)},${sy(model.mu(x) - half(x)).toFixed(1)}`);
      g += `<polygon class="band" points="${up.concat(dn).join(' ')}"/>`;
      g += `<path class="mu" d="M${xs.map(x => `${sx(x).toFixed(1)},${sy(model.mu(x)).toFixed(1)}`).join(' L')}"/>`;
      r.pts.forEach(p => { g += `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="${p.ok ? 2.3 : 3}" style="fill:var(${p.ok ? '--p-teal' : '--p-rose'});opacity:${p.ok ? 0.55 : 0.95}"/>`; });
      g += `<line class="ax" x1="${sx(5)}" y1="${Y1}" x2="${sx(5)}" y2="${Y0}" style="stroke-dasharray:3 3"/>`;
      g += `<text class="sm" x="${(X0 + X1) / 2}" y="${Y0 + 27}" text-anchor="middle">x</text>`;
      g += `<text x="${X0 + 8}" y="${Y1 + 14}" class="b" style="fill:var(--p-teal)">inside</text><text x="${X0 + 62}" y="${Y1 + 14}" class="b" style="fill:var(--p-rose)">outside</text><text x="${X0 + 128}" y="${Y1 + 14}" class="b" style="fill:var(--p-blue)">conformal band</text>`;
      svg.innerHTML = g;
      $('[data-o=cov]').textContent = pct(r.cov); $('[data-o=mean]').textContent = pct(mean);
      $('[data-o=w]').textContent = inf ? '∞' : r.width.toFixed(2);
      $('[data-o=sub]').innerHTML = `<span>target 1 − α = ${pct(1 - a)} · k = ${Math.ceil((n + 1) * (1 - a) - 1e-9)} · q̂ = ${inf ? '∞' : r.q.toFixed(2)}</span><span>this draw: x &lt; 5 ${pct(r.covL)} · x ≥ 5 ${pct(r.covR)}</span>`;
      let msg;
      if (inf) msg = `<b>Too few calibration points.</b> The rank (n+1)(1−α) rounded up is larger than n, so no finite threshold can promise ${pct(1 - a)} coverage: the interval is the whole line. Raise α (allow more misses) or add calibration points.`;
      else if (mode === 'abs' && r.covR + 0.05 < r.covL) msg = `<b>Right on average, wrong by region.</b> The band has the same width everywhere, but the noise grows with x: points with x &lt; 5 are covered ${pct(r.covL)} of the time and points with x ≥ 5 only ${pct(r.covR)}. The guarantee is marginal. Try Scaled width.`;
      else if (mode === 'scaled') msg = `<b>Scaled score:</b> each residual is divided by the model's own estimate of the spread at x, so the band widens where the data are noisier. Coverage in the two halves (${pct(r.covL)} and ${pct(r.covR)}) is now much closer. The overall guarantee holds for any score.`;
      else msg = `The guarantee is about the average: over many draws, coverage is at least ${pct(1 - a)}. The mean of 100 draws (${pct(mean)}) is close to it; a single draw scatters around it. Press New data a few times.`;
      $('.c8cal-msg').innerHTML = msg;
    }
    el.querySelectorAll('[data-m]').forEach(b => b.onclick = () => { mode = b.dataset.m; render(); });
    $('[data-a=new]').onclick = () => { seed++; render(); };
    iA.oninput = render; iN.oninput = render;
    render();
    return { redraw() {}, onSlide() {}, destroy() {} };
  };
})();
