/* Chapter 9 simulations (section 9.7, time-series forecasting).
   c9tsfc  Playground: forecast a simulated hourly power sensor (drift + daily cycle + noise) with four methods and compare errors
   c9tsbt  Explainer: rolling-origin backtesting versus a random split, for a nearest-neighbor forecaster, with and without drift
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   Pure logic lives in W.c9tslib so it can be tested with node. The series has the same form as in Section 9.7 and its
   Python cells (40 kW + drift + 8 kW daily cycle + AR(1) noise), but the random numbers come from a JavaScript generator,
   so the values differ from the NumPy ones. */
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

  /* ---------------- the simulated sensor ---------------- */
  // y_t = 40 + slope*t + amp*sin(2*pi*(t-8)/24) + e_t, e_t = 0.7 e_{t-1} + noise*N(0,1). Hourly; the daily peak is at hour 14.
  const M = 24;   // season length (hours)
  function sensor(o = {}) {
    const n = o.n || 576, slope = o.slope ?? 0.03, amp = o.amp ?? 8, noise = o.noise ?? 1, r = rng(o.seed || 1);
    const y = new Array(n); let e = 0;
    for (let t = 0; t < n; t++) { const w = noise * r.n(); e = t ? 0.7 * e + w : w; y[t] = 40 + slope * t + amp * Math.sin(2 * Math.PI * (t - 8) / 24) + e; }
    return y;
  }

  /* ---------------- forecasting methods (train = past values, H = horizon) ---------------- */
  const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
  function solve(A, b) {                       // small dense system, Gaussian elimination with pivoting
    const n = b.length, Mx = A.map((r, i) => r.concat([b[i]]));
    for (let c = 0; c < n; c++) {
      let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(Mx[r][c]) > Math.abs(Mx[p][c])) p = r;
      [Mx[c], Mx[p]] = [Mx[p], Mx[c]];
      for (let r = 0; r < n; r++) if (r !== c) { const f = Mx[r][c] / Mx[c][c]; for (let k = c; k <= n; k++) Mx[r][k] -= f * Mx[c][k]; }
    }
    return Mx.map((r, i) => r[n] / r[i]);
  }
  const LAGS = [1, 2, 24];
  // Least squares on the lag features (y_{t-1}, y_{t-2}, y_{t-24}, 1) -> y_t.
  function fitLags(train, lags = LAGS) {
    const p = Math.max(...lags), d = lags.length + 1, A = [...Array(d)].map(() => new Array(d).fill(0)), b = new Array(d).fill(0);
    for (let t = p; t < train.length; t++) {
      const x = lags.map(l => train[t - l]).concat([1]);
      for (let i = 0; i < d; i++) { b[i] += x[i] * train[t]; for (let j = 0; j < d; j++) A[i][j] += x[i] * x[j]; }
    }
    return solve(A, b);
  }
  // Recursive multi-step: each forecast is fed back in as the newest "observation".
  function recursive(w, train, H, lags = LAGS) {
    const h = train.slice(), f = [];
    for (let k = 0; k < H; k++) { const v = lags.reduce((s, l, i) => s + w[i] * h[h.length - l], w[lags.length]); f.push(v); h.push(v); }
    return f;
  }
  const METHODS = {
    naive: { name: 'Naive', long: 'naive (last value)', f: (tr, H) => new Array(H).fill(tr[tr.length - 1]) },
    snaive: { name: 'Seasonal naive', long: 'seasonal naive (same hour yesterday)', f: (tr, H) => [...Array(H)].map((_, k) => tr[tr.length - M + (k % M)]) },
    ma: { name: 'Moving average', long: 'moving average (last 24 hours)', f: (tr, H) => new Array(H).fill(mean(tr.slice(-M))) },
    lag: { name: 'Linear on lags', long: 'linear model on lags 1, 2 and 24', f: (tr, H) => recursive(fitLags(tr), tr, H) }
  };
  const mae = (a, b) => mean(a.map((v, i) => Math.abs(v - b[i])));
  const rmse = (a, b) => Math.sqrt(mean(a.map((v, i) => (v - b[i]) ** 2)));
  // MASE scale: the in-sample MAE of the seasonal naive forecast, mean |y_t - y_{t-24}| over the training data.
  function maseScale(train, m = M) { let s = 0; for (let t = m; t < train.length; t++) s += Math.abs(train[t] - train[t - m]); return s / (train.length - m); }
  // Forecast from the origin (end of the 504-hour history) and score every method over horizon H.
  function compare(y, H, origin = 504) {
    const tr = y.slice(0, origin), te = y.slice(origin, origin + H), sc = maseScale(tr), out = {};
    Object.keys(METHODS).forEach(k => { const f = METHODS[k].f(tr, H); out[k] = { f, mae: mae(f, te), rmse: rmse(f, te), mase: mae(f, te) / sc }; });
    return { tr, te, scale: sc, res: out };
  }

  /* ---------------- backtesting a nearest-neighbor forecaster ---------------- */
  // Rows: features = the last L = 24 values up to hour t, target = the value at hour t + h (direct forecast, h = 24).
  function windows(y, L = 24, h = 24) {
    const X = [], Y = [], T = [];
    for (let t = L - 1; t + h < y.length; t++) { X.push(y.slice(t - L + 1, t + 1)); Y.push(y[t + h]); T.push(t + h); }
    return { X, Y, T };
  }
  function knn(Xtr, Ytr, Xte, k = 5) {
    return Xte.map(x => {
      const d = Xtr.map((z, i) => { let s = 0; for (let j = 0; j < x.length; j++) s += (z[j] - x[j]) ** 2; return [s, i]; });
      d.sort((a, b) => a[0] - b[0]);
      let s = 0; for (let j = 0; j < k; j++) s += Ytr[d[j][1]]; return s / k;
    });
  }
  // Rolling origin: 5 test blocks of 48 rows at the end. A row may train only if its target is already known
  // when the block starts (target hour <= forecast hour of the first test row), so h - 1 rows are skipped as a gap.
  // Random split: the same rows shuffled into 5 folds.
  function backtest(y, h = 24, folds = 5, block = 48, seed = 3) {
    const { X, Y, T } = windows(y, 24, h), m = Y.length, time = [];
    for (let k = 0; k < folds; k++) {
      const o = m - block * (folds - k), trEnd = o - h + 1;
      const p = knn(X.slice(0, trEnd), Y.slice(0, trEnd), X.slice(o, o + block));
      time.push({ start: T[o], trainEnd: T[trEnd - 1], pred: p, truth: Y.slice(o, o + block), mae: mae(p, Y.slice(o, o + block)) });
    }
    const r = rng(seed), idx = [...Array(m).keys()];
    for (let i = m - 1; i > 0; i--) { const j = Math.floor(r.u() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
    const fold = new Array(m), rnd = [];
    idx.forEach((v, i) => { fold[v] = Math.floor(i * folds / m); });
    for (let k = 0; k < folds; k++) {
      const te = [], tr = []; for (let i = 0; i < m; i++) (fold[i] === k ? te : tr).push(i);
      const p = knn(tr.map(i => X[i]), tr.map(i => Y[i]), te.map(i => X[i]));
      rnd.push(mae(p, te.map(i => Y[i])));
    }
    return { time, timeMae: mean(time.map(f => f.mae)), rnd, rndMae: mean(rnd), fold, T };
  }

  W.c9tslib = { rng, sensor, METHODS, fitLags, recursive, mae, rmse, maseScale, compare, windows, knn, backtest, M };
  if (typeof document === 'undefined') return;

  /* ---------------- shared DOM helpers ---------------- */
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const reduced = () => (root.GD && root.GD.reducedMotion) ? root.GD.reducedMotion() : false;
  const fmt = (v, d = 2) => v.toFixed(d).replace('-', '−');

  if (!document.getElementById('c9ts-style')) {
    const st = document.createElement('style'); st.id = 'c9ts-style';
    st.textContent = `
.c9ts-svg { width: 100%; display: block; }
html.slides .c9ts-svg { max-height: 15em; }
.c9ts-svg text { font: 500 12px var(--ui); fill: var(--ink); }
.c9ts-svg text.sm { font-size: 10.5px; fill: var(--ink-2); }
.c9ts-svg text.b { font-weight: 700; }
.c9ts-svg .ax { stroke: var(--line); stroke-width: 1; }
.c9ts-svg .guide { stroke: var(--ink-2); stroke-width: 1; stroke-dasharray: 3 3; }
.c9ts-seg { display: inline-flex; flex-wrap: wrap; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; margin-bottom: .4em; }
.c9ts-seg button { font: 600 .76em var(--ui); padding: .34em .55em; border: 0; border-right: 1px solid var(--line); background: var(--surface); color: var(--ink); cursor: pointer; }
.c9ts-seg button:last-child { border-right: 0; }
.c9ts-seg button.on { background: var(--p-blue); color: var(--surface); }
.c9ts-bars { display: grid; grid-template-columns: 8.2em 1fr 3.2em; gap: .18em .4em; align-items: center; font: 500 .74em var(--ui); margin: .3em 0 .4em; }
.c9ts-bars i { display: block; height: .9em; border-radius: 3px; background: var(--p-slate-soft); border: 1px solid var(--p-slate); }
.c9ts-bars i.on { background: var(--p-purple-soft); border-color: var(--p-purple); }
.c9ts-bars span.v { font-family: var(--mono); text-align: right; }
.c9ts-msg { font: 400 .84em/1.45 var(--ui); color: var(--ink); background: var(--sunk); border-radius: 8px; padding: .45em .65em; height: 5.9em; overflow: auto; }
html.slides .c9ts-msg { height: 4.7em; font-size: .8em; }
html.slides .c9ts-bars { font-size: .64em; margin: .15em 0 .25em; }
html.slides .c9ts-fc .metrics { font-size: .85em; }
html.slides .c9ts-fc .ctl { margin-bottom: .15em; }
html.slides .c9ts-fc { grid-template-columns: minmax(0, 1.45fr) minmax(0, 1fr); align-items: center; }
html.slides .c9ts-fc .c9ts-svg { max-height: 17em; }
.c9ts-msg b { color: var(--p-blue); }
.c9ts-pills { display: flex; flex-wrap: wrap; gap: .3em; margin: .1em 0 .4em; }
.c9ts-pills span { font: 700 .7em var(--ui); padding: .28em .6em; border-radius: 999px; border: 1.5px solid var(--line); color: var(--ink-2); }
.c9ts-pills span.done { border-color: var(--p-blue); color: var(--p-blue); }
.c9ts-pills span.on { background: var(--p-blue); border-color: var(--p-blue); color: var(--surface); }
.c9ts-pad { padding: .5em .8em .8em; }
.c9ts-row { display: flex; flex-wrap: wrap; gap: .6em; align-items: center; justify-content: space-between; }`;
    document.head.appendChild(st);
  }
  function slider(label, min, max, step, val) {
    const id = 'c9ts-' + (++uid);
    return { id, html: `<div class="r"><label for="${id}">${label}</label><output for="${id}">${val}</output></div><input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}">` };
  }
  const pts = (arr, X, Y) => arr.map((v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(' ');

  /* ====================================================================
     c9tsfc: forecast a sensor
     ==================================================================== */
  W.c9tsfc = function (el) {
    const L = W.c9tslib;
    const s = [slider('Drift (kW per hour)', 0, 0.08, 0.01, 0.03), slider('Daily swing (kW)', 0, 12, 1, 8), slider('Noise (kW)', 0.2, 3, 0.1, 1), slider('Horizon (hours)', 1, 72, 1, 48)];
    const keys = Object.keys(L.METHODS);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Forecast a sensor')}</b><span class="mini">simulated hourly power draw; 21 days of history, then forecast</span></div>
      <div class="bench-b c9ts-fc">
        <svg class="c9ts-svg" viewBox="0 0 440 290" role="img" aria-label="The last four days of the sensor, the true future as a dashed line and the chosen method's forecast"></svg>
        <div class="panel">
          <div class="c9ts-seg" role="group" aria-label="Forecasting method">${keys.map(k => `<button type="button" data-m="${k}">${L.METHODS[k].name}</button>`).join('')}</div> <button class="btn" data-a="new">New noise</button>
          ${s.map(x => `<div class="ctl">${x.html}</div>`).join('')}
          <div class="c9ts-bars" aria-label="Mean absolute error of every method"></div>
          <div class="metrics"><div><span>MAE (kW)</span><b data-o="mae"></b></div><div><span>RMSE (kW)</span><b data-o="rmse"></b></div><div><span>MASE</span><b data-o="mase"></b></div></div>
          <div class="c9ts-msg" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = q => el.querySelector(q), ins = s.map(x => el.querySelector('#' + x.id));
    let mk = 'snaive', seed = 1;
    function render() {
      const [slope, amp, noise, H] = ins.map(i => +i.value);
      ins.forEach((i, j) => { i.previousElementSibling.querySelector('output').textContent = j === 3 ? H : j === 0 ? slope.toFixed(2) : (+i.value).toFixed(j === 2 ? 1 : 0); });
      el.querySelectorAll('[data-m]').forEach(b => b.classList.toggle('on', b.dataset.m === mk));
      const y = L.sensor({ n: 576, slope, amp, noise, seed }), C = L.compare(y, H), R = C.res[mk];
      // plot: last 96 h of history and the next 72 h
      const hist = C.tr.slice(-96), fut = y.slice(504, 576), all = hist.concat(fut, R.f);
      const lo = Math.floor(Math.min(...all) / 5) * 5 - 2, hi = Math.ceil(Math.max(...all) / 5) * 5 + 2;
      const X = i => 40 + i * 392 / 167, Y = v => 250 - (v - lo) / (hi - lo) * 226;
      const ticks = []; for (let v = Math.ceil(lo / 10) * 10; v <= hi; v += 10) ticks.push(v);
      $('svg').innerHTML =
        ticks.map(v => `<line class="ax" x1="40" y1="${Y(v).toFixed(1)}" x2="432" y2="${Y(v).toFixed(1)}"/><text class="sm" x="34" y="${(Y(v) + 4).toFixed(1)}" text-anchor="end">${v}</text>`).join('') +
        `<rect x="${X(96)}" y="20" width="${(X(95 + H) - X(96) + 0.01).toFixed(1)}" height="232" style="fill:var(--p-gold-soft);opacity:.55"/>` +
        `<line class="guide" x1="${X(95.5)}" y1="16" x2="${X(95.5)}" y2="256"/><text class="sm" x="${X(95.5) - 4}" y="14" text-anchor="end">now</text>` +
        `<polyline points="${pts(hist, X, Y)}" style="fill:none;stroke:var(--ink);stroke-width:1.6"/>` +
        `<polyline points="${pts(fut, i => X(96 + i), Y)}" style="fill:none;stroke:var(--ink-2);stroke-width:1.3;stroke-dasharray:4 3"/>` +
        `<polyline points="${pts(R.f, i => X(96 + i), Y)}" style="fill:none;stroke:var(--p-purple);stroke-width:2.6"/>` +
        [0, 24, 48, 72, 96, 120, 144].map(h => `<text class="sm" x="${X(h)}" y="272" text-anchor="middle">${h - 96 === 0 ? '0' : (h - 96 > 0 ? '+' : '−') + Math.abs(h - 96)}</text>`).join('') +
        `<text class="sm" x="236" y="287" text-anchor="middle">hours from now</text><text class="sm" x="40" y="14">kW</text>` +
        `<text x="${X(100)}" y="36" class="b" style="fill:var(--p-purple)">${esc(L.METHODS[mk].name)}</text><text x="${X(100)}" y="52" class="sm">dashed: what happened</text>`;
      const mx = Math.max(...keys.map(k => C.res[k].mae));
      $('.c9ts-bars').innerHTML = keys.map(k => `<span>${L.METHODS[k].name}</span><i class="${k === mk ? 'on' : ''}" style="width:${Math.max(2, 100 * C.res[k].mae / mx).toFixed(1)}%"></i><span class="v">${fmt(C.res[k].mae)}</span>`).join('');
      $('[data-o=mae]').textContent = fmt(R.mae); $('[data-o=rmse]').textContent = fmt(R.rmse); $('[data-o=mase]').textContent = fmt(R.mase);
      const best = keys.reduce((a, k) => C.res[k].mae < C.res[a].mae ? k : a, keys[0]);
      const sn = C.res.snaive.mae;
      let msg = best === mk ? `<b>${L.METHODS[mk].name} wins</b> at a ${H}-hour horizon: MAE ${fmt(R.mae)} kW. `
        : `<b>${L.METHODS[best].name}</b> beats ${L.METHODS[mk].long} here (${fmt(C.res[best].mae)} against ${fmt(R.mae)} kW). `;
      if (amp === 0) msg += 'With no daily swing, the season is gone and the seasonal naive forecast only copies yesterday\'s noise.';
      else if (mk === 'naive' || mk === 'ma') msg += `A flat line cannot follow the daily cycle of ±${amp} kW, so its error grows with the swing.`;
      else if (mk === 'snaive') msg += slope > 0.04 ? `Yesterday's values sit about ${fmt(24 * slope, 1)} kW below today's level: the drift is what this baseline misses.` : 'Copying the same hour of yesterday keeps the daily shape for free.';
      else msg += `MASE ${fmt(R.mase)}: its MAE is ${fmt(R.mase)} times the seasonal naive forecast's training MAE (seasonal naive here: ${fmt(C.res.snaive.mase)}). Its own forecasts are fed back in, step after step.`;
      $('.c9ts-msg').innerHTML = msg;
    }
    el.querySelectorAll('[data-m]').forEach(b => b.onclick = () => { mk = b.dataset.m; render(); });
    ins.forEach(i => { i.oninput = render; });
    $('[data-a=new]').onclick = () => { seed++; render(); };
    render();
    return { redraw() {}, onSlide() {}, destroy() {} };
  };

  /* ====================================================================
     c9tsbt: rolling origin versus random split
     ==================================================================== */
  W.c9tsbt = function (el) {
    const L = W.c9tslib;
    const SER = { drift: L.sensor({ n: 504, slope: 0.03, seed: 1 }), flat: L.sensor({ n: 504, slope: 0, seed: 1 }) };
    const BT = { drift: L.backtest(SER.drift), flat: L.backtest(SER.flat) };
    const STEPS = ['Task', 'Origin 1', 'Origin 2', 'Origin 3', 'Origin 4', 'Origin 5', 'Random split', 'Compare'];
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Backtesting')}</b><span class="mini">5-nearest-neighbor forecaster, last 24 hours in, the value 24 hours ahead out</span></div>
      <div class="c9ts-pad">
        <div class="c9ts-row"><div class="c9ts-seg" role="group" aria-label="Series">${['drift', 'flat'].map(k => `<button type="button" data-v="${k}">${k === 'drift' ? 'With drift' : 'No drift'}</button>`).join('')}</div>
          <div class="c9ts-pills">${STEPS.map((t, i) => `<span data-s="${i}">${t}</span>`).join('')}</div></div>
        <svg class="c9ts-svg" viewBox="0 0 760 250" role="img" aria-label="The 21-day series with the training and test periods of the current step"></svg>
        <div class="c9ts-msg" aria-live="polite"></div>
        <div class="btns" style="margin-top:.5em"><button class="btn" data-a="back">Back</button><button class="btn" data-a="next">Next</button><button class="btn primary" data-a="play">Play</button></div>
      </div>`;
    const $ = q => el.querySelector(q);
    let step = 0, view = 'drift', timer = 0;
    function render() {
      const y = SER[view], B = BT[view], n = y.length;
      const lo = Math.floor(Math.min(...y) / 5) * 5, hi = Math.ceil(Math.max(...y) / 5) * 5;
      const X = t => 40 + t * 710 / (n - 1), Y = v => 200 - (v - lo) / (hi - lo) * 180;
      let g = '';
      if (step >= 1 && step <= 5) {
        const f = B.time[step - 1];
        g += `<rect x="${X(0)}" y="16" width="${(X(f.trainEnd) - X(0)).toFixed(1)}" height="190" style="fill:var(--p-blue-soft);opacity:.7"/>`;
        g += `<rect x="${X(f.start)}" y="16" width="${(X(f.start + 47) - X(f.start)).toFixed(1)}" height="190" style="fill:var(--p-gold-soft)"/>`;
        g += `<text class="sm" x="${X(f.trainEnd / 2)}" y="30" text-anchor="middle">training targets</text><text class="sm" x="${X(f.start + 24)}" y="30" text-anchor="middle">test</text>`;
      }
      g += `<polyline points="${pts(y, X, Y)}" style="fill:none;stroke:var(--ink);stroke-width:1.2"/>`;
      if (step >= 1 && step <= 5) {
        const f = B.time[step - 1];
        g += `<polyline points="${pts(f.pred, i => X(f.start + i), Y)}" style="fill:none;stroke:var(--p-purple);stroke-width:2.6"/>`;
      }
      if (step === 6) {
        // the test rows of the first random fold, as ticks at their target hours
        B.T.forEach((t, i) => { if (B.fold[i] === 0) g += `<line x1="${X(t).toFixed(1)}" y1="204" x2="${X(t).toFixed(1)}" y2="214" style="stroke:var(--p-gold);stroke-width:2"/>`; });
        g += `<text class="sm" x="40" y="228">gold ticks: the test hours of one random fold, scattered between training hours</text>`;
      }
      if (step === 7) {
        const bw = v => v / 3 * 300;
        g = `<text class="b" x="40" y="40">Mean absolute error (kW), forecasting 24 hours ahead</text>` +
          `<text x="230" y="88" text-anchor="end">random 5-fold split</text><rect x="240" y="72" width="${bw(B.rndMae).toFixed(1)}" height="24" rx="3" style="fill:var(--p-rose-soft);stroke:var(--p-rose)"/><text class="b" x="${(248 + bw(B.rndMae)).toFixed(1)}" y="89">${fmt(B.rndMae)}</text>` +
          `<text x="230" y="138" text-anchor="end">rolling origin (5 blocks)</text><rect x="240" y="122" width="${bw(B.timeMae).toFixed(1)}" height="24" rx="3" style="fill:var(--p-blue-soft);stroke:var(--p-blue)"/><text class="b" x="${(248 + bw(B.timeMae)).toFixed(1)}" y="139">${fmt(B.timeMae)}</text>` +
          `<text class="sm" x="240" y="180">${view === 'drift' ? 'With drift' : 'No drift'}: the rolling-origin error is ${fmt(B.timeMae / B.rndMae, 2)} times the random-split error.</text>`;
      } else {
        for (let d = 0; d <= 21; d += 7) g += `<text class="sm" x="${X(Math.min(n - 1, d * 24))}" y="244" text-anchor="middle">day ${d}</text>`;
      }
      $('svg').innerHTML = g;
      const T = B.time;
      const caps = [
        `<b>The task.</b> Each row holds the last 24 hourly values, and the target is the value 24 hours later. The model is 5-nearest neighbors: it averages the targets of the 5 most similar past windows. ${view === 'drift' ? 'This series drifts upward by 0.03 kW per hour.' : 'This series has the same cycle and noise, but no drift.'}`,
        ...T.map((f, k) => `<b>Origin ${k + 1}.</b> Train only on rows whose target is already known (blue), then forecast each hour of the next 48-hour block, 24 hours ahead (gold, purple line). Fold error: MAE ${fmt(f.mae)} kW. ${k === 4 ? `Average over the 5 origins: <b>${fmt(B.timeMae)} kW</b>.` : 'The training period grows each time: an expanding window.'}`),
        `<b>Random split.</b> The same rows shuffled into 5 folds. Every test hour now has training hours just before and just after it, so similar windows exist on both sides. Average MAE: <b>${fmt(B.rndMae)} kW</b>.`,
        view === 'drift' ? `<b>The random split looks better than it is.</b> Neighbors can only repeat values they have seen, so they cannot follow a drift into new levels. The random split hides that by always offering a neighbor from the future. Switch to No drift: the gap shrinks.`
          : `<b>Without drift the gap shrinks.</b> Every level the model will meet has been seen before, so a random split costs little here. A rolling origin is still the honest default: you rarely know in advance that nothing drifts.`
      ];
      $('.c9ts-msg').innerHTML = caps[step];
      el.querySelectorAll('[data-s]').forEach((p, i) => { p.classList.toggle('on', i === step); p.classList.toggle('done', i < step); });
      el.querySelectorAll('[data-v]').forEach(b => b.classList.toggle('on', b.dataset.v === view));
      $('[data-a=back]').disabled = step === 0; $('[data-a=next]').disabled = step === STEPS.length - 1;
    }
    function stop() { clearInterval(timer); timer = 0; $('[data-a=play]').textContent = 'Play'; }
    function play() {
      if (timer) { stop(); return; }
      if (reduced()) { step = STEPS.length - 1; render(); return; }
      step = step >= STEPS.length - 1 ? 0 : step + 1; render(); $('[data-a=play]').textContent = 'Pause';
      timer = setInterval(() => { if (!el.offsetParent || step >= STEPS.length - 1) { stop(); return; } step++; render(); if (step >= STEPS.length - 1) stop(); }, 2400);
    }
    $('[data-a=back]').onclick = () => { stop(); step = Math.max(0, step - 1); render(); };
    $('[data-a=next]').onclick = () => { stop(); step = Math.min(STEPS.length - 1, step + 1); render(); };
    $('[data-a=play]').onclick = play;
    el.querySelectorAll('[data-v]').forEach(b => b.onclick = () => { view = b.dataset.v; render(); });
    render();
    return { redraw() {}, onSlide() {}, destroy() { stop(); } };
  };
})();
