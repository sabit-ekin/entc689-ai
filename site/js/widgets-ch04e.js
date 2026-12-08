/* Chapter 4 simulations (section 4.14, messy real-world data).
   c4mdimb   Playground: class imbalance. Choose the share of positives, a fix (none, class weights, oversampling,
             undersampling) and the threshold; logistic regression is trained in the browser and scored on a test set
             with the original class ratio.
   c4mdleak  Playground: feature-selection leakage. Pure-noise data with random labels; selecting features on all rows
             before cross-validation gives a fake score, selecting inside each fold gives the honest one.
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   Pure logic lives in W.c4mdlib so it can be tested with node. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});

  /* ---------------- seeded random numbers ---------------- */
  function rng(seed) {
    let a = seed >>> 0;
    const u = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const n = () => { let p = 0, q = 0; while (p === 0) p = u(); q = u(); return Math.sqrt(-2 * Math.log(p)) * Math.cos(2 * Math.PI * q); };
    return { u, n };
  }
  function shuffle(arr, r) {
    const a = arr.slice();
    for (let i = a.length - 1; i > 0; i--) { const k = Math.floor(r.u() * (i + 1)); const t = a[i]; a[i] = a[k]; a[k] = t; }
    return a;
  }

  /* ---------------- imbalance ---------------- */
  // Two features (say, vibration and temperature of a machine, standardized). Healthy parts: N((0,0), I);
  // faulty parts: N((1.6, 1.2), I). `share` is the fraction of faulty parts.
  const MU = [1.6, 1.2];
  function imbData(n, share, seed) {
    const r = rng(seed), npos = Math.max(1, Math.round(n * share)), X = [], y = [];
    for (let i = 0; i < n; i++) {
      const pos = i < npos;
      X.push([r.n() + (pos ? MU[0] : 0), r.n() + (pos ? MU[1] : 0)]);
      y.push(pos ? 1 : 0);
    }
    return { X, y };
  }
  const sig = z => 1 / (1 + Math.exp(-z));
  // Weighted logistic regression by Newton's method (iteratively reweighted least squares) with a tiny ridge
  // penalty lam on the two slopes. Returns [b, w1, w2].
  function fitLogReg(X, y, sw, lam = 1e-3, iters = 30) {
    let th = [0, 0, 0];
    for (let it = 0; it < iters; it++) {
      const g = [0, 0, 0], H = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
      for (let i = 0; i < X.length; i++) {
        const z = [1, X[i][0], X[i][1]], p = sig(th[0] + th[1] * z[1] + th[2] * z[2]), s = sw ? sw[i] : 1;
        for (let a = 0; a < 3; a++) { g[a] += s * (p - y[i]) * z[a]; for (let b = 0; b < 3; b++) H[a][b] += s * p * (1 - p) * z[a] * z[b]; }
      }
      for (let a = 1; a < 3; a++) { g[a] += lam * th[a]; H[a][a] += lam; }
      H[0][0] += 1e-9;
      const d = solve3(H, g);
      th = th.map((t, a) => t - d[a]);
      if (Math.abs(d[0]) + Math.abs(d[1]) + Math.abs(d[2]) < 1e-10) break;
    }
    return th;
  }
  function solve3(A, b) {
    const M = A.map((row, i) => row.concat([b[i]]));
    for (let c = 0; c < 3; c++) {
      let p = c; for (let r = c + 1; r < 3; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      const t = M[c]; M[c] = M[p]; M[p] = t;
      for (let r = 0; r < 3; r++) if (r !== c) { const f = M[r][c] / M[c][c]; for (let k = c; k < 4; k++) M[r][k] -= f * M[c][k]; }
    }
    return [M[0][3] / M[0][0], M[1][3] / M[1][1], M[2][3] / M[2][2]];
  }
  // Prepare the training set for one of the fixes. Resampling touches the training rows only.
  //   none    the data as they are
  //   weights class weights n / (2 n_c), as scikit-learn's class_weight='balanced'
  //   over    random oversampling: copy random positives until both classes are equally large
  //   under   random undersampling: keep a random subset of negatives as large as the positives
  function prepare(D, method, seed = 5) {
    const r = rng(seed), pos = [], neg = [];
    D.y.forEach((v, i) => (v ? pos : neg).push(i));
    if (method === 'weights') {
      const n = D.y.length, wp = n / (2 * pos.length), wn = n / (2 * neg.length);
      return { X: D.X, y: D.y, sw: D.y.map(v => v ? wp : wn), wp, wn };
    }
    let idx;
    if (method === 'over') { idx = neg.concat(pos); while (idx.length < 2 * neg.length) idx.push(pos[Math.floor(r.u() * pos.length)]); }
    else if (method === 'under') idx = pos.concat(shuffle(neg, r).slice(0, pos.length));
    else idx = D.y.map((_, i) => i);
    return { X: idx.map(i => D.X[i]), y: idx.map(i => D.y[i]), sw: null };
  }
  function evaluate(th, D, thr) {
    let TP = 0, FP = 0, FN = 0, TN = 0;
    D.X.forEach((x, i) => {
      const flag = sig(th[0] + th[1] * x[0] + th[2] * x[1]) >= thr;
      if (D.y[i]) { if (flag) TP++; else FN++; } else { if (flag) FP++; else TN++; }
    });
    const n = TP + FP + FN + TN, prec = TP + FP ? TP / (TP + FP) : null, rec = TP + FN ? TP / (TP + FN) : 0;
    const f1 = prec !== null && prec + rec > 0 ? 2 * prec * rec / (prec + rec) : 0;
    return { TP, FP, FN, TN, acc: (TP + TN) / n, prec, rec, f1, base: (FP + TN) / n };
  }
  // One full run: training set of 800 and test set of 4000 rows, both with the same share of positives.
  function imbRun(share, method, thr) {
    const tr = imbData(800, share, 101), te = imbData(4000, share, 202);
    const P = prepare(tr, method), th = fitLogReg(P.X, P.y, P.sw);
    return { th, m: evaluate(th, te, thr), tr, te, P };
  }

  /* ---------------- feature-selection leakage ---------------- */
  // n rows, p pure-noise features, labels: exactly half 0 and half 1 in random order. Nothing can be learned.
  function noiseData(n, p, seed) {
    const r = rng(seed), X = new Float64Array(n * p);
    for (let i = 0; i < n * p; i++) X[i] = r.n();
    const y = shuffle(Array.from({ length: n }, (_, i) => (i < n / 2 ? 1 : 0)), r);
    return { X, y, n, p };
  }
  // Stratified folds: deal the rows of each class round-robin after shuffling, so every fold keeps the 50/50 ratio.
  function stratFolds(y, k, seed) {
    const r = rng(seed), f = new Array(y.length);
    [0, 1].forEach(c => { shuffle(y.map((v, i) => v === c ? i : -1).filter(i => i >= 0), r).forEach((i, j) => { f[i] = j % k; }); });
    return f;
  }
  // Score of each feature on the rows `rows`: |mean in class 1 - mean in class 0|. Keep the top `kk`.
  function selectTop(D, rows, kk) {
    const s1 = new Float64Array(D.p), s0 = new Float64Array(D.p);
    let n1 = 0, n0 = 0;
    rows.forEach(i => { const o = i * D.p, t = D.y[i] ? s1 : s0; if (D.y[i]) n1++; else n0++; for (let j = 0; j < D.p; j++) t[j] += D.X[o + j]; });
    const sc = []; for (let j = 0; j < D.p; j++) sc.push([Math.abs(s1[j] / n1 - s0[j] / n0), j]);
    sc.sort((a, b) => b[0] - a[0]);
    return sc.slice(0, kk).map(v => v[1]);
  }
  // Nearest-centroid classifier on the selected features: train on `trainRows`, return accuracy on `testRows` of T.
  // `tfeats` names the same features in T's columns (T may hold only the selected columns).
  function centroidAcc(D, feats, trainRows, T, testRows, tfeats = feats) {
    const c = [new Float64Array(feats.length), new Float64Array(feats.length)], cnt = [0, 0];
    trainRows.forEach(i => { const y = D.y[i]; cnt[y]++; feats.forEach((j, a) => { c[y][a] += D.X[i * D.p + j]; }); });
    c.forEach((v, y) => v.forEach((_, a) => { v[a] /= cnt[y]; }));
    let ok = 0;
    testRows.forEach(i => {
      let d0 = 0, d1 = 0;
      tfeats.forEach((j, a) => { const x = T.X[i * T.p + j]; d0 += (x - c[0][a]) ** 2; d1 += (x - c[1][a]) ** 2; });
      if ((d1 < d0 ? 1 : 0) === T.y[i]) ok++;
    });
    return ok / testRows.length;
  }
  // Five-fold cross-validation two ways, plus a check on fresh data from the same (noise) source.
  function leakRun(n, p, kk, seed) {
    const D = noiseData(n, p, seed), folds = stratFolds(D.y, 5, seed + 1), all = D.y.map((_, i) => i);
    const leakyFeats = selectTop(D, all, kk), leaky = [], honest = [];
    for (let f = 0; f < 5; f++) {
      const tr = all.filter(i => folds[i] !== f), te = all.filter(i => folds[i] === f);
      leaky.push(centroidAcc(D, leakyFeats, tr, D, te));                  // features chosen with the test fold's labels
      honest.push(centroidAcc(D, selectTop(D, tr, kk), tr, D, te));       // features chosen on the training folds only
    }
    // Fresh rows from the same source; only the kept columns are needed, and noise is noise.
    const F = noiseData(1000, kk, seed + 7777);
    const fresh = centroidAcc(D, leakyFeats, all, F, F.y.map((_, i) => i), leakyFeats.map((_, a) => a));
    const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
    return { leaky, honest, leakyMean: mean(leaky), honestMean: mean(honest), fresh };
  }

  W.c4mdlib = { rng, shuffle, imbData, fitLogReg, prepare, evaluate, imbRun, sig, noiseData, stratFolds, selectTop, centroidAcc, leakRun };
  if (typeof document === 'undefined') return;

  /* ---------------- shared DOM helpers ---------------- */
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const pct = v => v === null ? '—' : (100 * v).toFixed(1) + '%';
  if (!document.getElementById('c4md-style')) {
    const st = document.createElement('style'); st.id = 'c4md-style';
    st.textContent = `
.c4md-svg { width: 100%; display: block; }
html.slides .c4md-svg { max-height: 15em; }
.c4md-svg text { font: 500 12px var(--ui); fill: var(--ink); }
.c4md-svg text.sm { font-size: 10.5px; fill: var(--ink-2); }
.c4md-svg text.b { font-weight: 700; }
.c4md-svg .ax { stroke: var(--line); stroke-width: 1; }
.c4md-svg .guide { stroke: var(--ink-2); stroke-width: 1.2; stroke-dasharray: 4 3; fill: none; }
.c4md-seg { display: inline-flex; flex-wrap: wrap; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }
.c4md-seg button { font: 600 .78em var(--ui); padding: .34em .55em; border: 0; border-right: 1px solid var(--line); background: var(--surface); color: var(--ink); cursor: pointer; }
.c4md-seg button:last-child { border-right: 0; }
.c4md-seg button.on { background: var(--p-blue); color: var(--surface); }
.c4md-cm { width: 100%; border-collapse: collapse; font: 600 .76em var(--mono); text-align: center; }
.c4md-cm th { font: 700 .92em var(--ui); color: var(--ink-2); padding: .15em .3em; }
.c4md-cm td { padding: .25em .3em; border-radius: 4px; }
.c4md-cm td.tp { background: var(--p-green-soft); } .c4md-cm td.tn { background: var(--sunk); }
.c4md-cm td.fp { background: var(--p-orange-soft); } .c4md-cm td.fn { background: var(--p-rose-soft); }
.c4md-msg { font: 400 .82em/1.42 var(--ui); color: var(--ink); background: var(--sunk); border-radius: 8px; padding: .45em .65em; height: 6.1em; overflow: auto; }
html.slides .c4md-msg { height: 4.7em; font-size: .78em; }
html.slides .c4md-cm { font-size: .68em; }
.c4md-msg b { color: var(--p-blue); }
.c4md-pad { padding: .2em .9em .9em; }`;
    document.head.appendChild(st);
  }
  function slider(label, min, max, step, val) {
    const id = 'c4md-' + (++uid);
    return { id, html: `<div class="ctl"><div class="r"><label for="${id}">${label}</label><output for="${id}">${val}</output></div><input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}"></div>` };
  }
  // Clip a polygon to the half-plane a*x + b*y + c >= 0 (Sutherland-Hodgman, one edge).
  function clipHalf(poly, a, b, c) {
    const out = [], f = p => a * p[0] + b * p[1] + c;
    poly.forEach((p, i) => {
      const q = poly[(i + 1) % poly.length], fp = f(p), fq = f(q);
      if (fp >= 0) out.push(p);
      if ((fp >= 0) !== (fq >= 0)) { const t = fp / (fp - fq); out.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]); }
    });
    return out;
  }

  /* ====================================================================
     c4mdimb: class imbalance, its fixes and the threshold
     ==================================================================== */
  const SHARES = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5];
  const FIX = { none: 'None', weights: 'Class weights', over: 'Oversample', under: 'Undersample' };
  W.c4mdimb = function (el) {
    const L = W.c4mdlib;
    const sShare = slider('Faulty parts', 0, 5, 1, '5%'), sThr = slider('Threshold', 0.01, 0.98, 0.01, '0.50');
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Class imbalance')}</b><span class="mini">logistic regression trained on 800 parts, scored on 4000 new parts with the same share of faults</span></div>
      <div class="bench-b">
        <svg class="c4md-svg" viewBox="0 0 400 330" role="img" aria-label="Test parts in the plane of two sensor features, healthy and faulty, with the region the model flags shaded"></svg>
        <div class="panel">
          ${sShare.html}
          <div class="c4md-seg" role="group" aria-label="Fix for the imbalance">${Object.keys(FIX).map(k => `<button type="button" data-m="${k}">${FIX[k]}</button>`).join('')}</div>
          ${sThr.html}
          <table class="c4md-cm" aria-label="Confusion matrix on the test parts"></table>
          <div class="metrics"><div><span>Accuracy</span><b data-o="acc"></b></div><div><span>Precision</span><b data-o="prec"></b></div><div><span>Recall</span><b data-o="rec"></b></div></div>
          <div class="c4md-msg" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), iS = $('#' + sShare.id), iT = $('#' + sThr.id), svg = $('svg');
    iS.value = 2;
    let mk = 'none', cache = {};
    const X = v => 30 + (v + 3.5) / 8.5 * 360, Y = v => 300 - (v + 3.5) / 8.5 * 290;
    function render() {
      const share = SHARES[+iS.value], thr = +iT.value, key = share + mk;
      iS.previousElementSibling.querySelector('output').textContent = (100 * share) + '%';
      iT.previousElementSibling.querySelector('output').textContent = thr.toFixed(2);
      el.querySelectorAll('[data-m]').forEach(b => b.classList.toggle('on', b.dataset.m === mk));
      if (!cache[key]) cache[key] = L.imbRun(share, mk, 0.5);
      const R = cache[key], th = R.th, m = L.evaluate(th, R.te, thr);
      // flagged region: th0 + th1 x + th2 y >= logit(thr)
      const lg = Math.log(thr / (1 - thr));
      const rect = [[-3.5, -3.5], [5, -3.5], [5, 5], [-3.5, 5]];
      const reg = clipHalf(rect, th[1], th[2], th[0] - lg);
      const idx = R.te.X.map((_, i) => i).filter(i => i % 4 === 0);    // every 4th test part: the true class ratio
      svg.innerHTML =
        `<rect x="${X(-3.5)}" y="${Y(5)}" width="${X(5) - X(-3.5)}" height="${Y(-3.5) - Y(5)}" style="fill:none;stroke:var(--line)"/>` +
        (reg.length > 2 ? `<polygon points="${reg.map(p => X(p[0]).toFixed(1) + ',' + Y(p[1]).toFixed(1)).join(' ')}" style="fill:var(--p-orange-soft);stroke:var(--p-orange);stroke-width:1.5"/>` : '') +
        idx.map(i => R.te.y[i] ? '' : `<circle cx="${X(R.te.X[i][0]).toFixed(1)}" cy="${Y(R.te.X[i][1]).toFixed(1)}" r="2.2" style="fill:var(--p-slate);opacity:.45"/>`).join('') +
        idx.map(i => R.te.y[i] ? `<circle cx="${X(R.te.X[i][0]).toFixed(1)}" cy="${Y(R.te.X[i][1]).toFixed(1)}" r="3.6" style="fill:var(--p-rose);stroke:var(--surface);stroke-width:1"/>` : '').join('') +
        `<text x="${X(-3.5) + 6}" y="${Y(5) + 16}" class="b" style="fill:var(--p-rose)">● faulty</text><text x="${X(-3.5) + 6}" y="${Y(5) + 32}" class="b" style="fill:var(--p-slate)">● healthy</text>` +
        `<text x="${X(5) - 6}" y="${Y(5) + 16}" text-anchor="end" class="b" style="fill:var(--p-orange)">flagged region</text>` +
        `<text x="${X(5) - 6}" y="${Y(-3.5) - 8}" text-anchor="end" class="b">F1 ${m.f1.toFixed(2)}</text>` +
        `<text class="sm" x="210" y="322" text-anchor="middle">sensor feature 1 (every 4th of the 4000 test parts)</text>`;
      $('.c4md-cm').innerHTML = `<tr><th></th><th>flagged</th><th>passed</th></tr><tr><th>faulty</th><td class="tp">TP ${m.TP}</td><td class="fn">FN ${m.FN}</td></tr><tr><th>healthy</th><td class="fp">FP ${m.FP}</td><td class="tn">TN ${m.TN}</td></tr>`;
      $('[data-o=acc]').textContent = pct(m.acc); $('[data-o=prec]').textContent = pct(m.prec); $('[data-o=rec]').textContent = pct(m.rec);
      let msg;
      const lazy = `"Always healthy" would score ${pct(m.base)} accuracy and catch nothing.`;
      if (share === 0.5) msg = `<b>Balanced classes.</b> All four fixes train the same model here: there is nothing to rebalance. Now lower the share of faulty parts.`;
      else if (m.rec < 0.5) msg = `<b>High accuracy, few faults caught.</b> Accuracy ${pct(m.acc)}, but recall is only ${pct(m.rec)}. ${lazy} Try class weights, or lower the threshold.`;
      else if (mk === 'weights' && Math.abs(thr - 0.5) < 0.005) msg = `<b>Class weights</b> ${R.P.wn.toFixed(2)} (healthy) and ${R.P.wp.toFixed(2)} (faulty). Recall jumps to ${pct(m.rec)}; the price is precision ${pct(m.prec)}. Compare with no fix and threshold ${share.toFixed(2)}: almost the same trade.`;
      else if (m.prec !== null && m.prec < 0.3) msg = `<b>Most faults caught, many false alarms.</b> Recall ${pct(m.rec)}, precision ${pct(m.prec)}: about ${Math.round((1 - m.prec) * 10)} of every 10 flags are healthy parts. Is an inspection cheap enough for that?`;
      else msg = `<b>A workable trade.</b> Recall ${pct(m.rec)}, precision ${pct(m.prec)}, F1 ${m.f1.toFixed(2)}. ${lazy}`;
      $('.c4md-msg').innerHTML = msg;
    }
    el.querySelectorAll('[data-m]').forEach(b => b.onclick = () => { mk = b.dataset.m; render(); });
    iS.oninput = render; iT.oninput = render;
    render();
    return { redraw() {}, onSlide() {}, destroy() {} };
  };

  /* ====================================================================
     c4mdleak: select features before or inside cross-validation
     ==================================================================== */
  W.c4mdleak = function (el) {
    const L = W.c4mdlib;
    const sN = slider('Rows (machines)', 20, 200, 10, 50), sP = slider('Noise features', 100, 5000, 100, 1000), sK = slider('Features kept', 1, 50, 1, 10);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Feature-selection leakage')}</b><span class="mini">pure noise, random labels: the true accuracy is 50%</span></div>
      <div class="bench-b">
        <svg class="c4md-svg" viewBox="0 0 400 300" role="img" aria-label="Accuracy of each of five cross-validation folds, with features selected on all rows or inside each fold, and the leaky model's accuracy on fresh data"></svg>
        <div class="panel">
          ${sN.html}${sP.html}${sK.html}
          <div class="btns"><button class="btn primary" data-a="new">New data</button></div>
          <div class="metrics"><div><span>Select first</span><b data-o="leak"></b></div><div><span>Select per fold</span><b data-o="hon"></b></div><div><span>Leaky, new data</span><b data-o="fresh"></b></div></div>
          <div class="c4md-msg" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), iN = $('#' + sN.id), iP = $('#' + sP.id), iK = $('#' + sK.id), svg = $('svg');
    let seed = 1;
    const labels = () => { iN.previousElementSibling.querySelector('output').textContent = iN.value; iP.previousElementSibling.querySelector('output').textContent = iP.value; iK.previousElementSibling.querySelector('output').textContent = iK.value; };
    function render() {
      labels();
      const R = L.leakRun(+iN.value, +iP.value, +iK.value, seed);
      const Yv = v => 250 - v * 220, bar = (x, v, cls) => `<rect x="${x}" y="${Yv(v).toFixed(1)}" width="26" height="${(250 - Yv(v)).toFixed(1)}" rx="3" style="fill:var(--p-${cls}-soft);stroke:var(--p-${cls});stroke-width:1.5"/>`;
      let g = `<line class="ax" x1="36" y1="250" x2="392" y2="250"/>` +
        [0, 0.25, 0.5, 0.75, 1].map(t => `<line class="ax" x1="36" y1="${Yv(t)}" x2="392" y2="${Yv(t)}" style="opacity:.5"/><text class="sm" x="30" y="${Yv(t) + 4}" text-anchor="end">${t * 100}%</text>`).join('');
      R.leaky.forEach((v, f) => { g += bar(44 + f * 30, v, 'rose'); });
      R.honest.forEach((v, f) => { g += bar(206 + f * 30, v, 'teal'); });
      g += bar(358, R.fresh, 'slate');
      g += `<line class="guide" x1="36" y1="${Yv(0.5)}" x2="392" y2="${Yv(0.5)}" style="stroke:var(--ink);stroke-width:1.6"/>`;
      g += `<text class="b" x="111" y="268" text-anchor="middle" style="fill:var(--p-rose)">select on all rows</text><text class="sm" x="111" y="283" text-anchor="middle">then 5 folds: ${pct(R.leakyMean)}</text>`;
      g += `<text class="b" x="273" y="268" text-anchor="middle" style="fill:var(--p-teal)">select in each fold</text><text class="sm" x="273" y="283" text-anchor="middle">5 folds: ${pct(R.honestMean)}</text>`;
      g += `<text class="b" x="371" y="268" text-anchor="middle" style="fill:var(--p-slate)">new</text><text class="sm" x="371" y="283" text-anchor="middle">data</text>`;
      g += `<text class="sm" x="392" y="${Yv(0.5) - 5}" text-anchor="end">chance</text>`;
      svg.innerHTML = g;
      $('[data-o=leak]').textContent = pct(R.leakyMean); $('[data-o=hon]').textContent = pct(R.honestMean); $('[data-o=fresh]').textContent = pct(R.fresh);
      const gap = R.leakyMean - R.honestMean;
      $('.c4md-msg').innerHTML = gap > 0.15
        ? `<b>A ${Math.round(100 * gap)}-point illusion.</b> Choosing the ${iK.value} "best" of ${iP.value} noise features with every label, test folds included, lets the test folds leak in. On new data the same model scores ${pct(R.fresh)}: chance.`
        : `<b>Small gap this time.</b> With ${iN.value} rows and only ${iP.value} features, chance correlations are weaker. Add features or remove rows and the leaky score climbs again.`;
    }
    [iN, iP, iK].forEach(i => { i.oninput = labels; i.onchange = render; });
    $('[data-a=new]').onclick = () => { seed++; render(); };
    render();
    return { redraw() {}, onSlide() {}, destroy() {} };
  };
})();
