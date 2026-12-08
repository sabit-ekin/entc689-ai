/* Chapter 4 simulations (section 4.15, explaining predictions).
   c4xpshap  Playground: exact Shapley values of one prediction of a three-feature model, drawn as a waterfall
   c4xpperm  Explainer: permutation importance, one shuffled column at a time, and what an exact copy of a feature does
   c4xplime  Playground: LIME in one dimension, a weighted straight line fitted around one point
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   Pure logic lives in W.c4xplib so it can be tested with node. The model, the background days and the worked
   example in Section 4.15 (and its Python cells) use the same numbers. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});

  /* ---------------- the building-power model of Section 4.15 ---------------- */
  // Features, in standard deviations from a typical day: T temperature, P people in the building, S sunshine.
  const FEAT = ['T', 'P', 'S'];
  const FNAME = ['temperature T', 'people P', 'sunshine S'];
  // Background: four typical days. Every column has mean 0 and T and S are uncorrelated, so the average prediction
  // with some features fixed equals the prediction with the others set to 0 (Section 4.15, worked example).
  const BG = [[-1, -1, -1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]];
  const MODELS = {
    add: { name: 'Additive', f: x => 50 + 6 * x[0] + 4 * x[1] + 2 * x[2], txt: '50 + 6T + 4P + 2S' },
    inter: { name: 'With interaction', f: x => 50 + 6 * x[0] + 4 * x[1] + 3 * x[0] * x[2], txt: '50 + 6T + 4P + 3T·S' },
    tree: { name: 'Tree-like', f: x => 50 + 12 * (x[0] > 0.5) + 4 * x[1] + 8 * ((x[0] > 0.5) && (x[2] > 0)), txt: '50 + 12·[T > 0.5] + 4P + 8·[T > 0.5 and S > 0]' }
  };
  // v(S): the average prediction over the background days, with the features in S set to x's values.
  function value(f, x, S, bg) {
    let s = 0;
    bg.forEach(b => { const z = b.slice(); S.forEach(j => { z[j] = x[j]; }); s += f(z); });
    return s / bg.length;
  }
  function perms(n) {
    if (n === 1) return [[0]];
    const out = [];
    perms(n - 1).forEach(p => { for (let i = 0; i <= p.length; i++) out.push(p.slice(0, i).concat([n - 1], p.slice(i))); });
    return out;
  }
  // Exact Shapley values: the average, over all orders of the features, of what each feature adds when it joins.
  // Returns { phi, base, fx, orders: [{order, add}] } with add[j] = contribution of feature j in that order.
  function shapley(f, x, bg) {
    const n = x.length, P = perms(n).sort((a, b) => a.join('') < b.join('') ? -1 : 1), phi = new Array(n).fill(0), orders = [];
    P.forEach(p => {
      const S = [], add = new Array(n).fill(0);
      let prev = value(f, x, S, bg);
      p.forEach(j => { S.push(j); const cur = value(f, x, S, bg); add[j] = cur - prev; prev = cur; });
      add.forEach((a, j) => { phi[j] += a / P.length; });
      orders.push({ order: p, add });
    });
    return { phi, base: value(f, x, [], bg), fx: f(x), orders };
  }

  /* ---------------- seeded random numbers ---------------- */
  function rng(seed) {
    let a = seed >>> 0;
    const u = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const n = () => { let p = 0, q = 0; while (p === 0) p = u(); q = u(); return Math.sqrt(-2 * Math.log(p)) * Math.cos(2 * Math.PI * q); };
    return { u, n };
  }
  function shuffled(arr, r) {
    const a = arr.slice();
    for (let i = a.length - 1; i > 0; i--) { const k = Math.floor(r.u() * (i + 1)); const t = a[i]; a[i] = a[k]; a[k] = t; }
    return a;
  }

  /* ---------------- permutation importance ---------------- */
  // Held-out data: y = 3 x1 + 1.5 x2 + noise (sd 0.5); x3 is unrelated to y. The model uses the true weights.
  function permData(n = 200, seed = 7) {
    const r = rng(seed), X = [], y = [];
    for (let i = 0; i < n; i++) { const x = [r.n(), r.n(), r.n()]; X.push(x); y.push(3 * x[0] + 1.5 * x[1] + 0.5 * r.n()); }
    return { X, y };
  }
  const dot = (w, x) => w.reduce((s, wj, j) => s + wj * x[j], 0);
  const mse = (X, y, w) => X.reduce((s, x, i) => s + (dot(w, x) - y[i]) ** 2, 0) / X.length;
  function shuffleCol(X, j, r) {
    const col = shuffled(X.map(x => x[j]), r);
    return X.map((x, i) => { const z = x.slice(); z[j] = col[i]; return z; });
  }
  // Increase in mean squared error when column j is shuffled, averaged over `reps` shuffles.
  function permImportance(X, y, w, j, reps = 10, seed = 11) {
    const r = rng(seed + 97 * j), m0 = mse(X, y, w);
    let s = 0;
    for (let k = 0; k < reps; k++) s += mse(shuffleCol(X, j, r), y, w) - m0;
    return s / reps;
  }
  // The same data with an exact copy of x1 added as a fourth column (x1, x2, x3, x1 copy).
  const withCopy = X => X.map(x => [x[0], x[1], x[2], x[0]]);

  /* ---------------- LIME in one dimension ---------------- */
  const bb = x => Math.sin(1.6 * x) + 0.35 * x;        // the "black box"
  const bbSlope = x => 1.6 * Math.cos(1.6 * x) + 0.35;
  // LIME's sampling for tabular data draws points from the training distribution (here normal, mean 0, sd 1.5),
  // weights each by an exponential kernel of its distance to x0, and fits a weighted straight line.
  function limeSamples(n, seed) { const r = rng(seed), s = []; for (let i = 0; i < n; i++) s.push(Math.max(-3, Math.min(3, 1.5 * r.n()))); return s; }
  function limeFit(x0, width, xs) {
    let sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    const pts = xs.map(x => { const w = Math.sqrt(Math.exp(-((x - x0) ** 2) / (width * width))); const y = bb(x); sw += w; sx += w * x; sy += w * y; sxx += w * x * x; sxy += w * x * y; return { x, y, w }; });
    const mx = sx / sw, my = sy / sw, vx = sxx / sw - mx * mx, slope = vx > 1e-12 ? (sxy / sw - mx * my) / vx : 0;
    const ess = sw * sw / pts.reduce((s, p) => s + p.w * p.w, 0);       // effective number of points
    return { slope, icpt: my - slope * mx, pts, ess };
  }

  W.c4xplib = { FEAT, BG, MODELS, value, perms, shapley, rng, permData, mse, shuffleCol, permImportance, withCopy, bb, bbSlope, limeSamples, limeFit };
  if (typeof document === 'undefined') return;

  /* ---------------- shared DOM helpers ---------------- */
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const reduced = () => (root.GD && root.GD.reducedMotion) ? root.GD.reducedMotion() : false;
  const fmt = (v, d = 1) => (Math.abs(v) < 0.05 && d === 1 ? 0 : v).toFixed(d).replace('-', '−');
  const sgn = (v, d = 1) => (v >= 0 ? '+' : '') + fmt(v, d);

  if (!document.getElementById('c4xp-style')) {
    const st = document.createElement('style'); st.id = 'c4xp-style';
    st.textContent = `
.c4xp-svg { width: 100%; display: block; }
html.slides .c4xp-svg { max-height: 15em; }
html.slides .c4xp-svg[data-v] { max-height: 13em; }
.c4xp-svg text { font: 500 12.5px var(--ui); fill: var(--ink); }
.c4xp-svg text.sm { font-size: 11px; fill: var(--ink-2); }
.c4xp-svg text.b { font-weight: 700; }
.c4xp-svg .ax { stroke: var(--line); stroke-width: 1; }
.c4xp-svg .guide { stroke: var(--ink-2); stroke-width: 1; stroke-dasharray: 3 3; }
.c4xp-svg .pos { fill: var(--p-rose-soft); stroke: var(--p-rose); stroke-width: 1.5; }
.c4xp-svg .neg { fill: var(--p-blue-soft); stroke: var(--p-blue); stroke-width: 1.5; }
.c4xp-svg .tot { fill: var(--p-slate-soft); stroke: var(--p-slate); stroke-width: 1.5; }
.c4xp-svg text.pos { fill: var(--p-rose); stroke: none; font-weight: 700; }
.c4xp-svg text.neg { fill: var(--p-blue); stroke: none; font-weight: 700; }
.c4xp-seg { display: inline-flex; flex-wrap: wrap; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }
.c4xp-seg button { font: 600 .8em var(--ui); padding: .36em .6em; border: 0; border-right: 1px solid var(--line); background: var(--surface); color: var(--ink); cursor: pointer; }
.c4xp-seg button:last-child { border-right: 0; }
.c4xp-seg button.on { background: var(--p-blue); color: var(--surface); }
.bench p.c4xp-f, html.slides .unit .bench p.c4xp-f { font: 600 .76em var(--mono); color: var(--ink-2); margin: .1em 0 .2em; min-height: 2.5em; }
.c4xp-tbl { width: 100%; border-collapse: collapse; font: 500 .74em var(--mono); color: var(--ink); }
.c4xp-tbl th, .c4xp-tbl td { padding: .12em .4em; text-align: right; border-bottom: 1px solid var(--line); }
.c4xp-tbl th:first-child, .c4xp-tbl td:first-child { text-align: left; font-family: var(--ui); }
.c4xp-tbl tr.avg td { font-weight: 700; border-bottom: 0; color: var(--p-blue); }
.c4xp-msg { font: 400 .84em/1.45 var(--ui); color: var(--ink); background: var(--sunk); border-radius: 8px; padding: .45em .65em; height: 5.9em; overflow: auto; }
html.slides .c4xp-msg { height: 4.7em; font-size: .8em; }
html.slides .c4xp-tbl { font-size: .66em; }
.c4xp-msg b { color: var(--p-blue); }
.c4xp-pills { display: flex; flex-wrap: wrap; gap: .3em; margin: .1em 0 .4em; }
.c4xp-pills span { font: 700 .7em var(--ui); padding: .28em .6em; border-radius: 999px; border: 1.5px solid var(--line); color: var(--ink-2); }
.c4xp-pills span.done { border-color: var(--p-blue); color: var(--p-blue); }
.c4xp-pills span.on { background: var(--p-blue); border-color: var(--p-blue); color: var(--surface); }
.c4xp-two { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: .8em; padding: .7em .8em; }
@container (max-width: 560px) { .c4xp-two { grid-template-columns: minmax(0, 1fr); } }
@media (max-width: 560px) { .c4xp-two { grid-template-columns: minmax(0, 1fr); } }
.c4xp-pad { padding: .1em .8em .8em; }`;
    document.head.appendChild(st);
  }
  function slider(label, min, max, step, val) {
    const id = 'c4xp-' + (++uid);
    return { id, html: `<div class="r"><label for="${id}">${label}</label><output for="${id}">${val}</output></div><input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}">` };
  }

  /* ====================================================================
     c4xpshap: exact Shapley values as a waterfall
     ==================================================================== */
  W.c4xpshap = function (el) {
    const L = W.c4xplib;
    const sl = [slider('Temperature T', -2, 2, 0.5, 2), slider('People P', -2, 2, 0.5, 1), slider('Sunshine S', -2, 2, 0.5, 1)];
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Exact Shapley values')}</b><span class="mini">building power in kW; features in standard deviations from a typical day</span></div>
      <div class="bench-b">
        <div>
          <svg class="c4xp-svg" viewBox="0 0 440 236" role="img" aria-label="Waterfall from the base value to the prediction, one bar per feature"></svg>
          <table class="c4xp-tbl" aria-label="What each feature adds in each order"></table>
        </div>
        <div class="panel">
          <div class="c4xp-seg" role="group" aria-label="Model">${Object.keys(MODELS).map(k => `<button type="button" data-m="${k}">${MODELS[k].name}</button>`).join('')}</div>
          <p class="c4xp-f"></p>
          ${sl.map(s => `<div class="ctl">${s.html}</div>`).join('')}
          <div class="metrics"><div><span>Base value</span><b data-o="base"></b></div><div><span>Sum of φ</span><b data-o="sum"></b></div><div><span>Prediction</span><b data-o="fx"></b></div></div>
          <div class="c4xp-msg" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), ins = sl.map(s => el.querySelector('#' + s.id));
    let mk = 'inter';
    function render() {
      const M = MODELS[mk], x = ins.map(i => +i.value);
      ins.forEach((i, j) => { i.previousElementSibling.querySelector('output').textContent = fmt(x[j]); });
      el.querySelectorAll('[data-m]').forEach(b => b.classList.toggle('on', b.dataset.m === mk));
      $('.c4xp-f').textContent = 'f = ' + M.txt;
      const r = L.shapley(M.f, x, BG);
      // waterfall: rows base, T, P, S, prediction; fixed scale 20..95 kW so the bars never jump in size
      const lo = 10, hi = 95, X0 = 112, X1 = 420, sx = v => X0 + (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo) * (X1 - X0);
      const rows = [], rh = 34, y0 = 14;
      let cum = r.base;
      rows.push(`<text x="104" y="${y0 + 21}" text-anchor="end" class="b">base E[f]</text><rect class="tot" x="${X0}" y="${y0 + 6}" width="${sx(r.base) - X0}" height="22" rx="3"/><text x="${sx(r.base) + 6}" y="${y0 + 21}">${fmt(r.base)}</text>`);
      r.phi.forEach((p, j) => {
        const y = y0 + rh * (j + 1), a = sx(cum), b = sx(cum + p), cls = p >= 0 ? 'pos' : 'neg';
        rows.push(`<line class="guide" x1="${a}" y1="${y - 6}" x2="${a}" y2="${y + 6}"/>`);
        rows.push(`<text x="104" y="${y + 21}" text-anchor="end">${FEAT[j]} = ${fmt(x[j])}</text>`);
        rows.push(`<rect class="${cls}" x="${Math.min(a, b)}" y="${y + 6}" width="${Math.max(1.5, Math.abs(b - a))}" height="22" rx="3"/>`);
        rows.push(`<text class="${cls}" x="${Math.max(a, b) + 6}" y="${y + 21}">${sgn(p)}</text>`);
        cum += p;
      });
      const yf = y0 + rh * 4;
      rows.push(`<line class="guide" x1="${sx(cum)}" y1="${yf - 6}" x2="${sx(cum)}" y2="${yf + 6}"/>`);
      rows.push(`<text x="104" y="${yf + 21}" text-anchor="end" class="b">prediction f(x)</text><rect class="tot" x="${X0}" y="${yf + 6}" width="${sx(r.fx) - X0}" height="22" rx="3"/><text x="${sx(r.fx) + 6}" y="${yf + 21}" class="b">${fmt(r.fx)}</text>`);
      const ticks = [20, 40, 60, 80].map(t => `<line class="ax" x1="${sx(t)}" y1="${y0 + 2}" x2="${sx(t)}" y2="${yf + 32}"/><text class="sm" x="${sx(t)}" y="${yf + 46}" text-anchor="middle">${t}</text>`).join('');
      svg.innerHTML = ticks + rows.join('') + `<text class="sm" x="${X1}" y="${yf + 46}" text-anchor="end">kW</text>`;
      $('.c4xp-tbl').innerHTML = `<tr><th>order</th>${FEAT.map(f => `<th>${f} adds</th>`).join('')}</tr>` +
        r.orders.map(o => `<tr><td>${o.order.map(j => FEAT[j]).join(' → ')}</td>${o.add.map(a => `<td>${sgn(a)}</td>`).join('')}</tr>`).join('') +
        `<tr class="avg"><td>average = φ</td>${r.phi.map(p => `<td>${sgn(p, 2)}</td>`).join('')}</tr>`;
      const sum = r.phi.reduce((s, p) => s + p, 0);
      $('[data-o=base]').textContent = fmt(r.base); $('[data-o=sum]').textContent = sgn(sum); $('[data-o=fx]').textContent = fmt(r.fx);
      const big = r.phi.map((p, j) => [Math.abs(p), j]).sort((a, b) => b[0] - a[0])[0][1];
      const varies = r.orders.some(o => o.add.some((a, j) => Math.abs(a - r.orders[0].add[j]) > 1e-9));
      $('.c4xp-msg').innerHTML = `The bars add up: ${fmt(r.base)} ${r.phi.map(p => (p >= 0 ? '+ ' : '− ') + fmt(Math.abs(p))).join(' ')} = <b>${fmt(r.fx)}</b>. Largest push: <b>${FNAME[big]}</b>. ` +
        (varies ? 'What a feature adds depends on the order it joins in (see the table): that is an interaction, and Shapley values split its credit by averaging over all six orders.'
                : 'Every order gives the same contributions: the model is additive here, so each φ is just that feature\'s own term.');
    }
    el.querySelectorAll('[data-m]').forEach(b => b.onclick = () => { mk = b.dataset.m; render(); });
    ins.forEach(i => { i.oninput = render; });
    render();
    return { redraw() {}, onSlide() {}, destroy() {} };
  };

  /* ====================================================================
     c4xpperm: permutation importance, step by step
     ==================================================================== */
  W.c4xpperm = function (el) {
    const L = W.c4xplib, D = L.permData(), XC = L.withCopy(D.X);
    const W1 = [3, 1.5, 0], W2 = [1.5, 1.5, 0, 1.5];
    const m0 = L.mse(D.X, D.y, W1);
    const imp = [0, 1, 2].map(j => L.permImportance(D.X, D.y, W1, j));
    const impC = [0, 1, 2, 3].map(j => L.permImportance(XC, D.y, W2, j));
    const STEPS = [
      { t: '1 Intact', cap: `<b>The model on held-out data.</b> Each dot is one of 200 held-out rows: true y across, prediction up. The model is ŷ = 3x₁ + 1.5x₂ + 0·x₃, and its mean squared error (MSE) is ${fmt(m0, 2)}.` },
      { t: '2 Shuffle x₁', j: 0, cap: `<b>Shuffle column x₁.</b> Its values stay the same but land on the wrong rows, so the link to y is cut. The dots scatter. Averaged over 10 shuffles the MSE grows by ${fmt(imp[0], 1)}: that increase is the importance of x₁.` },
      { t: '3 Shuffle x₂', j: 1, cap: `<b>Shuffle x₂ instead.</b> Its weight is half as large, so the damage is about a quarter: MSE + ${fmt(imp[1], 1)} on average. The squared error grows with the square of the weight.` },
      { t: '4 Shuffle x₃', j: 2, cap: `<b>Shuffle x₃.</b> The model gives it weight 0, so nothing changes (MSE + ${fmt(imp[2], 2)}). A feature the model ignores has no importance, whatever it means in the world.` },
      { t: '5 Add a copy', j: 0, copy: true, cap: `<b>Add an exact copy of x₁.</b> A model such as ridge regression splits the weight: 1.5 on x₁ and 1.5 on the copy. Shuffling x₁ now costs only ${fmt(impC[0], 1)} and shuffling the copy ${fmt(impC[3], 1)}: each looks about a quarter as important, though together they matter as much as before.` }
    ];
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Permutation importance')}</b><span class="mini">200 held-out rows, 10 shuffles per feature</span></div>
      <div class="c4xp-two">
        <svg class="c4xp-svg" data-v="sc" viewBox="0 0 300 260" role="img" aria-label="Scatter of predicted against true values"></svg>
        <svg class="c4xp-svg" data-v="bar" viewBox="0 0 300 260" role="img" aria-label="Permutation importance of each feature"></svg>
      </div>
      <div class="c4xp-pad">
        <div class="c4xp-pills">${STEPS.map((s, i) => `<span data-s="${i}">${s.t}</span>`).join('')}</div>
        <div class="c4xp-msg" aria-live="polite"></div>
        <div class="btns" style="margin-top:.5em"><button class="btn" data-a="back">Back</button><button class="btn" data-a="next">Next</button><button class="btn primary" data-a="play">Play</button></div>
      </div>`;
    const $ = s => el.querySelector(s);
    let step = 0, timer = 0;
    const scX = v => 30 + (v + 9) / 18 * 260, scY = v => 236 - (v + 9) / 18 * 220;
    function render() {
      const s = STEPS[step];
      let pts = D.X.map((x, i) => [D.y[i], 3 * x[0] + 1.5 * x[1]]);
      if (s.j !== undefined) {
        const r = L.rng(11 + 97 * s.j);            // the first of the shuffles averaged in the importance
        if (s.copy) { const Z = L.shuffleCol(XC, 0, r); pts = Z.map((x, i) => [D.y[i], 1.5 * x[0] + 1.5 * x[1] + 1.5 * x[3]]); }
        else { const Z = L.shuffleCol(D.X, s.j, r); pts = Z.map((x, i) => [D.y[i], 3 * x[0] + 1.5 * x[1]]); }
      }
      const mseNow = pts.reduce((a, p) => a + (p[0] - p[1]) ** 2, 0) / pts.length;
      $('[data-v=sc]').innerHTML = `<line class="ax" x1="30" y1="236" x2="290" y2="236"/><line class="ax" x1="30" y1="16" x2="30" y2="236"/>` +
        `<line class="guide" x1="${scX(-9)}" y1="${scY(-9)}" x2="${scX(9)}" y2="${scY(9)}"/>` +
        pts.map(p => `<circle cx="${scX(Math.max(-9, Math.min(9, p[0]))).toFixed(1)}" cy="${scY(Math.max(-9, Math.min(9, p[1]))).toFixed(1)}" r="2.6" style="fill:var(--p-teal);opacity:.6"/>`).join('') +
        `<text class="sm" x="160" y="254" text-anchor="middle">true y</text><text class="sm" x="12" y="126" transform="rotate(-90 12 126)" text-anchor="middle">prediction</text>` +
        `<text x="38" y="30" class="b">MSE ${fmt(mseNow, 2)}</text>` + (s.j !== undefined ? `<text class="sm" x="38" y="46">this shuffle</text>` : '');
      // bars
      const names = s.copy ? ['x₁', 'x₂', 'x₃', 'x₁ copy'] : ['x₁', 'x₂', 'x₃'];
      const vals = s.copy ? impC : imp;
      const shown = s.copy ? [0, 1, 2, 3] : [0, 1, 2].filter(j => s.j !== undefined && j <= s.j);
      const bw = v => Math.max(0, v) / 20 * 190;
      $('[data-v=bar]').innerHTML = `<text class="b" x="10" y="22">Importance = increase in MSE</text>` +
        names.map((n, j) => {
          const y = 44 + j * 46, on = shown.includes(j), cls = j === 3 || (s.copy && j === 0) ? 'pos' : 'neg';
          return `<text x="60" y="${y + 18}" text-anchor="end">${n}</text><rect class="ax" x="66" y="${y}" width="190" height="26" rx="3" style="fill:var(--sunk)"/>` +
            (on ? `<rect class="${cls}" x="66" y="${y}" width="${bw(vals[j]).toFixed(1)}" height="26" rx="3"/><text x="${(70 + bw(vals[j])).toFixed(1)}" y="${y + 18}" class="b">${fmt(vals[j], vals[j] < 1 ? 2 : 1)}</text>` : '');
        }).join('') + (s.copy ? `<text class="sm" x="10" y="246">before the copy, x₁ alone: ${fmt(imp[0], 1)}</text>` : '');
      $('.c4xp-msg').innerHTML = s.cap;
      el.querySelectorAll('[data-s]').forEach((p, i) => { p.classList.toggle('on', i === step); p.classList.toggle('done', i < step); });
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
    render();
    return { redraw() {}, onSlide() {}, destroy() { stop(); } };
  };

  /* ====================================================================
     c4xplime: a weighted line around one point
     ==================================================================== */
  W.c4xplime = function (el) {
    const L = W.c4xplib;
    const s0 = slider('Point to explain x₀', -2.5, 2.5, 0.1, 0.4), s1 = slider('Kernel width', 0.1, 3, 0.05, 0.75), s2 = slider('Samples', 10, 200, 10, 40);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'LIME in one dimension')}</b><span class="mini">black box f(x) = sin(1.6x) + 0.35x</span></div>
      <div class="bench-b">
        <svg class="c4xp-svg" viewBox="0 0 440 300" role="img" aria-label="The black-box curve, the weighted samples and LIME's fitted line"></svg>
        <div class="panel">
          <div class="ctl">${s0.html}</div><div class="ctl">${s1.html}</div><div class="ctl">${s2.html}</div>
          <div class="btns"><button class="btn" data-a="new">New sample</button></div>
          <div class="metrics"><div><span>LIME slope</span><b data-o="lime"></b></div><div><span>True local slope</span><b data-o="true"></b></div><div><span>Points that count</span><b data-o="ess"></b></div></div>
          <div class="c4xp-msg" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), i0 = el.querySelector('#' + s0.id), i1 = el.querySelector('#' + s1.id), i2 = el.querySelector('#' + s2.id);
    let seed = 1;
    const X = v => 30 + (v + 3) / 6 * 400, Y = v => 150 - v * 60;
    function render() {
      const x0 = +i0.value, wd = +i1.value, n = +i2.value;
      i0.previousElementSibling.querySelector('output').textContent = fmt(x0, 1);
      i1.previousElementSibling.querySelector('output').textContent = wd.toFixed(2);
      i2.previousElementSibling.querySelector('output').textContent = n;
      const fit = L.limeFit(x0, wd, L.limeSamples(n, seed)), ts = L.bbSlope(x0);
      let curve = '';
      for (let k = 0; k <= 120; k++) { const x = -3 + k / 20; curve += (k ? 'L' : 'M') + X(x).toFixed(1) + ',' + Y(L.bb(x)).toFixed(1); }
      const ln = (sl, b) => `x1="${X(-3)}" y1="${Y(sl * -3 + b).toFixed(1)}" x2="${X(3)}" y2="${Y(sl * 3 + b).toFixed(1)}"`;
      const clip = `<clipPath id="c4xp-clip-${s0.id}"><rect x="30" y="10" width="400" height="260"/></clipPath>`;
      $('svg').innerHTML = clip + `<line class="ax" x1="30" y1="${Y(0)}" x2="430" y2="${Y(0)}"/>` +
        [-3, -2, -1, 0, 1, 2, 3].map(t => `<text class="sm" x="${X(t)}" y="290" text-anchor="middle">${fmt(t, 0)}</text>`).join('') +
        `<g clip-path="url(#c4xp-clip-${s0.id})">` +
        `<path d="${curve}" style="fill:none;stroke:var(--ink);stroke-width:2.2"/>` +
        fit.pts.map(p => `<circle cx="${X(p.x).toFixed(1)}" cy="${Y(p.y).toFixed(1)}" r="${(2 + 7 * p.w).toFixed(1)}" style="fill:var(--p-gold);fill-opacity:${(0.15 + 0.6 * p.w).toFixed(2)};stroke:var(--p-gold);stroke-width:1"/>`).join('') +
        `<line ${ln(ts, L.bb(x0) - ts * x0)} style="stroke:var(--p-teal);stroke-width:2;stroke-dasharray:6 4"/>` +
        `<line ${ln(fit.slope, fit.icpt)} style="stroke:var(--p-rose);stroke-width:3"/></g>` +
        `<line class="guide" x1="${X(x0)}" y1="10" x2="${X(x0)}" y2="270"/><circle cx="${X(x0)}" cy="${Y(L.bb(x0))}" r="6" style="fill:var(--p-rose);stroke:var(--surface);stroke-width:2"/>` +
        `<text x="38" y="26" class="b" style="fill:var(--p-rose)">LIME line</text><text x="38" y="44" class="b" style="fill:var(--p-teal)">true tangent</text><text x="38" y="62" class="b" style="fill:var(--p-gold)">samples (size = weight)</text>`;
      $('[data-o=lime]').textContent = fmt(fit.slope, 2); $('[data-o=true]').textContent = fmt(ts, 2); $('[data-o=ess]').textContent = fit.ess.toFixed(1);
      const err = Math.abs(fit.slope - ts);
      let msg;
      if (fit.ess < 4) msg = `<b>Too narrow.</b> Only about ${fit.ess.toFixed(1)} samples carry weight, so the line depends on which few points happened to land near x₀. Press New sample and watch it jump.`;
      else if (err < 0.25) msg = `<b>Faithful here.</b> The weighted line follows the curve near x₀: its slope ${fmt(fit.slope, 2)} is close to the true ${fmt(ts, 2)}.`;
      else if (wd > 1.2) msg = `<b>Too wide.</b> Far-away samples count almost as much as near ones, so the line describes the whole curve, not the neighborhood of x₀.`;
      else msg = `<b>Not faithful.</b> The curve bends inside the window, so no single line matches it. LIME's slope (${fmt(fit.slope, 2)}) and the true local slope (${fmt(ts, 2)}) disagree.`;
      $('.c4xp-msg').innerHTML = msg;
    }
    [i0, i1, i2].forEach(i => { i.oninput = render; });
    $('[data-a=new]').onclick = () => { seed++; render(); };
    render();
    return { redraw() {}, onSlide() {}, destroy() {} };
  };
})();
