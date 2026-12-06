/* Regression lab (#play-regression): seven regression methods on 1-D points you can drag, add and erase.
   One model, two overlaid, or two side by side; a lower panel shows residuals, coefficient paths (drag λ),
   a bias–variance experiment, or error against complexity. The Inspector explains any point, any place on the
   x axis, any coefficient and any complexity setting from the fitted objects in regression-algo.js. */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.regression, F = PG.fmt;
  const T = Object.assign({}, PG.tex, { n: (x, d) => (x == null || Number.isNaN(x) ? '\\mathrm{n/a}' : PG.tex.n(x, d)) });
  const BOX = { x0: -1.06, x1: 1.06, y0: -1.75, y1: 1.75 };
  const ORDER = ['ols', 'ridge', 'lasso', 'enet', 'huber', 'knn', 'tree'];
  const LIN = { ols: 1, ridge: 1, lasso: 1, enet: 1, huber: 1 }, PEN = { ridge: 1, lasso: 1, enet: 1 };
  const DEF = { method: 'ols', basis: 'poly', degree: 3, centers: 8, width: 0.25, lambda: 0.01, rho: 0.5, epsilon: 1.35, alpha: 1e-4, k: 5, weights: 'uniform', maxDepth: 3, minLeaf: 1 };
  const SEGS = { basis: 1, weights: 1, method: 1 };
  const relevant = h => ['method'].concat(LIN[h.method] ? ['basis'].concat(h.basis === 'rbf' ? ['centers', 'width'] : ['degree']) : [],
    PEN[h.method] ? ['lambda'] : [], h.method === 'enet' ? ['rho'] : [], h.method === 'huber' ? ['epsilon', 'alpha'] : [],
    h.method === 'knn' ? ['k', 'weights'] : [], h.method === 'tree' ? ['maxDepth', 'minLeaf'] : []);
  const logS = (lo, hi) => ({ min: Math.round(Math.log10(lo) * 20), max: Math.round(Math.log10(hi) * 20), map: v => +Math.pow(10, v / 20).toPrecision(2), unmap: v => Math.round(Math.log10(v) * 20) });
  const short = h => { const m = A.METHODS[h.method].name; if (!LIN[h.method]) return h.method === 'knn' ? `k-NN (k = ${h.k})` : `Tree (depth ${h.maxDepth})`; return m + (h.basis === 'rbf' ? `, ${h.centers} RBFs` : h.degree > 1 ? `, degree ${h.degree}` : ''); };

  PG.register('regression', function (body, api) {
    const P = api.params;
    const st = {
      preset: A.PRESETS[P.d] || P.d === 'draw' ? P.d : 'outliers', n: +P.n || 30, noise: P.noise != null ? +P.noise : 0.2, seed: +P.seed || 1,
      view: ['one', 'overlay', 'side'].includes(P.view) ? P.view : 'overlay', panel: ['resid', 'coef', 'bv', 'cx'].includes(P.panel) ? P.panel : 'resid',
      mode: 'inspect', hp: { A: Object.assign({}, DEF, { method: 'ols', degree: 1 }), B: Object.assign({}, DEF, { method: 'huber', degree: 1 }) },
      show: { truth: true, resid: true, terms: false, band: false }, R: 50, fixedX: false
    };
    for (const s of ['A', 'B']) for (const k of Object.keys(DEF)) {
      const v = P[s.toLowerCase() + '_' + k]; if (v == null) continue;
      if (k === 'method') { if (ORDER.includes(v)) st.hp[s].method = v; } else st.hp[s][k] = SEGS[k] ? v : +v;
    }
    let X = [], Y = [], fit = { A: null, B: null }, dragI = -1, dragging = false, dataVer = 0;
    const cache = { path: null, bv: null, cx: null };
    const ctl = { A: {}, B: {} };

    /* ---------- layout and controls ---------- */
    const L = PG.layout(body);
    if (!document.getElementById('rg-style')) {
      const s = document.createElement('style'); s.id = 'rg-style';
      s.textContent = '.pg-stage.rg-stage{grid-template-rows:minmax(0,1.55fr) minmax(0,1fr)}.pg-stage.rg-side{grid-template-columns:1fr 1fr}.pg-stage.rg-side .rg-panel{grid-column:1/-1}'
        + '.rg-dot{font:700 1em var(--ui);color:var(--c);white-space:nowrap}.rg-two{border-top:2px solid var(--line);margin-top:.8em;padding-top:.5em}'
        + '@media (max-width:760px){.pg-stage.rg-stage{grid-template-rows:auto}.pg-stage.rg-side{grid-template-columns:1fr}.pg-stage .pg-cv.rg-panel{min-height:62vw}}';
      document.head.appendChild(s);
    }
    const gData = PG.ui.group(L.rail, 'Data');
    PG.ui.select(gData, { label: 'Preset', value: st.preset, options: Object.entries(A.PRESETS).concat([['draw', 'Draw your own (empty)']]), onChange: v => { st.preset = v; newData(); } });
    PG.ui.slider(gData, { label: 'Points', min: 5, max: 150, step: 5, value: st.n, onChange: v => { st.n = v; newData(); } });
    PG.ui.slider(gData, { label: 'Noise σ', min: 0, max: 0.6, step: 0.02, value: st.noise, fmt: v => v.toFixed(2), onChange: v => { st.noise = v; newData(); } });
    PG.ui.buttons(gData, [{ label: 'New sample', onClick: () => { st.seed++; newData(); } }]);
    PG.ui.seg(gData, { label: 'Clicking the plot', value: 'inspect', options: [['inspect', 'Inspect', 'Click to explain; drag a point to move it'], ['add', '+ Add', 'Click to add a point'], ['erase', 'Erase', 'Click a point to remove it']], onChange: v => { st.mode = v; } });

    const gView = PG.ui.group(L.rail, 'View');
    PG.ui.seg(gView, { label: 'Models', value: st.view, options: [['one', 'One'], ['overlay', 'Two, overlaid'], ['side', 'Side by side']], onChange: v => { st.view = v; insp.pin(null); buildStage(); syncRail(); refit(); } });
    PG.ui.seg(gView, { label: 'Lower panel', value: st.panel, options: [['resid', 'Residuals'], ['coef', 'Coefficients'], ['bv', 'Bias–variance'], ['cx', 'Error vs complexity']], onChange: v => { st.panel = v; insp.pin(null); save(); computePanel(); draw(); insp.refresh(); } });
    const gA = PG.ui.group(L.rail, 'Model'), gB = PG.ui.group(L.rail, 'Second model');
    const gShow = PG.ui.group(L.rail, 'Show');
    PG.ui.check(gShow, { label: 'True curve (dashed)', value: st.show.truth, onChange: v => { st.show.truth = v; draw(); } });
    PG.ui.check(gShow, { label: 'Noise band ±2σ', value: st.show.band, onChange: v => { st.show.band = v; draw(); } });
    PG.ui.check(gShow, { label: 'Residuals as segments', value: st.show.resid, onChange: v => { st.show.resid = v; draw(); } });
    PG.ui.check(gShow, { label: 'Each term β·z(x) (linear models)', value: st.show.terms, onChange: v => { st.show.terms = v; draw(); } });
    const met = PG.ui.metrics(L.rail, ['Train MSE', '5-fold CV MSE', 'Test MSE']);
    const metNote = PG.ui.note(L.rail, '');

    function modelControls(slot) {
      const g = slot === 'A' ? gA : gB, h = st.hp[slot];
      g.innerHTML = ''; ctl[slot] = {};
      PG.el(g, 'h3', 'pg-gh', slot === 'A' ? (st.view === 'one' ? 'Model' : 'Model A (blue)') : 'Model B (orange)');
      PG.ui.select(g, { label: 'Method', value: h.method, options: ORDER.map(k => [k, A.METHODS[k].name]), onChange: v => { h.method = v; modelControls(slot); refit(); } });
      const keys = relevant(h);
      if (keys.includes('basis')) PG.ui.seg(g, { label: 'Features φ(x)', value: h.basis, options: [['poly', 'Polynomial'], ['rbf', 'Radial basis']], onChange: v => { h.basis = v; modelControls(slot); refit(); } });
      const sl = (key, o) => { ctl[slot][key] = PG.ui.slider(g, Object.assign({ value: h[key], onInput: v => { h[key] = v; refitSoon(); } }, o)); };
      if (keys.includes('degree')) sl('degree', { label: 'Polynomial degree', min: 1, max: 12 });
      if (keys.includes('centers')) sl('centers', { label: 'Basis functions', min: 2, max: 20 });
      if (keys.includes('width')) sl('width', { label: 'Width s', min: 0.05, max: 0.8, step: 0.01, fmt: v => v.toFixed(2) });
      if (keys.includes('lambda')) sl('lambda', Object.assign({ label: 'Penalty λ', fmt: v => v.toPrecision(2) }, logS(1e-5, 3)));
      if (keys.includes('rho')) sl('rho', { label: 'L1 share ρ', min: 0.05, max: 0.95, step: 0.05, fmt: v => v.toFixed(2) });
      if (keys.includes('epsilon')) sl('epsilon', { label: 'Huber threshold ε', min: 1, max: 3, step: 0.05, fmt: v => v.toFixed(2) });
      if (keys.includes('alpha')) sl('alpha', Object.assign({ label: 'L2 penalty α', fmt: v => v.toPrecision(2) }, logS(1e-5, 1)));
      if (keys.includes('k')) sl('k', { label: 'Neighbors k', min: 1, max: 40 });
      if (keys.includes('weights')) PG.ui.seg(g, { label: 'Average', value: h.weights, options: [['uniform', 'Equal'], ['distance', '1 / distance']], onChange: v => { h.weights = v; refit(); } });
      if (keys.includes('maxDepth')) sl('maxDepth', { label: 'Maximum depth', min: 1, max: 10 });
      if (keys.includes('minLeaf')) sl('minLeaf', { label: 'Minimum points per leaf', min: 1, max: 15 });
      if (LIN[h.method]) PG.ui.note(g, 'Features are standardized (mean 0, variance 1) before fitting, so the penalty treats them alike.');
    }
    function syncRail() { gB.hidden = st.view === 'one'; modelControls('A'); if (st.view !== 'one') modelControls('B'); }

    /* ---------- stage ---------- */
    let mains = [], panel = null;
    function buildStage() {
      L.stage.innerHTML = '';
      L.stage.className = 'pg-stage rg-stage' + (st.view === 'side' ? ' rg-side' : '');
      const slots = st.view === 'side' ? ['A', 'B'] : ['A'];
      mains = slots.map(s => { const c = PG.canvas(L.stage, { label: 'The data, the fitted curves and their residuals', drag: true }); return { c, slot: s }; });
      panel = PG.canvas(L.stage, { label: 'Lower panel: residuals, coefficients, bias and variance, or error against complexity', cls: 'rg-panel', drag: true });
      mains.forEach(attachMain); attachPanel();
    }

    /* ---------- data and fitting ---------- */
    function newData() {
      if (st.preset === 'draw') { X = []; Y = []; }
      else { const D = A.makeData(st.preset, { n: st.n, noise: st.noise, seed: st.seed }); X = D.x; Y = D.y; }
      dataVer++; insp.pin(null); refit();
    }
    const truthPreset = () => (st.preset === 'draw' ? 'linear' : st.preset);
    let saveT = 0;
    function save() { clearTimeout(saveT); saveT = setTimeout(saveNow, 350); }
    function saveNow() {
      const o = { d: st.preset, n: st.n, noise: st.noise, seed: st.seed, view: st.view, panel: st.panel };
      for (const s of st.view === 'one' ? ['A'] : ['A', 'B']) for (const k of relevant(st.hp[s])) o[s.toLowerCase() + '_' + k] = st.hp[s][k];
      api.save(o);
    }
    function fitOne(h, x, y, quick) {
      x = x || X; y = y || Y;
      if (x.length < 2) return { err: 'Add at least two points (choose "+ Add" and click the plot).' };
      try {
        const q = Object.assign({}, h, { maxIt: quick ? 400 : 1500, tol: 1e-10 });
        if (h.method === 'lasso' || h.method === 'enet') q.maxIt = quick ? 3000 : 20000;
        const t0 = performance.now(), m = A.fit(x, y, q); m.ms = performance.now() - t0; m.hp = h; return m;
      } catch (e) { return { err: 'This model could not be fitted to these points (' + e.message + ').' }; }
    }
    let soon = 0;
    function refitSoon() { cancelAnimationFrame(soon); soon = requestAnimationFrame(() => refit(true)); }
    function refit(quick) {
      fit.A = fitOne(st.hp.A, null, null, quick || dragging);
      fit.B = st.view === 'one' ? null : fitOne(st.hp.B, null, null, quick || dragging);
      save(); metrics(!dragging); schedulePanel(); draw(); insp.refresh();
    }
    let testSet = null;
    function metrics(full) {
      const m = fit.A;
      if (!m || m.err) { met.set('–', '–', '–'); metNote.textContent = m ? m.err : ''; return; }
      if (!testSet || testSet.key !== truthPreset() + st.noise) testSet = Object.assign(A.makeData(truthPreset(), { n: 300, noise: st.noise, seed: 99991, clean: true }), { key: truthPreset() + st.noise });
      const cv = full && X.length >= 5 ? A.cvMSE(X, Y, Object.assign({}, st.hp.A, { maxIt: 400, tol: 1e-8 }), 5, 5) : NaN;
      met.set(F(A.mse(m, X, Y), 4), full ? (X.length >= 5 ? F(cv, 4) : 'need 5') : '…', F(A.mse(m, testSet.x, testSet.y), 4));
      let note = `${st.view === 'one' ? '' : 'Model A: '}${A.METHODS[m.method].name}, fitted in ${m.ms < 1 ? '<1' : m.ms.toFixed(0)} ms. Effective degrees of freedom ${F(m.df, 1)}. `;
      if (m.converged === false) note += 'The solver stopped at its iteration cap before full convergence; the fit shown is close but not exact. ';
      if (m.minNorm) note += 'More features than points: the least-squares answer is not unique, so the minimum-norm one is shown. ';
      if (m.method === 'lasso' || m.method === 'enet') note += `${m.nonzero} of ${m.p} coefficients are nonzero. `;
      if (m.method === 'huber') note += `Fitted scale σ = ${F(m.sigma, 3)}; ${m.weights.filter(w => w < 1).length} points are down-weighted. `;
      note += st.preset === 'draw' ? 'The test set comes from the linear preset.' : 'Test points are fresh draws from the true curve.';
      metNote.textContent = note;
    }

    /* ---------- lower-panel computations (only for the open panel, after edits settle) ---------- */
    let pTimer = 0;
    function schedulePanel() { clearTimeout(pTimer); pTimer = setTimeout(() => { computePanel(); draw(); insp.refresh(); }, dragging ? 260 : st.panel === 'bv' || st.panel === 'cx' ? 220 : 30); }
    const keyOf = (h, extra) => JSON.stringify(relevant(h).map(k => h[k])) + '|' + extra;
    function computePanel() {
      const h = st.hp.A;
      if (st.panel === 'coef' && PEN[h.method] && X.length >= 2) {
        const hk = Object.assign({}, h, { lambda: 0 }), key = keyOf(hk, dataVer + ':' + X.length + ':' + (dragging ? 'd' : ''));
        if (!cache.path || cache.path.key !== key) { try { cache.path = Object.assign(A.coefPath(X, Y, h, A.lambdaGrid(dragging ? 31 : 61)), { key }); } catch (e) { cache.path = null; } }
      }
      if (st.panel === 'bv' && st.preset !== 'draw') {
        const extra = [st.preset, st.n, st.noise, st.seed, st.R, st.fixedX].join(','), grid = Array.from({ length: 101 }, (_, i) => -1 + i / 50);
        const run = hh => A.biasVariance(st.preset, hh, { n: st.n, noise: st.noise, R: st.R, seed: st.seed, grid, fixedX: st.fixedX });
        const kA = keyOf(st.hp.A, extra), kB = st.view === 'one' ? '' : keyOf(st.hp.B, extra);
        if (!cache.bv || cache.bv.kA !== kA) cache.bv = { kA, A: run(st.hp.A), kB: '', B: null };
        if (kB && cache.bv.kB !== kB) { cache.bv.kB = kB; cache.bv.B = run(st.hp.B); }
        if (!kB) { cache.bv.kB = ''; cache.bv.B = null; }
      }
      if (st.panel === 'cx' && X.length >= 2) {
        const key = keyOf(Object.assign({}, h, { degree: 0, centers: 0, k: 0, maxDepth: 0 }), dataVer + ':' + X.length + ':' + truthPreset() + st.noise);
        if (!cache.cx || cache.cx.key !== key) cache.cx = Object.assign(A.complexityCurve(X, Y, h, { preset: truthPreset(), noise: st.noise }), { key });
      }
    }
    const dirty = () => { dataVer++; };

    /* ---------- drawing ---------- */
    const slotCol = (s, C) => (s === 'B' ? C.orange : C.blue);
    function curve(ctx, v, f, col, lw, dash) {
      ctx.beginPath(); let started = false;
      for (let px = v.X(-1); px <= v.X(1) + 0.5; px += 2) { const x = v.ix(px), yv = f(x); if (!isFinite(yv)) { started = false; continue; } const py = Math.max(-50, Math.min(v.h + 50, v.Y(yv))); started ? ctx.lineTo(px, py) : ctx.moveTo(px, py); started = true; }
      ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.setLineDash(dash || []); ctx.stroke(); ctx.setLineDash([]);
    }
    function axes(ctx, v, C, xl) {
      ctx.strokeStyle = C.line; ctx.lineWidth = 1;
      for (const t of [-1, -0.5, 0, 0.5, 1]) { ctx.beginPath(); ctx.moveTo(v.X(t), 0); ctx.lineTo(v.X(t), v.h); ctx.globalAlpha = t === 0 ? 0.9 : 0.4; ctx.stroke(); ctx.globalAlpha = 1; PG.text(ctx, String(t), v.X(t) + 3, v.h - 8, { C, size: 10, color: C.ink2 }); }
      if (xl) PG.text(ctx, xl, v.w - 6, v.h - 8, { C, size: 10.5, align: 'right', color: C.ink2 });
    }
    function selX() { const s = insp.active(); if (!s) return null; if (s.kind === 'q') return s.x; if (s.kind === 'pt' && X[s.id] != null) return X[s.id]; return null; }
    function drawMain(o, C) {
      const { ctx, w, h } = o.c.fit(), v = PG.view(BOX, w, h, { pad: 8 });
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
      axes(ctx, v, C, 'x');
      ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(0, v.Y(0)); ctx.lineTo(w, v.Y(0)); ctx.stroke();
      const tp = truthPreset(), slots = st.view === 'overlay' ? ['A', 'B'] : [o.slot], m0 = fit[o.slot];
      if (st.show.band && st.preset !== 'draw') {
        ctx.beginPath(); for (let px = v.X(-1); px <= v.X(1); px += 3) { const x = v.ix(px); ctx.lineTo(px, v.Y(A.trueF(tp, x) + 2 * A.noiseSd(tp, x, st.noise))); }
        for (let px = v.X(1); px >= v.X(-1); px -= 3) { const x = v.ix(px); ctx.lineTo(px, v.Y(A.trueF(tp, x) - 2 * A.noiseSd(tp, x, st.noise))); }
        ctx.closePath(); ctx.fillStyle = PG.rgba(C.green, 0.1); ctx.fill();
      }
      // bias–variance fan: one thin curve per resampled training set
      if (st.panel === 'bv' && cache.bv) for (const s of slots) {
        const b = s === 'A' ? cache.bv.A : cache.bv.B; if (!b) continue;
        const col = slotCol(s, C);
        ctx.lineWidth = 1; ctx.strokeStyle = PG.rgba(col, Math.max(0.05, 3 / b.R));
        for (const pr of b.preds) { ctx.beginPath(); pr.forEach((yv, j) => { const px = v.X(b.grid[j]), py = Math.max(-50, Math.min(h + 50, v.Y(yv))); j ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }); ctx.stroke(); }
        ctx.beginPath(); b.mean.forEach((yv, j) => { const px = v.X(b.grid[j]), py = v.Y(yv); j ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }); ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.setLineDash([7, 4]); ctx.stroke(); ctx.setLineDash([]);
      }
      if (st.show.truth && st.preset !== 'draw') curve(ctx, v, x => A.trueF(tp, x), C.green, 2, [5, 4]);
      const q = selX(), sel = insp.active();
      // what the model looks like inside at the inspected place
      if (m0 && !m0.err && q != null) {
        if (m0.kind === 'tree') { const lf = m0.leafOf(q), lo = Math.max(-1.06, lf.lo), hi = Math.min(1.06, lf.hi); ctx.fillStyle = PG.rgba(C.purple, 0.12); ctx.fillRect(v.X(lo), 0, v.X(hi) - v.X(lo), h); }
        if (m0.kind === 'knn') { const nb = m0.neighbors(q), lo = Math.min(...nb.map(t => X[t.i])), hi = Math.max(...nb.map(t => X[t.i])); ctx.fillStyle = PG.rgba(C.purple, 0.1); ctx.fillRect(v.X(lo), 0, Math.max(2, v.X(hi) - v.X(lo)), h); }
      }
      if (st.show.terms) for (const s of slots) {
        const m = fit[s]; if (!m || m.err || m.kind !== 'linear') continue;
        m.beta.forEach((b, j) => curve(ctx, v, x => b * (m.fm.phi(x)[j] - m.mu[j]) / m.sd[j], PG.rgba(C.P[(j + 2) % 8], 0.75), 1.2));
        curve(ctx, v, () => m.b0, PG.rgba(C.ink2, 0.6), 1, [2, 3]);
      }
      if (st.show.resid) { const m = m0; if (m && !m.err) { ctx.lineWidth = 1.3; ctx.strokeStyle = PG.rgba(C.rose, 0.75); X.forEach((x, i) => { ctx.beginPath(); ctx.moveTo(v.X(x), v.Y(Y[i])); ctx.lineTo(v.X(x), v.Y(m.fitted[i])); ctx.stroke(); }); } }
      for (const s of slots) { const m = fit[s]; if (m && !m.err) curve(ctx, v, m.predict, slotCol(s, C), s === o.slot ? 2.8 : 2.4); }
      // points: size by leverage, halo by Cook's distance (least squares), fill by Huber weight
      const lev = m0 && !m0.err && m0.lev && (m0.method === 'ols' || m0.method === 'ridge') ? m0.lev : null, cook = m0 && !m0.err ? m0.cook : null, hw = m0 && !m0.err && m0.method === 'huber' ? m0.weights : null;
      const cut = 4 / Math.max(1, X.length), selP = sel && sel.kind === 'pt' ? sel.id : -1;
      let nb = null; if (m0 && !m0.err && q != null && m0.kind === 'knn') nb = new Set(m0.neighbors(q).map(t => t.i));
      let mem = null; if (m0 && !m0.err && q != null && m0.kind === 'tree') mem = new Set(m0.members(m0.leafOf(q)));
      X.forEach((x, i) => {
        const px = v.X(x), py = v.Y(Y[i]), r = lev ? Math.min(13, 3.4 + 10 * lev[i]) : 4.4;
        if (cook && cook[i] > cut) { ctx.beginPath(); ctx.arc(px, py, r + 3.5, 0, 7); ctx.strokeStyle = PG.rgba(C.rose, 0.9); ctx.lineWidth = Math.min(6, 1.5 + 1.5 * cook[i] / cut); ctx.stroke(); }
        ctx.beginPath(); ctx.arc(px, py, r, 0, 7);
        ctx.fillStyle = hw ? PG.rgba(C.slate, 0.15 + 0.8 * hw[i]) : (nb && nb.has(i)) || (mem && mem.has(i)) ? C.purple : C.slate; ctx.fill();
        ctx.strokeStyle = hw && hw[i] < 1 ? C.slate : PG.rgba(C.surface, 0.9); ctx.lineWidth = 1.2; ctx.stroke();
        if (i === selP || i === dragI) { ctx.beginPath(); ctx.arc(px, py, r + 6, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.stroke(); }
      });
      if (q != null) {
        ctx.strokeStyle = PG.rgba(C.purple, 0.7); ctx.lineWidth = 1.2; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(v.X(q), 0); ctx.lineTo(v.X(q), h); ctx.stroke(); ctx.setLineDash([]);
        for (const s of slots) { const m = fit[s]; if (!m || m.err) continue; const yq = m.predict(q); ctx.beginPath(); ctx.arc(v.X(q), v.Y(yq), 5.5, 0, 7); ctx.fillStyle = C.surface; ctx.fill(); ctx.strokeStyle = slotCol(s, C); ctx.lineWidth = 2.6; ctx.stroke(); }
        if (nb) m0.neighbors(q).forEach(t => { ctx.beginPath(); ctx.moveTo(v.X(q), v.Y(m0.predict(q))); ctx.lineTo(v.X(X[t.i]), v.Y(Y[t.i])); ctx.strokeStyle = PG.rgba(C.purple, 0.6); ctx.lineWidth = 1.2; ctx.stroke(); });
      }
      // legend
      let ly = 14;
      for (const s of slots) { const m = fit[s]; PG.text(ctx, (st.view === 'one' ? '' : s + ' · ') + short(st.hp[s]), 10, ly, { C, bold: true, size: 12.5, halo: true, color: slotCol(s, C) }); ly += 17; }
      if (st.show.truth && st.preset !== 'draw') PG.text(ctx, '- - true curve f(x)', 10, ly, { C, size: 11, halo: true, color: C.green });
      if (lev) PG.text(ctx, 'point size = leverage' + (cook ? ' · red ring: Cook\'s D > 4/n' : ''), w - 8, 14, { C, size: 10.5, halo: true, align: 'right', color: C.ink2 });
      if (hw) PG.text(ctx, 'faded points = down-weighted by Huber', w - 8, 14, { C, size: 10.5, halo: true, align: 'right', color: C.ink2 });
      if (m0 && m0.err) PG.text(ctx, m0.err, w / 2, h / 2, { C, align: 'center', size: 13, halo: true, color: C.ink2 });
      o.v = v;
    }

    function panelView(c) { const f = c.fit(); return f; }
    function drawPanel(C) {
      if (!panel || !panel.visible()) return;
      const { ctx, w, h } = panelView(panel);
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
      panel.pv = null;
      const msg = t => PG.text(ctx, t, w / 2, h / 2, { C, align: 'center', size: 12.5, color: C.ink2 });
      const mA = fit.A;
      if (!mA || mA.err) return msg('Add points to fit a model.');
      if (st.panel === 'resid') {
        const slots = st.view === 'one' ? ['A'] : ['A', 'B'], ms = slots.map(s => fit[s]).filter(m => m && !m.err);
        let mx = 0.3; ms.forEach(m => m.resid.forEach(r => (mx = Math.max(mx, Math.abs(r)))));
        const v = PG.view({ x0: BOX.x0, x1: BOX.x1, y0: -mx * 1.15, y1: mx * 1.15 }, w, h, { pad: 8 }); panel.pv = v;
        axes(ctx, v, C, 'x'); ctx.strokeStyle = C.ink2; ctx.beginPath(); ctx.moveTo(0, v.Y(0)); ctx.lineTo(w, v.Y(0)); ctx.stroke();
        if (mA.method === 'huber') { ctx.setLineDash([4, 3]); ctx.strokeStyle = PG.rgba(C.blue, 0.6); for (const sgn of [1, -1]) { ctx.beginPath(); ctx.moveTo(0, v.Y(sgn * mA.epsilon * mA.sigma)); ctx.lineTo(w, v.Y(sgn * mA.epsilon * mA.sigma)); ctx.stroke(); } ctx.setLineDash([]); PG.text(ctx, '±εσ: beyond these lines a residual counts linearly', w - 8, v.Y(mA.epsilon * mA.sigma) - 8, { C, size: 10, align: 'right', halo: true, color: C.blue }); }
        const sel = insp.active(), selP = sel && sel.kind === 'pt' ? sel.id : -1;
        slots.forEach((s, si) => { const m = fit[s]; if (!m || m.err) return; const dx = slots.length > 1 ? (si ? 2.5 : -2.5) : 0, col = slotCol(s, C);
          X.forEach((x, i) => { const px = v.X(x) + dx, py = v.Y(m.resid[i]); ctx.beginPath(); ctx.moveTo(px, v.Y(0)); ctx.lineTo(px, py); ctx.strokeStyle = PG.rgba(col, 0.7); ctx.lineWidth = 1.6; ctx.stroke(); ctx.beginPath(); ctx.arc(px, py, i === selP ? 5.5 : 3.2, 0, 7); ctx.fillStyle = col; ctx.fill(); }); });
        PG.text(ctx, 'Residuals y − ŷ at each x' + (slots.length > 1 ? ' (blue A, orange B)' : ''), 10, 13, { C, bold: true, size: 11.5, halo: true, color: C.ink2 });
        return;
      }
      if (st.panel === 'coef') {
        if (PEN[mA.method]) {
          const pth = cache.path; if (!pth || !pth.B[0] || pth.B[0].length !== mA.p) return msg('Computing the path…');
          let lo = 0, hi = 0; pth.B.forEach(b => b.forEach(c => { lo = Math.min(lo, c); hi = Math.max(hi, c); }));
          const pad = 0.08 * (hi - lo || 1), l0 = Math.log10(A.LAM_RANGE[0]), l1 = Math.log10(A.LAM_RANGE[1]);
          const v = PG.view({ x0: l0, x1: l1, y0: lo - pad, y1: hi + pad }, w, h, { pad: 10 }); panel.pv = v;
          ctx.strokeStyle = C.line; ctx.lineWidth = 1; for (let t = Math.ceil(l0); t <= l1; t++) { ctx.beginPath(); ctx.moveTo(v.X(t), 0); ctx.lineTo(v.X(t), h); ctx.stroke(); PG.text(ctx, '10' + (t < 0 ? '⁻' : '') + '⁰¹²³⁴⁵'[Math.abs(t)], v.X(t) + 3, h - 8, { C, size: 10, color: C.ink2 }); }
          ctx.beginPath(); ctx.moveTo(0, v.Y(0)); ctx.lineTo(w, v.Y(0)); ctx.strokeStyle = C.ink2; ctx.stroke();
          const sel = insp.active(), sj = sel && sel.kind === 'coef' ? sel.id : -1;
          for (let j = 0; j < pth.B[0].length; j++) { ctx.beginPath(); pth.lams.forEach((lm, t) => { const px = v.X(Math.log10(lm)), py = v.Y(pth.B[t][j]); t ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }); ctx.strokeStyle = C.P[(j + 2) % 8]; ctx.lineWidth = j === sj ? 3.4 : 1.7; ctx.globalAlpha = sj >= 0 && j !== sj ? 0.45 : 1; ctx.stroke(); ctx.globalAlpha = 1;
            const yl = pth.B[pth.B.length - 1][j]; PG.text(ctx, mA.names[j], v.X(l1) - 4, v.Y(yl), { C, size: 10, align: 'right', halo: true, color: C.P[(j + 2) % 8] }); }
          const lx = v.X(Math.log10(mA.lambda));
          ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(lx, 0); ctx.lineTo(lx, h); ctx.stroke();
          ctx.beginPath(); ctx.arc(lx, 16, 7, 0, 7); ctx.fillStyle = C.ink; ctx.fill();
          PG.text(ctx, `λ = ${mA.lambda.toPrecision(2)} (drag)`, lx + (lx > w * 0.7 ? -12 : 12), 16, { C, size: 11, bold: true, halo: true, align: lx > w * 0.7 ? 'right' : 'left' });
          PG.text(ctx, 'standardized coefficients β against λ  ← less penalty · more penalty →', 10, h - 22, { C, size: 10.5, halo: true, color: C.ink2 });
          return;
        }
        if (mA.kind === 'linear') {
          const k = mA.beta.length, mx = Math.max(1e-9, ...mA.beta.map(Math.abs)), bw = (w - 30) / k, sel = insp.active(), sj = sel && sel.kind === 'coef' ? sel.id : -1;
          const y0 = h / 2; panel.pv = { bars: true, bw, k };
          ctx.strokeStyle = C.ink2; ctx.beginPath(); ctx.moveTo(10, y0); ctx.lineTo(w - 10, y0); ctx.stroke();
          mA.beta.forEach((b, j) => { const hh = (h / 2 - 26) * b / mx; ctx.fillStyle = PG.rgba(C.P[(j + 2) % 8], j === sj ? 1 : 0.8); ctx.fillRect(15 + j * bw + bw * 0.15, Math.min(y0, y0 - hh), bw * 0.7, Math.abs(hh)); PG.text(ctx, mA.names[j], 15 + j * bw + bw / 2, b >= 0 ? y0 + 10 : y0 - 10, { C, size: 10, align: 'center', color: C.ink2 }); });
          PG.text(ctx, `Standardized coefficients of ${A.METHODS[mA.method].name.toLowerCase()} (click a bar). Pick ridge, lasso or elastic net to see a path.`, 10, 13, { C, size: 11, halo: true, color: C.ink2 });
          return;
        }
        return msg(mA.kind === 'knn' ? 'k-NN has no coefficients: it keeps the data and averages neighbors.' : 'A tree has no coefficients: it splits the x axis and predicts a mean per piece.');
      }
      if (st.panel === 'bv') {
        if (st.preset === 'draw') return msg('The bias–variance experiment needs a true curve: pick a preset.');
        const b = cache.bv && cache.bv.A; if (!b) return msg('Resampling training sets…');
        const tot = b.grid.map((_, j) => b.bias2[j] + b.var[j] + b.noise[j]), bB = cache.bv.B;
        const totB = bB ? bB.grid.map((_, j) => bB.bias2[j] + bB.var[j] + bB.noise[j]) : null;
        const top = Math.max(0.05, ...tot.map(t => Math.min(t, 4)), ...(totB || []).map(t => Math.min(t, 4))) * 1.12;
        const v = PG.view({ x0: BOX.x0, x1: BOX.x1, y0: 0, y1: top }, w, h, { pad: 8 }); panel.pv = v;
        axes(ctx, v, C, 'x');
        const band = (lowF, highF, col) => { ctx.beginPath(); b.grid.forEach((g, j) => ctx.lineTo(v.X(g), v.Y(Math.min(top, highF(j))))); for (let j = b.grid.length - 1; j >= 0; j--) ctx.lineTo(v.X(b.grid[j]), v.Y(Math.min(top, lowF(j)))); ctx.closePath(); ctx.fillStyle = PG.rgba(col, 0.55); ctx.fill(); };
        band(() => 0, j => b.noise[j], C.slate);
        band(j => b.noise[j], j => b.noise[j] + b.bias2[j], C.gold);
        band(j => b.noise[j] + b.bias2[j], j => tot[j], C.purple);
        if (totB) { ctx.beginPath(); totB.forEach((t, j) => (j ? ctx.lineTo(v.X(bB.grid[j]), v.Y(Math.min(top, t))) : ctx.moveTo(v.X(bB.grid[j]), v.Y(Math.min(top, t))))); ctx.strokeStyle = C.orange; ctx.lineWidth = 2.2; ctx.setLineDash([6, 4]); ctx.stroke(); ctx.setLineDash([]); }
        const q = selX(); if (q != null) { ctx.strokeStyle = C.ink; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(v.X(q), 0); ctx.lineTo(v.X(q), h); ctx.stroke(); }
        PG.text(ctx, `Expected test error of A at each x = noise (gray) + bias² (gold) + variance (purple)${totB ? ' · dashed: total for B' : ''} · ${b.R} training sets`, 10, 13, { C, size: 10.5, bold: true, halo: true, color: C.ink2 });
        return;
      }
      if (st.panel === 'cx') {
        const cx = cache.cx; if (!cx) return msg('Computing…');
        const rows = cx.rows, vals = [].concat(...rows.map(r => [r.train, r.cv, r.test])).filter(v => isFinite(v) && v > 0);
        if (!vals.length) return msg('Not enough points.');
        const lo = Math.log10(Math.max(1e-6, Math.min(...vals))), hi = Math.log10(Math.min(1e3, Math.max(...vals)));
        const v = PG.view({ x0: -0.5, x1: rows.length - 0.5, y0: lo - 0.1, y1: hi + 0.15 }, w, h, { pad: 12 }); panel.pv = v;
        rows.forEach((r, t) => { if (rows.length <= 20 || t % 2 === 0) PG.text(ctx, String(r.v), v.X(t), h - 8, { C, size: 10, align: 'center', color: C.ink2 }); });
        const cur = rows.findIndex(r => r.v === st.hp.A[cx.spec.key]);
        if (cur >= 0) { ctx.fillStyle = PG.rgba(C.blue, 0.1); ctx.fillRect(v.X(cur - 0.5), 0, v.X(1) - v.X(0), h); }
        const sel = insp.active(); if (sel && sel.kind === 'cx') { const t = rows.findIndex(r => r.v === sel.id); if (t >= 0) { ctx.strokeStyle = C.ink; ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(v.X(t), 0); ctx.lineTo(v.X(t), h); ctx.stroke(); } }
        const line = (key, col, lab, i) => { ctx.beginPath(); let on = false; rows.forEach((r, t) => { const val = r[key]; if (!(val > 0)) { on = false; return; } const py = v.Y(Math.min(hi + 0.15, Math.log10(val))); on ? ctx.lineTo(v.X(t), py) : ctx.moveTo(v.X(t), py); on = true; }); ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.stroke(); rows.forEach((r, t) => { if (r[key] > 0) { ctx.beginPath(); ctx.arc(v.X(t), v.Y(Math.min(hi + 0.15, Math.log10(r[key]))), 2.6, 0, 7); ctx.fillStyle = col; ctx.fill(); } }); PG.text(ctx, lab, 10 + i * 110, 13, { C, size: 11, bold: true, halo: true, color: col }); };
        line('train', C.blue, '● training', 0); line('cv', C.purple, '● 5-fold CV', 1); line('test', C.green, '● fresh test', 2);
        PG.text(ctx, `MSE (log scale) against ${cx.spec.label}${cx.spec.key === 'k' ? ' (smaller k = more flexible, to the right)' : ''} · click to use`, w - 8, h - 22, { C, size: 10.5, align: 'right', halo: true, color: C.ink2 });
      }
    }
    function draw() { const C = PG.col(); mains.forEach(o => { if (o.c.visible()) drawMain(o, C); }); drawPanel(C); }
    let dsoon = 0; const drawSoon = () => { cancelAnimationFrame(dsoon); dsoon = requestAnimationFrame(draw); };

    /* ---------- pointer ---------- */
    function attachMain(o) {
      const el = o.c.el;
      const near = (p, rad) => { const v = o.v; if (!v) return -1; let b = -1, bd = rad; X.forEach((x, i) => { const d = Math.hypot(v.X(x) - p.x, v.Y(Y[i]) - p.y); if (d < bd) { bd = d; b = i; } }); return b; };
      const dataAt = p => { const v = o.v; return v ? [M.clamp(v.ix(p.x), -1, 1), M.clamp(v.iy(p.y), BOX.y0 + 0.05, BOX.y1 - 0.05)] : [0, 0]; };
      const qsel = x => ({ kind: 'q', id: x.toFixed(3), x });
      o.off = PG.pointer(el, {
        down: p => { if (st.mode !== 'inspect') return false; const i = near(p, 11); if (i < 0) return false; dragI = i; return true; },
        drag: p => { if (dragI < 0) return; dragging = true; const d = dataAt(p); X[dragI] = d[0]; Y[dragI] = d[1]; dirty(); refitSoon(); },
        up: () => { if (dragging) { dragging = false; const i = dragI; dragI = -1; refit(); insp.pin({ kind: 'pt', id: i }); draw(); } dragI = -1; },
        click: p => {
          const d = dataAt(p);
          if (st.mode === 'inspect') { const i = near(p, 10); insp.toggle(i >= 0 ? { kind: 'pt', id: i } : qsel(d[0])); draw(); }
          else if (st.mode === 'erase') { const i = near(p, 13); if (i >= 0) { X.splice(i, 1); Y.splice(i, 1); insp.pin(null); dirty(); refit(); } }
          else { X.push(d[0]); Y.push(d[1]); dirty(); refit(); }
        },
        hover: p => { if (st.mode !== 'inspect') { el.style.cursor = st.mode === 'add' ? 'copy' : 'pointer'; return; } const i = near(p, 10); el.style.cursor = i >= 0 ? 'grab' : 'crosshair'; insp.hover(i >= 0 ? { kind: 'pt', id: i } : qsel(dataAt(p)[0])); if (!insp.pinned) drawSoon(); },
        leave: () => { insp.hover(null); drawSoon(); }
      });
      el.addEventListener('keydown', e => {
        const s = insp.pinned, d = e.key === 'ArrowLeft' ? -0.05 : e.key === 'ArrowRight' ? 0.05 : 0;
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); insp.pin(qsel(0)); draw(); }
        else if (d) { e.preventDefault(); const x0 = s && s.kind === 'q' ? s.x : s && s.kind === 'pt' && X[s.id] != null ? X[s.id] : 0; insp.pin(qsel(M.clamp(+(x0 + d).toFixed(3), -1, 1))); draw(); }
      });
    }
    let lamDrag = false;
    function setLambda(lam) {
      lam = +M.clamp(lam, A.LAM_RANGE[0], A.LAM_RANGE[1]).toPrecision(2); st.hp.A.lambda = lam;
      if (ctl.A.lambda) ctl.A.lambda.set(lam, true); refitSoon();
    }
    function attachPanel() {
      const el = panel.el;
      const xAt = p => (panel.pv && panel.pv.ix ? panel.pv.ix(p.x) : null);
      panel.off = PG.pointer(el, {
        down: p => { if (st.panel === 'coef' && PEN[st.hp.A.method] && panel.pv && panel.pv.ix) { const lx = panel.pv.X(Math.log10(st.hp.A.lambda)); if (Math.abs(p.x - lx) < 12) { lamDrag = true; return true; } } return false; },
        drag: p => { if (lamDrag) setLambda(Math.pow(10, xAt(p))); },
        up: () => { lamDrag = false; refit(); },
        click: p => {
          const v = panel.pv; if (!v) return;
          if (st.panel === 'resid' || st.panel === 'bv') {
            if (st.panel === 'resid') { const m = fit.A; let b = -1, bd = 10; if (m && !m.err) X.forEach((x, i) => { const d = Math.hypot(v.X(x) - p.x, v.Y(m.resid[i]) - p.y); if (d < bd) { bd = d; b = i; } }); if (b >= 0) { insp.toggle({ kind: 'pt', id: b }); draw(); return; } }
            const x = M.clamp(v.ix(p.x), -1, 1); insp.toggle({ kind: 'q', id: x.toFixed(3), x }); draw();
          } else if (st.panel === 'coef') {
            if (v.bars) { const j = Math.floor((p.x - 15) / v.bw); if (j >= 0 && j < v.k) { insp.toggle({ kind: 'coef', id: j }); draw(); } return; }
            const pth = cache.path; if (!pth) return;
            const lg = v.ix(p.x); let t = 0; pth.lams.forEach((lm, i) => { if (Math.abs(Math.log10(lm) - lg) < Math.abs(Math.log10(pth.lams[t]) - lg)) t = i; });
            let bj = -1, bd = 14; pth.B[t].forEach((c, j) => { const d = Math.abs(v.Y(c) - p.y); if (d < bd) { bd = d; bj = j; } });
            if (bj >= 0) { insp.toggle({ kind: 'coef', id: bj }); draw(); } else setLambda(Math.pow(10, lg));
          } else if (st.panel === 'cx' && cache.cx) {
            const t = Math.round(v.ix(p.x)), r = cache.cx.rows[t]; if (!r) return;
            st.hp.A[cache.cx.spec.key] = r.v; const s = ctl.A[cache.cx.spec.key]; if (s) s.set(r.v, true);
            refit(); insp.pin({ kind: 'cx', id: r.v }); draw();
          }
        },
        hover: p => { const v = panel.pv; if (!v || !v.ix) return; if (st.panel === 'coef' && PEN[st.hp.A.method]) el.style.cursor = Math.abs(p.x - v.X(Math.log10(st.hp.A.lambda))) < 12 ? 'ew-resize' : 'pointer'; else el.style.cursor = 'pointer'; if (st.panel === 'bv') { const x = M.clamp(v.ix(p.x), -1, 1); insp.hover({ kind: 'q', id: x.toFixed(2), x }); if (!insp.pinned) drawSoon(); } },
        leave: () => { if (st.panel === 'bv') { insp.hover(null); drawSoon(); } }
      });
    }

    /* ---------- Inspector ---------- */
    const dot = (s, C, t) => `<span class="rg-dot" style="--c:${slotCol(s, C)}">${t}</span>`;
    function objective(h, m) {
      const feat = h.basis === 'rbf' ? `\\phi_k(x)=e^{-(x-c_k)^2/(2s^2)},\\ s=${T.n(h.width, 2)}` : `\\phi_j(x)=x^j,\\ j=1,\\dots,${h.degree}`;
      const z = 'z_j=\\frac{\\phi_j(x)-m_j}{s_j}';
      const featP = `<p>Features: ${h.basis === 'rbf' ? `${h.centers} radial basis functions (RBFs), bumps centered evenly on [−1, 1]` : `the powers of x up to degree ${h.degree}`}, each standardized to \\(z_j\\) (mean 0, variance 1 over the training points).</p>`;
      const C = {
        ols: { body: '<p>Least squares picks the curve with the smallest sum of squared residuals. Every point pulls on it, and a point far out on the x axis (high leverage) pulls hardest. Point size shows leverage; a red ring marks a large Cook\'s distance, the change in the fit when that point is left out.</p>' + featP,
          tex: ['\\min_{b,\\beta}\\ \\lVert y-b-Z\\beta\\rVert^2', feat] },
        ridge: { body: `<p>Ridge adds a penalty on the size of the coefficients. It shrinks them all toward zero smoothly; none becomes exactly zero. Here λ = ${T.n(h.lambda, 4)} (this lab's scaling: scikit-learn's Ridge alpha equals n·λ).</p>` + featP,
          tex: ['\\min_{b,\\beta}\\ \\tfrac{1}{2n}\\lVert y-b-Z\\beta\\rVert^2+\\tfrac{\\lambda}{2}\\lVert\\beta\\rVert_2^2', '\\hat\\beta=(Z^\\top Z+n\\lambda I)^{-1}Z^\\top(y-\\bar y)'] },
        lasso: { body: `<p>The lasso penalizes the sum of absolute values. Its corners set some coefficients exactly to zero, so it also selects features${m && m.method === h.method ? ` (${m.nonzero} of ${m.p} are nonzero now)` : ''}. It is fitted by coordinate descent: each coefficient in turn is soft-thresholded.</p>` + featP,
          tex: ['\\min_{b,\\beta}\\ \\tfrac{1}{2n}\\lVert y-b-Z\\beta\\rVert^2+\\lambda\\lVert\\beta\\rVert_1', '\\beta_j\\leftarrow \\frac{S\\big(\\tfrac1n z_j^\\top r_{(j)},\\ \\lambda\\big)}{\\tfrac1n z_j^\\top z_j},\\quad S(u,t)=\\mathrm{sign}(u)\\max(|u|-t,0)'] },
        enet: { body: `<p>The elastic net mixes both penalties: the L1 share ρ = ${T.n(h.rho, 2)} sets coefficients to zero, the L2 share keeps groups of correlated features together. scikit-learn's ElasticNet(alpha = λ, l1_ratio = ρ) solves the same problem.</p>` + featP,
          tex: ['\\min_{b,\\beta}\\ \\tfrac{1}{2n}\\lVert y-b-Z\\beta\\rVert^2+\\lambda\\Big(\\rho\\lVert\\beta\\rVert_1+\\tfrac{1-\\rho}{2}\\lVert\\beta\\rVert_2^2\\Big)'] },
        huber: { body: `<p>Huber regression squares small residuals and counts large ones only linearly, so outliers pull less. The scale σ is fitted jointly, so "large" means larger than εσ. It is solved by iteratively reweighted least squares: each point gets the weight min(1, εσ/|r|), then σ is updated, until nothing changes${m && m.method === 'huber' ? ` (${m.iters} rounds, σ = ${F(m.sigma, 3)})` : ''}.</p>` + featP,
          tex: ['\\min_{b,\\beta,\\sigma}\\ n\\sigma+\\sum_i \\sigma H_\\varepsilon\\!\\Big(\\frac{r_i}{\\sigma}\\Big)+\\alpha\\lVert\\beta\\rVert^2', 'H_\\varepsilon(u)=\\begin{cases}u^2 & |u|\\le\\varepsilon\\\\ 2\\varepsilon|u|-\\varepsilon^2 & |u|>\\varepsilon\\end{cases}'] },
        knn: { body: `<p>k-nearest-neighbor (k-NN) regression keeps all the points. To predict at x it averages the y values of the k = ${h.k} closest training points${h.weights === 'distance' ? ', each weighted by 1 / distance' : ''}. Small k follows the noise (low bias, high variance); large k flattens the curve.</p>`,
          tex: h.weights === 'distance' ? '\\hat y(x)=\\frac{\\sum_{i\\in N_k(x)} y_i/d_i}{\\sum_{i\\in N_k(x)}1/d_i}' : '\\hat y(x)=\\frac1k\\sum_{i\\in N_k(x)}y_i' },
        tree: { body: `<p>A regression tree cuts the x axis into pieces and predicts the mean y of each piece. Each cut is the threshold that lowers the sum of squared errors (SSE) the most (the classification and regression trees algorithm, CART). Depth ${h.maxDepth} allows up to ${2 ** h.maxDepth} pieces${m && m.kind === 'tree' ? `; this tree has ${m.leaves.length}` : ''}.</p>`,
          tex: ['\\text{cut } t^*=\\arg\\min_t\\ \\mathrm{SSE}(x\\le t)+\\mathrm{SSE}(x>t)', '\\hat y(x)=\\bar y_{\\text{leaf}(x)}'] }
      }[h.method];
      return C;
    }
    function explainPoint(i, s, m, C) {
      const r = Y[i] - m.fitted[i], out = { body: `<p>${st.view === 'one' ? '' : dot(s, C, s + ' · ') }<b>${A.METHODS[m.method].name}</b>: ŷ = ${F(m.fitted[i], 3)}, residual r = y − ŷ = ${F(Y[i], 3)} − ${F(m.fitted[i], 3)} = <b>${F(r, 3)}</b>.</p>`, tex: [], rows: [] };
      if (m.lev && (m.method === 'ols' || m.method === 'ridge')) {
        const h = m.lev[i];
        out.body += `<p>Leverage measures how far this x sits from the others in feature space; it is the weight of y<sub>i</sub> in its own prediction. Leverages add up to the effective degrees of freedom (${F(m.df, 2)}); the average is ${F(m.df / X.length, 3)}.</p>`;
        out.tex.push(`h_{ii}=\\tfrac1n+z_i^\\top(Z^\\top Z${m.method === 'ridge' ? '+n\\lambda I' : ''})^{-1}z_i=${T.n(1 / X.length, 3)}+${T.n(h - 1 / X.length, 3)}=${T.n(h, 3)}`);
        if (m.cook) {
          const D = m.cook[i], cut = 4 / X.length;
          out.tex.push(`D_i=\\frac{r_i^2}{p\\,s^2}\\cdot\\frac{h_{ii}}{(1-h_{ii})^2}=\\frac{(${T.n(r, 3)})^2}{${m.pp}\\times ${T.n(m.s2, 4)}}\\cdot\\frac{${T.n(h, 3)}}{(1-${T.n(h, 3)})^2}=${T.n(D, 3)}`);
          out.body += `<p>Cook's distance D combines the residual and the leverage: how much all fitted values move if this point is dropped. Here p = ${m.pp} parameters and s² = (residual sum of squares)/(n − p) = ${F(m.s2, 4)}. ${D > cut ? `D is above the rule of thumb 4/n = ${F(cut, 3)}: an influential point.` : `D is below the rule of thumb 4/n = ${F(cut, 3)}.`}</p>`;
        }
      }
      if (m.method === 'huber') { const wgt = m.weights[i]; out.tex.push(`w_i=\\min\\Big(1,\\frac{\\varepsilon\\sigma}{|r_i|}\\Big)=\\min\\Big(1,\\frac{${T.n(m.epsilon, 2)}\\times${T.n(m.sigma, 3)}}{${T.n(Math.abs(r), 3)}}\\Big)=${T.n(wgt, 3)}`); out.body += `<p>${wgt < 1 ? `|r| is larger than εσ = ${F(m.epsilon * m.sigma, 3)}, so this point counts only ${F(100 * wgt, 0)}% in the last weighted least-squares solve: an outlier for Huber.` : `|r| ≤ εσ = ${F(m.epsilon * m.sigma, 3)}: the point counts fully (squared loss).`}</p>`; }
      if (m.kind === 'knn') { const users = X.filter((x, j) => j !== i && m.neighbors(x).some(t => t.i === i)).length; out.body += `<p>Its own prediction averages it with its ${m.k - 1} nearest neighbors${m.k === 1 ? ' (with k = 1 the residual is always 0: memorization)' : ''}. It is among the k neighbors of ${users} other training points.</p>`; }
      if (m.kind === 'tree') { const lf = m.leafOf(X[i]); out.body += `<p>It falls in the leaf for ${F(Math.max(-1, lf.lo), 2)} < x ≤ ${F(Math.min(1, lf.hi), 2)} with ${lf.n} points; the leaf predicts their mean ${F(lf.value, 3)}.</p>`; }
      // leave this point out: refit and compare
      if (X.length > 2) {
        const Xo = X.filter((_, j) => j !== i), Yo = Y.filter((_, j) => j !== i), mo = fitOne(m.hp, Xo, Yo, true);
        if (!mo.err) {
          const d = m.fitted[i] - mo.predict(X[i]);
          out.rows.push(['ŷ here with the point', F(m.fitted[i], 3)], ['ŷ here without it', F(mo.predict(X[i]), 3)], ['change in the fit (DFFIT)', F(d, 3)]);
          out.mini = (ctx, w, h) => {
            const v = PG.view(BOX, w, h, { pad: 6 });
            ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(0, v.Y(0)); ctx.lineTo(w, v.Y(0)); ctx.stroke();
            X.forEach((x, j) => { ctx.beginPath(); ctx.arc(v.X(x), v.Y(Y[j]), j === i ? 4.5 : 2.2, 0, 7); ctx.fillStyle = j === i ? C.rose : PG.rgba(C.slate, 0.7); ctx.fill(); });
            curve(ctx, v, m.predict, slotCol(s, C), 2.2); curve(ctx, v, mo.predict, C.rose, 2, [5, 3]);
            PG.text(ctx, 'solid: fit with the point · dashed: without it', 8, 10, { C, size: 10, halo: true, color: C.ink2 });
          };
        }
      }
      return out;
    }
    function explainQuery(x, s, m, C) {
      const yhat = m.predict(x), head = `<p>${st.view === 'one' ? '' : dot(s, C, s + ' · ')}<b>${A.METHODS[m.method].name}</b> predicts ŷ(${F(x, 2)}) = <b>${F(yhat, 3)}</b>${st.preset !== 'draw' ? ` (true f = ${F(A.trueF(truthPreset(), x), 3)})` : ''}.</p>`;
      if (m.kind === 'linear') {
        const terms = m.terms(x), big = terms.slice().sort((a, b) => Math.abs(b.term) - Math.abs(a.term));
        const sum = big.slice(0, 5).map(t => (t.term < 0 ? '' : '+') + T.n(t.term, 3)).join('') + (big.length > 5 ? `${big.slice(5).reduce((a, t) => a + t.term, 0) < 0 ? '' : '+'}${T.n(big.slice(5).reduce((a, t) => a + t.term, 0), 3)}` : '');
        return { body: head + `<p>The prediction is the intercept plus one term per feature: coefficient × standardized feature value. ${big.length > 5 ? 'The five largest terms are shown; the rest are added together.' : ''}${m.basis === 'poly' && m.p > 6 ? ' Large terms that cancel each other are the signature of an overfit polynomial.' : ''}</p>`,
          tex: [`\\hat y(x)=b+\\sum_j\\beta_j z_j(x)=${T.n(m.b0, 3)}${sum}=${T.n(yhat, 3)}`],
          rows: [['feature: φ(x) → z', 'β · z = term']].concat(big.slice(0, 8).map(t => [`\\(${t.tex}\\): ${F(t.phi, 3)} → ${F(t.z, 2)}`, `${F(t.beta, 3)} · ${F(t.z, 2)} = ${F(t.term, 3)}`])).concat(big.length > 8 ? [['…', `${big.length - 8} more`]] : []) };
      }
      if (m.kind === 'knn') {
        const e = m.explain(x), sw = e.neighbors.reduce((a, t) => a + t.w, 0);
        return { body: head + `<p>The ${m.k} nearest training points (purple, inside the shaded window) are averaged${m.weights === 'distance' ? ' with weights 1 / distance' : ''}.</p>`,
          tex: m.weights === 'distance' ? `\\hat y=\\frac{\\sum w_i y_i}{\\sum w_i}=\\frac{${T.n(e.neighbors.reduce((a, t) => a + t.w * t.y, 0), 3)}}{${T.n(sw, 3)}}=${T.n(yhat, 3)}` : `\\hat y=\\frac{1}{${m.k}}(${e.neighbors.slice(0, 6).map(t => T.n(t.y, 2)).join('+')}${m.k > 6 ? '+\\dots' : ''})=${T.n(yhat, 3)}`,
          rows: [['neighbor', 'distance · y' + (m.weights === 'distance' ? ' · weight' : '')]].concat(e.neighbors.slice(0, 10).map((t, r) => [`${r + 1}. #${t.i}`, `${F(t.d, 3)} · ${F(t.y, 3)}${m.weights === 'distance' ? ' · ' + F(t.w, 2) : ''}`])) };
      }
      const e = m.explain(x);
      return { body: head + '<p>Follow the cuts from the root; the leaf (shaded band) predicts the mean of its training points.</p>',
        steps: e.path.map(nd => nd.left ? `Is x ≤ ${F(nd.threshold, 3)}? <b>${x <= nd.threshold ? 'Yes' : 'No'}</b>. This node: ${nd.n} points, mean ${F(nd.value, 3)}, mean squared error ${F(nd.mse, 4)}; the cut lowers the sum of squared errors by ${F(nd.gain, 4)}.` : `<b>Leaf</b>: ${nd.n} points, mean ${F(nd.value, 3)}: ŷ = ${F(nd.value, 3)}.`),
        tex: '\\hat y(x)=\\bar y_{\\text{leaf}(x)}' };
    }
    function explainBV(x, C) {
      const out = { body: '', tex: [], rows: [] };
      for (const s of st.view === 'one' ? ['A'] : ['A', 'B']) {
        const b = cache.bv && (s === 'A' ? cache.bv.A : cache.bv.B); if (!b) continue;
        let j = 0; b.grid.forEach((g, t) => { if (Math.abs(g - x) < Math.abs(b.grid[j] - x)) j = t; });
        const g = b.grid[j], tot = b.bias2[j] + b.var[j] + b.noise[j], preds = b.preds.map(p => p[j]);
        out.body += `<p>${st.view === 'one' ? '' : dot(s, C, s + ' · ')}<b>${short(st.hp[s])}</b> at x = ${F(g, 2)}: across ${b.R} training sets the predictions average ${F(b.mean[j], 3)}; the true value is f = ${F(b.f[j], 3)}.</p>`;
        out.tex.push(`\\underbrace{${T.n(tot, 4)}}_{\\mathbb E(y-\\hat y)^2}=\\underbrace{${T.n(b.bias2[j], 4)}}_{\\text{bias}^2}+\\underbrace{${T.n(b.var[j], 4)}}_{\\text{variance}}+\\underbrace{${T.n(b.noise[j], 4)}}_{\\sigma^2}`);
        out.rows.push([`${s}: bias² = (${F(b.mean[j], 3)} − ${F(b.f[j], 3)})²`, F(b.bias2[j], 4)], [`${s}: variance of the ${b.R} predictions`, F(b.var[j], 4)]);
        if (s === 'A') out.mini = (ctx, w, h) => {
          const lo = Math.min(...preds, b.f[j]) - 0.1, hi = Math.max(...preds, b.f[j]) + 0.1, nb = 18, cnt = new Array(nb).fill(0);
          preds.forEach(p => cnt[Math.min(nb - 1, Math.floor((p - lo) / (hi - lo) * nb))]++);
          const mx = Math.max(...cnt), bw = (w - 20) / nb, X2 = t => 10 + (t - lo) / (hi - lo) * (w - 20);
          cnt.forEach((c, t) => { ctx.fillStyle = PG.rgba(C.blue, 0.7); ctx.fillRect(10 + t * bw, h - 14 - (h - 34) * c / mx, bw - 1, (h - 34) * c / mx); });
          ctx.strokeStyle = C.green; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(X2(b.f[j]), 18); ctx.lineTo(X2(b.f[j]), h - 14); ctx.stroke();
          ctx.strokeStyle = C.ink; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(X2(b.mean[j]), 18); ctx.lineTo(X2(b.mean[j]), h - 14); ctx.stroke(); ctx.setLineDash([]);
          PG.text(ctx, 'ŷ(x) over the training sets · green: true f · dashed: mean', 8, 9, { C, size: 10, color: C.ink2 });
        };
      }
      out.body += '<p>Each training set has the same size and noise, drawn from the true curve with Gaussian noise (outliers and the extra leverage point are not resampled). Bias² is the squared gap between the average prediction and f; variance is how much the predictions spread.</p>';
      return out;
    }
    const insp = PG.inspector(L.insp, {
      idle: () => {
        const h = st.hp.A, m = fit.A, c = objective(h, m && !m.err ? m : null);
        const panelNote = { resid: 'The lower panel shows each residual as a stem; click one to inspect that point.', coef: PEN[h.method] ? 'The lower panel traces every coefficient as λ changes; drag the black marker to set λ, click a line to inspect a coefficient.' : 'The lower panel shows the coefficients; choose ridge, lasso or elastic net to see how they change with λ.', bv: 'The lower panel splits the expected test error into noise, bias² and variance at every x; click it to read the numbers.', cx: 'The lower panel shows training, cross-validation and test error as the model grows more flexible; click a setting to use it.' }[st.panel];
        return Object.assign({ kicker: A.METHODS[h.method].name + (st.view === 'one' ? '' : ' (model A)'), title: 'What it minimizes', color: C0().blue, foot: 'Click a point or any place on the plot to see the numbers behind it; drag points to move them. ' + panelNote + (m && m.err ? ' ' + m.err : '') }, c);
      },
      explain: sel => {
        const C = PG.col(), models = (st.view === 'one' ? ['A'] : ['A', 'B']).map(s => [s, fit[s]]).filter(([, m]) => m && !m.err);
        if (sel.kind === 'coef') {
          const m = fit.A; if (!m || m.err || m.kind !== 'linear' || !m.names[sel.id]) return { title: 'No coefficient', body: '<p>Pick a linear model.</p>' };
          const j = sel.id, pth = PEN[m.method] && cache.path && cache.path.B[0] && cache.path.B[0].length === m.p ? cache.path : null;
          let enter = null; if (pth) for (let t = 0; t < pth.lams.length; t++) if (Math.abs(pth.B[t][j]) > 1e-10) { enter = pth.lams[t]; break; }
          return { kicker: `Coefficient β${j + 1} · feature ${m.names[j]}`, title: `β = ${F(m.beta[j], 4)}`, color: C.P[(j + 2) % 8],
            body: `<p>The standardized coefficient multiplies \\(z_{${j + 1}}=(${m.tex[j]}-m_{${j + 1}})/s_{${j + 1}}\\) with m = ${F(m.mu[j], 3)} and s = ${F(m.sd[j], 3)}. On the original scale of the feature it is β / s = ${F(m.beta[j] / m.sd[j], 4)}.</p>` + (pth ? `<p>${m.method === 'ridge' ? 'Ridge shrinks it smoothly toward 0 as λ grows; it never reaches exactly 0.' : enter == null ? 'It stays at 0 over the whole λ range shown.' : `It becomes nonzero once λ drops below about ${enter.toPrecision(2)}: the lasso penalty switches features on one at a time.`}</p>` : ''),
            rows: [['value now (λ = ' + (PEN[m.method] ? m.lambda.toPrecision(2) : '–') + ')', F(m.beta[j], 4)], ['on the original scale', F(m.beta[j] / m.sd[j], 4)], ['feature mean · sd', `${F(m.mu[j], 3)} · ${F(m.sd[j], 3)}`]],
            mini: pth ? (ctx, w, h) => { const vals = pth.B.map(b => b[j]), lo = Math.min(0, ...vals), hi = Math.max(0, ...vals), pad = 0.1 * (hi - lo || 1), l0 = Math.log10(A.LAM_RANGE[0]), l1 = Math.log10(A.LAM_RANGE[1]), v = PG.view({ x0: l0, x1: l1, y0: lo - pad, y1: hi + pad }, w, h, { pad: 8 }); ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(0, v.Y(0)); ctx.lineTo(w, v.Y(0)); ctx.stroke(); ctx.beginPath(); pth.lams.forEach((lm, t) => (t ? ctx.lineTo(v.X(Math.log10(lm)), v.Y(vals[t])) : ctx.moveTo(v.X(Math.log10(lm)), v.Y(vals[t])))); ctx.strokeStyle = C.P[(j + 2) % 8]; ctx.lineWidth = 2.4; ctx.stroke(); const lx = v.X(Math.log10(m.lambda)); ctx.strokeStyle = C.ink; ctx.beginPath(); ctx.moveTo(lx, 0); ctx.lineTo(lx, h); ctx.stroke(); PG.text(ctx, `β${j + 1} against log₁₀ λ`, 8, 10, { C, size: 10, color: C.ink2 }); } : null };
        }
        if (sel.kind === 'cx') {
          const cx = cache.cx, r = cx && cx.rows.find(t => t.v === sel.id); if (!r) return null;
          const best = cx.rows.reduce((a, t) => (t.cv < a.cv ? t : a), cx.rows[0]);
          return { kicker: `${short(st.hp.A)} · ${cx.spec.label} = ${r.v}`, title: `Test MSE ${F(r.test, 4)}`, color: C.purple,
            body: `<p>Errors are mean squared errors (MSE). Training error always falls as the model gets more flexible; the error on new points falls, then rises once the model starts fitting the noise. Five-fold cross-validation (CV) estimates that test error from the data you have: each fifth is predicted by a model fitted to the other four.</p><p>The lowest CV error is at ${cx.spec.label} = ${best.v} (CV MSE ${F(best.cv, 4)}).</p>`,
            tex: `\\mathrm{CV}_5=\\frac1n\\sum_{k=1}^{5}\\sum_{i\\in\\text{fold }k}\\big(y_i-\\hat y^{(-k)}(x_i)\\big)^2=${T.n(r.cv, 4)}`,
            rows: [['training MSE', F(r.train, 4)], ['5-fold CV MSE', F(r.cv, 4)], ['fresh test MSE (300 points)', F(r.test, 4)], ['effective degrees of freedom', F(r.df, 1)], ['noise variance σ² (best possible)', st.preset === 'hetero' ? 'varies with x' : F(st.noise ** 2, 4)]] };
        }
        if (!models.length) return { title: 'No model yet', body: `<p>${(fit.A && fit.A.err) || 'Add points.'}</p>` };
        if (sel.kind === 'pt') {
          if (X[sel.id] == null) return null;
          const parts = models.map(([s, m]) => explainPoint(sel.id, s, m, C));
          const top = parts[0];
          return { kicker: `Training point #${sel.id}`, title: `x = ${F(X[sel.id], 3)}, y = ${F(Y[sel.id], 3)}`, color: C.slate,
            body: parts.map((p, i) => `<div class="${i ? 'rg-two' : ''}">${p.body}${p.tex.map(t => `<div class="pg-ieq">$$${t}$$</div>`).join('')}</div>`).join(''), rows: top.rows, mini: top.mini };
        }
        if (sel.kind === 'q') {
          const x = sel.x;
          if (st.panel === 'bv' && cache.bv) { const b = explainBV(x, C); return { kicker: `Bias and variance at x = ${F(x, 2)}`, title: 'Where the expected error comes from', color: C.purple, body: b.body, tex: b.tex, rows: b.rows, mini: b.mini }; }
          const parts = models.map(([s, m]) => explainQuery(x, s, m, C));
          if (parts.length === 1) return Object.assign({ kicker: `The place x = ${F(x, 2)}`, title: 'How the prediction is built', color: C.blue }, parts[0]);
          const html = parts.map((p, i) => `<div class="${i ? 'rg-two' : ''}">${p.body}${(Array.isArray(p.tex) ? p.tex : p.tex ? [p.tex] : []).map(t => `<div class="pg-ieq">$$${t}$$</div>`).join('')}${p.steps ? `<ol class="pg-isteps">${p.steps.map(t => `<li>${t}</li>`).join('')}</ol>` : ''}${p.rows ? `<table class="pg-irows">${p.rows.map(r => `<tr><th>${r[0]}</th><td>${r[1]}</td></tr>`).join('')}</table>` : ''}</div>`).join('');
          return { kicker: `The place x = ${F(x, 2)}`, title: `A: ${F(models[0][1].predict(x), 3)} · B: ${F(models[1][1].predict(x), 3)}`, color: C.purple, body: html };
        }
        return null;
      },
      onPin: () => draw()
    });
    function C0() { return PG.col(); }

    /* ---------- start ---------- */
    buildStage(); syncRail(); newData();
    const offR = PG.onResize(L.stage, draw), offT = PG.onTheme(draw);
    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Read the numbers.</b> The three tiles give the mean squared error (MSE) on the training points, its five-fold cross-validation (CV) estimate, and the MSE on fresh points from the true curve.</li>
<li><b>Inspect.</b> Hover a point or any place on the plot; click to pin it (Esc clears). For a point you get its residual, its leverage and Cook's distance (least squares), its Huber weight, and a picture of the fit with and without it. For a place you get the prediction written out as intercept plus one term per feature.</li>
<li><b>Edit the data.</b> Drag points (watch the line swing when you drag a point at the edge), or switch to "+ Add" and "Erase". "Draw your own" starts empty.</li>
<li><b>Compare.</b> "Two, overlaid" draws model A in blue and B in orange on the same points; "Side by side" gives each its own plot.</li>
<li><b>Lower panel.</b> Residuals; coefficients (with ridge, lasso or elastic net: every coefficient against λ, and you can drag λ); bias–variance (fits on many fresh training sets, the fan, and the error split into bias², variance and noise at each x); error against complexity (training, five-fold cross-validation and fresh test error).</li></ul>
<h2>Things to try</h2>
<ul><li>"A high-leverage point" with least squares, degree 1: drag the lonely point at the right up and down. Why does it move the line so much more than a point in the middle? Read \\(h_{ii}\\) and Cook's distance.</li>
<li>"Line with outliers", least squares against Huber, both degree 1 (the default). Which points does Huber fade out, and what is its fitted σ? Raise ε to 3: what happens?</li>
<li>"Sine wave", 15 points, least squares, degree 12, with "Each term β·z(x)" on. Then switch to ridge with λ = 0.01. What happened to the huge terms that cancel?</li>
<li>Lasso, degree 10, lower panel "Coefficients": drag λ from 3 down to 10⁻⁵. In what order do the powers of x enter, and how many are nonzero at the λ with the best CV error?</li>
<li>Bias–variance panel on "Sine wave": compare k-nearest neighbors (k-NN) with k = 1 and k = 15 (two models, overlaid). Where along x is bias the problem, and where is variance?</li>
<li>Error vs complexity with least squares on "Sine wave", 20 points, noise 0.3: at which degree does the test error start to rise? Does five-fold CV find it?</li>
<li>"Growing noise": why does a single model's residual plot fan out to the right, and why does the bias–variance panel's gray noise band grow?</li></ul>
<p>All seven methods are written from scratch for this page and checked against scikit-learn (LinearRegression, Ridge, Lasso, ElasticNet, HuberRegressor, KNeighborsRegressor, DecisionTreeRegressor) and NumPy (leverage, Cook's distance, the bias–variance split).</p>`);
    return { destroy() { offR(); offT(); insp.destroy(); cancelAnimationFrame(soon); cancelAnimationFrame(dsoon); clearTimeout(pTimer); clearTimeout(saveT); mains.forEach(o => o.off && o.off()); if (panel && panel.off) panel.off(); } };
  });
})();
