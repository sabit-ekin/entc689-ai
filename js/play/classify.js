/* Classifier studio (#play-classify): ten classifiers on points you can draw, drag and erase.
   One model, two models side by side (with their disagreements), or all ten at once.
   The Inspector explains any training point or any place on the plane with the numbers of the fitted model
   (classify-algo.js; the same objects draw the picture). */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.classify, T = PG.tex, F = PG.fmt, esc = PG.esc;
  const BOX = { x0: -1, x1: 1, y0: -1, y1: 1 };
  const CLS = ['A', 'B', 'C'];
  const ORDER = ['logreg', 'knn', 'gnb', 'lda', 'qda', 'tree', 'forest', 'ada', 'gboost', 'svm'];
  const SHORT = { logreg: 'Logistic regression', knn: 'k-NN', gnb: 'Naive Bayes', lda: 'LDA', qda: 'QDA', tree: 'Decision tree', forest: 'Random forest', ada: 'AdaBoost', gboost: 'Gradient boosting', svm: 'SVM' };
  // hyperparameters of each model: [key, label, type, default, options]
  const HP = {
    logreg: [['degree', 'Polynomial degree', 'int', 1, [1, 6]], ['lambda', 'L2 penalty λ', 'log', 0.001, [1e-5, 1]]],
    knn: [['k', 'Neighbors k', 'int', 7, [1, 41]], ['weights', 'Votes', 'seg', 'uniform', [['uniform', 'Equal'], ['distance', '1 / distance']]], ['metric', 'Distance', 'seg', 'euclid', [['euclid', 'Euclidean'], ['manhattan', 'Manhattan']]]],
    gnb: [], lda: [],
    qda: [['reg', 'Shrinkage r', 'num', 0.01, [0, 0.6, 0.01]]],
    tree: [['maxDepth', 'Maximum depth', 'int', 4, [1, 12]], ['minLeaf', 'Minimum points per leaf', 'int', 1, [1, 20]], ['criterion', 'Impurity', 'seg', 'gini', [['gini', 'Gini'], ['entropy', 'Entropy']]]],
    forest: [['trees', 'Trees', 'int', 25, [1, 100]], ['maxDepth', 'Maximum depth', 'int', 6, [1, 12]], ['maxFeatures', 'Features tried per split', 'seg', '1', [['1', 'One (random)'], ['2', 'Both']]]],
    ada: [['rounds', 'Rounds', 'int', 30, [1, 120]], ['lr', 'Learning rate η', 'num', 1, [0.1, 2, 0.05]], ['depth', 'Depth of each tree', 'int', 1, [1, 3]]],
    gboost: [['rounds', 'Rounds', 'int', 40, [1, 150]], ['lr', 'Learning rate η', 'num', 0.3, [0.02, 1, 0.02]], ['depth', 'Depth of each tree', 'int', 2, [1, 4]]],
    svm: [['kernel', 'Kernel', 'seg', 'rbf', [['linear', 'Linear'], ['poly', 'Polynomial'], ['rbf', 'RBF']]], ['C', 'Penalty C', 'log', 1, [0.01, 1000]], ['gamma', 'Kernel width γ', 'log', 4, [0.1, 100]], ['degree', 'Degree (polynomial)', 'int', 3, [2, 5]]]
  };
  const hpDefaults = m => Object.fromEntries(HP[m].map(h => [h[0], h[3]]));
  const fitParams = (m, p) => { const q = Object.assign({}, p); if (m === 'forest') q.maxFeatures = +q.maxFeatures; return q; };

  PG.register('classify', function (body, api) {
    const P = api.params;
    const st = {
      data: M.DATASETS[P.d] || P.d === 'draw' ? P.d : 'moons', n: +P.n || 120, noise: P.noise != null ? +P.noise : 0.2, seed: +P.seed || 1,
      view: ['one', 'two', 'all'].includes(P.view) ? P.view : 'one', A: ORDER.includes(P.m) ? P.m : 'svm', B: ORDER.includes(P.mb) ? P.mb : 'tree',
      hp: { A: hpDefaults(ORDER.includes(P.m) ? P.m : 'svm'), B: hpDefaults(ORDER.includes(P.mb) ? P.mb : 'tree') },
      hold: P.hold === '1', mode: 'inspect', addCls: 0,
      show: { conf: true, line: true, inner: true }
    };
    for (const s of ['A', 'B']) for (const h of HP[st[s]]) { const v = P[s.toLowerCase() + '_' + h[0]]; if (v != null) st.hp[s][h[0]] = h[2] === 'seg' ? v : +v; }
    let X = [], Y = [], K = 2, isTest = [], fit = { A: null, B: null }, all = {}, dragI = -1, dragging = false;

    /* ---------- layout ---------- */
    const L = PG.layout(body);
    const C0 = PG.col();
    const gData = PG.ui.group(L.rail, 'Data');
    const selData = PG.ui.select(gData, { label: 'Dataset', value: st.data, options: Object.entries(M.DATASETS).concat([['draw', 'Draw your own (empty)']]), onChange: v => { st.data = v; newData(); } });
    const sN = PG.ui.slider(gData, { label: 'Points', min: 20, max: 300, step: 10, value: st.n, onChange: v => { st.n = v; newData(); } });
    const sNoise = PG.ui.slider(gData, { label: 'Noise', min: 0, max: 0.6, step: 0.02, value: st.noise, fmt: v => v.toFixed(2), onChange: v => { st.noise = v; newData(); } });
    PG.ui.buttons(gData, [{ label: 'New sample', onClick: () => { st.seed++; newData(); } }]);
    const chkHold = PG.ui.check(gData, { label: 'Hold out 30% as test points', value: st.hold, onChange: v => { st.hold = v; split(); refit(); } });
    const segMode = PG.ui.seg(gData, { label: 'Clicking the plane', value: 'inspect', options: [['inspect', 'Inspect', 'Click to explain, drag a point to move it'], ['0', '+ ● A', 'Add a point of class A'], ['1', '+ ■ B', 'Add a point of class B'], ['2', '+ ▲ C', 'Add a point of class C'], ['erase', 'Erase', 'Remove the point you click']], onChange: v => { st.mode = v; } });

    const gView = PG.ui.group(L.rail, 'View');
    const segView = PG.ui.seg(gView, { value: st.view, options: [['one', 'One model'], ['two', 'Compare two'], ['all', 'All ten']], onChange: v => { st.view = v; insp.pin(null); buildStage(); syncRail(); refit(); } });
    const gA = PG.ui.group(L.rail, 'Model'), gB = PG.ui.group(L.rail, 'Second model');
    const gShow = PG.ui.group(L.rail, 'Show');
    PG.ui.check(gShow, { label: 'Confidence as shading', value: true, onChange: v => { st.show.conf = v; repaintAll(); } });
    PG.ui.check(gShow, { label: 'Decision boundary', value: true, onChange: v => { st.show.line = v; repaintAll(); } });
    PG.ui.check(gShow, { label: 'Inside the model (splits, support vectors, Gaussians)', value: true, onChange: v => { st.show.inner = v; draw(); } });
    const met = PG.ui.metrics(L.rail, ['Train accuracy', 'Test accuracy', 'Log loss']);
    const metNote = PG.ui.note(L.rail, '');

    function modelControls(slot) {
      const g = slot === 'A' ? gA : gB;
      g.innerHTML = '';
      PG.el(g, 'h3', 'pg-gh', slot === 'A' ? (st.view === 'two' ? 'Model A' : 'Model') : 'Model B');
      PG.ui.select(g, { label: 'Method', value: st[slot], options: ORDER.map(k => [k, A.MODELS[k].name]), onChange: v => { st[slot] = v; st.hp[slot] = hpDefaults(v); modelControls(slot); refit(); } });
      for (const [key, label, type, def, o] of HP[st[slot]]) {
        const cur = st.hp[slot][key];
        if (type === 'seg') PG.ui.seg(g, { label, value: String(cur), options: o, onChange: v => { st.hp[slot][key] = v; refit(); } });
        else if (type === 'log') PG.ui.slider(g, { label, min: Math.log10(o[0]) * 20, max: Math.log10(o[1]) * 20, step: 1, value: cur, map: v => +Math.pow(10, v / 20).toPrecision(2), unmap: v => Math.round(Math.log10(v) * 20), fmt: v => (v >= 100 ? v.toFixed(0) : v >= 1 ? v.toPrecision(3) : v.toPrecision(2)), onInput: v => { st.hp[slot][key] = v; refitSoon(); } });
        else PG.ui.slider(g, { label, min: o[0], max: o[1], step: type === 'int' ? 1 : o[2], value: cur, fmt: v => (type === 'int' ? String(v) : v.toFixed(2)), onInput: v => { st.hp[slot][key] = v; refitSoon(); } });
      }
      if (st[slot] === 'gnb') PG.ui.note(g, 'No settings: the means and variances come straight from the data.');
      if (st[slot] === 'lda') PG.ui.note(g, 'No settings: class means and one shared covariance come straight from the data.');
      if (st[slot] === 'svm') PG.ui.note(g, 'γ is used by the RBF and polynomial kernels; the degree only by the polynomial kernel.');
    }
    function syncRail() { gB.hidden = st.view !== 'two'; gA.hidden = st.view === 'all'; modelControls('A'); if (st.view === 'two') modelControls('B'); }

    /* ---------- stage: one, two or ten canvases ---------- */
    let cvs = [];   // { cv, slot, model key, cache }
    function buildStage() {
      L.stage.innerHTML = ''; cvs = [];
      L.stage.className = 'pg-stage cl-' + st.view;
      if (st.view === 'all') {
        ORDER.forEach(k => { const c = PG.canvas(L.stage, { label: A.MODELS[k].name + ' on the same points', caption: SHORT[k] }); c.el.classList.add('cl-mini'); cvs.push({ c, key: k, slot: null }); });
      } else {
        const slots = st.view === 'two' ? ['A', 'B'] : ['A'];
        slots.forEach(s => { const c = PG.canvas(L.stage, { label: 'The plane with the training points and the decision regions', drag: true }); cvs.push({ c, slot: s }); });
      }
      cvs.forEach(o => attach(o));
    }
    if (!document.getElementById('cl-style')) {
      const s = document.createElement('style'); s.id = 'cl-style';
      s.textContent = '.pg-stage.cl-two{grid-template-columns:1fr 1fr}.pg-stage.cl-all{grid-template-columns:repeat(5,minmax(0,1fr));grid-template-rows:none;align-content:center}.pg-stage.cl-all .pg-cv{aspect-ratio:1}.pg-stage.cl-all .pg-cv{cursor:pointer}@media (max-width:760px){.pg-stage.cl-two{grid-template-columns:1fr}.pg-stage.cl-all{grid-template-columns:repeat(2,minmax(0,1fr))}.pg-stage.cl-all .pg-cv{min-height:0}}';
      document.head.appendChild(s);
    }

    /* ---------- data ---------- */
    function newData() {
      if (st.data === 'draw') { X = []; Y = []; K = 2; }
      else { const D = M.data2d(st.data, { n: st.n, noise: st.noise, seed: st.seed }); X = D.X; Y = D.y; K = D.k; }
      split(); save(); refit();
    }
    function split() {
      const r = M.rng(st.seed * 31 + 7);
      isTest = X.map(() => st.hold && r() < 0.3);
    }
    const trainIdx = () => X.map((_, i) => i).filter(i => !isTest[i]);
    function save() {
      const o = { d: st.data, n: st.n, noise: st.noise, seed: st.seed, view: st.view, m: st.A, hold: st.hold ? 1 : '' };
      for (const [k, v] of Object.entries(st.hp.A)) o['a_' + k] = v;
      if (st.view === 'two') { o.mb = st.B; for (const [k, v] of Object.entries(st.hp.B)) o['b_' + k] = v; }
      api.save(o);
    }

    /* ---------- fitting ---------- */
    let soon = 0;
    const refitSoon = () => { cancelAnimationFrame(soon); soon = requestAnimationFrame(refit); };
    function fitOne(key, hp) {
      const ids = trainIdx(), Xt = ids.map(i => X[i]), Yt = ids.map(i => Y[i]);
      const Kt = Math.max(2, ...Yt.map(v => v + 1));
      const present = new Set(Yt);
      if (Xt.length < 2 || present.size < 2) return { err: 'Add points of at least two classes.' };
      for (let c = 0; c < Kt; c++) if (!present.has(c)) return { err: `Class ${CLS[c]} has no training points: add some, or erase the higher class.` };
      if ((key === 'lda' || key === 'qda') && [...Array(Kt).keys()].some(c => Yt.filter(v => v === c).length < 3)) return { err: 'Discriminant analysis needs at least three points per class.' };
      try {
        const t0 = performance.now(), m = A.MODELS[key].fit(Xt, Yt, Kt, fitParams(key, hp));
        m.ms = performance.now() - t0; m.ids = ids; m.key = key; m.hp = hp; m.Kt = Kt;
        return m;
      } catch (e) { return { err: 'This model could not be fitted to these points (' + e.message + ').' }; }
    }
    function refit() {
      K = Math.max(2, ...Y.map(v => v + 1));
      if (st.view === 'all') { all = {}; ORDER.forEach(k => (all[k] = fitOne(k, hpDefaults(k)))); fit.A = all[st.A]; }
      else { fit.A = fitOne(st.A, st.hp.A); fit.B = st.view === 'two' ? fitOne(st.B, st.hp.B) : null; }
      cvs.forEach(o => (o.cache = null));
      save(); metrics(); draw(); insp.refresh();
    }
    const modelOf = o => (o.slot ? fit[o.slot] : all[o.key]);
    function metrics() {
      const m = fit.A;
      if (!m || m.err) { met.set('–', '–', '–'); metNote.textContent = m ? m.err : ''; return; }
      const te = X.map((_, i) => i).filter(i => isTest[i]);
      const accT = A.accuracy(m, m.ids.map(i => X[i]), m.ids.map(i => Y[i])), accV = te.length ? A.accuracy(m, te.map(i => X[i]), te.map(i => Y[i])) : NaN;
      met.set((100 * accT).toFixed(1) + '%', te.length ? (100 * accV).toFixed(1) + '%' : 'no test set', m.kind === 'svm' ? 'n/a' : F(A.logLoss(m, m.ids.map(i => X[i]), m.ids.map(i => Y[i])), 3));
      let note = `${st.view === 'two' ? 'Model A: ' : ''}fitted in ${m.ms < 1 ? '<1' : m.ms.toFixed(0)} ms. `;
      if (m.kind === 'svm') { const nsv = new Set(m.pairs.flatMap(p => p.sv.map(t => t.i))).size; note += `${nsv} support vectors. ` + (m.pairs.every(p => p.converged) ? '' : 'The solver stopped before full convergence. '); }
      if (m.kind === 'tree') note += `Depth ${m.depth}, ${m.leaves} leaves. `;
      if (m.kind === 'logreg') note += `${m.names.length} features, ${m.iters} Newton steps. `;
      if (m.kind === 'svm') note += 'Log loss needs probabilities; an SVM gives scores.';
      if (st.view === 'two' && fit.B && !fit.B.err && !fit.A.err) { const dis = X.filter((x) => A.predict(fit.A, x) !== A.predict(fit.B, x)).length; note += ` The two models disagree on ${dis} of ${X.length} points (ringed).`; }
      metNote.textContent = note;
    }

    /* ---------- drawing ---------- */
    const pxBox = (c) => { const f = c.fit(); const v = PG.view(BOX, f.w, f.h, { equal: true, pad: 6 }); return { f, v }; };
    // the probability grid of a model over the view (cached until the model or size changes)
    function grid(o, v, step) {
      const m = modelOf(o);
      if (o.cache && o.cache.w === v.w && o.cache.h === v.h && o.cache.m === m && o.cache.step === step) return o.cache;
      const W = Math.ceil((v.X(1) - v.X(-1)) / step) + 1, H = Math.ceil((v.Y(-1) - v.Y(1)) / step) + 1, G = [];
      for (let j = 0; j < H; j++) { const row = []; for (let i = 0; i < W; i++) { const x = [-1 + 2 * i / (W - 1), 1 - 2 * j / (H - 1)]; row.push(m.proba(x)); } G.push(row); }
      o.cache = { w: v.w, h: v.h, m, step, G, W, H };
      return o.cache;
    }
    function paintField(ctx, o, v, C, step) {
      const m = modelOf(o);
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, v.w, v.h);
      if (!m || m.err) return;
      const g = grid(o, v, step), cl = C.cls.map(PG.rgb), sf = PG.rgb(C.surface), Kt = m.Kt;
      const off = document.createElement('canvas'); off.width = g.W; off.height = g.H;
      const oc = off.getContext('2d'), img = oc.createImageData(g.W, g.H), d = img.data;
      for (let j = 0; j < g.H; j++) for (let i = 0; i < g.W; i++) {
        const p = g.G[j][i], k = 4 * (j * g.W + i), top = Math.max(...p);
        let r = 0, gg = 0, b = 0; p.forEach((q, c) => { r += q * cl[c][0]; gg += q * cl[c][1]; b += q * cl[c][2]; });
        const conf = st.show.conf ? (top - 1 / Kt) / (1 - 1 / Kt) : 1, a = 0.14 + 0.44 * conf;
        if (!st.show.conf) { const c = M.argmax(p); r = cl[c][0]; gg = cl[c][1]; b = cl[c][2]; }
        d[k] = sf[0] + (r - sf[0]) * a; d[k + 1] = sf[1] + (gg - sf[1]) * a; d[k + 2] = sf[2] + (b - sf[2]) * a; d[k + 3] = 255;
      }
      oc.putImageData(img, 0, 0);
      ctx.save(); ctx.imageSmoothingEnabled = true;
      ctx.drawImage(off, 0, 0, g.W, g.H, v.X(-1), v.Y(1), v.X(1) - v.X(-1), v.Y(-1) - v.Y(1));
      ctx.restore();
      if (st.show.line) {
        ctx.strokeStyle = PG.rgba(C.ink, 0.75); ctx.lineWidth = 1.6;
        for (let c = 0; c < (Kt === 2 ? 1 : Kt); c++) gridContour(ctx, g, v, p => { let o2 = -1; p.forEach((q, cc) => { if (cc !== c && q > o2) o2 = q; }); return p[c] - o2; });
      }
    }
    // marching squares on a value computed from each cached probability vector
    function gridContour(ctx, g, v, val) {
      const sx = (v.X(1) - v.X(-1)) / (g.W - 1), sy = (v.Y(-1) - v.Y(1)) / (g.H - 1), x0 = v.X(-1), y0 = v.Y(1);
      const V = g.G.map(row => row.map(val)), lp = (u, w) => u / (u - w);
      ctx.beginPath();
      for (let j = 0; j < g.H - 1; j++) for (let i = 0; i < g.W - 1; i++) {
        const a = V[j][i], b = V[j][i + 1], cc = V[j + 1][i + 1], dd = V[j + 1][i], pts = [];
        if ((a > 0) !== (b > 0)) pts.push([i + lp(a, b), j]);
        if ((b > 0) !== (cc > 0)) pts.push([i + 1, j + lp(b, cc)]);
        if ((dd > 0) !== (cc > 0)) pts.push([i + lp(dd, cc), j + 1]);
        if ((a > 0) !== (dd > 0)) pts.push([i, j + lp(a, dd)]);
        for (let q = 0; q + 1 < pts.length; q += 2) { ctx.moveTo(x0 + pts[q][0] * sx, y0 + pts[q][1] * sy); ctx.lineTo(x0 + pts[q + 1][0] * sx, y0 + pts[q + 1][1] * sy); }
      }
      ctx.stroke();
    }
    function drawPoints(ctx, v, C, o, r) {
      const m = modelOf(o), other = st.view === 'two' ? (o.slot === 'A' ? fit.B : fit.A) : null;
      const sel = insp.active(), selPt = sel && sel.kind === 'pt' ? sel.id : -1;
      X.forEach((x, i) => {
        const px = v.X(x[0]), py = v.Y(x[1]), col = C.cls[Y[i]];
        if (other && m && !m.err && !other.err && A.predict(m, x) !== A.predict(other, x)) { ctx.beginPath(); ctx.arc(px, py, r + 4.5, 0, 7); ctx.strokeStyle = C.purple; ctx.lineWidth = 2; ctx.stroke(); }
        const wrong = m && !m.err && A.predict(m, x) !== Y[i];
        if (isTest[i]) PG.marker(ctx, px, py, r, Y[i], C.surface, col, 2);
        else PG.marker(ctx, px, py, r, Y[i], col, wrong ? C.ink : PG.rgba(C.surface, 0.9), wrong ? 1.8 : 1);
        if (i === selPt || i === dragI) { ctx.beginPath(); ctx.arc(px, py, r + 6, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.stroke(); }
      });
    }
    // what the selected model looks like inside, plus overlays for the inspected location
    function drawInner(ctx, v, C, m, q) {
      if (!m || m.err) return;
      const Xt = m.ids.map(i => X[i]);
      ctx.save();
      if (m.kind === 'tree' && st.show.inner) {
        ctx.strokeStyle = PG.rgba(C.ink, 0.35); ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
        for (const r of m.rects([-1, 1, -1, 1])) { ctx.strokeRect(v.X(r.box[0]), v.Y(r.box[3]), v.X(r.box[1]) - v.X(r.box[0]), v.Y(r.box[2]) - v.Y(r.box[3])); }
        ctx.setLineDash([]);
        if (q) { const leaf = m.explain(q).path.pop(); const r = m.rects([-1, 1, -1, 1]).find(t => t.node === leaf); if (r) { ctx.strokeStyle = C.purple; ctx.lineWidth = 2.5; ctx.strokeRect(v.X(r.box[0]), v.Y(r.box[3]), v.X(r.box[1]) - v.X(r.box[0]), v.Y(r.box[2]) - v.Y(r.box[3])); } }
      }
      if ((m.kind === 'lda' || m.kind === 'qda' || m.kind === 'gnb') && st.show.inner) {
        for (let c = 0; c < m.Kt; c++) {
          const S = m.kind === 'lda' ? m.Sigma : m.kind === 'qda' ? m.Sigma[c] : [[m.va[c][0], 0], [0, m.va[c][1]]];
          for (const kk of [1, 2]) { PG.ellipse(ctx, v, m.mu[c], S, kk); ctx.strokeStyle = PG.rgba(C.cls[c], kk === 1 ? 0.95 : 0.5); ctx.lineWidth = kk === 1 ? 2 : 1.2; ctx.stroke(); }
          const px = v.X(m.mu[c][0]), py = v.Y(m.mu[c][1]);
          ctx.beginPath(); ctx.moveTo(px - 6, py - 6); ctx.lineTo(px + 6, py + 6); ctx.moveTo(px + 6, py - 6); ctx.lineTo(px - 6, py + 6); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.5; ctx.stroke();
        }
      }
      if (m.kind === 'svm' && st.show.inner) {
        const svs = new Map(); m.pairs.forEach(p => p.sv.forEach(t => svs.set(t.i, t)));
        svs.forEach((t, i) => { const x = Xt[i]; ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), 8.5, 0, 7); ctx.strokeStyle = t.bound ? C.rose : C.ink; ctx.lineWidth = 1.6; ctx.setLineDash(t.bound ? [2, 2] : []); ctx.stroke(); ctx.setLineDash([]); });
        if (m.Kt === 2) {   // the margin: f(x) = ±1
          ctx.strokeStyle = PG.rgba(C.ink, 0.55); ctx.lineWidth = 1.2; ctx.setLineDash([5, 4]);
          const g = grid(cvs.find(o => modelOf(o) === m), v, dragging ? 9 : 4);   // the shading grid holds σ(2f), so f = ±1 is p = σ(±2)
          for (const lev of [M.sigmoid(-2), M.sigmoid(2)]) gridContour(ctx, g, v, p => p[1] - lev);
          ctx.setLineDash([]);
        }
        if (q) { const e = m.explain(q).pairs[0]; e.terms.slice(0, 6).forEach(t => { const x = Xt[t.i]; ctx.beginPath(); ctx.moveTo(v.X(q[0]), v.Y(q[1])); ctx.lineTo(v.X(x[0]), v.Y(x[1])); ctx.strokeStyle = PG.rgba(t.contrib > 0 ? C.cls[e.b] : C.cls[e.a], 0.85); ctx.lineWidth = 1 + 4 * Math.min(1, Math.abs(t.contrib) / Math.abs(e.terms[0].contrib || 1)); ctx.stroke(); }); }
      }
      if (m.kind === 'knn' && q) {
        const nb = m.neighbors(q), far = nb[nb.length - 1].d;
        nb.forEach(t => { const x = Xt[t.i]; ctx.beginPath(); ctx.moveTo(v.X(q[0]), v.Y(q[1])); ctx.lineTo(v.X(x[0]), v.Y(x[1])); ctx.strokeStyle = PG.rgba(C.cls[Y[m.ids[t.i]]], 0.9); ctx.lineWidth = 1.6; ctx.stroke(); });
        ctx.beginPath();
        if (m.metric === 'manhattan') { ctx.moveTo(v.X(q[0] - far), v.Y(q[1])); ctx.lineTo(v.X(q[0]), v.Y(q[1] + far)); ctx.lineTo(v.X(q[0] + far), v.Y(q[1])); ctx.lineTo(v.X(q[0]), v.Y(q[1] - far)); ctx.closePath(); }
        else ctx.arc(v.X(q[0]), v.Y(q[1]), far * v.sx, 0, 7);
        ctx.strokeStyle = C.purple; ctx.lineWidth = 1.6; ctx.setLineDash([4, 3]); ctx.stroke(); ctx.setLineDash([]);
      }
      if (m.kind === 'logreg' && m.degree === 1 && m.Kt === 2 && st.show.inner) {
        // the weight vector, drawn from the boundary point closest to the origin: it points toward class B
        const w = m.W[0], b = m.b[0], ww = w[0] * w[0] + w[1] * w[1];
        if (ww > 1e-9) { const p0 = [-b * w[0] / ww, -b * w[1] / ww], len = 0.25 / Math.sqrt(ww); if (Math.abs(p0[0]) < 1 && Math.abs(p0[1]) < 1) PG.arrow(ctx, v.X(p0[0]), v.Y(p0[1]), v.X(p0[0] + w[0] * len), v.Y(p0[1] + w[1] * len), { color: C.purple, lw: 2.5, head: 9 }); }
      }
      ctx.restore();
    }
    function drawQuery(ctx, v, C, q) {
      const px = v.X(q[0]), py = v.Y(q[1]);
      ctx.beginPath(); ctx.arc(px, py, 9, 0, 7); ctx.fillStyle = PG.rgba(C.surface, 0.85); ctx.fill(); ctx.strokeStyle = C.purple; ctx.lineWidth = 2.4; ctx.stroke();
      PG.text(ctx, '?', px, py + 0.5, { C, bold: true, size: 12, align: 'center', color: C.purple });
    }
    function draw() {
      const C = PG.col();
      const sel = insp.active();
      const q = sel ? (sel.kind === 'q' ? sel.x : sel.kind === 'pt' && X[sel.id] ? X[sel.id] : null) : null;
      cvs.forEach(o => {
        if (!o.c.visible()) return;
        const { f, v } = pxBox(o.c), ctx = f.ctx;
        const step = st.view === 'all' ? 6 : dragging ? 9 : 4;
        paintField(ctx, o, v, C, step);
        ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(v.X(-1), v.Y(1), v.X(1) - v.X(-1), v.Y(-1) - v.Y(1));
        const m = modelOf(o);
        if (st.view !== 'all') drawInner(ctx, v, C, m, q);
        drawPoints(ctx, v, C, o, st.view === 'all' ? 2.6 : 4.6);
        if (q && sel.kind === 'q') drawQuery(ctx, v, C, q);
        if (m && m.err) PG.text(ctx, m.err, v.w / 2, v.h / 2, { C, align: 'center', size: 13, halo: true, color: C.ink2 });
        if (st.view === 'two') PG.text(ctx, (o.slot === 'A' ? 'A · ' : 'B · ') + SHORT[st[o.slot]], 10, 14, { C, bold: true, size: 12.5, halo: true });
        if (st.view === 'all' && m && !m.err) {
          const te = X.map((_, i) => i).filter(i => isTest[i]);
          const acc = te.length ? A.accuracy(m, te.map(i => X[i]), te.map(i => Y[i])) : A.accuracy(m, m.ids.map(i => X[i]), m.ids.map(i => Y[i]));
          PG.text(ctx, (100 * acc).toFixed(0) + '% ' + (te.length ? 'test' : 'train'), v.w - 6, v.h - 10, { C, align: 'right', bold: true, size: 11, halo: true, color: C.ink });
        }
      });
    }
    const repaintAll = () => { cvs.forEach(o => (o.cache = null)); draw(); };

    /* ---------- pointer ---------- */
    function attach(o) {
      const el = o.c.el;
      const toData = p => { const { v } = pxBox(o.c); return { v, x: [M.clamp(v.ix(p.x), -1, 1), M.clamp(v.iy(p.y), -1, 1)], inside: Math.abs(v.ix(p.x)) <= 1.02 && Math.abs(v.iy(p.y)) <= 1.02 }; };
      const nearest = (p, rad) => { const { v } = pxBox(o.c); let b = -1, bd = rad; X.forEach((x, i) => { const d = Math.hypot(v.X(x[0]) - p.x, v.Y(x[1]) - p.y); if (d < bd) { bd = d; b = i; } }); return b; };
      if (st.view === 'all') {
        PG.pointer(el, { click: () => { st.A = o.key; st.hp.A = hpDefaults(o.key); st.view = 'one'; segView.set('one', true); buildStage(); syncRail(); refit(); }, hover: () => insp.hover({ kind: 'model', id: o.key }), leave: () => insp.hover(null) });
        el.title = 'Open ' + A.MODELS[o.key].name;
        return;
      }
      PG.pointer(el, {
        down: p => { if (st.mode !== 'inspect') return false; const i = nearest(p, 10); if (i < 0) return false; dragI = i; return true; },
        drag: p => { if (dragI < 0) return; dragging = true; const t = toData(p); X[dragI] = t.x; refitSoon(); },
        up: () => { if (dragging) { dragging = false; const i = dragI; dragI = -1; refit(); insp.pin({ kind: 'pt', id: i }); } dragI = -1; },
        click: p => {
          const t = toData(p); if (!t.inside) return;
          if (st.mode === 'inspect') { const i = nearest(p, 9); insp.toggle(i >= 0 ? { kind: 'pt', id: i } : { kind: 'q', id: t.x.map(a => a.toFixed(3)).join(','), x: t.x }); draw(); }
          else if (st.mode === 'erase') { const i = nearest(p, 12); if (i >= 0) { X.splice(i, 1); Y.splice(i, 1); isTest.splice(i, 1); insp.pin(null); refit(); } }
          else { X.push(t.x); Y.push(+st.mode); isTest.push(false); refit(); }
        },
        hover: p => { if (st.mode !== 'inspect') return; const i = nearest(p, 9); const t = toData(p); insp.hover(i >= 0 ? { kind: 'pt', id: i } : t.inside ? { kind: 'q', id: t.x.map(a => a.toFixed(2)).join(','), x: t.x } : null); el.style.cursor = i >= 0 ? 'grab' : 'crosshair'; if (insp.pinned == null) drawSoon(); },
        leave: () => { insp.hover(null); drawSoon(); }
      });
      el.addEventListener('keydown', e => {
        const s = insp.pinned, d = { ArrowLeft: [-0.05, 0], ArrowRight: [0.05, 0], ArrowUp: [0, 0.05], ArrowDown: [0, -0.05] }[e.key];
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); insp.pin({ kind: 'q', id: '0,0', x: [0, 0] }); draw(); }
        else if (d) { e.preventDefault(); const x0 = s && s.x ? s.x : s && s.kind === 'pt' ? X[s.id] : [0, 0]; const x = [M.clamp(x0[0] + d[0], -1, 1), M.clamp(x0[1] + d[1], -1, 1)]; insp.pin({ kind: 'q', id: x.join(','), x }); draw(); }
      });
    }
    let dsoon = 0;
    const drawSoon = () => { cancelAnimationFrame(dsoon); dsoon = requestAnimationFrame(draw); };

    /* ---------- Inspector ---------- */
    const dotc = (c, C) => `<span class="cl-dot" style="--c:${C.cls[c]}">${['●', '■', '▲'][c]} ${CLS[c]}</span>`;
    if (!document.getElementById('cl-style2')) {
      const s = document.createElement('style'); s.id = 'cl-style2';
      s.textContent = '.cl-dot{color:var(--c);font:700 1em var(--ui);white-space:nowrap}.cl-two{border-top:2px solid var(--line);margin-top:.8em;padding-top:.5em}.cl-bar{display:inline-block;height:.6em;background:var(--c);border-radius:2px;vertical-align:middle;margin-right:.3em}';
      document.head.appendChild(s);
    }
    const probRows = (p, C) => p.map((q, c) => [dotc(c, C), `<span class="cl-bar" style="--c:${C.cls[c]};width:${(q * 5).toFixed(2)}em"></span>${q.toFixed(3)}`]);
    const IDLE = {
      logreg: () => ({ body: '<p>Logistic regression turns a weighted sum of the features into a probability. With degree 1 the boundary is a straight line; adding squares and products of the features (polynomial degree 2, 3, …) lets it bend. The L2 penalty λ keeps the weights small, which smooths the boundary.</p>', tex: ['p(B\\mid x)=\\sigma(z)=\\frac{1}{1+e^{-z}},\\quad z=w^\\top\\phi(x)+b', '\\min_{w,b}\\ \\frac1n\\sum_i \\ell\\big(y_i,\\sigma(z_i)\\big)+\\frac{\\lambda}{2}\\lVert w\\rVert^2'] }),
      knn: () => ({ body: '<p>k-nearest neighbors (k-NN) keeps every training point. To classify a place, it finds the k closest training points and lets them vote. Small k follows every point (and its noise); large k smooths the boundary.</p>', tex: 'p(c\\mid x)=\\frac{1}{k}\\sum_{i\\in N_k(x)}\\mathbb 1[y_i=c]' }),
      gnb: () => ({ body: '<p>Gaussian naive Bayes models each class as a Gaussian whose features are independent (axis-aligned ellipses), then applies Bayes\' rule. The "naive" independence assumption makes it fast and often good enough, but it cannot tilt its ellipses.</p>', tex: 'p(c\\mid x)\\propto \\pi_c\\,\\mathcal N(x_1;\\mu_{c1},\\sigma^2_{c1})\\,\\mathcal N(x_2;\\mu_{c2},\\sigma^2_{c2})' }),
      lda: () => ({ body: '<p>Linear discriminant analysis (LDA) models every class as a Gaussian with the same covariance (the ellipses all have the same shape). The log-ratio of two classes is then linear in x, so the boundaries are straight lines.</p>', tex: '\\delta_c(x)=x^\\top\\Sigma^{-1}\\mu_c-\\tfrac12\\mu_c^\\top\\Sigma^{-1}\\mu_c+\\log\\pi_c' }),
      qda: () => ({ body: '<p>Quadratic discriminant analysis (QDA) gives every class its own covariance, so the boundaries are curves (conic sections). Shrinkage r pulls each covariance toward a circle, which helps when a class has few points.</p>', tex: '\\delta_c(x)=-\\tfrac12\\log\\lvert\\Sigma_c\\rvert-\\tfrac12(x-\\mu_c)^\\top\\Sigma_c^{-1}(x-\\mu_c)+\\log\\pi_c' }),
      tree: () => ({ body: '<p>A decision tree asks yes/no questions about one feature at a time. Each split is the threshold that lowers the impurity the most; the regions are rectangles (dashed). Deep trees memorize; shallow trees underfit.</p>', tex: ['\\text{Gini}=1-\\sum_c p_c^2,\\qquad \\text{entropy}=-\\sum_c p_c\\log_2 p_c', '\\Delta=I(\\text{parent})-\\tfrac{n_L}{n}I(L)-\\tfrac{n_R}{n}I(R)'] }),
      forest: () => ({ body: '<p>A random forest grows many trees, each on a bootstrap sample (drawn with replacement) and each trying a random feature at every split, then averages them. Averaging many different, overfit trees cancels much of their variance.</p>', tex: 'p(c\\mid x)=\\frac1T\\sum_{t=1}^T p_t(c\\mid x)' }),
      ada: () => ({ body: '<p>AdaBoost trains small trees one after another. After each round it raises the weight of the points that round got wrong, so the next tree focuses on them. The final vote weighs each tree by how accurate it was.</p>', tex: ['\\alpha_m=\\eta\\Big(\\log\\frac{1-\\varepsilon_m}{\\varepsilon_m}+\\log(K-1)\\Big)', 'w_i\\leftarrow w_i\\,e^{\\alpha_m\\mathbb 1[h_m(x_i)\\ne y_i]}'] }),
      gboost: () => ({ body: '<p>Gradient boosting adds small regression trees one at a time. Each tree is fitted to the residuals y − p of the current model (the negative gradient of the log loss), and its leaves take one Newton step. The learning rate η shrinks every step.</p>', tex: 'F_m(x)=F_{m-1}(x)+\\eta\\,h_m(x),\\qquad p(B\\mid x)=\\sigma\\big(F_M(x)\\big)' }),
      svm: () => ({ body: '<p>A support vector machine (SVM) finds the boundary with the widest margin. Only the support vectors (ringed) matter; dashed rings sit inside the margin or on the wrong side, with α at its cap C. A kernel K measures similarity, letting the boundary curve. Large C or large γ fit the training points tightly.</p>', tex: ['f(x)=\\sum_{i\\in SV}\\alpha_i y_i K(x_i,x)+b', '\\max_\\alpha \\sum_i\\alpha_i-\\tfrac12\\sum_{i,j}\\alpha_i\\alpha_j y_i y_j K(x_i,x_j),\\ \\ 0\\le\\alpha_i\\le C'] })
    };
    function explainModel(m, x, C, label) {
      const e = m.explain(x), Kt = m.Kt, name = A.MODELS[m.key].name;
      const pred = A.predict(m, x);
      const head = `<p><b>${label ? label + ' · ' : ''}${name}</b> predicts ${dotc(pred, C)}.</p>`;
      const xx = `\\mathbf x=(${T.n(x[0], 2)},\\ ${T.n(x[1], 2)})`;
      if (m.kind === 'logreg') {
        if (Kt === 2) {
          const terms = m.names.map((nm, j) => [nm, e.features[j], m.W[0][j], e.terms[0][j]]).sort((a, b) => Math.abs(b[3]) - Math.abs(a[3]));
          return { body: head + '<p>The score z adds up feature × weight, plus the bias. A positive z means class B. The sigmoid turns z into a probability.</p>',
            tex: [`z=b+\\sum_j w_j\\phi_j(\\mathbf x)=${T.n(m.b[0])}${terms.slice(0, 4).map(t => (t[3] < 0 ? '' : '+') + T.n(t[3])).join('')}${terms.length > 4 ? '+\\dots' : ''}=${T.n(e.z[0])}`, `p(B\\mid\\mathbf x)=\\sigma(${T.n(e.z[0])})=\\frac{1}{1+e^{${T.n(-e.z[0])}}}=${T.n(e.proba[1])}`],
            rows: [['feature φ', 'value · weight = term']].concat(terms.slice(0, 6).map(t => [`\\(${t[0]}\\)`, `${F(t[1], 2)} · ${F(t[2], 2)} = ${F(t[3], 3)}`])) };
        }
        return { body: head + '<p>One score per class, each a weighted sum of the features. Softmax turns the scores into probabilities that add to 1.</p>', tex: [`z_c=w_c^\\top\\phi(\\mathbf x)+b_c:\\quad ${e.z.map((v, c) => `z_${CLS[c]}=${T.n(v)}`).join(',\\ ')}`, `p(c\\mid\\mathbf x)=\\frac{e^{z_c}}{\\sum_{c'}e^{z_{c'}}}`], rows: probRows(e.proba, C) };
      }
      if (m.kind === 'knn') {
        const nb = e.neighbors, cnt = M.zeros(Kt); nb.forEach(t => (cnt[t.c] += t.w));
        const tot = cnt.reduce((a, b) => a + b, 0);
        return { body: head + `<p>The ${m.k} nearest training points (lines on the plane, inside the dashed ${m.metric === 'manhattan' ? 'diamond' : 'circle'}) vote${m.weights === 'distance' ? ', each weighted by 1 / distance' : ''}.</p>`,
          tex: `p(c\\mid\\mathbf x)=${m.weights === 'distance' ? '\\frac{\\sum_{i\\in N_k,\\,y_i=c} 1/d_i}{\\sum_{i\\in N_k}1/d_i}' : '\\frac{\\#\\{i\\in N_k: y_i=c\\}}{k}'}:\\ ${cnt.map((v, c) => `${CLS[c]}=${m.weights === 'distance' ? T.n(v / tot) : v + '/' + m.k}`).join(',\\ ')}`,
          rows: [['neighbor (class)', 'distance']].concat(nb.slice(0, 12).map((t, r) => [`${r + 1}. ${dotc(t.c, C)} #${m.ids[t.i]}`, F(t.d, 3)])).concat(nb.length > 12 ? [['…', `${nb.length - 12} more`]] : []) };
      }
      if (m.kind === 'gnb') {
        return { body: head + '<p>For each class, add the log prior and the log density of each feature on its own (independence). The largest total wins; softmax gives the probabilities.</p>',
          tex: [`\\log p(c\\mid\\mathbf x)=\\log\\pi_c+\\log\\mathcal N(x_1)+\\log\\mathcal N(x_2)-\\log Z`].concat(e.joint.map((v, c) => `${CLS[c]}:\\ ${T.n(e.logPrior[c], 2)}${e.ll[c][0] < 0 ? '' : '+'}${T.n(e.ll[c][0], 2)}${e.ll[c][1] < 0 ? '' : '+'}${T.n(e.ll[c][1], 2)}=${T.n(v, 2)}`)),
          rows: probRows(e.proba, C) };
      }
      if (m.kind === 'lda' || m.kind === 'qda') {
        const tx = m.kind === 'lda' ? e.delta.map((v, c) => `\\delta_${CLS[c]}(\\mathbf x)=${T.n(v, 3)}`) : e.parts.map((t, c) => `\\delta_${CLS[c]}=-\\tfrac12(${T.n(t.logdet, 2)})-\\tfrac12(${T.n(t.maha, 2)})+(${T.n(t.logPrior, 2)})=${T.n(e.delta[c], 2)}`);
        return { body: head + (m.kind === 'lda' ? '<p>Each class scores x with a linear function built from its mean and the shared covariance (the ellipses all have one shape). The highest score wins.</p>' : '<p>Each class scores x by its log-determinant (wider classes pay a price), the squared Mahalanobis distance from its mean, and its prior.</p>'), tex: tx, rows: probRows(e.proba, C) };
      }
      if (m.kind === 'tree') {
        const crit = m.hp.criterion === 'entropy' ? 'entropy' : 'Gini';
        const steps = e.path.map((nd, d) => {
          const cn = nd.counts.map((v, c) => `${CLS[c]}:${v}`).join(' ');
          if (!nd.left) return `<b>Leaf</b> with ${nd.n} points (${cn}), ${crit} ${F(nd.impurity, 3)}: predicts ${dotc(pred, C)}.`;
          const f = nd.feature, go = x[f] <= nd.threshold;
          return `Is \\(x_${f + 1}\\le ${T.n(nd.threshold, 3)}\\)? <b>${go ? 'Yes' : 'No'}</b> (\\(x_${f + 1}=${T.n(x[f], 3)}\\)). This node: ${nd.n} points (${cn}), ${crit} ${F(nd.impurity, 3)}; the split lowers it by ${F(nd.gain, 3)}.`;
        });
        return { body: head + '<p>Follow the questions from the root. The leaf (purple box) predicts the share of each class among its training points.</p>', steps, tex: `p(c\\mid\\mathbf x)=\\frac{n_c(\\text{leaf})}{n(\\text{leaf})}`, rows: probRows(e.proba, C) };
      }
      if (m.kind === 'forest') {
        return { body: head + `<p>Each of the ${m.trees.length} trees gives its own leaf probabilities; the forest averages them. The bars below show each tree's probability for the winning class.</p>`, tex: `p(c\\mid\\mathbf x)=\\frac1{${m.trees.length}}\\sum_t p_t(c\\mid\\mathbf x)`,
          rows: probRows(e.proba, C).concat([['trees voting', e.votes.map((v, c) => `${CLS[c]} ${v}`).join(' · ')]]),
          mini: (ctx, w, h) => { const c = pred, n = e.perTree.length, bw = (w - 20) / n; e.perTree.forEach((p, t) => { const hh = (h - 28) * p[c]; ctx.fillStyle = PG.rgba(C.cls[M.argmax(p)], 0.85); ctx.fillRect(10 + t * bw, h - 14 - hh, Math.max(1, bw - 1.5), hh); }); ctx.strokeStyle = C.ink2; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(8, h - 14 - (h - 28) * e.proba[c]); ctx.lineTo(w - 8, h - 14 - (h - 28) * e.proba[c]); ctx.stroke(); ctx.setLineDash([]); PG.text(ctx, `each tree's p(${CLS[c]}) · dashed: the average`, 10, 9, { C, size: 10.5, color: C.ink2 }); } };
      }
      if (m.kind === 'ada') {
        return { body: head + `<p>Each of the ${e.rounds.length} small trees votes for one class with weight α (taller bars: more accurate trees). The weighted votes, turned into probabilities, decide.</p>`,
          tex: [`v_c=\\sum_m \\alpha_m\\,\\mathbb 1[h_m(\\mathbf x)=c]:\\ ${e.votes.map((v, c) => `v_${CLS[c]}=${T.n(v, 2)}`).join(',\\ ')}`],
          rows: probRows(e.proba, C).concat(e.rounds.slice(0, 5).map((r, i) => [`round ${i + 1}: error ${F(r.err, 3)}`, `α = ${F(r.alpha, 3)} → ${CLS[r.c]}`])),
          mini: (ctx, w, h) => { const n = e.rounds.length, bw = (w - 20) / n, amax = Math.max(...e.rounds.map(r => r.alpha)); e.rounds.forEach((r, t) => { const hh = (h - 28) * r.alpha / amax; ctx.fillStyle = C.cls[r.c]; ctx.fillRect(10 + t * bw, h - 14 - hh, Math.max(1, bw - 1.5), hh); }); PG.text(ctx, 'α of each round, colored by its vote here', 10, 9, { C, size: 10.5, color: C.ink2 }); } };
      }
      if (m.kind === 'gboost') {
        const series = []; let f = e.F0.slice(); series.push(Kt === 2 ? M.sigmoid(f[0]) : M.softmax(f)[pred]);
        e.steps.forEach(s => { f = f.map((v, c) => v + e.lr * s[c]); series.push(Kt === 2 ? M.sigmoid(f[0]) : M.softmax(f)[pred]); });
        const sumH = Kt === 2 ? e.steps.reduce((a, s) => a + s[0], 0) : null;
        return { body: head + `<p>The score starts at the log-odds of the class shares and each of the ${e.steps.length} trees adds a small correction. The curve shows the probability of ${CLS[pred]} after each round.</p>`,
          tex: Kt === 2 ? [`F(\\mathbf x)=F_0+\\eta\\sum_m h_m(\\mathbf x)=${T.n(e.F0[0])}+${T.n(e.lr, 2)}\\times(${T.n(sumH)})=${T.n(e.F[0])}`, `p(B\\mid\\mathbf x)=\\sigma(${T.n(e.F[0])})=${T.n(e.proba[1])}`] : [`F_c(\\mathbf x)=F_{0,c}+\\eta\\sum_m h_{m,c}(\\mathbf x):\\ ${e.F.map((v, c) => `F_${CLS[c]}=${T.n(v, 2)}`).join(',\\ ')}`],
          rows: probRows(e.proba, C),
          mini: (ctx, w, h) => { ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(10, h - 14 - (h - 28) * 0.5); ctx.lineTo(w - 10, h - 14 - (h - 28) * 0.5); ctx.stroke(); ctx.beginPath(); series.forEach((p, t) => { const px = 10 + (w - 20) * t / Math.max(1, series.length - 1), py = h - 14 - (h - 28) * p; t ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }); ctx.strokeStyle = C.cls[pred]; ctx.lineWidth = 2.2; ctx.stroke(); PG.text(ctx, `p(${CLS[pred]}) after each round (0 → ${series.length - 1})`, 10, 9, { C, size: 10.5, color: C.ink2 }); } };
      }
      if (m.kind === 'svm') {
        const kt = m.hp.kernel === 'rbf' ? `K(\\mathbf x_i,\\mathbf x)=e^{-${T.n(m.hp.gamma, 2)}\\lVert\\mathbf x_i-\\mathbf x\\rVert^2}` : m.hp.kernel === 'poly' ? `K(\\mathbf x_i,\\mathbf x)=(${T.n(m.hp.gamma, 2)}\\,\\mathbf x_i^\\top\\mathbf x+1)^{${m.hp.degree}}` : 'K(\\mathbf x_i,\\mathbf x)=\\mathbf x_i^\\top\\mathbf x';
        const pr = e.pairs[0];
        const out = { body: head + (Kt === 2 ? '<p>The score f(x) adds one term per support vector: its α·y times its similarity to x, plus b. f > 0 means class B; the dashed lines are f = ±1 (the margin). The lines on the plane go to the six largest terms.</p>' : `<p>With ${Kt} classes the SVM trains one machine per pair of classes and they vote (one-vs-one). The first pair is shown in detail.</p>`),
          tex: [kt, `f(\\mathbf x)=b+\\sum_{i}\\alpha_i y_i K(\\mathbf x_i,\\mathbf x)=${T.n(pr.bias)}+(${T.n(pr.terms.reduce((s, t) => s + t.contrib, 0))})=${T.n(pr.f)}`],
          rows: [['support vector', 'α·y × K = term']].concat(pr.terms.slice(0, 8).map(t => [`#${m.ids[t.i]} ${dotc(Y[m.ids[t.i]], C)}${t.bound ? ' (α = C)' : ''}`, `${F(t.coef, 2)} × ${F(t.k, 3)} = ${F(t.contrib, 3)}`])).concat(pr.terms.length > 8 ? [['…', `${pr.terms.length - 8} more`]] : []) };
        if (Kt > 2) out.rows = out.rows.concat(e.pairs.map(p => [`${CLS[p.a]} vs ${CLS[p.b]}`, `f = ${F(p.f, 3)} → ${CLS[p.f > 0 ? p.b : p.a]}`]));
        return out;
      }
      return { body: head };
    }
    const insp = PG.inspector(L.insp, {
      same: (a, b) => a && b && a.kind === b.kind && a.id === b.id,
      idle: () => {
        const m = st.view === 'all' ? null : fit.A, key = st.view === 'all' ? null : st.A;
        if (!key) return { kicker: 'All ten models', title: 'The same points, ten ways', body: '<p>Each map shows one model with its default settings, with its accuracy in the corner (on the test points when some are held out). Hover a map to read about the model; click it to open it on its own.</p><p>Compare how each family draws boundaries: straight lines (logistic regression, LDA, linear SVM), conics (QDA, naive Bayes), rectangles (trees and their ensembles) and smooth curves (k-NN, kernel SVM).</p>' };
        const c = IDLE[key]();
        c.kicker = A.MODELS[key].name; c.title = 'How it decides';
        c.foot = 'Click a point or anywhere on the plane to see the numbers behind that prediction. Drag a point to move it and watch the boundary react.' + (m && m.err ? ' ' + m.err : '');
        return c;
      },
      explain: sel => {
        const C = PG.col();
        if (sel.kind === 'model') { const c = IDLE[sel.id](); c.kicker = A.MODELS[sel.id].name; c.title = 'Click to open this model'; return c; }
        const x = sel.kind === 'pt' ? X[sel.id] : sel.x;
        if (!x) return null;
        const models = (st.view === 'two' ? [['A', fit.A], ['B', fit.B]] : [['', fit.A]]).filter(([, m]) => m && !m.err);
        if (!models.length) return { title: 'No model yet', body: `<p>${(fit.A && fit.A.err) || 'Add points.'}</p>` };
        const kicker = sel.kind === 'pt' ? `Training point #${sel.id} · true class ${CLS[Y[sel.id]]}${isTest[sel.id] ? ' (held out)' : ''}` : `The place x = (${F(x[0], 2)}, ${F(x[1], 2)})`;
        const parts = models.map(([lab, m]) => explainModel(m, x, C, lab));
        const preds = models.map(([, m]) => A.predict(m, x));
        let title = models.length === 2 ? (preds[0] === preds[1] ? `Both models say ${CLS[preds[0]]}` : `A says ${CLS[preds[0]]}, B says ${CLS[preds[1]]}`) : `Why ${CLS[preds[0]]}`;
        if (sel.kind === 'pt' && models.length === 1 && preds[0] !== Y[sel.id]) title = `Misclassified: true ${CLS[Y[sel.id]]}, predicted ${CLS[preds[0]]}`;
        if (models.length === 1) return Object.assign({ kicker, title, color: C.cls[preds[0]] }, parts[0]);
        // two models: stack both explanations
        const html = parts.map((p, i) => `<div class="${i ? 'cl-two' : ''}">${p.body}${(Array.isArray(p.tex) ? p.tex : p.tex ? [p.tex] : []).map(t => `<div class="pg-ieq">$$${t}$$</div>`).join('')}${p.steps ? `<ol class="pg-isteps">${p.steps.map(s => `<li>${s}</li>`).join('')}</ol>` : ''}${p.rows ? `<table class="pg-irows">${p.rows.map(r => `<tr><th>${r[0]}</th><td>${r[1]}</td></tr>`).join('')}</table>` : ''}</div>`).join('');
        return { kicker, title, body: html, color: C.purple, foot: preds[0] !== preds[1] ? 'They disagree here: compare where each explanation leans the other way.' : '' };
      },
      onPin: () => draw()
    });

    /* ---------- start ---------- */
    buildStage(); syncRail(); newData();
    const offR = PG.onResize(L.stage, () => repaintAll()), offT = PG.onTheme(() => repaintAll());
    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Inspect.</b> Hover anywhere to preview; click a point or an empty place to pin it. The Inspector shows the numbers behind that prediction for the chosen model; Esc clears the pin. With the keyboard, focus the plane and use the arrow keys to move the pinned place.</li>
<li><b>Edit the data.</b> Drag any point to move it and watch every boundary react. Choose "+ A", "+ B" or "+ C" to add points of a class, or Erase to remove them. "Draw your own" starts from an empty plane.</li>
<li><b>Compare.</b> "Compare two" fits two models on the same points and rings every point where they disagree; pin one of those to read both explanations side by side. "All ten" shows every model with its default settings.</li>
<li><b>Test honestly.</b> Tick "Hold out 30%" to keep some points (hollow) out of training, so the test accuracy measures generalization.</li></ul>
<h2>Things to try</h2>
<ul><li>Circles with logistic regression of degree 1, then 2: why does adding the squares \\(x_1^2, x_2^2\\) make a circle possible?</li>
<li>Overlapping blobs with k-NN, k = 1 then k = 41, with test points held out. Which k has the better test accuracy, and why does k = 1 always get 100% on the training points?</li>
<li>SVM with the RBF kernel on moons: raise γ to 100, then lower C to 0.01. Watch the number of support vectors and the dashed margin.</li>
<li>Compare a decision tree of depth 12 with a random forest of 100 trees, then drag one point across the boundary. Which model changes more?</li>
<li>LDA against QDA on three blobs: when do the straight boundaries of LDA cost accuracy?</li>
<li>Gradient boosting with 1 round, then 5, then 150: pin a point and read the curve in the Inspector.</li></ul>
<p>All ten models are written from scratch for this page and checked against scikit-learn: their probabilities match to many decimal places on the same data.</p>`);
    return { destroy() { offR(); offT(); insp.destroy(); cancelAnimationFrame(soon); cancelAnimationFrame(dsoon); } };
  });
})();
