/* Clustering lab (#play-cluster): k-means, Gaussian mixtures (EM), DBSCAN, agglomerative clustering, mean shift and
   spectral clustering on the same points, which you can paint, erase and drag. Every method steps (half-steps for
   k-means and EM), the plane is linked to a side view that depends on the method (dendrogram, k-distance plot,
   eigenvector embedding, likelihood or inertia curve, elbow), and the Inspector explains any point, center or merge
   with the numbers of the current state (cluster-algo.js; the same objects draw the picture).
   Modes (the tab bar above the lab): Classic; Detective (why one point is in its cluster: a block diagram with the
   real numbers and evidence that adds up); Storyteller (the method one step at a time, forward and back);
   Showdown (two methods, their contingency table and the adjusted Rand index worked out); Guess first.
   Your data: a table (CSV) through PG.data, kind 'points' (an optional group column scores the clusters). */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.cluster, T = PG.tex, F = PG.fmt, esc = PG.esc;
  const BOX = { x0: -1, x1: 1, y0: -1, y1: 1 };
  const ORDER = ['kmeans', 'gmm', 'dbscan', 'agglo', 'meanshift', 'spectral'];
  const NAME = { kmeans: 'k-means', gmm: 'Gaussian mixture (EM)', dbscan: 'DBSCAN', agglo: 'Agglomerative clustering', meanshift: 'Mean shift', spectral: 'Spectral clustering' };
  const SHORT = { kmeans: 'k-means', gmm: 'Gaussian mixture', dbscan: 'DBSCAN', agglo: 'Agglomerative', meanshift: 'Mean shift', spectral: 'Spectral' };
  const LINK = { single: 'Single', complete: 'Complete', average: 'Average', ward: 'Ward' };
  const USES = { kmeans: ['k', 'init'], gmm: ['k', 'ginit', 'reg'], dbscan: ['eps', 'mp'], agglo: ['link', 'k'], meanshift: ['bw'], spectral: ['g', 'k'] };
  const KMAX = 12, NMAX = 600;
  const num = (v, lo, hi, d) => { const x = +v; return v == null || v === '' || !isFinite(x) ? d : Math.min(hi, Math.max(lo, x)); };
  // palette names in the order of PG.col().P, so cluster c has the color --p-PAL[c % 8] in SVG and on the canvas
  const PAL = ['blue', 'orange', 'teal', 'purple', 'gold', 'rose', 'green', 'slate'];
  // real tables for "Your data" (UCI Machine Learning Repository, CC BY 4.0; see tools/make_sample_data.py)
  const SAMPLES = [
    { id: 'iris', name: 'Iris flowers', file: 'data/samples/iris.csv', about: '150 flowers, 4 measurements, 3 species', spec: { label: 4, x: 2, y: 3 },
      cite: 'Fisher, R. (1936). Iris. UCI Machine Learning Repository, <a href="https://doi.org/10.24432/C56C76" target="_blank" rel="noopener">doi:10.24432/C56C76</a>, CC BY 4.0; the copy bundled with scikit-learn, column names lightly edited.' },
    { id: 'wine', name: 'Wine cultivars', file: 'data/samples/wine.csv', about: '178 wines, 13 chemical measurements, 3 cultivars', spec: { label: 13, x: 'pca' },
      cite: 'Aeberhard, S. and Forina, M. (1992). Wine. UCI Machine Learning Repository, <a href="https://doi.org/10.24432/C5PC7J" target="_blank" rel="noopener">doi:10.24432/C5PC7J</a>, CC BY 4.0; the copy bundled with scikit-learn, column names lightly edited.' },
    { id: 'cancer', name: 'Breast cancer diagnosis', file: 'data/samples/breast-cancer.csv', about: '569 tumors, 30 cell measurements, benign or malignant', spec: { label: 30, x: 20, y: 27 },
      cite: 'Wolberg, W., Mangasarian, O., Street, N. and Street, W. (1993). Breast Cancer Wisconsin (Diagnostic). UCI Machine Learning Repository, <a href="https://doi.org/10.24432/C5DW2B" target="_blank" rel="noopener">doi:10.24432/C5DW2B</a>, CC BY 4.0; the copy bundled with scikit-learn, column names lightly edited.' }
  ];
  // the modes: [key, tab label, one line shown above the panel (and as the tab's tooltip)]
  const MODES = [
    ['classic', 'Classic', ''],
    ['detective', 'Detective', 'Why is this point in its cluster? The diagram follows the method\'s decision for one point (click a point on the plane to pick it), with the real numbers, and the evidence adds up. Click any box for its math.'],
    ['story', 'Storyteller', 'The method runs one step at a time. Press Replay, or step forward and back: the stage just done lights up in the diagram, the plane follows, and the Inspector explains the step.'],
    ['showdown', 'Showdown', 'Two methods on the same points. The table counts the points each pair of clusters shares, the adjusted Rand index (ARI) turns those counts into one agreement score, and ringed points are where the methods disagree.'],
    ['guess', 'Guess first', 'The clusters are hidden. Answer the question about the ringed point (or points), then see what the method did and why.']
  ];
  const isExt = d => d === 'own' || SAMPLES.some(s => s.id === d);

  PG.register('cluster', function (body, api) {
    const P = api.params;
    const HAS_DATA = !!(PG.data && window.PGA && window.PGA.data);   // the "Your data" kit (catalog uses: ['data'])
    const st = {
      data: A.DATASETS[P.d] || P.d === 'draw' || (HAS_DATA && isExt(P.d)) ? P.d : 'blobs', n: Math.round(num(P.n, 30, 400, 240)), noise: num(P.noise, 0, 1, 0.3), seed: Math.round(num(P.seed, 1, 1e6, 1)),
      view: P.view === 'two' ? 'two' : 'one', A: ORDER.includes(P.m) ? P.m : 'kmeans', B: ORDER.includes(P.mb) ? P.mb : 'dbscan',
      p: {
        k: Math.round(num(P.k, 1, KMAX, 3)), init: ['random', 'plusplus', 'click'].includes(P.init) ? P.init : 'plusplus', ginit: P.ginit === 'click' ? 'click' : 'plusplus',
        reg: num(P.reg, 1e-6, 0.1, 1e-3), eps: num(P.eps, 0.02, 0.4, 0.1), mp: Math.round(num(P.mp, 1, 20, 5)), link: LINK[P.link] ? P.link : 'ward',
        bw: num(P.bw, 0.04, 0.6, 0.2), g: num(P.g, 1, 400, 40), side: P.side === 'elbow' ? 'elbow' : 'curve', ax: ['01', '12', '02'].includes(P.ax) ? P.ax : '01'
      },
      mode: 'inspect', show: { regions: true, truth: false, traj: true },
      // the mode (tab bar), the Detective's point, the guess and the score
      mx: MODES.some(m => m[0] === P.mx) ? P.mx : 'classic', q: -1, guess: null, score: [0, 0], qn: 0
    };
    if (st.mx === 'showdown') { st.view0 = st.view; st.view = 'two'; if (st.B === st.A) st.B = st.A === 'dbscan' ? 'kmeans' : 'dbscan'; }
    else if (st.mx !== 'classic') { st.view0 = st.view; st.view = 'one'; }
    if (isExt(st.data) && st.data !== 'own' && P.fx != null) st.spec = { label: +P.fl, x: P.fx === 'pca' ? 'pca' : +P.fx, y: +P.fy, scale: P.sc || undefined, keep: P.kc ? P.kc.split('|') : undefined };
    let X = [], Yt = [], ver = 0;
    // EXT: a real or uploaded table { built (PGA.data.build), meta { name, text, spec, sample } }; SRC[i]: its row of point i (−1: painted or moved)
    let EXT = null, SRC = [], extMsg = '', loading = '';
    // Storyteller: snapshots of the run after each step (back and forward replay them); Guess first: the question
    const story = { hist: [], pos: 0, T: 0, busy: false };
    let gq = null, diag = null;
    const R = { A: null, B: null }, labs = { A: [], B: [] }, mets = { A: null, B: null };
    let dragI = -1, dragC = null, dragging = false, editing = false, lastPaint = null, cutDrag = false, epsDrag = false;
    let elbowCache = null, kdeCache = null, lastSave = '', inspT = 0;
    // while playing, the Inspector (and its MathJax) is refreshed at most every 120 ms
    const refreshInsp = () => { if (runner.playing()) { if (!inspT) inspT = setTimeout(() => { inspT = 0; insp.refresh(); }, 120); } else insp.refresh(); };

    /* ---------- layout ---------- */
    const L = PG.layout(body);
    body.classList.add('cu-lab');
    // no scrolling inside: Classic keeps the stage in view; a mode lets the lab grow with its panel
    const grow = PG.grow(body, { stick: st.mx === 'classic' });
    const modeBar = PG.modes(body, MODES, st.mx, v => setMode(v));
    const gData = PG.ui.group(L.rail, 'Data');
    let prevData = st.data;
    const selData = PG.ui.select(gData, { label: 'Dataset', value: st.data, options: [], onChange: v => pickData(v) });
    selData.input.innerHTML = `<optgroup label="Made-up shapes">${Object.entries(A.DATASETS).map(([k, t]) => `<option value="${k}">${esc(t)}</option>`).join('')}<option value="draw">Paint your own (empty)</option></optgroup>`
      + (HAS_DATA ? `<optgroup label="Real data">${SAMPLES.map(s => `<option value="${s.id}">${esc(s.name)}</option>`).join('')}</optgroup><optgroup label="Yours"><option value="own">Your data (paste or upload)…</option></optgroup>` : '');
    selData.input.value = st.data;
    const srcCard = PG.el(gData, 'div', 'cu-src');
    if (HAS_DATA) PG.ui.buttons(gData, [{ label: 'Your data…', primary: true, title: 'Paste or upload a table, or open a real dataset', onClick: () => openData() }, { label: 'Download CSV', title: 'Save the points with their clusters as a table', onClick: () => exportCSV() }]);
    const sN = PG.ui.slider(gData, { label: 'Points', min: 30, max: 400, step: 10, value: st.n, onChange: v => { st.n = v; newData(false); } });
    const sNoise = PG.ui.slider(gData, { label: 'Noise (jitter)', min: 0, max: 1, step: 0.05, value: st.noise, fmt: v => v.toFixed(2), onChange: v => { st.noise = v; newData(false); } });
    const bNew = PG.ui.buttons(gData, [{ label: 'New sample', onClick: () => { st.seed++; newData(false); } }]);
    const segMode = PG.ui.seg(gData, { label: 'Clicking the plane', value: 'inspect', options: [['inspect', 'Inspect', 'Click to explain; drag a point or a center to move it'], ['paint', 'Paint', 'Click or drag to add points'], ['erase', 'Erase', 'Drag over points to remove them'], ['place', 'Place centers', 'Click to place the k-means centers or the Gaussian means yourself']], onChange: v => { st.mode = v; drawAll(); } });
    const gView = PG.ui.group(L.rail, 'View');
    const segView = PG.ui.seg(gView, { value: st.view, options: [['one', 'One method + linked view'], ['two', 'Compare two methods']], onChange: v => { st.view = v; insp.pin(null); if (v === 'two') newRun('B'); buildStage(); syncRail(); after(); } });
    const gA = PG.ui.group(L.rail, 'Method'), gB = PG.ui.group(L.rail, 'Method B');
    const AB = { A: 'blue', B: 'orange' };
    const gRun = PG.ui.group(L.rail, 'Run', { run: true });
    const gShow = PG.ui.group(L.rail, 'Show');
    PG.ui.check(gShow, { label: 'Regions (Voronoi cells, Gaussian responsibilities, ε-disks, density)', value: true, onChange: v => { st.show.regions = v; drawAll(); } });
    PG.ui.check(gShow, { label: 'Shapes show the true groups', value: false, onChange: v => { st.show.truth = v; drawAll(); } });
    PG.ui.check(gShow, { label: 'Mean-shift trajectories', value: true, onChange: v => { st.show.traj = v; drawAll(); } });
    const met = PG.ui.metrics(L.rail, ['Inertia', 'Log-likelihood', 'Silhouette', 'Clusters', 'ARI vs truth']);
    const metNote = PG.ui.note(L.rail, '', 'cu-metnote');
    const ctl = { A: {}, B: {} };

    if (!document.getElementById('cluster-style')) {
      const s = document.createElement('style'); s.id = 'cluster-style';
      s.textContent = '.pg-stage.cu-one{grid-template-rows:minmax(0,1.65fr) minmax(0,1fr)}.pg-stage.cu-two{grid-template-columns:1fr 1fr}'
        + '.cu-dot{color:var(--c);font:700 1em var(--ui);white-space:nowrap}.cu-bar{display:inline-block;height:.6em;background:var(--c);border-radius:2px;vertical-align:middle;margin-right:.3em}'
        + '.cu-two{border-top:2px solid var(--line);margin-top:.8em;padding-top:.5em}.cu-hi td,.cu-hi th{font-weight:700;color:var(--ink)}'
        // the rail keeps its height while a method steps: the status line and the note reserve their lines
        + '.cu-lab .pg-runinfo{flex-basis:100%;min-height:2.5em}.cu-lab .pg-runinfo.cu-two-info{min-height:5em}.cu-metnote{min-height:2.9em}'
        + '.cu-src{font-size:.86em;line-height:1.4;padding:.5em .6em;border:1px solid var(--line);border-radius:8px;background:var(--sunk);display:flex;flex-direction:column;gap:.3em}.cu-src[hidden]{display:none}.cu-src .pg-note{font-size:.95em}.cu-cite{font-size:.9em;color:var(--ink-2)}'
        // modes: one plane and the panel (beside it on a wide stage, under it otherwise); Showdown: two planes over the panel
        + '.pg-stage.cu-mix{grid-template-columns:minmax(0,1fr);grid-template-rows:22em auto;align-content:start}'
        + '.pg-stage.cu-mix.cu-side{grid-template-rows:minmax(26em,1fr);grid-template-columns:minmax(0,1fr) minmax(0,1.1fr);align-content:stretch}'
        + '.pg-stage.cu-mix.cu-side>.pg-cv{position:sticky;top:var(--pg-top);align-self:start;height:min(calc(100vh - 54px - 1.6em),40em)}'
        + '.pg-stage.cu-sd{grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:21em auto;align-content:start}.pg-stage.cu-sd>.pg-dpanel{grid-column:1/-1}'
        + '.pg-stage .pg-dpanel{align-self:start}.cu-hint{margin:0 0 .4em;color:var(--ink-2);font-size:.92em;line-height:1.4}'
        + '.cu-sep{border-top:1px solid var(--line);margin:.7em 0 .4em}.cu-bar2{display:flex;gap:.4em;align-items:center;flex-wrap:wrap;margin:.1em 0 .4em}'
        + '.cu-say{min-height:7em;margin:.2em 0 .3em;line-height:1.4}.cu-say b{color:var(--ink)}.cu-v2{min-height:2.9em}'
        + '.cu-tbl{border-collapse:collapse;font-size:.92em;margin:.2em 0 .3em}.cu-tbl th,.cu-tbl td{padding:.2em .6em;border-bottom:1px solid var(--line);text-align:right}.cu-tbl th:first-child{text-align:left;font-weight:600;color:var(--ink-2)}'
        + '.cu-gwrap{min-height:15em}.cu-empty{color:var(--ink-2);padding:2em 1em;text-align:center}'
        + '.pg-svg .cu-bt{fill:var(--ink-2);font:500 10.5px var(--mono)}.pg-svg .cu-cell{cursor:pointer}.pg-svg .cu-cell:hover rect{stroke:var(--ink);stroke-width:1.5}.pg-svg .cu-cell.on rect{stroke:var(--ink);stroke-width:2.6}'
        + '@media (max-width:760px){.pg-stage.cu-one{grid-template-rows:auto auto}.pg-stage.cu-two{grid-template-columns:1fr}.pg-stage.cu-one .pg-cv+.pg-cv{min-height:62vw}'
        + '.pg-stage.cu-mix{grid-template-rows:84vw auto}.pg-stage.cu-sd{grid-template-columns:minmax(0,1fr);grid-template-rows:84vw 84vw auto}.pg-stage.cu-mix .pg-cv,.pg-stage.cu-sd .pg-cv{min-height:0}}';
      document.head.appendChild(s);
    }

    /* ---------- colors and small helpers ---------- */
    const cc = (c, C) => (c == null || c < 0 ? C.ink2 : C.P[c % 8]);
    const dotc = (c, C, label) => `<span class="cu-dot" style="--c:${cc(c, C)}">● ${label != null ? label : c + 1}</span>`;
    const lab = (slot, i) => { const l = labs[slot]; return l && l[i] != null ? l[i] : -1; };
    const rngFor = r => M.rng(st.seed * 7919 + r.reseed * 104729 + (r.slot === 'B' ? 55 : 0) + ORDER.indexOf(r.key) * 13 + 1);
    const hasTruth = () => Yt.some(v => v != null);
    const kEff = () => Math.max(1, Math.min(st.p.k, X.length || 1));

    /* ---------- k-means engine (used on the plane and inside spectral clustering) ---------- */
    const KM = {
      reset(r, Pts, init) {
        r.C = []; r.labels = null; r.D = null; r.prevC = null; r.hist = []; r.histKind = []; r.iter = 0; r.rng = rngFor(r); r.lastPick = -1; r.changed = null; r.upd = false; r.C0 = null;
        r.init = init; r.phase = init === 'click' ? 'place' : 'seed';
        r.probs = r.phase === 'seed' ? A.seedProbs(Pts, [], init) : null;
      },
      seedOne(r, Pts, k) {
        const meth = r.init === 'random' ? 'random' : 'plusplus', p = A.seedProbs(Pts, r.C, meth), i = A.sample(p, r.rng());
        r.lastPick = i; r.lastP = p[i]; r.lastProbs = p; r.C.push(Pts[i].slice());
        if (r.C.length >= Math.min(k, Pts.length)) { r.phase = 'assign'; r.probs = null; r.C0 = r.C.map(c => c.slice()); } else r.probs = A.seedProbs(Pts, r.C, meth);
      },
      assign(r, Pts) {
        const a = A.kmAssign(Pts, r.C);
        r.changed = r.labels && r.labels.length === a.labels.length ? a.labels.filter((l, i) => l !== r.labels[i]).length : Pts.length;
        r.labels = a.labels; r.D = a.D; r.inertia = a.inertia; r.hist.push(a.inertia); r.histKind.push(0); r.lastPick = -1;
        r.phase = r.changed === 0 && r.iter > 0 && r.upd ? 'done' : 'update'; r.upd = false;
      },
      update(r, Pts) {
        r.prevC = r.C.map(c => c.slice());
        const u = A.kmUpdate(Pts, r.labels, r.C); r.C = u.C; r.iter++; r.upd = true;
        r.inertia = A.inertiaOf(Pts, r.labels, r.C); r.hist.push(r.inertia); r.histKind.push(1); r.phase = 'assign';
      },
      step(r, Pts, k) {
        if (!Pts.length) return false;
        if (r.phase === 'seed' || r.phase === 'place') { if (r.phase === 'place') r.init = 'plusplus'; KM.seedOne(r, Pts, k); return true; }
        if (r.phase === 'assign') { KM.assign(r, Pts); return r.phase !== 'done'; }
        if (r.phase === 'update') { KM.update(r, Pts); return true; }
        return false;
      },
      toEnd(r, Pts, k) { for (let t = 0; t < 2000 && KM.step(r, Pts, k); t++); },
      // the points changed: keep the centers, redo the assignment
      refresh(r, Pts) {
        r.prevC = null; r.lastPick = -1;
        if (!Pts.length) { r.labels = null; return; }
        if (r.phase === 'seed') { r.probs = A.seedProbs(Pts, r.C, r.init === 'random' ? 'random' : 'plusplus'); return; }
        if (r.labels || (r.C.length && r.phase !== 'place')) { r.labels = null; r.hist = []; r.histKind = []; KM.assign(r, Pts); if (r.phase === 'done') r.phase = 'update'; }
      }
    };

    /* ---------- the six methods: reset / step / toEnd / labels / refresh / status ---------- */
    const METH = {
      kmeans: {
        reset(r) { KM.reset(r, X, st.p.init); },
        step: r => KM.step(r, X, kEff()),
        toEnd(r) { if (r.phase === 'place' && r.C.length < kEff() && st.p.init === 'click' && !r.C.length) return; KM.toEnd(r, X, kEff()); },
        labels: r => r.labels,
        refresh(r) { KM.refresh(r, X); },
        status: r => r.phase === 'place' ? `${r.C.length} of ${kEff()} centers placed: click the plane` : r.phase === 'seed' ? `Seeding: ${r.C.length} of ${kEff()} centers chosen · next: pick a center` : r.phase === 'done' ? `Converged after ${r.iter} iterations` : `Iteration ${r.iter} · next: ${r.phase === 'assign' ? 'assign points' : 'move centers'}`
      },
      gmm: {
        reset(r) {
          r.G = null; r.GE = null; r.R = null; r.hist = []; r.iter = 0; r.means = []; r.rng = rngFor(r); r.ll = NaN; r.mSince = false; r.mu0 = null;
          if (st.p.ginit === 'click' || !X.length) { r.phase = 'place'; return; }
          r.G = A.gmmInit(X, A.seed(X, kEff(), 'plusplus', r.rng).C); r.phase = 'E'; r.mu0 = r.G.mu.map(m => m.slice());
        },
        E(r) {
          const e = A.gmmE(X, r.G), prev = r.hist.length ? r.hist[r.hist.length - 1] : null;
          r.R = e.R; r.lp = e.lp; r.ll = e.ll; r.GE = r.G; r.hist.push(e.ll);
          r.phase = prev != null && r.mSince && Math.abs(e.ll - prev) < 1e-5 * X.length ? 'done' : 'M'; r.mSince = false;
        },
        M(r) { r.prevG = r.G; r.G = A.gmmM(X, r.R, st.p.reg); r.iter++; r.phase = 'E'; r.mSince = true; },
        step(r) {
          if (!X.length) return false;
          if (r.phase === 'place') { const ms = r.means.slice(); while (ms.length < kEff()) { const p = A.seedProbs(X, ms, 'plusplus'); ms.push(X[A.sample(p, r.rng())].slice()); } r.G = A.gmmInit(X, ms); r.phase = 'E'; r.mu0 = r.G.mu.map(m => m.slice()); return true; }
          if (r.phase === 'E') { METH.gmm.E(r); return r.phase !== 'done'; }
          if (r.phase === 'M') { METH.gmm.M(r); return true; }
          return false;
        },
        toEnd(r) { if (r.phase === 'place' && !r.means.length) return; for (let t = 0; t < 1200 && METH.gmm.step(r); t++); },
        labels: r => (r.R ? r.R.map(g => M.argmax(g)) : null),
        refresh(r) { if (!X.length) { r.R = null; return; } if (r.G) { r.hist = []; r.mSince = false; METH.gmm.E(r); } },
        status: r => r.phase === 'place' ? `${r.means.length} of ${kEff()} means placed: click the plane` : r.phase === 'done' ? `Converged after ${r.iter} EM iterations` : `Iteration ${r.iter} · next: ${r.phase === 'E' ? 'E-step (responsibilities)' : 'M-step (parameters)'}`
      },
      dbscan: {
        reset(r) { METH.dbscan.compute(r); r.shown = 0; },
        compute(r) { r.res = A.dbscan(X, st.p.eps, st.p.mp); r.kd = A.kDistance(X, st.p.mp); r.rank = X.map((_, i) => i).sort((a, b) => r.kd[b] - r.kd[a]); r.rankOf = new Array(X.length); r.rank.forEach((i, q) => (r.rankOf[i] = q)); },
        step(r) { if (r.shown >= r.res.trace.length) return false; r.shown++; return r.shown < r.res.trace.length; },
        toEnd(r) { r.shown = r.res.trace.length; },
        done: r => r.shown >= r.res.trace.length,
        labels(r) { if (METH.dbscan.done(r)) return r.res.labels; const l = new Array(X.length).fill(-1); for (let t = 0; t < r.shown; t++) l[r.res.trace[t].i] = r.res.trace[t].c; return l; },
        refresh(r) { const was = !r.res || METH.dbscan.done(r); METH.dbscan.compute(r); r.shown = was ? r.res.trace.length : Math.min(r.shown, r.res.trace.length); },
        status: r => METH.dbscan.done(r) ? `${r.res.clusters} cluster${r.res.clusters === 1 ? '' : 's'}, ${r.res.role.filter(v => v === 'noise').length} noise points` : r.shown === 0 ? 'Nothing visited yet · next: the first core point' : `Visited ${r.shown} of ${r.res.trace.length} clustered points · cluster ${r.res.trace[r.shown - 1].c + 1} growing`
      },
      agglo: {
        reset(r) { METH.agglo.compute(r); r.cut = X.length; },
        compute(r) {
          r.L = A.linkage(X, st.p.link); r.lay = A.dendroLayout(r.L); r.cutCache = null;
          // a color per tree node that stays put while the cut moves: going down from the root, the larger part of every
          // split keeps its color and the smaller part takes the next one, so k clusters always use colors 1..k
          const n = X.length, col = new Int32Array(Math.max(1, 2 * n - 1)); let next = 1;
          for (let s = n - 2; s >= 0; s--) { const z = r.L.Z[s], sa = z[0] < n ? 1 : r.L.Z[z[0] - n][3], sb = z[1] < n ? 1 : r.L.Z[z[1] - n][3]; const big = sa >= sb ? z[0] : z[1], small = big === z[0] ? z[1] : z[0]; col[big] = col[n + s]; col[small] = next++; }
          r.col = col;
        },
        step(r) { if (r.cut <= 1) return false; r.cut--; return r.cut > kEff(); },
        toEnd(r) { r.cut = Math.min(X.length, kEff()); },
        labels(r) { if (!X.length) return []; if (!r.cutCache || r.cutCache.cut !== r.cut) { const t = A.cutTree(r.L, r.cut, r.lay.order); r.cutCache = { cut: r.cut, labels: t.top.map(id => r.col[id]) }; } return r.cutCache.labels; },
        refresh(r) { METH.agglo.compute(r); r.cut = Math.min(X.length, kEff()); },
        status: r => `${r.cut} cluster${r.cut === 1 ? '' : 's'} · ${X.length - r.cut} of ${Math.max(0, X.length - 1)} merges done (${LINK[st.p.link]} linkage)`
      },
      meanshift: {
        reset(r) { r.res = A.meanShift(X, st.p.bw); r.t = 0; kdeCache = null; },
        step(r) { if (r.t >= r.res.iters) return false; r.t++; return r.t < r.res.iters; },
        toEnd(r) { r.t = r.res.iters; },
        done: r => r.t >= r.res.iters,
        labels: r => (METH.meanshift.done(r) ? r.res.labels : null),
        refresh(r) { METH.meanshift.reset(r); r.t = r.res.iters; },
        status: r => METH.meanshift.done(r) ? `${r.res.modes.length} mode${r.res.modes.length === 1 ? '' : 's'} after ${r.res.iters} iterations${r.res.converged ? '' : ' (stopped at the iteration cap)'}` : `Iteration ${r.t} of ${r.res.iters} · largest move ${F(r.t ? r.res.shift[r.t - 1] : NaN, 4)}`
      },
      spectral: {
        reset(r) {
          r.emb = A.spectralEmbed(X, st.p.g, kEff());
          r.km = { slot: r.slot, key: 'spectral', reseed: r.reseed };
          KM.reset(r.km, r.emb.Y, 'plusplus'); KM.toSeeded(r);
        },
        step: r => KM.step(r.km, r.emb.Y, kEff()),
        toEnd(r) { KM.toEnd(r.km, r.emb.Y, kEff()); },
        labels: r => r.km.labels,
        refresh(r) { METH.spectral.reset(r); METH.spectral.toEnd(r); },
        status: r => `Embedding of ${r.emb.k} eigenvectors · k-means there: ${r.km.phase === 'done' ? `converged after ${r.km.iter} iterations` : `iteration ${r.km.iter}, next: ${r.km.phase === 'assign' ? 'assign' : 'move centers'}`}`
      }
    };
    KM.toSeeded = r => { while (r.km.phase === 'seed' && r.emb.Y.length) KM.seedOne(r.km, r.emb.Y, kEff()); };
    const posMS = (r, i) => { const Pt = r.res.P[Math.min(r.t, r.res.iters)]; return Pt && 2 * i + 1 < Pt.length ? [Pt[2 * i], Pt[2 * i + 1]] : X[i]; };

    // has the run nothing left to do?
    function doneOf(r) {
      if (!X.length) return true;
      if (r.key === 'kmeans') return r.phase === 'done';
      if (r.key === 'gmm') return r.phase === 'done';
      if (r.key === 'dbscan' || r.key === 'meanshift') return METH[r.key].done(r);
      if (r.key === 'agglo') return r.cut <= Math.min(X.length, kEff());
      return r.km.phase === 'done';
    }
    // a fresh or changed run: finished at once, except in Storyteller (which starts at the beginning); Guess first
    // also finishes runs that wait for clicked centers (it seeds them with k-means++)
    function finish(r) {
      if (st.mx === 'story') return;
      METH[r.key].toEnd(r);
      if (st.mx === 'guess') for (let t = 0; t < 3000 && !doneOf(r); t++) METH[r.key].step(r);
    }
    function newRun(slot) { const r = { slot, key: st[slot], reseed: 0 }; METH[r.key].reset(r); finish(r); R[slot] = r; }
    const slots = () => (st.view === 'two' ? ['A', 'B'] : ['A']);

    /* ---------- data ---------- */
    function newData(preset) {
      const ext = isExt(st.data);
      sN.el.hidden = sNoise.el.hidden = bNew.el.hidden = ext;
      if (ext && (!EXT || (EXT.meta.sample || 'own') !== st.data)) { X = []; Yt = []; SRC = []; loadExt(preset); if (!isExt(st.data)) return; }   // it fell back to made-up data (already shown)
      else if (ext) {
        const b = EXT.built; X = b.X.map(p => p.slice()); SRC = b.rows.slice();
        Yt = b.unlabeled || !b.classes.length ? X.map(() => null) : b.y.slice();   // a table with no group column has no truth
        if (preset && !b.unlabeled && b.classes.length > 1) setK(Math.min(KMAX, b.classes.length));
      }
      else if (st.data === 'draw') { X = []; Yt = []; SRC = []; }
      else { const D = A.makeData(st.data, { n: st.n, noise: st.noise, seed: st.seed }); X = D.X; Yt = D.y ? D.y : X.map(() => null); SRC = X.map(() => -1); if (preset && D.k > 1) setK(D.k); }
      if (!isExt(st.data)) EXT = null;
      prevData = st.data; paintSrc(); extMsg = '';   // a message shows once, with the data it is about
      insp.pin(null); ver++; elbowCache = null; kdeCache = null; st.q = -1; gq = null;
      ['A', 'B'].forEach(s => { if (s === 'A' || st.view === 'two' || R[s]) newRun(s); });
      after();
    }
    // a sample from its file, or your own table from this browser's storage (links never carry it)
    function loadExt(preset) {
      const want = st.data, s = SAMPLES.find(x => x.id === want);
      const fall = msg => { extMsg = msg; st.spec = null; st.data = 'blobs'; selData.input.value = 'blobs'; newData(true); };
      if (!s) {
        const m = PG.data.recall('cluster');
        if (m && m.text) { const b = PGA.data.build(PGA.data.parse(m.text), Object.assign({}, m.spec, { kind: 'points' })); if (!b.error) { useExt(b, m, preset); return; } }
        fall('Your own table is not part of the link and was not remembered in this browser, so the lab opened the blobs. Choose “Your data…” to open it again.'); return;
      }
      loading = s.name;
      PG.data.sample(s).then(text => {
        if (st.data !== want) return;
        loading = '';
        const spec = Object.assign({ maxClasses: 8, maxRows: 400, seed: 1 }, st.spec || s.spec, { kind: 'points' }), b = PGA.data.build(PGA.data.parse(text), spec);
        if (b.error) { fall(b.error); return; }
        useExt(b, { name: s.name, text, spec, sample: s.id }, preset);
      }, () => { loading = ''; if (st.data === want) fall(`${s.name} could not be loaded. Check the connection and try again.`); });
    }
    // preset: k follows the number of groups (not when a link reopens a table: the link keeps its own k)
    function useExt(b, meta, preset) {
      EXT = { built: b, meta }; st.data = meta.sample || 'own'; st.spec = meta.spec; selData.input.value = st.data;
      newData(preset !== false);
    }
    function pickData(v) {
      loading = '';
      if (v === 'own' && !(EXT && !EXT.meta.sample) && !PG.data.recall('cluster')) { selData.input.value = prevData; openData(); return; }
      st.data = v; st.spec = null; newData(true);
    }
    function openData(file) {
      if (!HAS_DATA) return;
      PG.data.open({
        host: body, title: 'The Clustering lab needs two number columns, or the principal components of many. A group column is optional: it only colors the shapes and lets the lab score the clusters against the true groups.',
        samples: SAMPLES, kind: 'points', maxClasses: 8, maxRows: 400, file,
        current: EXT && !file ? Object.assign({ remembered: !EXT.meta.sample && !!PG.data.recall('cluster') }, EXT.meta) : null,
        onUse: (b, meta) => {
          if (!meta.sample) { if (meta.remembered) { if (!PG.data.remember('cluster', meta)) extMsg = 'This browser would not store the table (too large or private mode); it stays until you leave the page.'; } else PG.data.forget('cluster'); }
          useExt(b, meta);
        }
      });
    }
    function exportCSV() {
      if (!HAS_DATA || hidden()) return;   // Guess first: no download while the answer is hidden
      const ax = EXT ? EXT.built.axes : null, l = labs.A;
      const head = (ax ? [ax[0].name, ax[1].name] : ['x1', 'x2']).concat(['cluster'], hasTruth() ? ['group'] : []);
      const rows = X.map((x, i) => (ax ? [PGA.data.unscale(ax[0], x[0]), PGA.data.unscale(ax[1], x[1])] : x).map(v => +v.toPrecision(6)).concat([l[i] >= 0 ? l[i] + 1 : 'noise'], hasTruth() ? [grpName(Yt[i])] : []));
      PG.data.download((EXT ? EXT.meta.name.replace(/\.\w+$/, '').replace(/\W+/g, '-').toLowerCase() : st.data) + '-clusters.csv', PGA.data.toCSV(head, rows));
    }
    const grpName = g => (g == null ? '' : EXT && EXT.built.classes[g] != null ? EXT.built.classes[g] : String(g + 1));
    function paintSrc() {
      if (!EXT) { srcCard.hidden = !extMsg && !loading; srcCard.innerHTML = loading ? `<p class="pg-note">Loading ${esc(loading)}…</p>` : extMsg ? `<p class="pg-note">${esc(extMsg)}</p>` : ''; return; }
      const b = EXT.built, C = PG.col(), s = SAMPLES.find(x => x.id === EXT.meta.sample);
      srcCard.hidden = false;
      srcCard.innerHTML = `<div><b>${esc(EXT.meta.name)}</b> <span class="pg-note">· ${b.X.length} of ${b.report.rows} rows</span></div>`
        + (b.unlabeled || !b.classes.length ? '<div class="pg-note">No group column: the lab cannot score the clusters against true groups.</div>' : `<div>${b.classes.map((c, k) => `<span class="cu-dot" style="--c:${C.ink2}">${['●', '■', '▲'][k % 3]} ${k + 1}</span> ${esc(c)} <span class="pg-note">(${b.counts[k]})</span>`).join('<br>')}</div><div class="pg-note">Tick "Shapes show the true groups" to see them.</div>`)
        + `<div class="pg-note">x₁: ${esc(b.axes[0].name)}<br>x₂: ${esc(b.axes[1].name)}</div>` + (b.notes.length ? `<div class="pg-note">${b.notes.map(esc).join(' ')}</div>` : '')
        + (s ? `<div class="cu-cite">${s.cite}</div>` : '') + (extMsg ? `<p class="pg-note">${esc(extMsg)}</p>` : '');
    }
    function setK(k) { st.p.k = k; ['A', 'B'].forEach(s => ctl[s].k && ctl[s].k.set(k, true)); }
    // the points changed (dragged, painted, erased). live: during a drag, only the fast methods follow
    function dataChanged(live) {
      ver++; elbowCache = null; if (!live) kdeCache = null;
      ['A', 'B'].forEach(s => {
        const r = R[s]; if (!r) return;
        if (live && (r.key === 'spectral' || r.key === 'meanshift' || (r.key === 'agglo' && X.length > 300))) return;
        METH[r.key].refresh(r);
      });
      after(live);
    }
    function save() {
      const ext = isExt(st.data), o = { d: st.data, n: ext ? '' : st.n, noise: ext ? '' : st.noise, seed: ext ? '' : st.seed, view: st.mx === 'classic' ? st.view : st.view0 || 'one', m: st.A };
      if (ext && st.data !== 'own' && st.spec) Object.assign(o, { fl: st.spec.label, fx: st.spec.x, fy: st.spec.x === 'pca' ? '' : st.spec.y, sc: st.spec.scale || '', kc: (st.spec.keep || []).join('|') });
      if (st.mx !== 'classic') o.mx = st.mx;
      if (st.view === 'two') o.mb = st.B;
      const used = new Set(slots().flatMap(s => USES[st[s]]));
      for (const k of used) o[k] = st.p[k];
      if (st.A === 'kmeans' && st.view === 'one') o.side = st.p.side;
      if (st.A === 'spectral' && st.view === 'one') o.ax = st.p.ax;
      const js = JSON.stringify(o); if (js !== lastSave) { lastSave = js; api.save(o); }
    }

    /* ---------- after every change: labels, metrics, picture, Inspector ---------- */
    function after(live) {
      if (!story.busy) storyClear();   // any change made outside the Storyteller's buttons starts its history again
      if (st.mx === 'guess' && R.A && !live) { const s = gStamp(); if (!gq || gq.stamp !== s) prepGuess(s); }
      slots().forEach(s => {
        const r = R[s]; if (!r) return;
        labs[s] = METH[r.key].labels(r) || [];
        const l = labs[s], full = l.length === X.length && X.length > 0;
        const m = { clusters: full ? new Set(l.filter(v => v >= 0)).size : 0, noise: full ? l.filter(v => v < 0).length : 0 };
        m.inertia = full && l.some(v => v >= 0) ? (r.key === 'kmeans' && r.C.length ? A.inertiaOf(X, l, r.C) : A.wcss(X, l)) : NaN;
        m.sil = full && !live ? A.silhouette(X, l) : (mets[s] && live ? mets[s].sil : { mean: NaN, s: [] });
        const idx = X.map((_, i) => i).filter(i => Yt[i] != null);
        m.ari = full && idx.length > 1 ? A.ari(idx.map(i => Yt[i]), idx.map(i => l[i])) : NaN;
        m.ll = r.key === 'gmm' && r.R ? r.ll : NaN;
        mets[s] = m;
      });
      if (R.A && R.A.key === 'agglo') { const sz = new Map(); labs.A.forEach(v => sz.set(v, (sz.get(v) || 0) + 1)); R.A.sizes = sz; }
      if (R.B && R.B.key === 'agglo') { const sz = new Map(); labs.B.forEach(v => sz.set(v, (sz.get(v) || 0) + 1)); R.B.sizes = sz; }
      if (st.mx === 'detective' && !X[st.q]) st.q = defaultQ();   // the Detective opens on the worst-fitting point
      const pn = insp.pinned;
      if (pn && ((pn.kind === 'cen' && (!R[pn.slot] || !centersOf(R[pn.slot])[pn.c])) || (pn.kind === 'pt' && !X[pn.id]) || (pn.kind === 'node' && !(R.A && R.A.key === 'agglo' && R.A.L.members[pn.id])))) insp.pin(null);
      // A and B side by side: their contingency table, pair counts and disagreements (A.agree)
      cmp = st.view === 'two' && labs.A.length === X.length && labs.B.length === X.length && X.length > 1 ? A.agree(labs.A, labs.B) : null;
      metrics(); save(); drawAll(); refreshInsp(); renderMix();
      if (runInfo) runInfo.classList.toggle('cu-two-info', st.view === 'two');
      runner.info(hidden() ? '' : slots().map(s => (st.view === 'two' ? s + ': ' : '') + (R[s] ? METH[R[s].key].status(R[s]) : '')).join('  |  '));
    }
    let cmp = null, runInfo = null;
    function metrics() {
      const m = mets.A; if (!m) return;
      const r = R.A;
      // Guess first hides the scores but keeps the same note as after the answer (it gives nothing away), so the
      // rail keeps its height when the answer shows
      if (hidden()) met.set('–', '–', '–', '–', '–');
      else met.set(isFinite(m.inertia) ? F(m.inertia, 3) : '–', isFinite(m.ll) ? F(m.ll, 1) : '–', isFinite(m.sil.mean) ? F(m.sil.mean, 3) : '–',
        m.clusters ? String(m.clusters) + (m.noise && r.key === 'dbscan' ? ` +${m.noise}` : '') : '–', !hasTruth() ? 'no truth' : isFinite(m.ari) ? F(m.ari, 3) : '–');
      let note = `${X.length} points. `;
      if (r.key === 'dbscan') note += '"+n" counts noise points; the silhouette leaves them out and the adjusted Rand index (ARI) treats them as one more group. ';
      if (r.key === 'gmm') note += 'Log-likelihood: Σ log p(xᵢ) at the last E-step. ';
      if (st.view === 'two' && mets.B) {
        const b = mets.B;
        note += `Method B (${SHORT[st.B]}): ${b.clusters} clusters, silhouette ${F(b.sil.mean, 3)}, ARI vs truth ${hasTruth() ? F(b.ari, 3) : 'n/a'}. Agreement of A and B: ARI ${F(cmp ? cmp.ari : NaN, 3)}; ringed points sit in different clusters after matching each B cluster to the A cluster it overlaps most.`;
      }
      metNote.textContent = note;
    }

    /* ---------- rail: method controls ---------- */
    const logS = (g, o) => PG.ui.slider(g, Object.assign({ min: Math.round(Math.log10(o.lo) * 20), max: Math.round(Math.log10(o.hi) * 20), step: 1, map: v => +Math.pow(10, v / 20).toPrecision(2), unmap: v => Math.round(Math.log10(v) * 20) }, o));
    function methodControls(slot) {
      const g = slot === 'A' ? gA : gB, key = st[slot], c = (ctl[slot] = {});
      g.innerHTML = '';
      // two methods: each section gets the colored A/B badge and edge its plane carries
      const two = st.view === 'two';
      PG.ui.abHead(g, two ? slot : null, two ? 'Method ' + slot : 'Method', AB[slot]);
      PG.ui.select(g, { label: 'Method', value: key, options: ORDER.map(k => [k, NAME[k]]), onChange: v => { st[slot] = v; insp.pin(null); newRun(slot); methodControls(slot); after(); } });
      const kLabel = key === 'agglo' ? 'Clusters k (where the tree is cut)' : key === 'gmm' ? 'Components K' : 'Clusters k';
      if (USES[key].includes('k')) c.k = PG.ui.slider(g, { label: kLabel, min: 1, max: KMAX, value: st.p.k, onInput: v => setP('k', v, slot) });
      if (key === 'kmeans') {
        PG.ui.seg(g, { label: 'Starting centers', value: st.p.init, options: [['random', 'Random'], ['plusplus', 'k-means++', 'Each new center is drawn with probability ∝ D(x)², the squared distance to the nearest chosen center'], ['click', 'Click to place']], onChange: v => setP('init', v, slot) });
        PG.ui.buttons(g, (st.mx === 'guess' ? [] : [{ label: 'Assign points', title: 'Half-step 1: every point joins its nearest center', onClick: () => halfStep(slot, 'assign') }, { label: 'Move centers', title: 'Half-step 2: every center moves to the mean of its points', onClick: () => halfStep(slot, 'update') }]).concat([{ label: 'New seeds', onClick: () => reseed(slot) }]));
        if (st.view === 'one' && slot === 'A' && st.mx === 'classic') PG.ui.seg(g, { label: 'Linked view', value: st.p.side, options: [['curve', 'Inertia per half-step'], ['elbow', 'Elbow and silhouette vs k']], onChange: v => { st.p.side = v; save(); drawAll(); } });
      }
      if (key === 'gmm') {
        PG.ui.seg(g, { label: 'Starting means', value: st.p.ginit, options: [['plusplus', 'k-means++ seeds'], ['click', 'Click to place']], onChange: v => setP('ginit', v, slot) });
        logS(g, { label: 'Covariance floor (added to the diagonal)', lo: 1e-6, hi: 0.1, value: st.p.reg, fmt: v => v.toExponential(0), onChange: v => setP('reg', v, slot) });
        PG.ui.buttons(g, (st.mx === 'guess' ? [] : [{ label: 'E-step', title: 'Recompute the responsibilities from the current parameters', onClick: () => halfStep(slot, 'E') }, { label: 'M-step', title: 'Refit weights, means and covariances from the responsibilities', onClick: () => halfStep(slot, 'M') }]).concat([{ label: 'New seeds', onClick: () => reseed(slot) }]));
      }
      if (key === 'dbscan') {
        c.eps = PG.ui.slider(g, { label: 'Radius ε', min: 0.02, max: 0.4, step: 0.005, value: st.p.eps, fmt: v => v.toFixed(3), onInput: v => setP('eps', v, slot) });
        PG.ui.slider(g, { label: 'minPts (the point itself counts)', min: 1, max: 20, value: st.p.mp, onInput: v => setP('mp', v, slot) });
        runNote(g, slot === 'A' && st.view === 'one' && st.mx === 'classic' ? 'Drag the ε line in the k-distance plot below the plane. Press Reset, then Step, to watch the clusters grow point by point.' : 'Press Reset, then Step, to watch the clusters grow point by point.');
      }
      if (key === 'agglo') {
        PG.ui.seg(g, { label: 'Linkage', value: st.p.link, options: Object.entries(LINK), onChange: v => setP('link', v, slot) });
        runNote(g, slot === 'A' && st.view === 'one' && st.mx === 'classic' ? 'Drag the dashed cut line in the dendrogram, or press Reset and Step to merge one pair at a time.' : 'Press Reset and Step to merge one pair at a time.');
      }
      if (key === 'meanshift') {
        PG.ui.slider(g, { label: 'Bandwidth h (Gaussian kernel)', min: 0.04, max: 0.6, step: 0.01, value: st.p.bw, fmt: v => v.toFixed(2), onChange: v => setP('bw', v, slot) });
        runNote(g, 'Press Reset, then Play, to watch every point climb the density to its mode.');
      }
      if (key === 'spectral') {
        logS(g, { label: 'Affinity width γ in e^(−γ d²)', lo: 1, hi: 400, value: st.p.g, fmt: v => (v >= 10 ? v.toFixed(0) : v.toPrecision(2)), onChange: v => setP('g', v, slot) });
        if (st.view === 'one' && slot === 'A' && st.mx === 'classic') PG.ui.seg(g, { label: 'Embedding axes shown', value: st.p.ax, options: [['01', 'u₁, u₂'], ['12', 'u₂, u₃'], ['02', 'u₁, u₃']], onChange: v => { st.p.ax = v; save(); drawAll(); } });
        PG.ui.buttons(g, [{ label: 'New seeds', title: 'New k-means++ seeds in the embedding', onClick: () => reseed(slot) }]);
      }
    }
    // how to watch a method run, said for the mode (the Storyteller has its own buttons; Guess first has none)
    const runNote = (g, t) => { if (st.mx !== 'guess') PG.ui.note(g, st.mx === 'story' ? 'Step through it with the buttons in the panel next to the plane.' : t); };
    function syncRail() {
      gView.hidden = st.mx !== 'classic'; gB.hidden = st.view !== 'two'; gRun.hidden = st.mx === 'story' || st.mx === 'guess';
      methodControls('A'); if (st.view === 'two') methodControls('B');
    }
    function setP(key, v, from) {
      st.p[key] = v;
      slots().forEach(s => { const r = R[s]; if (r && USES[r.key].includes(key)) apply(r, key); });
      if (st.view === 'two') { const o = from === 'A' ? 'B' : 'A'; if (USES[st[o]].includes(key)) methodControls(o); }
      if (key === 'init' && v === 'click' || key === 'ginit' && v === 'click') segMode.set('place');
      after();
    }
    function apply(r, key) {
      const mth = METH[r.key];
      if (st.mx === 'story') { if (r.key === 'agglo') { if (key === 'link') mth.compute(r); r.cut = X.length; } else mth.reset(r); return; }   // a story starts over
      if (r.key === 'agglo') { if (key === 'link') mth.compute(r); r.cut = Math.min(X.length, kEff()); return; }
      if (r.key === 'dbscan') { mth.refresh(r); return; }
      mth.reset(r); finish(r);
    }
    function reseed(slot) { const r = R[slot]; if (!r) return; r.reseed++; METH[r.key].reset(r); finish(r); after(); }
    function halfStep(slot, what) {
      const r = R[slot]; if (!r || !X.length) return;
      runner.stop();
      if (r.key === 'kmeans') {
        if (r.C.length < kEff()) { KM.step(r, X, kEff()); }
        else if (what === 'assign') KM.assign(r, X);
        else if (r.labels) KM.update(r, X);
        else KM.assign(r, X);
      } else if (r.key === 'gmm') {
        if (!r.G) METH.gmm.step(r);
        else if (what === 'E' || !r.R) METH.gmm.E(r);
        else METH.gmm.M(r);
      }
      after();
    }

    /* ---------- runner ---------- */
    const runner = PG.runner(gRun, {
      step: () => { let more = false; slots().forEach(s => { const r = R[s]; if (r && METH[r.key].step(r)) more = true; }); return more; },
      reset: () => { slots().forEach(s => { const r = R[s]; if (r) METH[r.key].reset(r); }); },
      toEnd: () => { slots().forEach(s => { const r = R[s]; if (r) METH[r.key].toEnd(r); }); },
      draw: () => after(),
      speeds: [['Slow', 0.06], ['Medium', 0.3], ['Fast', 4]], speed: 1,
      visible: () => !!(cvs[0] && cvs[0].c.visible())
    });
    runInfo = gRun.querySelector('.pg-runinfo');

    /* ---------- stage: the plane(s) and the linked side view, or in a mode the plane(s) and the panel ---------- */
    let cvs = [], side = null, hit = {}, offDrop = () => {};
    // a wide stage puts the panel beside the plane, a narrow one under it (by width only: the height follows the panel)
    const sideBySide = () => { if (diag && st.mx !== 'showdown') L.stage.classList.toggle('cu-side', L.stage.clientWidth > 860); };
    function buildStage() {
      offDrop(); L.stage.innerHTML = ''; cvs = []; side = null; diag = null;
      const mix = st.mx !== 'classic';
      L.stage.className = 'pg-stage ' + (!mix ? 'cu-' + st.view : st.mx === 'showdown' ? 'cu-sd' : 'cu-mix');
      slots().forEach(s => { const c = PG.canvas(L.stage, { label: 'The plane: points colored by cluster', drag: true }); cvs.push({ c, slot: s }); attachPlane(c, s); });
      if (!mix && st.view === 'one') { side = PG.canvas(L.stage, { label: 'Linked view for the chosen method', drag: true }); attachSide(side); }
      if (mix) { diag = PG.dpanel(L.stage, { onBox: id => boxClick(id), onHover: id => insp.hover(id ? { kind: 'box', id } : null) }); wireDiag(diag); sideBySide(); }
      L.stage.style.position = 'relative';
      if (HAS_DATA) offDrop = PG.data.dropTarget(L.stage, f => openData(f));
    }
    const plv = c => { const f = c.fit(); return { f, v: PG.view(BOX, f.w, f.h, { equal: true, pad: 8 }) }; };
    function drawAll() { cvs.forEach(o => drawPlane(o)); if (side) drawSide(); }
    let dsoon = 0;
    const drawSoon = () => { cancelAnimationFrame(dsoon); dsoon = requestAnimationFrame(drawAll); };

    /* ----- plane ----- */
    function centersOf(r) {
      if (!r) return [];
      if (r.key === 'kmeans') return r.C;
      if (r.key === 'gmm') return r.G ? r.G.mu : r.means;
      return [];
    }
    function regions(ctx, v, C, r) {
      if (!st.show.regions || editing) return;
      ctx.save(); ctx.beginPath(); ctx.rect(v.X(-1), v.Y(1), v.X(1) - v.X(-1), v.Y(-1) - v.Y(1)); ctx.clip();
      regionsIn(ctx, v, C, r);
      ctx.restore();
    }
    function regionsIn(ctx, v, C, r) {
      if (r.key === 'kmeans' && r.C.length) {
        const cols = r.C.map((_, c) => PG.rgb(cc(c, C)));
        PG.field(ctx, v, (x, y) => { let b = 0, bd = Infinity; r.C.forEach((m, c) => { const d = (x - m[0]) ** 2 + (y - m[1]) ** 2; if (d < bd) { bd = d; b = c; } }); const q = cols[b]; return [q[0], q[1], q[2], 40]; }, { res: dragging ? 6 : 3 });
      }
      if (r.key === 'gmm' && r.GE && r.lp) {
        const G = r.GE, cols = G.pi.map((_, c) => PG.rgb(cc(c, C))), pmax = Math.exp(Math.max(...r.lp));
        PG.field(ctx, v, (x, y) => {
          const z = [x, y], w = G.pi.map((p, k) => p * Math.exp(A.logN(z, G.mu[k], G.S[k]))), s = w.reduce((a, b) => a + b, 0) || 1;
          let rr = 0, gg = 0, bb = 0; w.forEach((q, k) => { rr += q / s * cols[k][0]; gg += q / s * cols[k][1]; bb += q / s * cols[k][2]; });
          return [rr, gg, bb, Math.round(255 * (0.05 + 0.3 * Math.min(1, Math.sqrt(s / pmax))))];
        }, { res: dragging ? 7 : 4 });
      }
      if (r.key === 'dbscan' && r.res) {
        const l = labs[r.slot], byC = new Map();
        X.forEach((x, i) => { if (r.res.core[i] && l[i] >= 0) { if (!byC.has(l[i])) byC.set(l[i], []); byC.get(l[i]).push(x); } });
        byC.forEach((pts, c) => { ctx.beginPath(); pts.forEach(x => { ctx.moveTo(v.X(x[0]) + st.p.eps * v.sx, v.Y(x[1])); ctx.arc(v.X(x[0]), v.Y(x[1]), st.p.eps * v.sx, 0, 7); }); ctx.fillStyle = PG.rgba(cc(c, C), 0.12); ctx.fill('nonzero'); });
      }
      if (r.key === 'meanshift' && X.length) {
        const key = [ver, st.p.bw, v.w, v.h, C.dark].join('|');
        if (!kdeCache || (kdeCache.key !== key && !dragging)) {
          const off = document.createElement('canvas'), res = 5, W = Math.ceil(v.w / res), H = Math.ceil(v.h / res); off.width = W; off.height = H;
          const oc = off.getContext('2d'), img = oc.createImageData(W, H), vals = new Float64Array(W * H); let mx = 0;
          for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) { const z = [v.ix((i + 0.5) * res), v.iy((j + 0.5) * res)], d = A.kde(z, X, st.p.bw); vals[j * W + i] = d; if (d > mx) mx = d; }
          const pc = PG.rgb(C.purple);
          for (let q = 0; q < W * H; q++) { const t = mx ? vals[q] / mx : 0; img.data[4 * q] = pc[0]; img.data[4 * q + 1] = pc[1]; img.data[4 * q + 2] = pc[2]; img.data[4 * q + 3] = Math.round(150 * Math.pow(t, 0.8)); }
          oc.putImageData(img, 0, 0); kdeCache = { key, off, res, W, H };
        }
        ctx.save(); ctx.imageSmoothingEnabled = true; ctx.drawImage(kdeCache.off, 0, 0, kdeCache.W, kdeCache.H, 0, 0, kdeCache.W * kdeCache.res, kdeCache.H * kdeCache.res); ctx.restore();
      }
    }
    function crossAt(ctx, x, y, s, col, C) {
      ctx.beginPath(); ctx.arc(x, y, s, 0, 7); ctx.fillStyle = col; ctx.fill(); ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x - s * 0.55, y); ctx.lineTo(x + s * 0.55, y); ctx.moveTo(x, y - s * 0.55); ctx.lineTo(x, y + s * 0.55); ctx.strokeStyle = C.surface; ctx.lineWidth = 2; ctx.stroke();
    }
    function drawPlane(o) {
      if (!o.c.visible()) return;
      const C = PG.col(), { f, v } = plv(o.c), ctx = f.ctx, r = R[o.slot], slot = o.slot;
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, v.w, v.h);
      if (!r) return;
      if (hidden() && slot === 'A') { drawHidden(ctx, v, C, r); return; }
      regions(ctx, v, C, r);
      ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(v.X(-1), v.Y(1), v.X(1) - v.X(-1), v.Y(-1) - v.Y(1));
      // the point in focus: the one hovered or pinned, else the Detective's point
      const sel = insp.active(), selPt = sel && sel.kind === 'pt' && X[sel.id] ? sel.id : st.mx === 'detective' && X[st.q] ? st.q : -1, rad = st.view === 'two' ? 3.6 : 4.3;
      const l = labs[slot], pr = (i) => [v.X(X[i][0]), v.Y(X[i][1])];
      // overlays under the points
      if (!editing) {
        if (r.key === 'kmeans' && selPt >= 0 && r.C.length) {
          const d = r.C.map(m => M.dist2(X[selPt], m)), b = M.argmax(d.map(x => -x));
          r.C.forEach((m, c) => { ctx.beginPath(); ctx.moveTo(...pr(selPt)); ctx.lineTo(v.X(m[0]), v.Y(m[1])); ctx.strokeStyle = PG.rgba(cc(c, C), c === b ? 0.95 : 0.45); ctx.lineWidth = c === b ? 2.6 : 1.2; ctx.setLineDash(c === b ? [] : [4, 4]); ctx.stroke(); });
          ctx.setLineDash([]);
        }
        if (r.key === 'kmeans' && r.phase === 'seed' && r.probs && st.p.init !== 'click') {
          const pm = Math.max(...r.probs) || 1, col = cc(r.C.length, C);
          X.forEach((x, i) => { const p = r.probs[i] || 0; if (p <= 0) return; ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), rad + 13 * Math.sqrt(p / pm), 0, 7); ctx.fillStyle = PG.rgba(col, 0.22); ctx.fill(); });
        }
        if (r.key === 'meanshift' && st.show.traj && r.t > 0) {
          const ml = r.res.labels, tt = Math.min(r.t, r.res.iters), done = METH.meanshift.done(r), stride = Math.max(1, Math.ceil(tt / 60));
          ctx.lineWidth = 1.1;
          X.forEach((x, i) => {
            if (2 * i + 1 >= r.res.P[0].length) return;
            ctx.beginPath(); ctx.moveTo(v.X(x[0]), v.Y(x[1]));
            for (let t = stride; t <= tt; t += stride) { const Pt = r.res.P[t]; ctx.lineTo(v.X(Pt[2 * i]), v.Y(Pt[2 * i + 1])); }
            const z = posMS(r, i); ctx.lineTo(v.X(z[0]), v.Y(z[1]));
            ctx.strokeStyle = PG.rgba(done ? cc(ml[i], C) : C.blue, i === selPt ? 0.95 : 0.3); ctx.stroke();
          });
        }
        if (r.key === 'spectral' && selPt >= 0 && X.length > 1) {
          const w = X.map((x, j) => (j === selPt ? 0 : Math.exp(-st.p.g * M.dist2(X[selPt], x)))), top = X.map((_, j) => j).sort((a, b) => w[b] - w[a]).slice(0, 14), wm = w[top[0]] || 1;
          top.forEach(j => { ctx.beginPath(); ctx.moveTo(...pr(selPt)); ctx.lineTo(...pr(j)); ctx.strokeStyle = PG.rgba(C.purple, 0.15 + 0.8 * w[j] / wm); ctx.lineWidth = 0.8 + 3 * w[j] / wm; ctx.stroke(); });
        }
        if (r.key === 'dbscan' && !METH.dbscan.done(r) && r.shown > 0) {
          const e = r.res.trace[r.shown - 1], x = X[e.i];
          if (x) {
            r.res.nb[e.i].forEach(j => { ctx.beginPath(); ctx.moveTo(...pr(e.i)); ctx.lineTo(...pr(j)); ctx.strokeStyle = PG.rgba(cc(e.c, C), 0.6); ctx.lineWidth = 1.2; ctx.stroke(); });
            ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), st.p.eps * v.sx, 0, 7); ctx.fillStyle = PG.rgba(cc(e.c, C), 0.1); ctx.fill(); ctx.strokeStyle = cc(e.c, C); ctx.lineWidth = 2; ctx.setLineDash([5, 3]); ctx.stroke(); ctx.setLineDash([]);
          }
        }
      }
      // the points
      const gmmMix = r.key === 'gmm' && r.R && r.R.length === X.length && !editing ? r.GE.pi.map((_, c) => PG.rgb(cc(c, C))) : null;
      const msMoving = r.key === 'meanshift' && !METH.meanshift.done(r) && !editing;
      const B = st.view === 'two' && !editing && cmp ? cmp.mismatch : null;
      X.forEach((x, i) => {
        const px = v.X(x[0]), py = v.Y(x[1]), c = editing ? -1 : lab(slot, i), shape = st.show.truth && Yt[i] != null ? Yt[i] % 3 : 0;
        if (B && B[i]) { ctx.beginPath(); ctx.arc(px, py, rad + 4, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.6; ctx.stroke(); }
        if (r.key === 'dbscan' && !editing && r.res && r.res.role[i]) {
          const done = METH.dbscan.done(r), role = r.res.role[i];
          if (c < 0 && done) { ctx.beginPath(); ctx.moveTo(px - 3.2, py - 3.2); ctx.lineTo(px + 3.2, py + 3.2); ctx.moveTo(px + 3.2, py - 3.2); ctx.lineTo(px - 3.2, py + 3.2); ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.6; ctx.stroke(); return; }
          if (c < 0) { PG.marker(ctx, px, py, rad * 0.8, shape, null, PG.rgba(C.ink2, 0.55), 1.1); return; }
          if (role === 'core') PG.marker(ctx, px, py, rad * 1.05, shape, cc(c, C), PG.rgba(C.surface, 0.9), 1);
          else PG.marker(ctx, px, py, rad * 0.85, shape, C.surface, cc(c, C), 2);
          return;
        }
        if (msMoving) { PG.marker(ctx, px, py, rad * 0.75, shape, PG.rgba(C.ink2, 0.35), null); return; }
        let fill;
        if (gmmMix) { const g = r.R[i]; let a = 0, b2 = 0, d = 0; g.forEach((q, k) => { a += q * gmmMix[k][0]; b2 += q * gmmMix[k][1]; d += q * gmmMix[k][2]; }); fill = `rgb(${a | 0},${b2 | 0},${d | 0})`; }
        else fill = c < 0 || (r.key === 'agglo' && r.sizes && r.sizes.get(c) === 1) ? PG.rgba(C.ink2, 0.6) : cc(c, C);
        PG.marker(ctx, px, py, rad, shape, fill, PG.rgba(C.surface, 0.9), 1);
      });
      // overlays over the points
      if (!editing) {
        if (r.key === 'kmeans') {
          if (r.prevC && r.phase === 'assign') r.prevC.forEach((m, c) => { if (r.C[c] && M.dist2(m, r.C[c]) > 1e-8) PG.arrow(ctx, v.X(m[0]), v.Y(m[1]), v.X(r.C[c][0]), v.Y(r.C[c][1]), { color: C.ink, lw: 2, head: 8 }); });
          r.C.forEach((m, c) => crossAt(ctx, v.X(m[0]), v.Y(m[1]), 8.5, cc(c, C), C));
          if (r.lastPick >= 0 && X[r.lastPick]) { const [px, py] = pr(r.lastPick); ctx.beginPath(); ctx.arc(px, py, 14, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.5; ctx.setLineDash([3, 3]); ctx.stroke(); ctx.setLineDash([]); }
        }
        if (r.key === 'gmm') {
          if (r.G) r.G.mu.forEach((m, c) => {
            for (const k of [1, 2]) { PG.ellipse(ctx, v, m, r.G.S[c], k); ctx.strokeStyle = PG.rgba(cc(c, C), k === 1 ? 0.95 : 0.55); ctx.lineWidth = k === 1 ? 2.2 : 1.3; ctx.setLineDash(k === 1 ? [] : [5, 4]); ctx.stroke(); }
            ctx.setLineDash([]); crossAt(ctx, v.X(m[0]), v.Y(m[1]), 7 + 5 * Math.sqrt(r.G.pi[c]), cc(c, C), C);
          });
          else r.means.forEach((m, c) => crossAt(ctx, v.X(m[0]), v.Y(m[1]), 8, cc(c, C), C));
        }
        if (r.key === 'meanshift') {
          if (METH.meanshift.done(r)) r.res.modes.forEach((m, c) => { ctx.beginPath(); ctx.arc(v.X(m.at[0]), v.Y(m.at[1]), 9, 0, 7); ctx.fillStyle = PG.rgba(C.surface, 0.8); ctx.fill(); ctx.strokeStyle = cc(c, C); ctx.lineWidth = 3; ctx.stroke(); PG.text(ctx, String(m.count), v.X(m.at[0]) + 12, v.Y(m.at[1]) - 10, { C, size: 11, bold: true, halo: true }); });
          else X.forEach((_, i) => { const z = posMS(r, i); ctx.beginPath(); ctx.arc(v.X(z[0]), v.Y(z[1]), 2.4, 0, 7); ctx.fillStyle = C.ink; ctx.fill(); });
          if (selPt >= 0) {
            const z = posMS(r, selPt), m = A.msShift(z, X, st.p.bw).m;
            for (const k of [1, 2]) { ctx.beginPath(); ctx.arc(v.X(z[0]), v.Y(z[1]), k * st.p.bw * v.sx, 0, 7); ctx.strokeStyle = PG.rgba(C.purple, k === 1 ? 0.9 : 0.45); ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]); ctx.stroke(); }
            ctx.setLineDash([]);
            if (M.dist2(z, m) * v.sx * v.sx > 4) PG.arrow(ctx, v.X(z[0]), v.Y(z[1]), v.X(m[0]), v.Y(m[1]), { color: C.purple, lw: 2.4, head: 8 });
          }
        }
        if (r.key === 'agglo') drawLastMerge(ctx, v, C, r);
        if (r.key === 'dbscan' && selPt >= 0) { const x = X[selPt]; ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), st.p.eps * v.sx, 0, 7); ctx.strokeStyle = C.purple; ctx.lineWidth = 1.8; ctx.setLineDash([4, 3]); ctx.stroke(); ctx.setLineDash([]); }
        if (sel && sel.kind === 'node' && R.A && R.A.key === 'agglo' && R.A.L && R.A.L.members[sel.id] && slot === 'A') R.A.L.members[sel.id].forEach(i => { if (!X[i]) return; ctx.beginPath(); ctx.arc(...pr(i), rad + 3.5, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.6; ctx.stroke(); });
        if (sel && sel.kind === 'cen' && sel.slot === slot) { const m = centersOf(r)[sel.c]; if (m) { ctx.beginPath(); ctx.arc(v.X(m[0]), v.Y(m[1]), 15, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.stroke(); } }
        // Showdown: a cell of the table rings the points it counts
        const cell = sel && sel.kind === 'box' && /^w:cell:/.test(sel.id) && cmp ? sel.id.split(':').slice(2).map(Number) : null;
        if (cell) X.forEach((_, i) => { if (labs.A[i] === cmp.ru[cell[0]] && labs.B[i] === cmp.cv[cell[1]]) { ctx.beginPath(); ctx.arc(...pr(i), rad + 3.5, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.stroke(); } });
        // Guess first, answered: the question's points stay ringed, and the starting centers show where the centers began
        if (st.mx === 'guess' && gq && slot === 'A') guessMarks(ctx, v, C, r, true);
      }
      // membership without color alone: the selected point's (or center's) cluster gets rings and a numbered label
      const hc = editing ? -1 : selPt >= 0 && X[selPt] ? lab(slot, selPt) : sel && sel.kind === 'cen' && sel.slot === slot ? sel.c : -1;
      if (hc >= 0) {
        let n = 0, sx = 0, sy = 0;
        X.forEach((_, i) => { if (lab(slot, i) !== hc) return; const [px, py] = pr(i); n++; sx += px; sy += py; ctx.beginPath(); ctx.arc(px, py, rad + 2.5, 0, 7); ctx.strokeStyle = PG.rgba(C.ink, 0.65); ctx.lineWidth = 1.2; ctx.stroke(); });
        if (n) {
          const t = `cluster ${hc + 1} · ${n} point${n === 1 ? '' : 's'}`; ctx.font = `700 11.5px ${C.font}`;
          const tw = ctx.measureText(t).width + 12, tx = Math.max(4, Math.min(f.w - tw - 4, sx / n - tw / 2)), ty = Math.max(4, sy / n - 34);
          ctx.fillStyle = PG.rgba(C.surface, 0.94); ctx.fillRect(tx, ty, tw, 19); ctx.strokeStyle = cc(hc, C); ctx.lineWidth = 1.5; ctx.strokeRect(tx + 0.5, ty + 0.5, tw - 1, 18);
          PG.text(ctx, t, tx + tw / 2, ty + 10, { C, size: 11.5, bold: true, align: 'center', color: C.ink });
        }
      }
      if (selPt >= 0 || dragI >= 0) { const i = dragI >= 0 ? dragI : selPt; if (X[i]) { ctx.beginPath(); ctx.arc(...pr(i), rad + 6, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.stroke(); } }
      // captions
      if (st.view === 'two') PG.abBadge(ctx, slot, 8, 16, C[AB[slot]], 'Method ' + slot + ' · ' + SHORT[r.key], { C });
      let hint = '';
      if (!X.length) hint = loading ? `Loading ${loading}…` : 'No points: choose Paint and click or drag on the plane.';
      else if (st.mode === 'place' && (r.key === 'kmeans' || r.key === 'gmm')) hint = 'Place centers: click to add one (up to k), or to move the nearest one.';
      else if (r.key === 'kmeans' && r.phase === 'place') hint = `Click to place ${kEff() - r.C.length} more center${kEff() - r.C.length === 1 ? '' : 's'} (or press Step to seed them).`;
      else if (r.key === 'gmm' && r.phase === 'place') hint = `Click to place ${kEff() - r.means.length} more mean${kEff() - r.means.length === 1 ? '' : 's'} (or press Step to seed them).`;
      else if (st.mode === 'paint') hint = 'Paint: click or drag to add points.';
      else if (st.mode === 'erase') hint = 'Erase: drag over points to remove them.';
      if (hint) PG.text(ctx, hint, v.w / 2, v.h - 12, { C, align: 'center', size: 12, halo: true, color: C.ink2 });
    }
    // Guess first, before the answer: grey points and only what the question needs (no clusters, regions or scores)
    function drawHidden(ctx, v, C, r) {
      ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(v.X(-1), v.Y(1), v.X(1) - v.X(-1), v.Y(-1) - v.Y(1));
      X.forEach(x => PG.marker(ctx, v.X(x[0]), v.Y(x[1]), 4.1, 0, PG.rgba(C.ink2, 0.5), PG.rgba(C.surface, 0.9), 1));
      if (gq) guessMarks(ctx, v, C, r, false);
      if (!X.length) PG.text(ctx, loading ? `Loading ${loading}…` : 'No points: choose a dataset or Paint some.', v.w / 2, v.h - 12, { C, align: 'center', size: 12, halo: true, color: C.ink2 });
    }
    function guessMarks(ctx, v, C, r, shown) {
      const ring = (i, t) => { const x = X[i]; if (!x) return; ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), 10, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.6; ctx.stroke(); PG.text(ctx, t, v.X(x[0]) + 13, v.Y(x[1]) - 12, { C, size: 13, bold: true, halo: true }); };
      if (gq.kind === 'center') {
        gq.C0.forEach((m, c) => {
          if (shown) { const e = centersOf(r)[c]; if (e && M.dist2(m, e) > 1e-6) { ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(v.X(m[0]), v.Y(m[1])); ctx.lineTo(v.X(e[0]), v.Y(e[1])); ctx.strokeStyle = PG.rgba(cc(c, C), 0.9); ctx.lineWidth = 1.6; ctx.stroke(); ctx.setLineDash([]); } }
          ctx.globalAlpha = shown ? 0.55 : 1; crossAt(ctx, v.X(m[0]), v.Y(m[1]), 8.5, cc(c, C), C); ctx.globalAlpha = 1;
          if (!shown) PG.text(ctx, String(c + 1), v.X(m[0]) + 11, v.Y(m[1]) + 11, { C, size: 12, bold: true, halo: true, color: cc(c, C) });
        });
        ring(gq.i, '?');
      } else if (gq.kind === 'role') {
        const x = X[gq.i];
        if (x && !shown) { ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), st.p.eps * v.sx, 0, 7); ctx.strokeStyle = C.purple; ctx.lineWidth = 1.8; ctx.setLineDash([4, 3]); ctx.stroke(); ctx.setLineDash([]); }
        ring(gq.i, '?');
      } else if (gq.kind === 'pair') { ring(gq.i, 'P'); ring(gq.j, 'Q'); }
      else if (gq.kind === 'count' && !shown) {
        // the bandwidth h as a circle in the corner, for scale
        const cx = v.X(-1) + st.p.bw * v.sx + 8, cy = v.Y(1) + st.p.bw * v.sx + 8;
        ctx.beginPath(); ctx.arc(cx, cy, st.p.bw * v.sx, 0, 7); ctx.strokeStyle = C.purple; ctx.lineWidth = 1.6; ctx.setLineDash([4, 3]); ctx.stroke(); ctx.setLineDash([]);
        PG.text(ctx, `h = ${st.p.bw.toFixed(2)}`, cx, cy, { C, size: 11.5, bold: true, align: 'center', halo: true, color: C.purple });
      }
    }
    function lastMergeInfo(r) {
      const m = X.length - r.cut; if (m < 1 || !r.L.Z[m - 1]) return null;
      if (r.lastInfo && r.lastInfo.m === m && r.lastInfo.L === r.L) return r.lastInfo;
      const z = r.L.Z[m - 1], a = r.L.members[z[0]], b = r.L.members[z[1]];
      r.lastInfo = { m, L: r.L, z, a, b, ld: A.linkDist(X, a, b, st.p.link) };
      return r.lastInfo;
    }
    function drawLastMerge(ctx, v, C, r) {
      const info = lastMergeInfo(r); if (!info) return;
      const d = info.ld, col = cc(lab(r.slot, info.a[0]), C);
      ctx.save(); ctx.lineWidth = 2.4; ctx.strokeStyle = C.ink;
      if (d.pair) { const p = X[d.pair[0]], q = X[d.pair[1]]; if (p && q) { ctx.beginPath(); ctx.moveTo(v.X(p[0]), v.Y(p[1])); ctx.lineTo(v.X(q[0]), v.Y(q[1])); ctx.stroke(); } }
      else {
        const ca = d.ca || M.meanVec(info.a.map(i => X[i])), cb = d.cb || M.meanVec(info.b.map(i => X[i]));
        ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(v.X(ca[0]), v.Y(ca[1])); ctx.lineTo(v.X(cb[0]), v.Y(cb[1])); ctx.stroke(); ctx.setLineDash([]);
        [ca, cb].forEach(m => crossAt(ctx, v.X(m[0]), v.Y(m[1]), 6, col, C));
      }
      ctx.restore();
    }

    /* ----- linked side view ----- */
    function frame(ctx, w, h, C, title, sub) {
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
      PG.text(ctx, title, 10, 13, { C, bold: true, size: 12.5 });
      if (!sub) return;
      // a narrow chart has no room for both on top: the legend moves to the bottom left, next to the x label
      ctx.font = `700 12.5px ${C.font}`; const tw = ctx.measureText(title).width; ctx.font = `11px ${C.font}`;
      if (tw + ctx.measureText(sub).width + 30 <= w) PG.text(ctx, sub, w - 10, 13, { C, size: 11, align: 'right', color: C.ink2 });
      else PG.text(ctx, sub, 10, h - 7, { C, size: 10.5, color: C.ink2 });
    }
    function axesBox(ctx, b, C) { ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(b.x0, b.y0); ctx.lineTo(b.x0, b.y1); ctx.lineTo(b.x1, b.y1); ctx.stroke(); }
    function drawSide() {
      if (!side || !side.visible()) return;
      const C = PG.col(), f = side.fit(), ctx = f.ctx, w = f.w, h = f.h, r = R.A;
      hit = { kind: null };
      if (!r) return;
      if (editing) { frame(ctx, w, h, C, 'Release to recompute the linked view', ''); return; }
      const b = { x0: 46, x1: w - 14, y0: 24, y1: h - 22 };
      if (r.key === 'kmeans' && r.phase === 'seed' && r.probs && st.p.init !== 'click') return sideSeed(ctx, w, h, C, r, b);
      if (r.key === 'kmeans') return st.p.side === 'elbow' ? sideElbow(ctx, w, h, C, b) : sideCurve(ctx, w, h, C, r.hist, r.histKind, b, 'Inertia after each half-step', '● after assigning   ■ after moving centers', r);
      if (r.key === 'gmm') return sideCurve(ctx, w, h, C, r.hist, null, b, 'Log-likelihood Σ log p(xᵢ) at each E-step', 'EM never lowers it', r);
      if (r.key === 'dbscan') return sideKdist(ctx, w, h, C, r, b);
      if (r.key === 'agglo') return sideDendro(ctx, w, h, C, r, b);
      if (r.key === 'meanshift') return sideShift(ctx, w, h, C, r, b);
      if (r.key === 'spectral') return sideEmbed(ctx, w, h, C, r, b);
    }
    function yTicks(ctx, b, lo, hi, C, fmt) {
      for (let q = 0; q <= 2; q++) { const val = lo + (hi - lo) * q / 2, y = b.y1 - (b.y1 - b.y0) * q / 2; PG.text(ctx, fmt(val), b.x0 - 5, y, { C, size: 10, align: 'right', color: C.ink2, mono: true }); ctx.strokeStyle = PG.rgba(C.line, 0.6); ctx.beginPath(); ctx.moveTo(b.x0, y); ctx.lineTo(b.x1, y); ctx.stroke(); }
    }
    function sideCurve(ctx, w, h, C, hs, kinds, b, title, sub, r) {
      frame(ctx, w, h, C, title, sub);
      if (!hs || !hs.length) { PG.text(ctx, r.key === 'kmeans' ? 'Press Step: the curve starts at the first assignment.' : 'Press Step: the curve starts at the first E-step.', w / 2, h / 2, { C, align: 'center', color: C.ink2 }); return; }
      let lo = Math.min(...hs), hi = Math.max(...hs); if (hi - lo < 1e-9) { lo -= 1; hi += 1; }
      const pad = (hi - lo) * 0.08; lo -= pad; hi += pad;
      axesBox(ctx, b, C); yTicks(ctx, b, lo, hi, C, v => F(v, Math.abs(hi) > 100 ? 0 : 2));
      const X0 = i => b.x0 + 8 + (b.x1 - b.x0 - 16) * (hs.length === 1 ? 0.5 : i / (hs.length - 1)), Y0 = v => b.y1 - (b.y1 - b.y0) * (v - lo) / (hi - lo);
      ctx.beginPath(); hs.forEach((v, i) => (i ? ctx.lineTo(X0(i), Y0(v)) : ctx.moveTo(X0(i), Y0(v)))); ctx.strokeStyle = C.blue; ctx.lineWidth = 2; ctx.stroke();
      hs.forEach((v, i) => PG.marker(ctx, X0(i), Y0(v), hs.length > 60 ? 1.6 : 3.4, kinds ? (kinds[i] ? 1 : 0) : 0, kinds ? (kinds[i] ? C.orange : C.blue) : C.teal, null));
      PG.text(ctx, F(hs[hs.length - 1], 3), Math.min(b.x1 - 4, X0(hs.length - 1)), Y0(hs[hs.length - 1]) - 10, { C, size: 11, bold: true, align: 'right', halo: true });
      PG.text(ctx, kinds ? 'half-steps →' : 'EM iterations →', b.x1, h - 9, { C, size: 10.5, align: 'right', color: C.ink2 });
    }
    function sideElbow(ctx, w, h, C, b) {
      frame(ctx, w, h, C, 'Elbow and silhouette for k = 1 … 10', 'click a k to use it');
      if (!X.length) return;
      if (!elbowCache || elbowCache.ver !== ver) { if (dragging) { PG.text(ctx, 'Drop the point to recompute.', w / 2, h / 2, { C, align: 'center', color: C.ink2 }); return; } elbowCache = { ver, rows: A.elbow(X, 10, st.seed, 3) }; }
      const rows = elbowCache.rows, imax = Math.max(...rows.map(q => q.inertia).filter(isFinite)) || 1;
      axesBox(ctx, b, C);
      const X0 = k => b.x0 + (b.x1 - b.x0) * (k - 0.5) / rows.length, Yi = v => b.y1 - (b.y1 - b.y0) * v / imax, Ys = v => b.y1 - (b.y1 - b.y0) * Math.max(0, v);
      ctx.fillStyle = PG.rgba(C.gold, 0.25); const cw = (b.x1 - b.x0) / rows.length; if (st.p.k <= rows.length) ctx.fillRect(X0(st.p.k) - cw / 2, b.y0, cw, b.y1 - b.y0);
      ctx.beginPath(); rows.forEach((q, i) => { if (isFinite(q.inertia)) (i ? ctx.lineTo(X0(q.k), Yi(q.inertia)) : ctx.moveTo(X0(q.k), Yi(q.inertia))); }); ctx.strokeStyle = C.blue; ctx.lineWidth = 2.2; ctx.stroke();
      rows.forEach(q => { if (isFinite(q.inertia)) PG.marker(ctx, X0(q.k), Yi(q.inertia), 3.6, 0, C.blue, null); });
      ctx.beginPath(); let first = true; rows.forEach(q => { if (!isFinite(q.sil)) return; first ? ctx.moveTo(X0(q.k), Ys(q.sil)) : ctx.lineTo(X0(q.k), Ys(q.sil)); first = false; }); ctx.strokeStyle = C.orange; ctx.lineWidth = 2.2; ctx.stroke();
      rows.forEach(q => { if (isFinite(q.sil)) PG.marker(ctx, X0(q.k), Ys(q.sil), 3.6, 1, C.orange, null); });
      rows.forEach(q => PG.text(ctx, String(q.k), X0(q.k), h - 10, { C, size: 10.5, align: 'center', color: q.k === st.p.k ? C.ink : C.ink2, bold: q.k === st.p.k }));
      PG.text(ctx, '● inertia (best of 3 k-means++ runs)', b.x0 + 6, b.y0 + 8, { C, size: 10.5, color: C.blue }); PG.text(ctx, '■ mean silhouette (0 … 1)', b.x0 + 6, b.y0 + 22, { C, size: 10.5, color: C.orange });
      PG.text(ctx, '1', b.x1 + 2, Ys(1), { C, size: 9.5, color: C.orange }); PG.text(ctx, F(imax, 1), b.x0 - 5, b.y0, { C, size: 10, align: 'right', color: C.blue, mono: true });
      hit = { kind: 'elbow', X0, cw, n: rows.length, b };
    }
    function sideSeed(ctx, w, h, C, r, b) {
      const meth = st.p.init === 'random' ? 'uniform over the points not chosen yet' : r.C.length ? 'D(x)² / Σ D², D = distance to the nearest chosen center' : 'the first center: uniform';
      frame(ctx, w, h, C, `Probability of each point being center ${r.C.length + 1}`, meth);
      const ord = X.map((_, i) => i).sort((a, c) => r.probs[c] - r.probs[a]).slice(0, Math.min(X.length, 80)), pm = r.probs[ord[0]] || 1;
      axesBox(ctx, b, C); yTicks(ctx, b, 0, pm, C, v => F(v, 3));
      const bw = (b.x1 - b.x0) / ord.length, sel = insp.active();
      ord.forEach((i, q) => { const hh = (b.y1 - b.y0) * r.probs[i] / pm; ctx.fillStyle = sel && sel.kind === 'pt' && sel.id === i ? C.ink : PG.rgba(cc(r.C.length, C), 0.85); ctx.fillRect(b.x0 + q * bw + 0.5, b.y1 - hh, Math.max(1, bw - 1), hh); });
      PG.text(ctx, `the ${ord.length} most likely points, largest first (halos on the plane show the same numbers)`, b.x1, h - 9, { C, size: 10.5, align: 'right', color: C.ink2 });
      hit = { kind: 'bars', ord, bw, b };
    }
    function sideKdist(ctx, w, h, C, r, b) {
      frame(ctx, w, h, C, `k-distance plot (k = minPts = ${st.p.mp}), sorted`, 'drag the ε line');
      if (!X.length) return;
      const kd = r.kd, ymax = Math.max(0.42, Math.min(1.2, Math.max(...kd) * 1.05)), n = X.length;
      axesBox(ctx, b, C); yTicks(ctx, b, 0, ymax, C, v => F(v, 2));
      const X0 = q => b.x0 + 4 + (b.x1 - b.x0 - 8) * (n === 1 ? 0.5 : q / (n - 1)), Y0 = v => b.y1 - (b.y1 - b.y0) * Math.min(v, ymax) / ymax;
      ctx.fillStyle = PG.rgba(C.teal, 0.08); ctx.fillRect(b.x0, Y0(st.p.eps), b.x1 - b.x0, b.y1 - Y0(st.p.eps));
      ctx.beginPath(); r.rank.forEach((i, q) => (q ? ctx.lineTo(X0(q), Y0(kd[i])) : ctx.moveTo(X0(q), Y0(kd[i])))); ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.4; ctx.stroke();
      const l = labs.A;
      r.rank.forEach((i, q) => { const role = r.res.role[i]; ctx.beginPath(); ctx.arc(X0(q), Y0(kd[i]), n > 250 ? 1.8 : 2.6, 0, 7); ctx.fillStyle = role === 'noise' ? C.ink2 : role === 'border' ? C.surface : cc(l[i], C); ctx.fill(); if (role === 'border') { ctx.strokeStyle = cc(l[i], C); ctx.lineWidth = 1.3; ctx.stroke(); } });
      const ye = Y0(st.p.eps);
      ctx.beginPath(); ctx.moveTo(b.x0, ye); ctx.lineTo(b.x1, ye); ctx.strokeStyle = C.purple; ctx.lineWidth = 2.4; ctx.setLineDash([7, 4]); ctx.stroke(); ctx.setLineDash([]);
      PG.text(ctx, `ε = ${st.p.eps.toFixed(3)}: ${r.res.core.filter(Boolean).length} core points below the line`, b.x1 - 4, ye - 9, { C, size: 11, bold: true, align: 'right', halo: true, color: C.purple });
      const sel = insp.active();
      if (sel && sel.kind === 'pt' && r.rankOf[sel.id] != null) { const q = r.rankOf[sel.id]; ctx.beginPath(); ctx.arc(X0(q), Y0(kd[sel.id]), 6, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.stroke(); }
      PG.text(ctx, 'points, sorted by their distance to the k-th nearest point (the point itself counts) →', b.x1, h - 9, { C, size: 10.5, align: 'right', color: C.ink2 });
      hit = { kind: 'kdist', X0, Y0, ymax, b, n };
    }
    function sideDendro(ctx, w, h, C, r, b) {
      const n = X.length;
      frame(ctx, w, h, C, `Dendrogram (${LINK[st.p.link]} linkage)`, n > 1 ? 'drag the cut line · hover a merge' : '');
      if (n < 2) return;
      const Z = r.L.Z, lay = r.lay, hmax = Z[n - 2][2] * 1.06 || 1;
      axesBox(ctx, b, C); yTicks(ctx, b, 0, hmax, C, v => F(v, 2));
      const X0 = p => b.x0 + (b.x1 - b.x0) * (p + 0.5) / n, Y0 = v => b.y1 - (b.y1 - b.y0) * v / hmax;
      const applied = n - r.cut, l = labs.A, sel = insp.active();
      const topLab = id => lab('A', r.L.members[id][0]);
      for (let s = 0; s < n - 1; s++) {
        const z = Z[s], xa = X0(lay.x[z[0]]), xb = X0(lay.x[z[1]]), ya = Y0(z[0] < n ? 0 : Z[z[0] - n][2]), yb = Y0(z[1] < n ? 0 : Z[z[1] - n][2]), y = Y0(z[2]);
        const isSel = sel && sel.kind === 'node' && sel.id === n + s;
        ctx.beginPath(); ctx.moveTo(xa, ya); ctx.lineTo(xa, y); ctx.lineTo(xb, y); ctx.lineTo(xb, yb);
        ctx.strokeStyle = isSel ? C.ink : s < applied ? cc(topLab(n + s), C) : PG.rgba(C.ink2, 0.7); ctx.lineWidth = isSel ? 3 : s === applied - 1 ? 2.4 : 1.2; ctx.stroke();
      }
      if (n <= 120) lay.order.forEach((i, p) => { ctx.fillStyle = cc(l[i], C); ctx.fillRect(X0(p) - 1, b.y1 + 2, 2, 5); });
      const hc = applied <= 0 ? Z[0][2] / 2 : applied >= n - 1 ? Z[n - 2][2] * 1.03 : (Z[applied - 1][2] + Z[applied][2]) / 2, yc = Y0(hc);
      ctx.beginPath(); ctx.moveTo(b.x0, yc); ctx.lineTo(b.x1, yc); ctx.strokeStyle = C.purple; ctx.lineWidth = 2.4; ctx.setLineDash([7, 4]); ctx.stroke(); ctx.setLineDash([]);
      PG.text(ctx, `cut: ${r.cut} cluster${r.cut === 1 ? '' : 's'}`, b.x1 - 4, yc - 9, { C, size: 11, bold: true, align: 'right', halo: true, color: C.purple });
      if (sel && sel.kind === 'pt' && X[sel.id]) { const p = lay.x[sel.id]; ctx.beginPath(); ctx.moveTo(X0(p), b.y1 + 9); ctx.lineTo(X0(p) - 4, b.y1 + 15); ctx.lineTo(X0(p) + 4, b.y1 + 15); ctx.closePath(); ctx.fillStyle = C.ink; ctx.fill(); }
      PG.text(ctx, 'merge height (linkage distance) ↑ · points in leaf order →', b.x1, h - 6, { C, size: 10, align: 'right', color: C.ink2 });
      hit = { kind: 'dendro', X0, Y0, hmax, b, n };
    }
    function sideShift(ctx, w, h, C, r, b) {
      frame(ctx, w, h, C, 'Largest move of any point per iteration (log scale)', METH.meanshift.done(r) ? `${r.res.modes.length} modes` : '');
      const sh = r.res.shift; if (!sh.length) return;
      const lg = sh.map(v => Math.log10(Math.max(v, 1e-6))), lo = Math.min(...lg, -4), hi = Math.max(...lg, -1);
      axesBox(ctx, b, C); yTicks(ctx, b, lo, hi, C, v => '1e' + v.toFixed(1));
      const X0 = t => b.x0 + 4 + (b.x1 - b.x0 - 8) * (sh.length === 1 ? 0.5 : t / (sh.length - 1)), Y0 = v => b.y1 - (b.y1 - b.y0) * (v - lo) / (hi - lo);
      ctx.beginPath(); lg.forEach((v, t) => (t ? ctx.lineTo(X0(t), Y0(v)) : ctx.moveTo(X0(t), Y0(v)))); ctx.strokeStyle = PG.rgba(C.blue, 0.35); ctx.lineWidth = 1.5; ctx.stroke();
      const tt = Math.min(r.t, sh.length);
      ctx.beginPath(); lg.slice(0, tt).forEach((v, t) => (t ? ctx.lineTo(X0(t), Y0(v)) : ctx.moveTo(X0(t), Y0(v)))); ctx.strokeStyle = C.blue; ctx.lineWidth = 2.4; ctx.stroke();
      const yt = Y0(Math.log10(5e-4)); ctx.beginPath(); ctx.moveTo(b.x0, yt); ctx.lineTo(b.x1, yt); ctx.strokeStyle = C.ink2; ctx.setLineDash([3, 3]); ctx.lineWidth = 1; ctx.stroke(); ctx.setLineDash([]);
      PG.text(ctx, 'stop when every move < 5×10⁻⁴', b.x0 + 6, yt - 8, { C, size: 10.5, color: C.ink2 });
      if (tt > 0) { const x = X0(tt - 1); ctx.beginPath(); ctx.moveTo(x, b.y0); ctx.lineTo(x, b.y1); ctx.strokeStyle = C.purple; ctx.lineWidth = 1.5; ctx.stroke(); }
      PG.text(ctx, `iterations → (${r.res.iters} in all)`, b.x1, h - 9, { C, size: 10.5, align: 'right', color: C.ink2 });
    }
    function sideEmbed(ctx, w, h, C, r, b) {
      const k = r.emb.k, ax = k < 3 ? [0, Math.min(1, k - 1)] : st.p.ax.split('').map(Number), Y = r.emb.Y;
      frame(ctx, w, h, C, `Where k-means runs: rows of the first ${k} eigenvectors, scaled to length 1`, `axes u${ax[0] + 1}, u${ax[1] + 1}`);
      if (!Y.length) return;
      const bb = { x0: 10, x1: w * 0.68, y0: 24, y1: h - 10 }, s = Math.min(bb.x1 - bb.x0, bb.y1 - bb.y0) / 2.3, cx = (bb.x0 + bb.x1) / 2, cy = (bb.y0 + bb.y1) / 2;
      const P2 = y => [cx + s * (y[ax[0]] || 0), cy - s * (y[ax[1]] || 0)];
      ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(cx, cy, s, 0, 7); ctx.moveTo(cx - s * 1.1, cy); ctx.lineTo(cx + s * 1.1, cy); ctx.moveTo(cx, cy - s * 1.1); ctx.lineTo(cx, cy + s * 1.1); ctx.stroke();
      const l = labs.A, sel = insp.active();
      Y.forEach((y, i) => { const [px, py] = P2(y); ctx.beginPath(); ctx.arc(px, py, 3.2, 0, 7); ctx.fillStyle = l[i] >= 0 ? cc(l[i], C) : C.ink2; ctx.fill(); });
      r.km.C.forEach((c, j) => { const [px, py] = P2(c); crossAt(ctx, px, py, 7, cc(j, C), C); });
      if (sel && sel.kind === 'pt' && Y[sel.id]) { const [px, py] = P2(Y[sel.id]); ctx.beginPath(); ctx.arc(px, py, 8, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.stroke(); }
      if (k < 3) PG.text(ctx, k === 1 ? 'k = 1: a single axis' : 'k = 2: rows lie on the unit circle', bb.x0 + 4, h - 12, { C, size: 10.5, color: C.ink2 });
      // eigenvalues of the normalized Laplacian: the first k are used; a gap after them means k clear clusters
      const ev = r.emb.vals, ex0 = w * 0.72, ex1 = w - 12, ey0 = 44, ey1 = h - 30, bw2 = (ex1 - ex0) / Math.max(1, ev.length), emax = Math.max(1, ...ev);
      PG.text(ctx, 'eigenvalues of L_sym', ex0, 32, { C, size: 10.5, bold: true, color: C.ink2 });
      ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(ex0, ey1); ctx.lineTo(ex1, ey1); ctx.stroke();
      ev.forEach((v, j) => { const hh = (ey1 - ey0) * Math.max(0, v) / emax; ctx.fillStyle = j < k ? C.teal : PG.rgba(C.ink2, 0.45); ctx.fillRect(ex0 + j * bw2 + 1, ey1 - Math.max(1.5, hh), Math.max(1, bw2 - 2), Math.max(1.5, hh)); });
      PG.text(ctx, `λ₁ … λ${ev.length}`, ex0, ey1 + 11, { C, size: 10, color: C.ink2 });
      PG.text(ctx, `gap λ${k + 1} − λ${k} = ${F((ev[k] != null ? ev[k] : NaN) - ev[k - 1], 3)}`, ex1, ey1 + 11, { C, size: 10, align: 'right', color: C.teal, bold: true });
      hit = { kind: 'embed', P2 };
    }

    /* ---------- pointers: plane ---------- */
    function nearestPt(c, p, radPx) { const { v } = plv(c); let b = -1, bd = radPx; X.forEach((x, i) => { const d = Math.hypot(v.X(x[0]) - p.x, v.Y(x[1]) - p.y); if (d < bd) { bd = d; b = i; } }); return b; }
    function nearestCen(c, slot, p) { const { v } = plv(c); let b = -1, bd = 13; centersOf(R[slot]).forEach((m, j) => { const d = Math.hypot(v.X(m[0]) - p.x, v.Y(m[1]) - p.y); if (d < bd) { bd = d; b = j; } }); return b; }
    const toData = (c, p) => { const { v } = plv(c); return { x: [M.clamp(v.ix(p.x), -0.99, 0.99), M.clamp(v.iy(p.y), -0.99, 0.99)], inside: Math.abs(v.ix(p.x)) <= 1.02 && Math.abs(v.iy(p.y)) <= 1.02 }; };
    function addPoint(x) { if (X.length >= NMAX) return; X.push(x.slice()); Yt.push(null); SRC.push(-1); }
    function eraseAt(x) { for (let i = X.length - 1; i >= 0; i--) if (M.dist2(X[i], x) < 0.0036) { X.splice(i, 1); Yt.splice(i, 1); SRC.splice(i, 1); if (st.q === i) st.q = -1; else if (st.q > i) st.q--; } }
    function moveCenter(slot, j, x) {
      const r = R[slot];
      if (r.key === 'kmeans') { r.C[j] = x.slice(); r.prevC = null; if (r.C.length >= kEff()) { r.hist = []; r.histKind = []; r.labels = null; KM.assign(r, X); if (r.phase === 'done') r.phase = 'update'; } }
      else if (r.key === 'gmm') { if (r.G) { r.G.mu[j] = x.slice(); r.hist = []; METH.gmm.E(r); if (r.phase === 'done') r.phase = 'M'; } else r.means[j] = x.slice(); }
    }
    function placeCenter(slot, x) {
      const r = R[slot]; if (!r || !X.length) return;
      if (r.key === 'kmeans') {
        if (st.p.init !== 'click') { st.p.init = 'click'; methodControls(slot); if (st.view === 'two' && st[slot === 'A' ? 'B' : 'A'] === 'kmeans') methodControls(slot === 'A' ? 'B' : 'A'); KM.reset(r, X, 'click'); }
        if (r.phase === 'seed') r.phase = 'place';
        if (r.C.length < kEff()) { r.C.push(x.slice()); r.init = 'click'; if (r.C.length >= kEff()) { r.phase = 'assign'; r.probs = null; r.C0 = r.C.map(c => c.slice()); } }
        else { let b = 0; r.C.forEach((m, j) => { if (M.dist2(m, x) < M.dist2(r.C[b], x)) b = j; }); moveCenter(slot, b, x); }
      } else if (r.key === 'gmm') {
        if (st.p.ginit !== 'click') { st.p.ginit = 'click'; methodControls(slot); METH.gmm.reset(r); }
        if (!r.G) { r.means.push(x.slice()); if (r.means.length >= kEff()) { r.G = A.gmmInit(X, r.means); r.phase = 'E'; r.mu0 = r.G.mu.map(m => m.slice()); } }
        else { let b = 0; r.G.mu.forEach((m, j) => { if (M.dist2(m, x) < M.dist2(r.G.mu[b], x)) b = j; }); moveCenter(slot, b, x); }
      } else return;
      after();
    }
    function attachPlane(c, slot) {
      const el = c.el;
      PG.pointer(el, {
        down: p => {
          if (hidden()) return false;   // Guess first: nothing to drag or paint until the answer is in
          const t = toData(c, p);
          if (st.mode === 'paint') { if (!t.inside) return false; runner.stop(); editing = true; addPoint(t.x); lastPaint = t.x; drawAll(); return true; }
          if (st.mode === 'erase') { runner.stop(); editing = true; eraseAt(t.x); insp.pin(null); drawAll(); return true; }
          if (st.mode === 'place') return false;
          const j = nearestCen(c, slot, p); if (j >= 0) { runner.stop(); dragC = { slot, c: j }; return true; }
          const i = nearestPt(c, p, 10); if (i < 0) return false;
          runner.stop(); dragI = i; return true;
        },
        drag: p => {
          const t = toData(c, p);
          if (st.mode === 'paint' && editing) { if (!lastPaint || M.dist2(t.x, lastPaint) > 0.0012) { addPoint(t.x); lastPaint = t.x; drawSoon(); } return; }
          if (st.mode === 'erase' && editing) { eraseAt(t.x); drawSoon(); return; }
          if (dragC) { dragging = true; moveCenter(dragC.slot, dragC.c, t.x); after(true); return; }
          if (dragI >= 0) { dragging = true; X[dragI] = t.x; SRC[dragI] = -1; dataChanged(true); }
        },
        up: () => {
          if (editing) { editing = false; lastPaint = null; dataChanged(false); return; }
          if (dragC) { const d = dragC; dragC = null; if (dragging) { dragging = false; after(); insp.pin({ kind: 'cen', id: d.slot + d.c, slot: d.slot, c: d.c }); } return; }
          if (dragI >= 0) { const i = dragI; dragI = -1; if (dragging) { dragging = false; if (st.mx === 'detective') st.q = i; dataChanged(false); insp.pin(st.mx === 'detective' ? { kind: 'box', id: 'd:x' } : { kind: 'pt', id: i }); } }
        },
        click: p => {
          if (hidden()) return;
          const t = toData(c, p); if (!t.inside) return;
          if (st.mode === 'place') { placeCenter(slot, t.x); return; }
          if (st.mode !== 'inspect') return;
          const j = nearestCen(c, slot, p);
          if (j >= 0) { insp.toggle({ kind: 'cen', id: slot + j, slot, c: j }); drawAll(); return; }
          const i = nearestPt(c, p, 9);
          // the Detective follows the clicked point: the panel redraws for it and the Inspector shows its card
          if (st.mx === 'detective' && i >= 0) { st.q = i; insp.pin({ kind: 'box', id: 'd:x' }); renderMix(); drawAll(); return; }
          if (i >= 0) insp.toggle({ kind: 'pt', id: i }); else insp.pin(null);
          drawAll();
        },
        hover: p => {
          if (hidden()) { el.style.cursor = 'default'; return; }
          if (st.mode !== 'inspect') { el.style.cursor = st.mode === 'place' ? 'copy' : 'crosshair'; return; }
          const j = nearestCen(c, slot, p), i = j >= 0 ? -1 : nearestPt(c, p, 9);
          insp.hover(j >= 0 ? { kind: 'cen', id: slot + j, slot, c: j } : i >= 0 ? { kind: 'pt', id: i } : null);
          el.style.cursor = j >= 0 || i >= 0 ? 'grab' : 'default';
          if (insp.pinned == null) drawSoon();
        },
        leave: () => { insp.hover(null); if (insp.pinned == null) drawSoon(); }
      });
      el.addEventListener('keydown', e => {
        if (st.mx === 'guess' && (e.key === 'Enter' || e.key === ' ' || hidden())) return;
        if ((e.key === 'Enter' || e.key === ' ') && st.mx === 'story') { e.preventDefault(); storyAct('fwd'); return; }
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); runner.stop(); let more = false; slots().forEach(s => { const r = R[s]; if (r && METH[r.key].step(r)) more = true; }); after(); }
        else if ((e.key === 'ArrowRight' || e.key === 'ArrowLeft') && X.length) { e.preventDefault(); const s = insp.pinned, cur = s && s.kind === 'pt' ? s.id : -1, d = e.key === 'ArrowRight' ? 1 : -1; insp.pin({ kind: 'pt', id: (cur + d + X.length) % X.length }); drawAll(); }
      });
    }

    /* ---------- pointers: side view ---------- */
    function sideToEps(y) { const hgt = hit.b.y1 - hit.b.y0; return M.clamp(Math.round(((hit.b.y1 - y) / hgt * hit.ymax) / 0.005) * 0.005, 0.02, 0.4); }
    function sideToCut(y) { const hv = (hit.b.y1 - y) / (hit.b.y1 - hit.b.y0) * hit.hmax, Z = R.A.L.Z; let m = 0; while (m < Z.length && Z[m][2] <= hv) m++; return Math.max(1, X.length - m); }
    function sidePick(p) {
      if (hit.kind === 'kdist') { const q = Math.round((p.x - hit.b.x0 - 4) / (hit.b.x1 - hit.b.x0 - 8) * (hit.n - 1)); const r = R.A; return q >= 0 && q < hit.n && r.rank ? { kind: 'pt', id: r.rank[q] } : null; }
      if (hit.kind === 'bars') { const q = Math.floor((p.x - hit.b.x0) / hit.bw); return q >= 0 && q < hit.ord.length && p.y > hit.b.y0 && p.y < hit.b.y1 + 4 ? { kind: 'pt', id: hit.ord[q] } : null; }
      if (hit.kind === 'embed') { let b = -1, bd = 9; R.A.emb.Y.forEach((y, i) => { const [px, py] = hit.P2(y); const d = Math.hypot(px - p.x, py - p.y); if (d < bd) { bd = d; b = i; } }); return b >= 0 ? { kind: 'pt', id: b } : null; }
      if (hit.kind === 'dendro') {
        const r = R.A, n = hit.n, Z = r.L.Z, lay = r.lay;
        if (p.y > hit.b.y1 - 3) { const q = Math.floor((p.x - hit.b.x0) / (hit.b.x1 - hit.b.x0) * n); return q >= 0 && q < n ? { kind: 'pt', id: lay.order[q] } : null; }
        let best = null, bd = 6;
        for (let s = 0; s < n - 1; s++) { const z = Z[s], xa = hit.X0(lay.x[z[0]]), xb = hit.X0(lay.x[z[1]]), y = hit.Y0(z[2]); if (p.x >= Math.min(xa, xb) - 3 && p.x <= Math.max(xa, xb) + 3 && Math.abs(p.y - y) < bd) { bd = Math.abs(p.y - y); best = { kind: 'node', id: n + s }; } }
        return best;
      }
      return null;
    }
    function attachSide(c) {
      PG.pointer(c.el, {
        down: p => {
          if (hit.kind === 'kdist' && Math.abs(p.y - hit.Y0(st.p.eps)) < 10) { epsDrag = true; return true; }
          if (hit.kind === 'dendro') {
            const r = R.A, Z = r.L.Z, n = hit.n, applied = n - r.cut;
            const hc = applied <= 0 ? Z[0][2] / 2 : applied >= n - 1 ? Z[n - 2][2] * 1.03 : (Z[applied - 1][2] + Z[applied][2]) / 2;
            if (Math.abs(p.y - hit.Y0(hc)) < 10) { cutDrag = true; runner.stop(); return true; }
          }
          return false;
        },
        drag: p => {
          if (epsDrag) { const e = sideToEps(p.y); if (e !== st.p.eps) { ctl.A.eps && ctl.A.eps.set(e, true); setP('eps', e, 'A'); } }
          if (cutDrag) { const k = sideToCut(p.y); if (k !== R.A.cut) { R.A.cut = k; if (k <= KMAX) setK(k); after(); } }
        },
        up: () => { epsDrag = false; cutDrag = false; },
        click: p => {
          if (hit.kind === 'elbow') { const k = Math.floor((p.x - hit.b.x0) / hit.cw) + 1; if (k >= 1 && k <= hit.n) { setK(k); setP('k', k, 'A'); } return; }
          const s = sidePick(p); if (s) insp.toggle(s); else insp.pin(null);
          drawAll();
        },
        hover: p => {
          let cur = 'default';
          if (hit.kind === 'kdist' && Math.abs(p.y - hit.Y0(st.p.eps)) < 10) cur = 'ns-resize';
          if (hit.kind === 'elbow') cur = 'pointer';
          if (hit.kind === 'dendro' && R.A && R.A.L) { const r = R.A, Z = r.L.Z, n = hit.n, ap = n - r.cut, hc = ap <= 0 ? Z[0][2] / 2 : ap >= n - 1 ? Z[n - 2][2] * 1.03 : (Z[ap - 1][2] + Z[ap][2]) / 2; if (Math.abs(p.y - hit.Y0(hc)) < 10) cur = 'ns-resize'; }
          c.el.style.cursor = cur;
          insp.hover(sidePick(p)); if (insp.pinned == null) drawSoon();
        },
        leave: () => { insp.hover(null); if (insp.pinned == null) drawSoon(); }
      });
    }

    /* ---------- Inspector ---------- */
    const silRow = (slot, i) => { const m = mets[slot]; if (!m || !m.sil || !isFinite(m.sil.s[i])) return []; const s = m.sil; return [['silhouette \\(s_i=\\frac{b_i-a_i}{\\max(a_i,b_i)}\\)', isFinite(s.a[i]) ? `(${F(s.b[i], 3)} − ${F(s.a[i], 3)}) / ${F(Math.max(s.a[i], s.b[i]), 3)} = ${F(s.s[i], 3)}` : '0 (alone in its cluster)']]; };
    const xT = x => `(${T.n(x[0], 3)},\\ ${T.n(x[1], 3)})`;
    const IDLE = {
      kmeans: () => ({ body: '<p>k-means places k centers and alternates two half-steps. <b>Assign</b>: every point joins its nearest center (the shaded Voronoi cells). <b>Update</b>: every center moves to the mean of its points. Each half-step can only lower the inertia, so it stops, but where it stops depends on the starting centers.</p><p>k-means++ picks each new starting center with probability proportional to D(x)², the squared distance to the nearest center chosen so far, so the seeds spread out.</p>', tex: ['c(i)=\\arg\\min_{c}\\lVert\\mathbf x_i-\\boldsymbol\\mu_c\\rVert^2,\\qquad \\boldsymbol\\mu_c=\\frac{1}{n_c}\\sum_{i:\\,c(i)=c}\\mathbf x_i', 'J=\\sum_i\\lVert\\mathbf x_i-\\boldsymbol\\mu_{c(i)}\\rVert^2\\ \\text{(inertia)}'] }),
      gmm: () => ({ body: '<p>A Gaussian mixture model (GMM) says each point came from one of K Gaussians, chosen with probabilities π. Expectation–maximization (EM) alternates the <b>E-step</b> (how much each component is responsible for each point: the mixed colors) and the <b>M-step</b> (refit π, μ and Σ from those soft counts). The log-likelihood never goes down.</p><p>The covariance floor adds a small number to each variance, so a component cannot shrink onto a single point.</p>', tex: ['\\gamma_{ik}=\\frac{\\pi_k\\,\\mathcal N(\\mathbf x_i\\mid\\boldsymbol\\mu_k,\\Sigma_k)}{\\sum_j\\pi_j\\,\\mathcal N(\\mathbf x_i\\mid\\boldsymbol\\mu_j,\\Sigma_j)}', 'N_k=\\sum_i\\gamma_{ik},\\ \\ \\pi_k=\\frac{N_k}{n},\\ \\ \\boldsymbol\\mu_k=\\frac{1}{N_k}\\sum_i\\gamma_{ik}\\mathbf x_i,\\ \\ \\Sigma_k=\\frac{1}{N_k}\\sum_i\\gamma_{ik}(\\mathbf x_i-\\boldsymbol\\mu_k)(\\mathbf x_i-\\boldsymbol\\mu_k)^\\top'] }),
      dbscan: () => ({ body: '<p>DBSCAN (density-based spatial clustering of applications with noise) needs no k. A point with at least minPts points within ε (itself included) is a <b>core</b> point (filled). Core points within ε of each other share a cluster; a non-core point within ε of a core point is a <b>border</b> point (ring); everything else is <b>noise</b> (×).</p><p>The k-distance plot sorts every point by the distance to its minPts-th nearest point: the points under the ε line are exactly the core points. A bend in the curve is a good ε.</p>', tex: 'N_\\varepsilon(\\mathbf x)=\\{\\mathbf y:\\lVert\\mathbf y-\\mathbf x\\rVert\\le\\varepsilon\\},\\qquad \\text{core}\\iff |N_\\varepsilon(\\mathbf x)|\\ge \\text{minPts}' }),
      agglo: () => ({ body: '<p>Agglomerative clustering starts with every point alone and repeatedly merges the two closest clusters. The <b>linkage</b> says what "closest" means for groups. The dendrogram records every merge at its height; cutting it at any height gives a clustering.</p><p>Single linkage chains along thin shapes, complete and average linkage prefer compact groups, and Ward merges the pair that raises the within-cluster sum of squares the least.</p>', tex: ['d_{\\text{single}}=\\min_{a\\in A,b\\in B}\\lVert a-b\\rVert,\\quad d_{\\text{complete}}=\\max_{a,b}\\lVert a-b\\rVert', 'd_{\\text{average}}=\\frac{1}{|A||B|}\\sum_{a,b}\\lVert a-b\\rVert,\\quad d_{\\text{Ward}}=\\sqrt{\\tfrac{2|A||B|}{|A|+|B|}}\\,\\lVert\\boldsymbol\\mu_A-\\boldsymbol\\mu_B\\rVert'] }),
      meanshift: () => ({ body: '<p>Mean shift moves every point uphill on a kernel density estimate (the purple shading). Each move goes to the kernel-weighted mean of the data around it. Points that end at the same peak (mode) form a cluster, so the number of clusters comes from the bandwidth h, not from k.</p>', tex: ['m(\\mathbf z)=\\frac{\\sum_j w_j\\mathbf x_j}{\\sum_j w_j},\\qquad w_j=\\exp\\Big(-\\frac{\\lVert\\mathbf z-\\mathbf x_j\\rVert^2}{2h^2}\\Big)', '\\mathbf z\\leftarrow m(\\mathbf z)\\quad\\text{until it stops moving}'] }),
      spectral: () => ({ body: '<p>Spectral clustering builds a similarity graph (affinity W), then embeds every point using the eigenvectors of the normalized graph Laplacian with the smallest eigenvalues. Groups that are connected in the graph, even curved ones, become tight clumps in that embedding, where plain k-means separates them.</p><p>The view below the plane shows that embedding; the bars show the eigenvalues, and a big gap after the k-th one says the graph has k well-separated groups.</p>', tex: ['W_{ij}=e^{-\\gamma\\lVert\\mathbf x_i-\\mathbf x_j\\rVert^2}\\ (i\\ne j),\\quad d_i=\\sum_j W_{ij}', 'L_{\\text{sym}}=I-D^{-1/2}WD^{-1/2},\\qquad \\mathbf y_i=\\frac{\\mathbf u_i}{\\lVert\\mathbf u_i\\rVert}'] })
    };
    function explainPoint(slot, i, C) {
      const r = R[slot], x = X[i], l = lab(slot, i), out = { rows: [] };
      const head = (t) => `<p><b>${st.view === 'two' ? slot + ' · ' : ''}${NAME[r.key]}</b>: ${t}</p>`;
      if (r.key === 'kmeans') {
        if (r.phase === 'seed' && r.probs) {
          const meth = st.p.init === 'random' ? 'random' : 'plusplus', d2 = r.C.length ? Math.min(...r.C.map(c => M.dist2(x, c))) : NaN, tot = r.C.length ? X.reduce((s, y) => s + Math.min(...r.C.map(c => M.dist2(y, c))), 0) : NaN;
          out.body = head(`seeding. The chance that this point becomes center ${r.C.length + 1}:`);
          out.tex = meth === 'random' || !r.C.length ? `P(\\mathbf x_{${i}})=${r.C.length ? '\\frac{1}{\\#\\text{unchosen}}' : '\\frac1n'}=${T.n(r.probs[i], 4)}` : `P(\\mathbf x_{${i}})=\\frac{D(\\mathbf x_{${i}})^2}{\\sum_j D(\\mathbf x_j)^2}=\\frac{${T.n(d2, 4)}}{${T.n(tot, 3)}}=${T.n(r.probs[i], 4)}`;
          out.rows = r.C.map((c, j) => [dotc(j, C), `‖x − μ‖² = ${F(M.dist2(x, c), 4)}`]);
          out.foot = 'Far points get large halos: they are likely to be picked, which spreads the seeds out. Random seeding ignores distance.';
          return out;
        }
        if (!r.C.length) { out.body = head('no centers yet. Place them with "Place centers" or press Step.'); return out; }
        const d = r.C.map(c => M.dist2(x, c)), b = M.argmax(d.map(v => -v));
        out.body = head(l >= 0 ? `in cluster ${dotc(l, C)}.` : 'not assigned yet.') + (l >= 0 && l !== b ? `<p>The centers moved in the last update; now ${dotc(b, C)} is nearest, so the next assign step moves this point there.</p>` : '<p>It joins the center with the smallest squared distance (solid line on the plane).</p>');
        out.tex = `c(${i})=\\arg\\min_c\\lVert\\mathbf x_{${i}}-\\boldsymbol\\mu_c\\rVert^2=\\arg\\min\\{${d.map(v => T.n(v, 3)).join(',\\ ')}\\}=${b + 1}`;
        out.rows = d.map((v, j) => [dotc(j, C) + ` μ = (${F(r.C[j][0], 2)}, ${F(r.C[j][1], 2)})`, (j === b ? '<b>' : '') + F(v, 4) + (j === b ? ' ← nearest</b>' : '')]);
        out.mini = (ctx, w, h) => { const mx = Math.max(...d) || 1, bw = (w - 20) / d.length; d.forEach((v, j) => { const hh = (h - 30) * v / mx; ctx.fillStyle = cc(j, C); ctx.globalAlpha = j === b ? 1 : 0.5; ctx.fillRect(10 + j * bw + 2, h - 14 - hh, bw - 4, hh); }); ctx.globalAlpha = 1; PG.text(ctx, 'squared distance to each center (shortest wins)', 10, 9, { C, size: 10.5, color: C.ink2 }); };
      } else if (r.key === 'gmm') {
        if (!r.R || !r.GE) { out.body = head(r.G ? 'no responsibilities yet: press E-step.' : 'no mixture yet: place the means or press Step.'); return out; }
        const G = r.GE, nums = G.pi.map((p, k) => p * Math.exp(A.logN(x, G.mu[k], G.S[k]))), den = nums.reduce((a, b) => a + b, 0), g = r.R[i], k = M.argmax(g);
        out.body = head(`mostly ${dotc(k, C)} (γ = ${F(g[k], 3)}). Its color mixes the component colors in these proportions.`) + (r.phase === 'E' && r.iter > 0 ? '<p>These numbers use the parameters of the last E-step; the M-step has since moved the ellipses, and the next E-step will update them.</p>' : '');
        out.tex = [`\\gamma_{${i},${k + 1}}=\\frac{\\pi_{${k + 1}}\\,\\mathcal N(\\mathbf x\\mid\\boldsymbol\\mu_{${k + 1}},\\Sigma_{${k + 1}})}{\\sum_j\\pi_j\\,\\mathcal N(\\mathbf x\\mid\\boldsymbol\\mu_j,\\Sigma_j)}=\\frac{${T.n(G.pi[k], 3)}\\times ${T.n(nums[k] / G.pi[k], 3)}}{${T.n(den, 4)}}=${T.n(g[k], 4)}`, `\\log p(\\mathbf x_{${i}})=\\log ${T.n(den, 4)}=${T.n(Math.log(den), 3)}`];
        out.rows = [['component', 'π · N(x) → γ']].concat(G.pi.map((p, j) => [dotc(j, C), `${F(p, 3)} · ${F(nums[j] / p, 3)} = ${F(nums[j], 4)} → <span class="cu-bar" style="--c:${cc(j, C)};width:${(g[j] * 4).toFixed(2)}em"></span>${F(g[j], 3)}`]));
        out.mini = (ctx, w, h) => { let x0 = 10; g.forEach((q, j) => { ctx.fillStyle = cc(j, C); ctx.fillRect(x0, h / 2 - 12, (w - 20) * q, 24); x0 += (w - 20) * q; }); PG.text(ctx, 'responsibilities γ (they add up to 1)', 10, 12, { C, size: 10.5, color: C.ink2 }); };
      } else if (r.key === 'dbscan') {
        const res = r.res, cnt = res.nb[i].length, role = res.role[i], done = METH.dbscan.done(r), t = res.trace.findIndex(e => e.i === i);
        const roleTx = role === 'core' ? `<b>core</b>: ${cnt} ≥ minPts = ${st.p.mp}` : role === 'border' ? `<b>border</b>: ${cnt} < ${st.p.mp}, but it is within ε of core point #${res.trace[t].from}` : `<b>noise</b>: ${cnt} < ${st.p.mp} and no core point lies within ε`;
        out.body = head(!done && (t < 0 || t >= r.shown) ? (role === 'noise' ? 'not reached (it will stay noise).' : `not reached yet; it will join cluster ${res.labels[i] + 1} at step ${t + 1}.`) : `${roleTx}.`) + '<p>The dashed circle on the plane has radius ε. Points are counted inside it, the point itself included.</p>';
        out.tex = [`|N_\\varepsilon(\\mathbf x_{${i}})|=\\#\\{j:\\lVert\\mathbf x_j-\\mathbf x_{${i}}\\rVert\\le ${T.n(st.p.eps, 3)}\\}=${cnt}`, `\\text{${st.p.mp}-distance}=${T.n(r.kd[i], 3)}\\ ${r.kd[i] <= st.p.eps ? '\\le' : '>'}\\ \\varepsilon\\ \\Rightarrow\\ ${role === 'core' ? '\\text{core}' : '\\text{not core}'}`];
        out.rows = [['role', role], ['cluster', res.labels[i] >= 0 ? dotc(res.labels[i], C) : 'none (noise)'], ['joined at step', t >= 0 ? String(t + 1) + (res.trace[t].from >= 0 ? ` (reached from #${res.trace[t].from})` : ' (seed of its cluster)') : '–']];
        out.foot = 'Rule: core if at least minPts points lie within ε; border if not core but within ε of a core point; noise otherwise. A border point near two clusters joins the one that reaches it first.';
      } else if (r.key === 'agglo') {
        const n = X.length, mg = A.mergeOf(r.L, i, r.cut), Z = r.L.Z, full = A.mergeOf(r.L, i, 1);
        out.body = head(mg.last < 0 ? `still alone at this cut${full.first >= 0 ? `; it joins at merge ${full.first + 1} (height ${F(Z[full.first][2], 3)})` : ''}.` : `in cluster ${dotc(l, C)}. It was absorbed at merge ${mg.first + 1} (height ${F(Z[mg.first][2], 3)}); its cluster was last grown at merge ${mg.last + 1}:`);
        if (mg.last >= 0) { const mc = mergeCard(r, mg.last, C, true); out.body += mc.body; out.tex = mc.tex; out.rows = mc.rows; out.foot = mc.foot; }
        out.rows = (out.rows || []).concat([['merges done', `${n - r.cut} of ${n - 1}`]]);
      } else if (r.key === 'meanshift') {
        const z = posMS(r, i), s = A.msShift(z, X, st.p.bw), dz = [s.m[0] - z[0], s.m[1] - z[1]], top = s.w.map((w, j) => [w, j]).sort((a, b) => b[0] - a[0]).slice(0, 5);
        const done = METH.meanshift.done(r);
        out.body = head(done ? `reached mode ${dotc(r.res.labels[i], C)} (${r.res.modes[r.res.labels[i]].count} points end there).` : `at iteration ${r.t}, still climbing.`) + '<p>The next move goes to the kernel-weighted mean of all data points around its current position z (purple arrow; dashed circles at h and 2h).</p>';
        out.tex = [`m(\\mathbf z)=\\frac{\\sum_j w_j\\mathbf x_j}{\\sum_j w_j}=\\frac{1}{${T.n(s.sw, 3)}}\\sum_j w_j\\mathbf x_j=${xT(s.m)}`, `m(\\mathbf z)-\\mathbf z=${xT(dz)},\\quad \\lVert\\cdot\\rVert=${T.n(Math.hypot(dz[0], dz[1]), 5)}`];
        out.rows = [['started at x', `(${F(x[0], 3)}, ${F(x[1], 3)})`], ['now at z', `(${F(z[0], 3)}, ${F(z[1], 3)})`], ['density estimate at z', F(A.kde(z, X, st.p.bw), 3)]].concat(top.map(([w, j]) => [`weight of #${j}`, `${F(w, 3)} (${F(100 * w / s.sw, 1)}%)`]));
      } else if (r.key === 'spectral') {
        const e = r.emb, u = e.U[i], y = e.Y[i];
        if (!u) { out.body = head('not in the embedding yet.'); return out; }
        const w = X.map((p, j) => (j === i ? 0 : Math.exp(-st.p.g * M.dist2(x, p)))), top = X.map((_, j) => j).sort((a, b) => w[b] - w[a]).slice(0, 4);
        out.body = head(l >= 0 ? `in cluster ${dotc(l, C)}, decided by k-means on its embedded row y (ringed in the view below).` : 'not assigned yet.') + '<p>Purple lines on the plane go to its strongest affinities: those edges hold its group together.</p>';
        out.tex = [`d_{${i}}=\\sum_j W_{${i}j}=${T.n(e.deg[i], 3)}`, `\\mathbf u_{${i}}=${T.row(u, 3)},\\quad \\mathbf y_{${i}}=\\frac{\\mathbf u_{${i}}}{\\lVert\\mathbf u_{${i}}\\rVert}=${T.row(y, 3)}`];
        out.rows = top.map(j => [`W to #${j}`, `exp(−${F(st.p.g, 0)} × ${F(M.dist2(x, X[j]), 4)}) = ${F(w[j], 4)}`]);
        if (r.km.D && r.km.D[i]) out.rows.push(['‖y − center‖² in the embedding', r.km.D[i].map(v => F(v, 3)).join(', ')]);
      }
      out.rows = (out.rows || []).concat(silRow(slot, i));
      return out;
    }
    function mergeCard(r, s, C, inPoint) {
      const n = X.length, z = r.L.Z[s], A1 = r.L.members[z[0]], B1 = r.L.members[z[1]], link = st.p.link, d = A.linkDist(X, A1, B1, link), na = A1.length, nb = B1.length;
      let tex;
      if (link === 'single') tex = `d(A,B)=\\min_{a\\in A,\\,b\\in B}\\lVert a-b\\rVert=\\lVert\\mathbf x_{${d.pair[0]}}-\\mathbf x_{${d.pair[1]}}\\rVert=${T.n(d.d, 4)}`;
      else if (link === 'complete') tex = `d(A,B)=\\max_{a\\in A,\\,b\\in B}\\lVert a-b\\rVert=\\lVert\\mathbf x_{${d.pair[0]}}-\\mathbf x_{${d.pair[1]}}\\rVert=${T.n(d.d, 4)}`;
      else if (link === 'average') tex = `d(A,B)=\\frac{1}{|A||B|}\\sum_{a,b}\\lVert a-b\\rVert=\\frac{${T.n(d.sum, 3)}}{${na}\\times ${nb}}=${T.n(d.d, 4)}`;
      else tex = `d(A,B)=\\sqrt{\\frac{2|A||B|}{|A|+|B|}}\\,\\lVert\\boldsymbol\\mu_A-\\boldsymbol\\mu_B\\rVert=\\sqrt{\\frac{2\\cdot ${na}\\cdot ${nb}}{${na + nb}}}\\times ${T.n(Math.sqrt(M.dist2(d.ca, d.cb)), 4)}=${T.n(d.d, 4)}`;
      const body = `<p>Merge ${s + 1} of ${n - 1} joined a cluster of ${na} with a cluster of ${nb} at height ${F(z[2], 4)}: no other pair of clusters was closer at that moment.${inPoint ? '' : ' The members are ringed on the plane.'}</p>`;
      return { body, tex: [tex], rows: [['|A|, |B|', `${na}, ${nb}`], ['height in the tree', F(z[2], 4)], ['recomputed from the definition', F(d.d, 4)]], foot: 'The tree stores heights updated with the Lance–Williams formula; the same number recomputed straight from the definition is shown for comparison.' };
    }
    function explainCenter(sel, C) {
      const r = R[sel.slot]; if (!r) return null;
      const j = sel.c, m = centersOf(r)[j]; if (!m) return null;
      if (r.key === 'kmeans') {
        const l = labs[sel.slot], mem = X.map((_, i) => i).filter(i => l[i] === j), mean = mem.length ? M.meanVec(mem.map(i => X[i])) : null, ss = mem.reduce((s, i) => s + M.dist2(X[i], m), 0);
        return { kicker: `${st.view === 'two' ? sel.slot + ' · ' : ''}k-means center ${j + 1}`, title: `${mem.length} points in this cluster`, color: cc(j, C),
          body: `<p>The update half-step moves a center to the mean of its points. ${mean && M.dist2(mean, m) > 1e-12 ? 'This center is not at that mean yet: the next update moves it there.' : 'It already sits at that mean.'} Drag it to see the cells change.</p>`,
          tex: [`\\boldsymbol\\mu_{${j + 1}}=${xT(m)}`].concat(mean ? [`\\frac{1}{n_{${j + 1}}}\\sum_{i\\in ${j + 1}}\\mathbf x_i=\\frac{1}{${mem.length}}\\sum\\mathbf x_i=${xT(mean)}`] : []),
          rows: [['points n_c', String(mem.length)], ['sum of squared distances', F(ss, 4)]] };
      }
      if (r.key === 'gmm') {
        if (!r.G) return { kicker: 'Mean placed', title: `Mean ${j + 1}`, body: '<p>Place all K means to start EM.</p>' };
        const G = r.G, S = G.S[j], ax = A.axes2(S);
        return { kicker: `${st.view === 'two' ? sel.slot + ' · ' : ''}Gaussian component ${j + 1}`, title: `Weight π = ${F(G.pi[j], 3)}`, color: cc(j, C),
          body: '<p>The solid ellipse is one standard deviation, the dashed one two. The M-step sets these numbers from the responsibilities; drag the mean to move it and recompute the responsibilities.</p>',
          tex: [`\\pi_{${j + 1}}=\\frac{N_{${j + 1}}}{n}=${T.n(G.pi[j], 4)},\\qquad \\boldsymbol\\mu_{${j + 1}}=${xT(G.mu[j])}`, `\\Sigma_{${j + 1}}=${T.mat(S, 4)}`],
          rows: [['soft count N_k', G.Nk ? F(G.Nk[j], 2) : F(G.pi[j] * X.length, 2)], ['std. deviations (long, short)', `${F(ax.sd[0], 3)}, ${F(ax.sd[1], 3)}`], ['angle of the long axis', F(ax.angle, 1) + '°'], ['covariance floor', st.p.reg.toExponential(0)]] };
      }
      return null;
    }
    // where a point is in the table's own columns (Your data)
    function tableFoot(i) {
      if (!EXT || !X[i]) return '';
      const ax = EXT.built.axes, u = j => +PGA.data.unscale(ax[j], X[i][j]).toPrecision(4);
      return `<b>In the table${SRC[i] >= 0 ? `, data row ${SRC[i] + 1}` : ' (a point you added or moved)'}:</b> ${esc(ax[0].name)} = ${u(0)}, ${esc(ax[1].name)} = ${u(1)}${Yt[i] != null ? `, group “${esc(grpName(Yt[i]))}”` : ''}. The math uses the rescaled x₁, x₂.`;
    }
    function pointCard(i) {
      const C = PG.col(), x = X[i]; if (!x) return null;
      const ss = slots().filter(s => R[s]);
      const kicker = `Point #${i} at (${F(x[0], 2)}, ${F(x[1], 2)})${Yt[i] != null ? ` · true group ${EXT ? '“' + esc(grpName(Yt[i])) + '”' : Yt[i] + 1}` : ''}`;
      const parts = ss.map(s => explainPoint(s, i, C));
      if (parts.length === 1) return Object.assign({ kicker, title: lab('A', i) >= 0 ? `Cluster ${lab('A', i) + 1}` : 'No cluster', color: cc(lab('A', i), C) }, parts[0], EXT ? { foot: tableFoot(i) } : {});
      const html = parts.map((p, q) => `<div class="${q ? 'cu-two' : ''}">${p.body || ''}${(Array.isArray(p.tex) ? p.tex : p.tex ? [p.tex] : []).map(t => `<div class="pg-ieq">$$${t}$$</div>`).join('')}${p.rows && p.rows.length ? `<table class="pg-irows">${p.rows.map(rw => `<tr><th>${rw[0]}</th><td>${rw[1]}</td></tr>`).join('')}</table>` : ''}</div>`).join('');
      const cn = l => (l >= 0 ? `cluster ${l + 1}` : 'no cluster');
      return { kicker, title: `A: ${cn(lab('A', i))} · B: ${cn(lab('B', i))}`, body: html, color: C.purple, foot: tableFoot(i) };
    }
    const HIDDEN_CARD = { kicker: 'Guess first', title: 'Make your guess', body: '<p>The Inspector opens after you answer: the clusters, the scores and the reasoning are hidden until then. Read the question in the panel next to the plane.</p>' };
    const insp = PG.inspector(L.insp, {
      same: (a, b) => a && b && a.kind === b.kind && a.id === b.id,
      idle: () => {
        const r = R.A; if (!r) return null;
        if (st.mx !== 'classic') return mixIdle();
        const c = IDLE[r.key](); c.kicker = NAME[r.key]; c.title = 'How it works';
        c.foot = `<b>Now:</b> ${METH[r.key].status(r)}. Click a point${r.key === 'kmeans' || r.key === 'gmm' ? ' or a center' : ''}${r.key === 'agglo' ? ' or a merge in the dendrogram' : ''} to see the numbers behind it. Drag points to move them.`;
        return c;
      },
      explain: sel => {
        const C = PG.col();
        if (hidden()) return HIDDEN_CARD;
        if (sel.kind === 'box') return boxCard(sel.id) || mixIdle();
        if (sel.kind === 'cen') return explainCenter(sel, C);
        if (sel.kind === 'node') {
          const r = R.A; if (!r || r.key !== 'agglo' || !r.L.members[sel.id] || sel.id < X.length) return null;
          const s = sel.id - X.length; if (!r.L.Z[s]) return null;
          const c = mergeCard(r, s, C, false), done = s < X.length - r.cut;
          return Object.assign(c, { kicker: `Dendrogram node · merge ${s + 1}`, title: `${r.L.Z[s][3]} points, height ${F(r.L.Z[s][2], 3)}`, color: C.purple, body: c.body + `<p>${done ? 'This merge is below the cut, so it is done in the current clustering.' : 'This merge is above the cut, so its two parts are still separate clusters.'}</p>` });
        }
        if (sel.kind !== 'pt' || !X[sel.id]) return null;
        return pointCard(sel.id);
      },
      onPin: () => { drawAll(); if (st.mx !== 'classic') renderMix(); }
    });

    /* ---------- modes: switching, Guess first, Storyteller ---------- */
    function hidden() { return st.mx === 'guess' && st.guess == null && !!gq && !gq.none; }
    function setMode(v) {
      stopStory(); runner.stop();
      const was = st.mx;
      if (v !== 'classic' && was === 'classic') st.view0 = st.view;
      st.mx = v; modeBar.set(v); grow.stick(v === 'classic');
      st.view = v === 'showdown' ? 'two' : v === 'classic' ? st.view0 || 'one' : 'one';
      segView.set(st.view, true);
      if (v === 'showdown' && st.B === st.A) st.B = st.A === 'dbscan' ? 'kmeans' : 'dbscan';
      st.guess = null; gq = null; insp.pin(null); insp.hover(null);
      if (st.view === 'two') newRun('B');
      const r = R.A;
      if (r && v === 'story') METH[r.key].reset(r);   // the story starts at the beginning
      else if (r && v !== 'classic') finish(r);
      buildStage(); syncRail(); after();
    }
    const focusPt = () => (st.mx === 'guess' ? (gq && X[gq.i] ? gq.i : -1) : X[st.q] ? st.q : -1);
    // the Detective starts with the point that fits its cluster worst (lowest silhouette)
    function defaultQ() { const s = mets.A && mets.A.sil && mets.A.sil.s; let b = -1; if (s) s.forEach((v, i) => { if (isFinite(v) && (b < 0 || v < s[b])) b = i; }); return b >= 0 ? b : X.length ? 0 : -1; }

    // Guess first: a new question whenever the data, the method or a setting changes
    const gStamp = () => [ver, st.A, JSON.stringify(st.p), R.A ? R.A.reseed : 0, X.length].join('|');
    function prepGuess(stamp) {
      const r = R.A;
      if (r.key === 'kmeans' || r.key === 'gmm') METH[r.key].reset(r);   // run from the starting centers the question shows
      finish(r); newQuestion(stamp);
    }
    function newQuestion(stamp) {
      const r = R.A, l = METH[r.key].labels(r) || [], n = X.length, rnd = M.rng(st.seed * 977 + (++st.qn) * 7919 + ORDER.indexOf(r.key) * 31);
      const pick = a => a[Math.floor(rnd() * a.length)], all = X.map((_, i) => i);
      gq = { stamp, key: r.key }; st.guess = null;
      if (n < 3 || l.length !== n) { gq.none = 'Add a few points first (choose a dataset, or Paint).'; return; }
      if (r.key === 'kmeans' || r.key === 'gmm') {
        const C0 = r.key === 'kmeans' ? r.C0 : r.mu0;
        if (!C0 || C0.length < 2) { gq.none = 'This question needs at least two clusters: raise k.'; return; }
        // half the time, a point that ends up away from the starting center nearest to it
        const near = X.map(x => A.kmWhy(x, C0).best), sw = all.filter(i => near[i] !== l[i]);
        Object.assign(gq, { kind: 'center', C0: C0.map(c => c.slice()), i: pick(sw.length && rnd() < 0.5 ? sw : all), opts: C0.map((_, c) => [String(c), `${r.key === 'kmeans' ? 'Center' : 'Mean'} ${c + 1}`, PAL[c % 8]]) });
        gq.ans = String(l[gq.i]); gq.near = near[gq.i];
        gq.q = r.key === 'kmeans' ? 'k-means starts from the numbered centers. When it has converged, which center\'s cluster will the ringed point ? be in?' : 'The Gaussian mixture starts from the numbered means. When EM has converged, which component will take the largest share (responsibility) of the ringed point ?';
      } else if (r.key === 'dbscan') {
        const ro = pick(['core', 'border', 'noise'].filter(v => r.res.role.includes(v)));
        Object.assign(gq, { kind: 'role', i: pick(all.filter(i => r.res.role[i] === ro)), ans: ro, opts: [['core', 'Core', 'blue'], ['border', 'Border', 'teal'], ['noise', 'Noise', 'slate']] });
        gq.q = `The dashed circle around the ringed point ? has radius ε = ${st.p.eps.toFixed(3)}, and minPts = ${st.p.mp} (the point itself counts). Will DBSCAN make it a core point, a border point or noise?`;
      } else if (r.key === 'meanshift') {
        Object.assign(gq, { kind: 'count', i: -1, ans: String(Math.min(8, r.res.modes.length)), opts: [1, 2, 3, 4, 5, 6, 7, 8].map(v => [String(v), v === 8 ? '8 or more' : String(v), 'blue']) });
        gq.q = `Mean shift with bandwidth h = ${st.p.bw.toFixed(2)} (the dashed circle in the corner): how many clusters (modes) will it find?`;
      } else {
        // a point near a border (low silhouette) and one of its ten nearest neighbors: same cluster or not?
        const s = A.silhouette(X, l).s, ok = all.filter(i => l[i] >= 0);
        if (ok.length < 2) { gq.none = 'No point is in a cluster yet.'; return; }
        const low = s ? ok.filter(i => isFinite(s[i])).sort((a, b) => s[a] - s[b]).slice(0, Math.max(3, Math.ceil(ok.length / 4))) : ok;
        const i = pick(low.length ? low : ok), nb = ok.filter(j => j !== i).sort((a, b) => M.dist2(X[i], X[a]) - M.dist2(X[i], X[b])).slice(0, 10), j = pick(nb);
        Object.assign(gq, { kind: 'pair', i, j, ans: l[i] === l[j] ? 'yes' : 'no', opts: [['yes', 'Same cluster', 'green'], ['no', 'Different clusters', 'rose']] });
        gq.q = `${NAME[r.key]}${r.key === 'agglo' ? ` (${LINK[st.p.link]} linkage)` : ''}, k = ${kEff()}: will the ringed points P and Q end up in the same cluster?`;
      }
    }
    function answerText() {
      const r = R.A, l = labs.A;
      if (gq.kind === 'center') return `The point ends in the cluster of ${r.key === 'kmeans' ? 'center' : 'mean'} ${+gq.ans + 1}${gq.near !== +gq.ans ? `, although it started nearest to ${gq.near + 1}: the ${r.key === 'kmeans' ? 'centers' : 'means'} moved (dashed lines)` : ''}.`;
      if (gq.kind === 'role') { const w = A.dbWhy(r.res, gq.i); return `It is ${gq.ans === 'core' ? 'a core point' : gq.ans === 'border' ? 'a border point' : 'noise'}: ${w.count} point${w.count === 1 ? '' : 's'} within ε ${w.core ? '≥' : '&lt;'} minPts = ${st.p.mp}${w.core ? '' : `, and ${w.coreNb ? `${w.coreNb} core point${w.coreNb === 1 ? '' : 's'}` : 'no core point'} within ε`}.`; }
      if (gq.kind === 'count') return `Mean shift found ${r.res.modes.length} mode${r.res.modes.length === 1 ? '' : 's'}.`;
      return `P is in cluster ${l[gq.i] + 1} and Q in cluster ${l[gq.j] + 1}: ${gq.ans === 'yes' ? 'the same' : 'different'} cluster${gq.ans === 'yes' ? '' : 's'}.`;
    }

    // Storyteller: every step is kept as a snapshot of the run, so ‹ Step and Step › replay exactly
    const snap = r => { const o = {}; for (const k of Object.keys(r)) { const v = r[k]; o[k] = k === 'km' && v ? snap(v) : Array.isArray(v) ? v.slice() : v; } return o; };
    const restore = (r, o) => { for (const k of Object.keys(r)) if (!(k in o)) delete r[k]; for (const k of Object.keys(o)) { const v = o[k]; if (k === 'km' && v) restore(r.km, v); else r[k] = Array.isArray(v) ? v.slice() : v; } };
    function stopStory() { clearInterval(story.T); story.T = 0; }
    function storyClear() { stopStory(); story.hist = []; story.pos = 0; }
    function storyInit() { if (!story.hist.length && R.A) { story.hist = [snap(R.A)]; story.pos = 0; } }
    function storyRun(fn) { story.busy = true; try { fn(); after(); } finally { story.busy = false; } }
    function storyFwd() {
      const r = R.A; if (!r) return false;
      storyInit();
      if (story.pos < story.hist.length - 1) { story.pos++; storyRun(() => restore(r, story.hist[story.pos])); return true; }
      if (doneOf(r)) return false;
      storyRun(() => { METH[r.key].step(r); story.hist.push(snap(r)); story.pos = story.hist.length - 1; });
      return !doneOf(r);
    }
    function storyBack() { storyInit(); if (story.pos > 0) { story.pos--; storyRun(() => restore(R.A, story.hist[story.pos])); } }
    function storyAct(a) {
      const r = R.A; if (!r) return;
      if (a === 'play') {
        if (story.T) { stopStory(); renderMix(); return; }
        if (doneOf(r) && story.pos >= story.hist.length - 1) storyAct('reset');
        if (PG.reduced()) { for (let t = 0; t < 5000 && storyFwd(); t++); renderMix(); return; }   // reduced motion: straight to the end
        story.T = setInterval(() => {
          if (!diag || !diag.isConnected || !cvs[0] || !cvs[0].c.visible()) { stopStory(); renderMix(); return; }
          if (!storyFwd()) { stopStory(); renderMix(); }
        }, 900);
        if (!storyFwd()) stopStory();
        renderMix(); return;
      }
      stopStory();
      if (a === 'fwd') storyFwd();
      else if (a === 'back') storyBack();
      else if (a === 'reset') storyRun(() => { METH[r.key].reset(r); story.hist = [snap(r)]; story.pos = 0; });
      renderMix();
    }
    // the stage a run is at, read from its state (so the rail's half-step buttons keep the story in sync too)
    function stageOf(r) {
      if (!X.length) return 'start';
      if (r.key === 'kmeans') return r.phase === 'done' ? 'stop' : r.hist.length ? (r.histKind[r.histKind.length - 1] ? 'update' : 'assign') : r.C.length ? 'seed' : 'start';
      if (r.key === 'gmm') return r.phase === 'done' ? 'stop' : !r.G ? 'start' : r.mSince ? 'M' : r.hist.length ? 'E' : 'init';
      if (r.key === 'dbscan') return METH.dbscan.done(r) ? 'stop' : r.shown === 0 ? 'start' : r.res.trace[r.shown - 1].from < 0 ? 'seed' : 'grow';
      if (r.key === 'agglo') return r.cut <= Math.min(X.length, kEff()) ? 'stop' : r.cut >= X.length ? 'start' : 'merge';
      if (r.key === 'meanshift') return METH.meanshift.done(r) ? 'stop' : r.t === 0 ? 'start' : 'move';
      return r.km.phase === 'done' ? 'stop' : r.km.hist.length ? (r.km.histKind[r.km.histKind.length - 1] ? 'update' : 'assign') : 'embed';
    }

    /* ---------- the panel of a mode ---------- */
    const selBox = () => { const p = insp.pinned; return p && p.kind === 'box' ? p.id : null; };
    const dhead = (t, extra) => `<p class="pg-dh">${t}${extra ? ` <span>· ${extra}</span>` : ''}</p>`;
    const fmtXY = x => `(${F(x[0], 2)}, ${F(x[1], 2)})`;
    const sbar = (x, y, w, h, c, op) => `<rect x="${x.toFixed(1)}" y="${y}" width="${Math.max(0, w).toFixed(1)}" height="${h}" rx="2" style="fill:var(--p-${c});opacity:${op == null ? 0.85 : op}"/>`;
    // a bar split into parts that add up to a total: parts [[value, palette name, label]]; the 8 largest are drawn, the rest together
    function stack(D, y, parts, total, cap) {
      let ps = parts.filter(p => p[0] > 0);
      if (ps.length > 8) { const s = ps.slice().sort((a, b) => b[0] - a[0]), rest = s.slice(7); ps = s.slice(0, 7).concat([[rest.reduce((a, p) => a + p[0], 0), 'slate', `${rest.length} more`]]); }
      let x = 6, h = '';
      const W = 628, tot = total > 0 ? total : 1;
      ps.forEach(p => { const w = W * p[0] / tot; h += sbar(x, y, w - 1, 18, p[1], 0.8); if (w > 46) h += `<text class="cu-bt" x="${(x + w / 2).toFixed(1)}" y="${y + 13}" text-anchor="middle">${p[2]}</text>`; x += w; });
      return h + D.lab(6, y + 34, cap, 's', 'start');
    }
    function renderMix() {
      if (!diag || st.mx === 'classic') return;
      let h = `<p class="cu-hint">${MODES.find(m => m[0] === st.mx)[2]}</p>`;
      if (R.A) h += st.mx === 'detective' ? detectivePanel() : st.mx === 'story' ? storyPanel() : st.mx === 'showdown' ? showdownPanel() : guessPanel();
      diag.innerHTML = h;
    }
    function wireDiag(el) {
      el.addEventListener('click', e => {
        const a = e.target.closest('[data-act]'), g = e.target.closest('[data-guess]');
        if (g && el.contains(g) && gq && st.guess == null) { st.guess = g.dataset.guess; st.score[1]++; if (st.guess === gq.ans) st.score[0]++; insp.pin(null); after(); return; }
        if (a && el.contains(a)) { if (a.dataset.act === 'next') { gq = null; insp.pin(null); after(); } else storyAct(a.dataset.act); }
      });
    }
    function boxClick(id) { if (hidden()) return; insp.toggle({ kind: 'box', id }); renderMix(); drawAll(); }

    /* ----- Detective: why point i is where it is ----- */
    function detectivePanel() {
      const r = R.A, i = focusPt();
      if (i < 0) return `<p class="cu-empty">${X.length ? 'Click a point on the plane to explain it.' : 'No points yet: choose a dataset, or Paint some.'}</p>`;
      const l = lab('A', i);
      return dhead(`Why point <b>#${i}</b> is ${l >= 0 ? `in cluster ${l + 1}` : r.key === 'dbscan' ? 'noise' : 'not in a cluster yet'} · <b>${NAME[r.key]}</b>`, 'click any box') + detDiagram(r, i)
        + '<div class="cu-sep"></div>' + dhead('Does it fit its cluster? · the silhouette') + silDiagram(i);
    }
    function detDiagram(r, i) {
      const D = PG.dg({ sel: selBox() });
      return r.key === 'kmeans' ? detKm(r, i, D) : r.key === 'gmm' ? detGmm(r, i, D) : r.key === 'dbscan' ? detDb(r, i, D) : r.key === 'agglo' ? detAg(r, i, D) : r.key === 'meanshift' ? detMs(r, i, D) : detSp(r, i, D);
    }
    const sizeOf = c => labs.A.filter(v => v === c).length;
    function detKm(r, i, D) {
      const k = kEff(), w = r.C.length ? A.kmWhy(X[i], r.C) : null, l = lab('A', i), top = 32, rh = 25, body = Math.max(k * rh, 100), mid = top + body / 2, H = top + body + 26;
      let h = D.lab(58, 18, 'the point', 'h') + D.lab(286, 18, 'squared distance to each center', 'h') + D.lab(595, 18, 'verdict', 'h');
      h += D.node('d:x', 6, mid - 24, 100, 48, 'slate', `point #${i}`, fmtXY(X[i]));
      const dm = w ? Math.max(...w.d2) || 1 : 1;
      for (let c = 0; c < k; c++) {
        const y = top + c * rh, has = w && c < r.C.length, best = has && c === w.best;
        h += D.edge(106, mid, 126, y + 11, best) + D.node('d:c' + c, 126, y, 124, 22, PAL[c % 8], has ? `μ${c + 1}: d² = ${F(w.d2[c], 3)}` : `center ${c + 1}: none yet`, null, best ? 'lit' : '');
        if (has) h += sbar(256, y + 4, 186 * w.d2[c] / dm, 14, PAL[c % 8], best ? 0.95 : 0.4);
        h += D.edge(446, y + 11, 470, mid, best);
      }
      h += D.node('d:arg', 470, mid - 24, 74, 48, 'purple', 'argmin', w && w.second >= 0 ? `margin ${F(w.margin, 3)}` : '');
      h += D.edge(544, mid, 556, mid, true) + D.node('d:out', 556, mid - 24, 78, 48, l >= 0 ? PAL[l % 8] : 'slate', l >= 0 ? `cluster ${l + 1}` : 'none yet', l >= 0 ? `${sizeOf(l)} points` : '');
      return D.svg(H, h + D.lab(320, H - 6, 'bar length: squared distance to the center; the shortest bar wins (the margin is the gap to the runner-up)', 's'), 'Distances from the point to every center');
    }
    function detGmm(r, i, D) {
      const K = kEff(), G = r.GE, w = G && r.R ? A.gmmWhy(X[i], G) : null, kk = w ? M.argmax(w.gamma) : -1, top = 32, rh = 25, body = Math.max(K * rh, 100), mid = top + body / 2, H = top + body + 72;
      let h = D.lab(58, 18, 'the point', 'h') + D.lab(286, 18, 'weight × density, and its share γ', 'h') + D.lab(595, 18, 'verdict', 'h');
      h += D.node('d:x', 6, mid - 24, 100, 48, 'slate', `point #${i}`, fmtXY(X[i]));
      for (let c = 0; c < K; c++) {
        const y = top + c * rh, has = w && c < w.parts.length, best = has && c === kk;
        h += D.edge(106, mid, 126, y + 11, best) + D.node('d:c' + c, 126, y, 124, 22, PAL[c % 8], has ? `π${c + 1}·N${c + 1} = ${F(w.parts[c], 3)}` : `component ${c + 1}`, null, best ? 'lit' : '');
        if (has) h += sbar(256, y + 4, 186 * w.gamma[c], 14, PAL[c % 8], best ? 0.95 : 0.45);
        h += D.edge(446, y + 11, 470, mid, best);
      }
      h += D.node('d:sum', 470, mid - 24, 74, 48, 'purple', 'Σ = p(x)', w ? F(w.p, 3) : 'E-step first');
      h += D.edge(544, mid, 556, mid, true) + D.node('d:out', 556, mid - 24, 78, 48, kk >= 0 ? PAL[kk % 8] : 'slate', kk >= 0 ? `mostly ${kk + 1}` : 'none yet', kk >= 0 ? `γ = ${F(w.gamma[kk], 3)}` : '');
      h += D.lab(320, top + body + 14, 'bar length: γ = (π·N) / p(x), the share of the point each component takes', 's');
      h += w ? stack(D, top + body + 24, w.gamma.map((g, c) => [g, PAL[c % 8], `${c + 1}: ${F(g, 2)}`]), 1, 'the responsibilities γ add up to 1, because the parts π·N add up to p(x)') : '';
      return D.svg(H, h, 'Responsibilities of every component for the point');
    }
    function detDb(r, i, D) {
      const w = A.dbWhy(r.res, i), mp = st.p.mp, reach = !w.core && w.coreNb > 0, l = r.res.labels[i], H = 214;
      let h = D.node('d:x', 6, 40, 92, 48, 'slate', `point #${i}`, fmtXY(X[i])) + D.edge(98, 64, 114, 64, true);
      h += D.node('d:nb', 114, 40, 118, 48, 'teal', `|N_ε| = ${w.count}`, `within ε = ${F(st.p.eps, 3)}`) + D.edge(232, 64, 248, 64, true);
      h += D.node('d:core', 248, 40, 118, 48, 'blue', `${w.count} ≥ ${mp} ?`, w.core ? 'yes: core' : 'no: not core') + D.lab(408, 56, 'yes', 's');
      h += D.edge(366, 64, 516, 64, w.core) + D.edge(307, 88, 380, 128, !w.core) + D.lab(330, 124, 'no', 's');
      h += D.node('d:reach', 380, 104, 126, 48, 'purple', 'a core point in ε?', w.core ? 'not needed' : w.coreNb ? `yes: ${w.coreNb} of them` : 'no: none') + D.edge(506, 128, 575, 88, !w.core);
      h += D.node('d:out', 516, 40, 118, 48, w.role === 'noise' ? 'slate' : PAL[l % 8], w.role, l >= 0 ? `cluster ${l + 1}` : 'no cluster');
      h += D.lab(6, 176, `its ${w.count} ε-neighbors (itself included), by their own role:`, 's', 'start');
      h += stack(D, 182, [[w.by.core, 'blue', `core ${w.by.core}`], [w.by.border, 'teal', `border ${w.by.border}`], [w.by.noise, 'slate', `noise ${w.by.noise}`]], w.count, `core + border + noise = ${w.by.core} + ${w.by.border} + ${w.by.noise} = ${w.count} = |N_ε|`);
      return D.svg(H, h, 'The DBSCAN test for the point');
    }
    function detAg(r, i, D) {
      const mc = A.mergeChain(r.L, i, r.cut), ch = mc.chain, H = 236;
      const show = ch.length <= 4 ? ch.concat(new Array(4 - ch.length).fill(null)) : [ch[0], 'gap', ch[ch.length - 2], ch[ch.length - 1]];
      let h = D.lab(6, 18, 'the merges that grew its cluster, in order', 'h', 'start') + D.node('d:x', 6, 34, 70, 48, 'slate', `#${i}`, 'alone') + D.edge(76, 58, 84, 58, true);
      show.forEach((e, q) => {
        const x = 84 + q * 92;
        if (e === 'gap') h += D.node('d:gap', x, 34, 84, 48, 'slate', '…', `${ch.length - 3} more`);
        else if (e) h += D.node('d:m' + e.s, x, 34, 84, 48, 'teal', `merge ${e.s + 1}`, `h ${F(e.h, 3)} · +${e.other}`);
        else h += D.node('d:e' + q, x, 34, 84, 48, 'slate', 'no merge', '', 'dim');
        h += D.edge(x + 84, 58, x + 92, 58, !!e);
      });
      h += D.node('d:cut', 452, 34, 80, 48, 'purple', `cut: k = ${r.cut}`, `size ${mc.size}`) + D.edge(532, 58, 540, 58, false);
      h += D.node('d:next', 540, 34, 94, 48, 'orange', mc.next ? `next: ${mc.next.s + 1}` : 'no next merge', mc.next ? `h ${F(mc.next.h, 3)} · +${mc.next.other}` : '', mc.next ? '' : 'dim');
      // the heights of its merges against the cut (the cut sits between the last merge done and the next one)
      const Z = r.L.Z, n = X.length, done = n - r.cut, hmax = (Z[n - 2] ? Z[n - 2][2] : 1) || 1, y0 = 100, y1 = 170, Yh = v => y1 - (y1 - y0) * Math.min(1, v / hmax);
      const hc = done <= 0 ? (Z[0] ? Z[0][2] / 2 : 0) : done >= n - 1 ? hmax : (Z[done - 1][2] + Z[done][2]) / 2, bw = Math.max(2, Math.min(24, 560 / Math.max(1, ch.length + 1)));
      h += D.lab(6, y0 - 6, 'merge heights (the linkage distance at each merge) and the cut', 's', 'start');
      ch.forEach((e, q) => (h += sbar(30 + q * (bw + 2), Yh(e.h), bw, y1 - Yh(e.h), 'teal', 0.8)));
      if (mc.next) { const x = 30 + ch.length * (bw + 2); h += `<rect x="${x}" y="${Yh(mc.next.h)}" width="${bw}" height="${(y1 - Yh(mc.next.h)).toFixed(1)}" rx="2" style="fill:none;stroke:var(--p-orange);stroke-width:1.5;stroke-dasharray:3 2"/>`; }
      h += `<path d="M24 ${Yh(hc).toFixed(1)} H634" style="stroke:var(--p-purple);stroke-width:2;stroke-dasharray:6 4;fill:none"/>` + D.lab(634, Yh(hc) - 4, `cut at height ${F(hc, 3)}`, 's', 'end', 'purple');
      h += stack(D, 186, [[1, 'slate', 'itself']].concat(ch.map((e, q) => [e.other, PAL[(q + 1) % 8], `+${e.other}`])), mc.size, `its cluster: 1 + ${ch.length ? ch.map(e => e.other).slice(0, 6).join(' + ') + (ch.length > 6 ? ' + …' : '') : '0'} = ${mc.size} points`);
      return D.svg(H, h, 'The merges that built the point\'s cluster');
    }
    function detMs(r, i, D) {
      const z = posMS(r, i), w = A.msWhy(z, X, st.p.bw, 5), done = METH.meanshift.done(r), md = done ? r.res.labels[i] : -1, top = 32, rh = 25, body = 6 * rh, mid = top + body / 2, H = top + body + 72;
      let h = D.lab(58, 18, 'where it is now', 'h') + D.lab(286, 18, 'kernel weights, as shares of their sum', 'h') + D.lab(595, 18, 'verdict', 'h');
      h += D.node('d:x', 6, mid - 24, 100, 48, 'slate', `z of #${i}`, fmtXY(z));
      w.top.concat([null]).forEach((t, q) => {
        const y = top + q * rh;
        h += D.edge(106, mid, 126, y + 11, false) + (t ? D.node('d:w' + q, 126, y, 124, 22, 'purple', `#${t.j}: w = ${F(t.w, 3)}`) + sbar(256, y + 4, 186 * t.share, 14, 'purple', 0.85) : D.node('d:rest', 126, y, 124, 22, 'slate', `the other ${Math.max(0, X.length - 5)}`) + sbar(256, y + 4, 186 * w.rest, 14, 'slate', 0.6));
        h += D.edge(446, y + 11, 470, mid, false);
      });
      h += D.node('d:m', 470, mid - 24, 74, 48, 'purple', 'm(z)', `move ${F(w.move, 4)}`);
      h += D.edge(544, mid, 556, mid, true) + D.node('d:out', 556, mid - 24, 78, 48, md >= 0 ? PAL[md % 8] : 'slate', md >= 0 ? `mode ${md + 1}` : `step ${r.t}`, md >= 0 ? `${r.res.modes[md].count} points` : 'climbing');
      h += D.lab(320, top + body + 14, 'bar length: each point\'s share of the total weight; m(z) is the weighted mean', 's');
      h += stack(D, top + body + 24, w.top.map((t, q) => [t.share, PAL[(q + 3) % 8], `#${t.j}`]).concat([[w.rest, 'slate', 'rest']]), 1, `the shares add up to 1: ${w.top.map(t => F(t.share, 2)).join(' + ')} + ${F(w.rest, 2)} (rest) = 1`);
      return D.svg(H, h, 'The mean-shift step for the point');
    }
    function detSp(r, i, D) {
      const w = A.affWhy(X, i, st.p.g, 5), e = r.emb, y = e.Y[i], kd = r.km.D && r.km.D[i] ? r.km.D[i] : null, l = lab('A', i), top = 32, rh = 25, body = 6 * rh, mid = top + body / 2, H = top + body + 72;
      let h = D.lab(48, 18, 'the point', 'h') + D.lab(200, 18, 'affinities W (strongest)', 'h') + D.lab(500, 18, 'embedding → cluster', 'h');
      h += D.node('d:x', 6, mid - 24, 84, 48, 'slate', `point #${i}`, fmtXY(X[i]));
      const wm = w.top.length ? w.top[0].w || 1 : 1;
      w.top.concat([null]).forEach((t, q) => {
        const yy = top + q * rh;
        h += D.edge(90, mid, 100, yy + 11, false) + (t ? D.node('d:w' + q, 100, yy, 118, 22, 'purple', `#${t.j}: ${F(t.w, 3)}`) + sbar(222, yy + 4, 80 * t.w / wm, 14, 'purple', 0.85) : D.node('d:rest', 100, yy, 118, 22, 'slate', `rest: ${F(w.rest, 3)}`));
        h += D.edge(306, yy + 11, 316, mid, false);
      });
      h += D.node('d:deg', 316, mid - 24, 76, 48, 'teal', 'd = Σ W', F(w.deg, 3)) + D.edge(392, mid, 404, mid, true);
      h += D.node('d:u', 404, mid - 24, 128, 48, 'blue', 'row y (length 1)', y ? '(' + y.slice(0, 3).map(v => F(v, 2)).join(', ') + (y.length > 3 ? ', …' : '') + ')' : '–') + D.edge(532, mid, 544, mid, true);
      h += D.node('d:out', 544, mid - 24, 90, 48, l >= 0 ? PAL[l % 8] : 'slate', l >= 0 ? `cluster ${l + 1}` : 'none yet', kd ? `nearest of ${kd.length}` : '');
      h += D.lab(6, top + body + 14, 'strong affinities tie the point to its neighbors; the eigenvectors turn those ties into coordinates', 's', 'start');
      h += stack(D, top + body + 24, w.top.map((t, q) => [t.w, PAL[(q + 3) % 8], `#${t.j}`]).concat([[w.rest, 'slate', 'rest']]), w.deg, `its affinities add up to its degree: ${w.top.map(t => F(t.w, 2)).join(' + ')} + ${F(w.rest, 2)} = ${F(w.deg, 3)}`);
      return D.svg(H, h, 'How spectral clustering places the point');
    }
    function silDiagram(i) {
      const D = PG.dg({ sel: selBox() }), s = mets.A && mets.A.sil, ok = s && s.s && isFinite(s.s[i]), a = ok ? s.a[i] : NaN, b = ok ? s.b[i] : NaN, v = ok ? s.s[i] : NaN;
      let h = D.node('d:sa', 6, 8, 186, 44, 'teal', `a = ${F(a, 3)}`, 'mean distance, own cluster') + D.node('d:sb', 204, 8, 186, 44, 'orange', `b = ${F(b, 3)}`, 'mean distance, nearest other')
        + D.edge(192, 30, 204, 30, false) + D.edge(390, 30, 410, 30, true)
        + D.node('d:sil', 410, 8, 224, 44, 'purple', `s = (b − a) / max(a, b) = ${F(v, 3)}`, !ok ? 'needs two clusters (noise has none)' : v > 0.5 ? 'well inside its cluster' : v > 0 ? 'near a border' : 'closer to another cluster');
      const X0 = t => 20 + 600 * (t + 1) / 2;
      h += `<path d="M20 70 H620" class="pg-e"/>` + [-1, 0, 1].map(t => D.lab(X0(t), 84, String(t), 's')).join('');
      if (ok) h += `<circle cx="${X0(v).toFixed(1)}" cy="70" r="6" style="fill:var(--p-purple)"/>`;
      return D.svg(90, h, 'The silhouette of the point');
    }

    /* ----- Storyteller: the method's block diagram, the stage just done lit ----- */
    function storyPanel() {
      const r = R.A, stg = stageOf(r), atEnd = doneOf(r) && story.pos >= story.hist.length - 1;
      let h = `<div class="cu-bar2"><button type="button" class="btn primary" data-act="play" style="min-width:6.5em">${story.T ? 'Pause' : 'Replay'}</button><button type="button" class="btn" data-act="back"${story.pos > 0 ? '' : ' disabled'}>‹ Step</button><button type="button" class="btn" data-act="fwd"${atEnd ? ' disabled' : ''}>Step ›</button><button type="button" class="btn" data-act="reset">Reset</button></div>`;
      h += `<p class="cu-say"><b>${esc(METH[r.key].status(r))}.</b> ${narrate(r, stg)}</p>`;
      h += dhead(`Block diagram · <b>${NAME[r.key]}</b>`, 'click any box') + storyDiagram(r, stg);
      return h;
    }
    const CUR = {
      kmeans: { start: ['X'], seed: ['seed', 'mu'], assign: ['dist', 'assign', 'J'], update: ['cnt', 'mean', 'J'], stop: ['assign', 'stop'] },
      gmm: { start: ['X'], init: ['par'], E: ['dens', 'gam', 'll'], M: ['Nk', 'pi', 'muS', 'par'], stop: ['ll', 'stop'] },
      dbscan: { start: ['X', 'nb', 'core'], seed: ['seed', 'lab'], grow: ['grow', 'lab'], stop: ['fin'] },
      agglo: { start: ['X'], merge: ['pair', 'merge', 'upd'], stop: ['cut'] },
      meanshift: { start: ['X'], move: ['w', 'm', 'move'], stop: ['tol', 'modes'] },
      spectral: { embed: ['W', 'L', 'U', 'Y'], assign: ['km'], update: ['km'], stop: ['km', 'out'], start: ['X'] }
    };
    const MAIN = { kmeans: { start: 'X', seed: 'seed', assign: 'assign', update: 'mean', stop: 'stop' }, gmm: { start: 'X', init: 'par', E: 'gam', M: 'muS', stop: 'stop' }, dbscan: { start: 'core', seed: 'seed', grow: 'grow', stop: 'fin' }, agglo: { start: 'X', merge: 'merge', stop: 'cut' }, meanshift: { start: 'X', move: 'move', stop: 'modes' }, spectral: { start: 'X', embed: 'U', assign: 'km', update: 'km', stop: 'out' } };
    function storyDiagram(r, stg) {
      const cur = new Set((CUR[r.key][stg] || []).map(x => 's:' + x)), D = PG.dg({ sel: selBox() }), n = X.length;
      const N = (id, x, y, w, hh, c, t1, t2) => D.node('s:' + id, x, y, w, hh, c, t1, t2, cur.has('s:' + id) ? 'cur lit' : '');
      const E = (a, b, x1, y1, x2, y2) => D.edge(x1, y1, x2, y2, cur.has('s:' + a) && cur.has('s:' + b));
      const loop = (x1, x2, y, lit) => `<path class="pg-e${lit ? ' lit' : ''}" d="M${x1} ${y} C${x1} ${y + 24} ${x2} ${y + 24} ${x2} ${y}"/>`;
      let h = '', H = 200, parts = null, cap = '';
      if (r.key === 'kmeans') {
        const k = kEff(), info = A.kmStepInfo(null, r.labels, r.prevC, r.C), J = r.hist.length ? r.hist[r.hist.length - 1] : NaN;
        h += N('X', 6, 30, 96, 44, 'slate', 'points', `n = ${n}`) + E('X', 'seed', 102, 52, 118, 52) + N('seed', 118, 30, 150, 44, 'gold', 'starting centers', `${r.init === 'random' ? 'random' : r.init === 'click' ? 'clicked' : 'k-means++'}: ${Math.min(r.C.length, k)} of ${k}`);
        h += E('seed', 'mu', 268, 52, 284, 52) + N('mu', 284, 30, 120, 44, 'blue', 'centers μ', `${r.C.length} placed`) + D.edge(344, 74, 66, 106, stg === 'assign');
        h += N('dist', 6, 106, 120, 48, 'teal', 'distances', `${n} × ${k} = ${n * k}`) + E('dist', 'assign', 126, 130, 140, 130) + N('assign', 140, 106, 110, 48, 'teal', 'assign', r.labels ? `${r.changed} changed` : 'not yet');
        h += D.edge(250, 130, 264, 130, stg === 'update') + N('cnt', 264, 106, 110, 48, 'orange', 'counts n_c', r.labels ? info.counts.slice(0, 4).join(' · ') + (info.counts.length > 4 ? ' …' : '') : '–') + E('cnt', 'mean', 374, 130, 388, 130);
        h += N('mean', 388, 106, 116, 48, 'orange', 'move centers', r.prevC ? `largest ${F(info.maxMove, 3)}` : 'not yet') + loop(446, 66, 154, stg === 'update');
        h += N('J', 520, 30, 114, 44, 'purple', 'inertia J', F(J, 3)) + D.edge(504, 120, 520, 60, stg === 'update') + N('stop', 520, 106, 114, 48, 'green', 'no change?', r.phase === 'done' ? `yes: ${r.iter} iterations` : 'not yet');
        h += D.lab(256, 194, 'repeat: assign, then move, until no point changes cluster', 's');
        if (r.labels && r.C.length) { const ip = A.inertiaParts(X, r.labels, r.C); parts = ip.parts.map((v, c) => [v, PAL[c % 8], `J${c + 1} ${F(v, 2)}`]); cap = `the inertia adds up over the clusters: J = ${ip.parts.slice(0, 5).map(v => F(v, 2)).join(' + ')}${ip.parts.length > 5 ? ' + …' : ''} = ${F(ip.total, 3)}`; parts.total = ip.total; }
      } else if (r.key === 'gmm') {
        const K = kEff(), Nk = r.R ? r.R[0].map((_, c) => r.R.reduce((s, g) => s + g[c], 0)) : null;
        h += N('X', 6, 30, 96, 44, 'slate', 'points', `n = ${n}`) + D.edge(102, 52, 118, 52, false) + N('par', 118, 30, 170, 44, 'blue', 'parameters π, μ, Σ', r.G ? `K = ${K} components` : 'not placed yet');
        h += D.edge(203, 74, 81, 100, stg === 'E') + D.lab(330, 126, 'E-step', 'h', 'start') + D.lab(462, 186, 'M-step', 'h', 'start');
        h += N('dens', 6, 100, 156, 48, 'teal', 'π_k N(x | μ_k, Σ_k)', `${n} × ${K}`) + E('dens', 'gam', 162, 124, 176, 124) + N('gam', 176, 100, 140, 48, 'teal', 'normalize → γ', 'each row adds to 1');
        h += E('gam', 'll', 316, 112, 520, 52) + N('ll', 520, 30, 114, 44, 'purple', 'log-likelihood', F(r.ll, 2)) + N('stop', 520, 100, 114, 48, 'green', 'gain &lt; 10⁻⁵ n ?', r.phase === 'done' ? `yes: ${r.iter} iterations` : 'not yet');
        h += D.edge(246, 148, 76, 160, stg === 'M') + N('Nk', 6, 160, 140, 44, 'orange', 'soft counts N_k', Nk ? `Σ = ${F(Nk.reduce((a, b) => a + b, 0), 1)}` : '–') + E('Nk', 'pi', 146, 182, 160, 182);
        h += N('pi', 160, 160, 120, 44, 'orange', 'π_k = N_k / n', r.G ? r.G.pi.slice(0, 3).map(v => F(v, 2)).join(' · ') + (K > 3 ? ' …' : '') : '–') + E('pi', 'muS', 280, 182, 294, 182);
        h += N('muS', 294, 160, 160, 44, 'orange', 'μ_k, Σ_k (+ floor)', `floor ${st.p.reg.toExponential(0)}`) + D.edge(454, 182, 288, 52, stg === 'M');
        H = 214;
        if (Nk) { parts = Nk.map((v, c) => [v, PAL[c % 8], `N${c + 1} ${F(v, 1)}`]); parts.total = n; cap = `the soft counts add up to n: ${Nk.slice(0, 5).map(v => F(v, 1)).join(' + ')}${K > 5 ? ' + …' : ''} = ${F(Nk.reduce((a, b) => a + b, 0), 2)} = ${n}`; }
      } else if (r.key === 'dbscan') {
        const res = r.res, e = r.shown ? res.trace[r.shown - 1] : null, l = METH.dbscan.labels(r);
        h += N('X', 6, 30, 92, 44, 'slate', 'points', `n = ${n}`) + D.edge(98, 52, 112, 52, false) + N('nb', 112, 30, 150, 44, 'teal', 'ε-neighborhoods', `ε ${F(st.p.eps, 3)}, minPts ${st.p.mp}`) + D.edge(262, 52, 276, 52, false);
        h += N('core', 276, 30, 120, 44, 'blue', 'core points', `${res.core.filter(Boolean).length} of ${n}`) + N('prog', 520, 30, 114, 44, 'slate', 'reached', `${r.shown} of ${res.trace.length}`);
        h += D.edge(336, 74, 66, 106, stg === 'seed') + N('seed', 6, 106, 130, 48, 'gold', 'new cluster', e && e.from < 0 ? `seed #${e.i}` : 'from a core point') + E('seed', 'lab', 136, 130, 326, 130);
        h += N('grow', 150, 106, 160, 48, 'teal', 'grow: a neighbor joins', e && e.from >= 0 ? `#${e.i} from #${e.from}` : '–') + E('grow', 'lab', 310, 130, 326, 130);
        h += N('lab', 326, 106, 140, 48, e ? PAL[e.c % 8] : 'slate', 'label', e ? `cluster ${e.c + 1}: ${l.filter(v => v === e.c).length}` : '–') + loop(396, 230, 154, stg === 'grow');
        h += D.edge(466, 130, 520, 130, stg === 'stop') + N('fin', 520, 106, 114, 48, 'slate', 'the rest', METH.dbscan.done(r) ? `${res.role.filter(v => v === 'noise').length} noise` : 'later');
        h += D.lab(256, 194, 'grow each cluster through core points; a non-core point joins but does not spread it', 's');
        const cnt = new Map(); l.forEach(v => cnt.set(v, (cnt.get(v) || 0) + 1));
        parts = [...cnt.entries()].filter(([c]) => c >= 0).sort((a, b) => a[0] - b[0]).map(([c, v]) => [v, PAL[c % 8], `${c + 1}: ${v}`]).concat([[cnt.get(-1) || 0, 'slate', `${METH.dbscan.done(r) ? 'noise' : 'not yet'} ${cnt.get(-1) || 0}`]]); parts.total = n;
        cap = `cluster sizes + ${METH.dbscan.done(r) ? 'noise' : 'points not reached yet'} = ${parts.map(p => p[0]).slice(0, 6).join(' + ')}${parts.length > 6 ? ' + …' : ''} = ${n}`;
      } else if (r.key === 'agglo') {
        const info = lastMergeInfo(r), m = n - r.cut;
        h += N('X', 6, 30, 110, 44, 'slate', 'singletons', `${n} clusters`) + D.edge(116, 52, 130, 52, false) + N('dist', 130, 30, 140, 44, 'teal', 'cluster distances', `${LINK[st.p.link]} linkage`) + E('dist', 'pair', 270, 52, 284, 52);
        h += N('pair', 284, 30, 120, 44, 'orange', 'closest pair', info ? `|A| ${info.a.length}, |B| ${info.b.length}` : '–') + E('pair', 'merge', 404, 52, 418, 52) + N('merge', 418, 30, 92, 44, 'orange', 'merge', info ? `h = ${F(info.z[2], 3)}` : '–');
        h += D.edge(464, 74, 344, 110, stg === 'merge') + N('upd', 274, 110, 140, 44, 'teal', 'update distances', 'Lance–Williams') + D.edge(274, 132, 200, 74, stg === 'merge');
        h += D.edge(510, 52, 520, 120, stg === 'stop') + N('cut', 520, 110, 114, 44, 'purple', `stop at k = ${kEff()}`, `${r.cut} clusters, ${m} merges`);
        h += D.lab(256, 186, 'repeat: merge the closest pair, update the distances, until k clusters remain', 's');
        const sz = new Map(); labs.A.forEach(v => sz.set(v, (sz.get(v) || 0) + 1));
        parts = [...sz.values()].sort((a, b) => b - a).map((v, q) => [v, PAL[q % 8], String(v)]); parts.total = n;
        cap = `cluster sizes now: ${parts.slice(0, 6).map(p => p[0]).join(' + ')}${parts.length > 6 ? ` + … (${parts.length} clusters)` : ''} = ${n}`;
        H = 196;
      } else if (r.key === 'meanshift') {
        const t = Math.min(r.t, r.res.iters), pg = A.msProgress(r.res, t, 5e-4);
        h += N('X', 6, 30, 92, 44, 'slate', 'points z', `n = ${n}`) + D.edge(98, 52, 112, 52, false) + N('w', 112, 30, 140, 44, 'purple', 'kernel weights w', `h = ${st.p.bw.toFixed(2)}`) + E('w', 'm', 252, 52, 266, 52);
        h += N('m', 266, 30, 120, 44, 'purple', 'weighted mean', 'm(z) for every z') + E('m', 'move', 386, 52, 400, 52) + N('move', 400, 30, 112, 44, 'teal', 'z ← m(z)', t ? `largest ${F(r.res.shift[t - 1], 4)}` : 'not yet') + loop(456, 182, 74, stg === 'move');
        h += D.edge(456, 74, 456, 110, stg === 'stop') + N('tol', 400, 110, 112, 44, 'green', 'all &lt; 5×10⁻⁴ ?', METH.meanshift.done(r) ? 'yes: stop' : `iteration ${t}`) + E('tol', 'modes', 512, 132, 522, 132);
        h += N('modes', 522, 110, 112, 44, 'gold', 'group the ends', METH.meanshift.done(r) ? `${r.res.modes.length} modes` : 'at the end');
        parts = [[pg.settled, 'green', `settled ${pg.settled}`], [pg.moving, 'purple', `still moving ${pg.moving}`]]; parts.total = n;
        cap = `after iteration ${t}: settled (moved less than 5×10⁻⁴) + still moving = ${pg.settled} + ${pg.moving} = ${n}`;
        H = 180;
      } else {
        const e = r.emb, k = e.k, l = labs.A;
        h += N('X', 6, 30, 84, 44, 'slate', 'points', `n = ${n}`) + D.edge(90, 52, 102, 52, false) + N('W', 102, 30, 110, 44, 'purple', 'affinity W', `γ = ${F(st.p.g, 0)}`) + E('W', 'L', 212, 52, 224, 52);
        h += N('L', 224, 30, 116, 44, 'purple', 'L_sym', 'I − D^−½ W D^−½') + E('L', 'U', 340, 52, 352, 52) + N('U', 352, 30, 140, 44, 'blue', `${k} eigenvectors`, `gap λ${k + 1} − λ${k} = ${F((e.vals[k] != null ? e.vals[k] : NaN) - e.vals[k - 1], 3)}`) + E('U', 'Y', 492, 52, 504, 52);
        h += N('Y', 504, 30, 130, 44, 'blue', 'rows → length 1', `${n} rows y_i`) + D.edge(569, 74, 280, 110, stg === 'embed' || stg === 'assign');
        h += N('km', 200, 110, 160, 44, 'teal', 'k-means on the rows', r.km.phase === 'done' ? `converged: ${r.km.iter} iter.` : `iteration ${r.km.iter}, ${r.km.labels ? r.km.changed + ' changed' : 'seeded'}`) + loop(230, 330, 154, stg === 'assign' || stg === 'update');
        h += E('km', 'out', 360, 132, 390, 132) + N('out', 390, 110, 130, 44, 'gold', 'clusters', l.length === n && l.some(v => v >= 0) ? `${new Set(l.filter(v => v >= 0)).size} on the plane` : 'not yet');
        if (l.length === n) { const sz = new Map(); l.forEach(v => sz.set(v, (sz.get(v) || 0) + 1)); parts = [...sz.entries()].sort((a, b) => a[0] - b[0]).map(([c, v]) => [v, c >= 0 ? PAL[c % 8] : 'slate', `${c >= 0 ? c + 1 : 'none'}: ${v}`]); parts.total = n; cap = `cluster sizes: ${parts.slice(0, 6).map(p => p[0]).join(' + ')}${parts.length > 6 ? ' + …' : ''} = ${n}`; }
        H = 184;
      }
      // the part that adds up, always in the same place so the panel keeps its height
      h += parts ? stack(D, H + 4, parts, parts.total, cap) : D.lab(6, H + 18, 'the parts that add up appear after the first step', 's', 'start');
      return D.svg(H + 44, h, 'Block diagram of ' + NAME[r.key]);
    }
    function narrate(r, stg) {
      const n = X.length;
      if (!n) return 'Add points first.';
      if (r.key === 'kmeans') {
        if (stg === 'start') return r.phase === 'place' ? 'Click the plane to place the centers, or press Step › to seed them with k-means++.' : 'Nothing done yet. Step › picks the first starting center.';
        if (stg === 'seed') return r.lastPick >= 0 ? `Center ${r.C.length} is point #${r.lastPick}, drawn with probability ${F(r.lastP, 4)}${r.init === 'random' ? ' (uniform)' : r.C.length > 1 ? ' (k-means++: proportional to D(x)², the squared distance to the nearest center so far)' : ' (the first center: uniform)'}.` : 'The starting centers are in place.';
        if (stg === 'assign') return `Every point joined its nearest center: ${r.changed} changed cluster. The inertia is now ${F(r.inertia, 3)}.`;
        if (stg === 'update') return `Every center moved to the mean of its points (the arrows); the largest move was ${F(A.kmStepInfo(null, r.labels, r.prevC, r.C).maxMove, 4)}. The inertia fell to ${F(r.inertia, 3)}.`;
        return 'No point changed cluster, so the centers would not move again: k-means has converged.';
      }
      if (r.key === 'gmm') {
        if (stg === 'start') return 'Click the plane to place the means, or press Step › to seed them.';
        if (stg === 'init') return `The mixture starts from ${kEff()} means, equal weights π = ${F(1 / kEff(), 3)} and round covariances. Step › runs the first E-step.`;
        if (stg === 'E') return `E-step: every point split its weight among the components (the mixed colors). Log-likelihood ℓ = ${F(r.ll, 2)}.`;
        if (stg === 'M') return 'M-step: the weights, means and covariances were refitted from the soft counts (the ellipses moved).';
        return `The log-likelihood rose by less than 10⁻⁵ per point: EM has converged after ${r.iter} iterations.`;
      }
      if (r.key === 'dbscan') {
        const e = r.shown ? r.res.trace[r.shown - 1] : null;
        if (stg === 'start') return `${r.res.core.filter(Boolean).length} of ${n} points are core points (at least ${st.p.mp} points within ε). Step › starts the first cluster.`;
        if (stg === 'seed') return `Point #${e.i} is a core point in no cluster yet, so it starts cluster ${e.c + 1}.`;
        if (stg === 'grow') return `Point #${e.i} lies within ε of core point #${e.from}, so it joins cluster ${e.c + 1} as a ${e.core ? 'core point (it spreads the cluster further)' : 'border point (it does not spread it)'}.`;
        return `Every core point has been reached: ${r.res.clusters} cluster${r.res.clusters === 1 ? '' : 's'}; ${r.res.role.filter(v => v === 'noise').length} points are noise (no core point within ε).`;
      }
      if (r.key === 'agglo') {
        const info = lastMergeInfo(r);
        if (stg === 'start') return `Every point is its own cluster (${n} clusters). Step › merges the closest pair.`;
        if (stg === 'merge' && info) return `Merge ${info.m}: a cluster of ${info.a.length} and a cluster of ${info.b.length} were the closest pair (${LINK[st.p.link].toLowerCase()} linkage distance ${F(info.z[2], 4)}), so they joined. ${r.cut} clusters remain.`;
        return `${r.cut} clusters remain: the tree is cut at k = ${kEff()}.`;
      }
      if (r.key === 'meanshift') {
        if (stg === 'start') return 'Every point starts where it is. Step › moves each one to the weighted mean of the data around it.';
        if (stg === 'move') return `Iteration ${r.t}: every point moved uphill on the density; the largest move was ${F(r.res.shift[r.t - 1], 4)}.`;
        return `Every move is below 5×10⁻⁴ (or the cap of 300 iterations was reached). Points that end within h/4 of each other share a mode: ${r.res.modes.length} mode${r.res.modes.length === 1 ? '' : 's'}.`;
      }
      if (stg === 'embed') return `The embedding is ready: each point is now a row of the first ${r.emb.k} eigenvectors, scaled to length 1, and k-means++ has seeded the centers there. Step › assigns the rows.`;
      if (stg === 'assign') return `k-means in the embedding: every row joined its nearest center (${r.km.changed} changed). The plane takes those labels.`;
      if (stg === 'update') return 'k-means in the embedding: every center moved to the mean of its rows.';
      return `k-means in the embedding has converged after ${r.km.iter} iterations; the plane shows its clusters.`;
    }

    /* ----- Showdown: two methods, their table, and the adjusted Rand index ----- */
    function showdownPanel() {
      const g = cmp, a = mets.A, b = mets.B;
      if (!g || !a || !b) return `<p class="cu-empty">${X.length ? 'Both methods need a result to compare.' : 'No points yet.'}</p>`;
      const tone = g.ari > 0.9 ? 'green' : g.ari > 0.5 ? 'gold' : 'rose';
      let h = `<div class="pg-verdict cu-v2" style="--c:var(--p-${tone})">ARI = ${F(g.ari, 3)}: ${g.ari > 0.9 ? 'they nearly agree' : g.ari > 0.5 ? 'they partly agree' : 'they mostly disagree'}. ${g.nMismatch} of ${g.n} points (ringed) sit in different clusters once each B cluster is matched to the A cluster it overlaps most.</div>`;
      const row = (t, f) => `<tr><th>${t}</th><td>${f(a, 'A')}</td><td>${f(b, 'B')}</td></tr>`;
      h += `<table class="cu-tbl"><tr><th></th><th>A · ${esc(SHORT[st.A])}</th><th>B · ${esc(SHORT[st.B])}</th></tr>`
        + row('clusters', m => String(m.clusters)) + row('noise points', m => String(m.noise)) + row('silhouette', m => F(m.sil.mean, 3))
        + row('within-cluster sum of squares', m => F(m.inertia, 3)) + row('ARI vs the true groups', m => (hasTruth() ? F(m.ari, 3) : 'no truth')) + '</table>';
      h += dhead('Contingency table · points shared by cluster i of A and cluster j of B', 'click a cell to ring its points') + contTable(g);
      h += dhead('The adjusted Rand index (ARI), worked out', 'click any box') + ariDiagram(g);
      return h;
    }
    const labName = (s, v) => (v < 0 ? `${s}×` : `${s}${v + 1}`);
    function contTable(g) {
      const D = PG.dg({ sel: selBox() }), cap = (labs, sums) => { const o = labs.map((_, i) => i).sort((p, q) => sums[q] - sums[p]); return o.length > 8 ? { show: o.slice(0, 7).sort((p, q) => labs[p] - labs[q]), other: o.slice(7) } : { show: o.sort((p, q) => labs[p] - labs[q]), other: [] }; };
      const R0 = cap(g.ru, g.a), C0 = cap(g.cv, g.b), nr = R0.show.length + (R0.other.length ? 1 : 0), nc = C0.show.length + (C0.other.length ? 1 : 0);
      const x0 = 120, y0 = 34, W = 440, Hh = 190, cw = W / (nc + 1), ch = Hh / (nr + 1), mx = Math.max(1, ...g.N.flat());
      const val = (ri, cj) => ri.reduce((s, i) => s + cj.reduce((t, j) => t + g.N[i][j], 0), 0);
      const rows = R0.show.map(i => [[i], labName('A', g.ru[i]), g.ru[i]]).concat(R0.other.length ? [[R0.other, `${R0.other.length} more`, null]] : []);
      const cols = C0.show.map(j => [[j], labName('B', g.cv[j]), g.cv[j]]).concat(C0.other.length ? [[C0.other, `${C0.other.length} more`, null]] : []);
      let h = D.lab(x0 + W / 2, 14, 'clusters of B →', 's') + D.lab(x0 - 8, y0 - 8, 'A ↓', 's', 'end');
      cols.forEach((c, q) => (h += D.lab(x0 + (q + 0.5) * cw, y0 - 8, c[1], 's', 'middle', c[2] == null ? null : c[2] < 0 ? 'slate' : PAL[c[2] % 8])));
      h += D.lab(x0 + (nc + 0.5) * cw, y0 - 8, 'sum', 's');
      rows.forEach((rw, p) => {
        const y = y0 + p * ch;
        h += D.lab(x0 - 8, y + ch / 2 + 4, rw[1], 's', 'end', rw[2] == null ? null : rw[2] < 0 ? 'slate' : PAL[rw[2] % 8]);
        cols.forEach((c, q) => {
          const v = val(rw[0], c[0]), x = x0 + q * cw, one = rw[0].length === 1 && c[0].length === 1, id = one ? `w:cell:${rw[0][0]}:${c[0][0]}` : '', matched = one && g.match[c[0][0]] === g.ru[rw[0][0]];
          h += `<g class="cu-cell${one && selBox() === id ? ' on' : ''}"${one ? ` data-id="${id}"` : ''}><rect x="${x + 1}" y="${y + 1}" width="${cw - 2}" height="${ch - 2}" rx="3" style="fill:var(--p-purple);fill-opacity:${(0.06 + 0.6 * v / mx).toFixed(2)};stroke:var(--ink-2);stroke-width:${matched && v ? 1.4 : 0}"/><text class="cu-bt" x="${x + cw / 2}" y="${y + ch / 2 + 4}" text-anchor="middle">${v}</text></g>`;
        });
        h += `<text class="cu-bt" x="${x0 + (nc + 0.5) * cw}" y="${y + ch / 2 + 4}" text-anchor="middle">${rw[0].reduce((s, i) => s + g.a[i], 0)}</text>`;
      });
      cols.forEach((c, q) => (h += `<text class="cu-bt" x="${x0 + (q + 0.5) * cw}" y="${y0 + nr * ch + ch / 2 + 4}" text-anchor="middle">${c[0].reduce((s, j) => s + g.b[j], 0)}</text>`));
      h += D.lab(x0 - 8, y0 + nr * ch + ch / 2 + 4, 'sum', 's', 'end') + D.lab(x0 + (nc + 0.5) * cw, y0 + nr * ch + ch / 2 + 4, `n = ${g.n}`, 's');
      h += D.lab(x0 + W + 14, y0 + 20, 'outlined:', 's', 'start') + D.lab(x0 + W + 14, y0 + 36, 'the matched', 's', 'start') + D.lab(x0 + W + 14, y0 + 52, 'pair of clusters', 's', 'start');
      h += D.lab(x0 + W + 14, y0 + 84, 'rows and columns', 's', 'start') + D.lab(x0 + W + 14, y0 + 100, 'add up to n', 's', 'start');
      return D.svg(y0 + Hh + 18, h, 'Contingency table of the two clusterings');
    }
    function ariDiagram(g) {
      const D = PG.dg({ sel: selBox() });
      let h = D.node('w:same', 6, 10, 176, 46, 'teal', 'pairs together in both', `Σ C(n_ij, 2) = ${g.same}`) + D.node('w:sa', 6, 66, 176, 46, 'blue', 'pairs together in A', `Σ C(a_i, 2) = ${g.sa}`) + D.node('w:sb', 6, 122, 176, 46, 'orange', 'pairs together in B', `Σ C(b_j, 2) = ${g.sb}`);
      h += D.edge(182, 89, 214, 62, false) + D.edge(182, 145, 214, 62, false) + D.edge(182, 89, 214, 146, false) + D.edge(182, 145, 214, 146, false);
      h += D.node('w:exp', 214, 38, 196, 48, 'slate', 'expected by chance', `${g.sa} · ${g.sb} / ${g.total} = ${F(g.expected, 1)}`) + D.node('w:max', 214, 122, 196, 48, 'slate', 'the most possible', `(${g.sa} + ${g.sb}) / 2 = ${F(g.max, 1)}`);
      h += D.edge(182, 33, 444, 89, true) + D.edge(410, 62, 444, 89, true) + D.edge(410, 146, 444, 89, true);
      h += D.node('w:ari', 444, 62, 190, 54, 'purple', 'ARI', `= ${F(g.ari, 3)}`);
      h += D.lab(539, 136, `(${g.same} − ${F(g.expected, 1)}) / (${F(g.max, 1)} − ${F(g.expected, 1)})`, 's') + D.lab(320, 192, `out of C(n, 2) = ${g.total} pairs of points; 1 = the same clusters, about 0 = chance`, 's');
      return D.svg(200, h, 'The adjusted Rand index from pair counts');
    }

    /* ----- Guess first ----- */
    function guessPanel() {
      if (!gq) return '';
      if (gq.none) return `<p class="cu-empty">${esc(gq.none)}</p>`;
      const ok = st.guess != null && String(st.guess) === gq.ans;
      const verdict = good => `<div class="pg-verdict cu-v2" style="--c:var(--p-${good ? 'green' : 'rose'})">${good ? 'Right' : 'Not this time'}: ${answerText()} Score ${st.score[0]} of ${st.score[1]}. <button type="button" class="btn" data-act="next">Next question</button></div>`;
      const why = guessWhy();
      if (st.guess == null) return `<div class="pg-gwrap cu-gwrap"><div class="pg-ghide" aria-hidden="true" inert>${verdict(false)}${why}</div>${PG.guessCard({ question: esc(gq.q), options: gq.opts, score: st.score })}</div>`;
      return `<div class="pg-gwrap cu-gwrap">${verdict(ok)}${why}</div>`;
    }
    function guessWhy() {
      const r = R.A;
      if (gq.kind === 'count') {
        const D = PG.dg({}), md = r.res.modes, mx = Math.max(1, ...md.map(m => m.count)), slots = Math.max(8, md.length), bw = 600 / slots;
        let h = D.lab(6, 16, 'points that climbed to each mode', 's', 'start');
        md.forEach((m, c) => { const hh = 90 * m.count / mx; h += sbar(20 + c * bw, 116 - hh, bw - 6, hh, PAL[c % 8], 0.85) + D.lab(20 + c * bw + (bw - 6) / 2, 132, String(m.count), 's'); });
        return dhead(`Why · <b>${NAME[r.key]}</b>`) + D.svg(140, h, 'Points per mode');
      }
      return dhead(`Why · <b>${NAME[r.key]}</b>${gq.kind === 'pair' ? ' for P' : ''}`, 'click any box') + detDiagram(r, gq.i);
    }

    /* ----- Inspector cards for the boxes ----- */
    function mixIdle() {
      const r = R.A; if (!r) return null;
      if (hidden()) return HIDDEN_CARD;
      if (st.mx === 'guess') {
        if (!gq || gq.none) return { kicker: 'Guess first', title: 'No question yet', body: `<p>${esc((gq && gq.none) || 'Add points first.')}</p>` };
        const c = gq.i >= 0 ? pointCard(gq.i) : boxCard('s:modes');
        if (c) c.foot = (c.foot ? c.foot + ' ' : '') + 'The answer, explained. Click any box in the panel for its math, or press "Next question".';
        return c;
      }
      if (st.mx === 'detective') { const i = focusPt(), c = i >= 0 ? pointCard(i) : null; if (c) c.foot = (c.foot ? c.foot + ' ' : '') + 'Click another point on the plane to explain it; click any box in the panel for its math.'; return c || { kicker: 'Detective', title: 'No point yet', body: '<p>Add points first.</p>' }; }
      if (st.mx === 'story') { const s = stageOf(r), c = storyCard(MAIN[r.key][s] || 'X', r, PG.col()); if (c) c.kicker = `${NAME[r.key]} · now`; return c; }
      return sdCard('ari', PG.col());
    }
    function boxCard(id) {
      const r = R.A; if (!r || !id) return null; const C = PG.col();
      if (id.startsWith('d:')) return detCard(id.slice(2), r, C);
      if (id.startsWith('s:')) return storyCard(id.slice(2), r, C);
      if (id.startsWith('w:')) return sdCard(id.slice(2), C);
      return null;
    }
    function detCard(id, r, C) {
      const i = focusPt(); if (i < 0) return null;
      const x = X[i], l = lab('A', i), kick = t => `Point #${i} · ${t}`;
      if (id === 'x') return pointCard(i);
      if (id === 'sa' || id === 'sb' || id === 'sil') {
        const s = mets.A && mets.A.sil, ok = s && s.s && isFinite(s.s[i]);
        return { kicker: kick('silhouette'), title: ok ? `s = ${F(s.s[i], 3)}` : 'No silhouette', color: C.teal,
          body: '<p>The silhouette asks whether a point sits closer to its own cluster than to the next one. a is its mean distance to the other points of its cluster; b is its mean distance to the points of the nearest other cluster. Near 1: well inside its cluster; near 0: on a border; below 0: closer to another cluster.</p>' + (ok ? '' : '<p>It needs at least two clusters, and the point must be in one (noise points are left out).</p>'),
          tex: ok && isFinite(s.a[i]) ? [`a_{${i}}=${T.n(s.a[i], 4)},\\qquad b_{${i}}=${T.n(s.b[i], 4)}`, `s_{${i}}=\\frac{b_{${i}}-a_{${i}}}{\\max(a_{${i}},b_{${i}})}=\\frac{${T.n(s.b[i], 4)}-${T.n(s.a[i], 4)}}{${T.n(Math.max(s.a[i], s.b[i]), 4)}}=${T.n(s.s[i], 3)}`] : ok ? 's_i=0\\quad\\text{(alone in its cluster)}' : null };
      }
      if (r.key === 'kmeans') {
        if (!r.C.length) return null;
        const w = A.kmWhy(x, r.C);
        if (id[0] === 'c') {
          const c = +id.slice(1), m = r.C[c]; if (!m) return null;
          return { kicker: kick(`center ${c + 1}`), title: `d² = ${F(w.d2[c], 4)}`, color: cc(c, C), body: `<p>The squared distance from the point to center ${c + 1}. k-means compares squared distances; taking the square root would not change which center is nearest.</p>`,
            tex: [`\\lVert\\mathbf x_{${i}}-\\boldsymbol\\mu_{${c + 1}}\\rVert^2=(${T.n(x[0], 3)}-(${T.n(m[0], 3)}))^2+(${T.n(x[1], 3)}-(${T.n(m[1], 3)}))^2`, `=(${T.n(x[0] - m[0], 3)})^2+(${T.n(x[1] - m[1], 3)})^2=${T.n(w.d2[c], 4)}`],
            rows: [['center μ', fmtXY(m)], ['rank among the centers', `${w.d2.filter(v => v < w.d2[c]).length + 1} of ${w.d2.length}`]] };
        }
        if (id === 'arg') return { kicker: kick('the nearest center'), title: `Center ${w.best + 1}`, color: cc(w.best, C), body: '<p>The assign step takes the center with the smallest squared distance. The margin says how close the call was: the gap to the runner-up. A small margin means a small move of the centers could flip this point.</p>',
          tex: [`c(${i})=\\arg\\min_c\\lVert\\mathbf x_{${i}}-\\boldsymbol\\mu_c\\rVert^2=\\arg\\min\\{${w.d2.map(v => T.n(v, 3)).join(',\\ ')}\\}=${w.best + 1}`].concat(w.second >= 0 ? [`\\text{margin}=d^2_{${w.second + 1}}-d^2_{${w.best + 1}}=${T.n(w.d2[w.second], 4)}-${T.n(w.d2[w.best], 4)}=${T.n(w.margin, 4)}`] : []) };
        if (id === 'out') return l >= 0 ? explainCenter({ slot: 'A', c: l }, C) : null;
      }
      if (r.key === 'gmm') {
        const G = r.GE; if (!G || !r.R) return null;
        const w = A.gmmWhy(x, G), kk = M.argmax(w.gamma);
        if (id[0] === 'c') {
          const c = +id.slice(1); if (c >= w.parts.length) return null;
          return { kicker: kick(`component ${c + 1}`), title: `π·N = ${F(w.parts[c], 4)}`, color: cc(c, C), body: `<p>Component ${c + 1}'s weight times its Gaussian density at the point (the parameters of the last E-step). The larger this part, the larger the share of the point it takes.</p>`,
            tex: [`\\pi_{${c + 1}}\\,\\mathcal N(\\mathbf x_{${i}}\\mid\\boldsymbol\\mu_{${c + 1}},\\Sigma_{${c + 1}})=${T.n(G.pi[c], 3)}\\times ${T.n(w.dens[c], 4)}=${T.n(w.parts[c], 4)}`, `\\gamma_{${i},${c + 1}}=\\frac{${T.n(w.parts[c], 4)}}{${T.n(w.p, 4)}}=${T.n(w.gamma[c], 4)}`],
            rows: [['mean μ', fmtXY(G.mu[c])], ['covariance Σ', `[[${F(G.S[c][0][0], 4)}, ${F(G.S[c][0][1], 4)}], [${F(G.S[c][1][0], 4)}, ${F(G.S[c][1][1], 4)}]]`]] };
        }
        if (id === 'sum') return { kicker: kick('the density p(x)'), title: `p(x) = ${F(w.p, 4)}`, color: C.purple, body: '<p>The mixture\'s density at the point is the sum of the parts π·N of all components. The log of it is this point\'s term in the log-likelihood.</p>',
          tex: [`p(\\mathbf x_{${i}})=\\sum_k\\pi_k\\mathcal N_k=${w.parts.map(v => T.n(v, 4)).join('+')}=${T.n(w.p, 4)}`, `\\log p(\\mathbf x_{${i}})=${T.n(w.logp, 3)}`] };
        if (id === 'out') return explainCenter({ slot: 'A', c: kk }, C);
      }
      if (r.key === 'dbscan') {
        const w = A.dbWhy(r.res, i), mp = st.p.mp;
        if (id === 'nb') return { kicker: kick('ε-neighborhood'), title: `${w.count} points within ε`, color: C.teal, body: `<p>DBSCAN counts the points within ε = ${F(st.p.eps, 3)} of this point (the dashed circle), the point itself included. By their own roles: ${w.by.core} core, ${w.by.border} border, ${w.by.noise} noise.</p>`,
          tex: [`|N_\\varepsilon(\\mathbf x_{${i}})|=\\#\\{j:\\lVert\\mathbf x_j-\\mathbf x_{${i}}\\rVert\\le ${T.n(st.p.eps, 3)}\\}=${w.count}`, `${w.by.core}+${w.by.border}+${w.by.noise}=${w.count}`] };
        if (id === 'core') return { kicker: kick('core test'), title: w.core ? 'A core point' : 'Not a core point', color: C.blue, body: `<p>A core point has at least minPts = ${mp} points within ε. Equivalently, its ${mp}-distance (the distance to its ${mp}-th nearest point, itself counted first) is at most ε.</p>`,
          tex: [`${w.count}\\ ${w.core ? '\\ge' : '<'}\\ ${mp}`, `\\text{${mp}-distance}=${T.n(r.kd[i], 3)}\\ ${r.kd[i] <= st.p.eps ? '\\le' : '>'}\\ \\varepsilon=${T.n(st.p.eps, 3)}`] };
        if (id === 'reach') return { kicker: kick('reachable?'), title: w.core ? 'Not needed: it is core' : w.coreNb ? 'Yes: a border point' : 'No: noise', color: C.purple, body: `<p>A point that is not core still joins a cluster when some core point lies within ε of it: it becomes a border point. Here ${w.coreNb} core point${w.coreNb === 1 ? '' : 's'} other than itself lie within ε${w.firstCore >= 0 ? ` (for example #${w.firstCore})` : ''}.</p>` };
        if (id === 'out') { const t = r.res.trace.findIndex(e => e.i === i); return { kicker: kick('verdict'), title: w.role, color: w.role === 'noise' ? C.ink2 : cc(l, C), body: `<p>${w.role === 'noise' ? 'No core point reaches it, so it belongs to no cluster.' : `It is in cluster ${l + 1}, reached at step ${t + 1}${t >= 0 && r.res.trace[t].from >= 0 ? ` from core point #${r.res.trace[t].from}` : ' as the seed of its cluster'}.`}</p>` }; }
      }
      if (r.key === 'agglo') {
        const mc = A.mergeChain(r.L, i, r.cut), n = X.length;
        if (id[0] === 'm') { const s = +id.slice(1), c = mergeCard(r, s, C, true); return Object.assign(c, { kicker: kick(`merge ${s + 1}`), title: `${r.L.Z[s][3]} points, height ${F(r.L.Z[s][2], 3)}`, color: C.teal }); }
        if (id === 'next' && mc.next) { const c = mergeCard(r, mc.next.s, C, true); return Object.assign(c, { kicker: kick('the next merge'), title: `Above the cut: merge ${mc.next.s + 1}`, color: C.orange, body: c.body + `<p>This merge would take in a cluster of ${mc.next.other}, but it is above the cut, so with k = ${r.cut} it has not happened.</p>` }); }
        if (id === 'cut') { const Z = r.L.Z, m = n - r.cut; return { kicker: kick('the cut'), title: `k = ${r.cut} clusters`, color: C.purple, body: `<p>Cutting the tree into k clusters keeps the first n − k = ${m} merges, the lowest ones. Point #${i}'s cluster then has ${mc.size} point${mc.size === 1 ? '' : 's'}: itself plus the clusters taken in at each merge of its chain.</p>`,
          tex: [`\\text{merges done}=n-k=${n}-${r.cut}=${m}`].concat(m >= 1 && Z[m] ? [`h_{${m}}=${T.n(Z[m - 1][2], 4)}\\ \\le\\ \\text{cut}\\ <\\ h_{${m + 1}}=${T.n(Z[m][2], 4)}`] : []), rows: [['cluster size', `1 + ${mc.chain.map(e => e.other).join(' + ') || '0'} = ${mc.size}`]] }; }
        if (id === 'gap') return { kicker: kick('its merges'), title: `${mc.chain.length} merges in all`, color: C.teal, rows: mc.chain.slice(0, 12).map(e => [`merge ${e.s + 1}`, `height ${F(e.h, 4)} · takes in ${e.other}, size ${e.size}`]).concat(mc.chain.length > 12 ? [['…', `${mc.chain.length - 12} more`]] : []) };
        return null;
      }
      if (r.key === 'meanshift') {
        const z = posMS(r, i), w = A.msWhy(z, X, st.p.bw, 5), h2 = 2 * st.p.bw * st.p.bw;
        if (id[0] === 'w') { const t = w.top[+id.slice(1)]; if (!t) return null; const d2 = M.dist2(z, X[t.j]); return { kicker: kick(`weight of #${t.j}`), title: `${F(100 * t.share, 1)}% of the total weight`, color: C.purple, body: '<p>A Gaussian kernel: points near z weigh close to 1, points beyond about 2h hardly count.</p>', tex: [`w_{${t.j}}=\\exp\\Big(-\\frac{\\lVert\\mathbf z-\\mathbf x_{${t.j}}\\rVert^2}{2h^2}\\Big)=\\exp\\Big(-\\frac{${T.n(d2, 4)}}{${T.n(h2, 4)}}\\Big)=${T.n(t.w, 4)}`, `\\frac{w_{${t.j}}}{\\sum_j w_j}=\\frac{${T.n(t.w, 4)}}{${T.n(w.sw, 3)}}=${T.n(t.share, 4)}`] }; }
        if (id === 'rest') return { kicker: kick('the other weights'), title: `${F(100 * w.rest, 1)}% together`, color: C.ink2, body: `<p>The other ${Math.max(0, X.length - 5)} points share the rest of the weight. Far points add almost nothing.</p>`, tex: `\\sum_{\\text{rest}}\\frac{w_j}{\\sum w}=1-${w.top.map(t => T.n(t.share, 4)).join('-')}=${T.n(w.rest, 4)}` };
        if (id === 'm') return { kicker: kick('the weighted mean'), title: `move ${F(w.move, 4)}`, color: C.purple, body: '<p>The next position is the weighted mean of all points, with the shares as weights. The move points uphill on the density estimate.</p>', tex: [`m(\\mathbf z)=\\sum_j\\frac{w_j}{\\sum w}\\,\\mathbf x_j=${'(' + T.n(w.m[0], 3) + ',\\ ' + T.n(w.m[1], 3) + ')'}`, `\\lVert m(\\mathbf z)-\\mathbf z\\rVert=${T.n(w.move, 5)}`] };
        if (id === 'out') return pointCard(i);
      }
      if (r.key === 'spectral') {
        const w = A.affWhy(X, i, st.p.g, 5), e = r.emb;
        if (id[0] === 'w') { const t = w.top[+id.slice(1)]; if (!t) return null; const d2 = M.dist2(x, X[t.j]); return { kicker: kick(`affinity to #${t.j}`), title: `W = ${F(t.w, 4)}`, color: C.purple, body: '<p>The affinity falls off with the squared distance; γ sets how fast. Strong affinities are the edges that hold a group together in the graph.</p>', tex: `W_{${i},${t.j}}=e^{-\\gamma\\lVert\\mathbf x_{${i}}-\\mathbf x_{${t.j}}\\rVert^2}=e^{-${T.n(st.p.g, 1)}\\times ${T.n(d2, 4)}}=${T.n(t.w, 4)}` }; }
        if (id === 'rest' || id === 'deg') return { kicker: kick('degree'), title: `d = ${F(w.deg, 4)}`, color: C.teal, body: '<p>The degree adds up all the affinities of the point. The normalized Laplacian divides by the square roots of the degrees, so a point in a sparse region is not drowned out by dense ones.</p>', tex: `d_{${i}}=\\sum_j W_{${i}j}=${w.top.map(t => T.n(t.w, 3)).join('+')}+${T.n(w.rest, 3)}=${T.n(w.deg, 4)}` };
        if (id === 'u') return e.U[i] ? { kicker: kick('its row in the embedding'), title: `${e.k} coordinates`, color: C.blue, body: '<p>Its coordinates are its entries in the first k eigenvectors of the normalized Laplacian; scaling the row to length 1 puts every point on the unit sphere, where groups become tight clumps.</p>', tex: [`\\mathbf u_{${i}}=${T.row(e.U[i], 3)}`, `\\mathbf y_{${i}}=\\frac{\\mathbf u_{${i}}}{\\lVert\\mathbf u_{${i}}\\rVert}=${T.row(e.Y[i], 3)}`] } : null;
        if (id === 'out') { const kd = r.km.D && r.km.D[i]; return { kicker: kick('k-means in the embedding'), title: l >= 0 ? `Cluster ${l + 1}` : 'Not assigned yet', color: cc(l, C), body: '<p>k-means runs on the rows y, not on the plane: the point joins the embedded center nearest to its row.</p>', rows: kd ? kd.map((v, c) => [dotc(c, C), `‖y − c‖² = ${F(v, 4)}${c === l ? ' ← nearest' : ''}`]) : [] }; }
      }
      return null;
    }
    function storyCard(id, r, C) {
      const n = X.length, K = kEff(), base = { kicker: NAME[r.key], color: C.purple };
      const card = o => Object.assign({}, base, o);
      if (id === 'X') return card({ title: `${n} points`, body: `<p>The data: ${n} points in the plane${EXT ? `, from ${esc(EXT.meta.name)}` : ''}. ${IDLE[r.key]().body.replace(/<\/?p>/g, ' ')}</p>` });
      if (r.key === 'kmeans') {
        const info = A.kmStepInfo(null, r.labels, r.prevC, r.C);
        if (id === 'seed') return card({ title: 'Starting centers', color: C.gold, body: `<p>${r.init === 'random' ? 'Random seeding picks each starting center uniformly among the points not chosen yet.' : 'k-means++ picks the first center uniformly, then each next one with probability proportional to D(x)², the squared distance to the nearest center chosen so far, so the seeds spread out.'}</p>`, tex: 'P(\\mathbf x_i)=\\frac{D(\\mathbf x_i)^2}{\\sum_j D(\\mathbf x_j)^2}', rows: r.lastPick >= 0 ? [['last pick', `point #${r.lastPick}`], ['its probability', F(r.lastP, 4)]] : [] });
        if (id === 'mu') return card({ title: `${r.C.length} centers`, color: C.blue, rows: r.C.map((m, c) => [dotc(c, C), fmtXY(m)]) });
        if (id === 'dist') return card({ title: `${n} × ${K} squared distances`, color: C.teal, body: '<p>Every point measures its squared distance to every center. Click a point on the plane to see its row of distances.</p>', tex: 'd_{ic}=\\lVert\\mathbf x_i-\\boldsymbol\\mu_c\\rVert^2' });
        if (id === 'assign') return card({ title: r.labels ? `${r.changed} points changed cluster` : 'Not assigned yet', color: C.teal, body: '<p>Each point joins the center with the smallest squared distance. This half-step can only lower the inertia.</p>', tex: ['c(i)=\\arg\\min_c d_{ic}', `J=\\sum_i d_{i,c(i)}=${T.n(r.inertia, 4)}`] });
        if (id === 'cnt') return card({ title: 'Cluster sizes', color: C.orange, rows: info.counts.map((v, c) => [dotc(c, C), `${v} points`]).concat([['total', `${info.counts.reduce((a, b) => a + b, 0)} = n`]]) });
        if (id === 'mean') return card({ title: r.prevC ? `Largest move ${F(info.maxMove, 4)}` : 'Not moved yet', color: C.orange, body: '<p>Each center moves to the mean of its points (an empty cluster keeps its center). This half-step can only lower the inertia too.</p>', tex: '\\boldsymbol\\mu_c=\\frac{1}{n_c}\\sum_{i:\\,c(i)=c}\\mathbf x_i', rows: info.moves.map((v, c) => [dotc(c, C), `moved ${F(v, 4)}`]) });
        if (id === 'J') { const ip = r.labels && r.C.length ? A.inertiaParts(X, r.labels, r.C) : null; return card({ title: `J = ${F(r.inertia, 4)}`, body: '<p>The inertia adds up the squared distance of every point to its own center: the parts per cluster add up to the total.</p>', tex: ip ? `J=\\sum_c J_c=${ip.parts.map(v => T.n(v, 3)).join('+')}=${T.n(ip.total, 4)}` : 'J=\\sum_i\\lVert\\mathbf x_i-\\boldsymbol\\mu_{c(i)}\\rVert^2', rows: r.hist.slice(-6).map((v, q, a) => [`half-step ${r.hist.length - a.length + q + 1}`, F(v, 4)]) }); }
        if (id === 'stop') return card({ title: r.phase === 'done' ? `Converged after ${r.iter} iterations` : 'Not converged yet', color: C.green, body: '<p>k-means stops when an assign step changes no point: the centers would not move again. Every half-step lowers the inertia or keeps it, and there are finitely many ways to split the points, so it always stops, though maybe at a poor local minimum.</p>' });
      }
      if (r.key === 'gmm') {
        const G = r.G, Nk = r.R ? r.R[0].map((_, c) => r.R.reduce((s, g) => s + g[c], 0)) : null;
        if (id === 'par' || id === 'muS' || id === 'pi') return card({ title: G ? `${K} components` : 'Not placed yet', color: C.blue, body: '<p>The M-step sets each weight to its soft count over n, each mean to the γ-weighted mean of the points, and each covariance to the γ-weighted scatter plus the covariance floor.</p>', tex: 'N_k=\\sum_i\\gamma_{ik},\\ \\ \\pi_k=\\frac{N_k}{n},\\ \\ \\boldsymbol\\mu_k=\\frac{1}{N_k}\\sum_i\\gamma_{ik}\\mathbf x_i,\\ \\ \\Sigma_k=\\frac{1}{N_k}\\sum_i\\gamma_{ik}(\\mathbf x_i-\\boldsymbol\\mu_k)(\\mathbf x_i-\\boldsymbol\\mu_k)^\\top+\\epsilon I', rows: G ? G.pi.map((p, c) => [dotc(c, C), `π = ${F(p, 3)}, μ = ${fmtXY(G.mu[c])}`]) : [] });
        if (id === 'dens' || id === 'gam') return card({ title: 'E-step: responsibilities', color: C.teal, body: '<p>Each point splits itself among the components in proportion to π·N. Click a point on the plane to see its split.</p>', tex: '\\gamma_{ik}=\\frac{\\pi_k\\,\\mathcal N(\\mathbf x_i\\mid\\boldsymbol\\mu_k,\\Sigma_k)}{\\sum_j\\pi_j\\,\\mathcal N(\\mathbf x_i\\mid\\boldsymbol\\mu_j,\\Sigma_j)},\\qquad \\sum_k\\gamma_{ik}=1' });
        if (id === 'll') return card({ title: `ℓ = ${F(r.ll, 3)}`, body: '<p>The log-likelihood adds log p(x) over all points. EM never lowers it: each E-step and M-step pair climbs or stays.</p>', tex: '\\ell=\\sum_i\\log\\sum_k\\pi_k\\,\\mathcal N(\\mathbf x_i\\mid\\boldsymbol\\mu_k,\\Sigma_k)', rows: r.hist.slice(-6).map((v, q, a) => [`E-step ${r.hist.length - a.length + q + 1}`, F(v, 4)]) });
        if (id === 'Nk') return card({ title: 'Soft counts', color: C.orange, body: '<p>Each component\'s soft count adds up its responsibilities over all points. Because every point\'s responsibilities add to 1, the soft counts add up to n.</p>', tex: Nk ? `\\sum_k N_k=${Nk.map(v => T.n(v, 2)).join('+')}=${T.n(Nk.reduce((a, b) => a + b, 0), 3)}=n` : 'N_k=\\sum_i\\gamma_{ik}' });
        if (id === 'stop') return card({ title: r.phase === 'done' ? `Converged after ${r.iter} iterations` : 'Not converged yet', color: C.green, body: '<p>EM stops when an E-step raises the log-likelihood by less than 10⁻⁵ per point.</p>' });
      }
      if (r.key === 'dbscan') {
        const res = r.res, e = r.shown ? res.trace[r.shown - 1] : null;
        if (id === 'nb' || id === 'core') return card({ title: `${res.core.filter(Boolean).length} core points`, color: C.blue, body: `<p>Every point counts its neighbors within ε = ${F(st.p.eps, 3)}, itself included. With at least minPts = ${st.p.mp} it is a core point.</p>`, tex: 'N_\\varepsilon(\\mathbf x)=\\{\\mathbf y:\\lVert\\mathbf y-\\mathbf x\\rVert\\le\\varepsilon\\},\\qquad \\text{core}\\iff|N_\\varepsilon(\\mathbf x)|\\ge\\text{minPts}' });
        if (id === 'seed' || id === 'grow' || id === 'lab' || id === 'prog') return card({ title: e ? `Point #${e.i} → cluster ${e.c + 1}` : 'Nothing reached yet', color: e ? cc(e.c, C) : C.ink2, body: '<p>A cluster starts at a core point that is in no cluster yet. It grows through the ε-neighborhoods of its core points: each neighbor joins; a core neighbor passes the growth on, a border point does not.</p>', rows: e ? [['point', `#${e.i} (${e.core ? 'core' : 'border'})`], ['reached from', e.from >= 0 ? `#${e.from}` : 'nobody: it is the seed'], ['step', `${r.shown} of ${res.trace.length}`]] : [] });
        if (id === 'fin') return card({ title: `${res.role.filter(v => v === 'noise').length} noise points`, color: C.ink2, body: '<p>When every core point has been reached, the points left over are noise: no core point lies within ε of them.</p>' });
      }
      if (r.key === 'agglo') {
        const info = lastMergeInfo(r);
        if ((id === 'pair' || id === 'merge') && info) return Object.assign(mergeCard(r, info.m - 1, C, false), { kicker: `${NAME[r.key]} · merge ${info.m}`, title: `${info.z[3]} points at height ${F(info.z[2], 3)}`, color: C.orange });
        if (id === 'dist' || id === 'upd') return card({ title: `${LINK[st.p.link]} linkage`, color: C.teal, body: '<p>After a merge, the distance from the new cluster to every other cluster comes from the two old distances (the Lance–Williams update), so nothing is recomputed from the points.</p>', tex: st.p.link === 'single' ? 'd(A\\cup B,K)=\\min(d_{AK},d_{BK})' : st.p.link === 'complete' ? 'd(A\\cup B,K)=\\max(d_{AK},d_{BK})' : st.p.link === 'average' ? 'd(A\\cup B,K)=\\frac{|A|d_{AK}+|B|d_{BK}}{|A|+|B|}' : 'd(A\\cup B,K)^2=\\frac{(|A|+|K|)d_{AK}^2+(|B|+|K|)d_{BK}^2-|K|d_{AB}^2}{|A|+|B|+|K|}' });
        if (id === 'cut') return card({ title: `${r.cut} clusters`, color: C.purple, body: `<p>The merging stops when k = ${kEff()} clusters remain: that is the cut of the dendrogram.</p>` });
      }
      if (r.key === 'meanshift') {
        const t = Math.min(r.t, r.res.iters), pg = A.msProgress(r.res, t, 5e-4);
        if (id === 'w' || id === 'm' || id === 'move') return card({ title: t ? `Iteration ${t}` : 'Not started', body: '<p>Every point z moves to the kernel-weighted mean of the data around it; click a point on the plane to see its weights.</p>', tex: ['w_j=\\exp\\Big(-\\frac{\\lVert\\mathbf z-\\mathbf x_j\\rVert^2}{2h^2}\\Big),\\qquad m(\\mathbf z)=\\frac{\\sum_j w_j\\mathbf x_j}{\\sum_j w_j}'], rows: [['largest move', t ? F(r.res.shift[t - 1], 5) : '–'], ['settled + still moving', `${pg.settled} + ${pg.moving} = ${n}`]] });
        if (id === 'tol') return card({ title: 'When to stop', color: C.green, body: '<p>The climb stops when no point moves more than 5×10⁻⁴ in one iteration, or after 300 iterations.</p>' });
        if (id === 'modes') return card({ title: METH.meanshift.done(r) ? `${r.res.modes.length} modes` : 'Not there yet', color: C.gold, body: '<p>Points whose climbs end within h/4 of each other share a mode; each mode is a cluster.</p>', rows: METH.meanshift.done(r) ? r.res.modes.map((m, c) => [dotc(c, C), `${m.count} points at ${fmtXY(m.at)}`]) : [] });
      }
      if (r.key === 'spectral') {
        const e = r.emb;
        if (id === 'W' || id === 'L') return card({ title: 'The similarity graph', body: '<p>Every pair of points gets an affinity that falls off with distance; the normalized Laplacian turns the graph into a matrix whose smallest eigenvectors vary slowly within connected groups.</p>', tex: ['W_{ij}=e^{-\\gamma\\lVert\\mathbf x_i-\\mathbf x_j\\rVert^2}\\ (i\\ne j),\\quad d_i=\\sum_j W_{ij}', 'L_{\\text{sym}}=I-D^{-1/2}WD^{-1/2}'] });
        if (id === 'U' || id === 'Y') return card({ title: `The first ${e.k} eigenvectors`, color: C.blue, body: '<p>Each point becomes the row of its entries in these eigenvectors, scaled to length 1. A big gap after the k-th eigenvalue says there are k well-separated groups.</p>', rows: e.vals.slice(0, Math.min(e.vals.length, e.k + 2)).map((v, q) => [`λ${q + 1}${q < e.k ? ' (used)' : ''}`, F(v, 4)]) });
        if (id === 'km' || id === 'out') return card({ title: r.km.phase === 'done' ? `Converged after ${r.km.iter} iterations` : `k-means, iteration ${r.km.iter}`, color: C.teal, body: '<p>Ordinary k-means, run on the embedded rows y instead of the points. Its labels are the clusters on the plane.</p>', rows: r.km.labels ? A.kmStepInfo(null, r.km.labels, null, r.km.C).counts.map((v, c) => [dotc(c, C), `${v} points`]) : [] });
      }
      return null;
    }
    function sdCard(id, C) {
      const g = cmp; if (!g) return { kicker: 'Showdown', title: 'Nothing to compare yet', body: '<p>Both methods need a result.</p>' };
      if (id.startsWith('cell:')) { const [p, q] = id.split(':').slice(1).map(Number); if (!g.N[p] || g.N[p][q] == null) return null; return { kicker: 'Showdown · one cell of the table', title: `${g.N[p][q]} points`, color: C.purple, body: `<p>${g.N[p][q]} points are in cluster ${labName('A', g.ru[p])} of A and in cluster ${labName('B', g.cv[q])} of B (ringed on the plane). ${g.match[q] === g.ru[p] ? 'This is the matched pair for that B cluster, so these points count as agreeing.' : 'This is not the matched pair for that B cluster, so these points count as disagreeing.'}</p>`, tex: `\\binom{${g.N[p][q]}}{2}=${g.N[p][q] * (g.N[p][q] - 1) / 2}\\ \\text{pairs together in both}` }; }
      const base = { kicker: 'Showdown · adjusted Rand index (ARI)', color: C.purple };
      if (id === 'same') return Object.assign(base, { title: `${g.same} pairs together in both`, body: '<p>Count the pairs of points that both methods put in the same cluster: each cell of the table with n points holds n(n − 1)/2 such pairs.</p>', tex: `\\sum_{ij}\\binom{n_{ij}}{2}=${g.same}` });
      if (id === 'sa') return Object.assign(base, { title: `${g.sa} pairs together in A`, body: '<p>The same count for A alone, from the row sums of the table.</p>', tex: `\\sum_i\\binom{a_i}{2}=${g.a.map(v => `\\tbinom{${v}}{2}`).slice(0, 6).join('+')}${g.a.length > 6 ? '+\\dots' : ''}=${g.sa}` });
      if (id === 'sb') return Object.assign(base, { title: `${g.sb} pairs together in B`, body: '<p>The same count for B alone, from the column sums.</p>', tex: `\\sum_j\\binom{b_j}{2}=${g.b.map(v => `\\tbinom{${v}}{2}`).slice(0, 6).join('+')}${g.b.length > 6 ? '+\\dots' : ''}=${g.sb}` });
      if (id === 'exp') return Object.assign(base, { title: `${F(g.expected, 2)} expected by chance`, body: '<p>If B\'s clusters (with the same sizes) were drawn at random, this many pairs would be together in both on average.</p>', tex: `E=\\frac{\\sum_i\\binom{a_i}{2}\\sum_j\\binom{b_j}{2}}{\\binom{n}{2}}=\\frac{${g.sa}\\times ${g.sb}}{${g.total}}=${T.n(g.expected, 3)}` });
      if (id === 'max') return Object.assign(base, { title: `${F(g.max, 2)} at most`, body: '<p>The largest the first count could be, given the two sets of cluster sizes (the average of the two).</p>', tex: `\\max=\\tfrac12\\Big(\\sum_i\\binom{a_i}{2}+\\sum_j\\binom{b_j}{2}\\Big)=\\tfrac12(${g.sa}+${g.sb})=${T.n(g.max, 3)}` });
      return Object.assign(base, { title: `ARI = ${F(g.ari, 3)}`, body: '<p>The ARI measures how far the observed agreement is above chance, as a share of the most it could be. It is 1 when the two clusterings are the same up to renaming, about 0 for unrelated ones, and can be negative. It does not need the clusters to have the same names or even the same number.</p>', tex: `\\text{ARI}=\\frac{${g.same}-${T.n(g.expected, 2)}}{${T.n(g.max, 2)}-${T.n(g.expected, 2)}}=${T.n(g.ari, 4)}`, rows: [['points that disagree (ringed)', `${g.nMismatch} of ${g.n}`]] });
    }

    /* ---------- start ---------- */
    buildStage(); syncRail();
    newData(false);
    const offR = PG.onResize(L.stage, () => { kdeCache = null; sideBySide(); drawAll(); }), offT = PG.onTheme(() => { kdeCache = null; drawAll(); renderMix(); });
    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Pick a method.</b> Each one opens with its finished result. Press <b>Reset</b>, then <b>Step</b> or <b>Play</b>, to watch it happen: k-means and EM move in half-steps (you can also press "Assign points" / "Move centers" or "E-step" / "M-step" yourself), DBSCAN grows clusters one point at a time, agglomerative clustering merges one pair at a time, mean shift moves every point uphill, and spectral clustering runs k-means inside its eigenvector embedding.</li>
<li><b>Use the linked view</b> under the plane: the dendrogram (drag the cut line, hover a merge to ring its points), the k-distance plot (drag the ε line), the eigenvector embedding, the inertia or log-likelihood curve, or the elbow and silhouette chart for k-means (click a k).</li>
<li><b>Inspect.</b> Hover or click any point, center or merge. The Inspector shows the rule and the numbers: distances to every center, responsibilities π N(x | μ, Σ) and their normalization, the ε-neighbor count, the linkage distance of the merge, the mean-shift step, or the eigenvector coordinates. Esc clears the pin.</li>
<li><b>Edit the data.</b> Drag points or centers; choose Paint or Erase to add or remove points; "Place centers" lets you choose the starting centers yourself. Shapes can show the true groups, and the adjusted Rand index (ARI) scores a clustering against them (1 = identical, about 0 = chance).</li>
<li><b>Compare two methods</b> side by side on the same points; the points ringed in black are where they disagree.</li>
<li><b>Modes</b> (the tabs above the lab). <b>Classic</b> is the lab described above. <b>Detective</b>: click a point and a block diagram shows why it sits in its cluster (its distances to every center, its responsibilities, the DBSCAN core test, the merges that grew its cluster, its mean-shift weights or its affinities), with the parts that add up and its silhouette. <b>Storyteller</b>: Replay or Step through the method one stage at a time; the block diagram lights the stage just done, with its real numbers, and the plane follows. <b>Showdown</b>: two methods on the same points, their contingency table, the adjusted Rand index worked out from pair counts, and the points they disagree on. <b>Guess first</b>: predict where a point ends up, whether DBSCAN makes it core, border or noise, how many modes mean shift finds, or whether two points share a cluster; the answer, the scores and the Inspector stay hidden until you answer, and the lab keeps your score.</li>
<li><b>Your data.</b> Choose Iris flowers, Wine cultivars or Breast cancer diagnosis under Real data, or "Your data…" to open a CSV (comma-separated values) file of your own (or drop one on the plane). Pick two number columns, or let the lab take the first two principal components of many. A group column is optional: with one, the shapes show the true groups and the ARI scores the clusters against them. Your table stays in this browser; "Download CSV" saves the points with their clusters.</li></ul>
<h2>Things to try</h2>
<ul><li><b>Stretched blobs, k-means, k = 3, then Gaussian mixture.</b> Why does k-means cut across the cigars while the mixture follows them? Look at the Voronoi cells, then at the ellipses.</li>
<li><b>Blobs, k-means with Random starting centers, k = 3.</b> Press "New seeds" several times and watch the inertia. Switch to k-means++, Reset, and Step through the seeding: where are the halos largest?</li>
<li><b>Smiley, DBSCAN.</b> Drag the ε line in the k-distance plot from low to high. At which ε do the eyes and the mouth separate from the face, and when does everything merge into one cluster?</li>
<li><b>Two moons, agglomerative, single versus Ward linkage, k = 2.</b> Which one follows the moons? Read the dendrogram heights, then click a point to see the merge distance worked out.</li>
<li><b>Circles, spectral clustering, k = 2.</b> Lower γ until the rings mix. Watch the embedding and the eigenvalue gap: when the gap vanishes, the clustering fails.</li>
<li><b>Mean shift on blobs.</b> Move the bandwidth from 0.08 to 0.5: how many modes are there, and why does the count fall as h grows?</li>
<li><b>Gaussian mixture, Click to place</b> all K means inside one blob, set the covariance floor to 10⁻⁶ and step EM: watch the log-likelihood curve climb, never fall.</li></ul>
<p>All the methods are written from scratch for this page and checked against scikit-learn, SciPy and NumPy: k-means centers and inertia, EM parameters and log-likelihoods, DBSCAN labels, merge heights for all four linkages, mean-shift fixed points, the Laplacian eigenvectors, silhouette scores and adjusted Rand indices all match. k-means++ here draws each seed once from D(x)² (scikit-learn also tries a few candidates and keeps the best).</p>`);
    return { destroy() { offR(); offT(); stopStory(); offDrop(); modeBar.destroy(); runner.destroy(); insp.destroy(); cancelAnimationFrame(dsoon); clearTimeout(inspT); body.classList.remove('cu-lab'); } };
  });
})();
