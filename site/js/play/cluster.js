/* Clustering lab (#play-cluster): k-means, Gaussian mixtures (EM), DBSCAN, agglomerative clustering, mean shift and
   spectral clustering on the same points, which you can paint, erase and drag. Every method steps (half-steps for
   k-means and EM), the plane is linked to a side view that depends on the method (dendrogram, k-distance plot,
   eigenvector embedding, likelihood or inertia curve, elbow), and the Inspector explains any point, center or merge
   with the numbers of the current state (cluster-algo.js; the same objects draw the picture). */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.cluster, T = PG.tex, F = PG.fmt;
  const BOX = { x0: -1, x1: 1, y0: -1, y1: 1 };
  const ORDER = ['kmeans', 'gmm', 'dbscan', 'agglo', 'meanshift', 'spectral'];
  const NAME = { kmeans: 'k-means', gmm: 'Gaussian mixture (EM)', dbscan: 'DBSCAN', agglo: 'Agglomerative clustering', meanshift: 'Mean shift', spectral: 'Spectral clustering' };
  const SHORT = { kmeans: 'k-means', gmm: 'Gaussian mixture', dbscan: 'DBSCAN', agglo: 'Agglomerative', meanshift: 'Mean shift', spectral: 'Spectral' };
  const LINK = { single: 'Single', complete: 'Complete', average: 'Average', ward: 'Ward' };
  const USES = { kmeans: ['k', 'init'], gmm: ['k', 'ginit', 'reg'], dbscan: ['eps', 'mp'], agglo: ['link', 'k'], meanshift: ['bw'], spectral: ['g', 'k'] };
  const KMAX = 12, NMAX = 600;
  const num = (v, lo, hi, d) => { const x = +v; return v == null || v === '' || !isFinite(x) ? d : Math.min(hi, Math.max(lo, x)); };

  PG.register('cluster', function (body, api) {
    const P = api.params;
    const st = {
      data: A.DATASETS[P.d] || P.d === 'draw' ? P.d : 'blobs', n: Math.round(num(P.n, 30, 400, 240)), noise: num(P.noise, 0, 1, 0.3), seed: Math.round(num(P.seed, 1, 1e6, 1)),
      view: P.view === 'two' ? 'two' : 'one', A: ORDER.includes(P.m) ? P.m : 'kmeans', B: ORDER.includes(P.mb) ? P.mb : 'dbscan',
      p: {
        k: Math.round(num(P.k, 1, KMAX, 3)), init: ['random', 'plusplus', 'click'].includes(P.init) ? P.init : 'plusplus', ginit: P.ginit === 'click' ? 'click' : 'plusplus',
        reg: num(P.reg, 1e-6, 0.1, 1e-3), eps: num(P.eps, 0.02, 0.4, 0.1), mp: Math.round(num(P.mp, 1, 20, 5)), link: LINK[P.link] ? P.link : 'ward',
        bw: num(P.bw, 0.04, 0.6, 0.2), g: num(P.g, 1, 400, 40), side: P.side === 'elbow' ? 'elbow' : 'curve', ax: ['01', '12', '02'].includes(P.ax) ? P.ax : '01'
      },
      mode: 'inspect', show: { regions: true, truth: false, traj: true }
    };
    let X = [], Yt = [], ver = 0;
    const R = { A: null, B: null }, labs = { A: [], B: [] }, mets = { A: null, B: null };
    let dragI = -1, dragC = null, dragging = false, editing = false, lastPaint = null, cutDrag = false, epsDrag = false;
    let elbowCache = null, kdeCache = null, lastSave = '', inspT = 0;
    // while playing, the Inspector (and its MathJax) is refreshed at most every 120 ms
    const refreshInsp = () => { if (runner.playing()) { if (!inspT) inspT = setTimeout(() => { inspT = 0; insp.refresh(); }, 120); } else insp.refresh(); };

    /* ---------- layout ---------- */
    const L = PG.layout(body);
    const gData = PG.ui.group(L.rail, 'Data');
    PG.ui.select(gData, { label: 'Dataset', value: st.data, options: Object.entries(A.DATASETS).concat([['draw', 'Paint your own (empty)']]), onChange: v => { st.data = v; newData(true); } });
    const sN = PG.ui.slider(gData, { label: 'Points', min: 30, max: 400, step: 10, value: st.n, onChange: v => { st.n = v; newData(false); } });
    PG.ui.slider(gData, { label: 'Noise (jitter)', min: 0, max: 1, step: 0.05, value: st.noise, fmt: v => v.toFixed(2), onChange: v => { st.noise = v; newData(false); } });
    PG.ui.buttons(gData, [{ label: 'New sample', onClick: () => { st.seed++; newData(false); } }]);
    const segMode = PG.ui.seg(gData, { label: 'Clicking the plane', value: 'inspect', options: [['inspect', 'Inspect', 'Click to explain; drag a point or a center to move it'], ['paint', 'Paint', 'Click or drag to add points'], ['erase', 'Erase', 'Drag over points to remove them'], ['place', 'Place centers', 'Click to place the k-means centers or the Gaussian means yourself']], onChange: v => { st.mode = v; drawAll(); } });
    const gView = PG.ui.group(L.rail, 'View');
    PG.ui.seg(gView, { value: st.view, options: [['one', 'One method + linked view'], ['two', 'Compare two methods']], onChange: v => { st.view = v; insp.pin(null); if (v === 'two') newRun('B'); buildStage(); syncRail(); after(); } });
    const gA = PG.ui.group(L.rail, 'Method'), gB = PG.ui.group(L.rail, 'Method B');
    const gRun = PG.ui.group(L.rail, 'Run');
    const gShow = PG.ui.group(L.rail, 'Show');
    PG.ui.check(gShow, { label: 'Regions (Voronoi cells, Gaussian responsibilities, ε-disks, density)', value: true, onChange: v => { st.show.regions = v; drawAll(); } });
    PG.ui.check(gShow, { label: 'Shapes show the true groups', value: false, onChange: v => { st.show.truth = v; drawAll(); } });
    PG.ui.check(gShow, { label: 'Mean-shift trajectories', value: true, onChange: v => { st.show.traj = v; drawAll(); } });
    const met = PG.ui.metrics(L.rail, ['Inertia', 'Log-likelihood', 'Silhouette', 'Clusters', 'ARI vs truth']);
    const metNote = PG.ui.note(L.rail, '');
    const ctl = { A: {}, B: {} };

    if (!document.getElementById('cluster-style')) {
      const s = document.createElement('style'); s.id = 'cluster-style';
      s.textContent = '.pg-stage.cu-one{grid-template-rows:minmax(0,1.65fr) minmax(0,1fr)}.pg-stage.cu-two{grid-template-columns:1fr 1fr}'
        + '.cu-dot{color:var(--c);font:700 1em var(--ui);white-space:nowrap}.cu-bar{display:inline-block;height:.6em;background:var(--c);border-radius:2px;vertical-align:middle;margin-right:.3em}'
        + '.cu-two{border-top:2px solid var(--line);margin-top:.8em;padding-top:.5em}.cu-hi td,.cu-hi th{font-weight:700;color:var(--ink)}'
        + '@media (max-width:760px){.pg-stage.cu-one{grid-template-rows:auto auto}.pg-stage.cu-two{grid-template-columns:1fr}.pg-stage.cu-one .pg-cv+.pg-cv{min-height:62vw}}';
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
        r.C = []; r.labels = null; r.D = null; r.prevC = null; r.hist = []; r.histKind = []; r.iter = 0; r.rng = rngFor(r); r.lastPick = -1; r.changed = null; r.upd = false;
        r.init = init; r.phase = init === 'click' ? 'place' : 'seed';
        r.probs = r.phase === 'seed' ? A.seedProbs(Pts, [], init) : null;
      },
      seedOne(r, Pts, k) {
        const meth = r.init === 'random' ? 'random' : 'plusplus', p = A.seedProbs(Pts, r.C, meth), i = A.sample(p, r.rng());
        r.lastPick = i; r.lastP = p[i]; r.lastProbs = p; r.C.push(Pts[i].slice());
        if (r.C.length >= Math.min(k, Pts.length)) { r.phase = 'assign'; r.probs = null; } else r.probs = A.seedProbs(Pts, r.C, meth);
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
          r.G = null; r.GE = null; r.R = null; r.hist = []; r.iter = 0; r.means = []; r.rng = rngFor(r); r.ll = NaN; r.mSince = false;
          if (st.p.ginit === 'click' || !X.length) { r.phase = 'place'; return; }
          r.G = A.gmmInit(X, A.seed(X, kEff(), 'plusplus', r.rng).C); r.phase = 'E';
        },
        E(r) {
          const e = A.gmmE(X, r.G), prev = r.hist.length ? r.hist[r.hist.length - 1] : null;
          r.R = e.R; r.lp = e.lp; r.ll = e.ll; r.GE = r.G; r.hist.push(e.ll);
          r.phase = prev != null && r.mSince && Math.abs(e.ll - prev) < 1e-5 * X.length ? 'done' : 'M'; r.mSince = false;
        },
        M(r) { r.prevG = r.G; r.G = A.gmmM(X, r.R, st.p.reg); r.iter++; r.phase = 'E'; r.mSince = true; },
        step(r) {
          if (!X.length) return false;
          if (r.phase === 'place') { const ms = r.means.slice(); while (ms.length < kEff()) { const p = A.seedProbs(X, ms, 'plusplus'); ms.push(X[A.sample(p, r.rng())].slice()); } r.G = A.gmmInit(X, ms); r.phase = 'E'; return true; }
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

    function newRun(slot) { const r = { slot, key: st[slot], reseed: 0 }; METH[r.key].reset(r); METH[r.key].toEnd(r); R[slot] = r; }
    const slots = () => (st.view === 'two' ? ['A', 'B'] : ['A']);

    /* ---------- data ---------- */
    function newData(preset) {
      if (st.data === 'draw') { X = []; Yt = []; }
      else { const D = A.makeData(st.data, { n: st.n, noise: st.noise, seed: st.seed }); X = D.X; Yt = D.y ? D.y : X.map(() => null); if (preset && D.k > 1) setK(D.k); }
      insp.pin(null); ver++; elbowCache = null; kdeCache = null;
      ['A', 'B'].forEach(s => { if (s === 'A' || st.view === 'two' || R[s]) newRun(s); });
      after();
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
      const o = { d: st.data, n: st.n, noise: st.noise, seed: st.seed, view: st.view, m: st.A };
      if (st.view === 'two') o.mb = st.B;
      const used = new Set(slots().flatMap(s => USES[st[s]]));
      for (const k of used) o[k] = st.p[k];
      if (st.A === 'kmeans' && st.view === 'one') o.side = st.p.side;
      if (st.A === 'spectral' && st.view === 'one') o.ax = st.p.ax;
      const js = JSON.stringify(o); if (js !== lastSave) { lastSave = js; api.save(o); }
    }

    /* ---------- after every change: labels, metrics, picture, Inspector ---------- */
    function after(live) {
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
      const pn = insp.pinned;
      if (pn && ((pn.kind === 'cen' && (!R[pn.slot] || !centersOf(R[pn.slot])[pn.c])) || (pn.kind === 'pt' && !X[pn.id]) || (pn.kind === 'node' && !(R.A && R.A.key === 'agglo' && R.A.L.members[pn.id])))) insp.pin(null);
      metrics(); save(); drawAll(); refreshInsp();
      runner.info(slots().map(s => (st.view === 'two' ? s + ': ' : '') + (R[s] ? METH[R[s].key].status(R[s]) : '')).join('  |  '));
    }
    function metrics() {
      const m = mets.A; if (!m) return;
      const r = R.A;
      met.set(isFinite(m.inertia) ? F(m.inertia, 3) : '–', isFinite(m.ll) ? F(m.ll, 1) : '–', isFinite(m.sil.mean) ? F(m.sil.mean, 3) : '–',
        m.clusters ? String(m.clusters) + (m.noise && r.key === 'dbscan' ? ` +${m.noise}` : '') : '–', !hasTruth() ? 'no truth' : isFinite(m.ari) ? F(m.ari, 3) : '–');
      let note = `${X.length} points. `;
      if (r.key === 'dbscan' && m.noise) note += `"+${m.noise}" counts noise points; the silhouette leaves them out and the adjusted Rand index (ARI) treats them as one more group. `;
      if (r.key === 'gmm') note += 'Log-likelihood: Σ log p(xᵢ) at the last E-step. ';
      if (st.view === 'two' && mets.B) {
        const b = mets.B, la = labs.A, lb = labs.B;
        const agree = la.length === X.length && lb.length === X.length && X.length > 1 ? A.ari(la, lb) : NaN;
        note += `Method B (${SHORT[st.B]}): ${b.clusters} clusters, silhouette ${F(b.sil.mean, 3)}, ARI vs truth ${hasTruth() ? F(b.ari, 3) : 'n/a'}. Agreement of A and B: ARI ${F(agree, 3)}; ringed points sit in different clusters after matching each B cluster to the A cluster it overlaps most.`;
      }
      metNote.textContent = note;
    }

    /* ---------- rail: method controls ---------- */
    const logS = (g, o) => PG.ui.slider(g, Object.assign({ min: Math.round(Math.log10(o.lo) * 20), max: Math.round(Math.log10(o.hi) * 20), step: 1, map: v => +Math.pow(10, v / 20).toPrecision(2), unmap: v => Math.round(Math.log10(v) * 20) }, o));
    function methodControls(slot) {
      const g = slot === 'A' ? gA : gB, key = st[slot], c = (ctl[slot] = {});
      g.innerHTML = '';
      PG.el(g, 'h3', 'pg-gh', st.view === 'two' ? 'Method ' + slot : 'Method');
      PG.ui.select(g, { label: 'Method', value: key, options: ORDER.map(k => [k, NAME[k]]), onChange: v => { st[slot] = v; insp.pin(null); newRun(slot); methodControls(slot); after(); } });
      const kLabel = key === 'agglo' ? 'Clusters k (where the tree is cut)' : key === 'gmm' ? 'Components K' : 'Clusters k';
      if (USES[key].includes('k')) c.k = PG.ui.slider(g, { label: kLabel, min: 1, max: KMAX, value: st.p.k, onInput: v => setP('k', v, slot) });
      if (key === 'kmeans') {
        PG.ui.seg(g, { label: 'Starting centers', value: st.p.init, options: [['random', 'Random'], ['plusplus', 'k-means++', 'Each new center is drawn with probability ∝ D(x)², the squared distance to the nearest chosen center'], ['click', 'Click to place']], onChange: v => setP('init', v, slot) });
        PG.ui.buttons(g, [{ label: 'Assign points', title: 'Half-step 1: every point joins its nearest center', onClick: () => halfStep(slot, 'assign') }, { label: 'Move centers', title: 'Half-step 2: every center moves to the mean of its points', onClick: () => halfStep(slot, 'update') }, { label: 'New seeds', onClick: () => reseed(slot) }]);
        if (st.view === 'one' && slot === 'A') PG.ui.seg(g, { label: 'Linked view', value: st.p.side, options: [['curve', 'Inertia per half-step'], ['elbow', 'Elbow and silhouette vs k']], onChange: v => { st.p.side = v; save(); drawAll(); } });
      }
      if (key === 'gmm') {
        PG.ui.seg(g, { label: 'Starting means', value: st.p.ginit, options: [['plusplus', 'k-means++ seeds'], ['click', 'Click to place']], onChange: v => setP('ginit', v, slot) });
        logS(g, { label: 'Covariance floor (added to the diagonal)', lo: 1e-6, hi: 0.1, value: st.p.reg, fmt: v => v.toExponential(0), onChange: v => setP('reg', v, slot) });
        PG.ui.buttons(g, [{ label: 'E-step', title: 'Recompute the responsibilities from the current parameters', onClick: () => halfStep(slot, 'E') }, { label: 'M-step', title: 'Refit weights, means and covariances from the responsibilities', onClick: () => halfStep(slot, 'M') }, { label: 'New seeds', onClick: () => reseed(slot) }]);
      }
      if (key === 'dbscan') {
        c.eps = PG.ui.slider(g, { label: 'Radius ε', min: 0.02, max: 0.4, step: 0.005, value: st.p.eps, fmt: v => v.toFixed(3), onInput: v => setP('eps', v, slot) });
        PG.ui.slider(g, { label: 'minPts (the point itself counts)', min: 1, max: 20, value: st.p.mp, onInput: v => setP('mp', v, slot) });
        PG.ui.note(g, slot === 'A' && st.view === 'one' ? 'Drag the ε line in the k-distance plot below the plane. Press Reset, then Step, to watch the clusters grow point by point.' : 'Press Reset, then Step, to watch the clusters grow point by point.');
      }
      if (key === 'agglo') {
        PG.ui.seg(g, { label: 'Linkage', value: st.p.link, options: Object.entries(LINK), onChange: v => setP('link', v, slot) });
        PG.ui.note(g, slot === 'A' && st.view === 'one' ? 'Drag the dashed cut line in the dendrogram, or press Reset and Step to merge one pair at a time.' : 'Press Reset and Step to merge one pair at a time.');
      }
      if (key === 'meanshift') {
        PG.ui.slider(g, { label: 'Bandwidth h (Gaussian kernel)', min: 0.04, max: 0.6, step: 0.01, value: st.p.bw, fmt: v => v.toFixed(2), onChange: v => setP('bw', v, slot) });
        PG.ui.note(g, 'Press Reset, then Play, to watch every point climb the density to its mode.');
      }
      if (key === 'spectral') {
        logS(g, { label: 'Affinity width γ in e^(−γ d²)', lo: 1, hi: 400, value: st.p.g, fmt: v => (v >= 10 ? v.toFixed(0) : v.toPrecision(2)), onChange: v => setP('g', v, slot) });
        if (st.view === 'one' && slot === 'A') PG.ui.seg(g, { label: 'Embedding axes shown', value: st.p.ax, options: [['01', 'u₁, u₂'], ['12', 'u₂, u₃'], ['02', 'u₁, u₃']], onChange: v => { st.p.ax = v; save(); drawAll(); } });
        PG.ui.buttons(g, [{ label: 'New seeds', title: 'New k-means++ seeds in the embedding', onClick: () => reseed(slot) }]);
      }
    }
    function syncRail() { gB.hidden = st.view !== 'two'; methodControls('A'); if (st.view === 'two') methodControls('B'); }
    function setP(key, v, from) {
      st.p[key] = v;
      slots().forEach(s => { const r = R[s]; if (r && USES[r.key].includes(key)) apply(r, key); });
      if (st.view === 'two') { const o = from === 'A' ? 'B' : 'A'; if (USES[st[o]].includes(key)) methodControls(o); }
      if (key === 'init' && v === 'click' || key === 'ginit' && v === 'click') segMode.set('place');
      after();
    }
    function apply(r, key) {
      const mth = METH[r.key];
      if (r.key === 'agglo') { if (key === 'link') mth.compute(r); r.cut = Math.min(X.length, kEff()); return; }
      if (r.key === 'dbscan') { mth.refresh(r); return; }
      mth.reset(r); mth.toEnd(r);
    }
    function reseed(slot) { const r = R[slot]; if (!r) return; r.reseed++; METH[r.key].reset(r); METH[r.key].toEnd(r); after(); }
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

    /* ---------- stage: the plane(s) and the linked side view ---------- */
    let cvs = [], side = null, hit = {};
    function buildStage() {
      L.stage.innerHTML = ''; cvs = []; side = null;
      L.stage.className = 'pg-stage cu-' + st.view;
      slots().forEach(s => { const c = PG.canvas(L.stage, { label: 'The plane: points colored by cluster', drag: true }); cvs.push({ c, slot: s }); attachPlane(c, s); });
      if (st.view === 'one') { side = PG.canvas(L.stage, { label: 'Linked view for the chosen method', drag: true }); attachSide(side); }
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
      regions(ctx, v, C, r);
      ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(v.X(-1), v.Y(1), v.X(1) - v.X(-1), v.Y(-1) - v.Y(1));
      const sel = insp.active(), selPt = sel && sel.kind === 'pt' && X[sel.id] ? sel.id : -1, rad = st.view === 'two' ? 3.6 : 4.3;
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
      const B = st.view === 'two' && !editing ? matchBtoA() : null;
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
        if (r.key === 'dbscan' && sel && sel.kind === 'pt' && X[sel.id]) { const x = X[sel.id]; ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), st.p.eps * v.sx, 0, 7); ctx.strokeStyle = C.purple; ctx.lineWidth = 1.8; ctx.setLineDash([4, 3]); ctx.stroke(); ctx.setLineDash([]); }
        if (sel && sel.kind === 'node' && R.A && R.A.key === 'agglo' && R.A.L && R.A.L.members[sel.id] && slot === 'A') R.A.L.members[sel.id].forEach(i => { if (!X[i]) return; ctx.beginPath(); ctx.arc(...pr(i), rad + 3.5, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.6; ctx.stroke(); });
        if (sel && sel.kind === 'cen' && sel.slot === slot) { const m = centersOf(r)[sel.c]; if (m) { ctx.beginPath(); ctx.arc(v.X(m[0]), v.Y(m[1]), 15, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.stroke(); } }
      }
      if (selPt >= 0 || dragI >= 0) { const i = dragI >= 0 ? dragI : selPt; if (X[i]) { ctx.beginPath(); ctx.arc(...pr(i), rad + 6, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.stroke(); } }
      // captions
      if (st.view === 'two') PG.text(ctx, `${slot} · ${SHORT[r.key]}`, 10, 14, { C, bold: true, size: 12.5, halo: true });
      let hint = '';
      if (!X.length) hint = 'No points: choose Paint and click or drag on the plane.';
      else if (st.mode === 'place' && (r.key === 'kmeans' || r.key === 'gmm')) hint = 'Place centers: click to add one (up to k), or to move the nearest one.';
      else if (r.key === 'kmeans' && r.phase === 'place') hint = `Click to place ${kEff() - r.C.length} more center${kEff() - r.C.length === 1 ? '' : 's'} (or press Step to seed them).`;
      else if (r.key === 'gmm' && r.phase === 'place') hint = `Click to place ${kEff() - r.means.length} more mean${kEff() - r.means.length === 1 ? '' : 's'} (or press Step to seed them).`;
      else if (st.mode === 'paint') hint = 'Paint: click or drag to add points.';
      else if (st.mode === 'erase') hint = 'Erase: drag over points to remove them.';
      if (hint) PG.text(ctx, hint, v.w / 2, v.h - 12, { C, align: 'center', size: 12, halo: true, color: C.ink2 });
    }
    // greedy matching of B's clusters to A's (largest overlap): returns true for points whose clusters disagree
    function matchBtoA() {
      const la = labs.A, lb = labs.B; if (la.length !== X.length || lb.length !== X.length) return null;
      const cnt = new Map(); X.forEach((_, i) => { const k = lb[i] + '|' + la[i]; cnt.set(k, (cnt.get(k) || 0) + 1); });
      const best = new Map(); cnt.forEach((n, k) => { const [b, a] = k.split('|').map(Number); if (!best.has(b) || n > best.get(b)[1]) best.set(b, [a, n]); });
      return X.map((_, i) => best.get(lb[i])[0] !== la[i]);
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
      if (sub) PG.text(ctx, sub, w - 10, 13, { C, size: 11, align: 'right', color: C.ink2 });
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
    function addPoint(x) { if (X.length >= NMAX) return; X.push(x.slice()); Yt.push(null); }
    function eraseAt(x) { for (let i = X.length - 1; i >= 0; i--) if (M.dist2(X[i], x) < 0.0036) { X.splice(i, 1); Yt.splice(i, 1); } }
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
        if (r.C.length < kEff()) { r.C.push(x.slice()); r.init = 'click'; if (r.C.length >= kEff()) { r.phase = 'assign'; r.probs = null; } }
        else { let b = 0; r.C.forEach((m, j) => { if (M.dist2(m, x) < M.dist2(r.C[b], x)) b = j; }); moveCenter(slot, b, x); }
      } else if (r.key === 'gmm') {
        if (st.p.ginit !== 'click') { st.p.ginit = 'click'; methodControls(slot); METH.gmm.reset(r); }
        if (!r.G) { r.means.push(x.slice()); if (r.means.length >= kEff()) { r.G = A.gmmInit(X, r.means); r.phase = 'E'; } }
        else { let b = 0; r.G.mu.forEach((m, j) => { if (M.dist2(m, x) < M.dist2(r.G.mu[b], x)) b = j; }); moveCenter(slot, b, x); }
      } else return;
      after();
    }
    function attachPlane(c, slot) {
      const el = c.el;
      PG.pointer(el, {
        down: p => {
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
          if (dragI >= 0) { dragging = true; X[dragI] = t.x; dataChanged(true); }
        },
        up: () => {
          if (editing) { editing = false; lastPaint = null; dataChanged(false); return; }
          if (dragC) { const d = dragC; dragC = null; if (dragging) { dragging = false; after(); insp.pin({ kind: 'cen', id: d.slot + d.c, slot: d.slot, c: d.c }); } return; }
          if (dragI >= 0) { const i = dragI; dragI = -1; if (dragging) { dragging = false; dataChanged(false); insp.pin({ kind: 'pt', id: i }); } }
        },
        click: p => {
          const t = toData(c, p); if (!t.inside) return;
          if (st.mode === 'place') { placeCenter(slot, t.x); return; }
          if (st.mode !== 'inspect') return;
          const j = nearestCen(c, slot, p);
          if (j >= 0) { insp.toggle({ kind: 'cen', id: slot + j, slot, c: j }); drawAll(); return; }
          const i = nearestPt(c, p, 9);
          if (i >= 0) insp.toggle({ kind: 'pt', id: i }); else insp.pin(null);
          drawAll();
        },
        hover: p => {
          if (st.mode !== 'inspect') { el.style.cursor = st.mode === 'place' ? 'copy' : 'crosshair'; return; }
          const j = nearestCen(c, slot, p), i = j >= 0 ? -1 : nearestPt(c, p, 9);
          insp.hover(j >= 0 ? { kind: 'cen', id: slot + j, slot, c: j } : i >= 0 ? { kind: 'pt', id: i } : null);
          el.style.cursor = j >= 0 || i >= 0 ? 'grab' : 'default';
          if (insp.pinned == null) drawSoon();
        },
        leave: () => { insp.hover(null); if (insp.pinned == null) drawSoon(); }
      });
      el.addEventListener('keydown', e => {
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
    const insp = PG.inspector(L.insp, {
      same: (a, b) => a && b && a.kind === b.kind && a.id === b.id,
      idle: () => {
        const r = R.A; if (!r) return null;
        const c = IDLE[r.key](); c.kicker = NAME[r.key]; c.title = 'How it works';
        c.foot = `<b>Now:</b> ${METH[r.key].status(r)}. Click a point${r.key === 'kmeans' || r.key === 'gmm' ? ' or a center' : ''}${r.key === 'agglo' ? ' or a merge in the dendrogram' : ''} to see the numbers behind it. Drag points to move them.`;
        return c;
      },
      explain: sel => {
        const C = PG.col();
        if (sel.kind === 'cen') return explainCenter(sel, C);
        if (sel.kind === 'node') {
          const r = R.A; if (!r || r.key !== 'agglo' || !r.L.members[sel.id] || sel.id < X.length) return null;
          const s = sel.id - X.length; if (!r.L.Z[s]) return null;
          const c = mergeCard(r, s, C, false), done = s < X.length - r.cut;
          return Object.assign(c, { kicker: `Dendrogram node · merge ${s + 1}`, title: `${r.L.Z[s][3]} points, height ${F(r.L.Z[s][2], 3)}`, color: C.purple, body: c.body + `<p>${done ? 'This merge is below the cut, so it is done in the current clustering.' : 'This merge is above the cut, so its two parts are still separate clusters.'}</p>` });
        }
        if (sel.kind !== 'pt' || !X[sel.id]) return null;
        const i = sel.id, x = X[i], ss = slots().filter(s => R[s]);
        const kicker = `Point #${i} at (${F(x[0], 2)}, ${F(x[1], 2)})${Yt[i] != null ? ` · true group ${Yt[i] + 1}` : ''}`;
        const parts = ss.map(s => explainPoint(s, i, C));
        if (parts.length === 1) return Object.assign({ kicker, title: lab('A', i) >= 0 ? `Cluster ${lab('A', i) + 1}` : 'No cluster', color: cc(lab('A', i), C) }, parts[0]);
        const html = parts.map((p, q) => `<div class="${q ? 'cu-two' : ''}">${p.body || ''}${(Array.isArray(p.tex) ? p.tex : p.tex ? [p.tex] : []).map(t => `<div class="pg-ieq">$$${t}$$</div>`).join('')}${p.rows && p.rows.length ? `<table class="pg-irows">${p.rows.map(rw => `<tr><th>${rw[0]}</th><td>${rw[1]}</td></tr>`).join('')}</table>` : ''}</div>`).join('');
        const cn = l => (l >= 0 ? `cluster ${l + 1}` : 'no cluster');
        return { kicker, title: `A: ${cn(lab('A', i))} · B: ${cn(lab('B', i))}`, body: html, color: C.purple };
      },
      onPin: () => drawAll()
    });

    /* ---------- start ---------- */
    buildStage(); syncRail();
    newData(false);
    const offR = PG.onResize(L.stage, () => { kdeCache = null; drawAll(); }), offT = PG.onTheme(() => { kdeCache = null; drawAll(); });
    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Pick a method.</b> Each one opens with its finished result. Press <b>Reset</b>, then <b>Step</b> or <b>Play</b>, to watch it happen: k-means and EM move in half-steps (you can also press "Assign points" / "Move centers" or "E-step" / "M-step" yourself), DBSCAN grows clusters one point at a time, agglomerative clustering merges one pair at a time, mean shift moves every point uphill, and spectral clustering runs k-means inside its eigenvector embedding.</li>
<li><b>Use the linked view</b> under the plane: the dendrogram (drag the cut line, hover a merge to ring its points), the k-distance plot (drag the ε line), the eigenvector embedding, the inertia or log-likelihood curve, or the elbow and silhouette chart for k-means (click a k).</li>
<li><b>Inspect.</b> Hover or click any point, center or merge. The Inspector shows the rule and the numbers: distances to every center, responsibilities π N(x | μ, Σ) and their normalization, the ε-neighbor count, the linkage distance of the merge, the mean-shift step, or the eigenvector coordinates. Esc clears the pin.</li>
<li><b>Edit the data.</b> Drag points or centers; choose Paint or Erase to add or remove points; "Place centers" lets you choose the starting centers yourself. Shapes can show the true groups, and the adjusted Rand index (ARI) scores a clustering against them (1 = identical, about 0 = chance).</li>
<li><b>Compare two methods</b> side by side on the same points; the points ringed in black are where they disagree.</li></ul>
<h2>Things to try</h2>
<ul><li><b>Stretched blobs, k-means, k = 3, then Gaussian mixture.</b> Why does k-means cut across the cigars while the mixture follows them? Look at the Voronoi cells, then at the ellipses.</li>
<li><b>Blobs, k-means with Random starting centers, k = 3.</b> Press "New seeds" several times and watch the inertia. Switch to k-means++, Reset, and Step through the seeding: where are the halos largest?</li>
<li><b>Smiley, DBSCAN.</b> Drag the ε line in the k-distance plot from low to high. At which ε do the eyes and the mouth separate from the face, and when does everything merge into one cluster?</li>
<li><b>Two moons, agglomerative, single versus Ward linkage, k = 2.</b> Which one follows the moons? Read the dendrogram heights, then click a point to see the merge distance worked out.</li>
<li><b>Circles, spectral clustering, k = 2.</b> Lower γ until the rings mix. Watch the embedding and the eigenvalue gap: when the gap vanishes, the clustering fails.</li>
<li><b>Mean shift on blobs.</b> Move the bandwidth from 0.08 to 0.5: how many modes are there, and why does the count fall as h grows?</li>
<li><b>Gaussian mixture, Click to place</b> all K means inside one blob, set the covariance floor to 10⁻⁶ and step EM: watch the log-likelihood curve climb, never fall.</li></ul>
<p>All the methods are written from scratch for this page and checked against scikit-learn, SciPy and NumPy: k-means centers and inertia, EM parameters and log-likelihoods, DBSCAN labels, merge heights for all four linkages, mean-shift fixed points, the Laplacian eigenvectors, silhouette scores and adjusted Rand indices all match. k-means++ here draws each seed once from D(x)² (scikit-learn also tries a few candidates and keeps the best).</p>`);
    return { destroy() { offR(); offT(); runner.destroy(); insp.destroy(); cancelAnimationFrame(dsoon); clearTimeout(inspT); } };
  });
})();
