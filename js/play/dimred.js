/* Dimensionality reduction lab (#play-dimred): PCA, classical MDS, Isomap and t-SNE on the same data.
   A rotatable 3-D view of the original data, a large view of the chosen method, small multiples of all four, and a
   detail strip (scree and reconstructions, Shepard diagrams, geodesics, the KL curve). Brushing is linked across
   every view. The Inspector explains a point (its neighbors kept, lost and new, plus the method's own numbers), a
   brushed group, or a principal component, from the same fitted objects that draw the picture (dimred-algo.js).
   Modes (tab bar above the lab): Classic (as above), Detective (the chosen method's pipeline as a block diagram with
   the real numbers for one point, and the parts that add up to its place on the map), Storyteller (the pipeline one
   stage at a time; for t-SNE on through the optimization), Showdown (two methods side by side, which neighbors each
   keeps) and Guess first (which method keeps the most neighbors?). "Your data" reads a table: every number column,
   standardized, is the high-dimensional data. */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.dimred, T = PG.tex, F = PG.fmt, esc = PG.esc;
  const METHODS = ['pca', 'mds', 'iso', 'tsne'];
  const NAME = { pca: 'PCA', mds: 'Classical MDS', iso: 'Isomap', tsne: 't-SNE' };
  const LONG = { pca: 'Principal component analysis (PCA)', mds: 'Classical multidimensional scaling (MDS)', iso: 'Isomap (isometric mapping)', tsne: 't-distributed stochastic neighbor embedding (t-SNE)' };
  const MCOL = { pca: 'blue', mds: 'teal', iso: 'purple', tsne: 'orange' };   // one palette color per method (panels, buttons)
  const KT = 10, MAXIT = 1000, EXIT = 100;   // trustworthiness k, t-SNE iterations, early-exaggeration iterations
  const SNAP = [0, 1, 10, 25, 50, 100, 250, 500, 1000];   // t-SNE iterations kept as snapshots for the Storyteller
  const MINROWS = 40, MAXROWS = 500;   // a table needs enough rows for k = 30 neighbors and trustworthiness with k = 10
  const clampN = v => Math.max(150, Math.min(500, Math.round(v / 50) * 50));
  const trunc = (s, n) => (s.length > n ? s.slice(0, n - 1) + '…' : s);
  // real tables for "Your data" (UCI Machine Learning Repository, CC BY 4.0; see tools/make_sample_data.py)
  const SAMPLES = [
    { id: 'iris', name: 'Iris flowers', file: 'data/samples/iris.csv', about: '150 flowers, 4 measurements, 3 species', spec: { kind: 'points', label: 4, x: 'pca' },
      cite: 'Fisher, R. (1936). Iris. UCI Machine Learning Repository, <a href="https://doi.org/10.24432/C56C76" target="_blank" rel="noopener">doi:10.24432/C56C76</a>, CC BY 4.0; the copy bundled with scikit-learn, column names lightly edited.' },
    { id: 'wine', name: 'Wine cultivars', file: 'data/samples/wine.csv', about: '178 wines, 13 chemical measurements, 3 cultivars', spec: { kind: 'points', label: 13, x: 'pca' },
      cite: 'Aeberhard, S. and Forina, M. (1992). Wine. UCI Machine Learning Repository, <a href="https://doi.org/10.24432/C5PC7J" target="_blank" rel="noopener">doi:10.24432/C5PC7J</a>, CC BY 4.0; the copy bundled with scikit-learn, column names lightly edited.' },
    { id: 'cancer', name: 'Breast cancer diagnosis', file: 'data/samples/breast-cancer.csv', about: '569 tumors, 30 cell measurements, benign or malignant', spec: { kind: 'points', label: 30, x: 'pca' },
      cite: 'Wolberg, W., Mangasarian, O., Street, N. and Street, W. (1993). Breast Cancer Wisconsin (Diagnostic). UCI Machine Learning Repository, <a href="https://doi.org/10.24432/C5DW2B" target="_blank" rel="noopener">doi:10.24432/C5DW2B</a>, CC BY 4.0; the copy bundled with scikit-learn, column names lightly edited.' }
  ];
  const hasData = () => !!(PG.data && PG.data.open && window.PGA && window.PGA.data);
  const isExt = d => d === 'own' || SAMPLES.some(s => s.id === d);
  // the modes: [key, tab label, one line shown above the panel (and as the tab's tooltip)]
  const MIXES = [
    ['classic', 'Classic', 'The lab as it was: the 3-D view, the chosen map, all four maps and the detail strip.'],
    ['detective', 'Detective', 'Click a point in either view. The block diagram shows how the chosen method computes its place on the map, with the real numbers; the bars below show the parts that add up to it. Click any box or bar for its math.'],
    ['story', 'Storyteller', 'Press Replay: the chosen method runs one stage at a time, in the diagram and in the pictures, and the Inspector narrates each stage. For t-SNE the steps go on through the optimization.'],
    ['showdown', 'Showdown', 'Two methods on the same data, side by side. Compare their scores, see which neighbors of the chosen point each one keeps, and find the points where they disagree most. Choose the rival under "Rival method".'],
    ['guess', 'Guess first', 'The maps and the scores are hidden. Rotate the data, guess which method keeps the most neighbors (the highest trustworthiness), then see the maps.']
  ];
  // the boxes of each method's block diagram: [id, label, palette color]
  const BOXES = {
    pca: [['x', 'Data x', 'slate'], ['mu', 'Center x − μ', 'blue'], ['S', 'Covariance S', 'teal'], ['eig', 'Eigenvectors', 'gold'], ['z', 'Project z', 'purple'], ['y', 'Map', 'blue']],
    mds: [['x', 'Data x', 'slate'], ['dist', 'Distances δ', 'teal'], ['d2', 'Square δ²', 'teal'], ['B', 'Center B', 'purple'], ['eig', 'Eigenvectors', 'gold'], ['y', 'Map', 'teal']],
    iso: [['x', 'Data x', 'slate'], ['knn', 'k-NN graph', 'green'], ['geo', 'Geodesics', 'purple'], ['B', 'Center B', 'purple'], ['eig', 'Eigenvectors', 'gold'], ['y', 'Map', 'purple']],
    tsne: [['x', 'Data x', 'slate'], ['d2', 'Distances²', 'teal'], ['sigma', 'Widths σᵢ', 'gold'], ['p', 'P: pᵢⱼ', 'teal'], ['y', 'Map Y', 'orange'], ['q', 'Q: qᵢⱼ', 'orange'], ['kl', 'KL(P‖Q)', 'rose'], ['grad', 'Gradient', 'purple'], ['step', 'Update', 'blue']]
  };
  let styled = false;

  PG.register('dimred', function (body, api) {
    const P = api.params;
    const st = {
      data: A.DATASETS[P.d] ? P.d : isExt(P.d) && hasData() ? P.d : 'roll', n: clampN(+P.n || 400), noise: P.noise != null && isFinite(+P.noise) ? Math.max(0, Math.min(1.2, +P.noise)) : 0.3, seed: +P.seed || 1,
      m: METHODS.includes(P.m) ? P.m : 'iso', k: Math.max(3, Math.min(30, +P.k || 10)), ik: Math.max(3, Math.min(30, +P.ik || 8)),
      perp: Math.max(2, Math.min(80, +P.perp || 30)), lr: Math.max(10, Math.min(1000, +P.lr || 100)), ex: Math.max(1, Math.min(30, +P.ex || 12)),
      init: P.init === 'pca' ? 'pca' : 'random', rk: Math.max(1, +P.rk || 2), md: P.md === 'l1' ? 'l1' : 'l2',
      drag: 'rotate', shape: 'lasso', show: { graph: true, proj: true, nbr: true, images: false },
      yaw: 0.45, pitch: 0.8,
      // the mode, its focus point (◆: fp, and for Isomap a second point fj), replay step, guess and score, the rival
      mix: MIXES.some(x => x[0] === P.mx) ? P.mx : 'classic', fp: 0, fj: null, rev: -1, guess: null, score: [0, 0],
      mb: METHODS.includes(P.mb) ? P.mb : 'pca', spec: null
    };
    if (st.mb === st.m) st.mb = st.m === 'pca' ? 'iso' : 'pca';
    if (isExt(st.data) && st.data !== 'own' && P.fl != null) st.spec = { kind: 'points', label: +P.fl, x: 'pca', keep: P.kc ? P.kc.split('|') : undefined };

    /* ---------- state ---------- */
    let D, N, D2, ord, pcaF, mdsF, isoF, TP, ts, X3, ver = 0, Q = {}, sel = new Uint8Array(0), nSel = 0, hov = -1, brushVer = 0;
    let tsCache = { iter: -1, ver: -1, Y: null }, lastRefresh = 0, shortEdges = [], fitVer = 0, tsVer = 0;
    // EXT: a real or uploaded table { built (data-algo.js build), meta { name, text, spec, sample } }
    let EXT = null, extMsg = '', loading = '';
    const fits = () => ({ pca: pcaF, mds: mdsF, iso: isoF });
    const mixOn = () => st.mix !== 'classic';
    const hidden = () => st.mix === 'guess' && st.guess == null;

    /* ---------- layout ---------- */
    if (!styled && !document.getElementById('dimred-style')) {
      styled = true;
      const s = document.createElement('style'); s.id = 'dimred-style';
      s.textContent = '.pg-stage.dr-stage{grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:minmax(0,1.35fr) minmax(0,.62fr) minmax(0,.66fr)}'
        // the modes: the lab grows with its panel (flow), so the canvases get fixed heights
        + '.pg-stage.dr-stage>.pg-cv.dr-B,.pg-stage.dr-stage>.dr-panel{display:none}'
        + '.pg-stage.dr-stage.dr-mix{grid-template-rows:22em auto;align-content:start}.pg-stage.dr-stage.dr-mix.dr-g{grid-template-rows:22em auto auto}'
        + '.pg-stage.dr-stage.dr-mix>.dr-panel{display:block;grid-column:1/-1}.pg-stage.dr-stage.dr-mix>.dr-sm,.pg-stage.dr-stage.dr-mix>.pg-cv.dr-det{display:none}'
        + '.pg-stage.dr-stage.dr-mix.dr-g>.dr-sm{display:grid}.pg-stage.dr-stage.dr-g .dr-sm .pg-cv{aspect-ratio:1.3}'
        + '.pg-stage.dr-stage.dr-sd>.pg-cv.dr-B{display:block}.pg-stage.dr-stage.dr-sd>.pg-cv.dr-3{display:none}'
        + '.dr-panel .dr-sep{border-top:1px solid var(--line);margin:.6em 0 .3em}.dr-about{margin-bottom:.4em}'
        + '.dr-bar2{display:flex;gap:.4em;align-items:center;flex-wrap:wrap;margin:.1em 0 .4em;font-size:.9em;color:var(--ink-2)}.dr-bar2 .btn.primary{min-width:6em}.dr-bar2 span{font-variant-numeric:tabular-nums}'
        + '.dr-row{cursor:pointer}.dr-hit{fill:transparent}.dr-row:hover .dr-hit{fill:color-mix(in srgb,var(--ink) 7%,transparent)}.dr-row.on .dr-hit{fill:color-mix(in srgb,var(--p-purple) 16%,transparent)}'
        + '.dr-line{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin:.25em 0;line-height:1.9}.dr-line>b{display:inline-block;min-width:8.5em}'
        + '.dr-pt{font:600 .9em var(--mono);padding:.05em .4em;margin:0 .15em;border:1.5px solid var(--c);border-radius:5px;background:var(--surface);color:var(--ink);cursor:pointer}.dr-pt:hover{background:color-mix(in srgb,var(--c) 14%,var(--surface))}'
        + '.dr-mn{display:grid}.dr-mn>span{grid-area:1/1}.dr-mn>.dr-mn-h{visibility:hidden}.dr-gw{min-height:17em}.dr-src{font-size:.86em;line-height:1.4;padding:.5em .6em;border:1px solid var(--line);border-radius:8px;background:var(--sunk);display:flex;flex-direction:column;gap:.3em}.dr-src[hidden]{display:none}.dr-src .pg-note{font-size:.95em}.dr-cite{font-size:.9em;color:var(--ink-2)}'
        + '.pg-stage.dr-stage{position:relative}'
        + '@media (max-width:760px){.pg-stage.dr-stage.dr-mix,.pg-stage.dr-stage.dr-mix.dr-g{grid-template-rows:none}}'
        + '.dr-sm{grid-column:1/-1;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.5em;min-height:0;min-width:0}.dr-sm .pg-cv{cursor:pointer}.dr-sm .pg-cv.dr-on{border-color:var(--p-blue);box-shadow:0 0 0 1px var(--p-blue)}'
        + '.pg-stage .pg-cv.dr-det{grid-column:1/-1}.dr-chip{color:var(--c);font:700 1em var(--ui);white-space:nowrap}.dr-sw{display:inline-block;width:.7em;height:.7em;border-radius:50%;background:var(--c);vertical-align:baseline;margin-right:.25em}'
        + '.dr-bar{display:inline-block;height:.55em;background:var(--c);border-radius:2px;vertical-align:middle;margin-right:.3em}'
        + '@media (max-width:760px){.pg-stage.dr-stage{grid-template-columns:minmax(0,1fr);grid-template-rows:none}.pg-stage.dr-stage>.pg-cv{min-height:66vw}.dr-sm{grid-template-columns:repeat(2,minmax(0,1fr))}.pg-stage .dr-sm .pg-cv{min-height:0;aspect-ratio:1}.pg-stage.dr-stage>.pg-cv.dr-det{min-height:60vw}}';
      document.head.appendChild(s);
    }
    const L = PG.layout(body);
    // no scrolling inside: in Classic the stage keeps its height and stays in view; in a mode the lab grows with its panel
    const grow = PG.grow(body, { stick: st.mix === 'classic' });
    const modeBar = PG.modes(body, MIXES, st.mix, v => setMix(v));
    L.stage.classList.add('dr-stage');
    const cv3 = PG.canvas(L.stage, { label: 'The original data in 3-D: drag to rotate', caption: 'Original data', drag: true, cls: 'dr-3' });
    const cvBig = PG.canvas(L.stage, { label: 'The 2-D embedding of the chosen method', caption: NAME[st.m], drag: true });
    const smBox = PG.el(L.stage, 'div', 'dr-sm');
    const cvSm = {};
    METHODS.forEach(m => { cvSm[m] = PG.canvas(smBox, { label: NAME[m] + ' embedding (click to choose this method)', caption: NAME[m] }); });
    const cvDet = PG.canvas(L.stage, { label: 'Details of the chosen method', cls: 'dr-det' });
    const cvB = PG.canvas(L.stage, { label: 'The 2-D embedding of the rival method (Showdown)', caption: 'Rival', drag: true, cls: 'dr-B' });
    // the panel of a mode (block diagram, evidence, replay, showdown, guess); clicks on a box or bar pin its card
    const panel = PG.dpanel(L.stage, { onBox: id => boxClick(id), onHover: id => { if (mixOn() && !hidden()) insp.hover(id ? { kind: 'box', id } : null); } });
    panel.classList.add('dr-panel');
    const setCap = (cv, html) => { const c = cv.wrap.querySelector('.pg-cap'); if (c) c.innerHTML = html; };
    function stageClass() {
      L.stage.classList.toggle('dr-mix', mixOn()); L.stage.classList.toggle('dr-sd', st.mix === 'showdown'); L.stage.classList.toggle('dr-g', st.mix === 'guess');
    }

    /* ---------- rail ---------- */
    const gData = PG.ui.group(L.rail, 'Data');
    let prevData = st.data;
    const selData = PG.ui.select(gData, { label: 'Data set', value: st.data, options: [], onChange: v => pickData(v) });
    selData.input.innerHTML = `<optgroup label="Made-up shapes">${Object.entries(A.DATASETS).map(([k, t]) => `<option value="${k}">${esc(t)}</option>`).join('')}</optgroup>`
      + (hasData() ? `<optgroup label="Real data">${SAMPLES.map(s => `<option value="${s.id}">${esc(s.name)}</option>`).join('')}</optgroup><optgroup label="Yours"><option value="own">Your data (paste or upload)…</option></optgroup>` : '');
    selData.input.value = st.data;
    const srcCard = PG.el(gData, 'div', 'dr-src'); srcCard.hidden = true;
    if (hasData()) PG.ui.buttons(gData, [{ label: 'Your data…', primary: true, title: 'Paste or upload a table, or open a real dataset', onClick: () => openData() }]);
    const sN = PG.ui.slider(gData, { label: 'Points', min: 150, max: 500, step: 50, value: st.n, onChange: v => { st.n = v; newData(); } });
    const sNoise = PG.ui.slider(gData, { label: 'Noise', min: 0, max: 1.2, step: 0.05, value: st.noise, fmt: v => v.toFixed(2), onChange: v => { st.noise = v; newData(); } });
    const bNew = PG.ui.buttons(gData, [{ label: 'New sample', onClick: () => { st.seed++; newData(); } }]);
    const leg = PG.ui.legend(gData, []);
    const dataNote = PG.ui.note(gData, '');

    const gMeth = PG.ui.group(L.rail, 'Method in the large view');
    const segM = PG.ui.seg(gMeth, { value: st.m, options: METHODS.map(m => [m, NAME[m], LONG[m]]), onChange: v => chooseMethod(v) });
    const gRival = PG.ui.group(L.rail, 'Method B (the rival)', { ab: 'B', color: 'orange' });
    const segB = PG.ui.seg(gRival, { value: st.mb, options: METHODS.map(m => [m, NAME[m], LONG[m]]), onChange: v => chooseRival(v) });
    const gPCA = PG.el(gMeth, 'div', 'pg-grp'), gMDS = PG.el(gMeth, 'div', 'pg-grp'), gISO = PG.el(gMeth, 'div', 'pg-grp');
    let sRk = null;
    function pcaControls() {
      gPCA.innerHTML = '';
      const kmax = D ? Math.min(D.d, 64) : 3; st.rk = Math.min(st.rk, kmax);
      sRk = PG.ui.slider(gPCA, { label: 'Components kept, k', min: 1, max: kmax, step: 1, value: st.rk, onInput: v => { st.rk = v; save(); drawAll(); insp.refresh(); } });
      PG.ui.check(gPCA, { label: 'Projection lines in the 3-D view', value: st.show.proj, onChange: v => { st.show.proj = v; drawAll(); } });
      PG.ui.note(gPCA, 'The 2-D picture always uses the first two components; k sets the reconstruction x̂ = μ + z₁w₁ + … + z_k w_k shown in the strip and the Inspector.');
    }
    // after a method's settings change: its scores, a new guess, and every view
    function refitted(m) { quality(m); st.guess = null; save(); update(); }
    PG.ui.seg(gMDS, { label: 'Distance between points', value: st.md, options: [['l2', 'Euclidean'], ['l1', 'Manhattan']], onChange: v => { st.md = v; fitMDS(); refitted('mds'); } });
    PG.ui.note(gMDS, 'With Euclidean distances classical MDS gives exactly the PCA picture. Manhattan (city-block) distances are not Euclidean, so some eigenvalues turn negative.');
    PG.ui.slider(gISO, { label: 'Neighbors in the graph, k', min: 3, max: 30, step: 1, value: st.ik, onChange: v => { st.ik = v; fitIso(); refitted('iso'); } });
    PG.ui.check(gISO, { label: 'Show the neighbor graph', value: st.show.graph, onChange: v => { st.show.graph = v; drawAll(); } });
    const isoNote = PG.ui.note(gISO, '');

    const gT = PG.ui.group(L.rail, 't-SNE (runs live)');
    const runner = PG.runner(PG.ui.group(L.rail, 'Run · t-SNE', { run: true }), {
      speeds: [['Slow', 1], ['Normal', 4], ['Fast', 12]], speed: 1,
      step: () => { if (ts.iter >= MAXIT) return false; tstep(); if (ts.iter % 25 === 0) quality('tsne'); return ts.iter < MAXIT; },
      reset: () => { resetTsne(); },
      draw: () => tsneFrame(),
      toEnd: () => { while (ts.iter < MAXIT) tstep(); quality('tsne'); },
      done: () => { quality('tsne'); drawAll(); insp.refresh(); },
      visible: () => body.isConnected && cvBig.visible()
    });
    const tNote = PG.ui.note(gT, 'In the modes t-SNE runs all its iterations at once, so every number holds still.');
    // Pause calls nothing in the lab, so catch clicks on the runner and bring the scores and Inspector up to date
    let pauseRaf = 0;
    runner.el.addEventListener('click', () => { cancelAnimationFrame(pauseRaf); pauseRaf = requestAnimationFrame(() => { if (D && !runner.playing()) { quality('tsne'); drawAll(); insp.refresh(); } }); });
    const sPerp = PG.ui.slider(gT, { label: 'Perplexity', min: 2, max: 80, step: 1, value: st.perp, onChange: v => { st.perp = Math.min(v, maxPerp()); if (st.perp !== v) sPerp.set(st.perp, true); calibrate(); restartTsne(); } });
    PG.ui.slider(gT, { label: 'Learning rate η', min: 20, max: 60, step: 1, value: st.lr, map: v => +Math.pow(10, v / 20).toPrecision(2), unmap: v => Math.round(Math.log10(v) * 20), fmt: v => String(v), onChange: v => { st.lr = v; restartTsne(); } });
    PG.ui.slider(gT, { label: 'Early exaggeration α', min: 1, max: 30, step: 1, value: st.ex, onChange: v => { st.ex = v; restartTsne(); } });
    PG.ui.seg(gT, { label: 'Start from', value: st.init, options: [['random', 'Random'], ['pca', 'PCA']], onChange: v => { st.init = v; restartTsne(); } });
    PG.ui.note(gT, `Exact gradient over all pairs, ${MAXIT} iterations; the first ${EXIT} multiply P by α (early exaggeration).`);

    const gN = PG.ui.group(L.rail, 'Neighbors and selection');
    PG.ui.slider(gN, { label: 'Neighbors compared, k', min: 3, max: 30, step: 1, value: st.k, onChange: v => { st.k = v; METHODS.forEach(quality); save(); update(); } });
    PG.ui.check(gN, { label: 'Neighbor lines for the inspected point', value: st.show.nbr, onChange: v => { st.show.nbr = v; drawAll(); } });
    PG.ui.seg(gN, { label: 'Dragging the 3-D view', value: st.drag, options: [['rotate', 'Rotate'], ['select', 'Select']], onChange: v => { st.drag = v; } });
    PG.ui.seg(gN, { label: 'Selection shape', value: st.shape, options: [['lasso', 'Lasso'], ['rect', 'Rectangle']], onChange: v => { st.shape = v; } });
    PG.ui.buttons(gN, [{ label: 'Clear selection', onClick: () => { clearBrush(); insp.pin(null); drawAll(); } }]);
    const chkImg = PG.ui.check(gN, { label: 'Digits as images in the large view', value: false, onChange: v => { st.show.images = v; drawAll(); } });
    const nbLeg = PG.ui.legend(gN, []);
    const met = PG.ui.metrics(L.rail, ['Trustworthiness', 'Neighbors kept', 'Variance, 2 PCs']);
    const metNote = PG.ui.note(L.rail, '');

    function syncRail() {
      const ext = isExt(st.data);
      gPCA.hidden = st.m !== 'pca'; gMDS.hidden = st.m !== 'mds'; gISO.hidden = st.m !== 'iso'; gRival.hidden = st.mix !== 'showdown';
      PG.ui.abHead(gMeth, st.mix === 'showdown' ? 'A' : null, st.mix === 'showdown' ? 'Method A' : 'Method in the large view', 'blue');
      sNoise.el.hidden = ext || !(st.data === 'roll' || st.data === 'scurve');
      sN.el.hidden = bNew.el.hidden = ext;
      chkImg.el.hidden = !D || !D.image;
      runner.el.parentNode.hidden = mixOn(); tNote.hidden = !mixOn();
      METHODS.forEach(m => cvSm[m].wrap.classList.toggle('dr-on', m === st.m));
      segM.set(st.m, true); segB.set(st.mb, true);
    }
    function save() {
      const ext = isExt(st.data), o = { d: st.data, n: ext ? '' : st.n, noise: ext ? '' : st.noise, seed: ext ? '' : st.seed, m: st.m, k: st.k, ik: st.ik, perp: st.perp, lr: st.lr, ex: st.ex, init: st.init, rk: st.rk, md: st.md };
      if (ext && st.data !== 'own' && st.spec) Object.assign(o, { fl: st.spec.label, kc: (st.spec.keep || []).join('|') });
      if (st.mix !== 'classic') o.mx = st.mix;
      if (st.mix === 'showdown') o.mb = st.mb;
      api.save(o);
    }
    const maxPerp = () => Math.max(2, Math.floor((N - 1) / 3));

    /* ---------- data: made-up shapes, real tables, your own table ---------- */
    function newData() {
      const ext = isExt(st.data);
      // a table not loaded yet: keep what is shown (or the Swiss roll at the start) until it arrives
      if (ext && !(EXT && (EXT.meta.sample || 'own') === st.data)) { loadExt(); if (D) { syncRail(); paintSrc(); return; } }
      if (!ext) EXT = null;
      D = ext && EXT ? extData(EXT.built) : A.makeData(ext ? 'roll' : st.data, { n: st.n, noise: st.noise, seed: st.seed }); N = D.X.length; ver++;
      D2 = A.sqdist(D.X); ord = A.neighborOrder(D2, N); pcaF = A.pca(D.X);
      if (D.ext && !D.labels) {   // no groups: color each point by its rank on the first principal component
        const z = pcaF.Z.map(r => r[0]), idx = z.map((_, i) => i).sort((a, b) => z[a] - z[b]);
        D.t = new Array(N); idx.forEach((i, r) => (D.t[i] = r / Math.max(1, N - 1)));
      }
      X3 = A.view3(D.X, pcaF);
      sel = new Uint8Array(N); nSel = 0; hov = -1;
      if (st.perp > maxPerp()) { st.perp = maxPerp(); sPerp.set(st.perp, true); }
      pcaControls(); fitMDS(); fitIso(); calibrate(); resetTsne();
      METHODS.forEach(quality);
      if (mixOn()) finishTsne();
      stopStory(); st.rev = -1; st.guess = null; st.fp = defaultFocus(); st.fj = null;
      prevData = st.data;
      insp.pin(null); syncRail(); legend(); paintSrc(); save(); update();
      if (!mixOn()) autoPlay();
    }
    // a table as the lab's data: every number column, standardized (data-algo.js build → full)
    function extData(b) {
      return { name: 'ext', ext: true, X: b.full.Z, d: b.full.Z[0].length, names: b.full.names, t: null, labels: b.unlabeled ? null : b.y.slice(), K: b.unlabeled ? 0 : b.classes.length, groups: b.unlabeled ? [] : b.classes.slice() };
    }
    // a sample from its file, or your own table from this browser's storage (links never carry it)
    function loadExt() {
      const want = st.data, s = SAMPLES.find(x => x.id === want), back = msg => { extMsg = msg; loading = ''; st.data = A.DATASETS[prevData] ? prevData : 'roll'; st.spec = null; selData.input.value = st.data; EXT = null; newData(); };
      if (!hasData()) { back('Real tables need the data panel, which did not load.'); return; }
      if (!s) {
        const m = PG.data.recall('dimred');
        if (m && m.text) { const b = PGA.data.build(PGA.data.parse(m.text), m.spec); if (!b.error) { useExt(b, m); return; } }
        back('Your own table is not part of the link and was not remembered in this browser, so the lab opened a made-up shape. Choose “Your data…” to open it again.'); return;
      }
      loading = s.name;
      PG.data.sample(s).then(text => {
        if (st.data !== want) return;
        loading = '';
        const spec = Object.assign({ kind: 'points', maxClasses: 10, maxRows: MAXROWS, seed: 1 }, st.spec || s.spec, { kind: 'points', x: 'pca' }), b = PGA.data.build(PGA.data.parse(text), spec);
        if (b.error) { back(b.error); return; }
        useExt(b, { name: s.name, text, spec, sample: s.id });
      }, () => { if (st.data === want) back(`${s.name} could not be loaded. Check the connection and try again.`); });
    }
    function useExt(b, meta) {
      const Z = b.full && b.full.Z;
      const bad = !Z || Z.length < MINROWS ? `The table has ${Z ? Z.length : 0} usable rows; this lab needs at least ${MINROWS}, so every method has enough neighbors.`
        : Z[0].length < 2 ? 'This lab needs at least two number columns that vary (besides the group column).' : '';
      if (bad) { extMsg = bad; loading = ''; if (!EXT) { st.data = A.DATASETS[prevData] ? prevData : 'roll'; selData.input.value = st.data; } else selData.input.value = st.data; paintSrc(); if (!D) newData(); return; }
      extMsg = '';
      EXT = { built: b, meta }; st.data = meta.sample || 'own'; st.spec = meta.spec; selData.input.value = st.data;
      newData();
    }
    function pickData(v) {
      loading = ''; extMsg = '';
      if (v === 'own' && !(EXT && !EXT.meta.sample) && !(hasData() && PG.data.recall('dimred'))) { selData.input.value = prevData; openData(); return; }
      st.data = v; st.spec = null; newData();
    }
    function openData(file) {
      if (!hasData()) return;
      PG.data.open({
        host: body, kind: 'points', title: `The lab uses every number column of the table, standardized, up to ${MAXROWS} rows. A group column only colors the points; the axes you pick shape the preview only.`,
        samples: SAMPLES, maxClasses: 10, maxRows: MAXROWS, file,
        current: EXT && !file ? Object.assign({ remembered: !EXT.meta.sample && !!PG.data.recall('dimred') }, EXT.meta) : null,
        onUse: (b, meta) => {
          if (!meta.sample) { if (meta.remembered) { if (!PG.data.remember('dimred', meta)) extMsg = 'This browser would not store the table (too large or private mode); it stays until you leave the page.'; } else PG.data.forget('dimred'); }
          useExt(b, meta);
        }
      });
    }
    function paintSrc() {
      if (loading) { srcCard.hidden = false; srcCard.innerHTML = `<p class="pg-note">Loading ${esc(loading)}…</p>`; return; }
      if (!EXT || !D || !D.ext) { srcCard.hidden = !extMsg; srcCard.innerHTML = extMsg ? `<p class="pg-note">${esc(extMsg)}</p>` : ''; return; }
      const b = EXT.built, s = SAMPLES.find(x => x.id === EXT.meta.sample), C = PG.col(), cl = classCols(C);
      srcCard.hidden = false;
      srcCard.innerHTML = `<div><b>${esc(EXT.meta.name)}</b> <span class="pg-note">· ${N} of ${b.report.rows} rows · ${D.d} number columns</span></div>`
        + (D.labels ? `<div>${D.groups.map((g, c) => `<span class="dr-chip" style="--c:${cl[c % cl.length]}">●</span> ${esc(g)} <span class="pg-note">(${b.counts[c]})</span>`).join('<br>')}</div>` : '<div class="pg-note">No groups: color = rank on PC1.</div>')
        + `<div class="pg-note">Columns: ${D.names.slice(0, 6).map(esc).join(', ')}${D.d > 6 ? `, + ${D.d - 6} more` : ''}.</div>`
        + (b.notes.length ? `<p class="pg-note">${b.notes.map(esc).join(' ')}</p>` : '') + (extMsg ? `<p class="pg-note">${esc(extMsg)}</p>` : '') + (s ? `<p class="dr-cite">${s.cite}</p>` : '');
    }
    // the point the modes start from: on a rolled sheet one on the inner layer (PCA loses its neighbors there)
    function defaultFocus() {
      if (D.t && !D.ext) { let b = 0; for (let i = 1; i < N; i++) if (Math.abs(D.t[i] - 0.3) < Math.abs(D.t[b] - 0.3)) b = i; return b; }
      return 0;
    }
    // flip each axis so it points the same way as the PCA axis (the sign of an eigenvector is arbitrary)
    function align(Y) {
      for (let c = 0; c < 2; c++) { let s = 0; for (let i = 0; i < N; i++) s += Y[i][c] * pcaF.Y[i][c]; if (s < 0) for (let i = 0; i < N; i++) Y[i][c] = -Y[i][c]; }
      return Y;
    }
    function fitMDS() {
      const DD = st.md === 'l1' ? A.sqManhattan(D.X) : D2;
      mdsF = A.classicalMDS(DD, N, 2); mdsF.DD = DD; align(mdsF.Y); mdsF.ver = ++fitVer;
    }
    function fitIso() {
      isoF = A.isomap(D2, N, st.ik); align(isoF.Y); isoF.ver = ++fitVer;
      isoF.sp = new Map();
      // edges that jump between layers of the sheet: their ends are far apart on the flat sheet (we know it here)
      shortEdges = [];
      // (far = more than 2.5 times the edge's own length, and more than 8% of the sheet's length, so noise is not counted)
      if (D.sheet) {
        const ext = Math.max(...D.sheet.map(q => q[0])) - Math.min(...D.sheet.map(q => q[0]));
        isoF.adj.forEach((mp, i) => mp.forEach((w, j) => { if (j > i) { const s = Math.hypot(D.sheet[i][0] - D.sheet[j][0], D.sheet[i][1] - D.sheet[j][1]); if (s > 2.5 * w && s > 0.08 * ext) shortEdges.push([i, j]); } }));
      }
      isoF.short = new Set(shortEdges.map(([i, j]) => i * N + j));
      isoNote.innerHTML = `${isoF.edges} edges${isoF.pieces > 1 ? `; the graph fell into ${isoF.pieces} pieces, joined by their closest pairs (as scikit-learn does)` : ''}.` + (D.sheet ? ` <b style="color:var(--p-rose)">${shortEdges.length}</b> short-circuit edge${shortEdges.length === 1 ? '' : 's'} jump between layers.` : '');
    }
    function calibrate() { TP = A.tsneP(D2, N, Math.min(st.perp, maxPerp())); }
    function resetTsne() {
      ts = A.tsneInit(N, { seed: st.seed * 7 + 3, pca: st.init === 'pca' ? pcaF.Y : null }); ts.snaps = { 0: Float64Array.from(ts.Y) }; tsVer++;
      tsCache.iter = -1; quality('tsne');
      if (mixOn()) finishTsne();   // in the modes every number holds still
    }
    function restartTsne() { runner.stop(); stopStory(); resetTsne(); st.guess = null; save(); update(); autoPlay(); }
    // one t-SNE iteration; the Storyteller keeps a copy of the map at a few iterations
    function tstep() { A.tsneStep(ts, TP.P, { lr: st.lr, exag: st.ex, exagIters: EXIT }); if (SNAP.includes(ts.iter)) ts.snaps[ts.iter] = Float64Array.from(ts.Y); }
    // the modes hold every number still, so t-SNE runs to its last iteration first: only when the view shows t-SNE,
    //   and in short slices with a progress line, so opening a mode never freezes the page (Codex review, Dec 2026)
    let finT = 0;
    const needTsne = () => st.m === 'tsne' || (st.mix === 'showdown' && st.mb === 'tsne') || st.mix === 'guess';
    const finishing = () => !!finT;
    function finishTsne() {
      runner.stop(); clearTimeout(finT); finT = 0;
      if (ts.iter >= MAXIT || (mixOn() && !needTsne())) return;
      const slice = () => {
        finT = 0; const t0 = performance.now();
        while (ts.iter < MAXIT && performance.now() - t0 < 24) tstep();
        if (ts.iter < MAXIT) { finT = setTimeout(slice, 0); if (mixOn()) { drawAll(); renderMix(); } return; }
        quality('tsne'); if (mixOn()) update();
      };
      if (PG.reduced()) { while (ts.iter < MAXIT) tstep(); quality('tsne'); return; }
      slice();
    }
    // t-SNE starts on its own (not under reduced motion, not in the modes); stop first so two animation loops never run at once
    function autoPlay() { if (mixOn()) { finishTsne(); return; } if (!PG.reduced()) { runner.stop(); runner.play(); } }
    function emb(m) {
      if (m !== 'tsne') return fits()[m].Y;
      if (tsCache.iter !== ts.iter || tsCache.ver !== ver || !tsCache.Y || tsCache.Y.length !== N) tsCache = { iter: ts.iter, ver, Y: Array.from({ length: N }, (_, i) => [ts.Y[2 * i], ts.Y[2 * i + 1]]) };
      return tsCache.Y;
    }
    const origK = i => ord.order[i].slice(0, st.k);
    function qualityOf(Y) {
      const kk = Math.max(KT, st.k), ek = A.knnLists(A.sqdist(Y), N, kk), okl = ek.map(l => l.slice(0, st.k));
      return { trust: A.trustworthiness(ord.rank, N, ek.map(l => l.slice(0, KT)), KT), knn: okl, pres: A.preservation(ord.order.map(o => o.slice(0, st.k)), okl) };
    }
    function quality(m) {
      if (!D) return;
      Q[m] = Object.assign(qualityOf(emb(m)), { iter: m === 'tsne' ? ts.iter : 0 });
    }
    function chooseMethod(m) {
      if (st.mix === 'showdown' && m === st.mb) st.mb = st.m;   // the rival takes the old method's place
      st.m = m; syncRail(); save();
      const a = insp.pinned; if (a && a.kind === 'pt' && a.j != null && m !== 'iso') insp.pin({ kind: 'pt', id: a.i + ':', i: a.i, j: null });
      if (mixOn()) { stopStory(); st.rev = -1; st.fj = null; insp.pin(null); finishTsne(); }
      update();
    }
    function chooseRival(m) {
      if (m === st.m) { st.m = st.mb; }   // swap
      st.mb = m; syncRail(); save(); if (mixOn()) finishTsne(); update();
    }
    function update() { drawAll(); renderMix(); insp.refresh(); }
    function setMix(v) {
      stopStory(); runner.stop(); clearTimeout(finT); finT = 0;
      st.mix = v; st.rev = -1; st.guess = null; st.fj = null;
      modeBar.set(v); grow.stick(v === 'classic'); stageClass();
      if (v === 'showdown' && st.mb === st.m) st.mb = st.m === 'pca' ? 'iso' : 'pca';
      insp.pin(null); insp.hover(null);
      if (v !== 'classic' && D) { if (!(st.fp < N)) st.fp = defaultFocus(); finishTsne(); }
      syncRail(); save(); update();
    }

    /* ---------- colors ---------- */
    let colCache = { key: '', rgb: null };
    function pointRGB(C) {
      const key = C.blue + C.rose + C.surface + ver;
      if (colCache.key === key) return colCache.rgb;
      const out = new Array(N);
      if (D.t) { const stops = [C.blue, C.teal, C.green, C.gold, C.orange, C.rose].map(PG.rgb); for (let i = 0; i < N; i++) out[i] = cmap(stops, D.t[i]); }
      else { const cl = classCols(C).map(PG.rgb); for (let i = 0; i < N; i++) out[i] = cl[D.labels[i] % cl.length]; }
      colCache = { key, rgb: out };
      return out;
    }
    const cmap = (stops, t) => { const x = Math.max(0, Math.min(1, t)) * (stops.length - 1), k = Math.min(stops.length - 2, Math.floor(x)), f = x - k; return stops[k].map((v, c) => v + (stops[k + 1][c] - v) * f); };
    const classCols = C => [C.blue, C.orange, C.teal, C.purple, C.gold, C.rose, C.green, C.slate, PG.mix(C.blue, C.ink, 0.45), PG.mix(C.orange, C.ink, 0.45)];
    const rgbS = (a, al) => al == null || al >= 1 ? `rgb(${a[0] | 0},${a[1] | 0},${a[2] | 0})` : `rgba(${a[0] | 0},${a[1] | 0},${a[2] | 0},${al})`;
    const colorOf = (i, C) => rgbS(pointRGB(C)[i]);
    // names for the groups and the features (a table's own names, escaped where they go into HTML)
    const groupName = c => (D.ext ? esc(D.groups[c]) : D.image ? 'digit ' + c : 'cluster ' + (c + 1));
    const featName = t => (D.names ? D.names[t] : D.image ? `pixel (${Math.floor(t / 8) + 1}, ${t % 8 + 1})` : D.d === 3 ? ['x', 'y', 'z'][t] : `x${t + 1}`);
    const tWhat = () => (D.ext ? 'the first principal component (PC1)' : st.data === 'roll' ? 'the roll' : 'the S');
    function legend() {
      const C = PG.col();
      if (D.t) {
        const stops = [C.blue, C.teal, C.green, C.gold, C.orange, C.rose].map(PG.rgb);
        leg.set([[rgbS(cmap(stops, 0)), D.ext ? 'lowest PC1' : st.data === 'roll' ? 'inner end' : 'one end'], [rgbS(cmap(stops, 0.5)), 'middle'], [rgbS(cmap(stops, 1)), D.ext ? 'highest PC1' : st.data === 'roll' ? 'outer end' : 'other end']]);
        dataNote.textContent = D.ext ? 'No group column was chosen, so the color is each point\'s rank on the first principal component (PC1).' : `Color: position along the ${st.data === 'roll' ? 'roll' : 'S'} (the variable the sheet was rolled along). A good 2-D map keeps the colors in order.`;
      } else {
        const cl = classCols(C);
        leg.set(Array.from({ length: D.K }, (_, c) => [cl[c % cl.length], D.image ? String(c) : D.ext ? esc(trunc(D.groups[c], 24)) : 'cluster ' + (c + 1)]));
        dataNote.textContent = D.ext ? `Color: the group column you chose. The methods never see it; they use the ${D.d} number columns only.` : D.image ? 'Synthetic 8 × 8 digit images (64 pixels each), drawn from 5 × 7 glyphs with random shift, slant, size and noise. Color: the digit.' : `Color: the cluster each point was drawn from (${D.d}-D Gaussians of different widths).`;
      }
      nbLeg.set([[C.green, 'kept', 'l'], [C.rose, 'lost', 'l'], [C.gold, 'new', 'l']]);
    }

    /* ---------- the 3-D view ---------- */
    let p3 = null;   // last projection: { sx, sy, depth, order, s, cx, cy, mu }
    function project3(w, h) {
      const mu = [0, 1, 2].map(j => X3.reduce((s, x) => s + x[j], 0) / N);
      let R = 1e-9; for (const x of X3) R = Math.max(R, Math.hypot(x[0] - mu[0], x[1] - mu[1], x[2] - mu[2]));
      const s = 0.43 * Math.min(w, h) / R, cx = w / 2, cy = h / 2 + 4;
      const ca = Math.cos(st.yaw), sa = Math.sin(st.yaw), cb = Math.cos(st.pitch), sb = Math.sin(st.pitch);
      const P3 = p => { const x = p[0] - mu[0], y = p[1] - mu[1], z = p[2] - mu[2], x1 = ca * x + sa * z, z1 = -sa * x + ca * z, y2 = cb * y - sb * z1, z2 = sb * y + cb * z1; return [cx + s * x1, cy - s * y2, z2 / R]; };
      const sx = new Float32Array(N), sy = new Float32Array(N), dp = new Float32Array(N);
      for (let i = 0; i < N; i++) { const q = P3(X3[i]); sx[i] = q[0]; sy[i] = q[1]; dp[i] = q[2]; }
      const order = Array.from({ length: N }, (_, i) => i).sort((a, b) => dp[a] - dp[b]);
      return { sx, sy, depth: dp, order, P3, mu, s, R };
    }
    function draw3() {
      if (!cv3.visible() || !D) return;
      const { ctx, w, h } = cv3.fit(), C = PG.col(), rgb = pointRGB(C), sf = PG.rgb(C.surface);
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
      p3 = project3(w, h); const { sx, sy, depth, order, P3 } = p3;
      // bounding box
      const lo = [0, 1, 2].map(j => Math.min(...X3.map(x => x[j]))), hi = [0, 1, 2].map(j => Math.max(...X3.map(x => x[j])));
      const corner = b => P3([b & 1 ? hi[0] : lo[0], b & 2 ? hi[1] : lo[1], b & 4 ? hi[2] : lo[2]]);
      ctx.strokeStyle = PG.rgba(C.ink2, 0.22); ctx.lineWidth = 1; ctx.beginPath();
      for (let b = 0; b < 8; b++) for (const bit of [1, 2, 4]) if (!(b & bit)) { const a = corner(b), c = corner(b | bit); ctx.moveTo(a[0], a[1]); ctx.lineTo(c[0], c[1]); }
      ctx.stroke();
      const act = activePt(), m = st.m;
      // Isomap graph (in the Storyteller from its stage on)
      if (m === 'iso' && st.show.graph && sOn('knn')) {
        ctx.lineWidth = 0.8; ctx.strokeStyle = PG.rgba(C.ink2, 0.2); ctx.beginPath();
        isoF.adj.forEach((mp, i) => mp.forEach((wt, j) => { if (j > i && !isoF.short.has(i * N + j)) { ctx.moveTo(sx[i], sy[i]); ctx.lineTo(sx[j], sy[j]); } }));
        ctx.stroke();
        if (shortEdges.length) { ctx.lineWidth = 2; ctx.strokeStyle = C.rose; ctx.beginPath(); shortEdges.forEach(([i, j]) => { ctx.moveTo(sx[i], sy[i]); ctx.lineTo(sx[j], sy[j]); }); ctx.stroke(); }
      }
      // PCA plane, projection lines and axes
      let axes = null;
      if (m === 'pca' && sOn('eig')) {
        axes = pcaAxes3();
        const { mu, ax, len } = axes;
        const pt = (a, b) => P3(mu.map((v, t) => v + a * len[0] * ax[0][t] + b * len[1] * ax[1][t]));
        const q = [pt(-1, -1), pt(1, -1), pt(1, 1), pt(-1, 1)];
        ctx.beginPath(); q.forEach((p, t) => (t ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.closePath();
        ctx.fillStyle = PG.rgba(C.blue, 0.08); ctx.fill(); ctx.strokeStyle = PG.rgba(C.blue, 0.45); ctx.lineWidth = 1; ctx.stroke();
        if (st.show.proj && sOn('z')) {
          ctx.strokeStyle = PG.rgba(C.ink2, 0.28); ctx.lineWidth = 0.8; ctx.beginPath();
          for (let i = 0; i < N; i++) { const hpt = P3(proj2(i, axes)); ctx.moveTo(sx[i], sy[i]); ctx.lineTo(hpt[0], hpt[1]); }
          ctx.stroke();
        }
      }
      // points, far to near, with depth shading
      const dim = nSel > 0, digits = D.image, rad = N > 350 ? 3 : 3.6;
      for (const i of order) {
        const dn = (depth[i] + 1) / 2, mixT = 0.55 * (1 - dn), c = rgb[i].map((v, t) => v + (sf[t] - v) * mixT);
        const al = dim && !sel[i] ? 0.12 : 1, r = rad * (0.75 + 0.45 * dn);
        if (digits) { PG.text(ctx, String(D.labels[i]), sx[i], sy[i], { C, bold: true, size: 9 + 5 * dn, align: 'center', color: rgbS(c, al) }); continue; }
        ctx.beginPath(); ctx.arc(sx[i], sy[i], r, 0, 7); ctx.fillStyle = rgbS(c, al); ctx.fill();
        if (dim && sel[i]) { ctx.strokeStyle = C.ink; ctx.lineWidth = 1.2; ctx.stroke(); }
      }
      if (axes) {
        const { mu, ax, len } = axes, o = P3(mu), cols = [C.blue, C.orange, C.slate];
        for (let j = 0; j < 3; j++) { if (!(len[j] > 0)) continue; const e = P3(mu.map((v, t) => v + len[j] * ax[j][t])); PG.arrow(ctx, o[0], o[1], e[0], e[1], { color: cols[j], lw: j === 2 ? 2 : 3, head: 9 }); PG.text(ctx, 'PC' + (j + 1), e[0] + 6, e[1] - 6, { C, bold: true, size: 11.5, color: cols[j], halo: true }); }
      }
      // the mean μ, from the Storyteller's "center" stage on (Detective too)
      if (m === 'pca' && mixOn() && st.mix !== 'guess' && sOn('mu')) {
        const o = P3(pcaAxes3().mu); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.4; ctx.beginPath(); ctx.moveTo(o[0] - 7, o[1] - 7); ctx.lineTo(o[0] + 7, o[1] + 7); ctx.moveTo(o[0] + 7, o[1] - 7); ctx.lineTo(o[0] - 7, o[1] + 7); ctx.stroke();
        PG.text(ctx, 'μ', o[0] + 9, o[1] + 10, { C, bold: true, size: 13, color: C.ink, halo: true });
      }
      const sn = st.mix === 'story' && m === 'tsne' ? storySnap() : null;
      overlay(ctx, C, i => [sx[i], sy[i]], 'three', act, null, sn ? sn.q : null);
      // axis gizmo
      const g0 = [30, h - 26], gz = (v, lab) => { const ca = Math.cos(st.yaw), sa = Math.sin(st.yaw), cb = Math.cos(st.pitch), sb = Math.sin(st.pitch); const x1 = ca * v[0] + sa * v[2], z1 = -sa * v[0] + ca * v[2], y2 = cb * v[1] - sb * z1; const e = [g0[0] + 16 * x1, g0[1] - 16 * y2]; ctx.beginPath(); ctx.moveTo(g0[0], g0[1]); ctx.lineTo(e[0], e[1]); ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.3; ctx.stroke(); PG.text(ctx, lab, e[0] + (e[0] - g0[0]) * 0.35, e[1] + (e[1] - g0[1]) * 0.35, { C, size: 9.5, align: 'center', color: C.ink2 }); };
      const an = D.d === 3 ? ['x', 'y', 'z'] : ['PC1', 'PC2', 'PC3'];
      gz([1, 0, 0], an[0]); gz([0, 1, 0], an[1]); gz([0, 0, 1], an[2]);
      if (brushing && brushing.view === 'three') drawBrush(ctx, C);
      PG.text(ctx, st.drag === 'rotate' ? 'drag: rotate · Shift-drag: select' : 'drag: select', w - 8, h - 10, { C, size: 10.5, align: 'right', color: C.ink2, halo: true });
    }
    // the principal axes in the coordinates of the 3-D view (for data above 3-D the view shows PC1-PC3 themselves)
    function pcaAxes3() {
      const d3 = D.d === 3;
      return { mu: d3 ? pcaF.mean.slice() : [0, 0, 0], ax: [0, 1, 2].map(j => d3 ? pcaF.comps[j] : [0, 1, 2].map(t => (t === j ? 1 : 0))), len: [0, 1, 2].map(j => 2 * Math.sqrt(pcaF.values[j] || 0)) };
    }
    const proj2 = (i, axes) => { const z = pcaF.Z[i]; return axes.mu.map((v, t) => v + z[0] * axes.ax[0][t] + z[1] * axes.ax[1][t]); };

    /* ---------- 2-D views ---------- */
    const views = {};   // name → { pos: [x, y] per point, v }
    function view2(cv, Y, pad) {
      const f = cv.fit();
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (const y of Y) { if (y[0] < x0) x0 = y[0]; if (y[0] > x1) x1 = y[0]; if (y[1] < y0) y0 = y[1]; if (y[1] > y1) y1 = y[1]; }
      const mx = Math.max(1e-9, (x1 - x0) * 0.04), my = Math.max(1e-9, (y1 - y0) * 0.04);
      const v = PG.view({ x0: x0 - mx, x1: x1 + mx, y0: y0 - my, y1: y1 + my }, f.w, f.h, { equal: true, pad });
      return { f, v };
    }
    // a map that is not shown yet: hidden until the guess, or not made yet in the Storyteller
    function placeholder(cv, name, lines) {
      const f = cv.fit(), C = PG.col(), ctx = f.ctx;
      views[name] = null;
      ctx.fillStyle = C.sunk; ctx.fillRect(0, 0, f.w, f.h);
      lines.forEach((s, t) => PG.text(ctx, s, f.w / 2, f.h / 2 + (t - (lines.length - 1) / 2) * 20, { C, size: t ? 11.5 : 14, bold: !t, align: 'center', color: C.ink2 }));
    }
    function drawEmb(cv, m, name, big) {
      if (!cv.visible() || !D) return;
      if (hidden()) { placeholder(cv, name, big ? ['Hidden until you guess', 'Which method keeps the most neighbors?'] : ['?']); return; }
      const storyMap = st.mix === 'story' && name === 'big';
      if (storyMap && !sOn('y')) { placeholder(cv, name, st.rev < 0 ? ['Press Replay', `The ${NAME[m]} map appears at its stage.`] : ['No map yet', 'Step on: the map comes at its stage.']); return; }
      const snap = storyMap && m === 'tsne' ? storySnap() : null;
      const C = PG.col(), Y = snap ? snap.Y : emb(m), { f, v } = view2(cv, Y, big ? 16 : 7), ctx = f.ctx, rgb = pointRGB(C);
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h);
      const pos = Y.map(y => [v.X(y[0]), v.Y(y[1])]);
      views[name] = { pos, v, m };
      if (m === 'iso' && big && st.show.graph) {
        ctx.lineWidth = 0.7; ctx.strokeStyle = PG.rgba(C.ink2, 0.16); ctx.beginPath();
        isoF.adj.forEach((mp, i) => mp.forEach((wt, j) => { if (j > i && !isoF.short.has(i * N + j)) { ctx.moveTo(pos[i][0], pos[i][1]); ctx.lineTo(pos[j][0], pos[j][1]); } }));
        ctx.stroke();
        if (shortEdges.length) { ctx.lineWidth = 1.6; ctx.strokeStyle = PG.rgba(C.rose, 0.8); ctx.beginPath(); shortEdges.forEach(([i, j]) => { ctx.moveTo(pos[i][0], pos[i][1]); ctx.lineTo(pos[j][0], pos[j][1]); }); ctx.stroke(); }
      }
      if (m === 'pca' && big) {   // the axes of the PCA picture are PC1 and PC2
        ctx.strokeStyle = PG.rgba(C.ink2, 0.3); ctx.lineWidth = 1; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(v.X(0), 0); ctx.lineTo(v.X(0), f.h); ctx.moveTo(0, v.Y(0)); ctx.lineTo(f.w, v.Y(0)); ctx.stroke(); ctx.setLineDash([]);
        PG.text(ctx, 'PC1 →', f.w - 8, v.Y(0) - 9, { C, size: 11, bold: true, align: 'right', color: C.blue, halo: true });
        PG.text(ctx, 'PC2 ↑', v.X(0) + 6, 22, { C, size: 11, bold: true, color: C.orange, halo: true });
      }
      const dim = nSel > 0, r = big ? (N > 350 ? 3.4 : 4) : (N > 350 ? 1.7 : 2.1);
      const draw1 = i => {
        const al = dim && !sel[i] ? 0.13 : 1, [px, py] = pos[i];
        if (D.image && big) {
          if (st.show.images) { drawDigit(ctx, i, px, py, 13, C, al); return; }
          PG.text(ctx, String(D.labels[i]), px, py, { C, bold: true, size: 11.5, align: 'center', color: rgbS(rgb[i], al) }); return;
        }
        ctx.beginPath(); ctx.arc(px, py, r, 0, 7); ctx.fillStyle = rgbS(rgb[i], al); ctx.fill();
      };
      if (dim) { for (let i = 0; i < N; i++) if (!sel[i]) draw1(i); for (let i = 0; i < N; i++) if (sel[i]) draw1(i); } else for (let i = 0; i < N; i++) draw1(i);
      if (dim && big) { ctx.strokeStyle = C.ink; ctx.lineWidth = 1; for (let i = 0; i < N; i++) if (sel[i] && !D.image) { ctx.beginPath(); ctx.arc(pos[i][0], pos[i][1], r + 1.5, 0, 7); ctx.stroke(); } }
      overlay(ctx, C, i => pos[i], big ? 'big' : 'small', activePt(), m, snap ? snap.q : null);
      if (big && m === 'tsne') tsneArrows(ctx, C, pos, snap);
      const q = snap ? snap.q : Q[m];
      if (q) PG.text(ctx, (big ? 'trustworthiness ' : 'T ') + q.trust.toFixed(3), f.w - 6, big ? 14 : 11, { C, size: big ? 11.5 : 10, bold: true, align: 'right', color: C.ink2, halo: true });
      if (!big && m === 'tsne') PG.text(ctx, 'iteration ' + ts.iter, f.w - 6, f.h - 9, { C, size: 9.5, align: 'right', color: C.ink2, halo: true });
      if (snap) PG.text(ctx, `iteration ${snap.it} · KL ${snap.kl.toFixed(3)}`, f.w - 6, f.h - 10, { C, size: 11, bold: true, align: 'right', color: C.ink2, halo: true });
      if (brushing && brushing.view === name) drawBrush(ctx, C);
    }
    let digitCache = { key: '', imgs: [] };
    function drawDigit(ctx, i, px, py, s, C, al) {
      const key = colCache.key + C.ink;
      if (digitCache.key !== key) digitCache = { key, imgs: [] };
      let im = digitCache.imgs[i];
      if (!im) {
        im = document.createElement('canvas'); im.width = 8; im.height = 8;
        const c2 = im.getContext('2d'), id = c2.createImageData(8, 8), col = pointRGB(C)[i];
        for (let t = 0; t < 64; t++) { id.data[4 * t] = col[0]; id.data[4 * t + 1] = col[1]; id.data[4 * t + 2] = col[2]; id.data[4 * t + 3] = Math.round(255 * D.X[i][t]); }
        c2.putImageData(id, 0, 0); digitCache.imgs[i] = im;
      }
      ctx.save(); ctx.globalAlpha = al; ctx.imageSmoothingEnabled = false; ctx.drawImage(im, px - s / 2, py - s / 2, s, s); ctx.restore();
    }
    // a grayscale (or diverging) 8 x 8 image into a box
    function img8(ctx, vals, x, y, s, C, diverging) {
      const cs = s / 8, ink = PG.rgb(C.ink), sf = PG.rgb(C.surface), pos = PG.rgb(C.blue), neg = PG.rgb(C.orange);
      const mx = diverging ? Math.max(1e-9, ...vals.map(Math.abs)) : 1;
      for (let t = 0; t < 64; t++) {
        const v = vals[t]; let c;
        if (diverging) { const a = Math.min(1, Math.abs(v) / mx), b = v >= 0 ? pos : neg; c = sf.map((q, k) => q + (b[k] - q) * a); }
        else { const a = Math.max(0, Math.min(1, v)); c = sf.map((q, k) => q + (ink[k] - q) * a); }
        ctx.fillStyle = rgbS(c); ctx.fillRect(x + (t % 8) * cs, y + Math.floor(t / 8) * cs, Math.ceil(cs), Math.ceil(cs));
      }
      ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(x - 0.5, y - 0.5, s + 1, s + 1);
    }

    /* ---------- overlays: hovered point, neighbor lines, geodesic path ---------- */
    // the point being explained: in Classic the hovered or pinned one; in a mode the focus point ◆ (click to move it)
    function activePt() {
      if (mixOn()) return D && st.fp < N ? { kind: 'pt', id: st.fp + ':', i: st.fp, j: st.fj != null && st.fj < N ? st.fj : null } : null;
      const a = insp.active(); return a && a.kind === 'pt' && a.i < N ? a : null;
    }
    function isoTarget(a) {
      if (a.j != null && a.j < N) return a.j;
      const i = a.i; let best = -1, bv = -1;
      for (let j = 0; j < N; j++) { if (j === i) continue; const g = isoF.G[i * N + j], s = Math.sqrt(D2[i * N + j]); if (isFinite(g) && g - s > bv) { bv = g - s; best = j; } }
      return best;
    }
    function isoPath(a) {
      const j = isoTarget(a), key = a.i * N + j;
      if (!isoF.sp.has(key)) isoF.sp.set(key, A.path(isoF.pred, N, a.i, j));
      return { j, path: isoF.sp.get(key) };
    }
    function overlay(ctx, C, at, where, a, mView, qOver) {
      const m = mView || st.m, qm = qOver || Q[m];
      if (hov >= 0 && hov < N && (!a || hov !== a.i)) { const [x, y] = at(hov); ctx.beginPath(); ctx.arc(x, y, where === 'small' ? 5 : 8, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.6; ctx.stroke(); }
      if (!a) return;
      const i = a.i, [xi, yi] = at(i);
      const mapKnown = !hidden() && sOn('y');   // neighbor lines and paths tell what the map did: not before the guess or its stage
      if (st.show.nbr && where !== 'small' && qm && mapKnown) {
        const nd = A.neighborDiff(origK(i), qm.knn[i]);
        const line = (j, col, dash) => { const [x, y] = at(j); ctx.beginPath(); ctx.moveTo(xi, yi); ctx.lineTo(x, y); ctx.strokeStyle = col; ctx.lineWidth = 1.8; ctx.setLineDash(dash ? [4, 3] : []); ctx.stroke(); ctx.setLineDash([]); ctx.beginPath(); ctx.arc(x, y, 4.2, 0, 7); ctx.strokeStyle = col; ctx.lineWidth = 1.6; ctx.stroke(); };
        nd.lost.forEach(j => line(j, PG.rgba(C.rose, 0.9), false)); nd.added.forEach(j => line(j, C.gold, true)); nd.kept.forEach(j => line(j, C.green, false));
      }
      if (m === 'iso' && where !== 'small' && !hidden() && sOn('geo')) {
        const { j, path } = isoPath(a);
        if (j >= 0) {
          const [xj, yj] = at(j);
          if (where === 'three') { ctx.beginPath(); ctx.moveTo(xi, yi); ctx.lineTo(xj, yj); ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.5; ctx.setLineDash([6, 4]); ctx.stroke(); ctx.setLineDash([]); }
          if (path) { ctx.beginPath(); path.forEach((p, t) => { const [x, y] = at(p); t ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.strokeStyle = C.purple; ctx.lineWidth = 3.2; ctx.stroke(); }
          ctx.beginPath(); ctx.arc(xj, yj, 7.5, 0, 7); ctx.fillStyle = PG.rgba(C.purple, 0.25); ctx.fill(); ctx.strokeStyle = C.purple; ctx.lineWidth = 2.2; ctx.stroke();
          PG.text(ctx, a.j != null ? 'second point' : 'longest detour', xj + 10, yj - 10, { C, size: 10.5, bold: true, color: C.purple, halo: true });
        }
      }
      if (m === 'pca' && where === 'three' && p3 && sOn('z')) { const hp = p3.P3(proj2(i, pcaAxes3())); ctx.beginPath(); ctx.moveTo(xi, yi); ctx.lineTo(hp[0], hp[1]); ctx.strokeStyle = C.purple; ctx.lineWidth = 2.4; ctx.stroke(); ctx.beginPath(); ctx.arc(hp[0], hp[1], 3.5, 0, 7); ctx.fillStyle = C.purple; ctx.fill(); }
      ctx.beginPath(); ctx.arc(xi, yi, where === 'small' ? 5 : 8.5, 0, 7); ctx.fillStyle = PG.rgba(C.purple, 0.18); ctx.fill(); ctx.strokeStyle = C.purple; ctx.lineWidth = 2.4; ctx.stroke();
    }
    function tsneArrows(ctx, C, pos, snap) {
      const a = activePt(); if (!a) return;
      const pt = snap ? tsPoint(snap.Yf, snap.it, a.i) : A.tsnePoint(TP, ts.Y, N, a.i, ts.iter < EXIT ? st.ex : 1);
      const [x, y] = pos[a.i], gmax = Math.max(1e-12, Math.hypot(...pt.attract), Math.hypot(...pt.repel)), L = 46 / gmax;
      // the step moves against the gradient: −∂C/∂y
      PG.arrow(ctx, x, y, x - L * pt.attract[0], y + L * pt.attract[1], { color: C.teal, lw: 2.2 });
      PG.arrow(ctx, x, y, x - L * pt.repel[0], y + L * pt.repel[1], { color: C.orange, lw: 2.2 });
      PG.arrow(ctx, x, y, x - L * pt.grad[0], y + L * pt.grad[1], { color: C.ink, lw: 3 });
    }

    /* ---------- the detail strip ---------- */
    let scatCache = {};
    function drawDetail() {
      if (!cvDet.visible() || !D) return;
      const { ctx, w, h } = cvDet.fit(), C = PG.col();
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
      const half = w < 520 ? null : Math.round(w * (st.m === 'pca' && D.image ? 0.4 : 0.5));
      const boxL = half ? [0, 0, half, h] : [0, 0, w, h / 2], boxR = half ? [half, 0, w - half, h] : [0, h / 2, w, h / 2];
      detBoxes = {};
      if (st.m === 'pca') { scree(ctx, C, boxL); if (D.image) strip(ctx, C, boxR); else errHist(ctx, C, boxR); }
      else if (st.m === 'mds') { shepard(ctx, C, boxL, 'mds'); spectrum(ctx, C, boxR); }
      else if (st.m === 'iso') { geoScatter(ctx, C, boxL); shepard(ctx, C, boxR, 'iso'); }
      else { klCurve(ctx, C, boxL); sigmaHist(ctx, C, boxR); }
      ctx.strokeStyle = C.line; ctx.beginPath(); if (half) { ctx.moveTo(half + 0.5, 8); ctx.lineTo(half + 0.5, h - 8); } else { ctx.moveTo(8, h / 2 + 0.5); ctx.lineTo(w - 8, h / 2 + 0.5); } ctx.stroke();
    }
    let detBoxes = {};
    const title = (ctx, C, b, s) => PG.text(ctx, s, b[0] + 10, b[1] + 12, { C, size: 11, bold: true, color: C.ink2 });
    function scree(ctx, C, b) {
      const kmax = Math.min(D.d, 12), x0 = b[0] + 30, x1 = b[0] + b[2] - 12, y0 = b[1] + 24, y1 = b[1] + b[3] - 20, bw = (x1 - x0) / kmax;
      title(ctx, C, b, 'Variance explained by each component (bars) and in total (line)');
      ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(x0, y1 + 0.5); ctx.lineTo(x1, y1 + 0.5); ctx.stroke();
      const a = insp.active(), rects = [];
      let cum = 0; const pts = [];
      for (let j = 0; j < kmax; j++) {
        const r = pcaF.ratio[j], hh = (y1 - y0) * r, x = x0 + j * bw;
        ctx.fillStyle = j === 0 ? C.blue : j === 1 ? C.orange : j < st.rk ? C.teal : PG.rgba(C.slate, 0.45);
        ctx.fillRect(x + 2, y1 - hh, bw - 4, hh);
        if (a && a.kind === 'pc' && a.j === j) { ctx.strokeStyle = C.purple; ctx.lineWidth = 2.2; ctx.strokeRect(x + 1, y1 - hh - 1, bw - 2, hh + 2); }
        PG.text(ctx, String(j + 1), x + bw / 2, y1 + 9, { C, size: 9.5, align: 'center', color: C.ink2 });
        if (bw > 26) PG.text(ctx, (100 * r).toFixed(0) + '%', x + bw / 2, y1 - hh - 7, { C, size: 9.5, align: 'center', color: C.ink2 });
        cum += r; pts.push([x + bw / 2, y1 - (y1 - y0) * cum]); rects.push([x, y0 - 10, bw, y1 - y0 + 20, j]);
      }
      ctx.beginPath(); pts.forEach((p, t) => (t ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.strokeStyle = C.purple; ctx.lineWidth = 1.8; ctx.stroke();
      pts.forEach((p, t) => { ctx.beginPath(); ctx.arc(p[0], p[1], t === st.rk - 1 ? 4 : 2.3, 0, 7); ctx.fillStyle = C.purple; ctx.fill(); });
      const kc = Math.min(st.rk, kmax) - 1; if (kc >= 0) PG.text(ctx, `k = ${st.rk}: ${(100 * pcaF.ratio.slice(0, st.rk).reduce((s, v) => s + v, 0)).toFixed(1)}%`, pts[kc][0] + 6, pts[kc][1] - 8, { C, size: 10.5, bold: true, color: C.purple, halo: true });
      PG.text(ctx, '100%', x0 - 4, y0, { C, size: 9, align: 'right', color: C.ink2 }); PG.text(ctx, '0', x0 - 4, y1, { C, size: 9, align: 'right', color: C.ink2 });
      detBoxes.scree = rects;
    }
    function stripIdx() {
      const idx = []; for (let c = 0; c < 10; c++) { const i = D.labels.indexOf(c); if (i >= 0) idx.push(i); }
      const a = activePt(); if (a && !idx.includes(a.i)) idx[0] = a.i;
      return idx;
    }
    function strip(ctx, C, b) {
      const idx = stripIdx(), cols = idx.length, lab = 58, s = Math.min((b[2] - lab - 14) / cols - 4, (b[3] - 36) / 2 - 4), y0 = b[1] + 22, a = activePt();
      title(ctx, C, b, `Reconstruction from k = ${st.rk} of 64 components: x̂ = μ + Σ z_j w_j`);
      PG.text(ctx, 'original', b[0] + 8, y0 + s / 2, { C, size: 10, color: C.ink2 }); PG.text(ctx, `k = ${st.rk}`, b[0] + 8, y0 + s * 1.5 + 6, { C, size: 10, bold: true, color: C.purple });
      detBoxes.strip = [];
      idx.forEach((i, c) => {
        const x = b[0] + lab + c * (s + 4), xh = pcaF.reconstruct(pcaF.Z[i], st.rk);
        img8(ctx, D.X[i], x, y0, s, C); img8(ctx, xh, x, y0 + s + 6, s, C);
        if (a && a.i === i) { ctx.strokeStyle = C.purple; ctx.lineWidth = 2.2; ctx.strokeRect(x - 2, y0 - 2, s + 4, 2 * s + 10); }
        detBoxes.strip.push([x, y0, s, 2 * s + 6, i]);
      });
    }
    function errHist(ctx, C, b) {
      const k = st.rk, errs = pcaF.Z.map(z => z.slice(k).reduce((s, v) => s + v * v, 0)), mx = Math.max(1e-12, ...errs), nb = 24, cnt = new Array(nb).fill(0);
      errs.forEach(e => cnt[Math.min(nb - 1, Math.floor(nb * e / mx))]++);
      const x0 = b[0] + 14, x1 = b[0] + b[2] - 12, y0 = b[1] + 26, y1 = b[1] + b[3] - 20, bw = (x1 - x0) / nb, cm = Math.max(...cnt);
      title(ctx, C, b, k >= D.d ? `k = ${k} keeps every dimension: no error` : `Squared reconstruction error ‖x − x̂‖² of each point, k = ${k}`);
      cnt.forEach((c, t) => { const hh = (y1 - y0) * c / cm; ctx.fillStyle = PG.rgba(C.teal, 0.75); ctx.fillRect(x0 + t * bw + 1, y1 - hh, bw - 2, hh); });
      ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(x0, y1 + 0.5); ctx.lineTo(x1, y1 + 0.5); ctx.stroke();
      PG.text(ctx, '0', x0, y1 + 9, { C, size: 9.5, color: C.ink2 }); PG.text(ctx, F(mx, 2), x1, y1 + 9, { C, size: 9.5, align: 'right', color: C.ink2 });
      const a = activePt(); if (a) { const x = x0 + (x1 - x0) * errs[a.i] / mx; ctx.strokeStyle = C.purple; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x, y0); ctx.lineTo(x, y1); ctx.stroke(); PG.text(ctx, '#' + a.i, x + 4, y0 + 4, { C, size: 10, bold: true, color: C.purple, halo: true }); }
      const tot = errs.reduce((s, v) => s + v, 0) / (N - 1);
      PG.text(ctx, `mean = Σ_{j>k} λ_j·(n−1)/n = ${F(tot * (N - 1) / N, 3)}`, x1, y0 + 2, { C, size: 10, align: 'right', color: C.ink2, halo: true });
    }
    // a scatter of pair distances (cached as an image), with the active point's pairs on top
    function pairScatter(ctx, C, b, key, fx, fy, labx, laby, diag) {
      const x0 = b[0] + 34, x1 = b[0] + b[2] - 12, y0 = b[1] + 24, y1 = b[1] + b[3] - 22, W = Math.max(10, x1 - x0), H = Math.max(10, y1 - y0);
      const ck = [key, W, H, C.surface, C.blue].join('|');
      let im = scatCache[key], mx, my;
      if (im && im.ck === ck) { mx = im.mx; my = im.my; }
      else {
        mx = 0; my = 0; for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) { const a = fx(i, j), c = fy(i, j); if (isFinite(a) && a > mx) mx = a; if (isFinite(c) && c > my) my = c; }
        if (diag) mx = my = Math.max(mx, my);
        const cv = document.createElement('canvas'), dpr = Math.min(2, window.devicePixelRatio || 1); cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
        const c2 = cv.getContext('2d'); c2.setTransform(dpr, 0, 0, dpr, 0, 0); c2.fillStyle = PG.rgba(C.blue, 0.22);
        const tot = N * (N - 1) / 2, stride = Math.max(1, Math.floor(tot / 20000)); let t = 0;
        for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) { if ((t++ % stride)) continue; const a = fx(i, j), c = fy(i, j); if (!isFinite(a) || !isFinite(c)) continue; c2.fillRect(W * a / mx - 0.8, H - H * c / my - 0.8, 1.6, 1.6); }
        im = scatCache[key] = { cv, ck, mx, my };
      }
      ctx.drawImage(im.cv, x0, y0, W, H);
      ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(x0 + 0.5, y0 + 0.5, W, H);
      if (diag) { ctx.strokeStyle = PG.rgba(C.ink2, 0.6); ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(x0, y1); ctx.lineTo(x1, y0); ctx.stroke(); ctx.setLineDash([]); }
      PG.text(ctx, labx, (x0 + x1) / 2, y1 + 11, { C, size: 9.5, align: 'center', color: C.ink2 });
      ctx.save(); ctx.translate(b[0] + 11, (y0 + y1) / 2); ctx.rotate(-Math.PI / 2); PG.text(ctx, laby, 0, 0, { C, size: 9.5, align: 'center', color: C.ink2 }); ctx.restore();
      const a = activePt();
      if (a) { ctx.fillStyle = C.purple; for (let j = 0; j < N; j++) { if (j === a.i) continue; const u = fx(a.i, j), c = fy(a.i, j); if (!isFinite(u) || !isFinite(c)) continue; ctx.fillRect(x0 + W * u / mx - 1.5, y1 - H * c / my - 1.5, 3, 3); } }
      return { x0, y0, x1, y1, mx, my };
    }
    const embD = m => { const Y = emb(m); return (i, j) => Math.hypot(Y[i][0] - Y[j][0], Y[i][1] - Y[j][1]); };
    function shepard(ctx, C, b, m) {
      const f = m === 'iso' ? (i, j) => isoF.G[i * N + j] : (i, j) => Math.sqrt(mdsF.DD[i * N + j]);
      const which = m === 'iso' ? 'geodesic distance' : (st.md === 'l1' ? 'Manhattan distance' : 'distance in the data');
      title(ctx, C, b, `Shepard diagram: 2-D distance against ${which}`);
      pairScatter(ctx, C, b, m + ':' + (m === 'iso' ? isoF.ver : mdsF.ver), f, embD(m), which, 'distance in 2-D', true);
      if (m === 'iso') PG.text(ctx, `residual variance 1 − R² = ${isoF.resVar.toFixed(3)}`, b[0] + b[2] - 14, b[1] + 32, { C, size: 10, align: 'right', color: C.ink2, halo: true });
    }
    function geoScatter(ctx, C, b) {
      title(ctx, C, b, 'Geodesic (along the graph) against straight-line distance');
      pairScatter(ctx, C, b, 'geo:' + isoF.ver, (i, j) => Math.sqrt(D2[i * N + j]), (i, j) => isoF.G[i * N + j], 'straight-line distance', 'geodesic', true);
    }
    function spectrum(ctx, C, b) {
      const r = mdsF.ritz, top = r.slice(0, 6), bot = r.slice(Math.max(6, r.length - 4)).filter(v => v < -1e-9 * Math.abs(r[0]));
      const vals = top.concat(bot), mx = Math.max(...vals.map(Math.abs)), x0 = b[0] + 16, x1 = b[0] + b[2] - 12, ym = b[1] + b[3] / 2 + 6, hh = b[3] / 2 - 26, bw = (x1 - x0) / Math.max(1, vals.length);
      title(ctx, C, b, bot.length ? 'Eigenvalues of B: largest and most negative (Lanczos estimates)' : 'Largest eigenvalues of B = −½ J D² J');
      ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(x0, ym + 0.5); ctx.lineTo(x1, ym + 0.5); ctx.stroke();
      vals.forEach((v, t) => { const hgt = hh * Math.abs(v) / mx, x = x0 + t * bw; ctx.fillStyle = v < 0 ? C.rose : t < 2 ? [C.blue, C.orange][t] : PG.rgba(C.slate, 0.55); ctx.fillRect(x + 3, v >= 0 ? ym - hgt : ym, bw - 6, hgt); PG.text(ctx, F(v, 1), x + bw / 2, v >= 0 ? ym - hgt - 7 : ym + hgt + 8, { C, size: 9, align: 'center', color: C.ink2 }); });
      if (bot.length) PG.text(ctx, 'negative: not Euclidean', x1, b[1] + b[3] - 8, { C, size: 10, bold: true, align: 'right', color: C.rose });
    }
    function klCurve(ctx, C, b) {
      const hs = ts.hist, x0 = b[0] + 36, x1 = b[0] + b[2] - 12, y0 = b[1] + 24, y1 = b[1] + b[3] - 20;
      title(ctx, C, b, `KL(P‖Q) at each iteration · ${ts.iter} of ${MAXIT}`);
      const ex = (x1 - x0) * Math.min(EXIT, MAXIT) / MAXIT;
      ctx.fillStyle = PG.rgba(C.gold, 0.16); ctx.fillRect(x0, y0, ex, y1 - y0);
      PG.text(ctx, 'early exaggeration', x0 + 4, y1 - 8, { C, size: 9.5, color: C.ink2 });
      ctx.strokeStyle = C.line; ctx.strokeRect(x0 + 0.5, y0 + 0.5, x1 - x0, y1 - y0);
      if (!hs.length) { PG.text(ctx, 'Press Play to run t-SNE', (x0 + x1) / 2, (y0 + y1) / 2, { C, size: 11, align: 'center', color: C.ink2 }); return; }
      const my = Math.max(...hs.map(h => h[1])) * 1.05;
      ctx.beginPath(); hs.forEach((hh, t) => { const x = x0 + (x1 - x0) * hh[0] / MAXIT, y = y1 - (y1 - y0) * hh[1] / my; t ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      ctx.strokeStyle = C.purple; ctx.lineWidth = 2; ctx.stroke();
      PG.text(ctx, F(my, 2), x0 - 4, y0 + 4, { C, size: 9, align: 'right', color: C.ink2 }); PG.text(ctx, '0', x0 - 4, y1, { C, size: 9, align: 'right', color: C.ink2 });
      const last = hs[hs.length - 1]; PG.text(ctx, 'KL ' + last[1].toFixed(3), x0 + (x1 - x0) * last[0] / MAXIT + 6, y1 - (y1 - y0) * last[1] / my - 8, { C, size: 10.5, bold: true, color: C.purple, halo: true });
    }
    function sigmaHist(ctx, C, b) {
      const s = TP.sigma, lo = Math.min(...s), hi = Math.max(...s), nb = 24, cnt = new Array(nb).fill(0), span = Math.max(1e-12, hi - lo);
      s.forEach(v => cnt[Math.min(nb - 1, Math.floor(nb * (v - lo) / span))]++);
      const x0 = b[0] + 14, x1 = b[0] + b[2] - 12, y0 = b[1] + 26, y1 = b[1] + b[3] - 20, bw = (x1 - x0) / nb, cm = Math.max(...cnt);
      title(ctx, C, b, `Gaussian width σ_i of each point for perplexity ${TP.perplexity}`);
      cnt.forEach((c, t) => { const hh = (y1 - y0) * c / cm; ctx.fillStyle = PG.rgba(C.teal, 0.75); ctx.fillRect(x0 + t * bw + 1, y1 - hh, bw - 2, hh); });
      ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(x0, y1 + 0.5); ctx.lineTo(x1, y1 + 0.5); ctx.stroke();
      PG.text(ctx, F(lo, 2), x0, y1 + 9, { C, size: 9.5, color: C.ink2 }); PG.text(ctx, F(hi, 2), x1, y1 + 9, { C, size: 9.5, align: 'right', color: C.ink2 });
      PG.text(ctx, 'dense regions get small σ', x1, y0 + 2, { C, size: 10, align: 'right', color: C.ink2, halo: true });
      const a = activePt(); if (a) { const x = x0 + (x1 - x0) * (s[a.i] - lo) / span; ctx.strokeStyle = C.purple; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x, y0); ctx.lineTo(x, y1); ctx.stroke(); PG.text(ctx, 'σ #' + a.i, x + 4, y0 + 14, { C, size: 10, bold: true, color: C.purple, halo: true }); }
    }

    /* ---------- drawing all ---------- */
    function drawAll() {
      if (!D) return;
      draw3();
      drawEmb(cvBig, st.m, 'big', true);
      METHODS.forEach(m => drawEmb(cvSm[m], m, 'sm_' + m, false));
      if (st.mix === 'showdown') drawEmb(cvB, st.mb, 'bigB', true);
      drawDetail(); captions(); metrics();
    }
    function tsneFrame() {
      if (!runner.playing()) quality('tsne');
      drawEmb(cvSm.tsne, 'tsne', 'sm_tsne', false);
      if (st.m === 'tsne') { drawEmb(cvBig, 'tsne', 'big', true); drawDetail(); }
      captions(); metrics();
      const now = performance.now();
      // while playing, refresh the Inspector about once a second (it re-typesets its math each time)
      if (!runner.playing() || now - lastRefresh > 1000) { lastRefresh = now; const a = insp.active(); if (st.m === 'tsne' || (a && (a.kind === 'brush' || (a.kind === 'method' && a.id === 'tsne')))) insp.refresh(); }
    }
    function captions() {
      const r3 = 100 * (pcaF.ratio[0] + (pcaF.ratio[1] || 0) + (pcaF.ratio[2] || 0));
      setCap(cv3, D.d === 3 ? (D.ext ? 'Your three columns (standardized)' : 'Original data (3-D)') : D.d < 3 ? `The ${D.d} principal components of the data (flat: there is no third)` : `First three principal components of the ${D.d}-D data (${r3.toFixed(0)}% of the variance)`);
      const sd = st.mix === 'showdown';
      setCap(cvBig, hidden() ? 'Hidden until you guess' : (sd ? 'A · ' : '') + NAME[st.m] + ' map' + (st.m === 'tsne' && st.mix !== 'story' ? ` · iteration ${ts.iter}` : ''));
      setCap(cvB, 'B · ' + NAME[st.mb] + ' map');
      runner.info(`iteration ${ts.iter} · KL ${isFinite(ts.kl) ? ts.kl.toFixed(3) : '–'}`);
    }
    function metrics() {
      const full = `Trustworthiness uses k = ${KT}; "neighbors kept" is the average share of each point's ${st.k} nearest neighbors in the data that stay among its ${st.k} nearest in the ${NAME[st.m]} map. ` + METHODS.map(m => `${NAME[m]} ${Q[m] ? Q[m].trust.toFixed(3) : '–'}`).join(' · ');
      // before a guess the full note is laid out invisibly under the message, so revealing it keeps the lab's height
      if (hidden()) { met.set('?', '?', (100 * (pcaF.ratio[0] + pcaF.ratio[1])).toFixed(1) + '%'); metNote.innerHTML = `<span class="dr-mn"><span class="dr-mn-h" aria-hidden="true">${full}</span><span>The scores of the four maps are hidden until you guess.</span></span>`; return; }
      const q = Q[st.m]; if (!q) return;
      met.set(q.trust.toFixed(3), (100 * q.pres).toFixed(0) + '%', (100 * (pcaF.ratio[0] + pcaF.ratio[1])).toFixed(1) + '%');
      metNote.innerHTML = full;
    }
    let dsoon = 0;
    const drawSoon = () => { cancelAnimationFrame(dsoon); dsoon = requestAnimationFrame(drawAll); };
    let d3soon = 0;
    const draw3Soon = () => { cancelAnimationFrame(d3soon); d3soon = requestAnimationFrame(draw3); };

    /* ---------- pointer: hover, click, brush, rotate ---------- */
    let brushing = null, rotating = null;
    function drawBrush(ctx, C) {
      const b = brushing; if (!b || b.pts.length < 2) return;
      ctx.beginPath();
      if (st.shape === 'rect') { const [p, q] = [b.pts[0], b.pts[b.pts.length - 1]]; ctx.rect(Math.min(p[0], q[0]), Math.min(p[1], q[1]), Math.abs(q[0] - p[0]), Math.abs(q[1] - p[1])); }
      else { b.pts.forEach((p, t) => (t ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.closePath(); }
      ctx.fillStyle = PG.rgba(C.blue, 0.1); ctx.fill(); ctx.strokeStyle = C.blue; ctx.lineWidth = 1.5; ctx.setLineDash([5, 3]); ctx.stroke(); ctx.setLineDash([]);
    }
    const inPoly = (x, y, poly) => { let c = false; for (let a = 0, b = poly.length - 1; a < poly.length; b = a++) { const [xa, ya] = poly[a], [xb, yb] = poly[b]; if ((ya > y) !== (yb > y) && x < (xb - xa) * (y - ya) / (yb - ya) + xa) c = !c; } return c; };
    function posOf(name) { if (name === 'three') return p3 ? Array.from({ length: N }, (_, i) => [p3.sx[i], p3.sy[i]]) : null; return views[name] ? views[name].pos : null; }
    function nearest(name, p, rad) {
      const pos = posOf(name); if (!pos) return -1;
      let b = -1, bd = rad;
      for (let i = 0; i < N; i++) { const d = Math.hypot(pos[i][0] - p.x, pos[i][1] - p.y) - (name === 'three' && p3 ? 2.5 * p3.depth[i] : 0); if (d < bd) { bd = d; b = i; } }
      return b;
    }
    function applyBrush() {
      const b = brushing, pos = posOf(b.view); brushing = null;
      if (!pos || b.pts.length < 2) return;
      const [p, q] = [b.pts[0], b.pts[b.pts.length - 1]];
      const x0 = Math.min(p[0], q[0]), x1 = Math.max(p[0], q[0]), y0 = Math.min(p[1], q[1]), y1 = Math.max(p[1], q[1]);
      if (st.shape === 'rect' ? (x1 - x0 < 4 && y1 - y0 < 4) : b.pts.length < 4) return;
      if (!b.add) sel.fill(0);
      for (let i = 0; i < N; i++) { const [x, y] = pos[i]; if (st.shape === 'rect' ? (x >= x0 && x <= x1 && y >= y0 && y <= y1) : inPoly(x, y, b.pts)) sel[i] = 1; }
      nSel = sel.reduce((s, v) => s + v, 0);
      if (mixOn()) return;   // in a mode the Inspector stays on the focus point and the diagram
      if (nSel) insp.pin({ kind: 'brush', id: 'b' + (++brushVer) }); else insp.pin(null);
    }
    function clearBrush() { sel.fill(0); nSel = 0; }
    function clickPoint(i, shift) {
      if (mixOn()) {   // a mode explains one focus point; with Isomap, Shift-click picks the second point of the geodesic
        if (st.m === 'iso' && shift && i !== st.fp) st.fj = i; else { st.fp = i; st.fj = null; }
        renderMix(); insp.refresh(); return;
      }
      const a = insp.pinned;
      if (a && a.kind === 'pt') {
        if (a.i === i) { insp.pin(null); return; }
        if (st.m === 'iso') { insp.pin({ kind: 'pt', id: a.i + ':' + i, i: a.i, j: i }); return; }
      }
      insp.pin({ kind: 'pt', id: i + ':', i, j: null });
    }
    function attach(cv, name) {
      const el = cv.el, small = name.startsWith('sm_');
      PG.pointer(el, {
        down: p => {
          if (small && p.e.pointerType === 'touch') return false;   // on touch the small maps scroll the page; a tap still clicks
          if (name === 'three' && st.drag === 'rotate' && !p.e.shiftKey) { rotating = { x: p.x, y: p.y, yaw: st.yaw, pitch: st.pitch }; return true; }
          // Shift adds to the selection (in the rotating 3-D view, Shift-drag is how you select, so it starts a new one)
          brushing = { view: name, pts: [[p.x, p.y]], add: !!p.e.shiftKey && !(name === 'three' && st.drag === 'rotate') };
          return true;
        },
        drag: p => {
          if (rotating) { st.yaw = rotating.yaw + (p.x - rotating.x) * 0.01; st.pitch = Math.max(-1.55, Math.min(1.55, rotating.pitch + (p.y - rotating.y) * 0.01)); draw3Soon(); return; }
          if (brushing) { if (st.shape === 'rect') brushing.pts = [brushing.pts[0], [p.x, p.y]]; else brushing.pts.push([p.x, p.y]); if (name === 'three') draw3Soon(); else if (name === 'big') { cancelAnimationFrame(dsoon); dsoon = requestAnimationFrame(() => drawEmb(cvBig, st.m, 'big', true)); } else if (name === 'bigB') { cancelAnimationFrame(dsoon); dsoon = requestAnimationFrame(() => drawEmb(cvB, st.mb, 'bigB', true)); } else { const m = name.slice(3); cancelAnimationFrame(dsoon); dsoon = requestAnimationFrame(() => drawEmb(cvSm[m], m, name, false)); } }
        },
        up: () => {
          if (rotating) { rotating = null; return; }
          if (brushing) { const b = brushing; applyBrush(); if (b.pts.length > 1) drawAll(); }
        },
        click: p => {
          rotating = null; brushing = null;
          if (small) { const m = name.slice(3); if (m !== st.m) { chooseMethod(m); return; } }
          const i = nearest(name, p, small ? 7 : 9);
          if (i >= 0) clickPoint(i, p.e.shiftKey); else { if (!mixOn()) insp.pin(null); clearBrush(); }
          drawAll();
        },
        hover: p => {
          if (rotating || brushing) return;
          const i = nearest(name, p, small ? 6 : 9);
          el.style.cursor = i >= 0 ? 'pointer' : small ? 'pointer' : name === 'three' && st.drag === 'rotate' ? 'grab' : 'crosshair';
          if (i !== hov) { hov = i; if (!mixOn()) insp.hover(i >= 0 ? { kind: 'pt', id: i + ':', i, j: null } : small ? { kind: 'method', id: name.slice(3) } : null); drawSoon(); }
          else if (i < 0 && small && !mixOn()) insp.hover({ kind: 'method', id: name.slice(3) });
        },
        leave: () => { if (hov >= 0) { hov = -1; drawSoon(); } if (!mixOn()) insp.hover(null); }
      });
      el.addEventListener('keydown', e => {
        if (e.key === 'Escape') { insp.pin(null); clearBrush(); drawAll(); return; }
        if (name === 'three') {
          const d = { ArrowLeft: [-0.12, 0], ArrowRight: [0.12, 0], ArrowUp: [0, -0.12], ArrowDown: [0, 0.12] }[e.key];
          if (d) { e.preventDefault(); st.yaw += d[0]; st.pitch = Math.max(-1.55, Math.min(1.55, st.pitch + d[1])); draw3(); }
        } else if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault(); if (small) chooseMethod(name.slice(3)); else if (mixOn()) { clickPoint((st.fp + 1) % N); drawAll(); } else { const a = insp.pinned; const i = a && a.kind === 'pt' ? (a.i + 1) % N : 0; insp.pin({ kind: 'pt', id: i + ':', i, j: null }); drawAll(); }
        }
      });
    }
    function attachDetail() {
      const hit = p => {
        if (detBoxes.scree && st.m === 'pca') for (const r of detBoxes.scree) if (p.x >= r[0] && p.x <= r[0] + r[2] && p.y >= r[1] && p.y <= r[1] + r[3]) return { kind: 'pc', id: 'pc' + r[4], j: r[4] };
        if (detBoxes.strip && st.m === 'pca') for (const r of detBoxes.strip) if (p.x >= r[0] && p.x <= r[0] + r[2] && p.y >= r[1] && p.y <= r[1] + r[3]) return { kind: 'pt', id: r[4] + ':', i: r[4], j: null };
        return null;
      };
      PG.pointer(cvDet.el, {
        click: p => { const s = hit(p); if (s) { insp.toggle(s); drawAll(); } },
        hover: p => { const s = hit(p); cvDet.el.style.cursor = s ? 'pointer' : 'default'; insp.hover(s); if (s && s.kind === 'pt') { if (hov !== s.i) { hov = s.i; drawSoon(); } } else if (hov >= 0) { hov = -1; drawSoon(); } },
        leave: () => insp.hover(null)
      });
    }

    /* ---------- Inspector ---------- */
    const chip = (c, t) => `<span class="dr-chip" style="--c:${c}">${t}</span>`;
    const ptName = i => D.ext ? (D.labels ? `group “${groupName(D.labels[i])}”` : `rank ${D.t[i].toFixed(2)} on PC1 (0 lowest, 1 highest)`) + `, table row ${EXT.built.rows[i] + 1}` : D.t ? `position ${D.t[i].toFixed(2)} along the ${st.data === 'roll' ? 'roll' : 'S'}` : D.image ? `an image of the digit ${D.labels[i]}` : `cluster ${D.labels[i] + 1}`;
    const ptDot = (i, C) => `<span class="dr-sw" style="--c:${colorOf(i, C)}"></span>`;
    function idleCard(m, C) {
      const q = Q[m], tr = q ? `trustworthiness ${q.trust.toFixed(3)}, ${(100 * q.pres).toFixed(0)}% of neighbors kept` : '';
      if (m === 'pca') {
        const k = Math.min(D.d, 4);
        return { kicker: LONG.pca, title: 'Keep the directions of largest variance', color: C.blue,
          body: `<p>PCA rotates the data so the first axis follows the largest spread, the second the largest spread left over, and so on. The 2-D picture is the shadow of the data on the plane of the first two axes (the blue plane in the 3-D view; thin lines drop each point onto it).</p><p>It is linear: it can squash a curled sheet, but never unroll it. Here: ${tr}.</p>`,
          tex: ['\\max_{\\lVert \\mathbf w\\rVert=1}\\ \\mathbf w^\\top S\\,\\mathbf w\\ \\Rightarrow\\ S\\mathbf w_j=\\lambda_j\\mathbf w_j,\\qquad S=\\tfrac{1}{n-1}\\sum_i(\\mathbf x_i-\\boldsymbol\\mu)(\\mathbf x_i-\\boldsymbol\\mu)^\\top', `\\frac{\\lambda_1+\\lambda_2}{\\sum_j\\lambda_j}=\\frac{${T.n(pcaF.values[0], 3)}+${T.n(pcaF.values[1], 3)}}{${T.n(pcaF.total, 3)}}=${T.n(pcaF.ratio[0] + pcaF.ratio[1], 3)}`],
          rows: [['component', 'eigenvalue λ · share']].concat(pcaF.values.slice(0, k).map((v, j) => [`PC${j + 1}`, `${F(v, 3)} · ${(100 * pcaF.ratio[j]).toFixed(1)}%`])),
          foot: 'Click a point to see its scores and reconstruction error, a bar of the scree chart to see a component, or drag in any view to select a group.' };
      }
      if (m === 'mds') {
        return { kicker: LONG.mds, title: 'Keep the distances, in the least-squares sense of inner products', color: C.teal,
          body: `<p>Classical multidimensional scaling (MDS) starts from the distances only. Double centering turns squared distances into inner products B; the best rank-2 approximation of B (its top two eigenvectors) gives the coordinates.</p><p>${st.md === 'l2' ? 'With Euclidean distances, B is the matrix of inner products of the centered data, so the answer is exactly the picture of principal component analysis (PCA).' : 'Manhattan distances do not come from points in any Euclidean space, so B has negative eigenvalues (red bars below) and no map can match all distances.'} Here: ${tr}.</p>`,
          tex: ['B=-\\tfrac12 J D^{(2)} J,\\quad J=I-\\tfrac1n\\mathbf 1\\mathbf 1^\\top', '\\min_{Y}\\ \\lVert B-YY^\\top\\rVert_F^2\\ \\Rightarrow\\ Y=[\\sqrt{\\lambda_1}\\mathbf v_1,\\ \\sqrt{\\lambda_2}\\mathbf v_2]', `\\lambda_1=${T.n(mdsF.values[0], 2)},\\ \\lambda_2=${T.n(mdsF.values[1], 2)},\\ \\operatorname{tr}B=${T.n(mdsF.trace, 2)}`],
          rows: [['(λ₁ + λ₂) / tr B', mdsF.trace > 0 ? (100 * (mdsF.values[0] + mdsF.values[1]) / mdsF.trace).toFixed(1) + '%' : '–'], ['most negative eigenvalue', mdsF.negative.length ? F(Math.min(...mdsF.ritz), 2) : 'none (B is positive semidefinite)']],
          foot: 'Click a point to see its coordinates and how well its distances survive.' };
      }
      if (m === 'iso') {
        return { kicker: LONG.iso, title: 'Measure distance along the data, then lay it flat', color: C.purple,
          body: `<p>Isomap replaces straight-line distance by distance along the data: hop from neighbor to neighbor on a k-nearest-neighbor graph. On a rolled sheet this is the distance an ant would walk. Classical multidimensional scaling (MDS) on these geodesic distances unrolls the sheet.</p><p>One edge that jumps between layers (a short circuit, drawn in red) can ruin it: raise k or the noise to see. Here: ${tr}.</p>`,
          steps: [`Graph: connect each point to its k = ${st.ik} nearest neighbors (${isoF.edges} edges${isoF.pieces > 1 ? `, ${isoF.pieces} pieces joined` : ''}).`, 'Geodesics: shortest paths through the graph (Dijkstra from every point).', 'Classical MDS on the geodesic distances.'],
          tex: ['d_G(i,j)=\\min_{\\text{paths } i\\to j}\\ \\sum_{\\text{edges }(a,b)}\\lVert\\mathbf x_a-\\mathbf x_b\\rVert', `B=-\\tfrac12 J D_G^{(2)}J,\\qquad 1-R^2\\big(d_G,\\ d_Y\\big)=${T.n(isoF.resVar, 3)}`],
          rows: D.sheet ? [['short-circuit edges', String(shortEdges.length)]] : null,
          foot: 'Click a point, then click a second one: the Inspector compares the walk along the graph (purple path) with the straight line. Without a second point it shows the longest detour.' };
      }
      return { kicker: LONG.tsne, title: 'Keep the neighborhoods, not the distances', color: C.orange,
        body: `<p>t-SNE turns distances into neighbor probabilities: a Gaussian around each point in the data (its width σ_i is set so every point has about ${TP.perplexity} effective neighbors, the perplexity) and a heavy-tailed Student-t in the map. It moves the map points to make the two match, by gradient descent on the Kullback–Leibler (KL) divergence.</p><p>Cluster sizes and the gaps between clusters in a t-SNE map carry little meaning. Here: ${tr}.</p>`,
        tex: ['p_{j\\mid i}=\\frac{e^{-\\lVert\\mathbf x_i-\\mathbf x_j\\rVert^2/2\\sigma_i^2}}{\\sum_{k\\ne i}e^{-\\lVert\\mathbf x_i-\\mathbf x_k\\rVert^2/2\\sigma_i^2}},\\quad p_{ij}=\\frac{p_{j\\mid i}+p_{i\\mid j}}{2n},\\quad q_{ij}=\\frac{(1+\\lVert\\mathbf y_i-\\mathbf y_j\\rVert^2)^{-1}}{\\sum_{k\\ne l}(1+\\lVert\\mathbf y_k-\\mathbf y_l\\rVert^2)^{-1}}', `C=\\mathrm{KL}(P\\,\\Vert\\,Q)=\\sum_{i\\ne j}p_{ij}\\log\\frac{p_{ij}}{q_{ij}}=${isFinite(ts.kl) ? T.n(ts.kl, 3) : '\\text{(not started)}'}`],
        rows: [['iteration', `${ts.iter} of ${MAXIT}`], ['phase', ts.iter < EXIT ? `early exaggeration (P × ${st.ex}), momentum 0.5` : 'normal, momentum 0.8'], ['learning rate η', String(st.lr)]],
        foot: ts.iter < EXIT && ts.iter > 0 ? 'KL can rise during early exaggeration: the gradient then follows α·P, not P, to pull clusters together first.' : 'Click a point to see its σ, its perplexity check, its p and q values and the forces on it (arrows).' };
    }
    function neighborPart(i, m, C) {
      const q = Q[m]; if (!q) return { html: '', nd: null };
      const nd = A.neighborDiff(origK(i), q.knn[i]);
      return { nd, html: `<p>Of its ${st.k} nearest neighbors in the data, ${chip(C.green, nd.kept.length + ' kept')} stay among its ${st.k} nearest in the ${NAME[m]} map and ${chip(C.rose, nd.lost.length + ' lost')} move away; ${chip(C.gold, nd.added.length + ' new')} points crowd in that were not neighbors.</p>` };
    }
    function explainPt(a, C) {
      const i = a.i, m = st.m; if (i >= N) return null;
      const nb = neighborPart(i, m, C), kept = nb.nd ? nb.nd.kept.length : 0;
      const card = { kicker: `${NAME[m]} · point #${i}`, title: `${kept} of ${st.k} neighbors kept`, color: colorOf(i, C), body: `<p>${ptDot(i, C)}Point #${i}: ${ptName(i)}.</p>` + nb.html };
      if (m === 'pca') {
        const z = pcaF.Z[i], k = st.rk, d = D.d, err = z.slice(k).reduce((s, v) => s + v * v, 0), x = D.X[i], xh = pcaF.reconstruct(z, k);
        const direct = x.reduce((s, v, t) => s + (v - xh[t]) ** 2, 0);
        const tail = z.slice(k, k + 4).map(v => T.n(v, 2) + '^2').join('+') + (d - k > 4 ? '+\\dots' : '');
        card.body += `<p>Its scores z are its coordinates along the principal axes. The 2-D map plots \\((z_1, z_2)\\). Keeping k = ${k} of ${d} components rebuilds \\(\\hat{\\mathbf x}\\); what is left out is exactly the dropped scores.</p>`;
        card.tex = [`\\mathbf z=W^\\top(\\mathbf x-\\boldsymbol\\mu)=${T.row(z.slice(0, Math.min(d, 4)), 2)}${d > 4 ? '\\dots' : ''}`,
          d === 3 ? `\\hat{\\mathbf x}=\\boldsymbol\\mu+\\sum_{j\\le ${k}}z_j\\mathbf w_j=${T.vec(xh, 2)},\\quad \\mathbf x=${T.vec(x, 2)}` : `\\hat{\\mathbf x}=\\boldsymbol\\mu+\\sum_{j=1}^{${k}}z_j\\mathbf w_j`,
          k < d ? `\\lVert\\mathbf x-\\hat{\\mathbf x}\\rVert^2=\\sum_{j>${k}}z_j^2=${tail}=${T.n(err, 4)}` : '\\lVert\\mathbf x-\\hat{\\mathbf x}\\rVert^2=0\\ \\text{(all components kept)}'];
        card.rows = [['error computed directly', F(direct, 4)], ['share of ‖x − μ‖² lost', F(err / Math.max(1e-12, z.reduce((s, v) => s + v * v, 0)), 3)]];
        if (D.image) card.mini = (ctx, w, h) => { const s = Math.min(h - 26, (w - 40) / 3); const lab = ['x', `x̂ (k = ${k})`, 'x − x̂']; [x, xh, x.map((v, t) => v - xh[t])].forEach((im, c) => { const xx = 10 + c * (s + 10); img8(ctx, im, xx, 18, s, C, c === 2); PG.text(ctx, lab[c], xx + s / 2, 9, { C, size: 10.5, align: 'center', color: C.ink2 }); }); };
        else card.mini = (ctx, w, h) => { const zz = z.map(v => v * v), mx = Math.max(1e-12, ...zz), bw = (w - 20) / d; zz.forEach((v, j) => { const hh = (h - 30) * v / mx; ctx.fillStyle = j < k ? C.teal : C.rose; ctx.fillRect(10 + j * bw + 1, h - 14 - hh, bw - 2, hh); PG.text(ctx, String(j + 1), 10 + j * bw + bw / 2, h - 6, { C, size: 9, align: 'center', color: C.ink2 }); }); PG.text(ctx, 'z_j² per component: kept (teal) and dropped (red, the error)', 10, 8, { C, size: 10, color: C.ink2 }); };
        return card;
      }
      if (m === 'mds') {
        const y = mdsF.Y[i], lam = mdsF.values, dd = j => Math.sqrt(mdsF.DD[i * N + j]), de = embD('mds');
        let s1 = 0, s0 = 0; for (let j = 0; j < N; j++) if (j !== i) { s1 += (de(i, j) - dd(j)) ** 2; s0 += dd(j) ** 2; }
        card.body += `<p>Its map coordinates come from the two top eigenvectors of B, each stretched by the square root of its eigenvalue. The scatter shows every distance from this point: in the data (across) and in the map (up).</p>`;
        card.tex = [`\\mathbf y_i=\\big(\\sqrt{\\lambda_1}\\,v_{1i},\\ \\sqrt{\\lambda_2}\\,v_{2i}\\big)=\\big(\\sqrt{${T.n(lam[0], 2)}}\\times${T.n(y[0] / Math.sqrt(Math.max(1e-300, lam[0])), 4)},\\ \\sqrt{${T.n(lam[1], 2)}}\\times${T.n(y[1] / Math.sqrt(Math.max(1e-300, lam[1])), 4)}\\big)=(${T.n(y[0], 3)},\\ ${T.n(y[1], 3)})`, `\\frac{\\sum_j(\\lVert\\mathbf y_i-\\mathbf y_j\\rVert-\\delta_{ij})^2}{\\sum_j\\delta_{ij}^2}=${T.n(s1 / Math.max(1e-300, s0), 4)}`];
        card.rows = [['δ = distance used', st.md === 'l1' ? 'Manhattan' : 'Euclidean']];
        card.mini = (ctx, w, h) => miniShepard(ctx, w, h, C, i, j => dd(j), j => de(i, j), nb.nd);
        return card;
      }
      if (m === 'iso') {
        const { j, path } = isoPath(a);
        if (j < 0) return card;
        const g = isoF.G[i * N + j], s = Math.sqrt(D2[i * N + j]), de = embD('iso')(i, j);
        card.title = a.j != null ? `Geodesic ${F(g, 2)} vs straight ${F(s, 2)}` : card.title;
        card.body += `<p>${a.j != null ? `Second point: #${j} (${ptName(j)}).` : `No second point picked, so the Inspector uses #${j}, the point with the longest detour (geodesic minus straight line). Click another point to choose.`} The purple path walks along the graph, ${path ? path.length - 1 : '?'} hops; the dashed line in the 3-D view is the straight shortcut.</p>`;
        card.tex = [`d_G(${i},${j})=\\sum_{\\text{path}}\\lVert\\mathbf x_a-\\mathbf x_b\\rVert=${T.n(g, 3)}`, `\\lVert\\mathbf x_{${i}}-\\mathbf x_{${j}}\\rVert=${T.n(s, 3)},\\qquad \\frac{d_G}{\\lVert\\cdot\\rVert}=${T.n(g / Math.max(1e-12, s), 2)}`, `\\lVert\\mathbf y_{${i}}-\\mathbf y_{${j}}\\rVert=${T.n(de, 3)}\\ \\text{(in the Isomap map)}`];
        const rows = [['hops on the path', path ? String(path.length - 1) : '–']];
        if (D.sheet) rows.push(['true distance on the flat sheet', F(Math.hypot(D.sheet[i][0] - D.sheet[j][0], D.sheet[i][1] - D.sheet[j][1]), 3)]);
        card.rows = rows;
        card.mini = (ctx, w, h) => { const vals = [['straight line', s, C.slate], ['geodesic', g, C.purple], ['Isomap map', de, C.teal]].concat(D.sheet ? [['flat sheet', Math.hypot(D.sheet[i][0] - D.sheet[j][0], D.sheet[i][1] - D.sheet[j][1]), C.green]] : []), mx = Math.max(...vals.map(v => v[1])) || 1, bh = (h - 16) / vals.length; vals.forEach(([lab, v, c], t) => { const y = 8 + t * bh; ctx.fillStyle = c; ctx.fillRect(96, y + 3, (w - 150) * v / mx, bh - 7); PG.text(ctx, lab, 90, y + bh / 2, { C, size: 10.5, align: 'right', color: C.ink2 }); PG.text(ctx, F(v, 2), 100 + (w - 150) * v / mx, y + bh / 2, { C, size: 10.5, bold: true, color: C.ink }); }); };
        return card;
      }
      // t-SNE
      const ex = ts.iter < EXIT ? st.ex : 1, pt = A.tsnePoint(TP, ts.Y, N, i, ex), top = pt.rows.slice(0, 5);
      const perpChk = Math.pow(2, pt.Hbits);
      card.body += `<p>Its Gaussian width σ_i was found by bisection so that the perplexity of its neighbor distribution hits the target. The arrows on the map are the forces on it: attraction from points with large p (teal), repulsion from all others (orange), and their sum (the step direction, dark).</p>`;
      card.tex = [`\\sigma_{${i}}=${T.n(pt.sigma, 4)}\\ \\Rightarrow\\ 2^{H(P_{${i}})}=2^{-\\sum_j p_{j\\mid i}\\log_2 p_{j\\mid i}}=2^{${T.n(pt.Hbits, 4)}}=${T.n(perpChk, 3)}\\approx ${TP.perplexity}`,
        `\\frac{\\partial C}{\\partial\\mathbf y_{${i}}}=4\\sum_j(${ex > 1 ? ex + '\\,' : ''}p_{ij}-q_{ij})\\frac{\\mathbf y_{${i}}-\\mathbf y_j}{1+\\lVert\\mathbf y_{${i}}-\\mathbf y_j\\rVert^2}=${T.vec(pt.attract, 3)}+${T.vec(pt.repel, 3)}=${T.vec(pt.grad, 3)}`];
      card.rows = [['neighbor j', 'p<sub>j|i</sub> · p<sub>ij</sub> · q<sub>ij</sub>']].concat(top.map(r => [`${ptDot(r.j, C)}#${r.j}`, `${F(r.pc, 3)} · ${F(r.p, 4)} · ${F(r.q, 4)}`]));
      card.foot = ex > 1 ? `Early exaggeration is on: the gradient uses ${ex} × p_ij.` : '';
      card.mini = (ctx, w, h) => { const rs = pt.rows.slice(0, 10), mx = Math.max(1e-12, ...rs.map(r => Math.max(r.pc, r.qc))), bw = (w - 20) / rs.length; rs.forEach((r, t) => { const x = 10 + t * bw, hp = (h - 32) * r.pc / mx, hq = (h - 32) * r.qc / mx; ctx.fillStyle = C.teal; ctx.fillRect(x + 2, h - 14 - hp, bw / 2 - 3, hp); ctx.fillStyle = C.orange; ctx.fillRect(x + bw / 2, h - 14 - hq, bw / 2 - 3, hq); PG.text(ctx, '#' + r.j, x + bw / 2, h - 6, { C, size: 8.5, align: 'center', color: C.ink2 }); }); PG.text(ctx, 'p(j|i) in the data (teal) vs q(j|i) in the map (orange), top 10', 10, 8, { C, size: 10, color: C.ink2 }); };
      return card;
    }
    function miniShepard(ctx, w, h, C, i, fx, fy, nd) {
      let mx = 0; for (let j = 0; j < N; j++) if (j !== i) mx = Math.max(mx, fx(j), fy(j));
      const x0 = 26, y0 = 16, x1 = w - 8, y1 = h - 16, S = v => v / (mx || 1);
      ctx.strokeStyle = C.line; ctx.strokeRect(x0 + 0.5, y0 + 0.5, x1 - x0, y1 - y0); ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(x0, y1); ctx.lineTo(x1, y0); ctx.stroke(); ctx.setLineDash([]);
      const kept = nd ? new Set(nd.kept) : new Set(), lost = nd ? new Set(nd.lost) : new Set();
      for (let j = 0; j < N; j++) { if (j === i) continue; const c = kept.has(j) ? C.green : lost.has(j) ? C.rose : PG.rgba(C.blue, 0.45), r = kept.has(j) || lost.has(j) ? 2.6 : 1.4; ctx.fillStyle = c; ctx.fillRect(x0 + (x1 - x0) * S(fx(j)) - r, y1 - (y1 - y0) * S(fy(j)) - r, 2 * r, 2 * r); }
      PG.text(ctx, 'distance from this point: data → , map ↑ (green kept, red lost)', 8, 7, { C, size: 10, color: C.ink2 });
    }
    function explainBrush(C) {
      const idx = []; for (let i = 0; i < N; i++) if (sel[i]) idx.push(i);
      if (!idx.length) return null;
      const spread = (Y) => { const mu = Y[0].map((_, c) => idx.reduce((s, i) => s + Y[i][c], 0) / idx.length), all = Y[0].map((_, c) => Y.reduce((s, y) => s + y[c], 0) / N); const rs = Math.sqrt(idx.reduce((s, i) => s + Y[i].reduce((t, v, c) => t + (v - mu[c]) ** 2, 0), 0) / idx.length), ra = Math.sqrt(Y.reduce((s, y) => s + y.reduce((t, v, c) => t + (v - all[c]) ** 2, 0), 0) / N); return rs / (ra || 1); };
      const keptIn = m => idx.reduce((s, i) => { const so = new Set(origK(i)); return s + Q[m].knn[i].filter(j => so.has(j)).length / st.k; }, 0) / idx.length;
      const sd = spread(D.X);
      let what = '';
      if (D.t) { const ts2 = idx.map(i => D.t[i]); what = `${D.ext ? 'ranks' : 'positions'} ${Math.min(...ts2).toFixed(2)} to ${Math.max(...ts2).toFixed(2)} ${D.ext ? 'on' : 'along'} ${tWhat()}`; }
      else { const cnt = {}; idx.forEach(i => (cnt[D.labels[i]] = (cnt[D.labels[i]] || 0) + 1)); what = Object.entries(cnt).sort((a, b) => b[1] - a[1]).map(([c, v]) => `${v} × ${groupName(+c)}`).join(', '); }
      const rows = [['method', 'relative spread · neighbors kept']].concat(METHODS.map(m => [NAME[m], `${spread(emb(m)).toFixed(2)} · ${(100 * keptIn(m)).toFixed(0)}%`]));
      return { kicker: 'Selection', title: `${idx.length} points selected`, color: C.blue,
        body: `<p>They are highlighted in every view: ${what}.</p><p>Relative spread is the group's root-mean-square radius divided by that of all points. In the data it is <b>${sd.toFixed(2)}</b>. A map that keeps the group together shows a similar or smaller number; a map that tears it apart shows a larger one.</p>`,
        rows,
        mini: (ctx, w, h) => { const bw = (w - 20) / 4; METHODS.forEach((m, t) => { const v = keptIn(m), hh = (h - 34) * v; ctx.fillStyle = [C.blue, C.teal, C.purple, C.orange][t]; ctx.fillRect(10 + t * bw + 6, h - 16 - hh, bw - 12, hh); PG.text(ctx, NAME[m], 10 + t * bw + bw / 2, h - 7, { C, size: 9.5, align: 'center', color: C.ink2 }); PG.text(ctx, (100 * v).toFixed(0) + '%', 10 + t * bw + bw / 2, h - 22 - hh, { C, size: 10, bold: true, align: 'center', color: C.ink }); }); PG.text(ctx, `neighbors kept, selected points (k = ${st.k})`, 10, 8, { C, size: 10, color: C.ink2 }); },
        foot: 'Shift-drag adds to the selection. Click empty space or press Esc on a view to clear it.' };
    }
    function explainPC(j, C) {
      if (j >= D.d) return null;
      const w = pcaF.comps[j], cum = pcaF.ratio.slice(0, j + 1).reduce((s, v) => s + v, 0);
      const card = { kicker: `Principal component ${j + 1}`, title: `${(100 * pcaF.ratio[j]).toFixed(1)}% of the variance`, color: j === 0 ? C.blue : j === 1 ? C.orange : C.teal,
        body: `<p>The ${j + 1}${['st', 'nd', 'rd'][j] || 'th'} principal axis is the unit direction of largest variance that is perpendicular to the ones before it: an eigenvector of the covariance matrix S. Its eigenvalue is the variance of the data along it.</p>`,
        tex: [`S\\mathbf w_{${j + 1}}=\\lambda_{${j + 1}}\\mathbf w_{${j + 1}},\\quad \\lambda_{${j + 1}}=${T.n(pcaF.values[j], 4)}`, `\\frac{\\lambda_{${j + 1}}}{\\sum_k\\lambda_k}=${T.n(pcaF.ratio[j], 4)},\\qquad \\sum_{k\\le ${j + 1}}\\frac{\\lambda_k}{\\sum\\lambda}=${T.n(cum, 4)}`].concat(D.d <= 3 ? [`\\mathbf w_{${j + 1}}=${T.vec(w, 3)}`] : []) };
      if (D.image) card.mini = (ctx, ww, h) => { const s = h - 24; img8(ctx, w, 10, 16, s, C, true); img8(ctx, pcaF.mean, 20 + s, 16, s, C); PG.text(ctx, `w${j + 1} (blue +, orange −)`, 10 + s / 2, 7, { C, size: 10, align: 'center', color: C.ink2 }); PG.text(ctx, 'mean image μ', 20 + 1.5 * s, 7, { C, size: 10, align: 'center', color: C.ink2 }); PG.text(ctx, 'x̂ = μ + z₁w₁ + z₂w₂ + …', 30 + 2 * s, h / 2, { C, size: 10.5, color: C.ink2 }); };
      else if (D.d > 3) {   // the largest loadings first, at most twelve
        const order = w.map((v, t) => t).sort((a, b) => Math.abs(w[b]) - Math.abs(w[a]) || a - b), top = order.slice(0, 12);
        card.rows = [['coordinate', 'loading']].concat(top.map(t => [D.names ? esc(trunc(featName(t), 28)) : `x<sub>${t + 1}</sub>`, `<span class="dr-bar" style="--c:var(--p-${w[t] >= 0 ? 'blue' : 'orange'});width:${(Math.abs(w[t]) * 4).toFixed(2)}em"></span>${F(w[t], 3)}`]));
        if (order.length > 12) card.rows.push(['…', `+ ${order.length - 12} smaller loadings`]);
      }
      return card;
    }
    const insp = PG.inspector(L.insp, {
      same: (a, b) => a && b && a.kind === b.kind && a.id === b.id,
      idle: () => (D ? (mixOn() ? mixIdle() : idleCard(st.m, PG.col())) : null),
      explain: sel0 => {
        if (!D) return null;
        const C = PG.col();
        if (mixOn()) {   // a mode: a box or bar of its panel, else the mode's own card (never the answer before a guess)
          if (sel0.kind === 'box' && !hidden()) {
            const c = boxCard(sel0.id, C);
            if (c) {
              if (st.mix === 'story' && st.rev >= 0) { const s = storySeq(); if (s[st.rev].box === sel0.id) c.kicker = `Step ${st.rev + 1} of ${s.length} · ` + c.kicker; }
              return c;
            }
          }
          return mixIdle();
        }
        if (sel0.kind === 'method') { const c = idleCard(sel0.id, C); c.foot = 'Click to show this method in the large view.'; return c; }
        if (sel0.kind === 'brush') return explainBrush(C) || idleCard(st.m, C);
        if (sel0.kind === 'pc') return explainPC(sel0.j, C) || idleCard(st.m, C);
        if (sel0.kind === 'pt') return explainPt(sel0, C) || idleCard(st.m, C);
        return null;
      },
      onPin: () => { drawSoon(); if (mixOn()) renderSoon(); }
    });

    /* ---------- the modes: stages, snapshots, the panel ---------- */
    const SUB = ['₁', '₂'];
    let storyT = 0, rsoon = 0;
    const renderSoon = () => { cancelAnimationFrame(rsoon); rsoon = requestAnimationFrame(renderMix); };
    // the Storyteller's stages: the diagram's boxes in order; for t-SNE then the optimization, snapshot by snapshot
    function storySeq() {
      if (st.m !== 'tsne') return BOXES[st.m].map(b => ({ box: b[0] }));
      return [{ box: 'x' }, { box: 'd2' }, { box: 'sigma' }, { box: 'p' }, { box: 'y', it: 0 }, { box: 'q', it: 0 }, { box: 'kl', it: 0 }, { box: 'grad', it: 0 }].concat(SNAP.slice(1).map(it => ({ box: 'step', it })));
    }
    const storyFirst = id => storySeq().findIndex(s => s.box === id);
    // has the Storyteller reached this stage? (always outside the Storyteller)
    function sOn(id) { if (st.mix !== 'story') return true; const k = storyFirst(id); return k < 0 || k <= st.rev; }
    // a t-SNE snapshot with its scores (one kept at a time)
    let snapCache = { key: '', v: null };
    function snapAt(it) {
      const Yf = ts.snaps[it]; if (!Yf) return null;
      const key = `${ver}:${tsVer}:${it}:${st.k}`;
      if (snapCache.key !== key) { const Y = Array.from({ length: N }, (_, i) => [Yf[2 * i], Yf[2 * i + 1]]); snapCache = { key, v: { it, Yf, Y, q: qualityOf(Y), kl: A.tsneKL(TP.P, Yf, N) } }; }
      return snapCache.v;
    }
    function storySnap() { if (st.mix !== 'story' || st.m !== 'tsne' || st.rev < 0) return null; const s = storySeq()[st.rev]; return s && s.it != null ? snapAt(s.it) : null; }
    // the layout the t-SNE boxes talk about: the Storyteller's snapshot, otherwise the map as it is
    let klCache = { key: '', v: 0 };
    function tsCtx() {
      const s = storySnap(); if (s) return s;
      const key = `${ver}:${tsVer}:${ts.iter}`; if (klCache.key !== key) klCache = { key, v: A.tsneKL(TP.P, ts.Y, N) };
      return { it: ts.iter, Yf: ts.Y, kl: klCache.v, q: Q.tsne };
    }
    let ptCache = { key: '', v: null };
    function tsPoint(Yf, it, i) { const key = `${ver}:${tsVer}:${it}:${i}:${st.ex}:${Yf === ts.Y ? ts.iter : 's'}`; if (ptCache.key !== key) ptCache = { key, v: A.tsnePoint(TP, Yf, N, i, it < EXIT ? st.ex : 1) }; return ptCache.v; }
    const head = (t, extra) => `<p class="pg-dh">${t}${extra ? ` <span>· ${extra}</span>` : ''}</p>`;
    const vshort = v => (v.length <= 4 ? T.vec(v, 2) : '\\begin{bmatrix}' + v.slice(0, 3).map(x => T.n(x, 2)).join('\\\\') + '\\\\\\vdots\\end{bmatrix}');
    const sumTex = (e, d) => e.shown.map((r, q) => (q && r.term >= 0 ? '+' : '') + T.n(r.term, d)).join('') + (e.rest.count ? (e.rest.sum >= 0 ? '+' : '') + T.n(e.rest.sum, d) : '');

    // the number under each box of the diagram, for the focus point
    function boxVals(m) {
      const i = st.fp, v = { x: `n ${N} · d ${D.d}` };
      if (m === 'pca') {
        const x = D.X[i], z = pcaF.Z[i], nrm = Math.sqrt(x.reduce((s, t, k) => s + (t - pcaF.mean[k]) ** 2, 0));
        Object.assign(v, { mu: `‖x − μ‖ ${F(nrm, 2)}`, S: `${D.d} × ${D.d}`, eig: `λ₁ ${F(pcaF.values[0], 2)}`, z: `z₁ ${F(z[0], 2)}`, y: `(${F(z[0], 1)}, ${F(z[1], 1)})` });
      } else if (m === 'tsne') {
        const c = tsCtx(), pt = tsPoint(c.Yf, c.it, i);
        Object.assign(v, { d2: `nearest ${F(D2[i * N + ord.order[i][0]], 2)}`, sigma: `σ ${F(TP.sigma[i], 3)}`, p: `top p ${F(pt.rows[0].pc, 2)}`, y: `iteration ${c.it}`, q: `top q ${F(Math.max(...pt.rows.map(r => r.qc)), 2)}`, kl: F(c.kl, 3), grad: `‖g‖ ${F(Math.hypot(...pt.grad), 2)}`, step: `η ${st.lr}${c.it < EXIT ? ` · α ${st.ex}` : ''}` });
      } else {
        const f = m === 'mds' ? mdsF : isoF, cp = A.centerParts(m === 'mds' ? mdsF.DD : isoF.G2, N, i, i), y = f.Y[i];
        Object.assign(v, { dist: st.md === 'l1' ? 'Manhattan' : 'Euclidean', d2: `rᵢ ${F(cp.ri, 1)}`, knn: `${isoF.edges} edges`, B: `Bᵢᵢ ${F(cp.b, 2)}`, eig: `λ₁ ${F(f.values[0], 1)}`, y: `(${F(y[0], 1)}, ${F(y[1], 1)})` });
        if (m === 'iso') { const { j } = isoPath(activePt()); v.geo = j >= 0 ? `to #${j}: ${F(isoF.G[i * N + j], 1)}` : '–'; }
      }
      return v;
    }
    // the block diagram of a method (SVG, 640 wide): one row for PCA, MDS and Isomap; two rows and a loop for t-SNE
    function diagram(m, o) {
      const G = PG.dg({ sel: o.sel, dim: o.dim }), v = boxVals(m), B = BOXES[m];
      const lit = id => st.mix === 'story' && st.rev >= 0 && storyFirst(id) <= st.rev;
      // a stage the Storyteller has not reached yet shows no number (it would give the answer away)
      const nd = (b, x, y, w, h) => G.node(b[0], x, y, w, h, b[2], b[1], o.dim && o.dim.has(b[0]) ? '·' : v[b[0]], o.cur === b[0] ? 'cur' : '');
      let s = '';
      if (m !== 'tsne') {
        const w = 92, gap = 17.4, y = 6, h = 48;
        B.forEach((b, k) => { if (k) { const x = 1 + k * (w + gap); s += G.edge(x - gap, y + h / 2, x, y + h / 2, lit(b[0])); } });
        B.forEach((b, k) => { s += nd(b, 1 + k * (w + gap), y, w, h); });
        return G.svg(y + h + 6, s, `${NAME[m]} block diagram`);
      }
      const w = 104, h = 46, r1 = 6, r2 = 84, X = c => 4 + c * 128, at = id => B.find(b => b[0] === id);
      const pos = { x: [0, r1], d2: [1, r1], sigma: [2, r1], p: [3, r1], y: [0, r2], q: [1, r2], kl: [2, r2], grad: [3, r2], step: [4, r2] };
      const E = (a, b) => { const [ca, ya] = pos[a], [cb, yb] = pos[b]; return ya === yb ? G.edge(X(ca) + w, ya + h / 2, X(cb), yb + h / 2, lit(b)) : G.edge(X(ca) + w / 2, ya + h, X(cb) + w / 2, yb, lit(b)); };
      s += E('x', 'd2') + E('d2', 'sigma') + E('sigma', 'p') + E('p', 'kl') + E('p', 'grad') + E('y', 'q') + E('q', 'kl') + E('kl', 'grad') + E('grad', 'step');
      const sx = X(4) + w / 2, yx = X(0) + w / 2, yb = r2 + h, loopLit = st.mix === 'story' && st.rev > storyFirst('step');
      s += `<path class="pg-e${loopLit ? ' lit' : ''}" d="M${sx} ${yb} C${sx} ${yb + 30} ${yx} ${yb + 30} ${yx} ${yb}"/>`;
      s += G.lab((sx + yx) / 2, yb + 36, `repeat ${MAXIT} times: the map moves, P stays`, 's');
      s += G.lab(X(4) + w / 2, r1 + 20, 'in the data', 'h') + G.lab(X(4) + w / 2, r1 + 36, 'computed once', 's');
      for (const id of Object.keys(pos)) s += nd(at(id), X(pos[id][0]), pos[id][1], w, h);
      return G.svg(yb + 44, s, 't-SNE block diagram');
    }
    // a waterfall: each bar starts where the last one ended; the last bar is the total (rows: { id, label, v })
    function wfall(x0, y0, w, title, rows, tot, totId, totLabel, sel, totColor) {
      const lw = 104, vw = 52, bx = x0 + lw, bw = w - lw - vw, rh = 19, top = y0 + 20;
      let c = 0, lo = Math.min(0, tot), hi = Math.max(0, tot);
      for (const r of rows) { c += r.v; lo = Math.min(lo, c); hi = Math.max(hi, c); }
      const span = Math.max(1e-12, hi - lo), X = v => bx + bw * (v - lo) / span;
      const row = (id, k, label, a, b, col, val, bold) => `<g class="dr-row${sel === id ? ' on' : ''}" data-id="${id}"><rect class="dr-hit" x="${x0}" y="${top + k * rh}" width="${w}" height="${rh}" rx="3"/><text class="pg-lb${bold ? '' : ' s'}" x="${bx - 6}" y="${top + k * rh + 13}" text-anchor="end">${label}</text><rect x="${Math.min(a, b).toFixed(1)}" y="${top + k * rh + 4}" width="${Math.max(1.5, Math.abs(b - a)).toFixed(1)}" height="${rh - 8}" rx="2" style="fill:var(--p-${col})"/><text class="pg-lb s" x="${x0 + w}" y="${top + k * rh + 13}" text-anchor="end">${F(val, 2)}</text></g>`;
      let s = `<text class="pg-lb" x="${x0}" y="${y0 + 12}">${title}</text><line x1="${X(0).toFixed(1)}" y1="${top - 2}" x2="${X(0).toFixed(1)}" y2="${top + (rows.length + 1) * rh + 2}" style="stroke:var(--ink-2);stroke-dasharray:3 3;opacity:.6"/>`;
      c = 0;
      rows.forEach((r, k) => { s += row(r.id, k, r.label, X(c), X(c + r.v), r.v >= 0 ? 'blue' : 'orange', r.v, false); c += r.v; });
      s += row(totId, rows.length, totLabel, X(0), X(tot), totColor, tot, true);
      return { s, h: 20 + (rows.length + 1) * rh + 4 };
    }
    // the parts that add up to the focus point's place on the map (two waterfalls), or for t-SNE p against q and the forces
    function evidence(m, sel) {
      const i = st.fp;
      if (m === 'tsne') {
        const c = tsCtx(), pt = tsPoint(c.Yf, c.it, i), rows = pt.rows.slice(0, 6), mx = Math.max(1e-12, ...rows.map(r => Math.max(r.pc, r.qc)));
        const w = 305, lw = 62, bw = w - lw - 84, rh = 19, top = 20;
        let s = '<text class="pg-lb" x="0" y="12">p(j|i) in the data, q(j|i) on the map</text>';
        rows.forEach((r, k) => {
          const y = top + k * rh, id = `pq_${r.j}`;
          s += `<g class="dr-row${sel === id ? ' on' : ''}" data-id="${id}"><rect class="dr-hit" x="0" y="${y}" width="${w}" height="${rh}" rx="3"/><text class="pg-lb s" x="${lw - 6}" y="${y + 13}" text-anchor="end">#${r.j}</text><rect x="${lw}" y="${y + 3}" width="${Math.max(1, bw * r.pc / mx).toFixed(1)}" height="6" rx="1.5" style="fill:var(--p-teal)"/><rect x="${lw}" y="${y + 10}" width="${Math.max(1, bw * r.qc / mx).toFixed(1)}" height="6" rx="1.5" style="fill:var(--p-orange)"/><text class="pg-lb s" x="${w}" y="${y + 13}" text-anchor="end">${F(r.pc, 2)} · ${F(r.qc, 2)}</text></g>`;
        });
        const ly = top + rows.length * rh + 14;
        s += `<rect x="0" y="${ly - 8}" width="10" height="8" style="fill:var(--p-teal)"/><text class="pg-lb s" x="14" y="${ly}">p in the data</text><rect x="120" y="${ly - 8}" width="10" height="8" style="fill:var(--p-orange)"/><text class="pg-lb s" x="134" y="${ly}">q on the map</text>`;
        const f0 = wfall(335, 0, w, `Force on #${i}, horizontal`, [{ id: 'f_a', label: 'attraction', v: -pt.attract[0] }, { id: 'f_r', label: 'repulsion', v: -pt.repel[0] }], -pt.grad[0], 'f_g', '= force', sel, 'purple');
        const f1 = wfall(335, f0.h + 4, w, `Force on #${i}, vertical`, [{ id: 'f_a', label: 'attraction', v: -pt.attract[1] }, { id: 'f_r', label: 'repulsion', v: -pt.repel[1] }], -pt.grad[1], 'f_g', '= force', sel, 'purple');
        return PG.dg().svg(Math.max(ly + 6, 2 * f0.h + 4), s + f0.s + f1.s, 'Neighbor probabilities and the forces on the point');
      }
      let s = '', h = 0;
      [0, 1].forEach(c => {
        let e, rows, title, tot;
        if (m === 'pca') {
          e = A.pcaTerms(pcaF, D.X[i], c, 5); tot = e.total; title = `z${SUB[c]} = Σ loading × (x − μ)`;
          rows = e.shown.map(r => ({ id: `e${c}_${r.t}`, label: esc(trunc(featName(r.t), 15)), v: r.term }));
        } else {
          const f = m === 'mds' ? mdsF : isoF; e = A.mdsTerms(f.B, f.Y, f.values[c], N, i, c, 5); tot = e.total; title = `y${SUB[c]} = Σⱼ Bᵢⱼ yⱼ${SUB[c]} / λ${SUB[c]}`;
          rows = e.shown.map(r => ({ id: `e${c}_${r.j}`, label: r.j === i ? `#${r.j} itself` : `point #${r.j}`, v: r.term }));
        }
        if (e.rest.count) rows.push({ id: `e${c}_rest`, label: `+${e.rest.count} ${m === 'pca' ? 'features' : 'points'}`, v: e.rest.sum });
        const r = wfall(c * 335, 0, 305, title, rows, tot, `e${c}_sum`, `= ${m === 'pca' ? 'z' : 'y'}${SUB[c]}`, sel, MCOL[m]);
        s += r.s; h = Math.max(h, r.h);
      });
      return PG.dg().svg(h, s, 'The parts that add up to the point\'s place on the map');
    }
    // Showdown: the per-point comparison of the two maps (cached until the data, a fit or k changes)
    let sdCache = { key: '', v: null };
    function sdData() {
      const key = `${ver}:${tsVer}:${fitVer}:${st.k}:${st.m}:${st.mb}`;
      if (sdCache.key !== key) sdCache = { key, v: A.showdown(ord.order.map(o => o.slice(0, st.k)), Q[st.m].knn, Q[st.mb].knn) };
      return sdCache.v;
    }
    const ptChip = (j, col, extra) => `<button type="button" class="dr-pt" data-pt="${j}" style="--c:var(--p-${col})">#${j}${extra || ''}</button>`;
    const chipLine = (label, col, ids, extra) => `<p class="dr-line"><b style="color:var(--p-${col})">${label}</b>${ids.length ? ids.slice(0, 10).map(j => ptChip(j, col, extra ? extra(j) : '')).join('') + (ids.length > 10 ? ` + ${ids.length - 10} more` : '') : '<span class="pg-note">none</span>'}</p>`;
    function showdownHTML() {
      const a = st.m, b = st.mb, s = sdData(), i = st.fp, p = s.per[i], qa = Q[a], qb = Q[b];
      const better = qa.trust > qb.trust + 5e-4 ? a : qb.trust > qa.trust + 5e-4 ? b : null;
      let h = `<div class="pg-verdict" style="--c:var(--p-${better ? MCOL[better] : 'slate'})">A · ${NAME[a]}: trustworthiness ${qa.trust.toFixed(3)}, ${(100 * s.presA).toFixed(0)}% of neighbors kept. B · ${NAME[b]}: ${qb.trust.toFixed(3)}, ${(100 * s.presB).toFixed(0)}%. ${better ? `${NAME[better]} keeps the neighborhoods better on this data.` : 'A tie on this data.'}</div>`;
      h += head(`Point #${i} · its ${s.k} nearest neighbors in the data`, 'click a number to compare that point');
      const cells = [['both', 'green'], ['onlyA', MCOL[a]], ['onlyB', MCOL[b]], ['neither', 'rose']], cw = 640 / s.k;
      let x = 0, bar = '';
      cells.forEach(([key, col]) => p[key].forEach(() => { bar += `<rect x="${(x * cw + 1).toFixed(1)}" y="2" width="${(cw - 2).toFixed(1)}" height="16" rx="2" style="fill:var(--p-${col})"/>`; x++; }));
      h += PG.dg().svg(20, bar, `Neighbors of point ${i}: kept by both maps, only one, or neither`);
      h += chipLine(`Both keep (${p.both.length})`, 'green', p.both) + chipLine(`Only ${NAME[a]} (${p.onlyA.length})`, MCOL[a], p.onlyA) + chipLine(`Only ${NAME[b]} (${p.onlyB.length})`, MCOL[b], p.onlyB) + chipLine(`Neither (${p.neither.length})`, 'rose', p.neither);
      const idx = s.gap.map((g, j) => j), ga = idx.filter(j => s.gap[j] > 0).sort((u, w) => s.gap[w] - s.gap[u] || u - w), gb = idx.filter(j => s.gap[j] < 0).sort((u, w) => s.gap[u] - s.gap[w] || u - w);
      h += '<div class="dr-sep"></div>' + head('Where the two maps disagree most', 'neighbors one map keeps and the other loses');
      h += chipLine(`${NAME[a]} keeps more`, MCOL[a], ga.slice(0, 8), j => ` +${s.gap[j]}`) + chipLine(`${NAME[b]} keeps more`, MCOL[b], gb.slice(0, 8), j => ` +${-s.gap[j]}`);
      return h;
    }
    // Guess first: which method has the highest trustworthiness? (ties count; PCA and Euclidean MDS always tie)
    // scores as shown (3 decimals), so two maps that read the same both count as best
    const guessScores = () => Object.fromEntries(METHODS.map(m => [m, Math.round(1000 * Q[m].trust) / 1000]));
    const GTOL = 1e-9;
    function guessHTML() {
      const sc = guessScores(), win = A.winners(sc, GTOL), order = METHODS.slice().sort((x, y) => sc[y] - sc[x] || METHODS.indexOf(x) - METHODS.indexOf(y));
      const lo = Math.max(0, Math.floor((Math.min(...Object.values(sc)) - 0.05) * 20) / 20);
      let svg = '';
      order.forEach((m, k) => { const y = 4 + k * 26, wv = 440 * (sc[m] - lo) / Math.max(1e-9, 1 - lo); svg += `<text class="pg-lb" x="112" y="${y + 15}" text-anchor="end">${NAME[m]}</text><rect x="120" y="${y + 3}" width="${Math.max(2, wv).toFixed(1)}" height="16" rx="3" style="fill:var(--p-${MCOL[m]})"/><text class="pg-lb s" x="${(126 + wv).toFixed(1)}" y="${y + 15}">${sc[m].toFixed(3)}${win.includes(m) ? ' · best' : ''}</text>`; });
      svg += `<text class="pg-lb s" x="120" y="${4 + 4 * 26 + 12}">the bars start at ${lo.toFixed(2)}; 1 means every neighbor on the map is a true neighbor</text>`;
      const ranking = head(`Trustworthiness of each map (k = ${KT})`) + PG.dg().svg(4 * 26 + 22, svg, 'Trustworthiness of the four maps');
      const expl = `<p class="pg-note">Trustworthiness is 1 when every one of a point's ${KT} nearest neighbors on the map was also among its nearest in the data. ${st.md === 'l2' ? 'PCA and classical MDS with Euclidean distances make the same map, so they always tie. ' : ''}${D.sheet ? 'On a rolled sheet a flat projection lays the layers on top of each other, so it mixes up neighbors from different layers; methods that follow the sheet do not.' : 't-SNE is built to keep small neighborhoods, so it often wins this score, even when its large distances mean little.'}</p>`;
      const verdict = (ok, pre) => `<div class="pg-verdict" style="--c:var(--p-${ok ? 'green' : 'rose'})">${pre}${win.map(m => NAME[m]).join(' and ')} ${win.length > 1 ? 'tie for the most' : 'keeps the most'} neighbors (${sc[win[0]].toFixed(3)}). Score ${st.score[0]} of ${st.score[1]}.</div>`;
      const again = '<div class="dr-bar2"><button type="button" class="btn" data-act="again">Next data set</button><span>or change the data or a setting in the rail</span></div>';
      if (st.guess == null) return `<div class="pg-gwrap dr-gw"><div class="pg-ghide" aria-hidden="true" inert>${verdict(false, 'Not this time: ')}${again}${ranking}${expl}</div>${PG.guessCard({ question: 'Which method keeps the most neighbors of each point on this data (the highest trustworthiness)?', options: METHODS.map(m => [m, NAME[m], MCOL[m]]), score: st.score })}</div>`;
      const ok = win.includes(st.guess);
      return `<div class="pg-gwrap dr-gw">${verdict(ok, ok ? 'Right: ' : 'Not this time: ')}${again}${ranking}${expl}</div>`;
    }
    function renderMix() {
      if (!mixOn() || !D) return;
      const about = MIXES.find(x => x[0] === st.mix)[2], i = st.fp, pin = insp.pinned, sel = pin && pin.kind === 'box' ? pin.id : null;
      let h = `<p class="pg-note dr-about">${about}</p>`;
      if (finishing() && needTsne()) { panel.innerHTML = h + `<p class="dr-wait" role="status">Finishing t-SNE so every number holds still: iteration ${ts.iter} of ${MAXIT}…</p><progress max="${MAXIT}" value="${ts.iter}" style="width:100%"></progress>`; return; }
      if (st.mix === 'detective') {
        const m = st.m, y = m === 'pca' ? pcaF.Z[i] : m === 'tsne' ? null : (m === 'mds' ? mdsF : isoF).Y[i];
        h += head(`Block diagram · <b>${NAME[m]}</b> · point #${i}`, 'click any box') + diagram(m, { sel }) + '<div class="dr-sep"></div>'
          + head(m === 'tsne' ? `What moves #${i} on the map · iteration ${ts.iter}` : `Why #${i} lands at (${F(y[0], 2)}, ${F(y[1], 2)}) · the parts add up`, 'click any bar') + evidence(m, sel);
      } else if (st.mix === 'story') {
        const s = storySeq(), cur = st.rev >= 0 ? s[st.rev] : null;
        const dim = new Set(BOXES[st.m].map(b => b[0]).filter(id => storyFirst(id) > st.rev));
        h += `<div class="dr-bar2"><button type="button" class="btn primary" data-act="play">${storyT ? 'Pause' : 'Replay'}</button><button type="button" class="btn" data-act="back">‹ Step</button><button type="button" class="btn" data-act="fwd">Step ›</button><button type="button" class="btn" data-act="reset">Reset</button><span>step ${st.rev + 1} of ${s.length}</span></div>`;
        h += head(`<b>${NAME[st.m]}</b> · point #${i}`, cur && cur.it != null ? `the map at iteration ${cur.it}` : 'click a box to jump to its stage') + diagram(st.m, { sel, dim, cur: cur ? cur.box : null });
      } else if (st.mix === 'showdown') h += showdownHTML();
      else h += guessHTML();
      panel.innerHTML = h;
    }
    function boxClick(id) {
      if (!mixOn() || hidden()) return;
      if (st.mix === 'story') { const k = storyFirst(id); if (k >= 0) { stopStory(); st.rev = k; insp.pin({ kind: 'box', id }); drawAll(); renderMix(); return; } }
      insp.toggle({ kind: 'box', id }); renderMix();
    }
    panel.addEventListener('click', e => {
      const g = e.target.closest('[data-guess]'), a = e.target.closest('[data-act]'), p = e.target.closest('[data-pt]');
      if (g && st.mix === 'guess') { if (st.guess != null) return; st.guess = g.dataset.guess; st.score[1]++; if (A.winners(guessScores(), GTOL).includes(st.guess)) st.score[0]++; update(); return; }
      if (a) { if (a.dataset.act === 'again') nextData(); else story(a.dataset.act); return; }
      if (p) { clickPoint(+p.dataset.pt); drawAll(); }
    });
    function nextData() {
      const list = Object.keys(A.DATASETS).concat(hasData() ? SAMPLES.map(s => s.id) : []), k = list.indexOf(st.data), v = list[(k + 1) % list.length];
      selData.input.value = v; pickData(v);
    }
    function stopStory() { clearInterval(storyT); storyT = 0; }
    function story(act) {
      const s = storySeq(), show = () => { if (st.rev >= 0) insp.pin({ kind: 'box', id: s[st.rev].box }); else insp.pin(null); drawAll(); renderMix(); };
      if (act === 'play') {
        if (storyT) { stopStory(); renderMix(); return; }
        if (st.rev >= s.length - 1) st.rev = -1;
        if (PG.reduced()) { st.rev = s.length - 1; show(); return; }   // reduced motion: jump to the end
        storyT = setInterval(() => { if (!panel.isConnected || !cvBig.visible()) { stopStory(); renderMix(); return; } st.rev++; if (st.rev >= s.length - 1) stopStory(); show(); }, 900);
        st.rev++; show(); return;
      }
      stopStory();
      if (act === 'reset') st.rev = -1;
      if (act === 'fwd') st.rev = Math.min(s.length - 1, st.rev + 1);
      if (act === 'back') st.rev = Math.max(-1, st.rev - 1);
      show();
    }

    /* ---------- the modes: Inspector cards ---------- */
    function mixIdle() {
      const C = PG.col();
      if (hidden()) return { kicker: 'Guess first', title: 'Make your guess', body: '<p>The maps, their scores and the explanations open after you guess. Rotate the 3-D view first: does the data lie on a curled sheet, in clusters, or in a cloud? Which method should keep each point\'s nearest neighbors together?</p>' };
      if (st.mix === 'story' && st.rev < 0) return { kicker: LONG[st.m], title: 'Press Replay', color: C[MCOL[st.m]], body: `<p>The ${NAME[st.m]} pipeline runs one stage at a time for point #${st.fp} (click another point to follow it instead). Each stage lights up in the diagram, the pictures follow, and this panel explains the stage with its numbers.</p>` + (st.m === 'tsne' ? `<p>After the first update the steps jump through the optimization: iterations ${SNAP.slice(2).join(', ')}.</p>` : '') };
      if (st.mix === 'showdown') return showdownCard(C);
      const a = activePt(), c = a ? explainPt(a, C) : null;
      if (!c) return idleCard(st.m, C);
      c.foot = (c.foot ? c.foot + ' ' : '') + (st.mix === 'detective' ? 'Click any box in the diagram, or any bar, for its math. Click another point to follow it.' : 'Click another point to follow it.');
      return c;
    }
    function showdownCard(C) {
      const s = sdData(), i = st.fp, p = s.per[i], a = st.m, b = st.mb, ka = p.both.length + p.onlyA.length, kb = p.both.length + p.onlyB.length;
      return { kicker: `Showdown · point #${i}`, title: `${NAME[a]} keeps ${ka}, ${NAME[b]} keeps ${kb} of ${s.k}`, color: colorOf(i, C),
        body: `<p>${ptDot(i, C)}Point #${i}: ${ptName(i)}.</p><p>Of its ${s.k} nearest neighbors in the data, ${chip(C.green, p.both.length)} stay neighbors on both maps, ${chip(C[MCOL[a]], p.onlyA.length)} only on the ${NAME[a]} map, ${chip(C[MCOL[b]], p.onlyB.length)} only on the ${NAME[b]} map, and ${chip(C.rose, p.neither.length)} on neither. The lines on each map show it: green kept, red lost, dashed gold new.</p>`,
        tex: [`\\text{kept}_A=\\frac{${p.both.length}+${p.onlyA.length}}{${s.k}}=${T.n(ka / s.k, 2)},\\qquad \\text{kept}_B=\\frac{${p.both.length}+${p.onlyB.length}}{${s.k}}=${T.n(kb / s.k, 2)}`],
        rows: [['', `${NAME[a]} · ${NAME[b]}`], [`trustworthiness (k = ${KT})`, `${Q[a].trust.toFixed(3)} · ${Q[b].trust.toFixed(3)}`], [`neighbors kept, all points (k = ${s.k})`, `${(100 * s.presA).toFixed(1)}% · ${(100 * s.presB).toFixed(1)}%`]],
        foot: 'Click a point on either map, or a number in the panel, to compare another point.' };
    }
    function boxCard(id, C) {
      const i = st.fp; if (!(i < N)) return null;
      if (id === 'x') return dataCard(i, C);
      if (st.m === 'pca') return pcaCard(id, i, C);
      if (st.m === 'tsne') return tsneCard(id, i, C);
      return mdsCard(id, i, C, st.m);
    }
    function dataCard(i, C) {
      const x = D.X[i], k = Math.min(D.d, 8);
      return { kicker: `${NAME[st.m]} · the data`, title: `Point #${i}: ${D.d} numbers`, color: colorOf(i, C),
        body: `<p>${ptDot(i, C)}Point #${i}: ${ptName(i)}.</p><p>Every method starts from the same thing: each point is a list of ${D.d} numbers${D.ext ? ', the standardized columns of your table (each shifted and scaled to mean 0 and variance 1, so no unit dominates)' : D.image ? ', the brightness of its 64 pixels' : ''}.${D.d > 3 ? ' The 3-D view can show only three directions: the first three principal components.' : ''}</p>`,
        rows: [['feature', 'value']].concat(Array.from({ length: k }, (_, t) => [esc(trunc(featName(t), 28)), F(x[t], 3)])).concat(D.d > k ? [['…', `+ ${D.d - k} more`]] : []) };
    }
    function pcaCard(id, i, C) {
      const x = D.X[i], d = D.d, mu = pcaF.mean, z = pcaF.Z[i], xc = x.map((v, t) => v - mu[t]), nrm = Math.sqrt(xc.reduce((s, v) => s + v * v, 0)), k = 'PCA · ';
      const ev = id.match(/^e(\d)_(\w+)$/);
      if (ev) {
        const c = +ev[1], e = A.pcaTerms(pcaF, x, c, 5);
        if (ev[2] === 'sum') return { kicker: k + 'the parts add up', title: `z${SUB[c]} = ${F(e.total, 3)}`, color: C.blue,
          body: `<p>The score of point #${i} on principal component ${c + 1} is a sum with one term per feature: the feature's loading (how much PC${c + 1} leans on it) times how far the point is from the mean on it. The ${e.shown.length} largest terms are drawn as bars${e.rest.count ? `; the other ${e.rest.count} add up to ${F(e.rest.sum, 3)}` : ''}.</p>`,
          tex: [`z_{${c + 1}}=\\sum_t w_{${c + 1}t}\\,(x_t-\\mu_t)=${sumTex(e, 2)}=${T.n(e.total, 3)}`], rows: [['score from the fitted PCA', F(z[c], 6)], ['sum of all the terms', F(e.total, 6)]] };
        if (ev[2] === 'rest') return { kicker: k + `the smaller terms of z${SUB[c]}`, title: `${e.rest.count} features add ${F(e.rest.sum, 3)}`, color: C.slate,
          body: `<p>The ${e.rest.count} features with the smallest terms, added into one bar so the bars still add up to z${SUB[c]}. Each one moves the point only a little along PC${c + 1}.</p>` };
        const t = +ev[2], w = pcaF.comps[c][t], term = w * xc[t];
        return { kicker: k + `one term of z${SUB[c]}`, title: `${esc(trunc(featName(t), 30))}: ${F(term, 3)}`, color: term >= 0 ? C.blue : C.orange,
          body: `<p>Point #${i} has ${esc(featName(t))} = ${F(x[t], 3)}; the mean is ${F(mu[t], 3)}, so the point sits ${F(Math.abs(xc[t]), 3)} ${xc[t] >= 0 ? 'above' : 'below'} it. PC${c + 1} has loading ${F(w, 3)} on this feature, so this term moves the point by ${F(term, 3)} along PC${c + 1}.</p>`,
          tex: [`w_{${c + 1}t}\\,(x_t-\\mu_t)=${T.n(w, 3)}\\times\\big(${T.n(x[t], 3)}-(${T.n(mu[t], 3)})\\big)=${T.n(w, 3)}\\times${T.n(xc[t], 3)}=${T.n(term, 3)}`] };
      }
      if (id === 'mu') return { kicker: k + 'step 2 · center', title: 'Subtract the mean', color: C.blue,
        body: `<p>PCA looks only at how the points spread around their mean μ, so it first moves the cloud to the origin. The cross labeled μ in the 3-D view marks it.</p>`,
        tex: [`\\boldsymbol\\mu=\\tfrac1n\\sum_i\\mathbf x_i=${vshort(mu)}`, `\\mathbf x_{${i}}-\\boldsymbol\\mu=${vshort(xc)},\\qquad \\lVert\\mathbf x_{${i}}-\\boldsymbol\\mu\\rVert=${T.n(nrm, 3)}`] };
      if (id === 'S') {
        const tr = pcaF.cov.reduce((s, r, t) => s + r[t], 0);
        return { kicker: k + 'step 3 · covariance', title: `A ${d} × ${d} matrix of spreads`, color: C.teal,
          body: '<p>The covariance matrix S holds the variance of each feature on its diagonal and, off the diagonal, how two features vary together. Its trace is the total variance, which the principal components share out among themselves.</p>',
          tex: [`S=\\tfrac{1}{n-1}\\sum_i(\\mathbf x_i-\\boldsymbol\\mu)(\\mathbf x_i-\\boldsymbol\\mu)^\\top${d <= 3 ? '=' + T.mat(pcaF.cov, 2) : ''}`, `\\operatorname{tr}S=${T.n(tr, 3)}=\\sum_j\\lambda_j=${T.n(pcaF.total, 3)}`] };
      }
      if (id === 'eig') {
        const w1 = pcaF.comps[0], w2 = pcaF.comps[1], order = w1.map((_, t) => t).sort((a, b) => Math.abs(w1[b]) - Math.abs(w1[a]) || a - b).slice(0, 6);
        return { kicker: k + 'step 4 · eigenvectors', title: `λ₁ = ${F(pcaF.values[0], 3)}, λ₂ = ${F(pcaF.values[1], 3)}`, color: C.gold,
          body: `<p>The eigenvectors of S are the principal axes: w₁ points along the largest spread, w₂ along the largest spread left over, at a right angle to w₁. Each eigenvalue λ is the variance of the data along its axis. The arrows in the 3-D view are the axes.</p>`,
          tex: ['S\\mathbf w_j=\\lambda_j\\mathbf w_j', `\\frac{\\lambda_1+\\lambda_2}{\\sum_j\\lambda_j}=\\frac{${T.n(pcaF.values[0], 3)}+${T.n(pcaF.values[1], 3)}}{${T.n(pcaF.total, 3)}}=${T.n(pcaF.ratio[0] + pcaF.ratio[1], 3)}`],
          rows: [['feature', 'w₁ · w₂ (loadings)']].concat(order.map(t => [esc(trunc(featName(t), 26)), `${F(w1[t], 3)} · ${F(w2[t], 3)}`])).concat(d > 6 ? [['…', `+ ${d - 6} smaller`]] : []) };
      }
      if (id === 'z') {
        const e = [0, 1].map(c => A.pcaTerms(pcaF, x, c, 3));
        return { kicker: k + 'step 5 · project', title: `z = (${F(z[0], 3)}, ${F(z[1], 3)})`, color: C.purple,
          body: `<p>Projecting onto an axis is a dot product: multiply each centered feature by the axis's loading and add up. The bars in the panel show the terms.${d === 3 ? ' In the 3-D view the purple line drops the point onto the blue plane.' : ''}</p>`,
          tex: e.map((ee, c) => `z_${c + 1}=\\mathbf w_${c + 1}^\\top(\\mathbf x-\\boldsymbol\\mu)=${sumTex(ee, 2)}=${T.n(z[c], 3)}`) };
      }
      if (id === 'y') { const c = explainPt(activePt(), C); if (c) c.kicker = k + 'step 6 · the map'; return c; }
      return null;
    }
    function mdsCard(id, i, C, m) {
      const f = m === 'mds' ? mdsF : isoF, DDs = m === 'mds' ? mdsF.DD : isoF.G2, k = NAME[m] + ' · ', y = f.Y[i], lam = f.values, dl = m === 'iso' ? '{d_G}' : '\\delta';   // braces: the formulas add their own subscript (d_G alone would be a double subscript)
      const ev = id.match(/^e(\d)_(\w+)$/);
      if (ev) {
        const c = +ev[1], e = A.mdsTerms(f.B, f.Y, lam[c], N, i, c, 5);
        if (ev[2] === 'sum') return { kicker: k + 'the parts add up', title: `y${SUB[c]} = ${F(e.total, 3)}`, color: C[MCOL[m]],
          body: `<p>Because v is an eigenvector of B (Bv = λv), each coordinate of point #${i} is a sum over all ${N} points: B_ij (positive when i and j lie on the same side of the center) times j's own coordinate, divided by λ. Points on the same side pull #${i} outward with them.</p>`,
          tex: [`y_{${i},${c + 1}}=\\sqrt{\\lambda_${c + 1}}\\,v_{${c + 1},${i}}=\\frac{1}{\\lambda_${c + 1}}\\sum_j B_{${i},j}\\,y_{j,${c + 1}}=${sumTex(e, 2)}=${T.n(e.total, 3)}`],
          rows: [['coordinate on the map', F(y[c], 6)], ['sum of all the terms', F(e.total, 6)], ['λ' + SUB[c], F(lam[c], 4)]] };
        if (ev[2] === 'rest') return { kicker: k + `the smaller terms of y${SUB[c]}`, title: `${e.rest.count} points add ${F(e.rest.sum, 3)}`, color: C.slate,
          body: `<p>The ${e.rest.count} points with the smallest terms, added into one bar so the bars still add up to y${SUB[c]}. Many small pulls can add up to a lot.</p>` };
        const j = +ev[2], b = f.B[i * N + j], term = b * f.Y[j][c] / lam[c];
        return { kicker: k + `one term of y${SUB[c]}`, title: `Point #${j}: ${F(term, 3)}`, color: colorOf(j, C),
          body: `<p>${ptDot(j, C)}Point #${j}: ${ptName(j)}. ${j === i ? 'This is the point itself: B_ii is its squared distance from the center, so its term is large.' : `B_ij = ${F(b, 3)} says how much #${i} and #${j} point the same way from the center of the data (positive: the same side).`}</p>`,
          tex: [`\\frac{B_{${i},${j}}\\,y_{${j},${c + 1}}}{\\lambda_${c + 1}}=\\frac{${T.n(b, 3)}\\times(${T.n(f.Y[j][c], 3)})}{${T.n(lam[c], 3)}}=${T.n(term, 4)}`] };
      }
      if (id === 'dist') {
        const nn = [...Array(N).keys()].filter(j => j !== i).sort((a, b) => DDs[i * N + a] - DDs[i * N + b] || a - b).slice(0, 5);
        return { kicker: k + 'step 2 · distances', title: `${st.md === 'l1' ? 'Manhattan' : 'Euclidean'} distances from #${i}`, color: C.teal,
          body: `<p>Classical MDS never looks at the coordinates again: it keeps only the n × n table of distances δ between points. ${st.md === 'l1' ? 'Manhattan (city-block) distance adds up the absolute differences of the features.' : 'Euclidean distance is the straight-line length.'}</p>`,
          tex: [st.md === 'l1' ? '\\delta_{ij}=\\sum_t\\lvert x_{it}-x_{jt}\\rvert' : '\\delta_{ij}=\\lVert\\mathbf x_i-\\mathbf x_j\\rVert=\\sqrt{\\textstyle\\sum_t(x_{it}-x_{jt})^2}'],
          rows: [['nearest points', 'δ']].concat(nn.map(j => [`${ptDot(j, C)}#${j}`, F(Math.sqrt(DDs[i * N + j]), 3)])) };
      }
      if (id === 'knn') {
        const nb = [...isoF.adj[i].entries()].sort((a, b) => a[1] - b[1] || a[0] - b[0]);
        return { kicker: k + 'step 2 · neighbor graph', title: `#${i} has ${nb.length} graph neighbors`, color: C.green,
          body: `<p>Connect every point to its k = ${st.ik} nearest neighbors (an edge counts when either end chose the other), weighted by the straight-line distance. The graph has ${isoF.edges} edges${isoF.pieces > 1 ? ` and fell into ${isoF.pieces} pieces, joined by their closest pairs` : ''}. Short hops stay on the data; one hop between layers is a short circuit.</p>`,
          rows: [['neighbor', 'edge length']].concat(nb.slice(0, 8).map(([j, w]) => [`${ptDot(j, C)}#${j}`, F(w, 3)])).concat(nb.length > 8 ? [['…', `+ ${nb.length - 8} more`]] : []) };
      }
      if (id === 'geo') {
        const a = activePt(), { j, path } = isoPath(a); if (j < 0) return null;
        const g = isoF.G[i * N + j], s = Math.sqrt(D2[i * N + j]);
        return { kicker: k + 'step 3 · geodesics', title: `d_G = ${F(g, 3)} against straight ${F(s, 3)}`, color: C.purple,
          body: `<p>The geodesic distance is the shortest walk through the graph (Dijkstra's algorithm from every point). To #${j} (${a.j != null ? 'your second point' : 'the point with the longest detour; Shift-click another point to choose'}) the walk takes ${path ? path.length - 1 : '?'} hops: the purple path.</p>`,
          tex: [`d_G(${i},${j})=\\sum_{\\text{path}}\\lVert\\mathbf x_a-\\mathbf x_b\\rVert=${T.n(g, 3)}`, `\\lVert\\mathbf x_{${i}}-\\mathbf x_{${j}}\\rVert=${T.n(s, 3)},\\qquad \\frac{d_G}{\\lVert\\cdot\\rVert}=${T.n(g / Math.max(1e-12, s), 2)}`],
          rows: D.sheet ? [['true distance on the flat sheet', F(Math.hypot(D.sheet[i][0] - D.sheet[j][0], D.sheet[i][1] - D.sheet[j][1]), 3)]] : null };
      }
      if (id === 'd2') {
        const cp = A.centerParts(DDs, N, i, i);
        return { kicker: k + 'step 3 · squares', title: `Row mean r = ${F(cp.ri, 3)}`, color: C.teal,
          body: `<p>Square every distance. The next stage needs two averages of the squares: the mean of row ${i} (how far #${i} is from everyone, on average) and the grand mean g of the whole table.</p>`,
          tex: [`r_{${i}}=\\tfrac1n\\sum_j ${dl}_{${i},j}^2=${T.n(cp.ri, 3)}`, `g=\\tfrac1{n^2}\\sum_{i,j}${dl}_{ij}^2=${T.n(cp.g, 3)}`] };
      }
      if (id === 'B') {
        const j = ord.order[i][0], cp = A.centerParts(DDs, N, i, j), ci = A.centerParts(DDs, N, i, i);
        return { kicker: k + 'double centering', title: m === 'iso' ? 'B = −½ J D_G² J' : 'B = −½ J D² J', color: C.purple,
          body: `<p>Double centering turns squared distances into inner products: subtract the row and column means, add back the grand mean, and halve. B_ij is large and positive when i and j lie on the same side of the center. ${m === 'mds' && st.md === 'l2' ? 'With Euclidean distances B is exactly the matrix of dot products of the centered points, which is why classical MDS gives the PCA map.' : m === 'iso' ? 'Isomap does the same with the squared geodesic distances.' : ''}</p>`,
          tex: [`B_{${i},${j}}=-\\tfrac12\\big(${dl}^2_{${i},${j}}-r_{${i}}-r_{${j}}+g\\big)=-\\tfrac12\\big(${T.n(cp.d2, 2)}-${T.n(cp.ri, 2)}-${T.n(cp.rj, 2)}+${T.n(cp.g, 2)}\\big)=${T.n(cp.b, 3)}`, `B_{${i},${i}}=-\\tfrac12\\big(0-2r_{${i}}+g\\big)=${T.n(ci.b, 3)}`],
          foot: `#${j} is the nearest point to #${i} in the data.` };
      }
      if (id === 'eig') {
        const neg = f.ritz.filter(v => v < -1e-9 * Math.abs(f.ritz[0]));
        return { kicker: k + 'eigenvectors', title: `λ₁ = ${F(lam[0], 2)}, λ₂ = ${F(lam[1], 2)}`, color: C.gold,
          body: `<p>The two eigenvectors of B with the largest eigenvalues give the best rank-2 approximation of B, and so the best flat map of these inner products.${neg.length ? ` B also has negative eigenvalues (the most negative is ${F(Math.min(...f.ritz), 2)}): no set of points in any dimension has exactly these distances.` : ''}</p>`,
          tex: [`B\\mathbf v_c=\\lambda_c\\mathbf v_c,\\quad \\lambda_1=${T.n(lam[0], 3)},\\ \\lambda_2=${T.n(lam[1], 3)}`, `\\frac{\\lambda_1+\\lambda_2}{\\operatorname{tr}B}=\\frac{${T.n(lam[0], 2)}+${T.n(lam[1], 2)}}{${T.n(f.trace, 2)}}=${T.n((lam[0] + lam[1]) / f.trace, 3)}`],
          rows: [[`v₁ and v₂ at #${i}`, `${F(y[0] / Math.sqrt(lam[0]), 4)} · ${F(y[1] / Math.sqrt(lam[1]), 4)}`]] };
      }
      if (id === 'y') {
        const nb = neighborPart(i, m, C);
        return { kicker: k + 'the map', title: `#${i} lands at (${F(y[0], 2)}, ${F(y[1], 2)})`, color: colorOf(i, C),
          body: `<p>${ptDot(i, C)}The map coordinates are the two eigenvectors, each stretched by the square root of its eigenvalue.</p>` + nb.html,
          tex: [`\\mathbf y_{${i}}=\\big(\\sqrt{\\lambda_1}\\,v_{1,${i}},\\ \\sqrt{\\lambda_2}\\,v_{2,${i}}\\big)=(${T.n(y[0], 3)},\\ ${T.n(y[1], 3)})`],
          rows: [[`trustworthiness of the map (k = ${KT})`, Q[m].trust.toFixed(3)]] };
      }
      return null;
    }
    function tsneCard(id, i, C) {
      const c = tsCtx(), ex = c.it < EXIT ? st.ex : 1, pt = tsPoint(c.Yf, c.it, i), k = 't-SNE · ';
      const pm = id.match(/^pq_(\d+)$/);
      if (pm) {
        const j = +pm[1], r = pt.rows.find(q => q.j === j); if (!r) return null;
        return { kicker: k + `neighbor #${j} of #${i}`, title: `p ${F(r.pc, 3)} in the data, q ${F(r.qc, 3)} on the map`, color: colorOf(j, C),
          body: `<p>${ptDot(j, C)}Point #${j}: ${ptName(j)}. ${r.qc < r.pc ? `On the map (iteration ${c.it}) it is less of a neighbor of #${i} than in the data, so the gradient pulls the two together.` : `On the map (iteration ${c.it}) it is more of a neighbor than in the data, so the gradient pushes them apart.`}</p>`,
          tex: [`p_{${j}\\mid ${i}}=${T.n(r.pc, 4)},\\qquad q_{${j}\\mid ${i}}=\\frac{(1+\\lVert\\mathbf y_{${i}}-\\mathbf y_{${j}}\\rVert^2)^{-1}}{\\sum_{k\\ne ${i}}(1+\\lVert\\mathbf y_{${i}}-\\mathbf y_k\\rVert^2)^{-1}}=${T.n(r.qc, 4)}`, `p_{${i},${j}}=\\frac{p_{${j}\\mid ${i}}+p_{${i}\\mid ${j}}}{2n}=${T.n(r.p, 5)},\\qquad q_{${i},${j}}=${T.n(r.q, 5)}`] };
      }
      if (id === 'f_a' || id === 'f_r' || id === 'f_g') {
        const nm = { f_a: 'Attraction', f_r: 'Repulsion', f_g: 'The force' }[id], v = id === 'f_a' ? pt.attract : id === 'f_r' ? pt.repel : pt.grad;
        return { kicker: k + `forces on #${i} · iteration ${c.it}`, title: `${nm}: (${F(-v[0], 3)}, ${F(-v[1], 3)})`, color: id === 'f_a' ? C.teal : id === 'f_r' ? C.orange : C.purple,
          body: `<p>The gradient of the KL divergence splits in two. Attraction comes from the data: every neighbor with a large p pulls #${i} toward itself. Repulsion comes from the map: every point pushes #${i} away, in proportion to q. A step moves the point against the gradient, so the force is −∂C/∂y.${ex > 1 ? ` Early exaggeration multiplies p by α = ${ex}.` : ''}</p>`,
          tex: [`-\\frac{\\partial C}{\\partial\\mathbf y_{${i}}}=\\underbrace{-4\\sum_j ${ex > 1 ? ex + '\\,' : ''}p_{${i},j}w_{${i},j}(\\mathbf y_{${i}}-\\mathbf y_j)}_{\\text{attraction}}+\\underbrace{4\\sum_j q_{${i},j}w_{${i},j}(\\mathbf y_{${i}}-\\mathbf y_j)}_{\\text{repulsion}}`, `${T.vec(pt.attract.map(u => -u), 3)}+${T.vec(pt.repel.map(u => -u), 3)}=${T.vec(pt.grad.map(u => -u), 3)}`],
          foot: 'w = (1 + ‖yᵢ − yⱼ‖²)⁻¹, the Student-t kernel on the map.' };
      }
      if (id === 'd2') {
        const nn = ord.order[i].slice(0, 5);
        return { kicker: k + 'step 2 · distances', title: `Squared distances from #${i}`, color: C.teal,
          body: '<p>t-SNE starts from the squared straight-line distances in the data. Only the small ones will matter: the next stages turn them into neighbor probabilities.</p>',
          tex: ['\\lVert\\mathbf x_i-\\mathbf x_j\\rVert^2=\\sum_t(x_{it}-x_{jt})^2'], rows: [['nearest points', '‖xᵢ − xⱼ‖²']].concat(nn.map(j => [`${ptDot(j, C)}#${j}`, F(D2[i * N + j], 3)])) };
      }
      if (id === 'sigma') return { kicker: k + 'step 3 · widths', title: `σ = ${F(pt.sigma, 4)}`, color: C.gold,
        body: `<p>Each point gets its own Gaussian width σᵢ, found by bisection so that the perplexity of its neighbor distribution equals the target ${TP.perplexity}: about ${TP.perplexity} effective neighbors. Points in dense regions get small widths.</p>`,
        tex: [`\\sigma_{${i}}=${T.n(pt.sigma, 4)}\\ \\Rightarrow\\ 2^{H(P_{${i}})}=2^{${T.n(pt.Hbits, 4)}}=${T.n(Math.pow(2, pt.Hbits), 3)}\\approx ${TP.perplexity}`] };
      if (id === 'p') return { kicker: k + 'step 4 · P', title: 'Neighbor probabilities in the data', color: C.teal,
        body: `<p>A Gaussian of width σᵢ around #${i} turns distances into probabilities p(j|i) that sum to 1. Averaging p(j|i) and p(i|j) gives the symmetric p_ij, the target the map must match. P is computed once and never changes during the optimization.</p>`,
        tex: ['p_{j\\mid i}=\\frac{e^{-\\lVert\\mathbf x_i-\\mathbf x_j\\rVert^2/2\\sigma_i^2}}{\\sum_{k\\ne i}e^{-\\lVert\\mathbf x_i-\\mathbf x_k\\rVert^2/2\\sigma_i^2}},\\qquad p_{ij}=\\frac{p_{j\\mid i}+p_{i\\mid j}}{2n}'],
        rows: [['neighbor', 'p(j|i) · p_ij']].concat(pt.rows.slice(0, 5).map(r => [`${ptDot(r.j, C)}#${r.j}`, `${F(r.pc, 4)} · ${F(r.p, 5)}`])) };
      if (id === 'y') return { kicker: k + `the map at iteration ${c.it}`, title: c.it === 0 ? 'A tiny start' : `Iteration ${c.it}`, color: C.orange,
        body: c.it === 0 ? `<p>The map starts ${st.init === 'pca' ? 'from the first two principal components, shrunk' : 'as a tiny random cloud'} (standard deviation 10⁻⁴), so at first every point is close to every other one.</p>` : `<p>The map after ${c.it} updates.</p>`,
        tex: [`\\mathbf y_{${i}}=(${T.n(c.Yf[2 * i], 4)},\\ ${T.n(c.Yf[2 * i + 1], 4)})`], rows: [[`trustworthiness (k = ${KT})`, c.q ? c.q.trust.toFixed(3) : '–'], ['KL(P‖Q)', F(c.kl, 4)]] };
      if (id === 'q') return { kicker: k + 'Q on the map', title: `Z = ${F(pt.Z, 4)}`, color: C.orange,
        body: '<p>On the map t-SNE uses a Student-t kernel with heavy tails instead of a Gaussian, so points that are only moderately far apart in the data can sit far apart on the map. Z adds the kernel over all pairs, so the q values sum to 1 like the p values.</p>',
        tex: [`q_{ij}=\\frac{(1+\\lVert\\mathbf y_i-\\mathbf y_j\\rVert^2)^{-1}}{Z},\\qquad Z=\\sum_{k\\ne l}(1+\\lVert\\mathbf y_k-\\mathbf y_l\\rVert^2)^{-1}=${T.n(pt.Z, 4)}`],
        rows: [['neighbor', 'q(j|i) · q_ij']].concat(pt.rows.slice(0, 5).map(r => [`${ptDot(r.j, C)}#${r.j}`, `${F(r.qc, 4)} · ${F(r.q, 5)}`])) };
      if (id === 'kl') return { kicker: k + 'the cost', title: `KL(P‖Q) = ${F(c.kl, 4)}`, color: C.rose,
        body: '<p>The Kullback–Leibler (KL) divergence measures how badly Q matches P. It punishes a pair with large p and small q (neighbors in the data torn apart on the map) far more than the reverse, so t-SNE keeps neighborhoods first.</p>',
        tex: [`C=\\mathrm{KL}(P\\,\\Vert\\,Q)=\\sum_{i\\ne j}p_{ij}\\log\\frac{p_{ij}}{q_{ij}}=${T.n(c.kl, 4)}`], rows: [['iteration', String(c.it)]] };
      if (id === 'grad') return { kicker: k + 'the gradient', title: `‖∂C/∂yᵢ‖ = ${F(Math.hypot(...pt.grad), 4)}`, color: C.purple,
        body: `<p>How the cost changes when #${i} moves: one term per other point j, pulling when p_ij > q_ij and pushing when p_ij < q_ij. The bars in the panel split it into attraction and repulsion.</p>`,
        tex: [`\\frac{\\partial C}{\\partial\\mathbf y_{${i}}}=4\\sum_j(${ex > 1 ? ex + '\\,' : ''}p_{${i},j}-q_{${i},j})\\frac{\\mathbf y_{${i}}-\\mathbf y_j}{1+\\lVert\\mathbf y_{${i}}-\\mathbf y_j\\rVert^2}=${T.vec(pt.attract, 3)}+${T.vec(pt.repel, 3)}=${T.vec(pt.grad, 3)}`] };
      if (id === 'step') return { kicker: k + `update · iteration ${c.it}`, title: c.it < EXIT ? 'Early exaggeration' : c.it >= MAXIT ? 'Done' : 'Settling in', color: C.blue,
        body: `<p>Each update moves every point against its gradient, with momentum (it keeps part of its last move) and a gain per coordinate that grows while the direction holds. ${c.it < EXIT ? `For the first ${EXIT} iterations p is multiplied by α = ${st.ex}, so groups of neighbors pull together before they spread out.` : `After the first ${EXIT} iterations α = 1 and the momentum rises to 0.8.`}</p>`,
        tex: ['\\mathbf v\\leftarrow m\\,\\mathbf v-\\eta\\,(\\mathbf g_{\\text{gain}}\\odot\\nabla C),\\qquad \\mathbf y\\leftarrow\\mathbf y+\\mathbf v'],
        rows: [['iteration', `${c.it} of ${MAXIT}`], ['momentum m', c.it < EXIT ? '0.5' : '0.8'], ['learning rate η', String(st.lr)], ['exaggeration α', String(ex)], ['KL(P‖Q) now', F(c.kl, 4)], [`trustworthiness now (k = ${KT})`, c.q ? c.q.trust.toFixed(3) : '–']] };
      return null;
    }

    /* ---------- start ---------- */
    attach(cv3, 'three'); attach(cvBig, 'big'); attach(cvB, 'bigB'); METHODS.forEach(m => attach(cvSm[m], 'sm_' + m)); attachDetail();
    stageClass(); syncRail();
    newData();
    const offDrop = hasData() && PG.data.dropTarget ? PG.data.dropTarget(L.stage, f => openData(f)) : () => {};
    const offR = PG.onResize(L.stage, () => { scatCache = {}; drawAll(); });
    const offT = PG.onTheme(() => { scatCache = {}; colCache.key = ''; legend(); drawAll(); insp.refresh(); });
    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Four methods, one data set.</b> The left picture is the original data, which you can rotate (drag, or the arrow keys). The large picture on the right is the 2-D map made by the chosen method; the four small maps below show principal component analysis (PCA), classical multidimensional scaling (MDS), Isomap and t-distributed stochastic neighbor embedding (t-SNE) side by side. Click a small map to make it the large one.</li>
<li><b>Inspect a point.</b> Hover or click any point in any view. The same point lights up everywhere, with lines to its nearest neighbors in the data: green if the map kept them as neighbors, red if it lost them, and dashed gold for new neighbors that were not close in the data. The Inspector adds the method's own numbers.</li>
<li><b>Select a group.</b> Drag in a map (or in the 3-D view with "Select", or Shift-drag) to lasso points; they stay highlighted in every view and the Inspector compares how each method keeps the group together.</li>
<li><b>Read the details strip.</b> Under the maps: the scree chart and digit reconstructions for PCA, Shepard diagrams for MDS and Isomap, and the Kullback–Leibler (KL) curve and the Gaussian widths for t-SNE.</li>
<li><b>Scores.</b> Trustworthiness (k = 10) is 1 when every map neighbor is also a true neighbor; "neighbors kept" is the share of true neighbors that stay neighbors. Both are computed exactly from all points.</li>
<li><b>Modes (the tabs above the lab).</b> <i>Classic</i> is the lab as described above. <i>Detective</i> follows one point (click any point to choose it) through the chosen method as a block diagram with its real numbers, and shows why it lands where it does: for PCA and MDS the bars of each coordinate add up to its value on the map; for t-SNE you compare its neighbor probabilities in the data (p) with those on the map (q) and see the attraction and repulsion that move it. Click any box or bar for its math. <i>Storyteller</i> runs the method one stage at a time (Replay, Step, Reset); for t-SNE it then steps through the optimization at iterations ${SNAP.slice(1).join(', ')}. <i>Showdown</i> sets two methods side by side and lists, point by point, which neighbors each map keeps. <i>Guess first</i> asks which method keeps the most neighbors before it shows the maps and the scores, and keeps your score. In the modes t-SNE runs all ${MAXIT} iterations at once, so the numbers hold still.</li>
<li><b>Your data.</b> "Your data…" under the data set (or drop a CSV file on the pictures) loads a table: one of three real samples, or your own file, which never leaves your browser. The lab uses every number column, standardized, up to ${MAXROWS} rows; a group column, if you choose one, only colors the points. With more than three columns the 3-D view shows the first three principal components.</li></ul>
<h2>Things to try</h2>
<ul><li><b>Swiss roll, PCA against Isomap.</b> Pin a point on the PCA map: red lines go to neighbors on the next layer of the roll. Why can no linear projection unroll the sheet, while Isomap's colors come out in order?</li>
<li><b>Break Isomap.</b> On the Swiss roll raise the graph neighbors k from 8 to 20, or the noise to 0.9. Red short-circuit edges appear between layers and the map folds. Why does one bad edge ruin the distances of every pair whose path uses it?</li>
<li><b>Geodesic against straight.</b> With Isomap, click a point on the inner layer, then a point just across on the next layer. Compare the straight line with the walk along the graph in the Inspector.</li>
<li><b>Perplexity.</b> On the 10-D clusters, run t-SNE with perplexity 5, then 50. The wide cluster (brush it) looks as tight as the others: what do cluster sizes in a t-SNE map tell you?</li>
<li><b>Digits and k.</b> With PCA on the digits, move k from 2 to 10 to 30 in the reconstruction strip. When do the digits become readable, and what share of the variance is that on the scree chart?</li>
<li><b>MDS with Manhattan distances.</b> Switch the MDS distance to Manhattan and look at the eigenvalues: why do negative ones mean that no set of points in any dimension has exactly these distances?</li>
<li><b>Where t-SNE starts.</b> On the Swiss roll compare t-SNE started from random positions with t-SNE started from PCA. Which keeps the order of the colors along the roll, and what happens to trustworthiness?</li></ul>
<p>Every method is written from scratch for this page and checked against scikit-learn and NumPy: PCA axes and variance shares, Isomap's geodesic distances and map, trustworthiness, and the t-SNE perplexity calibration and gradient. The digit images are synthetic, drawn for this lab.</p>`);
    return { destroy() { runner.stop(); stopStory(); clearTimeout(finT); offR(); offT(); offDrop(); modeBar.destroy(); insp.destroy(); cancelAnimationFrame(dsoon); cancelAnimationFrame(d3soon); cancelAnimationFrame(pauseRaf); cancelAnimationFrame(rsoon); } };
  });
})();
