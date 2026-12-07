/* Neural network lab (#play-neural): build a multilayer perceptron, train it live, and look inside.
   Every neuron is drawn as a heat map of its activation over the input plane; every connection shows its weight.
   The Inspector explains a neuron (its weighted sum with numbers), a connection (its gradient and the optimizer's
   update), a point (the forward pass) and walks through backpropagation for one example, layer by layer.
   All numbers come from neural-algo.js (tested against NumPy); the same objects draw the picture. */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.neural, T = PG.tex, F = PG.fmt;
  const BOX = { x0: -1, x1: 1, y0: -1, y1: 1 };
  const ACT_KEYS = ['relu', 'leaky', 'tanh', 'sigmoid', 'linear'];
  const INIT_KEYS = ['xavier', 'he', 'small', 'zeros', 'large'];
  const BATCHES = [1, 2, 4, 8, 10, 16, 32, 64, 128, 'all'];
  const L2V = [0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1];
  const LRS = [1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1, 3];
  const nearest = (arr, v) => arr.reduce((b, x) => (Math.abs(Math.log(x) - Math.log(v)) < Math.abs(Math.log(b) - Math.log(v)) ? x : b), arr[0]);
  const SUP = n => String(n).split('').map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'[+c]).join('');
  const SUB = n => String(n).split('').map(c => '₀₁₂₃₄₅₆₇₈₉'[+c]).join('');
  const pct = v => (isFinite(v) ? (100 * v).toFixed(1) + '%' : '–');
  const esc = PG.esc;
  // real tables for "Your data" (UCI Machine Learning Repository, CC BY 4.0; see tools/make_sample_data.py).
  // The network has one sigmoid output, so a table gives two classes.
  const SAMPLES = [
    { id: 'cancer', name: 'Breast cancer diagnosis', file: 'data/samples/breast-cancer.csv', about: '569 tumors, 30 cell measurements, benign or malignant', spec: { label: 30, x: 20, y: 27 },
      cite: 'Wolberg, W., Mangasarian, O., Street, N. and Street, W. (1993). Breast Cancer Wisconsin (Diagnostic). UCI Machine Learning Repository, <a href="https://doi.org/10.24432/C5DW2B" target="_blank" rel="noopener">doi:10.24432/C5DW2B</a>, CC BY 4.0; the copy bundled with scikit-learn, column names lightly edited.' },
    { id: 'iris', name: 'Iris flowers (two species)', file: 'data/samples/iris.csv', about: '100 flowers of the two species that overlap, petal length and width', spec: { label: 4, x: 2, y: 3, keep: ['versicolor', 'virginica'] },
      cite: 'Fisher, R. (1936). Iris. UCI Machine Learning Repository, <a href="https://doi.org/10.24432/C56C76" target="_blank" rel="noopener">doi:10.24432/C56C76</a>, CC BY 4.0; the copy bundled with scikit-learn, column names lightly edited.' },
    { id: 'wine', name: 'Wine cultivars (two)', file: 'data/samples/wine.csv', about: '130 wines of two cultivars, 13 chemical measurements squeezed into two principal components', spec: { label: 13, x: 'pca', keep: ['cultivar 1', 'cultivar 2'] },
      cite: 'Aeberhard, S. and Forina, M. (1992). Wine. UCI Machine Learning Repository, <a href="https://doi.org/10.24432/C5PC7J" target="_blank" rel="noopener">doi:10.24432/C5PC7J</a>, CC BY 4.0; the copy bundled with scikit-learn, column names lightly edited.' }
  ];
  const isExt = d => d === 'own' || SAMPLES.some(s => s.id === d);
  const hasData = () => !!(PG.data && window.PGA && window.PGA.data);   // the "Your data" kit is loaded (catalog uses: ['data'])
  // the explain modes: [key, tab label, one line shown above the panel (and as the tab's tooltip)]
  const MIXES = [
    ['classic', 'Classic', ''],
    ['detective', 'Detective', 'The forward pass at ◆ as a block diagram with every number: each box is a neuron (its sum z and activation a), each line is weight × activation. Below it, the output sum adds up part by part. Click or drag on the plane to move ◆; click any box for its math.'],
    ['story', 'Storyteller', 'Press Replay: the network runs forward at ◆ layer by layer, measures the loss, sends the error δ backward, and takes one gradient step. ◆ sits on a training point, because the backward pass needs its true answer.'],
    ['guess', 'Guess first', 'The output map is hidden. Train the network (or not), move ◆, and guess what it predicts there. Then see the forward pass that decided it.']
  ];

  if (!document.getElementById('neural-style')) {
    const s = document.createElement('style'); s.id = 'neural-style';
    s.textContent = '.pg-stage.nn-stage{grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);grid-template-rows:minmax(0,1fr) minmax(0,8.8em)}'
      + '.nn-feats{display:grid;grid-template-columns:1fr 1fr;gap:.35em .6em}'
      + '.nn-arch{display:flex;align-items:center;gap:.4em;flex-wrap:wrap;font:600 .85em var(--ui)}.nn-arch b{font:700 1em var(--mono);color:var(--p-blue)}'
      + '.nn-arch .btn{padding:.3em .6em;font-size:.85em}.nn-warn{color:var(--warn);font-weight:700}'
      + '.nn-cur{font-weight:700;color:var(--p-purple)}.nn-sw{display:inline-block;width:.75em;height:.75em;border-radius:2px;background:var(--c);vertical-align:-.05em;margin-right:.25em}'
      + '@media (max-width:760px){.pg-stage.nn-stage{grid-template-columns:minmax(0,1fr);grid-template-rows:none}.pg-stage.nn-stage .pg-cv.nn-small{min-height:48vw}}'
      // the explain modes: the plane above (or beside) the panel; the lab grows with the panel instead of scrolling
      + '.pg-stage.nn-mix{grid-template-columns:minmax(0,1fr);grid-template-rows:22em auto;align-content:start}'
      + '.pg-stage.nn-mix.nn-side{grid-template-columns:minmax(0,1fr) minmax(0,1.25fr);grid-template-rows:minmax(26em,1fr);align-content:stretch}'
      + '.pg-stage.nn-mix.nn-side .pg-cv{position:sticky;top:var(--pg-top);align-self:start;height:min(calc(100vh - 54px - 1.6em),36em)}'
      + '.pg-stage.nn-mix .pg-dpanel{align-self:start}'
      + '.nn-bar{display:flex;gap:.4em;align-items:center;flex-wrap:wrap;margin:.1em 0 .4em;font-size:.9em;color:var(--ink-2)}'
      + '.nn-bar .btn.primary{min-width:5.8em}.nn-bar .nn-stp{flex:1 1 12em;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-weight:600;color:var(--ink)}'
      + '.nn-sep{border-top:1px solid var(--line);margin:.7em 0 .4em}.nn-verd{min-height:2.9em}'
      + '.nn-src{font-size:.86em;line-height:1.4;padding:.5em .6em;border:1px solid var(--line);border-radius:8px;background:var(--sunk);display:flex;flex-direction:column;gap:.3em}.nn-src[hidden]{display:none}.nn-src .pg-note{font-size:.95em}.nn-dot{color:var(--c);font-weight:700;white-space:nowrap}.nn-cite{font-size:.9em;color:var(--ink-2)}'
      + '.pg-svg .nn-ctl{cursor:pointer}.pg-svg .nn-ctl rect{fill:color-mix(in srgb,var(--p-blue) 12%,var(--surface));stroke:var(--p-blue)}.pg-svg .nn-ctl text{fill:var(--p-blue);font:700 12px var(--ui)}.pg-svg .nn-ctl.off{opacity:.3;pointer-events:none}'
      + '.pg-svg .nn-bk{fill:var(--p-slate);opacity:.07}.pg-svg .nn-ax{stroke:var(--ink-2);stroke-width:1;stroke-dasharray:4 3}'
      + '@media (max-width:760px){.pg-stage.nn-mix{grid-template-rows:84vw auto}.pg-stage.nn-mix .pg-cv{min-height:0}}';
    document.head.appendChild(s);
  }

  PG.register('neural', function (body, api) {
    const P = api.params;
    const MAXL = 6;   // most hidden layers the lab allows (instructor, Dec 2026)
    const task = P.task === 'reg' ? 'reg' : 'cls';
    const okData = (t, d) => (t === 'reg' ? !!A.REG[d] : !!A.CLS_DATA[d] || (isExt(d) && hasData()));
    const st = {
      task, data: okData(task, P.d) ? P.d : (task === 'reg' ? 'wave' : 'circles'),
      n: M.clamp(+P.n || 200, 40, 400), noise: P.noise != null ? M.clamp(+P.noise, 0, 0.6) : 0.15, test: P.test != null ? M.clamp(+P.test, 0, 0.6) : 0.3,
      seed: +P.seed || 1, wseed: +P.ws || 1,
      feats: (P.f ? P.f.split(',').filter(k => A.FEAT[k]) : ['x1', 'x2']),
      hidden: P.h === 'none' ? [] : (P.h ? P.h.split('-').map(v => M.clamp(Math.round(+v) || 4, 1, 8)).slice(0, MAXL) : [4, 4]),
      act: ACT_KEYS.includes(P.act) ? P.act : 'tanh', init: INIT_KEYS.includes(P.init) ? P.init : 'xavier',
      opt: A.OPTS[P.opt] ? P.opt : 'adam', lr: +P.lr > 0 ? nearest(LRS, +P.lr) : 0.03,
      batch: P.bs === 'all' ? 'all' : (BATCHES.includes(+P.bs) ? +P.bs : 10), l2: L2V.includes(+P.l2) ? +P.l2 : 0, drop: P.drop ? M.clamp(+P.drop, 0, 0.6) : 0,
      show: { test: true, nums: true }, bp: null,
      // the explain mode (Classic: the lab as it was), the guess at ◆ and the score of Guess first
      mx: MIXES.some(x => x[0] === P.mx) ? P.mx : 'classic', guess: null, score: [0, 0], spec: null
    };
    if (!st.feats.length) st.feats = ['x1', 'x2'];
    if (isExt(st.data) && st.data !== 'own' && P.fx != null) st.spec = { label: +P.fl, x: P.fx === 'pca' ? 'pca' : +P.fx, y: +P.fy, scale: P.sc || undefined, keep: P.kc ? P.kc.split('|') : undefined };
    const feats = () => TR.cfg.feats;
    let D = null, TR = null, version = 0, probe = null, geo = null, wHist = [], wHistKey = '';
    // EXT: a real or uploaded table { built (data-algo.js build), meta { name, text, spec, sample } }
    let EXT = null, extMsg = '', loading = '';

    /* ---------- layout ---------- */
    const L = PG.layout(body);
    const grow = PG.grow(body, { stick: st.mx === 'classic' });   // no scrolling inside: in a mode the lab grows with the panel
    L.stage.classList.add('nn-stage');
    const cvNet = PG.canvas(L.stage, { label: 'The network: every neuron as a heat map of its activation over the plane, connections drawn with width by weight size and color by sign', caption: 'Network' });
    const cvMap = PG.canvas(L.stage, { label: 'The network output over the input plane, with training points (filled) and test points (hollow)', caption: 'Output over the plane' });
    const cvLoss = PG.canvas(L.stage, { label: 'Training and test loss per epoch', cls: 'nn-small' });
    const cvGrad = PG.canvas(L.stage, { label: 'Mean absolute gradient per weight layer, log scale', cls: 'nn-small' });
    // the panel of the explain modes (block diagram, the output sum, the replay bar, the guess)
    const diag = PG.dpanel(L.stage, { onBox: (id, e) => boxClick(id, e), onHover: id => boxHover(id) });
    diag.hidden = true;

    // training (runner + metrics first: the most used controls)
    const gTrain = PG.ui.group(L.rail, 'Run · training', { run: true });
    const runner = PG.runner(gTrain, {
      step: () => {
        if (st.bp != null) leaveBp();
        if (st.mx !== 'classic') { stopStory(); st.guess = null; }   // new weights: the replay restarts and the guess is open again
        const ok = TR.step();
        const s = insp.pinned;
        if (s && s.kind === 'edge') { wHist.push(TR.net.W[s.l][s.j][s.i]); if (wHist.length > 600) wHist.shift(); }
        return ok;
      },
      reset: () => rebuild(),
      draw: () => drawAll(),
      toEnd: () => { if (st.bp != null) leaveBp(); if (st.mx !== 'classic') { stopStory(); st.guess = null; } for (let k = 0; k < 500; k++) if (!TR.step()) break; },
      speeds: [['1×', 1], ['5×', 5], ['25×', 25], ['100×', 100]], speed: 1,
      visible: () => cvNet.visible() || cvMap.visible()
    });
    const met1 = PG.ui.metrics(gTrain, ['Epoch', 'Train loss', 'Test loss']);
    const met2box = PG.el(gTrain, 'div');
    let met2 = null;
    const metNote = PG.ui.note(gTrain, '');
    const buildMet2 = () => { met2box.innerHTML = ''; met2 = PG.ui.metrics(met2box, st.task === 'reg' ? ['Train R²', 'Test R²', 'Parameters'] : ['Train accuracy', 'Test accuracy', 'Parameters']); };

    // data
    const gData = PG.ui.group(L.rail, 'Data');
    PG.ui.seg(gData, { label: 'Task', value: st.task, options: [['cls', 'Classify', 'Two classes: the output is a probability'], ['reg', 'Regress', 'Fit a surface y = f(x₁, x₂)']], onChange: v => { st.task = v; st.data = v === 'reg' ? 'wave' : 'circles'; EXT = null; st.spec = null; loading = ''; extMsg = ''; dataSelect(); buildMet2(); newData(); } });
    const selBox = PG.el(gData, 'div');
    let selData = null, prevData = st.data;
    const dataSelect = () => {
      selBox.innerHTML = '';
      selData = PG.ui.select(selBox, { label: st.task === 'reg' ? 'Target surface' : 'Dataset', value: st.data, options: Object.entries(st.task === 'reg' ? Object.fromEntries(Object.entries(A.REG).map(([k, v]) => [k, v.name])) : A.CLS_DATA), onChange: v => pickData(v) });
      if (st.task === 'cls' && hasData()) {   // real tables and your own, grouped under the made-up shapes
        selData.input.innerHTML = `<optgroup label="Made-up shapes">${Object.entries(A.CLS_DATA).map(([k, t]) => `<option value="${k}">${esc(t)}</option>`).join('')}</optgroup><optgroup label="Real data">${SAMPLES.map(s => `<option value="${s.id}">${esc(s.name)}</option>`).join('')}</optgroup><optgroup label="Yours"><option value="own">Your data (paste or upload)…</option></optgroup>`;
        selData.input.value = st.data;
      }
      dataBtns.el.hidden = !(st.task === 'cls' && hasData());
    };
    const srcCard = PG.el(gData, 'div', 'nn-src'); srcCard.hidden = true;
    const dataBtns = PG.ui.buttons(gData, [{ label: 'Your data…', primary: true, title: 'Paste or upload a table, or open a real dataset', onClick: () => openData() }, { label: 'Download CSV', title: 'Save the points on the plane as a table', onClick: () => exportCSV() }]);
    selBox.after(srcCard); srcCard.after(dataBtns.el);
    dataSelect();
    const sN = PG.ui.slider(gData, { label: 'Points', min: 40, max: 400, step: 10, value: st.n, onChange: v => { st.n = v; newData(); } });
    const sNoise = PG.ui.slider(gData, { label: 'Noise', min: 0, max: 0.6, step: 0.02, value: st.noise, fmt: v => v.toFixed(2), onChange: v => { st.noise = v; newData(); } });
    PG.ui.slider(gData, { label: 'Held out for testing', min: 0, max: 0.6, step: 0.05, value: st.test, fmt: v => Math.round(v * 100) + '%', onChange: v => { st.test = v; newData(); } });
    const bNew = PG.ui.buttons(gData, [{ label: 'New sample', onClick: () => { st.seed++; newData(); } }]);

    // features
    const gFeat = PG.ui.group(L.rail, 'Input features');
    const featBox = PG.el(gFeat, 'div', 'nn-feats');
    const featChecks = A.FEATURES.map(f => PG.ui.check(featBox, { label: f.label, value: st.feats.includes(f.key), onChange: v => {
      const on = A.FEATURES.filter((g, k) => featChecks[k] && featChecks[k].get()).map(g => g.key);
      if (!on.length) { featChecks[A.FEATURES.indexOf(f)].set(true, true); return; }
      st.feats = on; structural();
    } }));
    PG.ui.note(gFeat, 'Each feature is one input neuron. sin x means sin(πx).');

    // network
    const gNet = PG.ui.group(L.rail, 'Network');
    const arch = PG.el(gNet, 'div', 'nn-arch');
    const archLabel = PG.el(arch, 'span');
    const archBtns = PG.ui.buttons(arch, [{ label: '− layer', title: 'Remove the last hidden layer', onClick: () => removeLayer() }, { label: '+ layer', title: 'Add a hidden layer', onClick: () => addLayer() }]);
    PG.ui.note(gNet, 'Click − or + above a hidden layer in the diagram to change its number of neurons (1 to 8).');
    PG.ui.select(gNet, { label: 'Activation (hidden layers)', value: st.act, options: ACT_KEYS.map(k => [k, A.ACTS[k].name]), onChange: v => { st.act = v; structural(); } });
    PG.ui.select(gNet, { label: 'Initialization', value: st.init, options: INIT_KEYS.map(k => [k, A.INITS[k].name]), onChange: v => { st.init = v; structural(); } });
    PG.ui.buttons(gNet, [{ label: 'New random weights', title: 'Re-initialize with the next seed', onClick: () => { st.wseed++; structural(); } }]);

    // optimizer
    const gOpt = PG.ui.group(L.rail, 'Optimizer');
    PG.ui.seg(gOpt, { label: 'Method', value: st.opt, options: [['sgd', 'SGD', 'Stochastic gradient descent'], ['momentum', 'Momentum', 'SGD with momentum 0.9'], ['adam', 'Adam', 'Adaptive moment estimation']], onChange: v => { st.opt = v; TR.set({ opt: v }); changed(); } });
    PG.ui.slider(gOpt, { label: 'Learning rate η', min: 0, max: LRS.length - 1, step: 1, value: st.lr, map: k => LRS[k], unmap: v => LRS.indexOf(v), fmt: v => String(v), onInput: v => { st.lr = v; TR.set({ lr: v }); changed(); } });
    PG.ui.slider(gOpt, { label: 'Batch size', min: 0, max: BATCHES.length - 1, step: 1, value: st.batch, map: k => BATCHES[k], unmap: v => BATCHES.indexOf(v), fmt: v => (v === 'all' ? 'all (full batch)' : String(v)), onInput: v => { st.batch = v; TR.set({ batch: bsize() }); changed(); } });
    PG.ui.slider(gOpt, { label: 'L2 penalty λ', min: 0, max: L2V.length - 1, step: 1, value: st.l2, map: k => L2V[k], unmap: v => L2V.indexOf(v), fmt: v => (v ? String(v) : 'off'), onInput: v => { st.l2 = v; TR.set({ l2: v }); changed(); } });
    PG.ui.slider(gOpt, { label: 'Dropout rate p', min: 0, max: 0.6, step: 0.05, value: st.drop, fmt: v => (v ? v.toFixed(2) : 'off'), onInput: v => { st.drop = v; TR.set({ drop: v }); changed(); } });

    // backprop step-through
    const gBp = PG.ui.group(L.rail, 'Backpropagation, one example');
    const bpBtns = PG.ui.buttons(gBp, [{ label: 'Step through', primary: true, onClick: () => (st.bp == null ? enterBp() : leaveBp()) }, { label: '◀ Back', onClick: () => bpGo(-1) }, { label: 'Next ▶', onClick: () => bpGo(1) }]);
    PG.ui.note(gBp, 'Uses the point pinned on the map: forward layer by layer, then the error signals δ backward.');

    // show
    const gShow = PG.ui.group(L.rail, 'Show');
    PG.ui.check(gShow, { label: 'Test points (hollow)', value: true, onChange: v => { st.show.test = v; drawAll(); } });
    PG.ui.check(gShow, { label: 'Values at the pinned point on the diagram', value: true, onChange: v => { st.show.nums = v; drawAll(); } });

    /* ---------- state changes ---------- */
    const bsize = () => (st.batch === 'all' ? 1e9 : st.batch);
    function save() {
      const ext = isExt(st.data);
      const o = { task: st.task, d: st.data, n: ext ? '' : st.n, noise: ext ? '' : st.noise, test: st.test, seed: st.seed, ws: st.wseed, f: st.feats.join(','), h: st.hidden.length ? st.hidden.join('-') : 'none', act: st.act, init: st.init, opt: st.opt, lr: st.lr, bs: st.batch, l2: st.l2 || '', drop: st.drop || '' };
      if (ext && st.data !== 'own' && st.spec) Object.assign(o, { fl: st.spec.label, fx: st.spec.x, fy: st.spec.x === 'pca' ? '' : st.spec.y, sc: st.spec.scale || '', kc: (st.spec.keep || []).join('|') });
      if (st.mx !== 'classic') o.mx = st.mx;
      api.save(o);
    }
    function newData() {
      if (!(st.task === 'cls' && isExt(st.data) && hasData())) { EXT = null; if (isExt(st.data)) st.data = st.task === 'reg' ? 'wave' : 'circles'; }
      else if (!EXT || (EXT.meta.sample || 'own') !== st.data) {
        EXT = null; loadExt();   // your own table comes back at once (or the lab falls back to Circles); a sample loads
        if (loading) {           // keep the lab running on the points it has until the file arrives
          sN.el.hidden = sNoise.el.hidden = bNew.el.hidden = true; paintSrc();
          if (D) return;
          D = A.makeData({ task: 'cls', data: 'circles', n: st.n, noise: st.noise, seed: st.seed, testFrac: st.test });
        }
      }
      const ext = !!EXT;
      sN.el.hidden = sNoise.el.hidden = bNew.el.hidden = ext || !!loading;
      if (EXT) D = { X: EXT.built.X.map(p => p.slice()), y: EXT.built.y.slice(), isTest: A.splitTest(EXT.built.X.length, st.seed, st.test) };
      else if (!loading) D = A.makeData({ task: st.task, data: st.data, n: st.n, noise: st.noise, seed: st.seed, testFrac: st.test });
      prevData = st.data; paintSrc();
      const first = D.isTest.findIndex(t => !t);
      probe = { x: D.X[Math.max(0, first)].slice(), i: Math.max(0, first) };
      st.guess = null;
      if (insp.pinned && insp.pinned.kind === 'pt') insp.pin(null);
      structural();
    }
    // a sample from its file, or your own table from this browser's storage (links never carry it)
    function loadExt() {
      const want = st.data, s = SAMPLES.find(x => x.id === want);
      const fallback = msg => { extMsg = msg; loading = ''; EXT = null; st.spec = null; st.data = 'circles'; if (selData) selData.input.value = 'circles'; newData(); };
      if (!s) {
        const m = PG.data.recall('neural');
        if (m && m.text) { const b = PGA.data.build(PGA.data.parse(m.text), Object.assign({}, m.spec, { maxClasses: 2 })); if (!b.error) { EXT = { built: b, meta: m }; return; } }
        extMsg = 'Your own table is not part of the link and was not remembered in this browser, so the lab opened Circles. Choose “Your data…” to open it again.';
        st.data = 'circles'; if (selData) selData.input.value = 'circles'; return;
      }
      loading = s.name;
      PG.data.sample(s).then(text => {
        if (st.data !== want || st.task !== 'cls') return;   // the student moved on while the file was loading
        loading = '';
        const spec = Object.assign({ maxRows: 300, seed: 1 }, st.spec || s.spec, { maxClasses: 2 }), b = PGA.data.build(PGA.data.parse(text), spec);
        if (b.error) { fallback(b.error); return; }
        useExt(b, { name: s.name, text, spec, sample: s.id });
      }, () => fallback(`${s.name} could not be loaded. Check the connection and try again.`));
    }
    function useExt(b, meta) {
      EXT = { built: b, meta }; st.data = meta.sample || 'own'; st.spec = meta.spec; if (selData) selData.input.value = st.data;
      insp.pin(null); newData();
    }
    function pickData(v) {
      loading = ''; extMsg = '';
      if (v === 'own' && !(EXT && !EXT.meta.sample) && !PG.data.recall('neural')) { selData.input.value = prevData; openData(); return; }
      st.data = v; st.spec = null; newData();
    }
    function openData(file) {
      if (!hasData() || st.task !== 'cls') return;
      PG.data.open({
        host: body, title: 'The neural network lab needs a class label (two classes: the network has one sigmoid output) and two number columns, or the principal components of many.',
        samples: SAMPLES, maxClasses: 2, maxRows: 300, file,
        current: EXT && !file ? Object.assign({ remembered: !EXT.meta.sample && !!PG.data.recall('neural') }, EXT.meta) : null,
        onUse: (b, meta) => {
          if (!meta.sample) { if (meta.remembered) { if (!PG.data.remember('neural', meta)) extMsg = 'This browser would not store the table (too large or private mode); it stays until you leave the page.'; } else PG.data.forget('neural'); }
          useExt(b, meta);
        }
      });
    }
    function exportCSV() {
      if (!hasData()) return;
      const ax = EXT ? EXT.built.axes : null, names = [0, 1].map(c => (EXT && EXT.built.classes[c] != null ? EXT.built.classes[c] : 'AB'[c]));
      const head = ax ? [ax[0].name, ax[1].name, 'class', 'set'] : ['x1', 'x2', st.task === 'reg' ? 'target' : 'class', 'set'];
      const rows = D.X.map((x, i) => (ax ? [PGA.data.unscale(ax[0], x[0]), PGA.data.unscale(ax[1], x[1])] : x).map(v => +v.toPrecision(6)).concat([st.task === 'reg' ? +D.y[i].toPrecision(6) : names[D.y[i]], D.isTest[i] ? 'test' : 'train']));
      PG.data.download((EXT ? EXT.meta.name.replace(/\.\w+$/, '').replace(/\W+/g, '-').toLowerCase() : st.data) + '-points.csv', PGA.data.toCSV(head, rows));
    }
    const clsName = c => (EXT && EXT.built.classes[c] != null ? EXT.built.classes[c] : null);
    function paintSrc() {
      if (!EXT) { srcCard.hidden = !extMsg && !loading; srcCard.innerHTML = loading ? `<p class="pg-note">Loading ${esc(loading)}…</p>` : extMsg ? `<p class="pg-note">${esc(extMsg)}</p>` : ''; return; }
      const b = EXT.built, C = PG.col();
      srcCard.hidden = false;
      srcCard.innerHTML = `<div><b>${esc(EXT.meta.name)}</b> <span class="pg-note">· ${b.X.length} of ${b.report.rows} rows</span></div>
<div>${b.classes.map((c, k) => `<span class="nn-dot" style="--c:${C.cls[k]}">${['●', '■'][k]} ${'AB'[k]}</span> ${esc(c)} <span class="pg-note">(${b.counts[k]})</span>`).join('<br>')}</div>
<div class="pg-note">x₁: ${esc(b.axes[0].name)}<br>x₂: ${esc(b.axes[1].name)}</div>` + (extMsg ? `<p class="pg-note">${esc(extMsg)}</p>` : '');
    }
    function rebuild() {
      runner.stop();
      TR = A.trainer({ X: D.X, y: D.y, isTest: D.isTest, task: st.task, feats: st.feats.slice(), hidden: st.hidden.slice(), act: st.act, init: st.init, seed: st.wseed, opt: st.opt, lr: st.lr, batch: bsize(), l2: st.l2, drop: st.drop });
      version++; wHist = []; cache.key = ''; mapCache.key = ''; st.guess = null; stopStory();
      if (st.mx === 'story') { if (st.bp != null) bpOff(); if (insp.pinned && insp.pinned.kind === 'bp') insp.pin(null); }
      save(); drawAll(); insp.refresh();
    }
    // structure changed: pinned neurons and connections may no longer exist
    function structural() { bpOff(); syncArch(); rebuild(); if (insp.pinned && insp.pinned.kind !== 'pt' && insp.pinned.kind !== 'loss') insp.pin(null); }
    function bpOff() { st.bp = null; bpBtns.btns[0].textContent = 'Step through'; }
    // optimizer settings: the next step uses them; the replay and the guess start again
    function changed() { if (st.mx !== 'classic') { st.guess = null; if (st.mx === 'story') { stopStory(); bpOff(); if (insp.pinned && insp.pinned.kind === 'bp') insp.pin(null); } } save(); drawAll(); }
    function syncArch() {
      archLabel.innerHTML = `Shape <b>${[st.feats.length].concat(st.hidden, [1]).join('–')}</b>`;
      archBtns.btns[0].disabled = !st.hidden.length; archBtns.btns[1].disabled = st.hidden.length >= MAXL;
    }
    function addLayer() { if (st.hidden.length >= MAXL) return; st.hidden.push(st.hidden.length ? st.hidden[st.hidden.length - 1] : 4); structural(); }
    function removeLayer() { if (!st.hidden.length) return; st.hidden.pop(); structural(); }
    function neurons(l, d) { const k = l - 1, v = M.clamp(st.hidden[k] + d, 1, 8); if (v === st.hidden[k]) return; st.hidden[k] = v; structural(); }

    /* ---------- backprop step-through ---------- */
    const probeY = () => (probe && probe.i >= 0 ? D.y[probe.i] : null);
    function bpData() { return A.phases(TR.net, A.features(probe.x, feats()), probeY()); }
    function enterBp() {
      runner.stop();
      if (!probe || probe.i < 0) {   // the walk-through needs a target: use the nearest training point
        let b = -1, bd = Infinity; D.X.forEach((x, i) => { if (D.isTest[i]) return; const d = M.dist2(x, probe ? probe.x : [0, 0]); if (d < bd) { bd = d; b = i; } });
        probe = { x: D.X[b].slice(), i: b };
      }
      st.bp = 0; bpBtns.btns[0].textContent = 'Stop'; insp.pin({ kind: 'bp', id: 0 }); drawPics();
    }
    function leaveBp() { bpOff(); if (insp.pinned && insp.pinned.kind === 'bp') insp.pin(null); drawPics(); }
    function bpGo(d) {
      if (st.bp == null) { enterBp(); return; }
      const n = bpData().list.length; st.bp = M.clamp(st.bp + d, 0, n - 1); insp.pin({ kind: 'bp', id: st.bp }); drawPics();
    }
    const bpPhase = () => { const s = insp.active(); if (st.mx !== 'classic' || st.bp == null || !s || s.kind !== 'bp') return null; const P2 = bpData(); return { P: P2, ph: P2.list[Math.min(s.id, P2.list.length - 1)], k: s.id }; };

    /* ---------- the explain modes: the tab bar, ◆ (the probe), the panel, the replay, the guess ---------- */
    const modeBar = PG.modes(body, MIXES, st.mx, v => setMix(v));
    const mixOn = () => st.mx !== 'classic';
    const hidden = () => st.mx === 'guess' && st.guess == null;
    let storyT = 0, msoon = 0, mixT = 0, dragQ = false;
    function stopStory() { clearInterval(storyT); storyT = 0; }
    const sideBySide = () => L.stage.classList.toggle('nn-side', mixOn() && L.stage.clientWidth > 900);   // by width only: the height follows the panel
    // Classic: the four canvases (the stage keeps the window's height). A mode: the plane and the panel (the lab grows).
    function layoutMode() {
      const on = mixOn();
      [cvNet, cvLoss, cvGrad].forEach(c => (c.wrap.hidden = on));
      diag.hidden = !on;
      L.stage.classList.toggle('nn-stage', !on); L.stage.classList.toggle('nn-mix', on);
      gBp.hidden = on; gShow.hidden = on;
      grow.stick(!on);
      cvMap.el.style.touchAction = on ? 'none' : '';
      sideBySide();
    }
    function setMix(v) {
      stopStory(); bpOff(); clearTimeout(mixT); mixT = 0;
      st.mx = v; st.guess = null; modeBar.set(v);
      insp.hover(null); insp.pin(null);
      if (v === 'story') snapProbe();
      layoutMode(); mapCache.key = ''; save(); drawAll();
    }
    // the backward pass needs a true answer: Storyteller puts ◆ on the nearest training point
    function nearestTrain(x) { let b = -1, bd = Infinity; D.X.forEach((p, i) => { if (D.isTest[i]) return; const d = M.dist2(p, x); if (d < bd) { bd = d; b = i; } }); return b; }
    function snapProbe() { if (probe && probe.i >= 0 && !D.isTest[probe.i]) return; const b = nearestTrain(probe ? probe.x : [0, 0]); if (b >= 0) probe = { x: D.X[b].slice(), i: b }; }
    // move ◆; while dragging, repaint the plane and the panel each frame and leave the Inspector's math for the release
    function moveQ(x, i, live) {
      probe = { x: x.slice(), i };
      st.guess = null; stopStory();
      if (st.mx === 'story') bpOff();
      if (insp.pinned) insp.pin(null);
      if (live) { cancelAnimationFrame(msoon); msoon = requestAnimationFrame(() => { drawMap(); renderMix(); }); return; }
      drawPics(); insp.refresh();
    }
    // where a pointer position puts ◆: on a training point in Storyteller, on a point within 9 px when released, else free
    function qAt(p, live) {
      const v = cvMap.v; if (!v) return null;
      const x = [M.clamp(v.ix(p.x), -1, 1), M.clamp(v.iy(p.y), -1, 1)];
      if (st.mx === 'story') { const b = nearestTrain(x); return b >= 0 ? { x: D.X[b], i: b } : null; }
      const i = live ? -1 : nearestPt(p, 9);
      return i >= 0 ? { x: D.X[i], i } : { x, i: -1 };
    }
    // the panel is rebuilt with the picture; while training plays, at most every 150 ms
    // (held while a pointer is down on the panel, so a click is never lost to a rebuild under it)
    let diagDown = false, shownHidden = null;
    function mixSoon() {
      if (!runner.playing()) { clearTimeout(mixT); mixT = 0; renderMix(); return; }
      if (hidden() && shownHidden) return;   // the guess card is up and its answer is not shown: nothing to update
      if (!mixT) mixT = setTimeout(() => { mixT = 0; if (diagDown) mixSoon(); else renderMix(); }, 150);
    }
    const storyN = () => bpData().list.length + 1;   // the phases of backpropagation and one gradient step
    function story(act) {
      runner.stop();   // the replay explains the network as it is: training pauses
      const n = storyN(), show = () => insp.pin(st.bp != null ? { kind: 'bp', id: st.bp } : null);
      if (act === 'play') {
        if (storyT) { stopStory(); renderMix(); return; }
        if (st.bp != null && st.bp >= n - 1) st.bp = null;
        if (PG.reduced()) { st.bp = n - 1; show(); return; }   // reduced motion: straight to the end
        st.bp = st.bp == null ? 0 : st.bp + 1;
        if (st.bp < n - 1) storyT = setInterval(() => { if (!cvMap.visible() || diag.hidden || st.bp == null) { stopStory(); renderMix(); return; } st.bp++; if (st.bp >= n - 1) stopStory(); show(); }, 900);
        show(); return;
      }
      stopStory();
      if (act === 'reset') st.bp = null;
      if (act === 'fwd') st.bp = st.bp == null ? 0 : Math.min(n - 1, st.bp + 1);
      if (act === 'back') st.bp = st.bp == null || st.bp <= 0 ? null : st.bp - 1;
      show();
    }
    // the story's current step: { k, n, type, ph (a phase of A.phases), P, upd (the one-step result) } or null
    function storyState() {
      if (st.mx !== 'story' || !probe || probe.i < 0) return null;
      const P2 = bpData(), n = P2.list.length + 1, k = st.bp;
      if (k == null) return { k: null, n, type: 'none', P: P2 };
      const ph = k < P2.list.length ? P2.list[k] : null, type = ph ? ph.type : 'update';
      return { k, n, type, ph, P: P2, upd: type === 'update' ? A.sgdOne(TR.net, A.features(probe.x, feats()), probeY(), st.lr) : null };
    }
    const STEPNAME = (q, Lx) => (q.type === 'input' ? 'Input features' : q.type === 'fwd' ? (q.l === Lx ? 'Forward: output' : `Forward: layer ${q.l}`) : q.type === 'loss' ? 'Loss and output error δ' : q.type === 'bwd' ? `Backward: δ of layer ${q.l}` : 'Weight gradients');
    const nm = c => { const C = PG.col(); return `<span class="nn-dot" style="--c:${C.cls[c]}">${['●', '■'][c]} ${esc(clsName(c) != null ? clsName(c) : 'AB'[c])}</span>`; };
    const short = s => (s.length > 9 ? s.slice(0, 8) + '…' : s);
    const fx = (v, d) => F(Math.abs(v) < 0.5 * Math.pow(10, -d) ? 0 : v, d);
    const head = (t, extra) => `<p class="pg-dh">${t}${extra ? ` <span>· ${extra}</span>` : ''}</p>`;
    const selBoxId = () => { const s = insp.active(); return s && s.kind === 'box' ? s.id : null; };

    // the block diagram of the forward pass at ◆ (Storyteller: up to the current step, then the error δ backward)
    function netSVG(S) {
      const net = TR.net, sizes = net.sizes, Lx = sizes.length - 1, cls = st.task === 'cls', an = A.anatomy(net, A.features(probe.x, feats()));
      const ncol = sizes.length + 1, R = Math.max(...sizes), bw = ncol >= 6 ? 66 : 80, bh = 34, gap = 8, top = 52;
      const xs = k => 8 + k * (624 - bw) / (ncol - 1), colH = n => n * bh + (n - 1) * gap, areaH = colH(R);
      const ys = (l, j) => top + (areaH - colH(sizes[l])) / 2 + j * (bh + gap);
      const dim = new Set(), Dg = PG.dg({ sel: selBoxId(), dim });
      const type = S ? S.type : 'full', ph = S && S.ph;
      const fwdDone = !S ? Lx : type === 'none' ? -1 : type === 'input' ? 0 : type === 'fwd' ? ph.l : Lx;
      const dFrom = !S ? Infinity : type === 'loss' ? Lx : type === 'bwd' ? ph.l : (type === 'grad' || type === 'update') ? 1 : Infinity;
      const curCol = !S ? -1 : type === 'input' ? 0 : type === 'fwd' ? ph.l : type === 'bwd' ? ph.l : type === 'loss' ? Lx + 1 : -1;
      const deltas = S ? S.P.deltas : null, lossOn = S && ['loss', 'bwd', 'grad', 'update'].includes(type);
      const y = probeY();
      let h = '', bg = '';
      if (curCol >= 0) { const x = xs(curCol); bg += `<rect class="nn-bk" x="${x - 6}" y="${top - 8}" width="${bw + 12}" height="${areaH + 16}" rx="8"/>`; }
      // connections: width = |w a| per layer (forward), |W δ| (backward), |δ a| over the whole net (gradients)
      let gmax = 1e-12; if (type === 'grad' || type === 'update') for (let l = 1; l <= Lx; l++) deltas[l].forEach(dj => an.a[l - 1].forEach(ai => (gmax = Math.max(gmax, Math.abs(dj * ai)))));
      for (let l = 1; l <= Lx; l++) {
        const fl = an.flow[l], mx = Math.max(1e-12, ...fl.flat().map(Math.abs));
        let bmx = 1e-12; if (type === 'bwd' && l === ph.l + 1) fl.forEach((r, k) => r.forEach((_, j) => (bmx = Math.max(bmx, Math.abs(net.W[l][k][j] * deltas[l][k])))));
        for (let j = 0; j < sizes[l]; j++) for (let i = 0; i < sizes[l - 1]; i++) {
          const x1 = xs(l - 1) + bw, y1 = ys(l - 1, i) + bh / 2, x2 = xs(l), y2 = ys(l, j) + bh / 2;
          let v = fl[j][i], sw = 0.4 + 4.2 * Math.abs(v) / mx, c = v >= 0 ? 'orange' : 'blue';
          if (type === 'grad' || type === 'update') { v = deltas[l][j] * an.a[l - 1][i]; sw = 0.4 + 4.6 * Math.abs(v) / gmax; c = v >= 0 ? 'orange' : 'blue'; }
          else if (type === 'bwd' && l === ph.l + 1) { v = net.W[l][j][i] * deltas[l][j]; sw = 0.4 + 4.6 * Math.abs(v) / bmx; c = 'rose'; }
          else if (S && (l > fwdDone || type === 'bwd')) { sw = 0.6; c = null; }
          h += Dg.edge(x1, y1, x2, y2, false, sw, c, c === 'blue');
        }
      }
      const xo = xs(Lx) + bw, yo = ys(Lx, 0) + bh / 2, xf = xs(Lx + 1);
      h += Dg.edge(xo, yo, xf, yo, false, S && !lossOn ? 0.6 : 1.6, S ? (lossOn ? 'rose' : null) : null);
      // the boxes
      for (let l = 0; l <= Lx; l++) {
        const x = xs(l), name = l === 0 ? 'Input' : l === Lx ? 'Output' : `Hidden ${l}`;
        h += Dg.lab(x + bw / 2, 14, name, 'h');
        if (l > 0 && l < Lx) {   // − n + : the width of this hidden layer
          const cx = x + bw / 2, ctl = (id, dx, t, off) => `<g class="nn-ctl${off ? ' off' : ''}" data-id="${id}"><rect x="${cx + dx}" y="22" width="18" height="16" rx="3"/><text x="${cx + dx + 9}" y="34.5" text-anchor="middle">${t}</text></g>`;
          h += ctl('sub' + l, -30, '−', sizes[l] <= 1) + Dg.lab(cx, 34.5, String(sizes[l]), 's') + ctl('add' + l, 12, '+', sizes[l] >= 8);
        } else h += Dg.lab(x + bw / 2, 34.5, l === 0 ? `${sizes[0]} feature${sizes[0] > 1 ? 's' : ''}` : (cls ? 'sigmoid σ' : 'linear'), 's');
        for (let j = 0; j < sizes[l]; j++) {
          const id = `n${l}-${j}`, yy = ys(l, j), shown = l <= fwdDone, dOn = l >= dFrom && l >= 1;
          let t1, t2, col = l === 0 ? 'slate' : l === Lx ? 'orange' : 'purple';
          if (l === 0) { t1 = A.FEAT[feats()[j]].label; t2 = shown ? fx(an.a[0][j], 2) : '?'; col = 'slate'; }
          else if (l === Lx) { t1 = shown ? `${cls ? 'p' : 'ŷ'} ${fx(an.a[l][j], 3)}` : `${cls ? 'p' : 'ŷ'} ?`; t2 = shown ? `z ${fx(an.z[l][j], 2)}` : 'z ?'; }
          else { t1 = shown ? `a ${fx(an.a[l][j], 2)}` : 'a ?'; t2 = shown ? `z ${fx(an.z[l][j], 2)}` : 'z ?'; }
          if (dOn) { t2 = `δ ${fx(deltas[l][j], 3)}`; col = 'rose'; }
          if (S && !shown) dim.add(id);
          h += Dg.node(id, x, yy, bw, bh, col, t1, t2, l === curCol ? 'cur' : '');
        }
      }
      // the last box: the prediction (Detective, Guess first) or the loss against the true answer (Storyteller)
      const yf = yo - bh / 2 - 4, bf = bw + 4;
      if (S) {
        const P0 = S.P.list.find(q => q.type === 'loss');
        h += Dg.lab(xf + bf / 2, 14, 'Loss', 'h') + Dg.lab(xf + bf / 2, 34.5, 'vs. true y', 's');
        if (!lossOn) dim.add('loss');
        h += Dg.node('loss', xf, yf, bf, bh + 8, 'rose', lossOn ? `L ${fx(P0.loss, 3)}` : 'L ?', cls ? `true: ${'AB'[y]}` : `true: ${fx(y, 2)}`, curCol === Lx + 1 ? 'cur' : '');
      } else {
        const yh = an.out.yhat, pc = yh > 0.5 ? 1 : 0;
        h += Dg.lab(xf + bf / 2, 14, 'Answer', 'h') + Dg.lab(xf + bf / 2, 34.5, cls ? 'p > ½ → B' : 'ŷ = z', 's');
        h += Dg.node('pred', xf, yf, bf, bh + 8, cls ? (pc ? 'orange' : 'blue') : 'teal', cls ? `${['●', '■'][pc]} ${esc(short(clsName(pc) != null ? clsName(pc) : 'AB'[pc]))}` : `ŷ ${fx(yh, 3)}`, cls ? `p(B) ${fx(yh, 3)}` : 'prediction');
      }
      // two caption lines (always two, so stepping never changes the height)
      const yl = top + areaH + 22, act = A.ACTS[net.act].name;
      let l1 = 'line width = |w × a|: what a connection adds to the next sum · orange adds, blue dashed subtracts';
      if (S && (type === 'loss' || type === 'bwd')) l1 = 'rose: the error signal δ = ∂L/∂z goes back through the same weights (line width = |w × δ|)';
      if (S && type === 'grad') l1 = 'line width = |∂L/∂w| = |δ × a| for this example · orange: the gradient is positive, blue dashed: negative';
      if (S && type === 'update') l1 = `one gradient step, η = ${st.lr}: ${cls ? 'p(B)' : 'ŷ'} at ◆ goes ${fx(S.upd.before.yhat, 3)} → ${fx(S.upd.after.yhat, 3)}, loss ${fx(S.upd.before.loss, 3)} → ${fx(S.upd.after.loss, 3)}`;
      if (S && type === 'none') l1 = 'Press Replay or Step ›: the numbers appear as the computation reaches them';
      const l2 = `${sizes.join('–')} network · ${Lx > 1 ? act + ' hidden units · ' : 'no hidden layer · '}${A.paramCount(sizes)} parameters`;
      h += Dg.lab(320, yl, esc(l1), 's') + Dg.lab(320, yl + 15, esc(l2), 's');
      return Dg.svg(yl + 22, bg + h, 'The forward pass at the place ◆, layer by layer');
    }

    // the output sum, part by part: z = b + Σ w_j a_j (a waterfall), then σ(z)
    function sumSVG() {
      const net = TR.net, Lx = net.sizes.length - 1, cls = st.task === 'cls', o = A.anatomy(net, A.features(probe.x, feats())).out, sel = selBoxId();
      const parts = o.parts.slice().sort((p, q) => Math.abs(q.c) - Math.abs(p.c));
      const rows = [{ id: 'cb', name: 'bias b', sub: '', v: o.b }].concat(parts.map(p => ({ id: 'c' + p.j, name: uname(Lx - 1, p.j), sub: `${fx(p.w, 2)} × ${fx(p.a, 2)}`, v: p.c })));
      let s = 0; const run = rows.map(r => { const a = s; s += r.v; return [a, s]; });
      const lo = Math.min(0, ...run.flat(), o.z), hi = Math.max(0, ...run.flat(), o.z), span = Math.max(1e-9, hi - lo);
      const x0 = 210, x1 = 560, X = v => x0 + (x1 - x0) * (v - lo) / span, rh = 22, top = 26;
      const bar = (id, a, b, c, label, sub, val, y) => `<g class="pg-n pg-c-${c}${sel === id ? ' on' : ''}" data-id="${id}"><rect x="${Math.min(X(a), X(b)).toFixed(1)}" y="${y + 3}" width="${Math.max(1.5, Math.abs(X(b) - X(a))).toFixed(1)}" height="${rh - 6}" rx="3"/><text x="8" y="${y + rh / 2 + 4}">${label}</text>${sub ? `<text class="s" x="${x0 - 8}" y="${y + rh / 2 + 4}" text-anchor="end">${sub}</text>` : ''}<text class="s" x="632" y="${y + rh / 2 + 4}" text-anchor="end">${val}</text></g>`;
      let h = PG.dg().lab(8, 14, Lx > 1 ? `part = w × a of each unit of hidden layer ${Lx - 1}` : 'part = w × a of each input feature', 's', 'start') + PG.dg().lab(632, 14, 'part', 's', 'end');
      rows.forEach((r, k) => (h += bar(r.id, run[k][0], run[k][1], r.id === 'cb' ? 'slate' : r.v >= 0 ? 'orange' : 'blue', esc(r.name), r.sub, (r.v >= 0 ? '+' : '') + fx(r.v, 3), top + k * rh)));
      const yz = top + rows.length * rh + 4;
      h += bar('cz', 0, o.z, 'purple', 'output sum z', 'adds up to', fx(o.z, 3), yz);
      h += `<line class="nn-ax" x1="${X(0)}" y1="${top - 2}" x2="${X(0)}" y2="${yz + rh}"/>`;
      const yl = yz + rh + 18;
      h += PG.dg().lab(X(0), yl, cls ? '0: the boundary (p = ½)' : '0', 's', X(0) > 480 ? 'end' : X(0) < 160 ? 'start' : 'middle');
      h += PG.dg().lab(320, yl + 16, cls ? `p(B) = σ(z) = 1 / (1 + e^(−z)) = σ(${fx(o.z, 3)}) = ${fx(o.yhat, 3)}: ${o.z > 0 ? 'z > 0, so class B' : 'z ≤ 0, so class A'}` : `ŷ = z = ${fx(o.yhat, 3)} (a regression output has no squashing)`, 's');
      return PG.dg().svg(yl + 24, h, 'The output sum: the bias plus one part per unit, adding up to z');
    }

    const verdictLine = () => {
      const o = A.anatomy(TR.net, A.features(probe.x, feats())).out, cls = st.task === 'cls', y = probeY(), pc = o.yhat > 0.5 ? 1 : 0;
      const where = probe.i >= 0 ? `point #${probe.i}${D.isTest[probe.i] ? ' (test)' : ''}` : '◆';
      return `<div class="pg-verdict nn-verd" style="--c:var(--p-${cls ? (pc ? 'orange' : 'blue') : 'teal'})">At ${where} the network ${cls ? `says ${nm(pc)}, p(B) = ${fx(o.yhat, 3)}` : `predicts ŷ = ${fx(o.yhat, 3)}`}${y != null ? (cls ? `; the true class is ${nm(y)}.` : `; the target is ${fx(y, 3)}.`) : '.'}</div>`;
    };
    function renderMix() {
      if (!mixOn() || diag.hidden || !TR) return;
      shownHidden = hidden();
      const about = MIXES.find(x => x[0] === st.mx)[2], cls = st.task === 'cls';
      let h = `<p class="pg-hint">${about}</p>`;
      if (TR.diverged) { diag.innerHTML = h + '<div class="pg-verdict" style="--c:var(--warn)">The loss is not a number: the weights blew up. Lower the learning rate η and press Reset.</div>'; return; }
      const detective = () => verdictLine() + head('Block diagram · the forward pass at ◆', 'click any box') + netSVG(null) + '<div class="nn-sep"></div>' + head('Why this output · the sum adds up', 'click any bar') + sumSVG();
      if (st.mx === 'detective') h += detective();
      else if (st.mx === 'story') {
        const S = storyState();
        if (!S) h += '<p class="pg-verdict">Click a training point on the plane.</p>';
        else {
          const Lx = TR.net.sizes.length - 1, name = S.k == null ? 'Not started' : S.type === 'update' ? 'One gradient step' : STEPNAME(S.ph, Lx);
          h += `<div class="nn-bar"><button type="button" class="btn primary" data-act="play">${storyT ? 'Pause' : 'Replay'}</button><button type="button" class="btn" data-act="back">‹ Step</button><button type="button" class="btn" data-act="fwd">Step ›</button><button type="button" class="btn" data-act="reset">Reset</button><span class="nn-stp">Step ${S.k == null ? 0 : S.k + 1} of ${S.n}: ${name}</span></div>`;
          h += verdictLine() + head(`Block diagram · backpropagation at point #${probe.i}`, 'click any box') + netSVG(S);
        }
      } else if (st.mx === 'guess') {
        const yh = A.predict(TR.net, A.features(probe.x, feats())), truth = cls ? (yh > 0.5 ? 1 : 0) : (yh > 0 ? 1 : 0), ok = st.guess === truth;
        const answer = (good, lead) => `<div class="pg-verdict nn-verd" style="--c:var(--p-${good ? 'green' : 'rose'})">${lead}${cls ? `the network says ${nm(truth)} at ◆, p(B) = ${fx(yh, 3)}` : `the network outputs ŷ = ${fx(yh, 3)} at ◆, ${truth ? 'above' : 'below'} 0`}. Score ${st.score[0]} of ${st.score[1]}. Move ◆ or train more to try again.</div>`
          + head('Block diagram · the forward pass at ◆', 'click any box') + netSVG(null) + '<div class="nn-sep"></div>' + head('Why this output · the sum adds up', 'click any bar') + sumSVG();
        if (st.guess == null) {
          // the answer is laid out but invisible under the guess card, so revealing it does not change the lab's height
          const opts = cls ? [[0, nm(0), 'blue'], [1, nm(1), 'orange']] : [[1, 'ŷ above 0', 'orange'], [0, 'ŷ below 0', 'blue']];
          h += `<div class="pg-gwrap"><div class="pg-ghide" aria-hidden="true" inert>${answer(false, 'Not this time: ')}</div>${PG.guessCard({ question: cls ? `Which class will the network predict at ◆ (${fx(probe.x[0], 2)}, ${fx(probe.x[1], 2)})?` : `Will the network's output ŷ at ◆ (${fx(probe.x[0], 2)}, ${fx(probe.x[1], 2)}) be above or below 0?`, options: opts, score: st.score })}</div>`;
        } else h += answer(ok, ok ? 'Right: ' : 'Not this time: ');
      }
      diag.innerHTML = h;
    }
    function boxClick(id) {
      let m;
      if ((m = /^(add|sub)(\d+)$/.exec(id))) { neurons(+m[2], m[1] === 'add' ? 1 : -1); return; }
      if (st.mx === 'story' && storyT) stopStory();
      insp.toggle({ kind: 'box', id });
    }
    function boxHover(id) { insp.hover(id && !/^(add|sub)\d+$/.test(id) ? { kind: 'box', id } : null); }
    diag.addEventListener('click', e => {
      const a = e.target.closest('[data-act]'), g = e.target.closest('[data-guess]');
      if (g && diag.contains(g)) {
        runner.stop();   // the answer is for the network as it is now
        const yh = A.predict(TR.net, A.features(probe.x, feats())), truth = st.task === 'cls' ? (yh > 0.5 ? 1 : 0) : (yh > 0 ? 1 : 0);
        st.guess = +g.dataset.guess; st.score[1]++; if (st.guess === truth) st.score[0]++;
        drawPics(); insp.refresh(); return;
      }
      if (a && diag.contains(a)) story(a.dataset.act);
    });
    diag.addEventListener('pointerdown', () => (diagDown = true));
    const diagUp = () => (diagDown = false);
    diag.addEventListener('pointerup', diagUp); diag.addEventListener('pointercancel', diagUp); diag.addEventListener('pointerleave', diagUp);

    /* ---------- colors ---------- */
    // a diverging color: t in [-1, 1], blue for negative, orange for positive, the surface at 0
    const divCol = (t, K, amp) => { if (!isFinite(t)) t = 0; const c = t >= 0 ? K.pos : K.neg, a = Math.min(1, Math.abs(t)) * (amp || 1); return [K.s[0] + (c[0] - K.s[0]) * a, K.s[1] + (c[1] - K.s[1]) * a, K.s[2] + (c[2] - K.s[2]) * a]; };
    const kit = C => ({ pos: PG.rgb(C.orange), neg: PG.rgb(C.blue), s: PG.rgb(C.surface) });
    const css = a => `rgb(${a.map(v => Math.round(v)).join(',')})`;

    /* ---------- heat maps of every neuron (cached until the weights change) ---------- */
    const G = 24, cache = { key: '', maps: null, max: null, imgs: {} };
    const gx = i => -1 + 2 * (i + 0.5) / G, gy = j => 1 - 2 * (j + 0.5) / G;
    function neuronMaps() {
      const key = version + ':' + TR.iter;
      if (cache.key === key) return cache;
      const net = TR.net, cp = A.compile(net, feats()), maps = net.sizes.map(n => Array.from({ length: n }, () => new Float64Array(G * G)));
      for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) { cp.run([gx(i), gy(j)]); const k = j * G + i; for (let l = 0; l < maps.length; l++) for (let u = 0; u < maps[l].length; u++) maps[l][u][k] = cp.acts[l][u]; }
      const Lx = net.sizes.length - 1;
      cache.max = maps.map((lay, l) => lay.map(m => { if (l === Lx && st.task === 'cls') return 1; let mx = 0; for (const v of m) mx = Math.max(mx, Math.abs(v)); return mx; }));
      cache.maps = maps; cache.key = key; cache.imgs = {};
      return cache;
    }
    // value → t in [-1, 1] for the color scale of unit (l, u)
    const tOf = (l, u, v, c) => (l === TR.net.sizes.length - 1 && st.task === 'cls' ? 2 * v - 1 : (c.max[l][u] > 1e-12 ? v / c.max[l][u] : 0));
    function neuronImg(l, u, K) {
      const c = neuronMaps(), id = l + '-' + u;
      if (c.imgs[id]) return c.imgs[id];
      const off = document.createElement('canvas'); off.width = G; off.height = G;
      const oc = off.getContext('2d'), img = oc.createImageData(G, G), m = c.maps[l][u];
      for (let k = 0; k < G * G; k++) { const col = divCol(tOf(l, u, m[k], c), K); img.data[4 * k] = col[0]; img.data[4 * k + 1] = col[1]; img.data[4 * k + 2] = col[2]; img.data[4 * k + 3] = 255; }
      oc.putImageData(img, 0, 0); c.imgs[id] = off; return off;
    }

    /* ---------- the network diagram ---------- */
    const uname = (l, j) => (l === 0 ? A.FEAT[feats()[j]].label : l === TR.net.sizes.length - 1 ? 'ŷ' : `h${SUP(l)}${SUB(j + 1)}`);
    function layout(w, h) {
      const sizes = TR.net.sizes, nc = sizes.length, top = 84, bot = 20, rows = Math.max(...sizes);
      const s = Math.max(14, Math.min(56, (h - top - bot) / (rows * 1.32), (w - 90) / (nc * 2.1)));
      const gapY = s * 0.32, x0 = 50, x1 = w - 40 - s;
      const cols = sizes.map((n, l) => {
        const x = x0 + (x1 - x0) * l / (nc - 1), H = n * s + (n - 1) * gapY, y0 = top + Math.max(0, (h - top - bot - H) / 2);
        return { l, n, x, ys: Array.from({ length: n }, (_, j) => y0 + j * (s + gapY)) };
      });
      return { s, gapY, cols, w, h, btns: [] };
    }
    function drawNet() {
      if (!cvNet.visible()) return;
      const f = cvNet.fit(), ctx = f.ctx, C = PG.col(), K = kit(C), net = TR.net, Lx = net.sizes.length - 1;
      const g = layout(f.w, f.h), s = g.s, sel = insp.active(), bp = bpPhase();
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h);
      // per-example values at the pinned point (for numbers and the step-through)
      const c0 = A.forward(net, A.features(probe.x, feats()));
      const ex = bp ? bp.P : null;
      // the active layer band in the step-through
      if (bp) {
        const ph = bp.ph, l = ph.type === 'grad' ? -1 : ph.l, back = ph.type === 'bwd' || ph.type === 'loss';
        if (l >= 0) { const col = g.cols[l], H = col.ys[col.n - 1] + s - col.ys[0]; ctx.fillStyle = PG.rgba(back ? C.rose : C.purple, 0.13); ctx.strokeStyle = back ? C.rose : C.purple; ctx.lineWidth = 1.5; roundRect(ctx, col.x - 8, col.ys[0] - 8, s + 16, H + 16 + (st.show.nums ? 12 : 0), 8); ctx.fill(); ctx.stroke(); }
      }
      // edges
      const edgeHot = (l) => { if (!bp) return true; const t = bp.ph.type; if (t === 'fwd') return l === bp.ph.l; if (t === 'bwd') return l === bp.ph.l + 1; return t === 'grad' || t === 'input' ? true : false; };
      let gmax = 1e-12; if (bp && bp.ph.type === 'grad') for (let l = 1; l <= Lx; l++) for (const r of bp.ph.grads[l]) for (const v of r) gmax = Math.max(gmax, Math.abs(v));
      for (let l = 1; l <= Lx; l++) {
        const a = g.cols[l - 1], b = g.cols[l], hot = edgeHot(l);
        for (let j = 0; j < b.n; j++) for (let i = 0; i < a.n; i++) {
          let w = net.W[l][j][i], width = Math.min(6, 0.35 + 1.7 * Math.abs(w)), alpha = Math.min(0.9, 0.18 + 0.45 * Math.abs(w));
          if (bp && bp.ph.type === 'grad') { w = bp.ph.grads[l][j][i]; width = 0.4 + 5 * Math.abs(w) / gmax; alpha = 0.25 + 0.65 * Math.abs(w) / gmax; }
          if (!hot) alpha *= 0.25;
          ctx.strokeStyle = PG.rgba(w >= 0 ? C.orange : C.blue, alpha); ctx.lineWidth = width;
          // negative: dashed too, so the sign does not rest on color alone
          ctx.setLineDash(w < 0 ? [Math.max(4, width * 2.2), Math.max(3, width * 1.4)] : []);
          ctx.beginPath(); ctx.moveTo(a.x + s, a.ys[i] + s / 2); ctx.lineTo(b.x, b.ys[j] + s / 2); ctx.stroke();
        }
        ctx.setLineDash([]);
      }
      if (sel && sel.kind === 'edge' && sel.l <= Lx && g.cols[sel.l] && sel.j < g.cols[sel.l].n && sel.i < g.cols[sel.l - 1].n) {
        const a = g.cols[sel.l - 1], b = g.cols[sel.l];
        ctx.strokeStyle = C.ink; ctx.lineWidth = 3.2; ctx.beginPath(); ctx.moveTo(a.x + s, a.ys[sel.i] + s / 2); ctx.lineTo(b.x, b.ys[sel.j] + s / 2); ctx.stroke();
        ctx.strokeStyle = net.W[sel.l][sel.j][sel.i] >= 0 ? C.orange : C.blue; ctx.lineWidth = 1.6; ctx.stroke();
      }
      // neurons
      ctx.imageSmoothingEnabled = true;
      const px = s * (probe.x[0] + 1) / 2, py = s * (1 - probe.x[1]) / 2;
      g.cols.forEach(col => col.ys.forEach((y, j) => {
        const x = col.x;
        ctx.drawImage(neuronImg(col.l, j, K), x, y, s, s);
        const isSel = sel && sel.kind === 'neuron' && sel.l === col.l && sel.j === j;
        ctx.strokeStyle = isSel ? C.ink : C.ink2; ctx.lineWidth = isSel ? 2.6 : 1.4; ctx.strokeRect(x, y, s, s);   // a dark frame on every node (instructor, Dec 2026)
        if (s >= 20) { ctx.beginPath(); ctx.arc(x + px, y + py, 2.6, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.2; ctx.stroke(); }
        if (col.l === 0) PG.text(ctx, uname(0, j), x - 6, y + s / 2, { C, size: 11, align: 'right', color: C.ink2 });
        // the number under the tile: activation at the pinned point, or δ in the backward phases
        if (st.show.nums && g.gapY >= 11) {
          let txt = F(c0.a[col.l][j], 2), color = C.ink2;
          if (ex) {
            const t = bp.ph.type, fwdDone = t === 'input' ? 0 : t === 'fwd' ? bp.ph.l : Lx;
            txt = col.l <= fwdDone ? F(c0.a[col.l][j], 2) : '?';
            const showD = col.l >= 1 && (t === 'loss' ? col.l === Lx : t === 'bwd' ? col.l >= bp.ph.l : t === 'grad');
            if (showD) { txt = 'δ ' + F(ex.deltas[col.l][j], 3); color = C.rose; }
          }
          PG.text(ctx, txt, x + s / 2, y + s + 8, { C, size: 9.5, align: 'center', color, mono: true });
        }
      }));
      // output label
      const oc = g.cols[Lx]; PG.text(ctx, st.task === 'cls' ? 'p(B)' : 'ŷ', oc.x + s + 6, oc.ys[0] + s / 2, { C, size: 11, color: C.ink2 });
      // headers and the architecture buttons
      const btn = (x, y, w, h, label, act, dis) => {
        roundRect(ctx, x, y, w, h, 5); ctx.fillStyle = dis ? C.sunk : PG.rgba(C.blue, 0.12); ctx.fill(); ctx.strokeStyle = dis ? C.line : C.blue; ctx.lineWidth = 1; ctx.stroke();
        PG.text(ctx, label, x + w / 2, y + h / 2 + 0.5, { C, size: 11.5, bold: true, align: 'center', color: dis ? C.ink2 : C.blue });
        if (!dis) g.btns.push({ x, y, w, h, act });
      };
      const nW = A.paramCount(net.sizes);
      PG.text(ctx, f.w < 460 ? net.sizes.join('–') : `${net.sizes.join('–')}  ·  ${nW} parameters  ·  ${A.ACTS[st.act].name}`, 10, 34, { C, size: 11, color: C.ink2, bold: true });
      btn(f.w - 150, 25, 68, 20, '− layer', { type: 'layer', d: -1 }, !st.hidden.length);
      btn(f.w - 76, 25, 68, 20, '+ layer', { type: 'layer', d: 1 }, st.hidden.length >= MAXL);
      // narrow columns (many layers on a phone): short names and smaller −/+ so neighbours do not overlap
      const sp = g.cols[1].x - g.cols[0].x, tight = sp < 48, bw2 = sp < 40 ? 10 : sp < 58 ? 12 : 16, bo = sp < 40 ? 4 : 6;
      g.cols.forEach(col => {
        const cx = col.x + s / 2, name = col.l === 0 ? (tight ? 'In' : 'Input') : col.l === Lx ? (tight ? 'Out' : 'Output') : (tight ? 'H' : 'Hidden ') + col.l;
        PG.text(ctx, name, cx, 52, { C, size: 10.5, bold: true, align: 'center', color: C.ink });
        if (col.l > 0 && col.l < Lx) {
          btn(cx - bw2 - bo, 59, bw2, 15, '−', { type: 'neur', l: col.l, d: -1 }, col.n <= 1);
          PG.text(ctx, String(col.n), cx, 67, { C, size: 10.5, align: 'center', color: C.ink2, mono: true });
          btn(cx + bo, 59, bw2, 15, '+', { type: 'neur', l: col.l, d: 1 }, col.n >= 8);
        }
      });
      // legend
      PG.text(ctx, 'orange solid > 0 · blue dashed < 0 · width = |w|', f.w - 8, f.h - 8, { C, size: 9.5, align: 'right', color: C.ink2 });
      if (bp) PG.text(ctx, bp.ph.type === 'grad' ? 'line width = |∂L/∂w| for this example' : (bp.ph.type === 'bwd' || bp.ph.type === 'loss') ? 'backward: error signals δ' : 'forward: activations', 10, f.h - 8, { C, size: 10, bold: true, color: (bp.ph.type === 'bwd' || bp.ph.type === 'loss') ? C.rose : C.purple });
      geo = g;
    }
    function roundRect(ctx, x, y, w, h, r) { ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r); ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath(); }
    // what is under the pointer on the diagram
    function hitNet(p) {
      if (!geo) return null;
      for (const b of geo.btns) if (p.x >= b.x && p.x <= b.x + b.w && p.y >= b.y && p.y <= b.y + b.h) return { btn: b.act };
      const s = geo.s;
      for (const col of geo.cols) for (let j = 0; j < col.n; j++) { const y = col.ys[j]; if (p.x >= col.x && p.x <= col.x + s && p.y >= y && p.y <= y + s) return { kind: 'neuron', id: col.l + '-' + j, l: col.l, j }; }
      let best = null, bd = 5;
      for (let l = 1; l < geo.cols.length; l++) {
        const a = geo.cols[l - 1], b = geo.cols[l];
        if (p.x < a.x + s || p.x > b.x) continue;
        for (let j = 0; j < b.n; j++) for (let i = 0; i < a.n; i++) {
          const x0 = a.x + s, y0 = a.ys[i] + s / 2, x1 = b.x, y1 = b.ys[j] + s / 2, dx = x1 - x0, dy = y1 - y0;
          const t = M.clamp(((p.x - x0) * dx + (p.y - y0) * dy) / (dx * dx + dy * dy), 0, 1), d = Math.hypot(p.x - x0 - t * dx, p.y - y0 - t * dy);
          if (d < bd) { bd = d; best = { kind: 'edge', id: `${l}-${j}-${i}`, l, j, i }; }
        }
      }
      return best;
    }

    /* ---------- the output map ---------- */
    const mapCache = { key: '' };
    function drawMap() {
      if (!cvMap.visible()) return;
      const f = cvMap.fit(), ctx = f.ctx, C = PG.col(), K = kit(C), v = PG.view(BOX, f.w, f.h, { equal: true, pad: 8 });
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h);
      // Storyteller's last step shows the map after its one gradient step; Guess first hides the map until the guess
      const S = st.mx === 'story' ? storyState() : null, net = S && S.upd ? S.upd.net : TR.net, hid = hidden();
      const step = runner.playing() ? 6 : 3, key = version + ':' + TR.iter + ':' + f.w + 'x' + f.h + ':' + step + ':' + (C.dark ? 1 : 0) + (S && S.upd ? ':upd' + probe.i + ':' + st.lr : '');
      if (hid) { /* points only: nothing of the network's answer before the guess */ }
      else if (mapCache.key !== key) {
        const cp = A.compile(net, feats()), x0 = v.X(-1), y0 = v.Y(1), Wd = v.X(1) - x0, Ht = v.Y(-1) - y0;
        const W = Math.max(2, Math.ceil(Wd / step)), H = Math.max(2, Math.ceil(Ht / step)), vals = new Float64Array(W * H);
        for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) vals[j * W + i] = cp.run([-1 + 2 * (i + 0.5) / W, 1 - 2 * (j + 0.5) / H]);
        const off = document.createElement('canvas'); off.width = W; off.height = H;
        const oc = off.getContext('2d'), img = oc.createImageData(W, H);
        for (let k = 0; k < W * H; k++) { const t = st.task === 'cls' ? 2 * vals[k] - 1 : M.clamp(vals[k], -1.2, 1.2) / 1.2, col = divCol(t, K, 0.72); img.data[4 * k] = col[0]; img.data[4 * k + 1] = col[1]; img.data[4 * k + 2] = col[2]; img.data[4 * k + 3] = 255; }
        oc.putImageData(img, 0, 0);
        Object.assign(mapCache, { key, off, vals, W, H });
      }
      const mc = mapCache;
      if (!hid) { ctx.save(); ctx.imageSmoothingEnabled = true; ctx.drawImage(mc.off, 0, 0, mc.W, mc.H, v.X(-1), v.Y(1), v.X(1) - v.X(-1), v.Y(-1) - v.Y(1)); ctx.restore(); }
      if (st.task === 'cls' && !hid) {   // the decision boundary p = 0.5
        const sx = (v.X(1) - v.X(-1)) / mc.W, sy = (v.Y(-1) - v.Y(1)) / mc.H, ox = v.X(-1) + sx / 2, oy = v.Y(1) + sy / 2, val = (i, j) => mc.vals[j * mc.W + i] - 0.5, lp = (a, b) => a / (a - b);
        ctx.beginPath();
        for (let j = 0; j < mc.H - 1; j++) for (let i = 0; i < mc.W - 1; i++) {
          const a = val(i, j), b = val(i + 1, j), c = val(i + 1, j + 1), d = val(i, j + 1), pts = [];
          if ((a > 0) !== (b > 0)) pts.push([i + lp(a, b), j]);
          if ((b > 0) !== (c > 0)) pts.push([i + 1, j + lp(b, c)]);
          if ((d > 0) !== (c > 0)) pts.push([i + lp(d, c), j + 1]);
          if ((a > 0) !== (d > 0)) pts.push([i, j + lp(a, d)]);
          for (let q = 0; q + 1 < pts.length; q += 2) { ctx.moveTo(ox + pts[q][0] * sx, oy + pts[q][1] * sy); ctx.lineTo(ox + pts[q + 1][0] * sx, oy + pts[q + 1][1] * sy); }
        }
        ctx.strokeStyle = PG.rgba(C.ink, 0.7); ctx.lineWidth = 1.6; ctx.stroke();
      }
      ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(v.X(-1), v.Y(1), v.X(1) - v.X(-1), v.Y(-1) - v.Y(1));
      // points
      const cp = A.compile(net, feats()), sel = insp.active();
      D.X.forEach((x, i) => {
        if (D.isTest[i] && !st.show.test) return;
        const X = v.X(x[0]), Y = v.Y(x[1]), y = D.y[i];
        if (st.task === 'cls') {
          const col = C.cls[y], wrong = !hid && (cp.run(x) > 0.5 ? 1 : 0) !== y;
          if (D.isTest[i]) PG.marker(ctx, X, Y, 4.4, y, C.surface, col, 2);
          else PG.marker(ctx, X, Y, 4.4, y, col, wrong ? C.ink : PG.rgba(C.surface, 0.9), wrong ? 1.8 : 1);
        } else {
          const col = css(divCol(M.clamp(y, -1.2, 1.2) / 1.2, K));
          if (D.isTest[i]) { ctx.beginPath(); ctx.arc(X, Y, 4.2, 0, 7); ctx.fillStyle = C.surface; ctx.fill(); ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.stroke(); }
          else { ctx.beginPath(); ctx.arc(X, Y, 4.2, 0, 7); ctx.fillStyle = col; ctx.fill(); ctx.strokeStyle = PG.rgba(C.ink, 0.6); ctx.lineWidth = 1; ctx.stroke(); }
        }
      });
      // the pinned point (and a hovered one)
      const ring = (q, color, lw) => { ctx.beginPath(); ctx.arc(v.X(q[0]), v.Y(q[1]), 9, 0, 7); ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.stroke(); };
      if (mixOn()) {   // ◆: the place the panel explains (rose while the error flows backward)
        const back = S && ['loss', 'bwd', 'grad', 'update'].includes(S.type), qx = v.X(probe.x[0]), qy = v.Y(probe.x[1]), r = 8.5;
        ctx.beginPath(); ctx.moveTo(qx, qy - r); ctx.lineTo(qx + r, qy); ctx.lineTo(qx, qy + r); ctx.lineTo(qx - r, qy); ctx.closePath();
        ctx.fillStyle = PG.rgba(back ? C.rose : C.purple, 0.25); ctx.fill(); ctx.strokeStyle = back ? C.rose : C.purple; ctx.lineWidth = 2.6; ctx.stroke();
        ctx.beginPath(); ctx.arc(qx, qy, 1.8, 0, 7); ctx.fillStyle = C.ink; ctx.fill();
        if (S && S.upd) PG.text(ctx, 'the map after one gradient step on ◆', 10, f.h - 12, { C, size: 11.5, bold: true, halo: true, color: C.green });
        if (hid) PG.text(ctx, 'The map is hidden until you guess', f.w / 2, 18, { C, size: 12, bold: true, align: 'center', halo: true, color: C.ink2 });
      } else {
        if (sel && sel.kind === 'pt' && sel !== insp.pinned) ring(sel.x, PG.rgba(C.ink, 0.6), 1.5);
        ring(probe.x, st.bp != null ? C.rose : C.purple, 2.6);
        if (probe.i < 0) PG.text(ctx, '?', v.X(probe.x[0]), v.Y(probe.x[1]) + 0.5, { C, size: 12, bold: true, align: 'center', color: C.purple });
      }
      if (TR.diverged) PG.text(ctx, 'The loss is not a number: the weights blew up. Lower η and press Reset.', f.w / 2, f.h / 2, { C, size: 13, bold: true, align: 'center', halo: true, color: C.warn });
      cvMap.v = v;
    }

    /* ---------- loss curves ---------- */
    function drawLoss() {
      if (!cvLoss.visible()) return;
      const f = cvLoss.fit(), ctx = f.ctx, C = PG.col(), H = TR.hist;
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h);
      const x0 = 38, x1 = f.w - 10, y0 = 22, y1 = f.h - 18;
      const fin = H.flatMap(h => [h.train, h.test]).filter(v => isFinite(v));
      const ymax = Math.max(0.05, fin.length ? Math.max(...fin) : 1) * 1.05, emax = Math.max(1, H.length ? H[H.length - 1].epoch : 1);
      const X = e => x0 + (x1 - x0) * e / emax, Y = v => y1 - (y1 - y0) * Math.min(v, ymax) / ymax;
      ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x0, y1); ctx.lineTo(x1, y1); ctx.stroke();
      PG.text(ctx, F(ymax, 2), x0 - 4, y0, { C, size: 9.5, align: 'right', color: C.ink2, mono: true });
      PG.text(ctx, '0', x0 - 4, y1, { C, size: 9.5, align: 'right', color: C.ink2, mono: true });
      PG.text(ctx, 'epoch ' + emax, x1, y1 + 10, { C, size: 9.5, align: 'right', color: C.ink2 });
      const line = (k, col, dash) => { ctx.beginPath(); let on = false; H.forEach(h => { const v = h[k]; if (!isFinite(v)) { on = false; return; } on ? ctx.lineTo(X(h.epoch), Y(v)) : ctx.moveTo(X(h.epoch), Y(v)); on = true; }); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.setLineDash(dash || []); ctx.stroke(); ctx.setLineDash([]); };
      line('train', C.teal); if (TR.test.length) line('test', C.rose, [5, 3]);
      const last = H[H.length - 1] || {};
      PG.text(ctx, `Loss (${st.task === 'cls' ? 'cross-entropy' : '½ squared error'})`, 8, 10, { C, size: 10.5, bold: true });
      PG.text(ctx, `train ${F(last.train, 3)}`, f.w - 92, 10, { C, size: 10, bold: true, color: C.teal, align: 'right' });
      PG.text(ctx, TR.test.length ? `test ${F(last.test, 3)}` : 'no test set', f.w - 8, 10, { C, size: 10, bold: true, color: C.rose, align: 'right' });
    }

    /* ---------- gradient health: mean |∂L/∂W| per layer, log scale ---------- */
    const LO = -12, HI = 1;
    function drawGrad() {
      if (!cvGrad.visible()) return;
      const f = cvGrad.fit(), ctx = f.ctx, C = PG.col(), Lx = TR.net.sizes.length - 1, la = TR.last ? TR.last.layerAbs : null;
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h);
      PG.text(ctx, 'Gradient size per layer: mean |∂L/∂W| (log scale)', 8, 10, { C, size: 10.5, bold: true });
      const x0 = 40, x1 = f.w - 10, y0 = 24, y1 = f.h - 18, Y = lg => y1 - (y1 - y0) * (M.clamp(lg, LO, HI) - LO) / (HI - LO);
      for (const e of [-12, -9, -6, -3, 0]) { ctx.strokeStyle = PG.rgba(C.line, e === 0 ? 1 : 0.6); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0, Y(e)); ctx.lineTo(x1, Y(e)); ctx.stroke(); PG.text(ctx, '1e' + e, x0 - 4, Y(e), { C, size: 9, align: 'right', color: C.ink2, mono: true }); }
      if (!la) { PG.text(ctx, 'Press Step or Play: the bars show the last batch.', (x0 + x1) / 2, (y0 + y1) / 2, { C, size: 11, align: 'center', color: C.ink2 }); return; }
      const bw = (x1 - x0) / Lx;
      for (let l = 1; l <= Lx; l++) {
        const v = la[l], lg = v > 0 ? Math.log10(v) : -Infinity, bx = x0 + (l - 1) * bw + bw * 0.18, w = bw * 0.64;
        const col = !(v > 0) || lg < -5 ? C.warn : lg > 0.5 ? C.rose : C.teal;
        if (v > 0) { ctx.fillStyle = PG.rgba(col, 0.8); ctx.fillRect(bx, Y(lg), w, y1 - Y(lg)); }
        PG.text(ctx, v > 0 ? v.toExponential(1) : '0', bx + w / 2, Math.max(y0 + 6, (v > 0 ? Y(lg) : y1) - 7), { C, size: 9.5, align: 'center', bold: true, color: col, halo: true, mono: true });
        PG.text(ctx, `W${SUP(l)}`, bx + w / 2, y1 + 9, { C, size: 10, align: 'center', color: C.ink2, bold: true });
      }
    }

    /* ---------- drawing everything ---------- */
    let lastRef = 0, refT = 0;
    function refreshSoon() {
      clearTimeout(refT);
      const now = performance.now();
      if (!runner.playing() || now - lastRef > 350) { lastRef = now; insp.refresh(); }
      else refT = setTimeout(() => { lastRef = performance.now(); insp.refresh(); }, 380);
    }
    function metrics() {
      const last = TR.losses(), sc = TR.scores();
      met1.set(String(TR.epoch), F(last.train, 3), TR.test.length ? F(last.test, 3) : '–');
      met2.set(st.task === 'reg' ? F(sc.train, 3) : pct(sc.train), TR.test.length ? (st.task === 'reg' ? F(sc.test, 3) : pct(sc.test)) : '–', String(A.paramCount(TR.net.sizes)));
      runner.info(`step ${TR.iter}`);
      metNote.innerHTML = TR.diverged ? '<span class="nn-warn">The weights became infinite (the loss is NaN). Lower the learning rate and press Reset.</span>'
        : `${TR.train.length} training and ${TR.test.length} test points; a batch of ${TR.batchSize()} means ${Math.ceil(TR.train.length / TR.batchSize())} steps per epoch.` + (st.task === 'reg' ? ' R² (coefficient of determination): 1 is a perfect fit, 0 is no better than predicting the mean.' : '');
    }
    let pauseT = 0;
    function drawPics() { if (!TR) return; drawNet(); drawMap(); drawLoss(); drawGrad(); if (mixOn()) mixSoon(); }
    function drawAll() {
      if (!TR) return; drawPics(); metrics(); refreshSoon();
      // the map is drawn coarser while playing: redraw it sharp once the runner has stopped
      clearTimeout(pauseT); if (runner.playing()) pauseT = setTimeout(() => { if (!runner.playing()) drawPics(); }, 220);
    }
    let dsoon = 0; const drawSoon = () => { cancelAnimationFrame(dsoon); dsoon = requestAnimationFrame(drawPics); };

    /* ---------- pointer and keyboard ---------- */
    PG.pointer(cvNet.el, {
      click: p => {
        const h = hitNet(p);
        if (h && h.btn) { if (h.btn.type === 'layer') (h.btn.d > 0 ? addLayer : removeLayer)(); else neurons(h.btn.l, h.btn.d); return; }
        if (h) { insp.toggle(h); drawPics(); }
      },
      hover: p => { const h = hitNet(p); cvNet.el.style.cursor = h ? 'pointer' : 'default'; insp.hover(h && !h.btn ? h : null); if (!insp.pinned) drawSoon(); },
      leave: () => { insp.hover(null); drawSoon(); }
    });
    cvNet.el.addEventListener('keydown', e => {
      const sizes = TR.net.sizes, s = insp.pinned && insp.pinned.kind === 'neuron' ? insp.pinned : null;
      let l = s ? s.l : sizes.length - 1, j = s ? s.j : 0;
      if (e.key === 'ArrowLeft') l = Math.max(0, l - 1); else if (e.key === 'ArrowRight') l = Math.min(sizes.length - 1, l + 1);
      else if (e.key === 'ArrowUp') j--; else if (e.key === 'ArrowDown') j++; else if (e.key !== 'Enter') return;
      e.preventDefault(); j = M.clamp(j, 0, sizes[l] - 1);
      insp.pin({ kind: 'neuron', id: l + '-' + j, l, j }); drawPics();
    });
    const nearestPt = (p, rad) => { const v = cvMap.v; if (!v) return -1; let b = -1, bd = rad; D.X.forEach((x, i) => { if (D.isTest[i] && !st.show.test) return; const d = Math.hypot(v.X(x[0]) - p.x, v.Y(x[1]) - p.y); if (d < bd) { bd = d; b = i; } }); return b; };
    const ptSel = p => { const v = cvMap.v; if (!v) return null; const x = [v.ix(p.x), v.iy(p.y)]; if (Math.abs(x[0]) > 1.02 || Math.abs(x[1]) > 1.02) return null; const i = nearestPt(p, 9); const q = i >= 0 ? D.X[i].slice() : [M.clamp(x[0], -1, 1), M.clamp(x[1], -1, 1)]; return { kind: 'pt', id: i >= 0 ? 'i' + i : q.map(a => a.toFixed(3)).join(','), x: q, i }; };
    function setProbe(sel) {
      probe = { x: sel.x.slice(), i: sel.i };
      if (st.bp != null) { if (probe.i < 0) { leaveBp(); insp.pin(sel); } else { st.bp = 0; insp.pin({ kind: 'bp', id: 0 }); } }
      else if (insp.pinned && (insp.pinned.kind === 'neuron' || insp.pinned.kind === 'edge')) { /* keep the neuron pinned: its numbers follow the new point */ }
      else insp.pin(sel);
      drawAll();
    }
    PG.pointer(cvMap.el, {
      // in a mode: press, drag and release move ◆ (a click is a press and a release)
      down: p => { if (!mixOn() || !ptSel(p)) return false; dragQ = true; const q = qAt(p, true); if (q) moveQ(q.x, q.i, true); return true; },
      drag: p => { if (!dragQ) return; const q = qAt(p, true); if (q) moveQ(q.x, q.i, true); },
      up: p => { if (!dragQ) return; dragQ = false; const q = qAt(p, false); if (q) moveQ(q.x, q.i, false); },
      click: p => { if (mixOn()) return; const s = ptSel(p); if (s) setProbe(s); },
      hover: p => { if (mixOn()) { cvMap.el.style.cursor = ptSel(p) ? 'crosshair' : 'default'; return; } const s = ptSel(p); cvMap.el.style.cursor = s ? 'crosshair' : 'default'; insp.hover(s); if (!insp.pinned) drawSoon(); },
      leave: () => { if (mixOn()) return; insp.hover(null); drawSoon(); }
    });
    cvMap.el.addEventListener('keydown', e => {
      const d = { ArrowLeft: [-0.05, 0], ArrowRight: [0.05, 0], ArrowUp: [0, 0.05], ArrowDown: [0, -0.05] }[e.key];
      if (!d && e.key !== 'Enter') return;
      e.preventDefault();
      if (mixOn()) {   // the arrow keys move ◆ (in Storyteller: to the nearest training point in that direction)
        if (!d) return;
        const x = [M.clamp(probe.x[0] + d[0], -1, 1), M.clamp(probe.x[1] + d[1], -1, 1)];
        if (st.mx === 'story') {
          let b = -1, bd = Infinity; D.X.forEach((p, i) => { if (D.isTest[i] || i === probe.i) return; const dx = p[0] - probe.x[0], dy = p[1] - probe.x[1]; if (dx * d[0] + dy * d[1] <= 0) return; const dd = dx * dx + dy * dy; if (dd < bd) { bd = dd; b = i; } });
          if (b >= 0) moveQ(D.X[b], b, false);
        } else moveQ(x, -1, false);
        return;
      }
      const x = d ? [M.clamp(probe.x[0] + d[0], -1, 1), M.clamp(probe.x[1] + d[1], -1, 1)] : probe.x;
      setProbe({ kind: 'pt', id: x.map(a => a.toFixed(3)).join(','), x, i: d ? -1 : probe.i });
    });
    PG.pointer(cvLoss.el, { click: () => { insp.toggle({ kind: 'loss', id: 'loss' }); }, hover: () => insp.hover({ kind: 'loss', id: 'loss' }), leave: () => insp.hover(null) });
    PG.pointer(cvGrad.el, { click: () => { insp.toggle({ kind: 'grad', id: 'grad' }); }, hover: () => insp.hover({ kind: 'grad', id: 'grad' }), leave: () => insp.hover(null) });
    [cvLoss, cvGrad].forEach(c => { c.el.style.cursor = 'pointer'; c.el.addEventListener('keydown', e => { if (e.key === 'Enter') insp.pin({ kind: c === cvLoss ? 'loss' : 'grad', id: c === cvLoss ? 'loss' : 'grad' }); }); });

    /* ---------- Inspector ---------- */
    const sw = c => `<span class="nn-sw" style="--c:${c}"></span>`;
    function actTex(z) {
      const zs = T.n(z);
      return { relu: `\\max(0,\\,${zs})`, leaky: `\\max(0.01\\cdot${zs},\\,${zs})`, tanh: `\\tanh(${zs})`, sigmoid: `\\sigma(${zs})`, linear: zs }[st.act];
    }
    const lossTex = (yh, y, loss) => (st.task === 'cls'
      ? `L=-\\big[y\\log\\hat y+(1-y)\\log(1-\\hat y)\\big]=-\\log(${T.n(y ? yh : 1 - yh)})=${T.n(loss)}`
      : `L=\\tfrac12(\\hat y-y)^2=\\tfrac12(${T.n(yh)}-(${T.n(y)}))^2=${T.n(loss)}`);
    const probeLabel = () => (probe.i >= 0 ? `point #${probe.i} at (${F(probe.x[0], 2)}, ${F(probe.x[1], 2)})${D.isTest[probe.i] ? ', a test point' : ''}` : `the place (${F(probe.x[0], 2)}, ${F(probe.x[1], 2)})`);
    // a large heat map of one unit for the Inspector's mini canvas
    function miniMap(l, j) {
      return (ctx, w, h) => {
        const C = PG.col(), K = kit(C), n = 60, sz = Math.min(w - 90, h - 8), x0 = 8, y0 = (h - sz) / 2, cp = A.compile(TR.net, feats());
        const vals = new Float64Array(n * n); let mx = 0;
        for (let b = 0; b < n; b++) for (let a = 0; a < n; a++) { cp.run([-1 + 2 * (a + 0.5) / n, 1 - 2 * (b + 0.5) / n]); const v = cp.acts[l][j]; vals[b * n + a] = v; mx = Math.max(mx, Math.abs(v)); }
        const isOut = l === TR.net.sizes.length - 1 && st.task === 'cls';
        const off = document.createElement('canvas'); off.width = n; off.height = n; const oc = off.getContext('2d'), img = oc.createImageData(n, n);
        for (let k = 0; k < n * n; k++) { const c = divCol(isOut ? 2 * vals[k] - 1 : mx > 1e-12 ? vals[k] / mx : 0, K); img.data[4 * k] = c[0]; img.data[4 * k + 1] = c[1]; img.data[4 * k + 2] = c[2]; img.data[4 * k + 3] = 255; }
        oc.putImageData(img, 0, 0); ctx.imageSmoothingEnabled = true; ctx.drawImage(off, x0, y0, sz, sz);
        ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.4; ctx.strokeRect(x0, y0, sz, sz);
        D.X.forEach((x, i) => { if (D.isTest[i]) return; ctx.beginPath(); ctx.arc(x0 + sz * (x[0] + 1) / 2, y0 + sz * (1 - x[1]) / 2, 1.6, 0, 7); ctx.fillStyle = PG.rgba(C.ink, 0.45); ctx.fill(); });
        ctx.beginPath(); ctx.arc(x0 + sz * (probe.x[0] + 1) / 2, y0 + sz * (1 - probe.x[1]) / 2, 5, 0, 7); ctx.strokeStyle = C.purple; ctx.lineWidth = 2; ctx.stroke();
        const tx = x0 + sz + 10;
        PG.text(ctx, 'scale', tx, y0 + 8, { C, size: 10, color: C.ink2 });
        PG.text(ctx, isOut ? 'p = 1' : '+' + F(mx, 2), tx, y0 + 24, { C, size: 10.5, bold: true, color: C.orange, mono: true });
        PG.text(ctx, isOut ? 'p = ½' : '0', tx, y0 + 40, { C, size: 10.5, bold: true, color: C.ink2, mono: true });
        PG.text(ctx, isOut ? 'p = 0' : '−' + F(mx, 2), tx, y0 + 56, { C, size: 10.5, bold: true, color: C.blue, mono: true });
        PG.text(ctx, 'dots: training', tx, y0 + sz - 22, { C, size: 9.5, color: C.ink2 });
        PG.text(ctx, 'ring: pinned', tx, y0 + sz - 8, { C, size: 9.5, color: C.purple });
      };
    }
    function explainNeuron(l, j) {
      const net = TR.net, Lx = net.sizes.length - 1;
      if (l > Lx || j >= net.sizes[l]) return null;
      const C = PG.col(), c = A.forward(net, A.features(probe.x, feats())), dead = neuronMaps().max[l][j] < 1e-12;
      if (l === 0) {
        const ft = A.FEAT[feats()[j]], outs = net.W[1].map((r, k) => [`→ ${uname(1, k)}`, `w = ${F(r[j], 3)}`]);
        return { kicker: 'Input feature', color: C.blue, title: `${ft.label}: one input of the network`, body: `<p>An input neuron passes one feature of the point straight on. The network only sees the plane through the features you switch on: with \\(x_1\\) and \\(x_2\\) alone, every curve must be built by the hidden layers; a feature like \\(x_1^2\\) or \\(x_1x_2\\) hands it a curve for free.</p><p>The picture is the feature over the plane (orange positive, blue negative). Its weights to the next layer are listed below.</p>`,
          tex: `a^{(0)}_{${j + 1}}=${ft.tex}=${T.n(c.a[0][j])}\\quad\\text{at the pinned point}`, rows: outs.slice(0, 8), mini: miniMap(0, j) };
      }
      const nt = A.neuronTerms(net, c, l, j), sum = nt.z - nt.b, isOut = l === Lx;
      const terms = nt.terms.map(t => `(${T.n(t.w, 2)})(${T.n(t.a, 2)})`), exp = terms.length <= 3 ? terms.join('+') : terms.slice(0, 3).join('+') + '+\\dots';
      const G2 = TR.last, dz = G2 ? G2.deltaAbs[l][j] : null;
      const tex = [`z=\\sum_i w_i\\,a^{(${l - 1})}_i+b=${exp}+(${T.n(nt.b, 2)})`, `z=${T.n(sum)}+(${T.n(nt.b)})=${T.n(nt.z)}`];
      let body;
      if (isOut) {
        tex.push(st.task === 'cls' ? `\\hat y=\\sigma(z)=\\frac{1}{1+e^{${T.n(-nt.z)}}}=${T.n(nt.a)}` : `\\hat y=z=${T.n(nt.a)}`);
        const y = probeY();
        if (y != null) tex.push(lossTex(nt.a, y, A.lossZ(net, nt.z, y)));
        body = `<p>The output neuron adds up the last hidden layer${Lx === 1 ? ' (here: the features themselves, so the network is ' + (st.task === 'cls' ? 'logistic regression)' : 'linear regression)') : ''}, weight by weight, plus a bias. ${st.task === 'cls' ? 'The sigmoid σ turns the score z into the probability of class B (orange).' : 'For regression the output is z itself.'}</p><p>Numbers are for ${probeLabel()}; click the map to move it.</p>`;
      } else {
        tex.push(`a=f(z)=${actTex(nt.z)}=${T.n(nt.a)}`);
        body = `<p>This hidden neuron adds up the outputs of the layer before, each times its weight, plus its bias, and applies ${A.ACTS[st.act].name}. Its picture is its activation over the whole plane: the shape this neuron has learned to detect, which the next layer combines.</p>`
          + (dead ? `<p class="nn-warn">This neuron is dead: it outputs ${st.act === 'relu' ? 0 : 'the same value'} everywhere on the plane, so no gradient reaches its incoming weights.</p>` : '')
          + `<p>Numbers are for ${probeLabel()}.</p>`;
      }
      const rows = [['input × weight', 'a · w = term']].concat(nt.terms.map(t => [uname(l - 1, t.i), `${F(t.a, 2)} · ${F(t.w, 2)} = ${F(t.prod, 3)}`]));
      rows.push(['bias b', F(nt.b, 3)]);
      rows.push(['mean |∂L/∂z| last batch', dz == null ? 'no step yet' : F(dz, 4)]);
      if (G2) rows.push(['∂L/∂b last batch', F(G2.gb[l][j], 4)]);
      return { kicker: isOut ? 'Output neuron' : `Hidden layer ${l}, neuron ${j + 1}`, color: isOut ? C.orange : C.purple, title: isOut ? (st.task === 'cls' ? `p(B) = ${F(nt.a, 3)} here` : `ŷ = ${F(nt.a, 3)} here`) : `${uname(l, j)} = ${F(nt.a, 3)} here`, body, tex, rows, mini: miniMap(l, j),
        foot: 'mean |∂L/∂z| is how strongly the loss reacts to this neuron, averaged over the last batch. Near 0 in every neuron of a layer: that layer is barely learning.' };
    }
    function explainEdge(l, j, i) {
      const net = TR.net, Lx = net.sizes.length - 1;
      if (l > Lx || j >= net.sizes[l] || i >= net.sizes[l - 1]) return null;
      const C = PG.col(), e = A.edgeInfo(TR, l, j, i), y = probeY();
      const from = uname(l - 1, i), to = uname(l, j), title = `${from} → ${to}: w = ${F(e.w, 4)}`;
      const tex = [];
      let body = `<p>This connection multiplies ${from}'s output by its weight and adds it to ${to}'s sum. Its gradient says how the loss would change if the weight grew a little; the optimizer moves the weight against it.</p>`;
      if (y != null) {
        const P2 = bpData(), dj = P2.deltas[l][j], ai = P2.cache.a[l - 1][i];
        tex.push(`\\text{this example: }\\frac{\\partial L}{\\partial w}=\\delta_{${to === 'ŷ' ? '\\hat y' : j + 1}}\\,a_{${i + 1}}=(${T.n(dj)})(${T.n(ai)})=${T.n(dj * ai)}`);
      }
      const rows = [];
      if (!e.ready) {
        body += '<p>Press <b>Step</b> or <b>Play</b>: the batch gradient and the optimizer update appear after the first training step.</p>';
      } else {
        tex.push(`\\frac{\\partial J}{\\partial w}=\\underbrace{\\tfrac1B\\textstyle\\sum_b \\delta_j a_i}_{\\text{batch mean}}+\\lambda w=${T.n(e.gData)}+${T.n(e.l2part)}=${T.n(e.g)}`);
        if (e.kind === 'sgd') tex.push(`\\Delta w=-\\eta\\,g=-(${T.n(e.lr)})(${T.n(e.g)})=${T.n(e.dw)}`);
        if (e.kind === 'momentum') tex.push(`u=\\mu u_{\\text{prev}}+g=${T.n(e.mu, 1)}(${T.n(e.uPrev)})+(${T.n(e.g)})=${T.n(e.u)}`, `\\Delta w=-\\eta\\,u=-(${T.n(e.lr)})(${T.n(e.u)})=${T.n(e.dw)}`);
        if (e.kind === 'adam') tex.push(
          `m=\\beta_1 m_{\\text{prev}}+(1-\\beta_1)g=0.9(${T.n(e.mPrev)})+0.1(${T.n(e.g)})=${T.n(e.m)}`,
          `v=\\beta_2 v_{\\text{prev}}+(1-\\beta_2)g^2=0.999(${T.n(e.vPrev)})+0.001(${T.n(e.g)})^2=${T.n(e.v)}`,
          `\\hat m=\\frac{m}{1-\\beta_1^{${e.t}}}=${T.n(e.mhat)},\\quad \\hat v=\\frac{v}{1-\\beta_2^{${e.t}}}=${T.n(e.vhat)}`,
          `\\Delta w=-\\eta\\frac{\\hat m}{\\sqrt{\\hat v}+\\epsilon}=-(${T.n(e.lr)})\\frac{${T.n(e.mhat)}}{${T.n(Math.sqrt(e.vhat))}+10^{-8}}=${T.n(e.dw)}`);
        rows.push(['weight before the step', F(e.wBefore, 5)], ['change Δw', F(e.dw, 5)], ['weight now', F(e.w, 5)], ['optimizer step t', String(e.t)], ['learning rate η', String(e.lr)]);
        if (e.l2) rows.push(['L2 penalty λ', String(e.l2)]);
        if (e.kind === 'adam') body += '<p>Adam divides by the square root of a running average of g², so every weight moves by about η per step whatever the size of its gradient. That is why Adam copes with layers whose gradients are tiny.</p>';
        if (e.kind === 'momentum') body += '<p>Momentum keeps a running sum u of past gradients (decaying by μ = 0.9), so steps grow along directions that stay the same and cancel where the gradient flips sign.</p>';
      }
      return { kicker: `Connection, weight layer ${l}`, color: e.w >= 0 ? C.orange : C.blue, title, body, tex, rows,
        mini: wHist.length > 1 ? (ctx, w, h) => {
          const lo = Math.min(...wHist), hi = Math.max(...wHist), r = hi - lo || 1, X = k => 10 + (w - 20) * k / (wHist.length - 1), Y = v => h - 16 - (h - 34) * (v - lo) / r;
          ctx.beginPath(); wHist.forEach((v, k) => (k ? ctx.lineTo(X(k), Y(v)) : ctx.moveTo(X(k), Y(v)))); ctx.strokeStyle = C.purple; ctx.lineWidth = 2; ctx.stroke();
          PG.text(ctx, `w over the last ${wHist.length} steps (${F(lo, 3)} to ${F(hi, 3)})`, 10, 9, { C, size: 10.5, color: C.ink2 });
        } : null,
        foot: wHist.length > 1 ? '' : 'Keep this connection pinned while training to plot its weight over time.' };
    }
    function explainPoint(sel) {
      const C = PG.col(), net = TR.net, Lx = net.sizes.length - 1, c = A.forward(net, A.features(sel.x, feats())), yh = c.a[Lx][0];
      const y = sel.i >= 0 ? D.y[sel.i] : null, tex = [];
      tex.push(st.task === 'cls' ? `\\hat y=\\sigma(z^{(${Lx})})=\\sigma(${T.n(c.z[Lx][0])})=${T.n(yh)}` : `\\hat y=z^{(${Lx})}=${T.n(yh)}`);
      if (y != null) tex.push(lossTex(yh, y, A.lossZ(net, c.z[Lx][0], y)));
      const rows = c.a.map((a, l) => [l === 0 ? 'features a⁰' : l === Lx ? 'output' : `hidden a${SUP(l)}`, a.map(v => F(v, 2)).join('  ')]);
      const pred = yh > 0.5 ? 1 : 0;
      const title = st.task === 'cls' ? (y == null ? `Predicts ${pred ? 'B (orange)' : 'A (blue)'}, p(B) = ${F(yh, 3)}` : pred === y ? `Correct: class ${y ? 'B' : 'A'}, p(B) = ${F(yh, 3)}` : `Wrong: true ${y ? 'B' : 'A'}, p(B) = ${F(yh, 3)}`) : `ŷ = ${F(yh, 3)}${y != null ? `, target ${F(y, 3)}` : ''}`;
      return { kicker: sel.i >= 0 ? `Point #${sel.i}${D.isTest[sel.i] ? ' (test)' : ' (training)'}` : `Place (${F(sel.x[0], 2)}, ${F(sel.x[1], 2)})`, color: C.purple, title,
        body: '<p>The forward pass for this point: each layer turns the activations of the layer before into new ones. The bars show every activation, layer by layer (orange positive, blue negative, each layer on its own scale).</p>' + (mixOn() ? '<p>This is ◆: the panel shows the same numbers as a block diagram. Click or drag on the plane to move it.</p>' : sel === insp.pinned || (probe && sel.x[0] === probe.x[0] && sel.x[1] === probe.x[1]) ? '<p>This is the pinned point: the diagram shows its values under every neuron, and <b>Step through</b> walks backpropagation for it.</p>' : '<p>Click to pin it.</p>'),
        tex, rows,
        mini: (ctx, w, h) => {
          const nc = c.a.length, cw = (w - 16) / nc, mid = (h - 14) / 2 + 4;
          ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(6, mid); ctx.lineTo(w - 6, mid); ctx.stroke();
          c.a.forEach((a, l) => {
            const mx = Math.max(1e-9, ...a.map(Math.abs)), bw = Math.min(12, (cw - 10) / a.length);
            a.forEach((v, k) => { const hh = (mid - 12) * v / mx, x = 8 + l * cw + 4 + k * bw; ctx.fillStyle = v >= 0 ? C.orange : C.blue; ctx.fillRect(x, v >= 0 ? mid - hh : mid, Math.max(1, bw - 2), Math.abs(hh)); });
            PG.text(ctx, l === 0 ? 'in' : l === Lx ? 'out' : 'h' + SUP(l), 8 + l * cw + 4, h - 6, { C, size: 10, color: C.ink2, bold: true });
          });
        } };
    }
    function explainBp(id) {
      const C = PG.col(), P2 = bpData(), list = P2.list, ph = list[Math.min(id, list.length - 1)], Lx = TR.net.sizes.length - 1, y = probeY();
      const names = list.map(q => STEPNAME(q, Lx)), story = st.mx === 'story';
      if (story) names.push('One gradient step');   // Storyteller ends with the update the gradients call for
      const steps = names.map((nm, k) => (k === id ? `<span class="nn-cur">${nm}</span>` : nm));
      if (story && id >= list.length) return explainUpdate(steps, names.length);
      const R = v => T.row(v, 3);
      let title = names[id], body = '', tex = [];
      if (ph.type === 'input') { body = `<p>Backpropagation for ${probeLabel()}, target y = ${F(y, 3)}. Dropout is off here (evaluation pass). First the features of the point enter the network.</p>`; tex = [`a^{(0)}=${R(ph.a)}`]; }
      if (ph.type === 'fwd') {
        body = `<p>Layer ${ph.l} multiplies the activations of layer ${ph.l - 1} by its weight matrix \\(W^{(${ph.l})}\\), adds the biases, then applies ${ph.l === Lx ? (st.task === 'cls' ? 'the sigmoid' : 'nothing (the output is linear)') : A.ACTS[st.act].name}. The values appear under the neurons.</p>`;
        tex = [`z^{(${ph.l})}=W^{(${ph.l})}a^{(${ph.l - 1})}+b^{(${ph.l})}=${R(ph.z)}`, `a^{(${ph.l})}=${ph.l === Lx ? (st.task === 'cls' ? '\\sigma' : '') : 'f'}(z^{(${ph.l})})=${R(ph.a)}`];
      }
      if (ph.type === 'loss') {
        body = `<p>The loss compares the output with the target. Backpropagation starts from \\(\\delta=\\partial L/\\partial z\\) at the output. ${st.task === 'cls' ? 'With a sigmoid output and cross-entropy loss, the derivative simplifies to ŷ − y: the two cancel neatly.' : 'With a linear output and ½ squared error, the derivative is ŷ − y.'}</p>`;
        tex = [lossTex(ph.yhat, ph.y, ph.loss), `\\delta^{(${Lx})}=\\frac{\\partial L}{\\partial z^{(${Lx})}}=\\hat y-y=${T.n(ph.yhat)}-${T.n(ph.y)}=${T.n(ph.delta[0])}`];
      }
      if (ph.type === 'bwd') {
        body = `<p>The chain rule sends the error back one layer: each neuron of layer ${ph.l} collects the δ of the layer above through the same weights (transposed), then multiplies by the slope of its activation at its own z. A slope near 0 (a saturated tanh or sigmoid, an inactive ReLU) stops the signal: that is how gradients vanish.</p>`;
        tex = [`\\delta^{(${ph.l})}=\\big(W^{(${ph.l + 1})\\top}\\delta^{(${ph.l + 1})}\\big)\\odot f'(z^{(${ph.l})})`, `=${R(ph.back)}\\odot${R(ph.fp)}`, `=${R(ph.delta)}`];
      }
      if (ph.type === 'grad') {
        const g1 = ph.grads[Lx];
        body = `<p>Every weight's gradient is the δ of the neuron it feeds times the activation it carries: \\(\\partial L/\\partial w_{ji}=\\delta_j a_i\\). The diagram now draws each connection with width ∝ |∂L/∂w| for this example. Training averages these over a batch, adds λw, and hands them to the optimizer.</p>`;
        tex = [`\\frac{\\partial L}{\\partial W^{(l)}}=\\delta^{(l)}\\,a^{(l-1)\\top}`, `\\frac{\\partial L}{\\partial W^{(${Lx})}}=${R(g1[0])}`];
        if (Lx > 1 && ph.grads[1].length <= 4 && ph.grads[1][0].length <= 4) tex.push(`\\frac{\\partial L}{\\partial W^{(1)}}=${T.mat(ph.grads[1], 3)}`);
      }
      if (story) body = body.replace('The values appear under the neurons.', 'The values appear in the boxes of the diagram.');
      return { kicker: `Backpropagation · step ${id + 1} of ${names.length}`, color: ph.type === 'bwd' || ph.type === 'loss' ? C.rose : C.purple, title, body, tex, steps,
        foot: story ? 'Play, ‹ Step and Step › in the panel walk the steps. Click the plane to start again from another training point.' : 'Next ▶ and ◀ Back walk the steps. Click another training point on the map to start again from it.' };
    }
    // Storyteller's last step: one plain gradient step on ◆ alone, on a copy of the network
    function explainUpdate(steps, n) {
      const C = PG.col(), cls = st.task === 'cls', u = A.sgdOne(TR.net, A.features(probe.x, feats()), probeY(), st.lr), down = u.after.loss < u.before.loss;
      return { kicker: `Backpropagation · step ${n} of ${n}`, color: C.green, title: 'One gradient step on this example',
        body: `<p>Every weight moves against its gradient, \\(w\\leftarrow w-\\eta\\,\\delta_j a_i\\), and every bias by \\(-\\eta\\,\\delta_j\\), with your learning rate η = ${st.lr}. This is plain gradient descent on ◆ alone (no batch, no momentum or Adam, no penalty), done on a copy: the network you train does not change. The plane shows the copy's map.</p>`
          + `<p>${down ? `The loss at ◆ went down: the output moved toward the ${cls ? 'true class' : 'target'}.` : 'The loss at ◆ went up: the step overshot (η is too large for this network).'} ${Math.abs(u.after.yhat - u.before.yhat) < 1e-3 ? 'The change is tiny: one example and a small η move the weights only a little. Training repeats this thousands of times.' : ''}</p>`,
        tex: [`${cls ? 'p(B)' : '\\hat y'}:\\ ${T.n(u.before.yhat)}\\ \\to\\ ${T.n(u.after.yhat)}`, `L:\\ ${T.n(u.before.loss)}\\ \\to\\ ${T.n(u.after.loss)}`],
        rows: [['learning rate η', String(st.lr)], ['largest change of a weight or bias', F(u.maxStep, 5)], [cls ? 'p(B) before → after' : 'ŷ before → after', `${F(u.before.yhat, 4)} → ${F(u.after.yhat, 4)}`], ['loss before → after', `${F(u.before.loss, 4)} → ${F(u.after.loss, 4)}`]],
        steps, foot: 'Raise η in the Optimizer group and replay: a larger step moves the output further, until it overshoots.' };
    }
    // the output sum in the explain modes: the bias or one part w·a
    function explainPart(id) {
      const C = PG.col(), cls = st.task === 'cls', Lx = TR.net.sizes.length - 1, o = A.anatomy(TR.net, A.features(probe.x, feats())).out;
      const sumTex = `z^{(${Lx})}=b+\\sum_j w_j a_j=${T.n(o.b)}${o.parts.slice(0, 4).map(q => (q.c < 0 ? '' : '+') + T.n(q.c)).join('')}${o.parts.length > 4 ? '+\\dots' : ''}=${T.n(o.z)}`;
      if (id === 'cb') return { kicker: 'The output sum · the bias', color: C.slate, title: `b = ${F(o.b, 3)}`,
        body: `<p>The bias is where the output sum starts before any ${Lx > 1 ? 'hidden unit' : 'feature'} speaks: the score of a place where every ${Lx > 1 ? `unit of hidden layer ${Lx - 1}` : 'feature'} outputs 0. Training moves it like a weight.</p>`, tex: sumTex, rows: [['share of all |parts|', pct(o.bShare)]] };
      const j = +id.slice(1), p = o.parts.find(q => q.j === j);
      if (!p) return null;
      const from = uname(Lx - 1, j);
      return { kicker: 'The output sum · one part', color: p.c >= 0 ? C.orange : C.blue, title: `${from} adds ${p.c >= 0 ? '+' : '−'}${F(Math.abs(p.c), 3)}`,
        body: `<p>The output neuron multiplies what ${from} outputs at ◆ by the weight of their connection, and adds the result to its sum. ${cls ? 'A positive part pushes toward class B (orange), a negative one toward class A (blue).' : 'A positive part raises ŷ, a negative one lowers it.'}${Lx === 1 ? ' With no hidden layer the parts come straight from the input features.' : ''}</p><p>The picture is ${from} over the whole plane: where it is large, this part is large.</p>`,
        tex: [`w_{${j + 1}}\\,a_{${j + 1}}=(${T.n(p.w)})(${T.n(p.a)})=${T.n(p.c)}`, sumTex],
        rows: [['a at ◆', F(p.a, 3)], ['weight w', F(p.w, 3)], ['part w · a', F(p.c, 3)], ['share of all |parts|', pct(p.share)]], mini: miniMap(Lx - 1, j) };
    }
    function explainBox(id) {
      const Lx = TR.net.sizes.length - 1, m = /^n(\d+)-(\d+)$/.exec(id);
      if (m) return explainNeuron(+m[1], +m[2]);
      if (id === 'cz') return explainNeuron(Lx, 0);
      if (id === 'pred' || id === 'loss') return explainPoint({ kind: 'pt', id: 'q', x: probe.x, i: probe.i });
      if (id === 'cb' || /^c\d+$/.test(id)) return explainPart(id);
      return null;
    }
    // a mode with no box chosen: the forward pass at ◆ (or, in Guess first, nothing before the guess)
    function mixIdle() {
      const C = PG.col();
      if (TR.diverged) return null;
      if (hidden()) return { kicker: 'Guess first', color: C.blue, title: 'Make your guess', body: '<p>The Inspector opens after you guess. Train the network with Play if you like (the map stays hidden), move ◆, then choose an answer in the panel.</p><p>The hardest places are near the boundary and far from the data, where the network has seen nothing.</p>' };
      if (st.mx === 'story' && st.bp == null) return { kicker: 'Storyteller', color: C.purple, title: 'Backpropagation, one example', body: `<p>Press <b>Replay</b> in the panel. The network first runs forward at ◆ (${probeLabel()}), layer by layer. Then the loss compares its output with the true answer, the error δ travels back through the same weights, every weight gets its gradient δ·a, and one gradient step moves them all.</p><p>Training does exactly this for every example of a batch, averages the gradients and lets the optimizer take the step.</p>`, foot: 'Click a box in the diagram to see its math at any time.' + extAbout() };
      const c = explainPoint({ kind: 'pt', id: 'q', x: probe.x, i: probe.i });
      c.foot = 'Click any box in the diagram (or any bar of the sum) to see its math. Showing the forward pass at ◆.' + (EXT ? ' ' + tableFoot(probe.x, probe.i) : '') + extAbout();
      return c;
    }
    const tick = (ax, v) => { const t = +PGA.data.unscale(ax, v).toPrecision(4); return String(t); };
    function tableFoot(x, i) {
      if (!EXT) return '';
      const ax = EXT.built.axes;
      return `<b>In the table${i >= 0 && EXT.built.rows ? `, data row ${EXT.built.rows[i] + 1}` : ''}:</b> ${esc(ax[0].name)} = ${tick(ax[0], x[0])}, ${esc(ax[1].name)} = ${tick(ax[1], x[1])}. The math uses the rescaled x₁, x₂.`;
    }
    function extAbout() {
      if (!EXT) return '';
      const b = EXT.built, ax = b.axes, s = SAMPLES.find(x => x.id === EXT.meta.sample);
      let h = `<p><b>Your data.</b> ${esc(EXT.meta.name)}: x₁ is ${esc(ax[0].name)} and x₂ is ${esc(ax[1].name)}, each rescaled so the points fit the plane. Class A is ${esc(b.classes[0])}, class B is ${esc(b.classes[1])}.</p>`;
      if (b.pca) h += '<p>PC1 and PC2 are the first two principal components: the two directions along which the standardized columns vary most.</p>';
      if (b.notes && b.notes.length) h += `<p>${b.notes.map(esc).join(' ')}</p>`;
      if (s) h += `<p class="nn-cite">${s.cite}</p>`;
      return h;
    }
    function explainGrad() {
      const C = PG.col(), Lx = TR.net.sizes.length - 1, la = TR.last ? TR.last.layerAbs : null;
      const body = '<p>Each bar is the mean size of the gradient over all weights of one layer, for the last batch, on a log scale. Backpropagation multiplies by a weight matrix and an activation slope at every layer on the way down, so the bars of the early layers (left) shrink when those factors are small (vanishing gradients) and grow when they are large (exploding gradients).</p>';
      if (!la) return { kicker: 'Gradient health', color: C.teal, title: 'No training step yet', body: body + '<p>Press Step or Play.</p>' };
      const rows = [['layer', 'mean |∂L/∂W|']];
      for (let l = 1; l <= Lx; l++) rows.push([`W${SUP(l)} (${l === 1 ? 'input' : 'hidden ' + (l - 1)} → ${l === Lx ? 'output' : 'hidden ' + l})`, la[l] > 0 ? la[l].toExponential(2) : '0']);
      const ratio = la[1] > 0 && la[Lx] > 0 ? la[1] / la[Lx] : NaN;
      let verdict = 'Healthy: every layer gets a gradient of a similar size.';
      if (!(la[1] > 0)) verdict = 'The first layer gets no gradient at all. With zero initialization every neuron of a layer is identical and the signal is exactly 0: nothing breaks the symmetry.';
      else if (ratio < 1e-2) verdict = `Vanishing: the first layer's gradient is ${F(1 / ratio, 0)} times smaller than the last layer's. The early layers barely learn.`;
      else if (ratio > 1e2) verdict = `Exploding: the first layer's gradient is ${F(ratio, 0)} times larger than the last layer's.`;
      if (Lx > 1) rows.push(['first ÷ last', isFinite(ratio) ? ratio.toExponential(2) : '–']);
      return { kicker: 'Gradient health', color: C.teal, title: verdict.split(':')[0], body: body + `<p><b>${verdict}</b></p>`, tex: `\\delta^{(l)}=\\big(W^{(l+1)\\top}\\delta^{(l+1)}\\big)\\odot f'(z^{(l)}),\\qquad \\frac{\\partial L}{\\partial W^{(l)}}=\\delta^{(l)}a^{(l-1)\\top}`, rows,
        foot: 'Try: 4 layers of 8 sigmoid neurons with small random weights (vanishing), then ReLU with He initialization. The gradient shown is the data part, without the L2 term.' };
    }
    function explainLoss() {
      const C = PG.col(), H = TR.hist, last = H[H.length - 1] || {};
      let best = null; H.forEach(h => { if (isFinite(h.test) && (!best || h.test < best.test)) best = h; });
      const pen = 0.5 * st.l2 * A.l2Sum(TR.net);
      const rows = [['epoch', String(TR.epoch)], ['training loss', F(last.train, 4)], ['test loss', F(last.test, 4)]];
      if (best) rows.push(['lowest test loss', `${F(best.test, 4)} at epoch ${best.epoch}`]);
      rows.push(['L2 penalty (λ/2)Σw²', st.l2 ? F(pen, 4) : 'off']);
      const gap = isFinite(last.test) && isFinite(last.train) ? last.test - last.train : NaN;
      return { kicker: 'Loss curves', color: C.teal, title: isFinite(gap) ? (best && last.test > best.test * 1.15 && TR.epoch > best.epoch + 5 ? 'The test loss is rising: overfitting' : `Test − train = ${F(gap, 3)}`) : 'Training loss',
        body: `<p>The solid line is the average loss on the training points, the dashed line on the held-out test points, after each epoch (one pass over the training set). Training pushes the solid line down. When the dashed line turns up while the solid one keeps falling, the network is memorizing the training points: try fewer neurons, the L2 penalty or dropout.</p>`,
        tex: st.task === 'cls' ? 'J=\\frac1n\\sum_i -\\big[y_i\\log\\hat y_i+(1-y_i)\\log(1-\\hat y_i)\\big]+\\frac{\\lambda}{2}\\sum w^2' : 'J=\\frac1n\\sum_i \\tfrac12(\\hat y_i-y_i)^2+\\frac{\\lambda}{2}\\sum w^2', rows,
        foot: 'The curves show the data loss only; the penalty is listed separately.' };
    }
    const insp = PG.inspector(L.insp, {
      idle: () => {
        if (!TR) return { title: 'Starting…' };
        if (mixOn()) { const c = mixIdle(); if (c) return c; }
        const C = PG.col(), net = TR.net, Lx = net.sizes.length - 1;
        return { kicker: 'Neural network lab', color: C.purple, title: `A ${net.sizes.join('–')} multilayer perceptron`,
          body: `<p>A multilayer perceptron (MLP) passes the input features through ${Lx - 1 === 0 ? 'no hidden layer (so it is ' + (st.task === 'cls' ? 'logistic' : 'linear') + ' regression)' : Lx - 1 + ' hidden layer' + (Lx > 2 ? 's' : '')}. Each neuron computes a weighted sum and applies an activation; each small picture shows what one neuron computes over the whole plane. Training repeats: take a batch, run it forward, send the error backward (backpropagation), update every weight with ${{ sgd: 'stochastic gradient descent (SGD)', momentum: 'stochastic gradient descent (SGD) with momentum', adam: 'Adam (adaptive moment estimation)' }[st.opt]}.</p>`,
          tex: ['z^{(l)}=W^{(l)}a^{(l-1)}+b^{(l)},\\quad a^{(l)}=f(z^{(l)})', st.task === 'cls' ? '\\hat y=\\sigma(z^{(L)}),\\quad L=-\\big[y\\log\\hat y+(1-y)\\log(1-\\hat y)\\big]' : '\\hat y=z^{(L)},\\quad L=\\tfrac12(\\hat y-y)^2', 'w\\leftarrow w-\\eta\\,\\frac{\\partial J}{\\partial w}\\quad(\\text{SGD; momentum and Adam reshape this step})'],
          rows: [['parameters', String(A.paramCount(net.sizes))], ['activation', `${A.ACTS[st.act].name}: \\(${A.ACTS[st.act].tex}\\)`], ['initialization', `${A.INITS[st.init].name}: \\(${A.INITS[st.init].tex}\\)`], ['optimizer', `${A.OPTS[st.opt]}, η = ${st.lr}`], ['batch', st.batch === 'all' ? 'all (full batch)' : String(st.batch)], ['L2 λ · dropout p', `${st.l2 || 'off'} · ${st.drop || 'off'}`]],
          foot: 'Click a neuron, a connection, a point on the map, the loss chart or the gradient bars. ReLU = rectified linear unit.' + extAbout() };
      },
      explain: sel => {
        if (!TR) return null;
        if (mixOn() && !TR.diverged) {
          if (hidden() || (sel.kind !== 'box' && sel.kind !== 'bp')) return mixIdle();   // nothing before the guess; a hover or pin left over from Classic
          if (sel.kind === 'box') return explainBox(sel.id) || mixIdle();
        }
        if (TR.diverged && sel.kind !== 'loss') {
          const ok = TR.hist.filter(h => isFinite(h.train)), lastOk = ok[ok.length - 1];
          return { kicker: 'Training diverged', color: PG.col().warn, title: 'The weights blew up', body: `<p>A step of size η·g overshot so far that the loss grew, the next gradient was larger still, and within a few steps the weights became infinite (the computer's "not a number"). With learning rate η = ${st.lr} the steps were too long for this network.</p><p>Lower η (or switch to Adam, whose steps stay near η in size) and press <b>Reset</b>.</p>`,
            rows: [['steps taken', String(TR.iter)], ['last finite training loss', lastOk ? `${F(lastOk.train, 4)} (epoch ${lastOk.epoch})` : '–']] };
        }
        if (sel.kind === 'neuron') return explainNeuron(sel.l, sel.j);
        if (sel.kind === 'edge') return explainEdge(sel.l, sel.j, sel.i);
        if (sel.kind === 'pt') return explainPoint(sel);
        if (sel.kind === 'bp') return st.bp == null ? null : explainBp(sel.id);
        if (sel.kind === 'grad') return explainGrad();
        if (sel.kind === 'loss') return explainLoss();
        return null;
      },
      onPin: sel => {
        const k = sel && sel.kind === 'edge' ? sel.id : '';
        if (k !== wHistKey) { wHistKey = k; wHist = sel && sel.kind === 'edge' && TR ? [TR.net.W[sel.l][sel.j][sel.i]] : []; }
        if (st.mx === 'classic' && st.bp != null && (!sel || sel.kind !== 'bp')) bpOff();   // Storyteller keeps its step while a box is open
        if (TR) drawPics();
      }
    });

    /* ---------- start ---------- */
    buildMet2(); syncArch(); layoutMode(); newData();
    if (st.mx === 'story') { snapProbe(); drawAll(); }
    L.stage.style.position = 'relative';
    const offDrop = hasData() ? PG.data.dropTarget(L.stage, f => { if (st.task === 'cls') openData(f); }) : () => {};
    const offR = PG.onResize(L.stage, () => { sideBySide(); mapCache.key = ''; drawAll(); }), offT = PG.onTheme(() => { cache.key = ''; mapCache.key = ''; drawAll(); });
    api.about(`<h2>How to use this lab</h2>
<p>A multilayer perceptron (MLP) is a stack of layers of neurons; each neuron adds up its inputs times weights and applies an activation function. This lab trains one in your browser and lets you open every part of it.</p>
<ul><li><b>Train.</b> Press Play to train the network live, several minibatch steps per frame; Step takes one step; Reset starts again from the same random weights. The map shows the output over the plane: filled points are for training, hollow points are held out to test it.</li>
<li><b>Build.</b> Click − and + above a hidden layer to change its width, "+ layer" and "− layer" to change the depth (0 to 6 hidden layers). Switch input features, the activation (ReLU, short for rectified linear unit; leaky ReLU; tanh; sigmoid; linear), the initialization and the optimizer (SGD, short for stochastic gradient descent; SGD with momentum; Adam, short for adaptive moment estimation) in the panel on the left. Changes to the network re-initialize it; changes to the optimizer settings take effect on the next step.</li>
<li><b>Look inside.</b> Every neuron is a small heat map of its activation over the plane (orange positive, blue negative). Click a neuron for its weighted sum with numbers, a connection for its gradient and the optimizer's update, a point on the map for its forward pass. The clicked point stays pinned: every number in the diagram is for it.</li>
<li><b>Backpropagation.</b> "Step through" walks one example forward layer by layer, then sends the error δ backward, with every formula filled in. Next ▶ and ◀ Back move through the steps.</li>
<li><b>Gradient health.</b> The bars at the bottom right show how big the gradients are in each layer, on a log scale, so vanishing and exploding gradients are visible at a glance. With reduced motion, Play trains 500 steps at once.</li>
<li><b>Modes.</b> The tabs above the lab pick a mode; "Classic" is the lab described above. The other modes show the plane with a place ◆ (click or drag to move it) and a panel beside it. <i>Detective</i> draws the forward pass at ◆ as a block diagram with every number (each line is weight × activation, what that connection adds to the next sum) and splits the output sum into the parts that add up to it. <i>Storyteller</i> replays backpropagation at a training point: forward layer by layer, the loss, the error δ backward, the gradients, and one gradient step whose effect you see on the plane. <i>Guess first</i> hides the output map: train or not, move ◆, guess the network's answer there, then see why. Click any box or bar for its math in the Inspector; the Train group works in every mode.</li>
<li><b>Your data.</b> For classification, “Your data…” opens a table: choose a .csv file, drop it on the plane, paste it, or start from a real dataset (breast cancer, iris, wine). Pick the class column (two classes, since the network has one sigmoid output) and two number columns, or let principal component analysis (PCA) squeeze many columns into two. The table is read in your browser and never uploaded; “Download CSV” saves the points.</li></ul>
<h2>Things to try</h2>
<ul><li><b>Features against neurons.</b> Exclusive or (XOR) with only \\(x_1, x_2\\) and no hidden layer: a straight boundary cannot separate it, so accuracy stalls near 67%. Add the feature \\(x_1x_2\\): one weight solves it. Remove it again and add one hidden layer of 4 tanh neurons. What does each hidden neuron detect?</li>
<li><b>The spiral.</b> Spirals with \\(x_1, x_2\\), three hidden layers of 8 ReLU neurons, He initialization, Adam with η = 0.01. Then try two layers with sin x₁ and sin x₂ switched on. Which needs fewer epochs?</li>
<li><b>Vanishing gradients.</b> Four hidden layers of 8 sigmoid neurons, small random weights: watch the gradient bars and pin W¹'s card. Now switch to ReLU with He initialization and press Reset. How much bigger is the first layer's gradient?</li>
<li><b>Symmetry.</b> Initialization "Zeros" with tanh: press Play. Why does no hidden neuron ever change, and why do all of them look the same? Then "Large random": why do the tanh neurons look like hard on/off maps?</li>
<li><b>Learning rate.</b> SGD on circles with η = 3, then η = 0.001. With the first the loss jumps up and down; with the second it barely moves. Pin a connection and compare the steps Δw. Then choose Regress, the linear activation and η = 3: the weights blow up within a few steps. Does Adam survive the same η?</li>
<li><b>Overfitting.</b> Spirals with noise 0.4, 100 points, 50% held out, three layers of 8 neurons: the dashed test loss turns up. Press Reset, add L2 λ = 0.003 or dropout 0.3, and compare the final test loss and the lowest one in the loss card.</li>
<li><b>Backpropagation by hand.</b> Pin a misclassified point and press Step through. Which hidden neuron receives the largest δ, and is its connection to the output large?</li>
<li><b>Who decides?</b> Train XOR with one hidden layer of 4 tanh neurons, then open Detective and drag ◆ from one corner to the next. Which hidden unit's part of the output sum flips sign, and which stays small everywhere?</li>
<li><b>One step at a time.</b> In Storyteller, pick a misclassified point and replay up to the gradient step with η = 0.03, then with η = 3. Does the loss at ◆ go down both times?</li></ul>
<p>Everything is computed in your browser from scratch: forward pass, gradients and optimizers are checked against NumPy (finite differences for the gradients, PyTorch's documented formulas for momentum and Adam).</p>`);
    return { destroy() { runner.stop(); stopStory(); offR(); offT(); offDrop(); insp.destroy(); modeBar.destroy(); clearTimeout(refT); clearTimeout(pauseT); clearTimeout(mixT); cancelAnimationFrame(dsoon); cancelAnimationFrame(msoon); } };
  });
})();
