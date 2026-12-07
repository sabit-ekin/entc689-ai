/* Diffusion and generative lab (#play-generative): one 2-D target shape, five ways to generate samples like it.
   Gaussian mixture (EM), kernel density, a GAN and a VAE trained live, and diffusion (DDPM and DDIM) with an exact
   oracle score, a smoothed oracle or a small noise-prediction network trained live. The Inspector explains any
   generated sample, training point, mixture component, latent point, diffusion particle or place on the plane with
   the numbers of the same objects that draw the picture (generative-algo.js). */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.generative, T = PG.tex, F = PG.fmt;
  const BOX = { x0: -2.4, x1: 2.4, y0: -2.4, y1: 2.4 }, ZBOX = { x0: -3, x1: 3, y0: -3, y1: 3 };
  const NG = 300;   // generated samples (and diffusion particles)
  const METHODS = [['gmm', 'Mixture'], ['kde', 'KDE'], ['gan', 'GAN'], ['vae', 'VAE'], ['diff', 'Diffusion']];
  const NAME = { gmm: 'Gaussian mixture (EM)', kde: 'Kernel density estimate', gan: 'Generative adversarial network', vae: 'Variational autoencoder', diff: 'Diffusion model' };
  const TSTEPS = [25, 50, 100, 200, 500, 1000];
  const SCORE = { oracle: 'exact oracle', smooth: 'smoothed oracle', net: 'trained network' };
  const vec = (v, d) => `(${F(v[0], d == null ? 3 : d)}, ${F(v[1], d == null ? 3 : d)})`;
  const tv = (v, d) => T.vec(v, d == null ? 3 : d);
  // the explain modes (tabs above the lab): [key, label, what it shows (also the tab's tooltip)]
  const MIXES = [
    ['classic', 'Classic', 'The lab as it was: five methods, the plane, two linked panels and the Inspector.'],
    ['detective', 'Detective', 'Diffusion: the block diagram of one denoising step for the particle you pick, with the real numbers of the noise schedule, and how the step adds up.'],
    ['story', 'Step by step', 'Diffusion: replay the process one box at a time, then the next step; the diagram and the plane move together.'],
    ['showdown', 'Showdown', 'Diffusion: two runs from the same starting noise (another sampler, step count or score) and where their samples end up apart.'],
    ['guess', 'Guess first', 'Diffusion: guess where a noisy particle will land before the reverse process shows it.']
  ];
  const HINT = {
    detective: 'Click a particle on the plane to follow it. The diagram is one reverse step for it at the current t, with the real numbers; drag the step slider to change t. Click any box or bar for its math.',
    story: 'Replay walks through one step box by box (about one second each), then moves to the next step. The plane draws each piece as its box lights up. Click a particle to follow another one.',
    showdown: 'Both panels start from the same noise and use the same random numbers; only one setting differs. Purple lines join the two endpoints of each pair that ends far apart.',
    guess: 'Four lettered places are marked on the plane. One is where the ringed particle will be at t = 0. Guess, then press Generate to watch it travel.'
  };
  const SAMPLES = [
    { id: 'iris', name: 'Iris flowers', file: 'data/samples/iris.csv', about: '150 flowers: petal length against petal width', spec: { kind: 'points', label: -1, x: 2, y: 3 },
      cite: 'Fisher, R. (1936). Iris. UCI Machine Learning Repository, <a href="https://doi.org/10.24432/C56C76" target="_blank" rel="noopener">doi:10.24432/C56C76</a>, CC BY 4.0; the copy bundled with scikit-learn, column names lightly edited.' },
    { id: 'wine', name: 'Wine cultivars', file: 'data/samples/wine.csv', about: '178 wines, 13 chemical measurements, as two principal components', spec: { kind: 'points', label: -1, x: 'pca' },
      cite: 'Aeberhard, S. and Forina, M. (1992). Wine. UCI Machine Learning Repository, <a href="https://doi.org/10.24432/C5PC7J" target="_blank" rel="noopener">doi:10.24432/C5PC7J</a>, CC BY 4.0; the copy bundled with scikit-learn, column names lightly edited.' },
    { id: 'cancer', name: 'Breast cancer cells', file: 'data/samples/breast-cancer.csv', about: '569 tumors: worst radius against worst concave points', spec: { kind: 'points', label: -1, x: 20, y: 27 },
      cite: 'Wolberg, W., Mangasarian, O., Street, N. and Street, W. (1993). Breast Cancer Wisconsin (Diagnostic). UCI Machine Learning Repository, <a href="https://doi.org/10.24432/C5DW2B" target="_blank" rel="noopener">doi:10.24432/C5DW2B</a>, CC BY 4.0; the copy bundled with scikit-learn, column names lightly edited.' }
  ];
  const TABLE_SCALE = 2;   // a table's points come in the box [-0.9, 0.9]^2; the lab's shapes span about [-1.8, 1.8]^2
  const hasData = () => !!(PG.data && window.PGA && window.PGA.data);
  const isExt = t => t === 'own' || SAMPLES.some(s => s.id === t);
  const GUESS_AT = [['0', 'Pure noise'], ['50', 'Halfway'], ['75', 'Three quarters']];

  if (!document.getElementById('generative-style')) {
    const s = document.createElement('style'); s.id = 'generative-style';
    s.textContent = '.pg-stage.gn-stage{grid-template-columns:minmax(0,1.55fr) minmax(0,1fr);grid-template-rows:minmax(0,1.15fr) minmax(0,1fr)}'
      + '.gn-stage .gn-main{grid-row:1/3}.gn-bar{display:inline-block;height:.6em;background:var(--c);border-radius:2px;vertical-align:middle;margin-right:.3em}'
      + '.gn-sw{display:inline-block;width:.75em;height:.75em;border-radius:50%;background:var(--c);vertical-align:-.05em;margin-right:.25em}'
      + '.gn-warn{color:var(--p-rose);font-weight:700}'
      // the explain modes: two canvases in a row of fixed height, the panel under them grows with its content
      + '.gn-panel{display:none}.pg-stage.gn-stage.gn-mx{grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);grid-template-rows:24em auto;align-content:start}'
      + '.gn-mx .gn-main{grid-row:auto}.gn-mx .gn-chart{display:none}.gn-mx .gn-panel{display:block;grid-column:1/-1}'
      + '.gn-panel .pg-dh{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.gn-hint{margin:0 0 .4em;color:var(--ink-2);line-height:1.4;min-height:2.8em}'
      + '.gn-bar2{display:flex;gap:.4em;align-items:center;margin:.1em 0 .4em;font-size:.92em;color:var(--ink-2);white-space:nowrap;overflow:hidden}.gn-bar2 .btn{flex:none}'
      + '.gn-wb{cursor:pointer}.gn-wb rect{fill:var(--c);fill-opacity:.62;stroke:var(--c);stroke-width:1}.gn-wb:hover rect{fill-opacity:.9}.gn-wb.on rect{stroke:var(--ink);stroke-width:2.2}'
      + '.gn-sdt{border-collapse:collapse;width:100%;font-size:.92em;margin:.2em 0 .5em}.gn-sdt th,.gn-sdt td{padding:.2em .5em;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}.gn-sdt td{font-family:var(--mono)}.gn-sdt .a{color:var(--p-blue)}.gn-sdt .b{color:var(--p-orange)}'
      + '.gn-gw{min-height:12.5em}.gn-ans{min-height:12.5em}.gn-ans .pg-verdict{min-height:4.3em}.gn-sep{border-top:1px solid var(--line);margin:.6em 0 .3em}'
      + '.gn-src{font-size:.86em;line-height:1.4;padding:.5em .6em;border:1px solid var(--line);border-radius:8px;background:var(--sunk);display:flex;flex-direction:column;gap:.3em}.gn-src[hidden]{display:none}.gn-cite{font-size:.9em;color:var(--ink-2)}'
      + '@media (max-width:760px){.pg-stage.gn-stage{grid-template-columns:minmax(0,1fr);grid-template-rows:auto auto auto}.gn-stage .gn-main{grid-row:auto}.pg-stage .pg-cv.gn-side{min-height:56vw}.pg-stage .pg-cv.gn-chart{min-height:44vw}'
      + '.pg-stage.gn-stage.gn-mx{grid-template-columns:minmax(0,1fr);grid-template-rows:auto}.gn-mx .gn-panel{grid-column:auto}.gn-bar2{flex-wrap:wrap;white-space:normal}.gn-bar2 span{flex-basis:100%}.gn-sdt th,.gn-sdt td{white-space:normal;overflow-wrap:anywhere}}';
    document.head.appendChild(s);
  }

  PG.register('generative', function (body, api) {
    const P = api.params;
    const num = (v, d, lo, hi) => { const x = parseFloat(v); return v != null && v !== '' && isFinite(x) ? Math.min(hi, Math.max(lo, x)) : d; };
    const pick = (v, list, d) => (list.includes(v) ? v : d);
    const st = {
      target: pick(P.t, Object.keys(A.TARGETS).concat(['draw'], hasData() ? ['own'].concat(SAMPLES.map(s => s.id)) : []), 'ring'), n: Math.round(num(P.n, 300, 40, 600)), seed: Math.round(num(P.seed, 1, 1, 9999)),
      method: pick(P.m, METHODS.map(m => m[0]), 'diff'), mode: 'inspect',
      K: Math.round(num(P.K, 8, 1, 16)), h: num(P.h, 0.1, 0.01, 0.8),
      lrD: num(P.lrd, 1e-3, 1e-4, 1e-2), lrG: num(P.lrg, 1e-3, 1e-4, 1e-2), kD: Math.round(num(P.kd, 1, 1, 5)), loss: pick(P.loss, ['ns', 'mm'], 'ns'), arrows: P.arr !== '0',
      beta: num(P.beta, 1, 0.01, 10), dnoise: P.dn !== '0',
      proc: pick(P.proc, ['rev', 'fwd'], 'rev'), T: pick(+P.T, TSTEPS, 200), sched: pick(P.sc, ['linear', 'cosine'], 'cosine'), S: Math.round(num(P.S, 200, 1, 200)),
      score: pick(P.sm, ['oracle', 'smooth', 'net'], 'oracle'), bw: num(P.bw, 0.12, 0.02, 0.5), sampler: pick(P.sp, ['ddpm', 'ddim'], 'ddpm'),
      cmp: pick(P.cmp, ['off', 'sampler', 'steps'], 'off'), S2: Math.round(num(P.s2, 10, 1, 200)), field: P.fld === '1', k: 0,
      // the explain mode, its focus particle (or training point in the forward process), the replay box, the guess and score
      mx: pick(P.mx, MIXES.map(x => x[0]), 'classic'), f: Math.round(num(P.f, 0, 0, 599)), rev: -1, rk: -1, guess: null, gkey: '', gopt: null, tally: [0, 0],
      gq: pick(P.gq, GUESS_AT.map(x => x[0]), '50'), sd: pick(P.sd, ['sampler', 'steps', 'score'], 'sampler'), round: 0
    };
    st.S = Math.min(st.S, st.T); st.S2 = Math.min(st.S2, st.T);
    if (st.mx !== 'classic') { st.method = 'diff'; if (st.mx === 'showdown' || st.mx === 'guess') st.proc = 'rev'; }
    // a table: link settings for a sample's columns (dx, dy, ds); your own table comes from this browser's storage only
    if (isExt(st.target) && st.target !== 'own' && P.dx != null) st.spec = { kind: 'points', label: -1, x: P.dx === 'pca' ? 'pca' : +P.dx, y: +P.dy, scale: P.ds || undefined };

    /* ---------- state of the data and the models ---------- */
    let X = [], Xe = [], Eref = NaN, baseCopy = NaN, dataVer = 0;
    let bank = [], bank2 = [], fwdEps = [];
    let gmm = null, gmmIt = 0, gmmLL = [], kdeCurve = null, ganM = null, vaeM = null, netM = null;
    let sch = A.schedule(st.T, st.sched), res = null, resB = null, gen = [], metCache = null;
    let dead = false, zRound = 0, xRound = 0, netTrain = 0, netCap = 0, netFrames = 0, latentPick = null, ptDrag = false, lastPaint = null;
    const paintR = M.rng(4242);
    // EXT: a table in use { X (in the lab's units), built (data-algo.js), meta { name, text, spec, sample } }
    let EXT = null, extMsg = '', loading = '';

    /* ---------- layout ---------- */
    const L = PG.layout(body);
    const grow = PG.grow(body, { stick: st.mx === 'classic' });   // no scrolling inside; in a mode the lab grows with the panel
    L.stage.classList.add('gn-stage');
    if (st.mx !== 'classic') L.stage.classList.add('gn-mx');
    const cvMain = PG.canvas(L.stage, { label: 'The plane: the target samples (faint) and the generated samples on top', drag: true, cls: 'gn-main' });
    const cvTop = PG.canvas(L.stage, { label: 'A linked view for the chosen method', caption: ' ', cls: 'gn-side' });
    const cvBot = PG.canvas(L.stage, { label: 'Training curves or the noise schedule', caption: ' ', focus: false, cls: 'gn-chart' });
    const capTop = cvTop.wrap.querySelector('.pg-cap'), capBot = cvBot.wrap.querySelector('.pg-cap');
    // the explain panel of a mode (hidden in Classic): block diagrams, the sum, the replay bar, the guess
    const panel = PG.dpanel(L.stage, { onBox: id => onBox(id), onHover: id => onBoxHover(id) });
    panel.classList.add('gn-panel');
    const modeBar = PG.modes(body, MIXES, st.mx, v => setMix(v));

    const gData = PG.ui.group(L.rail, 'Target');
    const selT = PG.ui.select(gData, { label: 'Shape', value: st.target, options: [], onChange: v => pickTarget(v) });
    selT.input.innerHTML = `<optgroup label="Made-up shapes">${Object.entries(A.TARGETS).map(([k, t]) => `<option value="${k}">${PG.esc(t)}</option>`).join('')}<option value="draw">Draw your own (paint points)</option></optgroup>`
      + (hasData() ? `<optgroup label="Real data">${SAMPLES.map(s => `<option value="${s.id}">${PG.esc(s.name)}</option>`).join('')}</optgroup><optgroup label="Yours"><option value="own">Your data (paste or upload)…</option></optgroup>` : '');
    selT.input.value = st.target;
    const srcCard = PG.el(gData, 'div', 'gn-src'); srcCard.hidden = true;
    if (hasData()) PG.ui.buttons(gData, [{ label: 'Your data…', primary: true, title: 'Paste or upload a table, or open a real dataset: the lab learns the shape of its points', onClick: () => openData() }]);
    const sN = PG.ui.slider(gData, { label: 'Training points', min: 40, max: 600, step: 20, value: st.n, onChange: v => { st.n = v; newData(false); } });
    const bNew = PG.ui.buttons(gData, [{ label: 'New sample', onClick: () => { st.seed++; newData(false); } }, { label: 'Clear', onClick: () => { X = []; dataChanged(false); } }]);
    const segMode = PG.ui.seg(gData, { label: 'Clicking the plane', value: 'inspect', options: [['inspect', 'Inspect', 'Click to explain'], ['paint', 'Paint', 'Drag to paint training points'], ['erase', 'Erase', 'Drag to erase training points']], onChange: v => { st.mode = v; } });
    const gMeth = PG.ui.group(L.rail, 'Method');
    const segMeth = PG.ui.seg(gMeth, { value: st.method, options: METHODS.map(([k, t]) => [k, t, NAME[k]]), onChange: v => { setMethod(v); } });
    const methNote = PG.ui.note(gMeth, 'The explain modes take diffusion apart. Choose Classic (the tab above) to compare all five methods.');
    const gOpt = PG.ui.group(L.rail, 'Settings');
    const gRun = PG.ui.group(L.rail, 'Run', { run: true });
    const runOpts = { step: () => stepMethod(), reset: () => resetMethod(), draw: () => frameDraw(), toEnd: () => toEnd(), speeds: [['Slow', 1], ['Normal', 4], ['Fast', 12]], speed: 1, visible: () => cvMain.visible(), done: () => afterRun() };
    const runner = PG.runner(gRun, runOpts);
    const runNote = PG.ui.note(gRun, '');
    runner.el.addEventListener('click', e => {   // pressing Generate at the end of the timeline starts it again
      if (st.method !== 'diff' || runner.playing() || e.target.closest('button') !== runner.el.querySelector('button')) return;
      const end = st.proc === 'rev' ? (res ? res.ts.length - 1 : 0) : st.T;
      if (st.k >= end) { st.k = 0; kf = 0; if (sScrub) sScrub.set(0, true); computeGen(); }
    }, true);
    const gExtra = PG.el(gRun, 'div');
    const gMet = PG.ui.group(L.rail, 'Quality');
    let met = null;
    const metNote = PG.ui.note(gMet, '');

    function syncRail() {
      const ext = isExt(st.target);
      bNew.btns[1].hidden = st.target !== 'draw';
      bNew.btns[0].hidden = ext; bNew.el.hidden = ext;
      segMode.el.hidden = st.target !== 'draw' || mixOn();
      sN.el.hidden = st.target === 'draw' || ext;
      if (st.target !== 'draw' || mixOn()) { st.mode = 'inspect'; segMode.set('inspect', true); }
      segMeth.el.hidden = mixOn(); methNote.hidden = !mixOn();
    }
    const mixOn = () => st.mx !== 'classic';

    /* ---------- a table as the training points ("Your data", kind 'points': no answer column) ---------- */
    function pickTarget(v) {
      loading = ''; extMsg = '';
      if (v === 'own' && !(EXT && !EXT.meta.sample) && !PG.data.recall('generative')) { selT.input.value = st.target; openData(); return; }
      st.target = v; st.spec = null; newData(true); syncRail();
    }
    function loadExt() {
      const want = st.target, s = SAMPLES.find(x => x.id === want);
      if (!s) {
        const m = PG.data.recall('generative');
        if (m && m.text) { const b = PGA.data.build(PGA.data.parse(m.text), Object.assign({}, m.spec, { kind: 'points' })); if (!b.error) { useExt(b, m); return; } }
        extMsg = 'Your own table is not part of the link and was not remembered in this browser, so the lab opened the ring. Choose “Your data…” to open it again.';
        st.target = 'ring'; selT.input.value = 'ring'; newData(true); syncRail(); return;
      }
      loading = s.name;
      PG.data.sample(s).then(text => {
        if (dead || st.target !== want) return;
        loading = '';
        const spec = Object.assign({ maxRows: 300, seed: 1 }, st.spec || s.spec, { kind: 'points' }), b = PGA.data.build(PGA.data.parse(text), spec);
        if (b.error) { extMsg = b.error; st.spec = null; st.target = 'ring'; selT.input.value = 'ring'; newData(true); syncRail(); return; }
        useExt(b, { name: s.name, text, spec, sample: s.id });
      }, () => { if (dead) return; loading = ''; extMsg = `${s.name} could not be loaded. Check the connection and try again.`; st.target = 'ring'; selT.input.value = 'ring'; newData(true); syncRail(); });
    }
    function useExt(b, meta) {
      EXT = { built: b, meta, X: b.X.map(p => [TABLE_SCALE * p[0], TABLE_SCALE * p[1]]) };
      st.target = meta.sample || 'own'; st.spec = meta.spec; selT.input.value = st.target;
      newData(true); syncRail();
    }
    function openData(file) {
      if (!hasData()) return;
      PG.data.open({
        host: body, kind: 'points', title: 'The lab learns the shape of your points: choose two number columns, or the principal components of many. No answer column is needed.',
        samples: SAMPLES, maxRows: 300, file,
        current: EXT && !file ? Object.assign({ remembered: !EXT.meta.sample && !!PG.data.recall('generative') }, EXT.meta) : null,
        onUse: (b, meta) => {
          if (!meta.sample) { if (meta.remembered) { if (!PG.data.remember('generative', meta)) extMsg = 'This browser would not store the table (too large or private mode); it stays until you leave the page.'; } else PG.data.forget('generative'); }
          useExt(b, meta);
        }
      });
    }
    function paintSrc() {
      if (!EXT) { srcCard.hidden = !(extMsg || loading); srcCard.innerHTML = loading ? `<p class="pg-note">Loading ${PG.esc(loading)}…</p>` : extMsg ? `<p class="pg-note">${PG.esc(extMsg)}</p>` : ''; return; }
      const b = EXT.built;
      srcCard.hidden = false;
      srcCard.innerHTML = `<div><b>${PG.esc(EXT.meta.name)}</b> <span class="pg-note">· ${b.X.length} of ${b.report.rows} rows</span></div><div class="pg-note">x₁: ${PG.esc(b.axes[0].name)}<br>x₂: ${PG.esc(b.axes[1].name)}</div>` + (extMsg ? `<p class="pg-note">${PG.esc(extMsg)}</p>` : '');
    }
    // a place in the lab's units, written in the table's own columns
    const inTable = x => EXT ? EXT.built.axes.map((ax, j) => `${PG.esc(ax.name)} ≈ ${+PGA.data.unscale(ax, x[j] / TABLE_SCALE).toPrecision(4)}`).join(', ') : '';
    function extAbout() {
      if (!EXT) return '';
      const b = EXT.built, ax = b.axes, s = SAMPLES.find(x => x.id === EXT.meta.sample);
      const sig = v => { const t = +v.toPrecision(4); return Math.abs(t) >= 1e5 || (t !== 0 && Math.abs(t) < 1e-3) ? T.n(t, 4) : String(t); };
      const lin = j => `\\(x_${j + 1}=${sig(TABLE_SCALE * ax[j].a)}\\,v_${j + 1}${ax[j].b < 0 ? '-' : '+'}${sig(Math.abs(TABLE_SCALE * ax[j].b))}\\)`;
      let h = `<p><b>Your data.</b> ${PG.esc(EXT.meta.name)}: x₁ is ${PG.esc(ax[0].name)} and x₂ is ${PG.esc(ax[1].name)}, each rescaled to fit the plane: ${lin(0)} and ${lin(1)}, where \\(v_1, v_2\\) are the values in the table. Each method learns the shape of these ${X.length} points; quality is measured against the same points.</p>`;
      if (b.notes.length) h += `<p>${b.notes.map(PG.esc).join(' ')}</p>`;
      if (s) h += `<p class="gn-cite">${s.cite}</p>`;
      return h;
    }

    /* ---------- settings of each method ---------- */
    const logSlider = (g, o) => PG.ui.slider(g, { label: o.label, min: Math.round(Math.log10(o.lo) * 20), max: Math.round(Math.log10(o.hi) * 20), step: 1, value: o.value, map: v => +Math.pow(10, v / 20).toPrecision(2), unmap: v => Math.round(Math.log10(v) * 20), fmt: o.fmt || (v => (v >= 1 ? v.toPrecision(3) : v.toPrecision(2))), onInput: o.onInput, onChange: o.onChange });
    let sScrub = null;
    function buildOptions() {
      gOpt.innerHTML = ''; gExtra.innerHTML = ''; sScrub = null;
      PG.el(gOpt, 'h3', 'pg-gh', NAME[st.method]);
      const m = st.method;
      if (m === 'gmm') {
        PG.ui.slider(gOpt, { label: 'Components K', min: 1, max: 16, value: st.K, onChange: v => { st.K = v; insp.pin(null); fitGMM(true); update(true); } });
        PG.ui.note(gOpt, 'Changing K starts EM again from k-means++ starting means and runs it to convergence. Reset, then Step, to watch each E and M step.');
      } else if (m === 'kde') {
        // KDE has nothing to train, so its Run section holds the one control that changes the samples (Codex review)
        logSlider(gExtra, { label: 'Bandwidth h', lo: 0.01, hi: 0.8, value: st.h, fmt: v => v.toFixed(3), onInput: v => { st.h = v; update(true); } });
        PG.ui.note(gExtra, 'Nothing to train: move h and the samples change at once. Every sample is a training point plus Gaussian noise of width h.');
        PG.ui.note(gOpt, 'The bandwidth h is in Run above. The lower chart scores each h by energy distance.');
      } else if (m === 'gan') {
        logSlider(gOpt, { label: 'Discriminator learning rate', lo: 1e-4, hi: 1e-2, value: st.lrD, onInput: v => { st.lrD = v; if (ganM) ganM.optD.lr = v; save(); } });
        logSlider(gOpt, { label: 'Generator learning rate', lo: 1e-4, hi: 1e-2, value: st.lrG, onInput: v => { st.lrG = v; if (ganM) ganM.optG.lr = v; save(); } });
        PG.ui.slider(gOpt, { label: 'D steps per G step', min: 1, max: 5, value: st.kD, onInput: v => { st.kD = v; save(); } });
        PG.ui.seg(gOpt, { label: 'Generator loss', value: st.loss, options: [['ns', 'Non-saturating', '−log D(G(z))'], ['mm', 'Minimax', 'log(1 − D(G(z)))']], onChange: v => { st.loss = v; if (ganM) ganM.loss = v; save(); draw(); insp.refresh(); } });
        PG.ui.check(gOpt, { label: 'Generator gradient arrows', value: st.arrows, onChange: v => { st.arrows = v; save(); draw(); } });
        PG.ui.buttons(gExtra, [{ label: 'One D step', title: 'Train only the discriminator once', onClick: () => { runner.stop(); ensureNets(); ganM.dStep(X); computeGen(); update(true); } }, { label: 'One G step', title: 'Train only the generator once', onClick: () => { runner.stop(); ensureNets(); ganM.gStep(); computeGen(); update(true); } }]);
      } else if (m === 'vae') {
        logSlider(gOpt, { label: 'KL weight β', lo: 0.01, hi: 10, value: st.beta, onInput: v => { st.beta = v; if (vaeM) vaeM.beta = v; save(); insp.refresh(); } });
        PG.ui.check(gOpt, { label: 'Add decoder noise σₓ = 0.1 to samples', value: st.dnoise, onChange: v => { st.dnoise = v; computeGen(); update(true); } });
        PG.ui.note(gOpt, 'Click the latent view (right) to decode any z.');
      } else {
        if (st.mx !== 'showdown' && st.mx !== 'guess') PG.ui.seg(gOpt, { label: 'Process', value: st.proc, options: [['rev', 'Reverse (generate)'], ['fwd', 'Forward (add noise)']], onChange: v => { stopStory(); st.proc = v; st.k = 0; kf = 0; st.f = 0; st.rev = -1; insp.pin(null); buildOptions(); update(true); } });
        PG.ui.select(gOpt, { label: 'Diffusion steps T', value: String(st.T), options: TSTEPS.map(t => [String(t), String(t)]), onChange: v => { st.T = +v; st.S = Math.min(st.S, st.T); st.S2 = Math.min(st.S2, st.T); newSchedule(); buildOptions(); } });
        PG.ui.seg(gOpt, { label: 'Noise schedule', value: st.sched, options: [['linear', 'Linear'], ['cosine', 'Cosine']], onChange: v => { st.sched = v; newSchedule(); } });
        if (st.proc === 'rev') {
          PG.ui.slider(gOpt, { label: 'Sampling steps', min: 1, max: Math.min(200, st.T), value: st.S, onChange: v => { st.S = v; resample(); buildOptions(); update(true); } });
          PG.ui.seg(gOpt, { label: 'Sampler', value: st.sampler, options: [['ddpm', 'DDPM', 'Stochastic: adds fresh noise each step'], ['ddim', 'DDIM / ODE', 'Deterministic (η = 0), a discretized probability-flow ODE']], onChange: v => { st.sampler = v; resample(); update(true); } });
        }
        PG.ui.seg(gOpt, { label: 'Score (denoiser)', value: st.score, options: [['oracle', 'Exact oracle'], ['smooth', 'Smoothed'], ['net', 'Network']], onChange: v => { st.score = v; insp.pin(null); if (v === 'net') { ensureNets(); if (!netM.it) startNet(); } else stopNet(); resample(); buildOptions(); update(true); } });
        if (st.score === 'smooth') logSlider(gOpt, { label: 'Smoothing bandwidth', lo: 0.02, hi: 0.5, value: st.bw, fmt: v => v.toFixed(3), onChange: v => { st.bw = v; resample(); update(true); } });
        if (st.score === 'net') PG.ui.buttons(gOpt, [{ label: netTrain ? 'Pause training' : 'Train network', primary: true, onClick: () => { netTrain ? stopNet() : startNet(); buildOptions(); } }, { label: 'New network', onClick: () => { stopNet(); netM = A.epsNet({ seed: st.seed }); resample(); buildOptions(); update(true); } }]);
        PG.ui.check(gOpt, { label: 'Score field (arrows)', value: st.field, onChange: v => { st.field = v; save(); draw(); } });
        if (st.proc === 'rev' && st.mx === 'classic') {
          PG.ui.seg(gOpt, { label: 'Compare (right panel)', value: st.cmp, options: [['off', 'Off'], ['sampler', 'Other sampler'], ['steps', 'Other step count']], onChange: v => { st.cmp = v; resample(); buildOptions(); update(true); } });
          if (st.cmp === 'steps') PG.ui.slider(gOpt, { label: 'Steps in the right panel', min: 1, max: Math.min(200, st.T), value: st.S2, onChange: v => { st.S2 = v; resample(); update(true); } });
        }
        if (st.mx === 'showdown') {
          // the rival run B (right panel): the same start x_T and the same noise z, one setting changed
          PG.ui.seg(gOpt, { label: 'Showdown: run B changes', value: st.sd, options: [['sampler', 'Sampler', 'B uses the other sampler (DDPM or DDIM)'], ['steps', 'Steps', 'B takes a different number of steps'], ['score', 'Score', 'B uses the other score: exact oracle against smoothed oracle']], onChange: v => { st.sd = v; resample(); buildOptions(); update(true); } });
          if (st.sd === 'steps') PG.ui.slider(gOpt, { label: 'Steps of run B', min: 1, max: Math.min(200, st.T), value: st.S2, onChange: v => { st.S2 = v; resample(); update(true); } });
          if (st.sd === 'score' && st.score !== 'smooth') logSlider(gOpt, { label: 'Smoothing bandwidth (run B)', lo: 0.02, hi: 0.5, value: st.bw, fmt: v => v.toFixed(3), onChange: v => { st.bw = v; resample(); update(true); } });
        }
        if (st.mx === 'guess') {
          PG.ui.seg(gOpt, { label: 'Guess from', value: st.gq, options: GUESS_AT.map(([k, t]) => [k, t, k === '0' ? 'Guess at t = T, before the first step' : `Guess after ${k}% of the steps`]), onChange: v => { st.gq = v; newQuestion(false); } });
          PG.ui.buttons(gOpt, [{ label: 'Next particle', primary: true, title: 'A new particle to guess about', onClick: () => newQuestion(true) }]);
        }
        const nk = Math.max(1, A.timesteps(st.T, st.S).length - 1);
        sScrub = PG.ui.slider(gExtra, { label: st.proc === 'rev' ? 'Reverse process: step' : 'Forward process: step', min: 0, max: st.proc === 'rev' ? nk : st.T, value: st.k, fmt: v => 't = ' + curT(v), onInput: v => { runner.stop(); stopStory(); st.k = v; kf = v; update(true); } });
        PG.ui.buttons(gExtra, [{ label: 'New noise', title: 'Draw new starting noise x_T and new DDPM noise z', onClick: () => { xRound++; zRound = 0; resample(); update(true); } }].concat(st.proc === 'rev' ? [{ label: 'New z only', title: 'Keep the starting noise x_T; draw new noise z for the DDPM steps', onClick: () => { zRound++; resample(); update(true); } }] : []));
      }
      metNote.style.minHeight = m === 'diff' ? '7.2em' : '';
      // the runner's meaning changes with the method
      runner.el.hidden = m === 'kde';
      runOpts.playLabel = m === 'diff' ? (st.proc === 'rev' ? 'Generate' : 'Add noise') : m === 'gmm' ? 'Run EM' : 'Train';
      runner.el.querySelectorAll('button')[1].textContent = m === 'gmm' ? 'EM step' : m === 'diff' ? 'Step' : 'Step';
      runner.stop();
      gMet.querySelectorAll('.pg-met').forEach(e => e.remove());
      met = PG.ui.metrics(gMet, ['Energy distance', 'Ring modes', { gmm: 'Log-lik / pt', kde: 'Bandwidth h', gan: 'G steps', vae: 'ELBO / pt', diff: 'Copies' }[m]]);
      gMet.insertBefore(met.el, metNote);
      runInfo();
    }
    function curT(k) {
      if (st.method !== 'diff') return 0;
      if (st.proc === 'fwd') return Math.round(k);
      return res ? res.ts[Math.min(k, res.ts.length - 1)] : st.T;
    }

    /* ---------- data ---------- */
    // the training points are given (drawn or from a table), not sampled from a known shape
    const given = () => st.target === 'draw' || isExt(st.target);
    function newData(resetNets) {
      if (isExt(st.target)) {
        if (EXT && (EXT.meta.sample || 'own') === st.target) { X = EXT.X.map(p => p.slice()); }
        else { EXT = null; X = []; if (hasData()) loadExt(); }
      } else {
        EXT = null;
        if (st.target === 'draw') { if (resetNets) X = []; }
        else X = A.target(st.target, st.n, st.seed);
      }
      paintSrc();
      dataChanged(resetNets);
    }
    function dataChanged(resetNets) {
      dataVer++;
      Xe = given() ? X : A.target(st.target, 400, 9000 + st.seed);
      Eref = given() ? NaN : A.energy(A.target(st.target, NG, 7000 + st.seed), Xe);
      baseCopy = given() || !X.length ? NaN : A.copies(A.target(st.target, NG, 5000 + st.seed), X);
      bank = A.noiseBank(NG, 1000 + st.seed); bank2 = A.noiseBank(NG, 2000 + st.seed);
      fwdEps = A.noiseBank(Math.max(1, X.length), 3000 + st.seed).map(b => b.z);
      if (resetNets) { stopNet(); ganM = vaeM = netM = null; latentPick = null; }
      ensureNets();
      fitGMM(true); kdeCurve = null; resample();
      insp.pin(null); save(); update(true);
    }
    const median = a => { if (!a.length) return NaN; const b = a.slice().sort((p, q) => p - q); return b[Math.floor(b.length / 2)]; };
    function ensureNets() {
      if (!ganM) ganM = A.gan({ seed: st.seed, lrD: st.lrD, lrG: st.lrG, loss: st.loss });
      if (!vaeM) vaeM = A.vae({ seed: st.seed, beta: st.beta });
      if (!netM) netM = A.epsNet({ seed: st.seed });
    }
    function save() {
      const o = { t: st.target, n: st.n, seed: st.seed, m: st.method };
      if (st.method === 'gmm') o.K = st.K;
      if (st.method === 'kde') o.h = st.h;
      if (st.method === 'gan') Object.assign(o, { lrd: st.lrD, lrg: st.lrG, kd: st.kD, loss: st.loss, arr: st.arrows ? '' : 0 });
      if (st.method === 'vae') Object.assign(o, { beta: st.beta, dn: st.dnoise ? '' : 0 });
      if (st.method === 'diff') Object.assign(o, { proc: st.proc, T: st.T, sc: st.sched, S: st.S, sm: st.score, bw: st.score === 'smooth' || (st.mx === 'showdown' && st.sd === 'score') ? st.bw : '', sp: st.sampler, cmp: st.cmp === 'off' ? '' : st.cmp, s2: st.cmp === 'steps' || (st.mx === 'showdown' && st.sd === 'steps') ? st.S2 : '', fld: st.field ? 1 : '' });
      if (isExt(st.target)) { o.n = ''; if (st.target !== 'own' && st.spec) Object.assign(o, { dx: st.spec.x, dy: st.spec.x === 'pca' ? '' : st.spec.y, ds: st.spec.scale || '' }); }
      if (st.mx !== 'classic') Object.assign(o, { mx: st.mx, f: st.f || '', sd: st.mx === 'showdown' ? st.sd : '', gq: st.mx === 'guess' ? st.gq : '' });
      api.save(o);
    }

    /* ---------- the methods ---------- */
    function fitGMM(converge) {
      gmmLL = []; gmmIt = 0;
      if (X.length < 2) { gmm = null; return; }
      gmm = A.gmmInit(X, Math.min(st.K, X.length), st.seed);
      gmmLL.push(A.gmmLogLik(X, gmm));
      if (converge) for (let i = 0; i < 400; i++) if (!gmmStepOnce()) break;
    }
    function gmmStepOnce() {
      if (!gmm) return false;
      gmm = A.gmmStep(X, gmm, 1e-6); gmmIt++;
      const ll = A.gmmLogLik(X, gmm); gmmLL.push(ll);
      return !(Math.abs(ll - gmmLL[gmmLL.length - 2]) < 1e-7 || gmmIt >= 1000);
    }
    function newSchedule() { insp.pin(null); sch = A.schedule(st.T, st.sched); st.k = Math.min(st.k, st.proc === 'rev' ? st.S : st.T); resample(); buildOptions(); update(true); }
    function scoreModel() { return A.scoreModel(st.score, { X, h: st.bw, net: netM }); }
    function resample() {
      const oldEnd = res ? res.ts.length - 1 : -1, wasEnd = st.k >= oldEnd;
      res = resB = null;
      if (!X.length || (st.score === 'net' && !netM)) return;
      const mdl = scoreModel(), seed = 31 * st.seed + 7 + 104729 * xRound, zseed = 977 * st.seed + 7919 * zRound + 13;
      res = A.sample({ sch, steps: st.S, N: NG, seed, zseed, sampler: st.sampler, model: mdl });
      const ck = cmpKind();
      if (ck !== 'off') resB = A.sample({ sch, steps: ck === 'steps' ? st.S2 : st.S, N: NG, seed, zseed, sampler: ck === 'sampler' ? (st.sampler === 'ddpm' ? 'ddim' : 'ddpm') : st.sampler, model: ck === 'score' ? A.scoreModel(scoreB(), { X, h: st.bw, net: netM }) : mdl, xT: res.path[0] });
      runVer++; sdCache = null; netAtRun = netM ? netM.it : -1;
      if (st.proc === 'rev') { const end = res.ts.length - 1; st.k = st.mx === 'guess' ? Math.min(st.k, end) : wasEnd ? end : Math.min(st.k, end); kf = runner.playing() ? Math.min(kf, end) : st.k; }
      if (st.f >= NG) st.f = 0;
    }
    // what the right panel compares: Classic's Compare setting, Showdown's rival run, or nothing (the other modes)
    const cmpKind = () => (st.method !== 'diff' || st.proc !== 'rev' ? 'off' : st.mx === 'classic' ? st.cmp : st.mx === 'showdown' ? st.sd : 'off');
    const scoreB = () => (st.score === 'oracle' ? 'smooth' : 'oracle');
    let runVer = 0, sdCache = null, netAtRun = -1;
    // the generated samples of the current method, each { x, ... } (what the Inspector explains)
    function computeGen() {
      const m = st.method;
      if (m === 'gmm') gen = gmm ? A.gmmSample(gmm, bank) : [];
      else if (m === 'kde') gen = A.kdeSample(X, st.h, bank);
      else if (m === 'gan') gen = bank.map(b => ({ x: ganM.gen(b.z), z: b.z }));
      else if (m === 'vae') gen = bank.map((b, i) => { const mu = vaeM.decode(b.z), e = bank2[i].z, x = st.dnoise ? [mu[0] + vaeM.sx * e[0], mu[1] + vaeM.sx * e[1]] : mu; return { x, z: b.z, mean: mu, e }; });
      else if (st.proc === 'fwd') { const ab = sch.abar[curT(st.k)]; gen = X.map((x0, i) => ({ x: A.noisy(x0, fwdEps[i] || [0, 0], ab) })); }
      else gen = res ? res.path[Math.min(st.k, res.path.length - 1)].map(x => ({ x })) : [];
      metCache = null;
    }

    /* ---------- running: EM steps, training, or playing the diffusion timeline ---------- */
    let kf = 0, frames = 0, lastInsp = 0;
    function stepMethod() {
      const m = st.method;
      if (m === 'gmm') { if (gmmIt === 0 && !gmm) return false; const more = gmmStepOnce(); computeGen(); return more; }
      if (m === 'gan') { if (!X.length) return false; ganM.optD.lr = st.lrD; ganM.optG.lr = st.lrG; ganM.step(X, st.kD); return ganM.optG.t < 60000; }
      if (m === 'vae') { if (!X.length) return false; vaeM.step(X); return vaeM.it < 60000; }
      if (m === 'diff') {
        const end = st.proc === 'rev' ? (res ? res.ts.length - 1 : 0) : st.T;
        if (st.k >= end) return false;
        if (runner.playing()) { kf = Math.min(end, Math.max(kf, st.k) + Math.max(1, end) / 240); st.k = Math.floor(kf + 1e-9); } else { st.k++; kf = st.k; }
        if (sScrub) sScrub.set(st.k, true);
        computeGen(); return st.k < end;
      }
      return false;
    }
    function resetMethod() {
      const m = st.method;
      if (m === 'gmm') fitGMM(false);
      if (m === 'gan') ganM = A.gan({ seed: st.seed, lrD: st.lrD, lrG: st.lrG, loss: st.loss });
      if (m === 'vae') vaeM = A.vae({ seed: st.seed, beta: st.beta });
      if (m === 'diff') { st.k = 0; kf = 0; if (sScrub) sScrub.set(0, true); }
      computeGen(); update(true);
    }
    function toEnd() {   // reduced motion: jump to a finished state
      const m = st.method;
      if (m === 'gmm') { for (let i = 0; i < 500; i++) if (!gmmStepOnce()) break; }
      else if (m === 'gan' && X.length) { for (let i = 0; i < 1000; i++) ganM.step(X, st.kD); }
      else if (m === 'vae' && X.length) { for (let i = 0; i < 1000; i++) vaeM.step(X); }
      else if (m === 'diff') { st.k = st.proc === 'rev' ? (res ? res.ts.length - 1 : 0) : st.T; kf = st.k; if (sScrub) sScrub.set(st.k, true); }
      computeGen(); update(true);
    }
    function afterRun() { computeGen(); update(true); }
    function frameDraw() {
      frames++;
      if (st.method === 'gan' || st.method === 'vae') computeGen();
      draw(); runInfo();
      const playing = runner.playing();
      if (!playing || frames % 12 === 0) metrics();
      const now = performance.now(); if (!playing || now - lastInsp > 250) { lastInsp = now; insp.refresh(); }
      if (mixOn() && st.k !== lastPanelK && (!playing || now - lastPanel > 150)) { lastPanel = now; renderPanel(); }
    }
    let lastPanel = 0, lastPanelK = -1;
    function runInfo() {
      const m = st.method;
      const txt = m === 'gmm' ? `EM iteration ${gmmIt}` : m === 'gan' ? `D steps ${ganM ? ganM.it : 0} · G steps ${ganM ? ganM.optG.t : 0}` : m === 'vae' ? `step ${vaeM ? vaeM.it : 0}` : m === 'diff' ? `t = ${curT(st.k)} of ${st.T}` : '';
      runner.info(txt);
      runNote.innerHTML = m === 'diff' && st.score === 'net' ? `Network: ${netM ? netM.it : 0} training steps${netTrain ? ' (training…)' : ''}.` : '';
    }
    // the diffusion network trains in its own loop, so you can scrub the timeline while it learns
    let netRaf = 0;
    function startNet() {
      ensureNets(); if (!X.length) return;
      if (PG.reduced()) { for (let i = 0; i < 1500; i++) netM.step(X, sch); resample(); computeGen(); update(true); return; }
      netTrain = 1; netCap = netM.it + 4000; netFrames = 0;
      const loop = () => {
        netRaf = 0;
        if (!netTrain) return;
        if (!cvMain.visible()) { stopNet(); return; }
        for (let i = 0; i < 6; i++) netM.step(X, sch);
        netFrames++;
        // new samples from the improving network (not while a guess is open or a replay runs: they would change under it)
        if (netFrames % 45 === 0 && st.method === 'diff' && st.score === 'net' && st.mx !== 'guess' && !storyT) { resample(); computeGen(); metrics(); insp.refresh(); renderPanel(); }
        if (st.method === 'diff') { drawChart(); runInfo(); if (netFrames % 45 === 0) draw(); }
        if (netM.it >= netCap) { stopNet(); if (st.method === 'diff') buildOptions(); return; }
        netRaf = requestAnimationFrame(loop);
      };
      netRaf = requestAnimationFrame(loop);
    }
    function stopNet() {
      const was = netTrain; netTrain = 0; cancelAnimationFrame(netRaf); netRaf = 0;
      if (was && !dead && st.method === 'diff' && st.score === 'net') { resample(); computeGen(); update(true); }
    }
    function setMethod(v) {
      runner.stop(); st.method = v; latentPick = null; segMeth.set(v, true);
      ensureNets(); computeGen(); insp.pin(null); buildOptions(); save(); update(true);
      if ((v === 'gan' && ganM.it === 0) || (v === 'vae' && vaeM.it === 0)) { if (X.length) runner.play(); }
      if (v === 'diff' && st.score === 'net' && netM.it === 0) startNet();
    }

    /* ---------- metrics ---------- */
    function metrics() {
      if (!met) return;
      const G = gen.map(g => g.x);
      if (!metCache) {
        const E = G.length && Xe.length ? A.energy(G, Xe) : NaN, rm = st.target === 'ring' && G.length ? A.ringModes(G) : null;
        metCache = { E, rm, cp: st.method === 'diff' && st.proc === 'rev' && G.length && X.length ? A.copies(G, X) : NaN };
      }
      const c = metCache, m = st.method;
      const third = m === 'gmm' ? (gmm ? F(gmmLL[gmmLL.length - 1], 3) : '–') : m === 'kde' ? F(st.h, 3) : m === 'gan' ? String(ganM.optG.t) : m === 'vae' ? (vaeM.hist.length ? F(ema(vaeM.hist.map(h => h.elbo)), 2) : '–') : (st.proc === 'rev' && isFinite(c.cp) ? (100 * c.cp).toFixed(0) + '%' : '–');
      met.set(F(c.E, 4), c.rm ? `${c.rm.covered} / 8` : 'n/a', third);
      let note = isFinite(Eref) ? `A fresh sample from the target scores about ${F(Eref, 4)}. ` : (st.target === 'draw' ? 'Drawn data: scored against your points. ' : EXT ? 'A table: scored against its own points. ' : '');
      if (c.rm) note += `${(100 * c.rm.quality).toFixed(0)}% of the samples land within 3σ of a ring center. `;
      if (m === 'diff' && st.proc === 'rev' && isFinite(c.cp)) note += `Copies: ${(100 * c.cp).toFixed(0)}% of the samples lie within 0.01 of a training point${isFinite(baseCopy) ? ` (a fresh target sample: ${(100 * baseCopy).toFixed(0)}%)` : ''}${isFinite(baseCopy) && c.cp > 2 * baseCopy + 0.05 ? ': the model is copying its training data.' : '.'}`;
      if (m === 'diff' && st.proc === 'rev' && st.k < (res ? res.ts.length - 1 : 0)) note += ' (Scores the particles at the scrubbed step.)';
      if (!X.length) note = loading ? `Loading ${loading}…` : isExt(st.target) ? 'No table yet: choose “Your data…”.' : 'No training points yet: choose Paint and drag on the plane.';
      metNote.textContent = note;
    }
    const ema = a => { let s = a[0]; for (let i = 1; i < a.length; i++) s = 0.97 * s + 0.03 * a[i]; return s; };

    /* ---------- drawing helpers ---------- */
    const box = (c, B) => { const f = c.fit(); return { f, v: PG.view(B || BOX, f.w, f.h, { equal: true, pad: 8 }) }; };
    const zcolor = (z, C) => { const u = M.clamp((z[0] + 2.5) / 5, 0, 1), w = M.clamp((z[1] + 2.5) / 5, 0, 1); return PG.mix(PG.mix(C.rose, C.gold, u), PG.mix(C.blue, C.teal, u), w); };
    const heatCache = {};
    // a scalar field over the view, sampled every res pixels and painted through an offscreen canvas (cached by key)
    function heat(ctx, v, key, res, f, colorize) {
      let g = heatCache[key];
      if (!g) {
        const W = Math.ceil(v.w / res), H = Math.ceil(v.h / res), vals = new Float64Array(W * H);
        for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) vals[j * W + i] = f(v.ix((i + 0.5) * res), v.iy((j + 0.5) * res));
        for (const k in heatCache) delete heatCache[k];
        g = heatCache[key] = { W, H, vals, res };
      }
      const off = document.createElement('canvas'); off.width = g.W; off.height = g.H;
      const oc = off.getContext('2d'), img = oc.createImageData(g.W, g.H);
      let mx = -Infinity; for (const x of g.vals) if (x > mx) mx = x;
      for (let k = 0; k < g.vals.length; k++) { const c = colorize(g.vals[k], mx); img.data[4 * k] = c[0]; img.data[4 * k + 1] = c[1]; img.data[4 * k + 2] = c[2]; img.data[4 * k + 3] = c[3]; }
      oc.putImageData(img, 0, 0);
      ctx.save(); ctx.imageSmoothingEnabled = true; ctx.drawImage(off, 0, 0, g.W, g.H, 0, 0, g.W * g.res, g.H * g.res); ctx.restore();
    }
    function frame(ctx, v, C, B) {
      B = B || BOX;
      ctx.strokeStyle = PG.rgba(C.line, 0.6); ctx.lineWidth = 1; ctx.beginPath();
      for (let a = Math.ceil(B.x0); a <= B.x1; a++) { ctx.moveTo(v.X(a), v.Y(B.y0)); ctx.lineTo(v.X(a), v.Y(B.y1)); }
      for (let a = Math.ceil(B.y0); a <= B.y1; a++) { ctx.moveTo(v.X(B.x0), v.Y(a)); ctx.lineTo(v.X(B.x1), v.Y(a)); }
      ctx.stroke();
      ctx.strokeStyle = C.line; ctx.strokeRect(v.X(B.x0), v.Y(B.y1), v.X(B.x1) - v.X(B.x0), v.Y(B.y0) - v.Y(B.y1));
    }
    const dot = (ctx, v, x, r, fill, stroke) => { ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), r, 0, 7); if (fill) { ctx.fillStyle = fill; ctx.fill(); } if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1.6; ctx.stroke(); } };
    const ring = (ctx, v, x, r, col) => { ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), r, 0, 7); ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.stroke(); };
    const curAb = () => sch.abar[curT(st.k)];
    const dataPos = i => (st.method === 'diff' && st.proc === 'fwd' && gen[i] ? gen[i].x : X[i]);

    /* ---------- the main plane ---------- */
    function draw() {
      if (!cvMain.visible()) return;
      const C = PG.col(), { f, v } = box(cvMain), ctx = f.ctx, m = st.method, sel = insp.active();
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h);
      const playing = runner.playing();
      // backgrounds
      if (m === 'gan' && X.length) {
        const gT = PG.rgb(C.teal), gR = PG.rgb(C.rose), rs = playing ? 9 : 5;
        heat(ctx, v, `gan|${ganM.it}|${ganM.optG.t}|${rs}|${f.w}x${f.h}`, rs, (x, y) => ganM.d([x, y]), d => { const c = d > 0.5 ? gT : gR; return [c[0], c[1], c[2], Math.round(Math.min(1, Math.abs(d - 0.5) * 2) * 110)]; });
      } else if (m === 'kde' && X.length) {
        const pc = PG.rgb(C.orange);
        heat(ctx, v, `kde|${dataVer}|${st.h}|${f.w}x${f.h}`, 6, (x, y) => Math.exp(A.kdeLogDensity(X, st.h, [x, y])), (val, mx) => [pc[0], pc[1], pc[2], Math.round(150 * Math.pow(val / mx, 0.55))]);
      } else if (m === 'diff' && X.length) {
        const pc = PG.rgb(C.purple), hb = st.score === 'smooth' ? st.bw : 0, t = curT(st.k) === 0 && hb === 0 ? 1 : curT(st.k), rs = playing ? 10 : 7;   // the exact density at t = 0 is a set of spikes: show t = 1
        heat(ctx, v, `pt|${dataVer}|${t}|${st.T}|${st.sched}|${hb}|${rs}|${f.w}x${f.h}`, rs, (x, y) => Math.exp(A.mixLogDensity(X, sch.abar[t], hb, [x, y])), (val, mx) => [pc[0], pc[1], pc[2], Math.round(95 * Math.pow(val / mx, 0.5))]);
      }
      frame(ctx, v, C);
      // the target samples, faint (in the forward process they are the moving particles)
      const faint = PG.rgba(C.slate, C.dark ? 0.55 : 0.4);
      if (!(m === 'diff' && st.proc === 'fwd')) X.forEach(x => dot(ctx, v, x, 2.3, faint));
      // method overlays
      if (m === 'gmm' && gmm) {
        gmm.means.forEach((mu, k) => {
          const col = C.P[k % 8];
          for (const kk of [1, 2]) { PG.ellipse(ctx, v, mu, gmm.covs[k], kk); ctx.strokeStyle = PG.rgba(col, kk === 1 ? 0.95 : 0.45); ctx.lineWidth = kk === 1 ? 2 : 1.2; ctx.stroke(); }
          const px = v.X(mu[0]), py = v.Y(mu[1]); ctx.beginPath(); ctx.moveTo(px - 5, py - 5); ctx.lineTo(px + 5, py + 5); ctx.moveTo(px + 5, py - 5); ctx.lineTo(px - 5, py + 5); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.2; ctx.stroke();
        });
      }
      if (m === 'diff' && st.field && X.length && curAb() < 1) drawField(ctx, v, C);
      if (st.mx === 'showdown') drawPairs(ctx, v, C);
      // generated samples
      if (m === 'gan' && st.arrows && X.length) gen.forEach((g, i) => { if (i % 2) return; const e = ganM.genGrad(g.x), s = 0.6 / Math.max(0.05, Math.hypot(e.grad[0], e.grad[1]) ** 0.5); const d = [-e.grad[0] * s * 0.25, -e.grad[1] * s * 0.25]; if (Math.hypot(d[0], d[1]) * v.sx < 3) return; PG.arrow(ctx, v.X(g.x[0]), v.Y(g.x[1]), v.X(g.x[0] + d[0]), v.Y(g.x[1] + d[1]), { color: PG.rgba(C.ink, 0.55), lw: 1.1, head: 4.5 }); });
      gen.forEach(g => {
        const col = m === 'gmm' ? C.P[g.comp % 8] : m === 'kde' ? C.orange : (m === 'gan' || m === 'vae') && g.z ? zcolor(g.z, C) : st.proc === 'fwd' ? C.slate : C.blue;
        dot(ctx, v, g.x, 3.1, col, PG.rgba(C.surface, 0.85));
      });
      // the selection
      if (sel && !mixOn()) drawSelection(ctx, v, C, sel);
      if (mixOn()) drawFocus(ctx, v, C);
      if (latentPick && (m === 'vae' || m === 'gan')) { const x = m === 'vae' ? vaeM.decode(latentPick) : ganM.gen(latentPick); dot(ctx, v, x, 6, zcolor(latentPick, C), C.ink); PG.text(ctx, 'decoded z', v.X(x[0]) + 9, v.Y(x[1]) - 9, { C, size: 11, halo: true }); }
      // labels
      const lab = m === 'diff' ? `${st.proc === 'rev' ? 'Reverse' : 'Forward'} · t = ${curT(st.k)} / ${st.T} · √ᾱ = ${F(Math.sqrt(curAb()), 3)}` : m === 'gan' ? 'Background: D(x) (teal: "real", rose: "fake")' : m === 'kde' ? `KDE density, h = ${F(st.h, 3)}` : m === 'gmm' ? `K = ${gmm ? gmm.means.length : 0}, EM iteration ${gmmIt}` : `VAE samples${st.dnoise ? ' (decoder mean + noise)' : ' (decoder means)'}`;
      PG.text(ctx, lab, 10, 14, { C, size: 12, bold: true, halo: true });
      if (m === 'diff' && st.score === 'oracle' && st.proc === 'rev') PG.text(ctx, 'Exact oracle: the score of the training points themselves', 10, 31, { C, size: 11, halo: true, color: C.rose });
      if (!X.length) PG.text(ctx, loading ? `Loading ${loading}…` : st.target === 'draw' ? 'Choose Paint, then drag here to draw training points' : 'No training points', f.w / 2, f.h / 2, { C, align: 'center', size: 13, halo: true, color: C.ink2 });
      drawTop(); drawChart();
    }
    function drawField(ctx, v, C) {
      const ab = curAb(), mdl = scoreModel(), n = 17, pts = [];
      for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const x = [BOX.x0 + (i + 0.5) * (BOX.x1 - BOX.x0) / n, BOX.y0 + (j + 0.5) * (BOX.y1 - BOX.y0) / n]; pts.push([x, mdl.score(x, ab)]); }
      const mags = pts.map(p => Math.hypot(p[1][0], p[1][1])).sort((a, b) => a - b), ref = mags[Math.floor(0.9 * mags.length)] || 1, cell = (BOX.x1 - BOX.x0) / n;
      pts.forEach(([x, s]) => { const mg = Math.hypot(s[0], s[1]); if (!(mg > 0)) return; const len = 0.85 * cell * Math.min(1, mg / ref); PG.arrow(ctx, v.X(x[0]), v.Y(x[1]), v.X(x[0] + s[0] / mg * len), v.Y(x[1] + s[1] / mg * len), { color: PG.rgba(C.teal, 0.5 + 0.4 * Math.min(1, mg / ref)), lw: 1.3, head: 4.5 }); });
    }
    function drawSelection(ctx, v, C, sel) {
      const m = st.method;
      if (sel.kind === 'gen' && gen[sel.id]) {
        const g = gen[sel.id];
        if (m === 'kde') { const s = X[g.src]; if (s) { ctx.beginPath(); ctx.arc(v.X(s[0]), v.Y(s[1]), st.h * v.sx, 0, 7); ctx.strokeStyle = C.orange; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.5; ctx.stroke(); ctx.setLineDash([]); PG.arrow(ctx, v.X(s[0]), v.Y(s[1]), v.X(g.x[0]), v.Y(g.x[1]), { color: C.ink, lw: 1.6, head: 6 }); ring(ctx, v, s, 5, C.ink); } }
        if (m === 'gmm' && gmm) { PG.ellipse(ctx, v, gmm.means[g.comp], gmm.covs[g.comp], 1); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.5; ctx.stroke(); }
        if (m === 'gan') { const e = ganM.genGrad(g.x), s = 0.35 / Math.max(1e-9, Math.hypot(e.grad[0], e.grad[1])); PG.arrow(ctx, v.X(g.x[0]), v.Y(g.x[1]), v.X(g.x[0] - e.grad[0] * s), v.Y(g.x[1] - e.grad[1] * s), { color: C.ink, lw: 2.4, head: 8 }); }
        if (m === 'vae' && st.dnoise) { PG.arrow(ctx, v.X(g.mean[0]), v.Y(g.mean[1]), v.X(g.x[0]), v.Y(g.x[1]), { color: C.ink, lw: 1.4, head: 5 }); dot(ctx, v, g.mean, 3, null, C.ink); }
        ring(ctx, v, g.x, 7.5, C.ink);
      }
      if (sel.kind === 'part' && res) drawPath(ctx, v, C, res, sel.id, C.blue);
      if (sel.kind === 'data' && X[sel.id]) {
        const x = X[sel.id];
        if (m === 'kde') { ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), st.h * v.sx, 0, 7); ctx.arc(v.X(x[0]), v.Y(x[1]), 2 * st.h * v.sx, 0, 7); ctx.strokeStyle = C.orange; ctx.lineWidth = 1.4; ctx.stroke(); }
        if (m === 'vae') { const e = vaeExplain(x, sel.id); dot(ctx, v, e.xh, 4, C.purple, C.ink); PG.arrow(ctx, v.X(x[0]), v.Y(x[1]), v.X(e.xh[0]), v.Y(e.xh[1]), { color: C.purple, lw: 1.8, head: 6 }); }
        if (m === 'diff' && st.proc === 'fwd') { const xt = dataPos(sel.id); ctx.beginPath(); ctx.moveTo(v.X(x[0]), v.Y(x[1])); ctx.lineTo(v.X(xt[0]), v.Y(xt[1])); ctx.strokeStyle = C.ink; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.4; ctx.stroke(); ctx.setLineDash([]); dot(ctx, v, x, 3.5, C.ink); ring(ctx, v, xt, 7.5, C.ink); }
        else ring(ctx, v, x, 7, C.ink);
      }
      if (sel.kind === 'comp' && gmm && gmm.means[sel.id]) { for (const kk of [1, 2]) { PG.ellipse(ctx, v, gmm.means[sel.id], gmm.covs[sel.id], kk); ctx.strokeStyle = C.ink; ctx.lineWidth = 3 - kk; ctx.stroke(); } }
      if (sel.kind === 'q') {
        const px = v.X(sel.x[0]), py = v.Y(sel.x[1]);
        if (m === 'diff' && curAb() < 1 && X.length) { const s = scoreModel().score(sel.x, curAb()), mg = Math.hypot(s[0], s[1]) || 1; PG.arrow(ctx, px, py, v.X(sel.x[0] + s[0] / mg * 0.4), v.Y(sel.x[1] + s[1] / mg * 0.4), { color: C.teal, lw: 2.6, head: 8 }); if (st.score !== 'net') { const e = A.mixScore(X, curAb(), st.score === 'smooth' ? st.bw : 0, sel.x); dot(ctx, v, e.mean0, 4, C.teal, C.ink); } }
        if (m === 'gan') { const e = ganM.genGrad(sel.x), s = 0.35 / Math.max(1e-9, Math.hypot(e.grad[0], e.grad[1])); PG.arrow(ctx, px, py, v.X(sel.x[0] - e.grad[0] * s), v.Y(sel.x[1] - e.grad[1] * s), { color: C.ink, lw: 2.2, head: 7 }); }
        ctx.beginPath(); ctx.arc(px, py, 8, 0, 7); ctx.fillStyle = PG.rgba(C.surface, 0.8); ctx.fill(); ctx.strokeStyle = C.purple; ctx.lineWidth = 2.2; ctx.stroke();
        PG.text(ctx, '?', px, py + 0.5, { C, bold: true, size: 11, align: 'center', color: C.purple });
      }
    }
    // the whole reverse path of one particle, with its score arrows; the current step is ringed
    function drawPath(ctx, v, C, R, i, col) {
      if (!R || !R.path[0][i]) return;
      ctx.beginPath(); R.path.forEach((p, k) => { const x = p[i]; k ? ctx.lineTo(v.X(x[0]), v.Y(x[1])) : ctx.moveTo(v.X(x[0]), v.Y(x[1])); });
      ctx.strokeStyle = PG.rgba(C.ink, 0.75); ctx.lineWidth = 1.6; ctx.stroke();
      const mx = Math.max(1e-9, ...R.eps.map((E, k) => Math.hypot(E[i][0], E[i][1]) / Math.sqrt(1 - R.coef[k].abT) * (1 - R.coef[k].abT)));
      R.path.forEach((p, k) => {
        const x = p[i]; dot(ctx, v, x, 2.2, PG.mix(C.slate, col, k / Math.max(1, R.path.length - 1)));
        if (k < R.eps.length) { const c = R.coef[k], e = R.eps[k][i], s = [-e[0] / Math.sqrt(1 - c.abT), -e[1] / Math.sqrt(1 - c.abT)], len = (1 - c.abT) * 0.45 / mx; if (R.path.length <= 60 || k % Math.ceil(R.path.length / 60) === 0) PG.arrow(ctx, v.X(x[0]), v.Y(x[1]), v.X(x[0] + s[0] * len), v.Y(x[1] + s[1] * len), { color: PG.rgba(C.teal, 0.85), lw: 1.2, head: 4 }); }
      });
      const kk = R === res ? Math.min(st.k, R.path.length - 1) : Math.round(st.k / Math.max(1, res.path.length - 1) * (R.path.length - 1));
      ring(ctx, v, R.path[kk][i], 7.5, C.ink);
      dot(ctx, v, R.path[0][i], 3.5, null, C.ink2);
    }

    /* ---------- the linked view (top right) ---------- */
    function drawTop() {
      if (!cvTop.visible()) return;
      const C = PG.col(), m = st.method, sel = mixOn() ? focusSel() : insp.active();
      const latent = m === 'gan' || m === 'vae';
      const { f, v } = box(cvTop, latent ? ZBOX : BOX), ctx = f.ctx;
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h);
      let cap = '';
      if (m === 'gmm') {
        cap = 'Soft assignments (E step)';
        frame(ctx, v, C);
        if (gmm) {
          const R = A.gmmLogResp(X, gmm), pal = C.P.map(PG.rgb);
          X.forEach((x, i) => { const rr = R[i].l.map(Math.exp), c = [0, 0, 0]; rr.forEach((p, k) => { const q = pal[k % 8]; c[0] += p * q[0]; c[1] += p * q[1]; c[2] += p * q[2]; }); dot(ctx, v, x, 3.2, `rgb(${c.map(Math.round).join(',')})`, PG.rgba(C.ink, 0.25)); });
        }
        if (sel && sel.kind === 'data' && X[sel.id]) ring(ctx, v, X[sel.id], 7, C.ink);
      } else if (m === 'kde') {
        cap = 'One kernel of width h per point';
        frame(ctx, v, C);
        ctx.strokeStyle = PG.rgba(C.orange, 0.35); ctx.lineWidth = 1;
        X.forEach((x, i) => { if (i % 3) return; ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), st.h * v.sx, 0, 7); ctx.stroke(); });
        X.forEach(x => dot(ctx, v, x, 2, C.ink2));
        if (sel && sel.kind === 'data' && X[sel.id]) ring(ctx, v, X[sel.id], 7, C.ink);
      } else if (latent) {
        cap = m === 'vae' ? 'Latent z · dark: encoder means · click to decode' : 'Latent z · click to map one z';
        frame(ctx, v, C, ZBOX);
        for (const r of [1, 2]) { ctx.beginPath(); ctx.arc(v.X(0), v.Y(0), r * v.sx, 0, 7); ctx.strokeStyle = PG.rgba(C.ink2, 0.5); ctx.setLineDash([4, 4]); ctx.lineWidth = 1; ctx.stroke(); ctx.setLineDash([]); }
        if (m === 'vae') {
          gen.forEach(g => dot(ctx, v, g.z, 2, zcolor(g.z, C)));
          X.forEach(x => { const e = vaeM.encode(x); dot(ctx, v, e.mu, 2.2, PG.rgba(C.ink, 0.6)); });
          if (sel && (sel.kind === 'data' || (sel.kind === 'q'))) { const x = sel.kind === 'data' ? X[sel.id] : sel.x; if (x) { const e = vaeExplain(x, sel.kind === 'data' ? sel.id : 0); ctx.beginPath(); ctx.ellipse(v.X(e.mu[0]), v.Y(e.mu[1]), Math.max(1, e.sd[0] * v.sx), Math.max(1, e.sd[1] * v.sx), 0, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.6; ctx.stroke(); dot(ctx, v, e.z, 4, C.purple, C.ink); } }
          if (sel && sel.kind === 'gen' && gen[sel.id]) ring(ctx, v, gen[sel.id].z, 7, C.ink);
        } else {
          gen.forEach(g => dot(ctx, v, g.z, 2.8, zcolor(g.z, C)));
          if (sel && sel.kind === 'gen' && gen[sel.id]) ring(ctx, v, gen[sel.id].z, 7, C.ink);
        }
        if (latentPick) { dot(ctx, v, latentPick, 5.5, zcolor(latentPick, C), C.ink); }
      } else {   // diffusion
        frame(ctx, v, C);
        if (st.proc === 'rev' && resB) {
          const kb = Math.round(st.k / Math.max(1, res.path.length - 1) * (resB.path.length - 1));
          const ck = cmpKind();
          cap = (st.mx === 'showdown' ? 'Run B: ' : '') + (ck === 'sampler' ? `${resB.sampler === 'ddim' ? 'DDIM' : 'DDPM'}, same start` : ck === 'score' ? `${SCORE[scoreB()]}, same start` : `${resB.ts.length - 1} steps, same start`);
          X.forEach(x => dot(ctx, v, x, 1.8, PG.rgba(C.slate, 0.4)));
          resB.path[kb].forEach(x => dot(ctx, v, x, 2.6, C.orange, PG.rgba(C.surface, 0.8)));
          if (sel && sel.kind === 'part') drawPath(ctx, v, C, resB, sel.id, C.orange);
          const EB = kb === resB.path.length - 1 && Xe.length ? A.energy(resB.final, Xe) : NaN;
          PG.text(ctx, `t = ${resB.ts[kb]}${isFinite(EB) ? ` · energy ${F(EB, 4)}` : ''}`, f.w - 8, f.h - 12, { C, size: 11, align: 'right', bold: true, halo: true });
        } else {
          cap = 'Denoiser\'s guess x̂₀';
          X.forEach(x => dot(ctx, v, x, 1.8, PG.rgba(C.slate, 0.4)));
          const x0 = denoised();
          x0.forEach(x => { if (Math.abs(x[0]) < 4 && Math.abs(x[1]) < 4) dot(ctx, v, x, 2.6, C.green, PG.rgba(C.surface, 0.8)); });
          if (sel && (sel.kind === 'part' || sel.kind === 'data') && x0[sel.id]) ring(ctx, v, x0[sel.id], 7, C.ink);
        }
      }
      if (!X.length) PG.text(ctx, 'No training points', f.w / 2, f.h / 2, { C, align: 'center', size: 12, halo: true, color: C.ink2 });
      if (capTop.textContent !== cap) capTop.textContent = cap;
    }
    // x0^ = (x_t - sqrt(1 - abar) eps^) / sqrt(abar) for each particle at the current step
    function denoised() {
      if (st.method !== 'diff' || !X.length) return [];
      if (st.proc === 'rev') { if (!res) return []; const k = Math.min(st.k, res.x0s.length - 1); return st.k >= res.x0s.length ? res.path[res.path.length - 1] : res.x0s[k]; }
      const ab = curAb(); if (ab >= 1) return X;
      const mdl = scoreModel();
      return gen.map(g => { const e = mdl.eps(g.x, ab); return [(g.x[0] - Math.sqrt(1 - ab) * e[0]) / Math.sqrt(ab), (g.x[1] - Math.sqrt(1 - ab) * e[1]) / Math.sqrt(ab)]; });
    }

    /* ---------- charts (bottom right) ---------- */
    function plot(ctx, C, bx, o) {
      const { x, y, w, h } = bx, pl = 34, pb = 18, pt = 8, pr = 8, X0 = x + pl, X1 = x + w - pr, Y0 = y + h - pb, Y1 = y + pt;
      const xs = o.series.flatMap(s => s.d.map(p => p[0])), ys = o.series.flatMap(s => s.d.map(p => p[1])).filter(isFinite);
      const xmin = o.xmin != null ? o.xmin : Math.min(...xs), xmax = o.xmax != null ? o.xmax : Math.max(...xs);
      let ymin = o.ymin != null ? o.ymin : Math.min(...ys), ymax = o.ymax != null ? o.ymax : Math.max(...ys);
      if (!isFinite(ymin) || !isFinite(ymax)) { ymin = 0; ymax = 1; }
      if (ymax - ymin < 1e-9) { ymax += 0.5; ymin -= 0.5; }
      const lx = v => (o.logx ? Math.log(v) : v), px = v => X0 + (lx(v) - lx(xmin)) / Math.max(1e-12, lx(xmax) - lx(xmin)) * (X1 - X0), py = v => Y0 - (v - ymin) / (ymax - ymin) * (Y0 - Y1);
      ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X0, Y1); ctx.lineTo(X0, Y0); ctx.lineTo(X1, Y0); ctx.stroke();
      (o.hlines || []).forEach(([v, col, lab]) => { if (v < ymin || v > ymax) return; ctx.strokeStyle = col; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(X0, py(v)); ctx.lineTo(X1, py(v)); ctx.stroke(); ctx.setLineDash([]); if (lab) PG.text(ctx, lab, X1 - 2, py(v) - 6, { C, size: 9.5, align: 'right', color: col }); });
      o.series.forEach(s => { ctx.beginPath(); let on = false; s.d.forEach(p => { if (!isFinite(p[1])) return; const X_ = px(p[0]), Y_ = py(Math.max(ymin, Math.min(ymax, p[1]))); on ? ctx.lineTo(X_, Y_) : ctx.moveTo(X_, Y_); on = true; }); ctx.strokeStyle = s.color; ctx.lineWidth = s.lw || 1.8; ctx.setLineDash(s.dash || []); ctx.stroke(); ctx.setLineDash([]); });
      (o.marks || []).forEach(([v, col]) => { ctx.strokeStyle = col; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(px(v), Y1); ctx.lineTo(px(v), Y0); ctx.stroke(); });
      (o.ticks || []).forEach(v => { ctx.strokeStyle = C.ink2; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(px(v), Y0); ctx.lineTo(px(v), Y0 + 3); ctx.stroke(); });
      PG.text(ctx, F(ymax, 2), X0 - 3, Y1 + 3, { C, size: 9.5, align: 'right', color: C.ink2 }); PG.text(ctx, F(ymin, 2), X0 - 3, Y0 - 3, { C, size: 9.5, align: 'right', color: C.ink2 });
      PG.text(ctx, o.xlab || '', (X0 + X1) / 2, Y0 + 11, { C, size: 9.5, align: 'center', color: C.ink2 });
      PG.text(ctx, o.left || '', X0 + 2, Y0 + 11, { C, size: 9.5, color: C.ink2 }); PG.text(ctx, o.right || '', X1, Y0 + 11, { C, size: 9.5, align: 'right', color: C.ink2 });
      let lx0 = X0 + 6; (o.series).forEach(s => { if (!s.name) return; PG.text(ctx, s.name, lx0, Y1 + 6, { C, size: 10, color: s.color, bold: true }); ctx.font = `700 10px ${C.font}`; lx0 += ctx.measureText(s.name).width + 10; });
    }
    const smooth = (a, k) => { const out = []; let s = a.length ? a[0] : 0; a.forEach((v, i) => { s = i ? k * s + (1 - k) * v : v; out.push(s); }); return out; };
    const thin = (h, key, n) => { const step = Math.max(1, Math.floor(h.length / (n || 300))), sm = smooth(h.map(e => e[key]), 0.95), out = []; for (let i = 0; i < h.length; i += step) out.push([h[i].it, sm[i]]); return out; };
    function drawChart() {
      if (!cvBot.visible()) return;
      const C = PG.col(), f = cvBot.fit(), ctx = f.ctx, m = st.method, W = f.w, H = f.h, top = 18;
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, W, H);
      const bx = { x: 0, y: top, w: W, h: H - top };
      let cap = '';
      if (m === 'gmm') {
        cap = 'Log-likelihood per EM iteration';
        if (gmmLL.length) plot(ctx, C, bx, { series: [{ d: gmmLL.map((v, i) => [i, v]), color: C.blue, name: 'log-likelihood / point' }], xlab: 'EM iteration', left: '0', right: String(gmmLL.length - 1), xmin: 0, xmax: Math.max(1, gmmLL.length - 1) });
      } else if (m === 'kde') {
        cap = 'Energy distance vs h';
        if (!kdeCurve && X.length) { const hs = []; for (let i = 0; i <= 18; i++) hs.push(0.01 * Math.pow(80, i / 18)); kdeCurve = hs.map(h => [h, A.energy(A.kdeSample(X, h, bank).map(s => s.x), Xe)]); }
        if (kdeCurve) plot(ctx, C, bx, { series: [{ d: kdeCurve, color: C.orange, name: 'energy distance' }], logx: true, xlab: 'bandwidth h (log scale)', left: '0.01', right: '0.8', marks: [[st.h, C.ink]], ymin: 0, hlines: isFinite(Eref) ? [[Eref, C.ink2, 'fresh target sample']] : [] });
      } else if (m === 'gan') {
        cap = 'Losses (dashed: equilibrium)';
        if (ganM.hist.length > 1) plot(ctx, C, bx, { series: [{ d: thin(ganM.hist, 'lossD'), color: C.teal, name: 'D loss' }, { d: thin(ganM.hist, 'lossG'), color: C.rose, name: 'G loss' }], xlab: 'discriminator step', ymin: st.loss === 'mm' ? -2 : 0, ymax: st.loss === 'mm' ? 2 : 3, hlines: [[Math.log(4), C.teal, 'log 4'], [st.loss === 'mm' ? -Math.log(2) : Math.log(2), C.rose, st.loss === 'mm' ? '−log 2' : 'log 2']] });
        else PG.text(ctx, 'Press Train to start', W / 2, H / 2, { C, align: 'center', color: C.ink2 });
      } else if (m === 'vae') {
        cap = 'Reconstruction, KL, −ELBO';
        if (vaeM.hist.length > 1) { const nelbo = vaeM.hist.map(e => ({ it: e.it, v: -e.elbo })); const ser = [{ d: thin(vaeM.hist, 'rec'), color: C.blue, name: 'reconstruction' }, { d: thin(vaeM.hist, 'kl'), color: C.gold, name: 'KL' }, { d: thin(nelbo, 'v'), color: C.purple, name: '−ELBO' }]; const tail = ser.flatMap(q => q.d.slice(Math.floor(q.d.length * 0.3)).map(p => p[1])); plot(ctx, C, bx, { series: ser, xlab: 'training step', ymin: Math.min(0, ...tail), ymax: Math.max(1, 1.15 * Math.max(...tail)) }); }
        else PG.text(ctx, 'Press Train to start', W / 2, H / 2, { C, align: 'center', color: C.ink2 });
      } else {
        const split = st.score === 'net' && W > 260, b1 = split ? { x: 0, y: top, w: W * 0.55, h: H - top } : bx;
        cap = split ? 'Schedule · training loss' : 'Noise schedule';
        const d1 = [], d2 = [], d3 = [], bm = Math.max(...sch.beta);
        for (let t = 0; t <= st.T; t++) { d1.push([t, Math.sqrt(sch.abar[t])]); d2.push([t, Math.sqrt(1 - sch.abar[t])]); d3.push([t, sch.beta[t] / bm]); }
        plot(ctx, C, b1, { series: [{ d: d1, color: C.blue, name: '√ᾱ' }, { d: d2, color: C.orange, name: '√(1−ᾱ)' }, { d: d3, color: C.slate, dash: [3, 3], lw: 1.2, name: 'β / max β' }], xmin: 0, xmax: st.T, ymin: 0, ymax: 1, xlab: 't', left: '0', right: String(st.T), marks: [[curT(st.k), C.ink]], ticks: st.proc === 'rev' && res && res.ts.length <= 60 ? res.ts : [] });
        if (split) { const b2 = { x: W * 0.55, y: top, w: W * 0.45, h: H - top }; if (netM && netM.hist.length > 1) plot(ctx, C, b2, { series: [{ d: thin(netM.hist, 'loss'), color: C.green, name: 'loss' }], ymin: 0, xlab: 'training step', hlines: [[2, C.ink2, 'guess 0']] }); else PG.text(ctx, 'not trained yet', W * 0.77, H / 2, { C, align: 'center', size: 11, color: C.ink2 }); }
      }
      if (capBot.textContent !== cap) capBot.textContent = cap;
    }

    /* ---------- pointer ---------- */
    const hitMain = p => {
      const { v } = box(cvMain), m = st.method; let best = null, bd = 9;
      const consider = (kind, id, x) => { if (!x) return; const d = Math.hypot(v.X(x[0]) - p.x, v.Y(x[1]) - p.y); if (d < bd) { bd = d; best = { kind, id }; } };
      if (m === 'gmm' && gmm) gmm.means.forEach((mu, k) => consider('comp', k, mu));
      if (best) return best;
      if (m === 'diff' && st.proc === 'fwd') X.forEach((_, i) => consider('data', i, dataPos(i)));
      else { gen.forEach((g, i) => consider(m === 'diff' ? 'part' : 'gen', i, g.x)); bd = Math.min(bd, best ? bd - 1.5 : 9); X.forEach((x, i) => consider('data', i, x)); }
      return best;
    };
    const toData = (c, p, B) => { const { v } = box(c, B); return [v.ix(p.x), v.iy(p.y)]; };
    const inBox = (x, B) => x[0] >= B.x0 && x[0] <= B.x1 && x[1] >= B.y0 && x[1] <= B.y1;
    function paintAt(p) {
      const x = toData(cvMain, p);
      if (!inBox(x, BOX)) return;
      if (st.mode === 'paint') {
        if (lastPaint && Math.hypot(x[0] - lastPaint[0], x[1] - lastPaint[1]) < 0.05) return;
        lastPaint = x; X.push([x[0] + 0.03 * paintR.normal(), x[1] + 0.03 * paintR.normal()]);
      } else { const { v } = box(cvMain); X = X.filter(t => Math.hypot(v.X(t[0]) - p.x, v.Y(t[1]) - p.y) > 12); }
      draw();
    }
    const offs = [];
    offs.push(PG.pointer(cvMain.el, {
      down: p => { if (mixOn() || st.mode === 'inspect' || st.target !== 'draw') return false; runner.stop(); ptDrag = true; lastPaint = null; paintAt(p); return true; },
      drag: p => { if (ptDrag) paintAt(p); },
      up: () => { if (ptDrag) { ptDrag = false; dataChanged(false); } },
      click: p => {
        if (mixOn()) { const i = hitFocus(p); if (i != null) setFocus(i); return; }   // in a mode a click picks the particle to follow
        if (st.mode !== 'inspect' && st.target === 'draw') return;
        const h = hitMain(p), x = toData(cvMain, p);
        if (h) insp.toggle(h); else if (inBox(x, BOX)) insp.toggle({ kind: 'q', id: x.map(a => a.toFixed(3)).join(','), x });
        draw();
      },
      hover: p => { if (mixOn()) { cvMain.el.style.cursor = hitFocus(p) != null ? 'pointer' : 'default'; return; } if (st.mode !== 'inspect' && st.target === 'draw') { cvMain.el.style.cursor = 'crosshair'; return; } const h = hitMain(p), x = toData(cvMain, p); cvMain.el.style.cursor = h ? 'pointer' : 'crosshair'; insp.hover(h || (inBox(x, BOX) ? { kind: 'q', id: x.map(a => a.toFixed(2)).join(','), x } : null)); if (!insp.pinned) drawSoon(); },
      leave: () => { if (!mixOn()) { insp.hover(null); drawSoon(); } }
    }));
    const hitTop = p => {
      const m = st.method;
      if (m === 'gan' || m === 'vae') { const z = toData(cvTop, p, ZBOX); return inBox(z, ZBOX) ? { kind: 'z', id: z.map(a => a.toFixed(3)).join(','), z } : null; }
      const { v } = box(cvTop); let best = null, bd = 9;
      const pts = m === 'diff' ? (st.proc === 'rev' && resB ? resB.path[Math.round(st.k / Math.max(1, res.path.length - 1) * (resB.path.length - 1))] : denoised()) : X;
      pts.forEach((x, i) => { const d = Math.hypot(v.X(x[0]) - p.x, v.Y(x[1]) - p.y); if (d < bd) { bd = d; best = i; } });
      if (best == null) { const x = toData(cvTop, p); return m === 'kde' && inBox(x, BOX) ? { kind: 'q', id: x.map(a => a.toFixed(3)).join(','), x } : null; }
      return { kind: m === 'diff' ? (st.proc === 'rev' ? 'part' : 'data') : 'data', id: best };
    };
    offs.push(PG.pointer(cvTop.el, {
      click: p => { const h = hitTop(p); if (mixOn()) { if (h && h.id != null && st.method === 'diff') setFocus(h.id); return; } if (h && h.kind === 'z') { latentPick = h.z; insp.pin(h); } else if (h) insp.toggle(h); draw(); },
      hover: p => { const h = hitTop(p); cvTop.el.style.cursor = h ? 'pointer' : 'default'; if (mixOn()) return; insp.hover(h); if (!insp.pinned) drawSoon(); },
      leave: () => { if (!mixOn()) { insp.hover(null); drawSoon(); } }
    }));
    cvMain.el.addEventListener('keydown', e => {
      if (hidden()) return;   // a guess is open: the step stays where the question is
      if (st.method === 'diff' && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) { e.preventDefault(); runner.stop(); stopStory(); const end = st.proc === 'rev' ? (res ? res.ts.length - 1 : 0) : st.T; st.k = M.clamp(st.k + (e.key === 'ArrowRight' ? 1 : -1), 0, end); kf = st.k; if (sScrub) sScrub.set(st.k, true); update(true); }
      else if (e.key === 'Enter' && gen.length && !mixOn()) { e.preventDefault(); insp.pin({ kind: st.method === 'diff' ? (st.proc === 'rev' ? 'part' : 'data') : 'gen', id: 0 }); draw(); }
    });
    let dsoon = 0;
    const drawSoon = () => { cancelAnimationFrame(dsoon); dsoon = requestAnimationFrame(draw); };
    function update(refresh) { computeGen(); metrics(); draw(); runInfo(); save(); renderPanel(); if (refresh) insp.refresh(); }

    /* ---------- explain modes: Detective, Step by step, Showdown, Guess first (all about diffusion) ---------- */
    // The focus is the particle the student follows (reverse process) or the training point being noised (forward).
    // It lives in st.f, apart from the Inspector's pin, which holds the diagram box being explained.
    const hidden = () => st.mx === 'guess' && st.guess == null;
    const focusSel = () => (hidden() || st.method !== 'diff' ? null : { kind: st.proc === 'rev' ? 'part' : 'data', id: st.f });
    const lastIx = () => (res ? res.path.length - 1 : 0);
    function hitFocus(p) {
      if (st.method !== 'diff') return null;
      const { v } = box(cvMain); let best = null, bd = 14;
      gen.forEach((g, i) => { const d = Math.hypot(v.X(g.x[0]) - p.x, v.Y(g.x[1]) - p.y); if (d < bd) { bd = d; best = i; } });
      return best;
    }
    function setFocus(i) {
      stopStory(); st.f = i; st.rev = -1;
      if (st.mx === 'guess') { runner.stop(); setK(guessStep()); st.gkey = ''; }
      insp.pin(null); save(); renderPanel(); draw(); insp.refresh();
    }
    function setK(k) { st.k = k; kf = k; if (sScrub) sScrub.set(k, true); computeGen(); metrics(); runInfo(); save(); }
    // the step shown for run R: the current step of run A, or the matching step of run B; at t = 0 the last step taken
    function stepK(R) {
      const k = R === res ? st.k : Math.round(st.k / Math.max(1, lastIx()) * (R.path.length - 1));
      return Math.max(0, Math.min(k, R.path.length - 2));
    }
    function stepInfo(R, i) {
      if (!R || R.path.length < 2 || !R.path[0][i]) return null;
      const k = stepK(R), c = R.coef[k], x = R.path[k][i], e = R.eps[k][i], z = R.zs[k][i];
      return Object.assign({ R, k, i, c, x, e, z, nx: R.path[k + 1][i], sampler: R.sampler, score: R === resB && cmpKind() === 'score' ? scoreB() : st.score }, A.stepParts(R.sampler, c, x, e, z));
    }
    function fwdInfo(i) {
      const x0 = X[i]; if (!x0) return null;
      const t = curT(st.k), ab = sch.abar[t], ep = fwdEps[i] || [0, 0], p = A.fwdParts(x0, ep, ab);
      const eh = ab < 1 ? scoreModel().eps(p.sum, ab) : null;
      const x0h = eh ? [(p.sum[0] - p.b * eh[0]) / p.a, (p.sum[1] - p.b * eh[1]) / p.a] : x0.slice();
      return Object.assign({ i, t, ab, x0, ep, eh, x0h, loss: eh ? (eh[0] - ep[0]) ** 2 + (eh[1] - ep[1]) ** 2 : NaN }, p);
    }
    // the boxes in the order the computation runs (the replay walks through them)
    const seq = () => (st.proc === 'fwd' ? ['f_x0', 'f_sch', 'f_sig', 'f_eps', 'f_noi', 'f_xt', 'f_net', 'f_x0h', 'f_loss']
      : res && res.sampler === 'ddim' ? ['xt', 'net', 'eps', 'x0', 'sch', 'mean', 'next'] : ['xt', 'net', 'eps', 'x0', 'sch', 'mean', 'noise', 'next']);
    // in a replay, the boxes not reached yet are faint (and their pieces are not drawn on the plane)
    const reached = id => st.mx !== 'story' || seq().indexOf(id) <= st.rev;

    /* the plane in a mode: the focus particle's path and the pieces of the current step */
    function drawFocus(ctx, v, C) {
      if (st.method !== 'diff' || !X.length) return;
      const i = st.f, lbl = (s, x, col) => PG.text(ctx, s, v.X(x[0]) + 9, v.Y(x[1]) - 10, { C, size: 11, bold: true, halo: true, color: col });
      if (st.proc === 'fwd') {
        const I = fwdInfo(i); if (!I) return;
        if (reached('f_x0')) { dot(ctx, v, I.x0, 4, C.ink); lbl('x₀', I.x0, C.ink); }
        if (reached('f_sig')) { ctx.setLineDash([4, 3]); PG.arrow(ctx, v.X(I.x0[0]), v.Y(I.x0[1]), v.X(I.signal[0]), v.Y(I.signal[1]), { color: C.blue, lw: 1.6, head: 6 }); ctx.setLineDash([]); dot(ctx, v, I.signal, 3.5, C.blue); }
        if (reached('f_noi')) PG.arrow(ctx, v.X(I.signal[0]), v.Y(I.signal[1]), v.X(I.sum[0]), v.Y(I.sum[1]), { color: C.orange, lw: 2, head: 7 });
        if (reached('f_xt')) { ring(ctx, v, I.sum, 7.5, C.ink); lbl('xₜ', I.sum, C.ink); }
        if (reached('f_x0h') && I.eh && Math.abs(I.x0h[0]) < 4 && Math.abs(I.x0h[1]) < 4) { dot(ctx, v, I.x0h, 4.5, C.green, C.ink); lbl('x̂₀', I.x0h, C.green); }
        return;
      }
      if (!res || !res.path[0][i]) return;
      const last = lastIx(), k = Math.min(st.k, last), hid = hidden();
      const line = (a, b, col, lw, dash) => { ctx.beginPath(); for (let j = a; j <= b; j++) { const x = res.path[j][i]; j === a ? ctx.moveTo(v.X(x[0]), v.Y(x[1])) : ctx.lineTo(v.X(x[0]), v.Y(x[1])); } ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.setLineDash(dash || []); ctx.stroke(); ctx.setLineDash([]); };
      // the path so far; the rest faint (not in a replay, and never while a guess is open)
      if (!hid && st.mx !== 'story' && k < last) line(k, last, PG.rgba(C.ink, 0.35), 1.2, [4, 3]);
      line(0, k, PG.rgba(C.ink, 0.8), 1.8);
      dot(ctx, v, res.path[0][i], 3.5, null, C.ink2);
      if (st.mx === 'guess') {
        const g = st.gopt;
        if (g) g.opts.forEach((x, j) => { const col = C[GCOL[j]]; ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), 10, 0, 7); ctx.fillStyle = PG.rgba(C.surface, 0.85); ctx.fill(); ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.stroke(); PG.text(ctx, 'ABCD'[j], v.X(x[0]), v.Y(x[1]) + 0.5, { C, bold: true, size: 11, align: 'center', color: col }); });
        if (!hid) { ring(ctx, v, res.final[i], 13, C.ink); }
        ring(ctx, v, res.path[k][i], 7.5, C.ink); lbl('#' + i, res.path[k][i], C.ink);
        return;
      }
      const I = stepInfo(res, i); if (!I) return;
      if (reached('xt')) { ring(ctx, v, I.x, 7.5, C.ink); lbl('xₜ', I.x, C.ink); }
      if (reached('eps')) { const q = Math.sqrt(1 - I.c.abT), to = [I.x[0] - q * I.e[0], I.x[1] - q * I.e[1]]; PG.arrow(ctx, v.X(I.x[0]), v.Y(I.x[1]), v.X(to[0]), v.Y(to[1]), { color: C.teal, lw: 2, head: 7 }); }
      if (reached('x0') && Math.abs(I.x0[0]) < 4 && Math.abs(I.x0[1]) < 4) { ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(v.X(I.x[0]), v.Y(I.x[1])); ctx.lineTo(v.X(I.x0[0]), v.Y(I.x0[1])); ctx.strokeStyle = PG.rgba(C.green, 0.8); ctx.lineWidth = 1.2; ctx.stroke(); ctx.setLineDash([]); dot(ctx, v, I.x0, 4.5, C.green, C.ink); lbl('x̂₀', I.x0, C.green); }
      if (reached('mean')) { dot(ctx, v, I.mean, 4, C.purple, C.ink); lbl('μ', I.mean, C.purple); }
      if (reached('noise') && I.sigma > 0) PG.arrow(ctx, v.X(I.mean[0]), v.Y(I.mean[1]), v.X(I.sum[0]), v.Y(I.sum[1]), { color: C.orange, lw: 2, head: 6 });
      if (reached('next')) ring(ctx, v, I.sum, 6, C.blue);
    }
    const GCOL = ['purple', 'orange', 'teal', 'rose'];
    // Showdown at t = 0: purple lines join the two endpoints of each pair (same x_T) that ends more than 0.25 apart
    function drawPairs(ctx, v, C) {
      if (!res || !resB || st.k < lastIx()) return;
      const s = sdStats(); if (!s) return;
      ctx.strokeStyle = PG.rgba(C.purple, 0.55); ctx.lineWidth = 1.2; ctx.beginPath();
      s.ps.d.forEach((d, i) => { if (d <= s.ps.thr) return; const a = res.final[i], b = resB.final[i]; ctx.moveTo(v.X(a[0]), v.Y(a[1])); ctx.lineTo(v.X(b[0]), v.Y(b[1])); });
      ctx.stroke();
      resB.final.forEach((b, i) => { if (s.ps.d[i] > s.ps.thr) dot(ctx, v, b, 2.2, PG.rgba(C.orange, 0.8)); });
    }
    function sdStats() {
      if (!res || !resB) return null;
      if (!sdCache) {
        const ring8 = st.target === 'ring';
        sdCache = { eA: Xe.length ? A.energy(res.final, Xe) : NaN, eB: Xe.length ? A.energy(resB.final, Xe) : NaN, cA: A.copies(res.final, X), cB: A.copies(resB.final, X),
          rA: ring8 ? A.ringModes(res.final) : null, rB: ring8 ? A.ringModes(resB.final) : null, ps: A.pairStats(res.final, resB.final, 0.25) };
      }
      return sdCache;
    }

    /* the block diagrams: one height for all, so stepping never changes the panel's height */
    const DH = 270, COL = [8, 164, 320, 490], CW = [136, 136, 150, 142], RY = [12, 84, 156], BH = 44;
    function strip(D, t, s) {   // the noise schedule along the bottom: √ᾱ (blue) and √(1 − ᾱ) (orange), the current step marked
      const x0 = 70, x1 = 630, yb = 258, yt = 220, px = u => x0 + (x1 - x0) * u / st.T, py = q => yb - (yb - yt) * q, n = Math.min(st.T, 160);
      let a = '', b = '';
      for (let j = 0; j <= n; j++) { const u = Math.round(j * st.T / n); a += `${j ? 'L' : 'M'}${px(u).toFixed(1)} ${py(Math.sqrt(sch.abar[u])).toFixed(1)}`; b += `${j ? 'L' : 'M'}${px(u).toFixed(1)} ${py(Math.sqrt(1 - sch.abar[u])).toFixed(1)}`; }
      return D.lab(4, 232, 'Schedule', 'h', 'start') + D.lab(4, 248, st.sched, 's', 'start')
        + `<path d="M${x0} ${yb}H${x1}" style="stroke:var(--line);fill:none"/><path d="${a}" style="fill:none;stroke:var(--p-blue);stroke-width:1.7"/><path d="${b}" style="fill:none;stroke:var(--p-orange);stroke-width:1.7"/>`
        + (s != null && s !== t ? `<path d="M${px(s).toFixed(1)} ${yt - 2}V${yb}" style="stroke:var(--ink-2);stroke-width:1;stroke-dasharray:3 2;fill:none"/>` : '')
        + `<path d="M${px(t).toFixed(1)} ${yt - 4}V${yb}" style="stroke:var(--ink);stroke-width:1.6;fill:none"/>`
        + D.lab(x0, 268, '0', 's', 'start') + D.lab(x1, 268, `T = ${st.T}`, 's', 'end') + D.lab(px(t) + (t > st.T / 2 ? -4 : 4), yt - 6, `t = ${t}`, 's', t > st.T / 2 ? 'end' : 'start')
        + D.lab(x1, yt - 6, '√ᾱ', 's', 'end', 'blue') + D.lab(x1 - 34, yt - 6, '√(1−ᾱ)', 's', 'end', 'orange');
    }
    const bx = (D, id, c, r, w, color, t1, t2) => D.node(id, COL[c], RY[r], w || CW[c], BH, color, t1, t2);
    function diagRev(I, o) {
      const D = PG.dg({ sel: o.sel, dim: o.dim, prefix: o.prefix || '' }), c = I.c, ddim = I.sampler === 'ddim', sk = c.t - c.s > 1, p = sk ? '′' : '';
      const SC = { oracle: 'exact oracle', smooth: 'smoothed oracle', net: 'trained network' }[I.score];
      const midR = RY[1] + BH / 2, botR = RY[2] + BH / 2;
      let b = D.edge(144, midR, 164, RY[0] + 22) + D.edge(300, RY[0] + 22, 320, RY[0] + 22) + D.edge(470, RY[0] + 22, 490, RY[0] + 22)
        + D.edge(144, midR, 320, midR) + `<path class="pg-e" d="M395 ${RY[0] + BH}V${RY[1]}"/>` + D.edge(490, RY[0] + 36, 470, RY[1] + 10)
        + D.edge(300, botR, 320, RY[1] + 36) + D.edge(470, midR, 490, midR) + (ddim ? '' : D.edge(300, botR, 320, botR) + D.edge(470, botR, 490, RY[1] + 36));
      b += bx(D, 'xt', 0, 1, 0, 'slate', `x at t = ${c.t}`, vec(I.x, 3))
        + bx(D, 'net', 1, 0, 0, 'purple', 'Denoiser', SC)
        + bx(D, 'eps', 2, 0, 0, 'teal', 'Noise guess ε̂', vec(I.e, 3))
        + bx(D, 'x0', 3, 0, 0, 'green', 'Clean guess x̂₀', vec(I.x0, 3))
        + D.node('sch', 8, RY[2], 292, BH, 'gold', `t = ${c.t} → ${c.s}:  β${p} = ${F(c.beta, 4)},  α${p} = ${F(c.alpha, 4)}`, `ᾱ ${F(c.abT, 4)} → ${F(c.abS, 4)}${ddim ? '' : ` · σ = ${F(I.sigma, 4)}`}`)
        + bx(D, 'mean', 2, 1, 0, 'blue', ddim ? 'Move to t = ' + c.s : 'Mean μ', vec(I.mean, 3))
        + (ddim ? D.node('noise', COL[2], RY[2], CW[2], BH, 'slate', 'No fresh noise', 'DDIM: η = 0, σ = 0') : bx(D, 'noise', 2, 2, 0, 'orange', `Fresh noise σz`, I.sigma > 0 ? vec(I.noise, 3) : 'σ = 0 on the last step'))
        + bx(D, 'next', 3, 1, 0, 'blue', `x at t = ${c.s}`, vec(I.sum, 3));
      if (!ddim) b += D.lab(480, botR - 18, '+', '', 'middle');
      return D.svg(DH, b + strip(D, c.t, c.s), `${ddim ? 'DDIM' : 'DDPM'} step of particle ${I.i} from t = ${c.t} to ${c.s}`);
    }
    function diagFwd(I, o) {
      const D = PG.dg({ sel: o.sel, dim: o.dim, prefix: o.prefix || '' }), midR = RY[1] + BH / 2;
      let b = D.edge(144, RY[0] + 22, 164, RY[0] + 22) + D.edge(300, RY[0] + 22, 320, midR - 8) + D.edge(300, RY[2] + 22, 320, midR + 8) + D.edge(144, RY[2] + 22, 164, RY[2] + 22)
        + `<path class="pg-e" d="M232 ${RY[1]}V${RY[0] + BH}M232 ${RY[1] + BH}V${RY[2]}"/>` + D.edge(470, midR, 490, midR) + `<path class="pg-e" d="M561 ${RY[1] + BH}V${RY[2]}"/>` + D.edge(490, RY[1] + 36, 470, RY[2] + 14)
        + `<path class="pg-e" d="M76 ${RY[2] + BH}V${RY[2] + BH + 6}H395V${RY[2] + BH}"/>`;
      b += bx(D, 'f_x0', 0, 0, 0, 'slate', `Training point #${I.i}`, vec(I.x0, 3))
        + bx(D, 'f_sig', 1, 0, 0, 'blue', 'Signal √ᾱ x₀', vec(I.signal, 3))
        + D.node('f_sch', 8, RY[1], 292, BH, 'gold', `t = ${I.t}:  ᾱ = ${F(I.ab, 4)}`, `√ᾱ = ${F(I.a, 4)} · √(1−ᾱ) = ${F(I.b, 4)}`)
        + bx(D, 'f_eps', 0, 2, 0, 'orange', 'Noise ε ~ N(0, I)', vec(I.ep, 3))
        + bx(D, 'f_noi', 1, 2, 0, 'orange', 'Noise √(1−ᾱ) ε', vec(I.noise, 3))
        + bx(D, 'f_xt', 2, 1, 0, 'slate', `Noisy x at t = ${I.t}`, vec(I.sum, 3))
        + bx(D, 'f_net', 3, 1, 0, 'purple', 'Denoiser ε̂', I.eh ? vec(I.eh, 3) : 'no noise at t = 0')
        + bx(D, 'f_x0h', 3, 2, 0, 'green', 'Clean guess x̂₀', vec(I.x0h, 3))
        + bx(D, 'f_loss', 2, 2, 0, 'rose', 'Loss ‖ε − ε̂‖²', isFinite(I.loss) ? F(I.loss, 4) : '–');
      return D.svg(DH, b + strip(D, I.t), `Forward noising of training point ${I.i} at t = ${I.t}`);
    }
    // the "adds up" view: for each coordinate, the terms as a waterfall and their total (one height for all)
    function sumView(rows, o) {   // rows: [[id, label, vector, palette color]], the last one the total
      const P = o.prefix || '', R = Math.max(1e-9, ...[0, 1].flatMap(j => { let s = 0; return rows.slice(0, -1).map(r => Math.abs((s += r[2][j]))).concat([Math.abs(rows[rows.length - 1][2][j])]); })) * 1.08;
      let b = '';
      [0, 1].forEach(j => {
        const ox = j * 328, cx = ox + 222, half = 88, X_ = u => cx + u / R * half;
        b += `<text class="pg-lb h" x="${ox + 2}" y="12">${j ? 'x₂ (vertical)' : 'x₁ (horizontal)'}</text><path d="M${cx} 18V126" style="stroke:var(--line);fill:none"/>`;
        let s = 0;
        rows.forEach((r, n) => {
          const tot = n === rows.length - 1, a = tot ? 0 : s, e = tot ? r[2][j] : s + r[2][j], y = 22 + n * 26;
          if (!tot) s = e;
          const on = o.sel === P + r[0], dim = o.dim && o.dim.has(r[0]);
          b += `<g class="gn-wb pg-c-${r[3]}${on ? ' on' : ''}" data-id="${P + r[0]}"${dim ? ' style="opacity:.18"' : ''}><rect x="${Math.min(X_(a), X_(e)).toFixed(1)}" y="${y}" width="${Math.max(1.5, Math.abs(X_(e) - X_(a))).toFixed(1)}" height="18" rx="2"/><text class="pg-lb${tot ? '' : ' s'}" x="${ox + 2}" y="${y + 13}">${r[1]}</text><text class="pg-lb s" x="${ox + 128}" y="${y + 13}" text-anchor="end">${F(r[2][j], 3)}</text></g>`;
        });
      });
      return `<svg class="pg-svg" viewBox="0 0 640 130" role="img" aria-label="${PG.esc(o.label || 'The parts and their sum')}">${b}</svg>`;
    }
    const sumRev = (I, o) => sumView([['w_keep', I.sampler === 'ddim' ? 'keep: k₁ xₜ' : 'keep: c₁ xₜ', I.keep, 'slate'], ['w_rem', I.sampler === 'ddim' ? 'noise: k₂ ε̂' : 'remove: −c₁c₂ ε̂', I.remove, 'teal'], ['w_noise', 'fresh: σ z', I.noise, 'orange'], ['w_sum', `= x at t = ${I.c.s}`, I.sum, 'blue']], Object.assign({ label: 'The step as a sum of three parts' }, o));
    const sumFwd = (I, o) => sumView([['w_sig', 'signal: √ᾱ x₀', I.signal, 'blue'], ['w_noi', 'noise: √(1−ᾱ) ε', I.noise, 'orange'], ['w_xt', `= x at t = ${I.t}`, I.sum, 'slate']], Object.assign({ label: 'The noisy point as signal plus noise' }, o));
    // in a replay, the parts of the sum light up with the boxes that make them
    const sumDim = () => { if (st.mx !== 'story') return null; const d = new Set(), r = id => reached(id); if (st.proc === 'fwd') { if (!r('f_sig')) d.add('w_sig'); if (!r('f_noi')) d.add('w_noi'); if (!r('f_xt')) d.add('w_xt'); } else { if (!r('mean')) { d.add('w_keep'); d.add('w_rem'); } if (!r('noise') && !r('next')) d.add('w_noise'); if (!r('next')) d.add('w_sum'); } return d; };

    /* the replay (Step by step): one box at a time, then the next step */
    let storyT = 0;
    function stopStory() { if (storyT) { clearInterval(storyT); storyT = 0; } }
    function story(act) {
      const s = seq(), endK = st.proc === 'rev' ? lastIx() : st.T, lastStep = st.proc === 'rev' ? endK - 1 : endK;
      const show = () => { st.rk = st.k; if (st.rev >= 0) insp.pin({ kind: 'box', slot: 'A', id: s[st.rev] }); else insp.pin(null); renderPanel(); draw(); };
      const fwd1 = () => {
        if (st.rev < s.length - 1) { st.rev++; return true; }
        if (st.k < lastStep) { setK(st.k + 1); st.rev = 0; return true; }
        if (st.k < endK) { setK(endK); return false; }   // the last step is done: the particles stand at t = 0
        return false;
      };
      if (act === 'play') {
        if (storyT) { stopStory(); renderPanel(); return; }
        runner.stop();
        if (st.rev >= s.length - 1 && st.k >= lastStep) { setK(0); st.rev = -1; }
        if (PG.reduced()) { setK(endK); st.rev = s.length - 1; show(); return; }   // reduced motion: the end at once
        fwd1(); show();
        storyT = setInterval(() => {
          if (dead || !cvMain.visible()) { stopStory(); return; }
          const more = fwd1(); show();
          if (!more) { stopStory(); renderPanel(); }
        }, 900);
        renderPanel(); return;
      }
      stopStory(); runner.stop();
      if (act === 'reset') { setK(0); st.rev = -1; }
      if (act === 'fwd') fwd1();
      if (act === 'back') { const pk = Math.min(st.k, lastStep) - 1; if (st.rev > 0) st.rev--; else if (pk >= 0) { setK(pk); st.rev = s.length - 1; } else st.rev = -1; }
      show();
    }

    /* Guess first: where will the ringed particle be at t = 0? */
    const guessStep = () => { const last = lastIx(); return Math.max(0, Math.min(last - 1, Math.round(last * (+st.gq) / 100))); };
    // the question belongs to one run and one particle: it is built once, so its options stay put (and a new run asks anew)
    function syncGuess() {
      if (st.mx !== 'guess' || !res) return;
      const key = `${runVer}|${st.f}|${st.round}`;
      if (st.gkey !== key) {
        // a new run (new noise, another sampler...) asks again from the chosen guessing step, never from where the last answer showed
        const oldRun = st.gkey ? st.gkey.split('|')[0] : null;
        if (oldRun != null && oldRun !== String(runVer) && st.k !== guessStep()) { runner.stop(); setK(guessStep()); drawSoon(); }
        st.gkey = key; st.guess = null; st.gk = st.k; st.gopt = A.guessOptions(res.final, st.f, 7 + 131 * st.round + 17 * st.f + runVer, 0.5); }
    }
    function newQuestion(next) {
      runner.stop(); stopStory();
      if (next) { st.round++; st.f = M.rng(9001 + 17 * st.round + st.seed).int(NG); }
      if (st.score === 'net' && netM && netM.it !== netAtRun) { resample(); computeGen(); }   // the network trained since the last run: ask about it as it is now
      setK(guessStep()); st.guess = null; st.gkey = ''; insp.pin(null); save(); update(true);
    }
    // while a guess is open, nothing may move the particles toward the answer
    function lockRail() {
      const lock = hidden();
      runner.el.querySelectorAll('button').forEach((b, j) => { if (j < 2) b.disabled = lock; });
      if (sScrub) sScrub.input.disabled = lock;
    }
    function guessAnswerHTML(ok) {
      const g = st.gopt, i = st.f, fin = res.final[i], k0 = Math.min(st.gk, lastIx() - 1), xh = res.x0s[k0][i], dh = Math.hypot(xh[0] - fin[0], xh[1] - fin[1]);
      const pct = Math.round(100 * k0 / Math.max(1, lastIx()));
      const C = PG.col();
      return `<div class="pg-verdict" style="--c:${ok ? C.green : C.rose}">${ok ? 'Right' : 'Not this time'}: particle #${i} lands at ${'ABCD'[g.answer]}, ${vec(fin, 2)}. Score ${st.tally[0]} of ${st.tally[1]}. Press Generate to watch it travel.</div>`
        + `<table class="gn-sdt"><tr><th>You guessed at</th><td>t = ${res.ts[k0]} (${pct}% of the steps done)</td></tr><tr><th>Its clean guess x̂₀ then</th><td>${Math.abs(xh[0]) < 1e3 && Math.abs(xh[1]) < 1e3 ? vec(xh, 2) : 'far off the plane'}, ${F(dh, 2)} from where it landed</td></tr>`
        + `<tr><th>Sampler</th><td>${res.sampler === 'ddim' ? 'DDIM: the same start always lands here' : 'DDPM: fresh noise, so “New z only” can send it elsewhere'}</td></tr></table>`;
    }

    /* the panel */
    const head = (t, extra) => `<p class="pg-dh">${t}${extra ? ` <span>· ${extra}</span>` : ''}</p>`;
    const NAMES = { ddpm: 'DDPM', ddim: 'DDIM' };
    function renderPanel() {
      lastPanelK = st.k;
      lockRail();
      if (!mixOn()) { if (panel.innerHTML) panel.innerHTML = ''; return; }
      if (st.mx === 'story' && st.rk !== st.k && !storyT) st.rev = -1;   // the step moved by other means: the replay starts that step afresh
      syncGuess();
      const pinned = insp.pinned, sel = pinned && pinned.kind === 'box' ? (pinned.slot === 'B' ? 'B|' : '') + pinned.id : null;
      let h = `<p class="gn-hint">${HINT[st.mx]}</p>`;
      if (!X.length || (st.proc === 'rev' && !res)) { panel.innerHTML = h + `<p class="pg-note">${loading ? `Loading ${PG.esc(loading)}…` : 'Add training points first.'}</p>`; return; }
      const dim = st.mx === 'story' ? new Set(seq().slice(st.rev + 1)) : null;
      if (st.proc === 'fwd') {
        const I = fwdInfo(st.f); if (!I) { st.f = 0; panel.innerHTML = h; return; }
        if (st.mx === 'story') h += storyBar();
        h += head(`Forward noising · training point #${I.i} · t = ${I.t}`, 'click any box') + diagFwd(I, { sel, dim })
          + head('The noisy point adds up', 'signal plus noise, each coordinate') + sumFwd(I, { sel, dim: sumDim() });
        panel.innerHTML = h; return;
      }
      const I = stepInfo(res, st.f); if (!I) { panel.innerHTML = h; return; }
      const title = R => `${NAMES[R.sampler]} step · ${R.ts.length - 1} steps`;
      if (st.mx === 'detective' || st.mx === 'story') {
        if (st.mx === 'story') h += storyBar();
        h += head(`${title(res)} · particle #${I.i} · t = ${I.c.t} → ${I.c.s}`, 'click any box') + diagRev(I, { sel, dim })
          + head('The step adds up', 'three parts, each coordinate') + sumRev(I, { sel, dim: sumDim() });
      } else if (st.mx === 'showdown') {
        const s = sdStats(), J = resB ? stepInfo(resB, st.f) : null;
        if (!s || !J) { panel.innerHTML = h + '<p class="pg-note">Run B is not ready.</p>'; return; }
        const what = { sampler: 'the sampler', steps: 'the number of steps', score: 'the score' }[st.sd], better = s.eA < s.eB ? 'A' : 'B', C = PG.col();
        const sc = R => SCORE[R === resB && st.sd === 'score' ? scoreB() : st.score] + (st.sd === 'score' && (R === resB ? scoreB() : st.score) === 'smooth' ? ` (h = ${F(st.bw, 2)})` : '');
        h += `<div class="pg-verdict" style="--c:${C.purple}">Same start x_T, one change (${what}). ${(100 * s.ps.far).toFixed(0)}% of the ${NG} pairs end more than ${s.ps.thr} apart; on average ${F(s.ps.mean, 3)} apart. Run ${better} matches the ${given() ? 'training points' : 'target'} better (lower energy distance).</div>`;
        h += `<table class="gn-sdt"><tr><th></th><th class="a">Run A (left)</th><th class="b">Run B (right)</th></tr>`
          + [['Sampler', NAMES[res.sampler], NAMES[resB.sampler]], ['Steps', res.ts.length - 1, resB.ts.length - 1], ['Score', sc(res), sc(resB)], ['Energy distance at t = 0', F(s.eA, 4), F(s.eB, 4)], ['Copies of training points', (100 * s.cA).toFixed(0) + '%', (100 * s.cB).toFixed(0) + '%']]
            .concat(s.rA ? [['Ring modes covered', `${s.rA.covered} / 8`, `${s.rB.covered} / 8`]] : [])
            .concat([[`Particle #${st.f} lands at`, vec(res.final[st.f], 2), vec(resB.final[st.f], 2)]])
            .map(r => `<tr><th>${r[0]}</th><td>${r[1]}</td><td>${r[2]}</td></tr>`).join('') + '</table>';
        h += head(`A · ${title(res)} · t = ${I.c.t} → ${I.c.s}`, 'click any box') + diagRev(I, { sel }) + `<div class="gn-sep"></div>`
          + head(`B · ${title(resB)} · t = ${J.c.t} → ${J.c.s}`, 'the matching step of run B') + diagRev(J, { sel, prefix: 'B|' });
      } else if (st.mx === 'guess') {
        const g = st.gopt;
        if (!g) { panel.innerHTML = h; return; }
        const card = PG.guessCard({ question: `Where will particle #${st.f} be at t = 0? It is ringed at t = ${curT(st.k)} on the plane.`, options: g.opts.map((_, j) => [String(j), `${'ABCD'[j]}`, GCOL[j]]), score: st.tally });
        h += st.guess == null ? `<div class="pg-gwrap gn-gw"><div class="pg-ghide gn-ans" aria-hidden="true" inert>${guessAnswerHTML(false)}</div>${card}</div>` : `<div class="gn-ans">${guessAnswerHTML(st.guess === g.answer)}</div>`;
        h += head(`The current step · ${title(res)} · t = ${I.c.t} → ${I.c.s}`, st.guess == null ? 'guess first' : 'click any box') + diagRev(I, { sel });
      }
      panel.innerHTML = h;
    }
    function storyBar() {
      const s = seq(), endK = st.proc === 'rev' ? lastIx() : st.T, done = st.rev >= s.length - 1 && st.k >= (st.proc === 'rev' ? endK - 1 : endK);
      return `<div class="gn-bar2"><button type="button" class="btn primary" data-act="play">${storyT ? 'Pause' : 'Replay'}</button><button type="button" class="btn" data-act="back">‹ Step</button><button type="button" class="btn" data-act="fwd">Step ›</button><button type="button" class="btn" data-act="reset">Reset</button><span>box ${Math.max(0, st.rev + 1)} of ${s.length} · t = ${curT(st.k)}</span></div>`;
    }
    panel.addEventListener('click', e => {
      const a = e.target.closest('[data-act]'), gs = e.target.closest('[data-guess]');
      if (gs && st.gopt && st.guess == null) { st.guess = +gs.dataset.guess; st.tally[1]++; if (st.guess === st.gopt.answer) st.tally[0]++; renderPanel(); draw(); insp.refresh(); return; }
      if (a) story(a.dataset.act);
    });
    function onBox(id) {
      if (hidden()) return;
      const b = id.startsWith('B|'), sel = { kind: 'box', slot: b ? 'B' : 'A', id: b ? id.slice(2) : id };
      if (st.mx === 'story') { stopStory(); const i = seq().indexOf(sel.id); if (i >= 0) { st.rev = i; st.rk = st.k; } }
      insp.toggle(sel); renderPanel(); draw();
    }
    function onBoxHover(id) {
      if (hidden() || !mixOn()) return;
      if (!id) { insp.hover(null); return; }
      const b = id.startsWith('B|'); insp.hover({ kind: 'box', slot: b ? 'B' : 'A', id: b ? id.slice(2) : id });
    }
    function setMix(v) {
      stopStory(); runner.stop();
      if (v !== 'classic' && st.mx === 'classic') st.m0 = st.method;
      st.mx = v; st.rev = -1; st.guess = null; st.gkey = '';
      modeBar.set(v); grow.stick(v === 'classic'); L.stage.classList.toggle('gn-mx', v !== 'classic');
      insp.pin(null); insp.hover(null);
      if (v === 'classic') {
        syncRail(); resample(); buildOptions();
        if (st.m0 && st.m0 !== st.method) { setMethod(st.m0); return; }   // back to the method you had before the modes
        update(true); return;
      }
      st.method = 'diff'; segMeth.set('diff', true); latentPick = null;
      if (v === 'showdown' || v === 'guess') st.proc = 'rev';
      if (st.proc === 'fwd' ? st.f >= X.length : st.f >= NG) st.f = 0;
      ensureNets(); syncRail(); resample(); computeGen(); buildOptions();
      if (v === 'story') setK(0);   // the replay starts from pure noise (or the clean data, forward)
      if (v === 'guess') newQuestion(false); else update(true);
      if (st.score === 'net' && netM.it === 0) startNet();
    }

    /* the Inspector cards of the diagram boxes and the parts of the sum */
    function boxCard(sel) {
      const C = PG.col();
      if (st.proc === 'fwd') { const I = fwdInfo(st.f); return I ? cardFwdBox(I, sel.id, C) : null; }
      const R = sel.slot === 'B' ? resB : res, I = stepInfo(R, st.f);
      if (!I) return null;
      const c = cardRevBox(I, sel.id, C);
      if (c) c.kicker = (st.mx === 'showdown' ? (sel.slot === 'B' ? 'Run B · ' : 'Run A · ') : '') + `${NAMES[I.sampler]} · particle #${I.i} · t = ${I.c.t} → ${I.c.s}`;
      return c;
    }
    function cardRevBox(I, id, C) {
      const c = I.c, ddim = I.sampler === 'ddim', sk = c.t - c.s > 1, q = Math.sqrt(1 - c.abT), r = Math.sqrt(c.abT);
      const sc = [-I.e[0] / q, -I.e[1] / q];
      const sumTex = ddim ? `x_{${c.s}}=k_1x_t+k_2\\hat\\varepsilon=${tv(I.keep)}+${tv(I.remove)}=${tv(I.sum)}` : `x_{${c.s}}=c_1x_t-c_1c_2\\hat\\varepsilon+\\sigma z=${tv(I.keep)}+${tv(I.remove)}+${tv(I.noise)}=${tv(I.sum)}`;
      const coefTex = ddim ? `k_1=\\sqrt{\\bar\\alpha_{${c.s}}/\\bar\\alpha_{${c.t}}}=${T.n(I.k1, 4)},\\quad k_2=\\sqrt{1-\\bar\\alpha_{${c.s}}}-\\sqrt{\\bar\\alpha_{${c.s}}}\\,\\tfrac{\\sqrt{1-\\bar\\alpha_{${c.t}}}}{\\sqrt{\\bar\\alpha_{${c.t}}}}=${T.n(I.k2, 4)}` : `c_1=\\tfrac{1}{\\sqrt{\\alpha}}=${T.n(c.c1, 4)},\\quad c_2=\\tfrac{\\beta}{\\sqrt{1-\\bar\\alpha_t}}=${T.n(c.c2, 4)},\\quad \\sigma=${T.n(I.sigma, 4)}`;
      if (id === 'xt') return { color: C.slate, title: `Where particle #${I.i} is at t = ${c.t}`, body: `<p>It started as pure noise x<sub>T</sub> ~ N(0, I) at t = ${st.T}${I.k ? ` and has taken ${I.k} of ${I.R.ts.length - 1} steps` : ''}. At this noise level a point is √ᾱ<sub>t</sub> parts signal and √(1−ᾱ<sub>t</sub>) parts noise.</p>`, tex: `x_{${c.t}}=${tv(I.x)}`, rows: [['signal level √ᾱₜ', F(r, 4)], ['noise level √(1−ᾱₜ)', F(q, 4)]] };
      if (id === 'net') {
        if (I.score === 'net') return { color: C.purple, title: 'A small network predicts the noise', body: `<p>The noise predictor ε<sub>θ</sub> is a multilayer perceptron (two hidden layers of 64) trained live to predict the noise that was added. Its input is x<sub>t</sub> and seven features of the noise level u = √(1−ᾱ<sub>t</sub>), so it knows how noisy x<sub>t</sub> is.</p>`, tex: [`\\hat\\varepsilon=\\varepsilon_\\theta\\big(x_t,\\ u\\big),\\quad u=\\sqrt{1-\\bar\\alpha_t}=${T.n(q, 4)}`, 'L(\\theta)=\\mathbb E\\big\\lVert\\varepsilon-\\varepsilon_\\theta(\\sqrt{\\bar\\alpha_t}x_0+\\sqrt{1-\\bar\\alpha_t}\\,\\varepsilon,\\,t)\\big\\rVert^2'], rows: [['training steps so far', String(netM ? netM.it : 0)]] };
        const h = I.score === 'smooth' ? st.bw : 0, m = A.mixScore(X, c.abT, h, I.x);
        return { color: C.purple, title: I.score === 'oracle' ? 'The exact oracle' : 'The smoothed oracle', body: `<p>${I.score === 'oracle' ? 'Noising the training points gives a mixture of Gaussians, one per point. Its score is known exactly, so no training is needed. It is the best possible denoiser for the training set, which is why it copies it.' : `Each training point is first blurred by a Gaussian of width h = ${F(h, 3)}, as a network that cannot fit every point would do. Its samples land between the training points.`} The noise guess is minus the score, times √(1−ᾱ<sub>t</sub>).</p>`, tex: [`p_t(x)=\\frac1N\\sum_i\\mathcal N\\big(x;\\sqrt{\\bar\\alpha_t}x_i,\\ (\\bar\\alpha_th^2+1-\\bar\\alpha_t)I\\big),\\ h=${T.n(h, 3)}`, `\\hat\\varepsilon=-\\sqrt{1-\\bar\\alpha_t}\\,\\nabla\\log p_t(x_t)=${tv(I.e)}`], rows: [['log pₜ(xₜ)', F(m.logp, 3)], ['strongest training point', `#${m.top}, weight ${F(m.maxW, 3)}`], ['its weighted mean of training points', vec(m.mean0)]] };
      }
      if (id === 'eps') return { color: C.teal, title: `ε̂ = ${vec(I.e)}`, body: '<p>The predicted noise. Minus it, divided by √(1−ᾱ<sub>t</sub>), is the score: the direction in which noised data gets denser. The teal arrow on the plane removes all of it at once: x<sub>t</sub> − √(1−ᾱ<sub>t</sub>) ε̂ = √ᾱ<sub>t</sub> x̂₀.</p>', tex: [`\\hat\\varepsilon=${tv(I.e)},\\quad \\nabla\\log p_t(x_t)=-\\frac{\\hat\\varepsilon}{\\sqrt{1-\\bar\\alpha_t}}=-\\frac{${tv(I.e, 3)}}{${T.n(q, 4)}}=${tv(sc)}`] };
      if (id === 'x0') return { color: C.green, title: 'The clean guess x̂₀', body: `<p>If the noise guess were exact, the particle would come from here. Early (large t) it is a blurry average of many training points; late it is sharp. ${ddim ? 'DDIM moves to the next noise level by re-noising this guess with the same ε̂.' : 'DDPM does not use it directly, but its mean is the same as the mean of the true reverse step from x̂₀ (the Mean box).'}</p>`, tex: `\\hat x_0=\\frac{x_t-\\sqrt{1-\\bar\\alpha_t}\\,\\hat\\varepsilon}{\\sqrt{\\bar\\alpha_t}}=\\frac{${tv(I.x, 3)}-${T.n(q, 4)}${tv(I.e, 3)}}{${T.n(r, 4)}}=${tv(I.x0)}` };
      if (id === 'sch') {
        const rows = [['schedule', `${st.sched}, T = ${st.T}`], ['ᾱ at t = ' + c.t, F(c.abT, 5)], ['ᾱ at t = ' + c.s, F(c.abS, 5)]];
        if (!sk) rows.push([`β at t = ${c.t} (from the schedule)`, F(sch.beta[c.t], 5)]);
        return { color: C.gold, title: sk ? `A skip from t = ${c.t} to ${c.s}` : `One step of the ${st.sched} schedule`, body: `<p>${st.sched === 'cosine' ? 'The cosine schedule sets ᾱ<sub>t</sub> = f(t)/f(0) with f(t) = cos²(((t/T + 0.008)/1.008)·π/2), so the signal fades slowly at first.' : `The linear schedule raises β from ${F(1e-4 * 1000 / st.T, 5)} to ${F(0.02 * 1000 / st.T, 4)} in equal steps.`} ᾱ<sub>t</sub> is the product of all (1 − β) so far.${sk ? ` The sampler skips ${c.t - c.s} steps at once, so it uses the respaced α′ = ᾱ<sub>t</sub>/ᾱ<sub>s</sub> and β′ = 1 − α′.` : ''}</p>`,
          tex: [`\\alpha${sk ? "'" : ''}=\\frac{\\bar\\alpha_{${c.t}}}{\\bar\\alpha_{${c.s}}}=\\frac{${T.n(c.abT, 5)}}{${T.n(c.abS, 5)}}=${T.n(c.alpha, 5)},\\quad \\beta${sk ? "'" : ''}=1-\\alpha${sk ? "'" : ''}=${T.n(c.beta, 5)}`].concat(ddim ? [coefTex] : [`\\sigma^2=\\frac{1-\\bar\\alpha_{${c.s}}}{1-\\bar\\alpha_{${c.t}}}\\,\\beta${sk ? "'" : ''}=${T.n(I.sigma * I.sigma, 5)}`, coefTex]), rows };
      }
      if (id === 'mean') {
        if (ddim) return { color: C.blue, title: `Re-noise to t = ${c.s}`, body: '<p>DDIM (η = 0) puts the clean guess back at the next noise level with the same noise guess. Nothing random is added, so this is the whole step: a step of the probability-flow ordinary differential equation (ODE).</p>', tex: [`x_{${c.s}}=\\sqrt{\\bar\\alpha_{${c.s}}}\\,\\hat x_0+\\sqrt{1-\\bar\\alpha_{${c.s}}}\\,\\hat\\varepsilon=${T.n(Math.sqrt(c.abS), 4)}${tv(I.x0, 3)}+${T.n(Math.sqrt(1 - c.abS), 4)}${tv(I.e, 3)}=${tv(I.mean)}`] };
        return { color: C.blue, title: `The mean μ = ${vec(I.mean)}`, body: '<p>Remove the scaled noise guess, then rescale. The same μ is the mean of the true reverse step q(x<sub>s</sub> | x<sub>t</sub>, x₀) with x̂₀ in place of x₀: a blend of the clean guess and where the particle is now.</p>', tex: [`\\mu=c_1\\big(x_t-c_2\\hat\\varepsilon\\big)=${T.n(c.c1, 4)}\\Big(${tv(I.x, 3)}-${T.n(c.c2, 4)}${tv(I.e, 3)}\\Big)=${tv(I.mean)}`, `\\mu=a\\,\\hat x_0+b\\,x_t=${T.n(I.post.a, 4)}${tv(I.x0, 3)}+${T.n(I.post.b, 4)}${tv(I.x, 3)}`], rows: [['a = √ᾱₛ β / (1 − ᾱₜ)', F(I.post.a, 4)], ['b = √α (1 − ᾱₛ) / (1 − ᾱₜ)', F(I.post.b, 4)]] };
      }
      if (id === 'noise') {
        if (ddim) return { color: C.slate, title: 'No fresh noise', body: '<p>DDIM with η = 0 adds nothing random: the same starting noise x<sub>T</sub> always gives the same sample. Showdown with “Sampler” compares this with DDPM from the same start.</p>', tex: '\\sigma=0' };
        return { color: C.orange, title: I.sigma > 0 ? `Fresh noise σz, σ = ${F(I.sigma, 4)}` : 'No noise on the last step', body: `<p>${I.sigma > 0 ? 'DDPM adds a little new Gaussian noise every step, with σ² the variance of the true reverse step. It keeps the samples spread out; it is why the same x<sub>T</sub> can end in different places (try “New z only”).' : 'On the step to t = 0 the variance is zero, so the last step only moves to the mean.'}</p>`, tex: `\\sigma z=${T.n(I.sigma, 4)}${tv(I.z, 3)}=${tv(I.noise)}` };
      }
      if (id === 'next') return { color: C.blue, title: `x at t = ${c.s}: ${vec(I.sum)}`, body: `<p>The particle's next position; the next step starts here. ${c.s === 0 ? 'This is t = 0: the particle is now a sample.' : ''}</p>`, tex: [ddim ? `x_{${c.s}}=${tv(I.mean)}` : `x_{${c.s}}=\\mu+\\sigma z=${tv(I.mean)}+${tv(I.noise)}=${tv(I.sum)}`], rows: [['the sampler stored', vec(I.nx)]] };
      if (id.startsWith('w_')) {
        const nm = { w_keep: 'keep part of where it is', w_rem: ddim ? 'add back the scaled noise guess' : 'remove part of the noise guess', w_noise: 'add fresh noise', w_sum: 'the total: the next position' }[id];
        return { color: { w_keep: C.slate, w_rem: C.teal, w_noise: C.orange, w_sum: C.blue }[id], title: `The step adds up: ${nm}`, body: `<p>Every reverse step is a sum of three vectors. The bars show each coordinate: start at 0, add the parts one after another, and you reach the next position. ${ddim ? 'DDIM has no random part, so its third bar is 0.' : ''}</p>`, tex: [coefTex, sumTex], rows: [['keep', vec(I.keep)], [ddim ? 'noise guess part' : 'remove', vec(I.remove)], ['fresh noise', vec(I.noise)], ['sum', vec(I.sum)]] };
      }
      return null;
    }
    function cardFwdBox(I, id, C) {
      const k = `Forward noising · training point #${I.i} · t = ${I.t}`;
      const base = { kicker: k };
      if (id === 'f_x0') return Object.assign(base, { color: C.slate, title: `Training point #${I.i}`, body: '<p>The forward process starts from a real data point x₀ and blends it with noise. It needs no learning: it is fixed in advance.</p>', tex: `x_0=${tv(I.x0)}` });
      if (id === 'f_sch') return Object.assign(base, { color: C.gold, title: `ᾱ at t = ${I.t}: ${F(I.ab, 4)}`, body: `<p>ᾱ<sub>t</sub> is the product of (1 − β) over the first t steps of the ${st.sched} schedule. The forward process can jump straight to any t: the signal keeps the share √ᾱ<sub>t</sub> and the noise gets √(1−ᾱ<sub>t</sub>). Their squares add to 1, so the total variance stays about the same.</p>`, tex: [`\\bar\\alpha_{${I.t}}=\\prod_{s\\le ${I.t}}(1-\\beta_s)=${T.n(I.ab, 5)}`, `\\sqrt{\\bar\\alpha_t}=${T.n(I.a, 4)},\\quad\\sqrt{1-\\bar\\alpha_t}=${T.n(I.b, 4)},\\quad ${T.n(I.a, 4)}^2+${T.n(I.b, 4)}^2=1`] });
      if (id === 'f_sig' || id === 'w_sig') return Object.assign(base, { color: C.blue, title: 'The signal shrinks', body: '<p>The point is pulled toward the origin by the factor √ᾱ<sub>t</sub>. At t = T almost nothing of it is left.</p>', tex: `\\sqrt{\\bar\\alpha_t}\\,x_0=${T.n(I.a, 4)}${tv(I.x0, 3)}=${tv(I.signal)}` });
      if (id === 'f_eps') return Object.assign(base, { color: C.orange, title: 'Its own noise ε', body: '<p>Each training point gets a fixed standard normal draw ε in this lab, so you can follow it as t changes. In training, a new ε is drawn every time.</p>', tex: `\\varepsilon=${tv(I.ep)}\\sim\\mathcal N(0,I)` });
      if (id === 'f_noi' || id === 'w_noi') return Object.assign(base, { color: C.orange, title: 'The noise grows', body: '<p>The noise is scaled by √(1−ᾱ<sub>t</sub>), which grows from 0 at t = 0 to about 1 at t = T.</p>', tex: `\\sqrt{1-\\bar\\alpha_t}\\,\\varepsilon=${T.n(I.b, 4)}${tv(I.ep, 3)}=${tv(I.noise)}` });
      if (id === 'f_xt' || id === 'w_xt') return Object.assign(base, { color: C.slate, title: `The noisy point at t = ${I.t}`, body: '<p>Signal plus noise. This x<sub>t</sub> is what the denoiser sees during training.</p>', tex: [`x_t=\\sqrt{\\bar\\alpha_t}\\,x_0+\\sqrt{1-\\bar\\alpha_t}\\,\\varepsilon=${tv(I.signal)}+${tv(I.noise)}=${tv(I.sum)}`] });
      if (id === 'f_net') return Object.assign(base, { color: C.purple, title: 'The denoiser guesses the noise', body: `<p>Given only x<sub>t</sub> and t, the ${SCORE[st.score]} guesses which noise was added. Training makes this guess as good as possible on average over all points, steps and noises.</p>`, tex: I.eh ? `\\hat\\varepsilon=${tv(I.eh)}\\quad(\\text{true }\\varepsilon=${tv(I.ep)})` : '\\text{At } t=0 \\text{ there is no noise to guess.}' });
      if (id === 'f_x0h') return Object.assign(base, { color: C.green, title: 'The clean guess x̂₀', body: '<p>Undo the noising with the guessed noise. Early in the forward process the guess is close to the training point; at large t it is a blurry average.</p>', tex: I.eh ? `\\hat x_0=\\frac{x_t-\\sqrt{1-\\bar\\alpha_t}\\,\\hat\\varepsilon}{\\sqrt{\\bar\\alpha_t}}=${tv(I.x0h)},\\quad \\lVert\\hat x_0-x_0\\rVert=${T.n(Math.hypot(I.x0h[0] - I.x0[0], I.x0h[1] - I.x0[1]), 3)}` : `\\hat x_0=x_0=${tv(I.x0)}` });
      if (id === 'f_loss') return Object.assign(base, { color: C.rose, title: 'The training loss for this point', body: '<p>Training a diffusion model is just this: noise a training point, ask for the noise, and penalize the squared error. Averaged over points, steps and noises, it is the whole objective. A guess of 0 scores 2 on average (the variance of two coordinates).</p>', tex: I.eh ? `\\lVert\\varepsilon-\\hat\\varepsilon\\rVert^2=\\lVert${tv(I.ep, 3)}-${tv(I.eh, 3)}\\rVert^2=${T.n(I.loss, 4)}` : '\\text{no loss at } t=0' });
      return null;
    }
    // a mode with no box chosen: the step of the focus particle (or the guess prompt)
    function modeIdle() {
      if (!X.length) return { kicker: 'Diffusion', title: 'No training points', body: `<p>${loading ? `Loading ${PG.esc(loading)}…` : 'Add training points first.'}</p>` };
      if (hidden()) return { kicker: 'Guess first', title: 'Make your guess', body: '<p>The Inspector opens after you guess. Pick A, B, C or D in the panel under the plane. Hint: the particle has to end on the data, and the smaller t is, the less it can still move.</p>' };
      const c = st.proc === 'fwd' ? cardDiff({ kind: 'data', id: st.f }, PG.col()) : cardDiff({ kind: 'part', id: st.f }, PG.col());
      if (!c) return { kicker: 'Diffusion', title: 'Pick a particle', body: '<p>Click a particle on the plane.</p>' };
      c.foot = 'Click any box in the diagram (or any bar of the sum) to see its math. Click another particle on the plane to follow it.' + extAbout();
      return c;
    }

    /* ---------- Inspector ---------- */
    const sw = c => `<span class="gn-sw" style="--c:${c}"></span>`;
    const bar = (q, c) => `<span class="gn-bar" style="--c:${c};width:${(Math.max(0, Math.min(1, q)) * 5).toFixed(2)}em"></span>${q.toFixed(3)}`;
    const METRIC_FOOT = 'Energy distance (lower is better): \\(E=2\\,\\overline{\\lVert x-y\\rVert}-\\overline{\\lVert x-x\'\\rVert}-\\overline{\\lVert y-y\'\\rVert}\\), averages over all pairs of generated samples x and fresh target samples y; it is 0 only when the two distributions match. Ring modes: a sample belongs to the nearest of the 8 centers when within 3σ; a mode counts as covered when it holds at least 2% of the samples.';
    function vaeExplain(x, i) { const r = M.rng(5000 + (i || 0)), eps = [r.normal(), r.normal()]; const e = vaeM.lossAt(x, eps, false); e.eps = eps; return e; }
    const IDLE = {
      gmm: () => ({ body: '<p>A Gaussian mixture says each point comes from one of K Gaussians (component k with probability π<sub>k</sub>). Expectation-maximization (EM) fits it: the E step computes how much each component "owns" each point (the right panel), the M step refits each Gaussian to the points it owns. Each iteration can only raise the likelihood (the chart).</p><p>To sample: pick a component with probability π<sub>k</sub>, then draw from its Gaussian. Click an ellipse center, a sample or a training point.</p>', tex: ['\\max_{\\pi,\\mu,\\Sigma}\\ \\frac1n\\sum_i\\log\\sum_k\\pi_k\\,\\mathcal N(x_i;\\mu_k,\\Sigma_k)', 'r_{ik}=\\frac{\\pi_k\\,\\mathcal N(x_i;\\mu_k,\\Sigma_k)}{\\sum_j\\pi_j\\,\\mathcal N(x_i;\\mu_j,\\Sigma_j)}', 'N_k=\\sum_i r_{ik},\\ \\ \\pi_k=\\frac{N_k}{n},\\ \\ \\mu_k=\\frac{1}{N_k}\\sum_i r_{ik}x_i,\\ \\ \\Sigma_k=\\frac{1}{N_k}\\sum_i r_{ik}(x_i-\\mu_k)(x_i-\\mu_k)^\\top'] }),
      kde: () => ({ body: '<p>A kernel density estimate (KDE) puts a small Gaussian bump of width h on every training point and averages them. Sampling is simple: pick a training point at random, then add Gaussian noise of standard deviation h. Small h copies the training points; large h blurs the shape away. The chart scores every h.</p>', tex: ['\\hat p(x)=\\frac1n\\sum_{i=1}^n\\mathcal N(x;\\,x_i,\\,h^2I)', 'x=x_J+h\\,z,\\quad J\\sim\\text{Uniform}\\{1..n\\},\\ z\\sim\\mathcal N(0,I)', '\\operatorname{Cov}[x]=\\operatorname{Cov}[x_J]+h^2I'] }),
      gan: () => ({ body: '<p>A generative adversarial network (GAN) has two small neural networks. The generator G turns noise z into a point; the discriminator D guesses the probability that a point is real. D trains to tell them apart; G trains to fool D. The background shows D(x); the arrows show where each fake point is pushed (minus the gradient of the generator loss).</p><p>Watch for mode collapse: the generator may cover only some of the ring\'s modes, or hop from one to another.</p>', tex: ['\\min_G\\max_D\\ \\mathbb E_{x}\\big[\\log D(x)\\big]+\\mathbb E_{z}\\big[\\log(1-D(G(z)))\\big]', 'L_D=-\\log D(x)-\\log\\big(1-D(G(z))\\big),\\qquad L_G^{\\text{NS}}=-\\log D(G(z))'] }),
      vae: () => ({ body: '<p>A variational autoencoder (VAE) has an encoder that maps a point to a Gaussian in a 2-D latent space (mean μ, standard deviation σ) and a decoder that maps a latent z back to a point. Training maximizes the evidence lower bound (ELBO): reconstruct well, but keep each encoder Gaussian close to the prior N(0, I), measured by the Kullback-Leibler (KL) divergence. β weights the KL term. To generate, draw z from the prior and decode it.</p>', tex: ['\\text{ELBO}=\\mathbb E_{q(z\\mid x)}\\big[\\log p(x\\mid z)\\big]-\\mathrm{KL}\\big(q(z\\mid x)\\,\\Vert\\,\\mathcal N(0,I)\\big)', 'z=\\mu+\\sigma\\odot\\varepsilon,\\ \\varepsilon\\sim\\mathcal N(0,I)\\quad\\text{(reparameterization)}', 'L=\\frac{\\lVert x-\\hat x\\rVert^2}{2\\sigma_x^2}+\\beta\\cdot\\tfrac12\\sum_j\\big(\\mu_j^2+\\sigma_j^2-1-\\log\\sigma_j^2\\big)'] }),
      diff: () => ({ body: `<p>Diffusion destroys data step by step with Gaussian noise (the forward process), then learns to undo it (the reverse process). Each reverse step needs the noise estimate ε̂, equivalently the score ∇ log p<sub>t</sub>(x) (the arrows). This lab uses the ${SCORE[st.score]}.</p>`
        + (st.score === 'oracle' ? '<p class="gn-warn">The exact oracle is the score of the training points themselves (a mixture of Gaussians, one per point). It is the exact minimizer of the denoising loss below on the training set, so it reproduces the training set: many samples land on near copies of training points (the Copies tile). That is memorization, not generalization.</p>' : st.score === 'smooth' ? '<p>The smoothed oracle blurs every training point by a Gaussian first, which is what a network that cannot fit every point exactly tends to learn. Its samples spread between the training points.</p>' : '<p>The network ε<sub>θ</sub>(x<sub>t</sub>, t) is a small multilayer perceptron trained live to predict the added noise. It sees the noise level √(1−ᾱ<sub>t</sub>), which is a function of t, so it works for any schedule.</p>')
        + '<p>Two samplers: DDPM (denoising diffusion probabilistic model) adds fresh noise σ<sub>t</sub>z at every step; DDIM (denoising diffusion implicit model, η = 0) adds none, so the same starting noise always gives the same sample. DDIM is a step of the probability-flow ordinary differential equation (ODE).</p><p>Pin a particle to follow its whole path; drag the step slider to scrub time.</p>',
        tex: ['q(x_t\\mid x_0)=\\mathcal N\\big(\\sqrt{\\bar\\alpha_t}\\,x_0,\\ (1-\\bar\\alpha_t)I\\big),\\quad \\bar\\alpha_t=\\prod_{s\\le t}(1-\\beta_s)', '\\text{DDPM: } x_{t-1}=\\frac{1}{\\sqrt{\\alpha_t}}\\Big(x_t-\\frac{\\beta_t}{\\sqrt{1-\\bar\\alpha_t}}\\hat\\varepsilon\\Big)+\\sigma_t z,\\quad \\sigma_t^2=\\tilde\\beta_t=\\frac{1-\\bar\\alpha_{t-1}}{1-\\bar\\alpha_t}\\beta_t', '\\text{DDIM: } x_{t-1}=\\sqrt{\\bar\\alpha_{t-1}}\\,\\hat x_0+\\sqrt{1-\\bar\\alpha_{t-1}}\\,\\hat\\varepsilon,\\quad \\hat x_0=\\frac{x_t-\\sqrt{1-\\bar\\alpha_t}\\,\\hat\\varepsilon}{\\sqrt{\\bar\\alpha_t}}', '\\nabla\\log p_t(x)=-\\frac{\\hat\\varepsilon}{\\sqrt{1-\\bar\\alpha_t}}', 'L(\\theta)=\\mathbb E_{x_0,t,\\varepsilon}\\big\\lVert\\varepsilon-\\varepsilon_\\theta(\\sqrt{\\bar\\alpha_t}x_0+\\sqrt{1-\\bar\\alpha_t}\\,\\varepsilon,\\,t)\\big\\rVert^2'].concat(st.score === 'net' ? [] : ['p_t(x)=\\frac1N\\sum_i\\mathcal N\\big(x;\\sqrt{\\bar\\alpha_t}\\mu_i,\\ (\\bar\\alpha_t h^2+1-\\bar\\alpha_t)I\\big)' + (st.score === 'oracle' ? ',\\ h=0' : `,\\ h=${T.n(st.bw, 3)}`)]) })
    };
    function cardGMM(sel, C) {
      if (!gmm) return { title: 'No mixture yet', body: '<p>Add at least two training points.</p>' };
      if (sel.kind === 'comp') {
        if (!gmm.means[sel.id]) return { title: 'That component is gone', body: '<p>K changed. Click another ellipse center.</p>' };
        const k = sel.id, R = A.gmmLogResp(X, gmm), Nk = R.reduce((s, r) => s + Math.exp(r.l[k]), 0), S = gmm.covs[k];
        return { kicker: 'Mixture component ' + (k + 1), color: C.P[k % 8], title: `Weight π = ${F(gmm.weights[k], 3)}`, body: `<p>This Gaussian owns ${F(Nk, 1)} of the ${X.length} training points (the sum of its responsibilities). The M step sets its weight, mean and covariance from those soft counts.</p>`, tex: [`\\pi_{${k + 1}}=\\frac{N_k}{n}=\\frac{${T.n(Nk, 2)}}{${X.length}}=${T.n(gmm.weights[k], 3)}`, `\\mu_{${k + 1}}=${tv(gmm.means[k])},\\quad \\Sigma_{${k + 1}}=${T.mat(S, 3)}`], rows: [['standard deviations', `${F(Math.sqrt(S[0][0]), 3)}, ${F(Math.sqrt(S[1][1]), 3)}`], ['correlation', F(S[0][1] / Math.sqrt(S[0][0] * S[1][1]), 3)]] };
      }
      const x = sel.kind === 'gen' ? gen[sel.id] && gen[sel.id].x : sel.kind === 'data' ? X[sel.id] : sel.x;
      if (!x) return null;
      const e = A.gmmExplain(gmm, x), rows = e.resp.map((r, k) => [r, k]).sort((a, b) => b[0] - a[0]).slice(0, 5).map(([r, k]) => [`${sw(C.P[k % 8])}component ${k + 1}`, bar(r, C.P[k % 8])]);
      if (sel.kind === 'gen') {
        const g = gen[sel.id], k = g.comp, b = bank[sel.id], Lc = A.chol2(gmm.covs[k]);
        return { kicker: 'Generated sample #' + sel.id, color: C.P[k % 8], title: `Drawn from component ${k + 1}`, body: `<p>Its uniform number u = ${F(b.u, 3)} fell in component ${k + 1}'s slice of the cumulative weights, so it was drawn from that Gaussian: the mean plus the Cholesky factor L (with LLᵀ = Σ) times standard normal noise z.</p>`, tex: [`x=\\mu_{${k + 1}}+L_{${k + 1}}z=${tv(gmm.means[k])}+${T.mat(Lc, 3)}${tv(b.z, 2)}=${tv(g.x)}`], rows: [['responsibilities at this x', '']].concat(rows) };
      }
      return { kicker: sel.kind === 'data' ? 'Training point #' + sel.id : `The place ${vec(x, 2)}`, color: C.blue, title: `log p(x) = ${F(e.logDensity, 3)}`, body: '<p>The E step splits this point among the components in proportion to π<sub>k</sub> times each Gaussian\'s density here.</p>', tex: `p(x)=\\sum_k\\pi_k\\,\\mathcal N(x;\\mu_k,\\Sigma_k),\\quad \\log p(${T.n(x[0], 2)},${T.n(x[1], 2)})=${T.n(e.logDensity, 3)}`, rows };
    }
    function cardKDE(sel, C) {
      if (!X.length) return { title: 'No data', body: '<p>Add training points.</p>' };
      if (sel.kind === 'gen' && gen[sel.id]) {
        const g = gen[sel.id], b = bank[sel.id], s = X[g.src];
        return { kicker: 'Generated sample #' + sel.id, color: C.orange, title: `A copy of training point #${g.src}, blurred`, body: `<p>u = ${F(b.u, 3)} picked training point #${g.src} (u × n rounded down); the sample is that point plus h times standard normal noise. The dashed circle has radius h.</p>`, tex: `x=x_{${g.src}}+h\\,z=${tv(s)}+${T.n(st.h, 3)}${tv(b.z, 2)}=${tv(g.x)}`, rows: [['distance moved', F(Math.hypot(g.x[0] - s[0], g.x[1] - s[1]), 3)], ['bandwidth h', F(st.h, 3)]] };
      }
      const x = sel.kind === 'data' ? X[sel.id] : sel.x;
      if (!x) return null;
      const e = A.kdeExplain(X, st.h, x), top = e.share.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]).slice(0, 5);
      return { kicker: sel.kind === 'data' ? 'Training point #' + sel.id + ' (a kernel center)' : `The place ${vec(x, 2)}`, color: C.orange, title: `log p̂(x) = ${F(e.logDensity, 3)}`, body: `<p>The density here is the average of ${X.length} Gaussian bumps. The nearest kernels contribute almost all of it${sel.kind === 'data' ? '; the circles show this kernel\'s h and 2h' : ''}.</p>`, tex: `\\hat p(x)=\\frac1{${X.length}}\\sum_i\\frac{1}{2\\pi h^2}e^{-\\lVert x-x_i\\rVert^2/2h^2},\\ \\ h=${T.n(st.h, 3)}`, rows: [['kernel', 'share of p̂(x)']].concat(top.map(([s, i]) => [`#${i} at ${vec(X[i], 2)}`, bar(s, C.orange)])) };
    }
    function cardGAN(sel, C) {
      const ns = ganM.loss === 'ns';
      if (sel.kind === 'z') {
        const x = ganM.gen(sel.z), d = ganM.d(x);
        return { kicker: 'Latent point', color: zcolor(sel.z, C), title: `G(z) lands at ${vec(x, 2)}`, body: `<p>The generator maps this z to the marked point. The discriminator gives it D = ${F(d, 3)}. Nearby z map to nearby points: the generator is a smooth function, so covering separate modes forces it to stretch the latent plane.</p>`, tex: `G${tv(sel.z, 2)}=${tv(x)},\\quad D(G(z))=${T.n(d, 3)}` };
      }
      const x = sel.kind === 'gen' ? gen[sel.id] && gen[sel.id].x : sel.kind === 'data' ? X[sel.id] : sel.x;
      if (!x) return null;
      const e = ganM.genGrad(x), lr = A.softplus(-e.logit), lf = A.softplus(e.logit);
      const rows = [['discriminator logit a', F(e.logit, 3)], ['D(x) = σ(a)', F(e.D, 3)], ['−log D(x) (if real)', F(lr, 3)], ['−log(1 − D(x)) (if fake)', F(lf, 3)]];
      const gtex = `\\nabla_x L_G=\\frac{\\partial L_G}{\\partial a}\\nabla_x a=(${T.n(e.dLda, 3)})\\nabla_x a=${tv(e.grad)}`;
      if (sel.kind === 'gen') {
        const z = gen[sel.id].z;
        return { kicker: 'Fake point #' + sel.id, color: zcolor(z, C), title: e.D > 0.5 ? `D is fooled: ${F(e.D, 3)} "real"` : `D calls it fake: ${F(e.D, 3)} "real"`, body: `<p>This point is G(z) for z = ${vec(z, 2)}. Its generator loss is ${ns ? '−log D(x)' : 'log(1 − D(x))'} = ${F(e.lossG, 3)}. The bold arrow is −∇ₓL<sub>G</sub>: backpropagation through D tells G which way to move this point to look more real.${ns ? '' : ' With the minimax loss, ∂L/∂a = −D(x) is tiny when D is confident the point is fake, so the generator barely learns (saturation).'}</p>`, tex: [ns ? `L_G=-\\log D(x)=${T.n(e.lossG, 3)},\\quad \\frac{\\partial L_G}{\\partial a}=D(x)-1` : `L_G=\\log(1-D(x))=${T.n(e.lossG, 3)},\\quad \\frac{\\partial L_G}{\\partial a}=-D(x)`, gtex], rows };
      }
      return { kicker: sel.kind === 'data' ? 'Real training point #' + sel.id : `The place ${vec(x, 2)}`, color: e.D > 0.5 ? C.teal : C.rose, title: `D(x) = ${F(e.D, 3)}`, body: `<p>${sel.kind === 'data' ? `D should say "real" here. Its loss on this point is −log D(x) = ${F(lr, 3)}.` : 'The discriminator\'s belief that a point here is real. Teal regions attract fake points; rose regions repel them.'} A perfect generator would leave D = 0.5 everywhere (loss log 4 ≈ 1.386 per pair).</p>`, tex: [`D(x)=\\sigma(a)=\\frac{1}{1+e^{${T.n(-e.logit, 3)}}}=${T.n(e.D, 3)}`, gtex], rows };
    }
    function cardVAE(sel, C) {
      if (sel.kind === 'z' || sel.kind === 'gen') {
        const z = sel.kind === 'z' ? sel.z : gen[sel.id] && gen[sel.id].z;
        if (!z) return null;
        const mu = vaeM.decode(z), lp = -Math.log(2 * Math.PI) - 0.5 * (z[0] * z[0] + z[1] * z[1]);
        const g = sel.kind === 'gen' ? gen[sel.id] : null;
        return { kicker: sel.kind === 'z' ? 'Latent point' : 'Generated sample #' + sel.id, color: zcolor(z, C), title: `Decoder mean ${vec(mu, 2)}`, body: `<p>${sel.kind === 'gen' ? 'This sample started as z drawn from the prior N(0, I). ' : ''}The decoder maps z to the mean of p(x | z) = N(x̂, σₓ²I) with σₓ = ${vaeM.sx}.${g && st.dnoise ? ' The sample adds σₓ times its own noise.' : ''} Latent points far outside the dashed circles (1 and 2 standard deviations of the prior) are rarely drawn, so the decoder is untrained there.</p>`, tex: [`\\hat x=\\text{dec}${tv(z, 2)}=${tv(mu)}`].concat(g && st.dnoise ? [`x=\\hat x+\\sigma_x\\varepsilon=${tv(mu)}+${vaeM.sx}${tv(g.e, 2)}=${tv(g.x)}`] : []), rows: [['log prior density log N(z; 0, I)', F(lp, 3)]] };
      }
      const x = sel.kind === 'data' ? X[sel.id] : sel.x;
      if (!x) return null;
      const e = vaeExplain(x, sel.kind === 'data' ? sel.id : 0), s2 = vaeM.sx * vaeM.sx;
      return { kicker: sel.kind === 'data' ? 'Training point #' + sel.id : `The place ${vec(x, 2)} (encoded as if it were data)`, color: C.purple, title: `ELBO ≈ ${F(e.elbo, 2)}`, body: `<p>The encoder maps x to a Gaussian in latent space (the ellipse on the right), one sample z is drawn from it with fixed noise ε, and the decoder maps z back (purple point). The objective adds the reconstruction error and β times the KL term (β = ${F(vaeM.beta, 2)}).</p>`,
        tex: [`\\mu=${tv(e.mu)},\\ \\ \\sigma=${tv(e.sd)}`, `z=\\mu+\\sigma\\odot\\varepsilon=${tv(e.mu, 2)}+${tv(e.sd, 2)}\\odot${tv(e.eps, 2)}=${tv(e.z)}`, `\\hat x=\\text{dec}(z)=${tv(e.xh)},\\quad \\frac{\\lVert x-\\hat x\\rVert^2}{2\\sigma_x^2}=${T.n(e.rec, 3)}`, `\\mathrm{KL}=\\tfrac12\\sum_j(\\mu_j^2+\\sigma_j^2-1-\\log\\sigma_j^2)=${T.n(e.kl, 3)}`, `\\text{ELBO}=-${T.n(e.rec, 3)}-\\log(2\\pi\\sigma_x^2)-${T.n(e.kl, 3)}=${T.n(e.elbo, 3)}`],
        rows: [['training objective L', F(e.loss, 3)], ['σₓ² (decoder variance)', F(s2, 3)], ['reconstruction error ‖x − x̂‖', F(Math.hypot(x[0] - e.xh[0], x[1] - e.xh[1]), 3)]] };
    }
    function cardDiff(sel, C) {
      if (!X.length) return { title: 'No data', body: '<p>Add training points.</p>' };
      const t = curT(st.k), ab = sch.abar[t];
      if (sel.kind === 'part' && res) {
        const i = sel.id, last = res.path.length - 1, k = Math.min(st.k, last - 1);
        if (!res.path[0][i] || k < 0) return null;
        const c = res.coef[k], x = res.path[k][i], e = res.eps[k][i], z = res.zs[k][i], nx = res.path[k + 1][i], x0 = res.x0s[k][i];
        const sc = [-e[0] / Math.sqrt(1 - c.abT), -e[1] / Math.sqrt(1 - c.abT)];
        const skipped = c.t - c.s > 1, ddim = res.sampler === 'ddim';
        const tex = [`\\bar\\alpha_{${c.t}}=${T.n(c.abT, 4)},\\ \\ \\bar\\alpha_{${c.s}}=${T.n(c.abS, 4)},\\ \\ \\alpha${skipped ? "'" : ''}=\\frac{\\bar\\alpha_{${c.t}}}{\\bar\\alpha_{${c.s}}}=${T.n(c.alpha, 4)},\\ \\ \\beta${skipped ? "'" : ''}=${T.n(c.beta, 4)}`,
          `\\hat\\varepsilon=${tv(e)},\\quad \\nabla\\log p_t=-\\frac{\\hat\\varepsilon}{\\sqrt{1-\\bar\\alpha_t}}=${tv(sc, 2)}`];
        if (ddim) tex.push(`\\hat x_0=\\frac{x_t-\\sqrt{1-\\bar\\alpha_t}\\,\\hat\\varepsilon}{\\sqrt{\\bar\\alpha_t}}=${tv(x0)}`, `x_{${c.s}}=\\sqrt{\\bar\\alpha_{${c.s}}}\\,\\hat x_0+\\sqrt{1-\\bar\\alpha_{${c.s}}}\\,\\hat\\varepsilon=${T.n(Math.sqrt(c.abS), 3)}${tv(x0, 2)}+${T.n(Math.sqrt(1 - c.abS), 3)}${tv(e, 2)}=${tv(nx)}`);
        else tex.push(`x_{${c.s}}=\\tfrac{1}{\\sqrt{\\alpha}}\\Big(x_t-\\tfrac{\\beta}{\\sqrt{1-\\bar\\alpha_t}}\\hat\\varepsilon\\Big)+\\sigma z=${T.n(c.c1, 3)}\\Big(${tv(x, 2)}-${T.n(c.c2, 3)}${tv(e, 2)}\\Big)+${T.n(c.sigma, 3)}${tv(z, 2)}=${tv(nx)}`);
        let note = `<p>Particle #${i} at t = ${c.t}, position ${vec(x, 3)}. ${ddim ? 'DDIM (η = 0) moves deterministically: it predicts the clean point x̂₀ and re-noises it to the next noise level with the same ε̂. It is a step of the probability-flow ODE.' : `DDPM removes the predicted noise and adds fresh noise σz, with σ² the posterior variance β̃ = (1 − ᾱ_s)/(1 − ᾱ_t)·β${c.s === 0 ? ' (zero on the last step)' : ''}.`}${skipped ? ` The sampler skips from t = ${c.t} to ${c.s}, so α and β are the respaced values α′ = ᾱ_t/ᾱ_s, β′ = 1 − α′.` : ''}</p>`;
        const rows = [['next step', `t = ${c.t} → ${c.s}`], ['predicted clean point x̂₀', vec(x0)]];
        if (st.score !== 'net') { const m = A.mixScore(X, c.abT, st.score === 'smooth' ? st.bw : 0, x); rows.push(['strongest training point', `#${m.top}, weight ${F(m.maxW, 3)}`]); if (st.score === 'oracle' && m.maxW > 0.9) note += `<p class="gn-warn">One training point (#${m.top}) carries ${(100 * m.maxW).toFixed(0)}% of the weight: the oracle is pulling this particle onto a copy of it.</p>`; }
        if (resB && resB.path[0][i]) rows.push(['right panel, final position', vec(resB.final[i])]);
        rows.push(['final position (t = 0)', vec(res.final[i])]);
        return { kicker: `${ddim ? 'DDIM' : 'DDPM'} step · ${SCORE[st.score]}`, color: C.blue, title: `Particle #${i}: t = ${c.t} → ${c.s}`, body: note + (st.k >= last ? '<p>(At t = 0 the path is finished: this is its last step.)</p>' : ''), tex, rows };
      }
      if (sel.kind === 'data' && X[sel.id]) {
        const x0 = X[sel.id], ep = fwdEps[sel.id] || [0, 0], xt = A.noisy(x0, ep, ab), mdl = scoreModel(), eh = ab < 1 ? mdl.eps(xt, ab) : [0, 0];
        const xh = ab < 1 ? [(xt[0] - Math.sqrt(1 - ab) * eh[0]) / Math.sqrt(ab), (xt[1] - Math.sqrt(1 - ab) * eh[1]) / Math.sqrt(ab)] : x0;
        return { kicker: 'Training point #' + sel.id + ' · forward noising', color: C.slate, title: `t = ${t}: ${(100 * Math.sqrt(ab)).toFixed(0)}% signal`, body: '<p>The forward process jumps straight to any t: shrink the point by √ᾱ<sub>t</sub> and add √(1−ᾱ<sub>t</sub>) times its own fixed noise ε. The denoiser then tries to recover the noise from x<sub>t</sub> alone (green point on the right).</p>', tex: [`x_t=\\sqrt{\\bar\\alpha_t}\\,x_0+\\sqrt{1-\\bar\\alpha_t}\\,\\varepsilon=${T.n(Math.sqrt(ab), 3)}${tv(x0, 2)}+${T.n(Math.sqrt(1 - ab), 3)}${tv(ep, 2)}=${tv(xt)}`, `\\hat\\varepsilon=${tv(eh)}\\ \\ (\\text{true }\\varepsilon=${tv(ep, 3)}),\\quad \\hat x_0=${tv(xh)}`], rows: [['ᾱₜ', F(ab, 4)], ['noise error ‖ε̂ − ε‖²', F((eh[0] - ep[0]) ** 2 + (eh[1] - ep[1]) ** 2, 3)]] };
      }
      if (sel.kind === 'q') {
        const x = sel.x, mdl = scoreModel(); if (ab >= 1) return { title: 't = 0', body: '<p>At t = 0 there is no noise and the score of the empirical data is undefined. Move the step slider.</p>' };
        const s = mdl.score(x, ab), e = mdl.eps(x, ab), tw = [(x[0] + (1 - ab) * s[0]) / Math.sqrt(ab), (x[1] + (1 - ab) * s[1]) / Math.sqrt(ab)];
        const rows = [['ᾱₜ', F(ab, 4)], ['|score|', F(Math.hypot(s[0], s[1]), 3)]];
        if (st.score !== 'net') { const m = A.mixScore(X, ab, st.score === 'smooth' ? st.bw : 0, x); rows.push(['log pₜ(x)', F(m.logp, 3)], ['strongest training point', `#${m.top}, weight ${F(m.maxW, 3)}`]); }
        return { kicker: `The place ${vec(x, 2)} at t = ${t}`, color: C.teal, title: 'Score: the direction of higher density', body: `<p>The score points toward where noised data is denser. Tweedie\'s formula turns it into the best guess of the clean point (the teal dot${st.score === 'net' ? ', not drawn for the network' : ''}).</p>`, tex: [`\\nabla\\log p_t(x)=${tv(s)},\\quad \\hat\\varepsilon=-\\sqrt{1-\\bar\\alpha_t}\\,\\nabla\\log p_t=${tv(e)}`, `\\mathbb E[x_0\\mid x_t]=\\frac{x_t+(1-\\bar\\alpha_t)\\nabla\\log p_t}{\\sqrt{\\bar\\alpha_t}}=${tv(tw)}`], rows };
      }
      return null;
    }
    // where a selection sits, for the table units under its card
    const selPos = sel => (sel.kind === 'data' ? X[sel.id] : sel.kind === 'q' ? sel.x : sel.kind === 'gen' ? gen[sel.id] && gen[sel.id].x : sel.kind === 'part' && res ? res.path[Math.min(st.k, res.path.length - 1)][sel.id] : null);
    const insp = PG.inspector(L.insp, {
      same: (a, b) => a && b && a.kind === b.kind && a.id === b.id && (a.slot || 'A') === (b.slot || 'A'),
      idle: () => {
        if (mixOn()) return modeIdle();
        const c = IDLE[st.method](); c.kicker = NAME[st.method]; c.title = 'How it generates'; c.foot = METRIC_FOOT + extAbout(); return c;
      },
      explain: sel => {
        if (mixOn()) return sel.kind === 'box' && !hidden() ? boxCard(sel) || modeIdle() : modeIdle();   // a hover or pin left over from Classic shows the mode's card
        if (sel.kind === 'box') return null;
        const C = PG.col(), m = st.method;
        const c = m === 'gmm' ? cardGMM(sel, C) : m === 'kde' ? cardKDE(sel, C) : m === 'gan' ? (ganM ? cardGAN(sel, C) : null) : m === 'vae' ? (vaeM ? cardVAE(sel, C) : null) : cardDiff(sel, C);
        const x = EXT && c ? selPos(sel) : null;
        if (x) c.foot = (c.foot ? c.foot + ' ' : '') + `<b>In the table's units${sel.kind === 'data' && EXT.built.rows ? `, data row ${EXT.built.rows[sel.id] + 1}` : ''}:</b> ${inTable(x)}.`;
        return c;
      },
      onPin: () => draw()
    });

    /* ---------- start ---------- */
    syncRail();
    ensureNets();
    newData(true);
    buildOptions();
    update(true);
    if (st.method === 'gan' || st.method === 'vae') { if (X.length) runner.play(); }
    if (st.method === 'diff' && st.score === 'net') startNet();
    if (st.mx === 'guess') newQuestion(false);
    runner.el.addEventListener('click', e => { if (e.target.closest('button')) stopStory(); }, true);   // the runner and the replay never run together
    L.stage.style.position = 'relative';
    const offDrop = hasData() ? PG.data.dropTarget(L.stage, f => openData(f)) : () => {};
    const offR = PG.onResize(L.stage, () => { for (const k in heatCache) delete heatCache[k]; draw(); }), offT = PG.onTheme(() => { draw(); renderPanel(); });
    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Pick a target and a method:</b> a Gaussian mixture, a kernel density estimate (KDE), a generative adversarial network (GAN), a variational autoencoder (VAE) or a diffusion model. The faint dots are the training points; the colored dots are ${NG} generated samples. The same target works for all five methods, so you can compare them on equal terms. "Draw your own" lets you paint the training points (Paint, then drag; Erase removes them).</li>
<li><b>Inspect.</b> Hover anything to preview, click to pin: a generated sample, a training point, a mixture component (its center cross), a latent point (right panel, for the GAN and the VAE), a diffusion particle, or an empty place. The Inspector shows the formula with this point's numbers. Esc clears the pin.</li>
<li><b>Run.</b> The run controls step expectation-maximization (EM) for the mixture, train the GAN and the VAE live, and play the diffusion timeline. The GAN also has single discriminator and generator steps.</li>
<li><b>Diffusion.</b> Two samplers: DDPM (denoising diffusion probabilistic model, stochastic) and DDIM (denoising diffusion implicit model, deterministic: a step of the probability-flow ordinary differential equation, ODE). Drag the step slider (or use the arrow keys on the plane) to scrub time. Pin a particle to see its whole path with the score arrows along it. Compare two samplers or two step counts in the right panel, from the same starting noise.</li>
<li><b>Quality.</b> Energy distance compares the generated samples with a fresh sample of the target (lower is better; the note gives the score of a fresh sample for scale). On the ring, the lab also counts how many of the 8 modes are covered.</li>
<li><b>Explain modes.</b> The tabs above the lab take diffusion apart; "Classic" is the lab with all five methods. Click a particle on the plane to follow it. <i>Detective</i> draws one denoising step as a block diagram with the real numbers of the noise schedule (β, α, ᾱ), and shows how the step adds up: keep part of x<sub>t</sub>, remove part of the predicted noise, add fresh noise. <i>Step by step</i> replays the process one box at a time while the plane draws each piece. <i>Showdown</i> runs a rival from the same starting noise with one change (the sampler, the number of steps, or the exact against the smoothed score) and joins the endpoints that end far apart. <i>Guess first</i> asks where a noisy particle will land before it gets there. Click any box or bar for its math in the Inspector. The forward process works in Detective and Step by step too.</li>
${hasData() ? `<li><b>Your data.</b> “Your data…” opens a table: choose a .csv file, drop it on the plane, paste it, or start from real data (iris flowers, wine, breast cancer cells). Pick two number columns, or let principal component analysis (PCA) squeeze many columns into two; no answer column is needed. The points are rescaled to fit the plane and every method learns their shape. The table is read in your browser and never uploaded.</li>` : ''}</ul>
<h2>Things to try</h2>
<ul><li><b>Memorization.</b> Diffusion with the exact oracle (the defaults: T = 200, cosine schedule, 200 steps). Read the Copies tile and pin a particle near the end: why do so many samples land on training points? Then switch to Smoothed: what does the bandwidth trade?</li>
<li><b>Deterministic versus stochastic.</b> Diffusion with the smoothed score, Compare: other sampler. Both panels start from the same noise \\(x_T\\). Press "New z only" a few times: which panel changes, and why? Then set 5 sampling steps: which sampler degrades less?</li>
<li><b>Mode collapse.</b> GAN on the ring with the generator learning rate near 0.003 and the discriminator near 0.0003, then Reset and Train. Watch the generator chase one or two modes at a time. Then set both to 0.001 and Reset. How many modes does each run cover after about 1500 iterations?</li>
<li><b>Saturation.</b> GAN with the Minimax generator loss: pin a fake point where D is near 0 and compare \\(\\partial L_G/\\partial a\\) with the non-saturating loss.</li>
<li><b>The KL trade-off.</b> VAE on two moons with β = 0.02, then β = 5. Watch the latent view and the samples: when does the encoder ignore the prior, and when does it ignore the data?</li>
<li><b>Choosing h.</b> KDE on the Swiss roll: find the bandwidth with the lowest energy distance on the chart, then compare h = 0.01 (copies) and h = 0.5 (blur).</li>
<li><b>EM step by step.</b> Mixture with K = 8 on the ring: press Reset, then EM step a few times and watch the soft assignments sharpen. Try K = 3: which modes get merged?</li>
<li><b>When does a particle decide?</b> Guess first on the ring, from Pure noise, then Halfway, then Three quarters. How does your score change, and how far was the clean guess x̂₀ from the landing place each time?</li>
<li><b>Same start, other score.</b> Showdown with Score: run A uses the exact oracle, run B the smoothed one. Compare the Copies row, then follow one particle in both panels.</li></ul>
<p>Everything here is computed in your browser and checked against closed forms, NumPy, SciPy and scikit-learn (EM against GaussianMixture, kernel density against KernelDensity, the oracle score against finite differences, the samplers against their update formulas).</p>`);
    return {
      destroy() { dead = true; stopStory(); runner.destroy(); stopNet(); offs.forEach(f => f()); offR(); offT(); offDrop(); insp.destroy(); modeBar.destroy(); cancelAnimationFrame(dsoon); }
    };
  });
})();
