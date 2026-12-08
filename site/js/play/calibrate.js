/* Playgrounds · Calibration and conformal lab (#play-calibrate).
   Part A: a binary classifier's probabilities, checked with a reliability diagram, the expected calibration error (ECE),
     the Brier score and the log loss on a test set, and fixed by a calibration map fitted on a validation set:
     temperature scaling, Platt scaling or isotonic regression (A and B side by side). Run fits all three step by step
     (Newton steps for T and for Platt's a, b; pool-adjacent-violators steps for isotonic).
   Part B: split conformal regression on section 8.3's model (c8callib in js/widgets-ch08.js): α, the calibration set
     and the score (same width |y − ŷ| or scaled width |y − ŷ| / σ̂(x)); Run repeats random splits and builds the
     coverage histogram.
   Modes (link param mx): Classic; Inside the math (a block diagram with Replay); Guess first.
   Your data (catalog uses 'data'): Part A a 0/1 label and a probability or score; Part B x and y, or y and a prediction. */
(function () {
  'use strict';
  const A = window.PGA.calibrate, esc = PG.esc, F = PG.fmt, T = PG.tex.n;
  const MIXES = [
    ['classic', 'Classic', ''],
    ['pipe', 'Inside the math', 'A block diagram of the computation with the current numbers. Replay builds it one box at a time; click a box for its math.'],
    ['guess', 'Guess first', 'Make a guess, then the lab fits or repeats the splits and shows whether you were right.']
  ];
  const KINDS = Object.keys(A.KINDS);
  const METH = [['none', 'No calibration'], ['temp', 'Temperature scaling'], ['platt', 'Platt scaling'], ['iso', 'Isotonic regression']];
  const SHORT = { none: 'raw', temp: 'temperature', platt: 'Platt', iso: 'isotonic' };
  const NCS = [5, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200, 300, 500, 750, 1000];
  const SPLITS = 1000, GUESS_SPLITS = 200;
  const C0 = n => `var(--p-${n})`;

  if (!document.getElementById('cb-style')) {
    const s = document.createElement('style'); s.id = 'cb-style';
    s.textContent = '.pg-stage.cb-stage{grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:minmax(0,1.45fr) minmax(0,1fr)}'
      + '.pg-stage.cb-mix{grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:20em 12.5em auto;align-content:start}'
      + '.pg-stage .cb-wide,.pg-stage>.pg-dpanel{grid-column:1/-1}'
      + '.cb-bar{display:flex;gap:.4em;align-items:center;flex-wrap:wrap;margin:.1em 0 .5em;font-size:.92em;color:var(--ink-2)}'
      + '.cb-src{font-size:.86em;line-height:1.4;padding:.5em .6em;border:1px solid var(--line);border-radius:8px;background:var(--sunk);display:flex;flex-direction:column;gap:.3em;margin:.3em 0}.cb-src[hidden]{display:none}'
      + '.cb-cite{font-size:.9em;color:var(--ink-2)}.cb-msg{color:var(--warn)}'
      + '.cb-tab{width:100%;border-collapse:collapse;font-size:.8em;margin:.2em 0}.cb-tab th,.cb-tab td{padding:.15em .3em;text-align:right;border-bottom:1px solid var(--line)}.cb-tab th:first-child,.cb-tab td:first-child{text-align:left}'
      + '.cb-tab .a{color:var(--p-blue);font-weight:700}.cb-tab .b{color:var(--p-purple);font-weight:700}'
      + '.cb-guess{min-height:15em}.cb-guess .pg-guess{padding:.6em .4em}.cb-verdict{text-align:center;margin:.4em 0 0;min-height:3em}'
      + '.cb-guess .btn:disabled{opacity:.5;cursor:default}.cb-guess .btn[aria-pressed=true]{opacity:1;background:color-mix(in srgb,var(--c) 18%,var(--surface));font-weight:700}'
      + '.cb-verdict b.ok{color:var(--good)}.cb-verdict b.no{color:var(--warn)}'
      + '@media (max-width:760px){.pg-stage.cb-stage,.pg-stage.cb-mix{grid-template-columns:minmax(0,1fr);grid-template-rows:auto}.pg-stage>.pg-cv.cb-big{min-height:0;height:78vw}.pg-stage>.pg-cv.cb-small{min-height:0;height:60vw}}';
    document.head.appendChild(s);
  }

  PG.register('calibrate', function (body, api) {
    const Q = api.params, HAS_DATA = !!(PG.data && window.PGA.data);
    const num = (v, lo, hi, d) => { const x = +v; return v != null && v !== '' && isFinite(x) ? Math.max(lo, Math.min(hi, x)) : d; };
    const st = {
      part: Q.p === 'B' ? 'B' : 'A',
      mx: MIXES.some(m => m[0] === Q.mx) ? Q.mx : 'classic',
      dA: KINDS.includes(Q.d) || (HAS_DATA && ['own', 'sprob', 'ssvm'].includes(Q.d)) ? Q.d : 'over',
      nv: Math.round(num(Q.nv, 50, 2000, 500) / 50) * 50, M: Math.round(num(Q.M, 3, 25, 10)), bn: Q.bn === 'count' ? 'count' : 'width',
      ma: METH.some(m => m[0] === Q.ma) ? Q.ma : 'temp', mb: METH.some(m => m[0] === Q.mb) ? Q.mb : 'iso',
      T: 1, raw: Q.raw !== '0', tru: Q.tru !== '0',
      dB: HAS_DATA && ['own', 'sxy', 'spred'].includes(Q.dB) ? Q.dB : 'sec',
      al: Math.round(num(Q.al, 0.01, 0.5, 0.1) * 100) / 100, nc: Math.round(num(Q.nc, 5, 1000, 100)), sc: ['abs', 'scaled', 'both'].includes(Q.sc) ? Q.sc : 'both',
      bm: Q.bm === 'pred' ? 'pred' : 'x', showCal: Q.cal === '1',
      rev: -1, guess: null, score: { A: [0, 0], B: [0, 0] }, gq: 0
    };

    /* ---------- state ---------- */
    let VA = null, TA = null, fits = null, EA = null, nllCache = null;
    let EXTA = null, EXTB = null, extMsgA = '', extMsgB = '';
    let split = 0, RB = null, covA = [], covB = [], dead = false, playT = 0, replayT = 0;
    let pSel = 0.8, xSel = null;

    /* ---------- layout ---------- */
    const L = PG.layout(body);
    const grow = PG.grow(body, { stick: st.mx === 'classic' });
    const modeBar = PG.modes(body, MIXES, st.mx, v => setMix(v));

    const gPart = PG.ui.group(L.rail, 'Part', { lead: true });
    const segPart = PG.ui.seg(gPart, { label: '', value: st.part, options: [['A', 'A · Calibration', 'Are the probabilities honest? Fix them with a calibration map'], ['B', 'B · Conformal', 'Prediction bands with a guaranteed hit rate']], onChange: v => setPart(v) });
    const partNote = PG.ui.note(gPart, '');

    /* Part A rail */
    const gRunA = PG.ui.group(L.rail, 'Run · fit on validation', { run: true });
    const runA = PG.runner(gRunA, {
      playLabel: 'Fit', stepLabel: 'Step', speeds: [['Slow', 0.25], ['Normal', 1], ['Fast', 4]], speed: 1,
      step: () => {
        if (st.mx === 'guess' && st.guess == null) { guessNudge(); return false; }
        if (allDone()) return false;
        stepA(); return !allDone();
      },
      reset: () => { resetFits(); refreshA(); },
      toEnd: () => { if (st.mx === 'guess' && st.guess == null) { guessNudge(); return; } while (!allDone()) stepA(); },
      draw: () => { refreshA(); if (allDone()) reveal(); },
      done: () => reveal(),
      visible: () => !!L.stage.offsetParent
    });
    const metA = PG.ui.metrics(gRunA, ['ECE raw', 'ECE A', 'ECE B']);
    const runNoteA = PG.ui.note(gRunA, '');

    const gA = PG.ui.group(L.rail, 'Map A', { ab: 'A', color: 'blue' });
    const selMA = PG.ui.select(gA, { label: 'Method', value: st.ma, options: METH, onChange: v => { st.ma = v; changedA(); } });
    const noteMA = PG.ui.note(gA, '');
    const gB = PG.ui.group(L.rail, 'Map B', { ab: 'B', color: 'purple' });
    const selMB = PG.ui.select(gB, { label: 'Method', value: st.mb, options: METH, onChange: v => { st.mb = v; changedA(); } });
    const noteMB = PG.ui.note(gB, '');

    const gT = PG.ui.group(L.rail, 'Temperature T');
    const sT = PG.ui.slider(gT, { label: 'T (divides the logit)', min: -100, max: 100, value: st.T, map: v => Math.pow(10, v / 100), unmap: T0 => Math.round(100 * Math.log10(T0)), fmt: v => v.toFixed(2),
      onInput: v => { st.T = v; fits.T = A.tempInit(v); EA = null; save(); refreshA(); } });
    PG.ui.buttons(gT, [{ label: 'Fit T on validation', title: 'Newton steps on 1/T until the validation log loss is smallest', onClick: () => { fits.T = A.fitT(VA.z, VA.y, st.T); syncT(); changedA(); insp.pin({ kind: 'T', id: 'T' }); } }]);
    const noteT = PG.ui.note(gT, '');

    const gDA = PG.ui.group(L.rail, 'Classifier and data');
    const selDA = PG.ui.select(gDA, { label: 'Source', value: st.dA, options: KINDS.map(k => [k, A.KINDS[k].name + ' (made up)']).concat(HAS_DATA ? [['sprob', 'Spam filter table (made up)'], ['ssvm', 'Defect detector scores (made up)'], ['own', 'Your data (paste or upload)…']] : []), onChange: v => pickDataA(v) });
    const srcA = PG.el(gDA, 'div', 'cb-src'); srcA.hidden = true;
    const sNv = PG.ui.slider(gDA, { label: 'Validation examples', min: 50, max: 2000, step: 50, value: st.nv, onChange: v => { st.nv = v; buildA(); } });
    if (HAS_DATA) PG.ui.buttons(gDA, [{ label: 'Your data…', primary: true, title: 'Paste or upload a table with a 0/1 label column and a predicted probability (or score) column', onClick: () => openDataA() }, { label: 'Download CSV', title: 'Save the test set with the probabilities of each map', onClick: () => exportA() }]);

    const gRel = PG.ui.group(L.rail, 'Reliability diagram');
    const sM = PG.ui.slider(gRel, { label: 'Bins M', min: 3, max: 25, value: st.M, onInput: v => { st.M = v; changedA(); } });
    const segBn = PG.ui.seg(gRel, { label: 'Bins', value: st.bn, options: [['width', 'Equal width'], ['count', 'Equal count']], onChange: v => { st.bn = v; changedA(); } });
    PG.ui.check(gRel, { label: 'Raw model (dotted ▲)', value: st.raw, onChange: v => { st.raw = v; changedA(); } });
    const chkTru = PG.ui.check(gRel, { label: 'Ideal map: the true chance (made-up data)', value: st.tru, onChange: v => { st.tru = v; changedA(); } });
    const tabA = PG.el(gRel, 'div', '');

    /* Part B rail */
    const gRunB = PG.ui.group(L.rail, 'Run · repeat random splits', { run: true });
    const runB = PG.runner(gRunB, {
      playLabel: 'Repeat', stepLabel: 'One split', speeds: [['Slow', 0.25], ['Normal', 2], ['Fast', 12]], speed: 1,
      step: () => {
        if (st.mx === 'guess' && st.guess == null) { guessNudge(); return false; }
        const cap = st.mx === 'guess' ? GUESS_SPLITS : SPLITS;
        if (covA.length >= cap) return false;
        const k = st.mx === 'guess' ? 4 : 1;   // the guessing game needs 200 splits: four per step
        for (let i = 0; i < k && covA.length < cap; i++) { split++; runSplit(); }
        return covA.length < cap;
      },
      reset: () => { resetSplits(); },
      toEnd: () => { if (st.mx === 'guess' && st.guess == null) { guessNudge(); return; } const cap = st.mx === 'guess' ? GUESS_SPLITS : Math.max(covA.length, 200); while (covA.length < cap) { split++; runSplit(); } },
      draw: () => { refreshB(); if (st.mx === 'guess' && covA.length >= GUESS_SPLITS) reveal(); },
      done: () => reveal(),
      visible: () => !!L.stage.offsetParent
    });
    const metB = PG.ui.metrics(gRunB, ['Splits', 'Mean A', 'Mean B']);
    const runNoteB = PG.ui.note(gRunB, '');

    const gConf = PG.ui.group(L.rail, 'Split conformal');
    const sAl = PG.ui.slider(gConf, { label: 'Miss rate α', min: 0.01, max: 0.5, step: 0.01, value: st.al, fmt: v => v.toFixed(2) + ` (aim ${Math.round(100 * (1 - v))}%)`, onChange: v => { st.al = v; resetSplits(); } });
    const sNc = PG.ui.slider(gConf, { label: 'Calibration points n', min: 0, max: NCS.length - 1, value: 0, map: i => ncList()[Math.min(i, ncList().length - 1)], fmt: v => String(v), onChange: v => { st.nc = v; resetSplits(); } });
    const segSc = PG.ui.seg(gConf, { label: 'Score', value: st.sc, options: [['abs', 'Same width', 'Score |y − ŷ|: a band of one width'], ['scaled', 'Scaled', 'Score |y − ŷ| / σ̂(x): wider where the model expects more noise'], ['both', 'Both']], onChange: v => { st.sc = v; syncB(); resetSplits(); } });
    const gBA = PG.ui.group(L.rail, 'Same width', { ab: 'A', color: 'blue' });
    const noteBA = PG.ui.note(gBA, '');
    const gBB = PG.ui.group(L.rail, 'Scaled width', { ab: 'B', color: 'purple' });
    const noteBB = PG.ui.note(gBB, '');

    const gDB = PG.ui.group(L.rail, 'Model and data');
    const selDB = PG.ui.select(gDB, { label: 'Source', value: st.dB, options: [['sec', 'Section 8.3’s model']].concat(HAS_DATA ? [['sxy', 'Section 8.3’s process as a table'], ['spred', 'Power forecasts (made up)'], ['own', 'Your data (paste or upload)…']] : []), onChange: v => pickDataB(v) });
    const srcB = PG.el(gDB, 'div', 'cb-src'); srcB.hidden = true;
    const segBm = PG.ui.seg(gDB, { label: 'The second column is', value: st.bm, options: [['x', 'Input x', 'The lab trains a model on 40% of the rows'], ['pred', 'Prediction ŷ', 'A model already predicted it: the score is |y − ŷ|']], onChange: v => { st.bm = v; if (EXTB) useTableB(EXTB.meta, null, EXTB.raw); } });
    if (HAS_DATA) PG.ui.buttons(gDB, [{ label: 'Your data…', primary: true, title: 'Paste or upload a table with x and y columns, or y and a prediction column', onClick: () => openDataB() }, { label: 'Download CSV', title: 'Save this split’s test points with their bands', onClick: () => exportB() }]);
    PG.ui.check(gDB, { label: 'Show calibration points (○)', value: st.showCal, onChange: v => { st.showCal = v; save(); drawAll(); } });

    const groupsA = [gRunA, gA, gB, gT, gDA, gRel], groupsB = [gRunB, gConf, gBA, gBB, gDB];

    /* ---------- stage ---------- */
    let cv = [], diag = null, offs = [];
    function buildStage() {
      offs.forEach(f => f()); offs = [];
      [...L.stage.children].forEach(c => { if (!c.classList.contains('pgd-ov')) c.remove(); });
      L.stage.className = 'pg-stage ' + (st.mx === 'classic' ? 'cb-stage' : 'cb-mix');
      if (st.part === 'A') {
        cv = [PG.canvas(L.stage, { label: 'Reliability diagram', cls: 'cb-big' }), PG.canvas(L.stage, { label: 'Calibration maps', cls: 'cb-big' }),
          PG.canvas(L.stage, { label: 'Validation log loss against the temperature', cls: 'cb-small' }), PG.canvas(L.stage, { label: 'Scores on the test set', cls: 'cb-small' })];
      } else {
        cv = [PG.canvas(L.stage, { label: 'Prediction bands and test points', cls: 'cb-big cb-wide' }), PG.canvas(L.stage, { label: 'Sorted calibration scores and the quantile', cls: 'cb-small' }),
          PG.canvas(L.stage, { label: 'Coverage over repeated splits', cls: 'cb-small' })];
      }
      diag = null;
      if (st.mx !== 'classic') {
        diag = PG.dpanel(L.stage, { onBox: id => onBox(id), onHover: id => { if (st.mx === 'pipe') insp.hover(id && id.startsWith('cb') ? { kind: 'box', id: id.slice(2) } : null); } });
        diag.addEventListener('click', onPanelBtn);
      }
      cv.forEach((c, j) => {
        offs.push(PG.pointer(c.el, { hover: p => insp.hover(pick(j, p)), leave: () => insp.hover(null), click: p => { const s = pick(j, p); if (s && s.kind === 'mapAt') pSel = s.p; if (s && s.kind === 'x') xSel = s.x; insp.toggle(s); drawAll(); } }));
        const k = e => onKey(j, e); c.el.addEventListener('keydown', k); offs.push(() => c.el.removeEventListener('keydown', k));
      });
    }
    function onKey(j, e) {
      const d = { ArrowRight: 1, ArrowLeft: -1, ArrowUp: 1, ArrowDown: -1 }[e.key];
      if (d == null && e.key !== 'Enter') return;
      e.preventDefault();
      const a = insp.pinned;
      if (st.part === 'A') {
        if (j === 0) { const E = evalA(), live = E.A.m.bins.map((b, i) => (b.n ? i : -1)).filter(i => i >= 0); let at = a && a.kind === 'bin' && a.s === 'A' ? live.indexOf(a.i) : -1; at = d == null ? Math.max(0, at) : Math.max(0, Math.min(live.length - 1, at + d)); insp.pin({ kind: 'bin', id: 'A' + live[at], s: 'A', i: live[at] }); }
        else if (j === 1) { if (d != null) pSel = Math.max(0.01, Math.min(0.99, Math.round((pSel + 0.01 * d) * 100) / 100)); insp.pin({ kind: 'mapAt', id: 'p', p: pSel }); }
        else if (j === 2) { if (d != null) { const v = Math.max(0.1, Math.min(10, st.T * Math.pow(1.05, d))); sT.set(v); } insp.pin({ kind: 'T', id: 'T' }); }
        else { const ids = ['ece', 'brier', 'll']; let at = a && a.kind === 'score' ? ids.indexOf(a.id) : -1; at = d == null ? Math.max(0, at) : Math.max(0, Math.min(2, at + d)); insp.pin({ kind: 'score', id: ids[at] }); }
      } else {
        if (j === 0) { const m = RB && RB.model; if (!m) return; const span = m.hi - m.lo; if (xSel == null) xSel = (m.lo + m.hi) / 2; if (d != null) xSel = Math.max(m.lo, Math.min(m.hi, xSel + d * span / 100)); insp.pin({ kind: 'x', id: 'x', x: xSel }); }
        else if (j === 1) insp.pin({ kind: 'quant', id: 'q' });
        else insp.pin({ kind: 'cov', id: 'cov' });
      }
      drawAll();
    }

    /* ---------- Part A: data and fits ---------- */
    const ownA = () => st.dA !== 'over' && st.dA !== 'under' && st.dA !== 'shift' && st.dA !== 'warp' && EXTA;
    function buildA() {
      if (ownA()) { VA = EXTA.split.val; TA = EXTA.split.test; }
      else { const k = KINDS.includes(st.dA) ? st.dA : 'over'; VA = A.makeA(k, st.nv, A.VAL_SEED); TA = A.makeA(k, A.N_TEST, A.TEST_SEED); }
      nllCache = null; resetFits(); guessReset(); syncA(); refreshA();
    }
    function resetFits() {
      runA.stop();
      st.T = 1; sT.set(1, true);
      fits = { T: A.tempInit(1), P: A.plattInit(), I: A.isoInit(VA.z.map(A.sig), VA.y) };
      EA = null;
    }
    const isoChunk = () => Math.max(1, Math.ceil(fits.I.xs.length / 24));
    function stepA() {
      if (!fits.T.done) A.tempStep(fits.T, VA.z, VA.y);
      if (!fits.P.done) A.plattStep(fits.P, VA.z, VA.y);
      if (!fits.I.done) A.isoStep(fits.I, isoChunk());
      syncT(); EA = null;
    }
    const allDone = () => fits.T.done && fits.P.done && fits.I.done;
    function syncT() { st.T = 1 / fits.T.beta; sT.set(st.T, true); }
    function changedA() { EA = null; guessReset(); save(); refreshA(); }
    function evalA() {
      if (EA) return EA;
      const me = m => { const p = A.apply(m, fits, TA.z); return { method: m, p, m: A.metrics(p, TA.y, st.M, st.bn) }; };
      EA = { R: me('none'), A: me(st.ma), B: me(st.mb) };
      return EA;
    }
    function refreshA() { if (st.part !== 'A') return; EA = null; paintRailA(); drawAll(); insp.refresh(); paintDiag(); }
    function nllCurve() {
      if (nllCache) return nllCache;
      const pts = [];
      for (let i = 0; i <= 120; i++) { const t = Math.pow(10, -1 + 2 * i / 120); pts.push([t, A.nllT(VA.z, VA.y, t), A.nllT(TA.z, TA.y, t)]); }
      return (nllCache = pts);
    }
    const madeUp = () => !ownA();
    const kindA = () => (KINDS.includes(st.dA) ? st.dA : 'over');
    function methodText(m) {
      if (m === 'temp') return `p̂ = σ(z / T) with T = ${F(1 / fits.T.beta, 3)}${fits.T.done ? ' (fitted)' : fits.T.it ? ` (Newton step ${fits.T.it})` : ' (not fitted yet)'}.`;
      if (m === 'platt') return `p̂ = σ(a z + b) with a = ${F(fits.P.a, 3)}, b = ${F(fits.P.b, 3)}${fits.P.done ? (fits.P.sep ? ' (the score separates the classes: no finite fit)' : ' (fitted)') : fits.P.it ? ` (Newton step ${fits.P.it})` : ' (not fitted yet: a = 1, b = 0 leaves p unchanged)'}.`;
      if (m === 'iso') return `A rising staircase: ${fits.I.blocks.length} blocks from ${fits.I.next} of ${fits.I.xs.length} distinct validation scores${fits.I.done ? '' : ' (still pooling)'}.`;
      return 'The model’s own probability p = σ(z).';
    }
    function paintRailA() {
      const E = evalA();
      metA.set(F(E.R.m.ece, 3), F(E.A.m.ece, 3), F(E.B.m.ece, 3));
      const done = allDone();
      runA.info(done ? 'All three maps fitted.' : (fits.T.it || fits.P.it || fits.I.next) ? `Step: T ${F(1 / fits.T.beta, 2)} · Platt a ${F(fits.P.a, 2)} · isotonic ${fits.I.next}/${fits.I.xs.length}` : 'Not fitted. Fit runs Newton steps for T and Platt, and pool-adjacent-violators steps for isotonic.');
      runNoteA.innerHTML = `Expected calibration error (ECE) on the ${TA.y.length.toLocaleString('en-US')} test examples; the maps are fitted on ${VA.y.length.toLocaleString('en-US')} validation examples.`;
      noteMA.textContent = methodText(st.ma); noteMB.textContent = methodText(st.mb);
      PG.ui.retitle(gA, 'Map A · ' + SHORT[st.ma]); PG.ui.retitle(gB, 'Map B · ' + SHORT[st.mb]);
      noteT.innerHTML = fits.T.done ? `Fitted: T = ${F(1 / fits.T.beta, 3)} after ${fits.T.it} Newton step${fits.T.it === 1 ? '' : 's'}${fits.T.hit ? ` (stopped at the ${fits.T.hit === 'max' ? 'largest' : 'smallest'} T allowed)` : ''}. ${1 / fits.T.beta > 1 ? 'T > 1 softens: the model was overconfident.' : 'T < 1 sharpens: the model was underconfident.'}` : 'Slide T by hand, or fit it: the T with the lowest log loss on the validation set.';
      const row = (n, cls, e) => `<tr><td class="${cls}">${n}</td><td>${F(e.m.ece, 3)}</td><td>${F(e.m.brier, 3)}</td><td>${F(e.m.logloss, 3)}</td><td>${F(e.m.acc, 3)}</td></tr>`;
      tabA.innerHTML = `<table class="cb-tab"><tr><th>Test</th><th>ECE</th><th>Brier</th><th>Log loss</th><th>Acc.</th></tr>${row('Raw', '', E.R)}${row('A', 'a', E.A)}${row('B', 'b', E.B)}</table>`;
      chkTru.el.hidden = !madeUp();
    }
    function syncA() {
      selDA.set(st.dA, true);
      sNv.el.hidden = !!ownA();
      paintSrcA();
    }
    function paintSrcA() {
      const own = ownA();
      srcA.hidden = !own && !extMsgA && !madeUp();
      if (!own) { srcA.innerHTML = `<span>${esc(A.KINDS[kindA()].tip)}</span>` + (extMsgA ? `<span class="cb-msg">${esc(extMsgA)}</span>` : ''); extMsgA = ''; return; }
      const p = EXTA.prep, m = EXTA.meta;
      srcA.innerHTML = `<span><b>${esc(m.name)}</b>: ${p.n} rows, label ${esc(EXTA.names[1])}, ${p.kind === 'prob' ? 'probability' : 'score'} ${esc(EXTA.names[0])}. Half fit the maps (${EXTA.split.val.y.length}), half test them (${EXTA.split.test.y.length}).</span>`
        + p.notes.map(n => `<span class="cb-msg">${esc(n)}</span>`).join('') + (m.cite ? `<span class="cb-cite">${m.cite}</span>` : '') + (extMsgA ? `<span class="cb-msg">${esc(extMsgA)}</span>` : '');
      extMsgA = '';
    }

    /* ---------- Part B: data and splits ---------- */
    function ownB() { return st.dB !== 'sec' && EXTB; }
    function ncList() { if (!ownB()) return NCS; const cap = A.ownMaxCal(EXTB.prep); const l = NCS.filter(v => v < cap); return l.concat([cap]); }
    function syncNc() {
      const l = ncList(); let i = l.findIndex(v => v >= st.nc); if (i < 0) i = l.length - 1;
      st.nc = l[i]; sNc.input.max = l.length - 1; sNc.input.value = i; sNc.show();
    }
    const scaledOK = () => !(ownB() && EXTB.prep.asPred);
    const showA = () => st.sc !== 'scaled' || !scaledOK();
    const showB = () => st.sc !== 'abs' && scaledOK();
    function modelB() { return ownB() ? EXTB.prep.model : A.secModel(); }
    function splitOf(s) { return ownB() ? A.ownSplit(EXTB.prep, st.nc, s) : A.secSplit(st.nc, s); }
    function runSplit() {
      const m = modelB(), sp = splitOf(split);
      RB = { model: m, split: sp, A: A.runB(m, sp, st.al, 'abs'), B: scaledOK() ? A.runB(m, sp, st.al, 'scaled') : null };
      covA.push(RB.A.cov); if (RB.B) covB.push(RB.B.cov);
    }
    function resetSplits() { runB.stop(); split = 0; covA = []; covB = []; runSplit(); if (st.mx === 'guess') st.guess = null; save(); refreshB(); paintGuess(); }
    function refreshB() { if (st.part !== 'B') return; paintRailB(); drawAll(); insp.refresh(); paintDiag(); }
    const mean = a => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : NaN);
    const pct = v => (isFinite(v) ? (100 * v).toFixed(1) + '%' : '–');
    function paintRailB() {
      const a = RB.A, b = RB.B, lvl = 1 - st.al;
      metB.set(covA.length.toLocaleString('en-US'), showA() ? pct(mean(covA)) : '–', showB() ? pct(mean(covB)) : '–');
      runB.info(covA.length > 1 ? `${covA.length} splits; this one is split ${split + 1}.` : 'One split. Repeat draws new calibration and test sets.');
      runNoteB.innerHTML = `Mean coverage over the splits, aim ${Math.round(100 * lvl)}%. With n = ${a.n} the guarantee gives ${a.k > a.n ? '100% (k > n: the band is infinite)' : `k/(n + 1) = ${a.k}/${a.n + 1} = ${pct(a.expected)}`} on average.`;
      const q = r => (isFinite(r.q) ? F(r.q, 3) : '∞');
      noteBA.innerHTML = `Score |y − ŷ|. This split: q̂ = ${q(a)}, band ŷ ± ${q(a)}, coverage ${pct(a.cov)} (left half ${pct(a.covL)}, right half ${pct(a.covR)}).`;
      noteBB.innerHTML = b ? `Score |y − ŷ| / σ̂(x). This split: q̂ = ${q(b)}, band ŷ ± ${q(b)}·σ̂(x), coverage ${pct(b.cov)} (left half ${pct(b.covL)}, right half ${pct(b.covR)}).` : '';
      gBA.hidden = !showA(); gBB.hidden = !showB();
    }
    function syncB() {
      selDB.set(st.dB, true);
      segBm.el.hidden = !(ownB() && st.dB === 'own');
      segSc.el.hidden = !scaledOK();
      syncNc(); paintSrcB();
    }
    function paintSrcB() {
      const own = ownB();
      srcB.hidden = !own && !extMsgB;
      if (!own) { srcB.innerHTML = extMsgB ? `<span class="cb-msg">${esc(extMsgB)}</span>` : ''; extMsgB = ''; return; }
      const p = EXTB.prep, m = EXTB.meta;
      srcB.innerHTML = `<span><b>${esc(m.name)}</b>: ${p.pool.X.length + p.train.X.length} rows. ${p.asPred ? `${esc(EXTB.names[0])} is the prediction ŷ of ${esc(EXTB.names[1])}.` : `A degree-${p.model.deg} polynomial in ${esc(EXTB.names[0])} is trained on ${p.train.X.length} rows; the other ${p.pool.X.length} are shuffled into calibration and test sets on every split.`}</span>`
        + p.notes.map(n => `<span class="cb-msg">${esc(n)}</span>`).join('') + (m.cite ? `<span class="cb-cite">${m.cite}</span>` : '') + (extMsgB ? `<span class="cb-msg">${esc(extMsgB)}</span>` : '');
      extMsgB = '';
    }

    /* ---------- part and mode ---------- */
    function syncPart() {
      segPart.set(st.part, true);
      groupsA.forEach(g => (g.hidden = st.part !== 'A')); groupsB.forEach(g => (g.hidden = st.part !== 'B'));
      partNote.innerHTML = st.part === 'A' ? 'Does “80% sure” come true 80% of the time? Check on test data, then fit a map on validation data.' : 'A band around each prediction that holds the truth at least 1 − α of the time, for any model.';
      if (st.part === 'B') gBA.hidden = !showA(), gBB.hidden = !showB();
    }
    function stopAll() { runA.stop(); runB.stop(); clearTimeout(playT); stopReplay(); }
    function setPart(v) {
      if (v === st.part) return;
      stopAll(); st.part = v; st.rev = -1; st.guess = null; insp.pin(null);
      syncPart(); buildStage(); save();
      if (st.mx === 'guess') { if (v === 'A') resetFits(); else { split = 0; covA = []; covB = []; runSplit(); } }
      if (v === 'A') refreshA(); else { syncB(); refreshB(); }
      paintDiag();
    }
    function setMix(v) {
      stopAll(); st.mx = v; st.rev = -1; st.guess = null; modeBar.set(v); grow.stick(v === 'classic');
      insp.pin(null); buildStage(); save();
      if (v === 'guess') { if (st.part === 'A') resetFits(); else { split = 0; covA = []; covB = []; runSplit(); } }
      if (st.part === 'A') refreshA(); else refreshB();
      paintDiag();
    }

    /* ---------- drawing ---------- */
    function drawAll() {
      if (!cv.length) return;
      if (st.part === 'A') { if (!VA) return; drawRel(); drawMap(); drawNLL(); drawScores(); }
      else { if (!RB) return; drawBand(); drawQuant(); drawCov(); }
    }
    const axes = (ctx, C, b) => { ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(b.l, b.t); ctx.lineTo(b.l, b.b); ctx.lineTo(b.r, b.b); ctx.stroke(); };
    const dashLine = (ctx, pts, color, w, dash) => { ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = w; ctx.setLineDash(dash || []); ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke(); ctx.restore(); };
    function seriesA(C) {
      const E = evalA(), out = [];
      if (st.raw) out.push({ key: 'R', e: E.R, color: C.slate, dash: [2, 3], shape: 2, name: 'raw' });
      out.push({ key: 'A', e: E.A, color: C.blue, dash: [], shape: 0, name: 'A ' + SHORT[st.ma] });
      out.push({ key: 'B', e: E.B, color: C.purple, dash: [7, 4], shape: 1, name: 'B ' + SHORT[st.mb] });
      return out;
    }
    function drawRel() {
      const c = cv[0]; if (!c.visible()) return;
      const { ctx, w, h } = c.fit(), C = PG.col(), b = { l: 44, r: w - 12, t: 34, b: h - 30 };
      ctx.clearRect(0, 0, w, h);
      const X = p => b.l + (b.r - b.l) * p, Y = f => b.b - (b.b - b.t) * f;
      ctx.strokeStyle = PG.rgba(C.line, 0.7); ctx.lineWidth = 1;
      for (let k = 0; k <= 5; k++) { const v = k / 5; ctx.beginPath(); ctx.moveTo(X(v), b.t); ctx.lineTo(X(v), b.b); ctx.moveTo(b.l, Y(v)); ctx.lineTo(b.r, Y(v)); ctx.stroke(); PG.text(ctx, v.toFixed(1), X(v), b.b + 11, { C, size: 10, align: 'center', color: C.ink2 }); PG.text(ctx, v.toFixed(1), b.l - 5, Y(v), { C, size: 10, align: 'right', color: C.ink2 }); }
      axes(ctx, C, b);
      dashLine(ctx, [[X(0), Y(0)], [X(1), Y(1)]], C.ink2, 1.3, [5, 4]);
      const S = seriesA(C), EA_ = S.find(s => s.key === 'A').e, bins = EA_.m.bins, maxn = Math.max(1, ...bins.map(q => q.n)), sel = insp.active();
      // counts of A's bins, faint along the bottom
      bins.forEach(q => { if (!q.n) return; const x0 = X(q.lo), x1 = Math.max(X(q.hi), x0 + 2), hh = 0.16 * (b.b - b.t) * q.n / maxn; ctx.fillStyle = PG.rgba(C.slate, 0.22); ctx.fillRect(x0, b.b - hh, x1 - x0, hh); });
      // A's bars up to the fraction of 1s, and the gap to the mean probability
      bins.forEach((q, i) => {
        if (!q.n) return;
        const x0 = X(q.lo) + 1, x1 = Math.max(X(q.hi) - 1, x0 + 2), on = sel && sel.kind === 'bin' && sel.s === 'A' && sel.i === i;
        ctx.fillStyle = PG.rgba(C.blue, on ? 0.32 : 0.16); ctx.fillRect(x0, Y(q.frac), x1 - x0, b.b - Y(q.frac));
        ctx.strokeStyle = C.blue; ctx.lineWidth = on ? 2.4 : 1.1; ctx.strokeRect(x0, Y(q.frac), x1 - x0, b.b - Y(q.frac));
        const over = q.conf > q.frac, col = over ? C.rose : C.gold;
        ctx.save(); ctx.fillStyle = PG.rgba(col, 0.22); ctx.fillRect(x0, Y(Math.max(q.conf, q.frac)), x1 - x0, Math.abs(Y(q.conf) - Y(q.frac))); ctx.setLineDash([3, 2]); ctx.strokeStyle = col; ctx.lineWidth = 1; ctx.strokeRect(x0, Y(Math.max(q.conf, q.frac)), x1 - x0, Math.abs(Y(q.conf) - Y(q.frac))); ctx.restore();
      });
      // each series: markers at (mean probability, fraction of 1s), joined in order
      const marks = [];
      S.forEach(s => {
        const pts = s.e.m.bins.map((q, i) => (q.n ? { i, q, x: X(q.conf), y: Y(q.frac) } : null)).filter(Boolean);
        dashLine(ctx, pts.map(p => [p.x, p.y]), s.color, s.key === 'R' ? 1.4 : 2, s.dash);
        const mx = Math.max(1, ...s.e.m.bins.map(q => q.n));
        pts.forEach(p => { const r = 2.6 + 3.4 * Math.sqrt(p.q.n / mx), on = sel && sel.kind === 'bin' && sel.s === s.key && sel.i === p.i; PG.marker(ctx, p.x, p.y, r, s.shape, s.color, on ? C.ink : C.surface, on ? 2.4 : 1.2); marks.push({ s: s.key, i: p.i, x: p.x, y: p.y }); });
      });
      // legend
      let lx = b.l + 4;
      PG.abBadge(ctx, 'A', lx, 15, C.blue, SHORT[st.ma], { C, size: 11.5 }); lx += 36 + ctx.measureText(SHORT[st.ma]).width;
      PG.abBadge(ctx, 'B', lx, 15, C.purple, SHORT[st.mb], { C, size: 11.5 }); lx += 36 + ctx.measureText(SHORT[st.mb]).width;
      if (st.raw && w > 380) { PG.marker(ctx, lx + 6, 15, 4, 2, C.slate); PG.text(ctx, 'raw', lx + 14, 15, { C, size: 11, color: C.ink2 }); lx += 44; }
      PG.text(ctx, w < 420 ? 'mean p̂ in bin →' : 'mean predicted probability in the bin →', b.r, b.b + 23, { C, size: 10.5, align: 'right', color: C.ink2 });
      PG.text(ctx, 'fraction of 1s', b.l + 4, b.t + 8, { C, size: 10.5, color: C.ink2, halo: true });
      c.map = { X, Y, b, marks, bins };
      c.el.setAttribute('aria-label', `Reliability diagram of the test set, ${st.M} ${st.bn === 'count' ? 'equal-count' : 'equal-width'} bins. ECE raw ${F(evalA().R.m.ece, 3)}, A (${SHORT[st.ma]}) ${F(evalA().A.m.ece, 3)}, B (${SHORT[st.mb]}) ${F(evalA().B.m.ece, 3)}. Arrow keys step through A's bins.`);
    }
    function drawMap() {
      const c = cv[1]; if (!c.visible()) return;
      const { ctx, w, h } = c.fit(), C = PG.col(), b = { l: 40, r: w - 12, t: 34, b: h - 30 };
      ctx.clearRect(0, 0, w, h);
      const X = p => b.l + (b.r - b.l) * p, Y = f => b.b - (b.b - b.t) * f;
      ctx.strokeStyle = PG.rgba(C.line, 0.7); ctx.lineWidth = 1;
      for (let k = 0; k <= 5; k++) { const v = k / 5; ctx.beginPath(); ctx.moveTo(X(v), b.t); ctx.lineTo(X(v), b.b); ctx.moveTo(b.l, Y(v)); ctx.lineTo(b.r, Y(v)); ctx.stroke(); PG.text(ctx, v.toFixed(1), X(v), b.b + 11, { C, size: 10, align: 'center', color: C.ink2 }); PG.text(ctx, v.toFixed(1), b.l - 5, Y(v), { C, size: 10, align: 'right', color: C.ink2 }); }
      axes(ctx, C, b);
      // validation outcomes: 1s along the top, 0s along the bottom
      const nshow = Math.min(VA.z.length, 600);
      for (let i = 0; i < nshow; i++) { const x = X(A.sig(VA.z[i])), up = VA.y[i] === 1; ctx.strokeStyle = PG.rgba(up ? C.teal : C.orange, 0.35); ctx.beginPath(); ctx.moveTo(x, up ? b.t : b.b); ctx.lineTo(x, up ? b.t + 6 : b.b - 6); ctx.stroke(); }
      dashLine(ctx, [[X(0), Y(0)], [X(1), Y(1)]], C.slate, 1.3, [2, 3]);
      if (madeUp() && st.tru) { const pts = []; for (let i = 1; i < 100; i++) { const p = i / 100; pts.push([X(p), Y(A.truth(kindA(), p))]); } dashLine(ctx, pts, C.green, 1.8, [9, 3, 2, 3]); }
      const curve = (m, color, dash) => { const g = A.mapper(m, fits), pts = []; for (let i = 1; i < 400; i++) { const p = i / 400; pts.push([X(p), Y(g(A.logit(p)))]); } dashLine(ctx, pts, color, 2.4, dash); };
      curve(st.ma, C.blue, []); curve(st.mb, C.purple, [7, 4]);
      const sel = insp.active();
      if (sel && sel.kind === 'mapAt') {
        const p = sel.p; ctx.save(); ctx.setLineDash([3, 3]); ctx.strokeStyle = C.ink2; ctx.beginPath(); ctx.moveTo(X(p), b.t); ctx.lineTo(X(p), b.b); ctx.stroke(); ctx.restore();
        [[st.ma, C.blue, 0], [st.mb, C.purple, 1]].forEach(([m, col, sh]) => PG.marker(ctx, X(p), Y(A.mapper(m, fits)(A.logit(p))), 4.5, sh, col, C.surface, 1.4));
      }
      PG.text(ctx, 'calibration maps', b.l + 4, 15, { C, size: 11.5, bold: true, color: C.ink2 });
      if (madeUp() && st.tru && w > 300) { ctx.font = `700 11.5px ${C.font}`; const lx = b.l + 16 + ctx.measureText('calibration maps').width; dashLine(ctx, [[lx, 15], [lx + 18, 15]], C.green, 1.8, [9, 3, 2, 3]); PG.text(ctx, 'ideal', lx + 22, 15, { C, size: 10.5, color: C.ink2 }); }
      if (w > 360) PG.text(ctx, '▮ 1s on top, 0s below', b.r, 15, { C, size: 10.5, align: 'right', color: C.ink2 });
      PG.text(ctx, 'raw probability p →', b.r, b.b + 23, { C, size: 10.5, align: 'right', color: C.ink2 });
      PG.text(ctx, 'calibrated p̂', b.l + 4, b.t + 14, { C, size: 10.5, color: C.ink2, halo: true });
      c.map = { X, Y, b };
      c.el.setAttribute('aria-label', `Calibration maps from raw probability to calibrated probability: A ${SHORT[st.ma]} solid blue, B ${SHORT[st.mb]} dashed purple, fitted on ${VA.y.length} validation examples. Arrow keys move a marker; Enter explains it.`);
    }
    function drawNLL() {
      const c = cv[2]; if (!c.visible()) return;
      const { ctx, w, h } = c.fit(), C = PG.col(), b = { l: 44, r: w - 12, t: 28, b: h - 26 };
      ctx.clearRect(0, 0, w, h);
      const pts = nllCurve(), lo = Math.min(...pts.map(p => Math.min(p[1], p[2]))), at1 = Math.max(A.nllT(VA.z, VA.y, 1), A.nllT(TA.z, TA.y, 1)), hi = Math.min(Math.max(...pts.map(p => Math.max(p[1], p[2]))), lo + Math.max(0.12, 2.5 * (at1 - lo)));   // zoomed on the minimum and T = 1
      const X = t => b.l + (b.r - b.l) * (Math.log10(t) + 1) / 2, Y = v => b.t + (b.b - b.t) * (hi - Math.min(hi, v)) / (hi - lo || 1);
      axes(ctx, C, b);
      [0.1, 0.2, 0.5, 1, 2, 5, 10].forEach(t => { ctx.strokeStyle = PG.rgba(C.line, 0.6); ctx.beginPath(); ctx.moveTo(X(t), b.t); ctx.lineTo(X(t), b.b); ctx.stroke(); PG.text(ctx, String(t), X(t), b.b + 11, { C, size: 10, align: 'center', color: C.ink2 }); });
      [lo, hi].forEach(v => PG.text(ctx, F(v, 2), b.l - 5, Y(v), { C, size: 10, align: 'right', color: C.ink2 }));
      dashLine(ctx, pts.map(p => [X(p[0]), Y(p[2])]), C.slate, 1.5, [5, 4]);
      dashLine(ctx, pts.map(p => [X(p[0]), Y(p[1])]), C.teal, 2.4);
      const path = fits.T.path, sel = insp.active();
      path.forEach((q, j) => { if (q.T < 0.1 || q.T > 10) return; ctx.beginPath(); ctx.arc(X(q.T), Y(q.nll), j === path.length - 1 ? 0 : 3, 0, 7); ctx.fillStyle = C.orange; ctx.fill(); if (j) { ctx.strokeStyle = PG.rgba(C.orange, 0.7); ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(X(path[j - 1].T), Y(path[j - 1].nll)); ctx.lineTo(X(q.T), Y(q.nll)); ctx.stroke(); } });
      const Tn = Math.max(0.1, Math.min(10, 1 / fits.T.beta)), on = sel && sel.kind === 'T';
      PG.marker(ctx, X(Tn), Y(A.nllT(VA.z, VA.y, Tn)), on ? 6.5 : 5.5, 0, C.orange, on ? C.ink : C.surface, on ? 2.4 : 1.4);
      PG.text(ctx, `validation log loss (test dashed) · T = ${F(1 / fits.T.beta, 2)}`, b.l + 4, 13, { C, size: 11, bold: true, color: C.ink2 });
      PG.text(ctx, 'temperature T (log scale) →', b.r, b.b + 21, { C, size: 10, align: 'right', color: C.ink2 });
      c.map = { X, Y, b };
      c.el.setAttribute('aria-label', `Validation log loss against the temperature T, with the test log loss dashed; the current T is ${F(1 / fits.T.beta, 2)} and the Newton steps of the fit are marked. Arrow keys change T.`);
    }
    function drawScores() {
      const c = cv[3]; if (!c.visible()) return;
      const { ctx, w, h } = c.fit(), C = PG.col(), E = evalA(), b = { l: 10, r: w - 10, t: 28, b: h - 22 };
      ctx.clearRect(0, 0, w, h);
      const groups = [['ece', 'ECE', e => e.m.ece], ['brier', 'Brier', e => e.m.brier], ['ll', 'Log loss', e => e.m.logloss]], ser = [['R', E.R, C.slate], ['A', E.A, C.blue], ['B', E.B, C.purple]];
      const gw = (b.r - b.l) / 3, sel = insp.active(), rects = [];
      groups.forEach(([id, name, f], g) => {
        const vals = ser.map(s => f(s[1])), mx = Math.max(...vals) * 1.15 || 1, x0 = b.l + g * gw + 8, bw = (gw - 22) / 3, on = sel && sel.kind === 'score' && sel.id === id;
        if (on) { ctx.fillStyle = PG.rgba(C.ink, 0.06); ctx.fillRect(b.l + g * gw + 2, b.t - 4, gw - 4, b.b - b.t + 20); }
        ser.forEach(([k, , col], j) => {
          const v = vals[j], x = x0 + j * (bw + 3), y = b.b - (b.b - b.t - 14) * v / mx;
          ctx.fillStyle = PG.rgba(col, k === 'R' ? 0.35 : 0.75); ctx.fillRect(x, y, bw, b.b - y);
          if (k === 'B') { ctx.save(); ctx.setLineDash([4, 2]); ctx.strokeStyle = col; ctx.lineWidth = 1.4; ctx.strokeRect(x, y, bw, b.b - y); ctx.restore(); }
          PG.text(ctx, F(v, 3), x + bw / 2, y - 7, { C, size: bw < 34 ? 8.5 : 10, align: 'center', color: C.ink });
          PG.text(ctx, k === 'R' ? 'raw' : k, x + bw / 2, b.b + 9, { C, size: 9.5, align: 'center', color: C.ink2 });
        });
        PG.text(ctx, name, b.l + g * gw + gw / 2, 13, { C, size: 11, bold: true, align: 'center', color: C.ink2 });
        rects.push({ id, x0: b.l + g * gw, x1: b.l + (g + 1) * gw });
      });
      ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(b.l, b.b); ctx.lineTo(b.r, b.b); ctx.stroke();
      c.map = { rects };
      c.el.setAttribute('aria-label', `Scores on the test set, lower is better. ECE raw ${F(E.R.m.ece, 3)}, A ${F(E.A.m.ece, 3)}, B ${F(E.B.m.ece, 3)}; Brier ${F(E.R.m.brier, 3)}, ${F(E.A.m.brier, 3)}, ${F(E.B.m.brier, 3)}; log loss ${F(E.R.m.logloss, 3)}, ${F(E.A.m.logloss, 3)}, ${F(E.B.m.logloss, 3)}.`);
    }

    function drawBand() {
      const c = cv[0]; if (!c.visible()) return;
      const { ctx, w, h } = c.fit(), C = PG.col(), b = { l: 48, r: w - 14, t: 32, b: h - 28 };
      ctx.clearRect(0, 0, w, h);
      const m = RB.model, a = RB.A, bb = RB.B, ys = RB.split.test.Y.concat(RB.split.cal.Y);
      let y0 = Math.min(...ys), y1 = Math.max(...ys); const pad = 0.12 * (y1 - y0 || 1); y0 -= pad; y1 += pad;
      const X = x => b.l + (b.r - b.l) * (x - m.lo) / (m.hi - m.lo || 1), Y = y => b.t + (b.b - b.t) * (y1 - y) / (y1 - y0);
      const clipY = y => Math.max(b.t - 4, Math.min(b.b + 4, Y(y)));
      axes(ctx, C, b);
      for (let k = 0; k <= 5; k++) { const x = m.lo + (m.hi - m.lo) * k / 5; PG.text(ctx, F(x, Math.abs(m.hi - m.lo) > 20 ? 0 : 1), X(x), b.b + 11, { C, size: 10, align: 'center', color: C.ink2 }); }
      for (let k = 0; k <= 4; k++) { const y = y0 + (y1 - y0) * k / 4; PG.text(ctx, F(y, Math.abs(y1 - y0) > 20 ? 0 : 1), b.l - 5, Y(y), { C, size: 10, align: 'right', color: C.ink2 }); }
      ctx.save(); ctx.beginPath(); ctx.rect(b.l, b.t - 2, b.r - b.l, b.b - b.t + 4); ctx.clip();
      const N = 160, xs = []; for (let i = 0; i <= N; i++) xs.push(m.lo + (m.hi - m.lo) * i / N);
      const band = (half, fill, stroke, dash) => {
        if (!isFinite(half(xs[0]))) { ctx.fillStyle = fill; ctx.fillRect(b.l, b.t, b.r - b.l, b.b - b.t); return; }
        ctx.beginPath(); xs.forEach((x, i) => (i ? ctx.lineTo(X(x), clipY(m.mu(x) + half(x))) : ctx.moveTo(X(x), clipY(m.mu(x) + half(x))))); for (let i = N; i >= 0; i--) ctx.lineTo(X(xs[i]), clipY(m.mu(xs[i]) - half(xs[i]))); ctx.closePath();
        ctx.fillStyle = fill; ctx.fill(); ctx.save(); ctx.setLineDash(dash); ctx.strokeStyle = stroke; ctx.lineWidth = 1.6; ctx.stroke(); ctx.restore();
      };
      if (showA()) band(() => a.q, PG.rgba(C.blue, 0.13), C.blue, []);
      if (showB() && bb) band(x => bb.q * m.sig(x), PG.rgba(C.purple, 0.13), C.purple, [7, 4]);
      dashLine(ctx, xs.map(x => [X(x), Y(m.mu(x))]), C.ink, 2.2);
      ctx.restore();
      const sel = insp.active();
      if (sel && sel.kind === 'x') { ctx.save(); ctx.setLineDash([3, 3]); ctx.strokeStyle = C.ink2; ctx.beginPath(); ctx.moveTo(X(sel.x), b.t); ctx.lineTo(X(sel.x), b.b); ctx.stroke(); ctx.restore(); }
      if (st.showCal) RB.A.cal.forEach((q, i) => { const on = sel && sel.kind === 'cal' && sel.i === i; ctx.beginPath(); ctx.arc(X(q.x), Y(q.y), on ? 5 : 3.2, 0, 7); ctx.strokeStyle = on ? C.ink : C.slate; ctx.lineWidth = on ? 2.2 : 1.3; ctx.stroke(); });
      // test points: inside every shown band (teal circle), outside every one (rose square), inside only one (gold triangle)
      const inA = i => a.pts[i].ok, inB = i => (bb ? bb.pts[i].ok : inA(i));
      a.pts.forEach((p, i) => {
        const ia = showA() ? inA(i) : null, ib = showB() && bb ? inB(i) : null, all = [ia, ib].filter(v => v !== null);
        const inside = all.every(Boolean), out = all.every(v => !v), on = sel && sel.kind === 'pt' && sel.i === i;
        PG.marker(ctx, X(p.x), Y(p.y), on ? 5.5 : 3.4, inside ? 0 : out ? 1 : 2, inside ? C.teal : out ? C.rose : C.gold, on ? C.ink : C.surface, on ? 2.2 : 0.9);
      });
      // legend
      let lx = b.l + 4;
      if (showA()) { PG.abBadge(ctx, 'A', lx, 15, C.blue, `same width ${pct(a.cov)}`, { C, size: 11.5 }); lx += 40 + ctx.measureText(`same width ${pct(a.cov)}`).width; }
      if (showB() && bb) { PG.abBadge(ctx, 'B', lx, 15, C.purple, `scaled ${pct(bb.cov)}`, { C, size: 11.5 }); lx += 40 + ctx.measureText(`scaled ${pct(bb.cov)}`).width; }
      if (w > 560) {
        PG.marker(ctx, lx + 4, 15, 3.6, 0, C.teal); PG.text(ctx, 'inside', lx + 11, 15, { C, size: 11, color: C.ink2 }); lx += 54;
        PG.marker(ctx, lx + 4, 15, 3.6, 1, C.rose); PG.text(ctx, 'outside', lx + 11, 15, { C, size: 11, color: C.ink2 }); lx += 60;
        if (showA() && showB() && bb) { PG.marker(ctx, lx + 4, 15, 3.6, 2, C.gold); PG.text(ctx, 'one band only', lx + 11, 15, { C, size: 11, color: C.ink2 }); }
      }
      const xn = ownB() ? (EXTB.prep.asPred ? `prediction ŷ (${EXTB.names[0]})` : EXTB.names[0]) : 'x';
      PG.text(ctx, xn + ' →', b.r, b.b + 22, { C, size: 10.5, align: 'right', color: C.ink2 });
      PG.text(ctx, ownB() ? EXTB.names[1] : 'y', b.l + 4, b.t + 8, { C, size: 10.5, color: C.ink2, halo: true });
      c.map = { X, Y, b, m };
      c.el.setAttribute('aria-label', `Prediction bands of split ${split + 1}: the model in black, ${showA() ? `A, same width, covers ${pct(a.cov)} of ${a.pts.length} test points` : ''}${showA() && showB() && bb ? '; ' : ''}${showB() && bb ? `B, scaled width, covers ${pct(bb.cov)}` : ''}. Arrow keys move a marker; Enter explains the band there.`);
    }
    function drawQuant() {
      const c = cv[1]; if (!c.visible()) return;
      const { ctx, w, h } = c.fit(), C = PG.col(), b = { l: 40, r: w - 12, t: 28, b: h - 26 };
      ctx.clearRect(0, 0, w, h);
      const ser = []; if (showA()) ser.push(['A', RB.A, C.blue, []]); if (showB() && RB.B) ser.push(['B', RB.B, C.purple, [7, 4]]);
      let smax = 0; ser.forEach(([, r]) => { smax = Math.max(smax, r.scores[r.scores.length - 1], isFinite(r.q) ? r.q : 0); }); smax = smax * 1.05 || 1;
      const X = s => b.l + (b.r - b.l) * Math.min(1, s / smax), Y = f => b.b - (b.b - b.t) * f;
      axes(ctx, C, b);
      [0, 0.5, 1].forEach(f => PG.text(ctx, f.toFixed(1), b.l - 5, Y(f), { C, size: 10, align: 'right', color: C.ink2 }));
      for (let k = 0; k <= 4; k++) PG.text(ctx, F(smax * k / 4, 2), X(smax * k / 4), b.b + 11, { C, size: 10, align: 'center', color: C.ink2 });
      const lvl = 1 - st.al;
      dashLine(ctx, [[b.l, Y(lvl)], [b.r, Y(lvl)]], C.ink2, 1.1, [4, 4]);
      PG.text(ctx, `1 − α = ${lvl.toFixed(2)}`, b.r - 2, Y(lvl) - 8, { C, size: 10, align: 'right', color: C.ink2, halo: true });
      const sel = insp.active();
      ser.forEach(([k, r, col, dash]) => {
        const n = r.n, pts = [[X(0), Y(0)]];
        r.scores.forEach((s, i) => { pts.push([X(s), Y(i / n)]); pts.push([X(s), Y((i + 1) / n)]); });
        pts.push([b.r, Y(1)]);
        dashLine(ctx, pts, col, 2, dash);
        if (isFinite(r.q)) {
          const on = sel && sel.kind === 'quant';
          dashLine(ctx, [[X(r.q), b.b], [X(r.q), Y(r.k / n)]], col, 1.2, [2, 3]);
          PG.marker(ctx, X(r.q), Y(r.k / n), on ? 6 : 5, k === 'A' ? 0 : 1, col, on ? C.ink : C.surface, on ? 2.2 : 1.3);
        }
      });
      const r0 = ser[0] ? ser[0][1] : RB.A;
      PG.text(ctx, (w > 420 ? 'sorted scores · k = ⌈(n + 1)(1 − α)⌉ = ' : 'sorted scores · k = ') + `${r0.k} of ${r0.n}${r0.k > r0.n ? ': q̂ = ∞' : ''}`, b.l + 2, 13, { C, size: 11, bold: true, color: C.ink2 });
      PG.text(ctx, 'score →', b.r, b.b + 21, { C, size: 10, align: 'right', color: C.ink2 });
      c.map = { b };
      c.el.setAttribute('aria-label', `The ${r0.n} calibration scores sorted, as a staircase from 0 to 1; q̂ is score number k = ${r0.k}${isFinite(r0.q) ? ` = ${F(r0.q, 3)}` : ', past the last one, so the band is infinite'}. Enter explains it.`);
    }
    function drawCov() {
      const c = cv[2]; if (!c.visible()) return;
      const { ctx, w, h } = c.fit(), C = PG.col(), b = { l: 34, r: w - 12, t: 28, b: h - 26 };
      ctx.clearRect(0, 0, w, h);
      const lvl = 1 - st.al, all = (showA() ? covA : []).concat(showB() ? covB : []);
      const x0 = Math.max(0, Math.min(lvl - 0.12, ...all.map(v => v - 0.01))), x1 = 1.0001, BW = 0.01, nb = Math.ceil((x1 - x0) / BW);
      const hist = cs => { const hh = new Array(nb).fill(0); cs.forEach(v => { hh[Math.max(0, Math.min(nb - 1, Math.floor((v - x0) / BW)))]++; }); return hh; };
      const ser = []; if (showA()) ser.push(['A', covA, C.blue, []]); if (showB() && covB.length) ser.push(['B', covB, C.purple, [5, 3]]);
      const H = ser.map(s => hist(s[1])), mx = Math.max(1, ...H.flat());
      const X = v => b.l + (b.r - b.l) * (v - x0) / (x1 - x0), Y = n => b.b - (b.b - b.t - 6) * n / mx;
      axes(ctx, C, b);
      for (let v = Math.ceil(x0 * 20) / 20; v <= 1.0001; v += 0.05) PG.text(ctx, Math.round(100 * v) + '%', X(v), b.b + 11, { C, size: 10, align: 'center', color: C.ink2 });
      ser.forEach(([k, , col, dash], j) => {
        const hh = H[j];
        hh.forEach((n, i) => { if (!n) return; const xa = X(x0 + i * BW), xb = X(x0 + (i + 1) * BW); if (k === 'A') { ctx.fillStyle = PG.rgba(col, 0.3); ctx.fillRect(xa, Y(n), xb - xa, b.b - Y(n)); } });
        const pts = [[X(x0), b.b]]; hh.forEach((n, i) => { pts.push([X(x0 + i * BW), Y(n)]); pts.push([X(x0 + (i + 1) * BW), Y(n)]); }); pts.push([X(x0 + nb * BW), b.b]);
        dashLine(ctx, pts, col, 1.6, dash);
        const mu = mean(ser[j][1]); ctx.fillStyle = col; ctx.beginPath(); ctx.moveTo(X(mu), b.t + 4); ctx.lineTo(X(mu) - 5, b.t - 4); ctx.lineTo(X(mu) + 5, b.t - 4); ctx.closePath(); ctx.fill();
      });
      dashLine(ctx, [[X(lvl), b.t], [X(lvl), b.b]], C.ink, 1.3, [4, 3]);
      const s0 = ser[0];
      PG.text(ctx, `coverage of ${covA.length} split${covA.length === 1 ? '' : 's'}` + (w > 420 ? ' · ▼ mean · dashed 1 − α' : ' · ▼ mean'), b.l + 2, 13, { C, size: 11, bold: true, color: C.ink2 });
      if (s0 && covA.length > 1 && w > 330) PG.text(ctx, `${k0Label(s0)} below ${Math.round(100 * lvl)}%: ${pct(A.shareBelow(s0[1], lvl))}`, b.r, b.t + 12, { C, size: 10.5, align: 'right', color: C.ink2, halo: true });
      c.map = { b };
      c.el.setAttribute('aria-label', `Histogram of the coverage of ${covA.length} random splits; mean ${ser.map(s => s[0] + ' ' + pct(mean(s[1]))).join(', ')}; the aim 1 − α = ${lvl.toFixed(2)} dashed. Enter explains it.`);
    }
    const k0Label = s => (s[0] === 'A' ? 'A' : 'B');

    function pick(j, p) {
      const c = cv[j], m = c && c.map; if (!m) return null;
      if (st.part === 'A') {
        if (j === 0) {
          let best = null, bd = 10;
          m.marks.forEach(q => { const d = Math.hypot(q.x - p.x, q.y - p.y); if (d < bd) { bd = d; best = q; } });
          if (best) return { kind: 'bin', id: best.s + best.i, s: best.s, i: best.i };
          const pv = (p.x - m.b.l) / (m.b.r - m.b.l); if (pv < 0 || pv > 1 || p.y < m.b.t || p.y > m.b.b) return null;
          const i = m.bins.findIndex(q => q.n && pv >= q.lo - 1e-9 && pv <= q.hi + 1e-9);
          return i >= 0 ? { kind: 'bin', id: 'A' + i, s: 'A', i } : null;
        }
        if (j === 1) { const pv = (p.x - m.b.l) / (m.b.r - m.b.l); if (pv <= 0 || pv >= 1) return null; const pp = Math.round(pv * 100) / 100; return { kind: 'mapAt', id: 'p' + pp, p: Math.max(0.01, Math.min(0.99, pp)) }; }
        if (j === 2) return { kind: 'T', id: 'T' };
        const r = m.rects.find(q => p.x >= q.x0 && p.x < q.x1); return r ? { kind: 'score', id: r.id } : null;
      }
      if (j === 0) {
        let best = null, bd = 9;
        RB.A.pts.forEach((q, i) => { const d = Math.hypot(m.X(q.x) - p.x, m.Y(q.y) - p.y); if (d < bd) { bd = d; best = { kind: 'pt', id: 'pt' + i, i }; } });
        if (st.showCal) RB.A.cal.forEach((q, i) => { const d = Math.hypot(m.X(q.x) - p.x, m.Y(q.y) - p.y); if (d < bd) { bd = d; best = { kind: 'cal', id: 'cal' + i, i }; } });
        if (best) return best;
        const t = (p.x - m.b.l) / (m.b.r - m.b.l); if (t < 0 || t > 1) return null;
        const x = m.m.lo + t * (m.m.hi - m.m.lo); return { kind: 'x', id: 'x' + x.toFixed(3), x };
      }
      return j === 1 ? { kind: 'quant', id: 'q' } : { kind: 'cov', id: 'cov' };
    }

    /* ---------- Inspector ---------- */
    const insp = PG.inspector(L.insp, { explain, idle, same: (a, b) => a && b && a.kind === b.kind && a.id === b.id, onPin: () => drawAll() });
    function idle() {
      if (st.part === 'A') {
        if (!VA) return null;
        const E = evalA();
        return { kicker: 'Part A · calibration', title: 'Is “80% sure” right 80% of the time?', color: C0('blue'),
          body: `A classifier is <b>calibrated</b> when, among the examples it gives probability 0.8, about 80% really are class 1. The reliability diagram checks it on test data: it bins the predicted probabilities and compares each bin’s mean probability with its fraction of 1s. The expected calibration error (ECE) weights the gaps by bin size. A <b>calibration map</b>, fitted on separate validation data, repairs the probabilities without retraining the model: temperature scaling (one number), Platt scaling (two) or isotonic regression (any rising staircase).`,
          tex: ['\\mathrm{ECE} = \\sum_{m=1}^{M} \\frac{|B_m|}{n}\\,\\bigl|\\mathrm{frac}(B_m) - \\mathrm{conf}(B_m)\\bigr|'],
          rows: [['Test ECE raw / A / B', `${F(E.R.m.ece, 3)} / ${F(E.A.m.ece, 3)} / ${F(E.B.m.ece, 3)}`], ['Test log loss raw / A / B', `${F(E.R.m.logloss, 3)} / ${F(E.A.m.logloss, 3)} / ${F(E.B.m.logloss, 3)}`], ['Accuracy raw / A / B', `${F(E.R.m.acc, 3)} / ${F(E.A.m.acc, 3)} / ${F(E.B.m.acc, 3)}`], ['Validation / test examples', `${VA.y.length} / ${TA.y.length}`]],
          foot: 'Hover or click: a bin or marker of the reliability diagram, a place on the calibration maps, the log-loss curve, or a group of score bars. Esc clears a pinned card.' };
      }
      if (!RB) return null;
      const a = RB.A, b = RB.B;
      return { kicker: 'Part B · split conformal', title: 'A band that holds the truth at least 1 − α of the time', color: C0('purple'),
        body: `Take any trained model and a calibration set of n points it never saw. Score each point by how far off the model was, sort the scores, and take the k-th smallest as the threshold \\(\\hat q\\). Every new prediction gets the band of all answers whose score would be at most \\(\\hat q\\). If calibration and test points are exchangeable (for example, independent draws from the same process), the band covers the truth at least \\(1-\\alpha\\) of the time, averaged over the draws of both. ${b ? 'The scaled score divides by the model’s own estimate of the spread σ̂(x), so the band widens where the noise is larger.' : ''}`,
        tex: [`k = \\lceil (n+1)(1-\\alpha) \\rceil = \\lceil ${a.n + 1}\\cdot ${(1 - st.al).toFixed(2)} \\rceil = ${a.k}`, `\\hat q = s_{(k)} = ${isFinite(a.q) ? T(a.q, 4) : '\\infty'}`],
        rows: [['Miss rate α', st.al.toFixed(2)], ['Calibration points n', a.n], ['Test points', a.pts.length], ['Coverage this split A' + (b ? ' / B' : ''), pct(a.cov) + (b ? ' / ' + pct(b.cov) : '')], ['Mean over ' + covA.length + ' splits', pct(mean(covA)) + (b ? ' / ' + pct(mean(covB)) : '')]],
        foot: 'Hover or click a test point, any x on the bands, the staircase of scores, or the coverage histogram. Esc clears a pinned card.' };
    }
    function explain(sel) {
      if (sel.kind === 'box') return boxCard(sel.id);
      if (st.part === 'A') {
        if (!VA) return null;
        const E = evalA();
        if (sel.kind === 'bin') {
          const e = sel.s === 'R' ? E.R : sel.s === 'A' ? E.A : E.B, q = e.m.bins[sel.i]; if (!q || !q.n) return idle();
          const name = sel.s === 'R' ? 'Raw model' : `Map ${sel.s}: ${A.METHODS[e.method].toLowerCase()}`, over = q.conf > q.frac;
          return { kicker: `${name} · bin ${sel.i + 1} of ${st.M}`, title: over ? 'Overconfident here' : Math.abs(q.gap) < 0.01 ? 'About right here' : 'Underconfident here', color: sel.s === 'R' ? C0('slate') : sel.s === 'A' ? C0('blue') : C0('purple'),
            body: `${q.n} of the ${e.m.n} test examples have ${sel.s === 'R' ? 'a raw' : 'a calibrated'} probability between ${F(q.lo, 3)} and ${F(q.hi, 3)}. On average they were given ${F(q.conf, 3)}; ${F(q.frac, 3)} of them were class 1. ${over ? 'The model promised more than it delivered: a gap below the diagonal (rose).' : 'The model promised less than it delivered: a gap above the diagonal (gold).'} The bin adds its gap, weighted by its share of the examples, to the ECE.`,
            tex: `\\frac{|B_m|}{n}\\,\\bigl|\\mathrm{frac} - \\mathrm{conf}\\bigr| = \\frac{${q.n}}{${e.m.n}}\\,\\bigl|${T(q.frac, 3)} - ${T(q.conf, 3)}\\bigr| = ${T(q.w * Math.abs(q.gap), 4)}`,
            rows: [['bin', st.bn === 'count' ? `equal count: ${q.n} examples` : `[${F(q.lo, 2)}, ${F(q.hi, 2)}${sel.i === st.M - 1 ? ']' : ')'}`], ['mean probability conf', F(q.conf, 4)], ['fraction of 1s frac', F(q.frac, 4)], ['share of the ECE', `${F(q.w * Math.abs(q.gap), 4)} of ${F(e.m.ece, 4)}`]],
            foot: 'Left and right arrow keys step through A’s bins when the diagram has the focus.' };
        }
        if (sel.kind === 'mapAt') {
          const p = sel.p, z = A.logit(p), Tn = 1 / fits.T.beta, gI = A.mapper('iso', fits)(z);
          const rows = [['raw probability p', F(p, 3)], ['logit z = log(p/(1−p))', F(z, 3)], ['temperature σ(z/T)', `${F(A.sig(z / Tn), 3)} (T = ${F(Tn, 3)})`], ['Platt σ(az + b)', `${F(A.sig(fits.P.a * z + fits.P.b), 3)} (a = ${F(fits.P.a, 3)}, b = ${F(fits.P.b, 3)})`], ['isotonic', F(gI, 3) + (fits.I.next ? '' : ' (not fitted)')]];
          if (madeUp()) rows.push(['true chance (made-up data)', F(A.truth(kindA(), p), 3)]);
          return { kicker: 'Calibration maps', title: `What a raw ${F(p, 2)} becomes`, color: C0('teal'),
            body: 'Each map turns the model’s raw probability into a calibrated one. All three keep the order of the examples (a higher raw p never gets a lower p̂), so accuracy at threshold 0.5 can change only through Platt’s or isotonic’s shift, never through temperature.',
            tex: [`\\sigma\\!\\left(\\tfrac{z}{T}\\right) = \\sigma\\!\\left(\\tfrac{${T(z, 3)}}{${T(Tn, 3)}}\\right) = ${T(A.sig(z / Tn), 4)}`, `\\sigma(a z + b) = \\sigma(${T(fits.P.a, 3)}\\cdot ${T(z, 3)} ${fits.P.b < 0 ? '-' : '+'} ${T(Math.abs(fits.P.b), 3)}) = ${T(A.sig(fits.P.a * z + fits.P.b), 4)}`],
            rows, foot: 'Ticks along the top are validation examples of class 1, along the bottom class 0. Arrow keys move the marker.' };
        }
        if (sel.kind === 'T') {
          const S = fits.T, Tn = 1 / S.beta, path = S.path;
          return { kicker: 'Temperature scaling', title: `T = ${F(Tn, 3)}: log loss ${F(A.nllT(VA.z, VA.y, Tn), 4)} on validation`, color: C0('orange'),
            body: `Temperature scaling divides every logit by one number T, fitted by minimizing the log loss on the validation set. T > 1 softens overconfident probabilities, T < 1 sharpens timid ones. The log loss is convex in \\(\\beta = 1/T\\), so Newton’s method on β finds the minimum in a few steps (each step is halved if it would raise the loss). The dashed curve is the test log loss: its minimum is near, not exactly at, the fitted T.`,
            tex: ['\\mathrm{NLL}(\\beta) = \\frac1n\\sum_i \\bigl[\\log(1 + e^{\\beta z_i}) - y_i \\beta z_i\\bigr]', `\\beta \\leftarrow \\beta - \\frac{\\mathrm{NLL}'(\\beta)}{\\mathrm{NLL}''(\\beta)},\\quad \\mathrm{NLL}' = \\tfrac1n\\textstyle\\sum (\\sigma(\\beta z_i) - y_i) z_i${S.g != null ? ` = ${T(S.g, 5)}` : ''}`],
            steps: path.length > 1 ? path.slice(0, 8).map((q, j) => `${j ? 'Step ' + j : 'Start'}: T = ${F(q.T, 4)}, log loss ${F(q.nll, 5)}`) : null,
            rows: [['T now', F(Tn, 4)], ['Newton steps', S.it + (S.done ? ' (converged)' : '')], ['Validation log loss', F(A.nllT(VA.z, VA.y, Tn), 4)], ['Test log loss', F(A.nllT(TA.z, TA.y, Tn), 4)]],
            foot: 'Arrow keys change T by 5% when the curve has the focus.' };
        }
        if (sel.kind === 'score') {
          const f = { ece: ['ECE', e => e.m.ece, '\\sum_m \\tfrac{|B_m|}{n}\\,|\\mathrm{frac}(B_m) - \\mathrm{conf}(B_m)|', 'Calibration only: the forecaster who always says the base rate scores 0. It depends on the bins (try M and equal count).'],
            brier: ['Brier score', e => e.m.brier, '\\tfrac1n\\sum_i (\\hat p_i - y_i)^2', 'A proper scoring rule: on average, the honest probability scores best. It rewards calibration and sharpness together.'],
            ll: ['Log loss', e => e.m.logloss, '-\\tfrac1n\\sum_i \\bigl[y_i \\log \\hat p_i + (1-y_i)\\log(1-\\hat p_i)\\bigr]', `Also proper, and harsh on confident misses. Probabilities are clipped to [${A.EPS}, 1 − ${A.EPS}] first, so an isotonic 0 or 1 costs a lot but not infinity.`] }[sel.id];
          return { kicker: 'Scores on the test set', title: f[0], color: C0('slate'), body: f[3], tex: f[2],
            rows: [['Raw', F(f[1](E.R), 4)], ['A · ' + SHORT[st.ma], F(f[1](E.A), 4)], ['B · ' + SHORT[st.mb], F(f[1](E.B), 4)], ['examples', E.R.m.n]] };
        }
        return null;
      }
      if (!RB) return null;
      const m = RB.model, a = RB.A, b = RB.B;
      if (sel.kind === 'pt' || sel.kind === 'cal') {
        const p = sel.kind === 'pt' ? a.pts[sel.i] : a.cal[sel.i]; if (!p) return idle();
        const yh = m.mu(p.x), e = Math.abs(p.y - yh), sg = b ? m.sig(p.x) : null;
        const rows = [[ownB() && EXTB.prep.asPred ? 'prediction ŷ' : 'x', F(p.x, 3)], ['y', F(p.y, 3)], ['model ŷ', F(yh, 3)], ['|y − ŷ|', F(e, 4)]];
        if (showA()) rows.push(['A: inside ŷ ± q̂?', `${e <= a.q ? 'yes' : 'no'}: ${F(e, 3)} ${e <= a.q ? '≤' : '>'} ${isFinite(a.q) ? F(a.q, 3) : '∞'}`]);
        if (showB() && b) rows.push(['σ̂(x)', F(sg, 4)], ['B: score |y − ŷ|/σ̂', `${F(e / sg, 3)} ${e / sg <= b.q ? '≤' : '>'} q̂ = ${isFinite(b.q) ? F(b.q, 3) : '∞'}: ${e / sg <= b.q ? 'inside' : 'outside'}`]);
        return { kicker: sel.kind === 'pt' ? `Test point ${sel.i + 1} of ${a.pts.length}` : `Calibration point ${sel.i + 1} of ${a.n}`, title: sel.kind === 'pt' ? 'Is it inside the band?' : 'One of the scores that set q̂', color: C0(sel.kind === 'pt' ? 'teal' : 'slate'),
          body: sel.kind === 'pt' ? 'A test point is covered when its score is at most q̂: the same rule that built q̂ from the calibration scores. The band never looked at this point.' : 'Its score is one of the n numbers sorted in the staircase below; q̂ is the k-th smallest of them.',
          tex: showB() && b ? 's = \\frac{|y - \\hat y|}{\\hat\\sigma(x)}' : 's = |y - \\hat y|', rows };
      }
      if (sel.kind === 'x') {
        const x = sel.x, yh = m.mu(x), rows = [['x', F(x, 3)], ['ŷ', F(yh, 3)]];
        if (showA()) rows.push(['A band', isFinite(a.q) ? `[${F(yh - a.q, 3)}, ${F(yh + a.q, 3)}], width ${F(2 * a.q, 3)}` : 'everything (q̂ = ∞)']);
        if (showB() && b) rows.push(['σ̂(x)', F(m.sig(x), 4)], ['B band', isFinite(b.q) ? `[${F(yh - b.q * m.sig(x), 3)}, ${F(yh + b.q * m.sig(x), 3)}], width ${F(2 * b.q * m.sig(x), 3)}` : 'everything']);
        return { kicker: 'The bands at one x', title: 'ŷ ± q̂, or ŷ ± q̂ σ̂(x)', color: C0('blue'),
          body: 'The same-width band is equally wide everywhere, so it is too wide where the noise is small and too narrow where it is large; it still covers 1 − α on average over all x. The scaled band spends its width where the model expects errors.',
          tex: (showB() && b ? [`\\hat y \\pm \\hat q\\,\\hat\\sigma(x) = ${T(yh, 3)} \\pm ${isFinite(b.q) ? T(b.q, 3) : '\\infty'}\\cdot ${T(m.sig(x), 3)}`] : []).concat(showA() ? [`\\hat y \\pm \\hat q = ${T(yh, 3)} \\pm ${isFinite(a.q) ? T(a.q, 3) : '\\infty'}`] : []), rows,
          foot: 'Arrow keys move the marker when the plot has the focus.' };
      }
      if (sel.kind === 'quant') {
        const r = showA() ? a : b, n = r.n;
        return { kicker: 'The threshold', title: r.k > n ? 'Too few calibration points for this α' : `q̂ is the ${r.k}-th smallest of ${n} scores`, color: C0('purple'),
          body: r.k > n ? `With n = ${n} and α = ${st.al.toFixed(2)}, k = ${r.k} is larger than n: no calibration score is large enough to promise ${Math.round(100 * (1 - st.al))}% coverage, so the band is the whole line. Add calibration points or allow a larger α.` : `Why k/n and not 1 − α? The new point is one more draw: among n + 1 exchangeable scores, its rank is uniform, so it lands at or below the k-th smallest of the others with probability k/(n + 1) ≥ 1 − α. The plain 1 − α quantile of n scores would come out a little too small.`,
          tex: [`k = \\lceil (n+1)(1-\\alpha) \\rceil = \\lceil ${n + 1}\\cdot ${(1 - st.al).toFixed(2)} \\rceil = ${r.k}`, r.k > n ? '\\hat q = \\infty' : `\\hat q = s_{(${r.k})} = ${T(r.q, 4)},\\qquad \\mathbb{E}[\\text{coverage}] = \\frac{k}{n+1} = ${T(r.expected, 4)}`],
          rows: [['n', n], ['k', r.k], ['q̂', isFinite(r.q) ? F(r.q, 4) : '∞'], ['coverage on this split’s test points', pct(r.cov)]].concat(showA() && b && showB() ? [['B: q̂ (scaled scores)', isFinite(b.q) ? F(b.q, 4) : '∞']] : []) };
      }
      if (sel.kind === 'cov') {
        const lvl = 1 - st.al, ser = (showA() ? [['A', covA]] : []).concat(showB() && b ? [['B', covB]] : []);
        return { kicker: 'Coverage over repeated splits', title: 'The guarantee is about the average', color: C0('purple'),
          body: `Each split draws new calibration and test points, so its coverage scatters. The guarantee is about the average over splits: at least \\(1-\\alpha\\), and at most \\(1-\\alpha + 1/(n+1)\\) when the scores have no ties. A single split falls short of \\(1-\\alpha\\) often, sometimes half the time. ${ser.length > 1 ? 'Both scores obey the same guarantee; they differ in where the misses fall (compare the left and right halves in the rail).' : ''}`,
          tex: `1-\\alpha \\le \\mathbb{E}[\\text{coverage}] = \\frac{k}{n+1} \\le 1 - \\alpha + \\frac{1}{n+1}:\\quad ${T(lvl, 3)} \\le ${T(a.expected, 4)} \\le ${T(lvl + 1 / (a.n + 1), 4)}`,
          rows: [['splits', covA.length]].concat(...ser.map(([k, cs]) => [[`${k}: mean coverage`, pct(mean(cs))], [`${k}: splits below ${Math.round(100 * lvl)}%`, pct(A.shareBelow(cs, lvl))], [`${k}: lowest / highest`, `${pct(Math.min(...cs))} / ${pct(Math.max(...cs))}`]])) };
      }
      return null;
    }

    /* ---------- Inside the math: block diagram with Replay ---------- */
    const orderA = ['raw', 'fit', 'map', 'bins', 'ece', 'brier', 'll'];
    const orderB = ['train', 'cal', 'scores', 'sort', 'qhat', 'band', 'cover'];
    const order = () => (st.part === 'A' ? orderA : orderB);
    function stopReplay() { clearInterval(replayT); replayT = 0; }
    function paintDiag() {
      if (!diag) return;
      if (st.mx === 'guess') { paintGuess(); return; }
      const ord = order(), sel = insp.pinned && insp.pinned.kind === 'box' ? 'cb' + insp.pinned.id : null;
      const dim = new Set(st.rev >= 0 ? ord.slice(st.rev + 1) : []);
      const D = PG.dg({ sel, dim, prefix: 'cb' });
      let s = '', label = '';
      if (st.part === 'A') {
        if (!VA) return;
        const E = evalA(), e = E.A, par = st.ma === 'temp' ? `T = ${F(1 / fits.T.beta, 2)}` : st.ma === 'platt' ? `a ${F(fits.P.a, 2)}, b ${F(fits.P.b, 2)}` : st.ma === 'iso' ? `${fits.I.blocks.length} blocks` : 'nothing to fit';
        s += D.edge(118, 120, 134, 44, true) + D.edge(118, 120, 134, 164, true) + `<path class="pg-e lit" d="M192 68 L192 140"/>`;
        s += D.edge(252, 164, 272, 120, true) + D.edge(376, 120, 400, 120, true) + D.edge(252, 164, 272, 200, true) + D.edge(376, 200, 400, 200, true);
        s += D.node('raw', 4, 96, 114, 48, 'slate', 'raw scores z', `${VA.y.length} val, ${TA.y.length} test`);
        s += D.node('fit', 134, 20, 118, 48, 'orange', 'fit on validation', par);
        s += D.node('map', 134, 140, 118, 48, 'blue', 'p̂ on the test set', `A: ${SHORT[st.ma]}`);
        s += D.node('bins', 272, 96, 104, 48, 'teal', `${st.M} bins`, st.bn === 'count' ? 'equal count' : 'equal width');
        s += D.node('ece', 400, 96, 116, 48, 'rose', 'ECE', `${F(E.R.m.ece, 3)} → ${F(e.m.ece, 3)}`);
        s += D.node('brier', 272, 176, 104, 48, 'gold', 'squared error', 'per example');
        s += D.node('ll', 400, 176, 116, 48, 'purple', 'Brier · log loss', `${F(e.m.brier, 3)} · ${F(e.m.logloss, 3)}`);
        s += D.lab(578, 126, 'raw → A', 's', 'middle') + D.lab(578, 142, `B: ${F(E.B.m.ece, 3)}`, 's', 'middle', 'purple');
        label = 'From raw scores to calibrated probabilities and their scores, for map A';
      } else {
        if (!RB) return;
        const r = showA() ? RB.A : RB.B, sc = r === RB.B;
        s += D.edge(116, 44, 140, 140, true) + D.edge(116, 164, 140, 164, true) + D.edge(256, 164, 276, 164, true) + D.edge(392, 164, 412, 164, true);
        s += D.edge(470, 140, 470, 72, true) + D.edge(116, 36, 412, 36, true) + D.edge(528, 48, 548, 106, true);
        s += D.node('train', 4, 16, 112, 48, 'slate', 'model ŷ = f(x)', ownB() ? (EXTB.prep.asPred ? 'given ŷ' : `${EXTB.prep.train.X.length} train rows`) : '200 train points');
        s += D.node('cal', 4, 140, 112, 48, 'slate', 'calibration set', `n = ${r.n}`);
        s += D.node('scores', 140, 140, 116, 48, 'teal', sc ? 's = |y − ŷ| / σ̂' : 's = |y − ŷ|', `median ${F(r.scores[Math.floor(r.n / 2)], 3)}`);
        s += D.node('sort', 276, 140, 116, 48, 'gold', 'sort, take k-th', `k = ${r.k} of ${r.n}`);
        s += D.node('qhat', 412, 140, 116, 48, 'purple', 'threshold q̂', isFinite(r.q) ? F(r.q, 3) : '∞');
        s += D.node('band', 412, 16, 116, 48, 'blue', sc ? 'ŷ ± q̂ σ̂(x)' : 'ŷ ± q̂', `mean width ${isFinite(r.width) ? F(r.width, 2) : '∞'}`);
        s += D.node('cover', 548, 90, 88, 48, 'green', 'coverage', `${pct(r.cov)} test`);
        s += D.lab(320, 222, `aim 1 − α = ${(1 - st.al).toFixed(2)} · guarantee k/(n + 1) = ${r.k > r.n ? '1' : F(r.expected, 3)}`, 's', 'middle');
        label = 'Split conformal: scores on the calibration set, their k-th smallest, and the band';
      }
      const rv = st.rev >= 0 ? `Step ${st.rev + 1} of ${ord.length}` : 'Click a box, or Replay to go through it in order.';
      diag.innerHTML = `<div class="cb-bar"><button type="button" class="btn primary" data-act="replay">${replayT ? '<span aria-hidden="true">❚❚</span> Pause' : '<span aria-hidden="true">▶</span> Replay'}</button><button type="button" class="btn" data-act="prev" aria-label="Previous box">‹</button><button type="button" class="btn" data-act="next" aria-label="Next box">›</button><span>${rv}</span></div>`
        + D.svg(236, s, label) + `<p class="pg-note">${st.part === 'A' ? `Numbers for map A (${A.METHODS[st.ma].toLowerCase()}) on the test set, now.` : `Numbers for ${showA() ? 'the same-width score (A)' : 'the scaled score (B)'}, this split.`}</p>`;
    }
    function onPanelBtn(e) {
      const btn = e.target.closest('[data-act]'); if (!btn) return;
      const ord = order(), act = btn.dataset.act;
      if (act === 'replay') {
        if (replayT) { stopReplay(); paintDiag(); return; }
        if (PG.reduced()) { st.rev = ord.length - 1; showRev(); return; }
        st.rev = -1; replayStep();
        replayT = setInterval(() => { if (st.rev >= ord.length - 1 || dead) { stopReplay(); paintDiag(); return; } replayStep(); }, 2200);
        paintDiag(); return;
      }
      stopReplay();
      st.rev = Math.max(0, Math.min(ord.length - 1, (st.rev < 0 ? (act === 'next' ? -1 : ord.length) : st.rev) + (act === 'next' ? 1 : -1)));
      showRev();
    }
    function replayStep() { st.rev++; showRev(); }
    function showRev() { insp.pin({ kind: 'box', id: order()[st.rev] }); paintDiag(); }
    function onBox(id) {
      if (!id.startsWith('cb')) return;
      stopReplay(); const k = id.slice(2); st.rev = order().indexOf(k);
      insp.toggle({ kind: 'box', id: k }); paintDiag();
    }
    function boxCard(id) {
      if (st.part === 'A') {
        const E = evalA(), e = E.A, mm = st.ma, Tn = 1 / fits.T.beta;
        const cards = {
          raw: { kicker: 'Input', title: 'Raw scores and labels', color: C0('slate'), body: `Every example has the model’s raw score \\(z\\), a logit, so its raw probability is \\(p = \\sigma(z)\\), and a true label \\(y \\in \\{0, 1\\}\\). The examples are split in two: the validation set fits the map, the test set judges it. Fitting and judging on the same examples would flatter the map.`, tex: 'p = \\sigma(z) = \\frac{1}{1 + e^{-z}}', rows: [['validation examples', VA.y.length], ['test examples', TA.y.length], ['share of 1s (test)', F(E.R.m.rate, 3)]] },
          fit: { kicker: 'Fit', title: A.METHODS[mm], color: C0('orange'),
            body: mm === 'temp' ? 'One parameter: the T with the lowest validation log loss. Newton’s method on 1/T.' : mm === 'platt' ? 'Two parameters: logistic regression of the labels on the logit, by Newton’s method (iteratively reweighted least squares).' : mm === 'iso' ? 'The best rising staircase in squared error, by pool adjacent violators: take the scores in order; whenever a block’s mean is not below the next one’s, pool them.' : 'No map: p̂ = p.',
            tex: mm === 'temp' ? `\\min_T\\; \\mathrm{NLL}(T) \\Rightarrow T = ${T(Tn, 3)}` : mm === 'platt' ? `\\hat p = \\sigma(a z + b),\\; a = ${T(fits.P.a, 3)},\\; b = ${T(fits.P.b, 3)}` : mm === 'iso' ? '\\min_{f\\ \\text{nondecreasing}} \\sum_i (f(p_i) - y_i)^2' : '\\hat p = p',
            rows: mm === 'iso' ? [['scores processed', `${fits.I.next} of ${fits.I.xs.length}`], ['blocks', fits.I.blocks.length], ['pools so far', fits.I.merges]] : mm === 'none' ? null : [['Newton steps', mm === 'temp' ? fits.T.it : fits.P.it]] },
          map: { kicker: 'Apply', title: 'Calibrated probabilities on the test set', color: C0('blue'), body: 'The fitted map is applied to every test example. Accuracy at the threshold 0.5 does not change under temperature scaling (it keeps the sign of z), and it may shift slightly under the others.', rows: [['mean p̂', F(e.m.meanP, 3)], ['share of 1s', F(e.m.rate, 3)], ['accuracy raw → A', `${F(E.R.m.acc, 3)} → ${F(e.m.acc, 3)}`]] },
          bins: { kicker: 'Bins', title: `${st.M} ${st.bn === 'count' ? 'equal-count' : 'equal-width'} bins`, color: C0('teal'), body: st.bn === 'count' ? 'Sort the test examples by p̂ and cut them into M groups of (almost) equal size: no empty bins, no tiny noisy bins.' : 'Cut [0, 1] into M equal intervals; an example with p̂ goes to bin ⌊p̂ M⌋. Bins near 0.5 may be crowded and others empty.', rows: e.m.bins.slice(0, 6).map((q, i) => [`bin ${i + 1}`, q.n ? `${q.n} ex., conf ${F(q.conf, 2)}, frac ${F(q.frac, 2)}` : 'empty']) },
          ece: { kicker: 'Score 1', title: 'Expected calibration error', color: C0('rose'), body: 'The bin gaps, weighted by bin size. Calibration only: it ignores how sharp or accurate the probabilities are.', tex: `\\mathrm{ECE} = \\sum_m \\tfrac{|B_m|}{n}|\\mathrm{frac}(B_m) - \\mathrm{conf}(B_m)| = ${T(e.m.ece, 4)}`, rows: [['raw', F(E.R.m.ece, 4)], ['A', F(e.m.ece, 4)], ['B', F(E.B.m.ece, 4)]] },
          brier: { kicker: 'Per example', title: 'Squared error and log loss of one prediction', color: C0('gold'), body: 'The proper scores need no bins: each example pays for its own prediction. A forecast of 0.9 costs 0.01 (squared error) or 0.105 (log loss) if it comes true, 0.81 or 2.303 if it does not.', tex: '(\\hat p_i - y_i)^2, \\qquad -\\bigl[y_i\\log\\hat p_i + (1-y_i)\\log(1-\\hat p_i)\\bigr]' },
          ll: { kicker: 'Score 2', title: 'Brier score and log loss', color: C0('purple'), body: 'The averages of the per-example penalties. Both are proper scoring rules: lowest, on average, for honest probabilities.', tex: [`\\mathrm{Brier} = ${T(e.m.brier, 4)},\\qquad \\text{log loss} = ${T(e.m.logloss, 4)}`], rows: [['Brier raw / A / B', `${F(E.R.m.brier, 3)} / ${F(e.m.brier, 3)} / ${F(E.B.m.brier, 3)}`], ['log loss raw / A / B', `${F(E.R.m.logloss, 3)} / ${F(e.m.logloss, 3)} / ${F(E.B.m.logloss, 3)}`]] }
        };
        return cards[id] || idle();
      }
      const r = showA() ? RB.A : RB.B, sc = r === RB.B, m = RB.model;
      const cards = {
        train: { kicker: 'Step 1', title: 'Any trained model', color: C0('slate'), body: ownB() && EXTB.prep.asPred ? 'Your table already holds the predictions ŷ; the model itself is never needed.' : `Conformal prediction never looks inside the model. ${ownB() ? `Here a degree-${m.deg} polynomial is fitted to 40% of your rows` : 'Here it is section 8.3’s degree-5 polynomial, fitted to 200 training points'}, and σ̂(x) is a straight line fitted to its absolute errors on the same points.` },
        cal: { kicker: 'Step 2', title: 'A calibration set the model never saw', color: C0('slate'), body: 'Fresh points, drawn like the test points. That exchangeability is the only assumption.', rows: [['n', r.n]] },
        scores: { kicker: 'Step 3', title: 'Nonconformity scores', color: C0('teal'), body: sc ? 'The error measured in units of the expected spread: a miss of 1 where σ̂ = 2 is as good as a miss of 0.5 where σ̂ = 1.' : 'How far off the model was on each calibration point.', tex: sc ? 's_i = \\frac{|y_i - \\hat y_i|}{\\hat\\sigma(x_i)}' : 's_i = |y_i - \\hat y_i|', rows: [['smallest', F(r.scores[0], 4)], ['median', F(r.scores[Math.floor(r.n / 2)], 4)], ['largest', F(r.scores[r.n - 1], 4)]] },
        sort: { kicker: 'Step 4', title: 'The rank k', color: C0('gold'), body: 'The (n + 1) correction: the new point is the (n + 1)-th score.', tex: `k = \\lceil (n+1)(1-\\alpha) \\rceil = \\lceil ${r.n + 1}\\cdot ${(1 - st.al).toFixed(2)} \\rceil = ${r.k}` },
        qhat: { kicker: 'Step 5', title: 'The threshold', color: C0('purple'), body: r.k > r.n ? 'k > n: no score is large enough, so q̂ = ∞.' : 'The k-th smallest score.', tex: `\\hat q = s_{(${r.k})} = ${isFinite(r.q) ? T(r.q, 4) : '\\infty'}` },
        band: { kicker: 'Step 6', title: 'The prediction band', color: C0('blue'), body: 'All answers whose score would be at most q̂.', tex: sc ? '\\bigl[\\hat y - \\hat q\\,\\hat\\sigma(x),\\; \\hat y + \\hat q\\,\\hat\\sigma(x)\\bigr]' : '[\\hat y - \\hat q,\\; \\hat y + \\hat q]', rows: [['mean width on the test points', isFinite(r.width) ? F(r.width, 3) : '∞']] },
        cover: { kicker: 'Check', title: 'Coverage on fresh test points', color: C0('green'), body: 'The share of test points inside their band. Over many splits its average is k/(n + 1).', rows: [['this split', pct(r.cov)], ['left half / right half', `${pct(r.covL)} / ${pct(r.covR)}`], ['mean over splits', pct(mean(sc ? covB : covA))]] }
      };
      return cards[id] || idle();
    }

    /* ---------- Guess first ---------- */
    function guessQ() {
      if (st.part === 'A') {
        const two = st.ma !== st.mb && st.gq % 2 === 1;
        return two ? { id: 'ab', q: `After fitting on validation, which map will reach the lower ECE on the test set?`, opts: [['A', `A: ${A.METHODS[st.ma].toLowerCase()}`, 'blue'], ['B', `B: ${A.METHODS[st.mb].toLowerCase()}`, 'purple']] }
          : { id: 'T', q: 'Will the fitted temperature be above or below 1?', opts: [['above', 'Above 1 (soften)', 'blue'], ['below', 'Below 1 (sharpen)', 'orange']] };
      }
      return { id: 'cov', q: `Over ${GUESS_SPLITS} random splits with n = ${st.nc} and α = ${st.al.toFixed(2)}, what share of the splits will cover fewer than ${Math.round(100 * (1 - st.al))}% of their test points (${showA() ? 'same width' : 'scaled width'})?`,
        opts: [['none', 'Almost none (under 15%)', 'green'], ['quarter', 'About a quarter', 'teal'], ['half', 'About half', 'gold'], ['most', 'Most of them', 'rose']] };
    }
    const guessDone = () => (st.part === 'A' ? allDone() : covA.length >= GUESS_SPLITS);
    function truthAnswer(g) {
      if (g.id === 'T') return 1 / fits.T.beta > 1 ? 'above' : 'below';
      if (g.id === 'ab') { const E = evalA(); return E.A.m.ece <= E.B.m.ece ? 'A' : 'B'; }
      return A.bucket(A.shareBelow(showA() ? covA : covB, 1 - st.al));
    }
    function paintGuess() {
      if (!diag || st.mx !== 'guess') return;
      if (st.part === 'A' && !fits) return;
      const g = st.guess != null && st.gObj ? st.gObj : guessQ(), done = guessDone(), sc = st.score[st.part];
      let verdict = '';
      if (st.guess != null && done) {
        const ans = truthAnswer(g), ok = ans === st.guess, name = g.opts.find(o => o[0] === ans)[1];
        const E = st.part === 'A' ? evalA() : null;
        verdict = `<b class="${ok ? 'ok' : 'no'}">${ok ? 'Right.' : 'Not this time.'}</b> The answer: ${esc(name)}. `
          + (g.id === 'T' ? `T = ${F(1 / fits.T.beta, 3)}.` : g.id === 'ab' ? `Test ECE: A ${F(E.A.m.ece, 3)}, B ${F(E.B.m.ece, 3)}.` : `${pct(A.shareBelow(showA() ? covA : covB, 1 - st.al))} of the splits fell short, yet the mean coverage is ${pct(mean(showA() ? covA : covB))}.`)
          + ' Change a setting, then guess again.';
      } else if (st.guess != null) verdict = st.part === 'A' ? 'Fitting…' : 'Repeating splits…';
      else verdict = st.part === 'A' ? 'Pick a classifier and the maps, then an answer. Fitting starts when you do.' : 'Set α and n, then pick an answer. The splits start when you do.';
      diag.innerHTML = `<div class="cb-guess">${PG.guessCard({ question: esc(g.q), options: g.opts, score: sc })}<p class="cb-verdict" aria-live="polite">${verdict}</p></div>`;
      diag.querySelectorAll('[data-guess]').forEach(btn => {
        if (st.guess != null) { btn.disabled = true; if (btn.dataset.guess === st.guess) btn.setAttribute('aria-pressed', 'true'); }
        btn.onclick = () => {
          if (st.guess != null) return;
          st.guess = btn.dataset.guess; st.gObj = g; st.scored = false;
          if (st.part === 'A') { resetFits(); refreshA(); } else { runB.stop(); split = 0; covA = []; covB = []; runSplit(); refreshB(); }
          paintGuess(); playT = setTimeout(() => (st.part === 'A' ? runA.play() : runB.play()), 50);
        };
      });
    }
    function guessNudge() { if (diag) { const v = diag.querySelector('.cb-verdict'); if (v) v.innerHTML = '<b class="no">Guess first:</b> pick an answer above, and the lab starts.'; } }
    function reveal() {
      if (st.mx !== 'guess' || st.guess == null) return;   // a nudge to guess first stays on screen
      if (!guessDone() || st.scored) { paintGuess(); return; }
      st.scored = true;
      const sc = st.score[st.part]; sc[1]++; if (truthAnswer(st.gObj) === st.guess) sc[0]++;
      st.gq++;                                             // the next round asks the other question (Part A)
      paintGuess();
    }
    // a new round: nothing fitted or repeated yet, so the picture does not give the answer away
    function guessReset() { if (st.mx === 'guess' && st.guess != null) { runA.stop(); runB.stop(); clearTimeout(playT); st.guess = null; if (st.part === 'A' && fits) { resetFits(); EA = null; } paintGuess(); } }

    /* ---------- Your data ---------- */
    const SAMPLES_A = [
      { id: 'sprob', name: 'Spam filter (made up)', file: 'data:text/csv;charset=utf-8,' + encodeURIComponent(A.csvA('prob')), about: '600 emails: spam (0 or 1) and the filter’s predicted probability', cite: 'Simulated for this lab: an overconfident filter whose true chance is σ(s / 2.2).', spec: { label: 0, x: 1 } },
      { id: 'ssvm', name: 'Defect detector scores (made up)', file: 'data:text/csv;charset=utf-8,' + encodeURIComponent(A.csvA('svm')), about: '600 parts: defect (0 or 1) and a support vector machine (SVM) margin, a score, not a probability', cite: 'Simulated for this lab: a biased, overconfident score. Platt scaling was invented for exactly this (Platt, 1999).', spec: { label: 0, x: 1 } }
    ];
    const SAMPLES_B = [
      { id: 'sxy', name: 'Section 8.3’s process (400 rows)', file: 'data:text/csv;charset=utf-8,' + encodeURIComponent(A.csvB('xy')), about: 'x and y, noise growing with x; the lab trains its own model on 40% of the rows', cite: 'Simulated: y = 3 + 2 sin(0.6x) + 0.3x + noise with standard deviation 0.15 + 0.12x, as in section 8.3.', spec: { label: 1, x: 0 } },
      { id: 'spred', name: 'Power forecasts (made up)', file: 'data:text/csv;charset=utf-8,' + encodeURIComponent(A.csvB('pred')), about: '300 measured and predicted outputs in kilowatts; the predictions are used as they are', cite: 'Simulated for this lab from section 8.3’s process, scaled to kilowatts.', spec: { label: 0, x: 1 }, asPred: true }
    ];
    const rnd12 = v => +(+v).toPrecision(12);
    function tableCols(meta, built) {
      const b = built || PGA.data.build(PGA.data.parse(meta.text), Object.assign({ maxRows: 5000, seed: 1 }, meta.spec, { kind: 'target' }));
      if (b.error) return { error: b.error };
      const [ax, at] = b.axes;
      return { xs: b.X.map(p => rnd12(PGA.data.unscale(ax, p[0]))), ys: b.X.map(p => rnd12(PGA.data.unscale(at, p[1]))), names: [ax.name, at.name], notes: b.notes || [] };
    }
    function pickDataA(v) {
      if (v === 'own' && !(EXTA && !EXTA.meta.sample)) {
        const m = PG.data.recall('calibrate-a');
        if (m && m.text && useTableA(m)) return;
        selDA.set(st.dA, true); openDataA(); return;
      }
      const s = SAMPLES_A.find(x => x.id === v);
      if (s) { loadSample(s, useTableA, () => { st.dA = 'over'; buildA(); }); return; }
      if (v === 'own' && EXTA) { st.dA = 'own'; buildA(); save(); return; }
      st.dA = v; buildA(); save();
    }
    function loadSample(s, use, fail) { PG.data.sample(s).then(text => { if (!dead) use({ name: s.name, text, spec: s.spec, sample: s.id, cite: s.cite, asPred: s.asPred }); }, () => { if (st.part === 'A') extMsgA = 'The sample could not be loaded.'; else extMsgB = 'The sample could not be loaded.'; fail(); }); }
    function useTableA(meta, built) {
      const t = tableCols(meta, built);
      if (t.error) { extMsgA = t.error; paintSrcA(); return false; }
      let prep = A.prepareA(t.ys, t.xs);
      if (prep.error) {   // the two columns the other way round? (the dialog's first guess puts the last number column as the label)
        const sw = A.prepareA(t.xs, t.ys);
        if (!sw.error) { prep = sw; prep.notes.unshift(`“${t.names[0]}” holds the 0/1 labels, so it was used as the label and “${t.names[1]}” as the probability.`); t.names = [t.names[1], t.names[0]]; }
      }
      if (prep.error) { extMsgA = prep.error; st.dA = KINDS.includes(st.dA) ? st.dA : 'over'; EXTA = null; buildA(); save(); return true; }
      prep.notes = t.notes.concat(prep.notes);
      EXTA = { meta, prep, split: A.splitA(prep, 3), names: t.names };
      st.dA = meta.sample || 'own'; insp.pin(null); buildA(); save();
      return true;
    }
    function openDataA(file) {
      PG.data.open({
        host: body, kind: 'target', file, labels: { target: 'True label (0 or 1)', x: 'Predicted probability (or score)' },
        title: 'Part A needs a column with the true label (0 or 1) and a column with the predicted probability of class 1 (or a raw score).',
        samples: SAMPLES_A, maxRows: 5000,
        current: EXTA && !file ? Object.assign({ remembered: !EXTA.meta.sample && !!PG.data.recall('calibrate-a') }, EXTA.meta) : null,
        onUse: (b, meta) => {
          if (!meta.sample) { if (meta.remembered) { if (!PG.data.remember('calibrate-a', meta)) extMsgA = 'This browser would not store the table; it stays until you leave the page.'; } else PG.data.forget('calibrate-a'); }
          const s = SAMPLES_A.find(x => x.id === meta.sample); if (s) meta.cite = s.cite;
          useTableA(meta, b);
        }
      });
    }
    function pickDataB(v) {
      if (v === 'own' && !(EXTB && !EXTB.meta.sample)) {
        const m = PG.data.recall('calibrate-b');
        if (m && m.text && useTableB(m)) return;
        selDB.set(st.dB, true); openDataB(); return;
      }
      const s = SAMPLES_B.find(x => x.id === v);
      if (s) { loadSample(s, useTableB, () => { st.dB = 'sec'; syncB(); resetSplits(); }); return; }
      if (v === 'own' && EXTB) { st.dB = 'own'; syncB(); resetSplits(); return; }
      st.dB = 'sec'; syncB(); resetSplits();
    }
    function useTableB(meta, built, raw) {
      const t = raw || tableCols(meta, built);
      if (t.error) { extMsgB = t.error; paintSrcB(); return false; }
      // a sample says what its second column is; your table: the switch, or on first load a guess from the column's name
      const asPred = meta.sample ? !!meta.asPred : raw ? st.bm === 'pred' : /pred|hat|forecast|fitted|estimate/i.test(t.names[0]);
      const prep = A.prepareB(t.xs, t.ys, asPred, 5);
      if (prep.error) { extMsgB = prep.error; st.dB = 'sec'; EXTB = null; syncB(); resetSplits(); return true; }
      prep.notes = t.notes.concat(prep.notes);
      EXTB = { meta, prep, names: t.names, raw: t };
      st.nc = Math.min(st.nc, Math.max(5, Math.floor(prep.pool.X.length / 2)));   // leave about half the rows for testing
      st.dB = meta.sample || 'own'; segBm.set(asPred ? 'pred' : 'x', true); st.bm = asPred ? 'pred' : 'x';
      insp.pin(null); syncB(); resetSplits();
      return true;
    }
    function openDataB(file) {
      PG.data.open({
        host: body, kind: 'target', file, labels: { target: 'Measured value y', x: 'Input x, or the model’s prediction ŷ' },
        title: 'Part B needs a column with the measured value y and a column with either an input x (the lab trains a model) or a model’s prediction ŷ.',
        samples: SAMPLES_B, maxRows: 5000,
        current: EXTB && !file ? Object.assign({ remembered: !EXTB.meta.sample && !!PG.data.recall('calibrate-b') }, EXTB.meta) : null,
        onUse: (b, meta) => {
          if (!meta.sample) { if (meta.remembered) { if (!PG.data.remember('calibrate-b', meta)) extMsgB = 'This browser would not store the table; it stays until you leave the page.'; } else PG.data.forget('calibrate-b'); }
          const s = SAMPLES_B.find(x => x.id === meta.sample); if (s) { meta.cite = s.cite; meta.asPred = s.asPred; }
          useTableB(meta, b);
        }
      });
    }
    function exportA() {
      const E = evalA(), rows = TA.y.map((y, i) => [y, E.R.p[i], E.A.p[i], E.B.p[i]].map(v => +(+v).toPrecision(6)));
      PG.data.download('calibration-test-set.csv', PGA.data.toCSV(['label', 'raw_prob', 'A_' + st.ma, 'B_' + st.mb], rows));
    }
    function exportB() {
      const m = RB.model, rows = RB.A.pts.map((p, i) => { const yh = m.mu(p.x), r = [p.x, p.y, yh, yh - RB.A.q, yh + RB.A.q]; if (RB.B) { const h = RB.B.q * m.sig(p.x); r.push(yh - h, yh + h); } return r.map(v => (isFinite(v) ? +v.toPrecision(6) : v > 0 ? 'inf' : '-inf')); });
      PG.data.download('conformal-split.csv', PGA.data.toCSV(['x', 'y', 'y_hat', 'A_lower', 'A_upper'].concat(RB.B ? ['B_lower', 'B_upper'] : []), rows));
    }
    const offDrop = HAS_DATA ? PG.data.dropTarget(L.stage, f => (st.part === 'A' ? openDataA(f) : openDataB(f))) : () => {};

    /* ---------- link ---------- */
    function save() {
      api.save({ p: st.part === 'B' ? 'B' : null, mx: st.mx === 'classic' ? null : st.mx,
        d: st.dA === 'over' ? null : st.dA, nv: st.nv === 500 ? null : st.nv, M: st.M === 10 ? null : st.M, bn: st.bn === 'width' ? null : st.bn,
        ma: st.ma === 'temp' ? null : st.ma, mb: st.mb === 'iso' ? null : st.mb, raw: st.raw ? null : 0, tru: st.tru ? null : 0,
        dB: st.dB === 'sec' ? null : st.dB, al: st.al === 0.1 ? null : st.al, nc: st.nc === 100 ? null : st.nc, sc: st.sc === 'both' ? null : st.sc,
        bm: st.bm === 'x' ? null : st.bm, cal: st.showCal ? 1 : null });
    }

    /* ---------- start ---------- */
    syncPart(); buildStage();
    const wantA = st.dA, wantB = st.dB;
    if (wantA === 'own' || SAMPLES_A.some(s => s.id === wantA)) st.dA = 'over';
    if (wantB !== 'sec') st.dB = 'sec';
    buildA(); syncB(); resetSplits();
    if (wantA === 'own') { const m = HAS_DATA && PG.data.recall('calibrate-a'); if (!(m && m.text && useTableA(m))) { extMsgA = 'Your own table is not part of the link and was not remembered in this browser, so the lab opened a made-up classifier.'; paintSrcA(); } }
    else if (SAMPLES_A.some(s => s.id === wantA)) pickDataA(wantA);
    if (wantB === 'own') { const m = HAS_DATA && PG.data.recall('calibrate-b'); if (!(m && m.text && useTableB(m))) { extMsgB = 'Your own table is not part of the link and was not remembered in this browser, so the lab opened section 8.3’s model.'; paintSrcB(); } }
    else if (SAMPLES_B.some(s => s.id === wantB)) pickDataB(wantB);
    if (st.part === 'A') refreshA(); else refreshB();
    paintDiag();
    const offR = PG.onResize(L.stage, () => drawAll());
    const offT = PG.onTheme(() => drawAll());

    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Part A, calibration.</b> Pick a classifier. The reliability diagram bins the test examples by their probability and compares each bin’s mean probability with how often class 1 really happened: blue bars are map A, the rose and gold boxes are the gaps. Press <i>Fit</i> to fit temperature scaling, Platt scaling and isotonic regression on the validation set, step by step, and compare two of them as A and B. The tiles and the table give the expected calibration error (ECE), the Brier score and the log loss on the test set.</li>
<li><b>Temperature.</b> Slide T by hand and watch the log-loss curve, or press <i>Fit T on validation</i>: Newton steps on 1/T, drawn on the curve.</li>
<li><b>Part B, split conformal prediction.</b> Choose the miss rate α, the number of calibration points n and the score: <i>same width</i> |y − ŷ| or <i>scaled</i> |y − ŷ| / σ̂(x). The staircase shows the sorted scores and the threshold q̂, the k-th smallest with k = ⌈(n + 1)(1 − α)⌉. <i>Repeat</i> draws new splits and builds the coverage histogram.</li>
<li><b>Inspect.</b> Hover or click anything: a bin, a place on the maps, the log-loss curve, a test point, the staircase, the histogram. The Inspector shows the formula with the current numbers.</li>
${HAS_DATA ? '<li><b>Your data.</b> Part A: a comma-separated values (CSV) table with a 0/1 label and a predicted probability (or a raw score such as a margin); half fits the maps, half tests them. Part B: a measured y and an input x (the lab trains a small polynomial on 40% of the rows) or a model’s prediction ŷ. The table is read in your browser and never uploaded.</li>' : ''}</ul>
<h2>Things to try</h2>
<ul><li>Overconfident network: fit, and read T. Then switch to the underconfident model and guess T before you fit.</li>
<li>Overconfident and biased: temperature cannot fix it, Platt can. Not a sigmoid shape: only isotonic follows it.</li>
<li>Isotonic with 50 validation examples: a jumpy staircase, and a log loss worse than raw. Then 2,000.</li>
<li>Set the bins to 25 with equal width, then equal count: the ECE changes though the model did not.</li>
<li>Part B, n = 10 and α = 0.05: the band is infinite. Why? Then n = 20.</li>
<li>Part B, Repeat with the same width: the mean coverage lands on k/(n + 1), but about half the splits fall short of 90%, and the misses pile up on the right.</li></ul>
<p>The conformal model, its data and the threshold come from section 8.3 (the same code as its playground).</p>`);

    return { destroy() { dead = true; stopAll(); offR(); offT(); offDrop(); offs.forEach(f => f()); insp.destroy(); modeBar.destroy(); } };
  });
})();
