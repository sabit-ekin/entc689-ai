/* Attention lab (#play-attention): a tiny transformer trained live in the browser on toy sequence tasks.
   Top: the input sequence (click a token to edit it) and the prediction at every position.
   Middle: the attention of every head in every block, as heat maps or as token-to-token lines.
   Bottom: the loss and accuracy curves. The Inspector explains any attention cell (query, key, scaled score,
   softmax row, weighted values), any token (embedding, position, residual stream), any prediction, any head (the
   pattern it learned) and the building blocks. Every number comes from attention-algo.js (forward cache). */
(function () {
  'use strict';
  const A = window.PGA.attention, TX = PG.tex, F = PG.fmt, esc = PG.esc, R = String.raw;
  const MAXSTEP = 4000, REC = 10, NPAT = 60;
  const headCol = (C, h) => [C.blue, C.orange, C.teal, C.purple][h % 4];
  const n3 = (x, d) => TX.n(x, d == null ? 3 : d);
  const norm = v => Math.sqrt(v.reduce((s, t) => s + t * t, 0));
  const pct = p => (100 * p).toFixed(p > 0.995 && p < 1 ? 1 : 0) + '%';
  const CONCEPTS = [['attention', 'Attention'], ['multihead', 'Multi-head'], ['layernorm', 'Layer norm'], ['residual', 'Residual stream'], ['position', 'Positions'], ['scaling', 'Why √d_k']];
  // the explain modes (tab bar above the lab); Classic is the lab as it was
  const MIXES = [
    ['classic', 'Classic', 'The lab as it was: train the model, watch every head, inspect any cell.'],
    ['detective', 'Detective', 'Follow one query through one head: a block diagram of scaled dot-product attention with the real numbers, and the check that the output adds up. Click any box for its math.'],
    ['story', 'Storyteller', 'Replay scaled dot-product attention for one query, one stage at a time, with the head\'s attention map in sync. Each stage\'s math opens in the Inspector.'],
    ['showdown', 'Showdown', 'The same trained model and the same input under two settings (B is inference only): without the √d_k scaling, with the mask flipped, at another softmax temperature, or another head. Where do the rows differ, and does the answer change?'],
    ['guess', 'Guess first', 'Pick the key you think the query attends to most, then see the answer and keep score. Train the model first: an untrained head spreads its attention almost evenly.']
  ];
  // the stages of the Storyteller replay; every diagram box belongs to one of them
  const STAGES = [['in', 'The inputs, layer-normed'], ['q', 'The query'], ['k', 'The keys and values'], ['s', 'Dot products, scaled'], ['m', 'The mask'], ['a', 'Softmax: the weights'], ['c', 'Weighted values'], ['o', 'The sum: the head\'s output'], ['wo', 'All heads, W_O and the residual']];
  const HCN = ['blue', 'orange', 'teal', 'purple'];
  const sub = j => String(j).replace(/\d/g, c => '₀₁₂₃₄₅₆₇₈₉'[c]);
  const RIVALS = [['noscale', 'No √d_k', 'B: the same weights, scores not divided by √d_k'], ['mask', 'Flip the mask', 'B: causal mask added, or removed if the model was trained with one'], ['temp', 'Temperature', 'B: every score also divided by a temperature τ'], ['head', 'Other head', 'B: another head of the same model']];

  PG.register('attention', function (body, api) {
    const P = api.params || {};
    const pick = (v, list, def) => (list.includes(v) ? v : def);
    const pickN = (v, list, def) => { const k = +v; return list.includes(k) ? k : def; };
    const task0 = pick(P.task, A.TASK_ORDER, 'reverse');
    const lr0 = +P.lr;
    const st = {
      task: task0, T: pickN(P.n, [5, 6, 7, 8], 6), L: pickN(P.L, [1, 2], 1), H: pickN(P.H, [1, 2, 4], 2), d: pickN(P.d, [16, 32], 32), mlp: pickN(P.mlp, [2, 4], 2),
      pos: pick(P.pos, ['learned', 'sin', 'none'], 'learned'),
      causal: P.mask === '1' ? true : P.mask === '0' ? false : A.TASKS[task0].causal,
      lr: isFinite(lr0) && lr0 >= 1e-4 && lr0 <= 0.033 ? lr0 : 3e-3,
      seed: Math.max(1, Math.min(9999, Math.floor(+P.seed) || 1)),
      view: pick(P.view, ['heat', 'lines'], 'heat'), noScale: P.ns === '1',
      // explain modes: the query position, block and head in focus, the Showdown rival, the replay step, the guess
      mix: pick(P.mx, MIXES.map(m => m[0]), 'classic'), qi: Math.max(0, Math.floor(+P.qi) || 0), fl: Math.max(0, Math.floor(+P.fl) || 0), fh: Math.max(0, Math.floor(+P.fh) || 0),
      rv: pick(P.rv, RIVALS.map(r => r[0]), 'noscale'), tau: (t => (isFinite(t) && t >= 0.25 && t <= 4 ? t : 3))(+P.tau),
      rev: -1, guess: null, gk: '', score: [0, 0]
    };
    const mixOn = () => st.mix !== 'classic';
    const ns = () => st.noScale && !mixOn();   // the "without √d_k" view option belongs to Classic; Showdown has its own
    let tr = null, x = [], editPos = -1, inSeed = 17, patCache = null, hidden = new Set(), oneH = 0;
    const cur = { f: null, f1: null };
    const hits = { seq: [], att: [], cur: [] };
    const tk = () => A.TASKS[st.task];

    /* ---------- input sequence ---------- */
    function validInput(v) { return Array.isArray(v) && v.length === st.T && v.every(t => Number.isInteger(t) && t >= 0 && t < tk().vin); }
    function newInput() { const r = PGM.rng(inSeed++ * 101 + 7); x = tk().gen(r, st.T).x; }
    if (typeof P.x === 'string') { const v = [...P.x].filter(ch => /\d/.test(ch)).map(Number); if (validInput(v)) x = v; }
    if (!validInput(x)) newInput();

    /* ---------- layout ---------- */
    const L = PG.layout(body);
    const grow = PG.grow(body, { stick: st.mix === 'classic' });   // no scrolling inside; in a mode the lab grows with the panel
    if (!document.getElementById('at-style')) {
      const s = document.createElement('style'); s.id = 'at-style';
      s.textContent = '.pg-stage.at-stage{grid-template-rows:10.8em minmax(0,1fr) 8.4em}'
        + '.pg-stage.at-stage.at-mix{grid-template-rows:10.8em auto;align-content:start}.at-mix .pg-cv.at-att,.at-mix .pg-cv.at-cur,.pg-stage.at-stage:not(.at-mix) .pg-dpanel{display:none}'
        + '.at-bar2{display:flex;gap:.4em;align-items:center;flex-wrap:wrap;margin:.2em 0 .5em;font-size:.9em;color:var(--ink-2)}.at-bar2 .btn[data-act=play]{min-width:6.2em}.at-sep{border-top:1px solid var(--line);margin:.7em 0 .4em}'
        + '.at-why{font-size:.92em;line-height:1.45;margin:.2em 0 .5em}.at-mix .pg-verdict{min-height:2.9em}.at-cellt{font:600 9px var(--mono);fill:var(--ink);pointer-events:none}.at-cellt.inv{fill:var(--surface)}'
        + '.at-hit{cursor:pointer}.at-hit:hover rect{stroke:var(--ink)!important;stroke-width:1.4!important}.at-vtx{font:600 12px var(--ui);fill:var(--ink)}.at-q rect{stroke:var(--ink)}'
        + '.at-inp{display:flex;flex-direction:column;gap:.2em;font:600 .82em var(--ui)}.at-inp input{font:700 1.05em var(--mono);letter-spacing:.18em;padding:.3em .45em;border:1px solid var(--line);border-radius:6px;background:var(--surface);color:var(--ink);width:100%;box-sizing:border-box}'
        + '.at-bar{display:inline-block;height:.62em;background:var(--c);border-radius:2px;vertical-align:middle;margin-right:.35em}.at-hi{color:var(--c);font-weight:700}.at-cc .btn{padding:.38em .6em;font-size:.8em}'
        + '@media (max-width:760px){.pg-stage.at-stage{grid-template-rows:auto auto auto}.pg-stage.at-stage.at-mix{grid-template-rows:auto auto}.pg-stage.at-stage .pg-cv.at-seq{min-height:12.5em}.pg-stage.at-stage .pg-cv.at-att{min-height:96vw}.pg-stage.at-stage .pg-cv.at-cur{min-height:10em}}';
      document.head.appendChild(s);
    }
    L.stage.classList.add('at-stage');
    L.stage.classList.toggle('at-mix', mixOn());
    const cvSeq = PG.canvas(L.stage, { label: 'The input sequence and the prediction at each position. Click a token to inspect and edit it.', cls: 'at-seq' });
    const cvAtt = PG.canvas(L.stage, { label: 'Attention weights of every head in every block. Click a cell to see how it was computed; arrow keys move between cells, keys 1 to 4 pick the head.', cls: 'at-att' });
    const cvCur = PG.canvas(L.stage, { label: 'Loss and accuracy on the evaluation sequences during training. Arrow keys step through the recorded evaluations.', cls: 'at-cur' });
    // the explain panel of a mode (block diagram, attention map, showdown, guess); hidden in Classic
    const panel = PG.dpanel(L.stage, { onBox: id => boxClick(id), onHover: id => { if (!storyT) insp.hover(id && !id.startsWith('q:') ? { kind: 'box', id } : null); } });
    panel.addEventListener('click', e => {
      const a = e.target.closest('[data-act]'), g = e.target.closest('[data-guess]');
      if (g && panel.contains(g)) { makeGuess(+g.dataset.guess); return; }
      if (a && panel.contains(a)) { if (a.dataset.act === 'next') nextQuery(); else story(a.dataset.act); }
    });

    /* ---------- rail ---------- */
    let storyT = 0, lastMix = 0, mixT = 0, sdCache = null;
    const modeBar = PG.modes(body, MIXES, st.mix, v => setMix(v));
    const gFocus = PG.ui.group(L.rail, '', { lead: true });   // the query, block and head of the explain modes (rebuilt by buildFocus)
    gFocus.hidden = !mixOn();
    const gTask = PG.ui.group(L.rail, 'Task');
    PG.ui.select(gTask, { label: 'Toy task', value: st.task, options: A.TASK_ORDER.map(k => [k, A.TASKS[k].name]), onChange: v => { st.task = pick(v, A.TASK_ORDER, 'reverse'); st.causal = tk().causal; chkMask.set(st.causal, true); newInput(); rebuild(); } });
    const taskNote = PG.ui.note(gTask, '');
    PG.ui.slider(gTask, { label: 'Sequence length n', min: 5, max: 8, step: 1, value: st.T, onChange: v => { st.T = v; newInput(); rebuild(); } });

    const gModel = PG.ui.group(L.rail, 'Model');
    PG.ui.seg(gModel, { label: 'Blocks (layers)', value: String(st.L), options: [['1', '1'], ['2', '2']], onChange: v => { st.L = +v; rebuild(); } });
    PG.ui.seg(gModel, { label: 'Heads per block', value: String(st.H), options: [['1', '1'], ['2', '2'], ['4', '4']], onChange: v => { st.H = +v; hidden.clear(); rebuild(); } });
    PG.ui.seg(gModel, { label: 'Model width d<sub>model</sub>', value: String(st.d), options: [['16', '16'], ['32', '32']], onChange: v => { st.d = +v; rebuild(); } });
    PG.ui.seg(gModel, { label: 'Multilayer perceptron (MLP) width', value: String(st.mlp), options: [['2', '2 × d'], ['4', '4 × d']], onChange: v => { st.mlp = +v; rebuild(); } });
    PG.ui.seg(gModel, { label: 'Position information', value: st.pos, options: [['learned', 'Learned'], ['sin', 'Sinusoidal'], ['none', 'None']], onChange: v => { st.pos = v; rebuild(); } });
    const chkMask = PG.ui.check(gModel, { label: 'Causal mask (decoder-style)', value: st.causal, onChange: v => { st.causal = v; rebuild(); } });
    const modelNote = PG.ui.note(gModel, '');

    const gTrain = PG.ui.group(L.rail, 'Run · training', { run: true });
    let frameT0 = null;
    const runner = PG.runner(gTrain, {
      speeds: [['Slow', 0.25], ['Normal', 1], ['Fast', 3]], speed: 1, playLabel: 'Train', stepLabel: 'Step',
      // several steps per frame at most ~18 ms of training, so big models stay smooth on slow machines
      step: () => {
        if (tr.m.steps() >= MAXSTEP) return false;
        const now = performance.now();
        if (frameT0 === null) frameT0 = now; else if (now - frameT0 > 18) return true;
        tr.step(); if (tr.m.steps() % REC === 0) tr.record();
        return tr.m.steps() < MAXSTEP;
      },
      reset: () => rebuild(true),
      draw: () => { frameT0 = null; changed(); },
      toEnd: () => { const t0 = performance.now(); while (tr.m.steps() < MAXSTEP && performance.now() - t0 < 1200) { tr.step(); if (tr.m.steps() % REC === 0) tr.record(); } if (tr.hist[tr.hist.length - 1].s !== tr.m.steps()) tr.record(); },
      done: () => { if (tr.hist[tr.hist.length - 1].s !== tr.m.steps()) tr.record(); changed(true); },
      visible: () => cvSeq.visible()
    });
    PG.ui.slider(gTrain, { label: 'Learning rate (Adam)', min: -80, max: -30, step: 1, value: st.lr, map: v => +Math.pow(10, v / 20).toPrecision(2), unmap: v => Math.round(Math.log10(v) * 20), fmt: v => v.toPrecision(2), onInput: v => { st.lr = v; if (tr) tr.lr = v; save(); } });
    PG.ui.buttons(gTrain, [{ label: 'New random start', title: 'Initialize the weights from another seed', onClick: () => { st.seed = st.seed % 9999 + 1; rebuild(true); } }]);
    const met = PG.ui.metrics(gTrain, ['Step', 'Loss', 'Token accuracy', 'Sequence accuracy']);
    PG.ui.note(gTrain, 'Each step: Adam on 32 fresh random sequences. Loss and accuracy are measured on 100 fixed sequences the model never trains on.');

    const gView = PG.ui.group(L.rail, 'View');
    gView.hidden = mixOn();
    PG.ui.seg(gView, { label: 'Attention picture', value: st.view, options: [['heat', 'Heat maps'], ['lines', 'Lines']], onChange: v => { st.view = v; save(); draw(); } });
    PG.ui.check(gView, { label: 'Without the √d<sub>k</sub> scaling (inference only)', value: st.noScale, onChange: v => { st.noScale = v; patCache = null; save(); changed(true); } });
    const gCon = PG.ui.group(L.rail, 'Explain', { cls: 'at-cc' });
    PG.ui.buttons(gCon, CONCEPTS.map(([k, t]) => ({ label: t, onClick: () => insp.toggle({ kind: 'concept', id: k }) })));

    const gIn = PG.ui.group(L.rail, 'Input');
    const inBox = PG.el(gIn, 'div', 'at-inp'), inId = PG.id('at-in');
    inBox.innerHTML = `<label for="${inId}">Sequence (digits)</label><input id="${inId}" type="text" inputmode="numeric" autocomplete="off" spellcheck="false">`;
    const inEl = inBox.querySelector('input');
    inEl.addEventListener('input', () => {
      const v = [...inEl.value].filter(ch => /\d/.test(ch)).map(Number).filter(t => t < tk().vin);
      if (!v.length) return;
      x = x.map((t, i) => (i < v.length ? v[i] : t)); save(); changed(true, true);
    });
    inEl.addEventListener('blur', syncInput);
    PG.ui.buttons(gIn, [{ label: 'New random input', onClick: () => { newInput(); syncInput(); save(); changed(true); } }]);
    PG.ui.note(gIn, 'Or click a token in the strip above the heat maps, then type a digit or click one of the chips. Arrow keys move along the sequence.');
    function syncInput() { if (document.activeElement !== inEl) inEl.value = x.map(t => tk().inLabels[t]).join(''); inEl.maxLength = st.T; }

    /* ---------- model ---------- */
    function rebuild(keepInput) {
      runner.stop();
      if (!keepInput || !validInput(x)) { if (!validInput(x)) newInput(); }
      tr = A.Trainer({ task: st.task, T: st.T, d: st.d, H: st.H, L: st.L, mlp: st.mlp, pos: st.pos, causal: st.causal }, { seed: st.seed, lr: st.lr, batch: 32, nEval: 100 });
      patCache = null; shortCache = null; nsCache = null; sdCache = null; editPos = Math.min(editPos, st.T - 1);
      stopStory(); st.rev = -1; st.guess = null; clampFocus(); buildFocus();
      compute();
      if (insp) insp.pin(null);
      const t = tk(), c = tr.m.cfg;
      taskNote.innerHTML = `${esc(t.desc)} ${c.causal ? '<b>Causal mask on.</b>' : '<b>Bidirectional</b> (every position sees every other).'}`;
      modelNote.innerHTML = `${c.L} block${c.L > 1 ? 's' : ''} × ${c.H} head${c.H > 1 ? 's' : ''}, d<sub>k</sub> = ${c.dk} per head, MLP width ${c.F}: ${tr.m.nParams().toLocaleString()} trainable weights. Changing the model starts training again.`;
      syncInput(); save(); changed(true);
    }
    function save() {
      const m = mixOn();
      api.save({ task: st.task, n: st.T, L: st.L, H: st.H, d: st.d, mlp: st.mlp, pos: st.pos, mask: st.causal === tk().causal ? '' : st.causal ? '1' : '0', lr: st.lr, seed: st.seed === 1 ? '' : st.seed, view: st.view, ns: st.noScale ? '1' : '', x: x.join(''),
        mx: m ? st.mix : '', qi: m ? st.qi : '', fl: m && st.fl ? st.fl : '', fh: m && st.fh ? st.fh : '', rv: m && st.mix === 'showdown' ? st.rv : '', tau: m && st.mix === 'showdown' && st.rv === 'temp' ? st.tau : '' });
    }
    function compute() {
      cur.f = tr.m.forward(x, { noScale: ns() });
      cur.f1 = ns() ? tr.m.forward(x) : cur.f;
    }
    // short pattern names under each heat-map title, refreshed at the evaluation cadence
    const SHORT = { self: 'own position', mirror: 'mirrored position', prev: 'previous position', first: 'first position', back: 'looks back', same: 'same token', source: 'answer token' };
    let shortCache = null;
    function shortLabel(l, h) {
      const key = tr.hist[tr.hist.length - 1].s + (ns() ? 'u' : 's');
      if (!shortCache || shortCache.key !== key) shortCache = { key, p: A.headPatterns(tr.m, tr.evalSet.slice(0, 30), { noScale: ns() }) };
      const r = shortCache.p[l][h];
      return r.uniformity > 0.85 ? 'spread evenly' : r.bestScore >= 0.45 ? SHORT[r.best] : 'mixed';
    }
    let nsCache = null;
    // accuracy with and without the scaling, both at the current step
    function evalBoth() { const key = tr.m.steps(); if (!nsCache || nsCache.key !== key) nsCache = { key, acc: tr.m.evaluate(tr.evalSet).acc, accNS: tr.m.evaluate(tr.evalSet, { noScale: true }).acc }; return nsCache; }
    function patterns() {
      const key = tr.m.steps() + (ns() ? 'u' : 's');
      if (!patCache || patCache.key !== key) patCache = { key, p: A.headPatterns(tr.m, tr.evalSet.slice(0, NPAT), { noScale: ns() }) };
      return patCache.p;
    }
    // after any change of weights, input or view options: recompute, redraw, and (throttled while training) re-explain
    let lastRef = 0, refT = 0;
    function changed(force, fromInput) {
      compute();
      if (st.mix === 'guess') checkGuess();   // new weights or a new input: the open guess is a new question
      draw(); metrics();
      if (!fromInput) syncInput();
      const now = performance.now();
      if (runner.playing() && storyT) stopStory();
      // the explain panel: every change, but at most every 200 ms while training
      clearTimeout(mixT);
      if (mixOn()) {
        if (force || !runner.playing() || now - lastMix > 200) { lastMix = now; renderMix(); }
        else mixT = setTimeout(() => { lastMix = performance.now(); renderMix(); }, 220);
      }
      clearTimeout(refT);
      if (force || !runner.playing() || now - lastRef > 700) { lastRef = now; insp.refresh(); }
      else refT = setTimeout(() => { lastRef = performance.now(); insp.refresh(); }, 750);
    }
    function metrics() {
      const h = tr.hist[tr.hist.length - 1];
      met.set(String(tr.m.steps()), F(h.loss, 3), (100 * h.acc).toFixed(1) + '%', (100 * h.seqAcc).toFixed(0) + '%');
      runner.info(tr.m.steps() >= MAXSTEP ? `done (${MAXSTEP} steps)` : '');
    }

    /* ---------- drawing helpers ---------- */
    function chip(ctx, x0, y0, w, h, txt, C, o) {
      o = o || {};
      ctx.beginPath(); ctx.roundRect ? ctx.roundRect(x0, y0, w, h, 5) : ctx.rect(x0, y0, w, h);
      ctx.fillStyle = o.fill || PG.rgba(C.blue, 0.12); ctx.fill();
      ctx.strokeStyle = o.stroke || C.line; ctx.lineWidth = o.lw || 1; ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.setLineDash([]);
      PG.text(ctx, txt, x0 + w / 2, y0 + h / 2 + 0.5, { C, mono: true, bold: true, size: o.size || 15, align: 'center', color: o.color || C.ink });
    }
    // the first of several strings that fits in width w at this font size ('' if none does)
    function fitText(ctx, C, list, w, size, bold) { ctx.font = `${bold ? 700 : 600} ${size}px ${C.font}`; for (const t of list) if (ctx.measureText(t).width <= w) return t; return ''; }
    const inside = (p, r) => p.x >= r.x && p.x <= r.x + r.w && p.y >= r.y && p.y <= r.y + r.h;
    function segDist(p, s) { const [x1, y1, x2, y2] = s, dx = x2 - x1, dy = y2 - y1, L2 = dx * dx + dy * dy; let t = L2 ? ((p.x - x1) * dx + (p.y - y1) * dy) / L2 : 0; t = Math.max(0, Math.min(1, t)); return Math.hypot(p.x - x1 - t * dx, p.y - y1 - t * dy); }
    // which query / key / head the current selection points at (for linked highlighting)
    function focus() {
      const s = insp ? insp.active() : null, o = { qi: -1, kj: -1, l: -1, h: -1, cell: null, tok: -1, pred: -1, curve: -1 };
      if (mixOn()) {
        // a mode: the query column stays marked; a key box in the panel draws its arc (never while a guess is open)
        o.qi = o.pred = st.qi; o.l = st.fl; o.h = st.fh;
        const j = s && s.kind === 'box' && !guessing() && st.mix !== 'showdown' ? keyOf(s.id) : -1;
        if (j >= 0 && j < st.T) { o.cell = { l: st.fl, h: st.fh, i: st.qi, j }; o.kj = j; }
        return o;
      }
      if (!s) return o;
      if (s.kind === 'cell') { o.cell = s; o.qi = s.i; o.kj = s.j; o.l = s.l; o.h = s.h; }
      else if (s.kind === 'tok') { o.tok = s.i; o.qi = s.i; }
      else if (s.kind === 'pred') { o.pred = s.i; o.qi = s.i; }
      else if (s.kind === 'head') { o.l = s.l; o.h = s.h; }
      else if (s.kind === 'curve') o.curve = s.k;
      return o;
    }

    /* ---------- the sequence strip ---------- */
    function drawSeq(C) {
      const c = cvSeq; if (!c.visible()) return;
      const { ctx, w, h } = c.fit(), f = cur.f, n = st.T, t = tk(), inL = t.inLabels, outL = t.outLabels(st.T), y = t.target(x), fo = focus();
      hits.seq = [];
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
      const nar = w < 520, lw = nar ? 34 : 78, gx = lw + 6, colW = (w - gx - 6) / n, editing = editPos >= 0;
      const hIdx = 13, yIn = hIdx + 4, hIn = Math.max(22, Math.min(34, h * 0.21)), hPal = editing ? Math.max(18, Math.min(24, h * 0.15)) : 0, hTgt = 15;
      const yPred = yIn + hIn + 6, hPred = Math.max(24, h - yPred - hTgt - hPal - (editing ? 10 : 4)), yTgt = yPred + hPred + 1, yPal = yTgt + hTgt + 5;
      const lab = (s, yy) => PG.text(ctx, s, 4, yy, { C, size: nar ? 10.5 : 11.5, color: C.ink2 });
      lab(nar ? 'pos' : 'position', hIdx / 2 + 2); lab(nar ? 'in' : 'input', yIn + hIn / 2); lab(nar ? 'pred' : 'prediction', yPred + 10); lab(nar ? 'tgt' : 'target', yTgt + hTgt / 2);
      let right = 0, scored = 0;
      for (let i = 0; i < n; i++) {
        const x0 = gx + i * colW, cx = x0 + colW / 2, p = f.probs[i], k = PGM.argmax(p), sc = y[i] >= 0, ok = sc && k === y[i];
        if (sc) { scored++; if (ok) right++; }
        const colHi = fo.pred === i || fo.tok === i;
        if (colHi) { ctx.fillStyle = PG.rgba(C.purple, 0.08); ctx.fillRect(x0 + 1, 0, colW - 2, h); }
        PG.text(ctx, String(i), cx, hIdx / 2 + 2, { C, size: 10.5, align: 'center', color: C.ink2 });
        // input chip
        let stroke = C.line, lwid = 1, dash = [];
        if (fo.cell && fo.cell.i === i) { stroke = headCol(C, fo.cell.h); lwid = 2.6; }
        else if (fo.cell && fo.cell.j === i) { stroke = headCol(C, fo.cell.h); lwid = 2.2; dash = [4, 3]; }
        if (i === editPos) { stroke = C.blue; lwid = 3; dash = []; }
        else if (fo.tok === i) { stroke = C.ink; lwid = 2.2; }
        const r = { x: x0 + 3, y: yIn, w: colW - 6, h: hIn };
        chip(ctx, r.x, r.y, r.w, r.h, inL[x[i]], C, { stroke, lw: lwid, dash });
        hits.seq.push(Object.assign({ sel: { kind: 'tok', id: 't' + i, i }, edit: i }, r));
        // prediction: label, probability and a bar per output class
        const col = !sc ? C.ink2 : ok ? C.green : C.rose;
        PG.text(ctx, outL[k], cx - 2, yPred + 9, { C, mono: true, bold: true, size: 14, align: 'right', color: col });
        PG.text(ctx, pct(p[k]), cx + 2, yPred + 9, { C, size: 10.5, color: C.ink2 });
        const bx = x0 + 5, bw = (colW - 10) / p.length, by = yPred + 20, bh = hPred - 22;
        ctx.fillStyle = C.sunk; ctx.fillRect(bx, by, colW - 10, bh);
        p.forEach((q, cc) => {
          const hh = Math.max(q > 0.004 ? 1 : 0, bh * q);
          ctx.fillStyle = cc === k ? col : PG.rgba(C.ink2, 0.45); ctx.fillRect(bx + cc * bw + 0.5, by + bh - hh, Math.max(1, bw - 1), hh);
          if (cc === y[i]) { ctx.strokeStyle = C.ink; ctx.lineWidth = 1; ctx.strokeRect(bx + cc * bw + 0.5, by, Math.max(1, bw - 1), bh); }
        });
        hits.seq.push({ x: x0 + 2, y: yPred, w: colW - 4, h: hPred, sel: { kind: 'pred', id: 'p' + i, i } });
        PG.text(ctx, sc ? outL[y[i]] : '–', cx, yTgt + hTgt / 2, { C, mono: true, bold: true, size: 12, align: 'center', color: sc ? (ok ? C.green : C.rose) : C.ink2 });
      }
      if (scored) PG.text(ctx, nar ? `${right}/${scored}` : `${right} of ${scored} right`, nar ? 4 : 6, yPred + 27, { C, size: 10.5, bold: true, color: right === scored ? C.green : C.ink2 });
      // the selected cell as an arc from key j to query i (information flows from j into i)
      if (fo.cell && fo.cell.j !== fo.cell.i && !(cur.f.causal && fo.cell.j > fo.cell.i)) {
        const a = cur.f.layers[fo.cell.l].att[fo.cell.h][fo.cell.i * n + fo.cell.j];
        const xj = gx + (fo.cell.j + 0.5) * colW, xi = gx + (fo.cell.i + 0.5) * colW, top = yIn - 1, hgt = Math.min(12, 4 + Math.abs(xi - xj) * 0.12);
        ctx.beginPath(); ctx.moveTo(xj, top); ctx.bezierCurveTo(xj, top - hgt, xi, top - hgt, xi, top);
        ctx.strokeStyle = PG.rgba(headCol(C, fo.cell.h), 0.35 + 0.65 * a); ctx.lineWidth = 1.5 + 2.5 * a; ctx.stroke();
      }
      // the vocabulary chips for editing
      if (editing) {
        lab(`set position ${editPos}:`, yPal + hPal / 2);
        const cw = Math.min(40, (w - gx - 6) / t.vin);
        for (let v = 0; v < t.vin; v++) {
          const r = { x: gx + v * cw + 2, y: yPal, w: cw - 4, h: hPal };
          chip(ctx, r.x, r.y, r.w, r.h, inL[v], C, { size: 12, fill: v === x[editPos] ? C.blue : PG.rgba(C.slate, 0.12), color: v === x[editPos] ? C.surface : C.ink });
          hits.seq.push(Object.assign({ pal: v }, r));
        }
      }
    }

    /* ---------- attention: heat maps ---------- */
    function hatch(ctx, x0, y0, w, h, C) {
      ctx.save(); ctx.beginPath(); ctx.rect(x0, y0, w, h); ctx.clip();
      ctx.fillStyle = C.sunk; ctx.fillRect(x0, y0, w, h);
      ctx.strokeStyle = PG.rgba(C.ink2, 0.25); ctx.lineWidth = 1;
      for (let s = -h; s < w; s += 5) { ctx.beginPath(); ctx.moveTo(x0 + s, y0 + h); ctx.lineTo(x0 + s + h, y0); ctx.stroke(); }
      ctx.restore();
    }
    function drawHeat(ctx, w, h, C, fo) {
      const f = cur.f, n = st.T, Lr = st.L, Hc = st.H, inL = tk().inLabels, foot = h > 260 ? 16 : 0;
      // narrow screens: one head at a time (tabs on top), so the query and key labels stay readable
      const one = Hc > 1 && (w - 8) / Hc - 30 < n * 11;
      if (fo.h >= 0) oneH = Math.min(fo.h, Hc - 1); if (oneH >= Hc) oneH = 0;
      const heads = one ? [oneH] : [...Array(Hc).keys()], top = (ns() ? 18 : 2) + (one ? 26 : 0);
      if (one) {
        let lx = 6; const tw = Math.min(64, (w - 12) / Hc - 4);
        for (let hh = 0; hh < Hc; hh++) {
          const on = hh === oneH, r = { x: lx, y: top - 24, w: tw, h: 19 }, col = headCol(C, hh);
          ctx.fillStyle = on ? PG.rgba(col, 0.18) : C.sunk; ctx.fillRect(r.x, r.y, r.w, r.h);
          ctx.strokeStyle = on ? col : C.line; ctx.lineWidth = on ? 2 : 1; ctx.strokeRect(r.x, r.y, r.w, r.h);
          PG.text(ctx, tw > 50 ? `head ${hh + 1}` : `h${hh + 1}`, r.x + r.w / 2, r.y + r.h / 2 + 0.5, { C, size: 11, bold: true, align: 'center', color: on ? col : C.ink2 });
          const l0 = fo.l >= 0 ? fo.l : 0;
          hits.att.push(Object.assign({ sel: { kind: 'head', id: `${l0}.${hh}`, l: l0, h: hh } }, r)); lx += tw + 4;
        }
      }
      const pw = (w - 8) / heads.length, ph = (h - top - foot - 4) / Lr;
      const cs = Math.max(6, Math.floor(Math.min((pw - 30) / n, (ph - 36) / n)));
      for (let l = 0; l < Lr; l++) heads.forEach((hh, ci) => {
        const col = headCol(C, hh), A_ = f.layers[l].att[hh];
        const mw = 16 + n * cs, ox = 4 + ci * pw + (pw - mw) / 2 + 16, oy = top + l * ph + (ph - (n * cs + 32)) / 2 + 30;
        const title = fitText(ctx, C, [`Block ${l + 1} · head ${hh + 1}`, `B${l + 1} · h${hh + 1}`, `h${hh + 1}`], mw, 12, true);
        const isHead = fo.l === l && fo.h === hh && !fo.cell;
        PG.text(ctx, title, ox - 16, oy - 22, { C, size: 12, bold: true, color: col });
        if (tr.m.steps() > 0) { ctx.font = `700 12px ${C.font}`; const tw = ctx.measureText(title).width, sl = fitText(ctx, C, [shortLabel(l, hh)], mw - tw - 6, 10.5); if (sl) PG.text(ctx, sl, ox - 16 + tw + 6, oy - 22, { C, size: 10.5, color: C.ink2 }); }
        hits.att.push({ x: ox - 16, y: oy - 30, w: mw, h: 15, sel: { kind: 'head', id: `${l}.${hh}`, l, h: hh } });
        for (let j = 0; j < n; j++) PG.text(ctx, inL[x[j]], ox + (j + 0.5) * cs, oy - 7, { C, mono: true, size: Math.min(11, cs * 0.7), align: 'center', color: fo.kj === j && fo.l === l && fo.h === hh ? col : C.ink2 });
        for (let i = 0; i < n; i++) {
          PG.text(ctx, inL[x[i]], ox - 8, oy + (i + 0.5) * cs, { C, mono: true, size: Math.min(11, cs * 0.7), align: 'center', color: fo.qi === i ? C.ink : C.ink2 });
          for (let j = 0; j < n; j++) {
            const a = A_[i * n + j], cx = ox + j * cs, cy = oy + i * cs;
            if (f.causal && j > i) hatch(ctx, cx, cy, cs, cs, C);
            else { ctx.fillStyle = PG.mix(C.surface, col, Math.pow(a, 0.75)); ctx.fillRect(cx, cy, cs, cs); }
            if (cs >= 24 && !(f.causal && j > i)) PG.text(ctx, String(Math.round(100 * a)), cx + cs / 2, cy + cs / 2 + 0.5, { C, size: Math.min(11, cs * 0.4), align: 'center', color: a > 0.5 ? C.surface : C.ink2 });
            hits.att.push({ x: cx, y: cy, w: cs, h: cs, sel: { kind: 'cell', id: `${l}.${hh}.${i}.${j}`, l, h: hh, i, j } });
          }
        }
        ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(ox, oy, n * cs, n * cs);
        // linked highlights
        ctx.save();
        if (fo.tok >= 0) { ctx.strokeStyle = PG.rgba(C.ink, 0.6); ctx.lineWidth = 1.4; ctx.setLineDash([3, 2]); ctx.strokeRect(ox, oy + fo.tok * cs, n * cs, cs); ctx.strokeRect(ox + fo.tok * cs, oy, cs, n * cs); }
        if (fo.pred >= 0 && l === Lr - 1) { ctx.strokeStyle = C.ink; ctx.lineWidth = 1.6; ctx.setLineDash([3, 2]); ctx.strokeRect(ox, oy + fo.pred * cs, n * cs, cs); }
        if (fo.cell && fo.cell.l === l && fo.cell.h === hh) {
          ctx.setLineDash([3, 2]); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.2; ctx.strokeRect(ox, oy + fo.cell.i * cs, n * cs, cs);
          ctx.setLineDash([]); ctx.lineWidth = 2.6; ctx.strokeRect(ox + fo.cell.j * cs - 1, oy + fo.cell.i * cs - 1, cs + 2, cs + 2);
        }
        if (isHead) { ctx.setLineDash([]); ctx.strokeStyle = col; ctx.lineWidth = 3; ctx.strokeRect(ox - 2, oy - 2, n * cs + 4, n * cs + 4); }
        ctx.restore();
      });
      if (foot) PG.text(ctx, fitText(ctx, C, ['Each row is one query: its softmax over the keys (columns). Darker = more attention.' + (st.causal ? ' Hatched: masked.' : ''), 'Row = query, column = key. Darker = more attention.' + (st.causal ? ' Hatched: masked.' : ''), 'Rows: queries. Columns: keys.'], w - 12, 11), w / 2, h - 9, { C, size: 11, align: 'center', color: C.ink2 });
    }

    /* ---------- attention: BertViz-style lines ---------- */
    function drawLines(ctx, w, h, C, fo) {
      const f = cur.f, n = st.T, Lr = st.L, Hc = st.H, inL = tk().inLabels, top0 = ns() ? 18 : 2;
      // head legend (click to hide or show a head)
      let lx = 8;
      PG.text(ctx, 'heads:', lx, top0 + 10, { C, size: 11.5, color: C.ink2 }); lx += 44;
      for (let hh = 0; hh < Hc; hh++) {
        const off = hidden.has(hh), r = { x: lx, y: top0 + 2, w: 58, h: 17 };
        ctx.fillStyle = off ? C.sunk : PG.rgba(headCol(C, hh), 0.18); ctx.fillRect(r.x, r.y, r.w, r.h);
        ctx.strokeStyle = off ? C.line : headCol(C, hh); ctx.lineWidth = 1.5; ctx.strokeRect(r.x, r.y, r.w, r.h);
        PG.text(ctx, `head ${hh + 1}`, r.x + r.w / 2, r.y + r.h / 2 + 0.5, { C, size: 11, bold: true, align: 'center', color: off ? C.ink2 : headCol(C, hh) });
        hits.att.push(Object.assign({ toggle: hh }, r)); lx += 64;
      }
      const top = top0 + 26, foot = 16, pw = (w - 8) / Lr, rowH = Math.max(14, (h - top - foot - 20) / n);
      const qi = fo.qi >= 0 ? fo.qi : -1;
      for (let l = 0; l < Lr; l++) {
        const px = 4 + l * pw, xl = px + Math.min(60, pw * 0.16), xr = px + pw - Math.min(60, pw * 0.16), cw = Math.min(30, pw * 0.1), ch = Math.min(22, rowH - 4);
        PG.text(ctx, `Block ${l + 1}`, px + pw / 2, top + 6, { C, size: 12, bold: true, align: 'center', color: C.ink2 });
        PG.text(ctx, 'query', xl, top + 6, { C, size: 10.5, align: 'center', color: C.ink2 }); PG.text(ctx, 'key', xr, top + 6, { C, size: 10.5, align: 'center', color: C.ink2 });
        const yy = i => top + 18 + (i + 0.5) * rowH;
        for (let hh = 0; hh < Hc; hh++) {
          if (hidden.has(hh)) continue;
          if (fo.h >= 0 && fo.l === l && fo.h !== hh && !fo.cell) continue;
          const A_ = f.layers[l].att[hh], col = headCol(C, hh), dy = (hh - (Hc - 1) / 2) * 1.6;
          for (let i = 0; i < n; i++) {
            if (qi >= 0 && i !== qi) continue;
            for (let j = 0; j < n; j++) {
              const a = A_[i * n + j]; if (a < 0.01) continue;
              const s = [xl + cw / 2 + 2, yy(i) + dy, xr - cw / 2 - 2, yy(j) + dy];
              const sel = fo.cell && fo.cell.l === l && fo.cell.h === hh && fo.cell.i === i && fo.cell.j === j;
              ctx.globalAlpha = Math.min(1, a); ctx.strokeStyle = col; ctx.lineWidth = sel ? 4.5 : 1.2 + 2.8 * a;
              ctx.beginPath(); ctx.moveTo(s[0], s[1]); ctx.lineTo(s[2], s[3]); ctx.stroke(); ctx.globalAlpha = 1;
              hits.att.push({ seg: s, a, sel: { kind: 'cell', id: `${l}.${hh}.${i}.${j}`, l, h: hh, i, j } });
            }
          }
        }
        for (let i = 0; i < n; i++) {
          const rl = { x: xl - cw / 2, y: yy(i) - ch / 2, w: cw, h: ch }, rr = { x: xr - cw / 2, y: yy(i) - ch / 2, w: cw, h: ch };
          chip(ctx, rl.x, rl.y, rl.w, rl.h, inL[x[i]], C, { size: 12, stroke: qi === i ? C.ink : C.line, lw: qi === i ? 2 : 1 });
          chip(ctx, rr.x, rr.y, rr.w, rr.h, inL[x[i]], C, { size: 12, fill: PG.rgba(C.slate, 0.12), stroke: fo.kj === i ? C.ink : C.line, lw: fo.kj === i ? 2 : 1 });
          PG.text(ctx, String(i), rl.x - 5, yy(i), { C, size: 10, align: 'right', color: C.ink2 }); PG.text(ctx, String(i), rr.x + rr.w + 5, yy(i), { C, size: 10, color: C.ink2 });
          hits.att.push(Object.assign({ sel: { kind: 'tok', id: 't' + i, i } }, rl), Object.assign({ sel: { kind: 'tok', id: 't' + i, i } }, rr));
        }
      }
      PG.text(ctx, fitText(ctx, C, ['Line opacity and width = attention weight, one color per head. Hover a query token to see only its lines.', 'Opacity = attention weight. Hover a query to see only its lines.', 'Opacity = attention weight.'], w - 12, 11), w / 2, h - 8, { C, size: 11, align: 'center', color: C.ink2 });
    }
    function drawAtt(C) {
      const c = cvAtt; if (!c.visible()) return;
      const { ctx, w, h } = c.fit(), fo = focus();
      hits.att = [];
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
      if (st.view === 'lines') drawLines(ctx, w, h, C, fo); else drawHeat(ctx, w, h, C, fo);
      if (ns()) { ctx.fillStyle = PG.rgba(C.rose, 0.14); ctx.fillRect(0, 0, w, 16); PG.text(ctx, fitText(ctx, C, ['Inference without the √d_k scaling: the same trained weights, scores not divided by √d_k', 'Without the √d_k scaling (inference only)', 'No √d_k scaling'], w - 12, 11, true), w / 2, 8.5, { C, size: 11, bold: true, align: 'center', color: C.rose }); }
    }

    /* ---------- loss and accuracy curves ---------- */
    function drawCur(C) {
      const c = cvCur; if (!c.visible()) return;
      const { ctx, w, h } = c.fit(), hist = tr.hist, fo = focus();
      hits.cur = [];
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
      const x0 = 40, x1 = w - 40, y0 = 20, y1 = h - 16, chance = Math.log(tr.m.cfg.vout);
      const sMax = Math.max(100, hist[hist.length - 1].s), lMax = Math.max(chance, ...hist.map(r => r.loss)) * 1.08;
      const X = s => x0 + (x1 - x0) * s / sMax, YL = v => y1 - (y1 - y0) * Math.min(v, lMax) / lMax, YA = v => y1 - (y1 - y0) * v;
      ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      PG.text(ctx, '0', x0 - 4, y1, { C, size: 10, align: 'right', color: C.ink2 }); PG.text(ctx, F(lMax, 1), x0 - 4, y0 + 4, { C, size: 10, align: 'right', color: C.blue });
      PG.text(ctx, '100%', x1 + 4, y0 + 4, { C, size: 10, color: C.green }); PG.text(ctx, '0%', x1 + 4, y1, { C, size: 10, color: C.ink2 });
      PG.text(ctx, `step ${sMax}`, x1, y1 + 9, { C, size: 10, align: 'right', color: C.ink2 });
      ctx.setLineDash([5, 4]); ctx.strokeStyle = C.slate; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(x0, YL(chance)); ctx.lineTo(x1, YL(chance)); ctx.stroke(); ctx.setLineDash([]);
      const line = (get, Y, col, lw, dash) => { ctx.beginPath(); hist.forEach((r, k) => { const v = get(r); if (!isFinite(v)) return; const px = X(r.s), py = Y(v); k ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }); ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.setLineDash(dash || []); ctx.stroke(); ctx.setLineDash([]); };
      line(r => r.train, YL, PG.rgba(C.blue, 0.35), 1.2);
      line(r => r.loss, YL, C.blue, 2.2);
      line(r => r.acc, YA, C.green, 2.2);
      line(r => r.seqAcc, YA, C.teal, 1.6, [4, 3]);
      let leg = [[C.blue, 'loss'], [C.green, 'token accuracy'], [C.teal, 'sequence accuracy'], [C.slate, `chance loss ln ${tr.m.cfg.vout}`]];
      ctx.font = `600 10.5px ${C.font}`;
      if (leg.reduce((s2, [, t]) => s2 + 26 + ctx.measureText(t).width, 0) > w - x0 - 4) leg = [[C.blue, 'loss'], [C.green, 'tokens'], [C.teal, 'sequences'], [C.slate, 'chance']];
      let lx = x0;
      leg.forEach(([col, t]) => { ctx.fillStyle = col; ctx.fillRect(lx, 6, 12, 3); PG.text(ctx, t, lx + 16, 8, { C, size: 10.5, color: C.ink2 }); ctx.font = `600 10.5px ${C.font}`; lx += 26 + ctx.measureText(t).width; });
      if (fo.curve >= 0 && hist[fo.curve]) { const px = X(hist[fo.curve].s); ctx.strokeStyle = C.purple; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(px, y0); ctx.lineTo(px, y1); ctx.stroke(); }
      hits.cur = { x0, x1, X, sMax };
    }
    function draw() { if (!tr) return; const C = PG.col(); drawSeq(C); drawAtt(C); drawCur(C); }
    let dsoon = 0;
    const drawSoon = () => { cancelAnimationFrame(dsoon); dsoon = requestAnimationFrame(draw); };

    /* ---------- pointer and keyboard ---------- */
    function setToken(v) { if (editPos < 0 || v < 0 || v >= tk().vin) return; x[editPos] = v; save(); changed(true); }
    function hitSeq(p) { for (let k = hits.seq.length - 1; k >= 0; k--) if (inside(p, hits.seq[k])) return hits.seq[k]; return null; }
    const offSeq = PG.pointer(cvSeq.el, {
      click: p => {
        const t = hitSeq(p); if (!t) { if (editPos >= 0) { editPos = -1; draw(); } return; }
        if (t.pal != null) { setToken(t.pal); return; }
        // in a mode: a click on a token or a prediction makes that position the query; a second click edits the token
        if (mixOn()) { const i = t.edit != null ? t.edit : t.sel.i; if (i !== st.qi) { editPos = -1; setQuery(i); } else if (t.edit != null) { editPos = editPos === i ? -1 : i; cvSeq.el.focus({ preventScroll: true }); draw(); } return; }
        if (t.edit != null) { editPos = t.edit === editPos ? -1 : t.edit; insp.pin(t.sel); cvSeq.el.focus({ preventScroll: true }); draw(); return; }
        insp.toggle(t.sel); draw();
      },
      hover: p => { const t = hitSeq(p); cvSeq.el.style.cursor = t ? 'pointer' : 'default'; if (mixOn()) return; insp.hover(t && t.sel ? t.sel : null); drawSoon(); },
      leave: () => { if (mixOn()) return; insp.hover(null); drawSoon(); }
    });
    cvSeq.el.addEventListener('keydown', e => {
      if (/^\d$/.test(e.key)) { if (editPos < 0) editPos = mixOn() ? st.qi : 0; e.preventDefault(); setToken(+e.key); return; }
      const d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
      if (d && mixOn()) { e.preventDefault(); editPos = -1; const lo = q0(); let i = st.qi + d; if (i > st.T - 1) i = lo; if (i < lo) i = st.T - 1; setQuery(i); return; }
      if (d) { e.preventDefault(); editPos = editPos < 0 ? 0 : (editPos + d + st.T) % st.T; insp.pin({ kind: 'tok', id: 't' + editPos, i: editPos }); draw(); }
      else if (e.key === 'Escape' && editPos >= 0) { editPos = -1; draw(); }
    });
    function hitAtt(p) {
      let best = null, bd = 6;
      for (let k = hits.att.length - 1; k >= 0; k--) {
        const t = hits.att[k];
        if (t.seg) { const dd = segDist(p, t.seg) - 2 * t.a; if (dd < bd) { bd = dd; best = t; } }
        else if (inside(p, t)) return t;
      }
      return best;
    }
    const offAtt = PG.pointer(cvAtt.el, {
      click: p => { const t = hitAtt(p); if (!t) return; if (t.toggle != null) { hidden.has(t.toggle) ? hidden.delete(t.toggle) : hidden.add(t.toggle); draw(); return; } insp.toggle(t.sel); draw(); },
      hover: p => { const t = hitAtt(p); cvAtt.el.style.cursor = t ? 'pointer' : 'default'; insp.hover(t && t.sel ? t.sel : null); drawSoon(); },
      leave: () => { insp.hover(null); drawSoon(); }
    });
    cvAtt.el.addEventListener('keydown', e => {
      const s = insp.pinned, n = st.T;
      const h0 = Math.min(oneH, st.H - 1);
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); insp.pin({ kind: 'cell', id: `0.${h0}.0.0`, l: 0, h: h0, i: 0, j: 0 }); draw(); return; }
      // 1–4: go to that head (on a phone, the one head shown)
      const hk = +e.key; if (hk >= 1 && hk <= st.H) { e.preventDefault(); const c = s && s.kind === 'cell' ? s : { l: 0, i: 0, j: 0 }; oneH = hk - 1; insp.pin({ kind: 'cell', id: `${c.l}.${hk - 1}.${c.i}.${c.j}`, l: c.l, h: hk - 1, i: c.i, j: c.j }); draw(); return; }
      const d = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] }[e.key];
      if (!d) return;
      e.preventDefault();
      const c0 = s && s.kind === 'cell' ? s : { l: 0, h: h0, i: 0, j: 0 }, i = (c0.i + d[0] + n) % n, j = (c0.j + d[1] + n) % n;
      insp.pin({ kind: 'cell', id: `${c0.l}.${c0.h}.${i}.${j}`, l: c0.l, h: c0.h, i, j }); draw();
    });
    const curSel = p => { const g = hits.cur; if (!g || !g.X || p.x < g.x0 - 4 || p.x > g.x1 + 4) return null; let b = 0, bd = Infinity; tr.hist.forEach((r, k) => { const dd = Math.abs(g.X(r.s) - p.x); if (dd < bd) { bd = dd; b = k; } }); return { kind: 'curve', id: 's' + tr.hist[b].s, k: b }; };
    const offCur = PG.pointer(cvCur.el, {
      click: p => { const s = curSel(p); if (s) { insp.toggle(s); draw(); } },
      hover: p => { insp.hover(curSel(p)); drawSoon(); },
      leave: () => { insp.hover(null); drawSoon(); }
    });
    // keyboard: the arrow keys walk the recorded evaluations (Home and End jump to the first and the last)
    cvCur.el.addEventListener('keydown', e => {
      const H = tr.hist, n = H.length, s = insp.pinned, k0 = s && s.kind === 'curve' ? s.k : -1;
      const k = { ArrowLeft: k0 < 0 ? n - 1 : k0 - 1, ArrowDown: k0 < 0 ? n - 1 : k0 - 1, ArrowRight: k0 < 0 ? n - 1 : k0 + 1, ArrowUp: k0 < 0 ? n - 1 : k0 + 1, Home: 0, End: n - 1, Enter: k0 < 0 ? n - 1 : k0, ' ': k0 < 0 ? n - 1 : k0 }[e.key];
      if (!n || k == null) return;
      e.preventDefault();
      const j = Math.max(0, Math.min(n - 1, k)); insp.pin({ kind: 'curve', id: 's' + H[j].s, k: j }); draw();
    });

    /* ---------- the explain modes: focus, panel, replay, guess, showdown ---------- */
    let qSlider = null;
    const guessing = () => st.mix === 'guess' && st.guess == null;   // a guess is open: the answer must not show anywhere
    const keyOf = id => { const m = /^[tksacm](\d+)$/.exec(id || ''); return m ? +m[1] : -1; };
    const rowOf = (Y, j, d) => Array.from(Y.subarray(j * d, (j + 1) * d));
    const qx = () => A.explainQuery(cur.f, st.fl, st.fh, st.qi);
    const tn = v => (isFinite(v) ? n3(v) : '-\\infty');
    // the first query position a mode offers: in Guess first under a causal mask, query 0 sees only itself (nothing to guess)
    const q0 = () => (st.mix === 'guess' && st.causal ? 1 : 0);
    function clampFocus() {
      st.qi = Math.max(q0(), Math.min(st.qi, st.T - 1)); st.fl = Math.min(st.fl, st.L - 1); st.fh = Math.min(st.fh, st.H - 1);
      if (st.rv === 'head' && st.H * st.L < 2) st.rv = 'noscale';
    }
    function buildFocus() {
      gFocus.innerHTML = '';
      PG.el(gFocus, 'h3', 'pg-gh', st.mix === 'showdown' ? 'Query, head and rival' : 'Query and head');
      qSlider = PG.ui.slider(gFocus, { label: 'Query position i', min: q0(), max: st.T - 1, step: 1, value: st.qi, onInput: v => setQuery(v) });
      if (st.L > 1) PG.ui.seg(gFocus, { label: 'Block', value: String(st.fl), options: [...Array(st.L).keys()].map(l => [String(l), String(l + 1)]), onChange: v => setFocus(+v, st.fh) });
      if (st.H > 1) PG.ui.seg(gFocus, { label: 'Head', value: String(st.fh), options: [...Array(st.H).keys()].map(h => [String(h), String(h + 1)]), onChange: v => setFocus(st.fl, +v) });
      if (st.mix === 'showdown') {
        PG.ui.seg(gFocus, { label: 'Rival B (inference only)', value: st.rv, options: RIVALS.filter(r => r[0] !== 'head' || st.H * st.L > 1), onChange: v => { st.rv = v; sdCache = null; buildFocus(); save(); insp.pin(null); renderMix(); draw(); } });
        if (st.rv === 'temp') PG.ui.slider(gFocus, { label: 'Temperature τ of B', min: -20, max: 20, step: 1, value: st.tau, map: v => +Math.pow(2, v / 10).toFixed(2), unmap: v => Math.round(10 * Math.log2(v)), fmt: v => v.toFixed(2), onInput: v => { st.tau = v; sdCache = null; save(); renderMix(); insp.refresh(); } });
      }
      PG.ui.note(gFocus, 'Click a token in the strip to make it the query' + (st.mix === 'guess' ? '' : ' (click it again to edit it)') + '. The arrow keys move the query when the strip has the focus.');
    }
    function setQuery(i) {
      i = Math.max(q0(), Math.min(st.T - 1, Math.round(i)));
      if (qSlider) qSlider.set(i, true);
      if (i !== st.qi) { st.qi = i; refocus(); }
    }
    function setFocus(l, h) { st.fl = l; st.fh = h; refocus(); }
    function refocus() { stopStory(); st.rev = -1; st.guess = null; insp.pin(null); save(); renderMix(); draw(); insp.refresh(); }
    function nextQuery() { setQuery(st.qi + 1 > st.T - 1 ? q0() : st.qi + 1); }
    function setMix(v) {
      stopStory(); clearTimeout(mixT);
      st.mix = v; st.rev = -1; st.guess = null; editPos = -1;
      modeBar.set(v); grow.stick(v === 'classic');
      L.stage.classList.toggle('at-mix', v !== 'classic'); gView.hidden = v !== 'classic'; gFocus.hidden = v === 'classic';
      patCache = null; shortCache = null; nsCache = null; sdCache = null;
      clampFocus(); buildFocus();
      insp.hover(null); insp.pin(null);
      if (v === 'classic') panel.innerHTML = '';
      save(); changed(true);
    }
    // the guess belongs to one question: the same weights, input, query, block and head
    const gkey = () => [tr.m.steps(), st.seed, x.join(''), st.qi, st.fl, st.fh, st.task, st.T, st.L, st.H, st.d, st.mlp, st.pos, st.causal].join('|');
    function checkGuess() { const k = gkey(); if (k !== st.gk) { st.gk = k; if (st.guess != null) { st.guess = null; if (insp.pinned) insp.pin(null); } } }
    function makeGuess(j) {
      checkGuess();
      if (st.guess != null) return;
      const e = qx(); st.guess = j; st.score[1]++; if (e.tops.includes(j)) st.score[0]++;
      renderMix(); draw(); insp.refresh();
    }
    function stopStory() { clearInterval(storyT); storyT = 0; }
    function story(act) {
      const N = STAGES.length, show = () => { insp.pin(st.rev >= 0 ? { kind: 'box', id: 'st:' + st.rev } : null); renderMix(); draw(); };
      if (act === 'play') {
        if (storyT) { stopStory(); renderMix(); return; }
        runner.stop();
        if (st.rev >= N - 1) st.rev = -1;
        if (PG.reduced()) { st.rev = N - 1; show(); return; }
        storyT = setInterval(() => { if (!panel.isConnected || !panel.offsetParent) { stopStory(); return; } st.rev++; show(); if (st.rev >= N - 1) { stopStory(); renderMix(); } }, 900);
        st.rev++; show(); return;
      }
      stopStory();
      if (act === 'reset') st.rev = -1;
      if (act === 'fwd') st.rev = Math.min(N - 1, st.rev + 1);
      if (act === 'back') st.rev = Math.max(-1, st.rev - 1);
      show();
    }
    // which replay stage a diagram box belongs to
    function stageOf(id) {
      if (id.startsWith('st:')) return +id.slice(3);
      if (id === 'x' || /^t\d/.test(id)) return 0;
      if (id === 'q') return 1;
      if (/^k\d/.test(id)) return 2;
      if (/^s\d/.test(id)) return 3;
      if (/^[am]\d/.test(id)) return 5;
      if (/^c\d/.test(id)) return 6;
      if (id === 'sum' || id === 'o' || id === 'tot') return 7;
      if (/^hd\d/.test(id) || id === 'cat' || id === 'wo' || id === 'res') return 8;
      return -1;
    }
    function boxClick(id) {
      if (id.startsWith('q:')) { setQuery(+id.slice(2)); return; }
      if (/^hd\d+$/.test(id) && +id.slice(2) !== st.fh) { setFocus(st.fl, +id.slice(2)); return; }
      if (st.mix === 'story') { stopStory(); const k = stageOf(id); if (k >= 0) st.rev = k; insp.pin({ kind: 'box', id }); renderMix(); draw(); return; }
      insp.toggle({ kind: 'box', id }); renderMix(); draw();
    }

    /* ---------- the panel's pictures (SVG, 640 units wide) ---------- */
    const dh = (a, b) => `<p class="pg-dh">${a}${b ? ` <span>· ${b}</span>` : ''}</p>`;
    const hatchDef = pid => `<defs><pattern id="${pid}" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="5" height="5" style="fill:var(--sunk)"/><line x1="0" y1="0" x2="0" y2="5" style="stroke:var(--ink-2);stroke-opacity:.45"/></pattern></defs>`;
    const mixFill = (c, a) => `fill:color-mix(in srgb,var(--p-${c}) ${Math.round(100 * Math.max(0, Math.min(1, a)))}%,var(--surface))`;
    // the block diagram of scaled dot-product attention for one query: o = { sel, story, rev }
    function diagramSvg(e, o) {
      const D = PG.dg({ sel: o.sel }), hc = HCN[e.h % 4], n = e.n, RH = 34, y0 = 70, inL = tk().inLabels, selK = keyOf(o.sel);
      const ext = (id, more) => { if (!o.story) return more || ''; const k = stageOf(id); return k > o.rev ? 'dim' : (k === o.rev || (o.rev === 4 && /^s\d/.test(id) && e.keys[keyOf(id)].masked)) ? 'cur' : (more || ''); };
      const N = (id, x0, y, w, h, c, t1, t2, more) => D.node(id, x0, y, w, h, c, t1, t2, ext(id, more));
      const fade = k => (o.story && k > o.rev ? ' style="opacity:.18"' : '');
      const sc = Math.abs(e.scale * Math.sqrt(e.dk) - 1) < 1e-12 ? `√${e.dk}` : F(1 / e.scale, 2);
      let s = N('x', 6, 6, 156, 34, 'slate', `query: position ${e.i} · ${inL[e.token]}`, `x̃ = LN₁(x), ‖x̃‖ ${F(norm(e.xln), 2)}`);
      s += D.edge(162, 23, 186, 23, true);
      s += N('q', 186, 6, 112, 34, 'gold', `q${sub(e.i)} = x̃ W_Q`, `‖q‖ ${F(e.qNorm, 2)}`);
      s += `<g${fade(3)}>` + D.lab(308, 19, `every key: s = q·k ÷ ${sc}`, 's', 'start') + D.lab(308, 33, e.causal ? `causal mask: keys after ${e.i} get −∞` : 'no mask: every key counts', 's', 'start') + '</g>';
      // (header labels are set in capitals, so no Greek letters there: a capital α looks like A)
      s += D.lab(37, 60, 'keys', 'h') + D.lab(129, 60, 'key vectors', 'h') + D.lab(242, 60, 'scores', 'h') + D.lab(352, 60, 'softmax', 'h') + D.lab(455, 60, 'weighted values', 'h') + D.lab(598, 60, 'output', 'h');
      const lastY = y0 + (n - 1) * RH + 14, mid = y0 + (n * RH - 6) / 2;
      s += `<path class="pg-e" d="M242 40 V64 H181 V${lastY}" style="stroke:var(--p-gold);opacity:.85${o.story && o.rev < 1 ? ';opacity:.18' : ''}"/>`;
      for (const k of e.keys) {
        const j = k.j, y = y0 + j * RH, my = y + 14, lit = selK === j, w = 0.8 + 4 * k.alpha, kc = k.masked ? null : hc;
        s += N('t' + j, 6, y, 62, 28, 'slate', `${j} · ${inL[k.token]}`, j === e.i ? 'query' : null);
        s += D.edge(68, my, 88, my, lit) + N('k' + j, 88, y, 82, 28, 'teal', `k${sub(j)}`, `‖k‖ ${F(k.kNorm, 2)}`);
        s += D.edge(170, my, 192, my, lit) + N('s' + j, 192, y, 100, 28, k.masked ? 'slate' : 'purple', k.masked ? `q·k ${F(k.dot, 2)}` : `q·k ${F(k.dot, 2)}`, k.masked ? 'masked: −∞' : `s = ${F(k.score, 2)}`);
        s += D.edge(292, my, 314, my, lit) + N('a' + j, 314, y, 76, 28, k.masked ? 'slate' : hc, pct(k.alpha), `α ${k.alpha.toFixed(3)}`);
        s += D.edge(390, my, 410, my, lit, w, kc) + N('c' + j, 410, y, 90, 28, k.masked ? 'slate' : 'green', `α·v${sub(j)}`, `part ${F(k.part, 2)}`);
        s += D.edge(500, my, 526, mid, lit, w, kc);
      }
      s += N('sum', 526, y0, 32, n * RH - 6, 'green', 'Σ') + D.edge(558, mid, 566, mid, true) + N('o', 566, mid - 24, 68, 48, 'green', `o${sub(e.i)}`, `‖o‖ ${F(e.oNorm, 2)}`);
      const yb = y0 + n * RH + 8;
      s += `<g${fade(5)}>` + D.lab(352, yb, `Σ α = ${e.alphaSum.toFixed(6)}`, 's') + '</g>' + `<g${fade(7)}>` + D.lab(566, yb, `Σ parts = ${F(e.partsSum, 3)} = ‖o‖`, 's') + '</g>';
      // after the head: every head's output at this position, concatenated, W_O, the residual add
      const ym = yb + 24, by = ym + 10;
      s += `<g${fade(8)}>` + D.lab(6, ym, `then at position ${e.i}: all heads, W_O and the residual`, 'h', 'start') + '</g>';
      const cx = 6 + e.heads.length * 76 + 16;
      e.heads.forEach((v, hh) => { const bx = 6 + hh * 76; s += N('hd' + hh, bx, by, 70, 40, HCN[hh % 4], `head ${hh + 1}`, `‖o‖ ${F(norm(v), 2)}`, hh === e.h ? 'lit' : '') + D.edge(bx + 70, by + 20, hh === e.heads.length - 1 ? cx : bx + 76, by + 20, hh === e.h); });
      s += N('cat', cx, by, 84, 40, 'slate', 'concatenate', `${e.concat.length} numbers`) + D.edge(cx + 84, by + 20, cx + 104, by + 20);
      s += N('wo', cx + 104, by, 92, 40, 'blue', '× W_O + b_O', `‖a‖ ${F(norm(e.attOut), 2)}`) + D.edge(cx + 196, by + 20, cx + 216, by + 20);
      s += N('res', cx + 216, by, 92, 40, 'gold', '+ residual x', `‖x‖ → ${F(norm(e.after), 2)}`);
      return D.svg(by + 46, s, `Scaled dot-product attention for query position ${e.i} in block ${e.l + 1}, head ${e.h + 1}`);
    }
    // n × n attention cells of one head; o = { qi, c (palette name), pid, row(i, j, k) → { style, text } for the query row, rowIds, dimOthers }
    function cellsSvg(f, l, h, ox, oy, cs, o) {
      const n = f.n, Ah = f.layers[l].att[h], inL = tk().inLabels;
      let s = '';
      for (let j = 0; j < n; j++) s += `<text class="pg-lb s" x="${ox + (j + 0.5) * cs}" y="${oy - 5}" text-anchor="middle">${inL[x[j]]}</text>`;
      for (let i = 0; i < n; i++) {
        const isQ = i === o.qi;
        s += `<text class="pg-lb s" x="${ox - 7}" y="${oy + (i + 0.5) * cs + 4}" text-anchor="middle"${isQ ? ' style="font-weight:700;fill:var(--ink)"' : ''}>${inL[x[i]]}</text>`;
        s += `<g${!isQ && o.rowIds ? ` class="at-hit" data-id="q:${i}"` : ''}${!isQ && o.dimOthers ? ' style="opacity:.35"' : ''}>`;
        for (let j = 0; j < n; j++) {
          const a = Ah[i * n + j], cx = ox + j * cs, cy = oy + i * cs, masked = f.causal && j > i;
          let st2, txt = '';
          if (isQ && o.row) ({ style: st2, text: txt } = o.row(i, j, masked));
          else if (masked) st2 = `fill:url(#${o.pid})`;
          else { st2 = mixFill(o.c, Math.pow(a, 0.75)); txt = cs >= 18 ? String(Math.round(100 * a)) : ''; }
          const inv = !masked && !(isQ && o.row) && a > 0.5;
          const cell = `<rect x="${cx}" y="${cy}" width="${cs}" height="${cs}" style="${st2};stroke:var(--surface);stroke-width:.6"/>` + (txt ? `<text class="at-cellt${inv ? ' inv' : ''}" x="${cx + cs / 2}" y="${cy + cs / 2 + 3}" text-anchor="middle">${txt}</text>` : '');
          s += isQ && o.rowIds ? `<g class="at-hit" data-id="m${j}">${cell}</g>` : cell;
        }
        s += '</g>';
      }
      s += `<rect x="${ox}" y="${oy}" width="${n * cs}" height="${n * cs}" style="fill:none;stroke:var(--line)"/>`;
      if (o.qi >= 0) s += `<rect x="${ox - 1}" y="${oy + o.qi * cs - 1}" width="${n * cs + 2}" height="${cs + 2}" style="fill:none;stroke:var(--ink);stroke-width:2"/>`;
      return s;
    }
    // the head's map (the query row in sync with the replay) and the "adds up" views: weights to 1, parts to ‖o‖
    function mapSvg(e, f, o) {
      const D = PG.dg({}), n = e.n, hc = HCN[e.h % 4], cs = Math.min(24, Math.floor(176 / n)), ox = 22, oy = 34, pid = PG.id('at-hatch'), inL = tk().inLabels;
      const rev = o.story ? o.rev : 99, smax = Math.max(1e-9, ...e.keys.filter(k => !k.masked).map(k => Math.abs(k.score)));
      const row = (i, j, masked) => {
        const k = e.keys[j];
        if (rev < 3) return { style: 'fill:var(--surface)', text: '?' };
        if (masked) return rev < 4 ? { style: 'fill:var(--surface)', text: '' } : { style: `fill:url(#${pid})`, text: '' };
        if (rev < 5) { const t = k.score / smax; return { style: mixFill(t >= 0 ? 'orange' : 'blue', 0.8 * Math.abs(t)), text: cs >= 20 ? k.score.toFixed(1) : '' }; }
        return { style: mixFill(hc, Math.pow(k.alpha, 0.75)), text: cs >= 18 ? String(Math.round(100 * k.alpha)) : '' };
      };
      let s = hatchDef(pid) + D.lab(6, 12, `block ${e.l + 1} · head ${e.h + 1}`, 'h', 'start');
      s += cellsSvg(f, e.l, e.h, ox, oy, cs, { qi: e.i, c: hc, pid, row, rowIds: true, dimOthers: !!o.story });
      s += D.lab(6, oy + n * cs + 16, rev >= 3 && rev < 5 ? 'query row: scores (orange +, blue −)' : 'rows: queries · columns: keys', 's', 'start');
      // the adds-up views
      const rx = 238, bx0 = 352, bw = 630 - bx0, rh = 20, wy = 64, fadeG = k => (rev < k ? ' style="opacity:.18"' : '');
      s += D.lab(rx, 12, 'the output adds up', 'h', 'start');
      s += `<g${fadeG(5)}>` + D.lab(rx, 34, 'weights α', 's', 'start');
      let acc = 0;
      e.keys.forEach(k => {
        if (k.alpha <= 0) return;
        const x0 = bx0 + acc * bw, w = k.alpha * bw;
        s += `<g class="at-hit" data-id="a${k.j}"><rect x="${x0.toFixed(2)}" y="22" width="${w.toFixed(2)}" height="16" style="${mixFill(hc, k.j % 2 ? 0.4 : 0.75)};stroke:var(--surface)"/>${w > 16 ? `<text class="at-cellt" x="${(x0 + w / 2).toFixed(2)}" y="33" text-anchor="middle">${k.j}</text>` : ''}</g>`;
        acc += k.alpha;
      });
      s += D.lab(630, 52, `Σ α = ${e.alphaSum.toFixed(6)}`, 's', 'end') + '</g>';
      // waterfall of the parts of ‖o‖
      const cum = [0]; e.keys.forEach(k => cum.push(cum[cum.length - 1] + k.part));
      const lo = Math.min(0, ...cum), hi = Math.max(1e-9, ...cum, e.oNorm), X = v => bx0 + (v - lo) / (hi - lo) * bw;
      s += `<g${fadeG(6)}>`;
      s += `<line x1="${X(0).toFixed(2)}" y1="${wy - 4}" x2="${X(0).toFixed(2)}" y2="${wy + (n + 1) * rh}" style="stroke:var(--ink-2);stroke-dasharray:3 3"/>`;
      e.keys.forEach((k, j) => {
        const y = wy + j * rh, a = X(cum[j]), b = X(cum[j + 1]);
        s += `<g class="at-hit" data-id="c${j}"><rect x="${rx - 2}" y="${y}" width="${632 - rx}" height="${rh - 2}" style="fill:transparent"/>` + D.lab(rx, y + 13, `key ${j} · ${inL[k.token]}`, 's', 'start') + D.lab(bx0 - 6, y + 13, k.masked ? 'masked' : F(k.part, 3), 's', 'end');
        if (!k.masked) s += `<rect x="${Math.min(a, b).toFixed(2)}" y="${y + 2}" width="${Math.max(1, Math.abs(b - a)).toFixed(2)}" height="${rh - 6}" style="${mixFill(k.part >= 0 ? 'green' : 'rose', 0.7)}"/>`;
        s += '</g>';
      });
      s += '</g>';
      const ty = wy + n * rh + 4;
      s += `<g class="at-hit" data-id="tot"${fadeG(7)}>` + D.lab(rx, ty + 13, '‖o‖ total', 's', 'start') + D.lab(bx0 - 6, ty + 13, F(e.oNorm, 3), 's', 'end') + `<rect x="${X(0).toFixed(2)}" y="${ty + 2}" width="${Math.max(1, X(e.oNorm) - X(0)).toFixed(2)}" height="${rh - 6}" style="${mixFill('slate', 0.75)}"/></g>`;
      s += D.lab(rx, ty + rh + 16, 'part = (α v)·o ÷ ‖o‖; the parts add to ‖o‖', 's', 'start');
      return D.svg(Math.max(oy + n * cs + 24, ty + rh + 24), s, `Attention map of block ${e.l + 1}, head ${e.h + 1}, and the parts of the output of query ${e.i}`);
    }
    // a verdict box drawn as SVG: a fixed number of lines that never wrap, so numbers that change while training,
    // dragging or revealing never change the panel's height (keep each line under ~85 characters)
    function vbox(lines, c) {
      const H = 12 + 18 * lines.length;
      return `<svg class="pg-svg" viewBox="0 0 640 ${H}" role="img" aria-label="${esc(lines.join(' '))}"><rect x="1" y="1" width="638" height="${H - 2}" rx="7" style="${mixFill(c, 0.14)}"/>${lines.map((t, k) => `<text class="at-vtx" x="12" y="${22 + 18 * k}">${t}</text>`).join('')}</svg>`;
    }
    function checkLine(e) {
      return vbox([`Checks: the ${e.allowed} weights add to ${e.alphaSum.toFixed(6)}, and the parts add to ‖o‖ = ${F(e.oNorm, 4)}.`,
        `Σ α·v over the keys matches the head's output o to within ${e.maxDiff ? e.maxDiff.toExponential(1) : '0'} (rounding).`], 'green');
    }

    /* ---------- Showdown: the as-trained model (A) against one inference-time change (B) ---------- */
    function sdData() {
      const cfg = tr.m.cfg, rv = st.rv;
      let opts = null, lB = st.fl, hB = st.fh, nameB, shortB;
      // nameB: HTML for sentences; shortB: plain text for the SVG titles
      if (rv === 'noscale') { opts = { noScale: true }; nameB = 'B does not divide the scores by √d<sub>k</sub>'; shortB = 'B · no √d_k'; }
      else if (rv === 'mask') { opts = { causal: !cfg.causal }; nameB = cfg.causal ? 'B removes the causal mask' : 'B adds a causal mask'; shortB = cfg.causal ? 'B · no mask' : 'B · causal mask'; }
      else if (rv === 'temp') { opts = { temp: st.tau }; nameB = `B divides every score by a temperature τ = ${st.tau.toFixed(2)}`; shortB = `B · τ = ${st.tau.toFixed(2)}`; }
      else { if (st.H > 1) hB = (st.fh + 1) % st.H; else lB = (st.fl + 1) % st.L; nameB = `B is block ${lB + 1}, head ${hB + 1} of the same model`; shortB = `B · block ${lB + 1} head ${hB + 1}`; }
      const fA = cur.f, fB = opts ? tr.m.forward(x, opts) : fA;
      const eA = A.explainQuery(fA, st.fl, st.fh, st.qi), eB = A.explainQuery(fB, lB, hB, st.qi);
      const cmp = A.compareRows(eA.keys.map(k => k.alpha), eB.keys.map(k => k.alpha));
      let acc = null;
      if (opts) {
        const key = [tr.m.steps(), rv, st.tau, st.seed].join('|');
        if (sdCache && sdCache.key === key) acc = sdCache.acc;
        else if (!runner.playing()) { acc = { A: tr.m.evaluate(tr.evalSet).acc, B: tr.m.evaluate(tr.evalSet, opts).acc }; sdCache = { key, acc }; }
      }
      return { fA, fB, eA, eB, lB, hB, nameB, shortB, cmp, acc, opts };
    }
    function showdownSvg(d) {
      const D = PG.dg({}), n = st.T, cs = Math.min(20, Math.floor(150 / n)), inL = tk().inLabels, t = tk(), tgt = t.target(x), oL = t.outLabels(st.T);
      const cA = HCN[st.fh % 4], cB = st.rv === 'head' ? HCN[d.hB % 4] : 'purple', pid = PG.id('at-hatch');
      let s = hatchDef(pid);
      s += D.lab(6, 14, 'A · as trained', '', 'start') + D.lab(188, 14, d.shortB, '', 'start');
      s += cellsSvg(d.fA, st.fl, st.fh, 22, 30, cs, { qi: st.qi, c: cA, pid });
      s += cellsSvg(d.fB, d.lB, d.hB, 204, 30, cs, { qi: st.qi, c: cB, pid });
      // the query's row in A and in B, key by key
      const bx = 430, bw = 150;
      s += D.lab(378, 12, `query ${st.qi}: weight per key`, 'h', 'start');
      d.eA.keys.forEach((k, j) => {
        const y = 30 + j * 22, kb = d.eB.keys[j];
        s += `<g class="at-hit" data-id="sd${j}"><rect x="376" y="${y - 1}" width="258" height="20" style="fill:transparent"/>` + D.lab(378, y + 13, `${j} · ${inL[k.token]}`, 's', 'start');
        s += `<rect x="${bx}" y="${y}" width="${bw}" height="8" style="fill:var(--sunk)"/><rect x="${bx}" y="${y}" width="${(bw * k.alpha).toFixed(2)}" height="8" style="fill:var(--p-${cA})"/>`;
        s += `<rect x="${bx}" y="${y + 10}" width="${bw}" height="8" style="fill:var(--sunk)"/><rect x="${bx}" y="${y + 10}" width="${(bw * kb.alpha).toFixed(2)}" height="8" style="fill:var(--p-${cB})"/>`;
        s += D.lab(632, y + 13, `${Math.round(100 * k.alpha)} · ${Math.round(100 * kb.alpha)}`, 's', 'end') + '</g>';
      });
      const yl = 30 + n * 22 + 6;
      s += `<rect x="378" y="${yl}" width="10" height="8" style="fill:var(--p-${cA})"/>` + D.lab(392, yl + 8, 'A', 's', 'start') + `<rect x="410" y="${yl}" width="10" height="8" style="fill:var(--p-${cB})"/>` + D.lab(424, yl + 8, 'B (in %)', 's', 'start');
      // predictions of A and B at every position
      const yp = Math.max(30 + n * cs + 30, yl + 30), cw = Math.min(64, 560 / n), px = 64;
      s += D.lab(6, yp, 'prediction at every position', 'h', 'start');
      const pA = d.fA.probs.map(p => PGM.argmax(p)), pB = d.fB.probs.map(p => PGM.argmax(p));
      [['A', pA, yp + 10], ['B', pB, yp + 38]].forEach(([nm, pr, y]) => {
        s += D.lab(6, y + 15, nm, 'h', 'start');
        pr.forEach((v, p) => {
          const sc = tgt[p] >= 0, ok = sc && v === tgt[p], c = !sc ? 'slate' : ok ? 'green' : 'rose', diff = pA[p] !== pB[p];
          s += `<g class="at-hit" data-id="pd${p}"><rect x="${(px + p * cw).toFixed(2)}" y="${y}" width="${(cw - 6).toFixed(2)}" height="22" rx="4" style="${mixFill(c, 0.22)};stroke:var(--p-${c});stroke-width:${diff ? 2.4 : 1}"/><text class="pg-lb" x="${(px + p * cw + (cw - 6) / 2).toFixed(2)}" y="${y + 15}" text-anchor="middle">${oL[v]}</text></g>`;
        });
      });
      s += D.lab(6, yp + 80, 'target', 's', 'start');
      tgt.forEach((v, p) => (s += D.lab(px + p * cw + (cw - 6) / 2, yp + 80, v >= 0 ? oL[v] : '–', 's')));
      s += D.lab(6, yp + 98, 'green: right, rose: wrong, thick border: A and B disagree', 's', 'start');
      return D.svg(yp + 106, s, 'Showdown: attention maps, the query row and the predictions of A and B');
    }
    // the mechanism behind each rival, in words only (the numbers are in the verdict box, so this text never changes length)
    function sdWhy(d) {
      const dk = d.eA.dk;
      if (st.rv === 'noscale') return `B uses the same weights but does not divide the scores by √d<sub>k</sub> = √${dk}. In block 1 every score is exactly √${dk} times larger (in block 2 the inputs change as well). Bigger gaps between scores make the softmax sharper: the entropy of the row (how spread out the weights are) drops.`;
      if (st.rv === 'mask') return tr.m.cfg.causal ? 'B removes the causal mask, so a query also sees the later positions. A gives them 0%. The model never saw the future in training, so whatever B gives them is untested.' : 'B adds a causal mask: the keys after the query get −∞, and B shares their weight out among the earlier keys so the weights still add to 1. A task that needs the future, such as Reverse, breaks.';
      if (st.rv === 'temp') return 'B divides every score by a temperature τ (set it under the rival). A temperature above 1 flattens the softmax (entropy up); one below 1 sharpens it (entropy down). In block 1 the order of the keys stays the same, because every score is divided by the same number.';
      return 'B is another head of the same model. Each head has its own W<sub>Q</sub> and W<sub>K</sub>, so the same query asks a different question. The Inspector names the pattern each head learned.';
    }
    // the Showdown's numbers, five fixed lines
    function sdBox(d) {
      const c = d.cmp, inL = tk().inLabels, i = st.qi, t = tk(), sA = A.rowStats(d.eA), sB = A.rowStats(d.eB), cp = A.comparePredictions(d.fA, d.fB, t.target(x));
      const ent = `row entropy: A ${F(c.entA, 3)}, B ${F(c.entB, 3)} nats`, nE = tr.evalSet.length;
      const l3 = st.rv === 'noscale' ? `Score span (max − min): A ${F(sA.span, 2)}, B ${F(sB.span, 2)}; ${ent}.` : st.rv === 'mask' ? `Weight on the keys after ${i}: A ${pct(sA.later)}, B ${pct(sB.later)}; ${ent}.` : st.rv === 'temp' ? `Temperature τ = ${st.tau.toFixed(2)}; ${ent}.` : `Block ${st.fl + 1} head ${st.fh + 1} against block ${d.lB + 1} head ${d.hB + 1}; ${ent}.`;
      return vbox([
        `Query ${i} (token ${inL[x[i]]}): A looks hardest at key ${c.topA} (${pct(d.eA.keys[c.topA].alpha)}), B at key ${c.topB} (${pct(d.eB.keys[c.topB].alpha)}).`,
        `Total variation distance of the two rows: ${F(c.tv, 3)} (0 = same, 1 = no overlap).`,
        l3,
        st.rv === 'head' ? 'Same model, so the same predictions.' : `B changes ${cp.changed} of ${st.T} predictions on this input (right: A ${cp.rightA}, B ${cp.rightB} of ${cp.scored}).`,
        !d.opts ? 'Both heads feed the same output, so they split the work.' : d.acc ? `On ${nE} evaluation sequences: A gets ${(100 * d.acc.A).toFixed(1)}% of the tokens right, B ${(100 * d.acc.B).toFixed(1)}%.` : `On ${nE} evaluation sequences: pause training to measure A and B.`
      ], c.tv < 0.05 ? 'green' : 'purple');
    }

    /* ---------- render the panel of the current mode ---------- */
    function renderMix() {
      if (!mixOn() || !tr || !cur.f) return;
      if (st.mix === 'guess') checkGuess();
      panel.setAttribute('aria-live', runner.playing() || storyT ? 'off' : 'polite');
      const about = MIXES.find(m => m[0] === st.mix)[2], s0 = insp.active(), sel = s0 && s0.kind === 'box' ? s0.id : null, e = qx(), inL = tk().inLabels;
      const where = `block ${st.fl + 1} · head ${st.fh + 1} · query ${st.qi} (token ${inL[x[st.qi]]})`;
      let h = `<p class="pg-hint">${about}</p>`;
      if (st.mix === 'detective') {
        h += dh(`Block diagram · <b>${where}</b>`, 'click any box') + diagramSvg(e, { sel }) + '<div class="at-sep"></div>' + dh('The attention map of this head · the output adds up', 'click a row to move the query') + mapSvg(e, cur.f, {}) + checkLine(e);
      } else if (st.mix === 'story') {
        const N = STAGES.length;
        h += `<div class="at-bar2"><button type="button" class="btn primary" data-act="play">${storyT ? 'Pause' : 'Replay'}</button><button type="button" class="btn" data-act="back">‹ Step</button><button type="button" class="btn" data-act="fwd">Step ›</button><button type="button" class="btn" data-act="reset">Reset</button><span>step ${st.rev + 1} of ${N}</span></div>`;
        h += dh(`Block diagram · <b>${where}</b>`) + diagramSvg(e, { sel, story: true, rev: st.rev }) + '<div class="at-sep"></div>' + dh('The attention map, in sync with the replay') + mapSvg(e, cur.f, { story: true, rev: st.rev });
      } else if (st.mix === 'showdown') {
        const d = sdData();
        h += `<p class="at-why"><b>Why.</b> A is the model as trained. ${sdWhy(d)}</p>` + sdBox(d) + dh(`Both attention maps · <b>${where}</b>`, 'click a key row or a prediction') + showdownSvg(d);
      } else if (st.mix === 'guess') {
        {
          // the verdict is SVG lines (never wraps) and the Next button sits in its own bar, so hidden and revealed have one height
          const verdict = (g, ok) => vbox([`${ok ? 'Right' : 'Not this time'}: key ${e.top} (token ${inL[x[e.top]]}) gets the most attention from query ${st.qi}, α = ${e.amax.toFixed(3)}.`,
            `You picked key ${g} (α = ${e.keys[g].alpha.toFixed(3)}). ${e.tops.length > 1 ? `Tied keys ${e.tops.join(', ')} all count. ` : ''}Score: ${st.score[0]} of ${st.score[1]}.`], ok ? 'green' : 'rose')
            + '<div class="at-bar2"><button type="button" class="btn" data-act="next">Next query ›</button></div>';
          const why = dh(`Block diagram · <b>${where}</b>`, 'click any box') + diagramSvg(e, { sel }) + '<div class="at-sep"></div>' + dh('The attention map of this head · the output adds up') + mapSvg(e, cur.f, {});
          if (st.guess == null) {
            // the answer is laid out, invisible, under the card, so revealing it does not change the lab's height
            const other = e.keys.find(k => !k.masked && !e.tops.includes(k.j)) || e.keys[e.top];
            const q = `Block ${st.fl + 1}, head ${st.fh + 1}: which key will query position ${st.qi} (token ${inL[x[st.qi]]}) attend to most?${tr.m.steps() ? '' : ' (The model is untrained: press Train first for a fair game.)'}`;
            h += `<div class="pg-gwrap"><div class="pg-ghide" aria-hidden="true" inert>${verdict(other.j, false)}${why}</div>${PG.guessCard({ question: q, options: e.keys.filter(k => !k.masked).map(k => [String(k.j), `${k.j} · ${inL[k.token]}`, 'slate']), score: st.score })}</div>`;
          } else h += verdict(st.guess, e.tops.includes(st.guess)) + why;
        }
      }
      panel.innerHTML = h;
    }

    /* ---------- Inspector cards of the modes ---------- */
    function xCard(e) {
      const C = PG.col(), c1 = cur.f.layers[e.l].ln1, i = e.i;
      return {
        kicker: `Block ${e.l + 1} · query position ${i}`, color: C.slate, title: `The query's input: token ${esc(tokL(i))} at position ${i}, layer-normed`,
        body: `<p>Attention does not read the raw vector. ${e.l ? 'In block 2 the vector is the residual stream after block 1.' : 'In block 1 the vector is the token embedding plus the position vector.'} Layer norm (LN) gives it mean 0 and variance 1, then applies a learned gain g and bias b. Every query, key and value is made from these normalized vectors.</p>`,
        tex: R`\tilde{\mathbf x}_{${i}}=\mathrm{LN}_1(\mathbf x_{${i}})=\mathbf g\odot\frac{\mathbf x_{${i}}-\mu}{\sqrt{\sigma^2+\epsilon}}+\mathbf b,\quad \mu=${n3(c1.MU[i])},\ \sigma^2=${n3(c1.VAR[i])}`,
        rows: [['‖x‖ before', F(norm(e.xin), 3)], ['‖x̃‖ after', F(norm(e.xln), 3)], ['numbers per vector', cur.f.d]],
        mini: barRows([['x', e.xin, C.slate, 'a'], ['x̃', e.xln, C.blue, 'b']])
      };
    }
    function qCard(e) {
      const C = PG.col(), i = e.i;
      return {
        kicker: `Block ${e.l + 1} · head ${e.h + 1}`, color: C.gold, title: `The query of position ${i}: what it is looking for`,
        body: `<p>The head's query matrix turns x̃ (${cur.f.d} numbers) into q (d<sub>k</sub> = ${e.dk} numbers). Every head has its own W<sub>Q</sub>, so each head can look for something different.</p>`,
        tex: R`\mathbf q_{${i}}=\tilde{\mathbf x}_{${i}}W_Q^{(${e.h + 1})}\in\mathbb R^{${e.dk}},\qquad \lVert\mathbf q_{${i}}\rVert=${n3(e.qNorm)}`,
        rows: [['‖x̃‖', F(norm(e.xln), 3)], ['‖q‖', F(e.qNorm, 3)]],
        mini: barRows([['x̃', e.xln, C.slate], ['q', e.q, C.gold]]), foot: 'Bars: one per number, positive up.'
      };
    }
    function kCard(e, j) {
      const k = e.keys[j]; if (!k) return stale();
      const C = PG.col(), i = e.i, hc = headCol(C, e.h);
      return {
        kicker: `Block ${e.l + 1} · head ${e.h + 1} · key ${j}`, color: C.teal, title: `Position ${j} (token ${esc(tokL(j))}): its key and its value`,
        body: `<p>The key k is what position ${j} offers to be found by; the value v is what it hands over when a query picks it. Query ${i} compares its q with this key.${k.masked ? ` Under the causal mask query ${i} cannot use it: position ${j} comes later.` : ''}</p>`,
        tex: [R`\mathbf k_{${j}}=\tilde{\mathbf x}_{${j}}W_K^{(${e.h + 1})},\quad \mathbf v_{${j}}=\tilde{\mathbf x}_{${j}}W_V^{(${e.h + 1})}`, R`\mathbf q_{${i}}\cdot\mathbf k_{${j}}=\sum_{t=1}^{${e.dk}}q_tk_t=${n3(k.dot)}`],
        rows: [['‖k‖', F(k.kNorm, 3)], ['‖v‖', F(k.vNorm, 3)], ['q · k', F(k.dot, 3)]],
        mini: barRows([['q_' + i, e.q, hc, 'qk'], ['k_' + j, k.k, C.teal, 'qk'], ['v_' + j, k.v, C.green]]), foot: 'q and k share a scale; their dot product adds up the products of matching bars.'
      };
    }
    function cCard(e, j) {
      const k = e.keys[j]; if (!k) return stale();
      const C = PG.col(), i = e.i, hc = headCol(C, e.h);
      return {
        kicker: `Block ${e.l + 1} · head ${e.h + 1} · key ${j}`, color: C.green, title: `Key ${j} hands over ${pct(k.alpha)} of its value`,
        body: `<p>The head's output is a weighted average of the values. Key ${j} adds α v. Its part of the output's length is its projection onto the direction of o; the parts of all keys add up exactly to ‖o‖ (negative parts point away from o).</p>`,
        tex: [R`\alpha_{${i},${j}}\mathbf v_{${j}}=${n3(k.alpha)}\,\mathbf v_{${j}},\qquad \lVert\alpha_{${i},${j}}\mathbf v_{${j}}\rVert=${n3(k.cNorm)}`, R`\text{part}_{${j}}=\frac{(\alpha_{${i},${j}}\mathbf v_{${j}})\cdot\mathbf o_{${i}}}{\lVert\mathbf o_{${i}}\rVert}=${n3(k.part)}`],
        rows: [['weight α', F(k.alpha, 3)], ['‖v‖', F(k.vNorm, 3)], ['part of ‖o‖', F(k.part, 3)], ['all parts together', `${F(e.partsSum, 4)} = ‖o‖ = ${F(e.oNorm, 4)}`]],
        mini: barRows([['v_' + j, k.v, C.teal, 'v'], ['α·v_' + j, k.contrib, C.green, 'v'], ['o_' + i, e.out, hc, 'v']])
      };
    }
    function oCard(e) {
      const C = PG.col(), i = e.i;
      return {
        kicker: `Block ${e.l + 1} · head ${e.h + 1} · query ${i}`, color: C.green, title: `The head's output at position ${i}: a weighted average of the values`,
        body: `<p>Add up the weighted values of all keys. Because the weights add to 1, o is an average: it is pulled toward the values of the keys with the largest weights.</p>`,
        tex: [R`\mathbf o_{${i}}=\sum_{j}\alpha_{${i},j}\mathbf v_j,\qquad \sum_j\alpha_{${i},j}=${e.alphaSum.toFixed(6)}`, R`\lVert\mathbf o_{${i}}\rVert=${n3(e.oNorm)}=\sum_j\text{part}_j=${n3(e.partsSum)}`],
        rows: [['key j (token)', 'weight α → part']].concat(e.keys.map(k => [`${k.j} (${esc(tokL(k.j))})`, k.masked ? 'masked' : `${F(k.alpha, 3)} → ${F(k.part, 3)}`])).concat([['largest |Σ α v − o|', e.maxDiff ? e.maxDiff.toExponential(1) : '0']]),
        mini: barRows([['o_' + i, e.out, C.green]])
      };
    }
    function mhCard(e) {
      const C = PG.col(), i = e.i, H = e.heads.length;
      return {
        kicker: `Block ${e.l + 1} · position ${i}`, color: C.blue, title: `${H} head${H > 1 ? 's' : ''} side by side, then W_O and the residual`,
        body: `<p>Every head computes its own ${e.dk}-number output for position ${i}. The outputs are concatenated into ${e.concat.length} numbers, mixed by the output matrix W<sub>O</sub> plus a bias, and added to the vector x that entered the block (the residual stream). Click a head box in the diagram to follow that head.</p>`,
        tex: [R`\mathbf a_{${i}}=\big[\mathbf o^{(1)}_{${i}};\dots;\mathbf o^{(${H})}_{${i}}\big]W_O+\mathbf b_O`, R`\mathbf x_{${i}}\leftarrow\mathbf x_{${i}}+\mathbf a_{${i}}:\quad \lVert\mathbf x\rVert\ ${n3(norm(e.xin), 2)}\to${n3(norm(e.after), 2)}`],
        rows: e.heads.map((v, h) => [`‖o‖ of head ${h + 1}`, F(norm(v), 3)]).concat([['‖concatenation‖', F(norm(e.concat), 3)], ['‖a‖ after W_O', F(norm(e.attOut), 3)], ['‖x‖ before', F(norm(e.xin), 3)], ['‖x‖ after', F(norm(e.after), 3)]]),
        mini: barRows(e.heads.map((v, h) => [`head ${h + 1}`, v, headCol(C, h), 'o']).concat([['a', e.attOut, C.slate]]))
      };
    }
    function stageCard(k, e) {
      const C = PG.col(), i = e.i, dk = e.dk, inL = tk().inLabels, keyRows = fn => e.keys.map(kk => [`key ${kk.j} (${esc(inL[kk.token])})`, fn(kk)]);
      let c;
      if (k === 0) { const Y = cur.f.layers[e.l].ln1.Y, d = cur.f.d; c = { title: 'Every position\'s vector is layer-normed first', body: `<p>${e.l ? 'In block 2 each vector is the residual stream after block 1.' : 'In block 1 each vector is the token embedding plus the position vector.'} Layer norm (LN) gives each one mean 0 and variance 1, then a learned gain and bias. Queries, keys and values are all made from these vectors x̃.</p>`, tex: R`\tilde{\mathbf x}_j=\mathrm{LN}_1(\mathbf x_j),\quad j=0,\dots,${e.n - 1}`, rows: e.keys.map(kk => [`position ${kk.j} (${esc(inL[kk.token])})`, `‖x̃‖ = ${F(norm(rowOf(Y, kk.j, d)), 3)}`]) }; }
      else if (k === 1) c = qCard(e);
      else if (k === 2) c = { title: 'Every position gets a key and a value', body: `<p>Two more matrices of this head turn every x̃ into a key k (what the position offers to be found by) and a value v (what it hands over if a query picks it). Each has d<sub>k</sub> = ${dk} numbers.</p>`, tex: R`\mathbf k_j=\tilde{\mathbf x}_jW_K^{(${e.h + 1})},\quad \mathbf v_j=\tilde{\mathbf x}_jW_V^{(${e.h + 1})}`, rows: keyRows(kk => `‖k‖ ${F(kk.kNorm, 3)}, ‖v‖ ${F(kk.vNorm, 3)}`) };
      else if (k === 3) c = { title: `Query ${i} meets every key`, body: `<p>Each score is a dot product: large when q and k point the same way. Dividing by √d<sub>k</sub> = √${dk} = ${F(Math.sqrt(dk), 2)} keeps the scores in a range where the softmax does not saturate.</p>`, tex: R`s_{${i},j}=\frac{\mathbf q_{${i}}\cdot\mathbf k_j}{\sqrt{${dk}}}`, rows: keyRows(kk => (kk.masked ? `q·k = ${F(kk.dot, 3)} (masked next)` : `q·k = ${F(kk.dot, 3)} → s = ${F(kk.score, 3)}`)) };
      else if (k === 4) c = e.causal ? { title: `Keys after position ${i} are masked`, body: `<p>A decoder may not look ahead, so the scores of the ${e.n - 1 - i} later key${e.n - 1 - i === 1 ? '' : 's'} become −∞. After the softmax their weights are exactly 0.</p>`, tex: R`s_{${i},j}\leftarrow s_{${i},j}+M_{${i},j},\quad M_{${i},j}=\begin{cases}0&j\le ${i}\\-\infty&j>${i}\end{cases}`, rows: keyRows(kk => (kk.masked ? 'masked: −∞' : 'kept')) }
        : { title: 'No mask in this model', body: '<p>This model reads the whole sequence at once (bidirectional), so M = 0 and every key keeps its score. Tick "Causal mask" under Model to train a decoder-style model.</p>', tex: R`M_{${i},j}=0\ \text{ for every } j` };
      else if (k === 5) { let Z = 0; e.keys.forEach(kk => { if (!kk.masked) Z += Math.exp(kk.score); }); c = { title: `Softmax turns ${e.allowed} score${e.allowed > 1 ? 's' : ''} into weights that add to 1`, body: '<p>Exponentiate each score (so every weight is positive), then divide by the total (so they add to 1). The largest score gets the largest weight, and big gaps between scores make the weights more lopsided.</p>', tex: [R`\alpha_{${i},j}=\frac{e^{s_{${i},j}}}{\sum_{j'}e^{s_{${i},j'}}},\quad \sum_{j'}e^{s_{${i},j'}}=${n3(Z)}`, R`\sum_j\alpha_{${i},j}=${e.alphaSum.toFixed(6)}`], rows: keyRows(kk => (kk.masked ? '0 (masked)' : `e^s = ${F(Math.exp(kk.score), 3)} → α = ${F(kk.alpha, 3)}`)) }; }
      else if (k === 6) c = { title: 'Each value is scaled by its weight', body: '<p>Key j hands over α v. Its part of the output\'s length is its projection onto the direction of the output o; the parts add up exactly to ‖o‖.</p>', tex: R`\text{part}_j=\frac{(\alpha_{${i},j}\mathbf v_j)\cdot\mathbf o_{${i}}}{\lVert\mathbf o_{${i}}\rVert}`, rows: keyRows(kk => `‖α v‖ ${F(kk.cNorm, 3)}, part ${F(kk.part, 3)}`) };
      else if (k === 7) c = oCard(e);
      else c = mhCard(e);
      c.kicker = `Step ${k + 1} of ${STAGES.length} · ${STAGES[k][1]}`; c.color = c.color || headCol(C, e.h);
      return c;
    }
    function sdCard(j) {
      const d = sdData(), a = d.eA.keys[j], b = d.eB.keys[j]; if (!a || !b) return stale();
      const C = PG.col(), i = st.qi;
      return {
        kicker: `Showdown · query ${i}, key ${j}`, color: C.purple, title: `Key ${j} (token ${esc(tokL(j))}): ${pct(a.alpha)} in A, ${pct(b.alpha)} in B`,
        body: `<p>The same query and the same key. A is the model as trained; ${d.nameB}. Each side's weight is its softmax over its own row of scores.</p>`,
        tex: [R`\text{A: } s=${tn(a.score)},\ \alpha=${n3(a.alpha)}`, R`\text{B: } s=${tn(b.score)},\ \alpha=${n3(b.alpha)}`],
        rows: [['', 'A · B'], ['dot product q·k', `${F(a.dot, 3)} · ${F(b.dot, 3)}`], ['score s', `${a.masked ? '−∞' : F(a.score, 3)} · ${b.masked ? '−∞' : F(b.score, 3)}`], ['weight α', `${F(a.alpha, 3)} · ${F(b.alpha, 3)}`], ['row entropy (nats)', `${F(d.cmp.entA, 3)} · ${F(d.cmp.entB, 3)}`], ['total variation distance of the rows', F(d.cmp.tv, 3)]]
      };
    }
    function pdCard(p) {
      if (p >= st.T) return stale();
      const d = sdData(), C = PG.col(), t = tk(), oL = t.outLabels(st.T), y = t.target(x)[p], qa = d.fA.probs[p], qb = d.fB.probs[p], ka = PGM.argmax(qa), kb = PGM.argmax(qb);
      const top = q => q.map((v, c) => [v, c]).sort((u, w) => w[0] - u[0]).slice(0, 3).map(([v, c]) => `${oL[c]} ${F(v, 3)}`).join(', ');
      return {
        kicker: `Showdown · prediction at position ${p}`, color: ka === kb ? C.green : C.purple, title: ka === kb ? `A and B both predict ${oL[ka]}` : `A predicts ${oL[ka]}, B predicts ${oL[kb]}`,
        body: `<p>${y >= 0 ? `The target is ${oL[y]}.` : 'This position is not scored.'} The change in B ripples through every later layer, so a prediction can change even where the attention row of one head barely moves.</p>`,
        rows: [['A: top 3', top(qa)], ['B: top 3', top(qb)]].concat(y >= 0 ? [['loss −log p(target): A · B', `${F(-Math.log(Math.max(qa[y], 1e-300)), 3)} · ${F(-Math.log(Math.max(qb[y], 1e-300)), 3)}`]] : [])
      };
    }
    function boxCard(id) {
      if (id.startsWith('sd')) return sdCard(+id.slice(2));
      if (id.startsWith('pd')) return pdCard(+id.slice(2));
      if (id.startsWith('q:')) return { kicker: 'Attention map', title: `Click to make position ${+id.slice(2)} the query`, body: '<p>Each row of the map is one query. Click a row to follow that query through the diagram.</p>' };
      const e = qx();
      if (id.startsWith('st:')) { const k = +id.slice(3); return k >= 0 && k < STAGES.length ? stageCard(k, e) : stale(); }
      const j = keyOf(id);
      if (j >= st.T) return stale();
      let c;
      if (id === 'x') c = xCard(e);
      else if (id === 'q') c = qCard(e);
      else if (/^t\d/.test(id)) c = j === e.i ? xCard(e) : tokCard({ i: j });
      else if (/^k\d/.test(id)) c = kCard(e, j);
      else if (/^[sam]\d/.test(id)) c = cellCard({ kind: 'cell', l: st.fl, h: st.fh, i: st.qi, j });
      else if (/^c\d/.test(id)) c = cCard(e, j);
      else if (id === 'sum' || id === 'o' || id === 'tot') c = oCard(e);
      else if (/^hd\d/.test(id) || id === 'cat' || id === 'wo' || id === 'res') c = mhCard(e);
      else return null;
      if (c && st.mix === 'story') { const k = stageOf(id); if (k >= 0) c.kicker = `Step ${k + 1} of ${STAGES.length} · ` + (c.kicker || ''); }
      return c;
    }
    function mixIdle() {
      if (!tr || !cur.f) return null;
      if (guessing()) return { kicker: 'Guess first', title: 'Make your guess', body: '<p>The Inspector opens after you guess. Choose a key in the panel. You can change the query (click a token in the strip), the block or the head first.</p>' };
      if (st.mix === 'showdown') {
        const c = { kicker: 'Showdown', title: 'Two settings: the same weights, the same input', body: '<p>A is the model as trained. B changes one thing at inference time: no √d<sub>k</sub> scaling, the mask flipped, a softmax temperature τ, or another head. Nothing is retrained. Click a key row or a prediction in the panel to compare its numbers.</p>', tex: R`\boldsymbol\alpha=\mathrm{softmax}\Big(\frac{QK^{\top}}{\sqrt{d_k}\,\tau}+M\Big)` };
        if (st.rv === 'head') { const d = sdData(), pt = patterns(); c.rows = [[`A: block ${st.fl + 1}, head ${st.fh + 1}`, esc(pt[st.fl][st.fh].label)], [`B: block ${d.lB + 1}, head ${d.hB + 1}`, esc(pt[d.lB][d.hB].label)]]; c.foot = `What each head does on average over ${NPAT} evaluation sequences.`; }
        return c;
      }
      const c = oCard(qx());
      c.foot = 'Click any box in the diagram, a cell of the map or a bar of the output to see its math.' + (st.mix === 'story' ? ' Press Replay or Step › to replay the computation one stage at a time.' : '');
      return c;
    }

    /* ---------- Inspector ---------- */
    // rows of small bar charts: [[label, vector, color, scale group]]
    function barRows(rows) {
      return (ctx, w, h) => {
        const C = PG.col(), lw = 64, rh = h / rows.length, mx = {};
        rows.forEach(r => { const g = r[3] || r[0]; mx[g] = Math.max(mx[g] || 1e-9, ...r[1].map(Math.abs)); });
        rows.forEach(([lab, v, col, g], k) => {
          const y0 = k * rh, mid = y0 + rh / 2, bw = (w - lw - 6) / v.length, s = (rh / 2 - 2) / mx[g || lab];
          PG.text(ctx, lab, 4, mid, { C, size: 10.5, color: C.ink2 });
          ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(lw, mid); ctx.lineTo(w - 4, mid); ctx.stroke();
          ctx.fillStyle = col;
          v.forEach((t, q) => { const hh = t * s; ctx.fillRect(lw + q * bw + 0.5, hh > 0 ? mid - hh : mid, Math.max(1, bw - 1), Math.abs(hh)); });
        });
      };
    }
    const tokL = i => tk().inLabels[x[i]];
    const stale = () => ({ title: 'Selection out of date', body: '<p>The model or the sequence changed. Click something in the picture again.</p>' });
    const focusTok = () => (editPos >= 0 ? editPos : 0);

    function cellCard(s) {
      const f = cur.f, n = st.T;
      if (s.l >= st.L || s.h >= st.H || s.i >= n || s.j >= n) return stale();
      const C = PG.col(), col = headCol(C, s.h), e = A.explainCell(f, s.l, s.h, s.i, s.j), i = s.i, j = s.j;
      const kicker = `Block ${s.l + 1} · head ${s.h + 1} · query ${i}, key ${j}`;
      const rows = [['key j′ (token)', 'score s → weight α']].concat(e.scores.map((sc, jj) => {
        const m = f.causal && jj > i, hi = jj === j;
        const v = m ? 'masked (−∞ → 0)' : `${F(sc, 2)} → ${F(e.alphas[jj], 3)}`;
        return [`${hi ? `<span class="at-hi" style="--c:${col}">` : ''}${jj} (${esc(tokL(jj))})${hi ? '</span>' : ''}`, hi ? `<span class="at-hi" style="--c:${col}">${v}</span>` : v];
      }));
      const ent = [['row entropy', `${F(e.entropy, 3)} nats (max ln ${f.causal ? i + 1 : n} = ${F(e.maxEntropy, 3)})`]];
      if (ns()) { const e1 = A.explainCell(cur.f1, s.l, s.h, i, j); ent.push(['with the √d_k scaling', `${F(e1.entropy, 3)} nats, α = ${F(e1.alpha, 3)}`]); }
      if (e.masked) return { kicker, color: col, title: `Masked: position ${i} cannot see position ${j}`, body: `<p>The causal mask lets each position attend only to itself and earlier positions, as a decoder must when it generates text left to right. Key ${j} comes after query ${i}, so its score is set to \\(-\\infty\\) before the softmax and its weight is exactly 0.</p>`, tex: R`s_{${i},${j}}=-\infty\ \Rightarrow\ \alpha_{${i},${j}}=\frac{e^{-\infty}}{\sum_{j'\le ${i}}e^{s_{${i},j'}}}=0`, rows: rows.concat(ent) };
      let mxs = -Infinity; e.scores.forEach(v => { if (v > mxs) mxs = v; });
      let Z = 0; e.scores.forEach(v => { if (v !== -Infinity && v !== null) Z += Math.exp(v); });
      const rank = 1 + e.alphas.filter(a => a > e.alpha).length;
      const wsum = e.alphas.reduce((sum, a, jj) => sum + a * norm(e.values[jj]), 0), contribShare = wsum > 1e-12 ? norm(e.contrib) / wsum : 0;
      const prod = e.q.map((t, k) => t * e.k[k]);
      return {
        kicker, color: col,
        title: `Position ${i} gives ${pct(e.alpha)} of its attention to position ${j}`,
        body: `<p>Query: position ${i} (token ${esc(tokL(i))}). Key: position ${j} (token ${esc(tokL(j))}). Each head has d<sub>k</sub> = ${e.dk} numbers per query, key and value.</p>`,
        tex: [
          ns() ? R`s_{${i},${j}}=\mathbf q_{${i}}\cdot\mathbf k_{${j}}=${n3(e.dot)}\quad(\text{not divided by }\sqrt{${e.dk}})` : R`s_{${i},${j}}=\frac{\mathbf q_{${i}}\cdot\mathbf k_{${j}}}{\sqrt{d_k}}=\frac{${n3(e.dot)}}{\sqrt{${e.dk}}}=${n3(e.scaled)}`,
          R`\alpha_{${i},${j}}=\frac{e^{s_{${i},${j}}}}{\sum_{j'}e^{s_{${i},j'}}}=\frac{${n3(Math.exp(e.scaled))}}{${n3(Z)}}=${n3(e.alpha)}`,
          R`\mathbf o_{${i}}=\sum_{j'}\alpha_{${i},j'}\mathbf v_{j'},\quad \lVert\alpha_{${i},${j}}\mathbf v_{${j}}\rVert=${n3(norm(e.contrib))},\ \lVert\mathbf o_{${i}}\rVert=${n3(norm(e.out))}`
        ],
        steps: [
          `The query \\(\\mathbf q_{${i}}\\) (what position ${i} is looking for) meets the key \\(\\mathbf k_{${j}}\\) (what position ${j} offers). Their dot product adds up the products in the third row of bars: ${F(e.dot, 3)}.`,
          ns() ? `Without the division by \\(\\sqrt{${e.dk}}\\) = ${F(Math.sqrt(e.dk), 2)} every score in the row is ${F(Math.sqrt(e.dk), 2)} times larger, so the softmax is sharper than the one the model was trained with.` : `Dividing by \\(\\sqrt{${e.dk}}\\) = ${F(Math.sqrt(e.dk), 2)} keeps the scores of a ${e.dk}-number dot product in a range where the softmax does not saturate.`,
          `The softmax over the whole row (the table) makes the weights positive and adds them to 1. Key ${j} ranks ${rank} of ${f.causal ? i + 1 : n}.`,
          `The head's output for position ${i} is the weighted average of the value vectors; key ${j} brings \\(\\alpha_{${i},${j}}\\mathbf v_{${j}}\\) (fifth row of bars), about ${pct(Math.min(1, contribShare))} of the total weighted length.`
        ],
        rows: rows.concat(ent),
        mini: barRows([['q_' + i, e.q, col, 'qk'], ['k_' + j, e.k, C.slate, 'qk'], ['q ⊙ k', prod, C.purple], ['v_' + j, e.v, C.teal, 'v'], ['α·v_' + j, e.contrib, col, 'v'], ['o_' + i, e.out, C.green, 'v']]),
        foot: 'Bars: one per dimension of the head (positive up). q and k share a scale; v, α·v and o share another.'
      };
    }

    function tokCard(s) {
      const f = cur.f; if (s.i >= st.T) return stale();
      const C = PG.col(), e = A.explainToken(f, s.i), i = s.i, c = tr.m.cfg;
      const posTxt = st.pos === 'none' ? 'There is no position vector, so the model cannot tell where the token sits.' : st.pos === 'sin' ? 'The position vector is the fixed sinusoidal pattern for position ' + i + '.' : 'The position vector is learned, one per position.';
      const rows = [['‖e‖ token embedding', F(norm(e.emb), 3)], ['‖p‖ position vector', F(norm(e.pos), 3)]];
      const tex = [R`\mathbf x^{(0)}_{${i}}=\mathbf e_{${esc(tokL(i))}}+\mathbf p_{${i}}`];
      const bars = [['e', e.emb, C.blue, 'x'], ['p', e.pos, C.gold, 'x'], ['x⁰', e.x0, C.slate, 'x']];
      e.blocks.forEach((b, l) => {
        rows.push([`block ${l + 1}: ‖attention output‖`, F(norm(b.attOut), 3)], [`block ${l + 1}: ‖MLP output‖`, F(norm(b.mlpOut), 3)]);
        tex.push(R`\mathbf x^{(${l + 1})}=\underbrace{\mathbf x^{(${l})}}_{${n3(norm(b.ln1.xin), 2)}}+\underbrace{\mathrm{Attn}}_{${n3(norm(b.attOut), 2)}}+\underbrace{\mathrm{MLP}}_{${n3(norm(b.mlpOut), 2)}}`);
        bars.push([`+attn ${l + 1}`, b.afterAtt, C.purple, 'x'], [`+MLP ${l + 1}`, b.afterMlp, C.teal, 'x']);
      });
      const k = PGM.argmax(e.probs), outL = tk().outLabels(st.T);
      rows.push(['prediction here', `${outL[k]} (${pct(e.probs[k])})`]);
      return {
        kicker: `Token at position ${i}`, color: C.blue,
        title: `Token ${esc(tokL(i))} at position ${i}: its path through the model`,
        body: `<p>Its vector starts as the token embedding plus the position vector. ${posTxt} Each sublayer then <i>adds</i> its output to this vector, the residual stream; nothing is overwritten. Numbers under the braces are lengths.</p>`,
        tex, rows,
        mini: barRows(bars),
        foot: `${c.d} bars per row, one per dimension of the stream, all on one scale. ${editPos === i ? 'Editing this position: type a digit or click a chip under the strip.' : 'Click the token in the strip to edit it.'}`
      };
    }

    function predCard(s) {
      const f = cur.f; if (s.i >= st.T) return stale();
      const C = PG.col(), e = A.explainToken(f, s.i), i = s.i, t = tk(), outL = t.outLabels(st.T), y = t.target(x)[i], k = PGM.argmax(e.probs), sc = y >= 0;
      const top = e.probs.map((p, c) => [p, c]).sort((a, b) => b[0] - a[0]).slice(0, 4);
      const lastL = st.L - 1, looks = [];
      for (let h = 0; h < st.H; h++) { const a = f.layers[lastL].att[h].subarray(i * st.T, (i + 1) * st.T); let b = 0; for (let j = 1; j < st.T; j++) if (a[j] > a[b]) b = j; looks.push([`head ${h + 1} looks hardest at`, `position ${b} (${esc(tokL(b))}), α = ${F(a[b], 2)}`]); }
      const tex = [R`\mathbf z_{${i}}=W_{\text{out}}^{\top}\,\mathrm{LN}(\mathbf x_{${i}})+\mathbf b,\qquad p(c)=\frac{e^{z_c}}{\sum_{c'}e^{z_{c'}}}`, R`p(${outL[k]})=\frac{e^{${n3(e.logits[k], 2)}}}{\sum_{c'}e^{z_{c'}}}=${n3(e.probs[k])}`];
      if (sc) tex.push(R`\text{loss}_{${i}}=-\log p(${outL[y]})=${n3(-Math.log(Math.max(e.probs[y], 1e-300)))}`);
      return {
        kicker: `Prediction at position ${i}`, color: !sc ? C.slate : k === y ? C.green : C.rose,
        title: !sc ? `Predicts ${outL[k]} (this position is not scored)` : k === y ? `Predicts ${outL[k]}: right` : `Predicts ${outL[k]}, but the target is ${outL[y]}`,
        body: `<p>The final layer norm rescales the stream at position ${i}; the output layer turns it into one score z per possible answer, and softmax turns the scores into probabilities.${sc ? '' : ' In the induction task only the positions whose next token is fixed by the first copy are scored.'}</p>`,
        tex,
        rows: top.map(([p, c]) => [`${outL[c]}${c === y ? ' (target)' : ''}`, `<span class="at-bar" style="--c:${c === k ? (sc && k !== y ? C.rose : C.green) : C.slate};width:${(p * 6).toFixed(2)}em"></span>${p.toFixed(3)}`]).concat(looks),
        mini: (ctx, w, h) => {
          const n = e.probs.length, bw = (w - 20) / n;
          e.probs.forEach((p, c) => { const hh = (h - 30) * p; ctx.fillStyle = c === k ? (sc && k !== y ? C.rose : C.green) : PG.rgba(C.ink2, 0.45); ctx.fillRect(10 + c * bw + 1, h - 16 - hh, bw - 2, hh); PG.text(ctx, outL[c], 10 + (c + 0.5) * bw, h - 7, { C, size: 10, mono: true, align: 'center', color: c === y ? C.ink : C.ink2, bold: c === y }); });
          PG.text(ctx, 'probability of each answer' + (sc ? ' (target in bold)' : ''), 10, 8, { C, size: 10.5, color: C.ink2 });
        }
      };
    }

    function headCard(s) {
      if (s.l >= st.L || s.h >= st.H) return stale();
      const C = PG.col(), col = headCol(C, s.h), r = patterns()[s.l][s.h], n = st.T, ind = st.task === 'induction', Pp = ind ? A.TASKS.induction.period(n) : 0;
      const rows = [['own position (diagonal)', pct(r.self)], ['mirrored position (anti-diagonal)', pct(r.mirror)], ['previous position', pct(r.prev)], ['first position', pct(r.first)]];
      if (ind) rows.push([`${Pp - 1} positions back`, pct(r.back)]);
      rows.push(['keys with the same token', pct(r.same)]);
      if (r.srcN && st.task !== 'count') rows.push(['keys holding the answer token', pct(r.source)]);
      rows.push(['spread: entropy ÷ maximum', F(r.uniformity, 2)]);
      const tpl = { self: (i, j) => i === j, mirror: (i, j) => j === n - 1 - i, prev: (i, j) => j === Math.max(0, i - 1), first: (i, j) => j === 0, back: (i, j) => j === i - Pp + 1 }[r.best];
      return {
        kicker: `Block ${s.l + 1} · head ${s.h + 1}`, color: col,
        title: `This head ${r.label}`,
        body: `<p>Its attention is averaged over ${NPAT} evaluation sequences${ns() ? ' (without the √d<sub>k</sub> scaling)' : ''} and compared with simple patterns. Each number is the average attention a query gives to that kind of key${st.task === 'induction' ? ' (on the scored positions)' : ''}. A score near 100% means the head does that one thing.</p>`,
        tex: R`\bar\alpha_{ij}=\frac1N\sum_{s=1}^{N}\alpha^{(s)}_{ij},\qquad \text{score}=\frac1n\sum_i\sum_{j\in\text{pattern}(i)}\alpha_{ij}`,
        rows,
        mini: (ctx, w, h) => {
          const cs = Math.min((h - 10) / n, (w - 20) / n), ox = (w - cs * n) / 2, oy = 5;
          for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const a = r.mean[i * n + j] || 0; ctx.fillStyle = cur.f.causal && j > i ? C.sunk : PG.mix(C.surface, col, Math.pow(a, 0.75)); ctx.fillRect(ox + j * cs, oy + i * cs, cs, cs); }
          if (tpl && r.bestScore >= 0.45 && r.uniformity <= 0.85) { ctx.strokeStyle = C.ink; ctx.lineWidth = 1.3; ctx.setLineDash([3, 2]); for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (tpl(i, j)) ctx.strokeRect(ox + j * cs + 1, oy + i * cs + 1, cs - 2, cs - 2); ctx.setLineDash([]); }
          ctx.strokeStyle = C.line; ctx.strokeRect(ox, oy, cs * n, cs * n);
        },
        foot: 'The mini map is the average attention (rows: queries, columns: keys). Dashed squares: the pattern named in the title.'
      };
    }

    function curveCard(s) {
      const r = tr.hist[s.k]; if (!r) return stale();
      const C = PG.col(), V = tr.m.cfg.vout;
      return {
        kicker: `Training step ${r.s}`, color: C.blue,
        title: `Step ${r.s}: loss ${F(r.loss, 3)}, ${(100 * r.acc).toFixed(1)}% of tokens right`,
        body: `<p>The loss is the average cross-entropy on 100 evaluation sequences that are never used for training (each step trains on 32 fresh random sequences, so the model cannot memorize). A model that guesses uniformly scores ln ${V} = ${F(Math.log(V), 3)}.</p>`,
        tex: R`\mathcal L=-\frac1N\sum_{\text{scored }(s,i)}\log p_\theta\big(y^{(s)}_i\mid x^{(s)}\big)=${n3(r.loss)}`,
        rows: [['evaluation loss', F(r.loss, 4)], ['last training batch loss', F(r.train, 4)], ['token accuracy', (100 * r.acc).toFixed(1) + '%'], ['whole sequences right', (100 * r.seqAcc).toFixed(1) + '%'], ['chance loss ln ' + V, F(Math.log(V), 4)]]
      };
    }

    function conceptCard(id) {
      const C = PG.col(), f = cur.f, c = tr.m.cfg, i = focusTok(), e = A.explainToken(f, i);
      const cfgRows = [['sequence length n', c.T], ['width d_model', c.d], ['heads × d_k', `${c.H} × ${c.dk}`], ['blocks', c.L], ['mask', c.causal ? 'causal' : 'none (bidirectional)'], ['positions', { learned: 'learned', sin: 'sinusoidal', none: 'none' }[c.pos]], ['trainable weights', tr.m.nParams().toLocaleString()]];
      if (id === 'attention') return {
        kicker: 'Scaled dot-product attention', color: C.blue, title: 'Every position asks every other position a question',
        body: `<p>Each position makes a query \\(\\mathbf q\\), a key \\(\\mathbf k\\) and a value \\(\\mathbf v\\) from its vector (three learned matrices). The query of position i is compared with every key by a dot product; a softmax turns the scores into weights that add to 1; the output is the weighted average of the values. ${c.causal ? 'The causal mask M adds −∞ above the diagonal, so no position sees the future.' : 'Here M = 0: every position sees the whole sequence.'}</p>`,
        tex: [R`\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\Big(\frac{QK^{\top}}{\sqrt{d_k}}+M\Big)V`, R`Q=XW_Q,\ K=XW_K,\ V=XW_V,\qquad M_{ij}=\begin{cases}0 & ${c.causal ? R`j\le i` : R`\text{all } j`}\\-\infty & ${c.causal ? R`j>i` : R`\text{never}`}\end{cases}`],
        rows: cfgRows,
        foot: 'Press Train, then click any cell of a heat map to follow one weight from q and k to the output. Click a token, a prediction, a head title or the curves for more.'
      };
      if (id === 'multihead') {
        const b = e.blocks[0];
        return {
          kicker: 'Multi-head attention', color: C.orange, title: `${c.H} head${c.H > 1 ? 's' : ''} side by side, then one projection`,
          body: `<p>Each head runs its own attention on its own ${c.dk}-number slice of Q, K and V, so different heads can look for different things. Their outputs are concatenated back to ${c.d} numbers and mixed by the output matrix \\(W_O\\). Below: position ${i} in block 1.</p>`,
          tex: [R`\mathrm{MultiHead}(X)=\big[\,\mathbf o^{(1)}\,;\dots;\,\mathbf o^{(${c.H})}\big]\,W_O+\mathbf b_O`, R`\mathbf o^{(h)}=\mathrm{Attention}\big(XW_Q^{(h)},XW_K^{(h)},XW_V^{(h)}\big)\in\mathbb R^{${c.dk}}`],
          rows: b.heads.map((v, h) => [`‖o<sup>(${h + 1})</sup>‖ head ${h + 1}`, F(norm(v), 3)]).concat([['‖concatenation‖', F(norm(b.concat), 3)], ['‖after W_O‖', F(norm(b.attOut), 3)]]),
          mini: barRows(b.heads.map((v, h) => [`head ${h + 1}`, v, headCol(C, h), 'o']).concat([['× W_O', b.attOut, C.slate]]))
        };
      }
      if (id === 'layernorm') {
        const b = e.blocks[0].ln1, g = tr.m.by['L0.ln1.g'].w;
        return {
          kicker: 'Layer normalization', color: C.teal, title: 'Rescale each vector to mean 0 and variance 1, then a learned gain and bias',
          body: `<p>Before attention and before the MLP (multilayer perceptron), each position's vector is normalized on its own: subtract its mean, divide by its standard deviation. This keeps the numbers in a steady range however large the residual stream grows. Below: position ${i} entering block 1.</p>`,
          tex: [R`\mathrm{LN}(\mathbf x)=\mathbf g\odot\frac{\mathbf x-\mu}{\sqrt{\sigma^2+\epsilon}}+\mathbf b`, R`\mu=${n3(b.mu)},\quad \sigma^2=${n3(b.v)},\quad \epsilon=10^{-5}`],
          rows: [['mean of the gains g', F(g.reduce((s, t) => s + t, 0) / g.length, 3)], ['‖x‖ before', F(norm(b.xin), 3)], ['‖x̂‖ normalized (= √d)', F(norm(b.xhat), 3)], ['‖LN(x)‖ after gain and bias', F(norm(b.y), 3)]],
          mini: barRows([['x', b.xin, C.slate, 'a'], ['x̂', b.xhat, C.teal, 'b'], ['LN(x)', b.y, C.blue, 'b']])
        };
      }
      if (id === 'residual') {
        const steps = [['x⁰', e.x0]]; e.blocks.forEach((b, l) => steps.push([`+attn ${l + 1}`, b.afterAtt], [`+MLP ${l + 1}`, b.afterMlp]));
        return {
          kicker: 'The residual stream', color: C.purple, title: 'Each sublayer adds to the stream; nothing is overwritten',
          body: `<p>The vector of each position flows straight from the embedding to the output. Attention and the MLP read a normalized copy and add their result back. This "pre-norm" design lets gradients flow straight through the additions, which is why deep transformers train. Below: position ${i}.</p>`,
          tex: [R`\mathbf x\leftarrow\mathbf x+\mathrm{Attn}\big(\mathrm{LN}_1(\mathbf x)\big)`, R`\mathbf x\leftarrow\mathbf x+\mathrm{MLP}\big(\mathrm{LN}_2(\mathbf x)\big),\qquad \mathrm{MLP}(\mathbf a)=W_2\,\mathrm{GELU}(W_1\mathbf a+\mathbf b_1)+\mathbf b_2`],
          rows: steps.map(([t, v]) => [`‖${t}‖`, F(norm(v), 3)]),
          mini: barRows(steps.map(([t, v], k) => [t, v, [C.slate, C.purple, C.teal][k === 0 ? 0 : 2 - (k % 2)], 'x'])),
          foot: 'GELU: Gaussian error linear unit, a smooth version of the ReLU (rectified linear unit).'
        };
      }
      if (id === 'position') {
        const tab = []; for (let t = 0; t < c.T; t++) tab.push(Array.from(tr.m.posRow(t)));
        return {
          kicker: 'Positional information', color: C.gold, title: c.pos === 'none' ? 'No positions: attention is order-blind' : c.pos === 'sin' ? 'Sinusoidal positions: fixed waves of different speeds' : 'Learned positions: one trained vector per position',
          body: `<p>Attention compares contents only. Without position vectors, and without a mask, shuffling the input just shuffles the outputs the same way (the model is permutation-equivariant), so it cannot reverse or sort. Position vectors added to the embeddings break this symmetry. A causal mask also leaks position: position i sees exactly i + 1 tokens.</p>`,
          tex: c.pos === 'sin' ? [R`p_{i,2k}=\sin\!\big(i/10000^{2k/d}\big),\quad p_{i,2k+1}=\cos\!\big(i/10000^{2k/d}\big)`] : c.pos === 'learned' ? [R`\mathbf x^{(0)}_i=\mathbf e_{x_i}+\mathbf p_i,\quad \mathbf p_i \text{ trained with the rest}`] : [R`\mathbf x^{(0)}_i=\mathbf e_{x_i}\ \Rightarrow\ f(\pi x)=\pi f(x)\ \text{for every permutation }\pi\ (\text{no mask})`],
          rows: [['current setting', { learned: 'learned', sin: 'sinusoidal', none: 'none' }[c.pos]], ['mask', c.causal ? 'causal (leaks position)' : 'none']],
          mini: c.pos === 'none' ? null : (ctx, w, h) => {
            const mx = Math.max(1e-9, ...tab.flat().map(Math.abs)), cw = (w - 40) / c.d, ch = (h - 16) / c.T;
            tab.forEach((r, t) => { PG.text(ctx, 'p' + t, 4, 8 + (t + 0.5) * ch, { C, size: 10, color: C.ink2 }); r.forEach((v, k) => { ctx.fillStyle = v >= 0 ? PG.mix(C.surface, C.gold, v / mx) : PG.mix(C.surface, C.blue, -v / mx); ctx.fillRect(30 + k * cw, 8 + t * ch, cw + 0.5, ch - 1); }); });
          }
        };
      }
      // scaling
      const ents = [];
      const f0 = ns() ? cur.f1 : cur.f, fu = tr.m.forward(x, { noScale: true });
      for (let l = 0; l < c.L; l++) for (let h = 0; h < c.H; h++) {
        let a = 0, b = 0;
        for (let q = 0; q < c.T; q++) { a += A.entropy(Array.from(f0.layers[l].att[h].subarray(q * c.T, (q + 1) * c.T))); b += A.entropy(Array.from(fu.layers[l].att[h].subarray(q * c.T, (q + 1) * c.T))); }
        ents.push([`block ${l + 1} head ${h + 1}: entropy`, `${F(a / c.T, 2)} → ${F(b / c.T, 2)} nats`]);
      }
      return {
        kicker: 'Why divide by √d_k', color: C.rose, title: 'Without the scaling the softmax saturates',
        body: `<p>If the entries of q and k have variance 1, their dot product over d<sub>k</sub> = ${c.dk} numbers has variance ${c.dk}. Large scores push the softmax toward a one-hot vector, whose gradient is almost zero, and training stalls. Dividing by \\(\\sqrt{d_k}\\) brings the variance back to 1. Tick "Without the √d<sub>k</sub> scaling" to run the trained model without the division (inference only) and see the rows sharpen.</p>`,
        tex: [R`\mathrm{Var}(\mathbf q\cdot\mathbf k)=\sum_{t=1}^{d_k}\mathrm{Var}(q_tk_t)=d_k\ \Rightarrow\ \mathrm{Var}\Big(\frac{\mathbf q\cdot\mathbf k}{\sqrt{d_k}}\Big)=1`, R`\frac{\partial\alpha_j}{\partial s_k}=\alpha_j(\delta_{jk}-\alpha_k)\to0\ \text{ when }\ \boldsymbol\alpha\to\text{one-hot}`],
        rows: [['mean row entropy, this input', 'scaled → unscaled']].concat(ents).concat(tr.m.steps() ? [['token accuracy (100 evaluation sequences)', (ev => `${(100 * ev.acc).toFixed(1)}% → ${(100 * ev.accNS).toFixed(1)}%`)(evalBoth())]] : [])
      };
    }

    const insp = PG.inspector(L.insp, {
      same: (a, b) => a && b && a.kind === b.kind && a.id === b.id,
      idle: () => (tr && cur.f ? (mixOn() ? mixIdle() : conceptCard('attention')) : null),
      explain: s => {
        if (!tr || !cur.f) return null;
        if (s.kind === 'concept') return conceptCard(s.id);
        // a mode explains the boxes of its panel; anything else (or anything while a guess is open) gives the idle card
        if (mixOn()) return s.kind !== 'box' || guessing() ? mixIdle() : boxCard(s.id) || mixIdle();
        if (s.kind === 'cell') return cellCard(s);
        if (s.kind === 'tok') return tokCard(s);
        if (s.kind === 'pred') return predCard(s);
        if (s.kind === 'head') return headCard(s);
        if (s.kind === 'curve') return curveCard(s);
        if (s.kind === 'concept') return conceptCard(s.id);
        return stale();
      },
      onPin: () => draw()
    });

    /* ---------- start ---------- */
    rebuild(true);   // also renders the panel of a mode opened from a link (mx)
    const offR = PG.onResize(L.stage, () => draw()), offT = PG.onTheme(() => { draw(); renderMix(); insp.refresh(); });
    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Train.</b> Pick a task and press Train. A transformer with one or two blocks (each: multi-head attention, then a multilayer perceptron, or MLP, with layer norms and residual connections) learns it from scratch in your browser: every step runs the forward pass, the backward pass (written out by hand) and one Adam update on 32 fresh random sequences. Slow, Normal and Fast set how many steps run per frame.</li>
<li><b>Watch attention form.</b> Each heat map is one head: row i is the softmax of query i over all keys. Switch to "Lines" for the BertViz-style view: one color per head, line opacity is the weight; hover a query token to see only its lines, and click a head label to hide it.</li>
<li><b>Inspect.</b> Hover anything to preview; click to pin it in the Inspector. A cell shows \\(\\mathbf q_i\\), \\(\\mathbf k_j\\), the scaled score, the softmax row and the weighted value it contributes. A token shows its embedding, position vector and residual stream; a prediction shows the probabilities; a head title says which pattern the head learned. The "Explain" buttons cover attention, multi-head attention, layer norm, the residual stream, positions and the √d<sub>k</sub> scaling.</li>
<li><b>Edit the input.</b> Click a token in the strip and type a digit (or click a chip), or type a whole sequence in the Input box. The model answers instantly, so you can probe it with tricky inputs. This is the lab's "your data": the vocabulary is the task's digits, so the model can only read sequences of them.</li>
<li><b>Explain modes.</b> The tabs above the lab pick a mode. "Classic" is the lab as described above. The other modes follow one query position through one head (choose them under "Query and head", or click a token in the strip): <i>Detective</i> draws scaled dot-product attention as a block diagram with the real numbers (query, keys, scores, mask, softmax, weighted values, the sum, then every head, W<sub>O</sub> and the residual) and shows that the weights add to 1 and the parts of the output add up to its length; <i>Storyteller</i> replays the same computation one stage at a time, with the head's attention map filling in; <i>Showdown</i> runs the same trained model on the same input with one change, for inference only (no √d<sub>k</sub> scaling, the mask flipped, a softmax temperature, or another head) and shows where the rows and the predictions differ; <i>Guess first</i> asks which key the query attends to most before it shows the answer, and keeps your score. Click any box, cell or bar for its math in the Inspector. You can keep training in every mode.</li></ul>
<h2>Things to try</h2>
<ul><li><b>Reverse, learned positions, 1 block, 2 heads.</b> Press Train and watch the anti-diagonal appear within a few hundred steps. Click a head title: does it say "mirrored position"? Why does reversing need the position of a token rather than its value?</li>
<li><b>Order-blindness.</b> Set Position information to None and train Reverse again. Accuracy stalls near a third. Then try Count occurrences with no positions: it still learns. What does a task need for attention without positions to solve it?</li>
<li><b>The mask matters.</b> Reverse with the causal mask ticked: which positions can never be right, and why does the first half of the output fail while the second half works?</li>
<li><b>Saturation.</b> Train Sort with 1 head and width 32 (so d<sub>k</sub> = 32), then tick "Without the √d<sub>k</sub> scaling". Compare the row entropies in a cell's Inspector card, then open "Why √d<sub>k</sub>" to see the accuracy with and without the division. What would such sharp rows do to the gradient at the start of training?</li>
<li><b>Repeat a pattern.</b> Choose "Repeat a pattern" with 2 blocks. The second copy of the pattern is predicted by looking back to the token after the earlier copy. Find the head that "attends n/2 − 1 positions back" and edit the second half of the input to break the pattern. Because the pattern length is fixed here, the head can solve this by position alone; real induction heads in language models find the earlier copy by its content.</li>
<li><b>Heads and width.</b> Count occurrences with 1 head, then 4 heads; and MLP width 2 × d against 4 × d. Which settings reach 95% fastest on the curves?</li></ul>
<p>Every number in the Inspector is read from the same forward pass that draws the picture. The model's forward pass, attention, layer norm and gradients are checked against NumPy and finite differences.</p>`);
    return { destroy() { runner.destroy(); stopStory(); modeBar.destroy(); offR(); offT(); offSeq(); offAtt(); offCur(); insp.destroy(); cancelAnimationFrame(dsoon); clearTimeout(refT); clearTimeout(mixT); } };
  });
})();
