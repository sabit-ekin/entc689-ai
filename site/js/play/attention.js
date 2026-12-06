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
      view: pick(P.view, ['heat', 'lines'], 'heat'), noScale: P.ns === '1'
    };
    let tr = null, x = [], editPos = -1, inSeed = 17, patCache = null, hidden = new Set();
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
    if (!document.getElementById('at-style')) {
      const s = document.createElement('style'); s.id = 'at-style';
      s.textContent = '.pg-stage.at-stage{grid-template-rows:10.8em minmax(0,1fr) 8.4em}'
        + '.at-inp{display:flex;flex-direction:column;gap:.2em;font:600 .82em var(--ui)}.at-inp input{font:700 1.05em var(--mono);letter-spacing:.18em;padding:.3em .45em;border:1px solid var(--line);border-radius:6px;background:var(--surface);color:var(--ink);width:100%;box-sizing:border-box}'
        + '.at-bar{display:inline-block;height:.62em;background:var(--c);border-radius:2px;vertical-align:middle;margin-right:.35em}.at-hi{color:var(--c);font-weight:700}.at-cc .btn{padding:.38em .6em;font-size:.8em}'
        + '@media (max-width:760px){.pg-stage.at-stage{grid-template-rows:auto auto auto}.pg-stage.at-stage .pg-cv.at-seq{min-height:12.5em}.pg-stage.at-stage .pg-cv.at-att{min-height:96vw}.pg-stage.at-stage .pg-cv.at-cur{min-height:10em}}';
      document.head.appendChild(s);
    }
    L.stage.classList.add('at-stage');
    const cvSeq = PG.canvas(L.stage, { label: 'The input sequence and the prediction at each position. Click a token to inspect and edit it.', cls: 'at-seq' });
    const cvAtt = PG.canvas(L.stage, { label: 'Attention weights of every head in every block. Click a cell to see how it was computed.', cls: 'at-att' });
    const cvCur = PG.canvas(L.stage, { label: 'Loss and accuracy on the evaluation sequences during training', cls: 'at-cur' });

    /* ---------- rail ---------- */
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

    const gTrain = PG.ui.group(L.rail, 'Training');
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
      visible: () => cvAtt.visible()
    });
    PG.ui.slider(gTrain, { label: 'Learning rate (Adam)', min: -80, max: -30, step: 1, value: st.lr, map: v => +Math.pow(10, v / 20).toPrecision(2), unmap: v => Math.round(Math.log10(v) * 20), fmt: v => v.toPrecision(2), onInput: v => { st.lr = v; if (tr) tr.lr = v; save(); } });
    PG.ui.buttons(gTrain, [{ label: 'New random start', title: 'Initialize the weights from another seed', onClick: () => { st.seed = st.seed % 9999 + 1; rebuild(true); } }]);
    const met = PG.ui.metrics(gTrain, ['Step', 'Loss', 'Token accuracy', 'Sequence accuracy']);
    PG.ui.note(gTrain, 'Each step: Adam on 32 fresh random sequences. Loss and accuracy are measured on 100 fixed sequences the model never trains on.');

    const gView = PG.ui.group(L.rail, 'View');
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
      patCache = null; shortCache = null; nsCache = null; editPos = Math.min(editPos, st.T - 1);
      compute();
      if (insp) insp.pin(null);
      const t = tk(), c = tr.m.cfg;
      taskNote.innerHTML = `${esc(t.desc)} ${c.causal ? '<b>Causal mask on.</b>' : '<b>Bidirectional</b> (every position sees every other).'}`;
      modelNote.innerHTML = `${c.L} block${c.L > 1 ? 's' : ''} × ${c.H} head${c.H > 1 ? 's' : ''}, d<sub>k</sub> = ${c.dk} per head, MLP width ${c.F}: ${tr.m.nParams().toLocaleString()} trainable weights. Changing the model starts training again.`;
      syncInput(); save(); changed(true);
    }
    function save() {
      api.save({ task: st.task, n: st.T, L: st.L, H: st.H, d: st.d, mlp: st.mlp, pos: st.pos, mask: st.causal === tk().causal ? '' : st.causal ? '1' : '0', lr: st.lr, seed: st.seed === 1 ? '' : st.seed, view: st.view, ns: st.noScale ? '1' : '', x: x.join('') });
    }
    function compute() {
      cur.f = tr.m.forward(x, { noScale: st.noScale });
      cur.f1 = st.noScale ? tr.m.forward(x) : cur.f;
    }
    // short pattern names under each heat-map title, refreshed at the evaluation cadence
    const SHORT = { self: 'own position', mirror: 'mirrored position', prev: 'previous position', first: 'first position', back: 'looks back', same: 'same token', source: 'answer token' };
    let shortCache = null;
    function shortLabel(l, h) {
      const key = tr.hist[tr.hist.length - 1].s + (st.noScale ? 'u' : 's');
      if (!shortCache || shortCache.key !== key) shortCache = { key, p: A.headPatterns(tr.m, tr.evalSet.slice(0, 30), { noScale: st.noScale }) };
      const r = shortCache.p[l][h];
      return r.uniformity > 0.85 ? 'spread evenly' : r.bestScore >= 0.45 ? SHORT[r.best] : 'mixed';
    }
    let nsCache = null;
    // accuracy with and without the scaling, both at the current step
    function evalBoth() { const key = tr.m.steps(); if (!nsCache || nsCache.key !== key) nsCache = { key, acc: tr.m.evaluate(tr.evalSet).acc, accNS: tr.m.evaluate(tr.evalSet, { noScale: true }).acc }; return nsCache; }
    function patterns() {
      const key = tr.m.steps() + (st.noScale ? 'u' : 's');
      if (!patCache || patCache.key !== key) patCache = { key, p: A.headPatterns(tr.m, tr.evalSet.slice(0, NPAT), { noScale: st.noScale }) };
      return patCache.p;
    }
    // after any change of weights, input or view options: recompute, redraw, and (throttled while training) re-explain
    let lastRef = 0, refT = 0;
    function changed(force, fromInput) {
      compute(); draw(); metrics();
      if (!fromInput) syncInput();
      const now = performance.now();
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
      const lw = w < 520 ? 0 : 78, gx = lw + 6, colW = (w - gx - 6) / n, editing = editPos >= 0;
      const hIdx = 13, yIn = hIdx + 4, hIn = Math.max(22, Math.min(34, h * 0.21)), hPal = editing ? Math.max(18, Math.min(24, h * 0.15)) : 0, hTgt = 15;
      const yPred = yIn + hIn + 6, hPred = Math.max(24, h - yPred - hTgt - hPal - (editing ? 10 : 4)), yTgt = yPred + hPred + 1, yPal = yTgt + hTgt + 5;
      const lab = (s, yy) => lw && PG.text(ctx, s, 6, yy, { C, size: 11.5, color: C.ink2 });
      lab('position', hIdx / 2 + 2); lab('input', yIn + hIn / 2); lab('prediction', yPred + 10); lab('target', yTgt + hTgt / 2);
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
      if (lw && scored) PG.text(ctx, `${right} of ${scored} right`, 6, yPred + 27, { C, size: 10.5, bold: true, color: right === scored ? C.green : C.ink2 });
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
      const f = cur.f, n = st.T, Lr = st.L, Hc = st.H, inL = tk().inLabels, top = st.noScale ? 18 : 2, foot = h > 260 ? 16 : 0;
      const pw = (w - 8) / Hc, ph = (h - top - foot - 4) / Lr;
      const cs = Math.max(6, Math.floor(Math.min((pw - 30) / n, (ph - 36) / n)));
      for (let l = 0; l < Lr; l++) for (let hh = 0; hh < Hc; hh++) {
        const col = headCol(C, hh), A_ = f.layers[l].att[hh];
        const mw = 16 + n * cs, ox = 4 + hh * pw + (pw - mw) / 2 + 16, oy = top + l * ph + (ph - (n * cs + 32)) / 2 + 30;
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
      }
      if (foot) PG.text(ctx, fitText(ctx, C, ['Each row is one query: its softmax over the keys (columns). Darker = more attention.' + (st.causal ? ' Hatched: masked.' : ''), 'Row = query, column = key. Darker = more attention.' + (st.causal ? ' Hatched: masked.' : ''), 'Rows: queries. Columns: keys.'], w - 12, 11), w / 2, h - 9, { C, size: 11, align: 'center', color: C.ink2 });
    }

    /* ---------- attention: BertViz-style lines ---------- */
    function drawLines(ctx, w, h, C, fo) {
      const f = cur.f, n = st.T, Lr = st.L, Hc = st.H, inL = tk().inLabels, top0 = st.noScale ? 18 : 2;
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
      if (st.noScale) { ctx.fillStyle = PG.rgba(C.rose, 0.14); ctx.fillRect(0, 0, w, 16); PG.text(ctx, fitText(ctx, C, ['Inference without the √d_k scaling: the same trained weights, scores not divided by √d_k', 'Without the √d_k scaling (inference only)', 'No √d_k scaling'], w - 12, 11, true), w / 2, 8.5, { C, size: 11, bold: true, align: 'center', color: C.rose }); }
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
      click: p => { const t = hitSeq(p); if (!t) { if (editPos >= 0) { editPos = -1; draw(); } return; } if (t.pal != null) { setToken(t.pal); return; } if (t.edit != null) { editPos = t.edit === editPos ? -1 : t.edit; insp.pin(t.sel); cvSeq.el.focus({ preventScroll: true }); draw(); return; } insp.toggle(t.sel); draw(); },
      hover: p => { const t = hitSeq(p); cvSeq.el.style.cursor = t ? 'pointer' : 'default'; insp.hover(t && t.sel ? t.sel : null); drawSoon(); },
      leave: () => { insp.hover(null); drawSoon(); }
    });
    cvSeq.el.addEventListener('keydown', e => {
      if (/^\d$/.test(e.key)) { if (editPos < 0) editPos = 0; e.preventDefault(); setToken(+e.key); return; }
      const d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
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
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); insp.pin({ kind: 'cell', id: '0.0.0.0', l: 0, h: 0, i: 0, j: 0 }); draw(); return; }
      const d = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] }[e.key];
      if (!d) return;
      e.preventDefault();
      const c0 = s && s.kind === 'cell' ? s : { l: 0, h: 0, i: 0, j: 0 }, i = (c0.i + d[0] + n) % n, j = (c0.j + d[1] + n) % n;
      insp.pin({ kind: 'cell', id: `${c0.l}.${c0.h}.${i}.${j}`, l: c0.l, h: c0.h, i, j }); draw();
    });
    const curSel = p => { const g = hits.cur; if (!g || !g.X || p.x < g.x0 - 4 || p.x > g.x1 + 4) return null; let b = 0, bd = Infinity; tr.hist.forEach((r, k) => { const dd = Math.abs(g.X(r.s) - p.x); if (dd < bd) { bd = dd; b = k; } }); return { kind: 'curve', id: 's' + tr.hist[b].s, k: b }; };
    const offCur = PG.pointer(cvCur.el, {
      click: p => { const s = curSel(p); if (s) { insp.toggle(s); draw(); } },
      hover: p => { insp.hover(curSel(p)); drawSoon(); },
      leave: () => { insp.hover(null); drawSoon(); }
    });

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
      if (st.noScale) { const e1 = A.explainCell(cur.f1, s.l, s.h, i, j); ent.push(['with the √d_k scaling', `${F(e1.entropy, 3)} nats, α = ${F(e1.alpha, 3)}`]); }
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
          st.noScale ? R`s_{${i},${j}}=\mathbf q_{${i}}\cdot\mathbf k_{${j}}=${n3(e.dot)}\quad(\text{not divided by }\sqrt{${e.dk}})` : R`s_{${i},${j}}=\frac{\mathbf q_{${i}}\cdot\mathbf k_{${j}}}{\sqrt{d_k}}=\frac{${n3(e.dot)}}{\sqrt{${e.dk}}}=${n3(e.scaled)}`,
          R`\alpha_{${i},${j}}=\frac{e^{s_{${i},${j}}}}{\sum_{j'}e^{s_{${i},j'}}}=\frac{${n3(Math.exp(e.scaled))}}{${n3(Z)}}=${n3(e.alpha)}`,
          R`\mathbf o_{${i}}=\sum_{j'}\alpha_{${i},j'}\mathbf v_{j'},\quad \lVert\alpha_{${i},${j}}\mathbf v_{${j}}\rVert=${n3(norm(e.contrib))},\ \lVert\mathbf o_{${i}}\rVert=${n3(norm(e.out))}`
        ],
        steps: [
          `The query \\(\\mathbf q_{${i}}\\) (what position ${i} is looking for) meets the key \\(\\mathbf k_{${j}}\\) (what position ${j} offers). Their dot product adds up the products in the third row of bars: ${F(e.dot, 3)}.`,
          st.noScale ? `Without the division by \\(\\sqrt{${e.dk}}\\) = ${F(Math.sqrt(e.dk), 2)} every score in the row is ${F(Math.sqrt(e.dk), 2)} times larger, so the softmax is sharper than the one the model was trained with.` : `Dividing by \\(\\sqrt{${e.dk}}\\) = ${F(Math.sqrt(e.dk), 2)} keeps the scores of a ${e.dk}-number dot product in a range where the softmax does not saturate.`,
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
        body: `<p>Its attention is averaged over ${NPAT} evaluation sequences${st.noScale ? ' (without the √d<sub>k</sub> scaling)' : ''} and compared with simple patterns. Each number is the average attention a query gives to that kind of key${st.task === 'induction' ? ' (on the scored positions)' : ''}. A score near 100% means the head does that one thing.</p>`,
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
      const f0 = st.noScale ? cur.f1 : cur.f, fu = tr.m.forward(x, { noScale: true });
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
      idle: () => (tr && cur.f ? conceptCard('attention') : null),
      explain: s => {
        if (!tr || !cur.f) return null;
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
    rebuild(true);
    const offR = PG.onResize(L.stage, () => draw()), offT = PG.onTheme(() => { draw(); insp.refresh(); });
    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Train.</b> Pick a task and press Train. A transformer with one or two blocks (each: multi-head attention, then a multilayer perceptron, or MLP, with layer norms and residual connections) learns it from scratch in your browser: every step runs the forward pass, the backward pass (written out by hand) and one Adam update on 32 fresh random sequences. Slow, Normal and Fast set how many steps run per frame.</li>
<li><b>Watch attention form.</b> Each heat map is one head: row i is the softmax of query i over all keys. Switch to "Lines" for the BertViz-style view: one color per head, line opacity is the weight; hover a query token to see only its lines, and click a head label to hide it.</li>
<li><b>Inspect.</b> Hover anything to preview; click to pin it in the Inspector. A cell shows \\(\\mathbf q_i\\), \\(\\mathbf k_j\\), the scaled score, the softmax row and the weighted value it contributes. A token shows its embedding, position vector and residual stream; a prediction shows the probabilities; a head title says which pattern the head learned. The "Explain" buttons cover attention, multi-head attention, layer norm, the residual stream, positions and the √d<sub>k</sub> scaling.</li>
<li><b>Edit the input.</b> Click a token in the strip and type a digit (or click a chip), or type a whole sequence in the Input box. The model answers instantly, so you can probe it with tricky inputs.</li></ul>
<h2>Things to try</h2>
<ul><li><b>Reverse, learned positions, 1 block, 2 heads.</b> Press Train and watch the anti-diagonal appear within a few hundred steps. Click a head title: does it say "mirrored position"? Why does reversing need the position of a token rather than its value?</li>
<li><b>Order-blindness.</b> Set Position information to None and train Reverse again. Accuracy stalls near a third. Then try Count occurrences with no positions: it still learns. What does a task need for attention without positions to solve it?</li>
<li><b>The mask matters.</b> Reverse with the causal mask ticked: which positions can never be right, and why does the first half of the output fail while the second half works?</li>
<li><b>Saturation.</b> Train Sort with 1 head and width 32 (so d<sub>k</sub> = 32), then tick "Without the √d<sub>k</sub> scaling". Compare the row entropies in a cell's Inspector card, then open "Why √d<sub>k</sub>" to see the accuracy with and without the division. What would such sharp rows do to the gradient at the start of training?</li>
<li><b>Repeat a pattern.</b> Choose "Repeat a pattern" with 2 blocks. The second copy of the pattern is predicted by looking back to the token after the earlier copy. Find the head that "attends n/2 − 1 positions back" and edit the second half of the input to break the pattern. Because the pattern length is fixed here, the head can solve this by position alone; real induction heads in language models find the earlier copy by its content.</li>
<li><b>Heads and width.</b> Count occurrences with 1 head, then 4 heads; and MLP width 2 × d against 4 × d. Which settings reach 95% fastest on the curves?</li></ul>
<p>Every number in the Inspector is read from the same forward pass that draws the picture. The model's forward pass, attention, layer norm and gradients are checked against NumPy and finite differences.</p>`);
    return { destroy() { runner.destroy(); offR(); offT(); offSeq(); offAtt(); offCur(); insp.destroy(); cancelAnimationFrame(dsoon); clearTimeout(refT); } };
  });
})();
