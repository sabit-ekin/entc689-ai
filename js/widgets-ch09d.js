/* Chapter 9 simulations (section 9.6, object detection and segmentation).
   c9detladder  Explainer: one synthetic scene under six tasks, from a single label to panoptic segmentation
   c9detnms     Playground: score threshold, IoU and non-maximum suppression, step by step, on a scene with three parts
   c9detap      Playground: a ranked list of detections, matching at an IoU threshold, the precision-recall curve and AP
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   Pure logic lives in W.c9detlib so it can be tested with node. Boxes are [x1, y1, x2, y2] (corners), as in
   torchvision.ops and in the Python cells of Section 9.6. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});

  /* ---------------- boxes, IoU and NMS ---------------- */
  const area = b => Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  function inter(a, b) {
    const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
    return w > 0 && h > 0 ? w * h : 0;
  }
  function iou(a, b) { const i = inter(a, b), u = area(a) + area(b) - i; return u > 0 ? i / u : 0; }

  // Greedy NMS as a list of events, so the widget can replay it one step at a time.
  // Boxes below scoreThr are dropped first. Each event: { keep: index, drop: [{ i, by, iou }] }.
  function nmsSteps(boxes, scores, iouThr, scoreThr) {
    let order = scores.map((s, i) => i).filter(i => scores[i] >= scoreThr).sort((a, b) => scores[b] - scores[a]);
    const steps = [];
    while (order.length) {
      const k = order.shift(), drop = [], rest = [];
      order.forEach(i => { const v = iou(boxes[k], boxes[i]); if (v > iouThr) drop.push({ i, by: k, iou: v }); else rest.push(i); });
      steps.push({ keep: k, drop });
      order = rest;
    }
    return steps;
  }
  // One-to-one matching of kept boxes to ground truth, highest score first (as in the evaluation of Section 9.6).
  function matchToTruth(kept, boxes, scores, gts, thr = 0.5) {
    const used = new Array(gts.length).fill(false), res = [];
    kept.slice().sort((a, b) => scores[b] - scores[a]).forEach(k => {
      let best = -1, bv = 0;
      gts.forEach((g, j) => { const v = iou(boxes[k], g); if (!used[j] && v >= thr && v > bv) { bv = v; best = j; } });
      if (best >= 0) used[best] = true;
      res.push({ k, gt: best, iou: bv });
    });
    return { res, tp: res.filter(r => r.gt >= 0).length, fp: res.filter(r => r.gt < 0).length, fn: used.filter(u => !u).length };
  }

  // The scene of the NMS playground: three parts on a belt, the first two overlapping. Candidates as a detector
  // might return them before NMS: several boxes per part, one loose box and two background boxes.
  const SCENE = {
    gts: [[40, 60, 140, 150], [100, 70, 190, 160], [290, 40, 380, 130]],
    names: ['bracket', 'bracket', 'bolt'],
    boxes: [[44, 58, 142, 152], [34, 66, 132, 156], [50, 52, 150, 140], [98, 74, 186, 164], [106, 66, 196, 154], [90, 78, 180, 168],
            [292, 44, 384, 132], [284, 36, 372, 126], [300, 50, 390, 138], [258, 30, 392, 146], [214, 112, 262, 168], [404, 118, 440, 168]],
    scores: [0.94, 0.81, 0.52, 0.88, 0.76, 0.43, 0.91, 0.69, 0.35, 0.58, 0.30, 0.22]
  };

  /* ---------------- precision, recall and AP ---------------- */
  // Each detection: [score, index of the ground-truth object it overlaps (-1: none), IoU with it]. 10 objects in all.
  const RANKED = [[0.97, 0, 0.91], [0.95, 1, 0.84], [0.93, 2, 0.62], [0.90, 3, 0.78], [0.88, 0, 0.55], [0.85, 4, 0.71],
                  [0.81, -1, 0], [0.78, 5, 0.52], [0.74, 6, 0.88], [0.70, 7, 0.66], [0.62, -1, 0], [0.58, 8, 0.57],
                  [0.51, 2, 0.45], [0.47, 9, 0.93], [0.45, -1, 0], [0.33, -1, 0]];
  const NGT = 10;
  // Mark each detection true or false positive at IoU threshold t: in score order, a detection is a true positive if
  // its IoU reaches t and its object has not been claimed by a higher-scoring detection.
  function markTP(dets, t) {
    const used = {};
    return dets.slice().sort((a, b) => b[0] - a[0]).map(d => {
      const ok = d[1] >= 0 && d[2] >= t && !used[d[1]];
      if (ok) used[d[1]] = true;
      return ok;
    });
  }
  function prCurve(tp, nGt) {
    const P = [], R = [];
    let c = 0;
    tp.forEach((t, i) => { c += t ? 1 : 0; P.push(c / (i + 1)); R.push(c / nGt); });
    return { P, R };
  }
  // AP sampled the COCO way: interpolated precision (best precision at any recall at least r) averaged at 101 recall
  // levels. The widget reports this; the hand example of Section 9.6 uses the all-point area below.
  function ap101(P, R) {
    let s = 0;
    for (let k = 0; k <= 100; k++) {
      const r = k / 100;
      let m = 0;
      for (let i = 0; i < P.length; i++) if (R[i] >= r - 1e-12 && P[i] > m) m = P[i];
      s += m;
    }
    return s / 101;
  }
  // All-point AP: the area under the interpolated precision-recall curve.
  function apAll(P, R) {
    let s = 0, prev = 0;
    for (let i = 0; i < P.length; i++) { const pi = Math.max(...P.slice(i)); s += (R[i] - prev) * pi; prev = R[i]; }
    return s;
  }
  // AP at one IoU threshold, sampled at 101 recall levels as the COCO evaluator (pycocotools) does.
  function apAt(dets, nGt, t) { const { P, R } = prCurve(markTP(dets, t), nGt); return ap101(P, R); }
  function apCoco(dets, nGt) { let s = 0; for (let k = 0; k < 10; k++) s += apAt(dets, nGt, Math.round(50 + 5 * k) / 100); return s / 10; }

  /* ---------------- the task-ladder scene ---------------- */
  // A 32 x 16 pixel scene. Stuff: wall (rows 0-7) and belt (rows 8-15). Things: bolt 1, bolt 2 (touching), a bracket.
  const GW = 32, GH = 16;
  function ladderScene() {
    const cls = [], inst = [];
    for (let r = 0; r < GH; r++) for (let c = 0; c < GW; c++) {
      let k = r < 8 ? 'wall' : 'belt', id = -1;
      const d1 = (c - 7.5) ** 2 + (r - 9.5) ** 2, d2 = (c - 12.5) ** 2 + (r - 10.5) ** 2;
      if (d1 <= 9.5) { k = 'bolt'; id = 0; } else if (d2 <= 9.5) { k = 'bolt'; id = 1; }
      if (c >= 20 && c <= 27 && r >= 5 && r <= 12 && !(c >= 23 && r <= 9)) { k = 'bracket'; id = 2; }   // an L-shaped bracket
      cls.push(k); inst.push(id);
    }
    const boxes = [0, 1, 2].map(id => {
      let x1 = GW, y1 = GH, x2 = 0, y2 = 0;
      inst.forEach((v, p) => { if (v === id) { const c = p % GW, r = (p - c) / GW; x1 = Math.min(x1, c); y1 = Math.min(y1, r); x2 = Math.max(x2, c + 1); y2 = Math.max(y2, r + 1); } });
      return [x1, y1, x2, y2];
    });
    return { cls, inst, boxes };
  }

  W.c9detlib = { area, inter, iou, nmsSteps, matchToTruth, SCENE, RANKED, NGT, markTP, prCurve, ap101, apAll, apAt, apCoco, ladderScene, GW, GH };
  if (typeof document === 'undefined') return;

  /* ---------------- shared DOM helpers ---------------- */
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const f2 = v => v.toFixed(2);

  if (!document.getElementById('c9det-style')) {
    const st = document.createElement('style'); st.id = 'c9det-style';
    st.textContent = `
.c9det-svg { width: 100%; display: block; }
html.slides .c9det-svg { max-height: 15em; }
html.slides .c9det-svg[data-v=ladder] { max-height: 12.5em; }
.c9det-svg text { font: 500 12px var(--ui); fill: var(--ink); }
.c9det-svg text.sm { font-size: 10.5px; fill: var(--ink-2); }
.c9det-svg text.b { font-weight: 700; }
.c9det-svg .ax { stroke: var(--line); stroke-width: 1; fill: none; }
.c9det-seg { display: inline-flex; flex-wrap: wrap; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }
.c9det-seg button { font: 600 .78em var(--ui); padding: .34em .55em; border: 0; border-right: 1px solid var(--line); background: var(--surface); color: var(--ink); cursor: pointer; }
.c9det-seg button:last-child { border-right: 0; }
.c9det-seg button.on { background: var(--p-blue); color: var(--surface); }
.c9det-msg { font: 400 .84em/1.45 var(--ui); color: var(--ink); background: var(--sunk); border-radius: 8px; padding: .45em .65em; height: 5.9em; overflow: auto; }
html.slides .c9det-msg { height: 4.7em; font-size: .8em; }
.c9det-msg b { color: var(--p-blue); }
.c9det-pad { padding: .6em .8em .8em; display: grid; gap: .5em; }
.c9det-leg { display: flex; flex-wrap: wrap; align-content: flex-start; gap: .3em .9em; font: 600 .74em var(--ui); color: var(--ink-2); min-height: 2.9em; }
.c9det-leg i { display: inline-block; width: .9em; height: .9em; border-radius: 2px; vertical-align: -.1em; margin-right: .3em; }
.c9det-list { font: 500 .72em var(--mono); color: var(--ink); max-height: 9.5em; overflow: auto; border: 1px solid var(--line); border-radius: 6px; }
html.slides .c9det-list { max-height: 6.4em; }
.c9det-list div { display: grid; grid-template-columns: 2.2em 3.6em 3.2em 1fr; gap: .3em; padding: .08em .4em; border-bottom: 1px solid var(--line); }
.c9det-list div.tp { color: var(--p-green); }
.c9det-list div.fp { color: var(--p-rose); }`;
    document.head.appendChild(st);
  }
  function slider(label, min, max, step, val) {
    const id = 'c9det-' + (++uid);
    return { id, html: `<div class="r"><label for="${id}">${label}</label><output for="${id}">${val}</output></div><input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}">` };
  }

  /* ====================================================================
     c9detladder: one scene, six tasks
     ==================================================================== */
  W.c9detladder = function (el) {
    const L = W.c9detlib, S = L.ladderScene(), CS = 12;
    const NAMES = ['bolt 1', 'bolt 2', 'bracket'];
    const INST = ['--p-blue', '--p-teal', '--p-orange'];
    const CLS = { bolt: '--p-blue', bracket: '--p-orange', belt: '--p-slate', wall: '--p-gold' };
    const VIEWS = [
      { t: 'Classification', cap: '<b>Classification</b> gives one label for the whole image: "bolt". It says nothing about where the bolts are, how many there are, or that a bracket is there too.' },
      { t: 'Localization', cap: '<b>Classification with localization</b> adds one box around the main object. It still assumes there is exactly one object of interest.' },
      { t: 'Detection', cap: '<b>Object detection</b> finds every object of known classes: a box, a class and a confidence score each. Three boxes here; the two bolt boxes overlap.' },
      { t: 'Semantic', cap: '<b>Semantic segmentation</b> gives every pixel a class, including background classes such as wall and belt. Both bolts get the same color: it cannot tell them apart.' },
      { t: 'Instance', cap: '<b>Instance segmentation</b> gives each object its own mask, so bolt 1 and bolt 2 are separate. Background pixels are left unlabeled.' },
      { t: 'Panoptic', cap: '<b>Panoptic segmentation</b> does both: every pixel gets a class, and pixels of countable objects also get an instance number. Wall and belt are "stuff"; bolts and brackets are "things".' }
    ];
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Six tasks, one scene')}</b><span class="mini">a 32 × 16 pixel scene: two bolts and a bracket on a belt</span></div>
      <div class="c9det-pad">
        <div class="c9det-seg" role="group" aria-label="Task">${VIEWS.map((v, i) => `<button type="button" data-v="${i}">${i + 1} ${v.t}</button>`).join('')}</div>
        <svg class="c9det-svg" data-v="ladder" viewBox="0 0 ${GW_() + 150} ${GH_() + 16}" role="img" aria-label="The scene drawn as pixels, with the output of the chosen task"></svg>
        <div class="c9det-leg"></div>
        <div class="c9det-msg" aria-live="polite"></div>
        <div class="btns"><button class="btn" data-a="back">Previous</button><button class="btn primary" data-a="next">Next</button></div>
      </div>`;
    function GW_() { return L.GW * CS; }
    function GH_() { return L.GH * CS; }
    const $ = s => el.querySelector(s);
    let v = 0;
    function render() {
      const out = [];
      // the image: gray levels, objects darker than the belt, belt darker than the wall
      S.cls.forEach((k, p) => {
        const c = p % L.GW, r = (p - c) / L.GW;
        const shade = k === 'wall' ? 0.06 : k === 'belt' ? 0.2 : k === 'bolt' ? 0.62 : 0.48;
        let fill = `fill:var(--ink);opacity:${shade}`;
        if (v >= 3) {
          const id = S.inst[p];
          if (v === 3) fill = `fill:var(${CLS[k]});opacity:${k === 'wall' || k === 'belt' ? 0.35 : 0.85}`;
          else if (v === 4) fill = id >= 0 ? `fill:var(${INST[id]});opacity:.85` : `fill:var(--ink);opacity:${shade * 0.5}`;
          else fill = id >= 0 ? `fill:var(${INST[id]});opacity:.85` : `fill:var(${CLS[k]});opacity:.35`;
        }
        out.push(`<rect x="${c * CS}" y="${r * CS + 4}" width="${CS}" height="${CS}" style="${fill}"/>`);
      });
      out.push(`<rect x="0" y="4" width="${GW_()}" height="${GH_()}" style="fill:none;stroke:var(--line)"/>`);
      const bx = (b, col, lab, below) => { const ly = below ? b[3] * CS + 6 : b[1] * CS - 12; return `<rect x="${b[0] * CS - 2}" y="${b[1] * CS + 2}" width="${(b[2] - b[0]) * CS + 4}" height="${(b[3] - b[1]) * CS + 4}" style="fill:none;stroke:var(${col});stroke-width:2.5"/>` +
        `<rect x="${b[0] * CS - 2}" y="${ly}" width="${lab.length * 6.4 + 8}" height="14" style="fill:var(${col})"/><text x="${b[0] * CS + 2}" y="${ly + 11}" style="fill:var(--surface);font-size:10.5px;font-weight:700">${lab}</text>`; };
      if (v === 1) out.push(bx(S.boxes[0], '--p-blue', 'bolt'));
      if (v === 2) { out.push(bx(S.boxes[0], '--p-blue', 'bolt 0.93')); out.push(bx(S.boxes[1], '--p-blue', 'bolt 0.88', true)); out.push(bx(S.boxes[2], '--p-orange', 'bracket 0.95')); }
      // right panel: what the model outputs
      const X = GW_() + 16;
      const lines = [
        ['output: one label', '"bolt"'],
        ['output: label + 1 box', '"bolt"', `box ${S.boxes[0].join(', ')}`],
        ['output: a list', `bolt  ${S.boxes[0].join(',')}`, `bolt  ${S.boxes[1].join(',')}`, `bracket  ${S.boxes[2].join(',')}`],
        ['output: a class map', `${L.GW} × ${L.GH} class ids`, '4 classes'],
        ['output: masks', '3 masks of 32 × 16', 'one per object'],
        ['output: two maps', 'class id per pixel', '+ instance id for things']
      ][v];
      out.push(`<text class="b" x="${X}" y="24">${lines[0]}</text>`);
      lines.slice(1).forEach((t, i) => out.push(`<text class="sm" x="${X}" y="${46 + i * 18}">${esc(t)}</text>`));
      out.push(`<text class="sm" x="${X}" y="${GH_() - 4}">box = x₁, y₁, x₂, y₂</text><text class="sm" x="${X}" y="${GH_() + 10}">in pixels</text>`);
      $('svg').innerHTML = out.join('');
      const leg = v === 3 ? [['bolt', CLS.bolt], ['bracket', CLS.bracket], ['belt', CLS.belt], ['wall', CLS.wall]]
        : v === 4 ? NAMES.map((n, i) => [n, INST[i]]) : v === 5 ? NAMES.map((n, i) => [n, INST[i]]).concat([['belt (stuff)', CLS.belt], ['wall (stuff)', CLS.wall]]) : [];
      $('.c9det-leg').innerHTML = leg.map(([n, c]) => `<span><i style="background:var(${c})"></i>${n}</span>`).join('');
      $('.c9det-msg').innerHTML = VIEWS[v].cap;
      el.querySelectorAll('[data-v]').forEach(b => b.classList.toggle('on', +b.dataset.v === v));
      $('[data-a=back]').disabled = v === 0; $('[data-a=next]').disabled = v === VIEWS.length - 1;
    }
    el.querySelectorAll('[data-v]').forEach(b => { b.onclick = () => { v = +b.dataset.v; render(); }; });
    $('[data-a=back]').onclick = () => { v = Math.max(0, v - 1); render(); };
    $('[data-a=next]').onclick = () => { v = Math.min(VIEWS.length - 1, v + 1); render(); };
    render();
    return { redraw() {}, onSlide() {}, destroy() {} };
  };

  /* ====================================================================
     c9detnms: score threshold + non-maximum suppression, step by step
     ==================================================================== */
  W.c9detnms = function (el) {
    const L = W.c9detlib, D = L.SCENE;
    const s1 = slider('Score threshold', 0, 0.9, 0.05, 0.25), s2 = slider('NMS IoU threshold', 0.05, 0.95, 0.05, 0.5);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Non-maximum suppression')}</b><span class="mini">12 candidate boxes for 3 parts; dashed gray = ground truth</span></div>
      <div class="bench-b">
        <div>
          <svg class="c9det-svg" viewBox="0 0 460 200" role="img" aria-label="Candidate boxes on a belt: kept boxes solid, suppressed boxes faint, ground truth dashed"></svg>
          <div class="c9det-leg"><span><i style="background:var(--p-green)"></i>kept</span><span><i style="background:var(--p-gold)"></i>waiting (thick: kept next)</span><span><i style="background:var(--p-rose)"></i>just suppressed</span><span><i style="background:var(--line)"></i>suppressed or below the score threshold</span></div>
        </div>
        <div class="panel">
          <div class="ctl">${s1.html}</div><div class="ctl">${s2.html}</div>
          <div class="btns"><button class="btn" data-a="step">Step</button><button class="btn primary" data-a="all">Run all</button><button class="btn" data-a="reset">Reset</button></div>
          <div class="metrics"><div><span>Boxes kept</span><b data-o="kept"></b></div><div><span>Parts found</span><b data-o="tp"></b></div><div><span>Extra boxes</span><b data-o="fp"></b></div></div>
          <div class="c9det-msg" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), i1 = el.querySelector('#' + s1.id), i2 = el.querySelector('#' + s2.id);
    let done = 0;           // number of NMS steps shown
    function render() {
      const st = +i1.value, it = +i2.value;
      i1.previousElementSibling.querySelector('output').textContent = f2(st);
      i2.previousElementSibling.querySelector('output').textContent = f2(it);
      const steps = L.nmsSteps(D.boxes, D.scores, it, st);
      done = Math.min(done, steps.length);
      const state = D.boxes.map((b, i) => D.scores[i] < st ? 'low' : 'wait');
      steps.slice(0, done).forEach((s, n) => { state[s.keep] = 'keep'; s.drop.forEach(d => { state[d.i] = n === done - 1 ? 'hit' : 'gone'; }); });
      const kept = steps.slice(0, done).map(s => s.keep);
      const col = { keep: '--p-green', wait: '--p-gold', hit: '--p-rose', gone: '--line', low: '--line' };
      const out = [`<rect x="0" y="176" width="460" height="24" style="fill:var(--sunk)"/>`];
      D.gts.forEach(g => out.push(`<rect x="${g[0]}" y="${g[1]}" width="${g[2] - g[0]}" height="${g[3] - g[1]}" style="fill:var(--ink);fill-opacity:.07;stroke:var(--ink-2);stroke-width:1.4;stroke-dasharray:5 4"/>`));
      const ord = D.boxes.map((b, i) => i).sort((a, b) => ({ low: 0, gone: 1, wait: 2, hit: 3, keep: 4 }[state[a]] - { low: 0, gone: 1, wait: 2, hit: 3, keep: 4 }[state[b]]));
      ord.forEach(i => {
        const b = D.boxes[i], s = state[i], faint = s === 'gone' || s === 'low';
        out.push(`<rect x="${b[0]}" y="${b[1]}" width="${b[2] - b[0]}" height="${b[3] - b[1]}" style="fill:none;stroke:var(${col[s]});stroke-width:${s === 'keep' ? 3 : 1.8};opacity:${faint ? 0.55 : 1}${s === 'low' ? ';stroke-dasharray:2 3' : ''}"/>`);
      });
      // Scores only where they matter: kept boxes, the boxes this step suppressed, and the box the next step will keep.
      // Each label sits on a small pill in one of three corners, so labels of one cluster do not sit on top of each other.
      const next = done < steps.length ? steps[done].keep : -1;
      ord.forEach(i => {
        const s = state[i], isNext = i === next;
        if (!(s === 'keep' || s === 'hit' || isNext)) return;
        const b = D.boxes[i], c = i % 3, x0 = c === 0 ? b[0] + 2 : b[2] - 30, y0 = c === 1 ? b[1] + 2 : b[3] - 15;
        if (isNext) out.push(`<rect x="${b[0]}" y="${b[1]}" width="${b[2] - b[0]}" height="${b[3] - b[1]}" style="fill:none;stroke:var(--p-gold);stroke-width:3"/>`);
        out.push(`<rect x="${x0}" y="${y0}" width="28" height="13" rx="3" style="fill:var(--surface);fill-opacity:.9;stroke:var(${col[s]});stroke-width:1"/>` +
          `<text x="${x0 + 14}" y="${y0 + 10}" text-anchor="middle" class="b" style="fill:var(${col[s]});font-size:10px">${f2(D.scores[i])}</text>`);
      });
      $('svg').innerHTML = out.join('');
      const m = L.matchToTruth(kept, D.boxes, D.scores, D.gts, 0.5);
      $('[data-o=kept]').textContent = done ? kept.length : '–';
      $('[data-o=tp]').textContent = done ? `${m.tp} of 3` : '–';
      $('[data-o=fp]').textContent = done ? m.fp : '–';
      const nIn = state.filter(s => s !== 'low').length;
      let msg;
      if (!done) msg = `<b>${nIn} boxes</b> pass the score threshold ${f2(st)}. Press Step: NMS takes the highest-scoring box that is still waiting, keeps it, and removes every waiting box whose IoU with it is above ${f2(it)}.`;
      else if (done < steps.length) {
        const s = steps[done - 1];
        msg = `Step ${done}: keep the box with score <b>${f2(D.scores[s.keep])}</b>. ` + (s.drop.length ? `It suppresses ${s.drop.map(d => `${f2(D.scores[d.i])} (IoU ${f2(d.iou)})`).join(', ')}.` : 'No waiting box overlaps it by more than the threshold.');
      } else {
        // Why is a part missing? Either NMS suppressed a box that matched it, or no matching box passed the score threshold.
        const found = new Set(m.res.filter(r => r.gt >= 0).map(r => r.gt));
        const missing = D.gts.map((g, j) => j).filter(j => !found.has(j));
        const bySuppr = missing.some(j => D.boxes.some((b, i) => state[i] !== 'low' && L.iou(b, D.gts[j]) >= 0.5));
        const dup = m.res.some(r => r.gt < 0 && D.gts.some(g => L.iou(D.boxes[r.k], g) >= 0.5));
        msg = `Done: <b>${kept.length} boxes</b> kept, ${m.tp} of the 3 parts found at IoU ≥ 0.5. ` +
          (missing.length && bySuppr ? 'A correct box of a touching part was suppressed by its neighbor: the IoU threshold is too low for parts this close.' :
           missing.length ? 'A part is missing: the score threshold removed all its boxes before NMS ran.' :
           dup ? 'Near-duplicates survive: one part, several boxes. The IoU threshold is too high.' :
           m.fp > 0 ? 'Some kept boxes match no part: background boxes that passed the score threshold.' : 'One box per part: the two thresholds suit this scene.');
      }
      $('.c9det-msg').innerHTML = msg;
      $('[data-a=step]').disabled = done >= steps.length; $('[data-a=all]').disabled = done >= steps.length;
      return steps;
    }
    $('[data-a=step]').onclick = () => { done++; render(); };
    $('[data-a=all]').onclick = () => { done = 1e9; render(); };
    $('[data-a=reset]').onclick = () => { done = 0; render(); };
    [i1, i2].forEach(i => { i.oninput = () => { if (done) done = 1e9; render(); }; });
    render();
    return { redraw() {}, onSlide() {}, destroy() {} };
  };

  /* ====================================================================
     c9detap: precision-recall and AP at an IoU threshold
     ==================================================================== */
  W.c9detap = function (el) {
    const L = W.c9detlib, D = L.RANKED;
    const s1 = slider('IoU threshold for a match', 0.5, 0.95, 0.05, 0.5);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Precision, recall and AP')}</b><span class="mini">16 detections of one class, ranked by score; 10 objects in the test images</span></div>
      <div class="bench-b">
        <svg class="c9det-svg" viewBox="0 0 400 270" role="img" aria-label="Precision-recall curve with the interpolated precision shaded; the shaded area is the average precision"></svg>
        <div class="panel">
          <div class="ctl">${s1.html}</div>
          <div class="c9det-list" aria-label="Ranked detections"></div>
          <div class="metrics"><div><span>AP at this IoU</span><b data-o="ap"></b></div><div><span>AP at 0.50</span><b data-o="ap50"></b></div><div><span>AP 0.50:0.95</span><b data-o="apc"></b></div></div>
          <div class="c9det-msg" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), i1 = el.querySelector('#' + s1.id);
    const ap50 = L.apAt(D, L.NGT, 0.5), apc = L.apCoco(D, L.NGT);
    function render() {
      const t = +i1.value;
      i1.previousElementSibling.querySelector('output').textContent = f2(t);
      const tp = L.markTP(D, t), { P, R } = L.prCurve(tp, L.NGT), ap = L.ap101(P, R);
      const X = r => 46 + r * 330, Y = p => 236 - p * 210;
      const out = [`<line class="ax" x1="46" y1="236" x2="380" y2="236"/><line class="ax" x1="46" y1="20" x2="46" y2="236"/>`];
      [0, 0.25, 0.5, 0.75, 1].forEach(v => out.push(`<text class="sm" x="${X(v)}" y="252" text-anchor="middle">${v}</text><text class="sm" x="40" y="${Y(v) + 4}" text-anchor="end">${v}</text>`));
      out.push(`<text class="sm" x="213" y="268" text-anchor="middle">recall</text><text class="sm" x="12" y="128" transform="rotate(-90 12 128)" text-anchor="middle">precision</text>`);
      // interpolated (staircase) curve and its area
      let path = `M${X(0)},${Y(0)}`, prevR = 0;
      for (let i = 0; i < P.length; i++) {
        if (R[i] > prevR) { const pi = Math.max(...P.slice(i)); path += ` L${X(prevR)},${Y(pi)} L${X(R[i])},${Y(pi)}`; prevR = R[i]; }
      }
      path += ` L${X(prevR)},${Y(0)} Z`;
      out.push(`<path d="${path}" style="fill:var(--p-blue-soft);stroke:var(--p-blue);stroke-width:2"/>`);
      let raw = '';
      P.forEach((p, i) => { raw += (i ? ' L' : 'M') + X(R[i]).toFixed(1) + ',' + Y(p).toFixed(1); });
      out.push(`<path d="${raw}" style="fill:none;stroke:var(--ink-2);stroke-width:1.2;stroke-dasharray:3 3"/>`);
      P.forEach((p, i) => out.push(`<circle cx="${X(R[i]).toFixed(1)}" cy="${Y(p).toFixed(1)}" r="3.4" style="fill:var(${tp[i] ? '--p-green' : '--p-rose'})"/>`));
      out.push(`<text class="b" x="${X(0.04)}" y="${Y(0.08)}" style="fill:var(--p-blue)">AP (101 recall points) = ${f2(ap)}</text>`);
      $('svg').innerHTML = out.join('');
      $('.c9det-list').innerHTML = `<div><b>#</b><b>score</b><b>IoU</b><b>result</b></div>` + D.map((d, i) => `<div class="${tp[i] ? 'tp' : 'fp'}"><span>${i + 1}</span><span>${f2(d[0])}</span><span>${d[1] < 0 ? '–' : f2(d[2])}</span><span>${tp[i] ? 'hit, object ' + (d[1] + 1) : d[1] < 0 ? 'false, background' : d[2] < t ? 'false, IoU too low' : 'false, duplicate'}</span></div>`).join('');
      $('[data-o=ap]').textContent = f2(ap); $('[data-o=ap50]').textContent = f2(ap50); $('[data-o=apc]').textContent = f2(apc);
      const nTP = tp.filter(Boolean).length;
      $('.c9det-msg').innerHTML = `At IoU ≥ ${f2(t)}, <b>${nTP} of 16</b> detections are true positives (green) and the final recall is ${f2(R[R.length - 1])}. ` +
        (t <= 0.5 ? 'This is the PASCAL VOC (Visual Object Classes) criterion, AP50. Raise the threshold: loose boxes turn red.' : t >= 0.9 ? 'Only very tight boxes count now. The COCO (Common Objects in Context) metric averages AP over all ten thresholds 0.50, 0.55, …, 0.95.' : 'Each step up turns the loosest remaining box into a false positive, and the curve drops.');
    }
    i1.oninput = render;
    render();
    return { redraw() {}, onSlide() {}, destroy() {} };
  };
})();
