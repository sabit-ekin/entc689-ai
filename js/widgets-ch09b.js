/* Chapter 9 simulations (section 9.4, transfer learning).
   c9tlstages  Explainer: a pretrained ResNet-50, step by step: new head, freeze, unfreeze the top stage, per-layer learning rates
   c9tlunfreeze  Playground: a real, tiny transfer experiment run in the browser. A small network is pretrained on a big
                 20-class task A; five strategies are then trained on a small 3-class task B and tested
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   Pure logic lives in W.c9tllib so it can be tested with node. The numbers quoted in Section 9.4 come from it. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});

  /* ---------------- seeded random numbers ---------------- */
  function rng(seed) {
    let a = seed >>> 0;
    const u = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const n = () => { let p = 0, q = 0; while (p === 0) p = u(); q = u(); return Math.sqrt(-2 * Math.log(p)) * Math.cos(2 * Math.PI * q); };
    return { u, n };
  }

  /* ---------------- the synthetic world ----------------
     Inputs x: 16 numbers drawn from a standard normal (stand-ins for an image).
     Hidden "true features" h = relu(H x + c), 12 of them. Task A (the big pretraining task, like ImageNet) has 20 classes:
     the label is the largest of 20 linear read-outs of h. Task B (yours) has 3 classes read out from features of which
     a fraction `share` are the same as task A's (1 = same features, 0.5 = half shared, 0 = all new features). */
  const D = 16, NH = 12, NA = 20, NB = 3, SIZES = [24, 24, 16];
  function rows(r, nout, nin) { const M = []; for (let i = 0; i < nout; i++) { const w = new Float64Array(nin); for (let j = 0; j < nin; j++) w[j] = r.n() / Math.sqrt(nin); M.push(w); } return M; }
  function makeWorld(seed = 1) {
    const r = rng(seed);
    const H = rows(r, NH, D), Hn = rows(r, NH, D), c = Array.from({ length: NH }, () => 0.2 * r.n());
    return { H, Hn, c, A: rows(r, NA, NH), B: rows(r, NB, NH), cm: {} };
  }
  function trueFeatures(w, share, x) {
    const k = Math.round(share * NH), h = new Float64Array(NH);
    for (let i = 0; i < NH; i++) { const v = i < k ? w.H[i] : w.Hn[i]; let s = w.c[i]; for (let j = 0; j < D; j++) s += v[j] * x[j]; h[i] = s > 0 ? s : 0; }
    return h;
  }
  const readout = (R, h) => R.map(v => { let s = 0; for (let j = 0; j < v.length; j++) s += v[j] * h[j]; return s; });
  function drawX(r) { const x = new Float64Array(D); for (let j = 0; j < D; j++) x[j] = r.n(); return x; }
  // subtract each class's average read-out so that the classes are roughly balanced
  function centers(w, task, share) {
    const key = task + share;
    if (!w.cm[key]) {
      const r = rng(4242), R = task === 'A' ? w.A : w.B, m = new Float64Array(R.length);
      for (let k = 0; k < 3000; k++) readout(R, trueFeatures(w, task === 'A' ? 1 : share, drawX(r))).forEach((v, c) => { m[c] += v / 3000; });
      w.cm[key] = m;
    }
    return w.cm[key];
  }
  function makeTask(w, task, share, n, seed) {
    const r = rng(seed), R = task === 'A' ? w.A : w.B, cm = centers(w, task, share), X = [], y = [];
    for (let k = 0; k < n; k++) {
      const x = drawX(r), z = readout(R, trueFeatures(w, task === 'A' ? 1 : share, x));
      let c = 0; for (let i = 1; i < z.length; i++) if (z[i] - cm[i] > z[c] - cm[c]) c = i;
      X.push(x); y.push(c);
    }
    return { X, y };
  }

  /* ---------------- a small network: 16 -> 24 -> 24 -> 16 -> classes (three ReLU blocks and a linear head) ---------------- */
  function layer(r, nout, nin, gain) { const W = new Float64Array(nout * nin); for (let i = 0; i < W.length; i++) W[i] = r.n() * gain / Math.sqrt(nin); return { W, b: new Float64Array(nout), nin, nout }; }
  function newNet(seed, nclass) {
    const r = rng(seed), dims = [D].concat(SIZES), L = [];
    for (let k = 0; k < SIZES.length; k++) L.push(layer(r, dims[k + 1], dims[k], Math.SQRT2));
    L.push(layer(r, nclass, SIZES[SIZES.length - 1], 1));
    return L;
  }
  const clone = L => L.map(l => ({ W: Float64Array.from(l.W), b: Float64Array.from(l.b), nin: l.nin, nout: l.nout }));
  const nParams = l => l.W.length + l.b.length;
  function forward(L, x) {
    const acts = [x];
    let a = x;
    for (let k = 0; k < L.length; k++) {
      const l = L[k], o = new Float64Array(l.nout), last = k === L.length - 1;
      for (let i = 0; i < l.nout; i++) { let s = l.b[i]; const off = i * l.nin; for (let j = 0; j < l.nin; j++) s += l.W[off + j] * a[j]; o[i] = last || s > 0 ? s : 0; }
      acts.push(o); a = o;
    }
    return acts;
  }
  function predict(L, x) { const z = forward(L, x).pop(); let c = 0; for (let i = 1; i < z.length; i++) if (z[i] > z[c]) c = i; return c; }
  function accuracy(L, T) { let s = 0; for (let i = 0; i < T.X.length; i++) s += predict(L, T.X[i]) === T.y[i] ? 1 : 0; return s / T.X.length; }
  // A trainer that can be advanced a few steps at a time (so the page never freezes).
  // lrs[k] is layer k's Adam learning rate; 0 means frozen (no gradient is even computed below the lowest trainable layer).
  function trainer(L, T, lrs, batch, seed) {
    const r = rng(seed), n = T.X.length, bs = Math.min(batch, n), b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const m = L.map(l => [new Float64Array(l.W.length), new Float64Array(l.b.length)]), v = L.map(l => [new Float64Array(l.W.length), new Float64Array(l.b.length)]);
    let lowest = L.length; for (let k = 0; k < L.length; k++) if (lrs[k] > 0) { lowest = k; break; }
    let t = 0;
    function step() {
      t++;
      const g = L.map(l => [new Float64Array(l.W.length), new Float64Array(l.b.length)]);
      for (let q = 0; q < bs; q++) {
        const i = bs === n ? q : Math.floor(r.u() * n), acts = forward(L, T.X[i]), z = acts[acts.length - 1];
        let mx = -Infinity; for (let c = 0; c < z.length; c++) mx = Math.max(mx, z[c]);
        let se = 0; const p = new Float64Array(z.length); for (let c = 0; c < z.length; c++) { p[c] = Math.exp(z[c] - mx); se += p[c]; }
        let delta = new Float64Array(z.length); for (let c = 0; c < z.length; c++) delta[c] = p[c] / se - (c === T.y[i] ? 1 : 0);
        for (let k = L.length - 1; k >= lowest; k--) {
          const l = L[k], a = acts[k], gW = g[k][0], gb = g[k][1];
          for (let o = 0; o < l.nout; o++) { const d = delta[o]; if (d === 0) continue; gb[o] += d; const off = o * l.nin; for (let j = 0; j < l.nin; j++) gW[off + j] += d * a[j]; }
          if (k > lowest) {
            const nd = new Float64Array(l.nin);
            for (let o = 0; o < l.nout; o++) { const d = delta[o]; if (d === 0) continue; const off = o * l.nin; for (let j = 0; j < l.nin; j++) nd[j] += l.W[off + j] * d; }
            for (let j = 0; j < l.nin; j++) if (a[j] <= 0) nd[j] = 0;
            delta = nd;
          }
        }
      }
      for (let k = lowest; k < L.length; k++) {
        if (!(lrs[k] > 0)) continue;
        const lr = lrs[k] * Math.sqrt(1 - Math.pow(b2, t)) / (1 - Math.pow(b1, t));
        for (let s = 0; s < 2; s++) {
          const P = s ? L[k].b : L[k].W, G = g[k][s], M = m[k][s], V = v[k][s];
          for (let j = 0; j < P.length; j++) { const gr = G[j] / bs; M[j] = b1 * M[j] + (1 - b1) * gr; V[j] = b2 * V[j] + (1 - b2) * gr * gr; P[j] -= lr * M[j] / (Math.sqrt(V[j]) + eps); }
        }
      }
    }
    return { run(k) { for (let i = 0; i < k; i++) step(); return t; }, get t() { return t; }, net: L };
  }

  /* ---------------- the experiment protocol (fixed; Section 9.4 quotes its results) ---------------- */
  const P = {
    world: 1, nA: 6000, preSteps: 4000, preLr: 3e-3, batch: 32,
    steps: 400, headLr: 3e-3, bodyLr: 3e-3, reps: 3, nTest: 600, evalEvery: 25,
    sizes: [30, 100, 300, 1000], shares: [1, 0.5, 0],
    // strategies: how many of the three pretrained blocks are unfrozen (counted from the top); 'scratch' = random start
    strategies: [{ key: 'head', unf: 0, name: 'Head only' }, { key: 'b3', unf: 1, name: '+ block 3' }, { key: 'b23', unf: 2, name: '+ blocks 2–3' },
      { key: 'all', unf: 3, name: 'All blocks' }, { key: 'scratch', unf: -1, name: 'From scratch' }]
  };
  function pretrainJob(w) {
    const T = makeTask(w, 'A', 1, P.nA, 11), L = newNet(5, NA), tr = trainer(L, T, [P.preLr, P.preLr, P.preLr, P.preLr], P.batch, 7);
    return { tr, total: P.preSteps, net: L };
  }
  // Network and learning rates for one strategy, starting from the pretrained network `pre`.
  function setup(pre, strat, rep) {
    if (strat.unf < 0) return { L: newNet(50 + rep, NB), lrs: [P.headLr, P.headLr, P.headLr, P.headLr] };
    const L = clone(pre).slice(0, 3).concat([newNet(60 + rep, NB)[3]]), lrs = [0, 0, 0, P.headLr];
    for (let k = 3 - strat.unf; k < 3; k++) lrs[k] = P.bodyLr;
    return { L, lrs };
  }
  const trainSeed = (n, rep) => 200 + rep * 7 + n;
  const testTask = (w, share) => makeTask(w, 'B', share, P.nTest, 100);
  function trainableCount(strat) {
    const L = newNet(1, NB);
    if (strat.unf < 0) return L.reduce((s, l) => s + nParams(l), 0);
    let s = nParams(L[3]); for (let k = 3 - strat.unf; k < 3; k++) s += nParams(L[k]); return s;
  }
  // Synchronous version of the whole experiment for one (n, share): used by node tests and to compute the notes' numbers.
  function runCell(w, pre, n, share) {
    const Tt = testTask(w, share), out = {};
    P.strategies.forEach(st => {
      let acc = 0; const curve = [];
      for (let rep = 0; rep < P.reps; rep++) {
        const T = makeTask(w, 'B', share, n, trainSeed(n, rep)), s = setup(pre, st, rep), tr = trainer(s.L, T, s.lrs, P.batch, 9 + rep);
        for (let e = 0; e <= P.steps; e += P.evalEvery) { if (e) tr.run(P.evalEvery); curve[e / P.evalEvery] = (curve[e / P.evalEvery] || 0) + accuracy(s.L, Tt) / P.reps; }
        acc += accuracy(s.L, Tt) / P.reps;
      }
      out[st.key] = { acc, curve };
    });
    return out;
  }
  function majority(T) { const c = new Array(NB).fill(0); T.y.forEach(v => { c[v]++; }); return Math.max(...c) / T.y.length; }

  /* ---------------- ResNet-50 numbers for the Explainer (from the torchvision architecture; total 25,557,032) ---------------- */
  const RN50 = { stem: 9536, stages: [215808, 1219584, 7098368, 14964736], fc: 2048 * 1000 + 1000, feat: 2048 };
  const rnHead = K => RN50.feat * K + K;
  const rnTotal = K => RN50.stem + RN50.stages.reduce((s, v) => s + v, 0) + rnHead(K);
  // per-layer learning rates of discriminative fine-tuning: each group down from the top gets lr / factor
  const layerLrs = (top, groups, factor = 2.6) => Array.from({ length: groups }, (_, i) => top / Math.pow(factor, groups - 1 - i));

  W.c9tllib = { rng, makeWorld, makeTask, newNet, clone, forward, accuracy, trainer, P, pretrainJob, setup, runCell, testTask, majority, trainableCount, nParams, RN50, rnHead, rnTotal, layerLrs };
  if (typeof document === 'undefined') return;

  /* ---------------- shared DOM helpers ---------------- */
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const reduced = () => (root.GD && root.GD.reducedMotion) ? root.GD.reducedMotion() : false;
  const big = v => v.toLocaleString('en-US');
  const pct = v => (100 * v).toFixed(0) + ' %';

  if (!document.getElementById('c9tl-style')) {
    const st = document.createElement('style'); st.id = 'c9tl-style';
    st.textContent = `
.c9tl-svg { width: 100%; display: block; }
html.slides .c9tl-svg { max-height: 15em; }
.c9tl-svg .pf { fill: var(--ps); stroke: var(--pc); stroke-width: 1.6; }
.c9tl-svg .ps { stroke: var(--pc); fill: none; stroke-width: 2.4; }
.c9tl-svg .pd { fill: var(--pc); stroke: none; }
.c9tl-svg text { font: 500 12.5px var(--ui); fill: var(--ink); }
.c9tl-svg text.sm { font-size: 11px; fill: var(--ink-2); }
.c9tl-svg text.b { font-weight: 700; }
.c9tl-svg .ax { stroke: var(--line); stroke-width: 1; }
.c9tl-svg .guide { stroke: var(--ink-2); stroke-width: 1; stroke-dasharray: 4 3; }
.c9tl-svg .frz { fill: var(--p-slate-soft); stroke: var(--p-slate); stroke-width: 1.6; }
.c9tl-svg .trn { fill: var(--p-orange-soft); stroke: var(--p-orange); stroke-width: 2.2; }
.c9tl-svg .pre { fill: var(--p-blue-soft); stroke: var(--p-blue); stroke-width: 1.6; }
.c9tl-svg .new { fill: var(--p-green-soft); stroke: var(--p-green); stroke-width: 2.2; }
.c9tl-svg .old { fill: var(--sunk); stroke: var(--line); stroke-width: 1.4; stroke-dasharray: 4 3; }
.c9tl-svg text.tf { fill: var(--p-orange); font-weight: 700; }
.c9tl-svg text.tz { fill: var(--p-slate); font-weight: 700; }
.c9tl-svg text.tp { fill: var(--p-blue); font-weight: 700; }
.c9tl-svg text.tn { fill: var(--p-green); font-weight: 700; }
.c9tl-svg .lock { fill: none; stroke: var(--p-slate); stroke-width: 1.6; stroke-linecap: round; }
.c9tl-svg .bar { stroke-width: 1.5; }
.c9tl-seg { display: inline-flex; flex-wrap: wrap; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; margin: .1em 0 .45em; }
.c9tl-seg button { font: 600 .78em var(--ui); padding: .34em .55em; border: 0; border-right: 1px solid var(--line); background: var(--surface); color: var(--ink); cursor: pointer; }
.c9tl-seg button:last-child { border-right: 0; }
.c9tl-seg button.on { background: var(--p-blue); color: var(--surface); }
.c9tl-lab { font: 700 .74em var(--ui); color: var(--ink-2); display: block; margin-top: .15em; }
html.slides .c9tl-lab { font-size: .66em; margin-top: 0; }
html.slides .c9tl-seg { margin-bottom: .25em; }
html.slides .c9tl-seg button { font-size: .7em; padding: .26em .42em; }
.c9tl-msg { font: 400 .84em/1.45 var(--ui); color: var(--ink); background: var(--sunk); border-radius: 8px; padding: .45em .65em; height: 6.4em; overflow: auto; }
html.slides .c9tl-msg { height: 4.7em; font-size: .8em; }
.c9tl-msg b { color: var(--p-blue); }
.c9tl-pills { display: flex; flex-wrap: wrap; gap: .3em; margin: .1em 0 .4em; }
.c9tl-pills span { font: 700 .7em var(--ui); padding: .28em .6em; border-radius: 999px; border: 1.5px solid var(--line); color: var(--ink-2); }
.c9tl-pills span.done { border-color: var(--p-blue); color: var(--p-blue); }
.c9tl-pills span.on { background: var(--p-blue); border-color: var(--p-blue); color: var(--surface); }
.c9tl-pad { padding: .2em .8em .8em; }
.c9tl-prog { height: .35em; border-radius: 99px; background: var(--sunk); overflow: hidden; margin: .3em 0 .1em; }
.c9tl-prog i { display: block; height: 100%; width: 0; background: var(--p-blue); }`;
    document.head.appendChild(st);
  }

  /* ====================================================================
     c9tlstages: freeze, replace, unfreeze (ResNet-50, three classes)
     ==================================================================== */
  W.c9tlstages = function (el) {
    const L = W.c9tllib, K = 3, tot = L.rnTotal(K), head = L.rnHead(K), S = L.RN50.stages;
    const lrs = L.layerLrs(1e-3, 6);   // stem, layer1..layer4, head
    const sci = v => { const e = Math.floor(Math.log10(v)), m = v / Math.pow(10, e); return (Math.abs(m - 1) < 0.005 ? '' : m.toFixed(1) + '·') + '10' + ({ '-3': '⁻³', '-4': '⁻⁴', '-5': '⁻⁵', '-6': '⁻⁶' }[e] || '^' + e); };
    const BLOCKS = [
      { name: 'stem', sees: 'edges, color', p: L.RN50.stem },
      { name: 'stage 1', sees: 'corners, lines', p: S[0] },
      { name: 'stage 2', sees: 'textures', p: S[1] },
      { name: 'stage 3', sees: 'object parts', p: S[2] },
      { name: 'stage 4', sees: 'whole objects', p: S[3] }
    ];
    // state per step: for each of the 5 blocks 'pre' | 'frz' | 'trn'; head 'old' | 'new-pre' | 'trn'; learning rates shown
    const sum = a => a.reduce((s, v) => s + v, 0);
    const STEPS = [
      { t: '1 Pretrained', blk: ['pre', 'pre', 'pre', 'pre', 'pre'], head: 'old',
        cap: `<b>A network trained on ImageNet.</b> About 1.2 million labeled photos in 1,000 classes. Its stages turn pixels into ever more abstract features; its last layer maps 2,048 features to 1,000 class scores (${big(L.RN50.fc)} weights). In total ${big(L.rnTotal(1000))} parameters.` },
      { t: '2 New head', blk: ['pre', 'pre', 'pre', 'pre', 'pre'], head: 'new',
        cap: `<b>Cut off the old head, attach a new one.</b> Your task has 3 classes (good part, scratch, dent), so the new last layer maps 2,048 features to 3 scores: 2,048 · 3 + 3 = ${big(head)} weights, started at random. Everything else keeps its pretrained values.` },
      { t: '3 Feature extraction', blk: ['frz', 'frz', 'frz', 'frz', 'frz'], head: 'trn', lr: [null, null, null, null, null, 1e-3],
        cap: `<b>Freeze the backbone, train only the head.</b> Trainable: ${big(head)} of ${big(tot)} parameters (${(100 * head / tot).toFixed(3)} %). This is a linear probe on fixed features: fast, and hard to overfit with a few hundred images.` },
      { t: '4 Unfreeze stage 4', blk: ['frz', 'frz', 'frz', 'frz', 'trn'], head: 'trn', lr: [null, null, null, null, 1e-4, 1e-3],
        cap: `<b>Fine-tune the top stage with a smaller learning rate.</b> Stage 4 alone holds ${big(S[3])} weights, so trainable jumps to ${big(head + S[3])} (${(100 * (head + S[3]) / tot).toFixed(1)} % of the network). Do this only after the head has trained, and watch the validation loss.` },
      { t: '5 Everything, graded', blk: ['trn', 'trn', 'trn', 'trn', 'trn'], head: 'trn', lr: lrs,
        cap: `<b>Unfreeze everything, with smaller steps lower down.</b> Discriminative learning rates: each group gets the rate of the group above divided by 2.6 (the rule of ULMFiT, Universal Language Model Fine-tuning). Gradual unfreezing reaches this state one stage at a time. Trainable: all ${big(tot)}.` }
    ];
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Freeze, replace, unfreeze')}</b><span class="mini">ResNet-50 adapted to 3 classes; parameter counts from its architecture</span></div>
      <div class="c9tl-pad" style="padding-top:.6em">
        <svg class="c9tl-svg" viewBox="0 0 760 236" role="img" aria-label="A ResNet-50 drawn as five blocks and a head, colored by whether each part is pretrained, frozen or trainable"></svg>
        <div class="c9tl-pills">${STEPS.map((s, i) => `<span data-s="${i}">${s.t}</span>`).join('')}</div>
        <div class="c9tl-msg" aria-live="polite"></div>
        <div class="btns" style="margin-top:.5em"><button class="btn" data-a="back">Back</button><button class="btn" data-a="next">Next</button><button class="btn primary" data-a="play">Play</button></div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('svg');
    let step = 0, timer = 0;
    const lock = (x, y) => `<g transform="translate(${x},${y})"><rect class="lock" x="-6" y="0" width="12" height="9" rx="1.5"/><path class="lock" d="M-3.5,0 v-3 a3.5,3.5 0 0 1 7,0 v3"/></g>`;
    function render() {
      const s = STEPS[step], bw = 98, gap = 12, x0 = 92, y0 = 44, h = 118;
      let out = `<text class="b" x="10" y="20">input</text><text class="sm" x="10" y="36">224 × 224</text>`;
      // input image glyph
      out += `<rect x="12" y="${y0 + 26}" width="62" height="62" rx="4" style="fill:var(--sunk);stroke:var(--line)"/><path d="M18,${y0 + 80} l14,-18 l10,10 l8,-8 l18,16 z" style="fill:var(--p-teal-soft);stroke:var(--p-teal)"/><circle cx="58" cy="${y0 + 40}" r="6" style="fill:var(--p-gold-soft);stroke:var(--p-gold)"/>`;
      BLOCKS.forEach((b, i) => {
        const x = x0 + i * (bw + gap), st = s.blk[i], cls = st, tcls = st === 'pre' ? 'tp' : st === 'frz' ? 'tz' : 'tf';
        out += `<line class="ax" x1="${x - gap}" y1="${y0 + h / 2}" x2="${x}" y2="${y0 + h / 2}" style="stroke:var(--ink-2)"/>`;
        out += `<rect class="${cls}" x="${x}" y="${y0}" width="${bw}" height="${h}" rx="8"/>`;
        out += `<text class="${tcls}" x="${x + bw / 2}" y="${y0 + 22}" text-anchor="middle">${b.name}</text>`;
        out += `<text class="sm" x="${x + bw / 2}" y="${y0 + 42}" text-anchor="middle">${b.sees}</text>`;
        // depth glyph: simple → complex
        const gx = x + bw / 2, gy = y0 + 70;
        out += [
          `<path d="M${gx - 16},${gy + 10} l12,-20 M${gx - 2},${gy + 10} l12,-20 M${gx + 12},${gy + 10} l8,-14" class="lock" style="stroke:var(--ink-2)"/>`,
          `<path d="M${gx - 16},${gy - 10} h14 v20 M${gx + 4},${gy + 10} h14 v-20" class="lock" style="stroke:var(--ink-2)"/>`,
          `<path d="M${gx - 18},${gy - 8} q6,-6 12,0 t12,0 t12,0 M${gx - 18},${gy + 2} q6,-6 12,0 t12,0 t12,0 M${gx - 18},${gy + 12} q6,-6 12,0 t12,0 t12,0" class="lock" style="stroke:var(--ink-2)"/>`,
          `<circle cx="${gx - 8}" cy="${gy}" r="7" class="lock" style="stroke:var(--ink-2)"/><circle cx="${gx + 10}" cy="${gy}" r="7" class="lock" style="stroke:var(--ink-2)"/><path d="M${gx - 1},${gy} h4" class="lock" style="stroke:var(--ink-2)"/>`,
          `<path d="M${gx - 20},${gy + 6} h40 l-6,-10 h-10 l-4,-6 h-10 l-4,6 h-6 z" class="lock" style="stroke:var(--ink-2)"/><circle cx="${gx - 10}" cy="${gy + 9}" r="4" class="lock" style="stroke:var(--ink-2)"/><circle cx="${gx + 10}" cy="${gy + 9}" r="4" class="lock" style="stroke:var(--ink-2)"/>`
        ][i];
        out += `<text class="sm" x="${x + bw / 2}" y="${y0 + h - 10}" text-anchor="middle">${big(b.p)} w</text>`;
        if (st === 'frz') out += lock(x + bw / 2, y0 + h + 12);
        if (st === 'trn' && s.lr && s.lr[i]) out += `<text class="tf" x="${x + bw / 2}" y="${y0 + h + 22}" text-anchor="middle">lr ${sci(s.lr[i])}</text>`;
      });
      // head
      const hx = x0 + 5 * (bw + gap), hw = 90;
      out += `<line class="ax" x1="${hx - gap}" y1="${y0 + h / 2}" x2="${hx}" y2="${y0 + h / 2}" style="stroke:var(--ink-2)"/>`;
      if (s.head === 'old') {
        out += `<rect class="pre" x="${hx}" y="${y0}" width="${hw}" height="${h}" rx="8"/><text class="tp" x="${hx + hw / 2}" y="${y0 + 22}" text-anchor="middle">head</text><text class="sm" x="${hx + hw / 2}" y="${y0 + 42}" text-anchor="middle">1,000 classes</text><text class="sm" x="${hx + hw / 2}" y="${y0 + 64}" text-anchor="middle">cat, truck,</text><text class="sm" x="${hx + hw / 2}" y="${y0 + 80}" text-anchor="middle">mushroom, …</text><text class="sm" x="${hx + hw / 2}" y="${y0 + h - 10}" text-anchor="middle">${big(L.RN50.fc)} w</text>`;
      } else {
        const cls = s.head === 'new' ? 'new' : 'trn', tc = s.head === 'new' ? 'tn' : 'tf';
        out += `<rect class="${cls}" x="${hx}" y="${y0}" width="${hw}" height="${h}" rx="8"/><text class="${tc}" x="${hx + hw / 2}" y="${y0 + 22}" text-anchor="middle">new head</text><text class="sm" x="${hx + hw / 2}" y="${y0 + 42}" text-anchor="middle">3 classes</text><text class="sm" x="${hx + hw / 2}" y="${y0 + 64}" text-anchor="middle">good, scratch,</text><text class="sm" x="${hx + hw / 2}" y="${y0 + 80}" text-anchor="middle">dent</text><text class="sm" x="${hx + hw / 2}" y="${y0 + h - 10}" text-anchor="middle">${big(head)} w</text>`;
        if (s.lr && s.lr[5]) out += `<text class="tf" x="${hx + hw / 2}" y="${y0 + h + 22}" text-anchor="middle">lr ${sci(s.lr[5])}</text>`;
      }
      // legend + trainable count
      const trainable = s.head === 'old' || s.head === 'new' ? null : head + sum(BLOCKS.map((b, i) => s.blk[i] === 'trn' ? b.p : 0));
      out += `<g transform="translate(92,214)"><rect class="pre" x="0" y="-11" width="14" height="14" rx="3"/><text class="sm" x="20" y="0">pretrained</text>` +
        `<rect class="frz" x="96" y="-11" width="14" height="14" rx="3"/><text class="sm" x="116" y="0">frozen</text>` +
        `<rect class="trn" x="172" y="-11" width="14" height="14" rx="3"/><text class="sm" x="192" y="0">trained now</text>` +
        `<rect class="new" x="266" y="-11" width="14" height="14" rx="3"/><text class="sm" x="286" y="0">new, random</text></g>`;
      out += `<text class="b" x="752" y="20" text-anchor="end">${trainable === null ? '' : 'trainable: ' + big(trainable) + ' of ' + big(tot)}</text>`;
      svg.innerHTML = out;
      $('.c9tl-msg').innerHTML = s.cap;
      el.querySelectorAll('[data-s]').forEach((p, i) => { p.classList.toggle('on', i === step); p.classList.toggle('done', i < step); });
      $('[data-a=back]').disabled = step === 0; $('[data-a=next]').disabled = step === STEPS.length - 1;
    }
    function stop() { clearInterval(timer); timer = 0; $('[data-a=play]').textContent = 'Play'; }
    function play() {
      if (timer) { stop(); return; }
      if (reduced()) { step = STEPS.length - 1; render(); return; }
      step = step >= STEPS.length - 1 ? 0 : step + 1; render(); $('[data-a=play]').textContent = 'Pause';
      timer = setInterval(() => { if (!el.offsetParent || step >= STEPS.length - 1) { stop(); return; } step++; render(); if (step >= STEPS.length - 1) stop(); }, 2800);
    }
    $('[data-a=back]').onclick = () => { stop(); step = Math.max(0, step - 1); render(); };
    $('[data-a=next]').onclick = () => { stop(); step = Math.min(STEPS.length - 1, step + 1); render(); };
    $('[data-a=play]').onclick = play;
    render();
    return { redraw() {}, onSlide() {}, destroy() { stop(); } };
  };

  /* ====================================================================
     c9tlunfreeze: how much to unfreeze? A real experiment, in timed chunks
     ==================================================================== */
  // The pretrained network is shared by every instance of the widget and computed once.
  const shared = { world: null, pre: null, job: null, cache: {} };
  W.c9tlunfreeze = function (el) {
    const L = W.c9tllib, Pp = L.P;
    if (!shared.world) shared.world = L.makeWorld(Pp.world);
    const SIM = [{ v: 1, name: 'Same features' }, { v: 0.5, name: 'Half shared' }, { v: 0, name: 'All new' }];
    const COL = { head: 'p-teal', b3: 'p-blue', b23: 'p-purple', all: 'p-orange', scratch: 'p-rose' };
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'How much to unfreeze?')}</b><span class="mini">a tiny network, trained in your browser on synthetic data</span></div>
      <div class="bench-b">
        <div>
          <svg class="c9tl-svg" viewBox="0 0 440 300" role="img" aria-label="Test accuracy of five strategies as bars, and the selected strategy's learning curve next to training from scratch"></svg>
          <div class="c9tl-prog" aria-hidden="true"><i></i></div>
        </div>
        <div class="panel">
          <span class="c9tl-lab">Labeled images for task B</span>
          <div class="c9tl-seg" data-g="n" role="group" aria-label="Training set size">${Pp.sizes.map(v => `<button type="button" data-v="${v}">${v}</button>`).join('')}</div>
          <span class="c9tl-lab">Task B's features vs. task A's</span>
          <div class="c9tl-seg" data-g="s" role="group" aria-label="Similarity">${SIM.map(s => `<button type="button" data-v="${s.v}">${s.name}</button>`).join('')}</div>
          <span class="c9tl-lab">Strategy to inspect</span>
          <div class="c9tl-seg" data-g="k" role="group" aria-label="Strategy">${Pp.strategies.map(s => `<button type="button" data-v="${s.key}">${s.name}</button>`).join('')}</div>
          <div class="btns"><button class="btn primary" data-a="run">Train all five</button></div>
          <div class="metrics"><div><span>Trainable weights</span><b data-o="par"></b></div><div><span>Test accuracy</span><b data-o="acc"></b></div><div><span>From scratch</span><b data-o="scr"></b></div></div>
          <div class="c9tl-msg" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('svg');
    let n = 30, share = 1, key = 'head', busy = false, timer = 0, dead = false, paused = null, status = '', progF = 0;
    const cacheKey = () => n + '|' + share;
    function setSeg() {
      el.querySelectorAll('[data-g=n] button').forEach(b => b.classList.toggle('on', +b.dataset.v === n));
      el.querySelectorAll('[data-g=s] button').forEach(b => b.classList.toggle('on', +b.dataset.v === share));
      el.querySelectorAll('[data-g=k] button').forEach(b => b.classList.toggle('on', b.dataset.v === key));
    }
    function prog(f) { progF = f; $('.c9tl-prog i').style.width = (100 * f).toFixed(1) + '%'; }
    function render(msg) {
      setSeg();
      const res = shared.cache[cacheKey()], strat = Pp.strategies.find(s => s.key === key);
      const Tt = L.testTask(shared.world, share), maj = L.majority(Tt);
      // network strip
      let out = `<text class="b" x="8" y="16">Network: 3 blocks + head</text>`;
      ['block 1', 'block 2', 'block 3', 'head'].forEach((nm, i) => {
        const x = 186 + i * 63, trn = strat.unf < 0 || i === 3 || i >= 3 - strat.unf, isNew = strat.unf < 0 || i === 3;
        out += `<rect class="${trn ? 'trn' : 'frz'}" x="${x}" y="4" width="56" height="20" rx="4"/><text class="sm" x="${x + 28}" y="18" text-anchor="middle" style="fill:var(--ink)">${nm}</text>`;
        if (isNew) out += `<circle cx="${x + 52}" cy="8" r="3" style="fill:var(--p-green)"/>`;
      });
      // bars
      const bx = 112, bwid = 300, by = 40, bh = 19, sx = a => bx + a * bwid;
      out += [0, 0.25, 0.5, 0.75, 1].map(t => `<line class="ax" x1="${sx(t)}" y1="${by - 4}" x2="${sx(t)}" y2="${by + 5 * 23}"/><text class="sm" x="${sx(t)}" y="${by + 5 * 23 + 12}" text-anchor="middle">${t * 100}</text>`).join('');
      Pp.strategies.forEach((s, i) => {
        const y = by + i * 23, on = s.key === key, a = res ? res[s.key].acc : null;
        out += `<text x="${bx - 6}" y="${y + 14}" text-anchor="end" class="${on ? 'b' : ''}">${s.name}</text>`;
        if (a !== null) out += `<g class="${COL[s.key]}"><rect class="pf bar" x="${bx}" y="${y}" width="${(a * bwid).toFixed(1)}" height="${bh}" rx="3" style="${on ? 'stroke-width:3' : ''}"/></g><text x="${(sx(a) + 4).toFixed(1)}" y="${y + 14}" class="${on ? 'b' : ''}">${(100 * a).toFixed(0)}</text>`;
      });
      out += `<line class="guide" x1="${sx(maj)}" y1="${by - 2}" x2="${sx(maj)}" y2="${by + 5 * 23}"/><text class="sm" x="8" y="${by + 5 * 23 + 24}">dashed: always guess the biggest class, ${(100 * maj).toFixed(0)}</text>`;
      out += `<text class="sm" x="${bx + bwid}" y="${by + 5 * 23 + 24}" text-anchor="end">test accuracy, % (${Pp.nTest} test images)</text>`;
      // learning curves
      const cx = 46, cw = 380, cy = 196, ch = 82, X = e => cx + e / (Pp.steps / Pp.evalEvery) * cw, Y = a => cy + ch - a * ch;
      out += `<line class="ax" x1="${cx}" y1="${cy + ch}" x2="${cx + cw}" y2="${cy + ch}"/><line class="ax" x1="${cx}" y1="${cy}" x2="${cx}" y2="${cy + ch}"/>`;
      out += `<text class="sm" x="${cx - 4}" y="${cy + 4}" text-anchor="end">100</text><text class="sm" x="${cx - 4}" y="${cy + ch}" text-anchor="end">0</text><text class="sm" x="${cx + cw}" y="${cy + ch + 13}" text-anchor="end">training steps (0 to ${Pp.steps})</text>`;
      out += `<line class="guide" x1="${cx}" y1="${Y(maj)}" x2="${cx + cw}" y2="${Y(maj)}"/>`;
      if (res) {
        const line = (k, w) => `<g class="${COL[k]}"><path class="ps" style="fill:none;stroke-width:${w}" d="${res[k].curve.map((a, e) => (e ? 'L' : 'M') + X(e).toFixed(1) + ',' + Y(a).toFixed(1)).join('')}"/></g>`;
        if (key !== 'scratch') out += line('scratch', 2);
        out += line(key, 3.2);
        out += `<g class="${COL[key]}"><text class="pt b" x="${cx + 8}" y="${cy + 12}">${strat.name}</text></g>` + (key !== 'scratch' ? `<g class="p-rose"><text class="pt" x="${cx + 8}" y="${cy + 27}">from scratch</text></g>` : '');
      } else out += `<text class="sm" x="${cx + cw / 2}" y="${cy + ch / 2}" text-anchor="middle">learning curves appear after training</text>`;
      svg.innerHTML = out;
      $('[data-o=par]').textContent = big(L.trainableCount(strat));
      $('[data-o=acc]').textContent = res ? pct(res[key].acc) : '–';
      $('[data-o=scr]').textContent = res ? pct(res.scratch.acc) : '–';
      $('.c9tl-msg').innerHTML = msg || explain(res);
      $('[data-a=run]').disabled = busy;
    }
    function explain(res) {
      if (!res) return `A network will be pretrained on <b>task A</b>: 6,000 examples, 20 classes. Pick how many labeled examples task B has and how much its features overlap with task A's, then press <b>Train all five</b>. Each strategy is trained 3 times for ${Pp.steps} steps and tested on ${Pp.nTest} new examples.`;
      const best = Pp.strategies.reduce((b, s) => res[s.key].acc > res[b.key].acc ? s : b, Pp.strategies[0]);
      const st = Pp.strategies.find(s => s.key === key), d = res[key].acc - res.scratch.acc;
      let m = `Best here: <b>${best.name}</b> (${pct(res[best.key].acc)}). `;
      if (key === 'scratch') m += 'From scratch is the reference: every weight starts at random and only task B\'s examples teach it.';
      else if (d > 0.05) m += `<b>${st.name}</b> beats training from scratch by ${(100 * d).toFixed(0)} points: task A's features help with task B.`;
      else if (d < -0.05) m += `<b>${st.name}</b> loses to training from scratch by ${(-100 * d).toFixed(0)} points: starting from task A's features hurts here. That is <b>negative transfer</b>.`;
      else m += `<b>${st.name}</b> and training from scratch are within ${Math.max(1, Math.round(Math.abs(100 * d)))} points: here the head start matters little.`;
      return m;
    }
    // Run the experiment for the current setting in timed chunks of about 40 ms.
    function runExperiment() {
      if (busy) return;
      const ck = cacheKey();
      if (shared.cache[ck]) { render(); return; }
      busy = true; status = '<b>Training…</b>'; render(status);
      const w = shared.world, Tt = L.testTask(w, share), nn = n, sh = share;
      const jobs = [];
      if (!shared.pre) { if (!shared.job) shared.job = L.pretrainJob(w); jobs.push({ pre: true }); }
      Pp.strategies.forEach(st => { for (let rep = 0; rep < Pp.reps; rep++) jobs.push({ st, rep }); });
      const res = {}; Pp.strategies.forEach(s => { res[s.key] = { acc: 0, curve: [] }; });
      let j = 0, cur = null, e = 0;
      const total = (shared.pre ? 0 : Pp.preSteps) + Pp.strategies.length * Pp.reps * Pp.steps;
      let done = 0;
      function finish() { busy = false; shared.cache[nn + '|' + sh] = res; prog(1); if (!dead) render(); }
      function slice() {
        if (dead) return;
        if (!el.offsetParent) { timer = 0; paused = slice; return; }   // hidden: stop; redraw/onSlide resumes
        const t0 = Date.now(), skip = reduced();
        while (Date.now() - t0 < 40 || skip) {
          if (j >= jobs.length) { finish(); return; }
          const jb = jobs[j];
          if (jb.pre) {
            if (shared.job.tr.t < Pp.preSteps) { shared.job.tr.run(Math.min(250, Pp.preSteps - shared.job.tr.t)); done += 250; }
            if (shared.job.tr.t >= Pp.preSteps) { shared.pre = shared.job.net; j++; }
            continue;
          }
          if (!cur) {
            const T = L.makeTask(w, 'B', sh, nn, 200 + jb.rep * 7 + nn), s = L.setup(shared.pre, jb.st, jb.rep);
            cur = { s, tr: L.trainer(s.L, T, s.lrs, Pp.batch, 9 + jb.rep) }; e = 0;
            res[jb.st.key].curve[0] = (res[jb.st.key].curve[0] || 0) + L.accuracy(s.L, Tt) / Pp.reps;
          }
          cur.tr.run(Pp.evalEvery); e++; done += Pp.evalEvery;
          res[jb.st.key].curve[e] = (res[jb.st.key].curve[e] || 0) + L.accuracy(cur.s.L, Tt) / Pp.reps;
          if (e * Pp.evalEvery >= Pp.steps) { res[jb.st.key].acc += L.accuracy(cur.s.L, Tt) / Pp.reps; cur = null; j++; }
        }
        prog(done / total);
        status = jobs[j] && jobs[j].pre ? '<b>Pretraining on task A</b> (once): 6,000 examples, 20 classes…' : `<b>Training…</b> ${jobs[j] ? jobs[j].st.name + ', run ' + (jobs[j].rep + 1) + ' of ' + Pp.reps : ''}`;
        render(status);
        timer = setTimeout(slice, 0);
      }
      prog(0); slice();
    }
    el.querySelectorAll('[data-g] button').forEach(b => b.onclick = () => {
      const g = b.parentElement.dataset.g;
      if (busy && g !== 'k') return;
      if (g === 'n') n = +b.dataset.v; else if (g === 's') share = +b.dataset.v; else key = b.dataset.v;
      if (busy) { prog(progF); render(status); return; }   // mid-training: keep progress and status
      prog(shared.cache[cacheKey()] ? 1 : 0); render();
    });
    function resume() { if (paused && !dead && el.offsetParent) { const f = paused; paused = null; timer = setTimeout(f, 0); } }
    $('[data-a=run]').onclick = runExperiment;
    render();
    return { redraw: resume, onSlide: resume, destroy() { dead = true; paused = null; clearTimeout(timer); } };
  };
})();
