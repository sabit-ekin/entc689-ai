/* Chapter 7 simulations: neural network training.
     Widgets.c7graph     a computational graph: step forward (values), step backward (local derivatives, gradients)
     Widgets.c7backprop  backpropagation on the 2-3-1 network of section 6.5, with one gradient-descent update
     Widgets.c7epochs    samples, batches, iterations and epochs as a grid of dots
     Widgets.c7curves    a small network trained in the browser: training and validation curves, with presets
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide(), play(), destroy() }.
   The math lives in plain functions on window.C7 so it can be tested without a DOM
   (in node: require this file; it exports C7).
   The injected <style> also carries table.c7-tbl and pre.c7-pseudo, which the Chapter 7 section files use. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const HAS_DOM = typeof document !== 'undefined';
  const W = (root.Widgets = root.Widgets || {});
  const C7 = (root.C7 = {});

  /* =====================================================================
     Pure logic (no DOM)
     ===================================================================== */
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const gaussian = r => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
  const sigmoid = z => 1 / (1 + Math.exp(-z));
  // binary cross-entropy from the logit z (stable for large |z|): ln(1 + e^z) - y z
  const bceLogit = (z, y) => Math.max(z, 0) + Math.log1p(Math.exp(-Math.abs(z))) - y * z;
  Object.assign(C7, { mulberry32, gaussian, sigmoid, bceLogit });

  /* ---------- 1. computational graphs ----------
     A graph is a list of nodes in topological order. Input nodes carry a value; the others have
     args (ids of their inputs), f (the value) and d (the local derivative with respect to each arg).
     pos is the node's place on the canvas as fractions of width and height. */
  C7.GRAPHS = {
    chain: {
      name: 'One path: J = (w·x + b − y)²',
      inputs: [['w', 2], ['x', 3], ['b', 1], ['y', 5]],
      nodes: [
        { id: 'w', pos: [0.1, 0.16] }, { id: 'x', pos: [0.1, 0.5] }, { id: 'b', pos: [0.1, 0.84] }, { id: 'y', pos: [0.42, 0.9] },
        { id: 'z', text: 'z = w·x + b', pos: [0.4, 0.42], args: ['w', 'x', 'b'], f: (w, x, b) => w * x + b, d: (w, x) => [x, w, 1] },
        { id: 'r', text: 'r = z − y', pos: [0.66, 0.42], args: ['z', 'y'], f: (z, y) => z - y, d: () => [1, -1] },
        { id: 'J', text: 'J = r²', pos: [0.89, 0.42], args: ['r'], f: r => r * r, d: r => [2 * r] }
      ]
    },
    fan: {
      name: 'Two paths: one value feeds two outputs',
      inputs: [['w', 1.5], ['x', 2], ['v1', 1], ['v2', -1]],
      consts: { y1: 2, y2: -5 },
      nodes: [
        { id: 'w', pos: [0.09, 0.3] }, { id: 'x', pos: [0.09, 0.7] }, { id: 'v1', label: 'v₁', pos: [0.4, 0.1] }, { id: 'v2', label: 'v₂', pos: [0.4, 0.9] },
        { id: 'h', text: 'h = w·x', pos: [0.33, 0.5], args: ['w', 'x'], f: (w, x) => w * x, d: (w, x) => [x, w] },
        { id: 'r1', label: 'r₁', text: 'r₁ = v₁·h − 2', pos: [0.63, 0.24], args: ['h', 'v1'], f: (h, v) => v * h - 2, d: (h, v) => [v, h] },
        { id: 'r2', label: 'r₂', text: 'r₂ = v₂·h + 5', pos: [0.63, 0.76], args: ['h', 'v2'], f: (h, v) => v * h + 5, d: (h, v) => [v, h] },
        { id: 'J', text: 'J = r₁² + r₂²', pos: [0.89, 0.5], args: ['r1', 'r2'], f: (a, b) => a * a + b * b, d: (a, b) => [2 * a, 2 * b] }
      ]
    }
  };
  // Forward values, local derivatives on every edge, and gradients of the last node with respect to every node.
  // terms[id] lists the paths that were added up: { to, grad (of the child), local (d child / d id) }.
  C7.graphRun = function (spec, inputs) {
    const val = {}, local = {}, grad = {}, terms = {};
    spec.nodes.forEach(n => {
      if (!n.args) { val[n.id] = +inputs[n.id]; return; }
      const a = n.args.map(k => val[k]);
      val[n.id] = n.f.apply(null, a);
      n.d.apply(null, a).forEach((dv, i) => { local[n.args[i] + '>' + n.id] = dv; });
    });
    const out = spec.nodes[spec.nodes.length - 1].id;
    spec.nodes.forEach(n => { grad[n.id] = 0; terms[n.id] = []; });
    grad[out] = 1;
    for (let i = spec.nodes.length - 1; i >= 0; i--) {
      const n = spec.nodes[i];
      (n.args || []).forEach(k => {
        const l = local[k + '>' + n.id];
        grad[k] += grad[n.id] * l;
        terms[k].push({ to: n.id, grad: grad[n.id], local: l });
      });
    }
    // gradients are final only when every child has been processed, which the reverse order guarantees
    return {
      val, local, grad, terms, out,
      fwdOrder: spec.nodes.filter(n => n.args).map(n => n.id),
      // backward order: computed nodes from the output back, then the inputs
      backOrder: spec.nodes.filter(n => n.args).reverse().concat(spec.nodes.filter(n => !n.args)).map(n => n.id)
    };
  };

  /* ---------- 2. backpropagation on the 2-3-1 network of section 6.5 ----------
     Hidden layer: ReLU (with f'(z) = 1 for z > 0 and 0 otherwise). Output: sigmoid. Loss: binary cross-entropy. */
  C7.BP_DEFAULT = { W1: [[1, -1], [0.5, 0.5], [-1, 2]], b1: [0.5, -1, -1], W2: [1, -2, 3], b2: 0.5 };
  C7.BP_X = [2, 1];
  C7.bpCopy = n => ({ W1: n.W1.map(r => r.slice()), b1: n.b1.slice(), W2: n.W2.slice(), b2: n.b2 });
  // seeded random weights, rounded to one decimal in [-2, 2] so the first pass can be checked by hand
  // Draws again (same seeded stream) until at least one hidden unit is on for the input BP_X,
  // so that the backward pass always has something to show.
  C7.bpRandom = function (seed) {
    const r = mulberry32(seed * 7919 + 13), v = () => Math.round((4 * r() - 2) * 10) / 10 || 0.5;
    let net;
    for (let k = 0; k < 50; k++) {
      net = { W1: [[v(), v()], [v(), v()], [v(), v()]], b1: [v(), v(), v()], W2: [v(), v(), v()], b2: v() };
      if (net.W1.some((w, j) => w[0] * C7.BP_X[0] + w[1] * C7.BP_X[1] + net.b1[j] > 0)) break;
    }
    return net;
  };
  C7.bpForward = function (net, x) {
    const z1 = net.W1.map((w, j) => w[0] * x[0] + w[1] * x[1] + net.b1[j]);
    const a1 = z1.map(z => Math.max(0, z));
    const z2 = net.W2.reduce((s, w, j) => s + w * a1[j], net.b2);
    return { z1, a1, z2, a2: sigmoid(z2) };
  };
  C7.bpLoss = (net, x, y) => bceLogit(C7.bpForward(net, x).z2, y);
  // The four equations for this network. c is the cache returned by bpForward.
  C7.bpBackward = function (net, x, y, c) {
    const d2 = c.a2 - y;                                   // output error: prediction minus target
    const gW2 = c.a1.map(a => d2 * a), gb2 = d2;           // gradient = error × input of the layer
    const back = net.W2.map(w => w * d2);                  // error sent back through the weights
    const fp = c.z1.map(z => (z > 0 ? 1 : 0));             // slope of the ReLU at the stored z
    const d1 = back.map((v, j) => v * fp[j]);
    const gW1 = d1.map(d => [d * x[0], d * x[1]]), gb1 = d1.slice();
    return { d2, gW2, gb2, back, fp, d1, gW1, gb1 };
  };
  C7.bpUpdate = function (net, g, eta) {
    return {
      W1: net.W1.map((r, j) => r.map((w, i) => w - eta * g.gW1[j][i])), b1: net.b1.map((b, j) => b - eta * g.gb1[j]),
      W2: net.W2.map((w, j) => w - eta * g.gW2[j]), b2: net.b2 - eta * g.gb2
    };
  };
  const bpPack = n => [].concat(n.W1[0], n.W1[1], n.W1[2], n.b1, n.W2, [n.b2]);
  const bpUnpack = p => ({ W1: [[p[0], p[1]], [p[2], p[3]], [p[4], p[5]]], b1: p.slice(6, 9), W2: p.slice(9, 12), b2: p[12] });
  C7.bpPack = bpPack;
  C7.bpFlatGrad = g => [].concat(g.gW1[0], g.gW1[1], g.gW1[2], g.gb1, g.gW2, [g.gb2]);
  // central differences, one weight at a time: 26 forward passes for 13 weights
  C7.bpNumGrad = function (net, x, y, h) {
    h = h || 1e-5;
    const p = bpPack(net);
    return p.map((_, i) => {
      const a = p.slice(), b = p.slice();
      a[i] += h; b[i] -= h;
      return (C7.bpLoss(bpUnpack(a), x, y) - C7.bpLoss(bpUnpack(b), x, y)) / (2 * h);
    });
  };

  /* ---------- 3. epochs, batches and iterations ---------- */
  C7.itersPerEpoch = (N, m) => Math.ceil(N / m);
  // The batches of one epoch: a (shuffled) order of 0..N-1 cut into pieces of m. The last piece may be smaller.
  C7.epochBatches = function (N, m, seed, epoch, shuffle) {
    const order = Array.from({ length: N }, (_, i) => i);
    if (shuffle) {
      const r = mulberry32(seed * 1009 + epoch * 7919 + 1);
      for (let i = N - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)), t = order[i]; order[i] = order[j]; order[j] = t; }
    }
    const out = [];
    for (let s = 0; s < N; s += m) out.push(order.slice(s, s + m));
    return out;
  };

  /* ---------- 4. a small network trained with mini-batch gradient descent ----------
     Two inputs, h ReLU hidden units, one sigmoid output, binary cross-entropy. Same equations as bpBackward,
     averaged over the mini-batch. Everything here is a pure function of its arguments (seeded). */
  // two interleaved half-circles with Gaussian noise; a fraction `flip` of the labels is wrong
  C7.curveData = function (seed, n, noise, flip) {
    const r = mulberry32(seed), X = [], y = [];
    for (let i = 0; i < n; i++) {
      const c = i % 2, t = Math.PI * r();
      const px = c ? 1 - Math.cos(t) : Math.cos(t), py = c ? 0.5 - Math.sin(t) : Math.sin(t);
      X.push([px - 0.5 + noise * gaussian(r), py - 0.25 + noise * gaussian(r)]);
      y.push(r() < flip ? 1 - c : c);
    }
    return { X, y };
  };
  C7.mlpNew = function (h, seed) {
    const r = mulberry32(seed * 2654435 + 17), net = { h, W1: [], b1: [], W2: [], b2: 0 };
    for (let j = 0; j < h; j++) { net.W1.push([gaussian(r), gaussian(r)]); net.b1.push(0); net.W2.push(gaussian(r) / Math.sqrt(h)); }
    return net;
  };
  C7.mlpLogit = function (net, p) {
    let z = net.b2;
    for (let j = 0; j < net.h; j++) { const u = net.W1[j][0] * p[0] + net.W1[j][1] * p[1] + net.b1[j]; if (u > 0) z += net.W2[j] * u; }
    return z;
  };
  // mean loss and accuracy on a whole set
  C7.mlpEval = function (net, X, y) {
    let L = 0, ok = 0;
    for (let i = 0; i < X.length; i++) { const z = C7.mlpLogit(net, X[i]); L += bceLogit(z, y[i]); if ((z >= 0 ? 1 : 0) === y[i]) ok++; }
    return { loss: L / X.length, acc: ok / X.length };
  };
  // one mini-batch step (in place): forward, backward, update
  C7.mlpStep = function (net, X, y, idx, lr) {
    const h = net.h, m = idx.length, gW1 = [], gb1 = new Array(h).fill(0), gW2 = new Array(h).fill(0);
    for (let j = 0; j < h; j++) gW1.push([0, 0]);
    let gb2 = 0;
    const a = new Array(h);
    for (let q = 0; q < m; q++) {
      const p = X[idx[q]];
      let z = net.b2;
      for (let j = 0; j < h; j++) { const u = net.W1[j][0] * p[0] + net.W1[j][1] * p[1] + net.b1[j]; a[j] = u > 0 ? u : 0; z += net.W2[j] * a[j]; }
      const d2 = sigmoid(z) - y[idx[q]];
      gb2 += d2;
      for (let j = 0; j < h; j++) {
        gW2[j] += d2 * a[j];
        if (a[j] > 0) { const d1 = net.W2[j] * d2; gW1[j][0] += d1 * p[0]; gW1[j][1] += d1 * p[1]; gb1[j] += d1; }
      }
    }
    const s = lr / m;
    for (let j = 0; j < h; j++) { net.W1[j][0] -= s * gW1[j][0]; net.W1[j][1] -= s * gW1[j][1]; net.b1[j] -= s * gb1[j]; net.W2[j] -= s * gW2[j]; }
    net.b2 -= s * gb2;
  };
  // A training run as a state machine, so the page can animate it and node can loop it.
  // cfg: { lr, batch, hidden, epochs, seed, nTrain, nVal, noise, flip }
  C7.CURVE_DEFAULTS = { lr: 0.1, batch: 16, hidden: 8, epochs: 150, seed: 26, nTrain: 80, nVal: 120, noise: 0.2, flip: 0.08 };
  C7.CURVE_PRESETS = {
    healthy: { label: 'Healthy', lr: 0.1, batch: 16, hidden: 8, epochs: 150, note: 'Both curves fall and level off close together.' },
    overfit: { label: 'Overfitting', lr: 0.1, batch: 16, hidden: 40, epochs: 1000, note: 'Training loss keeps falling. Validation loss bottoms out early, then climbs.' },
    underfit: { label: 'Underfitting', lr: 0.1, batch: 16, hidden: 1, epochs: 150, note: 'One hidden unit cannot bend the boundary. Both losses stall at a high value.' },
    lrhigh: { label: 'Learning rate too high', lr: 10, batch: 16, hidden: 8, epochs: 150, note: 'Steps overshoot. The loss jumps around and ends above where it started.' },
    lrlow: { label: 'Learning rate too low', lr: 0.002, batch: 16, hidden: 8, epochs: 150, note: 'Every step helps, but so little that 150 epochs barely move the loss.' },
    noisy: { label: 'Noisy: batch size 1', lr: 0.1, batch: 1, hidden: 8, epochs: 150, note: 'Eighty noisy updates per epoch: fast progress, a jagged curve, and early overfitting.' }
  };
  C7.trainInit = function (cfg) {
    const c = Object.assign({}, C7.CURVE_DEFAULTS, cfg);
    const all = C7.curveData(c.seed * 31 + 5, c.nTrain + c.nVal, c.noise, c.flip);
    const S = {
      cfg: c, epoch: 0, steps: 0, net: C7.mlpNew(c.hidden, c.seed),
      Xtr: all.X.slice(0, c.nTrain), ytr: all.y.slice(0, c.nTrain), Xva: all.X.slice(c.nTrain), yva: all.y.slice(c.nTrain),
      train: [], val: [], trainAcc: [], valAcc: []
    };
    C7.trainRecord(S);
    return S;
  };
  // full-set losses with the current weights (index = number of epochs completed)
  C7.trainRecord = function (S) {
    const a = C7.mlpEval(S.net, S.Xtr, S.ytr), b = C7.mlpEval(S.net, S.Xva, S.yva);
    S.train.push(a.loss); S.trainAcc.push(a.acc); S.val.push(b.loss); S.valAcc.push(b.acc);
  };
  // one epoch: shuffle, walk through the mini-batches, then record. Returns false when the run is over.
  C7.trainEpoch = function (S) {
    if (S.epoch >= S.cfg.epochs) return false;
    const batches = C7.epochBatches(S.cfg.nTrain, S.cfg.batch, S.cfg.seed + 100, S.epoch, true);
    batches.forEach(idx => { C7.mlpStep(S.net, S.Xtr, S.ytr, idx, S.cfg.lr); S.steps++; });
    S.epoch++;
    C7.trainRecord(S);
    return S.epoch < S.cfg.epochs;
  };
  C7.trainRun = function (cfg) { const S = C7.trainInit(cfg); while (C7.trainEpoch(S)); return S; };
  // the epoch with the lowest validation loss (the first one if there is a tie); non-finite values never win
  C7.bestEpoch = function (val) {
    let k = 0;
    for (let i = 1; i < val.length; i++) if (isFinite(val[i]) && (val[i] < val[k] || !isFinite(val[k]))) k = i;
    return k;
  };
  // the epoch at which early stopping with this patience would stop (or the last epoch if it never triggers)
  C7.stopEpoch = function (val, patience) {
    let best = Infinity, at = 0;
    for (let i = 0; i < val.length; i++) {
      if (val[i] < best) { best = val[i]; at = i; } else if (i - at >= patience) return { stop: i, best: at };
    }
    return { stop: val.length - 1, best: at };
  };

  if (!HAS_DOM) { if (typeof module !== 'undefined' && module.exports) module.exports = C7; return; }

  /* =====================================================================
     DOM helpers
     ===================================================================== */
  const G = root.GD;
  const CSS = `
.c7 .bench-h b { flex: 0 1 auto; min-width: 0; }
.c7-hint { flex: 1 1 18em; font: 400 .78em/1.4 var(--ui); color: var(--ink-2); }
.c7 canvas { outline: 1px solid var(--line); outline-offset: -1px; background: var(--surface); }
.c7 .metrics b { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.c7-note { font: 400 .8em/1.45 var(--ui); color: var(--ink-2); min-height: 2.9em; }
.c7-note b { color: var(--ink); }
.c7 .liveeq { min-height: 3em; }
.c7-select { font: 600 1em var(--ui); width: 100%; padding: .4em .5em; border-radius: 6px; border: 1px solid var(--line); background: var(--surface); color: var(--ink); }
.c7-pair { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .5em .8em; }
.c7-seg { margin-top: .5em; }
.c7-seg .btn { flex: 1; font-size: .8em; padding: .5em .6em; }
.c7-seg .btn[aria-pressed="true"] { background: var(--maroon); border-color: var(--maroon); color: var(--on-maroon); }
.c7-check { display: flex; gap: .5em; align-items: center; font: 600 .82em var(--ui); cursor: pointer; }
.c7-check input { accent-color: var(--maroon); width: 1.1em; height: 1.1em; margin: 0; }
table.c7-tbl { width: 100%; border-collapse: collapse; margin: .3em 0 1em; font: 400 .92em/1.45 var(--ui); }
table.c7-tbl th { text-align: left; font: 600 .82em var(--head); letter-spacing: .08em; text-transform: uppercase; color: var(--maroon-ink); border-bottom: 2px solid var(--line); padding: .3em .6em; }
table.c7-tbl td { border-bottom: 1px solid var(--line); padding: .35em .6em; vertical-align: top; }
html.slides table.c7-tbl { font-size: 1.08em; }
pre.c7-pseudo { margin: .4em 0 1em; padding: .8em 1em; background: var(--sunk); border: 1px solid var(--line); border-radius: 6px; overflow-x: auto; font: 400 .82em/1.6 var(--mono); color: var(--ink); white-space: pre; }
pre.c7-pseudo b { color: var(--maroon-ink); font-weight: 600; }
pre.c7-pseudo i { color: var(--ink-2); font-style: normal; }
`;
  if (!document.getElementById('c7-css')) {
    const s = document.createElement('style');
    s.id = 'c7-css'; s.textContent = CSS;
    document.head.appendChild(s);
  }

  const mk = (tag, cls, html) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html != null) e.innerHTML = html;
    return e;
  };
  const reduced = () => !!(G && G.reducedMotion && G.reducedMotion());
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  function rgb(c) {
    c = (c || '').trim();
    if (c[0] === '#') {
      if (c.length === 4) c = '#' + c.slice(1).split('').map(ch => ch + ch).join('');
      const n = parseInt(c.slice(1, 7), 16);
      return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
    }
    const m = c.match(/[\d.]+/g);
    return m ? m.slice(0, 3).map(Number) : [128, 128, 128];
  }
  const rgba = (c, a) => { const v = rgb(c); return `rgba(${v[0] | 0},${v[1] | 0},${v[2] | 0},${a})`; };
  // theme colors, read at draw time so both themes work
  const theme = () => ({
    ink: css('--ink'), ink2: css('--ink-2'), line: css('--line'), sunk: css('--sunk'), surface: css('--surface'),
    a: css('--maroon-ink'), b: css('--ink-blue'), good: css('--good'), warn: css('--warn'),
    font: css('--ui') || 'sans-serif', mono: css('--mono') || 'monospace'
  });
  const num = (v, d) => (isFinite(v) ? (Object.is(+v.toFixed(d), -0) ? 0 : v).toFixed(d).replace('-', '−') : (v !== v ? 'NaN' : '∞'));
  // up to three decimals, without trailing zeros
  const sh = v => (isFinite(v) ? String(Math.round(v * 1000) / 1000 || 0).replace('-', '−') : '∞');
  const par = (v, f) => (v < 0 ? '(' + (f || sh)(v) + ')' : (f || sh)(v));   // negative numbers in parentheses
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

  let uid = 0, seq = 0;
  // header + two-column body; returns the visual column, the control panel and an id generator
  function shell(el, key, title, hint) {
    el.textContent = '';
    el.classList.add('c7');
    const n = ++uid, id = s => `c7${key}${n}-${s}`;
    const head = mk('div', 'bench-h'), b = mk('b');
    b.textContent = el.dataset.title || title;
    head.append(b, mk('span', 'c7-hint', hint));
    const body = mk('div', 'bench-b'), vis = mk('div'), panel = mk('div', 'panel');
    body.append(vis, panel);
    el.append(head, body);
    return { id, vis, panel };
  }
  function canvas(label) {
    const cv = mk('canvas');
    cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', label);
    return cv;
  }
  // o: { min, max, step, value, fmt, into } or { values: [...], value, fmt, into } for a list of allowed values
  function slider(ui, key, label, o, onInput) {
    const box = mk('div', 'ctl'), r = mk('div', 'r'), lab = mk('label', null, label), out = mk('output'), inp = mk('input');
    inp.type = 'range'; inp.id = ui.id(key + '-' + (++seq));
    lab.htmlFor = inp.id; out.setAttribute('for', inp.id);
    const list = o.values;
    if (list) { inp.min = 0; inp.max = list.length - 1; inp.step = 1; inp.value = Math.max(0, list.indexOf(o.value)); }
    else { inp.min = o.min; inp.max = o.max; inp.step = o.step; inp.value = o.value; }
    const get = () => (list ? list[+inp.value] : +inp.value);
    const show = () => { out.textContent = o.fmt(get()); };
    inp.addEventListener('input', () => { show(); onInput(get()); });
    show();
    r.append(lab, out); box.append(r, inp); (o.into || ui.panel).append(box);
    return { inp, box, get, show, set(v) { inp.value = list ? Math.max(0, list.indexOf(v)) : v; show(); } };
  }
  function select(ui, key, label, options, value, onChange) {
    const box = mk('div', 'ctl'), lab = mk('label', null, label), sel = mk('select', 'c7-select');
    sel.id = ui.id(key); lab.htmlFor = sel.id;
    options.forEach(([v, text]) => { const o = mk('option'); o.value = v; o.textContent = text; sel.append(o); });
    sel.value = value;
    sel.addEventListener('change', () => onChange(sel.value));
    box.append(lab, sel); ui.panel.append(box);
    return sel;
  }
  function buttons(ui, list, cls, into) {
    const row = mk('div', 'btns' + (cls ? ' ' + cls : ''));
    const out = list.map(([text, primary, fn]) => {
      const b = mk('button', 'btn' + (primary ? ' primary' : ''));
      b.type = 'button'; b.textContent = text; b.id = ui.id('b' + (++seq));
      b.addEventListener('click', fn);
      row.append(b);
      return b;
    });
    (into || ui.panel).append(row);
    return out;
  }
  function metrics(ui, labels) {
    const box = mk('div', 'metrics');
    const out = labels.map(l => {
      const d = mk('div'), b = mk('b', null, '–'), s = mk('span');
      s.textContent = l; d.append(s, b); box.append(d);
      return b;
    });
    ui.panel.append(box);
    return out;
  }
  function checkbox(ui, key, label, checked, onChange) {
    const lab = mk('label', 'c7-check'), inp = mk('input');
    inp.type = 'checkbox'; inp.id = ui.id(key); inp.checked = checked;
    inp.addEventListener('change', () => onChange(inp.checked));
    lab.append(inp, document.createTextNode(label));
    ui.panel.append(lab);
    return inp;
  }
  // Size a canvas (height = width / ratio, capped so it fits a slide) and clear it.
  // Returns null when the canvas is not laid out, so callers skip drawing.
  function fit(cv, ratio, capEm) {
    if (!cv.offsetParent) return null;
    const w = cv.clientWidth;
    if (!w) return null;
    const fs = parseFloat(getComputedStyle(cv).fontSize) || 16;
    const h = Math.max(40, Math.round(Math.min(w / ratio, fs * (capEm || 19))));
    cv.style.height = h + 'px';
    const dpr = Math.min(2, root.devicePixelRatio || 1);
    const pw = Math.round(w * dpr), ph = Math.round(h * dpr);
    if (cv.width !== pw || cv.height !== ph) { cv.width = pw; cv.height = ph; }
    const c = cv.getContext('2d');
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, w, h);
    return { c, w, h, fs };
  }
  function arrow(c, x0, y0, x1, y1, color, width, head, dash) {
    const a = Math.atan2(y1 - y0, x1 - x0);
    c.save();
    c.strokeStyle = color; c.fillStyle = color; c.lineWidth = width; c.lineCap = 'round';
    c.setLineDash(dash || []);
    c.beginPath(); c.moveTo(x0, y0); c.lineTo(x1 - Math.cos(a) * head * 0.6, y1 - Math.sin(a) * head * 0.6); c.stroke();
    c.setLineDash([]);
    c.beginPath(); c.moveTo(x1, y1);
    c.lineTo(x1 - head * Math.cos(a - 0.4), y1 - head * Math.sin(a - 0.4));
    c.lineTo(x1 - head * Math.cos(a + 0.4), y1 - head * Math.sin(a + 0.4));
    c.closePath(); c.fill();
    c.restore();
  }
  const setFont = (A, t, size, weight) => { A.c.font = `${weight || 600} ${Math.round(A.fs * (size || 0.72))}px ${t.font}`; };
  // text with a soft halo so it reads over lines and shading
  function label(A, t, text, x, y, color, align, size, weight) {
    const c = A.c;
    c.save();
    setFont(A, t, size, weight);
    c.textAlign = align || 'left'; c.textBaseline = 'middle';
    c.lineWidth = 3.5; c.lineJoin = 'round'; c.strokeStyle = rgba(t.surface, 0.9); c.strokeText(text, x, y);
    c.fillStyle = color; c.fillText(text, x, y);
    c.restore();
  }
  function roundRect(c, x, y, w, h, r) {
    c.beginPath();
    c.moveTo(x + r, y); c.lineTo(x + w - r, y); c.quadraticCurveTo(x + w, y, x + w, y + r);
    c.lineTo(x + w, y + h - r); c.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    c.lineTo(x + r, y + h); c.quadraticCurveTo(x, y + h, x, y + h - r);
    c.lineTo(x, y + r); c.quadraticCurveTo(x, y, x + r, y);
    c.closePath();
  }
  function onWidth(el, fn) {
    if (!root.ResizeObserver) return { disconnect() {} };
    let last = -1;
    const ro = new ResizeObserver(() => { const w = el.clientWidth; if (w !== last) { last = w; fn(); } });
    ro.observe(el);
    return ro;
  }

  /* =====================================================================
     1. Computational graph: forward values, backward gradients
     ===================================================================== */
  W.c7graph = function (el) {
    const ui = shell(el, 'graph', 'The chain rule on a graph',
      'Forward fills in values, left to right. Backward fills in slopes, right to left.');
    const cv = canvas('A computational graph showing the values and gradients computed so far');
    ui.vis.append(cv);
    let key = 'chain', spec = C7.GRAPHS[key], inp = {}, kf = 0, kb = 0, timer = 0, dead = false;
    select(ui, 'g', 'Expression', Object.keys(C7.GRAPHS).map(k => [k, C7.GRAPHS[k].name]), key, v => { key = v; load(); });
    const pair = mk('div', 'c7-pair');
    ui.panel.append(pair);
    const name = id => { const n = spec.nodes.find(q => q.id === id); return (n && n.label) || id; };
    const [bF, bB, bRun] = buttons(ui, [
      ['Step forward', true, () => { stop(); if (kf < nF()) kf++; draw(); }],
      ['Step backward', true, () => { stop(); if (kf >= nF() && kb < nB()) kb++; draw(); }],
      ['Run all', false, () => (timer ? stop() : run())],
      ['Reset', false, () => { stop(); kf = kb = 0; draw(); }]
    ]);
    const M = metrics(ui, ['Forward', 'Backward', 'Output J']);
    const eq = mk('div', 'liveeq'); eq.setAttribute('aria-live', 'polite'); ui.panel.append(eq);
    const nF = () => spec.nodes.filter(n => n.args).length, nB = () => spec.nodes.length;

    function load() {
      stop();
      spec = C7.GRAPHS[key]; inp = {}; kf = kb = 0;
      pair.textContent = '';
      spec.inputs.forEach(([id, v]) => {
        inp[id] = v;
        slider(ui, 'in', name(id), { min: -5, max: 5, step: 0.5, value: v, fmt: sh, into: pair }, x => { inp[id] = x; draw(); });
      });
      draw();
    }
    function stop() { clearInterval(timer); timer = 0; bRun.textContent = 'Run all'; }
    function run() {
      if (kf >= nF() && kb >= nB()) kf = kb = 0;
      if (reduced()) { kf = nF(); kb = nB(); return draw(); }
      bRun.textContent = 'Pause';
      draw();
      timer = setInterval(() => {
        if (dead || !el.offsetParent) return stop();
        if (kf < nF()) kf++; else kb++;
        draw();
        if (kb >= nB()) stop();
      }, 800);
    }
    function explain(r) {
      const out = r.out;
      if (kf === 0) return 'The inputs are set. Press <b>Step forward</b> to compute the first value.';
      if (kb === 0) {
        const n = spec.nodes.find(q => q.id === r.fwdOrder[kf - 1]);
        return `Forward: ${n.text} = <b>${sh(r.val[n.id])}</b>` + (kf === nF() ? '. All values are known. Now press <b>Step backward</b>.' : '');
      }
      const id = r.backOrder[kb - 1], T = r.terms[id];
      if (id === out) return `Backward starts at the output: ∂${out}/∂${out} = <b>1</b>.`;
      const symb = T.map(q => (q.to === out ? `∂${out}/∂${name(id)}` : `∂${out}/∂${name(q.to)} · ∂${name(q.to)}/∂${name(id)}`)).join(' + ');
      const nums = T.map(q => (q.to === out ? par(q.local) : `${par(q.grad)}·${par(q.local)}`)).join(' + ');
      const lhs = T.length === 1 && T[0].to === out ? '' : `∂${out}/∂${name(id)} = `;
      return `${lhs}${symb} = ${nums} = <b>${sh(r.grad[id])}</b>` + (T.length > 1 ? '. Two paths leave this node, so their contributions add.' : '');
    }
    function draw() {
      const r = C7.graphRun(spec, inp), F = nF(), B = nB();
      M[0].textContent = kf + ' / ' + F; M[1].textContent = kb + ' / ' + B; M[2].textContent = kf >= F ? sh(r.val[r.out]) : '?';
      bF.disabled = kf >= F; bB.disabled = kf < F || kb >= B;
      eq.innerHTML = explain(r);
      const A = fit(cv, 1.62, 18);
      if (!A) return;
      const t = theme(), c = A.c, fpx = A.fs * 0.7;
      const doneF = new Set(r.fwdOrder.slice(0, kf)), doneB = new Set(r.backOrder.slice(0, kb));
      const curF = kb === 0 && kf > 0 ? r.fwdOrder[kf - 1] : null, curB = kb > 0 ? r.backOrder[kb - 1] : null;
      // node boxes
      const box = {};
      setFont(A, t, 0.7, 600);
      spec.nodes.forEach(n => {
        const known = !n.args || doneF.has(n.id);
        const l1 = n.args ? n.text : `${name(n.id)} = ${sh(r.val[n.id])}`, l2 = n.args ? (known ? '= ' + sh(r.val[n.id]) : '= ?') : null;
        const w = Math.max(c.measureText(l1).width, l2 ? c.measureText(l2).width : 0) + fpx * 1.1, h = fpx * (l2 ? 2.9 : 1.8);
        const cx = clamp(n.pos[0] * A.w, w / 2 + 3, A.w - w / 2 - 3), cy = n.pos[1] * A.h;
        box[n.id] = { x: cx - w / 2, y: cy - h / 2, w, h, cx, cy, l1, l2, known, n };
      });
      // the point where the segment from p toward the center of b meets the border of b
      const border = (b, p) => {
        const dx = p[0] - b.cx, dy = p[1] - b.cy, s = 1 / Math.max(Math.abs(dx) / (b.w / 2 + 3), Math.abs(dy) / (b.h / 2 + 3), 1e-9);
        return [b.cx + dx * s, b.cy + dy * s];
      };
      // edges, with the local derivative once the backward pass has reached the parent
      spec.nodes.forEach(n => (n.args || []).forEach(k => {
        const p = box[k], q = box[n.id], a = border(p, [q.cx, q.cy]), b = border(q, [p.cx, p.cy]);
        const shown = doneB.has(k), hot = curB === k || (curF === n.id);
        arrow(c, a[0], a[1], b[0], b[1], hot ? (curB ? t.b : t.a) : rgba(t.ink2, 0.6), hot ? 2.4 : 1.3, fpx * 0.75);
        if (shown) label(A, t, `∂${name(n.id)}/∂${name(k)} = ${sh(r.local[k + '>' + n.id])}`, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, t.b, 'center', 0.6, 600);
      }));
      Object.keys(box).forEach(id => {
        const b = box[id], hot = curF === id || curB === id;
        roundRect(c, b.x, b.y, b.w, b.h, 6);
        c.fillStyle = b.n.args ? (b.known ? rgba(t.a, 0.1) : t.sunk) : t.surface; c.fill();
        c.lineWidth = hot ? 2.8 : 1.4; c.strokeStyle = hot ? (curB ? t.b : t.a) : (b.known ? t.ink : t.ink2); c.stroke();
        c.fillStyle = t.ink; c.textAlign = 'center'; c.textBaseline = 'middle';
        setFont(A, t, 0.7, 600);
        if (b.l2) { c.fillText(b.l1, b.cx, b.cy - fpx * 0.62); setFont(A, t, 0.74, 700); c.fillStyle = b.known ? t.a : t.ink2; c.fillText(b.l2, b.cx, b.cy + fpx * 0.68); }
        else c.fillText(b.l1, b.cx, b.cy);
        if (doneB.has(id)) {
          const up = b.n.pos[1] > 0.8, gy = up ? b.y - fpx * 0.75 : b.y + b.h + fpx * 0.75;
          label(A, t, `∂${r.out}/∂${name(id)} = ${sh(r.grad[id])}`, clamp(b.cx, fpx * 3.6, A.w - fpx * 3.6), gy, t.a, 'center', 0.66, 700);
        }
      });
      label(A, t, 'blue: local derivative on an edge   maroon: gradient of J at a node', A.fs * 0.4, A.h - A.fs * 0.55, t.ink2, 'left', 0.56, 500);
    }
    const ro = onWidth(el, draw);
    load();
    return { redraw: draw, onSlide: draw, play: run, destroy() { dead = true; stop(); ro.disconnect(); } };
  };

  /* =====================================================================
     2. Backpropagation on the 2-3-1 network (ReLU hidden layer, sigmoid output, cross-entropy)
     ===================================================================== */
  W.c7backprop = function (el) {
    const ui = shell(el, 'bp', 'Backpropagation, layer by layer',
      'Forward computes values left to right. Backward sends the error δ right to left and puts a gradient on every weight.');
    const cv = canvas('A network with two inputs, three hidden units and one output, showing activations, error signals and weight gradients');
    ui.vis.append(cv);
    const x = C7.BP_X;
    let net = C7.bpCopy(C7.BP_DEFAULT), y = 0, eta = 0.1, s = 0, seed = 0, updates = 0, last = null, timer = 0, dead = false;
    slider(ui, 'eta', 'Learning rate η', { min: 0.01, max: 0.5, step: 0.01, value: eta, fmt: v => num(v, 2) }, v => { eta = v; draw(); });
    select(ui, 'y', 'Target y (the input is x = (2, 1))', [['0', 'y = 0'], ['1', 'y = 1']], '0', v => { stop(); y = +v; s = Math.min(s, 2); last = null; draw(); });
    const [bF, bB, bU] = buttons(ui, [
      ['Forward', true, () => { stop(); if (s < 2) s++; draw(); }],
      ['Backward', true, () => { stop(); if (s >= 2 && s < 4) s++; draw(); }],
      ['Update weights', true, update]
    ]);
    buttons(ui, [
      ['Reset', false, () => { stop(); net = C7.bpCopy(C7.BP_DEFAULT); s = 0; updates = 0; last = null; draw(); }],
      ['Randomize', false, () => { stop(); seed++; net = C7.bpRandom(seed); s = 0; updates = 0; last = null; draw(); }]
    ]);
    const M = metrics(ui, ['Updates', 'Loss before', 'Loss after']);
    const eq = mk('div', 'liveeq'); eq.setAttribute('aria-live', 'polite'); ui.panel.append(eq);

    function update() {
      stop();
      if (s < 4) return;
      const c = C7.bpForward(net, x), g = C7.bpBackward(net, x, y, c), before = C7.bpLoss(net, x, y);
      net = C7.bpUpdate(net, g, eta);
      updates++;
      last = { before, after: C7.bpLoss(net, x, y), eta };
      s = 2;                               // the forward pass with the new weights is already known
      draw();
    }
    function stop() { clearInterval(timer); timer = 0; }
    // used by a predict-then-reveal: run forward and backward once
    function run() {
      stop();
      if (s >= 4) s = 0;
      if (reduced()) { s = 4; return draw(); }
      draw();
      timer = setInterval(() => { if (dead || !el.offsetParent) return stop(); s++; draw(); if (s >= 4) stop(); }, 900);
    }
    const vec = (a, d) => '(' + a.map(v => num(v, d == null ? 3 : d)).join(', ') + ')';
    function explain(c, g, J) {
      if (last && s === 2) {
        return `Each weight moved by −η × its gradient (η = ${num(last.eta, 2)}). Loss <b>${num(last.before, 3)} → ${num(last.after, 3)}</b>. ` +
          (last.after < last.before ? 'Press <b>Backward</b> to go again.' : 'The step was too long: the loss went up.');
      }
      if (s === 0) return 'Press <b>Forward</b>: the hidden layer computes z⁽¹⁾ = W⁽¹⁾x + b⁽¹⁾ and a⁽¹⁾ = relu(z⁽¹⁾).';
      if (s === 1) return `z⁽¹⁾ = ${vec(c.z1, 2)}, a⁽¹⁾ = relu(z⁽¹⁾) = <b>${vec(c.a1, 2)}</b>. Press <b>Forward</b> again for the output.`;
      if (s === 2) return `z⁽²⁾ = ${num(c.z2, 3)}, ŷ = σ(z⁽²⁾) = <b>${num(c.a2, 3)}</b>, loss J = <b>${num(J, 3)}</b>. Now press <b>Backward</b>.`;
      if (s === 3) return `δ⁽²⁾ = ŷ − y = <b>${num(g.d2, 3)}</b>. ∂J/∂W⁽²⁾ = δ⁽²⁾·a⁽¹⁾ = ${vec(g.gW2)}, ∂J/∂b⁽²⁾ = ${num(g.gb2, 3)}.`;
      return `δ⁽¹⁾ = (W⁽²⁾ᵀδ⁽²⁾) ⊙ relu′(z⁽¹⁾) = ${vec(g.back)} ⊙ ${vec(g.fp, 0)} = <b>${vec(g.d1)}</b>. ∂J/∂W⁽¹⁾ = δ⁽¹⁾xᵀ. Press <b>Update weights</b>.`;
    }
    function draw() {
      const cch = C7.bpForward(net, x), g = C7.bpBackward(net, x, y, cch), J = C7.bpLoss(net, x, y);
      M[0].textContent = updates; M[1].textContent = last ? num(last.before, 3) : '–'; M[2].textContent = last ? num(last.after, 3) : '–';
      bF.disabled = s >= 2; bB.disabled = s < 2 || s >= 4; bU.disabled = s < 4;
      eq.innerHTML = explain(cch, g, J);
      const A = fit(cv, 1.45, 19);
      if (!A) return;
      const t = theme(), c = A.c, R = Math.min(A.fs * 1.5, A.h * 0.1);
      const IN = [[A.w * 0.1, A.h * 0.28], [A.w * 0.1, A.h * 0.62]];
      const HID = [[A.w * 0.5, A.h * 0.16], [A.w * 0.5, A.h * 0.45], [A.w * 0.5, A.h * 0.74]];
      const OUT = [A.w * 0.84, A.h * 0.45];
      const gmax = Math.max(1e-9, ...C7.bpFlatGrad(g).map(Math.abs));
      // an edge shows its weight until the backward pass reaches it, then its gradient
      const edge = (p, q, w, grad, showGrad, hot, tpos) => {
        c.save();
        if (showGrad) {
          const zero = Math.abs(grad) < 1e-12, col = zero ? rgba(t.ink2, 0.5) : (grad > 0 ? t.a : t.b);
          c.strokeStyle = col; c.lineWidth = zero ? 1 : 1.2 + 4.3 * Math.abs(grad) / gmax;
          if (zero) c.setLineDash([3, 4]);
          c.beginPath(); c.moveTo(p[0], p[1]); c.lineTo(q[0], q[1]); c.stroke();
          c.restore();
          label(A, t, zero ? '0' : num(grad, 2), p[0] + (q[0] - p[0]) * tpos, p[1] + (q[1] - p[1]) * tpos, zero ? t.ink2 : col, 'center', 0.68, 700);
        } else {
          c.strokeStyle = hot ? t.ink : rgba(t.ink2, 0.45); c.lineWidth = hot ? 2 : 1.2;
          c.beginPath(); c.moveTo(p[0], p[1]); c.lineTo(q[0], q[1]); c.stroke();
          c.restore();
          label(A, t, num(w, Math.abs(w * 10 - Math.round(w * 10)) < 1e-9 ? 1 : 2), p[0] + (q[0] - p[0]) * tpos, p[1] + (q[1] - p[1]) * tpos, hot ? t.ink : t.ink2, 'center', 0.62, 500);
        }
      };
      HID.forEach((h, j) => IN.forEach((p, i) => edge(p, h, net.W1[j][i], g.gW1[j][i], s >= 4, s === 1, 0.3)));
      HID.forEach((h, j) => edge(h, OUT, net.W2[j], g.gW2[j], s >= 3, s === 2, 0.5));
      const node = (p, text, done, focus, top, bottom, bcol) => {
        c.beginPath(); c.arc(p[0], p[1], R, 0, 2 * Math.PI);
        c.fillStyle = done ? rgba(t.a, 0.14) : t.sunk; c.fill();
        c.lineWidth = focus ? 3 : 1.5; c.strokeStyle = focus ? (s >= 3 ? t.b : t.a) : (done ? t.ink : t.ink2); c.stroke();
        label(A, t, text, p[0], p[1], done ? t.ink : t.ink2, 'center', 0.72, 700);
        if (top) label(A, t, top, p[0], p[1] - R - A.fs * 0.55, t.ink2, 'center', 0.6, 600);
        if (bottom) label(A, t, bottom, p[0], p[1] + R + A.fs * 0.55, bcol || t.ink2, 'center', bcol ? 0.66 : 0.58, bcol ? 700 : 500);
      };
      IN.forEach((p, i) => node(p, num(x[i], 0), true, false, 'x' + '₁₂'[i]));
      HID.forEach((p, j) => node(p, s >= 1 ? num(cch.a1[j], 2) : '?', s >= 1, s === 1 || s === 4,
        s >= 1 ? 'z = ' + num(cch.z1[j], 2) : 'z = ?', s >= 4 ? 'δ = ' + num(g.d1[j], 3) : 'bias ' + num(net.b1[j], 2), s >= 4 ? t.b : null));
      node(OUT, s >= 2 ? num(cch.a2, 3) : '?', s >= 2, s === 2 || s === 3,
        s >= 2 ? 'z = ' + num(cch.z2, 2) : 'z = ?', s >= 3 ? 'δ = ' + num(g.d2, 3) : 'bias ' + num(net.b2, 2), s >= 3 ? t.b : null);
      label(A, t, 'ŷ', OUT[0] + R + A.fs * 0.35, OUT[1], t.ink2, 'left', 0.66, 600);
      label(A, t, 'target y = ' + y, A.w - A.fs * 0.4, A.fs * 0.75, t.ink, 'right', 0.64, 600);
      label(A, t, 'loss J = ' + (s >= 2 ? num(J, 3) : '?'), A.w - A.fs * 0.4, A.fs * 1.75, s >= 2 ? t.a : t.ink2, 'right', 0.68, 700);
      // flow arrow under the diagram
      const ay = A.h - A.fs * 1.55, back = s >= 3;
      if (s >= 1) arrow(c, back ? A.w * 0.84 : A.w * 0.1, ay, back ? A.w * 0.1 : A.w * 0.84, ay, back ? t.b : t.a, 1.6, A.fs * 0.55, back ? [6, 4] : null);
      if (s >= 1) label(A, t, back ? 'backward: error signals and gradients' : 'forward: values', A.w * 0.47, ay - A.fs * 0.55, back ? t.b : t.a, 'center', 0.58, 600);
      label(A, t, s >= 3 ? 'edge label after Backward: ∂J/∂w (maroon > 0, blue < 0, thicker = larger)' : 'edge label: weight', A.fs * 0.4, A.h - A.fs * 0.55, t.ink2, 'left', 0.56, 500);
    }
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, play: run, destroy() { dead = true; stop(); ro.disconnect(); } };
  };

  /* =====================================================================
     3. Samples, batches, iterations, epochs
     ===================================================================== */
  W.c7epochs = function (el) {
    const ui = shell(el, 'ep', 'One epoch, batch by batch',
      'Each dot is one training sample. One batch lights up per iteration; an epoch ends when every dot has been used once.');
    const cv = canvas('A grid of dots, one per training sample, with the current mini-batch highlighted');
    ui.vis.append(cv);
    const BATCHES = [1, 2, 4, 8, 10, 16, 20, 32, 50, 64, 100];
    let N = 50, mSel = 16, E = 3, shuffle = true, seed = 1, ep = 0, it = 0, timer = 0, dead = false;
    const m = () => Math.min(mSel, N), K = () => C7.itersPerEpoch(N, m());
    const reset = () => { stop(); ep = 0; it = 0; draw(); };
    slider(ui, 'n', 'Training samples N', { min: 10, max: 120, step: 2, value: N, fmt: v => String(v) }, v => { N = v; sB.show(); reset(); });
    const sB = slider(ui, 'm', 'Batch size m', { values: BATCHES, value: mSel, fmt: v => (v >= N ? N + ' (full batch)' : String(v)) }, v => { mSel = v; reset(); });
    slider(ui, 'e', 'Epochs', { min: 1, max: 5, step: 1, value: E, fmt: v => String(v) }, v => { E = v; reset(); });
    checkbox(ui, 'sh', 'Shuffle before every epoch', shuffle, v => { shuffle = v; reset(); });
    const [bPlay, bStep] = buttons(ui, [
      ['Play', true, () => (timer ? stop() : play())],
      ['Next batch', false, () => { stop(); step(); draw(); }],
      ['Reset', false, () => { seed++; reset(); }]
    ]);
    const M = metrics(ui, ['Epoch', 'Iteration', 'Total steps']);
    const eq = mk('div', 'liveeq'); eq.setAttribute('aria-live', 'polite'); ui.panel.append(eq);

    const finished = () => ep >= E - 1 && it >= K();
    // advance by one mini-batch; returns false when all epochs are done
    function step() {
      if (finished()) return false;
      if (it >= K()) { ep++; it = 0; }
      it++;
      return !finished();
    }
    function stop() { clearInterval(timer); timer = 0; bPlay.textContent = 'Play'; }
    function play() {
      if (finished()) { ep = 0; it = 0; }
      if (reduced()) { ep = E - 1; it = K(); return draw(); }
      bPlay.textContent = 'Pause';
      const ms = clamp(Math.round(5000 / (K() * E)), 70, 600);
      timer = setInterval(() => { if (dead || !el.offsetParent) return stop(); const more = step(); draw(); if (!more) stop(); }, ms);
    }
    function draw() {
      const k = K(), mm = m(), batches = C7.epochBatches(N, mm, seed, ep, shuffle);
      const lastSize = batches[k - 1].length;
      M[0].textContent = (it ? ep + 1 : 0) + ' / ' + E; M[1].textContent = it + ' / ' + k; M[2].textContent = (ep * k + it) + ' / ' + E * k;
      bStep.disabled = finished();
      const sizes = lastSize === mm ? `${k} batch${k > 1 ? 'es' : ''} of ${mm}` : `${k - 1} batch${k > 2 ? 'es' : ''} of ${mm} and one of ${lastSize}`;
      eq.innerHTML = `Iterations per epoch = ⌈N / m⌉ = ⌈${N} / ${mm}⌉ = <b>${k}</b> (${sizes}). ${E} epoch${E > 1 ? 's' : ''} = <b>${E * k}</b> weight updates.` +
        (it >= k && !finished() ? ' Epoch done: the next batch starts a new epoch' + (shuffle ? ' in a new random order.' : ' in the same order.') : '');
      const A = fit(cv, 1.45, 19);
      if (!A) return;
      const t = theme(), c = A.c;
      const top = A.fs * 1.5, bot = A.fs * 3.1, gw = A.w - A.fs * 1.2, gh = A.h - top - bot;
      const cols = Math.max(1, Math.ceil(Math.sqrt(N * gw / gh))), rows = Math.ceil(N / cols);
      const cell = Math.min(gw / cols, gh / rows), r = Math.max(2, cell * 0.36);
      const ox = (A.w - cols * cell) / 2, oy = top + (gh - rows * cell) / 2;
      const state = new Int8Array(N);               // 0 unused, 1 used earlier in this epoch, 2 in the current batch
      batches.forEach((b, j) => { if (j < it) b.forEach(i => { state[i] = j === it - 1 ? 2 : 1; }); });
      for (let i = 0; i < N; i++) {
        const px = ox + (i % cols + 0.5) * cell, py = oy + (Math.floor(i / cols) + 0.5) * cell;
        c.beginPath(); c.arc(px, py, state[i] === 2 ? r * 1.12 : r, 0, 2 * Math.PI);
        c.fillStyle = state[i] === 2 ? t.a : state[i] === 1 ? rgba(t.a, 0.28) : t.sunk; c.fill();
        c.lineWidth = 1; c.strokeStyle = state[i] === 2 ? t.a : rgba(t.ink2, 0.55); c.stroke();
        if (cell > A.fs * 1.5) {
          c.fillStyle = state[i] === 2 ? t.surface : t.ink2; c.textAlign = 'center'; c.textBaseline = 'middle';
          setFont(A, t, 0.5, 600); c.fillText(String(i + 1), px, py);
        }
      }
      label(A, t, `epoch ${Math.min(ep + 1, E)} of ${E}` + (it ? `, iteration ${it} of ${k}: ${batches[it - 1].length} sample${batches[it - 1].length > 1 ? 's' : ''}` : ': not started'), A.fs * 0.6, A.fs * 0.8, t.ink, 'left', 0.66, 600);
      // the epoch as a bar: one segment per batch, width proportional to its size
      const bx = A.fs * 0.6, bw = A.w - A.fs * 1.2, by = A.h - A.fs * 2.35, bh = A.fs * 0.8;
      let acc = 0;
      batches.forEach((b, j) => {
        const x0 = bx + bw * acc / N, x1 = bx + bw * (acc + b.length) / N;
        acc += b.length;
        c.fillStyle = j < it - 1 ? rgba(t.a, 0.28) : j === it - 1 ? t.a : t.sunk;
        c.fillRect(x0 + 0.5, by, Math.max(1, x1 - x0 - 1), bh);
      });
      c.strokeStyle = rgba(t.ink2, 0.55); c.lineWidth = 1; c.strokeRect(bx + 0.5, by + 0.5, bw - 1, bh - 1);
      label(A, t, 'this epoch: one segment per batch', bx, A.h - A.fs * 0.7, t.ink2, 'left', 0.56, 500);
      label(A, t, 'dark: current batch   light: already used   empty: still to come', A.w - A.fs * 0.6, A.h - A.fs * 0.7, t.ink2, 'right', 0.56, 500);
    }
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, play, destroy() { dead = true; stop(); ro.disconnect(); } };
  };

  /* =====================================================================
     4. Learning curves from a network trained in the browser
     ===================================================================== */
  W.c7curves = function (el) {
    const ui = shell(el, 'cur', 'Learning curves',
      '80 training points, 120 validation points. Losses are measured on each whole set after every epoch.');
    const cv = canvas('Training and validation loss per epoch for the current run');
    ui.vis.append(cv);
    const P = C7.CURVE_PRESETS, LRS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10], BS = [1, 4, 8, 16, 32, 80];
    let cfg = { lr: P.healthy.lr, batch: P.healthy.batch, hidden: P.healthy.hidden, epochs: P.healthy.epochs };
    let S = null, view = 'loss', shift = 0, timer = 0, dead = false;
    const sel = select(ui, 'p', 'Preset', Object.keys(P).map(k => [k, P[k].label]).concat([['custom', 'Custom settings']]), 'healthy', v => {
      if (!P[v]) return;
      shift = 0;                           // presets always start from the same weights, so their numbers are reproducible
      cfg = { lr: P[v].lr, batch: P[v].batch, hidden: P[v].hidden, epochs: P[v].epochs };
      sLr.set(cfg.lr); sB.set(cfg.batch); sH.set(cfg.hidden); sE.set(cfg.epochs);
      train();
    });
    const pair = mk('div', 'c7-pair');
    ui.panel.append(pair);
    const changed = () => { sel.value = 'custom'; stop(); init(); draw(); };
    const sLr = slider(ui, 'lr', 'Learning rate η', { values: LRS, value: cfg.lr, fmt: v => String(v), into: pair }, v => { cfg.lr = v; changed(); });
    const sB = slider(ui, 'b', 'Batch size m', { values: BS, value: cfg.batch, fmt: v => (v === 80 ? '80 (full)' : String(v)), into: pair }, v => { cfg.batch = v; changed(); });
    const sH = slider(ui, 'h', 'Hidden units', { min: 1, max: 40, step: 1, value: cfg.hidden, fmt: v => String(v), into: pair }, v => { cfg.hidden = v; changed(); });
    const sE = slider(ui, 'e', 'Epochs', { min: 50, max: 1000, step: 50, value: cfg.epochs, fmt: v => String(v), into: pair }, v => { cfg.epochs = v; changed(); });
    const [bTrain] = buttons(ui, [
      ['Train', true, () => (timer ? stop() : train())],
      ['New weights', false, () => { shift++; train(); }]
    ]);
    const M = metrics(ui, ['Epoch', 'Train loss', 'Val. loss']);
    const note = mk('div', 'c7-note'); note.setAttribute('aria-live', 'polite'); ui.panel.append(note);
    const VIEWS = [['loss', 'Loss'], ['acc', 'Accuracy'], ['data', 'Data and boundary']];
    const vb = buttons(ui, VIEWS.map(([k, text]) => [text, false, () => { view = k; draw(); }]), 'c7-seg', ui.vis);

    // The data stay the same; "New weights" only changes the random starting weights.
    function init() {
      S = C7.trainInit(cfg);
      if (shift) { S.net = C7.mlpNew(cfg.hidden, C7.CURVE_DEFAULTS.seed + 1000 * shift); S.train = []; S.val = []; S.trainAcc = []; S.valAcc = []; C7.trainRecord(S); }
    }
    function stop() { clearInterval(timer); timer = 0; bTrain.textContent = 'Train'; }
    function train() {
      stop();
      init();
      if (reduced()) { while (C7.trainEpoch(S)); return draw(); }
      bTrain.textContent = 'Stop';
      const chunk = Math.max(1, Math.ceil(cfg.epochs / 150));
      draw();
      timer = setInterval(() => {
        if (dead || !el.offsetParent) return stop();
        let more = true;
        for (let i = 0; i < chunk && more; i++) more = C7.trainEpoch(S);
        if (!more) stop();
        draw();
      }, 30);
    }
    const pct = v => Math.round(v * 100) + '%';
    function draw() {
      const n = S.epoch, best = C7.bestEpoch(S.val), done = n >= cfg.epochs, pre = P[sel.value];
      M[0].textContent = n + ' / ' + cfg.epochs; M[1].textContent = num(S.train[n], 3); M[2].textContent = num(S.val[n], 3);
      vb.forEach((b, i) => b.setAttribute('aria-pressed', String(VIEWS[i][0] === view)));
      note.innerHTML = (n === 0 ? 'Press <b>Train</b>. ' : `Best validation loss <b>${num(S.val[best], 3)}</b> at epoch <b>${best}</b>` +
        (done && best < n ? `; by epoch ${n} it is ${num(S.val[n], 3)}. Early stopping would keep the epoch-${best} weights. ` : '. ') +
        `Accuracy now: training ${pct(S.trainAcc[n])}, validation ${pct(S.valAcc[n])}. `) + (pre ? pre.note : '');
      const A = fit(cv, 1.5, 17);
      if (!A) return;
      const t = theme();
      if (view === 'data') return drawData(A, t);
      const acc = view === 'acc', tr = acc ? S.trainAcc : S.train, va = acc ? S.valAcc : S.val;
      const c = A.c, L = A.fs * 2.5, R = A.fs * 0.7, T = A.fs * 0.8, B = A.fs * 2;
      const pw = A.w - L - R, ph = A.h - T - B, xmax = cfg.epochs;
      const fin = tr.concat(va).filter(isFinite);
      const ymax = acc ? 1 : clamp(Math.max(0.8, ...fin) * 1.08, 0.8, 4), ymin = acc ? 0.4 : 0;
      const X = e => L + pw * e / xmax, Y = v => T + ph * (1 - (clamp(isFinite(v) ? v : ymax * 2, ymin - 1, ymax * 2) - ymin) / (ymax - ymin));
      // grid and axes
      c.strokeStyle = rgba(t.ink2, 0.22); c.lineWidth = 1;
      const ystep = acc ? 0.2 : (ymax > 2 ? 1 : ymax > 1.2 ? 0.5 : 0.2);
      for (let v = Math.ceil(ymin / ystep) * ystep; v <= ymax + 1e-9; v += ystep) {
        c.beginPath(); c.moveTo(L, Math.round(Y(v)) + 0.5); c.lineTo(L + pw, Math.round(Y(v)) + 0.5); c.stroke();
        label(A, t, acc ? pct(v) : num(v, 1), L - A.fs * 0.35, Y(v), t.ink2, 'right', 0.58, 500);
      }
      const xstep = xmax <= 200 ? 50 : xmax <= 500 ? 100 : 250;
      for (let e = 0; e <= xmax; e += xstep) label(A, t, String(e), X(e), T + ph + A.fs * 0.6, t.ink2, 'center', 0.58, 500);
      label(A, t, 'epoch', L + pw, T + ph + A.fs * 1.45, t.ink2, 'right', 0.6, 600);
      c.strokeStyle = t.ink2; c.lineWidth = 1.2; c.beginPath(); c.moveTo(L + 0.5, T); c.lineTo(L + 0.5, T + ph + 0.5); c.lineTo(L + pw, T + ph + 0.5); c.stroke();
      // curves
      c.save(); c.beginPath(); c.rect(L, T - 2, pw + 2, ph + 4); c.clip();
      const line = (a, color, width) => {
        c.strokeStyle = color; c.lineWidth = width; c.lineJoin = 'round'; c.beginPath();
        for (let e = 0; e <= n; e++) (e ? c.lineTo(X(e), Y(a[e])) : c.moveTo(X(e), Y(a[e])));
        c.stroke();
      };
      line(tr, t.b, 2); line(va, t.a, 2.4);
      c.restore();
      // the best validation epoch: where early stopping would end up
      if (n > 0) {
        c.save(); c.strokeStyle = t.good; c.lineWidth = 1.5; c.setLineDash([5, 4]);
        c.beginPath(); c.moveTo(X(best), T); c.lineTo(X(best), T + ph); c.stroke(); c.restore();
        c.beginPath(); c.arc(X(best), Y(va[best]), 4.5, 0, 2 * Math.PI); c.fillStyle = t.good; c.fill();
        const right = X(best) < L + pw * 0.6;
        label(A, t, (acc ? 'lowest validation loss: epoch ' : 'best validation: epoch ') + best, X(best) + (right ? 1 : -1) * A.fs * 0.45, T + ph - A.fs * 0.7, t.good, right ? 'left' : 'right', 0.6, 700);
      }
      // legend
      const lx = L + pw - A.fs * 0.4, ly = T + A.fs * 0.5;
      label(A, t, acc ? 'validation accuracy' : 'validation loss', lx, ly, t.a, 'right', 0.64, 700);
      label(A, t, acc ? 'training accuracy' : 'training loss', lx, ly + A.fs * 1.05, t.b, 'right', 0.64, 700);
    }
    // the data with the network's current decision regions
    function drawData(A, t) {
      const c = A.c, x0 = -2.1, x1 = 2.1, y0 = -1.45, y1 = 1.45, nx = 56, ny = 38;
      const X = v => A.w * (v - x0) / (x1 - x0), Y = v => A.h * (1 - (v - y0) / (y1 - y0));
      for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
        const p = C7.sigmoid(C7.mlpLogit(S.net, [x0 + (i + 0.5) * (x1 - x0) / nx, y0 + (j + 0.5) * (y1 - y0) / ny]));
        c.fillStyle = rgba(p >= 0.5 ? t.a : t.b, 0.05 + 0.3 * Math.abs(p - 0.5) * 2);
        c.fillRect(Math.floor(A.w * i / nx), Math.floor(A.h * (ny - 1 - j) / ny), Math.ceil(A.w / nx), Math.ceil(A.h / ny));
      }
      const pts = (PX, py, hollow) => PX.forEach((p, i) => {
        const col = py[i] ? t.a : t.b, r = hollow ? 3 : 4.2;
        c.beginPath();
        if (py[i]) c.arc(X(p[0]), Y(p[1]), r, 0, 2 * Math.PI); else c.rect(X(p[0]) - r * 0.9, Y(p[1]) - r * 0.9, r * 1.8, r * 1.8);
        if (hollow) { c.fillStyle = t.surface; c.fill(); c.lineWidth = 1.5; c.strokeStyle = col; c.stroke(); }
        else { c.fillStyle = col; c.fill(); c.lineWidth = 1; c.strokeStyle = t.surface; c.stroke(); }
      });
      pts(S.Xva, S.yva, true); pts(S.Xtr, S.ytr, false);
      label(A, t, 'filled: training points   hollow: validation points   shading: predicted class after epoch ' + S.epoch, A.fs * 0.5, A.h - A.fs * 0.6, t.ink, 'left', 0.58, 600);
    }
    const ro = onWidth(el, draw);
    // a complete first picture: the healthy preset, trained to the end
    init();
    while (C7.trainEpoch(S));
    draw();
    return { redraw: draw, onSlide: draw, play: train, destroy() { dead = true; stop(); ro.disconnect(); } };
  };
})();
