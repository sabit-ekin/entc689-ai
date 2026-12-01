/* Simulations for Chapter 9, deep learning architectures (9.1 to 9.3).
     Widgets.c10conv  a drawable 16 x 16 image convolved with an editable 3 x 3 kernel (step, run, stride, padding)
     Widgets.c10pool  data-view="pool": max / average pooling window by window
                      data-view="calc": shapes and parameter counts for a stack of conv / pool / dense layers
     Widgets.c10rnn   data-mode="parity": an unrolled hand-set RNN that keeps a running parity
                      data-mode="memory": how much of the first input is left after T steps (vanilla RNN)
     Widgets.c10lstm  one LSTM cell: gate sliders, cell state and hidden state step by step
     Widgets.c10gnn   message passing on a small editable graph (mean / sum / symmetric, self-loops, label spreading)
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide(), destroy() }.
   The math lives in plain functions on window.C10 so it can be tested without a DOM
   (in node: require this file; it exports C10).
   The injected <style> also carries table.c10-tbl, which the Chapter 9 section files use. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const HAS_DOM = typeof document !== 'undefined';
  const W = (root.Widgets = root.Widgets || {});
  const C10 = (root.C10 = {});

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
  C10.mulberry32 = mulberry32;

  /* ---------- convolution ----------
     Images are row-major arrays of length n * n. "Convolution" is what deep learning libraries
     compute: slide the kernel over the image without flipping it and sum the products
     (cross-correlation). */
  // The same picture as shapes_image() in course.py: a filled square, a cross and a diagonal line.
  C10.shapesImage = function (n) {
    const img = new Float64Array(n * n);
    const a = Math.floor(n / 6), b = Math.floor(n / 2) - 1;
    for (let i = a; i < b; i++) for (let j = a; j < b; j++) img[i * n + j] = 1;
    const c = Math.floor(3 * n / 4), q = Math.floor(n / 6);
    for (let i = c - q; i <= c + q; i++) { img[i * n + c] = 1; img[c * n + i] = 1; }
    for (let i = 0; i < Math.floor(n / 3); i++) img[(n - 3 - i) * n + 2 + i] = 1;
    return img;
  };
  // output size along one axis: floor((n + 2p - k) / s) + 1, or 0 when the kernel does not fit
  C10.convOutSize = function (n, k, s, p) {
    const span = n + 2 * p - k;
    return span < 0 ? 0 : Math.floor(span / s) + 1;
  };
  C10.KERNELS = {
    vedge: { name: 'Vertical edge', k: [-1, 0, 1, -1, 0, 1, -1, 0, 1] },
    hedge: { name: 'Horizontal edge', k: [-1, -1, -1, 0, 0, 0, 1, 1, 1] },
    blur: { name: 'Blur (average)', k: [1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9] },
    sharpen: { name: 'Sharpen', k: [0, -1, 0, -1, 5, -1, 0, -1, 0] },
    identity: { name: 'Identity', k: [0, 0, 0, 0, 1, 0, 0, 0, 0] }
  };
  // pixel at (r, c) of the zero-padded image
  const padAt = (img, n, p, r, c) => { const i = r - p, j = c - p; return i < 0 || j < 0 || i >= n || j >= n ? 0 : img[i * n + j]; };
  // the k * k pixels under the window for output cell (oi, oj), their products with the kernel, and the sum
  C10.convWindow = function (img, n, ker, k, s, p, oi, oj) {
    const pix = [], prod = [];
    let sum = 0;
    for (let u = 0; u < k; u++) for (let v = 0; v < k; v++) {
      const x = padAt(img, n, p, oi * s + u, oj * s + v), q = x * ker[u * k + v];
      pix.push(x); prod.push(q); sum += q;
    }
    return { pix, prod, sum };
  };
  C10.conv2d = function (img, n, ker, k, s, p) {
    const m = C10.convOutSize(n, k, s, p), out = new Float64Array(m * m);
    for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) {
      let sum = 0;
      for (let u = 0; u < k; u++) for (let v = 0; v < k; v++) sum += padAt(img, n, p, i * s + u, j * s + v) * ker[u * k + v];
      out[i * m + j] = sum;
    }
    return { out, m };
  };

  /* ---------- pooling (no padding) ---------- */
  C10.poolWindow = function (grid, n, k, s, oi, oj, mode) {
    const vals = [];
    for (let u = 0; u < k; u++) for (let v = 0; v < k; v++) vals.push(grid[(oi * s + u) * n + oj * s + v]);
    const value = mode === 'avg' ? vals.reduce((a, b) => a + b, 0) / vals.length : Math.max.apply(null, vals);
    return { vals, value };
  };
  C10.pool2d = function (grid, n, k, s, mode) {
    const m = C10.convOutSize(n, k, s, 0), out = new Float64Array(m * m);
    for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) out[i * m + j] = C10.poolWindow(grid, n, k, s, i, j, mode).value;
    return { out, m };
  };

  /* ---------- shapes and parameter counts of a stack ----------
     input = { h, w, c }.  layers: { type: 'conv', out, k, s, p } | { type: 'pool', k, s } | { type: 'dense', units }
     conv:  (k * k * c_in + 1) * c_out parameters, output floor((h + 2p - k) / s) + 1 per side
     pool:  no parameters, channels unchanged
     dense: flattens a spatial input first; (n_in + 1) * units parameters
     Every row also reports `dense`: the parameters a fully connected layer would need to map the
     same number of inputs to the same number of outputs. */
  C10.stackShapes = function (input, layers) {
    let cur = { h: input.h, w: input.w, c: input.c }, broken = false;
    const size = s => (s.flat ? s.n : s.h * s.w * s.c);
    return layers.map(L => {
      const row = { type: L.type, ok: false, params: 0, dense: 0, inSize: 0, outSize: 0, out: null, err: '' };
      if (broken) { row.err = 'fix the layer above first'; return row; }
      row.inSize = size(cur);
      let out = null;
      if (L.type === 'conv' || L.type === 'pool') {
        if (cur.flat) row.err = 'needs a grid, but the input is already flat';
        else {
          const p = L.type === 'conv' ? (L.p || 0) : 0;
          const h = C10.convOutSize(cur.h, L.k, L.s, p), w = C10.convOutSize(cur.w, L.k, L.s, p);
          if (!(L.k >= 1) || !(L.s >= 1) || p < 0) row.err = 'kernel and stride must be at least 1';
          else if (h < 1 || w < 1) row.err = 'the window is larger than its input';
          else if (L.type === 'conv' && !(L.out >= 1)) row.err = 'needs at least one filter';
          else {
            out = { h, w, c: L.type === 'conv' ? L.out : cur.c };
            if (L.type === 'conv') row.params = (L.k * L.k * cur.c + 1) * L.out;
          }
        }
      } else if (L.type === 'dense') {
        if (!(L.units >= 1)) row.err = 'needs at least one unit';
        else {
          row.flattened = !cur.flat;
          out = { flat: true, n: L.units };
          row.params = (row.inSize + 1) * L.units;
        }
      } else row.err = 'unknown layer type';
      if (!out) { broken = true; return row; }
      row.ok = true; row.out = out; row.outSize = size(out);
      row.dense = (row.inSize + 1) * row.outSize;
      cur = out;
      return row;
    });
  };
  C10.STACKS = {
    lenet: {
      name: 'LeNet-style digit classifier', input: { h: 28, w: 28, c: 1 },
      layers: [{ type: 'conv', out: 6, k: 5, s: 1, p: 2 }, { type: 'pool', k: 2, s: 2 }, { type: 'conv', out: 16, k: 5, s: 1, p: 0 },
        { type: 'pool', k: 2, s: 2 }, { type: 'dense', units: 120 }, { type: 'dense', units: 84 }, { type: 'dense', units: 10 }]
    },
    color: {
      name: 'Small color-image network', input: { h: 32, w: 32, c: 3 },
      layers: [{ type: 'conv', out: 16, k: 3, s: 1, p: 1 }, { type: 'pool', k: 2, s: 2 }, { type: 'conv', out: 32, k: 3, s: 1, p: 1 },
        { type: 'pool', k: 2, s: 2 }, { type: 'conv', out: 64, k: 3, s: 1, p: 1 }, { type: 'pool', k: 2, s: 2 }, { type: 'dense', units: 10 }]
    },
    dense: {
      name: 'Dense only (no convolution)', input: { h: 28, w: 28, c: 1 },
      layers: [{ type: 'dense', units: 128 }, { type: 'dense', units: 64 }, { type: 'dense', units: 10 }]
    }
  };

  /* ---------- recurrent networks ----------
     One step:  z_t = W_h h_(t-1) + W_x x_t + b,   h_t = f(z_t).
     W_h is n_h x n_h, W_x is n_h x n_x, b has n_h entries; vectors are plain arrays. */
  C10.RACT = {
    tanh: { f: z => Math.tanh(z), d: (z, a) => 1 - a * a },
    linear: { f: z => z, d: () => 1 },
    step: { f: z => (z >= 0 ? 1 : 0), d: () => 0 }
  };
  C10.rnnStep = function (h, x, P) {
    const f = (C10.RACT[P.act] || C10.RACT.tanh).f;
    const z = P.b.map((b, j) => {
      let s = b;
      for (let k = 0; k < h.length; k++) s += P.Wh[j][k] * h[k];
      for (let k = 0; k < x.length; k++) s += P.Wx[j][k] * x[k];
      return s;
    });
    return { z, h: z.map(f) };
  };
  // xs: array of input vectors. Returns every z_t and h_t (hs[0] is h_1).
  C10.rnnRun = function (xs, P, h0) {
    let h = h0 || P.b.map(() => 0);
    const zs = [], hs = [];
    xs.forEach(x => { const r = C10.rnnStep(h, x, P); zs.push(r.z); hs.push(r.h); h = r.h; });
    return { zs, hs };
  };
  // A hand-set network with two step units that keeps the parity of the bits seen so far:
  //   unit 1 fires when (previous parity + new bit) >= 1, unit 2 when it is >= 2; parity = h1 - h2.
  C10.PARITY = { Wh: [[1, -1], [1, -1]], Wx: [[1], [1]], b: [-0.5, -1.5], act: 'step', Wy: [1, -1] };
  C10.parityOut = h => C10.PARITY.Wy[0] * h[0] + C10.PARITY.Wy[1] * h[1];

  // A one-unit RNN h_t = f(wh h_(t-1) + wx x_t + b) run on the inputs xs.
  // Returns h_t and the sensitivity |d h_t / d x_1| for every t:
  //   d h_1 / d x_1 = f'(z_1) wx,   d h_t / d x_1 = f'(z_t) wh * d h_(t-1) / d x_1.
  C10.scalarRnn = function (xs, wh, wx, b, act) {
    const A = C10.RACT[act] || C10.RACT.tanh, hs = [], sens = [];
    let h = 0, d = 0;
    xs.forEach((x, t) => {
      const z = wh * h + wx * x + b, a = A.f(z), slope = A.d(z, a);
      d = t === 0 ? slope * wx : slope * wh * d;
      h = a;
      hs.push(h); sens.push(Math.abs(d));
    });
    return { hs, sens };
  };
  // the fixed small inputs that follow the first one in the memory demonstration (values in [-0.3, 0.3])
  C10.memoryInputs = function (T, first) {
    const r = mulberry32(21), xs = [first];
    for (let t = 1; t < T; t++) xs.push(+(0.6 * r() - 0.3).toFixed(2));
    return xs;
  };

  /* ---------- LSTM ----------
     With the gates already computed:  c_t = f c_(t-1) + i g,   h_t = o tanh(c_t). */
  C10.sigmoid = z => 1 / (1 + Math.exp(-z));
  C10.lstmGateStep = function (c, G) {
    const keep = G.f * c, write = G.i * G.g, cNew = keep + write, squash = Math.tanh(cNew);
    return { keep, write, c: cNew, squash, h: G.o * squash };
  };
  // a full scalar LSTM cell: each gate has weights (wh, wx, b) on (h_(t-1), x_t)
  C10.lstmStep = function (x, h, c, P) {
    const lin = q => q.wh * h + q.wx * x + q.b;
    const G = { f: C10.sigmoid(lin(P.f)), i: C10.sigmoid(lin(P.i)), o: C10.sigmoid(lin(P.o)), g: Math.tanh(lin(P.g)) };
    return Object.assign({ gates: G }, C10.lstmGateStep(c, G));
  };

  /* ---------- message passing on a graph ----------
     n nodes, edges = [[u, v], ...] (undirected, no duplicates), x = one number per node.
     One round replaces x by M x, where M is built from the adjacency matrix A
     (plus the identity when self-loops are on):
       sum   M = A (+ I)
       mean  M = D^-1 (A (+ I))                 each row sums to 1
       sym   M = D^-1/2 (A (+ I)) D^-1/2        the normalization of a graph-convolution layer
     D holds the row sums of A (+ I). A node that receives no message keeps its value. */
  C10.adjacency = function (n, edges, self) {
    const A = Array.from({ length: n }, () => new Array(n).fill(0));
    edges.forEach(([u, v]) => { if (u !== v) { A[u][v] = 1; A[v][u] = 1; } });
    if (self) for (let i = 0; i < n; i++) A[i][i] = 1;
    return A;
  };
  C10.degrees = A => A.map(r => r.reduce((a, b) => a + b, 0));
  C10.propMatrix = function (n, edges, agg, self) {
    const A = C10.adjacency(n, edges, self), d = C10.degrees(A);
    return A.map((r, i) => {
      if (d[i] === 0) return r.map((_, j) => (i === j ? 1 : 0));          // isolated: keep its own value
      return r.map((a, j) => {
        if (!a) return 0;
        if (agg === 'mean') return a / d[i];
        if (agg === 'sym') return a / Math.sqrt(d[i] * d[j]);
        return a;
      });
    });
  };
  C10.matVec = (M, x) => M.map(r => r.reduce((s, m, j) => s + m * x[j], 0));
  C10.gnnStep = (n, edges, x, agg, self) => C10.matVec(C10.propMatrix(n, edges, agg, self), x);
  // label spreading: one round of message passing, then the labeled nodes are reset to their labels
  C10.labelStep = function (n, edges, x, agg, self, labels) {
    const y = C10.gnnStep(n, edges, x, agg, self);
    Object.keys(labels).forEach(i => { y[i] = labels[i]; });
    return y;
  };
  C10.spread = x => Math.max.apply(null, x) - Math.min.apply(null, x);
  C10.hasEdge = (edges, u, v) => edges.findIndex(e => (e[0] === u && e[1] === v) || (e[0] === v && e[1] === u));
  C10.toggleEdge = function (edges, u, v) {
    if (u === v) return edges;
    const i = C10.hasEdge(edges, u, v);
    return i >= 0 ? edges.filter((_, k) => k !== i) : edges.concat([[u, v]]);
  };
  C10.GRAPHS = {
    two: {
      name: 'Two communities',
      pos: [[0.08, 0.3], [0.2, 0.08], [0.33, 0.34], [0.12, 0.72], [0.3, 0.8], [0.68, 0.22], [0.86, 0.1], [0.94, 0.5], [0.8, 0.86], [0.62, 0.66]],
      edges: [[0, 1], [0, 2], [1, 2], [0, 3], [2, 4], [3, 4], [2, 3], [5, 6], [6, 7], [5, 7], [7, 8], [8, 9], [5, 9], [7, 9], [4, 9]],
      x: [0.9, 0.6, 0.8, 1, 0.5, -0.7, -1, -0.6, -0.9, -0.4],
      labels: { 1: 1, 8: -1 }
    },
    notes: {
      name: 'The four-node graph of the notes',
      pos: [[0.18, 0.2], [0.18, 0.8], [0.5, 0.5], [0.85, 0.5]],
      edges: [[0, 1], [0, 2], [1, 2], [2, 3]],
      x: [1, 0, 1, 2],
      labels: { 0: 1, 3: -1 }
    },
    chain: {
      name: 'A chain of eight',
      pos: [[0.06, 0.5], [0.185, 0.3], [0.31, 0.5], [0.435, 0.3], [0.56, 0.5], [0.685, 0.3], [0.81, 0.5], [0.94, 0.3]],
      edges: [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7]],
      x: [1, 0, 0, 0, 0, 0, 0, -1],
      labels: { 0: 1, 7: -1 }
    }
  };

  if (!HAS_DOM) { if (typeof module !== 'undefined' && module.exports) module.exports = C10; return; }

  /* =====================================================================
     DOM helpers
     ===================================================================== */
  const G = root.GD;
  const CSS = `
.c10 .bench-h b { flex: 0 1 auto; min-width: 0; }
.c10 [hidden] { display: none !important; }
.c10-hint { flex: 1 1 18em; font: 400 .78em/1.4 var(--ui); color: var(--ink-2); }
.c10 canvas { outline: 1px solid var(--line); outline-offset: -1px; background: var(--surface); }
.c10 canvas + canvas { margin-top: .5em; }
.c10 canvas.c10-drag { touch-action: none; cursor: crosshair; }
.c10 canvas.c10-click { cursor: pointer; }
.c10 .metrics b { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.c10-note { font: 400 .8em/1.45 var(--ui); color: var(--ink-2); min-height: 3em; }
.c10-note b { color: var(--ink); }
.c10-select { font: 600 1em var(--ui); width: 100%; padding: .4em .5em; border-radius: 6px; border: 1px solid var(--line); background: var(--surface); color: var(--ink); }
.c10-seg .btn { flex: 1; padding: .55em .5em; }
.c10-seg .btn[aria-pressed="true"] { background: var(--maroon); border-color: var(--maroon); color: var(--on-maroon); }
.c10-check { display: flex; gap: .5em; align-items: center; font: 600 .82em var(--ui); cursor: pointer; }
.c10-check input { accent-color: var(--maroon); width: 1.1em; height: 1.1em; margin: 0; }
.c10 .ctl.c10-off { opacity: .45; }
.c10-kerrow { display: flex; gap: .8em; align-items: center; }
.c10-ker { display: grid; grid-template-columns: repeat(3, 3.4em); gap: .22em; flex: none; }
.c10-ker input { width: 100%; box-sizing: border-box; font: 600 .82em var(--mono); text-align: center; padding: .28em .1em; border: 1px solid var(--line); border-radius: 4px; background: var(--surface); color: var(--ink); -moz-appearance: textfield; }
.c10-ker input::-webkit-outer-spin-button, .c10-ker input::-webkit-inner-spin-button { -webkit-appearance: none; margin: 0; }
.c10-kerside { font: 400 .76em/1.4 var(--ui); color: var(--ink-2); }
.c10-prod { display: flex; gap: .9em; align-items: center; margin-top: .5em; font: 400 .8em/1.4 var(--ui); color: var(--ink-2); }
.c10-prodg { display: grid; grid-template-columns: repeat(3, auto); gap: .18em .3em; flex: none; }
.c10-prodg span { font: 600 .92em var(--mono); background: var(--sunk); border-radius: 3px; padding: .12em .45em; text-align: center; white-space: nowrap; color: var(--ink); }
.c10-prodg span.c10-nz { outline: 1.5px solid var(--maroon-ink); outline-offset: -1.5px; }
.c10-prod b { color: var(--ink); font-family: var(--mono); }
.c10-calcw { overflow-x: auto; }
table.c10-calc { width: 100%; border-collapse: collapse; font: 400 .8em/1.3 var(--ui); }
table.c10-calc th { text-align: left; font: 700 .8em var(--ui); letter-spacing: .06em; text-transform: uppercase; color: var(--ink-2); padding: .25em .4em; border-bottom: 2px solid var(--line); white-space: nowrap; }
table.c10-calc td { padding: .22em .4em; border-bottom: 1px solid var(--line); vertical-align: middle; white-space: nowrap; }
table.c10-calc td.c10-n { font-family: var(--mono); font-weight: 600; text-align: right; font-variant-numeric: tabular-nums; }
table.c10-calc th.c10-n { text-align: right; }
table.c10-calc td.c10-err { color: var(--warn); font-weight: 600; white-space: normal; }
table.c10-calc select, table.c10-calc input { font: 600 1em var(--ui); padding: .18em .2em; border: 1px solid var(--line); border-radius: 4px; background: var(--surface); color: var(--ink); }
table.c10-calc input { width: 3.3em; font-family: var(--mono); text-align: right; }
table.c10-calc label { margin-right: .5em; color: var(--ink-2); font-weight: 600; }
table.c10-calc label input { margin-left: .25em; }
table.c10-calc tr.c10-tot td { border-top: 2px solid var(--line); border-bottom: 0; font-weight: 700; }
table.c10-tbl { width: 100%; border-collapse: collapse; margin: .3em 0 1em; font: 400 .92em/1.45 var(--ui); }
table.c10-tbl th { text-align: left; font: 600 .82em var(--head); letter-spacing: .08em; text-transform: uppercase; color: var(--maroon-ink); border-bottom: 2px solid var(--line); padding: .3em .6em; }
table.c10-tbl td { border-bottom: 1px solid var(--line); padding: .35em .6em; vertical-align: top; }
html.slides table.c10-tbl { font-size: 1.08em; }
`;
  if (!document.getElementById('c10-css')) {
    const s = document.createElement('style');
    s.id = 'c10-css'; s.textContent = CSS;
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
  // a color between c0 (f = 0) and c1 (f = 1)
  const mix = (c0, c1, f) => { const a = rgb(c0), b = rgb(c1); return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * f)).join(',')})`; };
  // theme colors, read at draw time so both themes work
  const theme = () => ({
    ink: css('--ink'), ink2: css('--ink-2'), line: css('--line'), sunk: css('--sunk'), surface: css('--surface'),
    a: css('--maroon-ink'), b: css('--ink-blue'), good: css('--good'), warn: css('--warn'),
    low: css('--c-low'), high: css('--c-high'),
    font: css('--ui') || 'sans-serif', mono: css('--mono') || 'monospace'
  });
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const num = (v, d) => (isFinite(v) ? (Object.is(+v.toFixed(d), -0) ? 0 : v).toFixed(d).replace('-', '−') : '∞');
  // a number without trailing zeros, at most d decimals
  const trim = (v, d) => String(+(+v).toFixed(d == null ? 2 : d)).replace('-', '−');
  const sci = v => {
    if (v !== v) return 'NaN';
    if (!isFinite(v)) return '∞';
    if (v === 0) return '0';
    const a = Math.abs(v);
    if (a >= 0.01 && a < 1000) return String(+v.toPrecision(3)).replace('-', '−');
    return v.toExponential(1).replace(/-/g, '−').replace('e+', 'e');
  };
  const big = v => Math.round(v).toLocaleString('en-US');
  // value in [-1, 1] -> blue (negative), surface (zero), maroon (positive)
  const diverge = (t, v) => (v >= 0 ? mix(t.surface, t.a, clamp(v, 0, 1)) : mix(t.surface, t.b, clamp(-v, 0, 1)));

  let uid = 0, seq = 0;
  // header + two-column body; returns the visual column, the control panel and an id generator
  function shell(el, key, title, hint) {
    el.textContent = '';
    el.classList.add('c10');
    const n = ++uid, id = s => `c10${key}${n}-${s}`;
    const head = mk('div', 'bench-h'), b = mk('b');
    b.textContent = el.dataset.title || title;
    const hintEl = mk('span', 'c10-hint', hint);
    head.append(b, hintEl);
    const body = mk('div', 'bench-b'), vis = mk('div'), panel = mk('div', 'panel');
    body.append(vis, panel);
    el.append(head, body);
    return { id, vis, panel, hint: hintEl };
  }
  function canvas(label, cls) {
    const cv = mk('canvas', cls || null);
    cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', label);
    return cv;
  }
  function slider(ui, key, label, o, onInput) {
    const box = mk('div', 'ctl'), r = mk('div', 'r'), lab = mk('label', null, label), out = mk('output'), inp = mk('input');
    inp.type = 'range'; inp.id = ui.id(key);
    lab.htmlFor = inp.id; out.setAttribute('for', inp.id);
    inp.min = o.min; inp.max = o.max; inp.step = o.step; inp.value = o.value;
    const show = () => { out.textContent = o.fmt(+inp.value); };
    inp.addEventListener('input', () => { show(); onInput(+inp.value); });
    show();
    r.append(lab, out); box.append(r, inp); (o.into || ui.panel).append(box);
    return {
      inp, box, lab,
      set(v) { inp.value = v; show(); },
      get: () => +inp.value,
      enable(on) { inp.disabled = !on; box.classList.toggle('c10-off', !on); }
    };
  }
  function select(ui, key, label, options, value, onChange, into) {
    const box = mk('div', 'ctl'), lab = mk('label', null, label), sel = mk('select', 'c10-select');
    sel.id = ui.id(key); lab.htmlFor = sel.id;
    options.forEach(([v, text]) => { const o = mk('option'); o.value = v; o.textContent = text; sel.append(o); });
    sel.value = value;
    sel.addEventListener('change', () => onChange(sel.value));
    box.append(lab, sel); (into || ui.panel).append(box);
    return sel;
  }
  // a row of buttons where at most one is pressed
  function segmented(ui, label, options, value, onChange, into) {
    const row = mk('div', 'btns c10-seg');
    row.setAttribute('role', 'group'); row.setAttribute('aria-label', label);
    const bs = options.map(([v, text]) => {
      const b = mk('button', 'btn');
      b.type = 'button'; b.textContent = text; b.id = ui.id('s' + (++seq));
      b.setAttribute('aria-pressed', String(v === value));
      b.addEventListener('click', () => { bs.forEach(x => x.setAttribute('aria-pressed', String(x === b))); onChange(v); });
      row.append(b);
      return b;
    });
    (into || ui.panel).append(row);
    return { row, set(v) { bs.forEach((b, i) => b.setAttribute('aria-pressed', String(options[i][0] === v))); } };
  }
  function buttons(ui, list, into) {
    const row = mk('div', 'btns');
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
      return { b, s };
    });
    ui.panel.append(box);
    return out;
  }
  function checkbox(ui, key, label, checked, onChange) {
    const lab = mk('label', 'c10-check'), inp = mk('input');
    inp.type = 'checkbox'; inp.id = ui.id(key); inp.checked = checked;
    inp.addEventListener('change', () => onChange(inp.checked));
    lab.append(inp, document.createTextNode(label));
    ui.panel.append(lab);
    return inp;
  }
  function noteBox(ui) {
    const n = mk('div', 'c10-note');
    n.setAttribute('aria-live', 'polite');
    ui.panel.append(n);
    return n;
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
    return { c, w, h, fs, dpr };
  }
  function text(A, t, s, x, y, color, align, size, weight, base, mono) {
    const c = A.c;
    c.font = `${weight || 600} ${Math.max(8, Math.round(A.fs * (size || 0.68)))}px ${mono ? t.mono : t.font}`;
    c.textAlign = align || 'left'; c.textBaseline = base || 'middle';
    c.fillStyle = color; c.fillText(s, x, y);
  }
  function line(c, x0, y0, x1, y1, color, width, dash) {
    c.save();
    c.strokeStyle = color; c.lineWidth = width || 1; c.setLineDash(dash || []);
    c.beginPath(); c.moveTo(x0, y0); c.lineTo(x1, y1); c.stroke();
    c.restore();
  }
  // a line that ends in an arrow head at (x1, y1)
  function arrow(c, x0, y0, x1, y1, color, width, head) {
    const a = Math.atan2(y1 - y0, x1 - x0), hl = head || 6;
    line(c, x0, y0, x1 - Math.cos(a) * hl * 0.6, y1 - Math.sin(a) * hl * 0.6, color, width || 1.4);
    c.fillStyle = color;
    c.beginPath();
    c.moveTo(x1, y1);
    c.lineTo(x1 - hl * Math.cos(a - 0.45), y1 - hl * Math.sin(a - 0.45));
    c.lineTo(x1 - hl * Math.cos(a + 0.45), y1 - hl * Math.sin(a + 0.45));
    c.closePath(); c.fill();
  }
  function rrect(c, x, y, w, h, r) {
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
  // position of a pointer event inside a canvas, in CSS pixels
  const at = (cv, e) => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };

  /* =====================================================================
     1. Convolution on a drawable image
     ===================================================================== */
  W.c10conv = function (el) {
    const ui = shell(el, 'conv', 'Convolution by hand',
      'Draw on the image (drag). The kernel slides over it; each output cell is the sum of nine products. Click a feature-map cell to inspect it.');
    const N = 16, K = 3;
    const cv = canvas('A 16 by 16 image on the left with a 3 by 3 window, and the feature map it produces on the right', 'c10-drag');
    const prodBox = mk('div', 'c10-prod'), prodG = mk('div', 'c10-prodg'), prodT = mk('div');
    prodT.setAttribute('aria-live', 'polite');
    const cells = [];
    for (let i = 0; i < 9; i++) { const s = mk('span'); cells.push(s); prodG.append(s); }
    prodBox.append(prodG, prodT);
    ui.vis.append(cv, prodBox);
    const start = C10.KERNELS[el.dataset.kernel] ? el.dataset.kernel : 'vedge';
    const S = { img: C10.shapesImage(N), ker: C10.KERNELS[start].k.slice(), s: 1, p: 0, out: null, m: 0, filled: 0, cur: 0, timer: null };
    let lay = null, paint = null;

    const sel = select(ui, 'k', 'Kernel preset', Object.keys(C10.KERNELS).map(k => [k, C10.KERNELS[k].name]).concat([['custom', 'Custom']]), start, v => {
      if (!C10.KERNELS[v]) return;
      S.ker = C10.KERNELS[v].k.slice();
      kin.forEach((inp, i) => { inp.value = trim(S.ker[i], 3).replace('−', '-'); });
      recompute(true);
    });
    const krow = mk('div', 'c10-kerrow'), kgrid = mk('div', 'c10-ker');
    kgrid.setAttribute('role', 'group'); kgrid.setAttribute('aria-label', 'Kernel weights, 3 by 3');
    const kin = S.ker.map((v, i) => {
      const inp = mk('input');
      inp.type = 'number'; inp.step = '0.5'; inp.id = ui.id('w' + i); inp.value = trim(v, 3).replace('−', '-');
      inp.setAttribute('aria-label', `Kernel weight, row ${Math.floor(i / 3) + 1}, column ${i % 3 + 1}`);
      inp.addEventListener('input', () => { const x = parseFloat(inp.value); S.ker[i] = isFinite(x) ? x : 0; sel.value = 'custom'; recompute(true); });
      kgrid.append(inp);
      return inp;
    });
    const kside = mk('div', 'c10-kerside', 'The kernel. Edit any weight, or pick a preset above.');
    krow.append(kgrid, kside); ui.panel.append(krow);
    slider(ui, 's', 'Stride s', { min: 1, max: 3, step: 1, value: 1, fmt: v => String(v) }, v => { S.s = v; recompute(true); });
    slider(ui, 'p', 'Padding p (rings of zeros)', { min: 0, max: 2, step: 1, value: 0, fmt: v => String(v) }, v => { S.p = v; recompute(true); });
    buttons(ui, [['Step', true, step], ['Run', false, run], ['Reset image', false, () => { stop(); S.img = C10.shapesImage(N); recompute(true); }],
      ['Clear', false, () => { stop(); S.img = new Float64Array(N * N); recompute(true); }]]);
    const Mx = metrics(ui, ['Output size', 'Window sum', 'Position']);
    const note = noteBox(ui);

    function best() {            // the window with the largest |sum|: a good one to show first
      let k = 0;
      for (let i = 1; i < S.out.length; i++) if (Math.abs(S.out[i]) > Math.abs(S.out[k]) + 1e-12) k = i;
      return k;
    }
    function recompute(all) {
      const r = C10.conv2d(S.img, N, S.ker, K, S.s, S.p);
      S.out = r.out; S.m = r.m;
      const total = S.m * S.m;
      if (all) { stop(); S.filled = total; S.cur = total ? best() : -1; }
      else { S.filled = Math.min(S.filled, total); S.cur = Math.min(S.cur, total - 1); }
      draw();
    }
    function stop() { if (S.timer) { clearInterval(S.timer); S.timer = null; } }
    function step() {
      stop();
      const total = S.m * S.m;
      if (!total) return;
      if (S.filled >= total) S.filled = 0;
      S.filled++; S.cur = S.filled - 1;
      draw();
    }
    function run() {
      stop();
      const total = S.m * S.m;
      if (!total) return;
      if (S.filled >= total) S.filled = 0;
      if (reduced()) { S.filled = total; S.cur = total - 1; draw(); return; }
      const inc = Math.max(1, Math.round(total / 80));
      S.timer = setInterval(() => {
        S.filled = Math.min(total, S.filled + inc); S.cur = S.filled - 1;
        draw();
        if (S.filled >= total || !el.offsetParent) stop();
      }, 45);
    }
    function draw() {
      const total = S.m * S.m, span = N + 2 * S.p - K;
      Mx[0].b.textContent = total ? `${S.m} × ${S.m}` : 'none';
      note.innerHTML = total
        ? `Output size: ⌊(${N} + 2·${S.p} − ${K}) / ${S.s}⌋ + 1 = ⌊${trim(span / S.s, 2)}⌋ + 1 = <b>${S.m}</b>.`
        : 'The kernel does not fit in the image.';
      if (total && S.cur >= 0) {
        const oi = Math.floor(S.cur / S.m), oj = S.cur % S.m;
        const w = C10.convWindow(S.img, N, S.ker, K, S.s, S.p, oi, oj);
        cells.forEach((s, i) => {
          s.textContent = `${trim(w.pix[i], 2)} × ${trim(S.ker[i], 2)}`;
          s.classList.toggle('c10-nz', Math.abs(w.prod[i]) > 1e-12);
        });
        prodT.innerHTML = `pixel × weight for the nine cells under the window.<br>Sum = <b>${trim(w.sum, 2)}</b> → feature map, row ${oi + 1}, column ${oj + 1}.`;
        Mx[1].b.textContent = trim(w.sum, 2);
        Mx[2].b.textContent = `${S.filled >= total ? S.cur + 1 : S.filled} of ${total}`;
      } else {
        cells.forEach(s => { s.textContent = '–'; s.classList.remove('c10-nz'); });
        prodT.textContent = '';
        Mx[1].b.textContent = '–'; Mx[2].b.textContent = '–';
      }
      const A = fit(cv, 2.02, 14);
      if (!A) return;
      const t = theme(), c = A.c, fs = A.fs, top = fs * 1.45, gap = fs * 2.2;
      const side = Math.floor(Math.min(A.h - top - fs * 0.5, (A.w - gap - fs) / 2));
      const xi = Math.round((A.w - 2 * side - gap) / 2), xo = xi + side + gap, y0 = top;
      const nc = N + 2 * S.p, cs = side / nc;
      lay = { xi, xo, y0, side, cs, nc };
      text(A, t, `Input ${N} × ${N}` + (S.p ? `, padding ${S.p}` : ''), xi, fs * 0.72, t.ink, 'left', 0.66, 700);
      text(A, t, total ? `Feature map ${S.m} × ${S.m}` : 'Feature map', xo, fs * 0.72, t.ink, 'left', 0.66, 700);
      // input: fixed gray scale (0 = black, 1 = white), padded cells in the sunk color
      for (let r = 0; r < nc; r++) for (let q = 0; q < nc; q++) {
        const i = r - S.p, j = q - S.p, inside = i >= 0 && j >= 0 && i < N && j < N;
        if (inside) { const g = Math.round(22 + 222 * S.img[i * N + j]); c.fillStyle = `rgb(${g},${g},${g})`; }
        else c.fillStyle = t.sunk;
        c.fillRect(xi + q * cs, y0 + r * cs, cs + 0.5, cs + 0.5);
      }
      c.strokeStyle = 'rgba(128,128,128,0.35)'; c.lineWidth = 0.5;
      c.beginPath();
      for (let q = 0; q <= nc; q++) { c.moveTo(xi + q * cs, y0); c.lineTo(xi + q * cs, y0 + side); c.moveTo(xi, y0 + q * cs); c.lineTo(xi + side, y0 + q * cs); }
      c.stroke();
      if (S.p) { c.save(); c.setLineDash([3, 3]); c.strokeStyle = t.ink2; c.lineWidth = 1; c.strokeRect(xi + S.p * cs, y0 + S.p * cs, N * cs, N * cs); c.restore(); }
      c.strokeStyle = t.ink2; c.lineWidth = 1; c.strokeRect(xi + 0.5, y0 + 0.5, side - 1, side - 1);
      // feature map
      c.fillStyle = t.sunk; c.fillRect(xo, y0, side, side);
      if (total) {
        let scale = 1e-9;
        for (let i = 0; i < total; i++) scale = Math.max(scale, Math.abs(S.out[i]));
        const cs2 = side / S.m;
        for (let i = 0; i < Math.min(S.filled, total); i++) {
          c.fillStyle = diverge(t, S.out[i] / scale);
          c.fillRect(xo + (i % S.m) * cs2, y0 + Math.floor(i / S.m) * cs2, cs2 + 0.5, cs2 + 0.5);
        }
        c.strokeStyle = 'rgba(128,128,128,0.3)'; c.lineWidth = 0.5;
        c.beginPath();
        for (let q = 0; q <= S.m; q++) { c.moveTo(xo + q * cs2, y0); c.lineTo(xo + q * cs2, y0 + side); c.moveTo(xo, y0 + q * cs2); c.lineTo(xo + side, y0 + q * cs2); }
        c.stroke();
        if (S.cur >= 0) {
          const oi = Math.floor(S.cur / S.m), oj = S.cur % S.m;
          c.fillStyle = rgba(t.a, 0.16); c.fillRect(xi + oj * S.s * cs, y0 + oi * S.s * cs, K * cs, K * cs);
          c.strokeStyle = t.a; c.lineWidth = 2.5;
          c.strokeRect(xi + oj * S.s * cs, y0 + oi * S.s * cs, K * cs, K * cs);
          c.strokeRect(xo + oj * cs2, y0 + oi * cs2, cs2, cs2);
        }
        lay.cs2 = cs2;
      }
      c.strokeStyle = t.ink2; c.lineWidth = 1; c.strokeRect(xo + 0.5, y0 + 0.5, side - 1, side - 1);
      arrow(c, xi + side + fs * 0.35, y0 + side / 2, xo - fs * 0.35, y0 + side / 2, t.ink2, 1.6, 7);
      text(A, t, 'negative', xo, A.h - fs * 0.02, t.b, 'left', 0.56, 700, 'bottom');
      text(A, t, 'positive', xo + side, A.h - fs * 0.02, t.a, 'right', 0.56, 700, 'bottom');
      text(A, t, '0 = black, 1 = white', xi, A.h - fs * 0.02, t.ink2, 'left', 0.56, 500, 'bottom');
    }
    function pixelAt(e) {
      if (!lay) return null;
      const [x, y] = at(cv, e);
      const q = Math.floor((x - lay.xi) / lay.cs) - S.p, r = Math.floor((y - lay.y0) / lay.cs) - S.p;
      if (q >= 0 && r >= 0 && q < N && r < N) return { kind: 'in', i: r * N + q };
      if (lay.cs2 && x >= lay.xo && y >= lay.y0) {
        const oj = Math.floor((x - lay.xo) / lay.cs2), oi = Math.floor((y - lay.y0) / lay.cs2);
        if (oi < S.m && oj < S.m) return { kind: 'out', i: oi * S.m + oj };
      }
      return null;
    }
    cv.addEventListener('pointerdown', e => {
      const h = pixelAt(e);
      if (!h) return;
      e.preventDefault();
      if (h.kind === 'out') { stop(); S.filled = S.m * S.m; S.cur = h.i; draw(); return; }
      stop();
      paint = S.img[h.i] > 0.5 ? 0 : 1;
      S.img[h.i] = paint;
      try { cv.setPointerCapture(e.pointerId); } catch (_) { /* ignore */ }
      S.filled = S.m * S.m; recompute(false);
    });
    cv.addEventListener('pointermove', e => {
      if (paint == null) return;
      const h = pixelAt(e);
      if (h && h.kind === 'in' && S.img[h.i] !== paint) { S.img[h.i] = paint; recompute(false); }
    });
    const endPaint = () => { paint = null; };
    cv.addEventListener('pointerup', endPaint);
    cv.addEventListener('pointercancel', endPaint);
    const ro = onWidth(el, draw);
    recompute(true);
    return { redraw: draw, onSlide: draw, play: run, destroy() { stop(); ro.disconnect(); } };
  };

  /* =====================================================================
     2. Pooling, and the shape / parameter calculator
     ===================================================================== */
  function poolGrid(el) {
    const ui = shell(el, 'pool', 'Pooling, window by window',
      'A window slides over the grid and keeps one number per position: the largest (max) or the mean (average).');
    const N = 6;
    const cv = canvas('A 6 by 6 grid of numbers on the left and the pooled grid on the right');
    ui.vis.append(cv);
    const S = { seed: 4, grid: null, mode: el.dataset.pool === 'avg' ? 'avg' : 'max', k: 2, s: 2, out: null, m: 0, filled: 0, cur: 0, timer: null };
    function fill() {
      const r = mulberry32(S.seed);
      S.grid = Float64Array.from({ length: N * N }, () => Math.floor(r() * 10));
    }
    segmented(ui, 'Pooling type', [['max', 'Max pooling'], ['avg', 'Average pooling']], S.mode, v => { S.mode = v; recompute(false); });
    slider(ui, 'k', 'Window size', { min: 2, max: 3, step: 1, value: S.k, fmt: v => `${v} × ${v}` }, v => { S.k = v; recompute(true); });
    slider(ui, 's', 'Stride', { min: 1, max: 3, step: 1, value: S.s, fmt: v => String(v) }, v => { S.s = v; recompute(true); });
    buttons(ui, [['Step', true, step], ['Run', false, run], ['New numbers', false, () => { S.seed++; fill(); recompute(false); }]]);
    const Mx = metrics(ui, ['Output size', 'Numbers kept', 'This window']);
    const note = noteBox(ui);
    function stop() { if (S.timer) { clearInterval(S.timer); S.timer = null; } }
    function recompute(all) {
      const r = C10.pool2d(S.grid, N, S.k, S.s, S.mode);
      S.out = r.out; S.m = r.m;
      const total = S.m * S.m;
      if (all) { stop(); S.filled = total; S.cur = 0; }
      else { S.filled = Math.min(S.filled, total); S.cur = clamp(S.cur, 0, total - 1); }
      draw();
    }
    function step() {
      stop();
      const total = S.m * S.m;
      if (S.filled >= total) S.filled = 0;
      S.filled++; S.cur = S.filled - 1;
      draw();
    }
    function run() {
      stop();
      const total = S.m * S.m;
      if (S.filled >= total) S.filled = 0;
      if (reduced()) { S.filled = total; S.cur = total - 1; draw(); return; }
      S.timer = setInterval(() => {
        S.filled++; S.cur = S.filled - 1;
        draw();
        if (S.filled >= total || !el.offsetParent) stop();
      }, 420);
    }
    function draw() {
      const total = S.m * S.m, oi = Math.floor(S.cur / S.m), oj = S.cur % S.m;
      const w = C10.poolWindow(S.grid, N, S.k, S.s, oi, oj, S.mode);
      Mx[0].b.textContent = `${S.m} × ${S.m}`;
      Mx[1].b.textContent = `${total} of ${N * N}`;
      Mx[2].b.textContent = trim(w.value, 2);
      const used = S.s >= S.k ? '' : ' Windows overlap because the stride is smaller than the window.';
      const lost = (S.m - 1) * S.s + S.k < N ? ` The last ${N - ((S.m - 1) * S.s + S.k)} row(s) and column(s) do not fill a window and are dropped.` : '';
      note.innerHTML = `Row ${oi + 1}, column ${oj + 1}: <b>${S.mode === 'avg' ? 'mean' : 'max'}(${w.vals.join(', ')}) = ${trim(w.value, 2)}</b>. Output size ⌊(${N} − ${S.k}) / ${S.s}⌋ + 1 = ${S.m}.${used}${lost}`;
      const A = fit(cv, 2.02, 13.5);
      if (!A) return;
      const t = theme(), c = A.c, fs = A.fs, top = fs * 1.45, gap = fs * 2.4;
      const side = Math.floor(Math.min(A.h - top - fs * 0.4, (A.w - gap - fs) / 2));
      const xi = Math.round((A.w - 2 * side - gap) / 2), xo = xi + side + gap, y0 = top, cs = side / N;
      text(A, t, `Input ${N} × ${N}`, xi, fs * 0.72, t.ink, 'left', 0.66, 700);
      text(A, t, `${S.mode === 'avg' ? 'Average' : 'Max'} pooled ${S.m} × ${S.m}`, xo, fs * 0.72, t.ink, 'left', 0.66, 700);
      const top1 = S.mode === 'max' ? w.vals.indexOf(w.value) : -1;
      for (let r = 0; r < N; r++) for (let q = 0; q < N; q++) {
        const v = S.grid[r * N + q];
        c.fillStyle = mix(t.surface, t.high, v / 9);
        c.fillRect(xi + q * cs, y0 + r * cs, cs, cs);
        const u = r - oi * S.s, vv = q - oj * S.s, inWin = u >= 0 && vv >= 0 && u < S.k && vv < S.k;
        const win = inWin && u * S.k + vv === top1;
        text(A, t, String(v), xi + (q + 0.5) * cs, y0 + (r + 0.5) * cs, win ? t.a : t.ink, 'center', win ? 0.86 : 0.72, win ? 800 : 600, 'middle', true);
      }
      c.strokeStyle = rgba(t.ink2, 0.35); c.lineWidth = 0.6;
      c.beginPath();
      for (let q = 0; q <= N; q++) { c.moveTo(xi + q * cs, y0); c.lineTo(xi + q * cs, y0 + side); c.moveTo(xi, y0 + q * cs); c.lineTo(xi + side, y0 + q * cs); }
      c.stroke();
      c.fillStyle = rgba(t.a, 0.12); c.fillRect(xi + oj * S.s * cs, y0 + oi * S.s * cs, S.k * cs, S.k * cs);
      c.strokeStyle = t.a; c.lineWidth = 2.5; c.strokeRect(xi + oj * S.s * cs, y0 + oi * S.s * cs, S.k * cs, S.k * cs);
      // output, drawn at the same cell size as the input so the shrinking is visible
      const cs2 = Math.min(side / S.m, cs * 1.6), os = cs2 * S.m, yo = y0 + (side - os) / 2;
      for (let i = 0; i < total; i++) {
        const r = Math.floor(i / S.m), q = i % S.m, done = i < S.filled;
        c.fillStyle = done ? mix(t.surface, t.high, S.out[i] / 9) : t.sunk;
        c.fillRect(xo + q * cs2, yo + r * cs2, cs2, cs2);
        if (done) text(A, t, trim(S.out[i], 2), xo + (q + 0.5) * cs2, yo + (r + 0.5) * cs2, t.ink, 'center', S.mode === 'avg' ? 0.62 : 0.72, 600, 'middle', true);
      }
      c.strokeStyle = rgba(t.ink2, 0.35); c.lineWidth = 0.6;
      c.beginPath();
      for (let q = 0; q <= S.m; q++) { c.moveTo(xo + q * cs2, yo); c.lineTo(xo + q * cs2, yo + os); c.moveTo(xo, yo + q * cs2); c.lineTo(xo + os, yo + q * cs2); }
      c.stroke();
      c.strokeStyle = t.a; c.lineWidth = 2.5; c.strokeRect(xo + oj * cs2, yo + oi * cs2, cs2, cs2);
      arrow(c, xi + side + fs * 0.35, y0 + side / 2, xo - fs * 0.35, y0 + side / 2, t.ink2, 1.6, 7);
    }
    fill();
    const ro = onWidth(el, draw);
    recompute(true);
    return { redraw: draw, onSlide: draw, play: run, destroy() { stop(); ro.disconnect(); } };
  }

  function poolCalc(el) {
    const ui = shell(el, 'calc', 'Shapes and parameters of a stack',
      'Edit the layers. Each row shows the shape it produces (height × width × channels) and its number of trainable parameters.');
    const MAXL = 8;
    const wrap = mk('div', 'c10-calcw'), table = mk('table', 'c10-calc');
    wrap.append(table); ui.vis.append(wrap);
    const startKey = C10.STACKS[el.dataset.preset] ? el.dataset.preset : 'lenet';
    const clone = o => JSON.parse(JSON.stringify(o));
    const S = { input: clone(C10.STACKS[startKey].input), layers: clone(C10.STACKS[startKey].layers) };
    const DEF = { conv: { type: 'conv', out: 16, k: 3, s: 1, p: 1 }, pool: { type: 'pool', k: 2, s: 2 }, dense: { type: 'dense', units: 10 } };
    let rows = [], inCell = null, totCell = null;

    const sel = select(ui, 'p', 'Start from', Object.keys(C10.STACKS).map(k => [k, C10.STACKS[k].name]), startKey, v => {
      S.input = clone(C10.STACKS[v].input); S.layers = clone(C10.STACKS[v].layers);
      sSize.set(S.input.h); segC.set(S.input.c);
      build();
    });
    const sSize = slider(ui, 'n', 'Input height and width', { min: 8, max: 64, step: 1, value: S.input.h, fmt: v => `${v} × ${v}` }, v => { S.input.h = S.input.w = v; update(); });
    const segC = segmented(ui, 'Input channels', [[1, '1 channel (gray)'], [3, '3 channels (color)']], S.input.c, v => { S.input.c = v; update(); });
    const add = type => () => { if (S.layers.length < MAXL) { S.layers.push(clone(DEF[type])); build(); } };
    const bts = buttons(ui, [['+ Conv', false, add('conv')], ['+ Pool', false, add('pool')], ['+ Dense', false, add('dense')],
      ['Remove last', false, () => { if (S.layers.length > 1) { S.layers.pop(); build(); } }]]);
    const Mx = metrics(ui, ['All parameters', 'In conv layers', 'In dense layers']);
    const note = noteBox(ui);

    function field(L, key, label, min, max, i) {
      const lab = mk('label'), inp = mk('input');
      inp.type = 'number'; inp.min = min; inp.max = max; inp.step = 1; inp.value = L[key]; inp.id = ui.id(`f${i}${key}${++seq}`);
      lab.append(document.createTextNode(label), inp);
      inp.addEventListener('input', () => { const v = parseInt(inp.value, 10); L[key] = isFinite(v) ? clamp(v, 0, max) : 0; update(); });
      return lab;
    }
    function build() {
      table.textContent = '';
      const head = mk('tr');
      [['Layer', ''], ['Settings', ''], ['Output shape', ''], ['Parameters', 'c10-n']].forEach(([h, cls]) => { const th = mk('th', cls); th.textContent = h; th.scope = 'col'; head.append(th); });
      table.append(head);
      const r0 = mk('tr'), c0 = mk('td'), c1 = mk('td');
      c0.textContent = 'Input'; inCell = mk('td', 'c10-n'); inCell.style.textAlign = 'left';
      const c3 = mk('td', 'c10-n'); c3.textContent = '0';
      r0.append(c0, c1, inCell, c3); table.append(r0);
      rows = S.layers.map((L, i) => {
        const tr = mk('tr'), tdT = mk('td'), tdS = mk('td'), tdO = mk('td', 'c10-n'), tdP = mk('td', 'c10-n');
        tdO.style.textAlign = 'left';
        const ts = mk('select');
        ts.id = ui.id(`t${i}-${++seq}`); ts.setAttribute('aria-label', `Type of layer ${i + 1}`);
        [['conv', 'Conv'], ['pool', 'Pool'], ['dense', 'Dense']].forEach(([v, s]) => { const o = mk('option'); o.value = v; o.textContent = s; ts.append(o); });
        ts.value = L.type;
        ts.addEventListener('change', () => { S.layers[i] = clone(DEF[ts.value]); build(); });
        tdT.append(ts);
        if (L.type === 'conv') tdS.append(field(L, 'out', 'filters', 1, 512, i), field(L, 'k', 'k', 1, 11, i), field(L, 's', 's', 1, 4, i), field(L, 'p', 'p', 0, 5, i));
        else if (L.type === 'pool') tdS.append(field(L, 'k', 'k', 1, 8, i), field(L, 's', 's', 1, 8, i));
        else tdS.append(field(L, 'units', 'units', 1, 4096, i));
        tr.append(tdT, tdS, tdO, tdP); table.append(tr);
        return { tdO, tdP };
      });
      const trT = mk('tr', 'c10-tot'), a = mk('td'), b = mk('td'), c = mk('td');
      a.textContent = 'Total'; totCell = mk('td', 'c10-n');
      trT.append(a, b, c, totCell); table.append(trT);
      bts[0].disabled = bts[1].disabled = bts[2].disabled = S.layers.length >= MAXL;
      bts[3].disabled = S.layers.length <= 1;
      update();
    }
    function update() {
      const R = C10.stackShapes(S.input, S.layers);
      inCell.textContent = `${S.input.h} × ${S.input.w} × ${S.input.c}`;
      let total = 0, conv = 0, dense = 0, ok = true;
      R.forEach((r, i) => {
        const { tdO, tdP } = rows[i];
        tdO.classList.toggle('c10-err', !r.ok);
        if (!r.ok) { tdO.textContent = r.err; tdP.textContent = '–'; ok = false; return; }
        tdO.textContent = r.out.flat ? (r.flattened ? `flatten ${big(r.inSize)} → ${big(r.out.n)}` : big(r.out.n)) : `${r.out.h} × ${r.out.w} × ${r.out.c}`;
        tdP.textContent = big(r.params);
        total += r.params;
        if (r.type === 'conv') conv += r.params;
        if (r.type === 'dense') dense += r.params;
      });
      totCell.textContent = ok ? big(total) : '–';
      Mx[0].b.textContent = ok ? big(total) : '–'; Mx[1].b.textContent = ok ? big(conv) : '–'; Mx[2].b.textContent = ok ? big(dense) : '–';
      const k = R.findIndex(r => r.ok && r.type === 'conv');
      if (!ok) note.innerHTML = '<b>This stack does not fit together.</b> Read the message in the table and change that layer.';
      else if (k < 0) note.innerHTML = `<b>No convolution.</b> The first dense layer alone holds ${big(R[0].params)} of the ${big(total)} parameters, because every input value gets its own weight to every unit.`;
      else {
        const r = R[k];
        note.innerHTML = `<b>Layer ${k + 1} (conv)</b> has ${big(r.params)} parameters. A dense layer from the same ${big(r.inSize)} inputs to the same ${big(r.outSize)} outputs would need ${big(r.dense)}: about ${big(r.dense / r.params)} times more.`;
      }
    }
    build();
    return { redraw() {}, onSlide() {}, destroy() {} };
  }
  W.c10pool = function (el) {
    return el.dataset.view === 'calc' ? poolCalc(el) : poolGrid(el);
  };

  /* =====================================================================
     3. An unrolled recurrent network: running parity, and how fast a vanilla RNN forgets
     ===================================================================== */
  W.c10rnn = function (el) {
    const ui = shell(el, 'rnn', 'A recurrent network, unrolled', '');
    const cv = canvas('A recurrent network drawn once per time step, with the hidden state at each step', 'c10-click');
    ui.vis.append(cv);
    const TB = 8;
    const S = {
      mode: el.dataset.mode === 'memory' ? 'memory' : 'parity',
      bits: [1, 0, 1, 1, 0, 1, 0, 0], t: 0, timer: null,
      T: 20, wh: 0.8, act: 'tanh'
    };
    const HINT = {
      parity: 'Two hidden units with hand-set weights keep the parity of the bits seen so far. The same weights are used at every step. Click a bit to flip it.',
      memory: 'One tanh unit, h<sub>t</sub> = f(w<sub>h</sub> h<sub>t−1</sub> + x<sub>t</sub>). Two runs differ only in the first input (+1 or −1). How much of that difference is left at step T?'
    };
    segmented(ui, 'Demonstration', [['parity', 'Running parity'], ['memory', 'How long is the memory?']], S.mode, v => { S.mode = v; stop(); showMode(); draw(); });
    const gP = mk('div', 'panel'), gM = mk('div', 'panel');
    ui.panel.append(gP, gM);
    buttons(ui, [['Step', true, step], ['Run', false, run], ['Reset', false, () => { stop(); S.t = 0; draw(); }],
      ['New bits', false, () => { stop(); const r = mulberry32(Math.floor(Math.random() * 1e9)); S.bits = S.bits.map(() => (r() < 0.5 ? 0 : 1)); S.t = 0; draw(); }]], gP);
    slider(ui, 'T', 'Sequence length T', { min: 2, max: 40, step: 1, value: S.T, fmt: v => String(v), into: gM }, v => { S.T = v; draw(); });
    slider(ui, 'w', 'Recurrent weight w<sub>h</sub>', { min: 0.1, max: 2.5, step: 0.05, value: S.wh, fmt: v => num(v, 2), into: gM }, v => { S.wh = v; draw(); });
    segmented(ui, 'Activation', [['tanh', 'tanh'], ['linear', 'No activation (linear)']], S.act, v => { S.act = v; draw(); }, gM);
    const Mx = metrics(ui, ['', '', '']);
    const note = noteBox(ui);
    let lay = null;
    function showMode() { gP.hidden = S.mode !== 'parity'; gM.hidden = S.mode !== 'memory'; ui.hint.innerHTML = HINT[S.mode]; cv.classList.toggle('c10-click', S.mode === 'parity'); }
    function stop() { if (S.timer) { clearInterval(S.timer); S.timer = null; } }
    function step() { stop(); if (S.t >= TB) S.t = 0; S.t++; draw(); }
    function run() {
      stop();
      if (S.t >= TB) S.t = 0;
      if (reduced()) { S.t = TB; draw(); return; }
      S.timer = setInterval(() => { S.t++; draw(); if (S.t >= TB || !el.offsetParent) stop(); }, 550);
    }
    const vec = v => '(' + v.map(x => trim(x, 2)).join(', ') + ')';

    function drawParity() {
      const P = C10.PARITY, R = C10.rnnRun(S.bits.map(b => [b]), P), t = S.t;
      Mx[0].s.textContent = 'Step'; Mx[1].s.textContent = 'Ones so far'; Mx[2].s.textContent = 'Parity y';
      Mx[0].b.textContent = `${t} of ${TB}`;
      Mx[1].b.textContent = t ? String(S.bits.slice(0, t).reduce((a, b) => a + b, 0)) : '–';
      Mx[2].b.textContent = t ? String(C10.parityOut(R.hs[t - 1])) : '–';
      if (!t) note.innerHTML = 'Start from <b>h<sub>0</sub> = (0, 0)</b>. Each step computes z = W<sub>h</sub> h<sub>t−1</sub> + W<sub>x</sub> x<sub>t</sub> + b and h<sub>t</sub> = step(z), with W<sub>h</sub> = [[1, −1], [1, −1]], W<sub>x</sub> = [1, 1], b = (−0.5, −1.5).';
      else {
        const hp = t > 1 ? R.hs[t - 2] : [0, 0], x = S.bits[t - 1], z = R.zs[t - 1], h = R.hs[t - 1], p = hp[0] - hp[1];
        note.innerHTML = `<b>Step ${t}.</b> h<sub>${t - 1}</sub> = ${vec(hp)}, x<sub>${t}</sub> = ${x}. Both units see ${hp[0]} − ${hp[1]} + ${x} = ${p + x}: z = (${p + x} − 0.5, ${p + x} − 1.5) = ${vec(z)}, so h<sub>${t}</sub> = ${vec(h)} and y = h₁ − h₂ = <b>${C10.parityOut(h)}</b>.`;
      }
      const A = fit(cv, 2.15, 13.5);
      if (!A) return;
      const th = theme(), c = A.c, fs = A.fs, left = fs * 2.7, colW = (A.w - left - fs * 0.3) / TB;
      const yY = fs * 1.2, yH = A.h * 0.5, yX = A.h - fs * 1.35, bw = Math.min(colW * 0.8, fs * 3.4), bh = fs * 2.3, rx = Math.min(fs * 0.85, colW * 0.3);
      lay = { left, colW, yX, rx };
      text(A, th, 'y', fs * 0.5, yY, th.ink2, 'left', 0.7, 700);
      text(A, th, 'h', fs * 0.5, yH - fs * 0.5, th.ink2, 'left', 0.7, 700);
      text(A, th, 'x', fs * 0.5, yX, th.ink2, 'left', 0.7, 700);
      text(A, th, 'h₀ =', fs * 0.5, yH + fs * 0.35, th.ink2, 'left', 0.56, 600);
      text(A, th, '(0, 0)', fs * 0.5, yH + fs * 1.05, th.ink2, 'left', 0.56, 600, 'middle', true);
      for (let k = 0; k < TB; k++) {
        const cx = left + colW * (k + 0.5), done = k < t, cur = k === t - 1;
        const col = done ? th.ink : rgba(th.ink2, 0.55);
        // arrows: previous state -> this state, input -> state, state -> output
        arrow(c, k === 0 ? left - fs * 0.2 : cx - colW + bw / 2, yH, cx - bw / 2, yH, done ? th.ink2 : rgba(th.ink2, 0.4), 1.3, 5);
        arrow(c, cx, yX - rx, cx, yH + bh / 2, done ? th.ink2 : rgba(th.ink2, 0.4), 1.3, 5);
        arrow(c, cx, yH - bh / 2, cx, yY + fs * 0.62, done ? th.ink2 : rgba(th.ink2, 0.4), 1.3, 5);
        // hidden state
        rrect(c, cx - bw / 2, yH - bh / 2, bw, bh, 5);
        c.fillStyle = done ? (cur ? rgba(th.a, 0.14) : th.sunk) : th.surface; c.fill();
        c.strokeStyle = cur ? th.a : col; c.lineWidth = cur ? 2.4 : 1.2; c.stroke();
        text(A, th, `h${String(k + 1).replace(/\d/g, d => '₀₁₂₃₄₅₆₇₈₉'[d])}`, cx, yH - bh * 0.22, col, 'center', 0.56, 600);
        text(A, th, done ? vec(R.hs[k]) : '?', cx, yH + bh * 0.2, col, 'center', colW < fs * 3 ? 0.56 : 0.66, 700, 'middle', true);
        // input bit
        c.beginPath(); c.arc(cx, yX, rx, 0, 2 * Math.PI);
        c.fillStyle = S.bits[k] ? rgba(th.b, 0.22) : th.surface; c.fill();
        c.strokeStyle = th.b; c.lineWidth = 1.4; c.stroke();
        text(A, th, String(S.bits[k]), cx, yX, th.ink, 'center', 0.74, 700, 'middle', true);
        // output
        text(A, th, done ? String(C10.parityOut(R.hs[k])) : '·', cx, yY, done ? th.a : rgba(th.ink2, 0.6), 'center', 0.82, 800, 'middle', true);
      }
      text(A, th, 'same W_h, W_x and b at every step', A.w - fs * 0.4, A.h - fs * 0.05, th.ink2, 'right', 0.54, 500, 'bottom');
    }

    function drawMemory() {
      const T = S.T, wh = S.wh, act = S.act;
      const up = C10.scalarRnn(C10.memoryInputs(T, 1), wh, 1, 0, act), dn = C10.scalarRnn(C10.memoryInputs(T, -1), wh, 1, 0, act);
      const sT = up.sens[T - 1], gapT = Math.abs(up.hs[T - 1] - dn.hs[T - 1]);
      Mx[0].s.textContent = 'h_T after +1'; Mx[1].s.textContent = 'h_T after −1'; Mx[2].s.textContent = '|∂h_T / ∂x₁|';
      Mx[0].b.textContent = sci(up.hs[T - 1]); Mx[1].b.textContent = sci(dn.hs[T - 1]); Mx[2].b.textContent = sci(sT);
      let s;
      if (act === 'linear') {
        if (wh > 1.001) s = `<b>Exploding.</b> With no activation each step multiplies the influence by exactly w<sub>h</sub> = ${num(wh, 2)}: after ${T} steps it is ${num(wh, 2)}<sup>${T - 1}</sup> = ${sci(sT)}.`;
        else if (wh < 0.999) s = `<b>Vanishing.</b> With no activation each step multiplies the influence by exactly w<sub>h</sub> = ${num(wh, 2)}: after ${T} steps it is ${num(wh, 2)}<sup>${T - 1}</sup> = ${sci(sT)}.`;
        else s = '<b>Balanced on a knife edge.</b> Only w<sub>h</sub> = 1 keeps the influence at exactly 1, and the state then adds up every input it has seen.';
      } else if (gapT > 0.5 && sT < 1e-3) s = `<b>Latched, but not trainable.</b> The unit saturates and holds the sign of the first input, yet the sensitivity is ${sci(sT)}: a gradient this small carries no signal back to step 1.`;
      else if (sT < 0.01) s = `<b>Forgotten.</b> Both runs end at almost the same state (they differ by ${sci(gapT)}), and the sensitivity to the first input is ${sci(sT)}.`;
      else s = `<b>Fading.</b> Each step multiplies the influence of the first input by w<sub>h</sub>·f′(z<sub>t</sub>), at most ${num(wh, 2)} here. After ${T} steps ${sci(sT)} is left.`;
      note.innerHTML = s;
      const A = fit(cv, 2.15, 13.5);
      if (!A) return;
      const th = theme(), c = A.c, fs = A.fs, split = Math.round(A.h * 0.5);
      const x0 = fs * 3, x1 = A.w - fs * 0.6, X = k => x0 + (x1 - x0) * (T === 1 ? 0.5 : k / (T - 1));
      // top: the hidden state of the two runs
      let ymax = 1.05;
      let lim = 1;
      if (act === 'linear') { up.hs.concat(dn.hs).forEach(v => { lim = Math.max(lim, Math.abs(v)); }); ymax = lim * 1.05; }
      const ya = fs * 1.5, yb = split - fs * 0.6, Y = v => (ya + yb) / 2 - clamp(v / ymax, -1, 1) * (yb - ya) / 2;
      text(A, th, 'Hidden state h_t in the two runs', fs * 0.4, fs * 0.7, th.ink, 'left', 0.66, 700);
      text(A, th, 'x₁ = +1', A.w - fs * 5.6, fs * 0.7, th.a, 'left', 0.6, 700);
      text(A, th, 'x₁ = −1', A.w - fs * 2.8, fs * 0.7, th.b, 'left', 0.6, 700);
      line(c, x0, Y(0), x1, Y(0), rgba(th.ink2, 0.6), 1);
      [lim, -lim].forEach(v => { line(c, x0, Y(v), x1, Y(v), rgba(th.ink2, 0.2), 1); text(A, th, sci(+v.toPrecision(2)), x0 - fs * 0.35, Y(v), th.ink2, 'right', 0.54, 500); });
      text(A, th, '0', x0 - fs * 0.35, Y(0), th.ink2, 'right', 0.54, 500);
      [[dn.hs, th.b], [up.hs, th.a]].forEach(([hs, color]) => {
        c.strokeStyle = color; c.lineWidth = 2; c.beginPath();
        hs.forEach((v, k) => { if (k) c.lineTo(X(k), Y(v)); else c.moveTo(X(k), Y(v)); });
        c.stroke();
        c.fillStyle = color;
        hs.forEach((v, k) => { c.beginPath(); c.arc(X(k), Y(v), T > 25 ? 1.8 : 2.6, 0, 2 * Math.PI); c.fill(); });
      });
      line(c, 0, split, A.w, split, th.line, 1);
      // bottom: sensitivity on a log axis, bars drawn from the line "1"
      const lo = -12, hi = 6, yc = split + fs * 1.5, yd = A.h - fs * 1.15, L = e => yd - (clamp(e, lo, hi) - lo) / (hi - lo) * (yd - yc);
      text(A, th, 'Influence of the first input, |∂h_t / ∂x₁| (log scale)', fs * 0.4, split + fs * 0.7, th.ink, 'left', 0.66, 700);
      for (let e = lo; e <= hi; e += 6) {
        line(c, x0, L(e), x1, L(e), e === 0 ? rgba(th.ink2, 0.8) : rgba(th.ink2, 0.2), 1);
        text(A, th, e === 0 ? '1' : '1e' + String(e).replace('-', '−'), x0 - fs * 0.35, L(e), th.ink2, 'right', 0.54, 500);
      }
      const bwid = Math.max(2, (x1 - x0) / Math.max(T - 1, 4) * 0.6);
      up.sens.forEach((v, k) => {
        const e = v > 0 ? Math.log10(v) : -Infinity, yy = L(e), top = Math.min(yy, L(0)), hh = Math.max(1.5, Math.abs(yy - L(0)));
        c.fillStyle = k === T - 1 ? th.a : rgba(th.a, 0.55);
        c.fillRect(X(k) - bwid / 2, top, bwid, hh);
        if (e < lo || e > hi) {             // off the scale: a small arrow head
          const upw = e > hi, y = upw ? yc - 1 : yd + 1, d = fs * 0.3 * (upw ? -1 : 1);
          c.fillStyle = th.warn; c.beginPath(); c.moveTo(X(k), y + d); c.lineTo(X(k) - fs * 0.22, y); c.lineTo(X(k) + fs * 0.22, y); c.closePath(); c.fill();
        }
      });
      const every = T <= 12 ? 1 : T <= 24 ? 2 : 5;
      for (let k = 0; k < T; k++) if (k === 0 || (k + 1) % every === 0) text(A, th, String(k + 1), X(k), A.h - fs * 0.5, th.ink2, 'center', 0.54, 500);
      text(A, th, 't', x1 + fs * 0.1, A.h - fs * 0.5, th.ink2, 'left', 0.56, 600);
    }
    function draw() { if (S.mode === 'parity') drawParity(); else drawMemory(); }
    cv.addEventListener('click', e => {
      if (S.mode !== 'parity' || !lay) return;
      const [x, y] = at(cv, e), k = Math.floor((x - lay.left) / lay.colW);
      if (k < 0 || k >= TB || Math.abs(y - lay.yX) > lay.rx * 1.6) return;
      S.bits[k] = 1 - S.bits[k];
      draw();
    });
    const ro = onWidth(el, draw);
    showMode(); draw();
    return { redraw: draw, onSlide: draw, play: run, destroy() { stop(); ro.disconnect(); } };
  };

  /* =====================================================================
     4. One LSTM cell
     ===================================================================== */
  W.c10lstm = function (el) {
    const ui = shell(el, 'lstm', 'Inside an LSTM cell',
      'Set the gates and the candidate value. The diagram shows what the next step would compute; Step commits it.');
    const cv = canvas('An LSTM cell: the cell state runs along the top; the forget, input and output gates control what is kept, written and shown');
    ui.vis.append(cv);
    const C0 = 0.9;
    const S = { c: C0, h: Math.tanh(C0), hist: [{ c: C0, h: Math.tanh(C0) }], G: { f: 1, i: 0, o: 1, g: 0.5 }, timer: null };
    const PRE = { keep: { f: 1, i: 0 }, write: { f: 0, i: 1 }, erase: { f: 0, i: 0 }, leak: { f: 0.8, i: 0 } };
    const seg = segmented(ui, 'Gate presets', [['keep', 'Keep'], ['write', 'Write'], ['erase', 'Erase'], ['leak', 'Leak']], 'keep', v => {
      Object.assign(S.G, PRE[v]); sl.f.set(S.G.f); sl.i.set(S.G.i); draw();
    });
    const sl = {};
    const gate = (key, label, min) => {
      sl[key] = slider(ui, key, label, { min, max: 1, step: 0.05, value: S.G[key], fmt: v => num(v, 2) }, v => { S.G[key] = v; if (key === 'f' || key === 'i') seg.set(null); draw(); });
    };
    gate('f', 'Forget gate f (1 = keep everything)', 0);
    gate('i', 'Input gate i (1 = write fully)', 0);
    gate('g', 'Candidate value g', -1);
    gate('o', 'Output gate o (1 = show fully)', 0);
    buttons(ui, [['Step', true, () => { stop(); commit(); draw(); }], ['Run 10 steps', false, run], ['Reset', false, () => { stop(); S.c = C0; S.h = Math.tanh(C0); S.hist = [{ c: S.c, h: S.h }]; draw(); }]]);
    const Mx = metrics(ui, ['Step t', 'Cell state c', 'Hidden state h']);
    const note = noteBox(ui);
    function stop() { if (S.timer) { clearInterval(S.timer); S.timer = null; } }
    function commit() {
      const r = C10.lstmGateStep(S.c, S.G);
      S.c = r.c; S.h = r.h; S.hist.push({ c: r.c, h: r.h });
      if (S.hist.length > 400) S.hist.splice(1, 1);
    }
    function run() {
      stop();
      if (reduced()) { for (let k = 0; k < 10; k++) commit(); draw(); return; }
      let k = 0;
      S.timer = setInterval(() => { commit(); k++; draw(); if (k >= 10 || !el.offsetParent) stop(); }, 140);
    }
    function draw() {
      const Gt = S.G, r = C10.lstmGateStep(S.c, Gt), n = S.hist.length - 1;
      Mx[0].b.textContent = String(n); Mx[1].b.textContent = num(S.c, 3); Mx[2].b.textContent = num(S.h, 3);
      note.innerHTML = `Next step: c<sub>t</sub> = f·c<sub>t−1</sub> + i·g = ${num(Gt.f, 2)}·${num(S.c, 2)} + ${num(Gt.i, 2)}·${num(Gt.g, 2)} = <b>${num(r.c, 3)}</b>; h<sub>t</sub> = o·tanh(c<sub>t</sub>) = ${num(Gt.o, 2)}·${num(r.squash, 3)} = <b>${num(r.h, 3)}</b>.`;
      const A = fit(cv, 1.62, 17.5);
      if (!A) return;
      const t = theme(), c = A.c, fs = A.fs, dh = Math.round(A.h * 0.66);
      // ----- the cell, in a 100 x 56 box -----
      const sx = A.w / 100, sy = dh / 56, X = u => u * sx, Y = v => v * sy, r0 = Math.min(3.1 * sx, 3.6 * sy);
      const node = (u, v, s) => {
        c.beginPath(); c.arc(X(u), Y(v), r0, 0, 2 * Math.PI);
        c.fillStyle = t.surface; c.fill(); c.strokeStyle = t.ink; c.lineWidth = 1.5; c.stroke();
        text(A, t, s, X(u), Y(v) + 0.5, t.ink, 'center', 0.8, 700);
      };
      const box = (u, v, name, val, cap, color) => {
        const bw = 12.5 * sx, bh = 8.5 * sy;
        rrect(c, X(u) - bw / 2, Y(v) - bh / 2, bw, bh, 4);
        c.fillStyle = rgba(color, 0.14); c.fill(); c.strokeStyle = color; c.lineWidth = 1.6; c.stroke();
        text(A, t, `${name} = ${num(val, 2)}`, X(u), Y(v), t.ink, 'center', 0.6, 700, 'middle', true);
        text(A, t, cap, X(u), Y(v) + bh / 2 + fs * 0.5, t.ink2, 'center', 0.52, 600);
      };
      const ry = r0 / sy, rxu = r0 / sx;
      // cell-state line
      c.strokeStyle = t.a; c.lineWidth = 3.2;
      c.beginPath(); c.moveTo(X(3), Y(12)); c.lineTo(X(94), Y(12)); c.stroke();
      arrow(c, X(92), Y(12), X(97.5), Y(12), t.a, 3.2, 9);
      text(A, t, `c(t−1) = ${num(S.c, 2)}`, X(3), Y(5.2), t.a, 'left', 0.64, 700, 'middle', true);
      text(A, t, `c(t) = ${num(r.c, 2)}`, X(97.5), Y(5.2), t.a, 'right', 0.64, 700, 'middle', true);
      text(A, t, `f·c = ${num(r.keep, 2)}`, X(32.5), Y(8), t.ink2, 'center', 0.56, 600, 'middle', true);
      // forget gate
      arrow(c, X(20), Y(35.7), X(20), Y(12 + ry), t.ink2, 1.4, 6);
      box(20, 40, 'f', Gt.f, 'forget', t.warn);
      // input gate and candidate
      line(c, X(38), Y(35.7), X(45 - rxu * 0.7), Y(27 + ry * 0.7), t.ink2, 1.4);
      line(c, X(52), Y(35.7), X(45 + rxu * 0.7), Y(27 + ry * 0.7), t.ink2, 1.4);
      arrow(c, X(45), Y(27 - ry), X(45), Y(12 + ry), t.ink2, 1.4, 6);
      text(A, t, `i·g = ${num(r.write, 2)}`, X(47), Y(19.6), t.ink2, 'left', 0.56, 600, 'middle', true);
      box(38, 40, 'i', Gt.i, 'input', t.good);
      box(52, 40, 'g', Gt.g, 'candidate', t.ink2);
      // output path
      line(c, X(80), Y(12), X(80), Y(20.5), t.ink2, 1.4);
      rrect(c, X(80) - 5.5 * sx, Y(20.5), 11 * sx, 7 * sy, 4);
      c.fillStyle = t.surface; c.fill(); c.strokeStyle = t.ink; c.lineWidth = 1.3; c.stroke();
      text(A, t, 'tanh', X(80), Y(24), t.ink, 'center', 0.56, 700);
      arrow(c, X(80), Y(27.5), X(80), Y(40 - ry), t.ink2, 1.4, 6);
      text(A, t, num(r.squash, 2), X(82), Y(32), t.ink2, 'left', 0.56, 600, 'middle', true);
      arrow(c, X(72.25), Y(40), X(80 - rxu), Y(40), t.ink2, 1.4, 6);
      box(66, 40, 'o', Gt.o, 'output', t.b);
      line(c, X(80), Y(40 + ry), X(80), Y(51), t.b, 2.4);
      arrow(c, X(80), Y(51), X(97.5), Y(51), t.b, 2.4, 8);
      text(A, t, `h(t) = ${num(r.h, 2)}`, X(97.5), Y(45.6), t.b, 'right', 0.64, 700, 'middle', true);
      node(20, 12, '×'); node(45, 12, '+'); node(45, 27, '×'); node(80, 40, '×');
      // ----- history -----
      line(c, 0, dh + 0.5, A.w, dh + 0.5, t.line, 1);
      const H = S.hist, shown = H.slice(-41), off = H.length - shown.length, span = Math.max(10, shown.length - 1);
      let ymax = 1;
      shown.forEach(p => { ymax = Math.max(ymax, Math.abs(p.c), Math.abs(p.h)); });
      const x0 = fs * 2.6, x1 = A.w - fs * 0.6, ya = dh + fs * 1.45, yb = A.h - fs * 1.05;
      const HX = k => x0 + (x1 - x0) * k / span, HY = v => (ya + yb) / 2 - v / ymax * (yb - ya) / 2;
      text(A, t, 'After each step:', fs * 0.4, dh + fs * 0.72, t.ink, 'left', 0.62, 700);
      text(A, t, 'cell state c', fs * 6.4, dh + fs * 0.72, t.a, 'left', 0.6, 700);
      text(A, t, 'hidden state h', fs * 11.3, dh + fs * 0.72, t.b, 'left', 0.6, 700);
      line(c, x0, HY(0), x1, HY(0), rgba(t.ink2, 0.6), 1);
      [ymax, -ymax].forEach(v => { line(c, x0, HY(v), x1, HY(v), rgba(t.ink2, 0.2), 1); text(A, t, trim(v, 1), x0 - fs * 0.35, HY(v), t.ink2, 'right', 0.54, 500); });
      text(A, t, '0', x0 - fs * 0.35, HY(0), t.ink2, 'right', 0.54, 500);
      [['h', t.b], ['c', t.a]].forEach(([key, color]) => {
        c.strokeStyle = color; c.lineWidth = 2; c.beginPath();
        shown.forEach((p, k) => { if (k) c.lineTo(HX(k), HY(p[key])); else c.moveTo(HX(k), HY(p[key])); });
        c.stroke();
        c.fillStyle = color;
        shown.forEach((p, k) => { c.beginPath(); c.arc(HX(k), HY(p[key]), 2.4, 0, 2 * Math.PI); c.fill(); });
      });
      const every = span <= 12 ? 2 : span <= 24 ? 4 : 10;
      for (let k = 0; k <= span; k += every) text(A, t, String(k + off), HX(k), A.h - fs * 0.45, t.ink2, 'center', 0.54, 500);
    }
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, destroy() { stop(); ro.disconnect(); } };
  };

  /* =====================================================================
     5. Message passing on an editable graph
     ===================================================================== */
  W.c10gnn = function (el) {
    const ui = shell(el, 'gnn', 'Message passing on a graph',
      'Drag a node to move it. Click one node, then another, to add or remove the edge between them.');
    const cv = canvas('A small graph. Each node shows its value and is colored by it', 'c10-drag');
    const cv2 = canvas('Line chart: the spread of the node values after each round');
    ui.vis.append(cv, cv2);
    const clone = o => JSON.parse(JSON.stringify(o));
    const S = {
      key: C10.GRAPHS[el.dataset.graph] ? el.dataset.graph : 'two',
      mode: el.dataset.mode === 'labels' ? 'labels' : 'features',
      agg: ['mean', 'sum', 'sym'].indexOf(el.dataset.agg) >= 0 ? el.dataset.agg : 'mean',
      self: el.dataset.self !== 'off', pos: [], edges: [], x: [], labels: {}, round: 0, hist: [], sel: -1, timer: null
    };
    let lay = null, drag = null;
    select(ui, 'g', 'Graph', Object.keys(C10.GRAPHS).map(k => [k, C10.GRAPHS[k].name]), S.key, v => { S.key = v; load(); });
    segmented(ui, 'What the nodes hold', [['features', 'Feature values'], ['labels', 'Two labeled nodes']], S.mode, v => { S.mode = v; resetValues(); });
    segmented(ui, 'Aggregation', [['mean', 'Mean'], ['sum', 'Sum'], ['sym', 'Symmetric']], S.agg, v => { S.agg = v; draw(); });
    checkbox(ui, 'self', 'Self-loops: a node also counts its own value', S.self, v => { S.self = v; draw(); });
    const sVal = slider(ui, 'v', 'Value of the selected node', { min: -1, max: 1, step: 0.05, value: 0, fmt: v => num(v, 2) }, v => {
      if (S.sel < 0) return;
      S.x[S.sel] = v;
      if (S.mode === 'labels') { if (Math.abs(v) < 0.5) delete S.labels[S.sel]; else S.labels[S.sel] = v > 0 ? 1 : -1; }
      S.hist = [C10.spread(S.x)]; S.round = 0;
      draw();
    });
    buttons(ui, [['Step', true, () => { stop(); advance(); draw(); }], ['Run 20 rounds', false, run], ['Reset values', false, resetValues]]);
    const Mx = metrics(ui, ['Round', 'Spread', 'Mean']);
    const note = noteBox(ui);
    function stop() { if (S.timer) { clearInterval(S.timer); S.timer = null; } }
    function load() {
      const Gp = C10.GRAPHS[S.key];
      S.pos = clone(Gp.pos); S.edges = clone(Gp.edges);
      resetValues();
    }
    function resetValues() {
      stop();
      const Gp = C10.GRAPHS[S.key], n = Gp.pos.length;
      if (S.mode === 'labels') { S.labels = clone(Gp.labels); S.x = new Array(n).fill(0); Object.keys(S.labels).forEach(i => { S.x[i] = S.labels[i]; }); }
      else { S.labels = {}; S.x = Gp.x.slice(); }
      S.round = 0; S.hist = [C10.spread(S.x)]; S.sel = -1;
      draw();
    }
    function advance() {
      const n = S.x.length;
      S.x = S.mode === 'labels' ? C10.labelStep(n, S.edges, S.x, S.agg, S.self, S.labels) : C10.gnnStep(n, S.edges, S.x, S.agg, S.self);
      S.round++; S.hist.push(C10.spread(S.x));
    }
    function run() {
      stop();
      if (reduced()) { for (let k = 0; k < 20; k++) advance(); draw(); return; }
      let k = 0;
      S.timer = setInterval(() => { advance(); k++; draw(); if (k >= 20 || !el.offsetParent) stop(); }, 170);
    }
    function describe() {
      const n = S.x.length, sp = C10.spread(S.x), mx = Math.max.apply(null, S.x.map(Math.abs));
      const how = { mean: 'the mean', sum: 'the sum', sym: 'the degree-normalized sum' }[S.agg];
      if (S.sel >= 0) return `<b>Node ${S.sel + 1} selected.</b> Click another node to add or remove the edge between them, or set its value with the slider${S.mode === 'labels' ? ' (beyond ±0.5 makes it a labeled node)' : ''}.`;
      if (S.mode === 'labels') {
        const pos = S.x.filter(v => v > 0.01).length, neg = S.x.filter(v => v < -0.01).length;
        return `<b>Label spreading.</b> The labeled nodes (double ring) are reset to ±1 after every round; the others take ${how} of their neighbors. Now ${pos} node(s) lean positive, ${neg} negative, ${n - pos - neg} undecided.`;
      }
      if (!S.round) return `Press <b>Step</b>: every node replaces its value by ${how} of its neighbors' values${S.self ? ' and its own' : ''}.`;
      if (!(mx < 50)) return `<b>Exploding.</b> Summing without normalization multiplies the values every round: the largest is now ${sci(mx)}. This is why graph layers normalize by the degree.`;
      if (S.agg === 'sym') {
        const d = C10.degrees(C10.adjacency(n, S.edges, S.self)), ratio = S.x.map((v, i) => (d[i] ? v / Math.sqrt(d[i]) : v));
        if (C10.spread(ratio) < 0.02 * Math.max(1e-9, Math.max.apply(null, ratio.map(Math.abs))) || mx < 0.005) return '<b>Over-smoothed.</b> Each value now depends only on the degree of its node (it is proportional to the square root of the degree, counting the self-loop), not on the features it started with.';
      } else if (sp < 0.02) return `<b>Over-smoothed.</b> Every node holds nearly the same value (${num(S.x[0], 2)}). The values no longer tell the nodes apart.`;
      return `Round ${S.round}: the spread across nodes went from ${num(S.hist[0], 2)} to <b>${sci(sp)}</b>. Neighbors are becoming alike.`;
    }
    function draw() {
      const n = S.x.length, sp = C10.spread(S.x);
      Mx[0].b.textContent = String(S.round); Mx[1].b.textContent = sci(sp); Mx[2].b.textContent = sci(S.x.reduce((a, b) => a + b, 0) / n);
      sVal.enable(S.sel >= 0);
      if (S.sel >= 0) sVal.set(clamp(S.x[S.sel], -1, 1));
      note.innerHTML = describe();
      const A = fit(cv, 1.7, 12.5);
      if (A) {
        const t = theme(), c = A.c, fs = A.fs, r = fs * 1.02, pad = r + fs * 0.35;
        const PX = p => pad + p[0] * (A.w - 2 * pad), PY = p => pad + p[1] * (A.h - 2 * pad);
        lay = { r, pad, w: A.w, h: A.h };
        S.edges.forEach(([u, v]) => line(c, PX(S.pos[u]), PY(S.pos[u]), PX(S.pos[v]), PY(S.pos[v]), t.ink2, 1.6));
        S.pos.forEach((p, i) => {
          const x = PX(p), y = PY(p), v = S.x[i], lab = S.labels[i] != null;
          c.beginPath(); c.arc(x, y, r, 0, 2 * Math.PI);
          c.fillStyle = diverge(t, v); c.fill();
          c.strokeStyle = i === S.sel ? t.warn : t.ink; c.lineWidth = i === S.sel ? 3 : 1.4; c.stroke();
          if (lab) { c.beginPath(); c.arc(x, y, r + 3.5, 0, 2 * Math.PI); c.strokeStyle = t.ink; c.lineWidth = 1.4; c.stroke(); }
          text(A, t, Math.abs(v) >= 100 ? sci(v) : num(v, 2), x, y + 0.5, Math.abs(v) > 0.55 ? t.surface : t.ink, 'center', 0.56, 700, 'middle', true);
          text(A, t, String(i + 1), x + r * 0.95, y - r * 0.95, t.ink2, 'left', 0.52, 700);
        });
      }
      const B = fit(cv2, 6, 4.6);
      if (B) {
        const t = theme(), c = B.c, fs = B.fs, H = S.hist, span = Math.max(20, H.length - 1);
        let ymax = 1e-9;
        H.forEach(v => { if (isFinite(v)) ymax = Math.max(ymax, v); });
        const x0 = fs * 3, x1 = B.w - fs * 0.6, ya = fs * 1.4, yb = B.h - fs * 1.05;
        const X = k => x0 + (x1 - x0) * k / span, Y = v => yb - clamp(v / ymax, 0, 1) * (yb - ya);
        text(B, t, 'Spread across nodes (largest value − smallest) after each round', fs * 0.4, fs * 0.7, t.ink, 'left', 0.62, 700);
        line(c, x0, yb, x1, yb, rgba(t.ink2, 0.7), 1);
        line(c, x0, ya, x1, ya, rgba(t.ink2, 0.2), 1);
        text(B, t, sci(ymax), x0 - fs * 0.35, ya, t.ink2, 'right', 0.54, 500);
        text(B, t, '0', x0 - fs * 0.35, yb, t.ink2, 'right', 0.54, 500);
        c.strokeStyle = t.a; c.lineWidth = 2; c.beginPath();
        H.forEach((v, k) => { if (k) c.lineTo(X(k), Y(v)); else c.moveTo(X(k), Y(v)); });
        c.stroke();
        c.fillStyle = t.a;
        if (H.length <= 60) H.forEach((v, k) => { c.beginPath(); c.arc(X(k), Y(v), 2.2, 0, 2 * Math.PI); c.fill(); });
        const every = span <= 20 ? 5 : span <= 60 ? 10 : Math.ceil(span / 60) * 20;
        for (let k = 0; k <= span; k += every) text(B, t, String(k), X(k), B.h - fs * 0.45, t.ink2, 'center', 0.54, 500);
      }
    }
    function hit(e) {
      if (!lay) return -1;
      const [x, y] = at(cv, e);
      let best = -1, bd = lay.r * 1.35;
      S.pos.forEach((p, i) => {
        const d = Math.hypot(x - (lay.pad + p[0] * (lay.w - 2 * lay.pad)), y - (lay.pad + p[1] * (lay.h - 2 * lay.pad)));
        if (d < bd) { bd = d; best = i; }
      });
      return best;
    }
    cv.addEventListener('pointerdown', e => {
      const i = hit(e), [x, y] = at(cv, e);
      drag = { i, x, y, moved: false };
      if (i >= 0) { e.preventDefault(); try { cv.setPointerCapture(e.pointerId); } catch (_) { /* ignore */ } }
    });
    cv.addEventListener('pointermove', e => {
      if (!drag || drag.i < 0 || !lay) return;
      const [x, y] = at(cv, e);
      if (!drag.moved && Math.hypot(x - drag.x, y - drag.y) < 5) return;
      drag.moved = true;
      S.pos[drag.i] = [clamp((x - lay.pad) / (lay.w - 2 * lay.pad), 0, 1), clamp((y - lay.pad) / (lay.h - 2 * lay.pad), 0, 1)];
      draw();
    });
    cv.addEventListener('pointerup', () => {
      if (!drag) return;
      const d = drag;
      drag = null;
      if (d.moved) return;
      if (d.i < 0 || d.i === S.sel) S.sel = -1;
      else if (S.sel < 0) S.sel = d.i;
      else { stop(); S.edges = C10.toggleEdge(S.edges, S.sel, d.i); S.sel = -1; }
      draw();
    });
    cv.addEventListener('pointercancel', () => { drag = null; });
    const ro = onWidth(el, draw);
    load();
    return { redraw: draw, onSlide: draw, play: run, destroy() { stop(); ro.disconnect(); } };
  };
})();
