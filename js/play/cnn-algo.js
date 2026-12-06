/* Convolution lab: the algorithms, with no DOM, so tools/check_playgrounds.py can test them in node against
   NumPy and SciPy. Images are plain arrays of rows (H × W); a multi-channel image is an array of channels (C × H × W).
   Convolution here is cross-correlation, as in deep learning libraries: the kernel is not flipped.
   The page (cnn.js) draws and explains from these same functions. */
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const A = factory(node ? require('./pgmath.js') : root.PGM);
  if (node) module.exports = A; else (root.PGA = root.PGA || {}).cnn = A;
})(typeof self !== 'undefined' ? self : this, function (M) {
  'use strict';
  const { rng, clamp } = M;
  const grid = (h, w, v) => Array.from({ length: h }, () => new Array(w).fill(v || 0));
  const shape = x => [x.length, x.length ? x[0].length : 0];
  const absMax = x => { let m = 0; for (const r of x) for (const v of r) { const a = Math.abs(v); if (a > m) m = a; } return m; };

  /* ---------- sizes ---------- */
  // output length of a convolution or pooling along one axis: ⌊(n + 2p − d(k − 1) − 1)/s⌋ + 1 (never below 0)
  const outSize = (n, k, s, p, d) => Math.max(0, Math.floor((n + 2 * p - (d || 1) * (k - 1) - 1) / (s || 1)) + 1);
  // padding on each side for a named mode: valid 0, same ⌊d(k − 1)/2⌋ (exact "same" size for stride 1, odd k), full d(k − 1)
  function padAmount(mode, k, d, custom) {
    d = d || 1;
    if (mode === 'same') return Math.floor(d * (k - 1) / 2);
    if (mode === 'full') return d * (k - 1);
    if (mode === 'custom') return Math.max(0, custom | 0);
    return 0;
  }
  // value of x at (r, c), zero outside (zero padding)
  const at = (x, r, c) => (r >= 0 && r < x.length && c >= 0 && c < x[0].length ? x[r][c] : 0);
  function pad2d(x, p) { const [h, w] = shape(x), o = grid(h + 2 * p, w + 2 * p); for (let r = 0; r < h; r++) for (let c = 0; c < w; c++) o[r + p][c + p] = x[r][c]; return o; }

  /* ---------- convolution (cross-correlation) ---------- */
  // o = { stride, pad, dilation, bias }: y[i][j] = b + Σ_a Σ_b K[a][b] · x[i·s + a·d − p][j·s + b·d − p]
  function opts(o) { o = o || {}; return { s: o.stride || 1, p: o.pad || 0, d: o.dilation || 1, b: o.bias || 0 }; }
  function conv2d(x, K, o) {
    const { s, p, d, b } = opts(o), [h, w] = shape(x), k = K.length, kw = K[0].length;
    const mh = outSize(h, k, s, p, d), mw = outSize(w, kw, s, p, d), y = grid(mh, mw);
    for (let i = 0; i < mh; i++) for (let j = 0; j < mw; j++) {
      let t = b;
      for (let a = 0; a < k; a++) { const r = i * s + a * d - p; if (r < 0 || r >= h) continue; const xr = x[r], Ka = K[a]; for (let c2 = 0; c2 < kw; c2++) { const c = j * s + c2 * d - p; if (c >= 0 && c < w) t += Ka[c2] * xr[c]; } }
      y[i][j] = t;
    }
    return y;
  }
  // the terms of one output's sum (what the Inspector lists), padded taps included with x = 0
  function convAt(x, K, o, i, j, ch) {
    const { s, p, d, b } = opts(o), [h, w] = shape(x), terms = [];
    let sum = 0;
    for (let a = 0; a < K.length; a++) for (let c2 = 0; c2 < K[0].length; c2++) {
      const r = i * s + a * d - p, c = j * s + c2 * d - p, pad = !(r >= 0 && r < h && c >= 0 && c < w), v = pad ? 0 : x[r][c], prod = K[a][c2] * v;
      terms.push({ a, b: c2, r, c, w: K[a][c2], x: v, prod, pad, ch: ch || 0 }); sum += prod;
    }
    return { terms, bias: b, dot: sum, total: sum + b };
  }
  // multi-channel: one kernel per input channel, the channel results summed, one bias
  function conv2dMulti(X, Ks, o) {
    const q = opts(o), parts = X.map((x, c) => conv2d(x, Ks[c], { stride: q.s, pad: q.p, dilation: q.d, bias: 0 }));
    const [mh, mw] = shape(parts[0]), y = grid(mh, mw, q.b);
    for (const pc of parts) for (let i = 0; i < mh; i++) for (let j = 0; j < mw; j++) y[i][j] += pc[i][j];
    return y;
  }
  function convAtMulti(X, Ks, o, i, j) {
    const q = opts(o), per = X.map((x, c) => convAt(x, Ks[c], { stride: q.s, pad: q.p, dilation: q.d, bias: 0 }, i, j, c));
    const dot = per.reduce((t, e) => t + e.dot, 0);
    return { terms: per.flatMap(e => e.terms), perChannel: per.map(e => e.dot), bias: q.b, dot, total: dot + q.b };
  }
  // named padding modes, as scipy.signal.correlate2d (valid / same / full) for stride 1, dilation 1
  const correlate = (x, K, mode) => conv2d(x, K, { pad: padAmount(mode, K.length, 1) });
  const relu2d = x => x.map(r => r.map(v => (v > 0 ? v : 0)));
  const map2d = (x, f) => x.map(r => r.map(f));

  /* ---------- pooling ---------- */
  // o = { size, stride, type: 'max' | 'avg' }; windows that do not fit are dropped (floor), as in most libraries
  function pool2d(x, o) {
    const k = o.size || 2, s = o.stride || k, [h, w] = shape(x), mh = outSize(h, k, s, 0, 1), mw = outSize(w, k, s, 0, 1), y = grid(mh, mw);
    for (let i = 0; i < mh; i++) for (let j = 0; j < mw; j++) y[i][j] = poolAt(x, o, i, j).value;
    return y;
  }
  function poolAt(x, o, i, j) {
    const k = o.size || 2, s = o.stride || k, cells = [];
    let best = -1, sum = 0;
    for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) {
      const r = i * s + a, c = j * s + b, v = x[r][c]; cells.push({ r, c, v }); sum += v;
      if (best < 0 || v > cells[best].v) best = cells.length - 1;
    }
    return { cells, win: o.type === 'avg' ? -1 : best, value: o.type === 'avg' ? sum / cells.length : cells[best].v, sum };
  }

  /* ---------- receptive fields ---------- */
  // layers: [{ k, s, p, d }] from the input up. r_l = r_{l−1} + d_l (k_l − 1) · Π_{i<l} s_i, r_0 = 1
  function rfSteps(layers) {
    let r = 1, jump = 1; const out = [];
    for (const L of layers) { const d = L.d || 1, prev = r, j0 = jump; r = r + d * (L.k - 1) * jump; jump *= L.s || 1; out.push({ prev, jump: j0, r, k: L.k, d, s: L.s || 1 }); }
    return out;
  }
  const rfSize = layers => (layers.length ? rfSteps(layers)[layers.length - 1].r : 1);
  // the input rows and columns (inclusive, may run into the padding) that one output pixel (i, j) of the top layer sees
  function rfBox(layers, i, j) {
    let r0 = i, r1 = i, c0 = j, c1 = j;
    for (let l = layers.length - 1; l >= 0; l--) {
      const { k, s = 1, p = 0, d = 1 } = layers[l], e = d * (k - 1);
      r0 = r0 * s - p; r1 = r1 * s - p + e; c0 = c0 * s - p; c1 = c1 * s - p + e;
    }
    return { r0, r1, c0, c1 };
  }

  /* ---------- kernels ---------- */
  const g5 = [1, 4, 6, 4, 1], G5 = g5.map(a => g5.map(b => a * b / 256));
  const KERNELS = {
    identity: { name: 'Identity', k: [[0, 0, 0], [0, 1, 0], [0, 0, 0]], what: 'copies the center pixel: the output equals the input' },
    box: { name: 'Box blur 3×3', k: grid(3, 3, 1 / 9), what: 'averages the nine pixels: a blur' },
    box5: { name: 'Box blur 5×5', k: grid(5, 5, 1 / 25), what: 'averages 25 pixels: a stronger blur' },
    gauss: { name: 'Gaussian blur 3×3', k: [[1, 2, 1], [2, 4, 2], [1, 2, 1]].map(r => r.map(v => v / 16)), what: 'a weighted average, heavier in the middle: a smooth blur' },
    gauss5: { name: 'Gaussian blur 5×5', k: G5, what: 'a wider weighted average (binomial weights)' },
    sharpen: { name: 'Sharpen', k: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]], what: 'the pixel plus its difference from its neighbors: edges get crisper' },
    sobelx: { name: 'Sobel x (vertical edges)', k: [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], what: 'right minus left: positive where the image gets brighter to the right' },
    sobely: { name: 'Sobel y (horizontal edges)', k: [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], what: 'below minus above: positive where the image gets brighter downward' },
    prewitt: { name: 'Prewitt x', k: [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], what: 'right minus left with equal weights: like Sobel x without the center emphasis' },
    laplace: { name: 'Laplacian', k: [[0, 1, 0], [1, -4, 1], [0, 1, 0]], what: 'the neighbors minus four times the center: responds to spots and thin lines, zero on flat areas and ramps' },
    emboss: { name: 'Emboss', k: [[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], what: 'a diagonal difference plus the pixel: looks like light from the top left' },
    outline: { name: 'Outline', k: [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], what: 'eight times the center minus its neighbors: every edge lights up' }
  };

  /* ---------- procedural images (28 × 28, values in [0, 1]) ---------- */
  const N = 28;
  const STROKES = {   // polylines in a unit box, x to the right and y down
    0: [ring(0.5, 0.5, 0.22, 0.34)],
    1: [[[0.36, 0.3], [0.52, 0.14], [0.5, 0.86]]],
    2: [[[0.27, 0.3], [0.37, 0.17], [0.55, 0.13], [0.7, 0.24], [0.68, 0.42], [0.26, 0.85], [0.77, 0.85]]],
    3: [[[0.28, 0.2], [0.5, 0.13], [0.69, 0.22], [0.67, 0.38], [0.47, 0.48], [0.7, 0.58], [0.71, 0.77], [0.5, 0.87], [0.27, 0.8]]],
    4: [[[0.62, 0.86], [0.62, 0.14], [0.22, 0.62], [0.8, 0.62]]],
    5: [[[0.72, 0.15], [0.34, 0.15], [0.31, 0.45], [0.55, 0.41], [0.71, 0.55], [0.69, 0.76], [0.5, 0.87], [0.27, 0.8]]],
    6: [[[0.66, 0.15], [0.43, 0.29], [0.31, 0.54], [0.32, 0.77], [0.5, 0.87], [0.68, 0.76], [0.67, 0.57], [0.5, 0.5], [0.32, 0.6]]],
    7: [[[0.25, 0.15], [0.76, 0.15], [0.43, 0.87]]],
    8: [ring(0.5, 0.31, 0.15, 0.16), ring(0.5, 0.66, 0.19, 0.2)],
    9: [ring(0.5, 0.35, 0.17, 0.18), [[0.67, 0.38], [0.6, 0.87]]],
    A: [[[0.2, 0.87], [0.5, 0.13], [0.8, 0.87]], [[0.33, 0.6], [0.67, 0.6]]],
    E: [[[0.72, 0.14], [0.3, 0.14], [0.3, 0.86], [0.72, 0.86]], [[0.3, 0.5], [0.62, 0.5]]],
    T: [[[0.25, 0.16], [0.75, 0.16]], [[0.5, 0.16], [0.5, 0.86]]],
    X: [[[0.22, 0.14], [0.78, 0.86]], [[0.78, 0.14], [0.22, 0.86]]],
    L: [[[0.32, 0.13], [0.32, 0.86], [0.74, 0.86]]],
    H: [[[0.27, 0.14], [0.27, 0.86]], [[0.73, 0.14], [0.73, 0.86]], [[0.27, 0.5], [0.73, 0.5]]]
  };
  function ring(cx, cy, rx, ry) { const o = []; for (let t = 0; t <= 28; t++) { const a = 2 * Math.PI * t / 28; o.push([cx + rx * Math.cos(a), cy + ry * Math.sin(a)]); } return o; }
  function segDist(px, py, a, b) { const vx = b[0] - a[0], vy = b[1] - a[1], L = vx * vx + vy * vy, t = L ? clamp(((px - a[0]) * vx + (py - a[1]) * vy) / L, 0, 1) : 0; return Math.hypot(px - a[0] - t * vx, py - a[1] - t * vy); }
  // strokes drawn with a slightly wobbly, slanted pen so each seed looks handwritten
  function drawStrokes(strokes, seed, width) {
    const R = rng(seed), slant = clamp(0.1 * R.normal(), -0.16, 0.16), rot = clamp(0.06 * R.normal(), -0.1, 0.1), sc = clamp(1 + 0.05 * R.normal(), 0.9, 1.05), dx = clamp(0.03 * R.normal(), -0.04, 0.04), dy = clamp(0.03 * R.normal(), -0.04, 0.04);
    const tr = ([x, y]) => { x -= 0.5; y -= 0.5; x += slant * -y; const xr = x * Math.cos(rot) - y * Math.sin(rot), yr = x * Math.sin(rot) + y * Math.cos(rot); return [(0.5 + sc * xr + dx + 0.012 * R.normal()) * N, (0.5 + sc * yr + dy + 0.012 * R.normal()) * N]; };
    const P = strokes.map(s => s.map(tr)), rad = width || 1.25, img = grid(N, N);
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
      let dm = 1e9; for (const s of P) for (let q = 0; q + 1 < s.length; q++) dm = Math.min(dm, segDist(c + 0.5, r + 0.5, s[q], s[q + 1]));
      img[r][c] = clamp(rad + 0.5 - dm, 0, 1);
    }
    return img;
  }
  const IMAGES = [
    ['d0', 'Digit 0'], ['d1', 'Digit 1'], ['d2', 'Digit 2'], ['d3', 'Digit 3'], ['d4', 'Digit 4'], ['d5', 'Digit 5'], ['d6', 'Digit 6'], ['d7', 'Digit 7'], ['d8', 'Digit 8'], ['d9', 'Digit 9'],
    ['lA', 'Letter A'], ['lE', 'Letter E'], ['lT', 'Letter T'], ['lX', 'Letter X'], ['lH', 'Letter H'],
    ['scene', 'Circle and square'], ['checker', 'Checkerboard'], ['gradient', 'Gradient'], ['noise', 'Random noise'], ['color', 'Color scene (3 channels)'], ['blank', 'Blank (paint your own)']
  ];
  // { ch: [channel images], name }: one channel, or three (red, green, blue) for the color scene
  function makeImage(name, seed) {
    seed = seed || 1;
    if (name[0] === 'd' || name[0] === 'l') return { ch: [drawStrokes(STROKES[name.slice(1)], seed * 7919 + name.charCodeAt(1))] };
    if (name === 'checker') return { ch: [Array.from({ length: N }, (_, r) => Array.from({ length: N }, (_, c) => ((r >> 2) + (c >> 2)) % 2))] };
    if (name === 'gradient') return { ch: [Array.from({ length: N }, (_, r) => Array.from({ length: N }, (_, c) => (c < 4 ? 0 : c > 23 ? 1 : (c - 4) / 19) * (r < 14 ? 1 : 0.5)))] };
    if (name === 'noise') { const R = rng(seed * 104729 + 3); return { ch: [Array.from({ length: N }, () => Array.from({ length: N }, () => R()))] }; }
    if (name === 'scene') {
      const im = grid(N, N, 0.08);
      for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
        const d = Math.hypot(r + 0.5 - 9.5, c + 0.5 - 9.5); if (d < 6) im[r][c] = clamp(6.5 - d, 0, 1) * 0.92 + (1 - clamp(6.5 - d, 0, 1)) * 0.08;
        if (r >= 14 && r < 24 && c >= 14 && c < 25) im[r][c] = 0.62;
      }
      return { ch: [im] };
    }
    if (name === 'color') {
      const Rc = grid(N, N, 0.05), Gc = grid(N, N, 0.05), Bc = grid(N, N, 0.1);
      for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
        const d = Math.hypot(r + 0.5 - 9, c + 0.5 - 9), a = clamp(6.5 - d, 0, 1);   // red disc
        Rc[r][c] = Math.max(Rc[r][c], 0.95 * a);
        if (r >= 13 && r < 24 && c >= 4 && c < 14) { Gc[r][c] = 0.85; Rc[r][c] = 0.15; }   // green square
        if (r >= 5 && r < 22 && c >= 16 && c < 26 && Math.abs(c - 21) <= (r - 5) * 0.3) { Bc[r][c] = 0.95; Gc[r][c] = 0.35; }   // blue triangle
        if (r >= 22 && r < 26 && c >= 15 && c < 26) { Rc[r][c] = 0.95; Gc[r][c] = 0.85; Bc[r][c] = 0.1; }   // yellow bar = red + green
      }
      return { ch: [Rc, Gc, Bc], color: true };
    }
    return { ch: [grid(N, N)] };
  }
  const gray = img => (img.ch.length === 1 ? img.ch[0] : img.ch[0].map((row, r) => row.map((v, c) => 0.299 * v + 0.587 * img.ch[1][r][c] + 0.114 * img.ch[2][r][c])));

  /* ---------- a small CNN with hand-set (untrained) weights ---------- */
  const neg = K => K.map(r => r.map(v => -v));
  const BANK1 = [
    { name: 'Edge: dark → light (left to right)', k: KERNELS.sobelx.k },
    { name: 'Edge: light → dark (left to right)', k: neg(KERNELS.sobelx.k) },
    { name: 'Edge: dark → light (top to bottom)', k: KERNELS.sobely.k },
    { name: 'Edge: light → dark (top to bottom)', k: neg(KERNELS.sobely.k) },
    { name: 'Bright spot or thin line', k: neg(KERNELS.laplace.k) },
    { name: 'Blur', k: KERNELS.gauss.k }
  ];
  // second layer: each map sums a 3×3 kernel over every first-layer channel (hand-set so each map means something)
  function bank2(nIn, seed) {
    const z = () => grid(3, 3), box = grid(3, 3, 1 / 9), R = rng(seed || 11), maps = [];
    const mk = (name, f, bias) => { const ks = []; for (let c = 0; c < nIn; c++) ks.push(f(c)); maps.push({ name, ks, bias }); };
    mk('All edges (any direction)', c => (c < 4 ? box.map(r => r.map(v => v * 1)) : z()), 0);
    mk('Horizontal strokes (top edge, then bottom edge)', c => (c === 2 ? [[1, 1, 1], [0, 0, 0], [0, 0, 0]].map(r => r.map(v => v / 3)) : c === 3 ? [[0, 0, 0], [0, 0, 0], [1, 1, 1]].map(r => r.map(v => v / 3)) : c < 2 ? box.map(r => r.map(v => -v)) : z()), -0.4);
    mk('Vertical strokes (left edge, then right edge)', c => (c === 0 ? [[1, 0, 0], [1, 0, 0], [1, 0, 0]].map(r => r.map(v => v / 3)) : c === 1 ? [[0, 0, 1], [0, 0, 1], [0, 0, 1]].map(r => r.map(v => v / 3)) : c >= 2 && c < 4 ? box.map(r => r.map(v => -v)) : z()), -0.4);
    mk('Random mix (seeded random weights)', () => Array.from({ length: 3 }, () => Array.from({ length: 3 }, () => 0.35 * R.normal())), 0);
    return maps;
  }
  // stages: input → conv1 → ReLU → pool → conv2 + ReLU → pool. cfg = { bank: 4 | 6, pad: 'valid' | 'same', pool: 'max' | 'avg', psize: 2 | 3 }
  function pipeline(x, cfg) {
    cfg = cfg || {};
    const nb = cfg.bank === 4 ? 4 : 6, p = cfg.pad === 'same' ? 1 : 0, ps = cfg.psize || 2, pool = { size: ps, stride: ps, type: cfg.pool === 'avg' ? 'avg' : 'max' };
    const b1 = BANK1.slice(0, nb), b2 = bank2(nb);
    const conv1 = b1.map(f => conv2d(x, f.k, { pad: p }));
    const relu1 = conv1.map(relu2d);
    const pool1 = relu1.map(m => pool2d(m, pool));
    const conv2 = b2.map(f => (pool1[0].length ? relu2d(conv2dMulti(pool1, f.ks, { pad: p, bias: f.bias })) : []));
    const pool2 = conv2.map(m => (m.length && m.length >= ps ? pool2d(m, pool) : []));
    const cv = { k: 3, s: 1, p, d: 1 }, pl = { k: ps, s: ps, p: 0, d: 1 }, id = { k: 1, s: 1, p: 0, d: 1 };
    return {
      cfg: { nb, p, ps, pool }, b1, b2,
      stages: [
        { key: 'in', name: 'Input', kind: 'input', maps: [x], layer: null },
        { key: 'conv1', name: 'Conv 1', kind: 'conv', maps: conv1, layer: cv, names: b1.map(f => f.name) },
        { key: 'relu1', name: 'ReLU', kind: 'relu', maps: relu1, layer: id, names: b1.map(f => f.name) },
        { key: 'pool1', name: (pool.type === 'max' ? 'Max' : 'Avg') + ' pool', kind: 'pool', maps: pool1, layer: pl, names: b1.map(f => f.name) },
        { key: 'conv2', name: 'Conv 2 + ReLU', kind: 'conv2', maps: conv2, layer: cv, names: b2.map(f => f.name) },
        { key: 'pool2', name: (pool.type === 'max' ? 'Max' : 'Avg') + ' pool', kind: 'pool', maps: pool2, layer: pl, names: b2.map(f => f.name) }
      ]
    };
  }
  // the layers from the input up to stage s (ReLU is a 1×1 identity layer: it leaves the receptive field alone)
  const layersTo = (P, s) => P.stages.slice(1, s + 1).map(t => t.layer);
  // which channels of each earlier stage feed channel ch of stage s (a conv layer reads every channel below it)
  function feeders(P, s, ch) {
    const out = []; let set = [ch];
    out[s] = set;
    for (let t = s; t > 0; t--) { const kind = P.stages[t].kind; set = kind === 'conv' || kind === 'conv2' ? P.stages[t - 1].maps.map((_, c) => c) : set; out[t - 1] = set; }
    return out;
  }
  // everything behind one pixel of the pipeline (what the Inspector shows)
  function pipelineAt(P, s, ch, i, j) {
    const st = P.stages[s], prev = s > 0 ? P.stages[s - 1] : null, v = st.maps[ch][i][j];
    const L = layersTo(P, s), rf = rfSteps(L.filter(l => l.k > 1)), box = rfBox(L, i, j);
    const base = { s, ch, i, j, value: v, rf, rfSize: rfSize(L), box };
    if (st.kind === 'input') return Object.assign(base, { kind: 'input' });
    if (st.kind === 'conv') { const e = convAt(prev.maps[0], P.b1[ch].k, { pad: P.cfg.p }, i, j); return Object.assign(base, { kind: 'conv', e }); }
    if (st.kind === 'relu') return Object.assign(base, { kind: 'relu', z: prev.maps[ch][i][j] });
    if (st.kind === 'pool') return Object.assign(base, { kind: 'pool', e: poolAt(prev.maps[ch], P.cfg.pool, i, j) });
    const f = P.b2[ch], e = convAtMulti(prev.maps, f.ks, { pad: P.cfg.p, bias: f.bias }, i, j);
    return Object.assign(base, { kind: 'conv2', e, pre: e.total });
  }

  /* ---------- learning a hidden kernel by gradient descent ---------- */
  // training images: zero-mean noise (pixels uniform in [−1, 1]) or zero-mean shapes; targets y = x ⋆ K_true (valid)
  function learnSet(o) {
    o = o || {};
    const n = o.n || 6, S = o.size || 14, R = rng(o.seed || 5), X = [];
    for (let t = 0; t < n; t++) {
      if (o.images === 'shapes') {
        const names = ['d0', 'd2', 'd3', 'd5', 'd7', 'lA', 'lE', 'lX', 'd4', 'd8'], im = makeImage(names[t % names.length], (o.seed || 5) + t).ch[0];
        const off = (N - S) >> 1; X.push(Array.from({ length: S }, (_, r) => Array.from({ length: S }, (_, c) => 2 * im[r + off][c + off] - 1)));
      } else X.push(Array.from({ length: S }, () => Array.from({ length: S }, () => 2 * R() - 1)));
    }
    return X;
  }
  function learnInit(o) {
    o = o || {};
    const T = o.target || KERNELS.sobelx.k, X = learnSet(o), R = rng((o.seed || 5) * 31 + 1);
    const Y = X.map(x => conv2d(x, T, { bias: o.tbias || 0 }));
    const W = Array.from({ length: 3 }, () => Array.from({ length: 3 }, () => 0.1 * R.normal()));
    return { X, Y, T, tb: o.tbias || 0, W, b: 0, vW: grid(3, 3), vb: 0, lr: o.lr == null ? 0.25 : o.lr, beta: o.beta || 0, useBias: o.useBias !== false, step: 0, hist: [], Ws: [W.map(r => r.slice())] };
  }
  // L = (1/2M) Σ_n Σ_ij (ŷ − y)²,  ∂L/∂w_ab = (1/M) Σ_n Σ_ij e_nij · x_n[i + a][j + b],  ∂L/∂b = (1/M) Σ e
  function lossGrad(X, Y, W, b) {
    let L = 0, M2 = 0; const gW = grid(3, 3); let gb = 0; const E = [];
    X.forEach((x, n) => {
      const yh = conv2d(x, W, { bias: b }), e = yh.map((r, i) => r.map((v, j) => v - Y[n][i][j])); E.push(e);
      for (let i = 0; i < e.length; i++) for (let j = 0; j < e[0].length; j++) {
        const ee = e[i][j]; L += ee * ee; gb += ee; M2++;
        for (let a = 0; a < 3; a++) for (let c = 0; c < 3; c++) gW[a][c] += ee * x[i + a][j + c];
      }
    });
    return { L: L / (2 * M2), gW: gW.map(r => r.map(v => v / M2)), gb: gb / M2, E, M: M2 };
  }
  // one step of gradient descent (with optional momentum β): v ← βv − η g, w ← w + v
  function learnStep(st) {
    const g = lossGrad(st.X, st.Y, st.W, st.b);
    if (!st.hist.length) st.hist.push(g.L);
    for (let a = 0; a < 3; a++) for (let c = 0; c < 3; c++) { st.vW[a][c] = st.beta * st.vW[a][c] - st.lr * g.gW[a][c]; st.W[a][c] += st.vW[a][c]; }
    if (st.useBias) { st.vb = st.beta * st.vb - st.lr * g.gb; st.b += st.vb; }
    st.step++; st.last = g;
    const L = lossGrad(st.X, st.Y, st.W, st.b).L; st.hist.push(L); st.Ws.push(st.W.map(r => r.slice()));
    return L;
  }
  // the terms of ∂L/∂w_ab (one per output position of every training image), largest first
  function gradTerms(X, E, a, b, M) {
    const t = [];
    X.forEach((x, n) => { const e = E[n]; for (let i = 0; i < e.length; i++) for (let j = 0; j < e[0].length; j++) t.push({ n, i, j, e: e[i][j], x: x[i + a][j + b], prod: e[i][j] * x[i + a][j + b] }); });
    const sum = t.reduce((s, q) => s + q.prod, 0);
    return { terms: t.sort((p, q) => Math.abs(q.prod) - Math.abs(p.prod)), sum, g: sum / M };
  }

  /* ---------- the explain modes: one output pixel, stage by stage ---------- */
  // X: the channels, Ks: one kernel per channel, o: { stride, pad, dilation, bias }, (i, j): the output pixel,
  // cfg: { relu, pool: 'none' | 'max' | 'avg' } (pooling 2×2 with stride 2, on the activated map).
  // groups split the sum: one per kernel row (one channel) or one per channel (several), each with the running sum after it.
  function explainPixel(X, Ks, o, i, j, cfg) {
    cfg = cfg || {};
    const e = convAtMulti(X, Ks, o, i, j), multi = X.length > 1, k = Ks[0].length, groups = [];
    let cum = 0;
    const add = (key, sel, extra) => { const s = e.terms.filter(sel).reduce((a, t) => a + t.prod, 0); cum += s; groups.push(Object.assign({ key, sum: s, cum }, extra)); };
    if (multi) X.forEach((_, c) => add('c' + c, t => t.ch === c, { ch: c }));
    else for (let a = 0; a < k; a++) add('r' + a, t => t.a === a, { a });
    const act = cfg.relu ? Math.max(0, e.total) : e.total;
    let pool = null;
    if (cfg.pool === 'max' || cfg.pool === 'avg') {
      const pre = conv2dMulti(X, Ks, o), m = cfg.relu ? relu2d(pre) : pre, [mh, mw] = shape(m), I = Math.floor(i / 2), J = Math.floor(j / 2);
      const ph = outSize(mh, 2, 2, 0, 1), pw = outSize(mw, 2, 2, 0, 1);
      if (I < ph && J < pw) {
        const q = poolAt(m, { size: 2, stride: 2, type: cfg.pool }, I, J);
        pool = { type: cfg.pool, I, J, ph, pw, cells: q.cells, win: q.win, value: q.value, sum: q.sum, isWin: q.win >= 0 && q.cells[q.win].r === i && q.cells[q.win].c === j };
      } else pool = { type: cfg.pool, dropped: true, ph, pw };
    }
    return { terms: e.terms, perChannel: e.perChannel, groups, dot: e.dot, bias: e.bias, total: e.total, act, pool, value: pool && !pool.dropped ? pool.value : act, multi, k };
  }
  // the evidence that adds up: the n largest products (by size), the rest in one bar, then the bias. The bars add up to the total.
  function waterfall(terms, bias, n) {
    const idx = terms.map((_, q) => q).sort((p, q) => Math.abs(terms[q].prod) - Math.abs(terms[p].prod) || p - q);
    const bars = idx.slice(0, n).map(q => ({ q, v: terms[q].prod })), rest = idx.slice(n);
    if (rest.length) bars.push({ rest: rest.length, v: rest.reduce((s, q) => s + terms[q].prod, 0) });
    bars.push({ bias: true, v: bias || 0 });
    let cum = 0;
    bars.forEach(b => { b.from = cum; cum += b.v; b.to = cum; });
    return { bars, total: cum };
  }
  // a k×k kernel set in the middle of an n×n grid of zeros (n ≥ k, both odd), so two kernels share one window size
  function embed(K, n) {
    const k = K.length, o = grid(n, n), off = (n - k) >> 1;
    K.forEach((r, a) => r.forEach((v, b) => (o[a + off][b + off] = v)));
    return o;
  }
  const matchSize = (KA, KB) => { const n = Math.max(KA.length, KB.length); return [embed(KA, n), embed(KB, n)]; };
  // where two maps of one shape "fire": above frac × their own largest value. 3 both, 1 A only, 2 B only, 0 neither
  function fireMap(yA, yB, frac) {
    frac = frac == null ? 0.5 : frac;
    const mx = y => { let m = 0; for (const r of y) for (const v of r) if (v > m) m = v; return m; };
    const tA = frac * mx(yA), tB = frac * mx(yB), cnt = [0, 0, 0, 0];
    const cls = yA.map((r, i) => r.map((v, j) => { const c = (tA > 0 && v > tA ? 1 : 0) + (tB > 0 && yB[i][j] > tB ? 2 : 0); cnt[c]++; return c; }));
    return { cls, tA, tB, none: cnt[0], onlyA: cnt[1], onlyB: cnt[2], both: cnt[3] };
  }

  /* ---------- guess first: which map does this kernel make? ---------- */
  const FAMILIES = [
    { key: 'blur', what: 'Blur: an average of the nearby pixels', ks: ['box', 'gauss', 'box5', 'gauss5'] },
    { key: 'vedge', what: 'Vertical edges: changes from left to right', ks: ['sobelx', 'prewitt'] },
    { key: 'hedge', what: 'Horizontal edges: changes from top to bottom', ks: ['sobely'] },
    { key: 'spot', what: 'Spots, thin lines and outlines in every direction', ks: ['laplace', 'outline'] },
    { key: 'sharp', what: 'Sharpening: the picture with crisper edges', ks: ['sharpen'] },
    { key: 'emboss', what: 'Diagonal relief, as if lit from the top left', ks: ['emboss'] }
  ];
  const normMap = y => { const m = absMax(y) || 1; return y.map(r => r.map(v => v / m)); };
  // a seeded round: three kernels from three different families, their "same" maps on x, and which option is right.
  // Families are redrawn when two maps look alike (largest difference of the scaled maps below 0.05).
  function guessRound(x, seed) {
    const R = rng((seed || 1) * 7919 + 17), flat = absMax(x) === 0;
    const shuffle = a => { for (let q = a.length - 1; q > 0; q--) { const r = Math.floor(R() * (q + 1)); [a[q], a[r]] = [a[r], a[q]]; } return a; };
    let best = null;
    for (let tries = 0; tries < 30; tries++) {
      const fam = shuffle(FAMILIES.map((_, q) => q)).slice(0, 3);
      const opts = fam.map(f => { const ks = FAMILIES[f].ks, key = ks[Math.floor(R() * ks.length)]; return { family: FAMILIES[f].key, what: FAMILIES[f].what, kernel: key, map: correlate(x, KERNELS[key].k, 'same') }; });
      const answerKernel = opts[0].kernel, order = shuffle([0, 1, 2]), options = order.map(q => opts[q]);
      let gap = Infinity;
      for (let p = 0; p < 3; p++) for (let q = p + 1; q < 3; q++) { const a = normMap(options[p].map), b = normMap(options[q].map); let d = 0; a.forEach((r, i) => r.forEach((v, j) => { d = Math.max(d, Math.abs(v - b[i][j])); })); gap = Math.min(gap, d); }
      best = { options, answer: options.findIndex(o => o.kernel === answerKernel), gap, flat };
      if (flat || gap >= 0.05) break;
    }
    return best;
  }

  /* ---------- your image: an S×S RGBA picture (drawn by the browser, S a multiple of n) to n×n ---------- */
  // each output pixel is the mean of its (S/n)×(S/n) block, alpha composited over black, values in [0, 1].
  // The picture stays in color when its channels differ (mean of max − min above o.chroma, default 0.08); else gray.
  function fromRGBA(data, S, n, o) {
    o = o || {};
    const b = S / n, Rc = grid(n, n), Gc = grid(n, n), Bc = grid(n, n);
    let chroma = 0;
    for (let r = 0; r < S; r++) for (let c = 0; c < S; c++) {
      const k = 4 * (r * S + c), al = data[k + 3] / 255, rr = data[k] * al / 255, gg = data[k + 1] * al / 255, bb = data[k + 2] * al / 255, i = Math.floor(r / b), j = Math.floor(c / b);
      Rc[i][j] += rr; Gc[i][j] += gg; Bc[i][j] += bb;
      chroma += Math.max(rr, gg, bb) - Math.min(rr, gg, bb);
    }
    const A2 = b * b;
    [Rc, Gc, Bc].forEach(m => m.forEach(r => r.forEach((_, j) => (r[j] /= A2))));
    chroma /= S * S;
    const color = chroma > (o.chroma == null ? 0.08 : o.chroma);
    return color ? { ch: [Rc, Gc, Bc], color: true, chroma } : { ch: [Rc.map((r, i) => r.map((v, j) => 0.299 * v + 0.587 * Gc[i][j] + 0.114 * Bc[i][j]))], color: false, chroma };
  }
  const invert = img => ({ ch: img.ch.map(m => m.map(r => r.map(v => 1 - v))), color: img.color });

  return { outSize, padAmount, pad2d, at, conv2d, convAt, conv2dMulti, convAtMulti, correlate, relu2d, map2d, pool2d, poolAt, rfSteps, rfSize, rfBox, KERNELS, IMAGES, STROKES, makeImage, gray, BANK1, bank2, pipeline, layersTo, feeders, pipelineAt, learnSet, learnInit, lossGrad, learnStep, gradTerms, absMax, grid, N,
    explainPixel, waterfall, embed, matchSize, fireMap, FAMILIES, guessRound, fromRGBA, invert };
});
