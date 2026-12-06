/* Neural network lab: the algorithms, with no DOM, so tools/check_playgrounds.py can test them in node
   against NumPy (forward pass, gradients by finite differences, PyTorch's optimizer formulas).

   A network is a stack of fully connected layers: a⁰ = the input features, z^l = W^l a^(l-1) + b^l,
   a^l = f(z^l) for the hidden layers and one output unit: σ(z^L) with binary cross-entropy (classification)
   or z^L itself with ½(ŷ − y)² (regression). Both give δ^L = ∂L/∂z^L = ŷ − y.
   Weights are nested arrays W[l][j][i] (layer l = 1..L, unit j of layer l, unit i of layer l − 1);
   W[0] and b[0] are unused so that the index matches the math.
   The page (neural.js) draws and explains from these same objects: neuronTerms, edgeInfo, phases, and for the
   explain modes anatomy (the forward pass and the output sum split into parts) and sgdOne (one step on one example). */
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const A = factory(node ? require('./pgmath.js') : root.PGM);
  if (node) module.exports = A; else (root.PGA = root.PGA || {}).neural = A;
})(typeof self !== 'undefined' ? self : this, function (M) {
  'use strict';
  const { rng, sigmoid } = M;

  /* ---------- input features ---------- */
  const FEATURES = [
    { key: 'x1', label: 'x₁', tex: 'x_1', f: x => x[0] },
    { key: 'x2', label: 'x₂', tex: 'x_2', f: x => x[1] },
    { key: 'x1sq', label: 'x₁²', tex: 'x_1^2', f: x => x[0] * x[0] },
    { key: 'x2sq', label: 'x₂²', tex: 'x_2^2', f: x => x[1] * x[1] },
    { key: 'x1x2', label: 'x₁x₂', tex: 'x_1x_2', f: x => x[0] * x[1] },
    { key: 'sin1', label: 'sin x₁', tex: '\\sin(\\pi x_1)', f: x => Math.sin(Math.PI * x[0]) },
    { key: 'sin2', label: 'sin x₂', tex: '\\sin(\\pi x_2)', f: x => Math.sin(Math.PI * x[1]) }
  ];
  const FEAT = Object.fromEntries(FEATURES.map(f => [f.key, f]));
  const features = (x, keys) => keys.map(k => FEAT[k].f(x));

  /* ---------- activations: f(z) and f'(z) ---------- */
  const LEAK = 0.01;   // PyTorch's default negative slope
  const ACTS = {
    relu: { name: 'ReLU', f: z => (z > 0 ? z : 0), df: z => (z > 0 ? 1 : 0), tex: '\\max(0,z)', dtex: '\\mathbb 1[z>0]' },
    leaky: { name: 'Leaky ReLU', f: z => (z > 0 ? z : LEAK * z), df: z => (z > 0 ? 1 : LEAK), tex: '\\max(0.01z,\\,z)', dtex: '1\\text{ if }z>0\\text{ else }0.01' },
    tanh: { name: 'tanh', f: z => Math.tanh(z), df: z => { const t = Math.tanh(z); return 1 - t * t; }, tex: '\\tanh z', dtex: '1-\\tanh^2 z' },
    sigmoid: { name: 'Sigmoid', f: z => sigmoid(z), df: z => { const s = sigmoid(z); return s * (1 - s); }, tex: '\\sigma(z)=\\frac{1}{1+e^{-z}}', dtex: '\\sigma(z)\\,(1-\\sigma(z))' },
    linear: { name: 'Linear', f: z => z, df: () => 1, tex: 'z', dtex: '1' }
  };

  /* ---------- initialization: weights ~ N(0, std²), biases 0 ---------- */
  const INITS = {
    xavier: { name: 'Xavier / Glorot', std: (fi, fo) => Math.sqrt(2 / (fi + fo)), tex: '\\sigma^2=\\frac{2}{n_\\text{in}+n_\\text{out}}' },
    he: { name: 'He (Kaiming)', std: fi => Math.sqrt(2 / fi), tex: '\\sigma^2=\\frac{2}{n_\\text{in}}' },
    small: { name: 'Small random', std: () => 0.01, tex: '\\sigma=0.01' },
    zeros: { name: 'Zeros', std: () => 0, tex: 'w=0' },
    large: { name: 'Large random', std: () => 1.5, tex: '\\sigma=1.5' }
  };
  function initWeights(fi, fo, kind, r) {
    const s = INITS[kind].std(fi, fo), W = [];
    for (let j = 0; j < fo; j++) { const row = []; for (let i = 0; i < fi; i++) row.push(s ? s * r.normal() : 0); W.push(row); }
    return W;
  }

  /* ---------- regression targets on the plane (values roughly in [-1, 1]) ---------- */
  const REG = {
    bump: { name: 'Bump', f: x => 2 * Math.exp(-3 * (x[0] * x[0] + x[1] * x[1])) - 1 },
    saddle: { name: 'Saddle', f: x => 1.6 * x[0] * x[1] },
    wave: { name: 'Wave', f: x => Math.sin(2.5 * x[0]) * Math.cos(2 * x[1]) },
    ring: { name: 'Ripple', f: x => Math.cos(5 * Math.hypot(x[0], x[1])) },
    plane: { name: 'Tilted plane', f: x => 0.7 * x[0] - 0.4 * x[1] }
  };
  const CLS_DATA = { circles: 'Circles', xor: 'XOR', spiral: 'Spirals', moons: 'Two moons', blobs: 'Two blobs', stripes: 'Stripes', overlap: 'Overlapping', linear: 'Linear with noise' };

  // { X, y, isTest } for a task ('cls' or 'reg') and a dataset name
  function makeData(o) {
    const n = o.n || 200, noise = o.noise == null ? 0.15 : o.noise, seed = o.seed || 1;
    let X, y;
    if (o.task === 'reg') {
      const r = rng(seed * 17 + 5), f = (REG[o.data] || REG.bump).f; X = []; y = [];
      for (let i = 0; i < n; i++) { const x = [1.96 * r() - 0.98, 1.96 * r() - 0.98]; X.push(x); y.push(f(x) + 0.5 * noise * r.normal()); }
    } else { const D = M.data2d(CLS_DATA[o.data] ? o.data : 'circles', { n, noise, seed }); X = D.X; y = D.y; }
    return { X, y, isTest: splitTest(X.length, seed, o.testFrac == null ? 0.3 : o.testFrac) };
  }
  // which of n points are held out for testing (the same draw for made-up data and for a table)
  function splitTest(n, seed, frac) {
    const rs = rng((seed || 1) * 31 + 7), isTest = [];
    for (let i = 0; i < n; i++) isTest.push(rs() < frac);
    if (n && isTest.every(t => t)) isTest[0] = false;
    return isTest;
  }

  /* ---------- the network ---------- */
  // sizes = [n_in, h_1, …, h_k, 1]
  function createNet(o) {
    const sizes = [o.nIn].concat(o.hidden || [], [1]), r = rng((o.seed || 1) * 7919 + 13), W = [null], b = [null];
    for (let l = 1; l < sizes.length; l++) { W.push(initWeights(sizes[l - 1], sizes[l], o.init || 'xavier', r)); b.push(new Array(sizes[l]).fill(0)); }
    return { sizes, W, b, act: o.act || 'tanh', task: o.task || 'cls', init: o.init || 'xavier' };
  }
  const L_ = net => net.sizes.length - 1;
  const outF = (net, z) => (net.task === 'reg' ? z : sigmoid(z));
  // forward pass for one input vector a0. masks[l][j] (hidden layers only) are inverted-dropout multipliers
  // (0 or 1/(1 − p)); without masks this is the evaluation pass.
  function forward(net, a0, masks) {
    const L = L_(net), f = ACTS[net.act].f, a = [a0], z = [null];
    for (let l = 1; l <= L; l++) {
      const Wl = net.W[l], bl = net.b[l], prev = a[l - 1], zl = new Array(Wl.length), al = new Array(Wl.length);
      for (let j = 0; j < Wl.length; j++) {
        let s = bl[j]; const row = Wl[j]; for (let i = 0; i < row.length; i++) s += row[i] * prev[i];
        zl[j] = s;
        if (l === L) al[j] = outF(net, s);
        else al[j] = masks && masks[l] ? f(s) * masks[l][j] : f(s);
      }
      z.push(zl); a.push(al);
    }
    return { a, z, masks: masks || null };
  }
  const predict = (net, a0) => forward(net, a0).a[L_(net)][0];
  // the loss of one example from its output pre-activation z (stable form for cross-entropy)
  function lossZ(net, z, y) {
    if (net.task === 'reg') { const d = z - y; return 0.5 * d * d; }
    return Math.log1p(Math.exp(-Math.abs(z))) + Math.max(0, z) - y * z;
  }
  // δ^l = ∂L/∂z^l for every layer of one example, from a forward cache
  function backward(net, c, y) {
    const L = L_(net), df = ACTS[net.act].df, d = new Array(L + 1).fill(null);
    d[L] = [c.a[L][0] - y];
    for (let l = L - 1; l >= 1; l--) {
      const Wn = net.W[l + 1], dn = d[l + 1], dl = new Array(net.sizes[l]);
      for (let j = 0; j < dl.length; j++) {
        let s = 0; for (let k = 0; k < dn.length; k++) s += Wn[k][j] * dn[k];
        const m = c.masks && c.masks[l] ? c.masks[l][j] : 1;
        dl[j] = s * m * df(c.z[l][j]);
      }
      d[l] = dl;
    }
    return d;
  }
  const l2Sum = net => { let s = 0; for (let l = 1; l < net.W.length; l++) for (const row of net.W[l]) for (const w of row) s += w * w; return s; };
  // data loss (mean over the examples, no penalty, no dropout)
  function dataLoss(net, F, Y) {
    if (!F.length) return NaN;
    let s = 0; for (let n = 0; n < F.length; n++) s += lossZ(net, forward(net, F[n]).z[L_(net)][0], Y[n]);
    return s / F.length;
  }
  // the objective that training minimizes on a batch (dropout off): mean loss + (λ/2) Σ w² (weights only)
  const objective = (net, F, Y, l2) => dataLoss(net, F, Y) + 0.5 * (l2 || 0) * l2Sum(net);
  function accuracy(net, F, Y) {
    if (!F.length) return NaN;
    let ok = 0; for (let n = 0; n < F.length; n++) ok += ((predict(net, F[n]) > 0.5 ? 1 : 0) === Y[n]) ? 1 : 0;
    return ok / F.length;
  }
  // coefficient of determination R² (regression)
  function r2(net, F, Y) {
    if (!F.length) return NaN;
    const m = Y.reduce((s, v) => s + v, 0) / Y.length; let ss = 0, st = 0;
    for (let n = 0; n < F.length; n++) { const d = predict(net, F[n]) - Y[n]; ss += d * d; st += (Y[n] - m) * (Y[n] - m); }
    return st > 0 ? 1 - ss / st : NaN;
  }
  const zerosLike = net => net.W.map(Wl => (Wl ? Wl.map(r => r.map(() => 0)) : null));
  const zerosLikeB = net => net.b.map(bl => (bl ? bl.map(() => 0) : null));
  // inverted dropout masks for one example: keep with probability 1 − p, scale kept units by 1/(1 − p)
  function dropMasks(net, p, r) {
    if (!(p > 0)) return null;
    const L = L_(net), m = [null];
    for (let l = 1; l < L; l++) m.push(net.W[l].map(() => (r() < p ? 0 : 1 / (1 - p))));
    return m;
  }
  // batch gradient: gData = mean over the batch of δ_j a_i (bias: mean δ_j); g = gData + λ W.
  // Also the statistics the page shows: per-unit mean |δ| and per-layer mean |∂L/∂W| (data part).
  function batchGrad(net, F, Y, o) {
    o = o || {};
    const L = L_(net), gW = zerosLike(net), gb = zerosLikeB(net), dAbs = zerosLikeB(net), n = F.length;
    let loss = 0;
    for (let e = 0; e < n; e++) {
      const masks = o.drop > 0 ? dropMasks(net, o.drop, o.rng) : null;
      const c = forward(net, F[e], masks), d = backward(net, c, Y[e]);
      loss += lossZ(net, c.z[L][0], Y[e]);
      for (let l = 1; l <= L; l++) {
        const al = c.a[l - 1], dl = d[l];
        for (let j = 0; j < dl.length; j++) { const dj = dl[j]; gb[l][j] += dj / n; dAbs[l][j] += Math.abs(dj) / n; const row = gW[l][j]; for (let i = 0; i < al.length; i++) row[i] += dj * al[i] / n; }
      }
    }
    const lam = o.l2 || 0, g = gW.map((Gl, l) => (Gl ? Gl.map((r, j) => r.map((v, i) => v + lam * net.W[l][j][i])) : null));
    const layerAbs = gW.map(Gl => { if (!Gl) return null; let s = 0, k = 0; for (const r of Gl) for (const v of r) { s += Math.abs(v); k++; } return s / k; });
    return { gData: gW, g, gb, deltaAbs: dAbs, layerAbs, loss: loss / n, l2: lam };
  }

  /* ---------- optimizers (PyTorch's formulas; L2 enters the gradient like weight_decay) ---------- */
  // SGD:       w ← w − η g
  // momentum:  u ← μ u + g ;  w ← w − η u                      (μ = 0.9, dampening 0)
  // Adam:      m ← β₁m + (1−β₁)g ; v ← β₂v + (1−β₂)g² ; m̂ = m/(1−β₁ᵗ) ; v̂ = v/(1−β₂ᵗ) ; w ← w − η m̂/(√v̂ + ε)
  const OPT_DEF = { mu: 0.9, b1: 0.9, b2: 0.999, eps: 1e-8 };
  const OPTS = { sgd: 'SGD', momentum: 'Momentum', adam: 'Adam' };
  function optInit(net, kind) {
    return { kind: kind || 'sgd', t: 0, mW: zerosLike(net), vW: zerosLike(net), mb: zerosLikeB(net), vb: zerosLikeB(net), dW: zerosLike(net), db: zerosLikeB(net), lr: 0 };
  }
  // one update of a single parameter; returns [new m, new v, applied change]
  function optScalar(kind, w, g, m, v, t, lr, h) {
    if (kind === 'momentum') { const u = h.mu * m + g; return [u, 0, -lr * u]; }
    if (kind === 'adam') {
      const m2 = h.b1 * m + (1 - h.b1) * g, v2 = h.b2 * v + (1 - h.b2) * g * g;
      const mh = m2 / (1 - Math.pow(h.b1, t)), vh = v2 / (1 - Math.pow(h.b2, t));
      return [m2, v2, -lr * mh / (Math.sqrt(vh) + h.eps)];
    }
    return [0, 0, -lr * g];
  }
  function optStep(net, S, g, gb, lr, hyper) {
    const h = Object.assign({}, OPT_DEF, hyper || {});
    S.t++; S.lr = lr; S.h = h;
    for (let l = 1; l < net.W.length; l++) {
      for (let j = 0; j < net.W[l].length; j++) {
        for (let i = 0; i < net.W[l][j].length; i++) {
          const r = optScalar(S.kind, net.W[l][j][i], g[l][j][i], S.mW[l][j][i], S.vW[l][j][i], S.t, lr, h);
          S.mW[l][j][i] = r[0]; S.vW[l][j][i] = r[1]; S.dW[l][j][i] = r[2]; net.W[l][j][i] += r[2];
        }
        const r = optScalar(S.kind, net.b[l][j], gb[l][j], S.mb[l][j], S.vb[l][j], S.t, lr, h);
        S.mb[l][j] = r[0]; S.vb[l][j] = r[1]; S.db[l][j] = r[2]; net.b[l][j] += r[2];
      }
    }
  }

  /* ---------- the trainer: data, network, optimizer, minibatches, history ---------- */
  // cfg: { X, y, isTest, task, feats, hidden, act, init, seed, opt, lr, batch, l2, drop }
  function trainer(cfg) {
    const T = { cfg: Object.assign({}, cfg) };
    T.F = cfg.X.map(x => features(x, cfg.feats));
    T.train = cfg.X.map((_, i) => i).filter(i => !cfg.isTest[i]);
    T.test = cfg.X.map((_, i) => i).filter(i => cfg.isTest[i]);
    T.net = createNet({ nIn: cfg.feats.length, hidden: cfg.hidden, act: cfg.act, init: cfg.init, seed: cfg.seed, task: cfg.task });
    T.opt = optInit(T.net, cfg.opt);
    T.shuf = rng((cfg.seed || 1) * 104729 + 1); T.drng = rng((cfg.seed || 1) * 1299709 + 3);
    T.iter = 0; T.epoch = 0; T.pos = 0; T.order = T.shuf.shuffle(T.train.slice()); T.last = null; T.hist = []; T.diverged = false;
    const sub = idx => [idx.map(i => T.F[i]), idx.map(i => cfg.y[i])];
    T.losses = () => { const [Ft, Yt] = sub(T.train), [Fv, Yv] = sub(T.test); return { train: dataLoss(T.net, Ft, Yt), test: Fv.length ? dataLoss(T.net, Fv, Yv) : NaN }; };
    T.scores = () => { const f = cfg.task === 'reg' ? r2 : accuracy, [Ft, Yt] = sub(T.train), [Fv, Yv] = sub(T.test); return { train: f(T.net, Ft, Yt), test: Fv.length ? f(T.net, Fv, Yv) : NaN }; };
    T.record = () => { const s = T.losses(); T.hist.push({ epoch: T.epoch, iter: T.iter, train: s.train, test: s.test }); if (T.hist.length > 1200) T.hist = T.hist.filter((_, k) => k % 2 === 0 || k === T.hist.length - 1); };
    // settings that do not need a new network: lr, batch, l2, drop, opt (a new optimizer starts with empty state)
    T.set = o => { if (o.opt && o.opt !== T.cfg.opt) T.opt = optInit(T.net, o.opt); Object.assign(T.cfg, o); };
    T.batchSize = () => Math.max(1, Math.min(T.cfg.batch || 10, T.train.length));
    T.step = () => {
      if (!T.train.length) return false;
      const B = T.batchSize(), idx = [];
      for (let k = 0; k < B; k++) {
        if (T.pos >= T.order.length) { T.pos = 0; T.epoch++; T.order = T.shuf.shuffle(T.train.slice()); T.record(); }
        idx.push(T.order[T.pos++]);
      }
      const [Fb, Yb] = sub(idx);
      const G = batchGrad(T.net, Fb, Yb, { l2: T.cfg.l2, drop: T.cfg.drop, rng: T.drng });
      optStep(T.net, T.opt, G.g, G.gb, T.cfg.lr);
      G.idx = idx; G.iter = T.iter; T.last = G; T.iter++;
      if (T.pos >= T.order.length) { T.pos = 0; T.epoch++; T.order = T.shuf.shuffle(T.train.slice()); T.record(); }
      if (!isFinite(G.loss) || T.net.W.some(Wl => Wl && Wl.some(r => r.some(v => !isFinite(v))))) { T.diverged = true; return false; }
      return true;
    };
    T.record();
    return T;
  }

  /* ---------- what the Inspector shows (plain data, tested against NumPy) ---------- */
  // unit j of layer l for one example: the terms w_i a_i, the bias, z and a
  function neuronTerms(net, c, l, j) {
    const prev = c.a[l - 1], row = net.W[l][j];
    return { terms: row.map((w, i) => ({ i, w, a: prev[i], prod: w * prev[i] })), b: net.b[l][j], z: c.z[l][j], a: c.a[l][j] };
  }
  // one weight after the last training step: its gradient parts and the optimizer's numbers
  function edgeInfo(T, l, j, i) {
    const net = T.net, S = T.opt, G = T.last, w = net.W[l][j][i];
    if (!G || !S.t) return { w, ready: false };   // no step yet, or a new optimizer has not stepped yet
    const dw = S.dW[l][j][i], wBefore = w - dw, gData = G.gData[l][j][i], l2part = G.l2 * wBefore, g = gData + l2part, h = S.h || OPT_DEF;
    const o = { ready: true, w, wBefore, dw, gData, l2part, g, l2: G.l2, kind: S.kind, lr: S.lr, t: S.t };
    if (S.kind === 'momentum') { o.u = S.mW[l][j][i]; o.uPrev = (o.u - g) / h.mu; o.mu = h.mu; }
    if (S.kind === 'adam') {
      const m = S.mW[l][j][i], v = S.vW[l][j][i];
      Object.assign(o, { m, v, b1: h.b1, b2: h.b2, eps: h.eps, mPrev: (m - (1 - h.b1) * g) / h.b1, vPrev: (v - (1 - h.b2) * g * g) / h.b2, mhat: m / (1 - Math.pow(h.b1, S.t)), vhat: v / (1 - Math.pow(h.b2, S.t)) });
      o.step = S.lr * o.mhat / (Math.sqrt(o.vhat) + h.eps);
    } else o.step = -dw;
    return o;
  }
  // backpropagation for one example as a list of phases: input, forward per layer, output loss,
  // backward δ per layer (from the output down), and the weight gradients δ^l (a^(l-1))ᵀ
  function phases(net, a0, y) {
    const L = L_(net), c = forward(net, a0), d = backward(net, c, y), df = ACTS[net.act].df, out = [];
    out.push({ type: 'input', l: 0, a: c.a[0] });
    for (let l = 1; l <= L; l++) out.push({ type: 'fwd', l, z: c.z[l], a: c.a[l], aPrev: c.a[l - 1] });
    out.push({ type: 'loss', l: L, yhat: c.a[L][0], y, loss: lossZ(net, c.z[L][0], y), delta: d[L] });
    for (let l = L - 1; l >= 1; l--) {
      const back = c.z[l].map((_, j) => { let s = 0; for (let k = 0; k < d[l + 1].length; k++) s += net.W[l + 1][k][j] * d[l + 1][k]; return s; });
      out.push({ type: 'bwd', l, back, fp: c.z[l].map(df), delta: d[l], deltaNext: d[l + 1] });
    }
    const grads = [null]; for (let l = 1; l <= L; l++) grads.push(d[l].map(dj => c.a[l - 1].map(ai => dj * ai)));
    out.push({ type: 'grad', l: 1, grads, deltas: d, acts: c.a });
    return { list: out, cache: c, deltas: d };
  }
  // the forward pass at one input as the explain modes draw it: every unit's z and a, every connection's flow
  // w_ji a_i (what it adds to the sum z_j of the unit it feeds), and the output's sum split into its parts:
  // z^L = b + Σ_j w_j a_j over the last hidden layer (the features themselves when there is no hidden layer)
  function anatomy(net, a0) {
    const L = L_(net), c = forward(net, a0), flow = [null];
    for (let l = 1; l <= L; l++) flow.push(net.W[l].map(row => row.map((w, i) => w * c.a[l - 1][i])));
    const b = net.b[L][0], parts = flow[L][0].map((v, j) => ({ j, w: net.W[L][0][j], a: c.a[L - 1][j], c: v }));
    // each part's share of all the evidence |b| + Σ|w_j a_j| (the shares, bias included, add up to 1)
    const tot = parts.reduce((s, p) => s + Math.abs(p.c), Math.abs(b));
    parts.forEach(p => (p.share = tot > 0 ? Math.abs(p.c) / tot : 0));
    return { z: c.z, a: c.a, flow, out: { b, bShare: tot > 0 ? Math.abs(b) / tot : 0, parts, sum: parts.reduce((s, p) => s + p.c, b), z: c.z[L][0], yhat: c.a[L][0] } };
  }
  // one plain gradient descent step on a single example, on a copy of the network (the live one is untouched):
  // w ← w − η δ_j a_i, b ← b − η δ_j (no batch, no optimizer state, no penalty). Output and loss before and after.
  function sgdOne(net, a0, y, lr) {
    const L = L_(net), c = forward(net, a0), d = backward(net, c, y), net2 = { sizes: net.sizes.slice(), act: net.act, task: net.task, init: net.init, W: [null], b: [null] };
    let maxStep = 0;
    for (let l = 1; l <= L; l++) {
      net2.W.push(net.W[l].map((row, j) => row.map((w, i) => { const s = lr * d[l][j] * c.a[l - 1][i]; maxStep = Math.max(maxStep, Math.abs(s)); return w - s; })));
      net2.b.push(net.b[l].map((v, j) => { maxStep = Math.max(maxStep, Math.abs(lr * d[l][j])); return v - lr * d[l][j]; }));
    }
    const c2 = forward(net2, a0);
    return { net: net2, lr, maxStep, before: { z: c.z[L][0], yhat: c.a[L][0], loss: lossZ(net, c.z[L][0], y) }, after: { z: c2.z[L][0], yhat: c2.a[L][0], loss: lossZ(net2, c2.z[L][0], y) } };
  }
  // a fast evaluator for drawing (preallocated buffers, no garbage): run(x) fills acts[l][j] for every layer
  // (acts[0] = the features) and returns the output. Same numbers as forward(); checked in the tests.
  function compile(net, keys) {
    const L = L_(net), f = ACTS[net.act].f, fs = keys.map(k => FEAT[k].f), acts = net.sizes.map(n => new Float64Array(n));
    const run = x => {
      const a0 = acts[0]; for (let i = 0; i < fs.length; i++) a0[i] = fs[i](x);
      for (let l = 1; l <= L; l++) {
        const Wl = net.W[l], bl = net.b[l], prev = acts[l - 1], cur = acts[l];
        for (let j = 0; j < Wl.length; j++) { let s = bl[j]; const row = Wl[j]; for (let i = 0; i < row.length; i++) s += row[i] * prev[i]; cur[j] = l === L ? outF(net, s) : f(s); }
      }
      return acts[L][0];
    };
    return { run, acts };
  }
  const paramCount = sizes => { let s = 0; for (let l = 1; l < sizes.length; l++) s += sizes[l] * (sizes[l - 1] + 1); return s; };

  return { FEATURES, FEAT, features, ACTS, LEAK, INITS, initWeights, REG, CLS_DATA, makeData, splitTest, anatomy, sgdOne, createNet, forward, predict, lossZ, backward, dataLoss, objective, l2Sum, accuracy, r2, dropMasks, batchGrad, OPT_DEF, OPTS, optInit, optStep, trainer, neuronTerms, edgeInfo, phases, compile, paramCount };
});
