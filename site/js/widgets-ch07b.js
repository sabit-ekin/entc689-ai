/* Simulations for sections 7.4 to 7.7 (deep learning optimization; loaded by Chapter 7).
     Widgets.c7depth  gradient norm and activation spread per layer of a deep stack (vanishing / exploding, clipping)
     Widgets.c7init   activation histograms layer by layer for four initializations, with batch normalization
     Widgets.c7race   SGD, momentum, RMSProp and Adam racing on four 2-D loss surfaces
     Widgets.c7sched  learning-rate schedules, and what each does to noisy SGD on the 40-point regression
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide(), destroy() }.
   The math lives in plain functions on window.C8 so it can be tested without a DOM
   (in node: set global.window = {} and require this file).
   The injected <style> also carries table.c7b-tbl, which sections 7.4 to 7.7 use. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const HAS_DOM = typeof document !== 'undefined';
  const W = (root.Widgets = root.Widgets || {});
  const C8 = (root.C8 = {});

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
  // standard normal numbers from a uniform generator (Box-Muller)
  function gaussian(rnd) {
    return function () {
      const u = 1 - rnd(), v = rnd();
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    };
  }
  Object.assign(C8, { mulberry32, gaussian });

  /* ---------- a deep fully connected stack ----------
     depth layers, each n units wide, fed m random inputs (one per row).
     Layer l computes z = W a_prev (biases are zero) and a = f(z); W is n x n with entries N(0, std^2).
     Loss = (1 / 2m) * sum over examples of ||a_last - y||^2 with random targets y.
     Backward pass (the equations of 7.1):
       delta_last = (a_last - y) * f'(z_last) / m
       delta_l    = (W_next^T delta_next) * f'(z_l)
       dLoss/dW_l = sum over examples of delta_l a_prev^T                                   */
  C8.ACTS = {
    sigmoid: { name: 'Sigmoid', f: z => 1 / (1 + Math.exp(-z)), d: (z, a) => a * (1 - a) },
    tanh: { name: 'Tanh', f: z => Math.tanh(z), d: (z, a) => 1 - a * a },
    relu: { name: 'ReLU', f: z => (z > 0 ? z : 0), d: z => (z > 0 ? 1 : 0) }
  };
  // Fixed random numbers: inputs X, targets Y, and one n x n matrix of unit normals per layer.
  // Layer l always gets the same matrix, so changing the depth keeps the earlier layers.
  C8.netData = function (seed, n, m, maxDepth) {
    const g = gaussian(mulberry32(seed));
    const X = new Float64Array(m * n), Y = new Float64Array(m * n), U = [];
    for (let i = 0; i < m * n; i++) X[i] = g();
    for (let i = 0; i < m * n; i++) Y[i] = g();
    for (let l = 0; l < maxDepth; l++) {
      const gl = gaussian(mulberry32(seed * 1000 + l + 1)), u = new Float64Array(n * n);
      for (let i = 0; i < n * n; i++) u[i] = gl();
      U.push(u);
    }
    return { n, m, X, Y, U, maxDepth };
  };
  function meanStd(a) {
    let s = 0, q = 0;
    const N = a.length;
    for (let i = 0; i < N; i++) s += a[i];
    const mu = s / N;
    for (let i = 0; i < N; i++) { const d = a[i] - mu; q += d * d; }
    return [mu, Math.sqrt(q / N)];
  }
  C8.meanStd = meanStd;
  // o = { depth, std, act, bn, backward, keep }
  //   bn: normalize each unit's z over the batch before the activation (forward only)
  //   keep: also return the activations of every layer (for histograms)
  C8.netPass = function (D, o) {
    const n = D.n, m = D.m, L = Math.min(o.depth, D.maxDepth), act = C8.ACTS[o.act] || C8.ACTS.tanh, std = o.std;
    const As = [D.X], Zs = [];
    const actStd = [], actMean = [];
    for (let l = 0; l < L; l++) {
      const U = D.U[l], A = As[l], Z = new Float64Array(m * n);
      for (let i = 0; i < m; i++) {
        const io = i * n;
        for (let j = 0; j < n; j++) {
          let s = 0;
          const jo = j * n;
          for (let k = 0; k < n; k++) s += U[jo + k] * A[io + k];
          Z[io + j] = s * std;
        }
      }
      if (o.bn) {
        for (let j = 0; j < n; j++) {
          let s = 0, q = 0;
          for (let i = 0; i < m; i++) s += Z[i * n + j];
          const mu = s / m;
          for (let i = 0; i < m; i++) { const d = Z[i * n + j] - mu; q += d * d; }
          const sd = Math.sqrt(q / m + 1e-5);
          for (let i = 0; i < m; i++) Z[i * n + j] = (Z[i * n + j] - mu) / sd;
        }
      }
      const O = new Float64Array(m * n);
      for (let i = 0; i < m * n; i++) O[i] = act.f(Z[i]);
      Zs.push(Z); As.push(O);
      const ms = meanStd(O);
      actMean.push(ms[0]); actStd.push(ms[1]);
    }
    const out = { depth: L, actStd, actMean };
    if (o.keep) out.acts = As.slice(1);
    const last = As[L];
    let loss = 0;
    for (let i = 0; i < m * n; i++) { const d = last[i] - D.Y[i]; loss += d * d; }
    out.loss = loss / (2 * m);
    if (!o.backward || o.bn) return out;
    const gradW = new Array(L), deltaNorm = new Array(L);
    let delta = new Float64Array(m * n);
    for (let i = 0; i < m * n; i++) delta[i] = (last[i] - D.Y[i]) * act.d(Zs[L - 1][i], last[i]) / m;
    for (let l = L - 1; l >= 0; l--) {
      const Ap = As[l];
      let q = 0, dn = 0;
      for (let i = 0; i < m * n; i++) dn += delta[i] * delta[i];
      for (let j = 0; j < n; j++) {
        for (let k = 0; k < n; k++) {
          let s = 0;
          for (let i = 0; i < m; i++) s += delta[i * n + j] * Ap[i * n + k];
          q += s * s;
        }
      }
      gradW[l] = Math.sqrt(q); deltaNorm[l] = Math.sqrt(dn);
      if (l > 0) {
        const U = D.U[l], prev = new Float64Array(m * n), Zp = Zs[l - 1];
        for (let i = 0; i < m; i++) {
          const io = i * n;
          for (let j = 0; j < n; j++) {
            const dj = delta[io + j] * std;
            if (dj === 0) continue;
            const jo = j * n;
            for (let k = 0; k < n; k++) prev[io + k] += U[jo + k] * dj;
          }
          for (let k = 0; k < n; k++) prev[io + k] *= act.d(Zp[io + k], Ap[io + k]);
        }
        delta = prev;
      }
    }
    out.gradW = gradW; out.deltaNorm = deltaNorm;
    return out;
  };

  /* ---------- gradient clipping by norm ----------
     If ||g|| > c, replace g by g * c / ||g||. The direction is kept; only the length changes. */
  C8.norm = v => Math.sqrt(v.reduce((s, x) => s + x * x, 0));
  C8.clipFactor = (norm, c) => (norm > c ? c / norm : 1);   // an infinite norm gives factor 0
  C8.clipByNorm = function (g, c) {
    const k = C8.clipFactor(C8.norm(g), c);
    return g.map(x => x * k);
  };

  /* ---------- initialization: standard deviation of the weights of a layer with n inputs and n outputs ---------- */
  C8.INITS = {
    small: { name: 'Too small (σ = 0.01)', std: () => 0.01 },
    large: { name: 'Too large (σ = 1)', std: () => 1 },
    xavier: { name: 'Xavier (σ² = 2 / (n_in + n_out))', std: (nin, nout) => Math.sqrt(2 / (nin + nout)) },
    he: { name: 'He (σ² = 2 / n_in)', std: nin => Math.sqrt(2 / nin) }
  };
  // counts of v in `bins` equal bins on [lo, hi]; values outside go to the first or last bin
  C8.hist = function (v, lo, hi, bins) {
    const c = new Array(bins).fill(0), k = bins / (hi - lo);
    for (let i = 0; i < v.length; i++) {
      let b = Math.floor((v[i] - lo) * k);
      if (!(b >= 0)) b = 0;            // also catches NaN
      if (b >= bins) b = bins - 1;
      c[b]++;
    }
    return c;
  };
  // fraction of entries with |v| above a threshold (tanh saturation) or exactly zero (dead ReLU outputs)
  C8.fracAbove = (v, t) => { let c = 0; for (let i = 0; i < v.length; i++) if (Math.abs(v[i]) > t) c++; return c / v.length; };
  C8.fracZero = v => { let c = 0; for (let i = 0; i < v.length; i++) if (v[i] === 0) c++; return c / v.length; };

  /* ---------- optimizers ----------
     Each update is a pure function: (state, gradient, hyperparameters) -> { state, step }.
     `step` is added to the parameters. Vectors are plain arrays of any length.
       sgd       step = -eta g
       momentum  v = beta v + g                       step = -eta v            (the form of 4.2)
       rmsprop   s = rho s + (1 - rho) g^2            step = -eta g / (sqrt(s) + eps)
       adam      m = beta1 m + (1 - beta1) g          v = beta2 v + (1 - beta2) g^2
                 mhat = m / (1 - beta1^t)             vhat = v / (1 - beta2^t)   (t counts from 1)
                 step = -eta mhat / (sqrt(vhat) + eps)                                       */
  const zeros = n => new Array(n).fill(0);
  C8.HP = { eta: 0.05, beta: 0.9, rho: 0.9, beta2: 0.999, eps: 1e-8 };
  C8.OPTS = {
    sgd: {
      name: 'SGD',
      init: () => ({}),
      step: (S, g, h) => ({ state: S, step: g.map(x => -h.eta * x) })
    },
    momentum: {
      name: 'Momentum',
      init: n => ({ v: zeros(n) }),
      step(S, g, h) {
        const v = g.map((x, i) => h.beta * S.v[i] + x);
        return { state: { v }, step: v.map(x => -h.eta * x) };
      }
    },
    rmsprop: {
      name: 'RMSProp',
      init: n => ({ s: zeros(n) }),
      step(S, g, h) {
        const s = g.map((x, i) => h.rho * S.s[i] + (1 - h.rho) * x * x);
        return { state: { s }, step: g.map((x, i) => -h.eta * x / (Math.sqrt(s[i]) + h.eps)) };
      }
    },
    adam: {
      name: 'Adam',
      init: n => ({ m: zeros(n), v: zeros(n), t: 0 }),
      step(S, g, h) {
        const t = S.t + 1;
        const m = g.map((x, i) => h.beta * S.m[i] + (1 - h.beta) * x);
        const v = g.map((x, i) => h.beta2 * S.v[i] + (1 - h.beta2) * x * x);
        const c1 = 1 - Math.pow(h.beta, t), c2 = 1 - Math.pow(h.beta2, t);
        return { state: { m, v, t }, step: m.map((x, i) => -h.eta * (x / c1) / (Math.sqrt(v[i] / c2) + h.eps)) };
      }
    }
  };
  C8.OPT_ORDER = ['sgd', 'momentum', 'rmsprop', 'adam'];

  /* ---------- loss surfaces for the race ----------
     f(x, y) and its gradient g(x, y) -> [df/dx, df/dy]. `mins` are the minimizers, `noise` is the
     standard deviation of the noise added to each gradient coordinate, `shade` turns f into a
     number that is spread evenly enough to draw as bands. */
  const sig = z => 1 / (1 + Math.exp(-z));
  C8.SURF = {
    valley: {
      name: 'Long narrow valley',
      f: (x, y) => 0.5 * (0.1 * x * x + 10 * y * y),
      g: (x, y) => [0.1 * x, 10 * y],
      view: [-5, 5, -2, 2], start: [-4.2, 1.5], mins: [[0, 0]], noise: 0, eta: 0.15,
      shade: v => Math.log(v + 0.02),
      note: 'Curvature 0.1 along the valley and 10 across it: a ratio of 100.'
    },
    saddle: {
      name: 'Saddle point',
      f: (x, y) => 0.5 * x * x + 0.25 * y * y * y * y - 0.5 * y * y,
      g: (x, y) => [x, y * y * y - y],
      view: [-2.2, 2.2, -1.8, 1.8], start: [-1.8, 0.002], mins: [[0, 1], [0, -1]], noise: 0, eta: 0.05,
      shade: v => v,
      note: 'The origin is a saddle: a minimum along x, a maximum along y. The two minima are at y = ±1.'
    },
    cliff: {
      name: 'Plateau with a cliff',
      f: (x, y) => 2 / (1 + Math.exp(5 * x)) + 0.02 * ((x - 1.5) * (x - 1.5) + y * y),
      g: (x, y) => { const s = sig(-5 * x); return [-10 * s * (1 - s) + 0.04 * (x - 1.5), 0.04 * y]; },
      view: [-4, 3, -2, 2], start: [-3.4, 1.2], mins: [[1.5, 0]], noise: 0, eta: 0.1,
      shade: v => v,
      note: 'Almost flat on the left, a steep drop near x = 0, then a shallow bowl.'
    },
    noisy: {
      name: 'Noisy bowl',
      f: (x, y) => 0.5 * (x * x + 2 * y * y),
      g: (x, y) => [x, 2 * y],
      view: [-3, 3, -2.4, 2.4], start: [-2.5, 1.8], mins: [[0, 0]], noise: 1.5, eta: 0.05,
      shade: v => Math.sqrt(v),
      note: 'A round bowl, but every gradient has random noise added, as in mini-batch training.'
    }
  };
  C8.SURF_ORDER = ['valley', 'saddle', 'cliff', 'noisy'];
  // the exact location of the minimum of the cliff surface is found numerically once
  (function () {
    const S = C8.SURF.cliff;
    let x = 1.5;
    for (let i = 0; i < 200; i++) x -= 5 * S.g(x, 0)[0];
    S.mins = [[x, 0]];
  })();
  C8.surfMin = S => Math.min.apply(null, S.mins.map(p => S.f(p[0], p[1])));
  // Run one optimizer for `steps` steps. All optimizers given the same seed see the same noise.
  // Returns [{ x, y, L }, ...]; stops early if the point leaves the numbers a float can hold.
  C8.raceRun = function (surfKey, optKey, start, hp, steps, seed) {
    const S = C8.SURF[surfKey], O = C8.OPTS[optKey], gz = gaussian(mulberry32(seed || 1));
    let x = start[0], y = start[1], st = O.init(2);
    const path = [{ x, y, L: S.f(x, y) }];
    for (let t = 0; t < steps; t++) {
      const g = S.g(x, y);
      if (S.noise) { g[0] += S.noise * gz(); g[1] += S.noise * gz(); }
      const r = O.step(st, g, hp);
      st = r.state; x += r.step[0]; y += r.step[1];
      const L = S.f(x, y);
      if (!isFinite(L) || Math.abs(x) > 1e6 || Math.abs(y) > 1e6) { path.push({ x, y, L: Infinity }); break; }
      path.push({ x, y, L });
    }
    return path;
  };
  // first step at which the path is within `tol` (in loss) of the best minimum and stays there to the end
  C8.arrival = function (path, Lmin, tol) {
    let k = -1;
    for (let i = path.length - 1; i >= 0; i--) { if (path[i].L - Lmin <= tol) k = i; else break; }
    return k;
  };

  /* ---------- learning-rate schedules ----------
     t = 0, 1, ..., T - 1 is the step, eta0 the base (largest) rate, warm the number of warm-up steps.
     During warm-up the rate rises linearly: eta0 * (t + 1) / warm. After it, with s = t - warm steps
     done out of S = T - warm:
       constant   eta0
       step       eta0 * gamma^floor(s / every)
       exp        eta0 * exp(-k s)
       inverse    eta0 / (1 + s / tau)
       cosine     etaMin + (eta0 - etaMin) * (1 + cos(pi s / S)) / 2
       onecycle   no separate warm-up: rises from eta0 / 10 to eta0 over the first `up` fraction of
                  training (half a cosine), then falls to eta0 / 100 (half a cosine)
     Reduce-on-plateau depends on the loss, so it lives in the training loop (C8.schedTrain). */
  C8.SCHEDS = {
    constant: { name: 'Constant', params: [] },
    step: { name: 'Step decay', params: [['gamma', 'Drop factor γ', 0.1, 0.9, 0.05, 0.5, 2], ['every', 'Drop every (steps)', 20, 150, 10, 60, 0]] },
    exp: { name: 'Exponential decay', params: [['k', 'Decay rate k', 0.002, 0.05, 0.002, 0.01, 3]] },
    inverse: { name: 'Inverse-time decay', params: [['tau', 'Time constant τ (steps)', 5, 150, 5, 30, 0]] },
    cosine: { name: 'Cosine annealing', params: [['minFrac', 'Floor η_min / η₀', 0, 0.5, 0.01, 0, 2]] },
    onecycle: { name: 'One-cycle', params: [['up', 'Rising part of training', 0.1, 0.5, 0.05, 0.3, 2]] },
    plateau: { name: 'Reduce on plateau', params: [['factor', 'Reduction factor', 0.1, 0.9, 0.05, 0.5, 2], ['patience', 'Patience (checks)', 1, 8, 1, 2, 0]] }
  };
  C8.SCHED_ORDER = ['constant', 'step', 'exp', 'inverse', 'cosine', 'onecycle', 'plateau'];
  C8.schedDefaults = function (name) {
    const p = {};
    C8.SCHEDS[name].params.forEach(q => { p[q[0]] = q[5]; });
    return p;
  };
  C8.lr = function (name, t, T, eta0, p, warm) {
    p = p || {};
    if (name === 'onecycle') {
      const up = Math.max(1, Math.round((p.up == null ? 0.3 : p.up) * T)), lo = eta0 / 10, end = eta0 / 100;
      if (t < up) return lo + (eta0 - lo) * (1 - Math.cos(Math.PI * t / up)) / 2;
      return end + (eta0 - end) * (1 + Math.cos(Math.PI * (t - up) / Math.max(1, T - up))) / 2;
    }
    warm = warm || 0;
    if (t < warm) return eta0 * (t + 1) / warm;
    const s = t - warm, S = Math.max(1, T - warm);
    switch (name) {
      case 'step': return eta0 * Math.pow(p.gamma, Math.floor(s / p.every));
      case 'exp': return eta0 * Math.exp(-p.k * s);
      case 'inverse': return eta0 / (1 + s / p.tau);
      case 'cosine': { const lo = eta0 * (p.minFrac || 0); return lo + (eta0 - lo) * (1 + Math.cos(Math.PI * s / S)) / 2; }
      default: return eta0;   // constant, and plateau before any reduction
    }
  };

  /* ---------- noisy SGD on a least-squares line fit, with a schedule ----------
     data = { x: [...], y: [...] }; the model is y ≈ w x + b with mean squared error.
     o = { name, p, eta0, warm, T, batch, seed, w0, b0, every }
     Returns { eta: [T], ex: [T + 1] } where ex is the excess loss J - Jmin on ALL the data after each step.
     Reduce-on-plateau checks the full-data loss every `every` steps and multiplies eta by `factor`
     when the best value has not improved by 1 % for `patience` checks in a row. */
  C8.lsq = function (data) {
    const n = data.x.length, mean = a => a.reduce((s, v) => s + v, 0) / n;
    const Sx = mean(data.x), Sy = mean(data.y), Sxx = mean(data.x.map(v => v * v)), Sxy = mean(data.x.map((v, i) => v * data.y[i])), Syy = mean(data.y.map(v => v * v));
    const loss = (w, b) => w * w * Sxx + 2 * w * b * Sx + b * b - 2 * w * Sxy - 2 * b * Sy + Syy;
    const wS = (Sxy - Sx * Sy) / (Sxx - Sx * Sx), bS = Sy - wS * Sx;
    return { n, loss, wS, bS, Lmin: loss(wS, bS) };
  };
  C8.schedTrain = function (data, o) {
    const Q = C8.lsq(data), n = Q.n, rnd = mulberry32(o.seed || 1), T = o.T, every = o.every || 10;
    let w = o.w0, b = o.b0, scale = 1, best = Infinity, bad = 0;
    const eta = [], ex = [Q.loss(w, b) - Q.Lmin];
    for (let t = 0; t < T; t++) {
      let e = C8.lr(o.name, t, T, o.eta0, o.p, o.warm);
      if (o.name === 'plateau') {
        if (t >= (o.warm || 0) && t > 0 && t % every === 0) {
          const L = ex[t];
          if (L < best * 0.99) { best = L; bad = 0; } else if (++bad >= o.p.patience) { scale *= o.p.factor; bad = 0; }
        }
        e *= scale;
      }
      let gw = 0, gb = 0;
      for (let k = 0; k < o.batch; k++) {
        const i = Math.floor(rnd() * n), r = w * data.x[i] + b - data.y[i];
        gw += 2 * r * data.x[i]; gb += 2 * r;
      }
      w -= e * gw / o.batch; b -= e * gb / o.batch;
      eta.push(e);
      const L = Q.loss(w, b) - Q.Lmin;
      ex.push(isFinite(L) ? L : Infinity);
      if (!isFinite(L) || L > 1e12) { for (let k = t + 1; k < T; k++) { eta.push(e); ex.push(Infinity); } break; }
    }
    return { eta, ex };
  };
  // average of `runs` runs with seeds seed0, seed0 + 1, ...: mean eta per step and mean excess loss per step
  C8.schedMean = function (data, o, runs, seed0) {
    const T = o.T, eta = new Array(T).fill(0), ex = new Array(T + 1).fill(0);
    for (let r = 0; r < runs; r++) {
      const R = C8.schedTrain(data, Object.assign({}, o, { seed: seed0 + r }));
      for (let t = 0; t < T; t++) eta[t] += R.eta[t] / runs;
      for (let t = 0; t <= T; t++) ex[t] += R.ex[t] / runs;
    }
    return { eta, ex };
  };
  // mean of the last k values
  C8.tail = (a, k) => a.slice(-k).reduce((s, v) => s + v, 0) / k;

  if (!HAS_DOM) { if (typeof module !== 'undefined' && module.exports) module.exports = C8; return; }

  /* =====================================================================
     DOM helpers
     ===================================================================== */
  const G = root.GD;
  const CSS = `
.c7b .bench-h b { flex: 0 1 auto; min-width: 0; }
.c7b-hint { flex: 1 1 18em; font: 400 .78em/1.4 var(--ui); color: var(--ink-2); }
.c7b canvas { outline: 1px solid var(--line); outline-offset: -1px; background: var(--surface); }
.c7b canvas + canvas { margin-top: .5em; }
.c7b canvas.c7b-click { cursor: crosshair; }
.c7b .metrics b { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.c7b-note { font: 400 .8em/1.45 var(--ui); color: var(--ink-2); min-height: 4.3em; }
.c7b-note b { color: var(--ink); }
.c7b-select { font: 600 1em var(--ui); width: 100%; padding: .4em .5em; border-radius: 6px; border: 1px solid var(--line); background: var(--surface); color: var(--ink); }
.c7b-seg .btn { flex: 1; }
.c7b-seg .btn[aria-pressed="true"] { background: var(--maroon); border-color: var(--maroon); color: var(--on-maroon); }
.c7b-check { display: flex; gap: .5em; align-items: center; font: 600 .82em var(--ui); cursor: pointer; }
.c7b-check input { accent-color: var(--maroon); width: 1.1em; height: 1.1em; margin: 0; }
.c7b .ctl[hidden] { display: none; }
.c7b .ctl.c7b-off { opacity: .45; }
table.c7b-race { width: 100%; border-collapse: collapse; font: 600 .8em/1.3 var(--ui); font-variant-numeric: tabular-nums; }
table.c7b-race th { font: 700 .82em var(--ui); letter-spacing: .06em; text-transform: uppercase; color: var(--ink-2); text-align: right; padding: .2em .35em; border-bottom: 1px solid var(--line); }
table.c7b-race th:first-child, table.c7b-race td:first-child { text-align: left; }
table.c7b-race td { padding: .26em .35em; border-bottom: 1px solid var(--line); text-align: right; font-family: var(--mono); }
table.c7b-race td:first-child { font-family: var(--ui); }
.c7b-sw { display: inline-block; width: 1.4em; height: .3em; border-radius: 2px; margin-right: .5em; vertical-align: middle; }
table.c7b-tbl { width: 100%; border-collapse: collapse; margin: .3em 0 1em; font: 400 .92em/1.45 var(--ui); }
table.c7b-tbl th { text-align: left; font: 600 .82em var(--head); letter-spacing: .08em; text-transform: uppercase; color: var(--maroon-ink); border-bottom: 2px solid var(--line); padding: .3em .6em; }
table.c7b-tbl td { border-bottom: 1px solid var(--line); padding: .35em .6em; vertical-align: top; }
html.slides table.c7b-tbl { font-size: 1.08em; }
`;
  if (!document.getElementById('c7b-css')) {
    const s = document.createElement('style');
    s.id = 'c7b-css'; s.textContent = CSS;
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
    low: css('--c-low'), high: css('--c-high'), cline: css('--c-line'),
    font: css('--ui') || 'sans-serif', mono: css('--mono') || 'monospace'
  });
  const num = (v, d) => (isFinite(v) ? (Object.is(+v.toFixed(d), -0) ? 0 : v).toFixed(d).replace('-', '−') : '∞');
  // short scientific notation for numbers that span many orders of magnitude
  const sci = v => {
    if (v !== v) return 'NaN';
    if (!isFinite(v)) return '∞';
    if (v === 0) return '0';
    const a = Math.abs(v);
    if (a >= 0.01 && a < 1000) return String(+v.toPrecision(3)).replace('-', '−');
    return v.toExponential(1).replace(/-/g, '−').replace('e+', 'e');
  };
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

  let uid = 0, seq = 0;
  // header + two-column body; returns the visual column, the control panel and an id generator
  function shell(el, key, title, hint) {
    el.textContent = '';
    el.classList.add('c7b');
    const n = ++uid, id = s => `c7b${key}${n}-${s}`;
    const head = mk('div', 'bench-h'), b = mk('b');
    b.textContent = el.dataset.title || title;
    const hintEl = mk('span', 'c7b-hint', hint);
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
    let fmt = o.fmt;
    const show = () => { out.textContent = fmt(+inp.value); };
    inp.addEventListener('input', () => { show(); onInput(+inp.value); });
    show();
    r.append(lab, out); box.append(r, inp); (o.into || ui.panel).append(box);
    return {
      inp, box, lab,
      set(v) { inp.value = v; show(); },
      get: () => +inp.value,
      config(c) { lab.innerHTML = c.label; inp.min = c.min; inp.max = c.max; inp.step = c.step; inp.value = c.value; fmt = c.fmt; show(); }
    };
  }
  function select(ui, key, label, options, value, onChange) {
    const box = mk('div', 'ctl'), lab = mk('label', null, label), sel = mk('select', 'c7b-select');
    sel.id = ui.id(key); lab.htmlFor = sel.id;
    options.forEach(([v, text]) => { const o = mk('option'); o.value = v; o.textContent = text; sel.append(o); });
    sel.value = value;
    sel.addEventListener('change', () => onChange(sel.value));
    box.append(lab, sel); ui.panel.append(box);
    return sel;
  }
  // a row of buttons where exactly one is pressed
  function segmented(ui, label, options, value, onChange) {
    const row = mk('div', 'btns c7b-seg');
    row.setAttribute('role', 'group'); row.setAttribute('aria-label', label);
    const bs = options.map(([v, text]) => {
      const b = mk('button', 'btn');
      b.type = 'button'; b.textContent = text; b.id = ui.id('s' + (++seq));
      b.setAttribute('aria-pressed', String(v === value));
      b.addEventListener('click', () => { bs.forEach(x => x.setAttribute('aria-pressed', String(x === b))); onChange(v); });
      row.append(b);
      return b;
    });
    ui.panel.append(row);
    return row;
  }
  function buttons(ui, list) {
    const row = mk('div', 'btns');
    const out = list.map(([text, primary, fn]) => {
      const b = mk('button', 'btn' + (primary ? ' primary' : ''));
      b.type = 'button'; b.textContent = text; b.id = ui.id('b' + (++seq));
      b.addEventListener('click', fn);
      row.append(b);
      return b;
    });
    ui.panel.append(row);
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
    const lab = mk('label', 'c7b-check'), inp = mk('input');
    inp.type = 'checkbox'; inp.id = ui.id(key); inp.checked = checked;
    inp.addEventListener('change', () => onChange(inp.checked));
    lab.append(inp, document.createTextNode(label));
    ui.panel.append(lab);
    return inp;
  }
  function noteBox(ui) {
    const n = mk('div', 'c7b-note');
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
  function text(A, t, s, x, y, color, align, size, weight, base) {
    const c = A.c;
    c.font = `${weight || 600} ${Math.round(A.fs * (size || 0.68))}px ${t.font}`;
    c.textAlign = align || 'left'; c.textBaseline = base || 'middle';
    c.fillStyle = color; c.fillText(s, x, y);
  }
  function hline(c, x0, x1, y, color, width, dash) {
    c.save();
    c.strokeStyle = color; c.lineWidth = width || 1; c.setLineDash(dash || []);
    c.beginPath(); c.moveTo(x0, Math.round(y) + 0.5); c.lineTo(x1, Math.round(y) + 0.5); c.stroke();
    c.restore();
  }
  function onWidth(el, fn) {
    if (!root.ResizeObserver) return { disconnect() {} };
    let last = -1;
    const ro = new ResizeObserver(() => { const w = el.clientWidth; if (w !== last) { last = w; fn(); } });
    ro.observe(el);
    return ro;
  }
  const pow10 = e => (e === 0 ? '1' : '1e' + String(e).replace('-', '−'));

  /* =====================================================================
     1. Gradient norm and activation spread per layer
     ===================================================================== */
  W.c7depth = function (el) {
    const ui = shell(el, 'depth', 'Gradients through a deep network',
      'A stack of equal layers, 32 units wide, on 64 random inputs. Bars start at 1: up is larger, down is smaller (log scales).');
    const cv = canvas('Two bar charts: the spread of the activations in each layer, and the norm of the weight gradient in each layer');
    ui.vis.append(cv);
    const N = 32, M = 64, MAXD = 30, D = C8.netData(8, N, M, MAXD);
    const THR = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100];
    const S = { depth: 10, s: 1, act: C8.ACTS[el.dataset.act] ? el.dataset.act : 'sigmoid', clip: false, ci: 4 };
    slider(ui, 'd', 'Depth (layers)', { min: 2, max: MAXD, step: 1, value: S.depth, fmt: v => String(v) }, v => { S.depth = v; update(); });
    slider(ui, 's', 'Weight scale s (σ = s / √n)', { min: 0.2, max: 3, step: 0.05, value: S.s, fmt: v => num(v, 2) }, v => { S.s = v; update(); });
    segmented(ui, 'Activation', [['sigmoid', 'Sigmoid'], ['tanh', 'Tanh'], ['relu', 'ReLU']], S.act, v => { S.act = v; update(); });
    checkbox(ui, 'c', 'Clip the gradient by its norm', S.clip, v => { S.clip = v; sC.box.classList.toggle('c7b-off', !v); sC.inp.disabled = !v; draw(); });
    const sC = slider(ui, 't', 'Clipping threshold c', { min: 0, max: THR.length - 1, step: 1, value: S.ci, fmt: v => String(THR[v]) }, v => { S.ci = v; draw(); });
    sC.box.classList.add('c7b-off'); sC.inp.disabled = true;
    const Mx = metrics(ui, ['Layer 1', 'Last layer', 'All layers']);
    const note = noteBox(ui);
    let R = null;
    function update() {
      R = C8.netPass(D, { depth: S.depth, std: S.s / Math.sqrt(N), act: S.act, backward: true });
      R.global = C8.norm(R.gradW);
      draw();
    }
    function describe(k) {
      const g = R.gradW, L = R.depth, ratio = g[0] / g[L - 1], fwd = R.actStd[L - 1];
      let s;
      if (!(fwd < 20)) s = `<b>Exploding.</b> The activations grow to a spread of ${sci(fwd)} by the last layer and the gradient norm is ${sci(R.global)}. One update of this size would wreck the weights.`;
      else if (ratio > 10) s = `<b>Exploding toward the input.</b> Layer 1 gets a gradient ${sci(ratio)} times larger than the last layer, although the activations stay bounded.`;
      else if (!(Math.max.apply(null, g) < 1e4)) s = `<b>Exploding.</b> The gradient norm is ${sci(R.global)}. One update of this size would wreck the weights.`;
      else if (ratio < 0.1) s = `<b>Vanishing toward the input.</b> Layer 1 gets a gradient ${sci(1 / ratio)} times smaller than the last layer, so it barely learns.`;
      else if (fwd < 0.05) s = `<b>The signal dies on the way forward.</b> The activations shrink to a spread of ${sci(fwd)}, so every weight gradient is tiny.`;
      else s = '<b>Healthy.</b> Activations keep their spread and every layer gets a gradient of similar size.';
      if (S.clip) s += k < 1 ? ` Clipping multiplies every layer by ${sci(k)}: the total drops to c = ${THR[S.ci]}, the ratio between layers stays.` : ` The norm is below c = ${THR[S.ci]}, so clipping changes nothing.`;
      return s;
    }
    // one chart: bars on a log axis, drawn from the line "1"
    function chart(A, t, box, vals, range, tick, color, title, ghost, thr) {
      const c = A.c, fs = A.fs, L = vals.length;
      const x0 = box.x + fs * 2.9, x1 = box.x + box.w - fs * 0.5, y0 = box.y + fs * 1.25, y1 = box.y + box.h - fs * 1.1;
      const Y = e => y1 - (clamp(e, range[0], range[1]) - range[0]) / (range[1] - range[0]) * (y1 - y0);
      text(A, t, title, box.x + fs * 0.4, box.y + fs * 0.6, t.ink, 'left', 0.68, 700);
      for (let e = range[0]; e <= range[1]; e += tick) {
        hline(c, x0, x1, Y(e), e === 0 ? rgba(t.ink2, 0.8) : rgba(t.ink2, 0.2), 1);
        text(A, t, pow10(e), x0 - fs * 0.35, Y(e), t.ink2, 'right', 0.58, 500);
      }
      const slot = (x1 - x0) / L, bw = Math.max(2, slot * 0.68);
      const one = (v, fill, stroke) => {
        vals.forEach((raw, i) => {
          const val = v(raw), e = val > 0 ? Math.log10(val) : -Infinity, xx = x0 + slot * i + (slot - bw) / 2;
          const yy = Y(val !== val ? range[1] : e), top = Math.min(yy, Y(0)), hh = Math.max(1.5, Math.abs(yy - Y(0)));
          if (fill) { c.fillStyle = fill; c.fillRect(xx, top, bw, hh); }
          if (stroke) { c.strokeStyle = stroke; c.lineWidth = 1; c.strokeRect(xx + 0.5, top + 0.5, bw - 1, hh - 1); }
          if (fill && (e > range[1] || e < range[0] || val !== val)) {   // off the scale: a small arrow head
            const up = !(e < range[0]), yb = up ? y0 - fs * 0.05 : y1 + fs * 0.05, d = fs * 0.32 * (up ? -1 : 1);
            c.fillStyle = t.warn; c.beginPath(); c.moveTo(xx + bw / 2, yb + d); c.lineTo(xx + bw / 2 - fs * 0.26, yb); c.lineTo(xx + bw / 2 + fs * 0.26, yb); c.closePath(); c.fill();
          }
        });
      };
      if (ghost) one(v => v, null, rgba(t.ink2, 0.75));
      one(v => v * (ghost ? ghost.k : 1), color, null);
      if (thr) {
        const yy = Y(Math.log10(thr));
        hline(c, x0, x1, yy, t.warn, 1.5, [5, 4]);
        text(A, t, 'c = ' + thr, x1 - fs * 0.2, yy - fs * 0.5, t.warn, 'right', 0.6, 700);
      }
      const every = L <= 12 ? 1 : L <= 20 ? 2 : 5;
      for (let i = 0; i < L; i++) if (i === 0 || (i + 1) % every === 0) text(A, t, String(i + 1), x0 + slot * (i + 0.5), y1 + fs * 0.55, t.ink2, 'center', 0.56, 500);
    }
    function draw() {
      if (!R) return;
      const c0 = THR[S.ci], k = S.clip ? C8.clipFactor(R.global, c0) : 1, g = R.gradW, L = R.depth;
      Mx[0].b.textContent = sci(g[0] * k); Mx[1].b.textContent = sci(g[L - 1] * k); Mx[2].b.textContent = sci(S.clip && k < 1 ? c0 : R.global);
      Mx[0].s.textContent = '‖∇W‖ layer 1'; Mx[1].s.textContent = '‖∇W‖ layer ' + L; Mx[2].s.textContent = 'whole network';
      note.innerHTML = describe(k);
      const A = fit(cv, 1.42);
      if (!A) return;
      const t = theme(), split = Math.round(A.h * 0.36);
      chart(A, t, { x: 0, y: 0, w: A.w, h: split }, R.actStd, [-6, 6], 3, t.b, 'Activation spread (standard deviation of a) per layer');
      hline(A.c, 0, A.w, split, t.line, 1);
      chart(A, t, { x: 0, y: split, w: A.w, h: A.h - split }, g, [-12, 12], 4, t.a, 'Gradient norm ‖∂J/∂W‖ per layer' + (S.clip ? ' (outline: before clipping)' : ''), S.clip ? { k } : null, S.clip ? c0 : 0);
      text(A, t, 'layer →', A.w - A.fs * 0.5, A.h - A.fs * 0.5, t.ink2, 'right', 0.56, 500);
    }
    const ro = onWidth(el, draw);
    update();
    return { redraw: draw, onSlide: draw, destroy() { ro.disconnect(); } };
  };

  /* =====================================================================
     2. Initialization: activation histograms layer by layer
     ===================================================================== */
  W.c7init = function (el) {
    const ui = shell(el, 'init', 'Initialization and activations',
      'Ten layers, 64 units wide, 128 random inputs. One histogram of the activations per layer, with their standard deviation.');
    const cv = canvas('Ten histograms, one for the activations of each layer');
    ui.vis.append(cv);
    const N = 64, M = 128, L = 10, D = C8.netData(5, N, M, L);
    const S = { init: C8.INITS[el.dataset.init] ? el.dataset.init : 'small', act: el.dataset.act === 'relu' ? 'relu' : 'tanh', bn: false };
    select(ui, 'i', 'Initialization', Object.keys(C8.INITS).map(k => [k, C8.INITS[k].name]), S.init, v => { S.init = v; update(); });
    segmented(ui, 'Activation', [['tanh', 'Tanh'], ['relu', 'ReLU']], S.act, v => { S.act = v; update(); });
    checkbox(ui, 'bn', 'Batch normalization before each activation', S.bn, v => { S.bn = v; update(); });
    const Mx = metrics(ui, ['Spread, layer 1', 'Spread, layer 10', 'Saturated']);
    const note = noteBox(ui);
    let R = null, H = null, extra = 0;
    function update() {
      R = C8.netPass(D, { depth: L, std: C8.INITS[S.init].std(N, N), act: S.act, bn: S.bn, keep: true });
      const relu = S.act === 'relu';
      H = R.acts.map(a => {
        if (!relu) return { bins: C8.hist(a, -1, 1, 30), zero: 0 };
        const pos = Array.prototype.filter.call(a, v => v !== 0);
        return { bins: C8.hist(pos, 0, 4, 24), zero: C8.fracZero(a) };
      });
      extra = relu ? C8.fracZero(R.acts[L - 1]) : C8.fracAbove(R.acts[L - 1], 0.97);
      draw();
    }
    function describe() {
      const s1 = R.actStd[0], sL = R.actStd[L - 1], relu = S.act === 'relu';
      if (S.bn) return `<b>Held steady.</b> Batch normalization rescales each unit's z to mean 0 and variance 1 over the batch, so every layer sees the same distribution whatever the initialization.`;
      if (sL < 0.01) return `<b>The signal dies.</b> Each layer shrinks the spread; by layer 10 it is ${sci(sL)}. Every unit outputs nearly the same number, so the weight gradients vanish too.`;
      if (relu && sL > 20) return `<b>The signal explodes.</b> Each layer multiplies the spread; by layer 10 it is ${sci(sL)}. The gradients explode with it.`;
      if (!relu && extra > 0.5) return `<b>Saturated.</b> ${Math.round(extra * 100)} % of the outputs of layer 10 sit beyond ±0.97, where the slope of tanh is below 0.06. Gradients through these units are nearly zero.`;
      if (sL < 0.5 * s1) return `<b>Slowly shrinking.</b> The spread falls from ${num(s1, 2)} to ${num(sL, 2)} over ten layers. ${relu ? 'ReLU zeroes half of each layer, which this variance does not make up for.' : 'Usable at this depth.'}`;
      return `<b>Steady.</b> The spread stays near ${num(sL, 2)} through all ten layers. No layer is saturated or silent.`;
    }
    function draw() {
      if (!R) return;
      const relu = S.act === 'relu';
      Mx[0].b.textContent = sci(R.actStd[0]); Mx[1].b.textContent = sci(R.actStd[L - 1]);
      Mx[2].s.textContent = relu ? 'Zeros, layer 10' : '|a| > 0.97, layer 10';
      Mx[2].b.textContent = Math.round(extra * 100) + ' %';
      note.innerHTML = describe();
      const A = fit(cv, 1.5);
      if (!A) return;
      const t = theme(), c = A.c, fs = A.fs, cols = 5, rows = 2, cw = A.w / cols, ch = A.h / rows;
      H.forEach((hst, i) => {
        const bx = (i % cols) * cw, by = Math.floor(i / cols) * ch;
        const x0 = bx + fs * 0.45, x1 = bx + cw - fs * 0.45, y0 = by + fs * 2.3, y1 = by + ch - fs * 1.25;
        text(A, t, 'layer ' + (i + 1), x0, by + fs * 0.7, t.ink, 'left', 0.62, 700);
        text(A, t, 'σ = ' + sci(R.actStd[i]), x0, by + fs * 1.5, t.ink2, 'left', 0.58, 600);
        const zw = relu ? fs * 0.35 : 0, hx0 = x0 + (relu ? zw + fs * 0.2 : 0);
        const mx = Math.max.apply(null, hst.bins) || 1, bw = (x1 - hx0) / hst.bins.length;
        c.fillStyle = t.a;
        hst.bins.forEach((n, k) => { if (n) { const hh = Math.max(1, n / mx * (y1 - y0)); c.fillRect(hx0 + k * bw, y1 - hh, Math.max(1, bw - 0.6), hh); } });
        if (relu) { const hh = Math.max(1, hst.zero * (y1 - y0)); c.fillStyle = t.ink2; c.fillRect(x0, y1 - hh, zw, hh); }
        hline(c, x0, x1, y1, rgba(t.ink2, 0.7), 1);
        if (relu) {
          text(A, t, '0', x0 + zw / 2, y1 + fs * 0.55, t.ink2, 'center', 0.54, 500);
          text(A, t, '≥ 4', x1, y1 + fs * 0.55, t.ink2, 'right', 0.54, 500);
        } else {
          text(A, t, '−1', hx0, y1 + fs * 0.55, t.ink2, 'left', 0.54, 500);
          text(A, t, '0', (hx0 + x1) / 2, y1 + fs * 0.55, t.ink2, 'center', 0.54, 500);
          text(A, t, '1', x1, y1 + fs * 0.55, t.ink2, 'right', 0.54, 500);
        }
        if (i % cols) { c.strokeStyle = t.line; c.lineWidth = 1; c.beginPath(); c.moveTo(Math.round(bx) + 0.5, by + fs * 0.3); c.lineTo(Math.round(bx) + 0.5, by + ch - fs * 0.3); c.stroke(); }
      });
      hline(c, 0, A.w, ch, t.line, 1);
    }
    const ro = onWidth(el, draw);
    update();
    return { redraw: draw, onSlide: draw, destroy() { ro.disconnect(); } };
  };

  /* =====================================================================
     3. Optimizer race on 2-D loss surfaces
     ===================================================================== */
  const bandCache = new Map();
  // filled bands with iso-lines for a surface, computed at CSS-pixel resolution and cached
  function surfImage(key, w, h, t) {
    const id = [key, w, h, t.low, t.high, t.cline].join('|');
    let img = bandCache.get(id);
    if (img) return img;
    const S = C8.SURF[key], V = S.view, Wd = Math.max(2, Math.round(w)), Hd = Math.max(2, Math.round(h));
    const val = new Float64Array(Wd * Hd);
    let lo = Infinity, hi = -Infinity;
    for (let j = 0; j < Hd; j++) {
      const y = V[3] - (j + 0.5) / Hd * (V[3] - V[2]);
      for (let i = 0; i < Wd; i++) {
        const v = S.shade(S.f(V[0] + (i + 0.5) / Wd * (V[1] - V[0]), y));
        val[j * Wd + i] = v; if (v < lo) lo = v; if (v > hi) hi = v;
      }
    }
    const bands = 14, band = new Int16Array(Wd * Hd);
    for (let k = 0; k < Wd * Hd; k++) band[k] = Math.min(bands - 1, Math.floor((val[k] - lo) / (hi - lo || 1) * bands));
    const off = document.createElement('canvas');
    off.width = Wd; off.height = Hd;
    const octx = off.getContext('2d'), im = octx.createImageData(Wd, Hd), d = im.data;
    const cl = rgb(t.low), chh = rgb(t.high), ln = rgb(t.cline);
    for (let j = 0; j < Hd; j++) for (let i = 0; i < Wd; i++) {
      const k = j * Wd + i, b0 = band[k], f = Math.pow(b0 / (bands - 1), 0.85);
      const edge = (i < Wd - 1 && band[k + 1] !== b0) || (j < Hd - 1 && band[k + Wd] !== b0);
      let r = cl[0] + (chh[0] - cl[0]) * f, g = cl[1] + (chh[1] - cl[1]) * f, b = cl[2] + (chh[2] - cl[2]) * f;
      if (edge) { r = r * 0.55 + ln[0] * 0.45; g = g * 0.55 + ln[1] * 0.45; b = b * 0.55 + ln[2] * 0.45; }
      d[4 * k] = r; d[4 * k + 1] = g; d[4 * k + 2] = b; d[4 * k + 3] = 255;
    }
    octx.putImageData(im, 0, 0);
    if (bandCache.size > 10) bandCache.clear();
    bandCache.set(id, off);
    return off;
  }
  W.c7race = function (el) {
    const ui = shell(el, 'race', 'Optimizer race', 'All four start at the same point with the same learning rate. Click the map to move the start. ✕ marks a minimum.');
    const cv = canvas('Contour map of the loss surface with the paths of four optimizers', 'c7b-click');
    ui.vis.append(cv);
    const ETAS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5], STEPS = 200, RATIO = 1.4;
    const COL = t => ({ sgd: t.ink, momentum: t.b, rmsprop: t.good, adam: t.warn });
    const S = { surf: C8.SURF[el.dataset.surface] ? el.dataset.surface : 'valley', ei: 0, beta: 0.9, start: null, i: 0, timer: 0, paths: {}, arr: {} };
    const etaIndex = e => ETAS.reduce((b, v, k) => (Math.abs(v - e) < Math.abs(ETAS[b] - e) ? k : b), 0);
    select(ui, 'f', 'Loss surface', C8.SURF_ORDER.map(k => [k, C8.SURF[k].name]), S.surf, v => { S.surf = v; preset(); stop(); rec(); S.i = STEPS; draw(); });
    const sE = slider(ui, 'e', 'Learning rate η (all four)', { min: 0, max: ETAS.length - 1, step: 1, value: 0, fmt: v => String(ETAS[v]) }, v => { S.ei = v; changed(); });
    slider(ui, 'b', 'β (momentum, and β₁ of Adam)', { min: 0, max: 0.99, step: 0.01, value: S.beta, fmt: v => num(v, 2) }, v => { S.beta = v; changed(); });
    const [bPlay] = buttons(ui, [['Play', true, () => play()], ['Step', false, () => { stop(); S.i = Math.min(S.i + 1, STEPS); draw(); }], ['Reset', false, () => { stop(); S.i = 0; draw(); }]]);
    const tbl = mk('table', 'c7b-race');
    tbl.innerHTML = '<thead><tr><th scope="col">Optimizer</th><th scope="col">Loss now</th><th scope="col">Settled at step</th></tr></thead>';
    const tb = mk('tbody'), thLast = tbl.querySelector('th:last-child'); tbl.append(tb);
    const rows = {};
    C8.OPT_ORDER.forEach(k => {
      const tr = mk('tr'), a = mk('td'), sw = mk('span', 'c7b-sw'), b = mk('td', null, '–'), c = mk('td', null, '–');
      a.append(sw, document.createTextNode(C8.OPTS[k].name)); tr.append(a, b, c); tb.append(tr);
      rows[k] = { sw, loss: b, arr: c };
    });
    ui.panel.append(tbl);
    const note = noteBox(ui);
    function preset() { const F = C8.SURF[S.surf]; S.start = F.start.slice(); S.ei = etaIndex(F.eta); sE.set(S.ei); }
    function rec() {
      const hp = Object.assign({}, C8.HP, { eta: ETAS[S.ei], beta: S.beta }), Lmin = C8.surfMin(C8.SURF[S.surf]);
      C8.OPT_ORDER.forEach(k => { S.paths[k] = C8.raceRun(S.surf, k, S.start, hp, STEPS, 7); S.arr[k] = C8.arrival(S.paths[k], Lmin, 0.01); });
    }
    function changed() { stop(); rec(); S.i = STEPS; draw(); }
    function draw() {
      const F = C8.SURF[S.surf], V = F.view, t0 = HAS_DOM ? theme() : null, col = COL(t0);
      C8.OPT_ORDER.forEach(k => {
        const p = S.paths[k], q = p[Math.min(S.i, p.length - 1)], dead = !isFinite(q.L);
        rows[k].sw.style.background = col[k];
        rows[k].loss.textContent = dead ? 'diverged' : num(q.L, 4);
        if (F.noise) {   // with noisy gradients nothing settles: show the average loss over the last 50 steps instead
          const n = Math.min(S.i, p.length - 1), a = Math.max(0, n - 49);
          let sum = 0;
          for (let i = a; i <= n; i++) sum += p[i].L;
          rows[k].arr.textContent = dead ? '–' : num(sum / (n - a + 1), 4);
        } else rows[k].arr.textContent = !dead && S.arr[k] >= 0 && S.arr[k] <= S.i ? String(S.arr[k]) : '–';
      });
      thLast.textContent = F.noise ? 'Mean, last 50 steps' : 'Settled at step';
      note.innerHTML = `<b>Step ${S.i} of ${STEPS}.</b> ${F.note}${F.noise ? ' The last column is the average loss over the most recent 50 steps.' : ' “Settled” means within 0.01 of the lowest loss and staying there.'}`;
      const A = fit(cv, RATIO);
      if (!A) return;
      const t = t0, c = A.c;
      c.imageSmoothingEnabled = true;
      c.drawImage(surfImage(S.surf, A.w, A.h, t), 0, 0, A.w, A.h);
      const X = x => (x - V[0]) / (V[1] - V[0]) * A.w, Y = y => (V[3] - y) / (V[3] - V[2]) * A.h;
      c.strokeStyle = t.ink; c.lineWidth = 2;
      F.mins.forEach(m => { const x = X(m[0]), y = Y(m[1]); c.beginPath(); c.moveTo(x - 5, y - 5); c.lineTo(x + 5, y + 5); c.moveTo(x + 5, y - 5); c.lineTo(x - 5, y + 5); c.stroke(); });
      c.lineJoin = 'round'; c.lineCap = 'round';
      const lim = 4 * Math.max(A.w, A.h);
      C8.OPT_ORDER.forEach(k => {
        const p = S.paths[k], n = Math.min(S.i, p.length - 1);
        const trace = (color, width) => {
          c.strokeStyle = color; c.lineWidth = width; c.beginPath();
          for (let i = 0; i <= n; i++) {
            const px = clamp(X(p[i].x), -lim, lim), py = clamp(Y(p[i].y), -lim, lim);
            i ? c.lineTo(px, py) : c.moveTo(px, py);
          }
          c.stroke();
        };
        trace(rgba(t.surface, 0.7), 4.2); trace(col[k], 2);
      });
      C8.OPT_ORDER.forEach(k => {
        const p = S.paths[k], q = p[Math.min(S.i, p.length - 1)], px = X(q.x), py = Y(q.y);
        if (!isFinite(px) || !isFinite(py)) return;
        c.beginPath(); c.arc(px, py, 5, 0, 2 * Math.PI); c.fillStyle = col[k]; c.fill(); c.lineWidth = 1.5; c.strokeStyle = t.surface; c.stroke();
      });
      const sx = X(S.start[0]), sy = Y(S.start[1]);
      c.beginPath(); c.arc(sx, sy, 8, 0, 2 * Math.PI); c.strokeStyle = t.ink; c.lineWidth = 1.5; c.stroke();
      text(A, t, 'start', sx + 11, sy - 9, t.ink, 'left', 0.62, 700);
    }
    function stop() { clearInterval(S.timer); S.timer = 0; bPlay.textContent = 'Play'; }
    function play() {
      if (S.timer) return stop();
      if (S.i >= STEPS) S.i = 0;
      if (reduced()) { S.i = STEPS; return draw(); }
      bPlay.textContent = 'Pause';
      S.timer = setInterval(() => { S.i++; draw(); if (S.i >= STEPS || !el.offsetParent) stop(); }, 35);
    }
    cv.addEventListener('click', e => {
      if (root.Ink && root.Ink.tool) return;
      const r = cv.getBoundingClientRect(), V = C8.SURF[S.surf].view;
      if (!r.width || !r.height) return;
      S.start = [V[0] + (e.clientX - r.left) / r.width * (V[1] - V[0]), V[3] - (e.clientY - r.top) / r.height * (V[3] - V[2])];
      stop(); rec(); S.i = 0; play();
    });
    preset(); rec(); S.i = el.dataset.open === 'start' ? 0 : STEPS;
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, play() { stop(); S.i = 0; play(); }, destroy() { stop(); ro.disconnect(); } };
  };

  /* =====================================================================
     4. Learning-rate schedules
     ===================================================================== */
  W.c7sched = function (el) {
    const ui = shell(el, 'sched', 'Learning-rate schedules',
      'Top: the learning rate at every step. Bottom: mini-batch SGD (batch of 4) on the 40-point line fit, averaged over 32 runs.');
    const cvE = canvas('Learning rate against training step'), cvL = canvas('Excess loss against training step for the schedule and for a constant learning rate');
    ui.vis.append(cvE, cvL);
    const T = 300, RUNS = 32, DATA = G.data;
    const S = { name: C8.SCHEDS[el.dataset.schedule] ? el.dataset.schedule : 'cosine', eta0: 0.1, warm: 0, p: {}, seed: 100 };
    S.p = C8.schedDefaults(S.name);
    select(ui, 'n', 'Schedule', C8.SCHED_ORDER.map(k => [k, C8.SCHEDS[k].name]), S.name, v => { S.name = v; S.p = C8.schedDefaults(v); layout(); update(); });
    slider(ui, 'e', 'Base learning rate η₀', { min: 0.01, max: 0.14, step: 0.01, value: S.eta0, fmt: v => num(v, 2) }, v => { S.eta0 = v; update(); });
    const sP = [0, 1].map(i => slider(ui, 'p' + i, 'Parameter', { min: 0, max: 1, step: 0.1, value: 0, fmt: v => String(v) }, v => { const q = C8.SCHEDS[S.name].params[i]; if (q) { S.p[q[0]] = v; update(); } }));
    const sW = slider(ui, 'w', 'Warm-up steps', { min: 0, max: 60, step: 5, value: S.warm, fmt: v => String(v) }, v => { S.warm = v; update(); });
    buttons(ui, [['New random batches', false, () => { S.seed += RUNS; update(); }]]);
    const Mx = metrics(ui, ['Schedule, end', 'Constant, end', 'η at the end']);
    const note = noteBox(ui);
    let R = null, R0 = null;
    function layout() {
      const ps = C8.SCHEDS[S.name].params;
      sP.forEach((s, i) => {
        const q = ps[i];
        s.box.hidden = !q;
        if (q) s.config({ label: q[1], min: q[2], max: q[3], step: q[4], value: S.p[q[0]], fmt: v => num(v, q[6]) });
      });
      const off = S.name === 'onecycle';
      sW.box.classList.toggle('c7b-off', off); sW.inp.disabled = off;
    }
    function update() {
      const base = { eta0: S.eta0, T, batch: 4, w0: -0.5, b0: 4 };
      R = C8.schedMean(DATA, Object.assign({ name: S.name, p: S.p, warm: S.warm }, base), RUNS, S.seed);
      R0 = C8.schedMean(DATA, Object.assign({ name: 'constant', p: {}, warm: 0 }, base), RUNS, S.seed);
      draw();
    }
    function describe(a, b) {
      if (S.name === 'constant' && !S.warm && a <= 1) return '<b>Constant rate.</b> The loss falls, then hovers at a floor set by the gradient noise. A larger η₀ gets there faster but the floor is higher.';
      if (!isFinite(a) || !isFinite(b)) return '<b>Too large.</b> At this base rate at least one run blows up. Lower η₀.';
      if (S.name === 'constant' && a > 1) return '<b>Unstable.</b> At this constant rate the noisy steps overshoot as often as they help, and the loss does not come down. Lower η₀, or let a schedule shrink it.';
      if (a < b / 1.5) return `<b>The schedule ends ${sci(b / a)} times lower.</b> Large steps early cover the distance; small steps late average out the noise that keeps the constant run hovering.`;
      if (a > b * 1.5) return `<b>The schedule ends ${sci(a / b)} times higher.</b> The rate fell before the run had arrived, so training froze part of the way down. Decay more slowly or raise η₀.`;
      return '<b>About the same.</b> With these settings the schedule neither helps nor hurts much by the end.';
    }
    function frame(A, t, title, yLab) {
      const fs = A.fs, x0 = fs * 3.1, x1 = A.w - fs * 0.6, y0 = fs * 1.35, y1 = A.h - fs * 1.2;
      text(A, t, title, fs * 0.4, fs * 0.65, t.ink, 'left', 0.68, 700);
      const X = s => x0 + s / T * (x1 - x0);
      for (let s = 0; s <= T; s += 100) text(A, t, String(s), X(s), y1 + fs * 0.6, t.ink2, s === T ? 'right' : s ? 'center' : 'left', 0.56, 500);
      text(A, t, 'step', X(50), y1 + fs * 0.6, t.ink2, 'center', 0.56, 500);
      return { x0, x1, y0, y1, X };
    }
    function line(c, F, Y, arr, color, width, dash) {
      c.save();
      c.beginPath(); c.rect(F.x0, F.y0 - 2, F.x1 - F.x0, F.y1 - F.y0 + 4); c.clip();
      c.strokeStyle = color; c.lineWidth = width; c.setLineDash(dash || []); c.lineJoin = 'round';
      c.beginPath();
      arr.forEach((v, i) => { const y = Y(v); i ? c.lineTo(F.X(i), y) : c.moveTo(F.X(i), y); });
      c.stroke(); c.restore();
    }
    function draw() {
      if (!R) return;
      const a = C8.tail(R.ex, 20), b = C8.tail(R0.ex, 20);
      Mx[0].b.textContent = sci(a); Mx[1].b.textContent = sci(b); Mx[2].b.textContent = sci(R.eta[T - 1]);
      note.innerHTML = describe(a, b);
      const t = theme();
      const A = fit(cvE, 2.9, 7.2);
      if (A) {
        const F = frame(A, t, 'Learning rate η at each step'), c = A.c, top = 0.15;
        const Y = v => F.y1 - clamp(v, 0, top) / top * (F.y1 - F.y0);
        [0, 0.05, 0.1, 0.15].forEach(v => { hline(c, F.x0, F.x1, Y(v), rgba(t.ink2, v ? 0.2 : 0.7), 1); text(A, t, String(v), F.x0 - A.fs * 0.35, Y(v), t.ink2, 'right', 0.56, 500); });
        line(c, F, Y, R0.eta, t.b, 1.6, [5, 4]);
        line(c, F, Y, R.eta, t.a, 2.4);
      }
      const B = fit(cvL, 1.95, 11);
      if (B) {
        const F = frame(B, t, 'Excess loss J − J_min on all 40 points (log scale)'), c = B.c, lo = -4, hi = 1;
        const Y = v => F.y1 - (clamp(Math.log10(Math.max(v, 1e-12)), lo, hi) - lo) / (hi - lo) * (F.y1 - F.y0);
        for (let e = lo; e <= hi; e++) { hline(c, F.x0, F.x1, Y(Math.pow(10, e)), rgba(t.ink2, 0.2), 1); text(B, t, pow10(e), F.x0 - B.fs * 0.35, Y(Math.pow(10, e)), t.ink2, 'right', 0.56, 500); }
        line(c, F, Y, R0.ex, t.b, 1.6, [5, 4]);
        line(c, F, Y, R.ex, t.a, 2.4);
        const lx = F.x1 - B.fs * 9.2, ly = F.y0 + B.fs * 0.5;
        c.strokeStyle = t.a; c.lineWidth = 2.4; c.beginPath(); c.moveTo(lx, ly); c.lineTo(lx + B.fs * 1.5, ly); c.stroke();
        text(B, t, C8.SCHEDS[S.name].name.toLowerCase(), lx + B.fs * 1.8, ly, t.a, 'left', 0.6, 700);
        c.save(); c.strokeStyle = t.b; c.lineWidth = 1.6; c.setLineDash([5, 4]); c.beginPath(); c.moveTo(lx, ly + B.fs * 0.95); c.lineTo(lx + B.fs * 1.5, ly + B.fs * 0.95); c.stroke(); c.restore();
        text(B, t, 'constant η₀', lx + B.fs * 1.8, ly + B.fs * 0.95, t.b, 'left', 0.6, 700);
      }
    }
    layout();
    const ro = onWidth(el, draw);
    update();
    return { redraw: draw, onSlide: draw, destroy() { ro.disconnect(); } };
  };
})();
