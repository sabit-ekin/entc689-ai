/* Simulations for generalization and model selection: sections 4.5, 4.6 and 4.12 (loaded by Chapter 4) and 8.1 and 8.2 (Chapter 8).
     Widgets.c4bv       bias and variance made visible: many training sets, many polynomial fits, their average
     Widgets.c4lc       learning curves against training-set size for a simple and a complex model
     Widgets.c8dd       double descent: minimum-norm least squares on random Fourier features
     Widgets.c4cv       k-fold cross-validation, one split against many, and choosing a degree by cross-validation
     Widgets.c4reg      L1 against L2: constraint regions, loss contours and coefficient paths
     Widgets.c8dropout  a small network trained with dropout, weight decay and early stopping
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide(), play(), destroy() }.
   The math lives in plain functions on window.C9 so it can be tested without a DOM
   (in node: require this file; it exports C9). */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const HAS_DOM = typeof document !== 'undefined';
  const W = (root.Widgets = root.Widgets || {});
  const C9 = (root.C9 = {});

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
  const mean = a => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return a.length ? s / a.length : NaN; };
  // sample standard deviation (divides by n - 1)
  const sdev = a => {
    if (a.length < 2) return 0;
    const m = mean(a);
    let q = 0;
    for (let i = 0; i < a.length; i++) q += (a[i] - m) * (a[i] - m);
    return Math.sqrt(q / (a.length - 1));
  };
  const median = a => {
    const s = Array.prototype.slice.call(a).sort((x, y) => x - y), n = s.length;
    return n ? (n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2) : NaN;
  };
  Object.assign(C9, { mulberry32, gaussian, mean, sdev, median });

  /* ---------- linear algebra: Householder QR ----------
     Matrices are row-major Float64Arrays. qr() overwrites an m x n matrix (m >= n) with R in the
     upper triangle and the Householder vectors below the diagonal (leading 1 implied). */
  function qr(A, m, n) {
    const beta = new Float64Array(n);
    for (let k = 0; k < n; k++) {
      let s = 0;
      for (let i = k + 1; i < m; i++) s += A[i * n + k] * A[i * n + k];
      if (s === 0) continue;                      // nothing below the diagonal in this column
      const x0 = A[k * n + k], mu = Math.sqrt(x0 * x0 + s);
      const v0 = x0 <= 0 ? x0 - mu : -s / (x0 + mu);
      const b = 2 * v0 * v0 / (s + v0 * v0);
      for (let i = k + 1; i < m; i++) A[i * n + k] /= v0;
      beta[k] = b; A[k * n + k] = mu;
      for (let j = k + 1; j < n; j++) {
        let d = A[k * n + j];
        for (let i = k + 1; i < m; i++) d += A[i * n + k] * A[i * n + j];
        d *= b;
        A[k * n + j] -= d;
        for (let i = k + 1; i < m; i++) A[i * n + j] -= d * A[i * n + k];
      }
    }
    return beta;
  }
  function applyH(A, m, n, beta, v, k) {
    if (!beta[k]) return;
    let d = v[k];
    for (let i = k + 1; i < m; i++) d += A[i * n + k] * v[i];
    d *= beta[k];
    v[k] -= d;
    for (let i = k + 1; i < m; i++) v[i] -= d * A[i * n + k];
  }
  function qrApplyQT(A, m, n, beta, v) { for (let k = 0; k < n; k++) applyH(A, m, n, beta, v, k); }
  function qrApplyQ(A, m, n, beta, v) { for (let k = n - 1; k >= 0; k--) applyH(A, m, n, beta, v, k); }
  // a diagonal entry of R, kept away from zero so a rank-deficient matrix gives large numbers, not NaN
  function pivots(A, n) {
    let mx = 0;
    for (let k = 0; k < n; k++) mx = Math.max(mx, Math.abs(A[k * n + k]));
    const tiny = Math.max(mx * 1e-14, 1e-300);
    return k => { const d = A[k * n + k]; return Math.abs(d) < tiny ? (d < 0 ? -tiny : tiny) : d; };
  }
  // Least squares: the x that minimizes ||A x - b|| for an m x n matrix with m >= n.
  C9.lstsq = function (A0, m, n, b0) {
    const A = Float64Array.from(A0), b = Float64Array.from(b0), beta = qr(A, m, n), piv = pivots(A, n);
    qrApplyQT(A, m, n, beta, b);
    const x = new Float64Array(n);
    for (let i = n - 1; i >= 0; i--) {
      let s = b[i];
      for (let j = i + 1; j < n; j++) s -= A[i * n + j] * x[j];
      x[i] = s / piv(i);
    }
    return x;
  };
  /* Minimum-norm (ridge) least squares for an n x p feature matrix Phi (n examples, p features).
       lam = 0, p <= n : the ordinary least-squares solution
       lam = 0, p >  n : among all w with Phi w = y, the one with the smallest ||w||   (w = pinv(Phi) y)
       lam > 0         : the ridge solution, w = (Phi'Phi + lam I)^-1 Phi'y = Phi'(Phi Phi' + lam I)^-1 y
     Both routes use a QR factorization, so the Gram matrix is never formed. */
  C9.minNorm = function (Phi, n, p, y, lam) {
    lam = lam > 0 ? lam : 0;
    const r = Math.sqrt(lam);
    if (p <= n) {
      const m = n + (lam ? p : 0), A = new Float64Array(m * p), b = new Float64Array(m);
      A.set(Phi.subarray ? Phi.subarray(0, n * p) : Phi);
      for (let j = 0; lam && j < p; j++) A[(n + j) * p + j] = r;
      for (let i = 0; i < n; i++) b[i] = y[i];
      return C9.lstsq(A, m, p, b);
    }
    // p > n: factor B = [Phi' ; sqrt(lam) I] = Q R, solve R'z = y, then [w ; u] = Q [z ; 0]
    const m = p + (lam ? n : 0), B = new Float64Array(m * n);
    for (let i = 0; i < n; i++) for (let j = 0; j < p; j++) B[j * n + i] = Phi[i * p + j];
    for (let i = 0; lam && i < n; i++) B[(p + i) * n + i] = r;
    const beta = qr(B, m, n), piv = pivots(B, n), v = new Float64Array(m);
    for (let i = 0; i < n; i++) {
      let s = y[i];
      for (let j = 0; j < i; j++) s -= B[j * n + i] * v[j];
      v[i] = s / piv(i);
    }
    qrApplyQ(B, m, n, beta, v);
    return v.slice(0, p);
  };
  C9.matVec = function (A, m, n, x) {
    const out = new Float64Array(m);
    for (let i = 0; i < m; i++) { let s = 0; for (let j = 0; j < n; j++) s += A[i * n + j] * x[j]; out[i] = s; }
    return out;
  };

  /* ---------- the running example: y = sin(2 pi x) + noise on [0, 1], polynomial fits ---------- */
  C9.truth = x => Math.sin(2 * Math.PI * x);
  // n points, one in each of n equal slices of [0, 1], so every sample covers the interval
  C9.sample = function (n, sigma, rnd, g) {
    const x = new Float64Array(n), y = new Float64Array(n);
    for (let i = 0; i < n; i++) { x[i] = (i + rnd()) / n; y[i] = C9.truth(x[i]) + sigma * g(); }
    return { x, y };
  };
  // Legendre polynomials P_0..P_deg at t = 2x - 1: a well-conditioned basis for polynomials on [0, 1]
  function legendre(x, deg, out, off) {
    const t = 2 * x - 1;
    out[off] = 1;
    if (deg >= 1) out[off + 1] = t;
    for (let k = 2; k <= deg; k++) out[off + k] = ((2 * k - 1) * t * out[off + k - 1] - (k - 1) * out[off + k - 2]) / k;
  }
  // least-squares polynomial of degree deg (the minimum-norm one when there are fewer points than coefficients)
  C9.polyFit = function (xs, ys, deg, lam) {
    const n = xs.length, p = deg + 1, Phi = new Float64Array(n * p);
    for (let i = 0; i < n; i++) legendre(xs[i], deg, Phi, i * p);
    return C9.minNorm(Phi, n, p, ys, lam || 0);
  };
  const rowBuf = new Float64Array(64);
  C9.polyEval = function (c, x) {
    legendre(x, c.length - 1, rowBuf, 0);
    let s = 0;
    for (let k = 0; k < c.length; k++) s += c[k] * rowBuf[k];
    return s;
  };
  C9.mse = function (c, xs, ys) {
    let s = 0;
    for (let i = 0; i < xs.length; i++) { const d = C9.polyEval(c, xs[i]) - ys[i]; s += d * d; }
    return s / xs.length;
  };
  C9.grid = function (G) { const g = new Float64Array(G); for (let i = 0; i < G; i++) g[i] = (i + 0.5) / G; return g; };
  // expected squared error against fresh noisy targets, x uniform on [0, 1]
  C9.testError = function (c, sigma, gridX) {
    let s = 0;
    for (let i = 0; i < gridX.length; i++) { const d = C9.polyEval(c, gridX[i]) - C9.truth(gridX[i]); s += d * d; }
    return s / gridX.length + sigma * sigma;
  };

  /* ---------- bias and variance ----------
     preds: K arrays, each the predictions of one fit on the grid. Averages are over the grid.
       variance = spread of the K fits around their own average (divides by K - 1)
       bias^2   = (average fit - truth)^2, minus variance / K: the average of K fits still wobbles */
  C9.bvStats = function (preds, gridX, sigma) {
    const K = preds.length, G = gridX.length, avg = new Float64Array(G);
    if (!K) return { K, bias2: NaN, variance: NaN, noise: sigma * sigma, total: NaN, avg };
    let b2 = 0, v = 0;
    for (let j = 0; j < G; j++) {
      let s = 0;
      for (let k = 0; k < K; k++) s += preds[k][j];
      const m = s / K;
      avg[j] = m;
      let q = 0;
      for (let k = 0; k < K; k++) q += (preds[k][j] - m) * (preds[k][j] - m);
      v += K > 1 ? q / (K - 1) : 0;
      b2 += (m - C9.truth(gridX[j])) * (m - C9.truth(gridX[j]));
    }
    const variance = K > 1 ? v / G : NaN, bias2 = K > 1 ? Math.max(0, b2 / G - variance / K) : NaN;
    return { K, bias2, variance, noise: sigma * sigma, total: bias2 + variance + sigma * sigma, avg };
  };
  C9.predictGrid = function (c, gridX) {
    const out = new Float64Array(gridX.length);
    for (let j = 0; j < gridX.length; j++) out[j] = C9.polyEval(c, gridX[j]);
    return out;
  };
  // o = { deg, n, sigma, sets, seed, G }: fit `sets` fresh training sets and decompose the error
  C9.bvRun = function (o) {
    const rnd = mulberry32(o.seed || 1), g = gaussian(rnd), gridX = C9.grid(o.G || 50), preds = [];
    for (let k = 0; k < o.sets; k++) {
      const d = C9.sample(o.n, o.sigma, rnd, g);
      preds.push(C9.predictGrid(C9.polyFit(d.x, d.y, o.deg), gridX));
    }
    return C9.bvStats(preds, gridX, o.sigma);
  };

  /* ---------- learning curves against training-set size ----------
     For each n: the average training error and the average error on fresh data over `trials` training sets. */
  C9.learningCurve = function (o) {
    const rnd = mulberry32(o.seed || 1), g = gaussian(rnd), gridX = C9.grid(50), train = [], val = [];
    o.ns.forEach(n => {
      let a = 0, b = 0;
      for (let t = 0; t < o.trials; t++) {
        const d = C9.sample(n, o.sigma, rnd, g), c = C9.polyFit(d.x, d.y, o.deg);
        a += C9.mse(c, d.x, d.y); b += C9.testError(c, o.sigma, gridX);
      }
      train.push(a / o.trials); val.push(b / o.trials);
    });
    return { ns: o.ns.slice(), train, val };
  };

  /* ---------- double descent with random Fourier features ----------
     Inputs: n points near an even grid on [0, 1].   Feature j: cos(omega_j x + phase_j),
     omega_j ~ N(0, (1.5 n)^2), so the features can tell neighbouring points apart.
     A model with p features uses the first p of the bank, scaled by sqrt(2 / p).  */
  C9.ddTrial = function (n, sigma, seed, P) {
    const rnd = mulberry32(seed), g = gaussian(rnd);
    const x = new Float64Array(n), y = new Float64Array(n), om = new Float64Array(P), ph = new Float64Array(P);
    for (let i = 0; i < n; i++) x[i] = (i + 0.5 + 0.3 * (2 * rnd() - 1)) / n;
    for (let i = 0; i < n; i++) y[i] = C9.truth(x[i]) + sigma * g();
    for (let j = 0; j < P; j++) { om[j] = 1.5 * n * g(); ph[j] = 2 * Math.PI * rnd(); }
    return { n, sigma, x, y, om, ph };
  };
  C9.ddFeatures = function (T, xs, p) {
    const m = xs.length, s = Math.sqrt(2 / p), Phi = new Float64Array(m * p);
    for (let i = 0; i < m; i++) for (let j = 0; j < p; j++) Phi[i * p + j] = s * Math.cos(T.om[j] * xs[i] + T.ph[j]);
    return Phi;
  };
  // fit with p features and ridge lam; returns the weights, the training error and the test error
  C9.ddFit = function (T, p, lam, gridX) {
    const w = C9.minNorm(C9.ddFeatures(T, T.x, p), T.n, p, T.y, lam);
    const fitTr = C9.matVec(C9.ddFeatures(T, T.x, p), T.n, p, w);
    const fitTe = C9.matVec(C9.ddFeatures(T, gridX, p), gridX.length, p, w);
    let a = 0, b = 0, nw = 0;
    for (let i = 0; i < T.n; i++) a += (fitTr[i] - T.y[i]) * (fitTr[i] - T.y[i]);
    for (let i = 0; i < gridX.length; i++) { const d = fitTe[i] - C9.truth(gridX[i]); b += d * d; }
    for (let j = 0; j < p; j++) nw += w[j] * w[j];
    return { w, train: a / T.n, test: b / gridX.length + T.sigma * T.sigma, norm: Math.sqrt(nw), curve: fitTe };
  };
  // the feature counts to sweep: every count near n, sparser far away, up to 8 n
  C9.ddCounts = function (n) {
    const s = new Set();
    for (let p = 1; p <= Math.round(1.6 * n); p++) s.add(p);
    for (let f = 1.7; f <= 8.001; f *= 1.12) s.add(Math.round(f * n));
    [2, 3, 4, 6, 8].forEach(f => s.add(f * n));
    return Array.from(s).sort((a, b) => a - b);
  };
  // o = { n, sigma, lam, trials, seed }: median training and test error for every feature count
  C9.ddSweep = function (o) {
    const ps = C9.ddCounts(o.n), gridX = C9.grid(100), P = ps[ps.length - 1];
    const tr = ps.map(() => []), te = ps.map(() => []), nm = ps.map(() => []);
    for (let t = 0; t < o.trials; t++) {
      const T = C9.ddTrial(o.n, o.sigma, (o.seed || 1) * 1000 + t, P);
      ps.forEach((p, i) => { const f = C9.ddFit(T, p, o.lam, gridX); tr[i].push(f.train); te[i].push(f.test); nm[i].push(f.norm); });
    }
    return { ps, train: tr.map(median), test: te.map(median), norm: nm.map(median) };
  };

  /* ---------- cross-validation ---------- */
  C9.shuffle = function (n, rnd) {
    const idx = Array.from({ length: n }, (_, i) => i);
    for (let i = n - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)), t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
    return idx;
  };
  // k folds that partition 0..n-1; sizes differ by at most one
  C9.kfold = function (n, k, rnd) {
    const idx = C9.shuffle(n, rnd), folds = [];
    let start = 0;
    for (let f = 0; f < k; f++) { const size = Math.floor(n / k) + (f < n % k ? 1 : 0); folds.push(idx.slice(start, start + size)); start += size; }
    return folds;
  };
  const take = (a, idx) => { const o = new Float64Array(idx.length); for (let i = 0; i < idx.length; i++) o[i] = a[idx[i]]; return o; };
  // train on everything outside valIdx, return the fit and its error on valIdx
  C9.holdout = function (xs, ys, deg, valIdx) {
    const inVal = new Uint8Array(xs.length), trIdx = [];
    valIdx.forEach(i => { inVal[i] = 1; });
    for (let i = 0; i < xs.length; i++) if (!inVal[i]) trIdx.push(i);
    const c = C9.polyFit(take(xs, trIdx), take(ys, trIdx), deg);
    return { c, score: C9.mse(c, take(xs, valIdx), take(ys, valIdx)) };
  };
  C9.cvScores = function (xs, ys, deg, folds) {
    const scores = folds.map(f => C9.holdout(xs, ys, deg, f).score);
    return { scores, mean: mean(scores), sd: sdev(scores), se: sdev(scores) / Math.sqrt(scores.length) };
  };
  // `reps` different shuffles: the k-fold mean each time, and the score of one single split (the first fold) each time
  C9.cvRepeat = function (xs, ys, deg, k, reps, seed) {
    const rnd = mulberry32(seed), cv = [], single = [];
    for (let r = 0; r < reps; r++) {
      const folds = C9.kfold(xs.length, k, rnd), s = C9.cvScores(xs, ys, deg, folds);
      cv.push(s.mean); single.push(s.scores[0]);
    }
    return { cv, single };
  };
  // cross-validated error for each degree, the degree it picks, and the true test error of each degree
  C9.cvSelect = function (xs, ys, degs, folds, sigma) {
    const gridX = C9.grid(100);
    const rows = degs.map(d => {
      const s = C9.cvScores(xs, ys, d, folds), c = C9.polyFit(xs, ys, d);
      return { deg: d, mean: s.mean, se: s.se, train: C9.mse(c, xs, ys), test: C9.testError(c, sigma, gridX) };
    });
    let best = 0, bestT = 0;
    rows.forEach((r, i) => { if (r.mean < rows[best].mean) best = i; if (r.test < rows[bestT].test) bestT = i; });
    return { rows, best: rows[best].deg, bestTest: rows[bestT].deg };
  };

  /* ---------- L1 and L2 penalties ---------- */
  C9.soft = (z, t) => (z > t ? z - t : z < -t ? z + t : 0);
  // Two weights. Loss L(w) = 1/2 (w - c)' H (w - c), with H = [[h.a, h.b], [h.b, h.d]] and c the unpenalized minimum.
  C9.quad = (h, c, w) => { const u = w[0] - c[0], v = w[1] - c[1]; return 0.5 * (h.a * u * u + 2 * h.b * u * v + h.d * v * v); };
  // minimizer of L(w) + (lam / 2) ||w||^2
  C9.ridge2 = function (h, c, lam) {
    const r0 = h.a * c[0] + h.b * c[1], r1 = h.b * c[0] + h.d * c[1], a = h.a + lam, d = h.d + lam, det = a * d - h.b * h.b;
    return [(d * r0 - h.b * r1) / det, (a * r1 - h.b * r0) / det];
  };
  // minimizer of L(w) + lam ||w||_1, by coordinate descent (each coordinate has a closed form)
  C9.lasso2 = function (h, c, lam) {
    let w0 = c[0], w1 = c[1];
    for (let it = 0; it < 2000; it++) {
      const n0 = C9.soft(h.a * c[0] - h.b * (w1 - c[1]), lam) / h.a;
      const n1 = C9.soft(h.d * c[1] - h.b * (n0 - c[0]), lam) / h.d;
      const ch = Math.abs(n0 - w0) + Math.abs(n1 - w1);
      w0 = n0; w1 = n1;
      if (ch < 1e-14) break;
    }
    return [w0, w1];
  };
  /* A small regression for the coefficient paths: 60 examples, 6 standardized features.
     Features 0 and 1 are strongly correlated; only features 0, 1 and 2 matter. y is centered. */
  C9.regData = function (seed) {
    const n = 60, p = 6, rnd = mulberry32(seed || 3), g = gaussian(rnd), X = new Float64Array(n * p), y = new Float64Array(n);
    const truth = [2, -1.2, 0.8, 0, 0, 0];
    for (let i = 0; i < n; i++) {
      const z = [g(), g(), g(), g(), g(), g()];
      z[1] = 0.8 * z[0] + 0.6 * z[1];
      z[4] = 0.5 * z[2] + Math.sqrt(0.75) * z[4];
      for (let j = 0; j < p; j++) X[i * p + j] = z[j];
    }
    for (let j = 0; j < p; j++) {
      let s = 0, q = 0;
      for (let i = 0; i < n; i++) s += X[i * p + j];
      for (let i = 0; i < n; i++) { X[i * p + j] -= s / n; q += X[i * p + j] * X[i * p + j]; }
      const sd = Math.sqrt(q / n);
      for (let i = 0; i < n; i++) X[i * p + j] /= sd;
    }
    let my = 0;
    for (let i = 0; i < n; i++) { let s = g(); for (let j = 0; j < p; j++) s += truth[j] * X[i * p + j]; y[i] = s; my += s; }
    for (let i = 0; i < n; i++) y[i] -= my / n;
    return { n, p, X, y, truth };
  };
  // lasso: minimize (1 / 2n) ||y - X w||^2 + lam ||w||_1 by coordinate descent (columns have mean 0, variance 1)
  C9.lassoCD = function (D, lam, w0) {
    const n = D.n, p = D.p, X = D.X, w = w0 ? Float64Array.from(w0) : new Float64Array(p), r = Float64Array.from(D.y);
    for (let i = 0; i < n; i++) for (let j = 0; j < p; j++) r[i] -= X[i * p + j] * w[j];
    for (let it = 0; it < 5000; it++) {
      let ch = 0;
      for (let j = 0; j < p; j++) {
        let rho = 0, sq = 0;
        for (let i = 0; i < n; i++) { rho += X[i * p + j] * r[i]; sq += X[i * p + j] * X[i * p + j]; }
        const nw = C9.soft(rho / n + w[j] * sq / n, lam) / (sq / n), d = nw - w[j];
        if (d) { for (let i = 0; i < n; i++) r[i] -= d * X[i * p + j]; w[j] = nw; ch += Math.abs(d); }
      }
      if (ch < 1e-12) break;
    }
    return w;
  };
  // ridge: minimize (1 / 2n) ||y - X w||^2 + (lam / 2) ||w||^2
  C9.ridgeFit = (D, lam) => C9.minNorm(D.X, D.n, D.p, D.y, D.n * lam);
  // coefficient paths on a list of penalty strengths
  C9.paths = function (D, lams) {
    let w = null;
    const l1 = lams.slice().reverse().map(l => (w = C9.lassoCD(D, l, w))).reverse();
    return { lams, l1, l2: lams.map(l => C9.ridgeFit(D, l)) };
  };

  /* ---------- a small network with dropout, weight decay and early stopping ----------
     Layers: 2 inputs -> H ReLU -> H ReLU -> 1 sigmoid. Loss: mean binary cross-entropy.
     Inverted dropout: during training each hidden activation is zeroed with probability `rate`
     and the survivors are divided by (1 - rate); at test time nothing is dropped or scaled. */
  C9.moons = function (n, noise, seed) {
    const rnd = mulberry32(seed), g = gaussian(rnd), X = new Float64Array(2 * n), y = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const c = i % 2, t = Math.PI * rnd();
      X[2 * i] = (c ? 1 - Math.cos(t) : Math.cos(t)) + noise * g();
      X[2 * i + 1] = (c ? 0.5 - Math.sin(t) : Math.sin(t)) + noise * g();
      y[i] = c;
    }
    return { n, X, y };
  };
  C9.mlpInit = function (sizes, seed) {
    const g = gaussian(mulberry32(seed)), Ws = [], bs = [];
    for (let l = 1; l < sizes.length; l++) {
      const fi = sizes[l - 1], fo = sizes[l], Wl = new Float64Array(fo * fi), s = Math.sqrt(2 / fi);   // He initialization (8.2)
      for (let i = 0; i < Wl.length; i++) Wl[i] = s * g();
      Ws.push(Wl); bs.push(new Float64Array(fo));
    }
    return { sizes: sizes.slice(), W: Ws, b: bs };
  };
  C9.mlpCopy = net => ({ sizes: net.sizes.slice(), W: net.W.map(w => Float64Array.from(w)), b: net.b.map(b => Float64Array.from(b)) });
  // masks[l][i * H + j] multiplies hidden unit j of hidden layer l for example i: 0 (dropped) or 1 / (1 - rate) (kept)
  C9.makeMasks = function (net, m, rate, rnd) {
    if (!(rate > 0)) return null;
    const keep = 1 / (1 - rate), out = [];
    for (let l = 1; l < net.sizes.length - 1; l++) {
      const M = new Float64Array(m * net.sizes[l]);
      for (let i = 0; i < M.length; i++) M[i] = rnd() < rate ? 0 : keep;
      out.push(M);
    }
    return out;
  };
  // forward pass on m examples; returns the activations of every layer (last one: probabilities)
  C9.mlpForward = function (net, X, m, masks) {
    const L = net.W.length, acts = [X];
    for (let l = 0; l < L; l++) {
      const fi = net.sizes[l], fo = net.sizes[l + 1], Wl = net.W[l], bl = net.b[l], A = acts[l], O = new Float64Array(m * fo), last = l === L - 1;
      for (let i = 0; i < m; i++) {
        for (let j = 0; j < fo; j++) {
          let s = bl[j];
          const jo = j * fi, io = i * fi;
          for (let k = 0; k < fi; k++) s += Wl[jo + k] * A[io + k];
          O[i * fo + j] = last ? 1 / (1 + Math.exp(-s)) : (s > 0 ? s : 0);
        }
      }
      if (!last && masks) { const M = masks[l]; for (let i = 0; i < O.length; i++) O[i] *= M[i]; }
      acts.push(O);
    }
    return acts;
  };
  const bce = (p, y) => -(y ? Math.log(Math.max(p, 1e-12)) : Math.log(Math.max(1 - p, 1e-12)));
  // loss (plus (l2 / 2) * sum of squared weights when l2 > 0) and its gradient, by backpropagation (7.1)
  C9.mlpLossGrad = function (net, X, y, m, masks, l2) {
    const L = net.W.length, acts = C9.mlpForward(net, X, m, masks), out = acts[L];
    let loss = 0;
    for (let i = 0; i < m; i++) loss += bce(out[i], y[i]);
    loss /= m;
    const gW = net.W.map(w => new Float64Array(w.length)), gb = net.b.map(b => new Float64Array(b.length));
    let delta = new Float64Array(m);
    for (let i = 0; i < m; i++) delta[i] = (out[i] - y[i]) / m;          // sigmoid + cross-entropy
    for (let l = L - 1; l >= 0; l--) {
      const fi = net.sizes[l], fo = net.sizes[l + 1], A = acts[l], Wl = net.W[l], G = gW[l], g = gb[l];
      const prev = l > 0 ? new Float64Array(m * fi) : null;
      for (let i = 0; i < m; i++) {
        const io = i * fi;
        for (let j = 0; j < fo; j++) {
          const d = delta[i * fo + j];
          if (d === 0) continue;
          g[j] += d;
          const jo = j * fi;
          for (let k = 0; k < fi; k++) { G[jo + k] += d * A[io + k]; if (prev) prev[io + k] += d * Wl[jo + k]; }
        }
      }
      if (prev) {
        // through the dropout mask and the ReLU: a unit passes gradient only if it was kept and active
        const M = masks ? masks[l - 1] : null;
        for (let i = 0; i < prev.length; i++) prev[i] = A[i] > 0 ? prev[i] * (M ? M[i] : 1) : 0;
        delta = prev;
      }
    }
    if (l2 > 0) net.W.forEach((w, l) => { for (let i = 0; i < w.length; i++) { loss += 0.5 * l2 * w[i] * w[i]; gW[l][i] += l2 * w[i]; } });
    return { loss, gW, gb };
  };
  C9.mlpLoss = function (net, X, y, m) {
    const out = C9.mlpForward(net, X, m, null)[net.W.length];
    let loss = 0, ok = 0;
    for (let i = 0; i < m; i++) { loss += bce(out[i], y[i]); ok += (out[i] >= 0.5) === (y[i] >= 0.5) ? 1 : 0; }
    return { loss: loss / m, acc: ok / m };
  };
  C9.adamInit = net => ({ t: 0, mW: net.W.map(w => new Float64Array(w.length)), vW: net.W.map(w => new Float64Array(w.length)), mb: net.b.map(b => new Float64Array(b.length)), vb: net.b.map(b => new Float64Array(b.length)) });
  // one Adam step with decoupled weight decay (AdamW, 7.6): weights shrink by lr * wd * w, biases do not
  C9.adamStep = function (net, opt, grads, lr, wd) {
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    opt.t++;
    const c1 = 1 - Math.pow(b1, opt.t), c2 = 1 - Math.pow(b2, opt.t);
    const upd = (p, g, m, v, decay) => {
      for (let i = 0; i < p.length; i++) {
        m[i] = b1 * m[i] + (1 - b1) * g[i]; v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
        p[i] -= lr * (m[i] / c1) / (Math.sqrt(v[i] / c2) + eps) + (decay ? lr * wd * p[i] : 0);
      }
    };
    net.W.forEach((w, l) => upd(w, grads.gW[l], opt.mW[l], opt.vW[l], wd > 0));
    net.b.forEach((b, l) => upd(b, grads.gb[l], opt.mb[l], opt.vb[l], false));
  };
  /* o = { train, val, hidden, rate, wd, early, patience, lr, seed, maxIt, every }
     step(k) runs k full-batch updates. Every `every` updates the training and validation loss are
     recorded (both without dropout). With early stopping, training stops after `patience` checks
     without a new best validation loss, and the best weights are restored. */
  C9.trainer = function (o) {
    const H = o.hidden || 24, net = C9.mlpInit([2, H, H, 1], o.seed || 1), opt = C9.adamInit(net), rnd = mulberry32((o.seed || 1) + 77);
    const S = { net, it: 0, its: [], tr: [], va: [], best: Infinity, bestIt: 0, bestNet: null, wait: 0, stopped: false, done: false, masks: null, o };
    const every = o.every || 10, maxIt = o.maxIt || 1500;
    function record() {
      const a = C9.mlpLoss(net, o.train.X, o.train.y, o.train.n), b = C9.mlpLoss(net, o.val.X, o.val.y, o.val.n);
      S.its.push(S.it); S.tr.push(a.loss); S.va.push(b.loss); S.trAcc = a.acc; S.vaAcc = b.acc;
      if (b.loss < S.best - 1e-4) { S.best = b.loss; S.bestIt = S.it; S.wait = 0; S.bestNet = C9.mlpCopy(net); }
      else if (++S.wait >= (o.patience || 15) && o.early) {
        S.stopped = S.done = true;
        S.bestNet.W.forEach((w, l) => net.W[l].set(w)); S.bestNet.b.forEach((b2, l) => net.b[l].set(b2));
        const c = C9.mlpLoss(net, o.val.X, o.val.y, o.val.n);
        S.vaAcc = c.acc; S.trAcc = C9.mlpLoss(net, o.train.X, o.train.y, o.train.n).acc;
      }
    }
    S.step = function (k) {
      for (let i = 0; i < k && !S.done; i++) {
        S.masks = C9.makeMasks(net, o.train.n, o.rate || 0, rnd);
        const g = C9.mlpLossGrad(net, o.train.X, o.train.y, o.train.n, S.masks, 0);
        C9.adamStep(net, opt, g, o.lr || 0.03, o.wd || 0);
        S.it++;
        if (S.it % every === 0) record();
        if (S.it >= maxIt) S.done = true;
      }
      return S;
    };
    record();
    return S;
  };

  if (!HAS_DOM) { if (typeof module !== 'undefined' && module.exports) module.exports = C9; return; }

  /* =====================================================================
     DOM helpers
     ===================================================================== */
  const G = root.GD;
  const CSS = `
.c4c .bench-h b { flex: 0 1 auto; min-width: 0; }
.c4c-hint { flex: 1 1 18em; font: 400 .78em/1.4 var(--ui); color: var(--ink-2); }
.c4c canvas { outline: 1px solid var(--line); outline-offset: -1px; background: var(--surface); }
.c4c canvas[hidden], .c4c [hidden] { display: none; }
.c4c canvas.c4c-drag { cursor: grab; touch-action: none; }
.c4c .mini { margin: .5em 0 .2em; }
.c4c .mini:first-child { margin-top: 0; }
.c4c .metrics b { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.c4c-key { display: inline-flex; align-items: center; gap: .35em; margin-left: .9em; text-transform: none; letter-spacing: 0; font-weight: 600; white-space: nowrap; }
.c4c-key::before { content: ''; width: 1.3em; height: 0; border-top: .2em solid var(--k); }
.c4c-key.c4c-dash::before { border-top-style: dashed; }
.c4c-key.c4c-dot::before { width: .6em; height: .6em; border: 0; border-radius: 50%; background: var(--k); }
.c4c-note { font: 400 .8em/1.45 var(--ui); color: var(--ink-2); min-height: 4.2em; }
.c4c-note b { color: var(--ink); }
html.slides .bench[data-widget=c4bv] .c4c-note, html.slides .bench[data-widget=c4lc] .c4c-note { display: none; }
.c4c-seg .btn { flex: 1; }
.c4c-seg .btn[aria-pressed="true"] { background: var(--maroon); border-color: var(--maroon); color: var(--on-maroon); }
.c4c-check { display: flex; gap: .5em; align-items: center; font: 600 .82em var(--ui); cursor: pointer; }
.c4c-check input { accent-color: var(--maroon); width: 1.1em; height: 1.1em; margin: 0; }
table.c4c-t { width: 100%; border-collapse: collapse; font: 600 .78em/1.3 var(--ui); font-variant-numeric: tabular-nums; }
table.c4c-t th { font: 700 .82em var(--ui); letter-spacing: .06em; text-transform: uppercase; color: var(--ink-2); text-align: right; padding: .15em .35em; border-bottom: 1px solid var(--line); }
table.c4c-t th:first-child, table.c4c-t td:first-child { text-align: left; }
table.c4c-t td { padding: .18em .35em; border-bottom: 1px solid var(--line); text-align: right; font-family: var(--mono); }
table.c4c-t td:first-child { font-family: var(--ui); }
table.c4c-t td.c4c-zero { color: var(--maroon-ink); font-weight: 700; }
.c4c-sw { display: inline-block; width: 1.2em; height: .3em; border-radius: 2px; margin-right: .45em; vertical-align: middle; }
`;
  if (!document.getElementById('c4c-css')) {
    const s = document.createElement('style');
    s.id = 'c4c-css'; s.textContent = CSS;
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
  const mix = (c1, c2, f, a) => { const u = rgb(c1), v = rgb(c2); return `rgba(${(u[0] + (v[0] - u[0]) * f) | 0},${(u[1] + (v[1] - u[1]) * f) | 0},${(u[2] + (v[2] - u[2]) * f) | 0},${a})`; };
  // theme colors, read at draw time so both themes work
  const theme = () => ({
    ink: css('--ink'), ink2: css('--ink-2'), line: css('--line'), sunk: css('--sunk'), surface: css('--surface'),
    a: css('--maroon-ink'), b: css('--ink-blue'), good: css('--good'), warn: css('--warn'),
    font: css('--ui') || 'sans-serif', mono: css('--mono') || 'monospace'
  });
  const num = (v, d) => (isFinite(v) ? (Object.is(+v.toFixed(d), -0) ? 0 : v).toFixed(d).replace('-', '−') : (v !== v ? '–' : '∞'));
  // short form for numbers that span many orders of magnitude
  const sci = v => {
    if (v !== v) return '–';
    if (!isFinite(v)) return '∞';
    if (v === 0) return '0';
    const a = Math.abs(v);
    if (a >= 0.001 && a < 1000) return String(+v.toPrecision(3)).replace('-', '−');
    return v.toExponential(1).replace(/-/g, '−').replace('e+', 'e');
  };
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const key = (label, color, kind) => `<span class="c4c-key${kind ? ' c4c-' + kind : ''}" style="--k:var(${color})">${label}</span>`;

  let uid = 0, seq = 0;
  // header + two-column body; returns the visual column, the control panel and an id generator
  function shell(el, name, title, hint) {
    el.textContent = '';
    el.classList.add('c4c');
    const n = ++uid, id = s => `c4c${name}${n}-${s}`;
    const head = mk('div', 'bench-h'), b = mk('b');
    b.textContent = el.dataset.title || title;
    const hintEl = mk('span', 'c4c-hint', hint);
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
  function slider(ui, name, label, o, onInput) {
    const box = mk('div', 'ctl'), r = mk('div', 'r'), lab = mk('label', null, label), out = mk('output'), inp = mk('input');
    inp.type = 'range'; inp.id = ui.id(name);
    lab.htmlFor = inp.id; out.setAttribute('for', inp.id);
    inp.min = o.min; inp.max = o.max; inp.step = o.step; inp.value = o.value;
    const val = () => (o.step >= 1 ? Math.round(+inp.value) : +inp.value);      // whole-number sliders always give whole numbers
    const show = () => { out.textContent = o.fmt(val()); };
    inp.addEventListener('input', () => { show(); onInput(val()); });
    show();
    r.append(lab, out); box.append(r, inp); ui.panel.append(box);
    return { inp, box, show, set(v) { inp.value = v; show(); }, get: val, range(mn, mx) { inp.min = mn; inp.max = mx; } };
  }
  // a row of buttons where exactly one is pressed
  function segmented(ui, label, options, value, onChange) {
    const row = mk('div', 'btns c4c-seg');
    row.setAttribute('role', 'group'); row.setAttribute('aria-label', label);
    const bs = options.map(([v, txt]) => {
      const b = mk('button', 'btn');
      b.type = 'button'; b.textContent = txt; b.id = ui.id('s' + (++seq));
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
    const out = list.map(([txt, primary, fn]) => {
      const b = mk('button', 'btn' + (primary ? ' primary' : ''));
      b.type = 'button'; b.textContent = txt; b.id = ui.id('b' + (++seq));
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
  function checkbox(ui, name, label, checked, onChange) {
    const lab = mk('label', 'c4c-check'), inp = mk('input');
    inp.type = 'checkbox'; inp.id = ui.id(name); inp.checked = checked;
    inp.addEventListener('change', () => onChange(inp.checked));
    lab.append(inp, document.createTextNode(label));
    ui.panel.append(lab);
    return inp;
  }
  function noteBox(ui) {
    const n = mk('div', 'c4c-note');
    n.setAttribute('aria-live', 'polite');
    ui.panel.append(n);
    return n;
  }
  // Size a canvas (height = width / ratio, capped so it fits a slide) and clear it.
  // Returns null when the canvas is not laid out, so callers skip drawing.
  // slides are 16:9: the bias-variance and learning-curve canvases get a lower height cap there
  const onSlides = () => document.documentElement.classList.contains('slides');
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
  function vline(c, x, y0, y1, color, width, dash) {
    c.save();
    c.strokeStyle = color; c.lineWidth = width || 1; c.setLineDash(dash || []);
    c.beginPath(); c.moveTo(Math.round(x) + 0.5, y0); c.lineTo(Math.round(x) + 0.5, y1); c.stroke();
    c.restore();
  }
  function dot(c, x, y, r, fill, stroke) {
    c.beginPath(); c.arc(x, y, r, 0, 7);
    if (fill) { c.fillStyle = fill; c.fill(); }
    if (stroke) { c.strokeStyle = stroke; c.lineWidth = 1.2; c.stroke(); }
  }
  /* Axes for one plot inside box { x, y, w, h }. o = { title, right, x: [a, b], y: [a, b], logx, logy, xt, yt, xf, yf, left }
     Returns pixel mappers X, Y (values outside the range are clamped to the frame) and the frame corners. */
  function frame(A, t, box, o) {
    const c = A.c, fs = A.fs;
    const x0 = box.x + fs * (o.left || 2.5), x1 = box.x + box.w - fs * 0.6, y0 = box.y + fs * (o.title ? 1.45 : 0.5), y1 = box.y + box.h - fs * 1.3;
    const tx = o.logx ? Math.log10 : v => v, ty = o.logy ? v => Math.log10(Math.max(v, 1e-300)) : v => v;
    const ax = tx(o.x[0]), bx = tx(o.x[1]), ay = ty(o.y[0]), by = ty(o.y[1]);
    const X = v => x0 + (tx(v) - ax) / (bx - ax) * (x1 - x0);
    const Y = v => { const u = (ty(v) - ay) / (by - ay); return y1 - (u === u ? clamp(u, 0, 1) : 1) * (y1 - y0); };
    if (o.title) text(A, t, o.title, box.x + fs * 0.3, box.y + fs * 0.7, t.ink, 'left', 0.66, 700);
    if (o.right) text(A, t, o.right, x1, box.y + fs * 0.7, t.ink2, 'right', 0.58, 500);
    (o.yt || []).forEach(v => { hline(c, x0, x1, Y(v), rgba(t.ink2, 0.2), 1); text(A, t, (o.yf || String)(v), x0 - fs * 0.35, Y(v), t.ink2, 'right', 0.56, 500); });
    (o.xt || []).forEach(v => text(A, t, (o.xf || String)(v), X(v), y1 + fs * 0.62, t.ink2, 'center', 0.56, 500));
    c.save(); c.strokeStyle = rgba(t.ink2, 0.8); c.lineWidth = 1;
    c.beginPath(); c.moveTo(Math.round(x0) + 0.5, y0); c.lineTo(Math.round(x0) + 0.5, Math.round(y1) + 0.5); c.lineTo(x1, Math.round(y1) + 0.5); c.stroke(); c.restore();
    return { X, Y, x0, x1, y0, y1 };
  }
  // a polyline through (xs[i], ys[i]) in plot coordinates, clipped to the frame
  function line(c, F, xs, ys, color, width, dash, n) {
    n = n == null ? xs.length : n;
    if (n < 1) return;
    c.save();
    c.beginPath(); c.rect(F.x0, F.y0 - 1, F.x1 - F.x0, F.y1 - F.y0 + 2); c.clip();
    c.strokeStyle = color; c.lineWidth = width || 2; c.setLineDash(dash || []); c.lineJoin = 'round';
    c.beginPath();
    for (let i = 0; i < n; i++) { const px = F.X(xs[i]), py = F.Y(ys[i]); i ? c.lineTo(px, py) : c.moveTo(px, py); }
    c.stroke();
    c.restore();
  }
  function onWidth(el, fn) {
    if (!root.ResizeObserver) return { disconnect() {} };
    let last = -1;
    const ro = new ResizeObserver(() => { const w = el.clientWidth; if (w !== last) { last = w; fn(); } });
    ro.observe(el);
    return ro;
  }
  // a repeating step that stops itself when the widget is hidden
  function ticker(el, ms, fn) {
    let id = 0;
    const T = {
      get on() { return !!id; },
      start() { if (!id) id = setInterval(() => { if (!el.offsetParent || fn() === false) T.stop(); }, ms); },
      stop() { if (id) { clearInterval(id); id = 0; if (T.onStop) T.onStop(); } }
    };
    return T;
  }
  const pow10 = e => (e === 0 ? '1' : e === 1 ? '10' : e === 2 ? '100' : '1e' + String(e).replace('-', '−'));
  const fineX = C9.grid(120);
  const truthY = Array.from(fineX, C9.truth);
  // the running example on a small canvas: truth (dashed), points, fitted curves
  function drawData(A, t, F, o) {
    const c = A.c;
    line(c, F, fineX, truthY, t.ink2, 1.4, [5, 4]);
    (o.curves || []).forEach(k => line(c, F, k.x || fineX, k.y, k.color, k.width || 2.2, k.dash));
    const r = Math.max(2.4, A.fs * 0.2);
    (o.points || []).forEach(p => { for (let i = 0; i < p.x.length; i++) dot(c, F.X(p.x[i]), F.Y(p.y[i]), p.r || r, p.fill, p.stroke); });
  }

  /* =====================================================================
     1. Bias and variance: many training sets, many fits
     ===================================================================== */
  W.c4bv = function (el) {
    const ui = shell(el, 'bv', 'Bias and variance',
      'Each faint curve is the same model fitted to a fresh noisy sample of the dashed curve. Bias is how far their average sits from the truth. Variance is how much they scatter.');
    const cv = canvas('The true curve, one fitted polynomial per training set, and the average of the fits');
    const cv2 = canvas('Squared bias, variance, noise and their sum for every polynomial degree');
    ui.vis.append(mk('div', 'mini', 'Fits' + key('one fit per training set', '--maroon-ink') + key('newest', '--ink-blue') + key('truth', '--ink-2', 'dash')), cv,
      mk('div', 'mini', 'Against degree' + key('bias²', '--p-gold') + key('variance', '--p-purple') + key('noise', '--ink-2', 'dash') + key('sum', '--p-teal')), cv2);
    const gridX = C9.grid(80), gT = Array.from(gridX, C9.truth), MAXD = 10;
    const S = { deg: clamp(Math.round(+el.dataset.degree || 1), 0, MAXD), n: 25, sigma: 0.3, seeds: [], fits: [], stats: null, ref: [], next: 1 };
    slider(ui, 'd', 'Polynomial degree', { min: 0, max: MAXD, step: 1, value: S.deg, fmt: v => v + ' (' + (v + 1) + ' parameters)' }, v => { S.deg = v; refit(); draw(); });
    slider(ui, 'n', 'Training-set size n', { min: 10, max: 80, step: 5, value: S.n, fmt: v => String(v) }, v => { S.n = v; refit(); reference(); draw(); });
    slider(ui, 's', 'Noise σ', { min: 0, max: 0.6, step: 0.05, value: S.sigma, fmt: v => num(v, 2) }, v => { S.sigma = v; refit(); reference(); draw(); });
    buttons(ui, [['New training set', true, () => { T.stop(); add(1); draw(); }], ['Draw 50', false, () => play()], ['Clear', false, () => { T.stop(); S.seeds = []; refit(); draw(); }]]);
    const cvB = canvas('Bars for squared bias, variance and noise, estimated from the fits drawn so far');
    const boxB = mk('div');
    boxB.append(mk('div', 'mini', 'Estimated from your fits'), cvB);
    ui.panel.append(boxB);
    const note = noteBox(ui);
    function one(seed) {
      const rnd = mulberry32(seed), d = C9.sample(S.n, S.sigma, rnd, gaussian(rnd));
      return { d, pred: C9.predictGrid(C9.polyFit(d.x, d.y, S.deg), gridX) };
    }
    function stats() { S.stats = C9.bvStats(S.fits.map(f => f.pred), gridX, S.sigma); }
    function refit() { S.fits = S.seeds.map(one); stats(); }
    function add(k) {
      for (let i = 0; i < k && S.seeds.length < 400; i++) { const seed = 500 + S.next++; S.seeds.push(seed); S.fits.push(one(seed)); }
      stats();
    }
    // the reference curves: 150 training sets for every degree (changes only with n and σ)
    function reference() { S.ref = []; for (let d = 0; d <= MAXD; d++) S.ref.push(C9.bvRun({ deg: d, n: S.n, sigma: S.sigma, sets: 150, seed: 7, G: 50 })); }
    function drawBars(t) {
      const A = fit(cvB, 4.4, 4.2);
      if (!A) return;
      const c = A.c, fs = A.fs, st = S.stats, rows = [['bias²', st.bias2, css('--p-gold')], ['variance', st.variance, css('--p-purple')], ['noise σ²', st.noise, t.ink2]];
      const x0 = fs * 4.6, x1 = A.w - fs * 3.6, top = 0.5, rh = A.h / 3;
      rows.forEach(([lab, v, col], i) => {
        const y = rh * (i + 0.5);
        text(A, t, lab, x0 - fs * 0.5, y, t.ink, 'right', 0.66, 600);
        c.fillStyle = rgba(t.ink2, 0.12); c.fillRect(x0, y - rh * 0.3, x1 - x0, rh * 0.6);
        if (v === v) {
          c.fillStyle = col; c.fillRect(x0, y - rh * 0.3, Math.max(1, clamp(v / top, 0, 1) * (x1 - x0)), rh * 0.6);
          if (v > top) { c.fillStyle = t.warn; c.beginPath(); c.moveTo(x1 + fs * 0.45, y); c.lineTo(x1, y - rh * 0.3); c.lineTo(x1, y + rh * 0.3); c.closePath(); c.fill(); }
        }
        text(A, t, v === v ? sci(v) : '–', A.w - fs * 0.3, y, t.ink, 'right', 0.66, 700);
      });
    }
    function draw() {
      const st = S.stats, K = S.fits.length;
      note.innerHTML = K < 2 ? 'Draw at least two training sets: variance is a spread, and one fit has none.'
        : `From your <b>${K}</b> fits: ${sci(st.bias2)} + ${sci(st.variance)} + ${sci(st.noise)} = <b>${sci(st.total)}</b>, the expected squared error on a new point. ` +
          (st.bias2 > 2 * st.variance ? '<b>Bias dominates:</b> the fits agree with each other and are wrong together.' : st.variance > 2 * st.bias2 && st.variance > 0.5 * st.noise ? '<b>Variance dominates:</b> the average is right, but any single fit is far from it.' : 'Bias and variance are both small next to the noise.');
      const t = theme();
      drawBars(t);
      const A = fit(cv, 2.1, onSlides() ? 7 : 9.5);
      if (A) {
        const F = frame(A, t, { x: 0, y: 0, w: A.w, h: A.h }, { x: [0, 1], y: [-2, 2], yt: [-1, 0, 1], xt: [0, 0.5, 1], left: 1.8 });
        const c = A.c, from = Math.max(0, K - 150), alpha = clamp(7 / Math.max(1, K - from), 0.07, 0.55);
        line(c, F, gridX, gT, t.ink2, 1.6, [6, 5]);
        for (let k = from; k < K - 1; k++) line(c, F, gridX, S.fits[k].pred, rgba(t.a, alpha), 1.1);
        if (K) {
          const last = S.fits[K - 1];
          line(c, F, gridX, last.pred, t.b, 1.6);
          for (let i = 0; i < last.d.x.length; i++) dot(c, F.X(last.d.x[i]), F.Y(last.d.y[i]), Math.max(2, A.fs * 0.16), rgba(t.b, 0.75));
          if (K > 1) line(c, F, gridX, st.avg, t.a, 3);
        }
        text(A, t, K + (K === 1 ? ' training set' : ' training sets') + (K > 1 ? ' · bold: average fit' : ''), F.x1 - A.fs * 0.3, F.y0 + A.fs * 0.6, t.ink2, 'right', 0.6, 600);
      }
      const B = fit(cv2, 2.9, onSlides() ? 5.4 : 6.8);
      if (B && S.ref.length) {
        const F = frame(B, t, { x: 0, y: 0, w: B.w, h: B.h }, { x: [0, MAXD], y: [0, 0.6], yt: [0, 0.2, 0.4, 0.6], xt: [0, 2, 4, 6, 8, 10], left: 1.8 });
        const c = B.c, ds = S.ref.map((_, d) => d);
        vline(c, F.X(S.deg), F.y0, F.y1, t.ink, 1, [3, 3]);
        line(c, F, ds, S.ref.map(r => r.noise), t.ink2, 1.4, [5, 4]);
        line(c, F, ds, S.ref.map(r => r.bias2), css('--p-gold'), 2.2);
        line(c, F, ds, S.ref.map(r => r.variance), css('--p-purple'), 2.2);
        line(c, F, ds, S.ref.map(r => r.total), css('--p-teal'), 2.6);
        let best = 0;
        S.ref.forEach((r, d) => { if (r.total < S.ref[best].total) best = d; });
        dot(c, F.X(best), F.Y(S.ref[best].total), Math.max(3, B.fs * 0.26), t.surface, css('--p-teal'));
        text(B, t, 'lowest sum: degree ' + best, F.x1 - B.fs * 0.3, F.y0 + B.fs * 0.5, t.ink2, 'right', 0.58, 600);
        const r = S.ref[S.deg];
        [[r.bias2, css('--p-gold')], [r.variance, css('--p-purple')], [r.total, css('--p-teal')]].forEach(([v, col]) => dot(c, F.X(S.deg), F.Y(v), Math.max(2.4, B.fs * 0.2), col));
      }
    }
    const T = ticker(el, 40, () => { add(2); draw(); return --T.left > 0; });
    function play() {
      T.stop();
      if (reduced()) { add(50); return draw(); }
      T.left = 25; T.start();
    }
    add(20); reference();
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, play, destroy() { T.stop(); ro.disconnect(); } };
  };

  /* =====================================================================
     2. Learning curves against training-set size
     ===================================================================== */
  W.c4lc = function (el) {
    const ui = shell(el, 'lc', 'Learning curves against training-set size',
      'Average training and validation error of two models as the training set grows. The dashed line is the noise floor σ²: no model can average below it on new data.');
    const cv = canvas('Two plots of training and validation error against training-set size: a straight line on the left, a high-degree polynomial on the right');
    ui.vis.append(mk('div', 'mini', 'Error against n' + key('training', '--p-blue') + key('validation', '--p-rose') + key('noise floor', '--ink-2', 'dash')), cv);
    const NS = [12, 15, 20, 25, 30, 40, 50, 65, 80, 100, 130, 160, 200, 250, 320];
    const S = { i: 2, sigma: 0.3, deg: 9, seed: 1, R: null, d: null, fits: null };
    const sN = slider(ui, 'n', 'Training-set size n', { min: 0, max: NS.length - 1, step: 1, value: S.i, fmt: v => String(NS[v]) }, v => { T.stop(); S.i = v; sampleFit(); draw(); });
    slider(ui, 'd', 'Degree of the complex model', { min: 4, max: 10, step: 1, value: S.deg, fmt: v => String(v) }, v => { S.deg = v; compute(); draw(); });
    slider(ui, 's', 'Noise σ', { min: 0.05, max: 0.6, step: 0.05, value: S.sigma, fmt: v => num(v, 2) }, v => { S.sigma = v; compute(); draw(); });
    const [bPlay] = buttons(ui, [['Grow the training set', true, () => play()], ['New data', false, () => { S.seed++; compute(); draw(); }]]);
    const cvF = canvas('One training set of the chosen size with the straight-line fit and the polynomial fit');
    ui.vis.append(mk('div', 'mini', 'One training set of this size' + key('line', '--p-teal') + key('polynomial', '--p-purple') + key('truth', '--ink-2', 'dash')), cvF);
    const Mx = metrics(ui, ['Gap, line', 'Gap, polynomial', 'Noise floor']);
    const note = noteBox(ui);
    function sampleFit() {
      const rnd = mulberry32(900 + S.seed), d = C9.sample(NS[S.i], S.sigma, rnd, gaussian(rnd));
      S.d = d; S.fits = [1, S.deg].map(g => C9.predictGrid(C9.polyFit(d.x, d.y, g), fineX));
    }
    function compute() {
      S.R = [1, S.deg].map(g => C9.learningCurve({ deg: g, sigma: S.sigma, ns: NS, trials: 40, seed: 40 + S.seed }));
      sampleFit();
    }
    function draw() {
      const n = NS[S.i], s2 = S.sigma * S.sigma, R = S.R, gap = R.map(r => r.val[S.i] - r.train[S.i]);
      Mx[0].b.textContent = sci(gap[0]); Mx[1].b.textContent = sci(gap[1]); Mx[2].b.textContent = sci(s2);
      const hi = R[0].train[S.i] - s2;
      note.innerHTML = `<b>Line, n = ${n}:</b> training ${sci(R[0].train[S.i])}, validation ${sci(R[0].val[S.i])}, both about ${sci(hi)} above the noise floor. High bias: more data does not fix it.<br>` +
        `<b>Degree ${S.deg}:</b> training ${sci(R[1].train[S.i])}, validation ${sci(R[1].val[S.i])}. ` +
        (gap[1] > s2 ? 'A wide gap: high variance. Watch it close as n grows.' : gap[1] > 0.25 * s2 ? 'The gap is closing: more data is curing the variance.' : 'The two curves have met near the noise floor.');
      const t = theme(), cTr = css('--p-blue'), cVa = css('--p-rose'), cLine = css('--p-teal'), cPoly = css('--p-purple');   // training blue, validation rose, as in the static figure
      const A = fit(cv, 2, onSlides() ? 10 : 11.5);
      if (A) {
        const c = A.c, w2 = A.w / 2;
        [['Straight line (2 parameters)', R[0]], ['Degree ' + S.deg + ' (' + (S.deg + 1) + ' parameters)', R[1]]].forEach(([title, r], k) => {
          const F = frame(A, t, { x: k * w2, y: 0, w: w2, h: A.h }, { title, right: 'n, log scale', x: [NS[0], NS[NS.length - 1]], y: [0, 0.6], logx: true, yt: [0, 0.2, 0.4, 0.6], xt: [12, 30, 80, 320], left: 2 });
          hline(c, F.x0, F.x1, F.Y(s2), t.ink2, 1.4, [5, 4]);
          vline(c, F.X(n), F.y0, F.y1, t.ink, 1, [3, 3]);
          line(c, F, NS, r.train, cTr, 2.6); line(c, F, NS, r.val, cVa, 2.6);
          dot(c, F.X(n), F.Y(r.train[S.i]), Math.max(2.6, A.fs * 0.22), cTr); dot(c, F.X(n), F.Y(r.val[S.i]), Math.max(2.6, A.fs * 0.22), cVa);
          if (r.val[S.i] > 0.6) text(A, t, 'validation ' + sci(r.val[S.i]) + ' ↑', F.X(n) + A.fs * 0.4, F.y0 + A.fs * 0.5, cVa, 'left', 0.58, 700);
        });
        vline(c, w2, A.fs * 0.3, A.h - A.fs * 0.3, t.line, 1);
      }
      const B = fit(cvF, 4, onSlides() ? 3.6 : 5.4);
      if (B) {
        const F = frame(B, t, { x: 0, y: 0, w: B.w, h: B.h }, { x: [0, 1], y: [-2, 2], yt: [-1, 0, 1], left: 1.8 });
        drawData(B, t, F, { curves: [{ y: S.fits[0], color: cLine }, { y: S.fits[1], color: cPoly }], points: [{ x: S.d.x, y: S.d.y, fill: rgba(t.ink, 0.7), r: Math.max(1.6, B.fs * (n > 100 ? 0.09 : 0.16)) }] });
      }
    }
    const T = ticker(el, 320, () => { if (S.i >= NS.length - 1) return false; S.i++; sN.set(S.i); sampleFit(); draw(); return S.i < NS.length - 1; });
    T.onStop = () => { bPlay.textContent = 'Grow the training set'; };
    function play() {
      if (T.on) return T.stop();
      if (reduced()) { S.i = NS.length - 1; sN.set(S.i); sampleFit(); return draw(); }
      S.i = 0; sN.set(0); sampleFit(); draw();
      bPlay.textContent = 'Pause'; T.start();
    }
    compute();
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, play, destroy() { T.stop(); ro.disconnect(); } };
  };

  /* =====================================================================
     3. Double descent: minimum-norm least squares on random features
     ===================================================================== */
  W.c8dd = function (el) {
    const ui = shell(el, 'dd', 'Double descent',
      'Least squares on p random cosine features with n training points. With more features than points, the solver returns the interpolating solution with the smallest weights.');
    const cvF = canvas('Training points, the true curve and the fitted function for the chosen number of features');
    const cvE = canvas('Training and test error against the number of features, with the interpolation threshold marked');
    ui.vis.append(mk('div', 'mini', 'The fit' + key('model', '--maroon-ink') + key('truth', '--ink-2', 'dash')), cvF,
      mk('div', 'mini', 'Median error over 15 random draws (log scales)' + key('training', '--maroon-ink') + key('test', '--ink-blue')), cvE);
    const LAMS = [0, 1e-6, 1e-4, 1e-2, 1e-1], gridX = C9.grid(200), gT = Array.from(gridX, C9.truth);
    const S = { n: 20, sigma: 0.3, li: 0, seed: 1, pi: 0, R: null, T0: null, f: null };
    const sP = slider(ui, 'p', 'Number of features p', { min: 0, max: 1, step: 1, value: 0, fmt: v => (S.R ? S.R.ps[v] + ' (' + num(S.R.ps[v] / S.n, 2) + ' n)' : '') }, v => { T.stop(); S.pi = v; fitOne(); draw(); });
    slider(ui, 'n', 'Training points n', { min: 12, max: 30, step: 2, value: S.n, fmt: v => String(v) }, v => { const ratio = S.R.ps[S.pi] / S.n; S.n = v; compute(ratio); draw(); });
    slider(ui, 's', 'Noise σ', { min: 0.05, max: 0.5, step: 0.05, value: S.sigma, fmt: v => num(v, 2) }, v => { S.sigma = v; compute(); draw(); });
    slider(ui, 'l', 'Ridge penalty λ', { min: 0, max: LAMS.length - 1, step: 1, value: 0, fmt: v => (v ? '1e' + Math.round(Math.log10(LAMS[v])) : 'off (λ = 0)').replace('-', '−') }, v => { S.li = v; compute(); draw(); });
    const [bPlay] = buttons(ui, [['Sweep p', true, () => play()], ['New data', false, () => { S.seed++; compute(); draw(); }]]);
    const Mx = metrics(ui, ['Train MSE', 'Test MSE', 'Weight norm ‖w‖']);
    const note = noteBox(ui);
    function fitOne() { S.f = C9.ddFit(S.T0, S.R.ps[S.pi], LAMS[S.li], gridX); }
    function compute(ratio) {
      S.R = C9.ddSweep({ n: S.n, sigma: S.sigma, lam: LAMS[S.li], trials: 15, seed: S.seed });
      const ps = S.R.ps;
      S.T0 = C9.ddTrial(S.n, S.sigma, S.seed * 1000, ps[ps.length - 1]);
      if (ratio != null) { let b = 0; ps.forEach((p, i) => { if (Math.abs(p - ratio * S.n) < Math.abs(ps[b] - ratio * S.n)) b = i; }); S.pi = b; }
      S.pi = clamp(S.pi, 0, ps.length - 1);
      sP.range(0, ps.length - 1); sP.set(S.pi);
      fitOne();
    }
    function draw() {
      const R = S.R, ps = R.ps, p = ps[S.pi], n = S.n, lam = LAMS[S.li];
      sP.show();
      Mx[0].b.textContent = sci(R.train[S.pi] < 1e-12 ? 0 : R.train[S.pi]); Mx[1].b.textContent = sci(R.test[S.pi]); Mx[2].b.textContent = sci(R.norm[S.pi]);
      note.innerHTML = (p < n ? `<b>Under-parameterized (p &lt; n).</b> ${p} features cannot pass through ${n} noisy points, so some training error remains. The classical U-shaped curve lives here.`
        : p === n ? `<b>Interpolation threshold (p = n).</b> Exactly one set of weights fits all ${n} points${lam ? '' : ', noise included, and it needs enormous weights'}.`
          : `<b>Over-parameterized (p &gt; n).</b> Infinitely many weight vectors fit the data${lam ? ' when λ = 0' : ''}. The solver picks the one with the smallest norm, and that norm shrinks as p grows.`) +
        (lam ? ` With λ = ${LAMS[S.li]} the fit no longer interpolates and the peak at p = n is flattened.` : '');
      const t = theme();
      const A = fit(cvF, 2.9, 7);
      if (A) {
        const F = frame(A, t, { x: 0, y: 0, w: A.w, h: A.h }, { x: [0, 1], y: [-2.4, 2.4], yt: [-2, 0, 2], left: 1.8 });
        line(A.c, F, gridX, gT, t.ink2, 1.4, [5, 4]);
        line(A.c, F, gridX, S.f.curve, t.a, 2.2);
        for (let i = 0; i < n; i++) dot(A.c, F.X(S.T0.x[i]), F.Y(S.T0.y[i]), Math.max(2.4, A.fs * 0.2), t.ink, t.surface);
        text(A, t, 'one draw: test MSE ' + sci(S.f.test), F.x1 - A.fs * 0.3, F.y0 + A.fs * 0.55, t.ink2, 'right', 0.58, 600);
      }
      const B = fit(cvE, 2.2, 9.6);
      if (B) {
        const c = B.c, pm = ps[ps.length - 1];
        const F = frame(B, t, { x: 0, y: 0, w: B.w, h: B.h }, { x: [1, pm], y: [1e-3, 100], logx: true, logy: true, yt: [1e-3, 1e-2, 0.1, 1, 10, 100], yf: v => pow10(Math.round(Math.log10(v))), xt: [1, n, 2 * n, 4 * n, 8 * n], xf: v => (v === 1 ? '1' : v === n ? 'n = ' + n : (v / n) + 'n'), left: 2.6 });
        c.fillStyle = rgba(t.ink2, 0.07); c.fillRect(F.X(n), F.y0, F.x1 - F.X(n), F.y1 - F.y0);
        vline(c, F.X(n), F.y0, F.y1, t.warn, 1.5, [5, 4]);
        text(B, t, 'p < n', (F.x0 + F.X(n)) / 2, F.y0 + B.fs * 0.5, t.ink2, 'center', 0.58, 600);
        text(B, t, 'p > n: interpolates', (F.X(n) + F.x1) / 2, F.y0 + B.fs * 0.5, t.ink2, 'center', 0.58, 600);
        line(c, F, ps, R.train, t.a, 2.2); line(c, F, ps, R.test, t.b, 2.4);
        hline(c, F.x0, F.x1, F.Y(S.sigma * S.sigma), rgba(t.ink2, 0.8), 1, [2, 3]);
        text(B, t, 'noise σ²', F.x0 + B.fs * 0.3, F.Y(S.sigma * S.sigma) - B.fs * 0.45, t.ink2, 'left', 0.54, 500);
        vline(c, F.X(p), F.y0, F.y1, t.ink, 1, [3, 3]);
        dot(c, F.X(p), F.Y(R.train[S.pi]), Math.max(2.6, B.fs * 0.22), t.a); dot(c, F.X(p), F.Y(R.test[S.pi]), Math.max(2.6, B.fs * 0.22), t.b);
      }
    }
    const T = ticker(el, 70, () => { if (S.pi >= S.R.ps.length - 1) return false; S.pi++; sP.set(S.pi); fitOne(); draw(); return S.pi < S.R.ps.length - 1; });
    T.onStop = () => { bPlay.textContent = 'Sweep p'; };
    function play() {
      if (T.on) return T.stop();
      if (reduced()) { S.pi = S.R.ps.length - 1; sP.set(S.pi); fitOne(); return draw(); }
      S.pi = 0; sP.set(0); fitOne(); draw();
      bPlay.textContent = 'Pause'; T.start();
    }
    compute(0.6);
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, play, destroy() { T.stop(); ro.disconnect(); } };
  };

  /* =====================================================================
     4. k-fold cross-validation (data-mode="folds" or "select")
     ===================================================================== */
  W.c4cv = function (el) {
    const ui = shell(el, 'cv', 'k-fold cross-validation', '');
    const N = 40, SIG = 0.3, KS = [2, 3, 4, 5, 8, 10, 20, 40], REPS = 60, DEGS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    const cvR = canvas('The dataset as a row of blocks, repeated once per fold, with the validation fold of each round highlighted');
    const cvD = canvas('Dot plot: the score of one validation split against the k-fold average, each over 60 different shuffles');
    const cvS = canvas('Cross-validated error, training error and true test error for each polynomial degree');
    const capR = mk('div', 'mini', 'Rounds' + key('training', '--p-teal', 'dot') + key('validation', '--p-gold', 'dot'));
    const capD = mk('div', 'mini', '60 different shuffles of the same data');
    const capS = mk('div', 'mini', 'Error against degree' + key('cross-validation ± 1 SE', '--ink-blue') + key('training', '--p-teal') + key('true test error', '--p-rose', 'dash'));
    ui.vis.append(capR, cvR, capD, cvD, capS, cvS);
    const S = { mode: el.dataset.mode === 'select' ? 'select' : 'folds', ki: 3, deg: 3, seedD: 2, seedS: 1, f: 0, shown: 0, d: null, folds: null, sc: null, rep: null, sel: null, cur: null };
    segmented(ui, 'What to show', [['folds', 'The folds'], ['select', 'Choose a degree']], S.mode, v => { T.stop(); S.mode = v; layout(); compute(); draw(); });
    slider(ui, 'k', 'Number of folds k', { min: 0, max: KS.length - 1, step: 1, value: S.ki, fmt: v => KS[v] + (KS[v] === N ? ' (leave-one-out)' : '') }, v => { T.stop(); S.ki = v; S.f = 0; compute(); draw(); });
    const sD = slider(ui, 'd', 'Polynomial degree', { min: 0, max: 10, step: 1, value: S.deg, fmt: v => String(v) }, v => { T.stop(); S.deg = v; compute(); draw(); });
    const [bPlay, bNext] = buttons(ui, [['Run the folds', true, () => play()], ['Next fold', false, () => { T.stop(); S.f = (S.f + 1) % KS[S.ki]; S.shown = KS[S.ki]; current(); draw(); }],
      ['Reshuffle', false, () => { T.stop(); S.seedS++; S.f = 0; compute(); draw(); }], ['New data', false, () => { T.stop(); S.seedD++; S.f = 0; compute(); draw(); }]]);
    const cvF = canvas('The data with the model fitted to the training folds; validation points are highlighted');
    const boxF = mk('div'), capF = mk('div', 'mini');
    boxF.append(capF, cvF);
    ui.panel.append(boxF);
    const Mx = metrics(ui, ['', '', '']);
    const note = noteBox(ui);
    note.classList.add('notes-only');           // the slide keeps the controls and the numbers
    function layout() {
      const sel = S.mode === 'select';
      [capR, cvR, capD, cvD].forEach(e => { e.hidden = sel; });
      [capS, cvS].forEach(e => { e.hidden = !sel; });
      sD.box.hidden = sel; bPlay.hidden = sel; bNext.hidden = sel;
      ui.hint.textContent = sel ? 'Run k-fold cross-validation once for every degree and keep the degree with the lowest average validation error. The test set is never touched.'
        : 'Every point is used for validation exactly once. Each round trains on the other folds and scores on the held-out fold.';
      capF.innerHTML = sel ? 'Chosen degree, refitted on all the data' + key('fit', '--ink-blue') : 'This round' + key('fit on training folds', '--ink-blue') + key('validation', '--p-gold', 'dot');
    }
    function current() {
      const deg = S.mode === 'select' ? S.sel.best : S.deg, val = S.mode === 'select' ? [] : S.folds[S.f];
      S.cur = { val, pred: C9.predictGrid(C9.holdout(S.d.x, S.d.y, deg, val).c, fineX) };
    }
    function compute() {
      const rnd = mulberry32(300 + S.seedD), k = KS[S.ki];
      S.d = C9.sample(N, SIG, rnd, gaussian(rnd));
      S.folds = C9.kfold(N, k, mulberry32(700 + S.seedS));
      if (S.mode === 'select') S.sel = C9.cvSelect(S.d.x, S.d.y, DEGS, S.folds, SIG);
      else { S.sc = C9.cvScores(S.d.x, S.d.y, S.deg, S.folds); S.rep = C9.cvRepeat(S.d.x, S.d.y, S.deg, k, REPS, 4000 + S.seedD); }
      S.shown = k;
      current();
    }
    function drawFit(t) {
      const A = fit(cvF, 2.5, 5.8);
      if (!A) return;
      const F = frame(A, t, { x: 0, y: 0, w: A.w, h: A.h }, { x: [0, 1], y: [-2, 2], yt: [-1, 0, 1], left: 1.8 });
      const isVal = new Uint8Array(N);
      S.cur.val.forEach(i => { isVal[i] = 1; });
      const tr = { x: [], y: [] }, va = { x: [], y: [] };
      for (let i = 0; i < N; i++) { (isVal[i] ? va : tr).x.push(S.d.x[i]); (isVal[i] ? va : tr).y.push(S.d.y[i]); }
      drawData(A, t, F, { curves: [{ y: S.cur.pred, color: t.b }], points: [{ x: tr.x, y: tr.y, fill: rgba(t.tr, 0.75) }, { x: va.x, y: va.y, fill: t.val, stroke: t.surface, r: Math.max(3, A.fs * 0.26) }] });
    }
    function drawFolds(t) {
      const k = KS[S.ki], sc = S.sc;
      Mx[0].s.textContent = 'Fold ' + (S.f + 1) + ' score'; Mx[1].s.textContent = 'Mean of ' + k; Mx[2].s.textContent = 'Spread (SD)';
      Mx[0].b.textContent = sci(sc.scores[S.f]); Mx[1].b.textContent = S.shown >= k ? sci(sc.mean) : '…'; Mx[2].b.textContent = S.shown >= k ? sci(sc.sd) : '…';
      const sdS = sdev(S.rep.single), sdC = sdev(S.rep.cv);
      note.innerHTML = `Validation MSE of a degree-${S.deg} fit. Over ${REPS} shuffles, a single split of this size lands anywhere in ${sci(Math.min.apply(null, S.rep.single))} to ${sci(Math.max.apply(null, S.rep.single))} (SD ${sci(sdS)}). ` +
        (k === N ? 'Leave-one-out has no shuffle to vary: it gives the same average every time.' : `The ${k}-fold average moves far less (SD ${sci(sdC)}).`);
      const A = fit(cvR, 1.9, 9.4);
      if (A) {
        const c = A.c, fs = A.fs, wide = k <= 10, x0 = wide ? fs * 3.2 : fs * 0.4, x1 = A.w - (wide ? fs * 3.6 : fs * 0.4), rh = A.h / k, bw = (x1 - x0) / N;
        let start = 0;
        const starts = S.folds.map(f => { const s = start; start += f.length; return s; });
        for (let r = 0; r < k; r++) {
          const y = r * rh, on = r === S.f, done = r < S.shown, pad = wide ? Math.min(3, rh * 0.14) : 0.5, h = Math.max(1, rh - 2 * pad);
          for (let i = 0; i < N; i++) {
            const val = i >= starts[r] && i < starts[r] + S.folds[r].length;
            c.fillStyle = val ? rgba(t.val, on ? 1 : done ? 0.7 : 0.25) : rgba(t.tr, on ? 0.5 : done ? 0.28 : 0.12);
            c.fillRect(x0 + i * bw + (wide ? 0.6 : 0), y + pad, Math.max(1, bw - (wide ? 1.2 : 0)), h);
          }
          if (wide) {
            text(A, t, 'round ' + (r + 1), x0 - fs * 0.4, y + rh / 2, on ? t.ink : t.ink2, 'right', 0.58, on ? 700 : 500);
            if (done) text(A, t, sci(sc.scores[r]), x1 + fs * 0.4, y + rh / 2, on ? t.ink : t.ink2, 'left', 0.6, on ? 700 : 500);
          }
          if (on) { c.strokeStyle = t.ink; c.lineWidth = 1.5; c.strokeRect(x0 - 1, y + pad - 1, x1 - x0 + 2, h + 2); }
        }
      }
      const B = fit(cvD, 3.6, 5.6);
      if (B) {
        const c = B.c, fs = B.fs, all = S.rep.single.concat(S.rep.cv), hi = Math.max(0.3, Math.ceil(Math.max.apply(null, all) * 10.5) / 10);
        const x0 = fs * 6.2, x1 = B.w - fs * 0.8, y1 = B.h - fs * 1.3, X = v => x0 + clamp(v / hi, 0, 1) * (x1 - x0);
        hline(c, x0, x1, y1, rgba(t.ink2, 0.8), 1);
        [0, hi / 2, hi].forEach(v => text(B, t, num(v, 2), X(v), y1 + fs * 0.62, t.ink2, 'center', 0.56, 500));
        text(B, t, 'validation MSE', x1, fs * 0.5, t.ink2, 'right', 0.54, 500);
        [['one split', S.rep.single, t.val, sc.scores[0]], [k + '-fold mean', S.rep.cv, t.b, sc.mean]].forEach(([lab, arr, col, now], r) => {
          const y = (y1 - fs * 0.2) * (r + 0.5) / 2 + fs * 0.1, m = mean(arr), sd = sdev(arr);
          text(B, t, lab, x0 - fs * 0.5, y, t.ink, 'right', 0.62, 600);
          arr.forEach((v, i) => dot(c, X(v), y + ((i * 7) % 5 - 2) * fs * 0.11, Math.max(2, fs * 0.17), rgba(col, 0.4)));
          hline(c, X(m - sd), X(m + sd), y + fs * 0.62, col, 2);
          vline(c, X(m), y + fs * 0.42, y + fs * 0.82, col, 2);
          dot(c, X(now), y, Math.max(3, fs * 0.28), null, t.ink);
        });
      }
    }
    function drawSelect(t) {
      const sel = S.sel, k = KS[S.ki], rows = sel.rows, pick = rows[sel.best];
      Mx[0].s.textContent = 'CV picks'; Mx[1].s.textContent = 'Truly best'; Mx[2].s.textContent = 'Test MSE of pick';
      Mx[0].b.textContent = 'degree ' + sel.best; Mx[1].b.textContent = 'degree ' + sel.bestTest; Mx[2].b.textContent = sci(pick.test);
      note.innerHTML = `${k === N ? 'Leave-one-out' : k + '-fold'} cross-validation picks <b>degree ${sel.best}</b> (average validation MSE ${sci(pick.mean)}). Training error alone would pick degree 10: it only goes down. ` +
        (sel.best === sel.bestTest ? 'Here the pick is also the degree with the lowest true test error.' : `The lowest true test error is at degree ${sel.bestTest} (${sci(rows[sel.bestTest].test)} against ${sci(pick.test)}): a near miss, which reshuffling can change.`);
      const A = fit(cvS, 1.55, 16.5);
      if (!A) return;
      const c = A.c, F = frame(A, t, { x: 0, y: 0, w: A.w, h: A.h }, { x: [-0.4, 10.4], y: [0, 0.7], yt: [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], xt: DEGS, left: 2.2, right: 'polynomial degree →' });
      c.fillStyle = rgba(t.b, 0.12); c.fillRect(F.X(sel.best - 0.4), F.y0, F.X(sel.best + 0.4) - F.X(sel.best - 0.4), F.y1 - F.y0);
      text(A, t, 'picked', F.X(sel.best), F.y0 + A.fs * 1.5, t.b, 'center', 0.6, 700);
      line(c, F, DEGS, rows.map(r => r.test), t.te, 1.8, [5, 4]);
      line(c, F, DEGS, rows.map(r => r.train), t.tr, 2.2);
      line(c, F, DEGS, rows.map(r => r.mean), t.b, 2.6);
      rows.forEach(r => {
        c.save(); c.beginPath(); c.rect(F.x0, F.y0, F.x1 - F.x0, F.y1 - F.y0); c.clip();
        vline(c, F.X(r.deg), F.Y(r.mean + r.se), F.Y(r.mean - r.se), t.b, 1.6);
        c.restore();
        dot(c, F.X(r.deg), F.Y(r.mean), Math.max(2.6, A.fs * 0.22), t.b); dot(c, F.X(r.deg), F.Y(r.train), Math.max(2, A.fs * 0.17), t.tr);
        if (r.mean > 0.7) text(A, t, sci(r.mean) + ' ↑', F.X(r.deg), F.y0 + A.fs * 0.5, t.b, 'center', 0.54, 700);
      });
    }
    function draw() {
      const t = theme();                       // validation gold, training teal, test rose: the colors of the 4.5 figures
      t.val = css('--p-gold'); t.tr = css('--p-teal'); t.te = css('--p-rose');
      if (S.mode === 'select') drawSelect(t); else drawFolds(t);
      drawFit(t);
    }
    const T = ticker(el, 650, () => {
      const k = KS[S.ki];
      if (S.shown >= k) return false;
      S.shown = Math.min(k, S.shown + Math.ceil(k / 10)); S.f = S.shown - 1;      // large k: several folds per tick
      current(); draw();
      return S.shown < k;
    });
    T.onStop = () => { bPlay.textContent = 'Run the folds'; S.shown = KS[S.ki]; if (S.mode === 'folds') draw(); };
    function play() {
      if (S.mode !== 'folds') return;
      if (T.on) return T.stop();
      if (reduced()) { S.f = KS[S.ki] - 1; S.shown = KS[S.ki]; current(); return draw(); }
      S.f = 0; S.shown = 1; current(); draw();
      bPlay.textContent = 'Pause'; T.start();
    }
    layout(); compute();
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, play, destroy() { T.stop(); ro.disconnect(); } };
  };

  /* =====================================================================
     5. L1 against L2 (data-view="geometry" or "paths")
     ===================================================================== */
  W.c4reg = function (el) {
    const ui = shell(el, 'reg', 'L1 against L2', '');
    const cvG = canvas('Two maps of the weight plane: loss contours with a diamond-shaped L1 region on the left and a circular L2 region on the right', 'c4c-drag');
    const cvP = canvas('Coefficient paths: each weight of a six-feature regression against the penalty strength, for lasso and for ridge');
    const capG = mk('div', 'mini', 'Two weights' + key('loss contours', '--ink-2') + key('L1 region', '--p-purple') + key('L2 region', '--p-green') + key('solution', '--ink-blue', 'dot'));
    const capP = mk('div', 'mini', 'Six weights against λ (log scale)' + key('matter, lasso', '--p-purple') + key('matter, ridge', '--p-green') + key('features that do not', '--ink-2', 'dash'));
    ui.vis.append(capG, cvG, capP, cvP);
    const VIEW = [-1.3, 2.7], LMAX = 3;
    const D = C9.regData(3), LAMS = Array.from({ length: 61 }, (_, i) => Math.pow(10, -3 + i * (Math.log10(2) + 3) / 60)), P = C9.paths(D, LAMS);
    const S = { view: el.dataset.view === 'paths' ? 'paths' : 'geometry', lam: 0.8, rho: 0.5, c: [1.7, 0.75], li: 34, drag: false };
    segmented(ui, 'What to show', [['geometry', 'Geometry'], ['paths', 'Coefficient paths']], S.view, v => { T.stop(); S.view = v; layout(); draw(); });
    const sL = slider(ui, 'l', 'Penalty strength λ', { min: 0, max: LMAX, step: 0.02, value: S.lam, fmt: v => num(v, 2) }, v => { T.stop(); S.lam = v; draw(); });
    const sR = slider(ui, 'r', 'Tilt of the loss (correlation ρ)', { min: -0.9, max: 0.9, step: 0.05, value: S.rho, fmt: v => num(v, 2) }, v => { S.rho = v; draw(); });
    const sI = slider(ui, 'i', 'Penalty strength λ', { min: 0, max: LAMS.length - 1, step: 1, value: S.li, fmt: v => sci(LAMS[v]) }, v => { T.stop(); S.li = v; draw(); });
    const [bPlay] = buttons(ui, [['Sweep λ', true, () => play()], ['Reset', false, () => { T.stop(); S.lam = 0.8; S.rho = 0.5; S.c = [1.7, 0.75]; S.li = 34; sL.set(S.lam); sR.set(S.rho); sI.set(S.li); draw(); }]]);
    const Mx = metrics(ui, ['', '', '']);
    const tbl = mk('table', 'c4c-t');
    ui.panel.append(tbl);
    const note = noteBox(ui);
    const hess = () => { const a = 1, d = 1.6; return { a, d, b: S.rho * Math.sqrt(a * d) }; };
    function layout() {
      const pth = S.view === 'paths';
      [capG, cvG, sL.box, sR.box].forEach(e => { e.hidden = pth; });
      [capP, cvP, sI.box, tbl].forEach(e => { e.hidden = !pth; });
      Mx[0].b.closest('.metrics').hidden = pth;         // the table carries the numbers in this view
      ui.hint.innerHTML = pth ? 'A regression with six standardized features; only the first three affect y. Lasso: (1/2n)‖y − Xw‖² + λ‖w‖₁. Ridge: (1/2n)‖y − Xw‖² + (λ/2)‖w‖².'
        : 'Left: minimize L(w) + λ‖w‖₁. Right: minimize L(w) + (λ/2)‖w‖₂². Drag ✕, the minimum of the loss alone.';
    }
    const fmtW = w => '(' + num(w[0], 2) + ', ' + num(w[1], 2) + ')';
    function drawGeo(t) {
      const h = hess(), w1 = C9.lasso2(h, S.c, S.lam), w2 = C9.ridge2(h, S.c, S.lam);
      const z1 = (w1[0] === 0 ? 1 : 0) + (w1[1] === 0 ? 1 : 0);
      Mx[0].s.textContent = 'L1 solution'; Mx[1].s.textContent = 'L2 solution'; Mx[2].s.textContent = 'Exact zeros L1 / L2';
      Mx[0].b.textContent = fmtW(w1); Mx[1].b.textContent = fmtW(w2); Mx[2].b.textContent = z1 + ' / ' + ((w2[0] === 0 ? 1 : 0) + (w2[1] === 0 ? 1 : 0));
      note.innerHTML = S.lam === 0 ? 'With λ = 0 there is no penalty: both solutions sit on ✕.'
        : (z1 === 2 ? '<b>L1 has set both weights to exactly 0.</b> ' : z1 === 1 ? `<b>L1 has set w${w1[0] === 0 ? '₁' : '₂'} to exactly 0:</b> the contour touches the diamond at a corner, and corners lie on the axes. ` : 'The contour still touches the diamond on an edge, so both L1 weights are nonzero. Raise λ. ') +
          'The circle has no corners: L2 shrinks both weights and leaves neither at zero.';
      const A = fit(cvG, 2, 15);
      if (!A) return;
      const c = A.c, half = A.w / 2, size = Math.min(half, A.h), tr = h.a + h.d, det = h.a * h.d - h.b * h.b;
      const l1 = tr / 2 + Math.sqrt(tr * tr / 4 - det), l2 = tr / 2 - Math.sqrt(tr * tr / 4 - det);
      // unit eigenvector of H for l1; the other one is perpendicular
      let e = Math.abs(h.b) > 1e-9 ? [l1 - h.d, h.b] : (h.a >= h.d ? [1, 0] : [0, 1]);
      const en = Math.hypot(e[0], e[1]); e = [e[0] / en, e[1] / en];
      S.map = [];
      [[w1, 'L1: |w₁| + |w₂|', true, t.l1], [w2, 'L2: w₁² + w₂²', false, t.l2]].forEach(([w, title, diamond, pc], k) => {
        const ox = k * half + (half - size) / 2, oy = (A.h - size) / 2, sc = size / (VIEW[1] - VIEW[0]);
        const X = v => ox + (v - VIEW[0]) * sc, Y = v => oy + size - (v - VIEW[0]) * sc;
        S.map.push({ ox, oy, size, sc });
        c.save(); c.beginPath(); c.rect(ox, oy, size, size); c.clip();
        hline(c, ox, ox + size, Y(0), rgba(t.ink2, 0.7), 1); vline(c, X(0), oy, oy + size, rgba(t.ink2, 0.7), 1);
        const ell = (v, color, width) => {
          c.strokeStyle = color; c.lineWidth = width; c.beginPath();
          for (let i = 0; i <= 72; i++) {
            const th = i / 72 * 2 * Math.PI, p = Math.sqrt(2 * v / l1) * Math.cos(th), q = Math.sqrt(2 * v / l2) * Math.sin(th);
            const px = X(S.c[0] + p * e[0] - q * e[1]), py = Y(S.c[1] + p * e[1] + q * e[0]);
            i ? c.lineTo(px, py) : c.moveTo(px, py);
          }
          c.stroke();
        };
        [0.05, 0.2, 0.45, 0.8, 1.25, 1.8, 2.45, 3.2].forEach(v => ell(v, rgba(t.ink2, 0.4), 1));
        const r = diamond ? Math.abs(w[0]) + Math.abs(w[1]) : Math.hypot(w[0], w[1]);
        c.fillStyle = rgba(pc, 0.18); c.strokeStyle = pc; c.lineWidth = 2;
        c.beginPath();
        if (diamond) { c.moveTo(X(r), Y(0)); c.lineTo(X(0), Y(r)); c.lineTo(X(-r), Y(0)); c.lineTo(X(0), Y(-r)); c.closePath(); }
        else c.arc(X(0), Y(0), Math.max(0.5, r * sc), 0, 7);
        c.fill(); c.stroke();
        const lv = C9.quad(h, S.c, w);
        if (lv > 1e-9) ell(lv, t.b, 2);
        c.strokeStyle = t.ink; c.lineWidth = 2; c.beginPath();
        const cx = X(S.c[0]), cy = Y(S.c[1]), d = Math.max(4, A.fs * 0.36);
        c.moveTo(cx - d, cy - d); c.lineTo(cx + d, cy + d); c.moveTo(cx + d, cy - d); c.lineTo(cx - d, cy + d); c.stroke();
        dot(c, X(w[0]), Y(w[1]), Math.max(4, A.fs * 0.34), t.b, t.surface);
        c.restore();
        text(A, t, title, ox + A.fs * 0.4, oy + A.fs * 0.7, t.ink, 'left', 0.66, 700);
        text(A, t, 'w = ' + fmtW(w), ox + A.fs * 0.4, oy + size - A.fs * 0.6, t.b, 'left', 0.64, 700);
        text(A, t, 'w₁', ox + size - A.fs * 0.3, Y(0) - A.fs * 0.5, t.ink2, 'right', 0.58, 600);
        text(A, t, 'w₂', X(0) + A.fs * 0.3, oy + A.fs * 0.6, t.ink2, 'left', 0.58, 600);
      });
      vline(c, half, A.fs * 0.3, A.h - A.fs * 0.3, t.line, 1);
    }
    function drawPaths(t) {
      const lam = LAMS[S.li], wl = P.l1[S.li], wr = P.l2[S.li];
      const nz = w => Array.prototype.filter.call(w, v => v !== 0).length;
      Mx[0].s.textContent = 'Nonzero, lasso'; Mx[1].s.textContent = 'Nonzero, ridge'; Mx[2].s.textContent = 'λ';
      Mx[0].b.textContent = nz(wl) + ' of 6'; Mx[1].b.textContent = nz(wr) + ' of 6'; Mx[2].b.textContent = sci(lam);
      tbl.innerHTML = '<tr><th>Weight</th><th>True</th><th>Lasso</th><th>Ridge</th></tr>' + D.truth.map((v, j) =>
        `<tr><td>w${'₁₂₃₄₅₆'[j]}</td><td>${num(v, 1)}</td><td${wl[j] === 0 ? ' class="c4c-zero"' : ''}>${wl[j] === 0 ? '0' : num(wl[j], 2)}</td><td>${num(wr[j], 2)}</td></tr>`).join('');
      note.innerHTML = nz(wl) === 6 ? 'A small penalty: both methods are close to plain least squares, including small nonzero weights on the three useless features.'
        : nz(wl) === 0 ? 'The penalty is so strong that lasso has removed every feature. Ridge still keeps all six, each one small.'
          : `Lasso has removed ${6 - nz(wl)} of the 6 features. Ridge keeps all six and only shrinks them.` + (wl[3] === 0 && wl[4] === 0 && wl[5] === 0 && nz(wl) === 3 ? ' At this λ lasso has found exactly the three features that matter.' : '');
      const A = fit(cvP, 1.45, 17);
      if (!A) return;
      const c = A.c;
      [['Lasso (L1)', P.l1, t.l1], ['Ridge (L2)', P.l2, t.l2]].forEach(([title, path, pc], k) => {
        const cols = [pc, pc, pc, t.ink2, t.ink2, t.ink2];
        const F = frame(A, t, { x: 0, y: k * A.h / 2, w: A.w, h: A.h / 2 }, { title, x: [LAMS[0], LAMS[LAMS.length - 1]], y: [-1.2, 2], logx: true, yt: [-1, 0, 1, 2], xt: [0.001, 0.01, 0.1, 1], left: 2 });
        hline(c, F.x0, F.x1, F.Y(0), rgba(t.ink2, 0.7), 1);
        vline(c, F.X(lam), F.y0, F.y1, t.ink, 1, [3, 3]);
        for (let j = 5; j >= 0; j--) {
          line(c, F, LAMS, path.map(w => w[j]), cols[j], j < 3 ? 2.2 : 1.4, j < 3 ? null : [4, 3]);
          dot(c, F.X(lam), F.Y(path[S.li][j]), Math.max(2.4, A.fs * 0.2), cols[j]);
          if (j < 3) text(A, t, 'w' + '₁₂₃'[j], F.x0 + A.fs * 0.3, F.Y(path[0][j]) - A.fs * 0.5, pc, 'left', 0.58, 700);
        }
      });
    }
    function draw() {
      const t = theme();                       // L1 purple, L2 green: the colors of the 4.6 figures
      t.l1 = css('--p-purple'); t.l2 = css('--p-green');
      if (S.view === 'paths') drawPaths(t); else drawGeo(t);
    }
    function point(ev) {
      const r = cvG.getBoundingClientRect(), px = ev.clientX - r.left, py = ev.clientY - r.top;
      const m = (S.map || [])[px > r.width / 2 ? 1 : 0];
      if (!m) return;
      S.c = [clamp(VIEW[0] + (px - m.ox) / m.sc, -1, 2.5), clamp(VIEW[0] + (m.oy + m.size - py) / m.sc, -1, 2.5)];
      draw();
    }
    cvG.addEventListener('pointerdown', ev => { if (root.Ink && root.Ink.tool) return; T.stop(); S.drag = true; try { cvG.setPointerCapture(ev.pointerId); } catch (e) { /* not supported */ } point(ev); });
    cvG.addEventListener('pointermove', ev => { if (S.drag) point(ev); });
    ['pointerup', 'pointercancel'].forEach(n => cvG.addEventListener(n, () => { S.drag = false; }));
    const T = ticker(el, 45, () => {
      if (S.view === 'paths') { if (S.li >= LAMS.length - 1) return false; S.li++; sI.set(S.li); draw(); return S.li < LAMS.length - 1; }
      if (S.lam >= LMAX) return false;
      S.lam = Math.min(LMAX, +(S.lam + 0.04).toFixed(2)); sL.set(S.lam); draw(); return S.lam < LMAX;
    });
    T.onStop = () => { bPlay.textContent = 'Sweep λ'; };
    function play() {
      if (T.on) return T.stop();
      if (reduced()) { if (S.view === 'paths') { S.li = LAMS.length - 1; sI.set(S.li); } else { S.lam = LMAX; sL.set(S.lam); } return draw(); }
      if (S.view === 'paths') { S.li = 0; sI.set(0); } else { S.lam = 0; sL.set(0); }
      draw(); bPlay.textContent = 'Pause'; T.start();
    }
    layout();
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, play, destroy() { T.stop(); ro.disconnect(); } };
  };

  /* =====================================================================
     5b. The valley that L2 turns into a bowl, as a 3D surface (4.6)
         Two copies of one feature: J(w) = ½(Sxx s² − 2 Sxy s + Syy) + ½λ(w₁² + w₂²), s = w₁ + w₂.
         Sxx, Sxy, Syy come from fig46.py through data attributes.
     ===================================================================== */
  W.c4valley = function (el) {
    const ui = shell(el, 'valley', 'A valley becomes a bowl', 'Two copies of the same feature, so the fit depends only on w₁ + w₂. Drag the surface to turn it.');
    const cv = canvas('The loss over two weights drawn as a 3D surface. Without a penalty it is a long flat-bottomed valley along the line w1 + w2 = constant; with an L2 penalty it becomes a bowl with one lowest point.', 'c4c-drag');
    const cap = mk('div', 'mini', 'Loss J(w₁, w₂)' + key('lowest points', '--p-rose') + key('single minimum', '--ink-blue', 'dot'));
    ui.vis.append(cap, cv);
    const Sxx = +el.dataset.sxx || 0.689, Sxy = +el.dataset.sxy || 1.343, Syy = +el.dataset.syy || 2.690, LMAX = 0.6, TARGET = 0.4;
    const LO = -1, HI = 3, N = 30;
    const J = (a, b, lam) => { const s = a + b; return 0.5 * (Sxx * s * s - 2 * Sxy * s + Syy) + 0.5 * lam * (a * a + b * b); };
    const ZMAX = J(HI, HI, LMAX);
    const S = { lam: 0, az: 0.55, el: 0.62, drag: null };
    const sL = slider(ui, 'l', 'Penalty strength λ', { min: 0, max: LMAX, step: 0.05, value: 0, fmt: v => num(v, 2) }, v => { T.stop(); S.lam = v; draw(); });
    const [bPlay] = buttons(ui, [['Add the penalty', true, () => play()], ['Reset', false, () => { T.stop(); S.lam = 0; S.az = 0.55; S.el = 0.62; sL.set(0); draw(); }]]);
    const Mx = metrics(ui, ['Minimum', 'Lowest loss', 'XᵀX + λI']);
    const note = noteBox(ui);
    function draw() {
      const t = theme(), lo = css('--p-blue'), hi = css('--p-rose'), lam = S.lam;
      const shat = Sxy / Sxx, m = Sxy / (2 * Sxx + lam), jmin = lam > 0 ? J(m, m, lam) : 0.5 * (Syy - Sxy * Sxy / Sxx);
      Mx[0].b.textContent = lam > 0 ? num(m, 2) + ' each' : 'a line';
      Mx[1].b.textContent = num(jmin, 3);
      Mx[2].b.textContent = lam > 0 ? 'invertible' : 'singular';
      note.innerHTML = lam > 0
        ? `<b>One lowest point.</b> Among pairs with the same sum, the penalty prefers equal weights, so the bowl bottoms out at w₁ = w₂ = ${num(m, 2)}.`
        : `<b>A flat valley.</b> Every pair with w₁ + w₂ = ${num(shat, 2)} fits equally well: (${num(shat, 2)}, 0), (${num(shat / 2, 2)}, ${num(shat / 2, 2)}), (−1, ${num(shat + 1, 2)})… Raise λ.`;
      const A = fit(cv, 1.55, 17);
      if (!A) return;
      const c = A.c, ca = Math.cos(S.az), sa = Math.sin(S.az), ce = Math.cos(S.el), se = Math.sin(S.el);
      // weights to the unit cube, then rotate about the vertical axis and tilt toward the viewer
      const R = (a, b, z) => {
        const u = (a - 1) / 2, v = (b - 1) / 2, h = Math.min(z, ZMAX) / ZMAX * 0.85;
        const x = ca * u - sa * v, y = sa * u + ca * v;
        return [x, -(h * ce + y * se), y * ce - h * se];
      };
      // fit the tallest surface (λ at its maximum) for this view, so the scale does not jump while λ changes
      let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
      for (let i = 0; i <= 10; i++) for (let j = 0; j <= 10; j++) {
        const a = LO + (HI - LO) * i / 10, b = LO + (HI - LO) * j / 10;
        [R(a, b, J(a, b, LMAX)), R(a, b, 0)].forEach(q => { x0 = Math.min(x0, q[0]); x1 = Math.max(x1, q[0]); y0 = Math.min(y0, q[1]); y1 = Math.max(y1, q[1]); });
      }
      const pad = A.fs * 1.2, sc = Math.min((A.w - 2 * pad) / (x1 - x0), (A.h - 2.4 * pad) / (y1 - y0));
      const cx = A.w / 2 - sc * (x0 + x1) / 2, cy = A.h / 2 + pad * 0.4 - sc * (y0 + y1) / 2;
      const P = (a, b, z) => { const q = R(a, b, z); return [cx + sc * q[0], cy + sc * q[1], q[2]]; };
      const g = (i) => LO + (HI - LO) * i / N;
      const quads = [];
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
        const cs = [[g(i), g(j)], [g(i + 1), g(j)], [g(i + 1), g(j + 1)], [g(i), g(j + 1)]];
        const zs = cs.map(([a, b]) => J(a, b, lam)), pts = cs.map(([a, b], k) => P(a, b, zs[k]));
        quads.push({ pts, d: pts.reduce((s, p) => s + p[2], 0) / 4, z: zs.reduce((s, v) => s + v, 0) / 4 });
      }
      quads.sort((p, q) => q.d - p.d);
      // floor frame behind the surface
      const fl = [[LO, LO], [HI, LO], [HI, HI], [LO, HI]].map(([a, b]) => P(a, b, 0));
      c.strokeStyle = rgba(t.ink2, 0.5); c.lineWidth = 1; c.beginPath();
      fl.forEach((p, k) => (k ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]))); c.closePath(); c.stroke();
      c.lineWidth = 0.6; c.strokeStyle = rgba(t.surface, 0.55);
      quads.forEach(q => {
        const f = Math.pow(Math.min(1, q.z / (ZMAX * 0.7)), 0.6);
        c.fillStyle = mix(lo, hi, f, 0.92);
        c.beginPath(); q.pts.forEach((p, k) => (k ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]))); c.closePath(); c.fill(); c.stroke();
      });
      // the minimum: a line without a penalty, a point with one (drawn on top so it is never hidden)
      if (lam > 0) {
        c.save(); c.setLineDash([4, 4]); c.strokeStyle = rgba(t.ink, 0.45); c.lineWidth = 1.2;
        const p0 = P(m, m, 0), p1 = P(m, m, jmin); c.beginPath(); c.moveTo(p0[0], p0[1]); c.lineTo(p1[0], p1[1]); c.stroke(); c.restore();
        dot(c, p1[0], p1[1], Math.max(5, A.fs * 0.4), t.b, t.surface);
      } else {
        c.strokeStyle = hi; c.lineWidth = 3.4; c.lineCap = 'round'; c.beginPath();
        let first = true;
        for (let k = 0; k <= 60; k++) {
          const a = LO + (HI - LO) * k / 60, b = shat - a;
          if (b < LO || b > HI) continue;
          const p = P(a, b, jmin); first ? c.moveTo(p[0], p[1]) : c.lineTo(p[0], p[1]); first = false;
        }
        c.stroke(); c.lineCap = 'butt';
      }
      const lab = (a, b, s) => { const p = P(a, b, 0); text(A, t, s, p[0], p[1] + A.fs * 0.55, t.ink2, 'center', 0.62, 700); };
      lab(HI + 0.35, LO, 'w₁'); lab(LO, HI + 0.35, 'w₂');
      text(A, t, lam > 0 ? `λ = ${num(lam, 2)}: a bowl` : 'λ = 0: a valley', A.fs * 0.5, A.fs * 0.8, t.ink, 'left', 0.72, 700);
    }
    cv.addEventListener('pointerdown', ev => { if (root.Ink && root.Ink.tool) return; S.drag = [ev.clientX, ev.clientY, S.az, S.el]; try { cv.setPointerCapture(ev.pointerId); } catch (e) { /* not supported */ } });
    cv.addEventListener('pointermove', ev => {
      if (!S.drag) return;
      S.az = S.drag[2] + (ev.clientX - S.drag[0]) * 0.01;
      S.el = clamp(S.drag[3] + (ev.clientY - S.drag[1]) * 0.006, 0.15, 1.2);
      draw();
    });
    ['pointerup', 'pointercancel'].forEach(n => cv.addEventListener(n, () => { S.drag = null; }));
    const T = ticker(el, 50, () => {
      S.lam = Math.min(TARGET, +(S.lam + 0.02).toFixed(2)); sL.set(S.lam); draw();
      return S.lam < TARGET;
    });
    T.onStop = () => { bPlay.textContent = 'Add the penalty'; };
    function play() {
      if (T.on) return T.stop();
      if (reduced()) { S.lam = TARGET; sL.set(S.lam); return draw(); }
      S.lam = 0; sL.set(0); draw(); bPlay.textContent = 'Pause'; T.start();
    }
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, play, destroy() { T.stop(); ro.disconnect(); } };
  };

  /* =====================================================================
     6. Dropout, weight decay and early stopping on a small network
     ===================================================================== */
  W.c8dropout = function (el) {
    const ui = shell(el, 'drop', 'Regularizing a small network',
      'A 2-24-24-1 ReLU network on 60 noisy points, trained twice from the same start: once plain (gray), once with the settings on the right.');
    const cvB = canvas('Decision regions of the network with the 60 training points');
    const cvL = canvas('Training and validation loss against training step, with and without regularization');
    ui.vis.append(mk('div', 'mini', 'Decision regions and training points'), cvB,
      mk('div', 'mini', 'Loss' + key('training', '--maroon-ink') + key('validation', '--ink-blue') + key('plain: training', '--ink-2') + key('plain: validation', '--ink-2', 'dash')), cvL);
    const WDS = [0, 0.01, 0.03, 0.1, 0.3], MAXIT = 1500, H = 24, BOX = [-1.9, 2.9, -1.6, 2.1], GX = 48, GY = 30;
    const S = { rate: 0.4, wi: 0, early: false, seed: 1, show: 'reg', A: null, B: null, train: null, val: null, started: false, slow: false };
    const gridPts = new Float64Array(GX * GY * 2);
    for (let j = 0; j < GY; j++) for (let i = 0; i < GX; i++) { gridPts[2 * (j * GX + i)] = BOX[0] + (i + 0.5) / GX * (BOX[1] - BOX[0]); gridPts[2 * (j * GX + i) + 1] = BOX[3] - (j + 0.5) / GY * (BOX[3] - BOX[2]); }
    slider(ui, 'r', 'Dropout rate p', { min: 0, max: 0.7, step: 0.1, value: S.rate, fmt: v => (v ? num(v, 1) : 'off') }, v => { S.rate = v; restart(false); });
    slider(ui, 'w', 'Weight decay λ', { min: 0, max: WDS.length - 1, step: 1, value: S.wi, fmt: v => (WDS[v] ? String(WDS[v]) : 'off') }, v => { S.wi = v; restart(false); });
    checkbox(ui, 'e', 'Early stopping (patience 150 steps)', S.early, v => { S.early = v; restart(false); });
    const [bPlay] = buttons(ui, [['Train slowly', true, () => play()], ['New data', false, () => { S.seed++; S.B = null; restart(false); }]]);
    segmented(ui, 'Which network to show', [['reg', 'With your settings'], ['plain', 'Plain network']], S.show, v => { S.show = v; draw(); });
    const cvN = canvas('The network: hidden units that are dropped for the current training step are drawn hollow');
    const boxN = mk('div'), capN = mk('div', 'mini', 'Hidden units');
    boxN.append(capN, cvN);
    ui.panel.append(boxN);
    const Mx = metrics(ui, ['Val loss, yours', 'Val loss, plain', 'Val accuracy']);
    const note = noteBox(ui);
    note.classList.add('notes-only');           // the slide keeps the controls and the numbers
    const opts = (reg) => ({ train: S.train, val: S.val, hidden: H, lr: 0.03, maxIt: MAXIT, every: 10, patience: 15, seed: 5, rate: reg ? S.rate : 0, wd: reg ? WDS[S.wi] : 0, early: reg ? S.early : false });
    const finalVal = R => (R.stopped ? R.best : R.va[R.va.length - 1]);
    function restart(slow) {
      S.A = null; T.stop();
      S.train = C9.moons(60, 0.3, 10 + S.seed); S.val = C9.moons(300, 0.3, 500 + S.seed);
      if (!S.B) S.B = C9.trainer(opts(false)).step(MAXIT);       // the plain run depends only on the data
      S.A = C9.trainer(opts(true));
      S.slow = !!slow; S.started = true;
      if (reduced() || !el.offsetParent) { S.A.step(MAXIT); return draw(); }
      bPlay.textContent = slow ? 'Pause' : 'Train slowly';
      draw(); T.start();
    }
    function drawNet(t) {
      const A = fit(cvN, 3.8, 5);
      if (!A) return;
      const c = A.c, fs = A.fs, R = S.A, live = !R.done && R.masks, rows = [2, H, H, 1], ys = rows.map((_, i) => fs * 0.7 + i * (A.h - fs * 1.4) / 3);
      const xs = rows.map(n => Array.from({ length: n }, (_, j) => (n === 1 ? A.w / 2 : n === 2 ? A.w * (0.4 + 0.2 * j) : fs * 0.8 + j * (A.w - fs * 1.6) / (n - 1))));
      const on = rows.map((n, l) => Array.from({ length: n }, (_, j) => !(live && (l === 1 || l === 2) && R.masks[l - 1][j] === 0)));
      c.lineWidth = 0.6; c.strokeStyle = rgba(t.ink2, 0.16);
      c.beginPath();
      for (let l = 0; l < 3; l++) for (let a = 0; a < rows[l]; a++) { if (!on[l][a]) continue; for (let b = 0; b < rows[l + 1]; b++) if (on[l + 1][b]) { c.moveTo(xs[l][a], ys[l]); c.lineTo(xs[l + 1][b], ys[l + 1]); } }
      c.stroke();
      const r = Math.max(2.4, Math.min(fs * 0.3, (A.w - fs * 1.6) / (H - 1) * 0.36));
      let dropped = 0;
      rows.forEach((n, l) => { for (let j = 0; j < n; j++) { if (on[l][j]) dot(c, xs[l][j], ys[l], r, l === 1 || l === 2 ? t.a : t.ink, null); else { dropped++; dot(c, xs[l][j], ys[l], r, t.surface, rgba(t.ink2, 0.7)); } } });
      capN.textContent = !(S.rate > 0) ? 'Hidden units: dropout is off, every unit is used' : live ? `Hidden units: ${dropped} of ${2 * H} dropped for one example at step ${R.it}` : 'Hidden units: test time, all units on, no rescaling';
    }
    function draw() {
      if (!S.started) { if (el.offsetParent) restart(false); return; }
      if (!S.A) return;
      const R = S.A, P0 = S.B, vA = finalVal(R), vB = finalVal(P0);
      Mx[0].b.textContent = sci(R.done ? vA : R.va[R.va.length - 1]); Mx[1].b.textContent = sci(vB);
      Mx[2].b.textContent = Math.round(R.vaAcc * 100) + ' % / ' + Math.round(P0.vaAcc * 100) + ' %'; Mx[2].s.textContent = 'Val accuracy yours / plain';
      const any = S.rate > 0 || WDS[S.wi] > 0 || S.early;
      note.innerHTML = !R.done ? `Training: step ${R.it} of ${MAXIT}.`
        : !any ? 'Nothing is switched on, so both runs are the same network. Its training loss reaches zero while its validation loss keeps climbing: it is memorizing the noise.'
          : `<b>Plain:</b> training loss ${sci(P0.tr[P0.tr.length - 1])}, validation loss ${sci(vB)}. <b>Yours:</b> ` + (R.stopped ? `stopped at step ${R.it}, weights from step ${R.bestIt} restored, validation loss ${sci(vA)}.` : `training loss ${sci(R.tr[R.tr.length - 1])}, validation loss ${sci(vA)}.`) +
            (vA < 0.8 * vB ? ' The regularized network gives up training fit and gains on new data.' : ' These settings barely change the outcome. Try a stronger one.');
      const t = theme();
      drawNet(t);
      const A = fit(cvB, 1.9, 9.5);
      if (A) {
        const c = A.c, net = S.show === 'plain' ? P0.net : R.net, out = C9.mlpForward(net, gridPts, GX * GY, null)[3], cw = A.w / GX, ch = A.h / GY;
        for (let j = 0; j < GY; j++) for (let i = 0; i < GX; i++) {
          const p = out[j * GX + i];
          c.fillStyle = mix(t.b, t.a, p, 0.1 + 0.42 * Math.abs(2 * p - 1));
          c.fillRect(Math.floor(i * cw), Math.floor(j * ch), Math.ceil(cw), Math.ceil(ch));
        }
        const X = v => (v - BOX[0]) / (BOX[1] - BOX[0]) * A.w, Y = v => (BOX[3] - v) / (BOX[3] - BOX[2]) * A.h;
        for (let i = 0; i < S.train.n; i++) dot(c, X(S.train.X[2 * i]), Y(S.train.X[2 * i + 1]), Math.max(3, A.fs * 0.26), S.train.y[i] ? t.a : t.b, t.surface);
        text(A, t, S.show === 'plain' ? 'plain network' : 'with your settings', A.fs * 0.4, A.fs * 0.7, t.ink, 'left', 0.62, 700);
      }
      const L = fit(cvL, 2.8, 7);
      if (L) {
        const c = L.c, F = frame(L, t, { x: 0, y: 0, w: L.w, h: L.h }, { x: [0, MAXIT], y: [0, 1.5], yt: [0, 0.5, 1, 1.5], xt: [0, 500, 1000, 1500], left: 2, right: 'training step →' });
        line(c, F, P0.its, P0.tr, rgba(t.ink2, 0.9), 1.4); line(c, F, P0.its, P0.va, rgba(t.ink2, 0.9), 1.4, [5, 4]);
        line(c, F, R.its, R.tr, t.a, 2.2); line(c, F, R.its, R.va, t.b, 2.2);
        if (S.early && R.bestNet) { vline(c, F.X(R.bestIt), F.y0, F.y1, t.good, 1.4, [3, 3]); dot(c, F.X(R.bestIt), F.Y(R.best), Math.max(3, L.fs * 0.26), t.good, t.surface); text(L, t, R.stopped ? 'stopped; best step ' + R.bestIt : 'best so far', F.X(R.bestIt) + L.fs * 0.4, F.y0 + L.fs * 0.5, t.good, 'left', 0.58, 700); }
      }
    }
    const T = ticker(el, 30, () => { S.A.step(S.slow ? 5 : 75); draw(); return !S.A.done; });
    // a fast run that is interrupted (the widget was hidden) is finished at once; a slow run pauses
    T.onStop = () => {
      const paused = S.A && !S.A.done && S.slow;
      bPlay.textContent = paused ? 'Resume' : 'Train slowly';
      if (S.A && !S.A.done && !S.slow) S.A.step(MAXIT);
    };
    function play() {
      if (T.on && S.slow) return T.stop();
      if (!T.on && S.slow && S.A && !S.A.done) { bPlay.textContent = 'Pause'; return T.start(); }
      restart(true);
    }
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, play, destroy() { S.A = null; T.stop(); ro.disconnect(); } };
  };
})();
