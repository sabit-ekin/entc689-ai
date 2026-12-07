/* Regression lab: the algorithms, with no DOM, so tools/check_playgrounds.py can test them in node against
   scikit-learn and NumPy. Every model: fit(x, y, params) → { predict(x0), explain(x0) } on 1-D inputs x.
   The page (regression.js) draws and explains from these same objects.

   Scaling of the penalties (glmnet style, one λ for every penalized model, so the coefficient paths share an axis):
     ridge        (1/2n)‖y − b − Zβ‖² + (λ/2)‖β‖²                 = sklearn Ridge(alpha = n·λ) = ElasticNet(alpha = λ, l1_ratio = 0)
     lasso        (1/2n)‖y − b − Zβ‖² + λ‖β‖₁                     = sklearn Lasso(alpha = λ)
     elastic net  (1/2n)‖y − b − Zβ‖² + λ(ρ‖β‖₁ + (1−ρ)/2 ‖β‖²)  = sklearn ElasticNet(alpha = λ, l1_ratio = ρ)
     Huber        nσ + Σ σ·H_ε(rᵢ/σ) + α‖β‖²                      = sklearn HuberRegressor(epsilon = ε, alpha = α) (σ fitted jointly)
   Z holds the features standardized to mean 0 and variance 1 (divisor n, like sklearn's StandardScaler); the
   intercept b is never penalized. */
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const A = factory(node ? require('./pgmath.js') : root.PGM);
  if (node) module.exports = A; else (root.PGA = root.PGA || {}).regression = A;
})(typeof self !== 'undefined' ? self : this, function (M) {
  'use strict';
  const { rng, zeros } = M;

  /* ---------- data: a true curve f(x) on [-1, 1] plus noise ---------- */
  const PRESETS = { linear: 'Linear', sine: 'Sine wave', step: 'Step', hetero: 'Growing noise', outliers: 'Line with outliers', leverage: 'A high-leverage point' };
  function trueF(preset, x) {
    if (preset === 'sine') return 0.9 * Math.sin(3 * x);
    if (preset === 'step') return x < 0.1 ? -0.5 : 0.55;
    if (preset === 'hetero') return 0.55 * x + 0.05;
    return 0.7 * x + 0.1;
  }
  // standard deviation of the noise at x (the growing-noise preset gets louder to the right)
  const noiseSd = (preset, x, noise) => (preset === 'hetero' ? noise * (0.15 + 0.85 * (x + 1)) : noise);
  const xRange = preset => (preset === 'leverage' ? [-1, 0.3] : [-1, 1]);
  // o: { n, noise, seed, clean (true: only f + Gaussian noise, no outliers or extra point), xs (fixed inputs) }
  function makeData(preset, o) {
    o = o || {};
    const n = o.n || 40, noise = o.noise == null ? 0.25 : o.noise, r = rng(o.seed || 1), [a, b] = xRange(preset), x = [], y = [];
    const special = !o.clean && (preset === 'outliers' || preset === 'leverage');
    const nOut = preset === 'outliers' && special ? Math.max(2, Math.round(0.08 * n)) : preset === 'leverage' && special ? 1 : 0;
    for (let i = 0; i < n - nOut; i++) {
      const xi = o.xs ? o.xs[i % o.xs.length] : a + (b - a) * r();
      x.push(xi); y.push(trueF(preset, xi) + noiseSd(preset, xi, noise) * r.normal());
    }
    if (preset === 'outliers' && special) for (let i = 0; i < nOut; i++) { const xi = 0.35 + 0.6 * r(); x.push(xi); y.push(trueF(preset, xi) - 0.95 - 0.4 * r()); }
    if (preset === 'leverage' && special) { x.push(0.95); y.push(trueF(preset, 0.95) - 1.15); }
    return { x, y };
  }

  /* ---------- features φ(x): polynomial or radial basis functions ---------- */
  function featureMap(p) {
    if (p.basis === 'rbf') {
      const m = Math.max(2, p.centers || 8), s = p.width || 0.25, c = Array.from({ length: m }, (_, k) => -1 + 2 * k / (m - 1));
      return { basis: 'rbf', centers: c, width: s, p: m, names: c.map((_, k) => 'φ' + (k + 1)), tex: c.map((_, k) => `\\phi_{${k + 1}}`),
        phi: x => c.map(ck => Math.exp(-((x - ck) ** 2) / (2 * s * s))) };
    }
    const d = Math.max(1, p.degree || 1);
    return { basis: 'poly', degree: d, p: d, names: Array.from({ length: d }, (_, j) => j ? 'x^' + (j + 1) : 'x'), tex: Array.from({ length: d }, (_, j) => j ? `x^{${j + 1}}` : 'x'),
      phi: x => { const f = []; let v = 1; for (let j = 0; j < d; j++) { v *= x; f.push(v); } return f; } };
  }
  // standardize columns (divisor n); a constant column keeps sd = 1
  function standardize(F) {
    const n = F.length, p = F[0].length, mu = zeros(p), sd = zeros(p);
    for (const f of F) for (let j = 0; j < p; j++) mu[j] += f[j] / n;
    for (const f of F) for (let j = 0; j < p; j++) sd[j] += (f[j] - mu[j]) ** 2 / n;
    for (let j = 0; j < p; j++) { sd[j] = Math.sqrt(sd[j]); if (!(sd[j] > 1e-12 * (1 + Math.abs(mu[j])))) sd[j] = 1; }
    return { mu, sd, Z: F.map(f => f.map((v, j) => (v - mu[j]) / sd[j])) };
  }

  /* ---------- least squares by Householder QR (stable for high polynomial degrees) ---------- */
  // rows: n arrays of length p, n ≥ p. Returns { x, R (p×p upper, rows), rdiag, rank }
  function lstsq(rows, b) {
    const n = rows.length, p = rows[0].length, a = new Float64Array(n * p), bb = Float64Array.from(b), rd = new Float64Array(p);
    for (let i = 0; i < n; i++) for (let j = 0; j < p; j++) a[j * n + i] = rows[i][j];
    for (let k = 0; k < p; k++) {
      let nrm = 0; for (let i = k; i < n; i++) nrm = Math.hypot(nrm, a[k * n + i]);
      if (nrm === 0) { rd[k] = 0; continue; }
      if (a[k * n + k] < 0) nrm = -nrm;
      for (let i = k; i < n; i++) a[k * n + i] /= nrm;
      a[k * n + k] += 1;
      for (let j = k + 1; j < p; j++) { let s = 0; for (let i = k; i < n; i++) s += a[k * n + i] * a[j * n + i]; s = -s / a[k * n + k]; for (let i = k; i < n; i++) a[j * n + i] += s * a[k * n + i]; }
      let s = 0; for (let i = k; i < n; i++) s += a[k * n + i] * bb[i]; s = -s / a[k * n + k]; for (let i = k; i < n; i++) bb[i] += s * a[k * n + i];
      rd[k] = -nrm;
    }
    const R = zeros(p, p);
    for (let k = 0; k < p; k++) { R[k][k] = rd[k]; for (let j = k + 1; j < p; j++) R[k][j] = a[j * n + k]; }
    const mx = Math.max(...Array.from(rd, Math.abs)), x = zeros(p);
    let rank = 0; for (let k = 0; k < p; k++) if (Math.abs(rd[k]) > 1e-10 * mx) rank++;
    for (let k = p - 1; k >= 0; k--) { let s = bb[k]; for (let j = k + 1; j < p; j++) s -= R[k][j] * x[j]; x[k] = R[k][k] ? s / R[k][k] : 0; }
    return { x, R, rdiag: Array.from(rd), rank };
  }
  // ‖R⁻ᵀ z‖² = zᵀ(RᵀR)⁻¹z (forward substitution)
  function quadR(R, z) { const p = z.length, u = zeros(p); let s2 = 0; for (let i = 0; i < p; i++) { let s = z[i]; for (let k = 0; k < i; k++) s -= R[k][i] * u[k]; u[i] = s / R[i][i]; s2 += u[i] * u[i]; } return s2; }

  /* ---------- coordinate descent for the lasso and the elastic net (centered y, standardized Z) ---------- */
  function cdSolve(Z, yc, lam, rho, o) {
    o = o || {};
    const n = Z.length, p = Z[0].length, cols = Array.from({ length: p }, (_, j) => Float64Array.from(Z, z => z[j]));
    const beta = o.warm ? o.warm.slice() : zeros(p), r = Float64Array.from(yc), sq = cols.map(c => { let s = 0; for (let i = 0; i < n; i++) s += c[i] * c[i]; return s / n; });
    for (let j = 0; j < p; j++) if (beta[j]) for (let i = 0; i < n; i++) r[i] -= cols[j][i] * beta[j];
    const l1 = lam * rho, l2 = lam * (1 - rho), tol = o.tol || 1e-10, maxIt = o.maxIt != null ? o.maxIt : 20000;
    let it = 0;
    for (; it < maxIt; it++) {
      let dmax = 0, bmax = 0;
      for (let j = 0; j < p; j++) {
        const c = cols[j]; let g = 0; for (let i = 0; i < n; i++) g += c[i] * r[i];
        const zj = g / n + sq[j] * beta[j], nb = (zj > l1 ? zj - l1 : zj < -l1 ? zj + l1 : 0) / (sq[j] + l2), d = nb - beta[j];
        if (d) { for (let i = 0; i < n; i++) r[i] -= c[i] * d; beta[j] = nb; }
        dmax = Math.max(dmax, Math.abs(d)); bmax = Math.max(bmax, Math.abs(nb));
      }
      if (dmax <= tol * Math.max(1, bmax)) break;
    }
    return { beta, iters: it + 1, converged: it < maxIt };
  }

  /* ---------- Huber regression with a jointly fitted scale σ (scikit-learn's objective) ---------- */
  function huberObjective(A, y, th, sigma, eps, alpha) {
    let L = y.length * sigma;
    y.forEach((yi, i) => { let f = 0; for (let j = 0; j < th.length; j++) f += A[i][j] * th[j]; const a = Math.abs(yi - f); L += a > eps * sigma ? 2 * eps * a - sigma * eps * eps : a * a / sigma; });
    for (let j = 1; j < th.length; j++) L += alpha * th[j] * th[j];
    return L;
  }
  // exact minimizer over σ of nσ + Σ_in r²/σ + Σ_out (2ε|r| − σε²) for fixed residuals (convex in σ)
  function bestSigma(res, eps) {
    const a = res.map(Math.abs).sort((u, v) => u - v), n = a.length, tot = a.reduce((s, v) => s + v, 0);
    const g = s => { let L = n * s; for (const v of a) L += v > eps * s ? 2 * eps * v - s * eps * eps : v * v / s; return L; };
    let best = null, S = 0, T = tot;
    for (let k = 0; k <= n; k++) {   // σ in (a_k/ε, a_{k+1}/ε]: the first k residuals are inliers
      if (k > 0) { S += a[k - 1] * a[k - 1]; T -= a[k - 1]; }
      const lo = k > 0 ? a[k - 1] / eps : 1e-12, hi = k < n ? a[k] / eps : Infinity;
      if (hi < lo) continue;
      const Ak = n - (n - k) * eps * eps;
      let s = Ak > 0 ? (S > 0 ? Math.sqrt(S / Ak) : lo) : hi;
      s = Math.min(Math.max(s, lo), hi);
      if (!isFinite(s)) continue;
      const L = g(Math.max(s, 1e-12));
      if (!best || L < best.L) best = { s: Math.max(s, 1e-12), L };
    }
    return best ? best.s : 1;
  }
  function huberSolve(Z, y, eps, alpha, o) {
    o = o || {};
    const n = Z.length, p = Z[0].length, A = Z.map(z => [1].concat(z)), maxIt = o.maxIt != null ? o.maxIt : 3000, tol = o.tol || 1e-12;
    // start from (nearly) least squares
    let th = lstsq(A.map((r, i) => r).concat(Array.from({ length: p }, (_, j) => { const e = zeros(p + 1); e[j + 1] = 1e-6; return e; })), y.concat(zeros(p))).x;
    const resid = t => y.map((yi, i) => yi - M.dot(A[i], t));
    let sigma = bestSigma(resid(th), eps), it = 0;
    for (; it < maxIt; it++) {
      const r = resid(th), c = r.map(v => (Math.abs(v) <= eps * sigma ? 1 : eps * sigma / Math.abs(v)));
      const rows = A.map((ai, i) => ai.map(v => v * Math.sqrt(c[i]))), rhs = y.map((yi, i) => yi * Math.sqrt(c[i]));
      const pen = Math.sqrt(alpha * sigma);
      for (let j = 0; j < p; j++) { const e = zeros(p + 1); e[j + 1] = pen; rows.push(e); rhs.push(0); }
      const nt = lstsq(rows, rhs).x, ns = bestSigma(resid(nt), eps);
      const d = Math.max(Math.abs(ns - sigma), ...nt.map((v, j) => Math.abs(v - th[j])));
      th = nt; sigma = ns;
      if (d < tol) break;
    }
    const r = resid(th);
    return { b0: th[0], beta: th.slice(1), sigma, iters: it + 1, converged: it < maxIt, weights: r.map(v => (Math.abs(v) <= eps * sigma ? 1 : eps * sigma / Math.abs(v))), loss: huberObjective(A, y, th, sigma, eps, alpha) };
  }

  /* ---------- gradient descent for least squares and ridge (training step by step) ----------
     J(β) = (1/2n)‖yc − Zβ‖² + (l2/2)‖β‖², from β = 0, step η = 0.5/L with L the largest eigenvalue of ZᵀZ/n + l2.
     The intercept is ȳ from the start (the features are centered). */
  function gdSetup(Z, yc, l2) {
    const n = Z.length, p = Z[0].length, G = zeros(p, p), c = zeros(p);
    for (let i = 0; i < n; i++) for (let j = 0; j < p; j++) { c[j] += Z[i][j] * yc[i] / n; for (let k = 0; k < p; k++) G[j][k] += Z[i][j] * Z[i][k] / n; }
    let u = Array(p).fill(1 / Math.sqrt(p)), L = 0;
    for (let it = 0; it < 200; it++) { const w = G.map(r => M.dot(r, u)), nw = Math.hypot(...w); if (!(nw > 0)) break; L = nw; u = w.map(v => v / nw); }
    return { G, c, l2, eta: 0.5 / (L + l2), L: L + l2 };
  }
  function gdStep(s, beta) { return beta.map((b, j) => b - s.eta * (M.dot(s.G[j], beta) - s.c[j] + s.l2 * b)); }
  function gdRun(s, steps) { let beta = zeros(s.c.length); for (let t = 0; t < steps; t++) beta = gdStep(s, beta); return beta; }
  const GD_MAX = 300, GD_TOL = 1e-3;

  /* ---------- linear models on the features: least squares, ridge, lasso, elastic net, Huber ----------
     p.upTo (training step by step): stop after that many steps of the model's own training: gradient steps (least
     squares, ridge), coordinate-descent sweeps (lasso, elastic net) or reweighting rounds (Huber). See trainSteps. */
  function fitLinear(x, y, p) {
    const n = x.length, fm = featureMap(p), F = x.map(fm.phi), { mu, sd, Z } = standardize(F), k = fm.p, method = p.method || 'ols';
    const lam = p.lambda == null ? 0.01 : p.lambda, rho = method === 'lasso' ? 1 : method === 'enet' ? (p.rho == null ? 0.5 : p.rho) : 0;
    const ybar = y.reduce((s, v) => s + v, 0) / n, yc = y.map(v => v - ybar);
    const m = { kind: 'linear', method, basis: fm.basis, fm, names: fm.names, tex: fm.tex, mu, sd, n, p: k, lambda: lam, rho };
    let R = null;
    m.Z = Z; m.yc = yc;
    if ((method === 'ols' || method === 'ridge') && p.upTo != null) {
      const s = gdSetup(Z, yc, method === 'ridge' ? lam : 0);
      m.beta = gdRun(s, p.upTo); m.b0 = ybar; m.gd = { eta: s.eta, L: s.L, steps: p.upTo };
    } else if (method === 'ols' || method === 'ridge') {
      const nl = method === 'ridge' ? n * lam : 0;
      let rows = Z, rhs = yc;
      const aug = v => { rows = Z.concat(Array.from({ length: k }, (_, j) => { const e = zeros(k); e[j] = Math.sqrt(v); return e; })); rhs = yc.concat(zeros(k)); };
      if (nl > 0) aug(nl);
      let sol = rows.length >= k ? lstsq(rows, rhs) : null;
      if (method === 'ols' && (!sol || sol.rank < k || n < k + 1)) { m.minNorm = true; aug(1e-9 * n); sol = lstsq(rows, rhs); }
      m.beta = sol.x; m.b0 = ybar; R = sol.R;
    } else if (method === 'lasso' || method === 'enet') {
      const s = cdSolve(Z, yc, lam, rho, { warm: p.warm, tol: p.tol, maxIt: p.upTo != null ? p.upTo : p.maxIt });
      m.beta = s.beta; m.b0 = ybar; m.iters = s.iters; m.converged = s.converged;
    } else if (method === 'huber') {
      const eps = p.epsilon || 1.35, alpha = p.alpha == null ? 1e-4 : p.alpha, s = huberSolve(Z, y, eps, alpha, { maxIt: p.upTo != null ? p.upTo : p.maxIt, tol: p.tol });
      Object.assign(m, { beta: s.beta, b0: s.b0, sigma: s.sigma, weights: s.weights, epsilon: eps, alpha, iters: s.iters, loss: s.loss, converged: s.converged });
    }
    const feats = x0 => { const phi = fm.phi(x0); return { phi, z: phi.map((v, j) => (v - mu[j]) / sd[j]) }; };
    m.feats = feats;
    m.predict = x0 => { const { z } = feats(x0); let s = m.b0; for (let j = 0; j < k; j++) s += m.beta[j] * z[j]; return s; };
    m.terms = x0 => { const { phi, z } = feats(x0); return phi.map((v, j) => ({ j, name: fm.names[j], tex: fm.tex[j], phi: v, z: z[j], beta: m.beta[j], term: m.beta[j] * z[j] })); };
    m.explain = x0 => ({ terms: m.terms(x0), b0: m.b0, yhat: m.predict(x0) });
    m.fitted = x.map(m.predict); m.resid = y.map((v, i) => v - m.fitted[i]);
    m.rss = m.resid.reduce((s, v) => s + v * v, 0);
    m.nonzero = m.beta.filter(v => Math.abs(v) > 1e-12).length;
    // leverage h_ii = 1/n + z_iᵀ(ZᵀZ + nλI)⁻¹z_i (least squares: λ = 0) and Cook's distance (least squares only)
    if (R && R.every((r, i) => Math.abs(r[i]) > 0)) {
      m.lev = Z.map(z => 1 / n + quadR(R, z));
      m.df = m.lev.reduce((s, v) => s + v, 0);
      if (method === 'ols' && !m.minNorm && n > k + 1) {
        m.pp = k + 1; m.s2 = m.rss / (n - k - 1);
        m.cook = m.resid.map((e, i) => (e * e / (m.pp * m.s2)) * m.lev[i] / (1 - m.lev[i]) ** 2);
      }
    } else m.df = method === 'huber' ? k + 1 : m.nonzero + 1;
    return m;
  }

  /* ---------- k-nearest-neighbor regression ---------- */
  function fitKNN(x, y, p) {
    const n = x.length, k = Math.max(1, Math.min(p.k || 5, n)), weights = p.weights || 'uniform';
    const neighbors = x0 => x.map((xi, i) => ({ i, d: Math.abs(x0 - xi) })).sort((a, b) => a.d - b.d || a.i - b.i).slice(0, k);
    const predict = x0 => {
      const nb = neighbors(x0);
      if (weights === 'distance') {
        const z = nb.filter(t => t.d === 0);
        if (z.length) return z.reduce((s, t) => s + y[t.i], 0) / z.length;   // as scikit-learn: exact matches share the weight
        let sw = 0, s = 0; for (const t of nb) { sw += 1 / t.d; s += y[t.i] / t.d; } return s / sw;
      }
      return nb.reduce((s, t) => s + y[t.i], 0) / nb.length;
    };
    const m = { kind: 'knn', method: 'knn', k, weights, n, neighbors, predict, df: n / k, ybar: y.reduce((s, v) => s + v, 0) / n,
      explain: x0 => { const nb = neighbors(x0), zero = nb.some(t => t.d === 0); return { neighbors: nb.map(t => ({ i: t.i, d: t.d, y: y[t.i], w: weights === 'distance' ? (zero ? (t.d === 0 ? 1 : 0) : 1 / t.d) : 1 })), yhat: predict(x0) }; } };
    m.fitted = x.map(predict); m.resid = y.map((v, i) => v - m.fitted[i]); m.rss = m.resid.reduce((s, v) => s + v * v, 0);
    return m;
  }

  /* ---------- regression tree (CART with squared error) ---------- */
  function fitTree(x, y, p) {
    // p.upTo (training step by step): grow only that many levels
    const maxDepth = Math.min(p.maxDepth == null ? 3 : p.maxDepth, p.upTo != null ? p.upTo : Infinity), minLeaf = p.minLeaf || 1;
    let nid = 0;
    const node = (ids, depth, lo, hi) => {
      const n = ids.length; let s = 0; for (const i of ids) s += y[i];
      const mean = s / n; let sse = 0; for (const i of ids) sse += (y[i] - mean) ** 2;
      const nd = { id: nid++, n, value: mean, mse: sse / n, sse, depth, lo, hi };
      if (depth >= maxDepth || n < 2 || n < 2 * minLeaf || sse / n <= 1e-14) return nd;
      const srt = ids.slice().sort((a, b) => x[a] - x[b] || a - b);
      let sl = 0, ql = 0, best = null; const sq = srt.reduce((t, i) => t + y[i] * y[i], 0);
      for (let t = 0; t < n - 1; t++) {
        const yi = y[srt[t]]; sl += yi; ql += yi * yi;
        const nl = t + 1, nr = n - nl;
        if (x[srt[t + 1]] - x[srt[t]] < 1e-12 || nl < minLeaf || nr < minLeaf) continue;
        const sseL = ql - sl * sl / nl, sseR = (sq - ql) - (s - sl) ** 2 / nr, gain = sse - sseL - sseR;
        if (!best || gain > best.gain + 1e-12) best = { thr: (x[srt[t]] + x[srt[t + 1]]) / 2, gain, sseL, sseR };
      }
      if (!best || best.gain <= 1e-15) return nd;
      nd.threshold = best.thr; nd.gain = best.gain;
      nd.left = node(ids.filter(i => x[i] <= best.thr), depth + 1, lo, best.thr);
      nd.right = node(ids.filter(i => x[i] > best.thr), depth + 1, best.thr, hi);
      return nd;
    };
    const root = node(x.map((_, i) => i), 0, -Infinity, Infinity);
    const path = x0 => { const out = [root]; let t = root; while (t.left) { t = x0 <= t.threshold ? t.left : t.right; out.push(t); } return out; };
    const leaves = []; (function walk(t) { if (t.left) { walk(t.left); walk(t.right); } else leaves.push(t); })(root);
    const predict = x0 => { const pth = path(x0); return pth[pth.length - 1].value; };
    const m = { kind: 'tree', method: 'tree', root, leaves, path, predict, maxDepth, minLeaf, df: leaves.length, depth: Math.max(...leaves.map(l => l.depth)), explain: x0 => ({ path: path(x0), yhat: predict(x0) }) };
    m.leafOf = x0 => { const pth = path(x0); return pth[pth.length - 1]; };
    m.members = leaf => x.map((xi, i) => i).filter(i => m.leafOf(x[i]) === leaf);
    m.fitted = x.map(predict); m.resid = y.map((v, i) => v - m.fitted[i]); m.rss = m.resid.reduce((s, v) => s + v * v, 0);
    return m;
  }

  const METHODS = {
    ols: { name: 'Least squares', linear: true }, ridge: { name: 'Ridge', linear: true }, lasso: { name: 'Lasso', linear: true },
    enet: { name: 'Elastic net', linear: true }, huber: { name: 'Huber (robust)', linear: true },
    knn: { name: 'k-nearest neighbors' }, tree: { name: 'Regression tree' }
  };
  function fit(x, y, p) {
    if (!x.length) throw new Error('no points');
    if (p.method === 'knn') return fitKNN(x, y, p);
    if (p.method === 'tree') return fitTree(x, y, p);
    return fitLinear(x, y, p);
  }
  const mse = (m, x, y) => (x.length ? x.reduce((s, xi, i) => s + (y[i] - m.predict(xi)) ** 2, 0) / x.length : NaN);

  /* ---------- training step by step: how many steps the full fit takes, and what one step is ----------
     Fitting with { upTo: k } stops after k of them; k = total gives the full fit (gradient descent: within 0.1% of the
     exact coefficients, or GD_MAX steps if the features are badly conditioned, reached false). k-NN has none (null). */
  const STEP = { ols: 'Gradient step', ridge: 'Gradient step', lasso: 'Sweep', enet: 'Sweep', huber: 'Reweighting round', tree: 'Level' };
  function trainSteps(m) {
    if (!m || m.err || !STEP[m.method]) return null;
    const unit = STEP[m.method];
    if (m.kind === 'tree') return { total: m.depth, unit, first: 0, reached: true };
    if (m.method !== 'ols' && m.method !== 'ridge') return { total: m.iters, unit, first: 0, reached: m.converged !== false };
    const s = gdSetup(m.Z, m.yc, m.method === 'ridge' ? m.lambda : 0), nb = Math.hypot(...m.beta);
    let beta = zeros(m.p), t = 0;
    while (t < GD_MAX && Math.hypot(...beta.map((b, j) => b - m.beta[j])) > GD_TOL * (1 + nb)) { beta = gdStep(s, beta); t++; }
    return { total: t, unit, first: 0, reached: t < GD_MAX, eta: s.eta, L: s.L };
  }

  /* ---------- coefficient paths: standardized coefficients against log λ (warm starts from large λ) ---------- */
  const LAM_RANGE = [1e-5, 3];
  function lambdaGrid(count) { const c = count || 61, a = Math.log10(LAM_RANGE[0]), b = Math.log10(LAM_RANGE[1]); return Array.from({ length: c }, (_, i) => Math.pow(10, b - (b - a) * i / (c - 1))); }
  function coefPath(x, y, p, lams) {
    lams = lams || lambdaGrid();
    const B = []; let warm = null;
    for (const lam of lams) {
      const m = fitLinear(x, y, Object.assign({}, p, { lambda: lam, warm, tol: p.pathTol || 1e-7, maxIt: p.pathIt || 3000 }));
      B.push(m.beta.slice()); warm = m.beta;
    }
    return { lams, B };
  }

  /* ---------- bias and variance: refit on many training sets drawn from the true curve ---------- */
  // o: { n, noise, R, seed, grid, fixedX, keepSets }. Training sets use the clean process: f(x) + Gaussian noise.
  function biasVariance(preset, p, o) {
    const R = o.R || 50, grid = o.grid, G = grid.length, preds = [], sets = [];
    const xs = o.fixedX ? makeData(preset, { n: o.n, noise: 0, seed: o.seed, clean: true }).x : null;
    for (let r = 0; r < R; r++) {
      const D = makeData(preset, { n: o.n, noise: o.noise, seed: (o.seed || 1) * 7919 + r + 1, clean: true, xs });
      if (o.keepSets) sets.push(D);
      try { const m = fit(D.x, D.y, Object.assign({}, p, { maxIt: p.maxIt || 400, tol: p.tol || 1e-8 })); preds.push(grid.map(m.predict)); }
      catch (e) { preds.push(grid.map(() => NaN)); }
    }
    const f = grid.map(g => trueF(preset, g)), mean = zeros(G), bias2 = zeros(G), vari = zeros(G), noise = grid.map(g => noiseSd(preset, g, o.noise) ** 2);
    for (let j = 0; j < G; j++) {
      let s = 0; for (let r = 0; r < R; r++) s += preds[r][j]; mean[j] = s / R;
      let v = 0; for (let r = 0; r < R; r++) v += (preds[r][j] - mean[j]) ** 2; vari[j] = v / R;
      bias2[j] = (mean[j] - f[j]) ** 2;
    }
    return { grid, f, mean, bias2, var: vari, noise, preds, sets, R };
  }

  /* ---------- error against complexity: training error, 5-fold cross-validation, a fresh test set ---------- */
  function complexitySpec(p, n) {
    if (p.method === 'knn') { const mx = Math.max(1, Math.min(40, Math.floor(0.8 * n))); return { key: 'k', label: 'neighbors k', values: Array.from({ length: mx }, (_, i) => mx - i) }; }
    if (p.method === 'tree') return { key: 'maxDepth', label: 'maximum depth', values: Array.from({ length: 10 }, (_, i) => i + 1) };
    if (p.basis === 'rbf') return { key: 'centers', label: 'number of basis functions', values: Array.from({ length: 19 }, (_, i) => i + 2) };
    return { key: 'degree', label: 'polynomial degree', values: Array.from({ length: 12 }, (_, i) => i + 1) };
  }
  function folds(n, K, seed) { const r = rng(seed || 5), idx = r.shuffle(Array.from({ length: n }, (_, i) => i)), f = new Array(n); idx.forEach((i, t) => (f[i] = t % K)); return f; }
  function cvMSE(x, y, p, K, seed) {
    const f = folds(x.length, K, seed); let s = 0, cnt = 0;
    for (let k = 0; k < K; k++) {
      const tr = [], te = []; f.forEach((v, i) => (v === k ? te : tr).push(i));
      if (!te.length || tr.length < 2) continue;
      const q = Object.assign({}, p); if (q.method === 'knn') q.k = Math.min(q.k, tr.length);
      try { const m = fit(tr.map(i => x[i]), tr.map(i => y[i]), q); for (const i of te) { s += (y[i] - m.predict(x[i])) ** 2; cnt++; } } catch (e) { /* skip fold */ }
    }
    return cnt ? s / cnt : NaN;
  }
  function complexityCurve(x, y, p, o) {
    o = o || {};
    const spec = complexitySpec(p, x.length), test = makeData(o.preset || 'linear', { n: o.nTest || 300, noise: o.noise == null ? 0.25 : o.noise, seed: 99991, clean: true });
    const rows = spec.values.map(v => {
      const q = Object.assign({}, p, { [spec.key]: v, maxIt: p.maxIt || 300, tol: p.tol || 1e-8 });
      try { const m = fit(x, y, q); return { v, train: mse(m, x, y), cv: x.length >= 5 ? cvMSE(x, y, q, 5, o.seed || 5) : NaN, test: mse(m, test.x, test.y), df: m.df }; }
      catch (e) { return { v, train: NaN, cv: NaN, test: NaN }; }
    });
    return { spec, rows };
  }

  /* ---------- the explain modes: the prediction as a sum, influence, the gap between two models, a guess ---------- */
  // parts(m, x0, top): ŷ(x0) = base.v + Σ items[].v, the "evidence adds up" view of every method.
  //   linear: b + Σ β_j z_j(x0), the `top` largest terms first and the rest together (id 'wo');
  //   k-NN:   ȳ + Σ w_i (y_i − ȳ) / Σw over the k neighbors, nearest first (the rest together, id 'nbo');
  //   tree:   the root mean plus, for each cut on the path, the child's mean minus its parent's mean.
  // rows: the number of item rows this fitted model can ever need (it does not depend on x0, so a panel built
  // from it keeps its height while x0 moves).
  function parts(m, x0, top) {
    top = top || 6;
    const lump = (its, id) => { if (its.length <= top) return its; const rest = its.slice(top); return its.slice(0, top).concat([{ id, v: rest.reduce((s, t) => s + t.v, 0), n: rest.length, rest }]); };
    if (m.kind === 'linear') {
      const t = m.terms(x0).sort((a, b) => Math.abs(b.term) - Math.abs(a.term) || a.j - b.j);
      return { kind: 'linear', base: { id: 'b', v: m.b0 }, items: lump(t.map(r => ({ id: 'w' + r.j, j: r.j, phi: r.phi, z: r.z, beta: r.beta, v: r.term })), 'wo'), total: m.predict(x0), rows: Math.min(m.p, top) + (m.p > top ? 1 : 0) };
    }
    if (m.kind === 'knn') {
      const e = m.explain(x0), sw = e.neighbors.reduce((s, t) => s + t.w, 0);
      const its = e.neighbors.map((t, r) => ({ id: 'nb' + r, r, i: t.i, d: t.d, y: t.y, share: t.w / sw, v: t.w * (t.y - m.ybar) / sw }));
      return { kind: 'knn', base: { id: 'mean', v: m.ybar }, items: lump(its, 'nbo'), total: m.predict(x0), sw, rows: Math.min(m.k, top) + (m.k > top ? 1 : 0) };
    }
    const p = m.path(x0), items = [];
    for (let t = 1; t < p.length; t++) items.push({ id: 'n' + p[t].id, node: p[t], parent: p[t - 1], yes: p[t] === p[t - 1].left, v: p[t].value - p[t - 1].value });
    return { kind: 'tree', base: { id: 'n' + m.root.id, v: m.root.value }, items, total: p[p.length - 1].value, path: p, rows: m.depth };
  }
  // influence of each training point: refit without it and measure how far the fitted values move,
  //   I_i = (1/n) Σ_j (ŷ(x_j) − ŷ_(−i)(x_j))².  For least squares this is Cook's distance times p·s²/n.
  function influence(x, y, p) {
    const n = x.length, m = fit(x, y, p), out = [];
    for (let i = 0; i < n; i++) {
      const xo = x.filter((_, j) => j !== i), yo = y.filter((_, j) => j !== i);
      let s = NaN;
      try { const mo = fit(xo, yo, p); s = 0; for (let j = 0; j < n; j++) s += (m.fitted[j] - mo.predict(x[j])) ** 2; s /= n; } catch (e) { /* not fittable without it */ }
      out.push(s);
    }
    return out;
  }
  // how far apart two fitted curves are on [-1, 1]: the mean and the largest |ŷ_A − ŷ_B| on G evenly spaced places
  function gap(mA, mB, G) {
    G = G || 201; let s = 0, mx = -1, at = 0;
    for (let i = 0; i < G; i++) { const x = -1 + 2 * i / (G - 1), d = Math.abs(mA.predict(x) - mB.predict(x)); s += d; if (d > mx) { mx = d; at = x; } }
    return { mean: s / G, max: mx, at };
  }
  // a guess g of ŷ counts as right when it is within a tenth of the spread of the training targets (at least 0.05)
  function guessScore(yhat, g, ys) {
    const tol = Math.max(0.05, 0.1 * (Math.max(...ys) - Math.min(...ys))), err = Math.abs(g - yhat);
    return { err, tol, ok: err <= tol };
  }

  return { PRESETS, trueF, noiseSd, xRange, makeData, featureMap, standardize, lstsq, quadR, cdSolve, huberSolve, huberObjective, bestSigma, fitLinear, fitKNN, fitTree, METHODS, fit, mse, LAM_RANGE, lambdaGrid, coefPath, biasVariance, complexitySpec, folds, cvMSE, complexityCurve, parts, influence, gap, guessScore, trainSteps, gdSetup, gdRun, GD_MAX };
});
