/* Bayesian inference and sampling lab: the algorithms, with no DOM, so tools/check_playgrounds.py can test them in
   node against SciPy and scikit-learn. Three parts:
     (a) conjugate updating: Beta–Binomial (a coin) and Normal–Normal (a mean with known noise)
     (b) Gaussian process regression: kernels, posterior mean and variance, log marginal likelihood and its gradient,
         posterior samples, and gradient ascent on the hyperparameters
     (c) Markov chain Monte Carlo on 2-D targets: random-walk Metropolis–Hastings, Gibbs, Hamiltonian Monte Carlo and
         the Metropolis-adjusted Langevin algorithm; every proposal is recorded with the numbers used to accept it.
   The page (bayes.js) draws and explains from these same objects. */
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const A = factory(node ? require('./pgmath.js') : root.PGM);
  if (node) module.exports = A; else (root.PGA = root.PGA || {}).bayes = A;
})(typeof self !== 'undefined' ? self : this, function (M) {
  'use strict';
  const { rng, zeros, cholesky, logsumexp } = M;

  /* ---------- special functions ---------- */
  const LG = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  function lnGamma(x) {
    if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lnGamma(1 - x);
    x -= 1; let a = LG[0]; const t = x + 7.5;
    for (let i = 1; i < 9; i++) a += LG[i] / (x + i);
    return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
  }
  const betaln = (a, b) => lnGamma(a) + lnGamma(b) - lnGamma(a + b);
  function betacf(a, b, x) {   // continued fraction for the incomplete beta (modified Lentz)
    const TINY = 1e-300; let c = 1, d = 1 - (a + b) * x / (a + 1); if (Math.abs(d) < TINY) d = TINY; d = 1 / d; let h = d;
    for (let m = 1; m <= 500; m++) {
      const m2 = 2 * m; let aa = m * (b - m) * x / ((a + m2 - 1) * (a + m2));
      d = 1 + aa * d; if (Math.abs(d) < TINY) d = TINY; c = 1 + aa / c; if (Math.abs(c) < TINY) c = TINY; d = 1 / d; h *= d * c;
      aa = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1));
      d = 1 + aa * d; if (Math.abs(d) < TINY) d = TINY; c = 1 + aa / c; if (Math.abs(c) < TINY) c = TINY; d = 1 / d; const del = d * c; h *= del;
      if (Math.abs(del - 1) < 1e-15) break;
    }
    return h;
  }
  // regularized incomplete beta I_x(a, b) = P(X ≤ x) for X ~ Beta(a, b)
  function betainc(a, b, x) {
    if (x <= 0) return 0; if (x >= 1) return 1;
    const lbt = a * Math.log(x) + b * Math.log1p(-x) - betaln(a, b);
    return x < (a + 1) / (a + b + 2) ? Math.exp(lbt) * betacf(a, b, x) / a : 1 - Math.exp(lbt) * betacf(b, a, 1 - x) / b;
  }
  const betaLogPdf = (p, a, b) => (p <= 0 || p >= 1 ? (p === 0 && a === 1 ? Math.log(b) : p === 1 && b === 1 ? Math.log(a) : -Infinity) : (a - 1) * Math.log(p) + (b - 1) * Math.log1p(-p) - betaln(a, b));
  const betaPdf = (p, a, b) => Math.exp(betaLogPdf(p, a, b));
  function betaQuantile(q, a, b) { let lo = 0, hi = 1; for (let i = 0; i < 200; i++) { const mid = (lo + hi) / 2; if (betainc(a, b, mid) < q) lo = mid; else hi = mid; if (hi - lo < 1e-15) break; } return (lo + hi) / 2; }
  // P(k heads in the next m flips) under Beta(a, b): the beta-binomial distribution
  const betaBinomPmf = (k, m, a, b) => Math.exp(lnGamma(m + 1) - lnGamma(k + 1) - lnGamma(m - k + 1) + betaln(k + a, m - k + b) - betaln(a, b));
  // regularized lower incomplete gamma P(a, x) (series or continued fraction)
  function gammp(a, x) {
    if (x <= 0) return 0;
    if (x < a + 1) { let ap = a, sum = 1 / a, del = sum; for (let n = 0; n < 500; n++) { ap++; del *= x / ap; sum += del; if (Math.abs(del) < Math.abs(sum) * 1e-16) break; } return sum * Math.exp(-x + a * Math.log(x) - lnGamma(a)); }
    let b = x + 1 - a, c = 1e300, d = 1 / b, h = d;
    for (let i = 1; i < 500; i++) { const an = -i * (i - a); b += 2; d = an * d + b; if (Math.abs(d) < 1e-300) d = 1e-300; c = b + an / c; if (Math.abs(c) < 1e-300) c = 1e-300; d = 1 / d; const del = d * c; h *= del; if (Math.abs(del - 1) < 1e-16) break; }
    return 1 - Math.exp(-x + a * Math.log(x) - lnGamma(a)) * h;
  }
  const erf = x => (x >= 0 ? 1 : -1) * gammp(0.5, x * x);
  const normCdf = x => (x < -5 ? 0.5 * (1 - gammp(0.5, x * x / 2)) * 1 : 0.5 * (1 + erf(x / Math.SQRT2)));
  const normPdf = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));
  function normQuantile(p) {   // Acklam's approximation, then two Newton steps
    const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.383577518672690e2, -3.066479806614716e1, 2.506628277459239],
      b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1],
      c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783],
      d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
    let x;
    if (p < 0.02425) { const q = Math.sqrt(-2 * Math.log(p)); x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    else if (p > 1 - 0.02425) { const q = Math.sqrt(-2 * Math.log(1 - p)); x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    else { const q = p - 0.5, r = q * q; x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1); }
    for (let i = 0; i < 2; i++) x -= (normCdf(x) - p) / normPdf(x, 0, 1);
    return x;
  }

  /* ---------- (a) conjugate updating ---------- */
  // coin: prior Beta(a, b); flips: array of 1 (heads) and 0 (tails). level: credible mass (e.g. 0.95), equal-tailed
  function coinPosterior(a, b, flips, level) {
    level = level || 0.95;
    const h = flips.reduce((s, v) => s + v, 0), n = flips.length, t = n - h, A2 = a + h, B2 = b + t;
    return { a0: a, b0: b, heads: h, tails: t, n, a: A2, b: B2, mean: A2 / (A2 + B2), sd: Math.sqrt(A2 * B2 / ((A2 + B2) ** 2 * (A2 + B2 + 1))),
      map: A2 > 1 && B2 > 1 ? (A2 - 1) / (A2 + B2 - 2) : null, mle: n ? h / n : null, level,
      ci: [betaQuantile((1 - level) / 2, A2, B2), betaQuantile((1 + level) / 2, A2, B2)], predHeads: A2 / (A2 + B2) };
  }
  // mean with known noise: prior N(mu0, tau0²), data x_i ~ N(mu, sigma²)
  function normalPosterior(mu0, tau0, sigma, xs, level) {
    level = level || 0.95;
    const n = xs.length, sx = xs.reduce((s, v) => s + v, 0), prec = 1 / (tau0 * tau0) + n / (sigma * sigma), tau = Math.sqrt(1 / prec);
    const mu = (mu0 / (tau0 * tau0) + sx / (sigma * sigma)) / prec, z = normQuantile((1 + level) / 2);
    return { mu0, tau0, sigma, n, sum: sx, xbar: n ? sx / n : null, mu, tau, prec, level, z, ci: [mu - z * tau, mu + z * tau], map: mu, mle: n ? sx / n : null,
      pred: { mean: mu, sd: Math.sqrt(tau * tau + sigma * sigma) }, weightPrior: (1 / (tau0 * tau0)) / prec };
  }

  /* ---------- (a′) Bayes' rule piece by piece, for the explain modes (bayes.js Detective, Storyteller, Guess first) ---------- */
  const normLogPdf = (x, m, s) => -0.5 * ((x - m) / s) ** 2 - Math.log(s) - 0.5 * Math.log(2 * Math.PI);
  // coin, prior Beta(a, b) (or any earlier posterior), flips: the evidence p(D) = B(a + h, b + t) / B(a, b), its
  // chain-rule factors log p(x_t | x_1..x_{t−1}) (they add up to log p(D)), the pseudo-counts that add up to the
  // posterior's (a′ = a + h, b′ = b + t), and at a point θ the four terms of Bayes' rule: log prior + log likelihood
  // − log evidence = log posterior
  function coinBayes(a, b, flips, th) {
    const n = flips.length, h = flips.reduce((s, v) => s + v, 0), t = n - h, seq = [];
    let a1 = a, b1 = b;
    for (const f of flips) { seq.push(Math.log((f ? a1 : b1) / (a1 + b1))); if (f) a1++; else b1++; }
    const out = { n, h, t, a2: a + h, b2: b + t, mean: (a + h) / (a + b + n), lev: betaln(a + h, b + t) - betaln(a, b), seq, parts: { a: [a, h], b: [b, t] } };
    if (th != null) {
      const tc = M.clamp(th, 1e-9, 1 - 1e-9);
      Object.assign(out, { th: tc, lpr: betaLogPdf(tc, a, b), llk: h * Math.log(tc) + t * Math.log1p(-tc), lpo: betaLogPdf(tc, a + h, b + t) });
    }
    return out;
  }
  // mean with known noise, prior N(mu0, tau0²): the evidence is a multivariate normal N(x; mu0·1, σ²I + τ0²·11ᵀ),
  // written in closed form (Sherman–Morrison) and, separately, as the chain-rule factors N(x_t; μ_{t−1}, τ_{t−1}² + σ²).
  // parts: precisions add (1/τn² = 1/τ0² + n/σ²) and the posterior mean is w0·μ0 + (1 − w0)·x̄
  function normalBayes(mu0, tau0, sigma, xs, th) {
    const n = xs.length, s2 = sigma * sigma, t2 = tau0 * tau0;
    let S1 = 0, S2 = 0; for (const x of xs) { const d = x - mu0; S1 += d; S2 += d * d; }
    const lev = -0.5 * (n * Math.log(2 * Math.PI) + 2 * n * Math.log(sigma) + Math.log1p(n * t2 / s2) + (S2 - t2 * S1 * S1 / (s2 + n * t2)) / s2);
    const seq = []; let m = mu0, v = t2;
    for (const x of xs) { const pv = v + s2; seq.push(-0.5 * Math.log(2 * Math.PI * pv) - (x - m) ** 2 / (2 * pv)); const pr = 1 / v + 1 / s2; m = (m / v + x / s2) / pr; v = 1 / pr; }
    const q = normalPosterior(mu0, tau0, sigma, xs), w0 = q.weightPrior;
    const out = { n, mu: q.mu, tau: q.tau, mean: q.mu, xbar: q.xbar, w0, lev, seq, parts: { prec: [1 / t2, n / s2], w: [w0, 1 - w0], mean: [w0 * mu0, n ? (1 - w0) * q.xbar : 0] } };
    if (th != null) Object.assign(out, { th, lpr: normLogPdf(th, mu0, tau0), llk: xs.reduce((s, x) => s + normLogPdf(x, th, sigma), 0), lpo: normLogPdf(th, q.mu, q.tau) });
    return out;
  }
  // the student's own observations. coin: H and T (or 1 and 0, or the words heads and tails), in any grouping;
  // mean: numbers separated by spaces, commas, semicolons or new lines (a point for decimals). Unread entries are listed.
  function parseObs(text, kind, max) {
    max = max || 1000;
    const out = { values: [], bad: [], cut: 0, outside: 0 };
    for (const tk of String(text || '').split(/[\s,;]+/).filter(Boolean)) {
      if (kind === 'coin') {
        if (/^[HT]+$/i.test(tk) || /^[01]+$/.test(tk)) for (const c of tk) out.values.push(/[H1]/i.test(c) ? 1 : 0);
        else if (/^heads?$/i.test(tk)) out.values.push(1);
        else if (/^tails?$/i.test(tk)) out.values.push(0);
        else out.bad.push(tk);
      } else {
        const v = Number(tk.replace(/^[−–]/, '-'));
        if (isFinite(v)) out.values.push(v); else out.bad.push(tk);
      }
    }
    if (out.values.length > max) { out.cut = out.values.length - max; out.values = out.values.slice(0, max); }
    if (kind !== 'coin') out.outside = out.values.filter(v => Math.abs(v) > 5).length;
    return out;
  }
  // the choices of a guessing round: the right value first, then the distractors that are at least tol away from every
  // value kept; sorted by value, so the position of a button does not give the answer away
  function guessOptions(right, others, tol) {
    const vals = [right];
    for (const v of others) if (v != null && isFinite(v) && vals.every(u => Math.abs(u - v) >= tol)) vals.push(v);
    return vals.map((v, i) => ({ v, right: i === 0 })).sort((p, q) => p.v - q.v);
  }

  /* ---------- (b) Gaussian process regression ---------- */
  const KERNELS = { rbf: 'RBF (squared exponential)', matern: 'Matérn 3/2', periodic: 'Periodic', linear: 'Linear', sum: 'Linear + periodic' };
  const KPARAMS = { rbf: ['amp', 'ell'], matern: ['amp', 'ell'], periodic: ['amp', 'ell', 'period'], linear: ['slope', 'bias'], sum: ['slope', 'bias', 'amp', 'ell', 'period'] };
  const BOUNDS = { amp: [0.05, 5], ell: [0.02, 3], period: [0.05, 3], slope: [0.01, 5], bias: [0.01, 5], noise: [0.005, 2] };
  // value and gradient with respect to the log of each hyperparameter
  function kernelParts(kind, th, x, z) {
    const d = Math.abs(x - z), g = {};
    let k = 0;
    if (kind === 'linear' || kind === 'sum') { const kl = th.bias * th.bias + th.slope * th.slope * x * z; k += kl; g.bias = 2 * th.bias * th.bias; g.slope = 2 * th.slope * th.slope * x * z; }
    if (kind === 'rbf') { const e = Math.exp(-d * d / (2 * th.ell * th.ell)), a2 = th.amp * th.amp; k += a2 * e; g.amp = 2 * a2 * e; g.ell = a2 * e * d * d / (th.ell * th.ell); }
    if (kind === 'matern') { const u = Math.sqrt(3) * d / th.ell, e = Math.exp(-u), a2 = th.amp * th.amp; k += a2 * (1 + u) * e; g.amp = 2 * a2 * (1 + u) * e; g.ell = a2 * u * u * e; }
    if (kind === 'periodic' || kind === 'sum') {
      const arg = Math.PI * d / th.period, s = Math.sin(arg), e = Math.exp(-2 * s * s / (th.ell * th.ell)), a2 = th.amp * th.amp; k += a2 * e;
      g.amp = 2 * a2 * e; g.ell = a2 * e * 4 * s * s / (th.ell * th.ell); g.period = a2 * e * 4 * s * Math.cos(arg) * arg / (th.ell * th.ell);
    }
    return { k, g };
  }
  const kfun = (kind, th) => (x, z) => kernelParts(kind, th, x, z).k;
  // fit: X (inputs), y (targets), th (hyperparameters incl. noise). Posterior with zero prior mean.
  function gpFit(X, y, kind, th) {
    const n = X.length, k = kfun(kind, th), s2 = th.noise * th.noise;
    const m = { kind, th, X, y, n, k };
    if (!n) { m.mean = () => 0; m.var = x => k(x, x); m.lml = 0; m.explain = x => ({ kstar: [], w: [], alpha: [], contrib: [], mean: 0, var: k(x, x), kxx: k(x, x), reduce: 0 }); return m; }
    const K = X.map((a, i) => X.map((b, j) => k(a, b) + (i === j ? s2 : 0)));
    let L = null, jitter = 0;
    for (let t = 0; t < 8 && !L; t++) { try { L = cholesky(jitter ? K.map((r, i) => r.map((v, j) => v + (i === j ? jitter : 0))) : K); } catch (e) { jitter = jitter ? jitter * 10 : 1e-10 * Math.max(1, K[0][0]); } }
    if (!L) throw new Error('kernel matrix is not positive definite');
    const fwd = b => { const u = zeros(n); for (let i = 0; i < n; i++) { let s = b[i]; for (let j = 0; j < i; j++) s -= L[i][j] * u[j]; u[i] = s / L[i][i]; } return u; };
    const bwd = b => { const u = zeros(n); for (let i = n - 1; i >= 0; i--) { let s = b[i]; for (let j = i + 1; j < n; j++) s -= L[j][i] * u[j]; u[i] = s / L[i][i]; } return u; };
    const alpha = bwd(fwd(y));
    let ld = 0; for (let i = 0; i < n; i++) ld += Math.log(L[i][i]);
    Object.assign(m, { K, L, alpha, jitter, fwd, bwd, logdet: 2 * ld, fit: M.dot(y, alpha), lml: -0.5 * M.dot(y, alpha) - ld - n / 2 * Math.log(2 * Math.PI) });
    m.mean = x => { let s = 0; for (let i = 0; i < n; i++) s += k(x, X[i]) * alpha[i]; return s; };
    m.var = x => { const v = fwd(X.map(a => k(x, a))); return Math.max(0, k(x, x) - M.dot(v, v)); };
    // μ(x) = k*ᵀα = Σ w_i y_i with w = (K + σ²I)⁻¹k*;  σ²(x) = k(x,x) − k*ᵀw.  contrib[i] = w_i y_i (they add up to μ)
    m.explain = x => { const ks = X.map(a => k(x, a)), w = bwd(fwd(ks)), kxx = k(x, x); return { kstar: ks, w, alpha, contrib: w.map((wi, i) => wi * y[i]), mean: M.dot(ks, alpha), var: Math.max(0, kxx - M.dot(ks, w)), kxx, reduce: M.dot(ks, w) }; };
    // leave-one-out predictive for observation i in closed form: μ₋ᵢ = yᵢ − αᵢ/[K⁻¹]ᵢᵢ, σ²₋ᵢ = 1/[K⁻¹]ᵢᵢ (noise included)
    m.loo = i => { const e = zeros(n); e[i] = 1; const kinv = bwd(fwd(e))[i]; return { kinv, alpha: alpha[i], mean: y[i] - alpha[i] / kinv, var: 1 / kinv }; };
    return m;
  }
  // log marginal likelihood and its gradient with respect to log hyperparameters (the kernel's and the noise)
  function gpLML(X, y, kind, th) {
    const m = gpFit(X, y, kind, th), n = X.length, names = KPARAMS[kind].concat(['noise']), grad = {};
    names.forEach(p => (grad[p] = 0));
    if (!n) return { lml: 0, grad, model: m };
    // W = ααᵀ − K⁻¹;  ∂LML/∂t = ½ tr(W ∂K/∂t)
    const Kinv = zeros(n, n); for (let j = 0; j < n; j++) { const e = zeros(n); e[j] = 1; const c = m.bwd(m.fwd(e)); for (let i = 0; i < n; i++) Kinv[i][j] = c[i]; }
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const W = m.alpha[i] * m.alpha[j] - Kinv[i][j], g = kernelParts(kind, th, X[i], X[j]).g;
      for (const p of KPARAMS[kind]) grad[p] += 0.5 * W * g[p];
      if (i === j) grad.noise += 0.5 * W * 2 * th.noise * th.noise;
    }
    return { lml: m.lml, grad, model: m };
  }
  // one step of gradient ascent in log space with an adaptive step size. s: { th, lr, lml }
  function gpAscentStep(X, y, kind, s, fixed) {
    const names = KPARAMS[kind].concat(['noise']).filter(p => !(fixed || []).includes(p));
    const cur = s.cache || gpLML(X, y, kind, s.th);
    const g = names.map(p => cur.grad[p]), gn = Math.sqrt(g.reduce((a, v) => a + v * v, 0)) || 1;
    let lr = s.lr || 0.3;
    for (let tries = 0; tries < 30; tries++) {
      const th = Object.assign({}, s.th);
      names.forEach((p, i) => { const [lo, hi] = BOUNDS[p]; th[p] = Math.exp(M.clamp(Math.log(th[p]) + lr * g[i] / Math.max(1, gn), Math.log(lo), Math.log(hi))); });
      let nx = null; try { nx = gpLML(X, y, kind, th); } catch (e) { nx = null; }
      if (nx && nx.lml > cur.lml) return { th, lr: Math.min(2, lr * 1.3), lml: nx.lml, cache: nx, gain: nx.lml - cur.lml, gnorm: gn };
      lr *= 0.5;
      if (lr < 1e-10) break;
    }
    return { th: s.th, lr, lml: cur.lml, cache: cur, gain: 0, gnorm: gn, done: true };
  }
  function gpOptimize(X, y, kind, th, o) {
    o = o || {};
    let s = { th, lr: 0.3 }; const trail = [Object.assign({}, th)];
    for (let it = 0; it < (o.maxIt || 500); it++) { s = gpAscentStep(X, y, kind, s, o.fixed); trail.push(Object.assign({}, s.th)); if (s.done || s.gain < 1e-10) break; }
    return { th: s.th, lml: s.lml, grad: s.cache.grad, trail };
  }
  // posterior covariance on a grid and seeded sample functions f = μ + L z (the same z every time, so curves glide)
  function gpGridPosterior(m, grid) {
    const G = grid.length, mean = grid.map(m.mean);
    let S;
    if (m.n) { const V = grid.map(g => m.fwd(m.X.map(a => m.k(g, a)))); S = grid.map((a, i) => grid.map((b, j) => m.k(a, b) - M.dot(V[i], V[j]))); }
    else S = grid.map(a => grid.map(b => m.k(a, b)));
    return { mean, S, G };
  }
  function gpSamples(post, Z) {
    const G = post.G, S = post.S, scale = Math.max(1e-12, ...S.map((r, i) => Math.abs(r[i])));
    let L = null;
    for (let jit = 1e-10; !L && jit < 1; jit *= 10) { try { L = cholesky(S.map((r, i) => r.map((v, j) => v + (i === j ? jit * scale : 0)))); } catch (e) { L = null; } }
    if (!L) return Z.map(() => post.mean.slice());
    return Z.map(z => post.mean.map((mu, i) => { let s = mu; for (let j = 0; j <= i; j++) s += L[i][j] * z[j]; return s; }));
  }
  const GP_PRESETS = { sine: 'A noisy sine', trend: 'Trend plus season', few: 'Three points', gap: 'Two clusters with a gap', empty: 'Empty (click to add)' };
  function gpData(name, seed) {
    const r = rng(seed || 3), X = [], y = [];
    if (name === 'sine') for (let i = 0; i < 8; i++) { const x = -0.9 + 1.8 * r(); X.push(x); y.push(Math.sin(4 * x) + 0.1 * r.normal()); }
    else if (name === 'trend') for (let i = 0; i < 14; i++) { const x = -0.95 + 1.9 * i / 13 + 0.03 * r.normal(); X.push(x); y.push(0.8 * x + 0.6 * Math.sin(2 * Math.PI * x / 0.5) + 0.08 * r.normal()); }
    else if (name === 'few') { X.push(-0.6, 0.05, 0.55); y.push(-0.4, 0.9, 0.2); }
    else if (name === 'gap') for (let i = 0; i < 10; i++) { const x = i < 5 ? -0.9 + 0.35 * r() : 0.5 + 0.4 * r(); X.push(x); y.push(Math.cos(3 * x) + 0.08 * r.normal()); }
    return { X, y };
  }

  /* ---------- (c) Markov chain Monte Carlo on 2-D targets ---------- */
  const TARGETS = {
    banana: { name: 'Banana', box: [-5, 5, -3, 4], start: [-3.5, 3], logp: x => { const u = x[1] - 0.25 * x[0] * x[0] + 1.5; return -x[0] * x[0] / 8 - 2 * u * u; }, grad: x => { const u = x[1] - 0.25 * x[0] * x[0] + 1.5; return [-x[0] / 4 + 2 * u * x[0], -4 * u]; } },
    donut: { name: 'Donut', box: [-3.5, 3.5, -3.5, 3.5], start: [0, 0.3], logp: x => { const r = Math.hypot(x[0], x[1]); return -((r - 2.2) ** 2) / (2 * 0.09); }, grad: x => { const r = Math.hypot(x[0], x[1]); if (r === 0) return [0, 0]; const f = -(r - 2.2) / 0.09 / r; return [f * x[0], f * x[1]]; } },
    twomodes: { name: 'Two modes', box: [-4, 4, -3.5, 3.5], start: [-2, -1.2], mus: [[-2, -1.2], [2, 1.2]], s: 0.6,
      logp(x) { return logsumexp(this.mus.map(m => -((x[0] - m[0]) ** 2 + (x[1] - m[1]) ** 2) / (2 * this.s * this.s))) - Math.log(2); },
      grad(x) { const l = this.mus.map(m => -((x[0] - m[0]) ** 2 + (x[1] - m[1]) ** 2) / (2 * this.s * this.s)), w = M.softmax(l); return [0, 1].map(d => this.mus.reduce((s, m, k) => s + w[k] * (m[d] - x[d]) / (this.s * this.s), 0)); } },
    gauss: { name: 'Correlated Gaussian', box: [-4, 4, -4, 4], start: [-3, 3], s: 1.4, rho: 0.95,
      logp(x) { const q = (x[0] * x[0] - 2 * this.rho * x[0] * x[1] + x[1] * x[1]) / (this.s * this.s * (1 - this.rho * this.rho)); return -0.5 * q; },
      grad(x) { const c = 1 / (this.s * this.s * (1 - this.rho * this.rho)); return [-c * (x[0] - this.rho * x[1]), -c * (x[1] - this.rho * x[0])]; },
      cond(x, i) { const o = x[1 - i]; return { mean: this.rho * o, sd: this.s * Math.sqrt(1 - this.rho * this.rho) }; } },
    funnel: { name: 'Funnel', box: [-4, 4, -4.5, 4.5], start: [1, 2], logp: x => -x[1] * x[1] / (2 * 2.25) - x[0] * x[0] / (2 * Math.exp(x[1])) - x[1] / 2, grad: x => [-x[0] * Math.exp(-x[1]), -x[1] / 2.25 + x[0] * x[0] * Math.exp(-x[1]) / 2 - 0.5] }
  };
  const SAMPLERS = { mh: 'Random-walk Metropolis–Hastings', gibbs: 'Gibbs sampling', hmc: 'Hamiltonian Monte Carlo', mala: 'Langevin (MALA)' };
  function leapfrog(T, x, p, eps, L) {
    x = x.slice(); p = p.slice(); const traj = [x.slice()];
    let g = T.grad(x);
    for (let l = 0; l < L; l++) {
      p[0] += 0.5 * eps * g[0]; p[1] += 0.5 * eps * g[1];
      x[0] += eps * p[0]; x[1] += eps * p[1];
      g = T.grad(x);
      p[0] += 0.5 * eps * g[0]; p[1] += 0.5 * eps * g[1];
      traj.push(x.slice());
      if (!isFinite(x[0]) || !isFinite(x[1]) || Math.abs(x[0]) > 1e6 || Math.abs(x[1]) > 1e6) break;
    }
    return { x, p, traj };
  }
  const energy = (T, x, p) => -T.logp(x) + 0.5 * (p[0] * p[0] + p[1] * p[1]);
  // a chain: o = { target, sampler, sigma (MH), eps, L (HMC), epsM (MALA), seed, start, maxRec }
  //   ch.propose() makes the next proposal and decides it (all random numbers drawn) without moving the chain;
  //   ch.commit(rec) applies it. ch.step() = commit(propose()). Commit each proposal before making the next.
  function makeChain(o) {
    const T = TARGETS[o.target], r = rng(o.seed || 1), maxRec = o.maxRec || 20000;
    const ch = { o, T, x: (o.start || T.start).slice(), recs: [], samples: [], t: 0, acc: 0, prop: 0 };
    ch.lp = T.logp(ch.x);
    ch.samples.push(ch.x.slice());
    ch.propose = function () {
      const x = ch.x, lp = ch.lp, rec = { t: ch.t, x: x.slice(), lp, kind: o.sampler };
      if (o.sampler === 'gibbs' && T.cond) {
        const i = ch.t % 2, c = T.cond(x, i), xp = x.slice(); xp[i] = c.mean + c.sd * r.normal();
        Object.assign(rec, { coord: i, cmean: c.mean, csd: c.sd, xp, lpp: T.logp(xp), logA: 0, u: null, acc: true });
      } else if (o.sampler === 'hmc') {
        const p0 = [r.normal(), r.normal()], lf = leapfrog(T, x, p0, o.eps, o.L), lpp = T.logp(lf.x);
        const H0 = -lp + 0.5 * (p0[0] ** 2 + p0[1] ** 2), H1 = -lpp + 0.5 * (lf.p[0] ** 2 + lf.p[1] ** 2), u = r();
        const logA = isFinite(H1) ? H0 - H1 : -Infinity;
        Object.assign(rec, { p0, p1: lf.p, traj: lf.traj, xp: lf.x, lpp, H0, H1, dH: H1 - H0, logA, u, acc: Math.log(u) < logA, diverged: !isFinite(H1) || H1 - H0 > 1000 });
      } else if (o.sampler === 'mala') {
        const e = o.epsM, g = T.grad(x), mu = [x[0] + 0.5 * e * e * g[0], x[1] + 0.5 * e * e * g[1]], xp = [mu[0] + e * r.normal(), mu[1] + e * r.normal()];
        const lpp = T.logp(xp), gp = T.grad(xp), mub = [xp[0] + 0.5 * e * e * gp[0], xp[1] + 0.5 * e * e * gp[1]];
        const lqf = -((xp[0] - mu[0]) ** 2 + (xp[1] - mu[1]) ** 2) / (2 * e * e), lqr = -((x[0] - mub[0]) ** 2 + (x[1] - mub[1]) ** 2) / (2 * e * e), u = r();
        const logA = isFinite(lpp) ? lpp - lp + lqr - lqf : -Infinity;
        Object.assign(rec, { g, mu, mub, xp, lpp, lqf, lqr, logA, u, acc: Math.log(u) < logA });
      } else {
        const xp = [x[0] + o.sigma * r.normal(), x[1] + o.sigma * r.normal()], lpp = T.logp(xp), u = r(), logA = isFinite(lpp) ? lpp - lp : -Infinity;
        Object.assign(rec, { xp, lpp, logA, u, acc: Math.log(u) < logA });
      }
      return rec;
    };
    ch.commit = function (rec) {
      if (rec.acc) { ch.x = rec.xp.slice(); ch.lp = rec.lpp; ch.acc++; }
      ch.prop++; ch.t++;
      rec.state = ch.x.slice();
      rec.sample = !(o.sampler === 'gibbs' && T.cond && rec.coord === 0);
      if (rec.sample) ch.samples.push(ch.x.slice());
      rec.n = ch.samples.length - 1;
      ch.recs.push(rec); if (ch.recs.length > maxRec) ch.recs.shift();
      return rec;
    };
    ch.step = () => ch.commit(ch.propose());
    return ch;
  }
  // the log acceptance ratio of a proposal as a sum of named terms (they add up to rec.logA when it is finite).
  // Gibbs draws from the exact conditional: no terms, A = 1.
  function acceptTerms(rec) {
    if (rec.coord != null) return [];
    const t = [['log π(x′)', rec.lpp], ['− log π(x)', -rec.lp]];
    if (rec.kind === 'mala') t.push(['log q(x | x′)', rec.lqr], ['− log q(x′ | x)', -rec.lqf]);
    if (rec.kind === 'hmc') t.push(['½‖p₀‖²', 0.5 * (rec.p0[0] ** 2 + rec.p0[1] ** 2)], ['− ½‖p_L‖²', -0.5 * (rec.p1[0] ** 2 + rec.p1[1] ** 2)]);
    return t;
  }
  // autocorrelation and effective sample size (Geyer's initial positive sequence)
  function autocorr(a, maxLag) {
    const n = a.length, m = a.reduce((s, v) => s + v, 0) / n; let v0 = 0; for (const v of a) v0 += (v - m) ** 2; v0 /= n;
    const out = [1]; if (!(v0 > 0)) return out;
    for (let k = 1; k <= Math.min(maxLag, n - 1); k++) { let s = 0; for (let i = 0; i + k < n; i++) s += (a[i] - m) * (a[i + k] - m); out.push(s / n / v0); }
    return out;
  }
  function ess(a, maxLag) {
    const n = a.length; if (n < 4) return n;
    const m = a.reduce((s, v) => s + v, 0) / n; let v0 = 0; for (const v of a) v0 += (v - m) ** 2; v0 /= n;
    if (!(v0 > 0)) return n;
    const rho = k => { let s = 0; for (let i = 0; i + k < n; i++) s += (a[i] - m) * (a[i + k] - m); return s / n / v0; };
    const K = Math.min(maxLag || 2000, n - 2);
    let s = 0;   // Geyer: add pairs ρ_2m + ρ_2m+1 while they stay positive (lags computed only as far as needed)
    for (let k = 0; k + 1 <= K; k += 2) { const pair = (k ? rho(k) : 1) + rho(k + 1); if (pair <= 0) break; s += pair; }
    const tau = Math.max(1 / n, 2 * s - 1);   // integrated autocorrelation time τ = −1 + 2 Σ (ρ_2m + ρ_2m+1)
    return Math.min(n, n / tau);
  }
  // marginal density of one coordinate on a grid over the target's box (numerical integration of the other)
  function marginal(key, axis, nb) {
    const T = TARGETS[key], [x0, x1, y0, y1] = T.box, n = nb || 60, m = 240, out = zeros(n);
    const lo = axis ? y0 : x0, hi = axis ? y1 : x1, olo = axis ? x0 : y0, ohi = axis ? x1 : y1;
    for (let i = 0; i < n; i++) { const a = lo + (hi - lo) * (i + 0.5) / n; let s = 0; for (let j = 0; j < m; j++) { const b = olo + (ohi - olo) * (j + 0.5) / m; s += Math.exp(T.logp(axis ? [b, a] : [a, b])); } out[i] = s; }
    const tot = out.reduce((s, v) => s + v, 0) * (hi - lo) / n;
    return { lo, hi, d: out.map(v => v / tot) };
  }

  return { lnGamma, betaln, betainc, betaPdf, betaLogPdf, betaQuantile, betaBinomPmf, gammp, erf, normCdf, normPdf, normLogPdf, normQuantile, coinPosterior, normalPosterior,
    coinBayes, normalBayes, parseObs, guessOptions,
    KERNELS, KPARAMS, BOUNDS, kernelParts, kfun, gpFit, gpLML, gpAscentStep, gpOptimize, gpGridPosterior, gpSamples, GP_PRESETS, gpData,
    TARGETS, SAMPLERS, leapfrog, energy, makeChain, acceptTerms, autocorr, ess, marginal };
});
