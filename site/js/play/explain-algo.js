/* Playgrounds · Explainability lab: the math (no DOM). In node: require this file; in the browser: window.PGA.explain.
   Builds on section 4.15's own functions (window.Widgets.c4xplib in js/widgets-ch04f.js, loaded first through the
   catalog's `scripts`): v(S), the average prediction over background rows with the features in S fixed to the row's
   values, is c4xplib.value, and c4xplib.shapley (the average over every order of the features) is the second route
   the Inspector uses to confirm the coalition formula.

     makeData(o)            the made-up table: y = 3 x1 + 2 x1 x2 + noise; x3 plays no part; optional x1 copy and leak
     fromTable(Z, y, names) your table → the same shape (train/test split, at most MAXF features, chosen in the open)
     model(kind, D, o)      'linear' (ridge by gradient descent), 'boost' (boosted depth-2 trees), 'knn'
                            → { train(n), done(), it, steps, predict(x), predictAll(X) }
     permIdx(n, reps, seed) fixed shuffles; permImportance(m, X, y, P) → increase in mean squared error per column
     pdGrid(X, j, k), pd(m, X, j, grid) → partial dependence and the ICE curves
     shapley(m, x, bg)      exact Shapley values from all 2^d coalitions (with the table the Inspector shows)
     limeDraw / lime(m, x, D, o) → LIME: samples from the training distribution, kernel weights, weighted least squares
   Every random draw is an explicit input or a seeded stream, so the tests can replay it in NumPy. */
(function (root, factory) {
  const node = typeof module !== 'undefined' && module.exports;
  let L = null;
  if (node) { require('../widgets-ch04f.js'); L = globalThis.Widgets.c4xplib; }
  else L = root.Widgets && root.Widgets.c4xplib;
  const A = factory(node ? require('./pgmath.js') : root.PGM, L);
  if (node) module.exports = A; else { root.PGA = root.PGA || {}; root.PGA.explain = A; }
})(typeof window !== 'undefined' ? window : globalThis, function (M, L) {
  'use strict';
  const A = { L };
  A.MAXF = 5;          // exact Shapley needs 2^d coalitions: at most 5 features (32 coalitions)

  /* ---------- the made-up table ---------- */
  // x1, x2, x3 standard normal; y = 3 x1 + 2 x1 x2 + 0.5 ε. x2 acts only through its product with x1; x3 not at all.
  // copy: x1 copy = x1 + 0.15 ε (a near-duplicate). leak (section 4.14): a column recorded after the fact, y + 0.3 ε.
  A.truth = x => 3 * x[0] + 2 * x[0] * x[1];
  A.makeData = function (o) {
    o = o || {};
    const n = o.n || 300, nTr = o.nTrain || 200, r = M.rng(o.seed || 5), X = [], y = [];
    for (let i = 0; i < n; i++) {
      const x1 = r.normal(), x2 = r.normal(), x3 = r.normal(), e = r.normal(), ec = r.normal(), el = r.normal();
      const yy = 3 * x1 + 2 * x1 * x2 + 0.5 * e, row = [x1, x2, x3];
      if (o.copy) row.push(x1 + 0.15 * ec);
      if (o.leak) row.push(yy + 0.3 * el);
      X.push(row); y.push(yy);
    }
    const names = ['x₁', 'x₂', 'x₃'].concat(o.copy ? ['x₁ copy'] : [], o.leak ? ['leak'] : []);
    const role = ['drives y', 'acts only with x₁', 'plays no part'].concat(o.copy ? ['x₁ + small noise'] : [], o.leak ? ['y recorded afterwards'] : []);
    return { names, role, Xtr: X.slice(0, nTr), ytr: y.slice(0, nTr), Xte: X.slice(nTr), yte: y.slice(nTr), made: true };
  };

  /* ---------- your table ---------- */
  const corr = (a, b) => { const ma = M.mean(a), mb = M.mean(b); let s = 0, sa = 0, sb = 0; for (let i = 0; i < a.length; i++) { s += (a[i] - ma) * (b[i] - mb); sa += (a[i] - ma) ** 2; sb += (b[i] - mb) ** 2; } return sa > 0 && sb > 0 ? s / Math.sqrt(sa * sb) : 0; };
  A.corr = corr;
  // Z: rows of standardized features (data-algo's full.Z), y: the target in its own units. Keeps `first` (the column you
  // picked) and the columns that correlate most with y, up to MAXF; a third of the rows (seeded) is held out.
  A.fromTable = function (Z, y, names, o) {
    o = o || {};
    const d = names.length, notes = [];
    if (Z.length < 12) return { error: 'The lab needs at least 12 complete rows: two thirds to train on and a third to test on.' };
    if (!d) return { error: 'The table has no number column besides the target, so there is nothing to explain the prediction with.' };
    const first = o.first >= 0 && o.first < d ? o.first : -1;
    const score = names.map((_, j) => Math.abs(corr(Z.map(r => r[j]), y)));
    let keep = names.map((_, j) => j);
    if (d > A.MAXF) {
      const rest = keep.filter(j => j !== first).sort((a, b) => score[b] - score[a] || a - b);
      keep = (first >= 0 ? [first] : []).concat(rest).slice(0, A.MAXF).sort((a, b) => a - b);
      const dropped = names.filter((_, j) => !keep.includes(j));
      notes.push(`Exact Shapley values need every coalition of features (2ᵈ of them), so the lab keeps ${A.MAXF} of your ${d} number columns: ${first >= 0 ? `“${names[first]}” (the chosen column) and ` : ''}the ${first >= 0 ? A.MAXF - 1 : A.MAXF} that correlate most with “${o.target || 'the target'}”. Left out: ${dropped.map(s => `“${s}”`).join(', ')}.`);
    }
    const r = M.rng(o.seed || 3), idx = r.shuffle(Z.map((_, i) => i)), nTe = Math.max(4, Math.round(Z.length / 3));
    const te = idx.slice(0, nTe).sort((a, b) => a - b), tr = idx.slice(nTe).sort((a, b) => a - b);
    const pick = i => keep.map(j => Z[i][j]);
    return { names: keep.map(j => names[j]), role: keep.map(() => ''), keep, Xtr: tr.map(pick), ytr: tr.map(i => y[i]), Xte: te.map(pick), yte: te.map(i => y[i]), notes, made: false };
  };

  /* ---------- models ---------- */
  const colMean = X => X[0].map((_, j) => M.mean(X.map(r => r[j])));
  const colSd = (X, m) => X[0].map((_, j) => Math.sqrt(M.mean(X.map(r => (r[j] - m[j]) ** 2))) || 1);
  A.colMean = colMean; A.colSd = colSd;

  // ridge regression by full-batch gradient descent on standardized features:
  //   J(w, b) = (1/n) Σ (b + Σ_j w_j z_ij − y_i)² + α Σ_j w_j²,   z = (x − mean) / sd
  // step size 0.9 / (largest eigenvalue of the Hessian), so it never diverges, even with a near-copy.
  function linear(D, o) {
    const X = D.Xtr, y = D.ytr, n = X.length, d = X[0].length, mu = colMean(X), sd = colSd(X, mu), alpha = o.alpha == null ? 0.01 : o.alpha;
    const Z = X.map(r => r.map((v, j) => (v - mu[j]) / sd[j]));
    const H = M.zeros(d, d); Z.forEach(z => { for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) H[a][b] += 2 * z[a] * z[b] / n; });
    for (let a = 0; a < d; a++) H[a][a] += 2 * alpha;
    const lmax = Math.max(2, M.eigSym(H).values[0]), lr = 0.9 / lmax;
    const m = { kind: 'linear', w: M.zeros(d), b: 0, it: 0, steps: o.steps || 300, chunk: 10, lr, alpha, mu, sd, lmax };
    m.raw = () => ({ w: m.w.map((w, j) => w / sd[j]), b: m.b - m.w.reduce((s, w, j) => s + w * mu[j] / sd[j], 0) });   // in the features' own units
    m.predict = x => { let s = m.b; for (let j = 0; j < d; j++) s += m.w[j] * (x[j] - mu[j]) / sd[j]; return s; };
    m.loss = () => { let s = 0; Z.forEach((z, i) => { const e = m.b + M.dot(m.w, z) - y[i]; s += e * e; }); return s / n + alpha * M.dot(m.w, m.w); };
    m.train = k => {
      let done = 0;
      for (; done < k && m.it < m.steps; done++, m.it++) {
        const g = M.zeros(d); let gb = 0;
        Z.forEach((z, i) => { const e = m.b + M.dot(m.w, z) - y[i]; gb += 2 * e / n; for (let j = 0; j < d; j++) g[j] += 2 * e * z[j] / n; });
        for (let j = 0; j < d; j++) m.w[j] -= lr * (g[j] + 2 * alpha * m.w[j]);
        m.b -= lr * gb;
      }
      return done;
    };
    return m;
  }

  // boosted regression trees: start from the mean of y, then each step fits a depth-2 tree to the residuals (least
  // squares splits at midpoints, at least `leaf` rows per leaf) and adds rate × its prediction.
  function fitTree(X, r, depth, leaf) {
    const n = X.length, d = X[0].length;
    const order = []; for (let j = 0; j < d; j++) order.push(X.map((_, i) => i).sort((a, b) => X[a][j] - X[b][j] || a - b));
    const grow = (rows, dep) => {
      const set = new Uint8Array(n); rows.forEach(i => (set[i] = 1));
      let tot = 0; rows.forEach(i => (tot += r[i]));
      const node = { v: tot / rows.length, n: rows.length };
      if (dep >= depth || rows.length < 2 * leaf) return node;
      const base = tot * tot / rows.length;
      let best = { gain: 1e-12 };
      for (let j = 0; j < d; j++) {
        const ord = order[j].filter(i => set[i]); let sl = 0;
        for (let k = 0; k < ord.length - 1; k++) {
          sl += r[ord[k]];
          const nl = k + 1, nr = ord.length - nl;
          if (nl < leaf || nr < leaf) continue;
          const a = X[ord[k]][j], b = X[ord[k + 1]][j];
          if (!(b > a)) continue;
          const gain = sl * sl / nl + (tot - sl) * (tot - sl) / nr - base;
          if (gain > best.gain + 1e-12) best = { gain, j, t: (a + b) / 2, k, ord };
        }
      }
      if (best.j == null) return node;
      node.f = best.j; node.t = best.t; node.gain = best.gain;
      node.l = grow(best.ord.slice(0, best.k + 1), dep + 1); node.r = grow(best.ord.slice(best.k + 1), dep + 1);
      return node;
    };
    return grow(X.map((_, i) => i), 0);
  }
  A.fitTree = fitTree;
  const treeAt = (t, x) => { while (t.f != null) t = x[t.f] <= t.t ? t.l : t.r; return t.v; };
  A.treeAt = treeAt;
  function boost(D, o) {
    const X = D.Xtr, y = D.ytr, rate = o.rate || 0.3, leaf = o.leaf || 5;
    const m = { kind: 'boost', trees: [], f0: M.mean(y), rate, leaf, it: 0, steps: o.steps || 40, chunk: 1 };
    const F = y.map(() => m.f0);
    m.predict = x => { let s = m.f0; for (const t of m.trees) s += rate * treeAt(t, x); return s; };
    m.loss = () => M.mean(F.map((f, i) => (f - y[i]) ** 2));
    m.train = k => {
      let done = 0;
      for (; done < k && m.it < m.steps; done++, m.it++) {
        const t = fitTree(X, y.map((v, i) => v - F[i]), 2, leaf);
        m.trees.push(t); X.forEach((x, i) => (F[i] += rate * treeAt(t, x)));
      }
      return done;
    };
    return m;
  }
  // k nearest neighbors on standardized features (ties: the lower row number first); nothing to train
  function knn(D, o) {
    const X = D.Xtr, y = D.ytr, k = Math.max(1, Math.min(o.k || 10, X.length)), mu = colMean(X), sd = colSd(X, mu);
    const Z = X.map(r => r.map((v, j) => (v - mu[j]) / sd[j]));
    const m = { kind: 'knn', k, mu, sd, it: 0, steps: 1, chunk: 1 };
    m.neighbors = x => { const z = x.map((v, j) => (v - mu[j]) / sd[j]); return Z.map((r, i) => [M.dist2(r, z), i]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).slice(0, k).map(p => p[1]); };
    m.predict = x => { const nb = m.neighbors(x); return nb.reduce((s, i) => s + y[i], 0) / nb.length; };
    m.loss = () => (m.it ? M.mean(X.map((x, i) => (m.predict(x) - y[i]) ** 2)) : NaN);
    m.train = n => { if (m.it || n <= 0) return 0; m.it = 1; return 1; };
    return m;
  }
  A.MODELS = { linear: 'Linear regression (ridge)', boost: 'Boosted trees', knn: 'k-nearest neighbors' };
  A.model = function (kind, D, o) {
    o = o || {};
    const m = kind === 'linear' ? linear(D, o) : kind === 'knn' ? knn(D, o) : boost(D, o);
    m.done = () => m.it >= m.steps;
    // an untrained k-NN has no memory yet: it predicts the mean of y
    const base = m.predict, my = M.mean(D.ytr);
    if (kind === 'knn') m.predict = x => (m.it ? base(x) : my);
    m.predictAll = X => X.map(x => m.predict(x));
    return m;
  };
  // the model's parameters as plain data (the tests rebuild the model in NumPy from this)
  A.exportModel = m => (m.kind === 'linear' ? { kind: 'linear', w: m.w, b: m.b, mu: m.mu, sd: m.sd }
    : m.kind === 'boost' ? { kind: 'boost', f0: m.f0, rate: m.rate, trees: m.trees } : { kind: 'knn', k: m.k, mu: m.mu, sd: m.sd, trained: m.it });

  /* ---------- permutation importance ---------- */
  const mse = (m, X, y) => { let s = 0; for (let i = 0; i < X.length; i++) { const e = m.predict(X[i]) - y[i]; s += e * e; } return s / X.length; };
  A.mse = mse;
  A.r2 = (m, X, y) => { const my = M.mean(y), v = M.mean(y.map(t => (t - my) ** 2)); return 1 - mse(m, X, y) / v; };
  // reps index arrays for n rows: P[r][i] = the row whose value lands in row i on shuffle r (seeded)
  A.permIdx = function (n, reps, seed) {
    const r = M.rng(seed || 11), P = [];
    for (let k = 0; k < reps; k++) P.push(r.shuffle(Array.from({ length: n }, (_, i) => i)));
    return P;
  };
  // importance of column j on shuffle r = MSE with column j replaced by X[P[r][i]][j], minus the MSE on the real rows.
  // P is either one list of shuffles used for every column, or one list per column.
  A.permImportance = function (m, X, y, P) {
    const d = X[0].length, base = mse(m, X, y), imp = [];
    for (let j = 0; j < d; j++) {
      const Pj = Array.isArray(P[0][0]) ? P[j] : P;
      imp.push(Pj.map(p => mse(m, X.map((x, i) => { const z = x.slice(); z[j] = X[p[i]][j]; return z; }), y) - base));
    }
    const mean = imp.map(a => M.mean(a)), sd = imp.map((a, j) => Math.sqrt(M.mean(a.map(v => (v - mean[j]) ** 2))));
    return { base, imp, mean, sd };
  };
  // one shuffle in full, for the replay: the shuffled column, the predictions before and after, the two MSEs
  A.shuffleOnce = function (m, X, y, j, p) {
    const Xs = X.map((x, i) => { const z = x.slice(); z[j] = X[p[i]][j]; return z; });
    const before = m.predictAll(X), after = m.predictAll(Xs), base = mse(m, X, y), shuf = mse(m, Xs, y);
    return { Xs, before, after, base, shuf, imp: shuf - base };
  };

  /* ---------- partial dependence and ICE ---------- */
  // k evenly spaced values from the 5th to the 95th percentile of column j
  A.pdGrid = function (X, j, k) {
    const v = X.map(r => r[j]).sort((a, b) => a - b), q = p => { const h = (v.length - 1) * p, lo = Math.floor(h); return v[lo] + (v[Math.min(v.length - 1, lo + 1)] - v[lo]) * (h - lo); };
    const a = q(0.05), b = q(0.95), n = k || 25;
    return Array.from({ length: n }, (_, i) => a + (b - a) * i / (n - 1));
  };
  // ICE: ice[i][g] = f(row i with feature j set to grid[g]); PD = the average of the ICE curves
  A.pd = function (m, X, j, grid) {
    const ice = X.map(x => grid.map(z => { const t = x.slice(); t[j] = z; return m.predict(t); }));
    const avg = grid.map((_, g) => M.mean(ice.map(c => c[g])));
    return { grid, ice, pd: avg };
  };
  A.deciles = (X, j) => { const v = X.map(r => r[j]).sort((a, b) => a - b); return [1, 2, 3, 4, 5, 6, 7, 8, 9].map(k => v[Math.round((v.length - 1) * k / 10)]); };

  /* ---------- exact Shapley values ---------- */
  const fact = n => (n <= 1 ? 1 : n * fact(n - 1));
  const bits = mask => { const s = []; for (let j = 0; mask >> j; j++) if ((mask >> j) & 1) s.push(j); return s; };
  A.bits = bits;
  A.weight = (s, d) => fact(s) * fact(d - s - 1) / fact(d);
  // v[mask] = section 4.15's v(S): the average prediction over the background rows with the features in S set to x's
  // values. φ_j = Σ over S without j of |S|!(d−|S|−1)!/d! · (v(S ∪ {j}) − v(S)).
  A.shapley = function (m, x, bg) {
    const d = x.length, f = z => m.predict(z), v = [];
    for (let mask = 0; mask < (1 << d); mask++) v.push(L.value(f, x, bits(mask), bg));
    const phi = new Array(d).fill(0);
    for (let j = 0; j < d; j++) for (let mask = 0; mask < (1 << d); mask++) {
      if ((mask >> j) & 1) continue;
      phi[j] += A.weight(bits(mask).length, d) * (v[mask | (1 << j)] - v[mask]);
    }
    return { phi, v, base: v[0], fx: m.predict(x), full: v[(1 << d) - 1], d };
  };
  // the coalition table of feature j: every S without j, its weight, v(S), v(S ∪ {j}) and the weighted gain
  A.table = function (S, j) {
    const d = S.d, rows = [];
    for (let mask = 0; mask < (1 << d); mask++) {
      if ((mask >> j) & 1) continue;
      const s = bits(mask), w = A.weight(s.length, d), gain = S.v[mask | (1 << j)] - S.v[mask];
      rows.push({ mask, S: s, w, vS: S.v[mask], vSj: S.v[mask | (1 << j)], gain, part: w * gain });
    }
    return rows.sort((a, b) => a.S.length - b.S.length || a.mask - b.mask);
  };
  // the same values the other way: the average over all d! orders of what feature j adds when it joins (c4xplib)
  A.shapleyOrders = (m, x, bg) => L.shapley(z => m.predict(z), x, bg);
  // the background: up to n rows of the training set (seeded)
  A.background = function (X, n, seed) {
    if (X.length <= n) return X.map(r => r.slice());
    const r = M.rng(seed || 17), idx = r.shuffle(X.map((_, i) => i)).slice(0, n).sort((a, b) => a - b);
    return idx.map(i => X[i].slice());
  };

  /* ---------- LIME ---------- */
  // samples drawn as the lime package does for tables (no discretizing): each feature normal with the training mean and
  // standard deviation. Returned in standard units (u = (z − mean)/sd); limeAt turns them into rows.
  A.limeDraw = function (n, d, seed) { const r = M.rng(seed || 23), U = []; for (let i = 0; i < n; i++) { const u = []; for (let j = 0; j < d; j++) u.push(r.normal()); U.push(u); } return U; };
  A.kernelWidth = d => 0.75 * Math.sqrt(d);
  // weighted least squares: minimize Σ_i w_i (y_i − b0 − Σ_j β_j z_ij)²  →  solve (Xᵀ W X) θ = Xᵀ W y with a column of ones
  A.wls = function (Z, y, w) {
    const d = Z[0].length + 1, G = M.zeros(d, d), h = M.zeros(d);
    Z.forEach((z, i) => { const a = [1].concat(z); for (let p = 0; p < d; p++) { h[p] += w[i] * a[p] * y[i]; for (let q = 0; q < d; q++) G[p][q] += w[i] * a[p] * a[q]; } });
    for (let p = 1; p < d; p++) G[p][p] += 1e-9 * (G[0][0] || 1);
    const th = M.solve(G, h);
    return { b0: th[0], beta: th.slice(1) };
  };
  // o: { U (the draws), width }. distance in standard units between a sample and x; weight √exp(−d²/width²) (as in 4.15)
  A.lime = function (m, x, D, o) {
    const mu = o.mu || colMean(D.Xtr), sd = o.sd || colSd(D.Xtr, mu), d = x.length, width = o.width;
    const xu = x.map((v, j) => (v - mu[j]) / sd[j]);
    const Zs = o.U.map(u => u.map((v, j) => mu[j] + sd[j] * v));
    const ys = Zs.map(z => m.predict(z));
    const dist = o.U.map(u => Math.sqrt(M.dist2(u, xu)));
    const w = dist.map(t => Math.sqrt(Math.exp(-(t * t) / (width * width))));
    const fit = A.wls(Zs, ys, w);
    const contrib = fit.beta.map((b, j) => b * (x[j] - mu[j]));
    const pred = Zs.map(z => fit.b0 + M.dot(fit.beta, z)), sw = w.reduce((s, v) => s + v, 0);
    const my = w.reduce((s, v, i) => s + v * ys[i], 0) / sw;
    let rss = 0, tss = 0; ys.forEach((t, i) => { rss += w[i] * (t - pred[i]) ** 2; tss += w[i] * (t - my) ** 2; });
    const ess = sw * sw / w.reduce((s, v) => s + v * v, 0);
    return { Zs, ys, w, dist, b0: fit.b0, beta: fit.beta, contrib, local: fit.b0 + M.dot(fit.beta, x), fx: m.predict(x), r2: tss > 0 ? 1 - rss / tss : 1, ess, width, mu, sd, d };
  };

  return A;
});
