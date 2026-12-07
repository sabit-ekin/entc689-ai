/* Classifier studio: the algorithms, with no DOM, so tools/check_playgrounds.py can test them in node
   against scikit-learn. Each model: fit(X, y, K, params) → { proba(x) → [p_0..p_K-1], explain(x) → the numbers
   behind that prediction }. The page (classify.js) draws and explains from these same objects. */
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const A = factory(node ? require('./pgmath.js') : root.PGM);
  if (node) module.exports = A; else (root.PGA = root.PGA || {}).classify = A;
})(typeof self !== 'undefined' ? self : this, function (M) {
  'use strict';
  const { dot, zeros, solve, inv, det, softmax, sigmoid, logsumexp, argmax, rng } = M;
  const oneHot = (y, K) => y.map(c => { const v = zeros(K); v[c] = 1; return v; });
  const counts = (y, K, w) => { const c = zeros(K); y.forEach((v, i) => (c[v] += w ? w[i] : 1)); return c; };

  /* ---------- logistic regression (polynomial features, L2, Newton's method) ---------- */
  // features up to degree d of (x1, x2), without the constant (the bias is separate)
  function polyFeatures(x, d) {
    const f = [];
    for (let t = 1; t <= d; t++) for (let a = t; a >= 0; a--) f.push(Math.pow(x[0], a) * Math.pow(x[1], t - a));
    return f;
  }
  function polyNames(d) {
    const n = [];
    for (let t = 1; t <= d; t++) for (let a = t; a >= 0; a--) { const b = t - a; n.push([a ? 'x_1' + (a > 1 ? '^' + a : '') : '', b ? 'x_2' + (b > 1 ? '^' + b : '') : ''].join('')); }
    return n;
  }
  // minimizes (1/n) Σ cross-entropy + (λ/2) ||w||² (no penalty on the biases). Binary: one weight vector and σ;
  // K > 2: one vector per class and softmax (like scikit-learn's multinomial logistic regression).
  function fitLogistic(X, y, K, p) {
    const d = p.degree || 1, lam = Math.max(p.lambda == null ? 1e-3 : p.lambda, 1e-6), F = X.map(x => polyFeatures(x, d)), n = X.length, m = F[0].length;
    const C = K === 2 ? 1 : K, D = m + 1, P = C * D;   // parameters: per output [w_1..w_m, b]
    let th = zeros(P);
    const phi = i => F[i].concat([1]);
    const scores = (t, f) => { const s = []; for (let c = 0; c < C; c++) s.push(dot(t.slice(c * D, c * D + D), f)); return s; };
    const loss = t => {
      let L = 0;
      for (let i = 0; i < n; i++) { const s = scores(t, phi(i)); if (K === 2) { const z = s[0]; L += y[i] ? Math.log1p(Math.exp(-Math.abs(z))) + Math.max(0, -z) : Math.log1p(Math.exp(-Math.abs(z))) + Math.max(0, z); } else L += logsumexp(s) - s[y[i]]; }
      let R = 0; for (let c = 0; c < C; c++) for (let j = 0; j < m; j++) R += t[c * D + j] ** 2;
      return L / n + 0.5 * lam * R;
    };
    // p.upTo (training step by step): stop after that many Newton steps; the full fit's path is the same
    let it = 0, Lcur = loss(th);
    const maxIt = p.upTo == null ? 60 : Math.min(60, p.upTo);
    for (; it < maxIt; it++) {
      const g = zeros(P), H = zeros(P, P);
      for (let i = 0; i < n; i++) {
        const f = phi(i), s = scores(th, f), pr = K === 2 ? [sigmoid(s[0])] : softmax(s);
        for (let c = 0; c < C; c++) {
          const r = pr[c] - (K === 2 ? y[i] : (y[i] === c ? 1 : 0));
          for (let a = 0; a < D; a++) g[c * D + a] += r * f[a] / n;
          for (let c2 = 0; c2 < C; c2++) {
            const w = K === 2 ? pr[0] * (1 - pr[0]) : pr[c] * ((c === c2 ? 1 : 0) - pr[c2]);
            if (w === 0) continue;
            for (let a = 0; a < D; a++) for (let b = 0; b < D; b++) H[c * D + a][c2 * D + b] += w * f[a] * f[b] / n;
          }
        }
      }
      for (let c = 0; c < C; c++) for (let j = 0; j < m; j++) { g[c * D + j] += lam * th[c * D + j]; H[c * D + j][c * D + j] += lam; }
      for (let k = 0; k < P; k++) H[k][k] += 1e-10;   // the softmax Hessian is singular along the shared bias direction
      if (Math.sqrt(dot(g, g)) < 1e-9) break;
      const step = solve(H, g);
      let a = 1, nt, Ln;
      for (let ls = 0; ls < 40; ls++) { nt = th.map((v, k) => v - a * step[k]); Ln = loss(nt); if (Ln <= Lcur - 1e-4 * a * dot(g, step)) break; a *= 0.5; }
      if (Lcur - Ln < 1e-14) { th = nt; Lcur = Ln; break; }
      th = nt; Lcur = Ln;
    }
    const W = [], b = [];
    for (let c = 0; c < C; c++) { W.push(th.slice(c * D, c * D + m)); b.push(th[c * D + m]); }
    const model = {
      kind: 'logreg', K, degree: d, lambda: lam, W, b, iters: it, loss: Lcur, names: polyNames(d),
      proba(x) { const f = polyFeatures(x, d), s = W.map((w, c) => dot(w, f) + b[c]); return K === 2 ? [1 - sigmoid(s[0]), sigmoid(s[0])] : softmax(s); },
      explain(x) { const f = polyFeatures(x, d), z = W.map((w, c) => dot(w, f) + b[c]); return { features: f, z, proba: model.proba(x), terms: W.map(w => w.map((v, j) => v * f[j])) }; }
    };
    return model;
  }

  /* ---------- k-nearest neighbors ---------- */
  function fitKNN(X, y, K, p) {
    const k = Math.min(p.k || 5, X.length), metric = p.metric || 'euclid', weights = p.weights || 'uniform';
    const dist = metric === 'manhattan' ? (a, b) => Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) : (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
    const neighbors = x => X.map((xi, i) => ({ i, d: dist(x, xi) })).sort((a, b) => a.d - b.d || a.i - b.i).slice(0, k);
    const model = {
      kind: 'knn', K, k, metric, weights,
      neighbors,
      proba(x) { const nb = neighbors(x), v = zeros(K); let s = 0; for (const t of nb) { const w = weights === 'distance' ? (t.d === 0 ? 1e12 : 1 / t.d) : 1; v[y[t.i]] += w; s += w; } return v.map(q => q / s); },
      explain(x) { const nb = neighbors(x); return { neighbors: nb.map(t => ({ i: t.i, d: t.d, c: y[t.i], w: weights === 'distance' ? (t.d === 0 ? Infinity : 1 / t.d) : 1 })), proba: model.proba(x) }; }
    };
    return model;
  }

  /* ---------- Gaussian naive Bayes ---------- */
  function fitGNB(X, y, K) {
    const n = X.length, mu = zeros(K, 2), va = zeros(K, 2), nc = counts(y, K);
    X.forEach((x, i) => { mu[y[i]][0] += x[0]; mu[y[i]][1] += x[1]; });
    for (let c = 0; c < K; c++) { mu[c][0] /= nc[c]; mu[c][1] /= nc[c]; }
    X.forEach((x, i) => { const c = y[i]; va[c][0] += (x[0] - mu[c][0]) ** 2; va[c][1] += (x[1] - mu[c][1]) ** 2; });
    // scikit-learn's var_smoothing: add 1e-9 × the largest feature variance
    const allv = [0, 1].map(j => { const m = X.reduce((s, x) => s + x[j], 0) / n; return X.reduce((s, x) => s + (x[j] - m) ** 2, 0) / n; });
    const eps = 1e-9 * Math.max(...allv);
    for (let c = 0; c < K; c++) { va[c][0] = va[c][0] / nc[c] + eps; va[c][1] = va[c][1] / nc[c] + eps; }
    const prior = nc.map(v => v / n);
    const ll = (x, c, j) => -0.5 * Math.log(2 * Math.PI * va[c][j]) - (x[j] - mu[c][j]) ** 2 / (2 * va[c][j]);
    const model = {
      kind: 'gnb', K, mu, va, prior,
      joint: x => prior.map((p, c) => Math.log(p) + ll(x, c, 0) + ll(x, c, 1)),
      proba(x) { return softmax(model.joint(x)); },
      explain(x) { return { logPrior: prior.map(Math.log), ll: prior.map((_, c) => [ll(x, c, 0), ll(x, c, 1)]), joint: model.joint(x), proba: model.proba(x) }; }
    };
    return model;
  }

  /* ---------- linear and quadratic discriminant analysis ---------- */
  function classStats(X, y, K) {
    const nc = counts(y, K), mu = zeros(K, 2), S = Array.from({ length: K }, () => zeros(2, 2));
    X.forEach((x, i) => { mu[y[i]][0] += x[0]; mu[y[i]][1] += x[1]; });
    for (let c = 0; c < K; c++) { mu[c][0] /= nc[c]; mu[c][1] /= nc[c]; }
    X.forEach((x, i) => { const c = y[i], a = x[0] - mu[c][0], b = x[1] - mu[c][1]; S[c][0][0] += a * a; S[c][0][1] += a * b; S[c][1][1] += b * b; });
    S.forEach(s => (s[1][0] = s[0][1]));
    return { nc, mu, S };
  }
  // LDA: one covariance shared by all classes, Σ = 1/(n − K) Σ_c Σ_{i in c} (x_i − μ_c)(x_i − μ_c)ᵀ (the pooled estimate)
  function fitLDA(X, y, K) {
    const n = X.length, { nc, mu, S } = classStats(X, y, K), Sig = zeros(2, 2);
    S.forEach(s => { for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) Sig[a][b] += s[a][b] / (n - K); });
    const Si = inv(Sig), prior = nc.map(v => v / n);
    const wv = mu.map(m => [Si[0][0] * m[0] + Si[0][1] * m[1], Si[1][0] * m[0] + Si[1][1] * m[1]]);
    const w0 = mu.map((m, c) => -0.5 * dot(m, wv[c]) + Math.log(prior[c]));
    const model = {
      kind: 'lda', K, mu, Sigma: Sig, prior, w: wv, w0,
      delta: x => wv.map((w, c) => dot(w, x) + w0[c]),
      proba(x) { return softmax(model.delta(x)); },
      explain(x) { return { delta: model.delta(x), proba: model.proba(x) }; }
    };
    return model;
  }
  // QDA: a covariance per class (divisor n_c − 1), shrunk toward the identity: (1 − r) Σ_c + r I
  function fitQDA(X, y, K, p) {
    const n = X.length, r = p.reg == null ? 0.01 : p.reg, { nc, mu, S } = classStats(X, y, K);
    const Sig = S.map((s, c) => s.map((row, a) => row.map((v, b) => (1 - r) * v / Math.max(1, nc[c] - 1) + (a === b ? r : 0))));
    const Si = Sig.map(inv), ld = Sig.map(det), prior = nc.map(v => v / n);
    const parts = x => mu.map((m, c) => { const d0 = x[0] - m[0], d1 = x[1] - m[1], q = d0 * (Si[c][0][0] * d0 + Si[c][0][1] * d1) + d1 * (Si[c][1][0] * d0 + Si[c][1][1] * d1); return { logdet: Math.log(ld[c]), maha: q, logPrior: Math.log(prior[c]) }; });
    const model = {
      kind: 'qda', K, mu, Sigma: Sig, prior,
      delta: x => parts(x).map(t => -0.5 * t.logdet - 0.5 * t.maha + t.logPrior),
      proba(x) { return softmax(model.delta(x)); },
      explain(x) { return { parts: parts(x), delta: model.delta(x), proba: model.proba(x) }; }
    };
    return model;
  }

  /* ---------- decision trees (CART), with sample weights ---------- */
  const gini = (c, s) => { if (s <= 0) return 0; let g = 1; for (const v of c) g -= (v / s) ** 2; return g; };
  const entropy = (c, s) => { if (s <= 0) return 0; let h = 0; for (const v of c) if (v > 0) h -= (v / s) * Math.log2(v / s); return h; };
  // grows a classification tree on rows idx. o: { K, criterion, maxDepth, minLeaf, maxFeatures, rng, w }
  function growTree(X, y, idx, o) {
    const imp = o.criterion === 'entropy' ? entropy : gini, K = o.K, w = o.w;
    let nid = 0;
    const node = (ids, depth) => {
      const c = counts(ids.map(i => y[i]), K, w ? ids.map(i => w[i]) : null), s = c.reduce((a, b) => a + b, 0);
      const nd = { id: nid++, n: ids.length, wsum: s, counts: c, impurity: imp(c, s), depth };
      if (depth >= o.maxDepth || ids.length < 2 * (o.minLeaf || 1) || nd.impurity <= 1e-12) return nd;
      let feats = [0, 1];
      if (o.maxFeatures === 1 && o.rng) feats = [o.rng() < 0.5 ? 0 : 1];
      let best = null;
      for (const f of feats) {
        const srt = ids.slice().sort((a, b) => X[a][f] - X[b][f] || a - b), L = zeros(K), R = c.slice();
        let sl = 0;
        for (let t = 0; t < srt.length - 1; t++) {
          const i = srt[t], wi = w ? w[i] : 1;
          L[y[i]] += wi; R[y[i]] -= wi; sl += wi;
          const nl = t + 1, nr = srt.length - nl;
          if (X[srt[t + 1]][f] - X[i][f] < 1e-12 || nl < (o.minLeaf || 1) || nr < (o.minLeaf || 1)) continue;
          const sr = s - sl, after = (sl / s) * imp(L, sl) + (sr / s) * imp(R, sr), gain = nd.impurity - after;
          if (!best || gain > best.gain + 1e-12) best = { f, thr: (X[i][f] + X[srt[t + 1]][f]) / 2, gain, after };
        }
      }
      if (!best) return nd;
      nd.feature = best.f; nd.threshold = best.thr; nd.gain = best.gain; nd.after = best.after;
      nd.left = node(ids.filter(i => X[i][best.f] <= best.thr), depth + 1);
      nd.right = node(ids.filter(i => X[i][best.f] > best.thr), depth + 1);
      return nd;
    };
    const rootN = node(idx, 0);
    rootN.size = nid;
    return rootN;
  }
  const leafOf = (t, x) => { const path = [t]; while (t.left) { t = x[t.feature] <= t.threshold ? t.left : t.right; path.push(t); } return path; };
  const leafProba = t => { const s = t.wsum; return t.counts.map(v => v / s); };
  const treeDepth = t => (t.left ? 1 + Math.max(treeDepth(t.left), treeDepth(t.right)) : 0);
  const treeLeaves = t => (t.left ? treeLeaves(t.left) + treeLeaves(t.right) : 1);
  // the leaf rectangles of a tree inside a box, for drawing the regions
  function treeRects(t, box) {
    const out = [];
    const go = (nd, b) => { if (!nd.left) { out.push({ box: b, node: nd }); return; } const l = b.slice(), r = b.slice(); if (nd.feature === 0) { l[1] = Math.min(l[1], nd.threshold); r[0] = Math.max(r[0], nd.threshold); } else { l[3] = Math.min(l[3], nd.threshold); r[2] = Math.max(r[2], nd.threshold); } go(nd.left, l); go(nd.right, r); };
    go(t, box.slice());
    return out;
  }
  // the same tree with only its first k splits, counted level by level (breadth first), as if it were grown one split at a time
  function firstSplits(t, k) {
    const root = Object.assign({}, t), queue = [root];
    let used = 0;
    while (queue.length) {
      const nd = queue.shift();
      if (!nd.left) continue;
      if (used >= k) { delete nd.left; delete nd.right; delete nd.feature; delete nd.threshold; delete nd.gain; delete nd.after; continue; }
      used++;
      nd.left = Object.assign({}, nd.left); nd.right = Object.assign({}, nd.right);
      queue.push(nd.left, nd.right);
    }
    return root;
  }
  const treeSplits = t => (t.left ? 1 + treeSplits(t.left) + treeSplits(t.right) : 0);
  function fitTree(X, y, K, p) {
    let tree = growTree(X, y, X.map((_, i) => i), { K, criterion: p.criterion || 'gini', maxDepth: p.maxDepth == null ? 4 : p.maxDepth, minLeaf: p.minLeaf || 1 });
    if (p.upTo != null) tree = firstSplits(tree, p.upTo);   // training step by step: one split at a time
    const model = {
      kind: 'tree', K, tree, depth: treeDepth(tree), leaves: treeLeaves(tree), splits: treeSplits(tree),
      proba: x => leafProba(leafOf(tree, x).pop()),
      explain: x => { const path = leafOf(tree, x); return { path, proba: leafProba(path[path.length - 1]) }; },
      rects: box => treeRects(tree, box)
    };
    return model;
  }

  /* ---------- random forest: bootstrap samples, one random feature tried per split ---------- */
  function fitForest(X, y, K, p) {
    // p.upTo: only the first trees (each tree draws its sample from the same stream, so they match the full forest's)
    const r = rng(p.seed || 7), T = p.upTo == null ? p.trees || 25 : Math.min(p.trees || 25, Math.max(1, p.upTo)), n = X.length, trees = [];
    for (let t = 0; t < T; t++) {
      const idx = Array.from({ length: n }, () => r.int(n));
      trees.push({ tree: growTree(X, y, idx, { K, criterion: p.criterion || 'gini', maxDepth: p.maxDepth == null ? 6 : p.maxDepth, minLeaf: p.minLeaf || 1, maxFeatures: p.maxFeatures == null ? 1 : p.maxFeatures, rng: r }), boot: idx });
    }
    const model = {
      kind: 'forest', K, trees,
      perTree: x => trees.map(t => leafProba(leafOf(t.tree, x).pop())),
      proba(x) { const ps = model.perTree(x), v = zeros(K); ps.forEach(q => q.forEach((a, c) => (v[c] += a / ps.length))); return v; },
      explain(x) { const ps = model.perTree(x); return { perTree: ps, votes: counts(ps.map(argmax), K), proba: model.proba(x) }; }
    };
    return model;
  }

  /* ---------- AdaBoost (SAMME) on decision stumps ---------- */
  function fitAdaBoost(X, y, K, p) {
    const n = X.length, M = p.upTo == null ? p.rounds || 30 : Math.min(p.rounds || 30, Math.max(1, p.upTo)), lr = p.lr || 1, depth = p.depth || 1;
    let w = new Array(n).fill(1 / n);
    const stumps = [];
    for (let m = 0; m < M; m++) {
      const tree = growTree(X, y, X.map((_, i) => i), { K, criterion: 'gini', maxDepth: depth, minLeaf: 1, w });
      const pred = X.map(x => argmax(leafOf(tree, x).pop().counts));
      let err = 0; pred.forEach((c, i) => { if (c !== y[i]) err += w[i]; });
      const ws = w.reduce((a, b) => a + b, 0); err /= ws;
      if (err <= 0) { stumps.push({ tree, alpha: 1, err: 0, w: w.slice() }); break; }
      if (err >= 1 - 1 / K) { if (!stumps.length) stumps.push({ tree, alpha: 1, err, w: w.slice() }); break; }
      const alpha = lr * (Math.log((1 - err) / err) + Math.log(K - 1));
      stumps.push({ tree, alpha, err, w: w.slice() });
      w = w.map((v, i) => (pred[i] !== y[i] ? v * Math.exp(alpha) : v));
      const s = w.reduce((a, b) => a + b, 0); w = w.map(v => v / s);
    }
    const asum = stumps.reduce((s, t) => s + t.alpha, 0);
    // weighted votes v_c = Σ α_m [h_m(x) = c]. scikit-learn's SAMME score codes each vote as +α for the predicted class
    // and −α/(K − 1) for the others, divides by Σ α, and turns the scores into probabilities with softmax(score / (K − 1))
    const votes = x => { const v = zeros(K); stumps.forEach(st => (v[argmax(leafOf(st.tree, x).pop().counts)] += st.alpha)); return v; };
    const code = x => votes(x).map(vc => (vc - (asum - vc) / (K - 1)) / asum);
    const model = {
      kind: 'ada', K, stumps, weights: w,
      votes,
      code,
      proba(x) { return softmax(code(x).map(a => a / (K - 1))); },
      explain(x) { return { rounds: stumps.map(st => ({ c: argmax(leafOf(st.tree, x).pop().counts), alpha: st.alpha, err: st.err, tree: st.tree })), votes: votes(x), code: code(x), asum, proba: model.proba(x) }; }
    };
    return model;
  }

  /* ---------- gradient boosting with log loss (Friedman), regression trees with Newton leaf values ---------- */
  function regTree(X, r, hden, idx, maxDepth, K) {
    // splits by squared error on the residuals r; leaf value Σ r / Σ hden (one Newton step), × (K−1)/K for K > 2
    const node = (ids, depth) => {
      const n = ids.length; let sr = 0; for (const i of ids) sr += r[i];
      let sh = 0; for (const i of ids) sh += hden[i];
      const nd = { n, value: (K > 2 ? (K - 1) / K : 1) * (Math.abs(sh) < 1e-150 ? 0 : sr / sh), mean: sr / n, depth };
      if (depth >= maxDepth || n < 2) return nd;
      let best = null;
      for (const f of [0, 1]) {
        const srt = ids.slice().sort((a, b) => X[a][f] - X[b][f] || a - b);
        let sl = 0;
        for (let t = 0; t < n - 1; t++) {
          sl += r[srt[t]];
          if (X[srt[t + 1]][f] - X[srt[t]][f] < 1e-12) continue;
          const nl = t + 1, nr = n - nl, ml = sl / nl, mr = (sr - sl) / nr, imp = nl * nr / n * (ml - mr) ** 2;   // Friedman's improvement
          if (!best || imp > best.imp + 1e-12) best = { f, thr: (X[srt[t]][f] + X[srt[t + 1]][f]) / 2, imp };
        }
      }
      if (!best || best.imp <= 0) return nd;
      nd.feature = best.f; nd.threshold = best.thr; nd.gain = best.imp;
      nd.left = node(ids.filter(i => X[i][best.f] <= best.thr), depth + 1);
      nd.right = node(ids.filter(i => X[i][best.f] > best.thr), depth + 1);
      return nd;
    };
    return node(idx, 0);
  }
  function fitGBoost(X, y, K, p) {
    const n = X.length, Mx = p.upTo == null ? p.rounds || 40 : Math.min(p.rounds || 40, p.upTo), lr = p.lr == null ? 0.3 : p.lr, depth = p.depth || 2, nc = counts(y, K), idx = X.map((_, i) => i);
    const C = K === 2 ? 1 : K;
    const F0 = K === 2 ? [Math.log(nc[1] / nc[0])] : nc.map(v => Math.log(v / n));
    const F = X.map(() => F0.slice()), stages = [];
    for (let m = 0; m < Mx; m++) {
      const st = [];
      const P = F.map(f => (K === 2 ? [sigmoid(f[0])] : softmax(f)));
      for (let c = 0; c < C; c++) {
        const yc = y.map(v => (K === 2 ? v : (v === c ? 1 : 0)));
        const r = idx.map(i => yc[i] - P[i][c]), h = idx.map(i => K === 2 ? P[i][0] * (1 - P[i][0]) : Math.abs(r[i]) * (1 - Math.abs(r[i])));
        const t = regTree(X, r, h, idx, depth, K);
        st.push(t);
      }
      stages.push(st);
      for (let i = 0; i < n; i++) for (let c = 0; c < C; c++) F[i][c] += lr * leafOf(st[c], X[i]).pop().value;
    }
    const score = (x, upto) => { const f = F0.slice(); const M = upto == null ? stages.length : upto; for (let m = 0; m < M; m++) for (let c = 0; c < C; c++) f[c] += lr * leafOf(stages[m][c], x).pop().value; return f; };
    const toP = f => (K === 2 ? [1 - sigmoid(f[0]), sigmoid(f[0])] : softmax(f));
    const model = {
      kind: 'gboost', K, F0, lr, stages,
      score,
      proba: x => toP(score(x)),
      explain(x) { const steps = stages.map(st => st.map(t => leafOf(t, x).pop().value)); return { F0, lr, steps, F: score(x), proba: toP(score(x)) }; }
    };
    return model;
  }

  /* ---------- support vector machine: SMO with second-order working-set selection (as in LIBSVM) ---------- */
  function kernelFn(p) {
    const g = p.gamma == null ? 1 : p.gamma, deg = p.degree || 3, c0 = p.coef0 == null ? 1 : p.coef0;
    if (p.kernel === 'rbf') return (a, b) => Math.exp(-g * ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2));
    if (p.kernel === 'poly') return (a, b) => Math.pow(g * (a[0] * b[0] + a[1] * b[1]) + c0, deg);
    return (a, b) => a[0] * b[0] + a[1] * b[1];
  }
  // binary SVM, labels s in {−1, +1}; returns α, b and the solver trace. f(x) = Σ α_i s_i K(x_i, x) + b
  function smo(X, s, C, kern, tol, maxIter) {
    const n = X.length, TAU = 1e-12, Kc = X.map(a => X.map(b => kern(a, b)));
    const alpha = zeros(n), G = new Array(n).fill(-1);   // G = Q α − e, Q_ij = s_i s_j K_ij
    const up = t => (s[t] === 1 ? alpha[t] < C : alpha[t] > 0), low = t => (s[t] === 1 ? alpha[t] > 0 : alpha[t] < C);
    let it = 0, gap = Infinity;
    for (; it < (maxIter == null ? 100000 : maxIter); it++) {
      let Gmax = -Infinity, i = -1;
      for (let t = 0; t < n; t++) { const v = -s[t] * G[t]; if (up(t) && v >= Gmax) { Gmax = v; i = t; } }
      let Gmax2 = -Infinity, j = -1, objMin = Infinity;
      for (let t = 0; t < n; t++) {
        if (!low(t)) continue;
        const v = -s[t] * G[t]; if (-v >= Gmax2) Gmax2 = -v;
        if (i < 0) continue;
        const b = Gmax - v;
        if (b > 0) { let a = Kc[i][i] + Kc[t][t] - 2 * Kc[i][t]; if (a <= 0) a = TAU; const o = -(b * b) / a; if (o <= objMin) { objMin = o; j = t; } }
      }
      gap = Gmax + Gmax2;
      if (gap < tol || j < 0) break;
      const Qii = Kc[i][i], Qjj = Kc[j][j], Qij = s[i] * s[j] * Kc[i][j], ai = alpha[i], aj = alpha[j];
      if (s[i] !== s[j]) {
        let q = Qii + Qjj + 2 * Qij; if (q <= 0) q = TAU;
        const delta = (-G[i] - G[j]) / q, diff = ai - aj;
        alpha[i] += delta; alpha[j] += delta;
        if (diff > 0) { if (alpha[j] < 0) { alpha[j] = 0; alpha[i] = diff; } } else if (alpha[i] < 0) { alpha[i] = 0; alpha[j] = -diff; }
        if (diff > 0) { if (alpha[i] > C) { alpha[i] = C; alpha[j] = C - diff; } } else if (alpha[j] > C) { alpha[j] = C; alpha[i] = C + diff; }
      } else {
        let q = Qii + Qjj - 2 * Qij; if (q <= 0) q = TAU;
        const delta = (G[i] - G[j]) / q, sum = ai + aj;
        alpha[i] -= delta; alpha[j] += delta;
        if (sum > C) { if (alpha[i] > C) { alpha[i] = C; alpha[j] = sum - C; } } else if (alpha[j] < 0) { alpha[j] = 0; alpha[i] = sum; }
        if (sum > C) { if (alpha[j] > C) { alpha[j] = C; alpha[i] = sum - C; } } else if (alpha[i] < 0) { alpha[i] = 0; alpha[j] = sum; }
      }
      const di = alpha[i] - ai, dj = alpha[j] - aj;
      for (let t = 0; t < n; t++) G[t] += s[i] * s[t] * Kc[i][t] * di + s[j] * s[t] * Kc[j][t] * dj;
    }
    // ρ: the average of s_i G_i over free vectors (else the middle of the feasible interval); b = −ρ
    let nf = 0, sf = 0, ub = Infinity, lb = -Infinity;
    for (let t = 0; t < n; t++) {
      const yG = s[t] * G[t];
      if (alpha[t] > 1e-12 && alpha[t] < C - 1e-12) { nf++; sf += yG; }
      else if (alpha[t] <= 1e-12) { if (s[t] === -1) ub = Math.min(ub, yG); else lb = Math.max(lb, yG); }
      else { if (s[t] === 1) ub = Math.min(ub, yG); else lb = Math.max(lb, yG); }
    }
    const rho = nf > 0 ? sf / nf : (ub + lb) / 2;
    let dualObj = 0; for (let a = 0; a < n; a++) { if (!alpha[a]) continue; dualObj -= alpha[a]; for (let b = 0; b < n; b++) if (alpha[b]) dualObj += 0.5 * alpha[a] * alpha[b] * s[a] * s[b] * Kc[a][b]; }
    return { alpha, b: -rho, iters: it, gap, dual: dualObj, converged: gap < tol };
  }
  function fitSVM(X, y, K, p) {
    const C = p.C == null ? 1 : p.C, kern = kernelFn(p), tol = p.tol || 1e-4, pairs = [];
    for (let a = 0; a < K; a++) for (let b = a + 1; b < K; b++) {
      const ids = X.map((_, i) => i).filter(i => y[i] === a || y[i] === b);
      // p.upTo: stop each one-vs-one solver after that many SMO iterations (training step by step)
      const Xs = ids.map(i => X[i]), s = ids.map(i => (y[i] === b ? 1 : -1)), r = smo(Xs, s, C, kern, tol, p.upTo);
      const sv = []; r.alpha.forEach((al, t) => { if (al > 1e-9) sv.push({ i: ids[t], coef: al * s[t], alpha: al, bound: al >= C - 1e-9 }); });
      pairs.push({ a, b, sv, bias: r.b, iters: r.iters, gap: r.gap, converged: r.converged, dual: r.dual });
    }
    const f = (pr, x) => { let v = pr.bias; for (const t of pr.sv) v += t.coef * kern(X[t.i], x); return v; };
    const model = {
      kind: 'svm', K, C, pairs, kern,
      decision: x => pairs.map(pr => f(pr, x)),
      // binary: f > 0 means class 1. K > 2: one-vs-one votes (ties go to the lower class, as in LIBSVM)
      predict(x) { if (K === 2) return f(pairs[0], x) > 0 ? 1 : 0; const v = zeros(K); pairs.forEach(pr => (v[f(pr, x) > 0 ? pr.b : pr.a] += 1)); return argmax(v); },
      // a soft score for shading the picture (not a calibrated probability): σ(2f) for two classes, soft votes for more
      proba(x) {
        if (K === 2) { const q = sigmoid(2 * f(pairs[0], x)); return [1 - q, q]; }
        const v = zeros(K); pairs.forEach(pr => { const q = sigmoid(2 * f(pr, x)); v[pr.b] += q; v[pr.a] += 1 - q; }); return v.map(a => a / (K - 1));
      },
      explain(x) { return { pairs: pairs.map(pr => ({ a: pr.a, b: pr.b, bias: pr.bias, f: f(pr, x), terms: pr.sv.map(t => ({ i: t.i, coef: t.coef, k: kern(X[t.i], x), contrib: t.coef * kern(X[t.i], x), bound: t.bound })).sort((u, v) => Math.abs(v.contrib) - Math.abs(u.contrib)) })), pred: model.predict(x) }; }
    };
    return model;
  }

  const MODELS = {
    logreg: { name: 'Logistic regression', fit: fitLogistic },
    knn: { name: 'k-nearest neighbors', fit: fitKNN },
    gnb: { name: 'Gaussian naive Bayes', fit: fitGNB },
    lda: { name: 'Linear discriminant analysis', fit: fitLDA },
    qda: { name: 'Quadratic discriminant analysis', fit: fitQDA },
    tree: { name: 'Decision tree', fit: fitTree },
    forest: { name: 'Random forest', fit: fitForest },
    ada: { name: 'AdaBoost', fit: fitAdaBoost },
    gboost: { name: 'Gradient boosting', fit: fitGBoost },
    svm: { name: 'Support vector machine', fit: fitSVM }
  };
  const predict = (m, x) => (m.predict ? m.predict(x) : argmax(m.proba(x)));
  const accuracy = (m, X, y) => (X.length ? X.reduce((s, x, i) => s + (predict(m, x) === y[i] ? 1 : 0), 0) / X.length : NaN);
  const logLoss = (m, X, y) => (X.length ? -X.reduce((s, x, i) => s + Math.log(Math.max(1e-15, m.proba(x)[y[i]])), 0) / X.length : NaN);

  // training step by step: how many steps a full fit took, and what one step is. Fitting with { upTo: k } stops after k
  // of them. k-NN, naive Bayes, LDA and QDA have no steps: they are fitted in one pass (null).
  const STEP = { logreg: 'Newton step', tree: 'Split', forest: 'Tree', ada: 'Round', gboost: 'Round', svm: 'SMO iteration' };
  function trainSteps(m) {
    if (!m || !STEP[m.kind]) return null;
    const total = m.kind === 'logreg' ? m.iters : m.kind === 'tree' ? m.splits : m.kind === 'forest' ? m.trees.length
      : m.kind === 'ada' ? m.stumps.length : m.kind === 'gboost' ? m.stages.length : Math.max(...m.pairs.map(q => q.iters));
    return { total, unit: STEP[m.kind], first: m.kind === 'forest' || m.kind === 'ada' ? 1 : 0 };
  }

  return { MODELS, predict, accuracy, logLoss, trainSteps, firstSplits, polyFeatures, polyNames, growTree, leafOf, treeRects, smo, kernelFn, gini, entropy, oneHot };
});
