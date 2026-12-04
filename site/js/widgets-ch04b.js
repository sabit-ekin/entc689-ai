/* Chapter 4 simulations, part B (sections 4.8 to 4.13):
     Widgets.c4impurity  Gini / entropy / error curves, and a movable split on ten loan applicants
     Widgets.c4tree      grow a decision tree split by split; train vs held-out accuracy
     Widgets.c4forest    one tree vs a random forest; bootstrap samples; accuracy vs number of trees
     Widgets.c4boost     gradient boosting on 1-D regression, one stage at a time
     Widgets.c4svm       maximum-margin classifier with draggable points (SMO; linear or RBF kernel)
     Widgets.c4nb        Gaussian naive Bayes in 2-D, and a word-count spam calculator
     Widgets.c4gallery   six classifiers on the same dataset, side by side
   The first half of the file is pure math with no DOM (exported as C4B, and as module.exports
   in node so it can be tested). The second half builds the widgets.
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() } */
(function () {
  'use strict';

  /* =====================================================================
     Pure core: no window, no document.
     ===================================================================== */
  const C = {};

  C.rng = function (a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  };
  C.gauss = r => () => { const u = 1 - r(), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const mean = a => a.reduce((s, v) => s + v, 0) / (a.length || 1);

  /* ---------- impurity of a two-class node (p = fraction in class 1) ---------- */
  C.gini = p => 2 * p * (1 - p);
  C.entropy = p => (p <= 0 || p >= 1) ? 0 : -(p * Math.log2(p) + (1 - p) * Math.log2(1 - p));
  C.miscl = p => Math.min(p, 1 - p);
  C.imp = (kind, p) => (kind === 'entropy' ? C.entropy(p) : kind === 'miscl' ? C.miscl(p) : C.gini(p));

  // The ten loan applicants of section 4.8: balance (thousands) and whether the loan was repaid (1) or not (0).
  C.LOAN = { x: [12, 18, 25, 31, 38, 45, 52, 60, 71, 85], y: [0, 0, 0, 1, 0, 1, 1, 1, 1, 1] };

  // Split a 1-D labeled sample at threshold t (left: x < t).
  C.splitStats = function (xs, ys, t, kind) {
    let nL = 0, lL = 0, n1 = 0;
    for (let i = 0; i < xs.length; i++) { n1 += ys[i]; if (xs[i] < t) { nL++; lL += ys[i]; } }
    const n = xs.length, nR = n - nL, lR = n1 - lL;
    const parent = C.imp(kind, n1 / n);
    const impL = nL ? C.imp(kind, lL / nL) : 0, impR = nR ? C.imp(kind, lR / nR) : 0;
    const weighted = (nL * impL + nR * impR) / n;
    return { n, nL, nR, onesL: lL, onesR: lR, parent, impL, impR, weighted, gain: parent - weighted };
  };
  C.bestSplit1D = function (xs, ys, kind) {
    const s = xs.slice().sort((a, b) => a - b);
    let best = null;
    for (let k = 1; k < s.length; k++) {
      if (s[k] === s[k - 1]) continue;
      const t = (s[k] + s[k - 1]) / 2, st = C.splitStats(xs, ys, t, kind);
      if (!best || st.weighted < best.weighted - 1e-12) best = { t, weighted: st.weighted, gain: st.gain };
    }
    return best;
  };

  /* ---------- 2-D toy datasets, all inside the view box ---------- */
  C.VIEW = { x0: -3, x1: 3, y0: -2.25, y1: 2.25 };
  // s scales the noise; flip is the fraction of labels switched at random (label noise)
  C.make = function (kind, n, seed, s, flip) {
    s = s == null ? 1 : s;
    const r = C.rng(seed), g = C.gauss(r), X = [], y = [];
    for (let i = 0; i < n; i++) {
      const c = i % 2, q = (i >> 1) % 2;
      let p, sd;
      if (kind === 'moons') {
        const t = Math.PI * r();
        p = c ? [1 - Math.cos(t), 0.5 - Math.sin(t)] : [Math.cos(t), Math.sin(t)];
        p = [(p[0] - 0.5) * 1.5, (p[1] - 0.25) * 1.5]; sd = 0.3;
      } else if (kind === 'circles') {
        const t = 2 * Math.PI * r(), R = c ? 0.6 : 1.65;
        p = [R * Math.cos(t), R * Math.sin(t)]; sd = 0.24;
      } else if (kind === 'xor') {
        p = c ? (q ? [1.2, -1.1] : [-1.2, 1.1]) : (q ? [1.2, 1.1] : [-1.2, -1.1]); sd = 0.5;
      } else {                                   // 'linear': two Gaussian blobs
        p = c ? [1.0, 0.55] : [-1.0, -0.55]; sd = 0.7;
      }
      X.push([clamp(p[0] + sd * s * g(), -2.9, 2.9), clamp(p[1] + sd * s * g(), -2.15, 2.15)]);
      y.push(c);
    }
    if (flip) for (let i = 0; i < n; i++) if (r() < flip) y[i] = 1 - y[i];
    return { X, y };
  };
  C.acc = (pred, y) => { let k = 0; for (let i = 0; i < y.length; i++) if (pred[i] === y[i]) k++; return k / (y.length || 1); };

  /* ---------- CART classification tree (Gini), grown level by level ---------- */
  // Nodes are stored in breadth-first order; internal nodes carry .order (0, 1, 2, ... in that order),
  // so "the first k splits" and "all splits above depth d" are both prefixes of the same tree.
  C.buildTree = function (X, y, opt) {
    opt = opt || {};
    const maxDepth = opt.maxDepth == null ? 8 : opt.maxDepth, minLeaf = opt.minLeaf || 1;
    const d = X[0].length, mtry = opt.mtry || d, r = opt.rng || null;
    const nodes = [];
    const mk = (idx, depth) => {
      let n1 = 0; for (let k = 0; k < idx.length; k++) n1 += y[idx[k]];
      const n = idx.length, nd = { id: nodes.length, depth, n, n1, p: n ? n1 / n : 0, pred: n1 * 2 > n ? 1 : 0, leaf: true, idx };
      nodes.push(nd); return nd;
    };
    const queue = [mk(X.map((_, i) => i), 0)];
    let order = 0;
    while (queue.length) {
      const nd = queue.shift(), idx = nd.idx;
      if (nd.depth >= maxDepth || nd.n1 === 0 || nd.n1 === nd.n || nd.n < 2 * minLeaf) continue;
      let feats = []; for (let f = 0; f < d; f++) feats.push(f);
      if (mtry < d && r) {
        for (let f = d - 1; f > 0; f--) { const j = Math.floor(r() * (f + 1)); const tmp = feats[f]; feats[f] = feats[j]; feats[j] = tmp; }
        feats = feats.slice(0, mtry);
      }
      let best = null;
      for (const f of feats) {
        const s = idx.slice().sort((a, b) => X[a][f] - X[b][f]);
        let l1 = 0;
        for (let k = 1; k < s.length; k++) {
          l1 += y[s[k - 1]];
          if (X[s[k]][f] === X[s[k - 1]][f] || k < minLeaf || s.length - k < minLeaf) continue;
          const w = (k * C.gini(l1 / k) + (s.length - k) * C.gini((nd.n1 - l1) / (s.length - k))) / s.length;
          if (!best || w < best.w - 1e-12) best = { w, f, t: (X[s[k]][f] + X[s[k - 1]][f]) / 2 };
        }
      }
      if (!best) continue;
      nd.leaf = false; nd.f = best.f; nd.t = best.t; nd.gain = C.gini(nd.p) - best.w; nd.order = order++;
      const L = [], R = [];
      for (let k = 0; k < idx.length; k++) (X[idx[k]][best.f] < best.t ? L : R).push(idx[k]);
      const a = mk(L, nd.depth + 1), b = mk(R, nd.depth + 1);
      nd.left = a.id; nd.right = b.id; queue.push(a, b);
    }
    return { nodes, nSplits: order };
  };
  // A node counts as a leaf if it is one, or if the limit {splits, depth} hides its split.
  C.isLeaf = (nd, lim) => nd.leaf || !!(lim && ((lim.splits != null && nd.order >= lim.splits) || (lim.depth != null && nd.depth >= lim.depth)));
  C.treeLeaf = function (tree, x, lim) {
    let nd = tree.nodes[0];
    while (!C.isLeaf(nd, lim)) nd = tree.nodes[x[nd.f] < nd.t ? nd.left : nd.right];
    return nd;
  };
  C.treePredict = (tree, X, lim) => X.map(x => C.treeLeaf(tree, x, lim).pred);
  C.splitsAtDepth = (tree, depth) => tree.nodes.filter(nd => !nd.leaf && nd.depth < depth).length;
  C.treeShape = function (tree, lim) {       // leaves and depth of the tree as currently limited
    let leaves = 0, depth = 0;
    (function walk(nd) {
      if (C.isLeaf(nd, lim)) { leaves++; depth = Math.max(depth, nd.depth); return; }
      walk(tree.nodes[nd.left]); walk(tree.nodes[nd.right]);
    })(tree.nodes[0]);
    return { leaves, depth };
  };

  /* ---------- random forest: bootstrap samples + random feature per split ---------- */
  C.buildForest = function (X, y, opt) {
    const r = opt.rng, n = X.length, trees = [], bags = [];
    for (let b = 0; b < opt.nTrees; b++) {
      const bag = []; for (let i = 0; i < n; i++) bag.push(Math.floor(r() * n));
      trees.push(C.buildTree(bag.map(i => X[i]), bag.map(i => y[i]), { maxDepth: opt.maxDepth, minLeaf: opt.minLeaf, mtry: opt.mtry, rng: r }));
      bags.push(bag);
    }
    return { trees, bags };
  };
  // fraction of the first m trees that vote for class 1
  C.forestVote = function (forest, x, m) {
    m = Math.min(m == null ? forest.trees.length : m, forest.trees.length);
    let v = 0; for (let b = 0; b < m; b++) v += C.treeLeaf(forest.trees[b], x).pred;
    return v / m;
  };
  // out-of-bag accuracy of the first m trees: each point is judged only by trees that never saw it
  C.oob = function (forest, X, y, m) {
    let ok = 0, used = 0;
    const inBag = forest.bags.slice(0, m).map(bag => { const s = new Uint8Array(X.length); bag.forEach(i => { s[i] = 1; }); return s; });
    for (let i = 0; i < X.length; i++) {
      let v = 0, k = 0;
      for (let b = 0; b < m; b++) if (!inBag[b][i]) { v += C.treeLeaf(forest.trees[b], X[i]).pred; k++; }
      if (k) { used++; if ((v * 2 > k ? 1 : 0) === y[i]) ok++; }
    }
    return used ? ok / used : NaN;
  };

  /* ---------- regression tree on one feature, and gradient boosting with squared error ---------- */
  C.regTree1D = function (xs, r, depth, minLeaf) {
    minLeaf = minLeaf || 1;
    const order = xs.map((_, i) => i).sort((a, b) => xs[a] - xs[b]);
    function grow(idx, d) {
      let sum = 0; for (const i of idx) sum += r[i];
      const node = { v: sum / idx.length, n: idx.length };
      if (d >= depth || idx.length < 2 * minLeaf) return node;
      let best = null, ls = 0;
      for (let k = 1; k < idx.length; k++) {
        ls += r[idx[k - 1]];
        if (xs[idx[k]] === xs[idx[k - 1]] || k < minLeaf || idx.length - k < minLeaf) continue;
        // minimizing the squared error is the same as maximizing  sumL^2/nL + sumR^2/nR
        const score = ls * ls / k + (sum - ls) * (sum - ls) / (idx.length - k);
        if (!best || score > best.score + 1e-12) best = { score, k };
      }
      if (!best) return node;
      node.t = (xs[idx[best.k]] + xs[idx[best.k - 1]]) / 2;
      node.left = grow(idx.slice(0, best.k), d + 1); node.right = grow(idx.slice(best.k), d + 1);
      return node;
    }
    return grow(order, 0);
  };
  C.regPredict = function (tree, x) { while (tree.t != null) tree = x < tree.t ? tree.left : tree.right; return tree.v; };
  C.boost = function (xs, ys, opt) {
    const f0 = mean(ys), trees = [];
    let F = xs.map(() => f0);
    for (let m = 0; m < opt.stages; m++) {
      const res = ys.map((v, i) => v - F[i]);
      const t = C.regTree1D(xs, res, opt.depth, opt.minLeaf);
      trees.push(t);
      F = F.map((v, i) => v + opt.lr * C.regPredict(t, xs[i]));
    }
    return { f0, trees, lr: opt.lr };
  };
  C.boostPredict = function (model, x, m) {
    let v = model.f0;
    for (let k = 0; k < m; k++) v += model.lr * C.regPredict(model.trees[k], x);
    return v;
  };
  C.mse = (pred, y) => mean(pred.map((v, i) => (v - y[i]) * (v - y[i])));

  /* ---------- support vector machine: SMO with the maximal violating pair ---------- */
  const dot = (a, b) => { let s = 0; for (let k = 0; k < a.length; k++) s += a[k] * b[k]; return s; };
  const sqd = (a, b) => { let s = 0; for (let k = 0; k < a.length; k++) s += (a[k] - b[k]) * (a[k] - b[k]); return s; };
  C.kernel = function (name, gamma) { return name === 'rbf' ? (a, b) => Math.exp(-gamma * sqd(a, b)) : dot; };
  // Solves  min 1/2 a'Qa - sum(a)  s.t. 0 <= a_i <= Cc, sum a_i y_i = 0,  Q_ij = y_i y_j K(x_i, x_j).
  // y must hold -1 / +1. Returns the multipliers, the bias and the support-vector indices.
  C.smo = function (X, y, Cc, K, opt) {
    opt = opt || {};
    const n = X.length, tol = opt.tol || 1e-3, maxIter = opt.maxIter || 50000, eps = 1e-10;
    const Km = []; for (let i = 0; i < n; i++) { Km.push(new Float64Array(n)); for (let j = 0; j <= i; j++) { Km[i][j] = K(X[i], X[j]); Km[j][i] = Km[i][j]; } }
    const a = new Float64Array(n), G = new Float64Array(n).fill(-1);
    let it = 0, gmax = 0, gmin = 0;
    for (; it < maxIter; it++) {
      let i = -1, j = -1; gmax = -Infinity; gmin = Infinity;
      for (let t = 0; t < n; t++) {
        const v = -y[t] * G[t];
        if (((y[t] > 0 && a[t] < Cc - eps) || (y[t] < 0 && a[t] > eps)) && v > gmax) { gmax = v; i = t; }
        if (((y[t] < 0 && a[t] < Cc - eps) || (y[t] > 0 && a[t] > eps)) && v < gmin) { gmin = v; j = t; }
      }
      if (i < 0 || j < 0 || gmax - gmin < tol) break;
      const eta = Math.max(Km[i][i] + Km[j][j] - 2 * Km[i][j], 1e-12);
      const s = Math.min((gmax - gmin) / eta, y[i] > 0 ? Cc - a[i] : a[i], y[j] > 0 ? a[j] : Cc - a[j]);
      a[i] += y[i] * s; a[j] -= y[j] * s;
      for (let t = 0; t < n; t++) G[t] += y[t] * s * (Km[t][i] - Km[t][j]);
    }
    let b = 0, nf = 0;
    for (let t = 0; t < n; t++) if (a[t] > 1e-8 && a[t] < Cc - 1e-8) { b += -y[t] * G[t]; nf++; }
    b = nf ? b / nf : (isFinite(gmax) && isFinite(gmin) ? (gmax + gmin) / 2 : 0);
    const sv = []; for (let t = 0; t < n; t++) if (a[t] > 1e-8) sv.push(t);
    return { alpha: a, b, sv, iters: it, X, y, K, C: Cc };
  };
  C.svmF = function (m, x) { let s = m.b; for (const t of m.sv) s += m.alpha[t] * m.y[t] * m.K(m.X[t], x); return s; };
  C.svmW = function (m) { const w = m.X[0].map(() => 0); for (const t of m.sv) for (let k = 0; k < w.length; k++) w[k] += m.alpha[t] * m.y[t] * m.X[t][k]; return w; };

  /* ---------- Gaussian naive Bayes ---------- */
  C.gnbFit = function (X, y) {
    const d = X[0].length, m = { prior: [0, 0], mu: [[], []], v: [[], []] };
    for (let c = 0; c < 2; c++) {
      const rows = X.filter((_, i) => y[i] === c);
      m.prior[c] = rows.length / X.length;
      for (let j = 0; j < d; j++) {
        const col = rows.map(r => r[j]), mu = mean(col);
        m.mu[c][j] = mu; m.v[c][j] = Math.max(mean(col.map(v => (v - mu) * (v - mu))), 1e-6);
      }
    }
    return m;
  };
  C.normPdf = (x, mu, v) => Math.exp(-(x - mu) * (x - mu) / (2 * v)) / Math.sqrt(2 * Math.PI * v);
  C.gnbLog = function (m, x, c) { let s = Math.log(m.prior[c]); for (let j = 0; j < x.length; j++) s += Math.log(C.normPdf(x[j], m.mu[c][j], m.v[c][j]) + 1e-300); return s; };
  C.gnbPost = function (m, x) { const a = C.gnbLog(m, x, 0), b = C.gnbLog(m, x, 1); return 1 / (1 + Math.exp(a - b)); };   // P(class 1 | x)

  /* ---------- multinomial naive Bayes on word counts (the spam example of section 4.11) ---------- */
  C.SPAM = {
    vocab: ['free', 'win', 'money', 'meeting', 'lunch', 'today'],
    counts: { spam: [3, 2, 3, 0, 0, 2], ham: [1, 0, 0, 4, 4, 3] },
    docs: { spam: 4, ham: 6 }
  };
  // msg: array of word indices (repeats allowed). alpha: smoothing (0 = none, 1 = Laplace).
  C.mnb = function (data, msg, alpha) {
    const out = {}, V = data.vocab.length, nd = data.docs.spam + data.docs.ham;
    for (const c of ['spam', 'ham']) {
      const tot = data.counts[c].reduce((s, v) => s + v, 0);
      const probs = data.counts[c].map(k => (k + alpha) / (tot + alpha * V));
      let lg = Math.log(data.docs[c] / nd);
      for (const w of msg) lg += Math.log(probs[w]);
      out[c] = { prior: data.docs[c] / nd, probs, log: lg, score: Math.exp(lg) };
    }
    const s = out.spam.score + out.ham.score;
    out.pSpam = s > 0 ? out.spam.score / s : NaN;
    return out;
  };

  /* ---------- logistic regression (batch gradient descent on standardized features) and k-NN ---------- */
  C.logreg = function (X, y, steps, lr) {
    const d = X[0].length, n = X.length, mu = [], sd = [];
    for (let j = 0; j < d; j++) { const col = X.map(r => r[j]); mu[j] = mean(col); sd[j] = Math.sqrt(mean(col.map(v => (v - mu[j]) * (v - mu[j])))) || 1; }
    const Z = X.map(r => r.map((v, j) => (v - mu[j]) / sd[j]));
    const w = new Array(d).fill(0); let b = 0;
    for (let s = 0; s < (steps || 400); s++) {
      const gw = new Array(d).fill(0); let gb = 0;
      for (let i = 0; i < n; i++) { const e = 1 / (1 + Math.exp(-(dot(w, Z[i]) + b))) - y[i]; for (let j = 0; j < d; j++) gw[j] += e * Z[i][j]; gb += e; }
      for (let j = 0; j < d; j++) w[j] -= (lr || 0.5) * gw[j] / n;
      b -= (lr || 0.5) * gb / n;
    }
    return { w, b, mu, sd };
  };
  C.logregP = (m, x) => 1 / (1 + Math.exp(-(dot(m.w, x.map((v, j) => (v - m.mu[j]) / m.sd[j])) + m.b)));
  C.knnP = function (X, y, x, k) {            // fraction of the k nearest neighbors in class 1
    const best = [];                           // sorted list of [dist, label], length <= k
    for (let i = 0; i < X.length; i++) {
      const dd = sqd(X[i], x);
      if (best.length < k || dd < best[best.length - 1][0]) {
        let p = best.length; best.push([dd, y[i]]);
        while (p > 0 && best[p - 1][0] > dd) { best[p] = best[p - 1]; p--; }
        best[p] = [dd, y[i]];
        if (best.length > k) best.pop();
      }
    }
    return best.reduce((s, q) => s + q[1], 0) / best.length;
  };

  /* ---------- contour lines of a gridded function (marching squares) ---------- */
  // vals[j * nx + i]; returns segments [x1, y1, x2, y2] in grid-index coordinates.
  C.contour = function (vals, nx, ny, level) {
    const segs = [], fr = (a, b) => (level - a) / (b - a);
    for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
      const v0 = vals[j * nx + i], v1 = vals[j * nx + i + 1], v2 = vals[(j + 1) * nx + i + 1], v3 = vals[(j + 1) * nx + i];
      const p = [];
      if ((v0 < level) !== (v1 < level)) p.push(i + fr(v0, v1), j);
      if ((v1 < level) !== (v2 < level)) p.push(i + 1, j + fr(v1, v2));
      if ((v3 < level) !== (v2 < level)) p.push(i + fr(v3, v2), j + 1);
      if ((v0 < level) !== (v3 < level)) p.push(i, j + fr(v0, v3));
      if (p.length >= 4) segs.push([p[0], p[1], p[2], p[3]]);
      if (p.length === 8) segs.push([p[4], p[5], p[6], p[7]]);
    }
    return segs;
  };

  /* ---------- the six classifiers of the gallery, each as  x -> score in [0, 1] for class 1 ---------- */
  C.GALLERY = [
    { key: 'logreg', name: 'Logistic regression', short: 'Logistic regr.' }, { key: 'knn', name: 'k-NN (k = 7)', short: 'k-NN, k = 7' },
    { key: 'tree', name: 'Decision tree (depth 5)', short: 'Tree, depth 5' }, { key: 'forest', name: 'Random forest (40 trees)', short: 'Forest, 40 trees' },
    { key: 'svm', name: 'SVM, RBF kernel', short: 'SVM, RBF' }, { key: 'nb', name: 'Gaussian naive Bayes', short: 'Naive Bayes' }
  ];
  C.fitModel = function (key, X, y, seed) {
    if (key === 'logreg') { const m = C.logreg(X, y); return x => C.logregP(m, x); }
    if (key === 'knn') return x => C.knnP(X, y, x, 7);
    if (key === 'tree') { const t = C.buildTree(X, y, { maxDepth: 5 }); return x => C.treeLeaf(t, x).pred; }
    if (key === 'forest') { const f = C.buildForest(X, y, { nTrees: 40, maxDepth: 8, mtry: 1, rng: C.rng(seed || 5) }); return x => C.forestVote(f, x); }
    if (key === 'svm') { const m = C.smo(X, y.map(v => 2 * v - 1), 1, C.kernel('rbf', 1)); return x => 1 / (1 + Math.exp(-2 * C.svmF(m, x))); }
    const m = C.gnbFit(X, y); return x => C.gnbPost(m, x);
  };
  C.score = (f, X, y) => C.acc(X.map(x => (f(x) > 0.5 ? 1 : 0)), y);

  if (typeof window === 'undefined') { if (typeof module !== 'undefined') module.exports = C; return; }
  window.C4B = C;

  /* =====================================================================
     Widgets
     ===================================================================== */
  const W = (window.Widgets = window.Widgets || {});
  const G = window.GD;
  let uid = 0;
  const nid = () => 'c4b' + (++uid);

  if (!document.getElementById('c4b-style')) {
    const st = document.createElement('style');
    st.id = 'c4b-style';
    st.textContent = `
.c4b-seg{display:flex;flex-wrap:wrap;gap:.3em}
.c4b-seg .btn{padding:.42em .7em;font-size:.8em}
.c4b-seg .btn[aria-pressed="true"]{background:var(--maroon);border-color:var(--maroon);color:var(--on-maroon)}
.c4b-stack{display:grid;gap:.6em;align-content:start}
.c4b-two{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.6em}
.c4b-three{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.5em}
.c4b-gal{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.5em;align-content:start}
.c4b-two figure,.c4b-three figure,.c4b-gal figure{margin:0;min-width:0}
.c4b-cap{font:700 .7em/1.3 var(--ui);color:var(--ink-2);margin-top:.25em;display:flex;justify-content:space-between;gap:.4em}
.c4b-cap b{font-family:var(--mono);color:var(--maroon-ink)}
.bench canvas.c4b-bd{border:1px solid var(--line)}
.c4b-drag{touch-action:none;cursor:grab}
.c4b-note{font:400 .76em/1.45 var(--ui);color:var(--ink-2)}
.c4b-read{font:.78em/1.6 var(--mono);color:var(--ink-2);border-top:1px solid var(--line);padding-top:.45em;overflow-x:auto;white-space:nowrap}
.c4b-read b{color:var(--maroon-ink)}
.c4b-key{display:flex;flex-wrap:wrap;gap:.3em .9em;font:600 .72em var(--ui);color:var(--ink-2)}
.c4b-key i{display:inline-block;width:.75em;height:.75em;border-radius:50%;margin-right:.35em;vertical-align:-.05em}
.c4b-words{width:100%;border-collapse:collapse;font:600 .8em var(--ui)}
.c4b-words th,.c4b-words td{padding:.22em .5em;border-bottom:1px solid var(--line);text-align:right}
.c4b-words th:first-child,.c4b-words td:first-child{text-align:left}
.c4b-words th{font-size:.82em;letter-spacing:.06em;text-transform:uppercase;color:var(--ink-2)}
.c4b-words td .btn{padding:.25em .6em;font-size:.9em}
.c4b-msg{min-height:2.2em;display:flex;flex-wrap:wrap;gap:.3em;align-items:center;background:var(--sunk);border-radius:6px;padding:.35em .5em;font:600 .82em var(--mono)}
.c4b-msg span{background:var(--surface);border:1px solid var(--line);border-radius:4px;padding:.05em .4em}
.c4b-bars{display:grid;gap:.25em;font:600 .74em var(--ui)}
.c4b-bars div{display:grid;grid-template-columns:minmax(0,9.5em) minmax(0,1fr) 3em;gap:.5em;align-items:center}
.c4b-bars i{display:block;height:.7em;border-radius:3px;background:var(--maroon-ink)}
.c4b-bars span.tr{background:var(--sunk);border-radius:3px}
.c4b-bars b{font-family:var(--mono);text-align:right}
.c4b-tbl{grid-column:1/-1;overflow-x:auto;margin:.3em 0 1em}
html.slides .bench[data-widget=c4svm] .c4b-note{display:none}
.ccards.c4-apps.c4-apps:has(> :nth-child(4)){grid-template-columns:repeat(4,minmax(0,1fr));margin-top:.2em}
.c4-apps .ccard{padding:.5em .7em}.c4-apps .ccard .ic{width:1.8em;height:1.8em}
@media (max-width:560px){.ccards.c4-apps.c4-apps:has(> :nth-child(4)){grid-template-columns:repeat(2,minmax(0,1fr))}}
html.slides svg.fig.c4-h9.c4-h9.c4-h9{max-height:9em}html.slides svg.fig.c4-h11.c4-h11.c4-h11{max-height:11em}html.slides svg.fig.c4-h14.c4-h14.c4-h14{max-height:14em}html.slides svg.fig.c4-h20.c4-h20.c4-h20{max-height:20em}html.slides svg.fig.c4-h13.c4-h13.c4-h13{max-height:13em}html.slides svg.fig.c4-h15.c4-h15.c4-h15{max-height:15em}html.slides svg.fig.c4-h16.c4-h16.c4-h16{max-height:16em}html.slides svg.fig.c4-h22.c4-h22.c4-h22{max-height:22em}
.c4-ex2{display:grid;grid-template-columns:minmax(0,1.7fr) minmax(0,1fr);gap:1em;align-items:center}
.c4-ex2>figure{margin:0}.c4-ex2>.example{margin:0}
@media (max-width:700px){.c4-ex2{grid-template-columns:minmax(0,1fr)}}
.c4b-tbl table{border-collapse:collapse;width:100%;background:var(--surface);font:400 .86em/1.35 var(--ui)}
.c4b-tbl th,.c4b-tbl td{border:1px solid var(--line);padding:.38em .6em;text-align:left;vertical-align:top}
.c4b-tbl th{background:var(--sunk);font-weight:700;font-size:.9em}
.c4b-tbl td.num,.c4b-tbl th.num{text-align:center;font-family:var(--mono)}
.c4b-tbl .y{color:var(--p-blue);font-weight:700}.c4b-tbl .n{color:var(--p-rose);font-weight:700}
html.slides .c4b-tbl table{font-size:.98em}
html.slides .c4b-tbl.wide table{font-size:.8em}
html.slides .c4b-tbl.wide th,html.slides .c4b-tbl.wide td{padding:.28em .5em}
.bench-b.c4b-galb{grid-template-columns:minmax(0,1.7fr) minmax(0,1fr)}
.c4b-scroll{overflow-x:auto}
@container (max-width: 680px){.bench-b.c4b-galb{grid-template-columns:minmax(0,1fr)}.c4b-gal{grid-template-columns:repeat(2,minmax(0,1fr))}.c4b-two{gap:.4em}}
`;
    document.head.appendChild(st);
  }

  /* ---------- drawing helpers ---------- */
  function rgb(c) {
    c = (c || '').trim();
    if (c[0] === '#') {
      if (c.length === 4) c = '#' + c.slice(1).split('').map(ch => ch + ch).join('');
      const n = parseInt(c.slice(1, 7), 16);
      return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
    }
    const m = c.match(/[\d.]+/g);
    return m && m.length >= 3 ? m.slice(0, 3).map(Number) : [128, 128, 128];
  }
  const rgba = (v, a) => `rgba(${v[0] | 0},${v[1] | 0},${v[2] | 0},${a})`;
  function theme() {
    const t = {
      ink: G.css('--ink'), ink2: G.css('--ink-2'), line: G.css('--line'), sunk: G.css('--sunk'), surface: G.css('--surface'),
      c0: G.css('--p-rose'), c1: G.css('--p-blue'), pa: G.css('--p-orange'), pb: G.css('--p-teal'), pc: G.css('--p-purple'), good: G.css('--good'), warn: G.css('--warn'), font: G.css('--ui') || 'sans-serif'
    };
    t.C0 = rgb(t.c0); t.C1 = rgb(t.c1); t.S = rgb(t.surface);
    return t;
  }
  // size a canvas from its width, an aspect ratio and a height cap in em (a tighter cap in slide mode,
  // so that heading + simulation fit one 16:9 slide); returns the 2-D context
  function fit(cv, aspect, maxEm, slideEm) {
    const fs = parseFloat(getComputedStyle(cv).fontSize) || 16;
    const w = Math.max(10, cv.clientWidth);
    const cap = (slideEm && document.documentElement.classList.contains('slides')) ? slideEm : (maxEm || 19);
    cv.style.height = Math.round(Math.min(w / aspect, cap * fs)) + 'px';
    const A = G.fit(cv);
    A.fs = fs;
    return A;
  }
  function mapper(v, w, h, pad) {
    pad = pad || 0;
    const sx = (w - 2 * pad) / (v.x1 - v.x0), sy = (h - 2 * pad) / (v.y1 - v.y0);
    return { x: p => pad + (p - v.x0) * sx, y: p => h - pad - (p - v.y0) * sy, ix: px => v.x0 + (px - pad) / sx, iy: py => v.y0 + (h - pad - py) / sy };
  }
  const NX = 61, NY = 46;                                   // logical grid used for shaded regions
  function gridOf(fn) {
    const v = C.VIEW, out = new Float32Array(NX * NY);
    for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) out[j * NX + i] = fn([v.x0 + (i / (NX - 1)) * (v.x1 - v.x0), v.y1 - (j / (NY - 1)) * (v.y1 - v.y0)]);
    return out;
  }
  // shade the plane from a grid of scores in [0, 1] (1 = class 1); soft = show confidence
  function shade(A, t, grid, soft) {
    const { ctx, w, h } = A, cw = w / (NX - 1), ch = h / (NY - 1);
    ctx.fillStyle = t.surface; ctx.fillRect(0, 0, w, h);
    // each cell is filled with an opaque color already blended with the background, so the small
    // overlap between neighboring cells (which hides hairline gaps) does not show up as a grid
    const pal = {};
    for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
      const p = grid[j * NX + i];
      if (p === 0.5) continue;
      const a = soft ? 0.06 + 0.3 * Math.min(1, Math.abs(2 * p - 1)) : 0.24;
      const key = (p > 0.5 ? 'b' : 'a') + Math.round(a * 50);
      if (!pal[key]) { const k = p > 0.5 ? t.C1 : t.C0, q = Math.round(a * 50) / 50; pal[key] = rgba([t.S[0] + (k[0] - t.S[0]) * q, t.S[1] + (k[1] - t.S[1]) * q, t.S[2] + (k[2] - t.S[2]) * q], 1); }
      ctx.fillStyle = pal[key];
      ctx.fillRect((i - 0.5) * cw, (j - 0.5) * ch, cw + 0.6, ch + 0.6);
    }
  }
  function segments(A, segs, color, width, dash) {
    const { ctx, w, h } = A, cw = w / (NX - 1), ch = h / (NY - 1);
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = width || 2; ctx.setLineDash(dash || []); ctx.lineCap = 'round';
    ctx.beginPath();
    for (const s of segs) { ctx.moveTo(s[0] * cw, s[1] * ch); ctx.lineTo(s[2] * cw, s[3] * ch); }
    ctx.stroke(); ctx.restore();
  }
  function dots(A, t, m, X, y, o) {
    o = o || {};
    const { ctx } = A, r = o.r || Math.max(2.2, A.fs * 0.19);
    for (let i = 0; i < X.length; i++) {
      const col = y[i] ? t.c1 : t.c0;
      ctx.beginPath(); ctx.arc(m.x(X[i][0]), m.y(X[i][1]), o.rs ? o.rs[i] : r, 0, 7);
      if (o.hollow) { ctx.strokeStyle = col; ctx.lineWidth = 1.3; ctx.globalAlpha = 0.75; ctx.stroke(); ctx.globalAlpha = 1; }
      else { ctx.fillStyle = col; ctx.fill(); ctx.strokeStyle = t.surface; ctx.lineWidth = 0.8; ctx.stroke(); }
    }
  }
  function label(A, t, txt, x, y, o) {
    o = o || {};
    A.ctx.save(); A.ctx.font = `${o.bold ? 700 : 600} ${(o.size || 0.66) * A.fs}px ${t.font}`;
    A.ctx.fillStyle = o.color || t.ink2; A.ctx.textAlign = o.align || 'left'; A.ctx.textBaseline = o.base || 'alphabetic';
    A.ctx.fillText(txt, x, y); A.ctx.restore();
  }
  // small line chart; o = { xr, yr, xt, yt, series: [{ pts, color, dash, width, name }], marks: [{ x, y, color }], xl, fmt }
  function chart(A, t, o) {
    const { ctx, w, h, fs } = A, pl = 2.5 * fs, pr = 0.7 * fs, pt = 0.6 * fs, pb = 1.5 * fs;
    const X = v => pl + (v - o.xr[0]) / (o.xr[1] - o.xr[0]) * (w - pl - pr), Y = v => h - pb - (v - o.yr[0]) / (o.yr[1] - o.yr[0]) * (h - pt - pb);
    ctx.clearRect(0, 0, w, h);
    ctx.lineWidth = 1; ctx.strokeStyle = t.line;
    (o.yt || []).forEach(v => { ctx.globalAlpha = 0.7; ctx.beginPath(); ctx.moveTo(pl, Y(v)); ctx.lineTo(w - pr, Y(v)); ctx.stroke(); ctx.globalAlpha = 1; label(A, t, o.fmt ? o.fmt(v) : String(v), pl - 0.3 * fs, Y(v), { align: 'right', base: 'middle', size: 0.6 }); });
    (o.xt || []).forEach(v => label(A, t, String(v), X(v), h - pb + 0.85 * fs, { align: 'center', size: 0.6 }));
    ctx.strokeStyle = t.ink2; ctx.beginPath(); ctx.moveTo(pl, pt); ctx.lineTo(pl, h - pb); ctx.lineTo(w - pr, h - pb); ctx.stroke();
    if (o.xl) label(A, t, o.xl, w - pr, h - 0.15 * fs, { align: 'right', size: 0.6 });
    ctx.save(); ctx.beginPath(); ctx.rect(pl, pt - 2, w - pl - pr + 2, h - pt - pb + 4); ctx.clip();
    o.series.forEach(s => {
      ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 2; ctx.setLineDash(s.dash || []); ctx.lineJoin = 'round';
      ctx.beginPath(); s.pts.forEach((p, k) => (k ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1])))); ctx.stroke();
    });
    ctx.setLineDash([]); ctx.restore();
    (o.marks || []).forEach(mk => { ctx.fillStyle = mk.color; ctx.beginPath(); ctx.arc(X(mk.x), Y(mk.y), 0.28 * fs, 0, 7); ctx.fill(); });
    let lx = pl + 0.5 * fs;
    o.series.filter(s => s.name).forEach(s => {
      ctx.strokeStyle = s.color; ctx.lineWidth = 2.4; ctx.setLineDash(s.dash || []); ctx.beginPath(); ctx.moveTo(lx, pt + 0.35 * fs); ctx.lineTo(lx + fs, pt + 0.35 * fs); ctx.stroke(); ctx.setLineDash([]);
      label(A, t, s.name, lx + 1.25 * fs, pt + 0.35 * fs, { base: 'middle', size: 0.6 });
      ctx.save(); ctx.font = `600 ${0.6 * fs}px ${t.font}`; lx += 1.9 * fs + ctx.measureText(s.name).width; ctx.restore();
    });
    return { X, Y, pl, pr, pt, pb };
  }
  const seg = (name, opts, cur) => `<div class="c4b-seg" data-seg="${name}" role="group">` + opts.map(o => `<button type="button" class="btn" data-v="${o[0]}" aria-pressed="${o[0] === cur}">${o[1]}</button>`).join('') + '</div>';
  function onSeg(el, name, cb) {
    const box = el.querySelector(`[data-seg="${name}"]`);
    if (!box) return;
    box.addEventListener('click', e => {
      const b = e.target.closest('button'); if (!b) return;
      box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
      cb(b.dataset.v);
    });
  }
  const ctl = (id, lab, min, max, step, val) => `<div class="ctl"><div class="r"><label for="${id}">${lab}</label><output for="${id}"></output></div><input id="${id}" type="range" min="${min}" max="${max}" step="${step}" value="${val}"></div>`;
  const out = inp => inp.parentNode.querySelector('output');
  const pct = v => (isFinite(v) ? (100 * v).toFixed(1) + '%' : '–');
  const inkBusy = () => !!(window.Ink && window.Ink.tool);
  const KEY = '<div class="c4b-key"><span><i style="background:var(--p-rose)"></i>class 0</span><span><i style="background:var(--p-blue)"></i>class 1</span></div>';

  /* =====================================================================
     c4impurity: impurity curves, and a movable split on the loan sample
     data-view = "curves" | "split" | (both)
     ===================================================================== */
  W.c4impurity = function (el) {
    const id = nid(), view = el.dataset.view || 'both';
    const showC = view !== 'split', showS = view !== 'curves';
    const S = { p: 0.6, t: 41.5, kind: 'gini' };
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'Impurity and splits'}</b><span class="stable ok"></span></div>
      <div class="bench-b">
        <div class="c4b-stack">
          ${showC ? '<div><div class="mini">Impurity of a node as its class mix changes</div><canvas class="cvc" aria-label="Gini impurity, entropy and misclassification error plotted against the fraction of class 1"></canvas></div>' : ''}
          ${showS ? '<div><div class="mini">Ten applicants by balance. Drag the split line.</div><canvas class="cvs c4b-drag" aria-label="Ten labeled applicants on a balance axis with a movable split, and the information gain of every possible split"></canvas></div>' : ''}
        </div>
        <div class="panel">
          ${showC ? ctl(id + 'p', 'Fraction of class 1 in the node, p', 0, 1, 0.01, S.p) + '<div class="metrics"><div><span>Gini</span><b class="mg">–</b></div><div><span>Entropy</span><b class="me">–</b></div><div><span>Error</span><b class="mm">–</b></div></div>' : ''}
          ${showS ? seg('kind', [['gini', 'Gini'], ['entropy', 'Entropy']], S.kind) + ctl(id + 't', 'Split: balance &lt;', 10, 88, 0.5, S.t) +
            '<div class="metrics"><div><span>Parent</span><b class="sp">–</b></div><div><span>Weighted children</span><b class="sw">–</b></div><div><span>Gain</span><b class="sg">–</b></div></div><div class="c4b-read rd"></div><div class="btns"><button type="button" class="btn" data-a="best">Jump to the best split</button></div>' : ''}
          ${showC && !showS ? '<p class="c4b-note">Entropy is measured in bits. All three are zero for a pure node and largest at p = 0.5.</p>' : ''}
        </div>
      </div>`;
    const $ = s => el.querySelector(s);
    const pIn = $('#' + id + 'p'), tIn = $('#' + id + 't');
    const XV = { x0: 5, x1: 92 };
    function drawCurves() {
      const cv = $('.cvc'); if (!cv || !cv.offsetParent) return;
      const t = theme(), A = fit(cv, 1.7, showS ? 10 : 18, showS ? 8 : 9.8);
      const pts = f => { const a = []; for (let k = 0; k <= 100; k++) a.push([k / 100, f(k / 100)]); return a; };
      const m = chart(A, t, { xr: [0, 1], yr: [0, 1.05], xt: [0, 0.25, 0.5, 0.75, 1], yt: [0, 0.5, 1], xl: 'p',
        series: [{ pts: pts(C.entropy), color: t.pa, name: 'entropy (bits)' }, { pts: pts(C.gini), color: t.pb, name: 'Gini' }, { pts: pts(C.miscl), color: t.ink2, dash: [5, 4], name: 'error' }],
        marks: [{ x: S.p, y: C.entropy(S.p), color: t.pa }, { x: S.p, y: C.gini(S.p), color: t.pb }, { x: S.p, y: C.miscl(S.p), color: t.ink2 }] });
      A.ctx.strokeStyle = t.ink2; A.ctx.setLineDash([3, 3]); A.ctx.lineWidth = 1; A.ctx.beginPath(); A.ctx.moveTo(m.X(S.p), m.Y(0)); A.ctx.lineTo(m.X(S.p), m.Y(1.02)); A.ctx.stroke(); A.ctx.setLineDash([]);
    }
    function drawSplit() {
      const cv = $('.cvs'); if (!cv || !cv.offsetParent) return;
      const t = theme(), A = fit(cv, 1.55, showC ? 11 : 18, showC ? 9 : 16), { ctx, w, h, fs } = A, D = C.LOAN;
      const top = 0.36 * h;
      // lower part: gain of every threshold
      const pts = []; let gmax = 0;
      for (let v = XV.x0; v <= XV.x1; v += 0.25) { const g = C.splitStats(D.x, D.y, v, S.kind).gain; pts.push([v, g]); gmax = Math.max(gmax, g); }
      const yr = S.kind === 'entropy' ? [0, 0.7] : [0, 0.36];
      ctx.clearRect(0, 0, w, h);
      ctx.save(); ctx.translate(0, top);
      const B = { ctx, w, h: h - top, fs };
      const st = C.splitStats(D.x, D.y, S.t, S.kind);
      const m = chart(B, t, { xr: [XV.x0, XV.x1], yr, xt: [10, 30, 50, 70, 90], yt: S.kind === 'entropy' ? [0, 0.3, 0.6] : [0, 0.15, 0.3], xl: 'balance (thousands)',
        series: [{ pts, color: t.good, name: 'gain of a split here' }], marks: [{ x: S.t, y: st.gain, color: t.good }] });
      ctx.restore();
      // upper part: the sample and the split line
      const X = m.X, yy = top * 0.62, r = 0.42 * fs;
      ctx.fillStyle = t.sunk; ctx.fillRect(X(XV.x0), 2, X(S.t) - X(XV.x0), top - 2);
      ctx.strokeStyle = t.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X(XV.x0), yy); ctx.lineTo(X(XV.x1), yy); ctx.stroke();
      D.x.forEach((v, i) => {
        ctx.beginPath(); ctx.arc(X(v), yy, r, 0, 7); ctx.fillStyle = D.y[i] ? t.c1 : t.c0; ctx.fill();
        label(A, t, D.y[i] ? 'Y' : 'N', X(v), yy, { align: 'center', base: 'middle', color: t.surface, size: 0.55, bold: true });
      });
      ctx.strokeStyle = t.ink; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(X(S.t), 2); ctx.lineTo(X(S.t), h - m.pb); ctx.stroke();
      label(A, t, `left: ${st.onesL} Y, ${st.nL - st.onesL} N`, X(XV.x0) + 0.3 * fs, 0.95 * fs, {});
      label(A, t, `right: ${st.onesR} Y, ${st.nR - st.onesR} N`, X(XV.x1) - 0.3 * fs, 0.95 * fs, { align: 'right' });
      return st;
    }
    function draw() {
      if (showC) {
        out(pIn).textContent = S.p.toFixed(2);
        $('.mg').textContent = C.gini(S.p).toFixed(3); $('.me').textContent = C.entropy(S.p).toFixed(3); $('.mm').textContent = C.miscl(S.p).toFixed(3);
        drawCurves();
      }
      if (showS) {
        const st = C.splitStats(C.LOAN.x, C.LOAN.y, S.t, S.kind), nm = S.kind === 'entropy' ? 'H' : 'G';
        out(tIn).textContent = S.t.toFixed(1);
        $('.sp').textContent = st.parent.toFixed(3); $('.sw').textContent = st.weighted.toFixed(3); $('.sg').textContent = st.gain.toFixed(3);
        $('.rd').innerHTML = `left: ${nm} = <b>${st.impL.toFixed(3)}</b> on ${st.nL} · right: ${nm} = <b>${st.impR.toFixed(3)}</b> on ${st.nR}<br>weighted = (${st.nL}·${st.impL.toFixed(3)} + ${st.nR}·${st.impR.toFixed(3)}) / 10 = <b>${st.weighted.toFixed(3)}</b>`;
        drawSplit();
      }
      const b = C.bestSplit1D(C.LOAN.x, C.LOAN.y, S.kind);
      $('.stable').textContent = showS ? `best split: balance < ${b.t} (gain ${b.gain.toFixed(3)})` : `at p = ${S.p.toFixed(2)}`;
    }
    if (pIn) pIn.addEventListener('input', () => { S.p = +pIn.value; draw(); });
    if (tIn) tIn.addEventListener('input', () => { S.t = +tIn.value; draw(); });
    onSeg(el, 'kind', v => { S.kind = v; draw(); });
    if ($('[data-a=best]')) $('[data-a=best]').onclick = () => { S.t = C.bestSplit1D(C.LOAN.x, C.LOAN.y, S.kind).t; tIn.value = S.t; draw(); };
    const cvs = $('.cvs');
    if (cvs) {
      let down = false;
      const move = e => {
        const r = cvs.getBoundingClientRect(), fs = parseFloat(getComputedStyle(cvs).fontSize) || 16, pl = 2.5 * fs, pr = 0.7 * fs;
        const v = XV.x0 + (e.clientX - r.left - pl) / (r.width - pl - pr) * (XV.x1 - XV.x0);
        S.t = clamp(Math.round(v * 2) / 2, 10, 88); tIn.value = S.t; draw();
      };
      cvs.addEventListener('pointerdown', e => { if (inkBusy()) return; down = true; try { cvs.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ } move(e); });
      cvs.addEventListener('pointermove', e => { if (down) move(e); });
      ['pointerup', 'pointercancel'].forEach(n => cvs.addEventListener(n, () => { down = false; }));
    }
    draw();
    return { redraw: draw, onSlide: draw };
  };

  /* =====================================================================
     c4tree: grow a tree split by split
     ===================================================================== */
  W.c4tree = function (el) {
    const id = nid();
    const S = { kind: el.dataset.set || 'moons', seed: 25, k: 0, showTest: false };
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'Growing a decision tree'}</b><span class="stable ok"></span></div>
      <div class="bench-b">
        <div><canvas class="plane c4b-bd" aria-label="Training points and the axis-aligned regions of the current tree"></canvas>${KEY}</div>
        <div class="panel">
          ${seg('set', [['moons', 'Moons'], ['circles', 'Circles'], ['xor', 'XOR'], ['linear', 'Blobs']], S.kind)}
          ${ctl(id + 'd', 'Maximum depth', 0, 8, 1, 0)}
          <div class="btns"><button type="button" class="btn primary" data-a="grow">Grow one split</button><button type="button" class="btn" data-a="reset">Reset</button><button type="button" class="btn" data-a="new">New data</button></div>
          <div class="metrics"><div><span>Train acc.</span><b class="tr">–</b></div><div><span>Held-out acc.</span><b class="te">–</b></div><div><span>Leaves</span><b class="lv">–</b></div></div>
          <div><div class="mini">The tree</div><canvas class="treec" aria-label="Diagram of the current tree"></canvas></div>
          <div class="notes-only"><div class="mini">Accuracy as the tree gets deeper</div><canvas class="accc" aria-label="Training and held-out accuracy against tree depth"></canvas></div>
          <label class="chk"><input type="checkbox" class="c4b-ho"> Show held-out points (hollow)</label>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), dIn = $('#' + id + 'd');
    let tr, te, tree, curve;
    function build() {
      // 15% of the labels are flipped at random, so no model can score much above 85% on new points
      tr = C.make(S.kind, 120, S.seed, 1, 0.15); te = C.make(S.kind, 600, S.seed + 500, 1, 0.15);
      tree = C.buildTree(tr.X, tr.y, { maxDepth: 8 });
      curve = [];
      for (let d = 0; d <= 8; d++) curve.push([d, C.acc(C.treePredict(tree, tr.X, { depth: d }), tr.y), C.acc(C.treePredict(tree, te.X, { depth: d }), te.y)]);
    }
    function drawPlane(lim) {
      const cv = $('.plane'), t = theme(), A = fit(cv, 4 / 3, 19, 18), { ctx, w, h } = A, m = mapper(C.VIEW, w, h);
      ctx.fillStyle = t.surface; ctx.fillRect(0, 0, w, h);
      const cuts = [];
      (function box(nd, b) {
        if (C.isLeaf(nd, lim)) {
          ctx.fillStyle = rgba(nd.pred ? t.C1 : t.C0, (0.08 + 0.26 * Math.abs(2 * nd.p - 1)).toFixed(2));
          ctx.fillRect(m.x(b[0]), m.y(b[3]), m.x(b[1]) - m.x(b[0]), m.y(b[2]) - m.y(b[3]));
          return;
        }
        const L = b.slice(), R = b.slice();
        if (nd.f === 0) { L[1] = nd.t; R[0] = nd.t; cuts.push([nd.t, b[2], nd.t, b[3], nd.order]); } else { L[3] = nd.t; R[2] = nd.t; cuts.push([b[0], nd.t, b[1], nd.t, nd.order]); }
        box(tree.nodes[nd.left], L); box(tree.nodes[nd.right], R);
      })(tree.nodes[0], [C.VIEW.x0, C.VIEW.x1, C.VIEW.y0, C.VIEW.y1]);
      cuts.forEach(c => { const last = c[4] === S.k - 1; ctx.strokeStyle = last ? t.warn : t.ink; ctx.lineWidth = last ? 3 : 1.3; ctx.beginPath(); ctx.moveTo(m.x(c[0]), m.y(c[1])); ctx.lineTo(m.x(c[2]), m.y(c[3])); ctx.stroke(); });
      if (S.showTest) dots(A, t, m, te.X, te.y, { hollow: true, r: Math.max(1.8, A.fs * 0.14) });
      dots(A, t, m, tr.X, tr.y);
      label(A, t, 'x₁ →', w - 0.4 * A.fs, h - 0.45 * A.fs, { align: 'right' }); label(A, t, '↑ x₂', 0.4 * A.fs, 0.95 * A.fs, {});
    }
    function drawTree(lim) {
      const cv = $('.treec'); if (!cv.offsetParent) return;
      const t = theme(), A = fit(cv, 2.3, 9.5, 6.5), { ctx, w, h, fs } = A;
      ctx.clearRect(0, 0, w, h);
      const pos = {}; let leaf = 0, dmax = 0;
      (function lay(nd) {
        dmax = Math.max(dmax, nd.depth);
        if (C.isLeaf(nd, lim)) { pos[nd.id] = leaf++; return pos[nd.id]; }
        const a = lay(tree.nodes[nd.left]), b = lay(tree.nodes[nd.right]);
        return (pos[nd.id] = (a + b) / 2);
      })(tree.nodes[0]);
      const r = clamp(w / (leaf * 2.8), 2.2, 0.55 * fs), px = v => (leaf > 1 ? r + 4 + v / (leaf - 1) * (w - 2 * r - 8) : w / 2);
      const py = d => (dmax ? r + 0.9 * fs + d / dmax * (h - 2 * r - 1.3 * fs) : h / 2);
      const small = leaf <= 6;
      (function edges(nd) {
        if (C.isLeaf(nd, lim)) return;
        [nd.left, nd.right].forEach(c => { const ch = tree.nodes[c]; ctx.strokeStyle = t.ink2; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(px(pos[nd.id]), py(nd.depth)); ctx.lineTo(px(pos[ch.id]), py(ch.depth)); ctx.stroke(); edges(ch); });
      })(tree.nodes[0]);
      (function nodes(nd) {
        const x = px(pos[nd.id]), y = py(nd.depth), isL = C.isLeaf(nd, lim);
        ctx.beginPath(); ctx.arc(x, y, r, 0, 7);
        if (isL) { ctx.fillStyle = t.surface; ctx.fill(); ctx.fillStyle = rgba(nd.pred ? t.C1 : t.C0, (0.35 + 0.65 * Math.abs(2 * nd.p - 1)).toFixed(2)); ctx.fill(); }
        else { ctx.fillStyle = t.surface; ctx.fill(); ctx.strokeStyle = nd.order === S.k - 1 ? t.warn : t.ink; ctx.lineWidth = nd.order === S.k - 1 ? 3 : 1.5; ctx.stroke(); }
        if (!isL && small) label(A, t, `x${nd.f ? '₂' : '₁'} < ${nd.t.toFixed(2)}`, clamp(x, 2.2 * fs, w - 2.2 * fs), y - r - 0.25 * fs, { align: 'center', size: 0.62, color: t.ink });
        if (!isL) { nodes(tree.nodes[nd.left]); nodes(tree.nodes[nd.right]); }
      })(tree.nodes[0]);
      if (leaf === 1) label(A, t, 'one leaf: always predict the majority class', w / 2, h / 2 + r + 1.1 * fs, { align: 'center' });
    }
    function draw() {
      const lim = { splits: S.k }, sh = C.treeShape(tree, lim);
      const a1 = C.acc(C.treePredict(tree, tr.X, lim), tr.y), a2 = C.acc(C.treePredict(tree, te.X, lim), te.y);
      dIn.value = sh.depth; out(dIn).textContent = sh.depth;
      $('.tr').textContent = pct(a1); $('.te').textContent = pct(a2); $('.lv').textContent = sh.leaves;
      $('.stable').textContent = `${S.k} split${S.k === 1 ? '' : 's'} of ${tree.nSplits}`;
      $('[data-a=grow]').disabled = S.k >= tree.nSplits;
      if (!$('.plane').offsetParent) return;
      drawPlane(lim); drawTree(lim);
      const ac = $('.accc');
      if (ac.offsetParent) {
        const t = theme(), A = fit(ac, 2.4, 8);
        chart(A, t, { xr: [0, 8], yr: [0.4, 1.02], xt: [0, 2, 4, 6, 8], yt: [0.5, 0.75, 1], xl: 'depth', fmt: v => v.toFixed(2),
          series: [{ pts: curve.map(c => [c[0], c[1]]), color: t.ink2, dash: [5, 4], name: 'train' }, { pts: curve.map(c => [c[0], c[2]]), color: t.pc, name: 'held-out' }],
          marks: [{ x: sh.depth, y: a2, color: t.pc }] });
      }
    }
    dIn.addEventListener('input', () => { S.k = C.splitsAtDepth(tree, Math.round(+dIn.value)); draw(); });
    $('[data-a=grow]').onclick = () => { S.k = Math.min(S.k + 1, tree.nSplits); draw(); };
    $('[data-a=reset]').onclick = () => { S.k = 0; draw(); };
    $('[data-a=new]').onclick = () => { S.seed += 7; build(); S.k = Math.min(S.k, tree.nSplits); draw(); };
    $('.c4b-ho').addEventListener('change', e => { S.showTest = e.target.checked; draw(); });
    onSeg(el, 'set', v => { S.kind = v; build(); S.k = Math.min(S.k, tree.nSplits); draw(); });
    build(); S.k = C.splitsAtDepth(tree, 2);
    draw();
    return { redraw: draw, onSlide: draw };
  };

  /* =====================================================================
     c4forest: one tree vs the vote of many
     ===================================================================== */
  W.c4forest = function (el) {
    const id = nid(), NT = 50;
    const S = { seed: 4, n: 25, mtry: 1 };
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'Random forest'}</b><span class="stable ok"></span></div>
      <div class="bench-b">
        <div class="c4b-stack">
          <div class="c4b-two">
            <figure><canvas class="one c4b-bd" aria-label="Decision regions of a single tree"></canvas><div class="c4b-cap"><span>Tree 1 alone</span><b class="a1"></b></div></figure>
            <figure><canvas class="all c4b-bd" aria-label="Decision regions of the forest vote"></canvas><div class="c4b-cap"><span class="capn">Vote of the forest</span><b class="a2"></b></div></figure>
          </div>
          <div><div class="mini">Bootstrap samples for trees 1 to 3: larger dot = drawn more than once, hollow = left out</div>
            <div class="c4b-three"><canvas class="bag c4b-bd" aria-label="Bootstrap sample of tree 1"></canvas><canvas class="bag c4b-bd" aria-label="Bootstrap sample of tree 2"></canvas><canvas class="bag c4b-bd" aria-label="Bootstrap sample of tree 3"></canvas></div></div>
        </div>
        <div class="panel">
          ${ctl(id + 'n', 'Number of trees', 1, NT, 1, S.n)}
          <label class="chk"><input type="checkbox" class="mt" checked> Random feature at each split</label>
          <div class="metrics"><div><span>One tree</span><b class="m1">–</b></div><div><span>Forest</span><b class="m2">–</b></div><div><span>Out-of-bag</span><b class="m3">–</b></div></div>
          <div><div class="mini">Held-out accuracy vs number of trees</div><canvas class="accc" aria-label="Held-out accuracy of the forest against the number of trees"></canvas></div>
          <div class="btns"><button type="button" class="btn" data-a="new">New data</button></div>
          <p class="c4b-note notes-only">Accuracies in the captions are on 500 held-out points. The out-of-bag number uses only the training set.</p>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), nIn = $('#' + id + 'n');
    let tr, te, forest, grids, cum, accs, oobs;
    function build() {
      tr = C.make('moons', 140, S.seed, 1.35); te = C.make('moons', 500, S.seed + 500, 1.35);
      forest = C.buildForest(tr.X, tr.y, { nTrees: NT, maxDepth: 10, mtry: S.mtry, rng: C.rng(S.seed * 31 + 7) });
      grids = forest.trees.map(tt => gridOf(x => C.treeLeaf(tt, x).pred));
      const votes = new Float32Array(te.X.length); accs = []; oobs = [];
      forest.trees.forEach((tt, b) => {
        te.X.forEach((x, i) => { votes[i] += C.treeLeaf(tt, x).pred; });
        accs.push(C.acc(Array.from(votes, v => (v * 2 > b + 1 ? 1 : 0)), te.y));
      });
      cum = null;
    }
    function draw() {
      const n = S.n;
      out(nIn).textContent = n;
      const single = C.acc(C.treePredict(forest.trees[0], te.X), te.y);
      if (oobs[n] == null) oobs[n] = C.oob(forest, tr.X, tr.y, n);
      $('.m1').textContent = pct(single); $('.m2').textContent = pct(accs[n - 1]); $('.m3').textContent = pct(oobs[n]);
      $('.a1').textContent = pct(single); $('.a2').textContent = pct(accs[n - 1]);
      $('.capn').textContent = n === 1 ? 'Vote of 1 tree' : `Vote of ${n} trees`;
      $('.stable').textContent = `forest − one tree: ${((accs[n - 1] - single) * 100).toFixed(1)} points`;
      if (!$('.one').offsetParent) return;
      const t = theme();
      let A = fit($('.one'), 4 / 3, 11, 9.5), m = mapper(C.VIEW, A.w, A.h);
      shade(A, t, grids[0]); dots(A, t, m, tr.X, tr.y, { r: Math.max(1.6, A.fs * 0.13) });
      const g = new Float32Array(NX * NY);
      for (let b = 0; b < n; b++) for (let k = 0; k < g.length; k++) g[k] += grids[b][k];
      for (let k = 0; k < g.length; k++) g[k] /= n;
      A = fit($('.all'), 4 / 3, 11, 9.5); m = mapper(C.VIEW, A.w, A.h);
      shade(A, t, g, true); segments(A, C.contour(g, NX, NY, 0.5), t.ink, 1.6);
      dots(A, t, m, tr.X, tr.y, { r: Math.max(1.6, A.fs * 0.13) });
      el.querySelectorAll('.bag').forEach((cv, b) => {
        const B = fit(cv, 4 / 3, 7, 5.5), mm = mapper(C.VIEW, B.w, B.h), cnt = new Uint8Array(tr.X.length);
        forest.bags[b].forEach(i => { cnt[i]++; });
        B.ctx.fillStyle = t.surface; B.ctx.fillRect(0, 0, B.w, B.h);
        const base = Math.max(1.3, B.fs * 0.1), inX = [], inY = [], rs = [], oX = [], oY = [];
        tr.X.forEach((x, i) => { if (cnt[i]) { inX.push(x); inY.push(tr.y[i]); rs.push(base * (0.75 + 0.5 * cnt[i])); } else { oX.push(x); oY.push(tr.y[i]); } });
        dots(B, t, mm, oX, oY, { hollow: true, r: base }); dots(B, t, mm, inX, inY, { rs });
        label(B, t, `tree ${b + 1}: ${inX.length} of ${tr.X.length} points`, 0.3 * B.fs, B.h - 0.3 * B.fs, { size: 0.56 });
      });
      const ac = $('.accc'), Ac = fit(ac, 2.2, 9, 7.5), lo = Math.floor(Math.min(...accs) * 20) / 20;
      chart(Ac, t, { xr: [1, NT], yr: [lo, Math.min(1, Math.max(...accs) + 0.02)], xt: [1, 10, 20, 30, 40, 50], yt: [lo, (lo + 1) / 2, 1].filter(v => v <= Math.max(...accs) + 0.02), xl: 'trees', fmt: v => v.toFixed(2),
        series: [{ pts: accs.map((a, k) => [k + 1, a]), color: t.pc }], marks: [{ x: n, y: accs[n - 1], color: t.pc }] });
    }
    nIn.addEventListener('input', () => { S.n = clamp(Math.round(+nIn.value), 1, NT); draw(); });
    $('.mt').addEventListener('change', e => { S.mtry = e.target.checked ? 1 : 2; build(); draw(); });
    $('[data-a=new]').onclick = () => { S.seed += 3; build(); draw(); };
    build(); draw();
    return { redraw: draw, onSlide: draw };
  };

  /* =====================================================================
     c4boost: gradient boosting on 1-D regression
     ===================================================================== */
  W.c4boost = function (el) {
    const id = nid(), MAXM = 60;
    const S = { m: 0, lr: 0.3, depth: 2 };
    const truth = x => Math.sin(1.5 * x) + 0.35 * x;
    function sample(n, seed) { const r = C.rng(seed), g = C.gauss(r), xs = [], ys = []; for (let i = 0; i < n; i++) { const x = 6 * r(); xs.push(x); ys.push(truth(x) + 0.35 * g()); } return { xs, ys }; }
    const tr = sample(40, 21), te = sample(200, 99);
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'Gradient boosting'}</b><span class="stable ok"></span></div>
      <div class="bench-b">
        <div class="c4b-stack">
          <div><div class="mini">Data, the current model F<sub>m</sub>(x) and the true curve (dashed)</div><canvas class="top c4b-bd" aria-label="Training data with the current boosted prediction"></canvas></div>
          <div><div class="mini">What is left over: residuals y − F<sub>m</sub>(x), and the next tree fitted to them</div><canvas class="bot c4b-bd" aria-label="Residuals of the current model and the next small tree"></canvas></div>
        </div>
        <div class="panel">
          ${ctl(id + 'l', 'Learning rate ν', 0.05, 1, 0.05, S.lr)}
          ${seg('depth', [['1', 'Stumps (depth 1)'], ['2', 'Depth 2'], ['3', 'Depth 3']], '2')}
          <div class="btns"><button type="button" class="btn primary" data-a="stage">Stage</button><button type="button" class="btn" data-a="ten">+10 stages</button><button type="button" class="btn" data-a="reset">Reset</button></div>
          <div class="metrics"><div><span>Stages m</span><b class="mm">0</b></div><div><span>Train MSE</span><b class="e1">–</b></div><div><span>Held-out MSE</span><b class="e2">–</b></div></div>
          <div><div class="mini">Error after each stage</div><canvas class="errc" aria-label="Training and held-out error against the number of stages"></canvas></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), lIn = $('#' + id + 'l');
    let model, e1, e2;
    function build() {
      model = C.boost(tr.xs, tr.ys, { stages: MAXM, lr: S.lr, depth: S.depth });
      e1 = []; e2 = [];
      const F1 = tr.xs.map(() => model.f0), F2 = te.xs.map(() => model.f0);
      for (let m = 0; m <= MAXM; m++) {
        e1.push(C.mse(F1, tr.ys)); e2.push(C.mse(F2, te.ys));
        if (m < MAXM) { tr.xs.forEach((x, i) => { F1[i] += S.lr * C.regPredict(model.trees[m], x); }); te.xs.forEach((x, i) => { F2[i] += S.lr * C.regPredict(model.trees[m], x); }); }
      }
    }
    function draw() {
      out(lIn).textContent = S.lr.toFixed(2);
      $('.mm').textContent = S.m; $('.e1').textContent = e1[S.m].toFixed(3); $('.e2').textContent = e2[S.m].toFixed(3);
      const bestM = e2.indexOf(Math.min(...e2));
      $('.stable').textContent = `lowest held-out error at stage ${bestM}`;
      $('[data-a=stage]').disabled = $('[data-a=ten]').disabled = S.m >= MAXM;
      if (!$('.top').offsetParent) return;
      const t = theme(), xr = [0, 6];
      const grid = []; for (let k = 0; k <= 240; k++) grid.push(k / 40);
      let A = fit($('.top'), 2.3, 9.5, 8.5);
      let m = chart(A, t, { xr, yr: [-1.2, 3.6], xt: [0, 2, 4, 6], yt: [0, 2], xl: 'x',
        series: [{ pts: grid.map(x => [x, truth(x)]), color: t.ink2, dash: [4, 4], width: 1.4 }, { pts: grid.map(x => [x, C.boostPredict(model, x, S.m)]), color: t.pa, width: 2.4 }] });
      tr.xs.forEach((x, i) => { A.ctx.beginPath(); A.ctx.arc(m.X(x), m.Y(tr.ys[i]), 0.2 * A.fs, 0, 7); A.ctx.fillStyle = t.ink; A.ctx.fill(); });
      A = fit($('.bot'), 2.6, 8.5, 7.5);
      const next = S.m < MAXM ? model.trees[S.m] : null;
      m = chart(A, t, { xr, yr: [-2.1, 2.1], xt: [0, 2, 4, 6], yt: [-2, 0, 2], xl: 'x',
        series: next ? [{ pts: grid.map(x => [x, C.regPredict(next, x)]), color: t.c1, width: 2.4, name: 'next tree' }] : [] });
      tr.xs.forEach((x, i) => {
        const r = tr.ys[i] - C.boostPredict(model, x, S.m);
        A.ctx.strokeStyle = t.ink2; A.ctx.lineWidth = 1; A.ctx.beginPath(); A.ctx.moveTo(m.X(x), m.Y(0)); A.ctx.lineTo(m.X(x), m.Y(r)); A.ctx.stroke();
        A.ctx.beginPath(); A.ctx.arc(m.X(x), m.Y(r), 0.18 * A.fs, 0, 7); A.ctx.fillStyle = t.ink; A.ctx.fill();
      });
      A = fit($('.errc'), 2.2, 9, 7.5);
      const top = Math.max(e1[0], e2[0]) * 1.05;
      chart(A, t, { xr: [0, MAXM], yr: [0, top], xt: [0, 20, 40, 60], yt: [0, +(top / 2).toFixed(1)], xl: 'stage', fmt: v => v.toFixed(1),
        series: [{ pts: e1.slice(0, S.m + 1).map((v, k) => [k, v]), color: t.ink2, dash: [5, 4], name: 'train' }, { pts: e2.slice(0, S.m + 1).map((v, k) => [k, v]), color: t.pc, name: 'held-out' }],
        marks: [{ x: S.m, y: e1[S.m], color: t.ink2 }, { x: S.m, y: e2[S.m], color: t.pc }] });
    }
    lIn.addEventListener('input', () => { S.lr = +lIn.value; build(); draw(); });
    onSeg(el, 'depth', v => { S.depth = +v; build(); draw(); });
    $('[data-a=stage]').onclick = () => { S.m = Math.min(MAXM, S.m + 1); draw(); };
    $('[data-a=ten]').onclick = () => { S.m = Math.min(MAXM, S.m + 10); draw(); };
    $('[data-a=reset]').onclick = () => { S.m = 0; draw(); };
    build(); draw();
    return { redraw: draw, onSlide: draw };
  };

  /* =====================================================================
     c4svm: maximum-margin classifier with draggable points
     data-kernel = "linear" | "rbf", data-set = "sep" | "overlap" | "ring"
     ===================================================================== */
  W.c4svm = function (el) {
    const id = nid();
    const S = { kernel: el.dataset.kernel === 'rbf' ? 'rbf' : 'linear', set: el.dataset.set || 'sep', logC: el.dataset.kernel === 'rbf' ? 1 : 2, logG: 0, drag: -1 };
    let P;                                             // { X, y } with y in {0, 1}
    // "Separable" holds the 30 points of the section's figures (tools/figures/fig410.py, X1), in their own coordinates
    // and view, so the simulation opens on the same boundary and margin as the figures before it.
    const SEP = [[2.11,4.57,0],[3.85,5.19,0],[1.37,4.7,0],[2.13,4.81,0],[1.39,4.88,0],[2.78,5.88,0],[2.84,5.08,0],[1.48,6.39,0],[1.16,5.53,0],[2.35,4.04,0],[2.11,4.2,0],[2.89,4.62,0],[3.71,3.33,0],[2.6,4.03,0],[3.18,3.11,0],[6.34,2.46,1],[5.49,3.04,1],[6.73,3.06,1],[7.32,1.57,1],[6,2.15,1],[7.16,2.94,1],[6.07,1.84,1],[6,1.86,1],[6.42,2.2,1],[8.14,1.92,1],[6.38,2.64,1],[5.89,2.02,1],[6.61,2.88,1],[5.61,3.33,1],[6.34,2.43,1]];
    const SEPV = { x0: 0.6, x1: 8.7, y0: 0.94, y1: 7.015 };       // 4:3, like C.VIEW
    const view = () => (S.set === 'sep' ? SEPV : C.VIEW);
    function preset(name) {
      if (name === 'ring') return C.make('circles', 36, 8, 0.9);
      if (name === 'overlap') return C.make('linear', 36, 5, 1.3);
      return { X: SEP.map(p => [p[0], p[1]]), y: SEP.map(p => p[2]) };
    }
    function gridV(fn) {                               // gridOf, on this widget's current view
      const v = view(), g = new Float32Array(NX * NY);
      for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) g[j * NX + i] = fn([v.x0 + (i / (NX - 1)) * (v.x1 - v.x0), v.y1 - (j / (NY - 1)) * (v.y1 - v.y0)]);
      return g;
    }
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'Support vector machine'}</b><span class="stable ok"></span></div>
      <div class="bench-b">
        <div><canvas class="plane c4b-bd c4b-drag" aria-label="Labeled points with the support vector machine boundary, its margin and the support vectors. Drag a point to move it."></canvas>
          <div class="c4b-key"><span><i style="background:var(--p-rose)"></i>class −1</span><span><i style="background:var(--p-blue)"></i>class +1</span><span>ring = support vector · dashed = margin</span></div></div>
        <div class="panel">
          ${seg('kernel', [['linear', 'Linear'], ['rbf', 'RBF kernel']], S.kernel)}
          ${ctl(id + 'c', 'Penalty C', -2, 3, 0.25, S.logC)}
          ${ctl(id + 'g', 'RBF width <i style="font-family:var(--read)">γ</i>', -1, 1.25, 0.125, S.logG)}
          <div class="mini">Starting points</div>
          ${seg('set', [['sep', 'Separable'], ['overlap', 'Overlapping'], ['ring', 'Ring']], S.set)}
          <div class="metrics"><div><span>Support vectors</span><b class="nsv">–</b></div><div><span>Margin width</span><b class="mw">–</b></div><div><span>Training errors</span><b class="err">–</b></div></div>
          <p class="c4b-note">Drag any point. Points that are not ringed can move without changing the boundary, as long as they stay outside the margin.</p>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), cIn = $('#' + id + 'c'), gIn = $('#' + id + 'g'), cv = $('.plane');
    let model, grid;
    function solve() {
      const Cc = Math.pow(10, S.logC), gam = Math.pow(10, S.logG);
      model = C.smo(P.X, P.y.map(v => 2 * v - 1), Cc, C.kernel(S.kernel, gam), { maxIter: 20000 });
      grid = gridV(x => C.svmF(model, x));
    }
    function draw() {
      const Cc = Math.pow(10, S.logC), gam = Math.pow(10, S.logG);
      out(cIn).textContent = Cc >= 10 ? Cc.toFixed(0) : Cc >= 1 ? Cc.toFixed(1) : Cc.toFixed(2);
      out(gIn).textContent = S.kernel === 'rbf' ? gam.toFixed(2) : 'not used';
      gIn.disabled = S.kernel !== 'rbf';
      let errs = 0; P.X.forEach((x, i) => { if ((C.svmF(model, x) > 0 ? 1 : 0) !== P.y[i]) errs++; });
      const w = C.svmW(model), nw = Math.hypot(w[0], w[1]);
      $('.nsv').textContent = `${model.sv.length} of ${P.X.length}`;
      $('.mw').textContent = S.kernel === 'linear' && nw > 1e-9 ? (2 / nw).toFixed(2) : '–';
      $('.err').textContent = errs;
      $('.stable').innerHTML = S.kernel === 'linear' ? `f(x) = ${w[0].toFixed(2)}·x₁ ${w[1] < 0 ? '−' : '+'} ${Math.abs(w[1]).toFixed(2)}·x₂ ${model.b < 0 ? '−' : '+'} ${Math.abs(model.b).toFixed(2)}` : `RBF kernel, <i style="font-family:var(--read)">γ</i> = ${gam.toFixed(2)}`;
      if (!cv.offsetParent) return;
      const t = theme(), A = fit(cv, 4 / 3, 19, 15.4), m = mapper(view(), A.w, A.h);
      const g01 = Float32Array.from(grid, v => (v > 0 ? 1 : 0));
      shade(A, t, g01);
      segments(A, C.contour(grid, NX, NY, -1), t.c0, 1.5, [6, 4]); segments(A, C.contour(grid, NX, NY, 1), t.c1, 1.5, [6, 4]);
      segments(A, C.contour(grid, NX, NY, 0), t.ink, 2.4);
      const r = Math.max(3.2, A.fs * 0.3);
      model.sv.forEach(i => { A.ctx.beginPath(); A.ctx.arc(m.x(P.X[i][0]), m.y(P.X[i][1]), r * 1.9, 0, 7); A.ctx.strokeStyle = t.ink; A.ctx.lineWidth = 1.8; A.ctx.stroke(); });
      dots(A, t, m, P.X, P.y, { r });
    }
    function reset() { P = preset(S.set); solve(); draw(); }
    function at(e) { const r = cv.getBoundingClientRect(), m = mapper(view(), r.width, r.height); return { px: e.clientX - r.left, py: e.clientY - r.top, m }; }
    cv.addEventListener('pointerdown', e => {
      if (inkBusy()) return;
      const q = at(e); let best = -1, bd = 22 * 22;
      P.X.forEach((p, i) => { const dd = Math.pow(q.m.x(p[0]) - q.px, 2) + Math.pow(q.m.y(p[1]) - q.py, 2); if (dd < bd) { bd = dd; best = i; } });
      S.drag = best;
      if (best >= 0) { try { cv.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ } cv.style.cursor = 'grabbing'; e.preventDefault(); }
    });
    cv.addEventListener('pointermove', e => {
      if (S.drag < 0) return;
      const q = at(e);
      const v = view(), px = 0.017 * (v.x1 - v.x0);
      P.X[S.drag] = [clamp(q.m.ix(q.px), v.x0 + px, v.x1 - px), clamp(q.m.iy(q.py), v.y0 + px, v.y1 - px)];
      solve(); draw();
    });
    ['pointerup', 'pointercancel'].forEach(n => cv.addEventListener(n, () => { S.drag = -1; cv.style.cursor = ''; }));
    cIn.addEventListener('input', () => { S.logC = +cIn.value; solve(); draw(); });
    gIn.addEventListener('input', () => { S.logG = +gIn.value; solve(); draw(); });
    onSeg(el, 'kernel', v => { S.kernel = v; solve(); draw(); });
    onSeg(el, 'set', v => { S.set = v; reset(); });
    reset();
    return { redraw: draw, onSlide: draw };
  };

  /* =====================================================================
     c4nb: Gaussian naive Bayes in 2-D, and the spam word-count calculator
     data-view = "gauss" | "words" | (both)
     ===================================================================== */
  W.c4nb = function (el) {
    const view = el.dataset.view || 'both', showG = view !== 'words', showW = view !== 'gauss';
    const S = { set: 'round', probe: [0.3, 0.2], msg: [0, 5], alpha: 0 };
    function data(name, n, seed) {
      const r = C.rng(seed), g = C.gauss(r), X = [], y = [];
      for (let i = 0; i < n; i++) {
        const c = i % 2, a = g(), b = g(); let p;
        if (name === 'spread') p = c ? [0.9 + 0.35 * a, 0.3 + 0.35 * b] : [-0.5 + 1.0 * a, -0.2 + 0.85 * b];
        else if (name === 'corr') { const u = 1.0 * a, v = 0.28 * b; p = [(c ? 0.45 : -0.45) + 0.707 * (u - v), (c ? -0.45 : 0.45) + 0.707 * (u + v)]; }
        else p = c ? [1.0 + 0.6 * a, 0.5 + 0.6 * b] : [-1.0 + 0.6 * a, -0.5 + 0.6 * b];
        X.push([clamp(p[0], -2.9, 2.9), clamp(p[1], -2.15, 2.15)]); y.push(c);
      }
      return { X, y };
    }
    const D = C.SPAM;
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'Naive Bayes'}</b><span class="stable ok"></span></div>
      ${showG ? `<div class="bench-b">
        <div><canvas class="plane c4b-bd" style="cursor:crosshair" aria-label="Two classes of points, the bell curve fitted to each feature of each class along the axes, and the naive Bayes decision regions. Click to move the query point."></canvas>${KEY}</div>
        <div class="panel">
          ${seg('set', [['round', 'Round blobs'], ['spread', 'Unequal spread'], ['corr', 'Correlated features']], S.set)}
          <div class="metrics"><div><span>Held-out acc.</span><b class="ga">–</b></div><div><span>P(class 1 | x)</span><b class="gp">–</b></div><div><span>Prediction</span><b class="gc">–</b></div></div>
          <div class="c4b-read grd"></div>
          <p class="c4b-note">Click the plane to move the query point ✕. Each class score is its prior times one bell-curve height per feature.</p>
        </div>
      </div>` : ''}
      ${showW ? `<div class="bench-b">
        <div class="c4b-stack">
          <div class="c4b-scroll"><table class="c4b-words"><thead><tr><th>Word</th><th>in spam</th><th>in ham</th><th>P(w | spam)</th><th>P(w | ham)</th><th></th></tr></thead><tbody class="wt"></tbody></table></div>
          <div><div class="mini">Message to classify (click “add” to append a word)</div><div class="c4b-msg msg" aria-live="polite"></div></div>
        </div>
        <div class="panel">
          <label class="chk"><input type="checkbox" class="lap"> Laplace smoothing (add 1 to every count)</label>
          <div class="btns"><button type="button" class="btn" data-a="clear">Clear message</button><button type="button" class="btn" data-a="ex">Example: win money lunch</button></div>
          <div class="metrics"><div><span>log score spam</span><b class="ws">–</b></div><div><span>log score ham</span><b class="wh">–</b></div><div><span>P(spam | msg)</span><b class="wp">–</b></div></div>
          <div class="c4b-read wrd"></div>
          <p class="c4b-note">Training set: 4 spam and 6 ham messages, so the priors are 0.4 and 0.6.</p>
        </div>
      </div>` : ''}`;
    const $ = s => el.querySelector(s);
    let tr, te, model, grid;
    function build() { tr = data(S.set, 120, 5); te = data(S.set, 600, 77); model = C.gnbFit(tr.X, tr.y); grid = gridOf(x => C.gnbPost(model, x)); }
    function drawG() {
      const x = S.probe, p1 = C.gnbPost(model, x);
      $('.ga').textContent = pct(C.acc(te.X.map(q => (C.gnbPost(model, q) > 0.5 ? 1 : 0)), te.y));
      $('.gp').textContent = p1.toFixed(3); $('.gc').textContent = p1 > 0.5 ? 'class 1' : 'class 0';
      const row = c => { const a = C.normPdf(x[0], model.mu[c][0], model.v[c][0]), b = C.normPdf(x[1], model.mu[c][1], model.v[c][1]); return `class ${c}: ${model.prior[c].toFixed(2)} × ${a.toFixed(3)} × ${b.toFixed(3)} = <b>${(model.prior[c] * a * b).toExponential(2)}</b>`; };
      $('.grd').innerHTML = `x = (${x[0].toFixed(2)}, ${x[1].toFixed(2)})<br>${row(0)}<br>${row(1)}`;
      const cv = $('.plane'); if (!cv.offsetParent) return;
      const t = theme(), A = fit(cv, 4 / 3, 19, 17), { ctx, w, h, fs } = A, m = mapper(C.VIEW, w, h);
      shade(A, t, grid, true); segments(A, C.contour(grid, NX, NY, 0.5), t.ink, 2);
      dots(A, t, m, tr.X, tr.y, { r: Math.max(1.8, fs * 0.15) });
      // the fitted bell curves: feature 1 along the bottom edge, feature 2 along the left edge
      const amp = 0.2 * h;
      for (let c = 0; c < 2; c++) {
        const col = c ? t.c1 : t.c0;
        const pk1 = C.normPdf(0, 0, Math.min(model.v[0][0], model.v[1][0])), pk2 = C.normPdf(0, 0, Math.min(model.v[0][1], model.v[1][1]));
        ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
        for (let k = 0; k <= 120; k++) { const v = C.VIEW.x0 + k / 120 * (C.VIEW.x1 - C.VIEW.x0), yy = h - 2 - amp * C.normPdf(v, model.mu[c][0], model.v[c][0]) / pk1; k ? ctx.lineTo(m.x(v), yy) : ctx.moveTo(m.x(v), yy); }
        ctx.stroke(); ctx.beginPath();
        for (let k = 0; k <= 120; k++) { const v = C.VIEW.y0 + k / 120 * (C.VIEW.y1 - C.VIEW.y0), xx = 2 + amp * C.normPdf(v, model.mu[c][1], model.v[c][1]) / pk2; k ? ctx.lineTo(xx, m.y(v)) : ctx.moveTo(xx, m.y(v)); }
        ctx.stroke();
      }
      const qx = m.x(x[0]), qy = m.y(x[1]);
      ctx.strokeStyle = t.ink2; ctx.lineWidth = 1; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(qx, qy); ctx.lineTo(qx, h); ctx.moveTo(qx, qy); ctx.lineTo(0, qy); ctx.stroke(); ctx.setLineDash([]);
      ctx.strokeStyle = t.ink; ctx.lineWidth = 2.6; ctx.beginPath(); ctx.moveTo(qx - 6, qy - 6); ctx.lineTo(qx + 6, qy + 6); ctx.moveTo(qx + 6, qy - 6); ctx.lineTo(qx - 6, qy + 6); ctx.stroke();
      label(A, t, 'p(x₁ | class)', w - 0.4 * fs, h - amp - 0.5 * fs, { align: 'right' }); label(A, t, 'p(x₂ | class)', amp + 0.6 * fs, 0.95 * fs, {});
    }
    function drawW() {
      const R = C.mnb(D, S.msg, S.alpha), f = v => (v === 0 ? '0' : v.toFixed(3));
      $('.wt').innerHTML = D.vocab.map((wd, k) => `<tr><td>${wd}</td><td>${D.counts.spam[k]}</td><td>${D.counts.ham[k]}</td><td>${f(R.spam.probs[k])}</td><td>${f(R.ham.probs[k])}</td><td><button type="button" class="btn" data-w="${k}" aria-label="add the word ${wd} to the message">add</button></td></tr>`).join('') +
        `<tr><td><b>total</b></td><td><b>10</b></td><td><b>12</b></td><td colspan="3"></td></tr>`;
      $('.msg').innerHTML = S.msg.length ? S.msg.map(k => `<span>${D.vocab[k]}</span>`).join('') : '<em>empty message: only the priors count</em>';
      const lg = v => (isFinite(v) ? v.toFixed(2) : '−∞');
      $('.ws').textContent = lg(R.spam.log); $('.wh').textContent = lg(R.ham.log); $('.wp').textContent = isFinite(R.pSpam) ? R.pSpam.toFixed(3) : 'undefined';
      const line = c => `${c}: ${R[c].prior.toFixed(1)}` + S.msg.map(k => ` × ${f(R[c].probs[k])}`).join('') + ` = <b>${R[c].score === 0 ? '0' : R[c].score.toExponential(2)}</b>`;
      $('.wrd').innerHTML = line('spam') + '<br>' + line('ham');
      const z = ['spam', 'ham'].filter(c => R[c].score === 0);
      $('.stable').className = 'stable ' + (z.length ? 'bad' : 'ok');
      $('.stable').textContent = z.length === 2 ? 'both scores are 0: no decision possible' : z.length ? `one unseen word wipes out the ${z[0]} score` : (R.pSpam > 0.5 ? 'classified as spam' : 'classified as ham');
    }
    function draw() { if (showG) drawG(); if (showW) drawW(); if (showG && !showW) $('.stable').textContent = 'bell curves on the axes are the fitted p(feature | class)'; }
    if (showG) {
      build();
      onSeg(el, 'set', v => { S.set = v; build(); draw(); });
      const cv = $('.plane');
      cv.addEventListener('click', e => { if (inkBusy()) return; const r = cv.getBoundingClientRect(), m = mapper(C.VIEW, r.width, r.height); S.probe = [m.ix(e.clientX - r.left), m.iy(e.clientY - r.top)]; draw(); });
    }
    if (showW) {
      $('.wt').addEventListener('click', e => { const b = e.target.closest('button[data-w]'); if (!b || S.msg.length >= 8) return; S.msg.push(+b.dataset.w); draw(); });
      $('.lap').addEventListener('change', e => { S.alpha = e.target.checked ? 1 : 0; draw(); });
      $('[data-a=clear]').onclick = () => { S.msg = []; draw(); };
      $('[data-a=ex]').onclick = () => { S.msg = [1, 2, 4]; draw(); };
    }
    draw();
    return { redraw: draw, onSlide: draw };
  };

  /* =====================================================================
     c4gallery: six classifiers, one dataset
     ===================================================================== */
  W.c4gallery = function (el) {
    const id = nid();
    const S = { kind: el.dataset.set || 'moons', noise: 1, seed: 2 };
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'Model gallery'}</b><span class="stable ok"></span></div>
      <div class="bench-b c4b-galb">
        <div class="c4b-gal">${C.GALLERY.map(g => `<figure><canvas class="c4b-bd" data-m="${g.key}" aria-label="Decision regions of ${g.name}"></canvas><div class="c4b-cap"><span>${g.short}</span><b data-a="${g.key}"></b></div></figure>`).join('')}</div>
        <div class="panel">
          <div class="mini">Dataset</div>
          ${seg('set', [['linear', 'Linear'], ['moons', 'Moons'], ['circles', 'Circles'], ['xor', 'XOR']], S.kind)}
          ${ctl(id + 'n', 'Noise', 0.5, 1.8, 0.1, S.noise)}
          <div class="btns"><button type="button" class="btn" data-a="new">New sample</button></div>
          <div><div class="mini">Held-out accuracy</div><div class="c4b-bars"></div></div>
          <p class="c4b-note notes-only">Each model is trained on the same 160 points and scored on the same 600 held-out points. Settings are fixed and untuned.</p>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), nIn = $('#' + id + 'n');
    let tr, res;
    function build() {
      tr = C.make(S.kind, 160, S.seed, S.noise);
      const te = C.make(S.kind, 600, S.seed + 500, S.noise);
      res = C.GALLERY.map(g => { const f = C.fitModel(g.key, tr.X, tr.y, S.seed + 5); return { key: g.key, name: g.name, grid: gridOf(f), acc: C.score(f, te.X, te.y) }; });
    }
    function draw() {
      out(nIn).textContent = S.noise.toFixed(1);
      const best = Math.max(...res.map(r => r.acc));
      $('.c4b-bars').innerHTML = res.map(r => `<div><span>${r.name.replace(/ \(.*\)/, '')}</span><span class="tr"><i style="width:${(100 * Math.max(0, (r.acc - 0.4) / 0.6)).toFixed(1)}%;${r.acc === best ? '' : 'opacity:.55'}"></i></span><b>${pct(r.acc)}</b></div>`).join('');
      res.forEach(r => { $(`[data-a="${r.key}"]`).textContent = pct(r.acc); });
      $('.stable').textContent = `best here: ${res.filter(r => r.acc === best).map(r => r.name.replace(/ \(.*\)/, '')).join(', ')}`;
      const t = theme();
      res.forEach(r => {
        const cv = $(`canvas[data-m="${r.key}"]`); if (!cv.offsetParent) return;
        const A = fit(cv, 4 / 3, 8.6, 7.6), m = mapper(C.VIEW, A.w, A.h);
        shade(A, t, r.grid, true); segments(A, C.contour(r.grid, NX, NY, 0.5), t.ink, 1.4);
        dots(A, t, m, tr.X, tr.y, { r: Math.max(1.3, A.fs * 0.1) });
      });
    }
    nIn.addEventListener('input', () => { S.noise = +nIn.value; build(); draw(); });
    onSeg(el, 'set', v => { S.kind = v; build(); draw(); });
    $('[data-a=new]').onclick = () => { S.seed += 1; build(); draw(); };
    build(); draw();
    return { redraw: draw, onSlide: draw };
  };
})();
