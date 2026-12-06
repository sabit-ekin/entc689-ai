/* Classifier studio, the explain modes (Detective, Storyteller, Explorer, Showdown, Guess first): the part with no DOM
   (window.PGA.classifyViews; node can load it, see tools/play_tests/test_classify-views.py).

     margin(m, q, o)   → the "waterfall": one prediction read as a starting value plus pieces of evidence.
                         Two classes: the evidence for class B (index 1) against A. Three classes: for the predicted
                         class against the runner-up. o = { y: labels of the training points m was fitted on, name(c) }.
                         Returns { base: [label, value], items: [{ label, v, tex, i }], total, thr, unit, pos, neg, pred, note }
     runnerUp(m, q, pred) → the class the margin is measured against when there are three
     INFO, MAP, LINKS  → the method map: what each method does, its rule, its boundary shape, how they are related
   Everything here works on the fitted models of classify-algo.js and their explain(x). */
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const V = factory(node ? require('./pgmath.js') : root.PGM);
  if (node) module.exports = V; else (root.PGA = root.PGA || {}).classifyViews = V;
})(typeof self !== 'undefined' ? self : this, function (M) {
  'use strict';
  const CLS = ['A', 'B', 'C'];
  const r3 = v => (Math.abs(v) < 5e-4 ? 0 : v).toFixed(3);
  const sum = a => a.reduce((s, v) => s + v, 0);
  const Kof = m => m.Kt || m.K;

  // the SVM pair that decides between two classes, oriented so that a positive value favors class p
  function svmPair(ex, p, n) {
    const pr = ex.pairs.find(t => (t.a === p && t.b === n) || (t.a === n && t.b === p));
    return { pr, s: pr.b === p ? 1 : -1 };
  }
  function runnerUp(m, q, pred) {
    const K = Kof(m);
    if (K === 2) return 1 - pred;
    if (m.kind === 'svm') {   // the closest of the two contests the winner took part in
      const won = u => (u.f > 0 ? u.b : u.a) === pred;   // in a three-way tie (one vote each) the winner still won one pair
      const t = m.explain(q).pairs.filter(u => (u.a === pred || u.b === pred) && won(u)).sort((u, v) => Math.abs(u.f) - Math.abs(v.f))[0];
      return t.a === pred ? t.b : t.a;
    }
    const s = m.kind === 'ada' ? m.explain(q).votes : m.proba(q);
    let best = -1, bv = -Infinity;
    s.forEach((v, c) => { if (c !== pred && v > bv) { bv = v; best = c; } });
    return best;
  }

  function margin(m, q, o) {
    const K = Kof(m), name = o.name || (c => CLS[c]), y = o.y;
    const predict = m.predict ? m.predict(q) : M.argmax(m.proba(q));
    const P = K === 2 ? 1 : predict, N = K === 2 ? 0 : runnerUp(m, q, predict);
    const ex = m.explain(q), nP = name(P), nN = name(N);
    const d = (arr) => arr[P] - arr[N];
    let base, items, total, thr = 0, unit, note = '';
    const vs = K === 2 ? `log-odds of ${nP} against ${nN}` : `score of ${nP} minus score of ${nN}`;
    switch (m.kind) {
      case 'logreg':
        base = ['bias', d(m.b)];
        items = m.names.map((n, j) => [`${n} term`, K === 2 ? ex.terms[0][j] : ex.terms[P][j] - ex.terms[N][j],
          K === 2 ? `w_{${j + 1}}\\phi_{${j + 1}} = ${r3(m.W[0][j])}\\times${r3(ex.features[j])}` : `(w_{${CLS[P]},${j + 1}}-w_{${CLS[N]},${j + 1}})\\,\\phi_{${j + 1}} = ${r3(m.W[P][j] - m.W[N][j])}\\times${r3(ex.features[j])}`]);
        if (K === 2) { base[1] = m.b[0]; total = ex.z[0]; } else total = d(ex.z);
        unit = K === 2 ? `score z = ${vs}` : `z_${CLS[P]} − z_${CLS[N]}`;
        break;
      case 'gnb':
        base = ['log prior ratio', d(ex.logPrior)];
        items = [0, 1].map(j => [`evidence from x${j ? '₂' : '₁'}`, ex.ll[P][j] - ex.ll[N][j], `\\log p(x_${j + 1}\\mid ${CLS[P]}) - \\log p(x_${j + 1}\\mid ${CLS[N]})`]);
        total = d(ex.joint); unit = vs;
        break;
      case 'lda':
        base = ['constant', d(m.w0)];
        items = [0, 1].map(j => [`x${j ? '₂' : '₁'} term`, (m.w[P][j] - m.w[N][j]) * q[j], `(w_{${CLS[P]},${j + 1}} - w_{${CLS[N]},${j + 1}})\\,x_${j + 1} = ${r3(m.w[P][j] - m.w[N][j])}\\times${r3(q[j])}`]);
        total = d(ex.delta); unit = `δ${CLS[P]} − δ${CLS[N]} (linear in x)`;
        break;
      case 'qda': {
        const a = ex.parts[N], c = ex.parts[P];
        base = ['log prior ratio', c.logPrior - a.logPrior];
        items = [['class spread (log det)', -0.5 * (c.logdet - a.logdet), `-\\tfrac12(\\log|\\Sigma_${CLS[P]}| - \\log|\\Sigma_${CLS[N]}|)`],
          ['distance to the means', -0.5 * (c.maha - a.maha), `-\\tfrac12(d_${CLS[P]}^2 - d_${CLS[N]}^2)`]];
        total = d(ex.delta); unit = `δ${CLS[P]} − δ${CLS[N]}`;
        break;
      }
      case 'knn': {
        const nb = ex.neighbors, inf = nb.some(t => !isFinite(t.w)), w = nb.map(t => (inf ? (isFinite(t.w) ? 0 : 1) : t.w)), W = sum(w);
        base = ['start', 0];
        items = nb.map((t, r) => [`#${r + 1}: ${name(t.c)}, d = ${r3(t.d)}`, (t.c === P ? 1 : t.c === N ? -1 : 0) * w[r] / W,
          m.weights === 'distance' ? `\\pm\\frac{1/d_i}{\\sum_j 1/d_j}` : `\\pm\\tfrac{1}{k} = \\pm\\tfrac{1}{${nb.length}}`]);
        total = d(m.proba(q)); unit = `share of the vote: ${nP} minus ${nN}`;
        if (inf) note = 'The place sits exactly on a training point, so with 1 / distance weights that point alone decides.';
        break;
      }
      case 'tree': {
        const val = n => { const t = sum(n.counts); return K === 2 ? n.counts[1] / t : (n.counts[P] - n.counts[N]) / t; };
        const path = ex.path;
        base = [K === 2 ? `root: share of ${nP}` : `root: share of ${nP} minus ${nN}`, val(path[0])];
        items = path.slice(1).map((n, i) => { const par = path[i]; return [`x${par.feature ? '₂' : '₁'} ≤ ${r3(par.threshold)}? ${n === par.left ? 'yes' : 'no'}`, val(n) - val(par), `\\text{child} - \\text{parent} = ${r3(val(n))} - ${r3(val(par))}`]; });
        total = val(path[path.length - 1]); thr = K === 2 ? 0.5 : 0;
        unit = K === 2 ? `P(${nP}) along the path` : `P(${nP}) − P(${nN}) along the path`;
        break;
      }
      case 'forest': {
        const T = ex.perTree.length;
        base = ['start', K === 2 ? 0.5 : 0];
        items = ex.perTree.map((p, t) => [`tree ${t + 1}`, K === 2 ? (p[1] - 0.5) / T : (p[P] - p[N]) / T, K === 2 ? `\\tfrac{1}{${T}}(P_{${t + 1}} - 0.5)` : `\\tfrac{1}{${T}}(P_{${t + 1}}(${CLS[P]}) - P_{${t + 1}}(${CLS[N]}))`]);
        total = K === 2 ? ex.proba[1] : d(ex.proba); thr = K === 2 ? 0.5 : 0;
        unit = K === 2 ? `P(${nP}) = average of the trees` : `P(${nP}) − P(${nN}), averaged over the trees`;
        break;
      }
      case 'svm': {
        const { pr, s } = svmPair(ex, P, N);
        base = ['bias b', s * pr.bias];
        items = pr.terms.map(t => [`SV #${t.i} (${name(y[t.i])}), K = ${r3(t.k)}`, s * t.contrib, `\\alpha_i y_i K = ${r3(t.coef)}\\times${r3(t.k)}`]);
        total = s * pr.f; unit = K === 2 ? `decision value f(x); above 0 means ${nP}` : `the ${nP}-vs-${nN} machine, oriented toward ${nP}`;
        if (K > 2) note = `With three classes, the three one-vs-one machines vote; this is the closest contest ${nP} won.`;
        break;
      }
      case 'ada':
        base = ['start', 0];
        items = ex.rounds.map((r, i) => [`round ${i + 1} votes ${name(r.c)}`, r.c === P ? r.alpha : r.c === N ? -r.alpha : 0, r.c === P || r.c === N ? `\\pm\\alpha_{${i + 1}} = \\pm ${r3(r.alpha)}` : `\\text{a vote for ${CLS[r.c]} moves neither}`]);
        total = d(ex.votes); unit = `weighted votes: ${nP} minus ${nN}`;
        break;
      case 'gboost':
        base = [K === 2 ? 'start: log-odds of the class shares' : 'start: log class shares', K === 2 ? ex.F0[0] : d(ex.F0)];
        items = ex.steps.map((s, i) => [`tree ${i + 1}`, K === 2 ? ex.lr * s[0] : ex.lr * (s[P] - s[N]), K === 2 ? `\\eta\\,h_{${i + 1}}(x) = ${ex.lr}\\times${r3(s[0])}` : `\\eta\\,(h_{${i + 1},${CLS[P]}} - h_{${i + 1},${CLS[N]}})`]);
        total = K === 2 ? ex.F[0] : d(ex.F); unit = K === 2 ? `score F(x) = ${vs}` : `F${CLS[P]} − F${CLS[N]}`;
        break;
    }
    items = items.map((it, i) => ({ label: it[0], v: it[1], tex: it[2], i }));
    let shown = items, sorted = false;
    if (items.length > 12) {
      const s = items.slice().sort((a, b) => Math.abs(b.v) - Math.abs(a.v)), rest = s.slice(11);
      shown = s.slice(0, 11).concat([{ label: `${rest.length} smaller terms`, v: sum(rest.map(t => t.v)), i: -1, tex: '\\text{the sum of the rest}' }]);
      sorted = true;
    }
    return { base, items: shown, all: items, total, thr, unit, pos: P, neg: N, pred: predict, sorted, note };
  }

  /* ---------- the method map ---------- */
  const INFO = {
    logreg: ['One weighted sum of features (or one per class), squashed into probabilities.', 'p(B\\mid x) = \\sigma(w^\\top \\phi(x) + b)', 'Lines; curves with polynomial features'],
    lda: ['A Gaussian for each class with one shared covariance; Bayes\' rule then gives straight boundaries.', '\\delta_c(x) = x^\\top\\Sigma^{-1}\\mu_c - \\tfrac12\\mu_c^\\top\\Sigma^{-1}\\mu_c + \\log\\pi_c', 'Straight lines'],
    gnb: ['A Gaussian per class and per feature, treating the features as independent.', 'p(c\\mid x) \\propto \\pi_c\\,p(x_1\\mid c)\\,p(x_2\\mid c)', 'Curves aligned with the axes'],
    qda: ['A full Gaussian for each class, with its own covariance.', '\\delta_c(x) = -\\tfrac12\\log|\\Sigma_c| - \\tfrac12 (x-\\mu_c)^\\top\\Sigma_c^{-1}(x-\\mu_c) + \\log\\pi_c', 'Conics (ellipses, parabolas, hyperbolas)'],
    knn: ['No training: store the points, and let the k closest vote.', '\\hat y = \\arg\\max_c \\sum_{i\\in N_k(x)} [y_i = c]', 'Any shape; jagged for small k'],
    svm: ['Keep only the support vectors and weigh their kernel similarity to x.', 'f(x) = \\sum_i \\alpha_i y_i K(x_i, x) + b', 'Any smooth shape (straight with the linear kernel)'],
    tree: ['A sequence of yes/no questions about one feature at a time.', '\\hat y = \\text{the majority class of the leaf reached by } x', 'Boxes aligned with the axes'],
    forest: ['Many deep trees on bootstrap samples with random features, averaged.', 'p(c\\mid x) = \\tfrac{1}{T}\\sum_t p_t(c\\mid x)', 'Smoother boxes'],
    ada: ['Small trees added one at a time, each focused on the points the earlier ones got wrong.', 'v_c(x) = \\sum_m \\alpha_m [h_m(x) = c]', 'Staircases'],
    gboost: ['Small regression trees, each fitted to the remaining error (the negative gradient).', 'F_m(x) = F_{m-1}(x) + \\eta\\, h_m(x)', 'Smooth staircases']
  };
  const MAP = [
    ['Draw a line', [['logreg', 'Logistic', 'regression'], ['lda', 'LDA']]],
    ['Model each class', [['gnb', 'Naive Bayes'], ['qda', 'QDA']]],
    ['Remember the data', [['knn', 'k-nearest', 'neighbors'], ['svm', 'Kernel SVM']]],
    ['Ask questions', [['tree', 'Decision tree']]],
    ['Combine many', [['forest', 'Random forest'], ['ada', 'AdaBoost'], ['gboost', 'Gradient', 'boosting']]]
  ];
  const LINKS = [['lda', 'qda', 'one covariance per class'], ['gnb', 'qda', 'allow correlation'], ['logreg', 'lda', 'same line, other route'], ['tree', 'forest', 'average many'], ['tree', 'ada', 'reweight mistakes'], ['tree', 'gboost', 'fit the residuals'], ['knn', 'svm', 'keep only some points']];

  return { margin, runnerUp, INFO, MAP, LINKS };
});
