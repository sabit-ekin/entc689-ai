/* Playgrounds · Calibration and conformal lab: the lab's math (pure, no DOM). In node: require this file (it loads
   ../widgets-ch08.js for its side effect and reads globalThis.Widgets.c8callib). In the browser: window.PGA.calibrate.

   Part A, calibration of a binary classifier. Every example has a raw score z (a logit: p = σ(z)) and a label y ∈ {0, 1}.
     makeA(kind, n, seed)          made-up classifiers whose labels follow a known truth(p) (overconfident, underconfident,
                                   biased, not a sigmoid shape)
     metrics(p, y, M, binning)     reliability bins (equal width as in section 8.3: bin floor(p M), the top bin includes 1;
                                   or equal count: sorted by p and split like numpy.array_split), ECE, Brier, log loss
     temperature: tempInit / tempStep (safeguarded Newton on β = 1/T, the log loss is convex in β) / nllT
     Platt:       plattInit / plattStep (Newton on (a, b) for σ(a z + b), no target smoothing, as scikit-learn's
                                   LogisticRegression(penalty=None))
     isotonic:    isoInit / isoStep (pool adjacent violators, one new score at a time; tied scores pooled first) /
                                   isoPredict (flat inside a block, straight lines between blocks, clipped at the ends,
                                   as scikit-learn's IsotonicRegression(out_of_bounds='clip'))
     prepareA(labels, values)      your table → { z, y } or { error }
   Part B, split conformal regression, on section 8.3's model (c8callib: makeReg, trainModel, conformalQuantile):
     kOf(n, alpha), quantile(scores, alpha) (the ceil((n + 1)(1 − α))-th smallest), runB(...) one split, secSplit,
     prepareB(xs, ys, asPred) / ownSplit for your table. */
(function (root, factory) {
  const node = typeof module !== 'undefined' && module.exports;
  let L;
  if (node) { require('../widgets-ch08.js'); L = globalThis.Widgets.c8callib; } else L = root.Widgets && root.Widgets.c8callib;
  const M = node ? require('./pgmath.js') : root.PGM;
  const A = factory(L, M);
  if (node) module.exports = A; else { root.PGA = root.PGA || {}; root.PGA.calibrate = A; }
})(typeof window !== 'undefined' ? window : globalThis, function (L, M) {
  'use strict';
  const A = { L };
  const EPS = 1e-6;                 // probabilities are clipped to [EPS, 1 − EPS] before a log or a logit
  A.EPS = EPS;
  const sig = z => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));
  const clip = p => (p < EPS ? EPS : p > 1 - EPS ? 1 - EPS : p);
  const softplus = t => (t > 0 ? t + Math.log1p(Math.exp(-t)) : Math.log1p(Math.exp(t)));
  A.sig = sig; A.clip = clip;
  A.logit = p => { const q = clip(p); return Math.log(q / (1 - q)); };

  /* ---------------- Part A: made-up classifiers ---------------- */
  // The model reports p = σ(s); the label is 1 with the true probability truth(p).
  A.KINDS = {
    over: { name: 'Overconfident network', mu: 0.3, sd: 2.6, tip: 'True chance σ(s / 2.2): the reported probabilities are too sharp. One temperature fixes it.' },
    under: { name: 'Underconfident model', mu: 0.1, sd: 1.1, tip: 'True chance σ(s / 0.55): the reported probabilities are too timid.' },
    shift: { name: 'Overconfident and biased', mu: 0.6, sd: 2.4, tip: 'True chance σ(0.55 s − 0.9): too sharp and too optimistic about class 1. A temperature cannot move the middle; Platt scaling can.' },
    warp: { name: 'Not a sigmoid shape', mu: 0, sd: 2.2, tip: 'True chance 0.1 + 0.8 p³: right at the top, far too high in the middle. Only isotonic regression can follow it.' }
  };
  A.truth = function (kind, p) {
    const s = A.logit(p);
    if (kind === 'over') return sig(s / 2.2);
    if (kind === 'under') return sig(s / 0.55);
    if (kind === 'shift') return sig(0.55 * s - 0.9);
    return 0.1 + 0.8 * p * p * p;
  };
  A.makeA = function (kind, n, seed) {
    const K = A.KINDS[kind] || A.KINDS.over, r = M.rng(seed), z = [], y = [];
    for (let i = 0; i < n; i++) { const s = K.mu + K.sd * r.normal(); z.push(s); y.push(r() < A.truth(kind, sig(s)) ? 1 : 0); }
    return { z, y };
  };
  A.VAL_SEED = 11; A.TEST_SEED = 99; A.N_TEST = 2000;

  /* ---------------- Part A: scores ---------------- */
  // bins: [{ lo, hi, n, conf (mean p), frac (fraction of 1s), idx }]; ECE = Σ n_b / n · |frac_b − conf_b|
  A.metrics = function (p, y, nb, binning) {
    const n = p.length, bins = [];
    nb = Math.max(1, nb | 0);
    if (binning === 'count') {
      const ord = p.map((_, i) => i).sort((a, b) => p[a] - p[b] || a - b);
      const q = Math.floor(n / nb), extra = n % nb;           // numpy.array_split: the first n % nb bins get one more
      let at = 0;
      for (let b = 0; b < nb; b++) {
        const sz = q + (b < extra ? 1 : 0), idx = ord.slice(at, at + sz); at += sz;
        bins.push({ idx, lo: idx.length ? p[idx[0]] : NaN, hi: idx.length ? p[idx[idx.length - 1]] : NaN });
      }
    } else {
      for (let b = 0; b < nb; b++) bins.push({ idx: [], lo: b / nb, hi: (b + 1) / nb });
      for (let i = 0; i < n; i++) bins[Math.min(nb - 1, Math.floor(p[i] * nb))].idx.push(i);
    }
    let ece = 0, brier = 0, ll = 0, acc = 0;
    bins.forEach(b => {
      b.n = b.idx.length;
      let sc = 0, sy = 0; b.idx.forEach(i => { sc += p[i]; sy += y[i]; });
      b.conf = b.n ? sc / b.n : NaN; b.frac = b.n ? sy / b.n : NaN; b.gap = b.n ? b.frac - b.conf : 0; b.w = b.n / n;
      if (b.n) ece += b.w * Math.abs(b.gap);
    });
    for (let i = 0; i < n; i++) {
      const q = clip(p[i]);
      brier += (p[i] - y[i]) ** 2; ll -= y[i] * Math.log(q) + (1 - y[i]) * Math.log(1 - q);
      acc += (p[i] >= 0.5 ? 1 : 0) === y[i] ? 1 : 0;
    }
    return { n, bins, ece, brier: brier / n, logloss: ll / n, acc: acc / n, meanP: p.reduce((s, v) => s + v, 0) / n, rate: y.reduce((s, v) => s + v, 0) / n };
  };

  /* ---------------- Part A: temperature scaling ---------------- */
  // NLL(β) = mean[ softplus(β z) − y β z ]: the log loss of p = σ(z / T), β = 1 / T. Convex in β.
  A.T_MIN = 0.05; A.T_MAX = 20;
  const nllB = (z, y, b) => { let s = 0; for (let i = 0; i < z.length; i++) s += softplus(b * z[i]) - y[i] * b * z[i]; return s / z.length; };
  A.nllT = (z, y, T) => nllB(z, y, 1 / T);
  A.tempInit = T => ({ beta: 1 / (T || 1), it: 0, done: false, path: [], hit: '' });
  A.tempStep = function (S, z, y) {
    if (S.done) return S;
    const b = S.beta, n = z.length; let g = 0, h = 0;
    for (let i = 0; i < n; i++) { const q = sig(b * z[i]); g += (q - y[i]) * z[i]; h += q * (1 - q) * z[i] * z[i]; }
    g /= n; h /= n;
    const f0 = nllB(z, y, b);
    if (!S.path.length) S.path.push({ T: 1 / b, nll: f0 });
    let step = h > 1e-300 ? -g / h : -g, t = 1, nb = b + step, f1 = nllB(z, y, nb);
    const lo = 1 / A.T_MAX, hi = 1 / A.T_MIN;
    while ((nb < lo || nb > hi || f1 > f0 + 1e-4 * t * step * g) && t > 1e-8) { t /= 2; nb = b + t * step; f1 = nllB(z, y, nb); }
    if (nb < lo || nb > hi) { nb = Math.min(hi, Math.max(lo, nb)); f1 = nllB(z, y, nb); S.hit = nb === lo ? 'max' : 'min'; }
    S.beta = nb; S.it++; S.g = g; S.h = h; S.last = { from: 1 / b, to: 1 / nb, g, h, t };
    S.path.push({ T: 1 / nb, nll: f1 });
    if (Math.abs(nb - b) < 1e-12 * Math.max(1, Math.abs(b)) || Math.abs(g) < 1e-13 || S.it >= 60 || (S.hit && Math.abs(nb - b) < 1e-9)) S.done = true;
    return S;
  };
  A.fitT = function (z, y, T0) { const S = A.tempInit(T0 || 1); while (!S.done) A.tempStep(S, z, y); return S; };

  /* ---------------- Part A: Platt scaling ---------------- */
  // p = σ(a z + b) by maximum likelihood: Newton's method on (a, b), halving the step until the log loss drops.
  const nllAB = (z, y, a, b) => { let s = 0; for (let i = 0; i < z.length; i++) { const t = a * z[i] + b; s += softplus(t) - y[i] * t; } return s / z.length; };
  A.plattNLL = nllAB;
  A.plattInit = () => ({ a: 1, b: 0, it: 0, done: false, path: [], sep: false });
  A.plattStep = function (S, z, y) {
    if (S.done) return S;
    const n = z.length; let ga = 0, gb = 0, haa = 0, hab = 0, hbb = 0;
    for (let i = 0; i < n; i++) { const q = sig(S.a * z[i] + S.b), r = q - y[i], w = q * (1 - q); ga += r * z[i]; gb += r; haa += w * z[i] * z[i]; hab += w * z[i]; hbb += w; }
    ga /= n; gb /= n; haa /= n; hab /= n; hbb /= n;
    const f0 = nllAB(z, y, S.a, S.b);
    if (!S.path.length) S.path.push({ a: S.a, b: S.b, nll: f0 });
    const det = haa * hbb - hab * hab;
    let da, db;
    if (det > 1e-300) { da = -(hbb * ga - hab * gb) / det; db = -(-hab * ga + haa * gb) / det; } else { da = -ga; db = -gb; }
    let t = 1, f1 = nllAB(z, y, S.a + da, S.b + db);
    while (f1 > f0 + 1e-4 * t * (da * ga + db * gb) && t > 1e-8) { t /= 2; f1 = nllAB(z, y, S.a + t * da, S.b + t * db); }
    const pa = S.a, pb = S.b;
    S.a += t * da; S.b += t * db; S.it++; S.g = [ga, gb]; S.last = { from: [pa, pb], to: [S.a, S.b], t };
    S.path.push({ a: S.a, b: S.b, nll: f1 });
    if (Math.abs(S.a) > 1e3) { S.sep = true; S.done = true; }   // the classes are separated by the score: no finite maximum
    if (Math.hypot(t * da, t * db) < 1e-11 || Math.hypot(ga, gb) < 1e-13 || S.it >= 60) S.done = true;
    return S;
  };
  A.fitPlatt = function (z, y) { const S = A.plattInit(); while (!S.done) A.plattStep(S, z, y); return S; };

  /* ---------------- Part A: isotonic regression ---------------- */
  // State: the unique sorted scores xs with weight w (how many) and mean label m; blocks of consecutive xs.
  // One step takes the next score as a block and pools it with the blocks before it while they are not increasing.
  A.isoInit = function (p, y) {
    const ord = p.map((_, i) => i).sort((a, b) => p[a] - p[b] || a - b), xs = [], w = [], m = [];
    ord.forEach(i => { const k = xs.length - 1; if (k >= 0 && p[i] === xs[k]) { m[k] = (m[k] * w[k] + y[i]) / (w[k] + 1); w[k]++; } else { xs.push(p[i]); w.push(1); m.push(y[i]); } });
    return { xs, w, m, blocks: [], next: 0, done: xs.length === 0, merges: 0, lastMerges: 0, ties: p.length - xs.length };
  };
  A.isoStep = function (S, count) {
    count = count || 1;
    let merged = 0;
    for (let c = 0; c < count && S.next < S.xs.length; c++) {
      const j = S.next++;
      S.blocks.push({ lo: j, hi: j, w: S.w[j], sum: S.w[j] * S.m[j] });
      while (S.blocks.length > 1) {
        const B = S.blocks, a = B[B.length - 2], b = B[B.length - 1];
        if (a.sum / a.w < b.sum / b.w) break;          // increasing: stop (equal means are pooled, as scikit-learn does)
        B.splice(B.length - 2, 2, { lo: a.lo, hi: b.hi, w: a.w + b.w, sum: a.sum + b.sum });
        merged++;
      }
    }
    S.lastMerges = merged; S.merges += merged;
    if (S.next >= S.xs.length) S.done = true;
    return S;
  };
  A.fitIso = function (p, y) { const S = A.isoInit(p, y); A.isoStep(S, S.xs.length); return S; };
  // the fitted value at each processed unique score
  A.isoValues = S => { const f = new Array(S.next); S.blocks.forEach(B => { for (let j = B.lo; j <= B.hi; j++) f[j] = B.sum / B.w; }); return f; };
  // predict: before any step, the raw p; past the scores processed so far (a partial fit), the raw p too
  A.isoPredict = function (S, p, f) {
    if (!S.next) return p;
    f = f || A.isoValues(S);
    const xs = S.xs, n = S.next;
    if (p <= xs[0]) return f[0];
    if (p >= xs[n - 1]) return S.done ? f[n - 1] : (p === xs[n - 1] ? f[n - 1] : p);
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (xs[mid] <= p) lo = mid; else hi = mid; }
    const t = (p - xs[lo]) / (xs[hi] - xs[lo]);
    return f[lo] + t * (f[hi] - f[lo]);
  };

  /* ---------------- Part A: applying a calibration map ---------------- */
  // fits = { T: β state, P: Platt state, I: isotonic state (fitted on σ(z) of the validation set) }
  A.METHODS = { none: 'No calibration', temp: 'Temperature scaling', platt: 'Platt scaling', iso: 'Isotonic regression' };
  A.mapper = function (method, fits) {
    if (method === 'temp') { const b = fits.T.beta; return z => sig(b * z); }
    if (method === 'platt') { const a = fits.P.a, b = fits.P.b; return z => sig(a * z + b); }
    if (method === 'iso') { const S = fits.I, f = A.isoValues(S); return z => A.isoPredict(S, sig(z), f); }
    return z => sig(z);
  };
  A.apply = (method, fits, z) => { const g = A.mapper(method, fits); return z.map(g); };

  /* ---------------- Part A: your table ---------------- */
  // labels: two different numbers (0 and 1, or any two: the larger is class 1); values: probabilities in [0, 1], or
  // scores (any value outside [0, 1]: read as a logit). Returns { z, y, kind, notes } or { error }.
  A.prepareA = function (labels, values) {
    const rows = [];
    for (let i = 0; i < labels.length; i++) if (isFinite(labels[i]) && isFinite(values[i])) rows.push([+labels[i], +values[i]]);
    if (rows.length < 20) return { error: `The lab needs at least 20 rows with a number in both columns (half fit the calibration map, half test it); this table has ${rows.length}.` };
    const lv = [...new Set(rows.map(r => r[0]))].sort((a, b) => a - b), notes = [];
    if (lv.length < 2) return { error: `The label column holds only the value ${lv[0]}: calibration needs examples of both classes.` };
    if (lv.length > 2) return { error: `The label column holds ${lv.length} different values (${lv.slice(0, 4).join(', ')}${lv.length > 4 ? ', …' : ''}). The lab calibrates a binary classifier: the label must be 0 or 1. Did you pick the probability column as the label?` };
    if (!(lv[0] === 0 && lv[1] === 1)) notes.push(`The label takes the values ${lv[0]} and ${lv[1]}; ${lv[1]} counts as class 1.`);
    const y = rows.map(r => (r[0] === lv[1] ? 1 : 0));
    const vs = rows.map(r => r[1]), isProb = vs.every(v => v >= 0 && v <= 1);
    if (!isProb) notes.push('The second column has values outside 0 to 1, so it is read as a score (a logit): probability = σ(score).');
    else if (vs.some(v => v === 0 || v === 1)) notes.push(`Probabilities of exactly 0 or 1 were clipped to ${EPS} and ${1 - EPS} (a log of 0 is infinite).`);
    const z = isProb ? vs.map(A.logit) : vs.slice();
    if (Math.max(...z) - Math.min(...z) < 1e-12) return { error: 'Every row has the same probability, so there is nothing to calibrate.' };
    return { z, y, kind: isProb ? 'prob' : 'score', notes, n: rows.length };
  };
  // a seeded half/half split of your table into validation (fit the map) and test (score it)
  A.splitA = function (prep, seed) {
    const idx = prep.z.map((_, i) => i), r = M.rng(seed || 3);
    r.shuffle(idx);
    const h = Math.floor(idx.length / 2), pick = ids => ({ z: ids.map(i => prep.z[i]), y: ids.map(i => prep.y[i]) });
    return { val: pick(idx.slice(0, h)), test: pick(idx.slice(h)) };
  };
  // made-up tables for "Your data"
  A.csvA = function (which) {
    const D = A.makeA(which === 'svm' ? 'shift' : 'over', 600, which === 'svm' ? 41 : 42), out = [which === 'svm' ? 'is_defect,svm_margin' : 'spam,predicted_prob'];
    D.z.forEach((z, i) => out.push(D.y[i] + ',' + (which === 'svm' ? (0.8 * z).toFixed(3) : sig(z).toFixed(4))));
    return out.join('\n') + '\n';
  };

  /* ---------------- Part B: split conformal regression ---------------- */
  A.kOf = (n, alpha) => Math.ceil((n + 1) * (1 - alpha) - 1e-9);
  A.quantile = (scores, alpha) => L.conformalQuantile(scores, alpha);
  A.N_TEST_B = 300;
  // section 8.3's model (a degree-5 polynomial, and σ̂(x) a straight line fitted to its absolute errors) and one split,
  // drawn exactly as c8callib.conformalRun draws it: nCal calibration points (seed 1000 + s) and 300 test points (5000 + s)
  let SEC = null;
  A.secModel = () => SEC || (SEC = Object.assign(L.trainModel(1), { mid: 5, lo: 0, hi: 10 }));
  A.secSplit = (nCal, s) => ({ cal: L.makeReg(nCal, 1000 + s), test: L.makeReg(A.N_TEST_B, 5000 + s) });
  /* one split: model { mu, sig, mid } ; mode 'abs' (same width) or 'scaled' (width ∝ σ̂(x)).
     Returns { n, k, q, scores (sorted), cal: [{x, y, s}], pts: [{x, y, ok, half}], cov, covL, covR, width } */
  A.runB = function (model, split, alpha, mode) {
    const sc = mode === 'scaled' && model.sig, den = x => (sc ? model.sig(x) : 1);
    const cal = split.cal.X.map((x, i) => ({ x, y: split.cal.Y[i], s: Math.abs(split.cal.Y[i] - model.mu(x)) / den(x) }));
    const scores = cal.map(c => c.s), n = scores.length, k = A.kOf(n, alpha), q = A.quantile(scores, alpha);
    let cov = 0, nl = 0, cl = 0, nr = 0, cr = 0, wsum = 0;
    const pts = split.test.X.map((x, i) => {
      const half = q * den(x), y = split.test.Y[i], ok = Math.abs(y - model.mu(x)) <= half;
      cov += ok; wsum += 2 * half;
      if (x < model.mid) { nl++; cl += ok; } else { nr++; cr += ok; }
      return { x, y, ok, half };
    });
    const m = pts.length;
    return { n, k, q, scores: scores.slice().sort((a, b) => a - b), cal, pts, cov: cov / m, covL: nl ? cl / nl : NaN, covR: nr ? cr / nr : NaN, width: wsum / m, expected: k > n ? 1 : k / (n + 1) };
  };

  /* your table: (x, y) rows → a model trained on 40% of them (a degree-3 polynomial in x, and σ̂(x) a straight line fitted
     to its absolute errors), the other rows shuffled into calibration and test sets on every split.
     asPred: the x column is already a prediction ŷ, so the score is |y − ŷ| and there is no σ̂ (no scaled width).
     Returns { model, pool: {X, Y}, train: {X, Y}, asPred, notes } or { error } */
  A.prepareB = function (xs, ys, asPred, seed) {
    const rows = [];
    for (let i = 0; i < xs.length; i++) if (isFinite(xs[i]) && isFinite(ys[i])) rows.push([+xs[i], +ys[i]]);
    const need = asPred ? 20 : 40;
    if (rows.length < need) return { error: `The lab needs at least ${need} rows with a number in both columns${asPred ? '' : ' (40% train the model, the rest are split into calibration and test sets)'}; this table has ${rows.length}.` };
    const notes = [], r = M.rng(seed || 5);
    r.shuffle(rows);
    const lo = Math.min(...rows.map(q => q[0])), hi = Math.max(...rows.map(q => q[0]));
    if (!(hi - lo > 1e-12)) return { error: 'The x column has the same value in every row: there is nothing to predict from.' };
    if (asPred) {
      return { asPred: true, model: { mu: x => x, sig: null, mid: (lo + hi) / 2, lo, hi }, pool: { X: rows.map(q => q[0]), Y: rows.map(q => q[1]) }, train: { X: [], Y: [] }, notes: ['The second column is used as the prediction ŷ itself, so the scaled width (which needs a model of the spread σ̂) is off.'] };
    }
    const nt = Math.round(0.4 * rows.length), tr = rows.slice(0, nt), pool = rows.slice(nt);
    const u = x => 10 * (x - lo) / (hi - lo);          // c8callib.polyFit expects x in [0, 10]
    const deg = Math.min(3, nt - 2);
    const f = L.polyFit(tr.map(q => u(q[0])), tr.map(q => q[1]), deg);
    const res = tr.map(q => Math.abs(q[1] - f(u(q[0])))), mres = res.reduce((s, v) => s + v, 0) / res.length;
    const s1 = L.polyFit(tr.map(q => u(q[0])), res, 1), floor = Math.max(1e-9, 0.1 * mres);
    if (!(mres > 0)) notes.push('The model fits the training rows exactly; the scores will all be 0.');
    return { asPred: false, model: { mu: x => f(u(x)), sig: x => Math.max(floor, s1(u(x))), mid: (lo + hi) / 2, lo, hi, deg }, pool: { X: pool.map(q => q[0]), Y: pool.map(q => q[1]) }, train: { X: tr.map(q => q[0]), Y: tr.map(q => q[1]) }, notes };
  };
  A.ownMaxCal = prep => Math.max(5, prep.pool.X.length - 10);
  // split s of your table: shuffle the pool with seed s, the first nCal rows calibrate, the rest test
  A.ownSplit = function (prep, nCal, s) {
    const idx = prep.pool.X.map((_, i) => i), r = M.rng(7919 * (s + 1));
    r.shuffle(idx);
    const c = idx.slice(0, nCal), t = idx.slice(nCal), pick = ids => ({ X: ids.map(i => prep.pool.X[i]), Y: ids.map(i => prep.pool.Y[i]) });
    return { cal: pick(c), test: pick(t) };
  };
  // made-up tables for "Your data": section 8.3's process as (x, y), and a model's predictions next to the truth
  A.csvB = function (which) {
    if (which === 'pred') {
      const D = L.makeReg(300, 314), m = A.secModel(), out = ['measured_kW,predicted_kW'];
      D.X.forEach((x, i) => out.push((10 * D.Y[i]).toFixed(2) + ',' + (10 * m.mu(x)).toFixed(2)));
      return out.join('\n') + '\n';
    }
    const D = L.makeReg(400, 271), out = ['load_x,output_y'];
    D.X.forEach((x, i) => out.push(x.toFixed(3) + ',' + D.Y[i].toFixed(3)));
    return out.join('\n') + '\n';
  };
  // the share of a list of coverages below a level, and the guess-first buckets
  A.shareBelow = (covs, level) => (covs.length ? covs.filter(c => c < level - 1e-12).length / covs.length : NaN);
  A.bucket = sh => (sh < 0.15 ? 'none' : sh < 0.35 ? 'quarter' : sh < 0.65 ? 'half' : 'most');
  return A;
});
