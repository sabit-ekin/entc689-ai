/* Chapter 3 simulations (machine learning fundamentals).
     Widgets.c3rules     hand-written rule vs. a learned boundary on a toy spam task, with drifting mail
     Widgets.c3sort      card-sorting game: which kind of learning fits the task?
     Widgets.c3bandit    multi-armed bandit with an epsilon-greedy player
     Widgets.c3pipeline  the machine learning pipeline as a clickable diagram
     Widgets.c3split     train / validation / test split with two kinds of leakage
     Widgets.c3fit       from "too simple" to "memorizes every point" on 1-D data
   The algorithms live in plain functions (object L) with no DOM access, so they can be
   tested with node:  const L = require('./widgets-ch03.js');
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() } */
(function () {
  'use strict';

  /* =====================================================================
     Pure logic
     ===================================================================== */
  function rng(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const gaussOf = r => () => { const u = 1 - r(), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const sigmoid = z => 1 / (1 + Math.exp(-z));
  function shuffle(a, r) { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); const t = a[i]; a[i] = a[j]; a[j] = t; } return a; }

  /* ---------- c3rules: one week of mail ----------
     x = links per 100 words (0..10), y = % of words in capitals (0..60), c = 1 for spam.
     Each week the spam drifts: fewer links, more capitals (drift stops after week 4). */
  function mailWeek(week, n, seed) {
    const d = Math.min(3, week - 1), g = gaussOf(rng(seed + 7919 * week)), pts = [];
    for (let i = 0; i < n; i++) {
      const c = i % 2;
      const x = c ? 5 - 1.0 * d + 1.6 * g() : 2 + 1.3 * g();
      const y = c ? 26 + 5 * d + 9 * g() : 10 + 6 * g();
      pts.push({ x: clamp(Math.abs(x), 0.05, 9.9), y: clamp(Math.abs(y), 0.3, 59.5), c });
    }
    return pts;
  }
  // hand rule: "spam if feature > t" (feat 0 = links, 1 = capitals)
  const ruleAcc = (pts, feat, t) => pts.reduce((s, p) => s + ((((feat ? p.y : p.x) > t) ? 1 : 0) === p.c ? 1 : 0), 0) / pts.length;
  // best single threshold on one feature (what a careful rule writer could do)
  function bestThreshold(pts, feat) {
    const v = pts.map(p => (feat ? p.y : p.x)).sort((a, b) => a - b);
    let best = { t: v[0] - 1, acc: ruleAcc(pts, feat, v[0] - 1) };
    for (let i = 0; i < v.length - 1; i++) {
      const t = (v[i] + v[i + 1]) / 2, acc = ruleAcc(pts, feat, t);
      if (acc > best.acc) best = { t, acc };
    }
    return best;
  }
  // logistic regression by gradient descent on standardized features.
  // Returns the boundary a*x + b*y + c = 0 in raw units (positive side = spam).
  function learnLine(pts, iters) {
    const n = pts.length;
    let mx = 0, my = 0, sx = 0, sy = 0;
    pts.forEach(p => { mx += p.x / n; my += p.y / n; });
    pts.forEach(p => { sx += (p.x - mx) ** 2 / n; sy += (p.y - my) ** 2 / n; });
    sx = Math.sqrt(sx) || 1; sy = Math.sqrt(sy) || 1;
    const w = [0, 0, 0];
    for (let it = 0; it < (iters || 400); it++) {
      let g0 = 0, g1 = 0, g2 = 0;
      for (const p of pts) {
        const u = (p.x - mx) / sx, v = (p.y - my) / sy, q = sigmoid(w[0] * u + w[1] * v + w[2]) - p.c;
        g0 += q * u; g1 += q * v; g2 += q;
      }
      w[0] -= 0.5 * g0 / n; w[1] -= 0.5 * g1 / n; w[2] -= 0.5 * g2 / n;
    }
    return { a: w[0] / sx, b: w[1] / sy, c: w[2] - w[0] * mx / sx - w[1] * my / sy };
  }
  const lineAcc = (pts, m) => pts.reduce((s, p) => s + (((m.a * p.x + m.b * p.y + m.c > 0) ? 1 : 0) === p.c ? 1 : 0), 0) / pts.length;

  /* ---------- c3sort: the deck ----------
     a: 0 = supervised regression, 1 = supervised classification, 2 = unsupervised, 3 = reinforcement */
  const KINDS = ['Supervised: regression', 'Supervised: classification', 'Unsupervised', 'Reinforcement'];
  const DECK = [
    { t: 'Predict tomorrow\'s peak electricity demand in megawatts from the weather forecast and the calendar.', a: 0, why: 'Past days come with the true demand (labels), and the output is a number.' },
    { t: 'Decide whether an X-ray image of a weld shows a crack, using images that inspectors have already marked.', a: 1, why: 'Marked images are labels, and the output is one of two categories.' },
    { t: 'Group 50,000 customers by purchase behavior. Nobody has defined the groups in advance.', a: 2, why: 'There are no labels. The goal is to find structure (clusters) in the inputs.' },
    { t: 'Teach a robot arm to stack blocks by trial and error. It gets a score when a stack stands.', a: 3, why: 'The learner acts, and its only feedback is a reward after acting.' },
    { t: 'Estimate the remaining useful life of a bearing, in hours, from its vibration history and records of past failures.', a: 0, why: 'Past failures give the true answer, and the output is a number of hours.' },
    { t: 'Flag unusual network traffic. You have months of traffic logs but no examples marked as attacks.', a: 2, why: 'No labels: the model learns what normal looks like and flags what does not fit (anomaly detection).' },
    { t: 'Choose traffic-light timings through the day to keep the average wait low, adjusting from what happened after each change.', a: 3, why: 'A sequence of decisions, each judged by the reward (waiting time) that follows.' },
    { t: 'Sort incoming email into spam and not spam, using messages that users have marked.', a: 1, why: 'User marks are labels, and the output is a category.' },
    { t: 'Compress 300 sensor channels into 3 numbers so that an operator can plot the state of a plant.', a: 2, why: 'No target to predict: the goal is a smaller description of the inputs (dimensionality reduction).' },
    { t: 'Read a handwritten digit and say which of 0 to 9 it is, after training on images with known digits.', a: 1, why: 'Known digits are labels, and the output is one of ten classes.' },
    { t: 'Predict the sale price of a house from its size, age and location, using records of past sales.', a: 0, why: 'Past sales give the true price, and the output is a number.' },
    { t: 'Learn to play a board game by playing against itself. The only feedback is a win or a loss at the end.', a: 3, why: 'Many moves, one delayed reward: the learner must find out which moves led to the win.' },
    { t: 'Find the main topics in 10,000 maintenance reports that nobody has categorized.', a: 2, why: 'No categories are given, so the method must discover groups in the text.' },
    { t: 'Predict whether a customer will cancel a subscription next month, from the accounts of customers who stayed or left.', a: 1, why: 'Stayed or left is a label, and the output is one of two categories.' }
  ];
  const deckOrder = seed => shuffle(DECK.map((_, i) => i), rng(seed));

  /* ---------- c3bandit ---------- */
  const RATES = [0.2, 0.35, 0.5, 0.7];
  function banditNew(seed) {
    const r = rng(seed), p = shuffle(RATES.slice(), r), K = p.length;
    return { p, K, Q: new Array(K).fill(0), N: new Array(K).fill(0), t: 0, total: 0, hist: [], r, last: -1, lastR: 0, lastExplore: false, best: p.indexOf(Math.max.apply(null, p)) };
  }
  // one epsilon-greedy pull: explore with probability eps, otherwise the arm with the highest estimate (ties at random)
  function banditStep(B, eps) {
    const r = B.r;
    let a;
    const explore = r() < eps;
    if (explore) a = Math.floor(r() * B.K);
    else {
      let m = -Infinity, ties = [];
      for (let i = 0; i < B.K; i++) { if (B.Q[i] > m + 1e-12) { m = B.Q[i]; ties = [i]; } else if (Math.abs(B.Q[i] - m) <= 1e-12) ties.push(i); }
      a = ties[Math.floor(r() * ties.length)];
    }
    const reward = r() < B.p[a] ? 1 : 0;
    B.N[a]++; B.Q[a] += (reward - B.Q[a]) / B.N[a];
    B.t++; B.total += reward; B.hist.push(B.total / B.t);
    B.last = a; B.lastR = reward; B.lastExplore = explore;
    return a;
  }

  /* ---------- c3split ----------
     A "world" is one random experiment: n = 120 labeled points (two overlapping classes) in random
     order, plus fresh points that stand for future data. The model is k-nearest neighbors; k is the
     setting to be chosen. For speed every query keeps the dataset indices sorted by distance once,
     so any split can be evaluated by scanning that list for training points. */
  const KS = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25];
  const SPLIT_N = 120;
  function splitWorld(seed, dup) {
    const r = rng(seed), g = gaussOf(r), n = SPLIT_N, nU = dup ? 84 : n;
    const pt = () => { const c = r() < 0.5 ? 1 : 0; return { x: (c ? 0.8 : -0.8) + g(), y: (c ? 0.5 : -0.5) + g(), c }; };
    let data = [];
    for (let i = 0; i < nU; i++) { const p = pt(); p.g = i; data.push(p); }
    for (let i = nU; i < n; i++) { const o = data[Math.floor(r() * nU)]; data.push({ x: o.x, y: o.y, c: o.c, g: o.g, copy: true }); }
    data = shuffle(data, r);
    const fresh = []; for (let i = 0; i < 100; i++) fresh.push(pt());
    const order = [];
    // sort packed keys (distance, index) with the native numeric sort: much faster than a comparator
    const sortFor = (q, self) => {
      const m = self < 0 ? n : n - 1, key = new Float64Array(m);
      for (let i = 0, j = 0; i < n; i++) {
        if (i === self) continue;
        const p = data[i];
        key[j++] = Math.floor(((p.x - q.x) ** 2 + (p.y - q.y) ** 2) * 1e6) * 128 + i;
      }
      key.sort();
      const idx = new Uint8Array(m);
      for (let j = 0; j < m; j++) idx[j] = key[j] % 128;
      return idx;
    };
    data.forEach((p, i) => order.push(sortFor(p, i)));
    fresh.forEach(p => order.push(sortFor(p, -1)));
    return { n, data, fresh, order, dup: !!dup };
  }
  function splitCounts(fTrain, fVal) {
    const nTr = Math.round(SPLIT_N * fTrain), nVa = Math.round(SPLIT_N * fVal);
    return { nTr, nVa, nTe: SPLIT_N - nTr - nVa };
  }
  // mode: 'none' and 'dup' choose k on the validation set; 'tune' chooses k on the test set.
  function splitEvalOne(Wd, nTr, nVa, mode) {
    const n = Wd.n, nk = KS.length, nTe = n - nTr - nVa;
    const va = new Array(nk).fill(0), te = new Array(nk).fill(0), fr = new Array(nk).fill(0);
    const tally = (q, label, bucket) => {
      const ord = Wd.order[q];
      let seen = 0, ones = 0, ki = 0;
      for (let j = 0; j < ord.length && ki < nk; j++) {
        const i = ord[j];
        if (i >= nTr) continue;                       // only training points vote
        seen++; ones += Wd.data[i].c;
        if (seen === KS[ki]) { if ((ones * 2 > seen ? 1 : 0) === label) bucket[ki]++; ki++; }
      }
    };
    for (let q = nTr; q < nTr + nVa; q++) tally(q, Wd.data[q].c, va);
    for (let q = nTr + nVa; q < n; q++) tally(q, Wd.data[q].c, te);
    for (let f = 0; f < Wd.fresh.length; f++) tally(n + f, Wd.fresh[f].c, fr);
    const pick = mode === 'tune' ? te : va;
    let kc = 0;
    for (let ki = 1; ki < nk; ki++) if (pick[ki] > pick[kc]) kc = ki;   // ties go to the smaller k
    let twins = 0;
    if (Wd.dup) {
      const inTrain = new Set();
      for (let i = 0; i < nTr; i++) inTrain.add(Wd.data[i].g);
      for (let q = nTr + nVa; q < n; q++) if (inTrain.has(Wd.data[q].g)) twins++;
    }
    return { reported: te[kc] / nTe, truth: fr[kc] / Wd.fresh.length, k: KS[kc], twins };
  }
  function splitEval(worlds, fTrain, fVal, mode) {
    const c = splitCounts(fTrain, fVal);
    let rep = 0, tru = 0, k = 0, tw = 0, sq = 0, dq = 0;
    const R = worlds.map(w => splitEvalOne(w, c.nTr, c.nVa, mode));
    R.forEach(o => { rep += o.reported; tru += o.truth; k += o.k; tw += o.twins; });
    const m = R.length; rep /= m; tru /= m;
    R.forEach(o => { sq += (o.reported - rep) ** 2; dq += (o.reported - o.truth - (rep - tru)) ** 2; });
    // sd: spread of one reported score; se: standard error of the average gap (reported - true)
    return { reported: rep, truth: tru, sd: Math.sqrt(sq / m), se: Math.sqrt(dq / m / m), k: k / m, twins: tw / m, first: R[0], counts: c };
  }

  /* ---------- c3fit ---------- */
  const FITS = [
    { name: 'Constant (the average)', deg: 0 }, { name: 'Straight line', deg: 1 }, { name: 'Cubic', deg: 3 },
    { name: 'Degree 5', deg: 5 }, { name: 'Degree 8', deg: 8 }, { name: 'Degree 11', deg: 11 }
  ];
  const fTrue = x => Math.sin(1.5 * Math.PI * x) + 0.6 * x;
  const FIT_SD = 0.25;
  // n training points, one in each of n equal slices of [0, 1]
  function fitTrain(seed, n) {
    const r = rng(seed), g = gaussOf(r);
    return Array.from({ length: n }, (_, i) => { const x = (i + 0.15 + 0.7 * r()) / n; return [x, fTrue(x) + FIT_SD * g()]; });
  }
  function fitHeld(seed, n) {
    const r = rng(seed + 5003), g = gaussOf(r);
    return Array.from({ length: n }, () => { const x = 0.02 + 0.96 * r(); return [x, fTrue(x) + FIT_SD * g()]; });
  }
  function chebRow(x, deg) {
    const t = 2 * x - 1, T = [1];
    if (deg >= 1) T.push(t);
    for (let k = 2; k <= deg; k++) T.push(2 * t * T[k - 1] - T[k - 2]);
    return T;
  }
  // least squares in the Chebyshev basis by modified Gram-Schmidt QR (two passes for accuracy)
  function chebFit(pts, deg) {
    const m = pts.length, n = deg + 1, A = pts.map(p => chebRow(p[0], deg));
    const Q = [], R = Array.from({ length: n }, () => new Array(n).fill(0));
    for (let j = 0; j < n; j++) {
      const v = A.map(row => row[j]);
      for (let pass = 0; pass < 2; pass++) {
        for (let i = 0; i < j; i++) {
          let d = 0; for (let k = 0; k < m; k++) d += Q[i][k] * v[k];
          R[i][j] += d; for (let k = 0; k < m; k++) v[k] -= d * Q[i][k];
        }
      }
      let nr = 0; for (let k = 0; k < m; k++) nr += v[k] * v[k];
      nr = Math.sqrt(nr); R[j][j] = nr;
      Q.push(v.map(z => (nr > 1e-13 ? z / nr : 0)));
    }
    const c = new Array(n).fill(0);
    for (let j = n - 1; j >= 0; j--) {
      let s = 0; for (let k = 0; k < m; k++) s += Q[j][k] * pts[k][1];
      for (let i = j + 1; i < n; i++) s -= R[j][i] * c[i];
      c[j] = R[j][j] > 1e-13 ? s / R[j][j] : 0;
    }
    return c;
  }
  function chebEval(c, x) { const T = chebRow(x, c.length - 1); let s = 0; for (let k = 0; k < c.length; k++) s += c[k] * T[k]; return s; }
  const fitMse = (c, pts) => pts.reduce((s, p) => s + (chebEval(c, p[0]) - p[1]) ** 2, 0) / pts.length;
  function fitAll(train, held) {
    return FITS.map(f => { const c = chebFit(train, f.deg); return { c, tr: fitMse(c, train), te: fitMse(c, held) }; });
  }

  const L = { rng, gaussOf, shuffle, mailWeek, ruleAcc, bestThreshold, learnLine, lineAcc, KINDS, DECK, deckOrder, RATES, banditNew, banditStep,
    KS, SPLIT_N, splitWorld, splitCounts, splitEvalOne, splitEval, FITS, fTrue, FIT_SD, fitTrain, fitHeld, chebFit, chebEval, fitMse, fitAll };
  if (typeof module !== 'undefined' && module.exports) module.exports = L;
  if (typeof window === 'undefined') return;

  /* =====================================================================
     DOM
     ===================================================================== */
  const W = (window.Widgets = window.Widgets || {});
  const G = window.GD;
  let uid = 0;
  const h = html => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstChild; };
  const motion = () => !G.reducedMotion();
  const inking = () => !!(window.Ink && window.Ink.tool);
  const C = () => ({
    ink: G.css('--ink'), ink2: G.css('--ink-2'), line: G.css('--line'), sunk: G.css('--sunk'), surface: G.css('--surface'),
    a: G.css('--maroon-ink'), b: G.css('--ink-blue'), good: G.css('--good'), warn: G.css('--warn'), font: G.css('--ui') || 'sans-serif'
  });
  const rgba = (c, al) => { const v = G.rgb(c); return `rgba(${v[0] | 0},${v[1] | 0},${v[2] | 0},${al})`; };
  const pct = v => (isFinite(v) ? (100 * v).toFixed(1) + '%' : '–');
  // canvases are kept shorter in slide mode so that heading + prompt + widget fit one 16:9 slide
  const cap = (notes, slides) => (document.documentElement.classList.contains('slides') ? slides : notes);
  // Size a canvas with GD.fit, keeping it at most capEm em tall. Returns null while hidden.
  function fit(cv, ratio, capEm) {
    if (!cv.offsetParent) return null;
    const w = cv.clientWidth;
    if (!w) return null;
    const fs = parseFloat(getComputedStyle(cv).fontSize) || 16;
    const A = G.fit(cv, Math.max(ratio, w / (fs * (capEm || 19))));
    A.ctx.clearRect(0, 0, A.w, A.h);
    A.fs = fs;
    return A;
  }
  const font = (A, c, k, wt) => `${wt || 600} ${Math.max(9, Math.round(A.fs * k))}px ${c.font}`;
  function dot(ctx, x, y, r, fill, stroke, lw) {
    ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI);
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.lineWidth = lw || 1.5; ctx.strokeStyle = stroke; ctx.stroke(); }
  }

  const STYLE = `
.c3 .bench-h b { flex: 0 1 auto; min-width: 0; }
.c3-hint { flex: 1 1 18em; font: 400 .78em/1.4 var(--ui); color: var(--ink-2); }
.c3 canvas { outline: 1px solid var(--line); outline-offset: -1px; background: var(--surface); }
.c3 canvas.c3-drag { touch-action: none; cursor: grab; }
.c3-select { font: 600 1em var(--ui); width: 100%; padding: .4em .5em; border-radius: 6px; border: 1px solid var(--line); background: var(--surface); color: var(--ink); }
.c3-rule { font: 600 .78em/1.55 var(--mono); color: var(--ink-2); border-top: 1px solid var(--line); padding-top: .45em; overflow-x: auto; white-space: nowrap; }
.c3-rule b { color: var(--maroon-ink); } .c3-rule i { font-style: normal; color: var(--ink-blue); font-weight: 700; }
.c3-note { font: 400 .8em/1.45 var(--ui); color: var(--ink-2); min-height: 2.9em; }
.c3-note b { color: var(--ink); }
html.slides .c3-hint, html.slides .c3-x { display: none; }
html.slides .c3-note { min-height: 0; }
html.slides .c3-detail p { font-size: .8em !important; }
.c3-sub { margin-top: .5em; }
.c3-key { font: 700 .95em var(--ui); text-transform: none; letter-spacing: 0; color: var(--k); margin-left: .7em; white-space: nowrap; display: inline-block; }
.c3-key::before { content: ""; display: inline-block; width: .6em; height: .6em; margin-right: .3em; border-radius: 50%; background: var(--k); }
.c3-key.c3-ring::before { background: none; box-shadow: inset 0 0 0 .14em var(--k); }
.c3-key.c3-bar::before { width: 1em; height: .2em; border-radius: 1px; vertical-align: middle; }
.c3-cardbox { display: grid; gap: .6em; align-content: start; }
.c3-card { font: 400 1.12em/1.5 var(--read); background: var(--sunk); border-left: 4px solid var(--maroon); border-radius: 6px; padding: .9em 1em; min-height: 6.2em; }
.c3-fb { font: 600 .88em/1.45 var(--ui); min-height: 3em; }
.c3-fb.ok b { color: var(--good); } .c3-fb.no b { color: var(--warn); }
.c3-choices { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .4em; }
.c3-choices .btn { white-space: normal; line-height: 1.25; text-align: center; padding: .7em .5em; }
.c3-choices .btn.right { border-color: var(--good); background: color-mix(in srgb, var(--good) 14%, var(--surface)); }
.c3-choices .btn.wrong { border-color: var(--warn); background: var(--warn-soft); }
.c3-dots { width: 100%; height: 1.1em; display: block; }
.c3-pipe svg { width: 100%; height: auto; display: block; max-height: 19em; }
.c3-pipe .st { cursor: pointer; outline: none; }
.c3-pipe .st rect { fill: var(--surface); stroke: var(--gray); stroke-width: 1.4; }
.c3-pipe .st text { fill: var(--ink); font: 600 16px var(--ui); pointer-events: none; }
.c3-pipe .st .num { fill: var(--maroon-ink); font: 700 14px var(--mono); }
.c3-pipe .st:hover rect, .c3-pipe .st:focus-visible rect { stroke: var(--maroon-ink); stroke-width: 2.4; }
.c3-pipe .st.on rect { fill: var(--maroon-soft); stroke: var(--maroon-ink); stroke-width: 2.6; }
.c3-pipe .arr { stroke: var(--ink-2); stroke-width: 1.6; fill: none; }
.c3-pipe .arrh { fill: var(--ink-2); }
.c3-pipe .loop { stroke-dasharray: 5 4; }
.c3-pipe .cap { fill: var(--ink-2); font: 600 13.5px var(--ui); }
.c3-pipe .bench-b { grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr); }
@container (max-width: 680px) { .c3-pipe .bench-b { grid-template-columns: minmax(0, 1fr); } }
.c3-detail h4 { font: 600 1.05em var(--head); text-transform: uppercase; letter-spacing: .04em; margin: 0 0 .1em; color: var(--maroon-ink); }
.c3-detail p { font: 400 .86em/1.45 var(--ui) !important; margin: 0 0 .5em !important; color: var(--ink); }
.c3-detail p b { display: block; font: 700 .78em var(--ui); letter-spacing: .08em; text-transform: uppercase; color: var(--ink-2); }
.c3-detail p.mis b { color: var(--warn); }
table.c3-tbl { border-collapse: collapse; margin: .3em 0 1em; font: 400 .9em/1.4 var(--ui); background: var(--surface); max-width: 100%; }
table.c3-tbl th, table.c3-tbl td { border: 1px solid var(--line); padding: .32em .7em; text-align: left; vertical-align: top; }
table.c3-tbl th { background: var(--sunk); font-weight: 700; }
table.c3-tbl td.n, table.c3-tbl th.n { text-align: right; font-variant-numeric: tabular-nums; }
table.c3-tbl .y { background: var(--maroon-soft); }
.c3-tw { overflow-x: auto; }
html.slides table.c3-tbl { font-size: 1.05em; }
`;
  if (!document.getElementById('c3-css')) { const s = document.createElement('style'); s.id = 'c3-css'; s.textContent = STYLE; document.head.appendChild(s); }

  /* =====================================================================
     c3rules
     ===================================================================== */
  W.c3rules = function (el) {
    const id = 'c3r' + (++uid), SEED = 31, XR = [0, 10], YR = [0, 60];
    el.classList.add('c3');
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'Rules vs. learning'}</b><span class="c3-hint">Drag on the plot to move your rule (dashed). Then press Learn from data, and see what next week's mail does to both.</span></div>
      <div class="bench-b">
        <div><div class="mini">60 labeled messages<span class="c3-key" style="--k:var(--maroon-ink)">spam</span><span class="c3-key c3-ring" style="--k:var(--ink-blue)">not spam</span></div>
          <canvas class="c3-drag" aria-label="Messages plotted by links per 100 words and percent of words in capitals, with your threshold rule and the learned boundary"></canvas></div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="${id}f">Your rule looks at</label></div>
            <select id="${id}f" class="c3-select"><option value="0">links per 100 words</option><option value="1">% of words in capitals</option></select></div>
          <div class="btns"><button class="btn primary" type="button" data-a="learn">Learn from data</button><button class="btn" type="button" data-a="week">Next week's mail</button><button class="btn" type="button" data-a="reset">Reset</button></div>
          <div class="metrics"><div><span>Your rule</span><b class="m0">–</b></div><div><span>Learned</span><b class="m1">–</b></div><div><span>Week</span><b class="m2">1</b></div></div>
          <div class="c3-rule" aria-live="polite"></div>
          <div class="c3-note" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), cv = $('canvas'), sel = $('#' + id + 'f');
    const S = { week: 1, feat: 0, thr: [6.5, 42], model: null, modelWeek: 0, pts: [], hidden: [], note: '' };
    const load = () => { S.pts = L.mailWeek(S.week, 60, SEED); S.hidden = L.mailWeek(S.week, 500, SEED + 500); };
    const START = 'Scores are measured on 500 further messages from the same week that neither you nor the learner has seen.';
    let geo = null;
    function draw() {
      const accR = L.ruleAcc(S.hidden, S.feat, S.thr[S.feat]);
      $('.m0').textContent = pct(accR);
      $('.m1').textContent = S.model ? pct(L.lineAcc(S.hidden, S.model)) : '–';
      $('.m2').textContent = S.week;
      const nm = S.feat ? 'capitals' : 'links';
      let rule = `<i>yours:</i> spam if ${nm} &gt; <b>${S.thr[S.feat].toFixed(1)}</b>`;
      if (S.model) rule += `<br><i>learned (week ${S.modelWeek}):</i> spam if <b>${S.model.a.toFixed(2)}</b>·links + <b>${S.model.b.toFixed(3)}</b>·capitals ${S.model.c < 0 ? '−' : '+'} <b>${Math.abs(S.model.c).toFixed(2)}</b> &gt; 0`;
      $('.c3-rule').innerHTML = rule;
      $('.c3-note').innerHTML = S.note || START;
      const A = fit(cv, 1.3, cap(19, 16));
      if (!A) return;
      const c = C(), ctx = A.ctx, pl = A.fs * 2.1, pb = A.fs * 1.9, pt = A.fs * 0.5, pr = A.fs * 0.6;
      const X = v => pl + (v - XR[0]) / (XR[1] - XR[0]) * (A.w - pl - pr), Y = v => A.h - pb - (v - YR[0]) / (YR[1] - YR[0]) * (A.h - pt - pb);
      geo = { X, Y, pl, pb, pt, pr, w: A.w, h: A.h };
      ctx.font = font(A, c, 0.62); ctx.fillStyle = c.ink2; ctx.strokeStyle = rgba(c.ink2, 0.22); ctx.lineWidth = 1;
      ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      for (let v = 0; v <= 10; v += 2) { const x = Math.round(X(v)) + 0.5; ctx.beginPath(); ctx.moveTo(x, pt); ctx.lineTo(x, A.h - pb); ctx.stroke(); ctx.fillText(String(v), x, A.h - pb + 3); }
      ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      for (let v = 0; v <= 60; v += 20) { const y = Math.round(Y(v)) + 0.5; ctx.beginPath(); ctx.moveTo(pl, y); ctx.lineTo(A.w - pr, y); ctx.stroke(); ctx.fillText(String(v), pl - 4, y); }
      ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic';
      ctx.fillText('links per 100 words', (pl + A.w - pr) / 2, A.h - 4);
      ctx.save(); ctx.translate(A.fs * 0.75, (pt + A.h - pb) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText('% words in capitals', 0, 0); ctx.restore();
      ctx.save(); ctx.beginPath(); ctx.rect(pl, pt, A.w - pl - pr, A.h - pt - pb); ctx.clip();
      // the side your rule calls spam
      ctx.fillStyle = rgba(c.b, 0.08);
      if (S.feat === 0) ctx.fillRect(X(S.thr[0]), pt, A.w, A.h); else ctx.fillRect(pl, pt, A.w, Y(S.thr[1]) - pt);
      const r = Math.max(3.2, A.fs * 0.26);
      S.pts.forEach(p => { if (p.c) dot(ctx, X(p.x), Y(p.y), r, c.a, c.surface, 1); else dot(ctx, X(p.x), Y(p.y), r, c.surface, c.b, 1.8); });
      if (S.model) {
        const m = S.model, y0 = -(m.a * XR[0] + m.c) / m.b, y1 = -(m.a * XR[1] + m.c) / m.b;
        ctx.strokeStyle = c.a; ctx.lineWidth = 2.6; ctx.beginPath();
        if (Math.abs(m.b) > 1e-9) { ctx.moveTo(X(XR[0]), Y(y0)); ctx.lineTo(X(XR[1]), Y(y1)); } else { ctx.moveTo(X(-m.c / m.a), Y(YR[0])); ctx.lineTo(X(-m.c / m.a), Y(YR[1])); }
        ctx.stroke();
      }
      ctx.strokeStyle = c.b; ctx.lineWidth = 2.4; ctx.setLineDash([7, 5]); ctx.beginPath();
      if (S.feat === 0) { ctx.moveTo(X(S.thr[0]), pt); ctx.lineTo(X(S.thr[0]), A.h - pb); } else { ctx.moveTo(pl, Y(S.thr[1])); ctx.lineTo(A.w - pr, Y(S.thr[1])); }
      ctx.stroke(); ctx.setLineDash([]);
      ctx.restore();
      ctx.font = font(A, c, 0.66, 700); ctx.fillStyle = c.b; ctx.textAlign = 'left'; ctx.textBaseline = 'top';
      if (S.feat === 0) ctx.fillText('your rule: spam →', Math.min(X(S.thr[0]) + 5, A.w - pr - A.fs * 7.5), pt + 3);
      else ctx.fillText('your rule: spam ↑', pl + 5, Math.max(pt + 3, Y(S.thr[1]) - A.fs * 0.95));
      ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
    }
    let dragging = false;
    const setFrom = e => {
      if (!geo) return;
      const r = cv.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
      if (S.feat === 0) S.thr[0] = clamp(XR[0] + (px - geo.pl) / (geo.w - geo.pl - geo.pr) * (XR[1] - XR[0]), 0, 10);
      else S.thr[1] = clamp(YR[0] + (geo.h - geo.pb - py) / (geo.h - geo.pt - geo.pb) * (YR[1] - YR[0]), 0, 60);
      draw();
    };
    cv.addEventListener('pointerdown', e => { if (e.button > 0 || inking()) return; dragging = true; try { cv.setPointerCapture(e.pointerId); } catch (_) { /* ignore */ } setFrom(e); e.preventDefault(); });
    cv.addEventListener('pointermove', e => { if (dragging) setFrom(e); });
    const end = () => { dragging = false; };
    cv.addEventListener('pointerup', end); cv.addEventListener('pointercancel', end);
    sel.addEventListener('change', () => { S.feat = +sel.value; draw(); });
    $('[data-a=learn]').onclick = () => {
      S.model = L.learnLine(S.pts, 400); S.modelWeek = S.week;
      S.note = `The learner fitted a line to the 60 labeled messages of <b>week ${S.week}</b>. It uses both measurements at once.`;
      draw();
    };
    $('[data-a=week]').onclick = () => {
      S.week++; load();
      S.note = S.week <= 4 ? `<b>Week ${S.week}.</b> Spammers have changed: fewer links, more capitals. Neither rule has been updated yet. Drag yours, or press Learn from data.`
        : `<b>Week ${S.week}.</b> New mail, same kind of spam as last week.`;
      draw();
    };
    $('[data-a=reset]').onclick = () => { S.week = 1; S.feat = 0; sel.value = '0'; S.thr = [6.5, 42]; S.model = null; S.note = ''; load(); draw(); };
    load(); draw();
    return { redraw: draw, onSlide: draw };
  };

  /* =====================================================================
     c3sort
     ===================================================================== */
  W.c3sort = function (el) {
    el.classList.add('c3');
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'Which kind of learning?'}</b><span class="c3-hint">Read the task, then choose the kind of learning that fits. Ask: what feedback does the learner get?</span></div>
      <div class="bench-b">
        <div class="c3-cardbox">
          <div class="mini">Task <span class="k">1</span> of ${L.DECK.length}</div>
          <div class="c3-card" aria-live="polite"></div>
          <div class="c3-fb" aria-live="polite"></div>
          <svg class="c3-dots" viewBox="0 0 ${L.DECK.length * 16} 14" preserveAspectRatio="xMinYMid meet" role="img" aria-label="Progress through the deck"></svg>
        </div>
        <div class="panel">
          <div class="c3-choices">${L.KINDS.map((k, i) => `<button class="btn" type="button" data-k="${i}">${k}</button>`).join('')}</div>
          <div class="btns"><button class="btn primary" type="button" data-a="next" disabled>Next task</button><button class="btn" type="button" data-a="again">Shuffle and restart</button></div>
          <div class="metrics"><div><span>Correct</span><b class="m0">0</b></div><div><span>Answered</span><b class="m1">0</b></div><div><span>Left</span><b class="m2">${L.DECK.length}</b></div></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), btns = [...el.querySelectorAll('.c3-choices .btn')];
    const S = { seed: 4, order: [], i: 0, res: [], done: false };
    function render() {
      const n = L.DECK.length, fin = S.i >= n, card = fin ? null : L.DECK[S.order[S.i]];
      $('.k').textContent = Math.min(S.i + 1, n);
      const right = S.res.filter(Boolean).length;
      $('.c3-card').textContent = fin ? `Deck finished: ${right} of ${n} correct. Press Shuffle and restart to play again.` : card.t;
      $('.m0').textContent = right; $('.m1').textContent = S.res.length; $('.m2').textContent = n - S.res.length;
      $('.c3-dots').innerHTML = S.order.map((_, j) => {
        const st = j < S.res.length ? (S.res[j] ? 'var(--good)' : 'var(--warn)') : 'none';
        return `<circle cx="${8 + 16 * j}" cy="7" r="${j === S.i && !fin ? 5.5 : 4.5}" style="fill:${st};stroke:${j < S.res.length ? st : 'var(--gray)'};stroke-width:1.5"/>`;
      }).join('');
      btns.forEach(b => { b.disabled = fin || S.done; if (!S.done) b.classList.remove('right', 'wrong'); });
      $('[data-a=next]').disabled = !S.done || fin;
      $('[data-a=next]').textContent = S.i >= n - 1 ? 'Finish' : 'Next task';
      if (!S.done) { $('.c3-fb').className = 'c3-fb'; $('.c3-fb').textContent = ''; }
    }
    btns.forEach(b => b.addEventListener('click', () => {
      if (S.done || S.i >= L.DECK.length) return;
      const card = L.DECK[S.order[S.i]], k = +b.dataset.k, ok = k === card.a;
      S.res.push(ok); S.done = true;
      btns.forEach(x => { if (+x.dataset.k === card.a) x.classList.add('right'); else if (x === b) x.classList.add('wrong'); });
      const fb = $('.c3-fb');
      fb.className = 'c3-fb ' + (ok ? 'ok' : 'no');
      fb.innerHTML = `<b>${ok ? 'Correct.' : 'Not quite: ' + L.KINDS[card.a].toLowerCase() + '.'}</b> ${card.why}`;
      render();
    }));
    $('[data-a=next]').onclick = () => { S.i++; S.done = false; render(); };
    $('[data-a=again]').onclick = () => { S.seed++; start(); };
    function start() { S.order = L.deckOrder(S.seed); S.i = 0; S.res = []; S.done = false; render(); }
    start();
    return { redraw() {} };
  };

  /* =====================================================================
     c3bandit
     ===================================================================== */
  W.c3bandit = function (el) {
    const id = 'c3b' + (++uid), MAXT = 1000, NAMES = ['A', 'B', 'C', 'D'];
    el.classList.add('c3');
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'Multi-armed bandit'}</b><span class="c3-hint">Four slot machines pay 1 coin with unknown probabilities. With probability ε the player tries a random machine; otherwise it pulls the one with the best estimate so far.</span></div>
      <div class="bench-b">
        <div><div class="mini">Estimated payout rate of each machine<span class="c3-key c3-bar" style="--k:var(--ink)">true rate</span></div>
          <canvas class="arms" aria-label="Bar chart of the estimated payout rate and number of pulls for each of four slot machines"></canvas>
          <div class="mini c3-sub">Average reward per pull</div><canvas class="avg" aria-label="Average reward per pull over time"></canvas></div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="${id}e">Exploration rate ε</label><output></output></div><input id="${id}e" type="range" min="0" max="1" step="0.05" value="0.1"></div>
          <div class="btns"><button class="btn primary" type="button" data-a="play">Play</button><button class="btn" type="button" data-a="step">Pull once</button><button class="btn" type="button" data-a="run">+100</button><button class="btn" type="button" data-a="reset">Reset</button><button class="btn" type="button" data-a="new">New machines</button></div>
          <label class="chk"><input type="checkbox" id="${id}t"> Show the true payout rates</label>
          <div class="metrics"><div><span>Pulls</span><b class="m0">0</b></div><div><span>Avg reward</span><b class="m1">–</b></div><div><span>Best arm</span><b class="m2">–</b></div></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), eps = $('#' + id + 'e'), show = $('#' + id + 't'), out = el.querySelector('.ctl output');
    const S = { seed: 3, run: 0, B: null, timer: 0 };
    const fresh = () => { S.B = L.banditNew(S.seed); for (let i = 0; i < S.run; i++) S.B.r(); };
    function draw() {
      const B = S.B, e = +eps.value;
      out.textContent = e.toFixed(2) + (e === 0 ? ' (never explore)' : e === 1 ? ' (always explore)' : '');
      $('.m0').textContent = B.t;
      $('.m1').textContent = B.t ? (B.total / B.t).toFixed(3) : '–';
      $('.m2').textContent = show.checked && B.t ? Math.round(100 * B.N[B.best] / B.t) + '% of pulls' : (show.checked ? NAMES[B.best] : 'hidden');
      const A = fit($('.arms'), 1.45, cap(14, 10.5));
      if (A) {
        const c = C(), ctx = A.ctx, pl = A.fs * 2, pb = A.fs * 2.7, pt = A.fs * 1.5, pr = A.fs * 0.5;
        const Y = v => A.h - pb - v * (A.h - pt - pb), bw = (A.w - pl - pr) / B.K;
        ctx.font = font(A, c, 0.62); ctx.fillStyle = c.ink2; ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; ctx.lineWidth = 1;
        [0, 0.25, 0.5, 0.75, 1].forEach(v => { const y = Math.round(Y(v)) + 0.5; ctx.strokeStyle = rgba(c.ink2, 0.22); ctx.beginPath(); ctx.moveTo(pl, y); ctx.lineTo(A.w - pr, y); ctx.stroke(); ctx.fillText(v.toFixed(2), pl - 4, y); });
        for (let i = 0; i < B.K; i++) {
          const x0 = pl + i * bw + bw * 0.18, w = bw * 0.64, isLast = i === B.last;
          ctx.fillStyle = rgba(c.a, isLast ? 0.95 : 0.6);
          if (B.N[i]) ctx.fillRect(x0, Y(B.Q[i]), w, Y(0) - Y(B.Q[i]));
          ctx.strokeStyle = isLast ? c.ink : rgba(c.ink2, 0.5); ctx.lineWidth = isLast ? 2 : 1;
          ctx.strokeRect(x0 + 0.5, Y(1) + 0.5, w, Y(0) - Y(1));
          if (show.checked) { ctx.strokeStyle = c.ink; ctx.lineWidth = 2.4; ctx.setLineDash([5, 3]); ctx.beginPath(); ctx.moveTo(x0 - bw * 0.1, Y(B.p[i])); ctx.lineTo(x0 + w + bw * 0.1, Y(B.p[i])); ctx.stroke(); ctx.setLineDash([]); }
          ctx.textAlign = 'center'; ctx.textBaseline = 'top'; ctx.fillStyle = c.ink; ctx.font = font(A, c, 0.74, 700);
          ctx.fillText('Machine ' + NAMES[i], x0 + w / 2, A.h - pb + 4);
          ctx.fillStyle = c.ink2; ctx.font = font(A, c, 0.64);
          ctx.fillText(B.N[i] + (B.N[i] === 1 ? ' pull' : ' pulls'), x0 + w / 2, A.h - pb + 4 + A.fs * 0.95);
          ctx.textBaseline = 'bottom'; ctx.fillStyle = c.a; ctx.font = font(A, c, 0.7, 700);
          ctx.fillText(B.N[i] ? B.Q[i].toFixed(2) : '?', x0 + w / 2, Math.min(Y(B.N[i] ? B.Q[i] : 0) - 3, A.h - pb - 3));
          if (isLast) { ctx.fillStyle = B.lastR ? c.good : c.ink2; ctx.font = font(A, c, 0.66, 700); ctx.textBaseline = 'top'; ctx.fillText((B.lastExplore ? 'explored: ' : 'exploited: ') + (B.lastR ? '+1' : '0'), clamp(x0 + w / 2, pl + A.fs * 3, A.w - pr - A.fs * 3), 3); }
        }
        ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
      }
      const D = fit($('.avg'), 4, cap(6.5, 5.5));
      if (D) {
        const c = C(), ctx = D.ctx, pl = D.fs * 2, pb = D.fs * 1.2, pt = D.fs * 0.4, pr = D.fs * 0.5;
        const n = Math.max(100, B.t), X = i => pl + i / n * (D.w - pl - pr), Y = v => D.h - pb - v * (D.h - pt - pb);
        ctx.font = font(D, c, 0.58); ctx.fillStyle = c.ink2; ctx.lineWidth = 1; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
        [0, 0.5, 1].forEach(v => { const y = Math.round(Y(v)) + 0.5; ctx.strokeStyle = rgba(c.ink2, 0.22); ctx.beginPath(); ctx.moveTo(pl, y); ctx.lineTo(D.w - pr, y); ctx.stroke(); ctx.fillText(v.toFixed(1), pl - 4, y); });
        ctx.textBaseline = 'alphabetic'; ctx.fillText(n + ' pulls', D.w - pr, D.h - 2);
        if (show.checked) { const y = Y(B.p[B.best]); ctx.strokeStyle = c.ink; ctx.setLineDash([5, 3]); ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(pl, y); ctx.lineTo(D.w - pr, y); ctx.stroke(); ctx.setLineDash([]); }
        if (B.t) { ctx.strokeStyle = c.a; ctx.lineWidth = 2; ctx.beginPath(); B.hist.forEach((v, i) => (i ? ctx.lineTo(X(i + 1), Y(v)) : ctx.moveTo(X(1), Y(v)))); ctx.stroke(); }
        ctx.textAlign = 'left';
      }
    }
    const stop = () => { clearInterval(S.timer); S.timer = 0; $('[data-a=play]').textContent = 'Play'; };
    const pull = k => { for (let i = 0; i < k && S.B.t < MAXT; i++) L.banditStep(S.B, +eps.value); };
    function play() {
      if (S.timer) return stop();
      if (S.B.t >= MAXT) return;
      if (!motion()) { pull(200); return draw(); }
      $('[data-a=play]').textContent = 'Pause';
      S.timer = setInterval(() => { pull(S.B.t < 40 ? 1 : 4); draw(); if (S.B.t >= MAXT || !el.offsetParent) stop(); }, 70);
    }
    eps.addEventListener('input', draw);
    show.addEventListener('change', draw);
    $('[data-a=play]').onclick = play;
    $('[data-a=step]').onclick = () => { stop(); pull(1); draw(); };
    $('[data-a=run]').onclick = () => { stop(); pull(100); draw(); };
    $('[data-a=reset]').onclick = () => { stop(); S.run++; fresh(); draw(); };
    $('[data-a=new]').onclick = () => { stop(); S.seed++; S.run = 0; fresh(); draw(); };
    fresh(); draw();
    return { redraw: draw, onSlide: draw, destroy: stop };
  };

  /* =====================================================================
     c3pipeline
     ===================================================================== */
  const STAGES = [
    { n: 'Formulate', l2: 'the problem', t: 'Formulate the problem', d: 'Turn the real goal into a learning task: what is one example, what are the inputs x, what is the output y, and which number will measure success.', m: 'Predicting something that is easy to measure but is not what the decision needs.', s: 'The model scores well and nobody can use its output.' },
    { n: 'Collect', l2: 'data', t: 'Collect data', d: 'Gather examples from sensors, logs, databases or people, with labels if the task needs them. The examples should look like the cases the model will meet later.', m: 'Sampling bias: the data come from one machine, one season or one group of users.', s: 'Good results in the lab, poor results on other machines or next month.' },
    { n: 'Clean and', l2: 'preprocess', t: 'Clean and preprocess', d: 'Fix units and typing errors, handle missing values and outliers, remove duplicates, split into training, validation and test sets, then scale.', m: 'Computing fill-in values or scaling statistics on all the data before splitting.', s: 'Test scores that are better than anything seen after deployment (data leakage).' },
    { n: 'Engineer', l2: 'features', t: 'Engineer features', d: 'Turn raw records into columns a model can use: encode categories, combine or transform measurements, summarize signals.', m: 'Including a column that is only known after the outcome, such as a repair code when predicting failure.', s: 'Accuracy that is too good to be true, and one feature that dominates.' },
    { n: 'Choose', l2: 'a model', t: 'Choose a model', d: 'Start with a trivial baseline, then a simple model, then more flexible ones only if they earn their place.', m: 'Starting with the most complex model and no baseline to compare with.', s: 'You cannot tell whether 85% is good, and errors are hard to diagnose.' },
    { n: 'Train', l2: '', t: 'Train', d: 'Fit the parameters by minimizing a loss on the training set. Settings that are not fitted, such as model size, are compared on the validation set.', m: 'Training until the training loss is as low as possible and looking at nothing else.', s: 'Training error keeps falling while validation error rises (overfitting).' },
    { n: 'Evaluate', l2: '', t: 'Evaluate', d: 'Measure the final model once on the test set, with a metric that matches the cost of mistakes, and compare with the baseline.', m: 'Trying many variants and reporting the best test score among them.', s: 'A reported score that later results do not reproduce.' },
    { n: 'Deploy and', l2: 'monitor', t: 'Deploy and monitor', d: 'Put the model where decisions are made, log its inputs and outputs, and track its error on new labeled cases.', m: 'Treating deployment as the end of the project.', s: 'Accuracy decays quietly as the world drifts away from the training data.' }
  ];
  W.c3pipeline = function (el) {
    el.classList.add('c3', 'c3-pipe');
    const BW = 132, BH = 58, GX = 22, X0 = 8, Y1 = 26, Y2 = 150;
    const pos = i => (i < 4 ? { x: X0 + i * (BW + GX), y: Y1 } : { x: X0 + (7 - i) * (BW + GX), y: Y2 });
    const head = (x, y, dir) => { // small arrow head pointing right, left, down or up
      const p = { r: [[0, 0], [-9, -5], [-9, 5]], l: [[0, 0], [9, -5], [9, 5]], d: [[0, 0], [-5, -9], [5, -9]], u: [[0, 0], [-5, 9], [5, 9]] }[dir];
      return `<path class="arrh" d="M${p.map(q => (x + q[0]) + ',' + (y + q[1])).join(' L')} z"/>`;
    };
    let svg = '';
    for (let i = 0; i < 7; i++) {
      const a = pos(i), b = pos(i + 1);
      if (i < 3) svg += `<path class="arr" d="M${a.x + BW},${a.y + BH / 2} L${b.x - 2},${b.y + BH / 2}"/>` + head(b.x, b.y + BH / 2, 'r');
      else if (i === 3) svg += `<path class="arr" d="M${a.x + BW / 2},${a.y + BH} L${b.x + BW / 2},${b.y - 2}"/>` + head(b.x + BW / 2, b.y, 'd');
      else svg += `<path class="arr" d="M${a.x},${a.y + BH / 2} L${b.x + BW + 2},${b.y + BH / 2}"/>` + head(b.x + BW, b.y + BH / 2, 'l');
    }
    const p8 = pos(7), p1 = pos(0);
    svg += `<path class="arr loop" d="M${p8.x + BW / 2},${p8.y} L${p1.x + BW / 2},${p1.y + BH + 2}"/>` + head(p1.x + BW / 2, p1.y + BH, 'u');
    svg += `<text class="cap" x="${p1.x + BW / 2 + 9}" y="${(Y1 + BH + Y2) / 2 + 4}">new data, new problems</text>`;
    STAGES.forEach((s, i) => {
      const p = pos(i), one = !s.l2;
      svg += `<g class="st" data-i="${i}" tabindex="0" role="button" aria-label="Stage ${i + 1}: ${s.t}"><rect x="${p.x}" y="${p.y}" width="${BW}" height="${BH}" rx="7"/>` +
        `<text class="num" x="${p.x + 9}" y="${p.y + 17}">${i + 1}</text>` +
        `<text x="${p.x + BW / 2 + 6}" y="${p.y + (one ? 34 : 26)}" text-anchor="middle">${s.n}</text>` +
        (one ? '' : `<text x="${p.x + BW / 2 + 6}" y="${p.y + 43}" text-anchor="middle">${s.l2}</text>`) + '</g>';
    });
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'The machine learning pipeline'}</b><span class="c3-hint">Click a stage to see what happens there, a typical mistake, and how that mistake shows up later.</span></div>
      <div class="bench-b">
        <div><svg viewBox="0 0 ${X0 * 2 + 4 * BW + 3 * GX} ${Y2 + BH + 12}" role="group" aria-label="The eight stages of the machine learning pipeline, drawn as a loop">${svg}</svg></div>
        <div class="panel">
          <div class="c3-detail" aria-live="polite"></div>
          <div class="btns"><button class="btn" type="button" data-a="prev">Previous</button><button class="btn primary" type="button" data-a="next">Next stage</button></div>
        </div>
      </div>`;
    const gs = [...el.querySelectorAll('.st')], det = el.querySelector('.c3-detail');
    // All eight texts sit in the same grid cell, so the panel is always as tall as the longest one
    // and the widget never changes height when the reader steps through the stages.
    det.style.display = 'grid';
    det.innerHTML = STAGES.map((s, i) => `<div class="c3-one" data-i="${i}" style="grid-area:1 / 1"><h4>${i + 1}. ${s.t}</h4><p><b>What you do</b>${s.d}</p><p class="mis"><b>Typical mistake</b>${s.m}</p><p><b>Symptom</b>${s.s}</p></div>`).join('');
    const ones = [...det.querySelectorAll('.c3-one')];
    let cur = 0;
    function show(i) {
      cur = (i + STAGES.length) % STAGES.length;
      gs.forEach((g, j) => { g.classList.toggle('on', j === cur); g.setAttribute('aria-pressed', String(j === cur)); });
      ones.forEach((d, j) => { d.style.visibility = j === cur ? 'visible' : 'hidden'; d.setAttribute('aria-hidden', String(j !== cur)); });
    }
    gs.forEach(g => {
      g.addEventListener('click', () => { if (!inking()) show(+g.dataset.i); });
      g.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); e.stopPropagation(); show(+g.dataset.i); } });
    });
    el.querySelector('[data-a=prev]').onclick = () => show(cur - 1);
    el.querySelector('[data-a=next]').onclick = () => show(cur + 1);
    show(0);
    return { redraw() {} };
  };

  /* =====================================================================
     c3split
     ===================================================================== */
  W.c3split = function (el) {
    const id = 'c3s' + (++uid), TARGET = 200, CHUNK = 40;
    el.classList.add('c3');
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'Splitting the data'}</b><span class="c3-hint">120 labeled examples. A k-nearest-neighbor model is fitted on the training part, its setting k is chosen on the validation part, and the test part gives the reported score. Fresh data shows the true score.</span></div>
      <div class="bench-b">
        <div><div class="mini">One dataset<span class="c3-key" style="--k:var(--maroon-ink)">train</span><span class="c3-key" style="--k:var(--warn)">validation</span><span class="c3-key" style="--k:var(--ink-blue)">test</span></div>
          <canvas class="grid" aria-label="Grid of 120 dots colored by split: training, validation and test"></canvas>
          <div class="mini c3-sub">Accuracy: reported on the test set vs. true on fresh data</div><canvas class="bars" aria-label="Bars comparing the reported test accuracy with the true accuracy on fresh data"></canvas></div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="${id}a">Training share</label><output></output></div><input id="${id}a" type="range" min="40" max="90" step="5" value="60"></div>
          <div class="ctl"><div class="r"><label for="${id}b">Validation share</label><output></output></div><input id="${id}b" type="range" min="5" max="30" step="5" value="20"></div>
          <div class="ctl"><div class="r"><label for="${id}m">Leak</label></div>
            <select id="${id}m" class="c3-select"><option value="none">No leak (clean split)</option><option value="dup">Duplicate records before splitting</option><option value="tune">Choose k on the test set</option></select></div>
          <div class="metrics"><div><span>Reported</span><b class="m0">–</b></div><div><span>True</span><b class="m1">–</b></div><div><span>Optimism</span><b class="m2">–</b></div></div>
          <div class="c3-note" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), a = $('#' + id + 'a'), b = $('#' + id + 'b'), mode = $('#' + id + 'm'), outs = el.querySelectorAll('.ctl output');
    // Random datasets are built in chunks so the page never stalls; the averages settle as they arrive.
    const worlds = { clean: [], dup: [] };
    let res = null, timer = 0, dead = false;
    const which = () => (mode.value === 'dup' ? 'dup' : 'clean');
    function grow(key) { const w = worlds[key]; for (let i = 0; i < CHUNK && w.length < TARGET; i++) w.push(L.splitWorld((key === 'dup' ? 1500 : 1000) + w.length, key === 'dup')); }
    function compute() {
      const tr = +a.value;
      let va = +b.value;
      if (tr + va > 95) { va = 95 - tr; b.value = va; }
      const key = which();
      if (!worlds[key].length) grow(key);
      res = L.splitEval(worlds[key], tr / 100, va / 100, mode.value);
      res.world = worlds[key][0]; res.m = worlds[key].length;
      if (res.m < TARGET && !timer) timer = setTimeout(() => { timer = 0; if (dead) return; grow(which()); compute(); draw(); }, 40);
    }
    function draw() {
      if (!res) compute();
      const k = res.counts, te = 100 - (+a.value) - (+b.value);
      outs[0].textContent = a.value + '% (' + k.nTr + ')'; outs[1].textContent = b.value + '% (' + k.nVa + ')';
      const opt = res.reported - res.truth;
      $('.m0').textContent = pct(res.reported); $('.m1').textContent = pct(res.truth);
      $('.m2').textContent = (opt >= 0 ? '+' : '−') + Math.abs(100 * opt).toFixed(1) + ' pts';
      let note = `Test share <b>${te}%</b> (${k.nTe} examples). <span class="c3-x">Averages over ${res.m} random datasets; the gap is known to about ±${(100 * res.se).toFixed(1)} points.</span> A single test set of this size swings by about <b>±${(100 * res.sd).toFixed(0)} points</b>.`;
      if (mode.value === 'dup') note += ` <b>Ringed test dots (${res.first.twins} here) have an identical copy in the training set.</b>`;
      if (mode.value === 'tune') note += ' <b>The validation set is ignored: k is whichever value scores best on the test set.</b>';
      $('.c3-note').innerHTML = note;
      const A = fit($('.grid'), 2.0, cap(11, 8));
      if (A) {
        const c = C(), ctx = A.ctx, cols = 15, rows = 8, cw = A.w / cols, ch = A.h / rows, r = Math.min(cw, ch) * 0.3, Wd = res.world;
        const inTrain = new Set();
        if (Wd.dup) for (let i = 0; i < k.nTr; i++) inTrain.add(Wd.data[i].g);
        for (let i = 0; i < L.SPLIT_N; i++) {
          const x = (i % cols + 0.5) * cw, y = (Math.floor(i / cols) + 0.5) * ch;
          const col = i < k.nTr ? c.a : i < k.nTr + k.nVa ? c.warn : c.b;
          dot(ctx, x, y, r, col);
          if (Wd.dup && i >= k.nTr + k.nVa && inTrain.has(Wd.data[i].g)) dot(ctx, x, y, r * 1.55, null, c.ink, 2);
        }
      }
      const D = fit($('.bars'), 4, cap(6, 5.5));
      if (D) {
        const c = C(), ctx = D.ctx, pl = D.fs * 5.2, pr = D.fs * 3.4, lo = 0.5, hi = 1;
        const X = v => pl + (clamp(v, lo, hi) - lo) / (hi - lo) * (D.w - pl - pr), bh = D.h * 0.26;
        ctx.font = font(D, c, 0.62); ctx.lineWidth = 1; ctx.textBaseline = 'alphabetic';
        [0.5, 0.6, 0.7, 0.8, 0.9, 1].forEach(v => { const x = Math.round(X(v)) + 0.5; ctx.strokeStyle = rgba(c.ink2, 0.22); ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, D.h - D.fs * 0.9); ctx.stroke(); ctx.fillStyle = c.ink2; ctx.textAlign = 'center'; ctx.fillText(Math.round(v * 100) + '%', x, D.h - 2); });
        [['Reported', res.reported, c.b, D.h * 0.08], ['True', res.truth, c.a, D.h * 0.44]].forEach(([lab, v, col, y]) => {
          ctx.fillStyle = col; ctx.fillRect(pl, y, X(v) - pl, bh);
          ctx.fillStyle = c.ink; ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; ctx.font = font(D, c, 0.66, 700); ctx.fillText(lab, pl - 6, y + bh / 2);
          ctx.textAlign = 'left'; ctx.fillText(pct(v), X(v) + 5, y + bh / 2);
        });
        ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
      }
    }
    [a, b].forEach(inp => inp.addEventListener('input', () => { compute(); draw(); }));
    mode.addEventListener('change', () => { compute(); draw(); });
    compute(); draw();
    return { redraw: draw, onSlide: draw, destroy() { dead = true; clearTimeout(timer); } };
  };

  /* =====================================================================
     c3fit
     ===================================================================== */
  W.c3fit = function (el) {
    const id = 'c3f' + (++uid), YR = [-1.3, 2.3];
    el.classList.add('c3');
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'Memorizing vs. generalizing'}</b><span class="c3-hint">Move the model from too simple to very flexible. The filled points were used for fitting; the hollow points were held out.</span></div>
      <div class="bench-b">
        <div><div class="mini">Fit<span class="c3-key" style="--k:var(--maroon-ink)">training points</span><span class="c3-key c3-ring" style="--k:var(--ink-blue)">held-out points</span></div>
          <canvas class="main" aria-label="Training points, held-out points and the fitted curve"></canvas>
          <div class="mini c3-sub">Error vs. number of parameters (log scale)<span class="c3-key c3-bar" style="--k:var(--maroon-ink)">train</span><span class="c3-key c3-bar" style="--k:var(--ink-blue)">held-out</span></div><canvas class="err" aria-label="Training and held-out error for each of the six models"></canvas></div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="${id}m">Model</label><output></output></div><input id="${id}m" type="range" min="0" max="${L.FITS.length - 1}" step="1" value="1"></div>
          <label class="chk"><input type="checkbox" id="${id}h" checked> Show held-out points</label>
          <label class="chk"><input type="checkbox" id="${id}n"> Four times more training data (48 points)</label>
          <div class="btns"><button class="btn" type="button" data-a="new">New data</button></div>
          <div class="metrics"><div><span>Train error</span><b class="m0">–</b></div><div><span>Held-out</span><b class="m1">–</b></div><div><span>Parameters</span><b class="m2">–</b></div></div>
          <div class="c3-note" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), mdl = $('#' + id + 'm'), showH = $('#' + id + 'h'), more = $('#' + id + 'n'), out = el.querySelector('.ctl output');
    const S = { seed: 12, train: [], held: [], fits: [] };
    const fmt = v => (!isFinite(v) ? '∞' : v >= 1000 ? v.toExponential(1) : v >= 10 ? v.toFixed(1) : v.toFixed(3));
    function compute() { S.train = L.fitTrain(S.seed, more.checked ? 48 : 12); S.held = L.fitHeld(S.seed, 30); S.fits = L.fitAll(S.train, S.held); }
    function draw() {
      const i = +mdl.value, F = L.FITS[i], R = S.fits[i], n = S.train.length;
      out.textContent = F.name;
      $('.m0').textContent = fmt(R.tr); $('.m1').textContent = fmt(R.te); $('.m2').textContent = F.deg + 1;
      const best = S.fits.reduce((b, f, j) => (f.te < S.fits[b].te ? j : b), 0), near = R.te <= 1.15 * S.fits[best].te;
      let note;
      if (R.tr < 1e-6) note = `<b>Memorized.</b> ${F.deg + 1} parameters and ${n} points: the curve passes through every training point, so the training error is zero. The held-out points show what that is worth.`;
      else if (near) note = '<b>About right.</b> The held-out error is the lowest of the six models, or within 15% of it.';
      else if (i < best) note = '<b>Too simple (underfitting).</b> Both errors are higher than for the best model: this curve cannot follow the trend, even on the data it was fitted to.';
      else note = '<b>Too flexible (overfitting).</b> Training error is lower than for the best model, but held-out error is higher: the curve is following noise.';
      $('.c3-note').innerHTML = note;
      const A = fit($('.main'), 1.35, cap(14, 10.5));
      if (A) {
        const c = C(), ctx = A.ctx, pad = A.fs * 0.6;
        const X = x => pad + x * (A.w - 2 * pad), Y = y => A.h - pad - (y - YR[0]) / (YR[1] - YR[0]) * (A.h - 2 * pad);
        ctx.strokeStyle = rgba(c.ink2, 0.25); ctx.lineWidth = 1; ctx.beginPath();
        [-1, 0, 1, 2].forEach(y => { ctx.moveTo(0, Math.round(Y(y)) + 0.5); ctx.lineTo(A.w, Math.round(Y(y)) + 0.5); }); ctx.stroke();
        const curve = (fn, color, wd, dash) => {
          ctx.strokeStyle = color; ctx.lineWidth = wd; ctx.setLineDash(dash || []); ctx.beginPath();
          for (let k = 0; k <= 300; k++) { const x = k / 300, y = clamp(fn(x), -40, 40); k ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y)); }
          ctx.stroke(); ctx.setLineDash([]);
        };
        curve(L.fTrue, c.ink2, 1.5, [6, 5]);
        curve(x => L.chebEval(R.c, x), c.ink, 2.6);
        const r = Math.max(3.2, A.fs * (n > 20 ? 0.22 : 0.3));
        if (showH.checked) S.held.forEach(p => dot(ctx, X(p[0]), Y(p[1]), r * 0.9, c.surface, c.b, 1.8));
        S.train.forEach(p => dot(ctx, X(p[0]), Y(p[1]), r, c.a, c.surface, 1));
        ctx.font = font(A, c, 0.62); ctx.fillStyle = c.ink2; ctx.textAlign = 'right'; ctx.textBaseline = 'bottom';
        ctx.fillText('dashed: the true trend', A.w - pad, A.h - 3);
        ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
      }
      const D = fit($('.err'), 4, cap(6.5, 5.5));
      if (D) {
        const c = C(), ctx = D.ctx, pl = D.fs * 2.4, pr = D.fs * 0.6, pt = D.fs * 0.5, pb = D.fs * 1.2, m = S.fits.length;
        const lo = -3, hi = 2, X = j => pl + (j + 0.5) / m * (D.w - pl - pr);
        const Y = v => { const l = clamp(Math.log10(Math.max(v, 1e-12)), lo, hi); return pt + (hi - l) / (hi - lo) * (D.h - pt - pb); };
        ctx.font = font(D, c, 0.58); ctx.fillStyle = c.ink2; ctx.lineWidth = 1; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
        for (let e = lo; e <= hi; e++) { const y = Math.round(Y(Math.pow(10, e))) + 0.5; ctx.strokeStyle = rgba(c.ink2, 0.2); ctx.beginPath(); ctx.moveTo(pl, y); ctx.lineTo(D.w - pr, y); ctx.stroke(); if ((e - lo) % 2 === 1 || e === hi) ctx.fillText(e === 0 ? '1' : '1e' + e, pl - 4, y); }
        ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic';
        L.FITS.forEach((f, j) => ctx.fillText(String(f.deg + 1), X(j), D.h - 2));
        ctx.strokeStyle = c.ink; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(X(i), pt); ctx.lineTo(X(i), D.h - pb); ctx.stroke(); ctx.setLineDash([]);
        [['tr', c.a], ['te', c.b]].forEach(([key, colr]) => {
          ctx.strokeStyle = colr; ctx.lineWidth = 2; ctx.beginPath();
          S.fits.forEach((f, j) => (j ? ctx.lineTo(X(j), Y(f[key])) : ctx.moveTo(X(j), Y(f[key])))); ctx.stroke();
          S.fits.forEach((f, j) => dot(ctx, X(j), Y(f[key]), j === i ? 4.5 : 2.6, colr));
        });
        ctx.textAlign = 'left';
      }
    }
    mdl.addEventListener('input', draw);
    showH.addEventListener('change', draw);
    more.addEventListener('change', () => { compute(); draw(); });
    $('[data-a=new]').onclick = () => { S.seed++; compute(); draw(); };
    compute(); draw();
    return { redraw: draw, onSlide: draw };
  };
})();
