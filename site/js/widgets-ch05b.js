/* Chapter 5 (Unsupervised machine learning), sections 5.5 to 5.8.
   Widgets:  c5apriori  itemset lattice, Apriori pruning and a live rules table
             c5scree    PCA on procedurally drawn 8x8 digits: reconstruction and scree plot
             c5tsne     a small exact t-SNE next to the PCA projection of the same data
             c5ae       a tiny autoencoder (2 -> H -> 1 -> H -> 2) trained live, against the PCA line
             c5anomaly  z-score, k-NN distance and isolation-forest scores on planted outliers
   The algorithms at the top of the file touch no DOM, so they can be tested in node:
       const L = require('./site/js/widgets-ch05b.js');
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), play?(), destroy?() } */
(function () {
  'use strict';

  /* =====================================================================
     Part 1. Pure algorithms (no window, no document)
     ===================================================================== */
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const gaussFrom = r => () => {
    const u = 1 - r(), v = r();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };

  /* ---------------- Apriori (itemsets are bit masks) ---------------- */
  const AP_ITEMS = ['Bread', 'Milk', 'Eggs', 'Chips', 'Salsa'];
  // the ten baskets used in the notes of section 5.5 (bit 0 = Bread ... bit 4 = Salsa)
  const AP_DEFAULT = [
    ['Bread', 'Milk'], ['Bread', 'Eggs', 'Chips', 'Salsa'], ['Milk', 'Chips', 'Salsa'],
    ['Bread', 'Milk', 'Chips', 'Salsa'], ['Bread', 'Milk', 'Chips'], ['Bread', 'Milk', 'Eggs'],
    ['Bread', 'Milk'], ['Chips', 'Salsa'], ['Bread', 'Milk', 'Eggs'], ['Bread', 'Eggs']
  ].map(b => b.reduce((m, it) => m | (1 << AP_ITEMS.indexOf(it)), 0));
  const popcount = m => { let c = 0; while (m) { c += m & 1; m >>>= 1; } return c; };
  function apCount(baskets, mask) {
    let c = 0;
    for (let i = 0; i < baskets.length; i++) if ((baskets[i] & mask) === mask) c++;
    return c;
  }
  // Level-wise Apriori. state[mask] is 'frequent', 'infrequent' (counted, below the minimum)
  // or 'pruned' (never counted because some subset is not frequent). count[mask] is null when not counted.
  function apriori(baskets, nItems, minCount) {
    const size = 1 << nItems, state = new Array(size).fill('pruned'), count = new Array(size).fill(null);
    const levels = [];
    let cands = [];
    for (let i = 0; i < nItems; i++) cands.push(1 << i);
    for (let k = 1; k <= nItems && cands.length; k++) {
      const freq = [];
      for (const m of cands) {
        const c = apCount(baskets, m);
        count[m] = c;
        if (c >= minCount) { state[m] = 'frequent'; freq.push(m); } else state[m] = 'infrequent';
      }
      levels.push({ k, candidates: cands.slice(), frequent: freq.slice() });
      // join two frequent k-itemsets that differ in one item, then prune: every k-subset must be frequent
      const next = new Set();
      for (let a = 0; a < freq.length; a++) {
        for (let b = a + 1; b < freq.length; b++) {
          const u = freq[a] | freq[b];
          if (popcount(u) !== k + 1 || next.has(u)) continue;
          let ok = true;
          for (let i = 0; i < nItems && ok; i++) if ((u >> i) & 1) ok = state[u & ~(1 << i)] === 'frequent';
          if (ok) next.add(u);
        }
      }
      cands = Array.from(next).sort((x, y) => x - y);
    }
    return { state, count, levels };
  }
  // Rules A -> C from every frequent itemset with at least two items.
  function apRules(baskets, nItems, res, minConf) {
    const n = baskets.length, rules = [];
    for (let m = 1; m < (1 << nItems); m++) {
      if (res.state[m] !== 'frequent' || popcount(m) < 2) continue;
      for (let a = (m - 1) & m; a > 0; a = (a - 1) & m) {
        const c = m & ~a, sa = res.count[a], sc = res.count[c];
        if (!sa || !sc) continue;
        const conf = res.count[m] / sa;
        if (conf + 1e-12 >= minConf) rules.push({ a, c, support: res.count[m] / n, confidence: conf, lift: conf / (sc / n) });
      }
    }
    rules.sort((p, q) => q.lift - p.lift || q.confidence - p.confidence || q.support - p.support || p.a - q.a);
    return rules;
  }

  /* ---------------- symmetric eigen-solver and PCA ---------------- */
  // Cyclic Jacobi method for a real symmetric matrix (array of rows).
  // Returns eigenvalues in decreasing order and the matching unit eigenvectors.
  function jacobiEigen(A, maxSweeps) {
    const n = A.length, a = A.map(r => Float64Array.from(r)), V = [];
    for (let i = 0; i < n; i++) { V.push(new Float64Array(n)); V[i][i] = 1; }
    let scale = 0;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) scale += a[i][j] * a[i][j];
    for (let sweep = 0; sweep < (maxSweeps || 60); sweep++) {
      let off = 0;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] * a[p][q];
      if (off <= 1e-24 * scale) break;
      for (let p = 0; p < n; p++) {
        for (let q = p + 1; q < n; q++) {
          const apq = a[p][q];
          if (Math.abs(apq) < 1e-300) continue;
          const theta = (a[q][q] - a[p][p]) / (2 * apq);
          const t = (theta >= 0 ? 1 : -1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
          const c = 1 / Math.sqrt(t * t + 1), s = t * c;
          for (let k = 0; k < n; k++) { const x = a[k][p], y = a[k][q]; a[k][p] = c * x - s * y; a[k][q] = s * x + c * y; }
          for (let k = 0; k < n; k++) { const x = a[p][k], y = a[q][k]; a[p][k] = c * x - s * y; a[q][k] = s * x + c * y; }
          for (let k = 0; k < n; k++) { const x = V[k][p], y = V[k][q]; V[k][p] = c * x - s * y; V[k][q] = s * x + c * y; }
        }
      }
    }
    const order = [];
    for (let i = 0; i < n; i++) order.push(i);
    order.sort((i, j) => a[j][j] - a[i][i]);
    return {
      values: order.map(i => a[i][i]),
      vectors: order.map(i => { const v = new Float64Array(n); for (let k = 0; k < n; k++) v[k] = V[k][i]; return v; })
    };
  }
  // PCA of the rows of X. Covariance uses n - 1. components[j] is the j-th unit direction.
  function pcaFit(X) {
    const n = X.length, d = X[0].length, mean = new Float64Array(d);
    for (const r of X) for (let j = 0; j < d; j++) mean[j] += r[j] / n;
    const S = [];
    for (let i = 0; i < d; i++) S.push(new Float64Array(d));
    for (const r of X) {
      for (let i = 0; i < d; i++) {
        const di = r[i] - mean[i];
        if (di === 0) continue;
        for (let j = i; j < d; j++) S[i][j] += di * (r[j] - mean[j]);
      }
    }
    for (let i = 0; i < d; i++) for (let j = i; j < d; j++) { S[i][j] /= (n - 1); S[j][i] = S[i][j]; }
    const E = jacobiEigen(S);
    // fix signs so results do not flip between runs: the largest entry of each direction is positive
    for (const v of E.vectors) {
      let big = 0;
      for (let k = 1; k < d; k++) if (Math.abs(v[k]) > Math.abs(v[big])) big = k;
      if (v[big] < 0) for (let k = 0; k < d; k++) v[k] = -v[k];
    }
    const values = E.values.map(v => Math.max(0, v));
    return { mean, values, components: E.vectors, total: values.reduce((s, v) => s + v, 0), cov: S };
  }
  // scores[i][j] = (x_i - mean) . component_j for the first k components
  function pcaScores(X, P, k) {
    return X.map(r => {
      const z = new Float64Array(k);
      for (let j = 0; j < k; j++) { let s = 0; const v = P.components[j]; for (let t = 0; t < r.length; t++) s += (r[t] - P.mean[t]) * v[t]; z[j] = s; }
      return z;
    });
  }
  function pcaReconstruct(z, P, k) {
    const d = P.mean.length, out = Float64Array.from(P.mean);
    for (let j = 0; j < k; j++) { const v = P.components[j], s = z[j]; for (let t = 0; t < d; t++) out[t] += s * v[t]; }
    return out;
  }

  /* ---------------- 8x8 digit-like images ---------------- */
  const GLYPHS = [
    '01110 10001 10011 10101 11001 10001 01110', '00100 01100 00100 00100 00100 00100 01110',
    '01110 10001 00001 00010 00100 01000 11111', '11110 00001 00001 01110 00001 00001 11110',
    '00010 00110 01010 10010 11111 00010 00010', '11111 10000 11110 00001 00001 10001 01110',
    '00110 01000 10000 11110 10001 10001 01110', '11111 00001 00010 00100 01000 01000 01000',
    '01110 10001 10001 01110 10001 10001 01110', '01110 10001 10001 01111 00001 00010 01100'
  ].map(g => g.split(' ').map(row => row.split('').map(Number)));
  // n images of 64 pixels in [0, 1]: a 5x7 glyph at a small random offset, softened, with pixel noise
  function digitData(n, seed) {
    const r = mulberry32(seed), g = gaussFrom(r), X = [], labels = [];
    for (let s = 0; s < n; s++) {
      const d = s % 10, ox = 1 + Math.floor(r() * 2), oy = Math.floor(r() * 2), ink = 0.75 + 0.25 * r();
      const img = new Float64Array(64);
      for (let y = 0; y < 7; y++) for (let x = 0; x < 5; x++) if (GLYPHS[d][y][x]) img[(y + oy) * 8 + x + ox] = ink;
      const out = new Float64Array(64);
      for (let y = 0; y < 8; y++) {
        for (let x = 0; x < 8; x++) {
          let v = 0.6 * img[y * 8 + x];
          if (x > 0) v += 0.1 * img[y * 8 + x - 1];
          if (x < 7) v += 0.1 * img[y * 8 + x + 1];
          if (y > 0) v += 0.1 * img[(y - 1) * 8 + x];
          if (y < 7) v += 0.1 * img[(y + 1) * 8 + x];
          out[y * 8 + x] = Math.max(0, Math.min(1, v / 0.75 + 0.04 * g()));
        }
      }
      X.push(out); labels.push(d);
    }
    return { X, labels };
  }

  /* ---------------- t-SNE (exact, O(N^2) per step) ---------------- */
  function tsneData(kind, seed) {
    const r = mulberry32(seed), g = gaussFrom(r), X = [], labels = [], shade = [];
    if (kind === 'roll') {             // a rolled-up sheet in 3-D; shade = position along the roll
      const n = 200;                 // 1.25 turns, wide enough that a flat projection overlaps the layers
      for (let i = 0; i < n; i++) {
        const u = r(), t = 1.5 * Math.PI + 2.5 * Math.PI * u;
        X.push([t * Math.cos(t), 26 * r(), t * Math.sin(t)]);
        labels.push(0); shade.push(u);
      }
    } else if (kind === 'unequal') {   // three clusters in 10-D: tight, wide, and one far away
      const spec = [{ c: 0, s: 0.4 }, { c: 10, s: 2.0 }, { c: 60, s: 1.0 }];
      for (let i = 0; i < 180; i++) {
        const k = i % 3, row = [];
        for (let j = 0; j < 10; j++) row.push((j === 0 ? spec[k].c : 0) + spec[k].s * g());
        X.push(row); labels.push(k); shade.push(0);
      }
    } else {                           // six clusters in 10-D, each along its own axis
      for (let i = 0; i < 180; i++) {
        const k = i % 6, row = [];
        for (let j = 0; j < 10; j++) row.push((j === k ? 5 : 0) + g());
        X.push(row); labels.push(k); shade.push(0);
      }
    }
    return { X, labels, shade };
  }
  function sqDists(X) {
    const n = X.length, d = X[0].length, D = new Float64Array(n * n);
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        let s = 0;
        for (let k = 0; k < d; k++) { const t = X[i][k] - X[j][k]; s += t * t; }
        D[i * n + j] = D[j * n + i] = s;
      }
    }
    return D;
  }
  // Conditional affinities p(j|i) with a Gaussian whose width is found by bisection so that
  // every row has the requested perplexity; then P = (P + P^T) / (2N).
  function tsneP(D, n, perplexity) {
    const target = Math.log(perplexity), cond = new Float64Array(n * n), perps = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let beta = 1, lo = 0, hi = Infinity, H = 0;
      let dmin = Infinity;
      for (let j = 0; j < n; j++) if (j !== i && D[i * n + j] < dmin) dmin = D[i * n + j];
      for (let it = 0; it < 60; it++) {
        let sum = 0, sdp = 0;
        for (let j = 0; j < n; j++) {
          if (j === i) continue;
          const dd = D[i * n + j] - dmin, p = Math.exp(-beta * dd);
          cond[i * n + j] = p; sum += p; sdp += p * dd;
        }
        H = Math.log(sum) + beta * sdp / sum;       // entropy in nats
        if (Math.abs(H - target) < 1e-5) break;
        if (H > target) { lo = beta; beta = hi === Infinity ? beta * 2 : (beta + hi) / 2; }
        else { hi = beta; beta = (beta + lo) / 2; }
      }
      let sum = 0;
      for (let j = 0; j < n; j++) if (j !== i) sum += cond[i * n + j];
      for (let j = 0; j < n; j++) cond[i * n + j] = j === i ? 0 : cond[i * n + j] / sum;
      perps[i] = Math.exp(H);
    }
    const P = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) P[i * n + j] = Math.max((cond[i * n + j] + cond[j * n + i]) / (2 * n), 1e-12);
    return { P, cond, perps };
  }
  function tsneInit(n, seed) {
    const g = gaussFrom(mulberry32(seed)), Y = new Float64Array(2 * n);
    for (let i = 0; i < 2 * n; i++) Y[i] = 1e-2 * g();
    return { Y, vel: new Float64Array(2 * n), gain: new Float64Array(2 * n).fill(1), iter: 0, kl: NaN, n };
  }
  const TSNE = { exagIters: 80, exag: 4, lr: 60, total: 400 };
  // One gradient step with momentum and per-coordinate gains (as in the reference implementation).
  function tsneStep(st, P) {
    const n = st.n, Y = st.Y, num = st.num || (st.num = new Float64Array(n * n)), grad = st.grad || (st.grad = new Float64Array(2 * n));
    let sumQ = 0;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const dx = Y[2 * i] - Y[2 * j], dy = Y[2 * i + 1] - Y[2 * j + 1], v = 1 / (1 + dx * dx + dy * dy);
        num[i * n + j] = num[j * n + i] = v; sumQ += 2 * v;
      }
    }
    const ex = st.iter < TSNE.exagIters ? TSNE.exag : 1, mom = st.iter < TSNE.exagIters ? 0.5 : 0.8;
    let kl = 0;
    grad.fill(0);
    for (let i = 0; i < n; i++) {
      let gx = 0, gy = 0;
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const v = num[i * n + j], q = Math.max(v / sumQ, 1e-12), p = P[i * n + j], m = 4 * (ex * p - q) * v;
        gx += m * (Y[2 * i] - Y[2 * j]); gy += m * (Y[2 * i + 1] - Y[2 * j + 1]);
        kl += p * Math.log(p / q);
      }
      grad[2 * i] = gx; grad[2 * i + 1] = gy;
    }
    let mx = 0, my = 0;
    for (let k = 0; k < 2 * n; k++) {
      st.gain[k] = Math.max(0.01, Math.sign(grad[k]) === Math.sign(st.vel[k]) ? st.gain[k] * 0.8 : st.gain[k] + 0.2);
      st.vel[k] = mom * st.vel[k] - TSNE.lr * st.gain[k] * grad[k];
      Y[k] += st.vel[k];
      if (k & 1) my += Y[k]; else mx += Y[k];
    }
    mx /= n; my /= n;
    for (let i = 0; i < n; i++) { Y[2 * i] -= mx; Y[2 * i + 1] -= my; }
    st.iter++; st.kl = kl;      // KL of the layout before this step
    return kl;
  }
  // Fraction of each point's k nearest neighbours (squared distances D) that are also among its
  // k nearest neighbours in the 2-D layout Y (flat array x0, y0, x1, y1, ...).
  function knnKept(D, Y, n, k) {
    let kept = 0;
    const idx = new Array(n - 1), d2 = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let c = 0;
      for (let j = 0; j < n; j++) if (j !== i) idx[c++] = j;
      idx.sort((a, b) => D[i * n + a] - D[i * n + b]);
      const hi = idx.slice(0, k);
      for (let j = 0; j < n; j++) { const dx = Y[2 * i] - Y[2 * j], dy = Y[2 * i + 1] - Y[2 * j + 1]; d2[j] = dx * dx + dy * dy; }
      idx.sort((a, b) => d2[a] - d2[b]);
      const lo = new Set(idx.slice(0, k));
      for (const j of hi) if (lo.has(j)) kept++;
    }
    return kept / (n * k);
  }

  /* ---------------- tiny autoencoder 2 -> H -> 1 -> H -> 2 ---------------- */
  function aeData(kind, seed) {
    const r = mulberry32(seed), g = gaussFrom(r), X = [], n = 80;
    for (let i = 0; i < n; i++) {
      const u = (i + 0.5) / n;
      let x, y;
      if (kind === 's') { const t = -1 + 2 * u; x = 1.5 * t; y = 0.9 * Math.sin(2.6 * t); }
      else if (kind === 'line') { const t = -1 + 2 * u; x = 1.5 * t; y = 0.6 * t; }
      else { const a = Math.PI * (-0.05 + 1.1 * u); x = 1.4 * Math.cos(a); y = 1.4 * Math.sin(a); }
      X.push([x + 0.05 * g(), y + 0.05 * g()]);
    }
    let mx = 0, my = 0;
    for (const p of X) { mx += p[0] / n; my += p[1] / n; }
    for (const p of X) { p[0] -= mx; p[1] -= my; }
    return X;
  }
  const aeSize = H => 2 * H + H + H + 1 + H + H + 2 * H + 2;      // W1 b1 W2 b2 W3 b3 W4 b4
  function aeInit(H, seed) {
    const g = gaussFrom(mulberry32(seed)), p = new Float64Array(aeSize(H));
    let o = 0;
    for (let i = 0; i < 2 * H; i++) p[o++] = 0.7 * g();             // W1 (H x 2)
    o += H;                                                         // b1 = 0
    for (let i = 0; i < H; i++) p[o++] = g() / Math.sqrt(H);        // W2 (1 x H)
    o += 1;                                                         // b2
    for (let i = 0; i < H; i++) p[o++] = 0.7 * g();                 // W3 (H x 1)
    o += H;                                                         // b3
    for (let i = 0; i < 2 * H; i++) p[o++] = g() / Math.sqrt(H);    // W4 (2 x H)
    return p;
  }
  const act = (v, linear) => (linear ? v : Math.tanh(v));
  function aeEncode(p, H, x, linear, h1) {
    let z = p[4 * H];                                               // b2
    for (let j = 0; j < H; j++) {
      const a = act(p[2 * j] * x[0] + p[2 * j + 1] * x[1] + p[2 * H + j], linear);
      if (h1) h1[j] = a;
      z += p[3 * H + j] * a;
    }
    return z;
  }
  function aeDecode(p, H, z, linear, h2) {
    const o3 = 4 * H + 1, ob3 = o3 + H, o4 = ob3 + H, ob4 = o4 + 2 * H;
    let x0 = p[ob4], x1 = p[ob4 + 1];
    for (let j = 0; j < H; j++) {
      const a = act(p[o3 + j] * z + p[ob3 + j], linear);
      if (h2) h2[j] = a;
      x0 += p[o4 + j] * a; x1 += p[o4 + H + j] * a;
    }
    return [x0, x1];
  }
  // loss = mean over the points of the squared distance between x and its reconstruction
  function aeLossGrad(p, H, X, linear, grad) {
    const n = X.length, h1 = new Float64Array(H), h2 = new Float64Array(H);
    const o3 = 4 * H + 1, ob3 = o3 + H, o4 = ob3 + H, ob4 = o4 + 2 * H;
    let loss = 0;
    if (grad) grad.fill(0);
    for (const x of X) {
      const z = aeEncode(p, H, x, linear, h1), xh = aeDecode(p, H, z, linear, h2);
      const e0 = xh[0] - x[0], e1 = xh[1] - x[1];
      loss += (e0 * e0 + e1 * e1) / n;
      if (!grad) continue;
      const d0 = 2 * e0 / n, d1 = 2 * e1 / n;
      grad[ob4] += d0; grad[ob4 + 1] += d1;
      let dz = 0;
      for (let j = 0; j < H; j++) {
        grad[o4 + j] += d0 * h2[j]; grad[o4 + H + j] += d1 * h2[j];
        const da = (d0 * p[o4 + j] + d1 * p[o4 + H + j]) * (linear ? 1 : 1 - h2[j] * h2[j]);
        grad[o3 + j] += da * z; grad[ob3 + j] += da;
        dz += da * p[o3 + j];
      }
      grad[4 * H] += dz;
      for (let j = 0; j < H; j++) {
        grad[3 * H + j] += dz * h1[j];
        const da = dz * p[3 * H + j] * (linear ? 1 : 1 - h1[j] * h1[j]);
        grad[2 * j] += da * x[0]; grad[2 * j + 1] += da * x[1]; grad[2 * H + j] += da;
      }
    }
    return loss;
  }
  function aeTrainer(H, X, linear, seed, lr) {
    const p = aeInit(H, seed), m = new Float64Array(p.length), v = new Float64Array(p.length), grad = new Float64Array(p.length);
    const T = { p, H, linear, step: 0, loss: aeLossGrad(p, H, X, linear, null), history: [] };
    T.history.push(T.loss);
    T.advance = function (k) {                                      // k Adam steps on the full batch
      for (let s = 0; s < k; s++) {
        aeLossGrad(p, H, X, linear, grad);
        T.step++;
        const b1 = 1 - Math.pow(0.9, T.step), b2 = 1 - Math.pow(0.999, T.step);
        for (let i = 0; i < p.length; i++) {
          m[i] = 0.9 * m[i] + 0.1 * grad[i]; v[i] = 0.999 * v[i] + 0.001 * grad[i] * grad[i];
          p[i] -= (lr || 0.02) * (m[i] / b1) / (Math.sqrt(v[i] / b2) + 1e-8);
        }
        T.loss = aeLossGrad(p, H, X, linear, null);
        T.history.push(T.loss);
      }
      return T.loss;
    };
    return T;
  }
  // mean squared distance to the best straight line (the first principal axis)
  function pcaLineError(X) {
    const P = pcaFit(X), n = X.length;
    return { error: P.values[1] * (n - 1) / n, P };
  }

  /* ---------------- anomaly scores ---------------- */
  // Two clusters of normal points plus eight planted outliers. label 1 = planted outlier.
  function anomalyData(seed) {
    const g = gaussFrom(mulberry32(seed)), X = [], label = [];
    for (let i = 0; i < 60; i++) { X.push([-2 + 0.6 * g(), 0.6 * g()]); label.push(0); }
    for (let i = 0; i < 52; i++) { X.push([2.2 + 0.7 * g(), 0.4 + 0.45 * g()]); label.push(0); }
    const out = [[-4.6, 3.1], [4.9, -2.9], [0.3, 3.7], [-0.2, -3.4], [5.1, 2.9], [0.05, 0.3], [-4.6, -2.6], [-4.35, -2.4]];
    for (const o of out) { X.push([o[0] + 0.15 * g(), o[1] + 0.15 * g()]); label.push(1); }
    return { X, label };
  }
  // largest absolute z-score over the features
  function zScores(X) {
    const n = X.length, d = X[0].length, mean = new Array(d).fill(0), sd = new Array(d).fill(0);
    for (const r of X) for (let j = 0; j < d; j++) mean[j] += r[j] / n;
    for (const r of X) for (let j = 0; j < d; j++) sd[j] += (r[j] - mean[j]) * (r[j] - mean[j]) / n;
    return X.map(r => { let z = 0; for (let j = 0; j < d; j++) z = Math.max(z, Math.abs(r[j] - mean[j]) / Math.sqrt(sd[j])); return z; });
  }
  // distance to the k-th nearest neighbour (the point itself does not count)
  function knnScores(X, k) {
    const n = X.length;
    return X.map((p, i) => {
      const d = [];
      for (let j = 0; j < n; j++) if (j !== i) d.push(Math.hypot(p[0] - X[j][0], p[1] - X[j][1]));
      d.sort((a, b) => a - b);
      return d[Math.min(k, d.length) - 1];
    });
  }
  // average path length of an unsuccessful search in a binary search tree with n points
  function cFactor(n) {
    if (n <= 1) return 0;
    if (n === 2) return 1;
    return 2 * (Math.log(n - 1) + 0.5772156649) - 2 * (n - 1) / n;
  }
  function isoTree(X, idx, rnd) {
    if (idx.length <= 1) return { size: idx.length };
    const d = X[0].length, f0 = Math.floor(rnd() * d);
    for (let t = 0; t < d; t++) {
      const f = (f0 + t) % d;
      let lo = Infinity, hi = -Infinity;
      for (const i of idx) { if (X[i][f] < lo) lo = X[i][f]; if (X[i][f] > hi) hi = X[i][f]; }
      if (hi > lo) {
        const s = lo + rnd() * (hi - lo), L = [], R = [];
        for (const i of idx) (X[i][f] < s ? L : R).push(i);
        if (!L.length || !R.length) continue;
        return { f, s, left: isoTree(X, L, rnd), right: isoTree(X, R, rnd) };
      }
    }
    return { size: idx.length };
  }
  function isoPath(node, x) {
    let h = 0;
    while (node.left) { node = x[node.f] < node.s ? node.left : node.right; h++; }
    return h + cFactor(node.size);
  }
  // score = 2^(-mean path length / c(n)); close to 1 = isolated quickly = anomalous
  function isoForest(X, nTrees, seed) {
    const rnd = mulberry32(seed), n = X.length, all = X.map((_, i) => i), depth = new Float64Array(n);
    for (let t = 0; t < nTrees; t++) {
      const tree = isoTree(X, all, rnd);
      for (let i = 0; i < n; i++) depth[i] += isoPath(tree, X[i]) / nTrees;
    }
    const c = cFactor(n);
    return { scores: Array.from(depth, h => Math.pow(2, -h / c)), depth: Array.from(depth), c };
  }
  // The splits of one random tree along the path that isolates point i.
  // Each split: feature f, value s, the box before the split, and which side was kept.
  function isoSplits(X, i, rnd) {
    let idx = X.map((_, j) => j);
    const d = X[0].length, box = [];
    for (let f = 0; f < d; f++) { let lo = Infinity, hi = -Infinity; for (const r of X) { lo = Math.min(lo, r[f]); hi = Math.max(hi, r[f]); } box.push([lo, hi]); }
    const splits = [];
    while (idx.length > 1 && splits.length < 200) {
      const f0 = Math.floor(rnd() * d);
      let done = true;
      for (let t = 0; t < d; t++) {
        const f = (f0 + t) % d;
        let lo = Infinity, hi = -Infinity;
        for (const j of idx) { if (X[j][f] < lo) lo = X[j][f]; if (X[j][f] > hi) hi = X[j][f]; }
        if (hi <= lo) continue;
        const s = lo + rnd() * (hi - lo), keepLow = X[i][f] < s;
        const next = idx.filter(j => (X[j][f] < s) === keepLow);
        if (next.length === idx.length) continue;
        splits.push({ f, s, keepLow, box: box.map(b => b.slice()), before: idx.length, after: next.length });
        if (keepLow) box[f][1] = s; else box[f][0] = s;
        idx = next; done = false;
        break;
      }
      if (done) break;
    }
    return { splits, box };
  }
  // precision and recall of "score >= threshold" against 0/1 labels (null when undefined)
  function prAt(scores, label, thr) {
    let tp = 0, fp = 0, fn = 0;
    for (let i = 0; i < scores.length; i++) {
      const f = scores[i] >= thr;
      if (f && label[i]) tp++; else if (f) fp++; else if (label[i]) fn++;
    }
    return { flagged: tp + fp, tp, fp, fn, precision: tp + fp ? tp / (tp + fp) : null, recall: tp + fn ? tp / (tp + fn) : null };
  }

  const LIB = {
    mulberry32, gaussFrom, AP_ITEMS, AP_DEFAULT, popcount, apCount, apriori, apRules,
    jacobiEigen, pcaFit, pcaScores, pcaReconstruct, digitData,
    tsneData, sqDists, tsneP, tsneInit, tsneStep, knnKept, TSNE,
    aeData, aeSize, aeInit, aeEncode, aeDecode, aeLossGrad, aeTrainer, pcaLineError,
    anomalyData, zScores, knnScores, cFactor, isoTree, isoPath, isoForest, isoSplits, prAt
  };
  if (typeof window === 'undefined') { if (typeof module !== 'undefined') module.exports = LIB; return; }

  /* =====================================================================
     Part 2. Shared DOM and canvas helpers
     ===================================================================== */
  const W = (window.Widgets = window.Widgets || {});
  const G = window.GD;
  let uid = 0;
  const CSS = `
.c5b-hint { flex: 1 1 18em; font: 400 .78em/1.4 var(--ui); color: var(--ink-2); }
.c5b canvas { background: var(--surface); outline: 1px solid var(--line); outline-offset: -1px; }
.c5b-stack { display: grid; gap: .5em; align-content: start; }
.c5b-note { font: 400 .8em/1.45 var(--ui); color: var(--ink-2); min-height: 2.9em; }
html.slides .c5b-rules { max-height: 6em; }
.c5b-note b { color: var(--ink); }
.c5b-legend { display: flex; flex-wrap: wrap; gap: .3em 1em; font: 600 .72em var(--ui); color: var(--ink-2); }
.c5b-k::before { content: ""; display: inline-block; width: .9em; height: .9em; margin-right: .35em; vertical-align: -.1em; border-radius: 3px; border: 1.5px solid var(--ink-2); box-sizing: border-box; }
.c5b-k-freq::before { background: color-mix(in srgb, var(--maroon-ink) 22%, transparent); border-color: var(--maroon-ink); }
.c5b-k-inf::before { background: var(--surface); }
.c5b-k-pru::before { background: var(--sunk); border: 1.5px dashed var(--gray); }
.c5b-k-dia::before { border-radius: 0; transform: rotate(45deg) scale(.8); border-color: var(--ink-blue); }
.c5b-k-dot::before { border-radius: 50%; background: var(--ink-2); border-color: var(--ink-2); transform: scale(.7); }
.c5b-k-flag::before { border-radius: 50%; background: var(--maroon-ink); border-color: var(--maroon-ink); }
.c5b-grid { display: grid; grid-template-columns: 3.4em repeat(10, minmax(0, 1fr)); gap: 2px; font: 600 .74em var(--ui); align-items: center; }
.c5b-grid .c5b-gh { text-align: center; color: var(--ink-2); font-weight: 700; }
.c5b-grid button { height: 1.55em; border: 1px solid var(--line); border-radius: 3px; background: var(--surface); cursor: pointer; padding: 0; }
.c5b-grid button[aria-pressed="true"] { background: var(--maroon); border-color: var(--maroon); }
.c5b-grid button:focus-visible { outline: 2px solid var(--ink-blue); outline-offset: 1px; }
.c5b-rules { max-height: 8.4em; overflow: auto; border: 1px solid var(--line); border-radius: 6px; }
.c5b-rules table { width: 100%; border-collapse: collapse; font: 500 .76em var(--ui); }
.c5b-rules th { position: sticky; top: 0; background: var(--sunk); text-align: left; padding: .3em .6em; font-weight: 700; color: var(--ink-2); }
.c5b-rules td { padding: .2em .6em; border-top: 1px solid var(--line); font-variant-numeric: tabular-nums; }
.c5b-rules td.c5b-up { color: var(--good); font-weight: 700; }
.c5b-rules td.c5b-dn { color: var(--warn); font-weight: 700; }
.c5b-pair { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .6em; }
.c5b-lab { display: grid; gap: .15em; font: 600 .82em var(--ui); }
.c5b-select { font: 600 1em var(--ui); width: 100%; padding: .35em .5em; border-radius: 6px; border: 1px solid var(--line); background: var(--surface); color: var(--ink); }
.c5b-seg { display: flex; gap: .4em; }
.c5b-seg .btn { flex: 1; }
.c5b-seg .btn[aria-pressed="true"] { background: var(--maroon); border-color: var(--maroon); color: var(--on-maroon); }
.c5b canvas.c5b-click { cursor: crosshair; }
.c5b-tbl { border-collapse: collapse; font: 500 .88em/1.35 var(--ui); margin: .3em 0 1em; background: var(--surface); justify-self: start; }
.c5b-tbl th, .c5b-tbl td { border: 1px solid var(--line); padding: .22em .8em; text-align: left; }
.c5b-tbl th { background: var(--sunk); font-weight: 700; }
.c5b-tbl td.num, .c5b-tbl th.num { text-align: right; font-variant-numeric: tabular-nums; }
html.slides .c5b-tbl { font-size: 1em; }
`;
  if (!document.getElementById('c5b-css')) {
    const st = document.createElement('style');
    st.id = 'c5b-css'; st.textContent = CSS;
    document.head.appendChild(st);
  }
  const motion = () => !G.reducedMotion();
  const col = (v, a) => 'rgba(' + Math.round(v[0]) + ',' + Math.round(v[1]) + ',' + Math.round(v[2]) + ',' + (a == null ? 1 : a) + ')';
  const mix = (p, q, t) => [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, p[2] + (q[2] - p[2]) * t];
  function theme() {
    const t = {
      ink: G.css('--ink'), ink2: G.css('--ink-2'), line: G.css('--line'), sunk: G.css('--sunk'), surface: G.css('--surface'),
      maroon: G.css('--maroon-ink'), blue: G.css('--ink-blue'), good: G.css('--good'), warn: G.css('--warn'), font: G.css('--ui') || 'sans-serif'
    };
    t.I = G.rgb(t.ink); t.I2 = G.rgb(t.ink2); t.S = G.rgb(t.surface); t.K = G.rgb(t.sunk); t.M = G.rgb(t.maroon); t.B = G.rgb(t.blue);
    t.Gd = G.rgb(t.good); t.Wn = G.rgb(t.warn); t.L = G.rgb(t.line);
    t.pal = [t.M, t.B, t.Gd, t.Wn, mix(t.B, t.S, 0.55), t.I2];
    return t;
  }
  // blue -> green -> orange -> maroon ramp for a value in [0, 1]
  function ramp(t, u) {
    const stops = [t.B, t.Gd, t.Wn, t.M], x = Math.max(0, Math.min(0.9999, u)) * 3, i = Math.floor(x);
    return mix(stops[i], stops[i + 1], x - i);
  }
  // Size a canvas (height = width / ratio, capped at capEm em) and return a cleared drawing context.
  // Returns null when the canvas is not laid out, so callers skip drawing.
  function fit(cv, ratio, capEm) {
    if (!cv.offsetParent) return null;
    const w = cv.clientWidth;
    if (!w) return null;
    const fs = parseFloat(getComputedStyle(cv).fontSize) || 16;
    const h = Math.max(40, Math.round(Math.min(w / ratio, fs * (capEm || 19))));
    cv.style.height = h + 'px';
    const A = G.fit(cv);
    A.ctx.clearRect(0, 0, A.w, A.h);
    A.fs = fs;
    return A;
  }
  // isotropic world -> pixel map for the box [x0, x1, y0, y1]
  function isoMap(w, h, b, pad) {
    pad = pad || 0;
    const s = Math.min((w - 2 * pad) / ((b[1] - b[0]) || 1), (h - 2 * pad) / ((b[3] - b[2]) || 1));
    const cx = (b[0] + b[1]) / 2, cy = (b[2] + b[3]) / 2;
    return { s, X: x => w / 2 + (x - cx) * s, Y: y => h / 2 - (y - cy) * s };
  }
  function boundsOf(get, n) {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (let i = 0; i < n; i++) { const p = get(i); if (p[0] < x0) x0 = p[0]; if (p[0] > x1) x1 = p[0]; if (p[1] < y0) y0 = p[1]; if (p[1] > y1) y1 = p[1]; }
    if (x1 - x0 < 1e-9) { x0 -= 0.5; x1 += 0.5; }
    if (y1 - y0 < 1e-9) { y0 -= 0.5; y1 += 0.5; }
    return [x0, x1, y0, y1];
  }
  function dot(c, x, y, r, fill, stroke, lw) {
    c.beginPath(); c.arc(x, y, r, 0, 2 * Math.PI);
    if (fill) { c.fillStyle = fill; c.fill(); }
    if (stroke) { c.lineWidth = lw || 1.5; c.strokeStyle = stroke; c.stroke(); }
  }
  function roundRect(c, x, y, w, h, r) {
    c.beginPath();
    c.moveTo(x + r, y); c.arcTo(x + w, y, x + w, y + h, r); c.arcTo(x + w, y + h, x, y + h, r);
    c.arcTo(x, y + h, x, y, r); c.arcTo(x, y, x + w, y, r); c.closePath();
  }
  function text(c, t, s, x, y, color, size, align, weight) {
    c.font = (weight || 600) + ' ' + Math.max(8, Math.round(size)) + 'px ' + t.font;
    c.textAlign = align || 'left'; c.textBaseline = 'middle'; c.fillStyle = color;
    c.fillText(s, x, y);
    c.textAlign = 'left';
  }
  // requestAnimationFrame loop that stops when the widget is hidden or tick() returns false
  function makeLoop(el, tick, onStop) {
    let raf = 0;
    const stop = () => { if (raf) cancelAnimationFrame(raf); raf = 0; if (onStop) onStop(); };
    const frame = () => {
      raf = 0;
      if (el.offsetParent === null || tick() === false) return stop();
      raf = requestAnimationFrame(frame);
    };
    return { start() { if (!raf) raf = requestAnimationFrame(frame); }, stop, get running() { return raf !== 0; } };
  }
  function onWidth(el, fn) {
    if (!window.ResizeObserver) return { disconnect() {} };
    let last = -1;
    const ro = new ResizeObserver(() => { const w = el.clientWidth; if (w !== last) { last = w; fn(); } });
    ro.observe(el);
    return ro;
  }
  const inkActive = () => !!(window.Ink && window.Ink.tool);
  const pct = v => (100 * v).toFixed(1) + '%';
  const pct0 = v => Math.round(100 * v) + '%';

  /* =====================================================================
     c5apriori: the itemset lattice, level by level, and the rules it yields
     ===================================================================== */
  W.c5apriori = function (el) {
    const id = 'c5b' + (++uid), items = AP_ITEMS, nI = items.length, N = AP_DEFAULT.length, ALL = (1 << nI) - 1;
    let baskets = AP_DEFAULT.slice(), upto = nI, res = null, rules = [];
    const names = m => items.filter((_, i) => (m >> i) & 1).join(', ');
    const ini = m => items.filter((_, i) => (m >> i) & 1).map(s => s[0]).join('');
    const key = m => items.map((_, i) => ((m >> i) & 1 ? String.fromCharCode(97 + i) : '')).join('');
    const rows = [];
    for (let k = 1; k <= nI; k++) {
      const row = [];
      for (let m = 1; m <= ALL; m++) if (popcount(m) === k) row.push(m);
      row.sort((a, b) => (key(a) < key(b) ? -1 : 1));
      rows.push(row);
    }
    let grid = '<span></span>';
    for (let b = 0; b < N; b++) grid += `<span class="c5b-gh">${b + 1}</span>`;
    items.forEach((it, i) => {
      grid += `<span>${it}</span>`;
      for (let b = 0; b < N; b++) grid += `<button type="button" data-i="${i}" data-b="${b}" aria-pressed="false" aria-label="${it} in basket ${b + 1}"></button>`;
    });
    el.classList.add('c5b');
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'Apriori'}</b><span class="c5b-hint">Each numbered column is one basket. Click a cell to add or remove an item, then move the two thresholds.</span></div>
      <div class="bench-b">
        <div class="c5b-stack">
          <canvas aria-label="Lattice of all 31 itemsets, one row per itemset size, colored by what Apriori did with each"></canvas>
          <div class="c5b-legend"><span class="c5b-k c5b-k-freq">frequent</span><span class="c5b-k c5b-k-inf">counted, too rare</span><span class="c5b-k c5b-k-pru">pruned, never counted</span></div>
          <div class="c5b-rules" tabindex="0" role="region" aria-label="Association rules that pass both thresholds"></div>
        </div>
        <div class="panel">
          <div class="c5b-grid" role="group" aria-label="Items (rows) in baskets 1 to ${N} (columns)">${grid}</div>
          <div class="ctl"><div class="r"><label for="${id}s">Minimum support</label><output></output></div><input id="${id}s" type="range" min="0.1" max="0.8" step="0.1" value="0.3"></div>
          <div class="ctl"><div class="r"><label for="${id}c">Minimum confidence</label><output></output></div><input id="${id}c" type="range" min="0.1" max="1" step="0.05" value="0.6"></div>
          <div class="btns"><button type="button" class="btn primary" data-a="step">Next level</button><button type="button" class="btn" data-a="all">Show all</button><button type="button" class="btn" data-a="reset">Reset baskets</button></div>
          <div class="metrics"><div><span>Frequent</span><b>–</b></div><div><span>Counted</span><b>–</b></div><div><span>Pruned</span><b>–</b></div></div>
          <div class="c5b-note" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s);
    const cv = $('canvas'), sup = $('#' + id + 's'), conf = $('#' + id + 'c'), outs = el.querySelectorAll('.ctl output');
    const cells = [...el.querySelectorAll('.c5b-grid button')], M = el.querySelectorAll('.metrics b'), note = $('.c5b-note'), rulesBox = $('.c5b-rules');
    const minCount = () => Math.max(1, Math.round(+sup.value * N));
    function compute() {
      res = apriori(baskets, nI, minCount());
      rules = apRules(baskets, nI, res, +conf.value);
    }
    function renderText() {
      const mc = minCount(), counted = res.count.filter(c => c !== null).length, nFreq = res.state.filter(s => s === 'frequent').length;
      outs[0].textContent = (+sup.value).toFixed(2) + ' (' + mc + ' of ' + N + ')';
      outs[1].textContent = (+conf.value).toFixed(2);
      cells.forEach(b => b.setAttribute('aria-pressed', String(!!((baskets[+b.dataset.b] >> +b.dataset.i) & 1))));
      M[0].textContent = nFreq; M[1].textContent = counted; M[2].textContent = ALL - counted;
      let h = '<table><thead><tr><th>Rule</th><th>Support</th><th>Confidence</th><th>Lift</th></tr></thead><tbody>';
      if (!rules.length) h += '<tr><td colspan="4">No rule passes both thresholds.</td></tr>';
      rules.forEach(r => {
        const cls = r.lift > 1.05 ? 'c5b-up' : r.lift < 0.95 ? 'c5b-dn' : '';
        h += `<tr><td>${names(r.a)} → ${names(r.c)}</td><td>${r.support.toFixed(2)}</td><td>${r.confidence.toFixed(2)}</td><td class="${cls}">${r.lift.toFixed(2)}</td></tr>`;
      });
      rulesBox.innerHTML = h + '</tbody></table>';
      if (upto >= nI) {
        note.innerHTML = `<b>${nFreq}</b> frequent itemsets, <b>${rules.length}</b> rules. Support was counted for ${counted} of the ${ALL} itemsets; ${ALL - counted} were pruned unseen.`;
      } else {
        const lv = res.levels[upto - 1];
        note.innerHTML = lv
          ? `<b>Level ${upto}.</b> ${lv.candidates.length} candidate${lv.candidates.length === 1 ? '' : 's'} of size ${upto} counted, ${lv.frequent.length} frequent. ` + (lv.frequent.length > 1 ? `Only those are joined into candidates of size ${upto + 1}.` : 'Nothing is left to join: stop.')
          : `<b>Level ${upto}.</b> No candidates are left, so the algorithm has stopped.`;
      }
    }
    function draw() {
      renderText();
      const A = fit(cv, 2.3, 14);
      if (!A) return;
      const c = A.ctx, t = theme(), left = A.fs * 1.9, rowH = A.h / nI, pos = {};
      rows.forEach((row, r) => {
        const slot = (A.w - left - 4) / row.length;
        row.forEach((m, i) => { pos[m] = { x: left + slot * (i + 0.5), y: rowH * (r + 0.5), w: Math.min(slot - 4, A.fs * (1.5 + 0.55 * (r + 1))) }; });
      });
      const nh = Math.min(rowH * 0.7, A.fs * 1.9), shown = m => popcount(m) <= upto;
      // edges: each itemset to its subsets one level up
      rows.forEach((row, r) => {
        if (!r) return;
        row.forEach(m => {
          for (let i = 0; i < nI; i++) {
            if (!((m >> i) & 1)) continue;
            const p = m & ~(1 << i), both = shown(m) && res.state[m] === 'frequent' && res.state[p] === 'frequent';
            c.strokeStyle = both ? col(t.M, 0.6) : col(t.L, shown(m) ? 0.9 : 0.45);
            c.lineWidth = both ? 1.4 : 1;
            c.beginPath(); c.moveTo(pos[p].x, pos[p].y + nh / 2); c.lineTo(pos[m].x, pos[m].y - nh / 2); c.stroke();
          }
        });
      });
      rows.forEach((row, r) => {
        text(c, t, 'k=' + (r + 1), 3, rowH * (r + 0.5), t.ink2, A.fs * 0.62);
        row.forEach(m => {
          const p = pos[m], st = shown(m) ? res.state[m] : 'later', x = p.x - p.w / 2, y = p.y - nh / 2;
          roundRect(c, x, y, p.w, nh, Math.min(5, nh / 3));
          c.setLineDash([]);
          if (st === 'frequent') { c.fillStyle = t.surface; c.fill(); c.fillStyle = col(t.M, 0.2); c.fill(); c.strokeStyle = t.maroon; c.lineWidth = 1.8; }
          else if (st === 'infrequent') { c.fillStyle = t.surface; c.fill(); c.strokeStyle = t.ink2; c.lineWidth = 1.2; }
          else if (st === 'pruned') { c.fillStyle = t.sunk; c.fill(); c.strokeStyle = col(t.I2, 0.6); c.lineWidth = 1; c.setLineDash([3, 3]); }
          else { c.fillStyle = t.surface; c.fill(); c.strokeStyle = col(t.L, 1); c.lineWidth = 1; c.setLineDash([1, 3]); }
          c.stroke(); c.setLineDash([]);
          const counted = st === 'frequent' || st === 'infrequent';
          const tc = st === 'frequent' ? t.ink : st === 'infrequent' ? t.ink2 : col(t.I2, st === 'pruned' ? 0.7 : 0.45);
          text(c, t, ini(m), p.x, p.y - (counted ? nh * 0.19 : 0), tc, Math.min(A.fs * 0.68, p.w / (0.72 * Math.max(2.2, popcount(m)))), 'center', 700);
          if (counted) text(c, t, res.count[m] + '/' + N, p.x, p.y + nh * 0.24, st === 'frequent' ? t.maroon : t.ink2, A.fs * 0.55, 'center', 600);
        });
      });
    }
    const update = () => { compute(); draw(); };
    cells.forEach(b => b.addEventListener('click', () => { baskets[+b.dataset.b] ^= 1 << +b.dataset.i; update(); }));
    sup.addEventListener('input', update); conf.addEventListener('input', update);
    $('[data-a=step]').onclick = () => { upto = upto >= nI ? 1 : upto + 1; if (upto > res.levels.length + 1) upto = nI; draw(); };
    $('[data-a=all]').onclick = () => { upto = nI; draw(); };
    $('[data-a=reset]').onclick = () => { baskets = AP_DEFAULT.slice(); upto = nI; update(); };
    const ro = onWidth(el, draw);
    compute(); draw();
    return { redraw: draw, onSlide: draw, destroy() { ro.disconnect(); } };
  };

  /* =====================================================================
     c5scree: PCA of 300 small digit images; reconstruction and the scree plot
     ===================================================================== */
  let DIG = null;
  function digits() {
    if (!DIG) {
      const D = digitData(300, 11), P = pcaFit(D.X), n = D.X.length, d = 64;
      const ratio = P.values.map(v => v / P.total), cum = [0], err = [];
      for (let j = 0; j < d; j++) cum.push(cum[j] + ratio[j]);
      for (let k = 0; k <= d; k++) err.push(P.values.slice(k).reduce((s, v) => s + v, 0) * (n - 1) / n);
      DIG = { X: D.X, labels: D.labels, P, Z: pcaScores(D.X, P, d), ratio, cum, err, n, d };
    }
    return DIG;
  }
  W.c5scree = function (el) {
    const id = 'c5b' + (++uid), D = digits(), COLS = 8;
    let pick = [0, 1, 2, 3, 4, 5, 6, 7], shuffles = 0;
    el.classList.add('c5b');
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'PCA and the scree plot'}</b><span class="c5b-hint">${D.n} images of ${D.d} pixels each. How many components do you need before the digits are readable?</span></div>
      <div class="bench-b">
        <div class="c5b-stack"><canvas class="c5b-img" aria-label="Top row: original images. Middle row: reconstructions from the chosen number of components. Bottom row: the first eight principal components drawn as images."></canvas></div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="${id}k">Components kept, k</label><output></output></div><input id="${id}k" type="range" min="0" max="${D.d}" step="1" value="8"></div>
          <div><div class="mini">Scree plot: share of variance per component (bars) and running total (line)</div><canvas class="c5b-scree" aria-label="Scree plot with cumulative explained variance"></canvas></div>
          <div class="metrics"><div><span>Variance kept</span><b>–</b></div><div><span>Mean sq. error</span><b>–</b></div><div><span>Numbers stored</span><b>–</b></div></div>
          <div class="btns"><button type="button" class="btn" data-a="new">Other samples</button><button type="button" class="btn" data-a="k90">Jump to 90% variance</button></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s);
    const cvI = $('.c5b-img'), cvS = $('.c5b-scree'), kIn = $('#' + id + 'k'), out = $('.ctl output'), M = el.querySelectorAll('.metrics b');
    const K = () => +kIn.value;
    function image(c, x, y, size, vals, color) {
      const px = size / 8;
      for (let j = 0; j < 8; j++) for (let i = 0; i < 8; i++) {
        c.fillStyle = color(vals[j * 8 + i]);
        c.fillRect(Math.floor(x + i * px), Math.floor(y + j * px), Math.ceil(px), Math.ceil(px));
      }
    }
    function drawImages(t) {
      if (!cvI.offsetParent || !cvI.clientWidth) return;
      const fs = parseFloat(getComputedStyle(cvI).fontSize) || 16, w = cvI.clientWidth;
      const gap = fs * 0.35, lab = fs * 1.15, cell = (w - gap * (COLS - 1)) / COLS, need = 3 * (lab + cell) + 2;
      const A = fit(cvI, w / need, 40);
      if (!A) return;
      const c = A.ctx, k = K(), gray = v => col(mix(t.S, t.I, Math.max(0, Math.min(1, v))));
      const rowY = r => r * (lab + cell) + lab;
      text(c, t, 'Original images', 2, lab * 0.5, t.ink2, fs * 0.68, 'left', 700);
      text(c, t, 'Rebuilt from ' + k + (k === 1 ? ' component' : ' components') + ' plus the mean image', 2, (lab + cell) + lab * 0.5, t.maroon, fs * 0.68, 'left', 700);
      text(c, t, 'Components 1 to ' + COLS + ' as images (faded = not used)', 2, 2 * (lab + cell) + lab * 0.5, t.ink2, fs * 0.68, 'left', 700);
      pick.forEach((s, i) => {
        const x = i * (cell + gap);
        image(c, x, rowY(0), cell, D.X[s], gray);
        image(c, x, rowY(1), cell, pcaReconstruct(D.Z[s], D.P, k), gray);
        c.strokeStyle = t.line; c.lineWidth = 1;
        c.strokeRect(x + 0.5, rowY(0) + 0.5, cell - 1, cell - 1); c.strokeRect(x + 0.5, rowY(1) + 0.5, cell - 1, cell - 1);
      });
      for (let j = 0; j < COLS; j++) {
        const v = D.P.components[j], x = j * (cell + gap);
        let mx = 1e-9;
        for (let q = 0; q < 64; q++) mx = Math.max(mx, Math.abs(v[q]));
        c.globalAlpha = j < k ? 1 : 0.3;
        image(c, x, rowY(2), cell, v, a => col(mix(t.S, a >= 0 ? t.M : t.B, Math.min(1, Math.abs(a) / mx))));
        c.globalAlpha = 1;
        c.strokeStyle = j < k ? t.maroon : t.line; c.lineWidth = j < k ? 1.5 : 1;
        c.strokeRect(x + 0.5, rowY(2) + 0.5, cell - 1, cell - 1);
      }
    }
    function drawScree(t) {
      const A = fit(cvS, 2.3, 10);
      if (!A) return;
      const c = A.ctx, k = K(), pl = A.fs * 2.1, pr = A.fs * 2.5, pt = A.fs * 0.7, pb = A.fs * 1.5;
      const pw = A.w - pl - pr, ph = A.h - pt - pb, bw = pw / D.d, X = j => pl + j * bw, Yc = v => pt + (1 - v) * ph, top = D.ratio[0];
      c.lineWidth = 1;
      [0.5, 0.9, 1].forEach(v => {
        c.strokeStyle = col(t.L, 0.9); c.setLineDash(v === 0.9 ? [4, 3] : []);
        c.beginPath(); c.moveTo(pl, Yc(v) + 0.5); c.lineTo(pl + pw, Yc(v) + 0.5); c.stroke();
        text(c, t, Math.round(v * 100) + '%', pl + pw + 4, Yc(v), t.blue, A.fs * 0.62);
      });
      c.setLineDash([]);
      c.strokeStyle = t.ink2; c.beginPath(); c.moveTo(pl, pt); c.lineTo(pl, pt + ph); c.lineTo(pl + pw, pt + ph); c.stroke();
      text(c, t, pct(top).replace('.0', ''), pl - 4, pt + 2, t.maroon, A.fs * 0.62, 'right');
      text(c, t, '0', pl - 4, pt + ph, t.ink2, A.fs * 0.62, 'right');
      [1, 16, 32, 48, 64].forEach(j => text(c, t, String(j), X(j - 0.5), pt + ph + A.fs * 0.55, t.ink2, A.fs * 0.6, 'center'));
      text(c, t, 'component', pl + pw / 2, A.h - A.fs * 0.3, t.ink2, A.fs * 0.6, 'center');
      for (let j = 0; j < D.d; j++) {
        const bh = D.ratio[j] / top * ph;
        c.fillStyle = j < k ? t.maroon : col(t.I2, 0.45);
        c.fillRect(X(j) + 0.5, pt + ph - bh, Math.max(1, bw - 1), bh);
      }
      c.strokeStyle = t.blue; c.lineWidth = 2; c.beginPath();
      for (let j = 0; j <= D.d; j++) { const x = X(j), y = Yc(D.cum[j]); j ? c.lineTo(x, y) : c.moveTo(x, y); }
      c.stroke();
      c.strokeStyle = t.ink; c.lineWidth = 1; c.setLineDash([3, 3]);
      c.beginPath(); c.moveTo(X(k), pt); c.lineTo(X(k), pt + ph); c.stroke(); c.setLineDash([]);
      dot(c, X(k), Yc(D.cum[k]), A.fs * 0.28, t.blue, t.surface, 1.5);
    }
    function draw() {
      const k = K();
      out.textContent = k + ' of ' + D.d;
      M[0].textContent = pct(D.cum[k]); M[1].textContent = D.err[k].toFixed(3); M[2].textContent = k + ' / ' + D.d;
      const t = theme();
      drawImages(t); drawScree(t);
    }
    kIn.addEventListener('input', draw);
    $('[data-a=new]').onclick = () => {
      const r = mulberry32(100 + (++shuffles));
      pick = pick.map(() => Math.floor(r() * D.n));
      draw();
    };
    $('[data-a=k90]').onclick = () => { let k = 0; while (k < D.d && D.cum[k] < 0.9) k++; kIn.value = k; draw(); };
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, destroy() { ro.disconnect(); } };
  };

  /* =====================================================================
     c5tsne: exact t-SNE on about 200 points, beside the PCA projection of the same data
     ===================================================================== */
  const TS_KINDS = {
    clusters: { name: 'Six clusters in 10-D', note: 'Six groups in 10-D. Color is the true group, which neither method sees.' },
    unequal: { name: 'Unequal clusters in 10-D', note: 'True spreads: 0.4, 2 and 1. The third group is six times farther from the first than the second is.' },
    roll: { name: 'Rolled-up sheet in 3-D', note: 'A sheet rolled up in 3-D. Color runs along the sheet.' }
  };
  W.c5tsne = function (el) {
    const id = 'c5b' + (++uid);
    let kind = TS_KINDS[el.dataset.kind] ? el.dataset.kind : 'clusters', seed = 1, data, n, D2, pcaY, pcaInfo, P, st, hist = [], kept = 0;
    el.classList.add('c5b');
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 't-SNE'}</b><span class="c5b-hint">Same data, two pictures. Change the perplexity or the seed and see which features of the t-SNE picture survive.</span></div>
      <div class="bench-b">
        <div class="c5b-stack">
          <div class="c5b-pair">
            <div><div class="mini c5b-cp">PCA projection</div><canvas class="c5b-pca" aria-label="PCA projection of the data onto its first two principal components"></canvas></div>
            <div><div class="mini c5b-ct">t-SNE embedding</div><canvas class="c5b-ts" aria-label="t-SNE embedding of the same data"></canvas></div>
          </div>
          <div class="c5b-note" aria-live="polite"></div>
        </div>
        <div class="panel">
          <label class="c5b-lab" for="${id}d">Data<select class="c5b-select" id="${id}d">${Object.keys(TS_KINDS).map(k => `<option value="${k}">${TS_KINDS[k].name}</option>`).join('')}</select></label>
          <div class="ctl"><div class="r"><label for="${id}p">Perplexity</label><output></output></div><input id="${id}p" type="range" min="2" max="60" step="1" value="20"></div>
          <div class="btns"><button type="button" class="btn primary" data-a="play">Play</button><button type="button" class="btn" data-a="step">Step</button><button type="button" class="btn" data-a="reset">Reset</button><button type="button" class="btn" data-a="seed">New seed</button></div>
          <div class="metrics"><div><span>Iteration</span><b>–</b></div><div><span>KL divergence</span><b>–</b></div><div><span>Neighbors kept</span><b>–</b></div></div>
          <div class="notes-only"><div class="mini">KL divergence against iteration (the first ${TSNE.exagIters} use exaggerated attraction)</div><canvas class="c5b-kl" aria-label="KL divergence against iteration"></canvas></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s);
    const cvP = $('.c5b-pca'), cvT = $('.c5b-ts'), cvK = $('.c5b-kl'), sel = $('#' + id + 'd'), perp = $('#' + id + 'p');
    const out = $('.ctl output'), M = el.querySelectorAll('.metrics b'), note = $('.c5b-note'), playBtn = $('[data-a=play]');
    function load() {
      data = tsneData(kind, 4); n = data.X.length; D2 = sqDists(data.X);
      const P0 = pcaFit(data.X), Z = pcaScores(data.X, P0, 2);
      pcaY = new Float64Array(2 * n);
      Z.forEach((z, i) => { pcaY[2 * i] = z[0]; pcaY[2 * i + 1] = z[1]; });
      pcaInfo = { evr: (P0.values[0] + P0.values[1]) / P0.total, kept: knnKept(D2, pcaY, n, 10) };
    }
    const affinities = () => { P = tsneP(D2, n, +perp.value).P; };
    const reset = () => { st = tsneInit(n, seed); hist = []; kept = knnKept(D2, st.Y, n, 10); };
    function advance(k) {
      for (let i = 0; i < k && st.iter < TSNE.total; i++) hist.push(tsneStep(st, P));
      kept = knnKept(D2, st.Y, n, 10);
    }
    function scatter(cv, Y, t) {
      const A = fit(cv, 1, 16);
      if (!A) return;
      const c = A.ctx, b = boundsOf(i => [Y[2 * i], Y[2 * i + 1]], n), m = isoMap(A.w, A.h, b, A.fs * 0.8), r = Math.max(2.2, A.fs * 0.2);
      for (let i = 0; i < n; i++) {
        const v = kind === 'roll' ? ramp(t, data.shade[i]) : t.pal[data.labels[i] % t.pal.length];
        dot(c, m.X(Y[2 * i]), m.Y(Y[2 * i + 1]), r, col(v, 0.9), col(t.S, 0.9), 0.8);
      }
    }
    function drawKL(t) {
      const A = fit(cvK, 3.2, 8);
      if (!A) return;
      const c = A.ctx, pl = A.fs * 2, pb = A.fs * 1.1, pw = A.w - pl - 6, ph = A.h - pb - 6;
      const hi = Math.max(1e-6, ...hist), X = i => pl + i / TSNE.total * pw, Y = v => 6 + (1 - v / hi) * ph;
      c.strokeStyle = t.ink2; c.lineWidth = 1; c.beginPath(); c.moveTo(pl, 6); c.lineTo(pl, 6 + ph); c.lineTo(pl + pw, 6 + ph); c.stroke();
      c.strokeStyle = col(t.L, 1); c.setLineDash([3, 3]); c.beginPath(); c.moveTo(X(TSNE.exagIters), 6); c.lineTo(X(TSNE.exagIters), 6 + ph); c.stroke(); c.setLineDash([]);
      text(c, t, hi.toFixed(1), pl - 4, 10, t.ink2, A.fs * 0.6, 'right'); text(c, t, '0', pl - 4, 6 + ph, t.ink2, A.fs * 0.6, 'right');
      text(c, t, '0', pl, A.h - A.fs * 0.45, t.ink2, A.fs * 0.6, 'center'); text(c, t, String(TSNE.total), pl + pw, A.h - A.fs * 0.45, t.ink2, A.fs * 0.6, 'right');
      if (hist.length < 2) return;
      c.strokeStyle = t.maroon; c.lineWidth = 2; c.beginPath();
      hist.forEach((v, i) => (i ? c.lineTo(X(i), Y(v)) : c.moveTo(X(i), Y(v))));
      c.stroke();
    }
    function draw() {
      out.textContent = perp.value;
      M[0].textContent = st.iter + ' / ' + TSNE.total;
      M[1].textContent = hist.length ? hist[hist.length - 1].toFixed(3) : '–';
      M[2].textContent = pct0(kept);
      $('.c5b-cp').textContent = 'PCA projection · keeps ' + pct0(pcaInfo.evr) + ' of the variance';
      $('.c5b-ct').textContent = 't-SNE embedding · seed ' + seed;
      note.innerHTML = TS_KINDS[kind].note + ' <b>Neighbors kept:</b> PCA ' + pct0(pcaInfo.kept) + ', t-SNE ' + pct0(kept) + '.';
      const t = theme();
      scatter(cvP, pcaY, t); scatter(cvT, st.Y, t);
      if (cvK.offsetParent) drawKL(t);
    }
    const loop = makeLoop(el, () => { advance(4); draw(); return st.iter < TSNE.total; }, () => { playBtn.textContent = 'Play'; });
    function play() {
      if (loop.running) return loop.stop();
      if (st.iter >= TSNE.total) reset();
      if (!motion()) { advance(TSNE.total); return draw(); }
      playBtn.textContent = 'Pause';
      draw();
      loop.start();
    }
    function restart(run) { loop.stop(); reset(); if (run && motion()) play(); else { if (run) advance(TSNE.total); draw(); } }
    sel.addEventListener('change', () => { kind = sel.value; loop.stop(); load(); affinities(); restart(true); });
    perp.addEventListener('input', () => { loop.stop(); affinities(); reset(); draw(); });
    perp.addEventListener('change', () => restart(true));
    playBtn.onclick = play;
    $('[data-a=step]').onclick = () => { loop.stop(); if (st.iter >= TSNE.total) reset(); advance(10); draw(); };
    $('[data-a=reset]').onclick = () => restart(false);
    $('[data-a=seed]').onclick = () => { seed++; restart(true); };
    sel.value = kind;
    if (+el.dataset.perplexity >= 2 && +el.dataset.perplexity <= 60) perp.value = Math.round(+el.dataset.perplexity);
    load(); affinities(); reset(); advance(TSNE.total);
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, play() { if (!loop.running) { reset(); play(); } }, destroy() { loop.stop(); ro.disconnect(); } };
  };

  /* =====================================================================
     c5ae: a 2 -> 6 -> 1 -> 6 -> 2 autoencoder trained live, against the PCA line
     ===================================================================== */
  const AE = { H: 6, lr: 0.01, total: 1500, perFrame: 15 };
  const AE_KINDS = { arc: 'Arc', s: 'S-curve', line: 'Straight line' };
  W.c5ae = function (el) {
    const id = 'c5b' + (++uid);
    let kind = AE_KINDS[el.dataset.kind] ? el.dataset.kind : 'arc', linear = el.dataset.layers === 'linear', seed = 1, X, pca, T;
    el.classList.add('c5b');
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'Autoencoder'}</b><span class="c5b-hint">Every point is squeezed to one number and rebuilt. Maroon: where the autoencoder puts the rebuilt points. Dashed blue: the PCA line.</span></div>
      <div class="bench-b">
        <div class="c5b-stack"><canvas class="c5b-main" aria-label="Data points, the PCA line, and the curve of reconstructions produced by the autoencoder"></canvas></div>
        <div class="panel">
          <div><div class="mini">Hidden layers</div><div class="c5b-seg"><button type="button" class="btn" data-m="tanh" aria-pressed="true">tanh (nonlinear)</button><button type="button" class="btn" data-m="linear" aria-pressed="false">Linear</button></div></div>
          <label class="c5b-lab" for="${id}d">Shape of the data<select class="c5b-select" id="${id}d">${Object.keys(AE_KINDS).map(k => `<option value="${k}">${AE_KINDS[k]}</option>`).join('')}</select></label>
          <div class="btns"><button type="button" class="btn primary" data-a="play">Play</button><button type="button" class="btn" data-a="step">Step</button><button type="button" class="btn" data-a="reset">Reset</button><button type="button" class="btn" data-a="seed">New weights</button></div>
          <div class="metrics"><div><span>Step</span><b>–</b></div><div><span>AE error</span><b>–</b></div><div><span>PCA error</span><b>–</b></div></div>
          <div><div class="mini">Reconstruction error against training step (log scale)</div><canvas class="c5b-loss" aria-label="Reconstruction error against training step, with the PCA error as a dashed line"></canvas></div>
          <div class="c5b-note notes-only" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s);
    const cv = $('.c5b-main'), cvL = $('.c5b-loss'), sel = $('#' + id + 'd'), M = el.querySelectorAll('.metrics b'), note = $('.c5b-note'), playBtn = $('[data-a=play]');
    const segs = [...el.querySelectorAll('.c5b-seg .btn')];
    const loadData = () => { X = aeData(kind, 1); pca = pcaLineError(X); };
    const fresh = () => { T = aeTrainer(AE.H, X, linear, seed, AE.lr); };
    function drawMain(t) {
      const A = fit(cv, 1.45, 18);
      if (!A) return;
      const c = A.ctx, b = boundsOf(i => X[i], X.length), m = isoMap(A.w, A.h, [b[0] - 0.5, b[1] + 0.5, b[2] - 0.5, b[3] + 0.5]);
      const v = pca.P.components[0], mu = pca.P.mean;
      let s0 = Infinity, s1 = -Infinity, z0 = Infinity, z1 = -Infinity;
      const zs = X.map(p => aeEncode(T.p, AE.H, p, linear));
      X.forEach((p, i) => { const s = (p[0] - mu[0]) * v[0] + (p[1] - mu[1]) * v[1]; s0 = Math.min(s0, s); s1 = Math.max(s1, s); z0 = Math.min(z0, zs[i]); z1 = Math.max(z1, zs[i]); });
      c.strokeStyle = t.blue; c.lineWidth = 2; c.setLineDash([7, 5]);
      c.beginPath(); c.moveTo(m.X(mu[0] + (s0 - 0.3) * v[0]), m.Y(mu[1] + (s0 - 0.3) * v[1])); c.lineTo(m.X(mu[0] + (s1 + 0.3) * v[0]), m.Y(mu[1] + (s1 + 0.3) * v[1])); c.stroke();
      c.setLineDash([]);
      c.strokeStyle = col(t.M, 0.35); c.lineWidth = 1;
      X.forEach((p, i) => { const q = aeDecode(T.p, AE.H, zs[i], linear); c.beginPath(); c.moveTo(m.X(p[0]), m.Y(p[1])); c.lineTo(m.X(q[0]), m.Y(q[1])); c.stroke(); });
      c.strokeStyle = t.maroon; c.lineWidth = 2.6; c.lineJoin = 'round'; c.beginPath();
      for (let i = 0; i <= 120; i++) { const q = aeDecode(T.p, AE.H, z0 + (z1 - z0) * i / 120, linear); i ? c.lineTo(m.X(q[0]), m.Y(q[1])) : c.moveTo(m.X(q[0]), m.Y(q[1])); }
      c.stroke();
      const r = Math.max(2.5, A.fs * 0.2);
      X.forEach(p => dot(c, m.X(p[0]), m.Y(p[1]), r, t.ink2, t.surface, 1));
    }
    function drawLoss(t) {
      const A = fit(cvL, 3.6, 7);
      if (!A) return;
      const c = A.ctx, pl = A.fs * 2.6, pb = A.fs * 1.1, pw = A.w - pl - 6, ph = A.h - pb - 6, h = T.history;
      const lo = Math.log10(Math.max(1e-4, Math.min(pca.error, Math.min(...h)) * 0.6)), hi = Math.log10(Math.max(...h, pca.error) * 1.3);
      const Xp = i => pl + i / AE.total * pw, Yp = v => 6 + (1 - (Math.log10(Math.max(v, 1e-6)) - lo) / (hi - lo || 1)) * ph;
      c.strokeStyle = t.ink2; c.lineWidth = 1; c.beginPath(); c.moveTo(pl, 6); c.lineTo(pl, 6 + ph); c.lineTo(pl + pw, 6 + ph); c.stroke();
      for (let e = Math.ceil(lo); e <= Math.floor(hi); e++) {
        const y = Yp(Math.pow(10, e));
        c.strokeStyle = col(t.L, 0.9); c.beginPath(); c.moveTo(pl, y); c.lineTo(pl + pw, y); c.stroke();
        text(c, t, e === 0 ? '1' : String(Math.pow(10, e)), pl - 4, y, t.ink2, A.fs * 0.58, 'right');
      }
      text(c, t, '0', pl, A.h - A.fs * 0.45, t.ink2, A.fs * 0.6, 'center'); text(c, t, String(AE.total), pl + pw, A.h - A.fs * 0.45, t.ink2, A.fs * 0.6, 'right');
      c.strokeStyle = t.blue; c.lineWidth = 1.6; c.setLineDash([6, 4]); c.beginPath(); c.moveTo(pl, Yp(pca.error)); c.lineTo(pl + pw, Yp(pca.error)); c.stroke(); c.setLineDash([]);
      text(c, t, 'PCA', pl + pw - 2, Yp(pca.error) - A.fs * 0.5, t.blue, A.fs * 0.6, 'right');
      c.strokeStyle = t.maroon; c.lineWidth = 2; c.beginPath();
      h.forEach((v, i) => (i ? c.lineTo(Xp(i), Yp(v)) : c.moveTo(Xp(i), Yp(v))));
      c.stroke();
    }
    function draw() {
      M[0].textContent = T.step; M[1].textContent = T.loss.toFixed(4); M[2].textContent = pca.error.toFixed(4);
      segs.forEach(b => b.setAttribute('aria-pressed', String((b.dataset.m === 'linear') === linear)));
      note.innerHTML = linear
        ? 'With <b>linear</b> layers the network can only produce a straight line. The best straight line is the PCA line, so the error falls to the PCA error and stops there.'
        : 'With <b>tanh</b> layers the decoder can bend its line into a curve, so the error can fall below what any straight line achieves.';
      const t = theme();
      drawMain(t); drawLoss(t);
    }
    const loop = makeLoop(el, () => { T.advance(Math.min(AE.perFrame, AE.total - T.step)); draw(); return T.step < AE.total; }, () => { playBtn.textContent = 'Play'; });
    function play() {
      if (loop.running) return loop.stop();
      if (T.step >= AE.total) fresh();
      if (!motion()) { T.advance(AE.total - T.step); return draw(); }
      playBtn.textContent = 'Pause';
      draw();
      loop.start();
    }
    function restart(run) { loop.stop(); fresh(); if (run && motion()) play(); else { if (run) T.advance(AE.total); draw(); } }
    segs.forEach(b => b.addEventListener('click', () => { linear = b.dataset.m === 'linear'; restart(true); }));
    sel.addEventListener('change', () => { kind = sel.value; loadData(); restart(true); });
    playBtn.onclick = play;
    $('[data-a=step]').onclick = () => { loop.stop(); if (T.step >= AE.total) fresh(); T.advance(Math.min(25, AE.total - T.step)); draw(); };
    $('[data-a=reset]').onclick = () => restart(false);
    $('[data-a=seed]').onclick = () => { seed++; restart(true); };
    sel.value = kind;
    loadData(); fresh(); T.advance(AE.total);
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, play() { if (!loop.running) { fresh(); play(); } }, destroy() { loop.stop(); ro.disconnect(); } };
  };

  /* =====================================================================
     c5anomaly: three anomaly scores on the same planted outliers
     ===================================================================== */
  const AN = {
    z: { name: 'z-score', label: 'Flag if largest |z| is at least', min: 0.5, max: 5, step: 0.05, def: 2.5, digits: 2 },
    knn: { name: 'k-NN distance', label: 'Flag if distance is at least', min: 0.1, max: 4, step: 0.05, def: 1, digits: 2 },
    iso: { name: 'Isolation forest', label: 'Flag if score is at least', min: 0.35, max: 0.8, step: 0.005, def: 0.6, digits: 3 }
  };
  W.c5anomaly = function (el) {
    const id = 'c5b' + (++uid), BOX = [-5.7, 6.1, -4.3, 4.6];
    let seed = 2, method = AN[el.dataset.method] ? el.dataset.method : 'z', data, scores, forest, sel = 113, splitSeed = 1, path = null, map = null;
    const thr = { z: AN.z.def, knn: AN.knn.def, iso: AN.iso.def };
    el.classList.add('c5b');
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'Anomaly detection'}</b><span class="c5b-hint">Eight outliers were planted among 112 normal points. Pick a method, move the threshold, and click any point to inspect it.</span></div>
      <div class="bench-b">
        <div class="c5b-stack">
          <canvas class="c5b-main c5b-click" aria-label="Scatter plot of the data. Diamonds are planted outliers, filled maroon marks are points the detector flags."></canvas>
          <div class="c5b-legend"><span class="c5b-k c5b-k-dot">normal point</span><span class="c5b-k c5b-k-dia">planted outlier</span><span class="c5b-k c5b-k-flag">flagged by the detector</span></div>
          <div><div class="mini">Scores, highest first (maroon = planted outlier, dashed = threshold)</div><canvas class="c5b-strip" aria-label="Anomaly scores sorted from highest to lowest with the threshold"></canvas></div>
        </div>
        <div class="panel">
          <label class="c5b-lab" for="${id}m">Method<select class="c5b-select" id="${id}m">${Object.keys(AN).map(k => `<option value="${k}">${AN[k].name}</option>`).join('')}</select></label>
          <div class="ctl"><div class="r"><label for="${id}t" class="c5b-tl"></label><output></output></div><input id="${id}t" type="range"></div>
          <div class="ctl c5b-kctl"><div class="r"><label for="${id}k">Neighbor used, k</label><output></output></div><input id="${id}k" type="range" min="1" max="10" step="1" value="5"></div>
          <label class="chk c5b-sctl"><input type="checkbox" id="${id}x" checked> Show the random splits that isolate the selected point</label>
          <div class="metrics"><div><span>Flagged</span><b>–</b></div><div><span>Precision</span><b>–</b></div><div><span>Recall</span><b>–</b></div></div>
          <div class="btns"><button type="button" class="btn c5b-sbtn" data-a="splits">New random splits</button><button type="button" class="btn" data-a="data">New data</button></div>
          <div class="c5b-note" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s);
    const cv = $('.c5b-main'), cvS = $('.c5b-strip'), mSel = $('#' + id + 'm'), tIn = $('#' + id + 't'), kIn = $('#' + id + 'k'), showSplits = $('#' + id + 'x');
    const outs = el.querySelectorAll('.ctl output'), M = el.querySelectorAll('.metrics b'), note = $('.c5b-note');
    function loadData() { data = anomalyData(seed); forest = isoForest(data.X, 100, 7); }
    function score() {
      scores = method === 'z' ? zScores(data.X) : method === 'knn' ? knnScores(data.X, +kIn.value) : forest.scores;
      path = method === 'iso' ? isoSplits(data.X, sel, mulberry32(1000 * sel + splitSeed)) : null;
    }
    function setMethod() {
      const a = AN[method];
      tIn.min = a.min; tIn.max = a.max; tIn.step = a.step; tIn.value = thr[method];
      $('.c5b-tl').textContent = a.label;
      $('.c5b-kctl').hidden = method !== 'knn';
      $('.c5b-sctl').hidden = method !== 'iso';
      $('.c5b-sbtn').hidden = method !== 'iso';
    }
    function drawMain(t) {
      const A = fit(cv, 2.05, 15);
      if (!A) return;
      const c = A.ctx, m = map = isoMap(A.w, A.h, BOX), T = thr[method], r = Math.max(2.6, A.fs * 0.21);
      if (path && showSplits.checked) {
        // shade what each split throws away, then draw the split inside the box it cut
        path.splits.forEach((s, i) => {
          const b = s.box, x0 = m.X(b[0][0]), x1 = m.X(b[0][1]), y0 = m.Y(b[1][1]), y1 = m.Y(b[1][0]);
          c.fillStyle = col(t.I2, 0.13);
          if (s.f === 0) { const xs = m.X(s.s); s.keepLow ? c.fillRect(xs, y0, x1 - xs, y1 - y0) : c.fillRect(x0, y0, xs - x0, y1 - y0); }
          else { const ys = m.Y(s.s); s.keepLow ? c.fillRect(x0, y0, x1 - x0, ys - y0) : c.fillRect(x0, ys, x1 - x0, y1 - ys); }
          c.strokeStyle = t.blue; c.lineWidth = 1.4; c.beginPath();
          if (s.f === 0) { c.moveTo(m.X(s.s), y0); c.lineTo(m.X(s.s), y1); } else { c.moveTo(x0, m.Y(s.s)); c.lineTo(x1, m.Y(s.s)); }
          c.stroke();
          if (i < 9) text(c, t, String(i + 1), s.f === 0 ? m.X(s.s) + 3 : x0 + 3, s.f === 0 ? y0 + A.fs * 0.5 : m.Y(s.s) - A.fs * 0.45, t.blue, A.fs * 0.6, 'left', 700);
        });
        const b = path.box;
        c.strokeStyle = t.maroon; c.lineWidth = 1.6;
        c.strokeRect(m.X(b[0][0]), m.Y(b[1][1]), m.X(b[0][1]) - m.X(b[0][0]), m.Y(b[1][0]) - m.Y(b[1][1]));
      }
      data.X.forEach((p, i) => {
        const x = m.X(p[0]), y = m.Y(p[1]), flag = scores[i] >= T;
        if (data.label[i]) {
          const d = r * 1.75;
          c.beginPath(); c.moveTo(x, y - d); c.lineTo(x + d, y); c.lineTo(x, y + d); c.lineTo(x - d, y); c.closePath();
          c.fillStyle = flag ? t.maroon : t.surface; c.fill();
          c.strokeStyle = flag ? t.maroon : t.blue; c.lineWidth = 2; c.stroke();
        } else if (flag) dot(c, x, y, r * 1.35, t.maroon, t.surface, 1);
        else dot(c, x, y, r, col(t.I2, 0.8), t.surface, 1);
      });
      const p = data.X[sel];
      dot(c, m.X(p[0]), m.Y(p[1]), r * 3.1, null, t.ink, 1.6);
    }
    function drawStrip(t) {
      const A = fit(cvS, 8, 5);
      if (!A) return;
      const c = A.ctx, n = scores.length, a = AN[method], order = scores.map((_, i) => i).sort((i, j) => scores[j] - scores[i]);
      const lo = method === 'iso' ? a.min - 0.03 : 0, hi = Math.max(a.max * 0.7, scores[order[0]]) * 1.05, bw = A.w / n;
      const Y = v => A.h - 2 - Math.max(0, Math.min(1, (v - lo) / (hi - lo))) * (A.h - 6);
      order.forEach((i, rnk) => {
        c.fillStyle = data.label[i] ? t.maroon : col(t.I2, 0.55);
        c.fillRect(rnk * bw + 0.5, Y(scores[i]), Math.max(1, bw - 1), A.h - 2 - Y(scores[i]));
        if (i === sel) { c.fillStyle = t.ink; c.beginPath(); c.moveTo(rnk * bw + bw / 2, Y(scores[i]) - 1); c.lineTo(rnk * bw + bw / 2 - 4, Y(scores[i]) - 7); c.lineTo(rnk * bw + bw / 2 + 4, Y(scores[i]) - 7); c.closePath(); c.fill(); }
      });
      c.strokeStyle = t.ink; c.lineWidth = 1.2; c.setLineDash([5, 4]);
      c.beginPath(); c.moveTo(0, Y(thr[method])); c.lineTo(A.w, Y(thr[method])); c.stroke(); c.setLineDash([]);
    }
    function draw() {
      const a = AN[method], T = thr[method], r = prAt(scores, data.label, T);
      outs[0].textContent = T.toFixed(a.digits); outs[1].textContent = kIn.value;
      M[0].textContent = r.flagged;
      M[1].textContent = r.precision == null ? '–' : r.precision.toFixed(2);
      M[2].textContent = r.recall == null ? '–' : r.recall.toFixed(2);
      const rank = scores.filter(v => v > scores[sel]).length + 1;
      let msg = `<b>Selected point</b> (${data.label[sel] ? 'a planted outlier' : 'a normal point'}): score ${scores[sel].toFixed(a.digits)}, rank ${rank} of ${scores.length}.`;
      if (method === 'iso') {
        const normal = forest.depth.reduce((s, h, i) => s + (data.label[i] ? 0 : h), 0) / data.label.filter(l => !l).length;
        msg += ` This random tree needed <b>${path.splits.length}</b> splits to isolate it. Its average path over 100 trees is ${forest.depth[sel].toFixed(1)}; a normal point averages ${normal.toFixed(1)}.`;
      } else if (r.fn) msg += ` ${r.fn} planted outlier${r.fn === 1 ? ' is' : 's are'} missed at this threshold.`;
      else if (r.fp) msg += ` All eight are caught, with ${r.fp} false alarm${r.fp === 1 ? '' : 's'}.`;
      else msg += ' All eight are caught with no false alarms.';
      note.innerHTML = msg;
      const t = theme();
      drawMain(t); drawStrip(t);
    }
    const update = () => { score(); draw(); };
    mSel.addEventListener('change', () => { method = mSel.value; setMethod(); update(); });
    tIn.addEventListener('input', () => { thr[method] = +tIn.value; draw(); });
    kIn.addEventListener('input', update);
    showSplits.addEventListener('change', draw);
    $('[data-a=splits]').onclick = () => { splitSeed++; update(); };
    $('[data-a=data]').onclick = () => { seed++; loadData(); update(); };
    cv.addEventListener('click', e => {
      if (inkActive() || !map) return;
      const rc = cv.getBoundingClientRect(), px = e.clientX - rc.left, py = e.clientY - rc.top;
      let best = -1, bd = 24 * 24;
      data.X.forEach((p, i) => { const dx = map.X(p[0]) - px, dy = map.Y(p[1]) - py, d = dx * dx + dy * dy; if (d < bd) { bd = d; best = i; } });
      if (best >= 0) { sel = best; update(); }
    });
    mSel.value = method;
    loadData(); setMethod(); score();
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, destroy() { ro.disconnect(); } };
  };
})();
