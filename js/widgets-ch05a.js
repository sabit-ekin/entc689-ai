/* Chapter 5 (Unsupervised machine learning), sections 5.1 to 5.4.
   Widgets:  c5wcss    k-means step by step next to its objective: WCSS after every assign and every update step
             c5elbow   choose k: clusters for k = 1..8, the elbow curve and the mean silhouette
             c5quant   k-means on the colors of a picture (color quantization)
             c5merge   agglomerative clustering one merge at a time, for four linkages, with the dendrogram growing
             c5cut     cut a dendrogram: drag the cut or choose k, see the clusters and the gap at the cut
             c5dbscan  DBSCAN one point at a time: core, border and noise points, clusters flooding through core points
             c5eps     choose eps on the k-distance plot (drag the line) and see the DBSCAN result
             c5soft    two Gaussians on a line: weighted curves, the responsibility of component 1 and the borders
             c5em      EM for a Gaussian mixture in 2-D, one round at a time, with ellipses and the log-likelihood
   The algorithms at the top touch no DOM, so they can be tested in node:
       const L = require('./site/js/widgets-ch05a.js');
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
  // points are arrays of numbers (any dimension)
  function d2(p, q) { let s = 0; for (let i = 0; i < p.length; i++) { const t = p[i] - q[i]; s += t * t; } return s; }
  function assign(X, C) {
    const lab = new Int32Array(X.length);
    for (let i = 0; i < X.length; i++) {
      let b = 0, bd = Infinity;
      for (let j = 0; j < C.length; j++) { const d = d2(X[i], C[j]); if (d < bd) { bd = d; b = j; } }
      lab[i] = b;
    }
    return lab;
  }
  // centroid of every cluster; an empty cluster keeps its old centroid
  function update(X, lab, C) {
    const k = C.length, dim = X[0].length, S = [], n = new Array(k).fill(0);
    for (let j = 0; j < k; j++) S.push(new Array(dim).fill(0));
    for (let i = 0; i < X.length; i++) { n[lab[i]]++; for (let t = 0; t < dim; t++) S[lab[i]][t] += X[i][t]; }
    return S.map((s, j) => n[j] ? s.map(v => v / n[j]) : C[j].slice());
  }
  function wcss(X, lab, C) { let s = 0; for (let i = 0; i < X.length; i++) s += d2(X[i], C[lab[i]]); return s; }
  function randomInit(X, k, r) {
    const used = new Set(), C = [];
    while (C.length < k) { const i = Math.floor(r() * X.length); if (!used.has(i)) { used.add(i); C.push(X[i].slice()); } }
    return C;
  }
  // k-means++: the first centroid uniformly, every next one with probability proportional to D(x)^2
  function kppInit(X, k, r) {
    const C = [X[Math.floor(r() * X.length)].slice()], D = X.map(p => d2(p, C[0]));
    while (C.length < k) {
      let tot = 0; for (const v of D) tot += v;
      let u = r() * tot, i = 0;
      while (i < X.length - 1 && (u -= D[i]) > 0) i++;
      C.push(X[i].slice());
      for (let t = 0; t < X.length; t++) D[t] = Math.min(D[t], d2(X[t], X[i]));
    }
    return C;
  }
  // Lloyd's algorithm with a record of every half step: trace[s] = { C, lab, J, kind: 'init' | 'assign' | 'update', changed }
  function lloydTrace(X, C0, maxIter) {
    let C = C0.map(c => c.slice()), lab = null;
    const trace = [{ kind: 'init', C: C.map(c => c.slice()), lab: null, J: null, changed: X.length }];
    for (let it = 0; it < (maxIter || 100); it++) {
      const nl = assign(X, C);
      let changed = 0;
      for (let i = 0; i < X.length; i++) if (!lab || nl[i] !== lab[i]) changed++;
      lab = nl;
      trace.push({ kind: 'assign', C: C.map(c => c.slice()), lab, J: wcss(X, lab, C), changed });
      if (changed === 0) break;
      C = update(X, lab, C);
      trace.push({ kind: 'update', C: C.map(c => c.slice()), lab, J: wcss(X, lab, C), changed: 0 });
    }
    return trace;
  }
  function kmeans(X, k, r, nInit, maxIter) {
    let best = null;
    for (let s = 0; s < (nInit || 1); s++) {
      let C = kppInit(X, k, r), lab = null;
      for (let it = 0; it < (maxIter || 100); it++) {
        const nl = assign(X, C);
        let same = !!lab;
        if (lab) for (let i = 0; i < X.length && same; i++) same = nl[i] === lab[i];
        lab = nl;
        if (same) break;
        C = update(X, lab, C);
      }
      const J = wcss(X, lab, C);
      if (!best || J < best.J) best = { C, lab, J };
    }
    return best;
  }
  // mean silhouette (Euclidean); undefined for k = 1. A point alone in its cluster gets s = 0.
  function silhouette(X, lab, k) {
    if (k < 2) return null;
    const n = X.length, size = new Array(k).fill(0);
    for (let i = 0; i < n; i++) size[lab[i]]++;
    let tot = 0;
    const sum = new Float64Array(k);
    for (let i = 0; i < n; i++) {
      sum.fill(0);
      for (let t = 0; t < n; t++) if (t !== i) sum[lab[t]] += Math.sqrt(d2(X[i], X[t]));
      const own = lab[i];
      if (size[own] < 2) continue;
      const a = sum[own] / (size[own] - 1);
      let b = Infinity;
      for (let j = 0; j < k; j++) if (j !== own && size[j]) b = Math.min(b, sum[j] / size[j]);
      tot += (b - a) / Math.max(a, b);
    }
    return tot / n;
  }
  // data sets
  function blobData(seed, specs) {
    const r = mulberry32(seed), g = gaussFrom(r), X = [];
    for (const [cx, cy, s, n] of specs) for (let i = 0; i < n; i++) X.push([cx + s * g(), cy + s * g()]);
    return X;
  }
  const WCSS_SPECS = [[-2.6, 1.7, 0.42, 70], [1.4, 1.5, 1.05, 110], [-1.7, -1.6, 0.85, 100], [2.4, -2.0, 0.4, 70]];
  function elbowData(kind) {
    if (kind === 'uniform') {
      const r = mulberry32(77), X = [];
      for (let i = 0; i < 200; i++) X.push([-3 + 6 * r(), -3 + 6 * r()]);
      return X;
    }
    return blobData(31, [[-2, 1.6, 0.5, 50], [1.9, 1.9, 0.5, 50], [-1.5, -1.8, 0.5, 50], [2.1, -1.4, 0.5, 50]]);
  }
  // every k from 1 to kMax: the best of nInit k-means++ runs, its WCSS and mean silhouette
  function elbowTable(X, kMax, seed, nInit) {
    const r = mulberry32(seed), rows = [];
    for (let k = 1; k <= kMax; k++) {
      const b = kmeans(X, k, r, nInit || 5);
      rows.push({ k, C: b.C, lab: b.lab, J: b.J, s: silhouette(X, b.lab, k) });
    }
    return rows;
  }
  // a small procedurally drawn landscape (RGB 0..255), width x height
  function picture(w, h) {
    const px = [], rn = mulberry32(42), sm = (a, b, x) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
    const lerp = (p, q, t) => [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, p[2] + (q[2] - p[2]) * t];
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const u = x / w, v = y / h;
      let c = lerp([38, 70, 160], [250, 160, 90], sm(0.05, 0.62, v));                       // sky: deep blue to orange
      const ds = Math.hypot(u - 0.7, (v - 0.42) * h / w);
      if (ds < 0.085) c = lerp([255, 236, 140], [255, 200, 80], ds / 0.085);                // sun
      else if (ds < 0.16) c = lerp(c, [255, 214, 120], 0.55 * (1 - (ds - 0.085) / 0.075));  // glow
      const hill1 = 0.6 + 0.07 * Math.sin(u * 7.0 + 0.6) + 0.03 * Math.sin(u * 17.0);
      const hill2 = 0.74 + 0.05 * Math.sin(u * 5.2 + 2.2) + 0.02 * Math.sin(u * 23.0 + 1);
      if (v > hill1) c = lerp([96, 80, 150], [60, 52, 110], sm(hill1, 1, v));                  // far hills, purple
      if (v > hill2) c = lerp([70, 150, 80], [28, 90, 50], sm(hill2, 1, v));                    // near hills, green
      const hx = (u - 0.22) / 0.09, hy = v - (hill2 - 0.02);                                   // a small red house
      if (Math.abs(hx) < 1 && hy > -0.1 && hy < 0.03) c = Math.abs(hx) < 0.35 && hy > -0.04 ? [250, 220, 120] : [190, 50, 45];
      if (Math.abs(hx) < 1.25 - (hy + 0.1) * -12 && hy > -0.17 && hy <= -0.1) c = [90, 40, 40];
      px.push(c.map(v => Math.max(0, Math.min(255, Math.round(v + 10 * (rn() - 0.5))))));   // a little grain
    }
    return px;
  }
  function quantize(px, k, seed) {
    const r = mulberry32(seed || 1);
    // fit on a fixed subsample for speed, then assign every pixel
    const sample = [];
    for (let i = 0; i < px.length; i += 3) sample.push(px[i]);
    let C = kppInit(sample, Math.min(k, sample.length), r), lab = null;
    for (let it = 0; it < 30; it++) {
      const nl = assign(sample, C);
      let same = !!lab;
      if (lab) for (let i = 0; i < nl.length && same; i++) same = nl[i] === lab[i];
      lab = nl;
      if (same) break;
      C = update(sample, lab, C);
    }
    const all = assign(px, C);
    let err = 0;
    for (let i = 0; i < px.length; i++) err += d2(px[i], C[all[i]]);
    return { C, lab: all, rmse: Math.sqrt(err / (3 * px.length)) };
  }


  /* ---------- hierarchical clustering (section 5.2) ---------- */
  // Agglomerative clustering on Euclidean distances with the Lance-Williams update.
  // Returns Z like SciPy: Z[t] = [a, b, height, size]; node n + t is the cluster made at step t.
  // Ward heights follow SciPy: sqrt(2 * Delta), Delta = the increase in the within-cluster sum of squares.
  function agglo(X, method) {
    const n = X.length, D = [], size = [], alive = [], id = [];
    for (let i = 0; i < n; i++) { D.push(new Float64Array(n)); size.push(1); alive.push(true); id.push(i); }
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) D[i][j] = D[j][i] = Math.sqrt(d2(X[i], X[j]));
    const Z = [];
    for (let t = 0; t < n - 1; t++) {
      let bi = -1, bj = -1, bd = Infinity;
      for (let i = 0; i < n; i++) if (alive[i]) for (let j = i + 1; j < n; j++) if (alive[j] && D[i][j] < bd) { bd = D[i][j]; bi = i; bj = j; }
      const a = id[bi], b = id[bj], ni = size[bi], nj = size[bj];
      Z.push([Math.min(a, b), Math.max(a, b), bd, ni + nj]);
      for (let k = 0; k < n; k++) {
        if (!alive[k] || k === bi || k === bj) continue;
        const dik = D[bi][k], djk = D[bj][k], nk = size[k];
        let v;
        if (method === 'single') v = Math.min(dik, djk);
        else if (method === 'complete') v = Math.max(dik, djk);
        else if (method === 'average') v = (ni * dik + nj * djk) / (ni + nj);
        else { const T = ni + nj + nk; v = Math.sqrt(((ni + nk) * dik * dik + (nj + nk) * djk * djk - nk * bd * bd) / T); }
        D[bi][k] = D[k][bi] = v;
      }
      alive[bj] = false; size[bi] = ni + nj; id[bi] = n + t;
    }
    return Z;
  }
  // members of every node, and the leaf order for drawing
  function treeInfo(Z) {
    const n = Z.length + 1, mem = [];
    for (let i = 0; i < n; i++) mem.push([i]);
    Z.forEach(z => mem.push(mem[z[0]].concat(mem[z[1]])));
    return { n, mem, order: mem[2 * n - 2] };
  }
  // labels after the first `steps` merges, numbered by first appearance in the leaf order (stable colors)
  function labelsAfter(Z, steps, order) {
    const n = Z.length + 1, par = [];
    for (let i = 0; i < 2 * n - 1; i++) par.push(i);
    const find = i => { while (par[i] !== i) i = par[i] = par[par[i]]; return i; };
    for (let t = 0; t < steps; t++) { par[find(Z[t][0])] = n + t; par[find(Z[t][1])] = n + t; }
    const root = [], lab = new Array(n), map = new Map();
    for (let i = 0; i < n; i++) root.push(find(i));
    for (const i of order) { if (!map.has(root[i])) map.set(root[i], map.size); }
    for (let i = 0; i < n; i++) lab[i] = map.get(root[i]);
    return lab;
  }
  const cutK = (Z, k, order) => labelsAfter(Z, Z.length + 1 - k, order);
  // the bridge data: two tight groups, a thin chain between them, one point far away
  function bridgeData() {
    const r = mulberry32(52), g = gaussFrom(r), X = [];
    for (let i = 0; i < 7; i++) X.push([-3 + 0.42 * g(), 0.42 * g()]);
    for (let i = 0; i < 7; i++) X.push([3 + 0.42 * g(), 0.42 * g()]);
    [-1.8, -0.6, 0.6, 1.8].forEach((x, i) => X.push([x, 0.25 + 0.1 * (i % 2)]));
    X.push([0.2, 3.6]);
    return X;
  }
  // data for the cut simulation
  function cutData(kind) {
    const r = mulberry32(kind === 'moons' ? 77 : 31), g = gaussFrom(r), X = [];
    if (kind === 'moons') {
      for (let i = 0; i < 36; i++) { const a = Math.PI * i / 35; X.push([Math.cos(a) + 0.07 * g(), Math.sin(a) + 0.07 * g()]); }
      for (let i = 0; i < 36; i++) { const a = Math.PI * i / 35; X.push([1 - Math.cos(a) + 0.07 * g(), 0.45 - Math.sin(a) + 0.07 * g()]); }
    } else {
      [[0, 0, 0.55, 24], [4.2, 0.9, 0.7, 18], [1.6, 4.3, 0.45, 12]].forEach(([cx, cy, s, m]) => { for (let i = 0; i < m; i++) X.push([cx + s * g(), cy + s * g()]); });
    }
    return X;
  }

  /* ---------- DBSCAN (Section 5.3) ----------
     A neighborhood holds every point at distance <= eps, the point itself included (as in scikit-learn);
     a point is a core point when its neighborhood holds at least m (MinPts) points. */
  function distMatrix(X) {
    const n = X.length, D = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) D[i * n + j] = D[j * n + i] = Math.sqrt(d2(X[i], X[j]));
    return D;
  }
  function neighborhoods(D, n, eps) {
    const e = eps + 1e-9, N = [];
    for (let i = 0; i < n; i++) { const nb = []; for (let j = 0; j < n; j++) if (D[i * n + j] <= e) nb.push(j); N.push(nb); }
    return N;
  }
  // DBSCAN as a list of events for the step-by-step view; clusters grow from core points in index order.
  // events: {t:'noise', p} a non-core point visited (noise for now); {t:'start', p, c} a core point starts cluster c;
  //         {t:'grow', p, c, add} the core point p hands cluster c to its unlabeled neighbors add
  function dbscanTrace(D, n, eps, m) {
    const N = neighborhoods(D, n, eps), core = N.map(nb => nb.length >= m);
    const lab = new Array(n).fill(-1), seen = new Array(n).fill(false), ev = [];
    let c = 0;
    for (let i = 0; i < n; i++) {
      if (lab[i] !== -1) continue;
      if (!core[i]) { if (!seen[i]) { seen[i] = true; ev.push({ t: 'noise', p: i }); } continue; }
      lab[i] = c; seen[i] = true; ev.push({ t: 'start', p: i, c });
      const stack = [i];
      while (stack.length) {
        const p = stack.pop(), add = [];
        for (const q of N[p]) if (lab[q] === -1) { lab[q] = c; seen[q] = true; add.push(q); if (core[q]) stack.push(q); }
        ev.push({ t: 'grow', p, c, add });
      }
      c++;
    }
    return { N, core, lab, ev, k: c };
  }
  // the state after the first s events
  function traceState(tr, s) {
    const n = tr.lab.length, lab = new Array(n).fill(-1), seen = new Array(n).fill(false);
    for (let i = 0; i < s; i++) {
      const e = tr.ev[i];
      seen[e.p] = true;
      if (e.t === 'start') lab[e.p] = e.c;
      if (e.t === 'grow') e.add.forEach(q => { lab[q] = e.c; seen[q] = true; });
    }
    return { lab, seen };
  }
  // distance from every point to its (m - 1)-th nearest other point, sorted: the k-distance curve with k = m - 1
  function kdist(D, n, m) {
    const out = [];
    for (let i = 0; i < n; i++) {
      const d = []; for (let j = 0; j < n; j++) if (j !== i) d.push(D[i * n + j]);
      d.sort((a, b) => a - b); out.push(d[m - 2]);
    }
    return out.sort((a, b) => a - b);
  }
  // the knee: the point farthest below the chord from the first to the last value
  function knee(d) {
    let best = 0, bv = -Infinity;
    for (let i = 0; i < d.length; i++) { const v = i / (d.length - 1) - (d[i] - d[0]) / (d[d.length - 1] - d[0]); if (v > bv) { bv = v; best = i; } }
    return best;
  }
  const DB_EX = [1, 2, 2.2, 2.5, 8, 8.3, 9, 15];
  function dbData(kind) {
    const X = [];
    if (kind === '1d') { DB_EX.forEach(v => X.push([v])); return { X, eps: 1, m: 3, lo: 0.2, hi: 2, step: 0.1 }; }
    if (kind === 'moons') {
      const r = mulberry32(53), g = gaussFrom(r);
      for (let i = 0; i < 150; i++) { const a = Math.PI * i / 149; X.push([Math.cos(a) + 0.06 * g(), Math.sin(a) + 0.06 * g()]); }
      for (let i = 0; i < 150; i++) { const a = Math.PI * i / 149; X.push([1 - Math.cos(a) + 0.06 * g(), 0.5 - Math.sin(a) + 0.06 * g()]); }
      for (let i = 0; i < 30; i++) X.push([-1.3 + 3.6 * r(), -0.8 + 2.1 * r()]);
      return { X, eps: null, m: 4, lo: 0.04, hi: 0.4, step: 0.01 };
    }
    if (kind === 'smiley') {
      const r = mulberry32(7), g = gaussFrom(r);
      for (let i = 0; i < 170; i++) { const a = 2 * Math.PI * r(); X.push([Math.cos(a) + 0.035 * g(), Math.sin(a) + 0.035 * g()]); }
      [-0.38, 0.38].forEach(cx => { for (let i = 0; i < 24; i++) X.push([cx + 0.06 * g(), 0.35 + 0.06 * g()]); });
      for (let i = 0; i < 70; i++) { const a = (205 + 130 * r()) * Math.PI / 180; X.push([0.58 * Math.cos(a) + 0.035 * g(), 0.58 * Math.sin(a) + 0.035 * g()]); }
      for (let i = 0; i < 22; i++) X.push([-1.35 + 2.7 * r(), -1.35 + 2.7 * r()]);
      return { X, eps: 0.18, m: 5, lo: 0.04, hi: 0.4, step: 0.01 };
    }
    // 'dens': two tight groups side by side, one sparse group, scattered points
    const r = mulberry32(5), g = gaussFrom(r);
    [[0, 0, 0.25, 120], [1.2, 0, 0.25, 120], [4.2, 0.3, 1.0, 100]].forEach(([cx, cy, s, k]) => { for (let i = 0; i < k; i++) X.push([cx + s * g(), cy + s * g()]); });
    for (let i = 0; i < 30; i++) X.push([-1.5 + 9.5 * r(), -3.5 + 7 * r()]);
    return { X, eps: 0.15, m: 5, lo: 0.05, hi: 1, step: 0.01 };
  }

  // ---------- Gaussian mixtures (5.4). Points are 2-D; a covariance is [sxx, sxy, syy].
  const LOG2PI = Math.log(2 * Math.PI);
  function logN2(p, mu, S) {
    const det = S[0] * S[2] - S[1] * S[1], dx = p[0] - mu[0], dy = p[1] - mu[1];
    return -0.5 * (S[2] * dx * dx - 2 * S[1] * dx * dy + S[0] * dy * dy) / det - 0.5 * Math.log(det) - LOG2PI;
  }
  // E-step with log-sum-exp: responsibilities R[i][k] and the total log-likelihood
  function gmmE(X, P) {
    const K = P.w.length, R = [], lw = P.w.map(Math.log);
    let ll = 0;
    for (const p of X) {
      const lp = []; let top = -Infinity;
      for (let k = 0; k < K; k++) { lp.push(lw[k] + logN2(p, P.M[k], P.S[k])); if (lp[k] > top) top = lp[k]; }
      let s = 0; for (let k = 0; k < K; k++) s += Math.exp(lp[k] - top);
      const l = top + Math.log(s); ll += l;
      R.push(lp.map(v => Math.exp(v - l)));
    }
    return { R, ll };
  }
  // M-step: weights, means and covariances from the responsibilities; cov 'full' | 'diag' | 'spherical'; reg on the diagonal
  function gmmM(X, R, cov, reg) {
    const n = X.length, K = R[0].length, w = [], M = [], S = [];
    for (let k = 0; k < K; k++) {
      let N = 1e-12, mx = 0, my = 0;
      for (let i = 0; i < n; i++) { N += R[i][k]; mx += R[i][k] * X[i][0]; my += R[i][k] * X[i][1]; }
      mx /= N; my /= N;
      let a = 0, b = 0, c = 0;
      for (let i = 0; i < n; i++) { const dx = X[i][0] - mx, dy = X[i][1] - my, r = R[i][k]; a += r * dx * dx; b += r * dx * dy; c += r * dy * dy; }
      a /= N; b /= N; c /= N;
      if (cov === 'diag') b = 0;
      if (cov === 'spherical') { a = c = (a + c) / 2; b = 0; }
      w.push(N / n); M.push([mx, my]); S.push([a + reg, b, c + reg]);
    }
    const sw = w.reduce((x, y) => x + y, 0);
    return { w: w.map(v => v / sw), M, S };
  }
  // a random start: K data points as means, round covariances with the data's overall variance, equal weights
  function gmmStart(X, K, seed) {
    const r = mulberry32(seed * 7919 + 13), n = X.length, idx = [];
    while (idx.length < K) { const i = Math.floor(r() * n); if (!idx.includes(i)) idx.push(i); }
    let mx = 0, my = 0; X.forEach(p => { mx += p[0]; my += p[1]; }); mx /= n; my /= n;
    let v = 0; X.forEach(p => { v += (p[0] - mx) ** 2 + (p[1] - my) ** 2; }); v /= 2 * n;
    return { w: Array(K).fill(1 / K), M: idx.map(i => X[i].slice()), S: Array.from({ length: K }, () => [v, 0, v]) };
  }
  const gmmParams = (K, cov) => (K - 1) + 2 * K + K * ({ full: 3, diag: 2, spherical: 1 }[cov]);
  // run EM from P0: returns the parameters after every round and the log-likelihood (total) of each
  function gmmRun(X, P0, cov, reg, maxIt, tol) {
    const hist = [P0]; let e = gmmE(X, P0); const lls = [e.ll];
    for (let t = 0; t < maxIt; t++) {
      const P = gmmM(X, e.R, cov, reg); e = gmmE(X, P);
      hist.push(P); lls.push(e.ll);
      if (lls[t + 1] - lls[t] < tol * X.length) break;
    }
    return { hist, lls, R: e.R };
  }
  // axes of the ellipse of a 2-D covariance: semi-axis lengths at Mahalanobis distance 1 and the angle of the long axis
  function ellipse2(S) {
    const m = (S[0] + S[2]) / 2, d = Math.sqrt(((S[0] - S[2]) / 2) ** 2 + S[1] * S[1]);
    return { a: Math.sqrt(m + d), b: Math.sqrt(Math.max(m - d, 1e-12)), th: 0.5 * Math.atan2(2 * S[1], S[0] - S[2]) };
  }
  function gmmData(kind) {
    const X = [];
    const draw = (r, g, mu, S, k) => {           // k points from N(mu, S) via the Cholesky factor
      const l11 = Math.sqrt(S[0]), l21 = S[1] / l11, l22 = Math.sqrt(S[2] - l21 * l21);
      for (let i = 0; i < k; i++) { const u = g(), v = g(); X.push([mu[0] + l11 * u, mu[1] + l21 * u + l22 * v]); }
    };
    if (kind === 'stretch') {                    // round blobs stretched and tilted by one matrix, then standardized
      const r = mulberry32(170), g = gaussFrom(r);
      [[-2.2, 1.2], [1.6, 2.4], [0.4, -2.0]].forEach(c => { for (let i = 0; i < 100; i++) { const x = c[0] + 0.55 * g(), y = c[1] + 0.55 * g(); X.push([0.6 * x - 0.4 * y, -0.6 * x + 0.8 * y]); } });
      const n = X.length, mean = [0, 0], sd = [0, 0];
      X.forEach(p => { mean[0] += p[0] / n; mean[1] += p[1] / n; });
      X.forEach(p => { sd[0] += (p[0] - mean[0]) ** 2 / n; sd[1] += (p[1] - mean[1]) ** 2 / n; });
      X.forEach(p => { p[0] = (p[0] - mean[0]) / Math.sqrt(sd[0]); p[1] = (p[1] - mean[1]) / Math.sqrt(sd[1]); });
      return { X, K: 3, seed: 2 };
    }
    if (kind === 'four') {
      const r = mulberry32(12), g = gaussFrom(r);
      draw(r, g, [0, 0], [0.5, 0.2, 0.3], 90); draw(r, g, [3, 0.5], [0.3, 0, 0.8], 80);
      draw(r, g, [1.2, 3], [0.8, -0.3, 0.4], 80); draw(r, g, [4.2, 3.4], [0.25, 0.1, 0.25], 70);
      return { X, K: 4, seed: 1 };
    }
    const r = mulberry32(8), g = gaussFrom(r);    // 'overlap': two clouds that overlap
    draw(r, g, [0, 0], [1, 0.3, 0.6], 130); draw(r, g, [2, 0.8], [0.6, -0.2, 1], 110);
    return { X, K: 2, seed: 1 };
  }
  // two Gaussians on a line: component 1 is N(0, 1) with weight pi1; component 2 is N(mu2, sd2^2) with weight 1 - pi1
  const npdf = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));
  function soft1d(x, pi1, mu2, sd2) { const a = pi1 * npdf(x, 0, 1), b = (1 - pi1) * npdf(x, mu2, sd2); return a / (a + b); }
  // the x where both weighted densities are equal (responsibility one half): roots of a quadratic
  function softBorders(pi1, mu2, sd2) {
    const s1 = 1, m1 = 0;
    const a = 1 / (2 * sd2 * sd2) - 1 / (2 * s1 * s1), b = m1 / (s1 * s1) - mu2 / (sd2 * sd2);
    const c = mu2 * mu2 / (2 * sd2 * sd2) - m1 * m1 / (2 * s1 * s1) + Math.log(pi1 / (1 - pi1)) + Math.log(sd2 / s1);
    if (Math.abs(a) < 1e-12) return Math.abs(b) < 1e-12 ? [] : [-c / b];
    const D = b * b - 4 * a * c;
    if (D < 0) return [];
    const q = Math.sqrt(D);
    return [(-b - q) / (2 * a), (-b + q) / (2 * a)].sort((u, v) => u - v);
  }

  const LIB = { mulberry32, gaussFrom, d2, assign, update, wcss, randomInit, kppInit, lloydTrace, kmeans, silhouette, blobData, WCSS_SPECS, elbowData, elbowTable, picture, quantize, agglo, treeInfo, labelsAfter, cutK, bridgeData, cutData, distMatrix, neighborhoods, dbscanTrace, traceState, kdist, knee, dbData, DB_EX, logN2, gmmE, gmmM, gmmStart, gmmParams, gmmRun, ellipse2, gmmData, soft1d, softBorders };
  if (typeof window === 'undefined') { if (typeof module !== 'undefined') module.exports = LIB; return; }

  /* =====================================================================
     Part 2. Shared DOM and canvas helpers
     ===================================================================== */
  const W = (window.Widgets = window.Widgets || {});
  const G = window.GD;
  let uid = 0;
  const CSS = `
.c5a-hint { flex: 1 1 18em; font: 400 .78em/1.4 var(--ui); color: var(--ink-2); }
.c5a canvas { width: 100%; display: block; background: var(--surface); outline: 1px solid var(--line); outline-offset: -1px; }
.c5a-stack { display: grid; gap: .5em; align-content: start; }
.c5a-note { font: 400 .8em/1.45 var(--ui); color: var(--ink-2); min-height: 4.4em; }
.c5a-note b { color: var(--ink); }
.c5a-seg { display: flex; gap: .4em; }
.c5a-seg .btn { flex: 1; }
.c5a-seg .btn[aria-pressed="true"] { background: var(--p-blue); border-color: var(--p-blue); color: var(--surface); }
.c5a-key { display: flex; flex-wrap: wrap; gap: .2em 1em; font: 600 .72em var(--ui); color: var(--ink-2); }
.c5a-key i { display: inline-block; width: .8em; height: .8em; border-radius: 50%; margin-right: .3em; vertical-align: -.05em; }
.c5a-pics { display: grid; grid-template-columns: 1fr 1fr; gap: .5em; }
.c5a-pics figure { margin: 0; display: grid; gap: .25em; }
.c5a-pics figcaption { font: 700 .72em var(--ui); color: var(--ink-2); text-align: center; }
.c5a-pics canvas { image-rendering: pixelated; }
.c5a-pal { display: flex; flex-wrap: wrap; gap: 2px; height: 2.6em; overflow: hidden; align-content: flex-start; }
.c5a-pal span { width: 1.15em; height: 1.15em; border-radius: 3px; outline: 1px solid var(--line); }
.c5a-pal.dense span { width: 0.6em; height: 0.6em; border-radius: 2px; }
.c5a-seg.four { gap: .25em; }
.c5a-seg.four .btn { padding-left: .2em; padding-right: .2em; font-size: .78em; }
.c5a-tree.drag { touch-action: none; cursor: ns-resize; }
.c5a-kd.drag { touch-action: none; cursor: ns-resize; }
.c5a-key .ring { background: transparent; border: 2px solid var(--p-blue); box-sizing: border-box; }
`;
  if (!document.getElementById('c5a-css')) {
    const st = document.createElement('style');
    st.id = 'c5a-css'; st.textContent = CSS;
    document.head.appendChild(st);
  }
  const reduced = () => !!(G.reducedMotion && G.reducedMotion());
  function theme() {
    const t = {
      ink: G.css('--ink'), ink2: G.css('--ink-2'), line: G.css('--line'), sunk: G.css('--sunk'), surface: G.css('--surface'),
      blue: G.css('--p-blue'), orange: G.css('--p-orange'), font: G.css('--ui') || 'sans-serif'
    };
    t.pal = ['--p-blue', '--p-orange', '--p-teal', '--p-purple', '--p-gold', '--p-green', '--p-rose', '--p-slate'].map(v => G.css(v));
    t.soft = ['--p-blue', '--p-orange', '--p-teal', '--p-purple', '--p-gold', '--p-green', '--p-rose', '--p-slate'].map(v => G.css(v + '-soft'));
    return t;
  }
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
  function isoMap(w, h, b, pad) {
    pad = pad || 0;
    const s = Math.min((w - 2 * pad) / (b[1] - b[0]), (h - 2 * pad) / (b[3] - b[2]));
    const cx = (b[0] + b[1]) / 2, cy = (b[2] + b[3]) / 2;
    return { s, X: x => w / 2 + (x - cx) * s, Y: y => h / 2 - (y - cy) * s };
  }
  function boundsOf(X, m) {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const p of X) { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); }
    const dx = (x1 - x0) * (m || 0.05), dy = (y1 - y0) * (m || 0.05);
    return [x0 - dx, x1 + dx, y0 - dy, y1 + dy];
  }
  function dot(c, x, y, r, fill, stroke, lw) {
    c.beginPath(); c.arc(x, y, r, 0, 2 * Math.PI);
    if (fill) { c.fillStyle = fill; c.fill(); }
    if (stroke) { c.lineWidth = lw || 1.5; c.strokeStyle = stroke; c.stroke(); }
  }
  function cross(c, x, y, s, color, bg) {
    c.lineCap = 'round';
    [[s * 0.9, bg], [s * 0.45, color]].forEach(([lw, sc]) => {
      c.lineWidth = lw; c.strokeStyle = sc;
      c.beginPath(); c.moveTo(x - s, y - s); c.lineTo(x + s, y + s); c.moveTo(x + s, y - s); c.lineTo(x - s, y + s); c.stroke();
    });
  }
  function text(c, t, s, x, y, color, size, align, weight) {
    c.font = (weight || 600) + ' ' + Math.max(8, Math.round(size)) + 'px ' + t.font;
    c.textAlign = align || 'left'; c.textBaseline = 'middle'; c.fillStyle = color;
    c.fillText(s, x, y);
    c.textAlign = 'left';
  }
  function onWidth(el, fn) {
    if (!window.ResizeObserver) return { disconnect() {} };
    let last = -1;
    const ro = new ResizeObserver(() => { const w = el.clientWidth; if (w !== last) { last = w; fn(); } });
    ro.observe(el);
    return ro;
  }
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in window)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.35 });
    io.observe(el);
    return io;
  }
  function scatter(cv, t, X, lab, C, opts) {
    const A = fit(cv, opts.ratio || 1.25, opts.cap || 17);
    if (!A) return null;
    const c = A.ctx, m = isoMap(A.w, A.h, opts.box, A.fs * 0.5), r = Math.max(2.4, A.fs * (opts.r || 0.2));
    for (let i = 0; i < X.length; i++) dot(c, m.X(X[i][0]), m.Y(X[i][1]), r, lab ? t.pal[lab[i] % t.pal.length] : t.ink2);
    if (opts.trails) opts.trails.forEach((tr, j) => {
      c.strokeStyle = t.pal[j % t.pal.length]; c.lineWidth = 1.6; c.setLineDash([4, 3]);
      c.beginPath(); tr.forEach((q, i) => i ? c.lineTo(m.X(q[0]), m.Y(q[1])) : c.moveTo(m.X(q[0]), m.Y(q[1]))); c.stroke();
      c.setLineDash([]);
    });
    if (C) C.forEach((q, j) => cross(c, m.X(q[0]), m.Y(q[1]), A.fs * 0.5, t.pal[j % t.pal.length], t.surface));
    return A;
  }

  /* =====================================================================
     c5wcss: Lloyd's algorithm with its objective plotted after every half step
     ===================================================================== */
  W.c5wcss = function (el) {
    const id = 'c5a' + (++uid), X = blobData(19, WCSS_SPECS), K = 4, box = boundsOf(X, 0.04);
    let seed = 1, trace = [], at = 0, timer = 0, dead = false, seen = null, usePP = false;
    el.classList.add('c5a');
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'k-means and its objective'}</b><span class="c5a-hint">${X.length} points, k = ${K}. Every step can only lower the within-cluster sum of squares (WCSS).</span></div>
      <div class="bench-b">
        <div class="c5a-stack"><canvas class="c5a-pts" aria-label="The points colored by their current cluster, the centroids as crosses and their paths as dashed lines"></canvas></div>
        <div class="panel">
          <div><div class="mini">WCSS after each step</div><canvas class="c5a-curve" aria-label="WCSS after each assign step and each update step"></canvas>
          <div class="c5a-key"><span><i style="background:var(--p-blue)"></i>after assign</span><span><i style="background:var(--p-orange)"></i>after update</span></div></div>
          <div class="metrics"><div><span>Iteration</span><b>–</b></div><div><span>WCSS</span><b>–</b></div><div><span>Points moved</span><b>–</b></div></div>
          <div class="c5a-note" aria-live="polite"></div>
          <div class="btns"><button type="button" class="btn primary" data-a="play">Replay</button><button type="button" class="btn" data-a="new">New start</button><label class="chk"><input type="checkbox" id="${id}pp"> k-means++</label></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s);
    const cvP = $('.c5a-pts'), cvC = $('.c5a-curve'), M = el.querySelectorAll('.metrics b'), note = $('.c5a-note');
    function build() {
      const r = mulberry32(seed * 7919 + (usePP ? 1 : 0));
      trace = lloydTrace(X, usePP ? kppInit(X, K, r) : randomInit(X, K, r));
      at = 0;
    }
    function drawCurve(t) {
      const A = fit(cvC, 2.4, 7.5);
      if (!A) return;
      const c = A.ctx, pl = A.fs * 2.9, pr = A.fs * 0.6, pt = A.fs * 0.6, pb = A.fs * 1.4;
      const pw = A.w - pl - pr, ph = A.h - pt - pb, steps = trace.slice(1), maxJ = steps[0].J, nS = Math.max(8, steps.length);
      const Xs = i => pl + (i + 0.5) * pw / nS, Ys = v => pt + (1 - v / maxJ) * ph;
      c.strokeStyle = t.ink2; c.lineWidth = 1;
      c.beginPath(); c.moveTo(pl, pt); c.lineTo(pl, pt + ph); c.lineTo(pl + pw, pt + ph); c.stroke();
      text(c, t, Math.round(maxJ).toString(), pl - 4, pt + 2, t.ink2, A.fs * 0.6, 'right');
      text(c, t, '0', pl - 4, pt + ph, t.ink2, A.fs * 0.6, 'right');
      text(c, t, 'step', pl + pw / 2, A.h - A.fs * 0.4, t.ink2, A.fs * 0.6, 'center');
      const best = steps[steps.length - 1].J;
      c.strokeStyle = t.line; c.setLineDash([4, 3]);
      c.beginPath(); c.moveTo(pl, Ys(best)); c.lineTo(pl + pw, Ys(best)); c.stroke(); c.setLineDash([]);
      c.strokeStyle = t.ink2; c.lineWidth = 1.4; c.beginPath();
      for (let i = 0; i < Math.min(at, steps.length); i++) i ? c.lineTo(Xs(i), Ys(steps[i].J)) : c.moveTo(Xs(i), Ys(steps[i].J));
      c.stroke();
      for (let i = 0; i < Math.min(at, steps.length); i++) dot(c, Xs(i), Ys(steps[i].J), A.fs * 0.24, steps[i].kind === 'assign' ? t.blue : t.orange, t.surface, 1.2);
    }
    function draw() {
      if (dead) return;
      const t = theme(), s = trace[at], trails = [];
      for (let j = 0; j < K; j++) trails.push(trace.slice(0, at + 1).filter(q => q.kind !== 'assign').map(q => q.C[j]));
      scatter(cvP, t, X, s.lab, s.C, { box, trails, ratio: 1.3, r: 0.17, cap: 15.5 });
      drawCurve(t);
      const iter = trace.slice(0, at + 1).filter(q => q.kind === 'assign').length;
      M[0].textContent = iter; M[1].textContent = s.J == null ? '–' : s.J.toFixed(1); M[2].textContent = s.kind === 'assign' ? s.changed : '–';
      const last = trace[trace.length - 1];
      note.innerHTML = s.kind === 'init' ? 'Four centroids placed' + (usePP ? ' by k-means++.' : ' on random data points.') + ' <b>Next:</b> assign every point to its nearest centroid.'
        : at === trace.length - 1 ? '<b>Converged</b> after ' + iter + ' assign steps: no point changed cluster. Final WCSS ' + last.J.toFixed(1) + '.'
        : s.kind === 'assign' ? s.changed + ' points took the color of their nearest centroid. WCSS ' + s.J.toFixed(1) + '. <b>Next:</b> move each centroid to its mean.'
        : 'Centroids moved to the means of their points. WCSS fell to ' + s.J.toFixed(1) + '. <b>Next:</b> reassign.';
    }
    const stop = () => { if (timer) clearInterval(timer); timer = 0; };
    function play() {
      stop(); at = 0;
      if (reduced()) { at = trace.length - 1; draw(); return; }
      draw();
      timer = setInterval(() => {
        if (dead || !el.offsetParent) return stop();
        if (at >= trace.length - 1) return stop();
        at++; draw();
      }, 650);
    }
    $('[data-a=play]').onclick = play;
    $('[data-a=new]').onclick = () => { seed++; build(); play(); };
    $('#' + id + 'pp').onchange = e => { usePP = e.target.checked; build(); play(); };
    build();
    at = reduced() ? trace.length - 1 : 0;
    const ro = onWidth(el, draw);
    draw();
    seen = whenSeen(el, () => { if (!reduced()) play(); });
    return { redraw: draw, onSlide: draw, play, destroy() { dead = true; stop(); ro.disconnect(); seen.disconnect(); } };
  };

  /* =====================================================================
     c5elbow: k from 1 to 8, the elbow curve and the mean silhouette
     ===================================================================== */
  W.c5elbow = function (el) {
    const id = 'c5a' + (++uid), KMAX = 8, cache = {};
    let kind = 'blobs', k = 2, dead = false;
    const get = () => {
      if (!cache[kind]) { const X = elbowData(kind); cache[kind] = { X, rows: elbowTable(X, KMAX, 5, 5), box: boundsOf(X, 0.04) }; }
      return cache[kind];
    };
    el.classList.add('c5a');
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'Choosing k'}</b><span class="c5a-hint">Move k. Where does WCSS stop falling fast? Where is the silhouette highest? Then try data with no groups at all.</span></div>
      <div class="bench-b">
        <div class="c5a-stack"><canvas class="c5a-pts" aria-label="The data colored by the k-means clusters for the chosen k"></canvas></div>
        <div class="panel">
          <div class="c5a-seg" role="group" aria-label="Data set"><button type="button" class="btn" data-d="blobs" aria-pressed="true">Four groups</button><button type="button" class="btn" data-d="uniform" aria-pressed="false">No groups</button></div>
          <div class="ctl"><div class="r"><label for="${id}k">Number of clusters k</label><output></output></div><input id="${id}k" type="range" min="1" max="${KMAX}" step="1" value="${k}"></div>
          <div><div class="mini">WCSS (elbow) and mean silhouette against k</div><canvas class="c5a-curve" aria-label="WCSS and mean silhouette for k from 1 to 8"></canvas>
          <div class="c5a-key"><span><i style="background:var(--p-blue)"></i>WCSS</span><span><i style="background:var(--p-orange)"></i>mean silhouette</span></div></div>
          <div class="metrics"><div><span>WCSS</span><b>–</b></div><div><span>Silhouette</span><b>–</b></div><div><span>Best silhouette at</span><b>–</b></div></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s);
    const cvP = $('.c5a-pts'), cvC = $('.c5a-curve'), kIn = $('#' + id + 'k'), out = $('.ctl output'), M = el.querySelectorAll('.metrics b');
    function drawCurve(t, rows) {
      const A = fit(cvC, 2.1, 9);
      if (!A) return;
      const c = A.ctx, pl = A.fs * 1.4, pr = A.fs * 1.6, pt = A.fs * 0.6, pb = A.fs * 1.4;
      const pw = A.w - pl - pr, ph = A.h - pt - pb, X = kk => pl + (kk - 1) / (KMAX - 1) * pw, J1 = rows[0].J;
      c.strokeStyle = t.ink2; c.lineWidth = 1;
      c.beginPath(); c.moveTo(pl, pt); c.lineTo(pl, pt + ph); c.lineTo(pl + pw, pt + ph); c.lineTo(pl + pw, pt); c.stroke();
      for (let kk = 1; kk <= KMAX; kk++) text(c, t, String(kk), X(kk), pt + ph + A.fs * 0.6, kk === k ? t.ink : t.ink2, A.fs * 0.62, 'center', kk === k ? 800 : 600);
      text(c, t, 'max', pl - 3, pt + 2, t.blue, A.fs * 0.55, 'right');
      text(c, t, '1', pl + pw + 3, pt + 2, t.orange, A.fs * 0.55);
      text(c, t, '0', pl + pw + 3, pt + ph, t.orange, A.fs * 0.55);
      c.strokeStyle = t.ink; c.setLineDash([3, 3]); c.beginPath(); c.moveTo(X(k), pt); c.lineTo(X(k), pt + ph); c.stroke(); c.setLineDash([]);
      const line = (vals, color) => {
        c.strokeStyle = color; c.lineWidth = 2; c.beginPath();
        let started = false;
        vals.forEach((v, i) => { if (v == null) return; const x = X(i + 1), y = pt + (1 - v) * ph; started ? c.lineTo(x, y) : c.moveTo(x, y); started = true; });
        c.stroke();
        vals.forEach((v, i) => { if (v != null) dot(c, X(i + 1), pt + (1 - v) * ph, A.fs * (i + 1 === k ? 0.32 : 0.2), color, t.surface, 1.2); });
      };
      line(rows.map(r => r.J / J1), t.blue);
      line(rows.map(r => r.s == null ? null : Math.max(0, r.s)), t.orange);
    }
    function draw() {
      if (dead) return;
      const D = get(), t = theme(), row = D.rows[k - 1];
      out.textContent = String(k);
      scatter(cvP, t, D.X, row.lab, row.C, { box: D.box, ratio: 1.15, r: 0.2 });
      drawCurve(t, D.rows);
      let bk = 2;
      for (const r of D.rows) if (r.s != null && r.s > D.rows[bk - 1].s) bk = r.k;
      M[0].textContent = row.J.toFixed(0); M[1].textContent = row.s == null ? 'n/a' : row.s.toFixed(2); M[2].textContent = 'k = ' + bk;
    }
    kIn.addEventListener('input', () => { k = +kIn.value; draw(); });
    el.querySelectorAll('[data-d]').forEach(b => b.onclick = () => {
      kind = b.dataset.d;
      el.querySelectorAll('[data-d]').forEach(q => q.setAttribute('aria-pressed', String(q === b)));
      draw();
    });
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, destroy() { dead = true; ro.disconnect(); } };
  };

  /* =====================================================================
     c5quant: k-means on pixel colors
     ===================================================================== */
  W.c5quant = function (el) {
    const id = 'c5a' + (++uid), PW = 120, PH = 80, px = picture(PW, PH), KS = [2, 4, 8, 16, 32, 64], cache = {};
    let ki = 2, dead = false;
    const nColors = new Set(px.map(c => c.map(Math.round).join(','))).size;
    el.classList.add('c5a');
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'Color quantization'}</b><span class="c5a-hint">Every pixel is a point in 3-D color space (red, green, blue). k-means groups the colors; each pixel is then painted with its centroid.</span></div>
      <div class="bench-b">
        <div class="c5a-stack">
          <div class="c5a-pics"><figure><canvas class="c5a-orig" aria-label="The original picture"></canvas><figcaption>Original: ${nColors.toLocaleString()} colors</figcaption></figure>
          <figure><canvas class="c5a-q" aria-label="The picture painted with k colors"></canvas><figcaption class="c5a-qcap"></figcaption></figure></div>
          <div><div class="mini">The k colors (the centroids)</div><div class="c5a-pal"></div></div>
        </div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="${id}k">Number of colors k</label><output></output></div><input id="${id}k" type="range" min="0" max="${KS.length - 1}" step="1" value="${ki}"></div>
          <div class="metrics"><div><span>Bits per pixel</span><b>–</b></div><div><span>Size vs. 24-bit</span><b>–</b></div><div><span>Color error (RMS)</span><b>–</b></div></div>
          <div class="c5a-note">Storing a pixel takes 24 bits in full color but only log<sub>2</sub> k bits as an index into the table of k colors. Small k: big savings, visible bands. Where does the picture start to look right?</div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s);
    const cvO = $('.c5a-orig'), cvQ = $('.c5a-q'), kIn = $('#' + id + 'k'), out = $('.ctl output'), M = el.querySelectorAll('.metrics b'), pal = $('.c5a-pal'), qcap = $('.c5a-qcap');
    function paint(cv, colorOf) {
      if (!cv.offsetParent || !cv.clientWidth) return;
      const w = cv.clientWidth, h = Math.round(w * PH / PW);
      cv.style.height = h + 'px';
      cv.width = PW; cv.height = PH;
      const c = cv.getContext('2d'), img = c.createImageData(PW, PH);
      for (let i = 0; i < px.length; i++) { const q = colorOf(i); img.data[4 * i] = q[0]; img.data[4 * i + 1] = q[1]; img.data[4 * i + 2] = q[2]; img.data[4 * i + 3] = 255; }
      c.putImageData(img, 0, 0);
    }
    function draw() {
      if (dead) return;
      const k = KS[ki];
      if (!cache[k]) cache[k] = quantize(px, k, 3);
      const Q = cache[k], bits = Math.log2(k);
      out.textContent = String(k);
      paint(cvO, i => px[i]);
      paint(cvQ, i => Q.C[Q.lab[i]]);
      qcap.textContent = 'k-means with k = ' + k;
      pal.classList.toggle('dense', Q.C.length > 32);
      pal.innerHTML = Q.C.map(c => `<span style="background:rgb(${c.map(Math.round).join(',')})"></span>`).join('');
      M[0].textContent = bits.toFixed(0); M[1].textContent = Math.round(100 * bits / 24) + '%'; M[2].textContent = Q.rmse.toFixed(1);
    }
    kIn.addEventListener('input', () => { ki = +kIn.value; draw(); });
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, destroy() { dead = true; ro.disconnect(); } };
  };
  /* =====================================================================
     Shared drawing for section 5.2: dendrograms and soft cluster shapes
     ===================================================================== */
  const LINKS = [['single', 'Single'], ['complete', 'Complete'], ['average', 'Average'], ['ward', 'Ward']];
  function seg(name, items, cur, four) {
    return `<div class="c5a-seg${four ? ' four' : ''}" role="group" aria-label="${name}">` +
      items.map(([v, l]) => `<button type="button" class="btn" data-v="${v}" aria-pressed="${v === cur}">${l}</button>`).join('') + '</div>';
  }
  function wireSeg(box, cb) {
    box.querySelectorAll('[data-v]').forEach(b => b.onclick = () => {
      box.querySelectorAll('[data-v]').forEach(q => q.setAttribute('aria-pressed', String(q === b)));
      cb(b.dataset.v);
    });
  }
  function hull2(P) {
    const Q = P.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    if (Q.length < 3) return Q;
    const cr = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    const lo = [], up = [];
    for (const p of Q) { while (lo.length >= 2 && cr(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop(); lo.push(p); }
    for (let i = Q.length - 1; i >= 0; i--) { const p = Q[i]; while (up.length >= 2 && cr(up[up.length - 2], up[up.length - 1], p) <= 0) up.pop(); up.push(p); }
    return lo.slice(0, -1).concat(up.slice(0, -1));
  }
  // a soft rounded shape around pixel points: their hull with a thick round stroke, in an opaque soft color
  function softShape(c, P, color, pad) {
    const H = hull2(P);
    c.save(); c.fillStyle = c.strokeStyle = color; c.lineWidth = 2 * pad; c.lineJoin = c.lineCap = 'round';
    c.beginPath(); H.forEach((p, i) => i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]));
    if (H.length > 2) c.closePath();
    c.stroke(); if (H.length > 2) c.fill();
    c.restore();
  }
  // dendrogram: merges 0..upto-1 drawn; colorOf(node) gives a color or null (neutral); band = [lo, hi] shaded
  function drawTree(cv, t, Z, info, o) {
    const A = fit(cv, o.ratio || 1.7, o.cap || 9.5);
    if (!A) return null;
    const c = A.ctx, n = info.n, pl = A.fs * 2.1, pr = A.fs * 0.4, pt = A.fs * 0.6, pb = A.fs * 0.7;
    const pw = A.w - pl - pr, ph = A.h - pt - pb, hmax = o.hmax, Y = v => pt + ph - v / hmax * ph;
    const xs = new Array(2 * n - 1), hs = new Array(2 * n - 1).fill(0);
    info.order.forEach((leaf, i) => { xs[leaf] = pl + (i + 0.5) * pw / n; });
    if (o.band) { c.save(); c.globalAlpha = 0.25; c.fillStyle = G.css('--p-gold'); c.fillRect(pl, Y(o.band[1]), pw, Y(o.band[0]) - Y(o.band[1])); c.restore(); }
    c.strokeStyle = t.ink2; c.lineWidth = 1;
    c.beginPath(); c.moveTo(pl - 3, pt); c.lineTo(pl - 3, pt + ph); c.stroke();
    text(c, t, hmax >= 10 ? hmax.toFixed(0) : hmax.toFixed(1), pl - 6, pt + 2, t.ink2, A.fs * 0.58, 'right');
    text(c, t, '0', pl - 6, pt + ph, t.ink2, A.fs * 0.58, 'right');
    c.save(); c.translate(A.fs * 0.55, pt + ph / 2); c.rotate(-Math.PI / 2); text(c, t, 'height', 0, 0, t.ink2, A.fs * 0.58, 'center'); c.restore();
    for (let s = 0; s < Z.length; s++) {
      const [a, b, h] = Z[s], node = n + s;
      xs[node] = (xs[a] + xs[b]) / 2; hs[node] = h;
      if (s >= o.upto) continue;
      const col = o.colorOf ? o.colorOf(node) : null;
      c.strokeStyle = s === o.upto - 1 && o.mark ? t.ink : (col || t.ink2);
      c.lineWidth = s === o.upto - 1 && o.mark ? 2.6 : 1.6; c.lineJoin = 'round';
      c.beginPath(); c.moveTo(xs[a], Y(hs[a])); c.lineTo(xs[a], Y(h)); c.lineTo(xs[b], Y(h)); c.lineTo(xs[b], Y(hs[b])); c.stroke();
    }
    if (o.leafColor) for (let i = 0; i < n; i++) dot(c, xs[i], pt + ph, Math.max(1.6, A.fs * 0.13), o.leafColor(i));
    if (o.cutH != null) {
      c.strokeStyle = t.ink; c.lineWidth = 1.6; c.setLineDash([6, 4]);
      c.beginPath(); c.moveTo(pl - 3, Y(o.cutH)); c.lineTo(pl + pw, Y(o.cutH)); c.stroke(); c.setLineDash([]);
    }
    return { A, Y, pt, ph, hmax };
  }
  const uniformColor = (mem, lab, t) => { const l = lab[mem[0]]; for (const i of mem) if (lab[i] !== l) return null; return t.pal[l % t.pal.length]; };

  /* =====================================================================
     c5merge: agglomerative clustering one merge at a time
     ===================================================================== */
  W.c5merge = function (el) {
    const X = bridgeData(), n = X.length, box = boundsOf(X, 0.12), cache = {};
    let method = 'single', at = 0, timer = 0, dead = false;
    const get = () => {
      if (!cache[method]) {
        const Z = agglo(X, method), info = treeInfo(Z);
        cache[method] = { Z, info, final: cutK(Z, 4, info.order), two: cutK(Z, 2, info.order) };
      }
      return cache[method];
    };
    el.classList.add('c5a');
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'Agglomerative clustering, one merge at a time'}</b><span class="c5a-hint">${n} points. Each step merges the two closest clusters; the tree on the right records the height of every merge.</span></div>
      <div class="bench-b">
        <div class="c5a-stack"><canvas class="c5a-pts" aria-label="The points; every cluster with more than one point is a soft colored shape; the latest merge is marked with a dashed line"></canvas></div>
        <div class="panel">
          ${seg('Linkage', LINKS, method, true)}
          <div><div class="mini">The dendrogram so far</div><canvas class="c5a-tree" aria-label="The dendrogram of the merges made so far"></canvas></div>
          <div class="metrics"><div><span>Clusters</span><b>–</b></div><div><span>Last height</span><b>–</b></div><div><span>Split at 2</span><b>–</b></div></div>
          <div class="c5a-note" aria-live="polite"></div>
          <div class="btns"><button type="button" class="btn primary" data-a="step">Step</button><button type="button" class="btn" data-a="play">Play</button><button type="button" class="btn" data-a="reset">Reset</button></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s);
    const cvP = $('.c5a-pts'), cvT = $('.c5a-tree'), M = el.querySelectorAll('.metrics b'), note = $('.c5a-note');
    const how = { single: 'closest pair of points', complete: 'farthest pair of points', average: 'mean distance over all pairs', ward: 'smallest increase in squared spread' };
    function draw() {
      if (dead) return;
      const t = theme(), D = get(), Z = D.Z, info = D.info;
      const lab = labelsAfter(Z, at, info.order);
      // scatter: soft shapes for clusters with two or more points, colored by the final four-cluster cut
      const A = fit(cvP, 1.25, 15);
      if (A) {
        const c = A.ctx, m = isoMap(A.w, A.h, box, A.fs * 0.6), r = Math.max(2.6, A.fs * 0.2), groups = new Map();
        lab.forEach((l, i) => { if (!groups.has(l)) groups.set(l, []); groups.get(l).push(i); });
        const colOf = mem => uniformColor(mem, D.final, t) || t.ink2;
        const softOf = mem => { const l = D.final[mem[0]]; return mem.every(i => D.final[i] === l) ? t.soft[l % t.soft.length] : t.soft[7]; };
        // larger clusters first, so a small cluster's shape is never hidden under a big one
        [...groups.values()].filter(mem => mem.length > 1).sort((u, v) => v.length - u.length)
          .forEach(mem => softShape(c, mem.map(i => [m.X(X[i][0]), m.Y(X[i][1])]), softOf(mem), A.fs * 0.75));
        if (at > 0) {
          const [a, b] = Z[at - 1], ma = info.mem[a], mb = info.mem[b];
          let p = null, q = null;
          if (method === 'single' || method === 'complete') {
            let best = method === 'single' ? Infinity : -1;
            for (const i of ma) for (const j of mb) { const d = d2(X[i], X[j]); if (method === 'single' ? d < best : d > best) { best = d; p = X[i]; q = X[j]; } }
          } else {
            const mean = mm => [mm.reduce((s, i) => s + X[i][0], 0) / mm.length, mm.reduce((s, i) => s + X[i][1], 0) / mm.length];
            p = mean(ma); q = mean(mb);
          }
          c.strokeStyle = t.ink; c.lineWidth = 2; c.setLineDash([5, 4]);
          c.beginPath(); c.moveTo(m.X(p[0]), m.Y(p[1])); c.lineTo(m.X(q[0]), m.Y(q[1])); c.stroke(); c.setLineDash([]);
        }
        groups.forEach(mem => mem.forEach(i => dot(c, m.X(X[i][0]), m.Y(X[i][1]), r, mem.length > 1 ? colOf(mem) : t.ink2, t.surface, 1)));
      }
      drawTree(cvT, t, Z, info, { upto: at, hmax: Z[n - 2][2] * 1.05, mark: true, colorOf: node => uniformColor(info.mem[node], D.final, t), ratio: 1.75, cap: 8 });
      M[0].textContent = String(n - at);
      M[1].textContent = at ? Z[at - 1][2].toFixed(2) : '–';
      if (at >= n - 2) { const sz = [0, 0]; D.two.forEach(l => sz[l]++); sz.sort((u, v) => v - u); M[2].textContent = sz[0] + ' + ' + sz[1]; } else M[2].textContent = '–';
      if (!at) note.innerHTML = 'Every point is its own cluster. Linkage: <b>' + method + '</b>, distance between clusters = ' + how[method] + '. Press Step or Play.';
      else {
        const [a, b, h] = Z[at - 1], sa = info.mem[a].length, sb = info.mem[b].length;
        note.innerHTML = (at === n - 1 ? '<b>Done.</b> The last merge joins everything' : 'Merge ' + at + ' of ' + (n - 1) + ': a cluster of ' + sa + ' and a cluster of ' + sb) + ' at height <b>' + h.toFixed(2) + '</b> (' + how[method] + ', dashed).';
      }
    }
    const stop = () => { if (timer) clearInterval(timer); timer = 0; $('[data-a=play]').textContent = 'Play'; };
    function play() {
      if (timer) return stop();
      if (at >= n - 1) at = 0;
      if (reduced()) { at = n - 1; draw(); return; }
      $('[data-a=play]').textContent = 'Pause';
      timer = setInterval(() => {
        if (dead || !el.offsetParent) return stop();
        if (at >= n - 1) return stop();
        at++; draw();
      }, 520);
    }
    $('[data-a=step]').onclick = () => { stop(); if (at < n - 1) at++; draw(); };
    $('[data-a=play]').onclick = play;
    $('[data-a=reset]').onclick = () => { stop(); at = 0; draw(); };
    wireSeg($('.c5a-seg'), v => { stop(); method = v; at = 0; draw(); });
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, play, destroy() { dead = true; stop(); ro.disconnect(); } };
  };

  /* =====================================================================
     c5cut: cut a dendrogram
     ===================================================================== */
  W.c5cut = function (el) {
    const id = 'c5a' + (++uid), KMAX = 8, cache = {};
    let kind = 'groups', method = 'ward', k = 3, dead = false;
    const get = () => {
      const key = kind + '|' + method;
      if (!cache[key]) {
        const X = cache[kind] || (cache[kind] = cutData(kind)), Z = agglo(X, method), info = treeInfo(Z);
        const h = Z.map(z => z[2]), n = X.length;
        const gapAt = kk => h[n - kk] - h[n - kk - 1];
        let bestK = 2; for (let kk = 2; kk <= KMAX; kk++) if (gapAt(kk) > gapAt(bestK)) bestK = kk;
        cache[key] = { X, Z, info, h, n, gapAt, bestK, box: boundsOf(X, 0.06) };
      }
      return cache[key];
    };
    el.classList.add('c5a');
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'Cut the tree'}</b><span class="c5a-hint">Drag the dashed cut up and down the tree, or move k. The shaded band is the gap around the cut: the wider, the clearer the clusters.</span></div>
      <div class="bench-b">
        <div class="c5a-stack"><canvas class="c5a-pts" aria-label="The data colored by the clusters of the current cut"></canvas></div>
        <div class="panel">
          ${seg('Data set', [['groups', 'Three groups'], ['moons', 'Two moons']], kind, false)}
          ${seg('Linkage', LINKS, method, true)}
          <canvas class="c5a-tree drag" aria-label="The dendrogram with a dashed cut line; drag it to change the number of clusters"></canvas>
          <div class="ctl"><div class="r"><label for="${id}k">Number of clusters k</label><output></output></div><input id="${id}k" type="range" min="1" max="${KMAX}" step="1" value="${k}"></div>
          <div class="metrics"><div><span>Gap at cut</span><b>–</b></div><div><span>Largest gap</span><b>–</b></div><div><span>Sizes</span><b>–</b></div></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s);
    const cvP = $('.c5a-pts'), cvT = $('.c5a-tree'), kIn = $('#' + id + 'k'), out = $('.ctl output'), M = el.querySelectorAll('.metrics b');
    let geo = null;
    function draw() {
      if (dead) return;
      const t = theme(), D = get(), lab = cutK(D.Z, k, D.info.order), n = D.n;
      out.textContent = String(k); kIn.value = String(k);
      scatter(cvP, t, D.X, lab, null, { box: D.box, ratio: 1.2, r: 0.19, cap: 15 });
      const lo = k < n ? D.h[n - k - 1] : 0, hi = k > 1 ? D.h[n - k] : D.h[n - 2] * 1.05;
      geo = drawTree(cvT, t, D.Z, D.info, { upto: n - 1, hmax: D.h[n - 2] * 1.05, band: k > 1 ? [lo, hi] : null, cutH: (lo + hi) / 2,
        colorOf: node => uniformColor(D.info.mem[node], lab, t), leafColor: i => t.pal[lab[i] % t.pal.length], ratio: 1.9, cap: 8.5 });
      M[0].textContent = k > 1 ? D.gapAt(k).toFixed(2) : '–';
      M[1].textContent = 'at k = ' + D.bestK;
      const sz = new Array(k).fill(0); lab.forEach(l => sz[l]++); sz.sort((u, v) => v - u);
      M[2].textContent = k <= 4 ? sz.join('+') : sz.slice(0, 3).join('+') + '+…';
    }
    // dragging the cut: the height under the pointer decides k (merges above the cut + 1)
    function fromPointer(e) {
      if (!geo) return;
      const r = cvT.getBoundingClientRect(), y = e.clientY - r.top, D = get();
      const hgt = (geo.pt + geo.ph - y) / geo.ph * geo.hmax;
      let kk = 1; for (const h of D.h) if (h > hgt) kk++;
      kk = Math.max(1, Math.min(KMAX, kk));
      if (kk !== k) { k = kk; draw(); }
    }
    let dragging = false;
    cvT.addEventListener('pointerdown', e => { dragging = true; cvT.setPointerCapture(e.pointerId); fromPointer(e); });
    cvT.addEventListener('pointermove', e => { if (dragging) fromPointer(e); });
    const end = () => { dragging = false; };
    cvT.addEventListener('pointerup', end); cvT.addEventListener('pointercancel', end);
    kIn.addEventListener('input', () => { k = +kIn.value; draw(); });
    const segs = el.querySelectorAll('.c5a-seg');
    wireSeg(segs[0], v => { kind = v; draw(); });
    wireSeg(segs[1], v => { method = v; draw(); });
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, destroy() { dead = true; ro.disconnect(); } };
  };
  /* =====================================================================
     DBSCAN helpers: draw points by kind (core filled, border ring, noise dark dot, unvisited faint)
     ===================================================================== */
  const DB_SETS = {};
  function dbGet(kind) {
    if (!DB_SETS[kind]) {
      const d = dbData(kind), n = d.X.length, D = distMatrix(d.X);
      if (d.eps === null) { const kd = kdist(D, n, d.m); d.eps = Math.round(kd[knee(kd)] / d.step) * d.step; }
      d.n = n; d.D = D; d.oneD = d.X[0].length === 1; d.box = d.oneD ? null : boundsOf(d.X, 0.05);
      DB_SETS[kind] = d;
    }
    return DB_SETS[kind];
  }
  // a map from data to pixels; 1-D data use a number line with breaks between the groups of the worked example
  function dbMap(d, w, h, fs) {
    if (!d.oneD) { const m = isoMap(w, h, d.box, fs * 0.6); return { X: p => m.X(p[0]), Y: p => m.Y(p[1]), s: m.s, segs: null }; }
    const segs = [[0.5, 3.2], [7.5, 9.6], [14.5, 15.5]], gap = fs * 1.6, len = segs.reduce((a, q) => a + q[1] - q[0], 0);
    const s = (w - 2 * fs - gap * (segs.length - 1)) / len, starts = [];
    let x = fs; segs.forEach(q => { starts.push(x); x += (q[1] - q[0]) * s + gap; });
    const X1 = v => { for (let i = 0; i < segs.length; i++) if (v >= segs[i][0] - 1e-9 && v <= segs[i][1] + 1e-9) return starts[i] + (v - segs[i][0]) * s; return null; };
    return { X: p => X1(p[0]), Y: () => h * 0.55, s, segs, starts, X1 };
  }
  function dbAxis(c, t, mp, h, fs) {
    c.strokeStyle = t.ink2; c.lineWidth = 1.2;
    mp.segs.forEach((q, i) => {
      const y = h * 0.55, x0 = mp.starts[i], x1 = x0 + (q[1] - q[0]) * mp.s;
      c.beginPath(); c.moveTo(x0, y); c.lineTo(x1, y); c.stroke();
      for (let v = Math.ceil(q[0]); v <= q[1]; v++) { const x = mp.X1(v); c.beginPath(); c.moveTo(x, y - 4); c.lineTo(x, y + 4); c.stroke(); }
      if (i) { const xb = x0 - fs * 0.8; c.beginPath(); c.moveTo(xb - 4, y + 6); c.lineTo(xb + 2, y - 6); c.moveTo(xb + 2, y + 6); c.lineTo(xb + 8, y - 6); c.stroke(); }
    });
  }
  // eps-neighborhood of point p: a circle in 2-D, a band on the number line in 1-D
  function dbHood(c, t, d, mp, p, eps, h, color) {
    c.save(); c.setLineDash([5, 4]); c.lineWidth = 1.6; c.strokeStyle = color; c.fillStyle = color; 
    if (!d.oneD) {
      c.beginPath(); c.arc(mp.X(d.X[p]), mp.Y(d.X[p]), eps * mp.s, 0, 2 * Math.PI);
      c.globalAlpha = 0.12; c.fill(); c.globalAlpha = 1; c.stroke();
    } else {
      const v = d.X[p][0], y = h * 0.55;
      mp.segs.forEach((q, i) => {
        const a = Math.max(v - eps, q[0]), b = Math.min(v + eps, q[1]);
        if (a >= b) return;
        const xa = mp.X1(a), xb = mp.X1(b);
        c.globalAlpha = 0.16; c.fillRect(xa, y - 14, xb - xa, 28); c.globalAlpha = 1; c.strokeRect(xa, y - 14, xb - xa, 28);
      });
    }
    c.restore();
  }
  function dbPoints(c, t, d, mp, st, core, r) {
    for (let i = 0; i < d.n; i++) {
      const x = mp.X(d.X[i]), y = mp.Y(d.X[i]), l = st.lab[i];
      if (l >= 0) {
        const col = t.pal[l % t.pal.length];
        if (core[i]) dot(c, x, y, r, col);
        else dot(c, x, y, r * 0.85, t.surface, col, Math.max(1.4, r * 0.45));
      } else if (st.seen[i]) dot(c, x, y, r * 0.62, t.ink);
      else { c.globalAlpha = 0.35; dot(c, x, y, r * 0.75, t.ink2); c.globalAlpha = 1; }
      if (d.oneD) text(c, t, String(d.X[i][0]), x, mp.Y(d.X[i]) + r + 14, t.ink2, 12, 'center', 700);
    }
  }
  function dbCounts(core, lab) {
    let cl = -1, nc = 0, nb = 0, nn = 0;
    lab.forEach((l, i) => { if (l > cl) cl = l; if (core[i] && l >= 0) nc++; else if (l >= 0) nb++; else nn++; });
    return { k: cl + 1, core: nc, border: nb, noise: nn };
  }
  function slider(id, label, lo, hi, step, v) {
    return `<div class="ctl"><div class="r"><label for="${id}">${label}</label><output></output></div><input id="${id}" type="range" min="${lo}" max="${hi}" step="${step}" value="${v}"></div>`;
  }
  const fmtE = (v, step) => step < 0.1 ? v.toFixed(2) : v.toFixed(1);

  /* =====================================================================
     c5dbscan: DBSCAN one point at a time
     ===================================================================== */
  W.c5dbscan = function (el) {
    const id = 'c5a' + (++uid);
    let kind = 'smiley', d = dbGet(kind), eps = d.eps, m = d.m, tr = null, step = 0, timer = null, dead = false;
    el.classList.add('c5a');
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'DBSCAN step by step'}</b><span class="c5a-hint">Step through the points or play. Move ε or MinPts to see the result at once; Reset to watch it grow again.</span></div>
      <div class="bench-b">
        <div class="c5a-stack">
          <canvas class="c5a-pts" aria-label="The data: core points filled, border points as rings, noise as small dark dots, unvisited points faint"></canvas>
          <div class="c5a-key"><span><i style="background:var(--p-blue)"></i>core</span><span><i class="ring"></i>border</span><span><i style="background:var(--ink);width:.55em;height:.55em"></i>noise</span><span><i style="background:var(--ink-2);opacity:.35"></i>not visited</span></div>
        </div>
        <div class="panel">
          ${seg('Data set', [['1d', '1-D example'], ['moons', 'Moons'], ['smiley', 'Smiley']], kind, false)}
          ${slider(id + 'e', 'Radius ε', d.lo, d.hi, d.step, eps)}
          ${slider(id + 'm', 'MinPts', 2, 10, 1, m)}
          <div class="btns"><button type="button" class="btn primary c5a-step">Step</button><button type="button" class="btn c5a-play">Play</button><button type="button" class="btn c5a-reset">Reset</button></div>
          <div class="c5a-note" aria-live="polite"></div>
          <div class="metrics"><div><span>Clusters</span><b>–</b></div><div><span>Core · border</span><b>–</b></div><div><span>Noise</span><b>–</b></div></div>
        </div>
      </div>`;
    const $ = q => el.querySelector(q);
    const cv = $('.c5a-pts'), eIn = $('#' + id + 'e'), mIn = $('#' + id + 'm'), outs = el.querySelectorAll('.ctl output');
    const note = $('.c5a-note'), Mt = el.querySelectorAll('.metrics b'), playB = $('.c5a-play');
    function compute() { tr = dbscanTrace(d.D, d.n, eps, m); step = tr.ev.length; }
    function stop() { if (timer) { clearInterval(timer); timer = null; } playB.textContent = 'Play'; }
    function say() {
      if (step === 0) { note.innerHTML = 'Every point is unvisited. <b>Step</b> visits them in order.'; return; }
      if (step >= tr.ev.length) {
        const c = dbCounts(tr.core, tr.lab);
        note.innerHTML = `<b>Done.</b> ${c.k} cluster${c.k === 1 ? '' : 's'}: ${c.core} core and ${c.border} border points; ${c.noise} noise point${c.noise === 1 ? '' : 's'}.`;
        return;
      }
      const e = tr.ev[step - 1], cnt = tr.N[e.p].length, nm = d.oneD ? 'The point ' + d.X[e.p][0] : 'This point';
      if (e.t === 'noise') note.innerHTML = `${nm} has ${cnt} point${cnt === 1 ? '' : 's'} within ε, fewer than MinPts = ${m}: <b>noise for now</b>.`;
      else if (e.t === 'start') note.innerHTML = `${nm} has ${cnt} points within ε (at least ${m}): a core point. <b>Start cluster ${e.c + 1}.</b>`;
      else note.innerHTML = `Core point of cluster ${e.c + 1}: ${e.add.length ? `<b>${e.add.length} new point${e.add.length === 1 ? '' : 's'}</b> join the cluster.` : 'every neighbor is already in it.'}`;
    }
    function draw() {
      if (dead) return;
      const A = fit(cv, 1.35, 15);
      outs[0].textContent = fmtE(eps, d.step); outs[1].textContent = String(m);
      if (!A) return;
      const t = theme(), c = A.ctx, mp = dbMap(d, A.w, A.h, A.fs), r = d.oneD ? A.fs * 0.42 : Math.max(2.4, A.fs * 0.2);
      const st = traceState(tr, step), live = step > 0 && step < tr.ev.length ? tr.ev[step - 1] : null;
      if (d.oneD) dbAxis(c, t, mp, A.h, A.fs);
      if (live) dbHood(c, t, d, mp, live.p, eps, A.h, t.pal[2]);
      dbPoints(c, t, d, mp, st, tr.core, r);
      if (live) dot(c, mp.X(d.X[live.p]), mp.Y(d.X[live.p]), r * 1.9, null, t.ink, 1.6);
      const cn = dbCounts(tr.core, st.lab);
      Mt[0].textContent = String(cn.k);
      Mt[1].textContent = cn.core + ' · ' + cn.border;
      Mt[2].textContent = String(st.lab.reduce((a, l, i) => a + (l < 0 && st.seen[i] ? 1 : 0), 0));
      say();
    }
    function adv() { if (step < tr.ev.length) { step++; draw(); } if (step >= tr.ev.length) stop(); }
    $('.c5a-step').onclick = () => { stop(); adv(); };
    $('.c5a-reset').onclick = () => { stop(); step = 0; draw(); };
    playB.onclick = () => {
      if (timer) { stop(); return; }
      if (step >= tr.ev.length) step = 0;
      if (reduced()) { step = tr.ev.length; draw(); return; }
      playB.textContent = 'Pause';
      const dt = Math.max(14, Math.min(420, 9000 / tr.ev.length));
      timer = setInterval(() => { if (!cv.offsetParent) { stop(); return; } adv(); }, dt);
    };
    eIn.addEventListener('input', () => { stop(); eps = +eIn.value; compute(); draw(); });
    mIn.addEventListener('input', () => { stop(); m = +mIn.value; compute(); draw(); });
    wireSeg(el.querySelector('.c5a-seg'), v => {
      stop(); kind = v; d = dbGet(kind); eps = d.eps; m = d.m;
      eIn.min = d.lo; eIn.max = d.hi; eIn.step = d.step; eIn.value = eps; mIn.value = m;
      compute(); draw();
    });
    compute();
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, destroy() { dead = true; stop(); ro.disconnect(); } };
  };

  /* =====================================================================
     c5eps: choose eps on the k-distance plot
     ===================================================================== */
  W.c5eps = function (el) {
    const id = 'c5a' + (++uid);
    let kind = 'moons', d = dbGet(kind), m = d.m, eps = d.eps, kd = null, ki = 0, geo = null, dead = false;
    el.classList.add('c5a');
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'Choose ε'}</b><span class="c5a-hint">Drag the dashed line on the k-distance plot, or use the slider. The gold dot is the knee.</span></div>
      <div class="bench-b">
        <div class="c5a-stack">
          <canvas class="c5a-pts" aria-label="The data colored by the DBSCAN result for the chosen epsilon"></canvas>
          <div class="c5a-key"><span><i style="background:var(--p-blue)"></i>core</span><span><i class="ring"></i>border</span><span><i style="background:var(--ink);width:.55em;height:.55em"></i>noise</span></div>
        </div>
        <div class="panel">
          ${seg('Data set', [['moons', 'Moons'], ['dens', 'Three densities']], kind, false)}
          <canvas class="c5a-kd drag" aria-label="The k-distance plot: distance to the (MinPts - 1)-th nearest neighbor, sorted; a dashed line marks epsilon; drag it"></canvas>
          ${slider(id + 'e', 'Radius ε', 0.04, 1, 0.01, eps)}
          ${slider(id + 'm', 'MinPts', 3, 10, 1, m)}
          <div class="metrics"><div><span>Clusters</span><b>–</b></div><div><span>Noise</span><b>–</b></div><div><span>Knee at</span><b>–</b></div></div>
        </div>
      </div>`;
    const $ = q => el.querySelector(q);
    const cvP = $('.c5a-pts'), cvK = $('.c5a-kd'), eIn = $('#' + id + 'e'), mIn = $('#' + id + 'm'), outs = el.querySelectorAll('.ctl output'), Mt = el.querySelectorAll('.metrics b');
    const span = () => [d.lo, d.hi];
    function curve() { kd = kdist(d.D, d.n, m); ki = knee(kd); }
    function draw() {
      if (dead) return;
      const t = theme(), [lo, hi] = span();
      outs[0].textContent = eps.toFixed(2); outs[1].textContent = String(m);
      eIn.min = lo; eIn.max = hi; eIn.value = eps;
      const tr = dbscanTrace(d.D, d.n, eps, m), st = { lab: tr.lab, seen: tr.lab.map(() => true) }, cn = dbCounts(tr.core, tr.lab);
      Mt[0].textContent = String(cn.k); Mt[1].textContent = String(cn.noise); Mt[2].textContent = 'ε ≈ ' + kd[ki].toFixed(2);
      const A = fit(cvP, 1.35, 15);
      if (A) { const mp = dbMap(d, A.w, A.h, A.fs); dbPoints(A.ctx, t, d, mp, st, tr.core, Math.max(2.2, A.fs * 0.17)); }
      const B = fit(cvK, 1.9, 8.5);
      if (!B) return;
      const c = B.ctx, pl = B.fs * 2.4, pr = B.fs * 0.6, pt = B.fs * 0.6, pb = B.fs * 1.5, pw = B.w - pl - pr, ph = B.h - pt - pb;
      const X_ = i => pl + i / (kd.length - 1) * pw, Y_ = v => pt + ph - Math.min(v, hi) / hi * ph;
      geo = { pt, ph, hi };
      c.strokeStyle = t.ink2; c.lineWidth = 1; c.beginPath(); c.moveTo(pl, pt); c.lineTo(pl, pt + ph); c.lineTo(pl + pw, pt + ph); c.stroke();
      [0, hi / 2, hi].forEach(v => text(c, t, v.toFixed(2), pl - 4, Y_(v), t.ink2, B.fs * 0.66, 'right', 600));
      text(c, t, 'points sorted by distance to neighbor ' + (m - 1), pl + pw / 2, B.h - B.fs * 0.6, t.ink2, B.fs * 0.66, 'center', 600);
      // the part of the curve below eps: these points are core points
      let ncore = 0; kd.forEach(v => { if (v <= eps + 1e-9) ncore++; });
      c.fillStyle = t.soft[0]; c.beginPath(); c.moveTo(X_(0), pt + ph);
      for (let i = 0; i < ncore; i++) c.lineTo(X_(i), Y_(kd[i]));
      if (ncore) c.lineTo(X_(ncore - 1), pt + ph);
      c.closePath(); c.fill();
      c.strokeStyle = t.pal[0]; c.lineWidth = 2; c.beginPath(); kd.forEach((v, i) => i ? c.lineTo(X_(i), Y_(v)) : c.moveTo(X_(i), Y_(v))); c.stroke();
      dot(c, X_(ki), Y_(kd[ki]), B.fs * 0.3, t.pal[4], t.surface, 1.5);
      c.save(); c.setLineDash([6, 4]); c.strokeStyle = t.pal[6]; c.lineWidth = 2; c.beginPath(); c.moveTo(pl, Y_(eps)); c.lineTo(pl + pw, Y_(eps)); c.stroke(); c.restore();
      text(c, t, 'ε = ' + eps.toFixed(2) + ' · ' + ncore + ' core', pl + pw - 4, Y_(eps) - B.fs * 0.55, t.pal[6], B.fs * 0.72, 'right', 700);
    }
    function fromPointer(e) {
      if (!geo) return;
      const r = cvK.getBoundingClientRect(), y = e.clientY - r.top, [lo, hi] = span();
      const v = Math.max(lo, Math.min(hi, (geo.pt + geo.ph - y) / geo.ph * geo.hi));
      const nv = Math.round(v * 100) / 100;
      if (nv !== eps) { eps = nv; draw(); }
    }
    let dragging = false;
    cvK.addEventListener('pointerdown', e => { dragging = true; cvK.setPointerCapture(e.pointerId); fromPointer(e); });
    cvK.addEventListener('pointermove', e => { if (dragging) fromPointer(e); });
    const end = () => { dragging = false; };
    cvK.addEventListener('pointerup', end); cvK.addEventListener('pointercancel', end);
    eIn.addEventListener('input', () => { eps = +eIn.value; draw(); });
    mIn.addEventListener('input', () => { m = +mIn.value; curve(); draw(); });
    wireSeg(el.querySelector('.c5a-seg'), v => { kind = v; d = dbGet(kind); m = d.m; mIn.value = m; curve(); eps = Math.round(kd[ki] * 100) / 100; draw(); });
    curve(); eps = Math.round(kd[ki] * 100) / 100;
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, destroy() { dead = true; ro.disconnect(); } };
  };

  /* =====================================================================
     c5soft: two Gaussians on a line, the responsibility of component 1 and its borders
     ===================================================================== */
  W.c5soft = function (el) {
    const id = 'c5a' + (++uid), EX = { pi: 0.6, mu: 3, sd: 1 }, XR = [-4, 8];
    let pi1 = EX.pi, mu2 = EX.mu, sd2 = EX.sd, dead = false;
    el.classList.add('c5a');
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'Responsibilities on a line'}</b><span class="c5a-hint">Component 1 is fixed at mean 0, width 1. Move the weight, and the mean and width of component 2.</span></div>
      <div class="bench-b">
        <div class="c5a-stack">
          <canvas class="c5a-pts" aria-label="Top: the two weighted bell curves and their sum. Bottom: the responsibility of component 1 at every x, with dashed lines where it equals one half"></canvas>
          <div class="c5a-key"><span><i style="background:var(--p-blue)"></i>component 1</span><span><i style="background:var(--p-orange)"></i>component 2</span><span><i style="background:var(--ink)"></i>mixture</span></div>
        </div>
        <div class="panel">
          ${slider(id + 'p', 'Weight π₁ of component 1', 0.05, 0.95, 0.05, pi1)}
          ${slider(id + 'm', 'Mean μ₂ of component 2', 0.5, 6, 0.1, mu2)}
          ${slider(id + 's', 'Width σ₂ of component 2', 0.3, 3, 0.1, sd2)}
          <div class="btns"><button type="button" class="btn c5a-ex">Back to the worked example</button></div>
          <div class="c5a-note" aria-live="polite"></div>
          <div class="metrics"><div><span>γ₁ at x = 1.5</span><b>–</b></div><div><span>Borders</span><b>–</b></div><div><span>Border at</span><b>–</b></div></div>
        </div>
      </div>`;
    const $ = q => el.querySelector(q);
    const cv = $('.c5a-pts'), ins = [$('#' + id + 'p'), $('#' + id + 'm'), $('#' + id + 's')], outs = el.querySelectorAll('.ctl output'), Mt = el.querySelectorAll('.metrics b'), note = $('.c5a-note');
    function draw() {
      if (dead) return;
      outs[0].textContent = pi1.toFixed(2); outs[1].textContent = mu2.toFixed(1); outs[2].textContent = sd2.toFixed(1);
      const B = softBorders(pi1, mu2, sd2).filter(x => x > XR[0] && x < XR[1]), g15 = soft1d(1.5, pi1, mu2, sd2);
      Mt[0].textContent = (g15 * 100).toFixed(0) + '%';
      Mt[1].textContent = String(B.length);
      Mt[2].textContent = B.length ? B.map(x => x.toFixed(2)).join(', ') : 'none';
      Mt[2].style.cssText = B.length > 1 ? 'font-size:.72em;white-space:nowrap;line-height:1.75' : 'white-space:nowrap';   // two values on one line: the widget keeps its height
      note.innerHTML = B.length === 2 ? 'Component 2 is wider, so it wins again <b>far out on both sides</b>: two borders.'
        : (Math.abs(sd2 - 1) < 1e-9 ? 'Equal widths: one straight border. A larger weight pushes it toward the <b>other</b> component.' : 'Different widths: the border is no longer halfway; with a large enough gap a second border appears.');
      const A = fit(cv, 1.5, 15);
      if (!A) return;
      const t = theme(), c = A.ctx, pl = A.fs * 0.8, pr = A.fs * 0.8, pt = A.fs * 0.6, gap = A.fs * 1.9, sh = A.h * 0.24;
      const pw = A.w - pl - pr, ph = A.h - pt - gap - sh - A.fs * 1.4;
      const X_ = x => pl + (x - XR[0]) / (XR[1] - XR[0]) * pw;
      const xs = []; for (let i = 0; i <= 300; i++) xs.push(XR[0] + (XR[1] - XR[0]) * i / 300);
      const c1 = xs.map(x => pi1 * npdf(x, 0, 1)), c2 = xs.map(x => (1 - pi1) * npdf(x, mu2, sd2)), top = Math.max(...xs.map((x, i) => c1[i] + c2[i])) * 1.08;
      const Y_ = v => pt + ph - v / top * ph;
      const curve = (vals, stroke, fill, lw) => {
        c.beginPath(); xs.forEach((x, i) => i ? c.lineTo(X_(x), Y_(vals[i])) : c.moveTo(X_(x), Y_(vals[i])));
        if (fill) { c.lineTo(X_(XR[1]), Y_(0)); c.lineTo(X_(XR[0]), Y_(0)); c.closePath(); c.fillStyle = fill; c.fill();
          c.beginPath(); xs.forEach((x, i) => i ? c.lineTo(X_(x), Y_(vals[i])) : c.moveTo(X_(x), Y_(vals[i]))); }
        c.strokeStyle = stroke; c.lineWidth = lw; c.stroke();
      };
      curve(c1, t.pal[0], t.soft[0], 2); curve(c2, t.pal[1], t.soft[1], 2); curve(xs.map((x, i) => c1[i] + c2[i]), t.ink, null, 2.6);
      c.strokeStyle = t.ink2; c.lineWidth = 1; c.beginPath(); c.moveTo(pl, Y_(0)); c.lineTo(pl + pw, Y_(0)); c.stroke();
      for (let x = XR[0]; x <= XR[1]; x += 2) text(c, t, String(x), X_(x), Y_(0) + A.fs * 0.7, t.ink2, A.fs * 0.66, 'center', 600);
      // responsibility strip: blue below the curve (component 1), orange above
      const s0 = pt + ph + gap, S_ = g => s0 + (1 - g) * sh;
      const gs = xs.map(x => soft1d(x, pi1, mu2, sd2));
      c.fillStyle = t.soft[1]; c.fillRect(pl, s0, pw, sh);
      c.beginPath(); c.moveTo(X_(XR[0]), s0 + sh); xs.forEach((x, i) => c.lineTo(X_(x), S_(gs[i]))); c.lineTo(X_(XR[1]), s0 + sh); c.closePath(); c.fillStyle = t.soft[0]; c.fill();
      c.beginPath(); xs.forEach((x, i) => i ? c.lineTo(X_(x), S_(gs[i])) : c.moveTo(X_(x), S_(gs[i]))); c.strokeStyle = t.pal[0]; c.lineWidth = 2; c.stroke();
      c.strokeStyle = t.line; c.lineWidth = 1; c.strokeRect(pl, s0, pw, sh);
      text(c, t, 'γ₁(x): 1 at the top, 0 at the bottom', pl + 4, s0 - A.fs * 0.55, t.ink2, A.fs * 0.66, 'left', 600);
      c.save(); c.setLineDash([5, 4]); c.strokeStyle = t.ink; c.lineWidth = 1.4;
      B.forEach(b => { c.beginPath(); c.moveTo(X_(b), pt); c.lineTo(X_(b), s0 + sh); c.stroke(); });
      c.restore();
      B.forEach(b => text(c, t, b.toFixed(2), X_(b), s0 + sh + A.fs * 0.7, t.ink, A.fs * 0.68, 'center', 700));
      dot(c, X_(1.5), S_(g15), A.fs * 0.3, t.pal[4], t.surface, 1.5);
      text(c, t, 'x = 1.5: ' + (g15 * 100).toFixed(0) + '%', X_(1.5) + A.fs * 0.5, S_(g15) + (g15 > 0.5 ? A.fs * 0.6 : -A.fs * 0.6), t.ink, A.fs * 0.68, 'left', 700);
    }
    ins[0].addEventListener('input', () => { pi1 = +ins[0].value; draw(); });
    ins[1].addEventListener('input', () => { mu2 = +ins[1].value; draw(); });
    ins[2].addEventListener('input', () => { sd2 = +ins[2].value; draw(); });
    $('.c5a-ex').onclick = () => { pi1 = EX.pi; mu2 = EX.mu; sd2 = EX.sd; ins[0].value = pi1; ins[1].value = mu2; ins[2].value = sd2; draw(); };
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, destroy() { dead = true; ro.disconnect(); } };
  };

  /* =====================================================================
     c5em: EM for a Gaussian mixture, one round at a time
     ===================================================================== */
  const GMM_SETS = {};
  const gmmGet = kind => GMM_SETS[kind] || (GMM_SETS[kind] = gmmData(kind));
  const EM_REG = 1e-3, EM_TOL = 1e-7, EM_MAX = 300;
  W.c5em = function (el) {
    const id = 'c5a' + (++uid);
    let kind = 'four', d = gmmGet(kind), K = d.K, cov = 'full', seed = d.seed, hist, lls, R, timer = null, dead = false, done = false;
    el.classList.add('c5a');
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'EM for a Gaussian mixture'}</b><span class="c5a-hint">Step through EM or play. New start picks other random points as the first means.</span></div>
      <div class="bench-b">
        <div class="c5a-stack">
          <canvas class="c5a-pts" aria-label="The data colored by the most responsible component, faded where unsure, with the ellipse of each component"></canvas>
          <div class="c5a-key"><span>color: most responsible component</span><span>faded: unsure</span><span>ellipse: about 86% of a component</span></div>
        </div>
        <div class="panel">
          ${seg('Data set', [['stretch', 'Stretched'], ['four', 'Four groups'], ['overlap', 'Overlap']], kind, false)}
          ${seg('Covariance', [['full', 'Full'], ['diag', 'Diagonal'], ['spherical', 'Round']], cov, false)}
          ${slider(id + 'k', 'Components K', 1, 6, 1, K)}
          <div class="btns"><button type="button" class="btn primary c5a-step">Step</button><button type="button" class="btn c5a-play">Play</button><button type="button" class="btn c5a-new">New start</button></div>
          <canvas class="c5a-ll" aria-label="Log-likelihood per point after every round of EM"></canvas>
          <div class="metrics"><div><span>Round</span><b>–</b></div><div><span>Log-lik. per point</span><b>–</b></div><div><span>BIC</span><b>–</b></div></div>
        </div>
      </div>`;
    const $ = q => el.querySelector(q);
    const cv = $('.c5a-pts'), cl = $('.c5a-ll'), kIn = $('#' + id + 'k'), kOut = el.querySelector('.ctl output'), Mt = el.querySelectorAll('.metrics b'), playB = $('.c5a-play');
    const segs = el.querySelectorAll('.c5a-seg');
    function reset() {
      const P0 = gmmStart(d.X, K, seed), e = gmmE(d.X, P0);
      hist = [P0]; lls = [e.ll]; R = e.R; done = false;
    }
    function round() {
      if (done) return;
      const P = gmmM(d.X, R, cov, EM_REG), e = gmmE(d.X, P);
      hist.push(P); lls.push(e.ll); R = e.R;
      if (lls[lls.length - 1] - lls[lls.length - 2] < EM_TOL * d.X.length || hist.length > EM_MAX) done = true;
    }
    function stop() { if (timer) { clearInterval(timer); timer = null; } playB.textContent = 'Play'; }
    function draw() {
      if (dead) return;
      kOut.textContent = String(K);
      const n = d.X.length, T = hist.length - 1, ll = lls[T] / n, P = hist[T];
      Mt[0].textContent = done ? T + ' (done)' : String(T);
      Mt[1].textContent = ll.toFixed(3);
      Mt[2].textContent = (-2 * lls[T] + gmmParams(K, cov) * Math.log(n)).toFixed(0);
      const t = theme(), A = fit(cv, 1.3, 15);
      if (A) {
        const c = A.ctx, m = isoMap(A.w, A.h, d.box || (d.box = boundsOf(d.X, 0.06)), A.fs * 0.4), r = Math.max(2.2, A.fs * 0.18);
        for (let i = 0; i < n; i++) {
          let kb = 0; for (let k = 1; k < K; k++) if (R[i][k] > R[i][kb]) kb = k;
          const conf = K === 1 ? 1 : (R[i][kb] - 1 / K) / (1 - 1 / K);
          c.globalAlpha = 0.18 + 0.82 * conf;
          dot(c, m.X(d.X[i][0]), m.Y(d.X[i][1]), r, t.pal[kb % t.pal.length]);
        }
        c.globalAlpha = 1;
        P.M.forEach((mu, k) => {
          const e = ellipse2(P.S[k]), col = t.pal[k % t.pal.length];
          c.beginPath(); c.ellipse(m.X(mu[0]), m.Y(mu[1]), 2 * e.a * m.s, 2 * e.b * m.s, -e.th, 0, 2 * Math.PI);
          c.strokeStyle = t.surface; c.lineWidth = 4.5; c.stroke(); c.strokeStyle = col; c.lineWidth = 2.2; c.stroke();
          dot(c, m.X(mu[0]), m.Y(mu[1]), A.fs * 0.3, col, t.surface, 1.6);
        });
      }
      const B = fit(cl, 3.4, 5);
      if (!B) return;
      const c = B.ctx, pl = B.fs * 2.6, pr = B.fs * 0.5, pt = B.fs * 0.5, pb = B.fs * 1.2, pw = B.w - pl - pr, ph = B.h - pt - pb;
      const v = lls.map(x => x / n), lo = Math.min(...v), hi = Math.max(...v), span = Math.max(hi - lo, 0.05), Tm = Math.max(10, T);
      const X_ = i => pl + i / Tm * pw, Y_ = y => pt + ph - (y - lo) / span * ph;
      c.strokeStyle = t.ink2; c.lineWidth = 1; c.beginPath(); c.moveTo(pl, pt); c.lineTo(pl, pt + ph); c.lineTo(pl + pw, pt + ph); c.stroke();
      text(c, t, hi.toFixed(2), pl - 4, Y_(hi), t.ink2, B.fs * 0.62, 'right', 600);
      text(c, t, lo.toFixed(2), pl - 4, Y_(lo), t.ink2, B.fs * 0.62, 'right', 600);
      text(c, t, 'log-likelihood per point, by round', pl + pw / 2, B.h - B.fs * 0.5, t.ink2, B.fs * 0.62, 'center', 600);
      c.strokeStyle = t.pal[5]; c.lineWidth = 2; c.beginPath(); v.forEach((y, i) => i ? c.lineTo(X_(i), Y_(y)) : c.moveTo(X_(i), Y_(y))); c.stroke();
      dot(c, X_(T), Y_(v[T]), B.fs * 0.22, t.pal[5]);
    }
    function adv() { round(); draw(); if (done) stop(); }
    $('.c5a-step').onclick = () => { stop(); adv(); };
    $('.c5a-new').onclick = () => { stop(); seed++; reset(); draw(); };
    playB.onclick = () => {
      if (timer) { stop(); return; }
      if (done) { reset(); }
      if (reduced()) { while (!done) round(); draw(); return; }
      playB.textContent = 'Pause';
      timer = setInterval(() => { if (!cv.offsetParent) { stop(); return; } adv(); }, 260);
    };
    kIn.addEventListener('input', () => { stop(); K = +kIn.value; reset(); draw(); });
    wireSeg(segs[0], v => { stop(); kind = v; d = gmmGet(kind); K = d.K; seed = d.seed; kIn.value = K; reset(); draw(); });
    wireSeg(segs[1], v => { stop(); cov = v; reset(); draw(); });
    reset();
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, destroy() { dead = true; stop(); ro.disconnect(); } };
  };
})();
