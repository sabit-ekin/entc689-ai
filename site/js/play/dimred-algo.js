/* Dimensionality reduction lab: the algorithms, with no DOM, so tools/check_playgrounds.py can test them in node
   against scikit-learn. Data sets (Swiss roll, S-curve, clusters, 8 x 8 digits), principal component analysis (PCA),
   classical multidimensional scaling (MDS), Isomap (k-nearest-neighbor graph, Dijkstra geodesics, classical MDS on
   them), t-distributed stochastic neighbor embedding (t-SNE, exact gradient), and the quality measures
   (trustworthiness, neighbor preservation). Every method works in any number of dimensions d; view3 gives the 3-D view
   of data with d ≠ 3. The explain modes add the parts that add up (pcaTerms, mdsTerms, centerParts), the per-point
   comparison of two maps (showdown) and the answer of the guessing game (winners).
   The page (dimred.js) draws and explains from these same objects. */
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const A = factory(node ? require('./pgmath.js') : root.PGM);
  if (node) module.exports = A; else (root.PGA = root.PGA || {}).dimred = A;
})(typeof self !== 'undefined' ? self : this, function (M) {
  'use strict';
  const { rng, eigSym } = M;

  /* ---------- data sets ---------- */
  const DATASETS = { roll: 'Swiss roll (3-D)', scurve: 'S-curve (3-D)', clusters3: 'Clusters (3-D)', clusters10: 'Clusters (10-D)', digits: 'Digits, 8 × 8 images (64-D)' };
  // 5 x 7 glyphs of the digits 0-9
  const GLYPHS = [
    '01110 10001 10011 10101 11001 10001 01110', '00100 01100 10100 00100 00100 00100 11111',
    '01110 10001 00001 00110 01000 10000 11111', '11110 00001 00001 01110 00001 00001 11110',
    '00010 00110 01010 10010 11111 00010 00010', '11111 10000 11110 00001 00001 10001 01110',
    '00111 01000 10000 11110 10001 10001 01110', '11111 00001 00010 00100 01000 01000 01000',
    '01110 10001 10001 01110 10001 10001 01110', '01110 10001 10001 01111 00001 00010 11100'
  ].map(g => g.split(' ').map(r => r.split('').map(Number)));
  // one 8 x 8 image (64 values in [0, 1]): the glyph's ink cells are splatted at a random shift, slant and scale
  // (bilinear weights), blurred a little, plus pixel noise. Continuous changes, so the images lie near a manifold.
  function digitImage(d, r) {
    const img = new Float64Array(64), ox = 1.5 + 1.0 * (r() - 0.5), oy = 0.5 + 0.9 * (r() - 0.5);
    const slant = 0.5 * (r() - 0.5), sc = 0.86 + 0.18 * r(), ink = 0.7 + 0.3 * r(), G = GLYPHS[d];
    const splat = (x, y, v) => {
      const x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0;
      for (const [dx, dy, w] of [[0, 0, (1 - fx) * (1 - fy)], [1, 0, fx * (1 - fy)], [0, 1, (1 - fx) * fy], [1, 1, fx * fy]]) {
        const xx = x0 + dx, yy = y0 + dy; if (xx >= 0 && xx < 8 && yy >= 0 && yy < 8) img[yy * 8 + xx] += v * w;
      }
    };
    for (let gy = 0; gy < 7; gy++) for (let gx = 0; gx < 5; gx++) if (G[gy][gx]) {
      const cx = (gx - 2) * sc + 2 + slant * (3 - gy), cy = (gy - 3) * sc + 3;
      splat(cx + ox, cy + oy, ink);
    }
    const out = new Array(64);
    for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) {
      let v = 0.64 * img[y * 8 + x], wsum = 0.64;
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { const xx = x + dx, yy = y + dy; if (xx >= 0 && xx < 8 && yy >= 0 && yy < 8) { v += 0.09 * img[yy * 8 + xx]; } wsum += 0.09; }
      out[y * 8 + x] = Math.max(0, Math.min(1, v / wsum * 1.25 + 0.035 * r.normal()));
    }
    return out;
  }
  // Swiss roll: the sheet (s, h) with s the arc length of the spiral r = a, a from 1.5π to 4π (1.25 turns), rolled up as
  // (a cos a, h, a sin a). u in [0, 1] is spread evenly along the arc, so the density on the sheet is uniform.
  const ROLL_A0 = 1.5 * Math.PI, ROLL_A1 = 4 * Math.PI, ROLL_H = 11;
  const rollArc = a => 0.5 * (a * Math.sqrt(1 + a * a) + Math.asinh(a));
  function rollAngle(u) { const s = rollArc(ROLL_A0) + u * (rollArc(ROLL_A1) - rollArc(ROLL_A0)); let lo = ROLL_A0, hi = ROLL_A1; for (let i = 0; i < 50; i++) { const m = (lo + hi) / 2; if (rollArc(m) < s) lo = m; else hi = m; } return (lo + hi) / 2; }
  // makeData(name, {n, noise, seed}) → { X (n rows), d, t (a color variable in [0, 1]) or labels (class ids), K, image }
  function makeData(name, o) {
    o = o || {};
    const n = o.n || 400, noise = o.noise == null ? 0.3 : o.noise, r = rng(o.seed || 1), X = [];
    if (name === 'roll' || name === 'scurve') {
      // sheet = the point's coordinates on the flat sheet before rolling (arc length, height): the true 2-D answer
      const t = [], sheet = [], s0 = rollArc(ROLL_A0);
      for (let i = 0; i < n; i++) {
        const u = r(), v = r();
        if (name === 'roll') { const a = rollAngle(u); X.push([a * Math.cos(a), ROLL_H * v, a * Math.sin(a)]); sheet.push([rollArc(a) - s0, ROLL_H * v]); }
        else { const a = 3 * Math.PI * (u - 0.5); X.push([Math.sin(a), 2 * v, Math.sign(a) * (Math.cos(a) - 1)]); sheet.push([a, 2 * v]); }   // the S is a unit-speed curve
        t.push(u);
      }
      const s = name === 'roll' ? noise : noise * 0.15;
      for (const x of X) for (let j = 0; j < 3; j++) x[j] += s * r.normal();
      return { name, X, d: 3, t, sheet, labels: null, K: 0 };
    }
    if (name === 'clusters3') {
      const C = [[4, 4, 4], [4, -4, -4], [-4, 4, -4], [-4, -4, 4]], S = [0.7, 1.2, 1.9, 0.9], dir = [0.6, 0.48, 0.64], labels = [];
      for (let i = 0; i < n; i++) {
        const c = i % 4, p = C[c].map(v => v + S[c] * r.normal());
        if (c === 3) { const a = 2.8 * r.normal(); for (let j = 0; j < 3; j++) p[j] += a * dir[j]; }
        X.push(p); labels.push(c);
      }
      return { name, X, d: 3, t: null, labels, K: 4 };
    }
    if (name === 'clusters10') {
      const rc = rng(97), K = 5, C = [], S = [0.7, 1.0, 1.5, 0.8, 2.1], labels = [];
      for (let c = 0; c < K; c++) C.push(Array.from({ length: 10 }, () => 3.2 * rc.normal()));
      for (let i = 0; i < n; i++) { const c = i % K; X.push(C[c].map(v => v + S[c] * r.normal())); labels.push(c); }
      return { name, X, d: 10, t: null, labels, K };
    }
    // digits
    const labels = [];
    for (let i = 0; i < n; i++) { const d = i % 10; X.push(digitImage(d, r)); labels.push(d); }
    return { name, X, d: 64, t: null, labels, K: 10, image: true };
  }

  /* ---------- distances and neighbors ---------- */
  function sqdist(X) {
    const n = X.length, d = X[0].length, D = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { let s = 0; const a = X[i], b = X[j]; for (let k = 0; k < d; k++) { const t = a[k] - b[k]; s += t * t; } D[i * n + j] = D[j * n + i] = s; }
    return D;
  }
  // squared city-block (Manhattan) distances, for MDS with a non-Euclidean distance
  function sqManhattan(X) {
    const n = X.length, d = X[0].length, D = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { let s = 0; for (let k = 0; k < d; k++) s += Math.abs(X[i][k] - X[j][k]); D[i * n + j] = D[j * n + i] = s * s; }
    return D;
  }
  const sqdist2 = Y => sqdist(Y);
  // order[i] = the other points sorted by distance from i (ties by index); rank[i*n+j] = position of j (1 = nearest)
  function neighborOrder(D, n) {
    const order = [], rank = new Int32Array(n * n);
    for (let i = 0; i < n; i++) {
      const idx = []; for (let j = 0; j < n; j++) if (j !== i) idx.push(j);
      idx.sort((a, b) => D[i * n + a] - D[i * n + b] || a - b);
      order.push(idx); idx.forEach((j, r) => (rank[i * n + j] = r + 1));
    }
    return { order, rank };
  }
  // the k nearest neighbors of every point (row lists), from a distance matrix
  function knnLists(D, n, k) {
    const out = [];
    for (let i = 0; i < n; i++) {
      const best = [];   // insertion into a short sorted list
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const v = D[i * n + j];
        if (best.length < k || v < best[best.length - 1][0] || (v === best[best.length - 1][0] && j < best[best.length - 1][1])) {
          let p = best.length; while (p > 0 && (best[p - 1][0] > v || (best[p - 1][0] === v && best[p - 1][1] > j))) p--;
          best.splice(p, 0, [v, j]); if (best.length > k) best.pop();
        }
      }
      out.push(best.map(b => b[1]));
    }
    return out;
  }
  // trustworthiness (Venna and Kaski): penalizes points that are neighbors in the embedding but not in the data.
  // T(k) = 1 − 2 / (n k (2n − 3k − 1)) Σ_i Σ_{j ∈ U_k(i)} (r(i, j) − k), r = rank in the original space
  function trustworthiness(rankOrig, n, embKnn, k) {
    let t = 0;
    for (let i = 0; i < n; i++) for (const j of embKnn[i]) { const r = rankOrig[i * n + j]; if (r > k) t += r - k; }
    return 1 - t * 2 / (n * k * (2 * n - 3 * k - 1));
  }
  // kept / lost / new neighbors of point i
  function neighborDiff(origK, embK) {
    const so = new Set(origK), se = new Set(embK);
    return { kept: origK.filter(j => se.has(j)), lost: origK.filter(j => !se.has(j)), added: embK.filter(j => !so.has(j)) };
  }
  function preservation(origKnn, embKnn) {
    let s = 0; const n = origKnn.length;
    for (let i = 0; i < n; i++) { const so = new Set(origKnn[i]); let c = 0; for (const j of embKnn[i]) if (so.has(j)) c++; s += c / origKnn[i].length; }
    return s / n;
  }

  /* ---------- PCA ---------- */
  // eigen-decomposition of the sample covariance (divisor n − 1, as scikit-learn); components as rows, each signed so
  // its largest entry (in absolute value) is positive
  function pca(X) {
    const n = X.length, d = X[0].length, mean = new Array(d).fill(0);
    for (const x of X) for (let j = 0; j < d; j++) mean[j] += x[j] / n;
    const S = Array.from({ length: d }, () => new Array(d).fill(0));
    for (const x of X) { const c = x.map((v, j) => v - mean[j]); for (let a = 0; a < d; a++) { const ca = c[a]; if (ca === 0) continue; const Sa = S[a]; for (let b = a; b < d; b++) Sa[b] += ca * c[b]; } }
    for (let a = 0; a < d; a++) for (let b = a; b < d; b++) { S[a][b] /= (n - 1); S[b][a] = S[a][b]; }
    const E = eigSym(S), values = E.values.map(v => Math.max(0, v)), total = values.reduce((s, v) => s + v, 0);
    const comps = [];
    for (let j = 0; j < d; j++) {
      const v = E.vectors.map(r => r[j]); let big = 0;
      for (let k = 1; k < d; k++) if (Math.abs(v[k]) > Math.abs(v[big])) big = k;
      comps.push(v[big] < 0 ? v.map(t => -t) : v);
    }
    const scores = (x, k) => { const z = []; for (let j = 0; j < k; j++) { let s = 0; const v = comps[j]; for (let t = 0; t < d; t++) s += (x[t] - mean[t]) * v[t]; z.push(s); } return z; };
    const reconstruct = (z, k) => { const out = mean.slice(); for (let j = 0; j < k; j++) { const v = comps[j]; for (let t = 0; t < d; t++) out[t] += z[j] * v[t]; } return out; };
    const Z = X.map(x => scores(x, d));
    return { mean, values, ratio: values.map(v => v / (total || 1)), total, comps, cov: S, Z, Y: Z.map(z => [z[0], z[1]]), scores, reconstruct };
  }

  /* ---------- eigenvectors of a large symmetric matrix: Lanczos with full reorthogonalization ---------- */
  // mv(v) → A v; returns the top `want` eigenpairs (largest algebraic) and the smallest few, with residuals
  function lanczos(mv, n, want, seed) {
    let m = Math.min(n, Math.max(40, 4 * want));
    for (;;) {
      const r = rng(seed || 7), Q = [], al = [], be = [];
      let q = Array.from({ length: n }, () => r() - 0.5), nq = Math.hypot(...q); q = q.map(v => v / nq);
      let prev = null, bprev = 0;
      for (let j = 0; j < m; j++) {
        Q.push(q);
        const w = mv(q); let a = 0; for (let i = 0; i < n; i++) a += q[i] * w[i];
        for (let i = 0; i < n; i++) w[i] -= a * q[i] + (prev ? bprev * prev[i] : 0);
        for (let pass = 0; pass < 2; pass++) for (const u of Q) { let s = 0; for (let i = 0; i < n; i++) s += u[i] * w[i]; for (let i = 0; i < n; i++) w[i] -= s * u[i]; }
        al.push(a);
        let b = 0; for (let i = 0; i < n; i++) b += w[i] * w[i]; b = Math.sqrt(b);
        if (j === m - 1 || b < 1e-10 * (Math.abs(a) + 1)) { be.push(b); break; }
        be.push(b); prev = q; bprev = b; q = w.map(v => v / b);
      }
      const k = al.length, T = Array.from({ length: k }, (_, i) => Array.from({ length: k }, (_, j) => (i === j ? al[i] : Math.abs(i - j) === 1 ? be[Math.min(i, j)] : 0)));
      const E = eigSym(T), bl = be[k - 1];
      const vals = E.values, res = vals.map((_, c) => Math.abs(bl * E.vectors[k - 1][c]));
      const scale = Math.max(1e-300, ...vals.map(Math.abs));
      const ok = k < m || m >= n || res.slice(0, want).every(v => v < 1e-11 * scale);
      if (ok || m >= Math.min(n, 400)) {
        const vec = c => { const v = new Array(n).fill(0); for (let t = 0; t < k; t++) { const s = E.vectors[t][c]; if (s) for (let i = 0; i < n; i++) v[i] += s * Q[t][i]; } return v; };
        const top = []; for (let c = 0; c < Math.min(want, k); c++) top.push({ value: vals[c], vector: vec(c), residual: res[c] });
        return { top, ritz: vals, steps: k };
      }
      m = Math.min(n, 2 * m);
    }
  }

  /* ---------- classical (Torgerson) MDS ---------- */
  // B = −½ J D² J (double centering); coordinates = top eigenvectors × √eigenvalue
  function classicalMDS(D2, n, dims) {
    dims = dims || 2;
    const rm = new Float64Array(n); let g = 0;
    for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < n; j++) s += D2[i * n + j]; rm[i] = s / n; g += s; }
    g /= n * n;
    const B = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) B[i * n + j] = -0.5 * (D2[i * n + j] - rm[i] - rm[j] + g);
    const mv = v => { const out = new Array(n); for (let i = 0; i < n; i++) { let s = 0; const o = i * n; for (let j = 0; j < n; j++) s += B[o + j] * v[j]; out[i] = s; } return out; };
    const L = lanczos(mv, n, dims, 11);
    const top = L.top;
    // a fixed sign: the largest entry of each eigenvector is positive
    for (const t of top) { let big = 0; for (let i = 1; i < n; i++) if (Math.abs(t.vector[i]) > Math.abs(t.vector[big])) big = i; if (t.vector[big] < 0) t.vector = t.vector.map(v => -v); }
    const Y = []; for (let i = 0; i < n; i++) Y.push(top.map(t => t.vector[i] * Math.sqrt(Math.max(0, t.value))));
    let trace = 0; for (let i = 0; i < n; i++) trace += B[i * n + i];
    const neg = L.ritz.filter(v => v < -1e-9 * Math.abs(L.ritz[0]));
    return { Y, values: top.map(t => t.value), ritz: L.ritz, trace, negative: neg, B };
  }

  /* ---------- Isomap ---------- */
  // symmetric k-nearest-neighbor graph (an edge when either point is among the other's k nearest), weights = distance
  function knnGraph(D2, n, k) {
    const nb = knnLists(D2, n, k), adj = Array.from({ length: n }, () => new Map());
    nb.forEach((list, i) => list.forEach(j => { const w = Math.sqrt(D2[i * n + j]); adj[i].set(j, w); adj[j].set(i, w); }));
    return { adj, knn: nb };
  }
  function componentsOf(adj) {
    const n = adj.length, comp = new Int32Array(n).fill(-1); let c = 0;
    for (let s = 0; s < n; s++) { if (comp[s] >= 0) continue; const st = [s]; comp[s] = c; while (st.length) { const u = st.pop(); for (const v of adj[u].keys()) if (comp[v] < 0) { comp[v] = c; st.push(v); } } c++; }
    return { comp, count: c };
  }
  // like scikit-learn: join every pair of pieces by their closest pair of points
  function connect(adj, D2, n) {
    const { comp, count } = componentsOf(adj), added = [];
    if (count < 2) return { pieces: 1, added };
    for (let a = 0; a < count; a++) for (let b = a + 1; b < count; b++) {
      let best = Infinity, bi = -1, bj = -1;
      for (let i = 0; i < n; i++) if (comp[i] === a) for (let j = 0; j < n; j++) if (comp[j] === b && D2[i * n + j] < best) { best = D2[i * n + j]; bi = i; bj = j; }
      const w = Math.sqrt(best); adj[bi].set(bj, w); adj[bj].set(bi, w); added.push([bi, bj]);
    }
    return { pieces: count, added };
  }
  // Dijkstra from every source with a binary heap: G[i*n+j] = shortest-path length, pred[i*n+j] = previous node
  function dijkstraAll(adj, n) {
    const G = new Float64Array(n * n).fill(Infinity), pred = new Int32Array(n * n).fill(-1);
    const nbr = adj.map(m => [...m.entries()]);
    const cap = nbr.reduce((s, l) => s + l.length, 0) + n + 1, hk = new Float64Array(cap), hv = new Int32Array(cap);
    for (let s = 0; s < n; s++) {
      const o = s * n; let hs = 0;
      const push = (k, v) => { let i = hs++; while (i > 0) { const p = (i - 1) >> 1; if (hk[p] <= k) break; hk[i] = hk[p]; hv[i] = hv[p]; i = p; } hk[i] = k; hv[i] = v; };
      const pop = () => { const v = hv[0], k = hk[0]; const lk = hk[--hs], lv = hv[hs]; let i = 0; for (;;) { let c = 2 * i + 1; if (c >= hs) break; if (c + 1 < hs && hk[c + 1] < hk[c]) c++; if (hk[c] >= lk) break; hk[i] = hk[c]; hv[i] = hv[c]; i = c; } hk[i] = lk; hv[i] = lv; return [k, v]; };
      G[o + s] = 0; push(0, s);
      const done = new Uint8Array(n);
      while (hs) {
        const [d, u] = pop(); if (done[u]) continue; done[u] = 1;
        for (const [v, w] of nbr[u]) { const nd = d + w; if (nd < G[o + v]) { G[o + v] = nd; pred[o + v] = u; push(nd, v); } }
      }
    }
    return { G, pred };
  }
  function path(pred, n, i, j) {
    const out = [j]; let c = j, guard = 0;
    while (c !== i && guard++ < n) { c = pred[i * n + c]; if (c < 0) return null; out.push(c); }
    return out.reverse();
  }
  function isomap(D2, n, k) {
    const g = knnGraph(D2, n, k), fix = connect(g.adj, D2, n), sp = dijkstraAll(g.adj, n);
    const G2 = new Float64Array(n * n); for (let t = 0; t < n * n; t++) G2[t] = sp.G[t] * sp.G[t];
    const mds = classicalMDS(G2, n, 2);
    let edges = 0; g.adj.forEach(m => (edges += m.size)); edges /= 2;
    // residual variance 1 − R² between geodesic distances and distances in the 2-D embedding (Tenenbaum et al.)
    const E = sqdist(mds.Y); let sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0, cnt = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { const a = sp.G[i * n + j], b = Math.sqrt(E[i * n + j]); sa += a; sb += b; saa += a * a; sbb += b * b; sab += a * b; cnt++; }
    const cov = sab / cnt - sa * sb / cnt / cnt, va = saa / cnt - (sa / cnt) ** 2, vb = sbb / cnt - (sb / cnt) ** 2;
    return { k, adj: g.adj, knn: g.knn, pieces: fix.pieces, added: fix.added, edges, G: sp.G, G2, B: mds.B, pred: sp.pred, Y: mds.Y, values: mds.values, ritz: mds.ritz, trace: mds.trace, resVar: 1 - cov * cov / (va * vb) };
  }

  /* ---------- t-SNE ---------- */
  // p_{j|i} ∝ exp(−β_i ‖x_i − x_j‖²) with β_i = 1/(2σ_i²) found by bisection so that the perplexity 2^{H(P_i)} equals
  // the target (H in bits). Then P = (P_{j|i} + P_{i|j}) / (2n), floored at 1e-12 and renormalized to sum 1.
  function tsneP(D2, n, perplexity) {
    const target = Math.log(perplexity), cond = new Float64Array(n * n), beta = new Float64Array(n), H = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let b = 1, lo = 0, hi = Infinity, h = 0, dmin = Infinity; const o = i * n;
      for (let j = 0; j < n; j++) if (j !== i && D2[o + j] < dmin) dmin = D2[o + j];
      for (let it = 0; it < 200; it++) {
        let sum = 0, sdp = 0;
        for (let j = 0; j < n; j++) { if (j === i) { cond[o + j] = 0; continue; } const dd = D2[o + j] - dmin, p = Math.exp(-b * dd); cond[o + j] = p; sum += p; sdp += p * dd; }
        h = Math.log(sum) + b * sdp / sum;
        if (Math.abs(h - target) < 1e-11) break;
        if (h > target) { lo = b; b = hi === Infinity ? b * 2 : (b + hi) / 2; } else { hi = b; b = (b + lo) / 2; }
      }
      let sum = 0; for (let j = 0; j < n; j++) sum += cond[o + j];
      for (let j = 0; j < n; j++) cond[o + j] /= sum;
      beta[i] = b; H[i] = h / Math.LN2;
    }
    const P = new Float64Array(n * n); let tot = 0;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const v = i === j ? 0 : Math.max((cond[i * n + j] + cond[j * n + i]) / (2 * n), 1e-12); P[i * n + j] = v; tot += v; }
    for (let t = 0; t < n * n; t++) P[t] /= tot;
    return { P, cond, beta, sigma: Array.from(beta, b => Math.sqrt(1 / (2 * b))), Hbits: H, perplexity };
  }
  // KL(P‖Q) and its gradient at the layout Y (flat [y0x, y0y, y1x, ...]); exag multiplies P in the gradient only
  // q_ij = w_ij / Z with w_ij = 1/(1 + ‖y_i − y_j‖²);  ∂KL/∂y_i = 4 Σ_j (p_ij − q_ij) w_ij (y_i − y_j)
  function tsneGrad(P, Y, n, exag, W) {
    exag = exag || 1;
    W = W || new Float64Array(n * n);
    let Z = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { const dx = Y[2 * i] - Y[2 * j], dy = Y[2 * i + 1] - Y[2 * j + 1], w = 1 / (1 + dx * dx + dy * dy); W[i * n + j] = W[j * n + i] = w; Z += 2 * w; }
    const grad = new Float64Array(2 * n); let kl = 0;
    for (let i = 0; i < n; i++) {
      let gx = 0, gy = 0; const o = i * n;
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const w = W[o + j], q = w / Z, p = P[o + j], m = 4 * (exag * p - q) * w;
        gx += m * (Y[2 * i] - Y[2 * j]); gy += m * (Y[2 * i + 1] - Y[2 * j + 1]);
        if (p > 0) kl += p * Math.log(p / Math.max(q, 1e-300));
      }
      grad[2 * i] = gx; grad[2 * i + 1] = gy;
    }
    return { grad, kl, Z, W };
  }
  function tsneKL(P, Y, n) { return tsneGrad(P, Y, n, 1).kl; }
  // start: tiny random layout (std 1e-4), or the first two principal components scaled to std 1e-4
  function tsneInit(n, o) {
    o = o || {};
    const Y = new Float64Array(2 * n);
    if (o.pca) { const sd = Math.sqrt(o.pca.reduce((s, y) => s + y[0] * y[0], 0) / n) || 1; for (let i = 0; i < n; i++) { Y[2 * i] = 1e-4 * o.pca[i][0] / sd; Y[2 * i + 1] = 1e-4 * o.pca[i][1] / sd; } }
    else { const r = rng(o.seed || 5); for (let k = 0; k < 2 * n; k++) Y[k] = 1e-4 * r.normal(); }
    return { Y, vel: new Float64Array(2 * n), gain: new Float64Array(2 * n).fill(1), iter: 0, kl: NaN, n, hist: [], W: new Float64Array(n * n) };
  }
  // one step of gradient descent with momentum and per-coordinate gains (van der Maaten's reference schedule):
  // early exaggeration and momentum 0.5 for the first exagIters steps, then exaggeration 1 and momentum 0.8
  function tsneStep(st, P, o) {
    const n = st.n, early = st.iter < (o.exagIters == null ? 100 : o.exagIters);
    const ex = early ? (o.exag || 12) : 1, mom = o.momentum != null ? o.momentum : early ? 0.5 : 0.8, lr = o.lr || 100;
    const g = tsneGrad(P, st.Y, n, ex, st.W);
    for (let k = 0; k < 2 * n; k++) {
      if (o.gains !== false) st.gain[k] = Math.max(0.01, (g.grad[k] > 0) === (st.vel[k] > 0) ? st.gain[k] * 0.8 : st.gain[k] + 0.2);
      st.vel[k] = mom * st.vel[k] - lr * st.gain[k] * g.grad[k];
      st.Y[k] += st.vel[k];
    }
    let mx = 0, my = 0; for (let i = 0; i < n; i++) { mx += st.Y[2 * i]; my += st.Y[2 * i + 1]; }
    mx /= n; my /= n; for (let i = 0; i < n; i++) { st.Y[2 * i] -= mx; st.Y[2 * i + 1] -= my; }
    st.kl = g.kl; st.Z = g.Z; st.hist.push([st.iter, g.kl, early ? 1 : 0]); st.iter++;
    return g.kl;   // KL of the layout before this step
  }
  // everything the Inspector shows for point i: q_ij, attraction and repulsion parts of the gradient
  function tsnePoint(T, Y, n, i, exag) {
    exag = exag || 1;
    let Z = 0; const w = new Float64Array(n);
    for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) { const dx = Y[2 * a] - Y[2 * b], dy = Y[2 * a + 1] - Y[2 * b + 1]; Z += 2 / (1 + dx * dx + dy * dy); }
    let ax = 0, ay = 0, rx = 0, ry = 0; const rows = [];
    for (let j = 0; j < n; j++) {
      if (j === i) continue;
      const dx = Y[2 * i] - Y[2 * j], dy = Y[2 * i + 1] - Y[2 * j + 1]; w[j] = 1 / (1 + dx * dx + dy * dy);
      const q = w[j] / Z, p = T.P[i * n + j];
      ax += 4 * exag * p * w[j] * dx; ay += 4 * exag * p * w[j] * dy; rx -= 4 * q * w[j] * dx; ry -= 4 * q * w[j] * dy;
      rows.push({ j, pc: T.cond[i * n + j], p, q, qc: 0, w: w[j] });
    }
    const sw = rows.reduce((s, r) => s + r.w, 0); rows.forEach(r => (r.qc = r.w / sw));   // q_{j|i}, for comparing with p_{j|i}
    rows.sort((a, b) => b.pc - a.pc);
    return { rows, Z, attract: [ax, ay], repel: [rx, ry], grad: [ax + rx, ay + ry], sigma: T.sigma[i], beta: T.beta[i], Hbits: T.Hbits[i] };
  }

  /* ---------- the explain modes (Detective, Storyteller, Showdown, Guess first) ---------- */
  // the three coordinates the 3-D view draws: the data itself when d = 3, otherwise its first three principal component
  // scores (padded with zeros when d < 3), so a table with any number of columns can be shown
  function view3(X, p) {
    if (X[0].length === 3) return X;
    return p.Z.map(z => [0, 1, 2].map(c => (c < z.length ? z[c] : 0)));
  }
  // keep the `top` largest terms (by size) of a sum and add the rest up in one bucket, so the bars still add up
  function topTerms(all, top) {
    const sorted = all.slice().sort((a, b) => Math.abs(b.term) - Math.abs(a.term) || a.key - b.key);
    const rest = sorted.slice(top);
    return { total: all.reduce((s, r) => s + r.term, 0), shown: sorted.slice(0, top), rest: { count: rest.length, sum: rest.reduce((s, r) => s + r.term, 0) } };
  }
  // why point x gets the score z_c: z_c = Σ_t w_ct (x_t − μ_t), one term per feature (loading × centered feature)
  function pcaTerms(p, x, c, top) {
    const w = p.comps[c];
    return topTerms(x.map((v, t) => ({ key: t, t, w: w[t], v: v - p.mean[t], term: w[t] * (v - p.mean[t]) })), top == null ? x.length : top);
  }
  // double centering of one entry: B_ij = −½ (D²_ij − r_i − r_j + g), with r the row means of D² and g its grand mean
  function centerParts(D2, n, i, j) {
    let ri = 0, rj = 0, g = 0;
    for (let t = 0; t < n; t++) { ri += D2[i * n + t]; rj += D2[j * n + t]; }
    for (let t = 0; t < n * n; t++) g += D2[t];
    ri /= n; rj /= n; g /= n * n;
    const d2 = D2[i * n + j];
    return { d2, ri, rj, g, b: -0.5 * (d2 - ri - rj + g) };
  }
  // why point i lands at y_ic in classical MDS (and so in Isomap): y_c = √λ_c v_c and B v_c = λ_c v_c give
  // y_ic = Σ_j B_ij y_jc / λ_c, one term per point j (exact up to the eigenvector's tiny residual)
  function mdsTerms(B, Y, lam, n, i, c, top) {
    const all = []; for (let j = 0; j < n; j++) { const b = B[i * n + j]; all.push({ key: j, j, b, y: Y[j][c], term: b * Y[j][c] / lam }); }
    return topTerms(all, top == null ? n : top);
  }
  // two maps compared point by point: of each point's k nearest neighbors in the data, which ones both maps keep,
  // only map A, only map B, or neither
  function showdown(origKnn, knnA, knnB) {
    const per = origKnn.map((o, i) => {
      const a = new Set(knnA[i]), b = new Set(knnB[i]), r = { both: [], onlyA: [], onlyB: [], neither: [] };
      for (const j of o) { const x = a.has(j), y = b.has(j); (x && y ? r.both : x ? r.onlyA : y ? r.onlyB : r.neither).push(j); }
      return r;
    });
    const n = per.length, k = origKnn[0].length;
    return { per, k, presA: per.reduce((s, p) => s + (p.both.length + p.onlyA.length) / k, 0) / n, presB: per.reduce((s, p) => s + (p.both.length + p.onlyB.length) / k, 0) / n, gap: per.map(p => p.onlyA.length - p.onlyB.length) };
  }
  // the right answers of "which method scores highest": every method within tol of the best (ties count)
  function winners(scores, tol) {
    const best = Math.max(...Object.values(scores)), t = tol == null ? 1e-9 : tol;
    return Object.keys(scores).filter(k => scores[k] >= best - t);
  }

  return { DATASETS, makeData, rollAngle, view3, topTerms, pcaTerms, centerParts, mdsTerms, showdown, winners, rollArc, digitImage, GLYPHS, sqdist, sqManhattan, sqdist2, neighborOrder, knnLists, trustworthiness, neighborDiff, preservation, pca, lanczos, classicalMDS, knnGraph, componentsOf, connect, dijkstraAll, path, isomap, tsneP, tsneGrad, tsneKL, tsneInit, tsneStep, tsnePoint };
});
