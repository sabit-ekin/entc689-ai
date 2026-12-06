/* Clustering lab: the algorithms, with no DOM, so tools/check_playgrounds.py can test them in node against
   scikit-learn, SciPy and NumPy. The page (cluster.js) steps, draws and explains from these same objects.
   Points are [x, y] in the box [-1, 1]^2 (k-means also runs on k-dimensional rows, inside spectral clustering).
   Labels: 0, 1, 2, … for clusters, −1 for noise or "not assigned yet". */
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const A = factory(node ? require('./pgmath.js') : root.PGM);
  if (node) module.exports = A; else (root.PGA = root.PGA || {}).cluster = A;
})(typeof self !== 'undefined' ? self : this, function (M) {
  'use strict';
  const { rng, dist2, zeros } = M;
  const LOG2PI = Math.log(2 * Math.PI);

  /* ---------- datasets: true group labels kept for scoring (null for uniform noise) ---------- */
  const DATASETS = { blobs: 'Blobs of different sizes', aniso: 'Stretched blobs', moons: 'Two moons', circles: 'Circles', smiley: 'Smiley', uniform: 'Uniform noise' };
  function makeData(name, o) {
    o = o || {};
    const n = Math.max(0, o.n == null ? 240 : o.n), noise = o.noise == null ? 0.3 : o.noise, r = rng(o.seed || 1), X = [], y = [];
    const jit = 0.1 * noise;
    const push = (a, b, c) => { X.push([a + jit * r.normal(), b + jit * r.normal()]); y.push(c); };
    const split = ws => { const c = ws.map(w => Math.floor(w * n)); let s = c.reduce((a, b) => a + b, 0), i = 0; while (s < n) { c[i++ % c.length]++; s++; } return c; };
    let groups = 1;
    if (name === 'blobs') {
      const G = [[-0.42, 0.3, 0.2], [0.5, 0.48, 0.09], [0.32, -0.5, 0.05]], cnt = split([0.5, 0.3, 0.2]); groups = 3;
      G.forEach((g, c) => { for (let i = 0; i < cnt[c]; i++) push(g[0] + g[2] * r.normal(), g[1] + g[2] * r.normal(), c); });
    } else if (name === 'aniso') {
      const th = 35 * Math.PI / 180, u = [Math.cos(th), Math.sin(th)], v = [-Math.sin(th), Math.cos(th)], cnt = split([1 / 3, 1 / 3, 1 / 3]); groups = 3;
      [-0.42, 0, 0.42].forEach((off, c) => { for (let i = 0; i < cnt[c]; i++) { const a = 0.36 * r.normal(), b = 0.055 * r.normal(); push(off * v[0] + a * u[0] + b * v[0], off * v[1] + a * u[1] + b * v[1], c); } });
    } else if (name === 'moons') {
      groups = 2;
      for (let i = 0; i < n; i++) { const c = i % 2, t = Math.PI * r(); const a = c ? 1 - Math.cos(t) : Math.cos(t), b = c ? 0.5 - Math.sin(t) : Math.sin(t); push(0.6 * (a - 0.5), 0.62 * (b - 0.25), c); }
    } else if (name === 'circles') {
      groups = 2;
      for (let i = 0; i < n; i++) { const c = i % 2, t = 2 * Math.PI * r(), rad = c ? 0.36 : 0.8; push(rad * Math.cos(t), rad * Math.sin(t), c); }
    } else if (name === 'smiley') {
      const cnt = split([0.45, 0.1, 0.1, 0.35]); groups = 4;
      for (let i = 0; i < cnt[0]; i++) { const t = 2 * Math.PI * r(); push(0.84 * Math.cos(t), 0.84 * Math.sin(t), 0); }
      for (let i = 0; i < cnt[1]; i++) push(-0.3 + 0.05 * r.normal(), 0.3 + 0.05 * r.normal(), 1);
      for (let i = 0; i < cnt[2]; i++) push(0.3 + 0.05 * r.normal(), 0.3 + 0.05 * r.normal(), 2);
      for (let i = 0; i < cnt[3]; i++) { const t = (1.18 + 0.64 * r()) * Math.PI; push(0.5 * Math.cos(t), 0.05 + 0.5 * Math.sin(t), 3); }
    } else {   // uniform noise: no groups at all
      for (let i = 0; i < n; i++) X.push([1.9 * r() - 0.95, 1.9 * r() - 0.95]);
      return { X, y: null, k: 0 };
    }
    for (const p of X) { p[0] = Math.max(-0.98, Math.min(0.98, p[0])); p[1] = Math.max(-0.98, Math.min(0.98, p[1])); }
    return { X, y, k: groups };
  }

  /* ---------- k-means (Lloyd), in any dimension ---------- */
  // assignment half-step: each point to its nearest center (ties to the lower index)
  function kmAssign(X, C) {
    const n = X.length, k = C.length, labels = new Array(n), D = new Array(n);
    let inertia = 0;
    for (let i = 0; i < n; i++) {
      const d = new Array(k); let b = 0;
      for (let c = 0; c < k; c++) { d[c] = dist2(X[i], C[c]); if (d[c] < d[b]) b = c; }
      labels[i] = b; D[i] = d; inertia += d[b];
    }
    return { labels, D, inertia };
  }
  // update half-step: each center moves to the mean of its points (an empty cluster keeps its center)
  function kmUpdate(X, labels, C) {
    const k = C.length, dim = C.length ? C[0].length : 2, S = zeros(k, dim), cnt = zeros(k);
    X.forEach((x, i) => { const c = labels[i]; if (c < 0) return; cnt[c]++; for (let j = 0; j < dim; j++) S[c][j] += x[j]; });
    return { C: S.map((s, c) => (cnt[c] ? s.map(v => v / cnt[c]) : C[c].slice())), counts: cnt };
  }
  const inertiaOf = (X, labels, C) => X.reduce((s, x, i) => s + (labels[i] >= 0 ? dist2(x, C[labels[i]]) : 0), 0);
  // full run from given centers until no label changes (what scikit-learn calls strict convergence)
  function kmeans(X, C0, maxIter) {
    let C = C0.map(c => c.slice()), prev = null, it = 0, a;
    for (; it < (maxIter || 300); it++) {
      a = kmAssign(X, C);
      if (prev && a.labels.every((l, i) => l === prev[i])) break;
      prev = a.labels; C = kmUpdate(X, a.labels, C).C;
    }
    a = kmAssign(X, C);
    return { C, labels: a.labels, inertia: a.inertia, iters: it };
  }
  // seeding probabilities for the next center. 'plusplus': D(x)² / Σ D² (D = distance to the nearest chosen center);
  // 'random': uniform over the points not chosen yet. With no center chosen yet both are uniform.
  function seedProbs(X, C, method) {
    const n = X.length; if (!n) return [];
    if (!C.length) return new Array(n).fill(1 / n);
    const d = X.map(x => Math.min(...C.map(c => dist2(x, c))));
    if (method === 'random') { const free = d.map(v => (v > 0 ? 1 : 0)), s = free.reduce((a, b) => a + b, 0); return s ? free.map(v => v / s) : new Array(n).fill(1 / n); }
    const s = d.reduce((a, b) => a + b, 0);
    return s > 0 ? d.map(v => v / s) : new Array(n).fill(1 / n);
  }
  const sample = (p, u) => { let acc = 0; for (let i = 0; i < p.length; i++) { acc += p[i]; if (u < acc) return i; } return p.length - 1; };
  // plain k-means++ (one D² draw per center; scikit-learn adds greedy local trials) or random (Forgy) seeding
  function seed(X, k, method, r) {
    const C = [], picks = [];
    for (let c = 0; c < Math.min(k, X.length); c++) { const p = seedProbs(X, C, method), i = sample(p, r()); picks.push({ i, p: p[i] }); C.push(X[i].slice()); }
    return { C, picks };
  }

  /* ---------- Gaussian mixture by expectation–maximization (EM), full covariances in 2-D ---------- */
  // log N(x | μ, Σ) for 2-D x; Σ as [[a, b], [b, d]]
  function logN(x, m, S) {
    const a = S[0][0], b = S[0][1], d = S[1][1], det = a * d - b * b, dx = x[0] - m[0], dy = x[1] - m[1];
    return -0.5 * (d * dx * dx - 2 * b * dx * dy + a * dy * dy) / det - 0.5 * Math.log(det) - LOG2PI;
  }
  // E-step: responsibilities γ_ik = π_k N(x_i|μ_k,Σ_k) / Σ_j π_j N(x_i|μ_j,Σ_j) and the log-likelihood Σ_i log p(x_i)
  function gmmE(X, G) {
    const K = G.pi.length, R = [], lp = [];
    let ll = 0;
    for (const x of X) {
      const l = G.pi.map((p, k) => Math.log(p) + logN(x, G.mu[k], G.S[k])), top = Math.max(...l);
      let s = 0; for (const v of l) s += Math.exp(v - top);
      const z = top + Math.log(s); ll += z;
      R.push(l.map(v => Math.exp(v - z))); lp.push(z);
    }
    return { R, ll, lp, K };
  }
  // M-step: N_k = Σ_i γ_ik, π_k = N_k / n, μ_k = Σ γ x / N_k, Σ_k = Σ γ (x − μ)(x − μ)ᵀ / N_k + floor·I
  // (the floor is scikit-learn's reg_covar; N_k gets + 10 ε like scikit-learn, so an empty component cannot divide by 0)
  function gmmM(X, R, floor) {
    const n = X.length, K = R.length ? R[0].length : 0, EPS10 = 10 * 2.220446049250313e-16;
    const Nk = zeros(K).map((_, k) => R.reduce((s, r) => s + r[k], 0) + EPS10);
    const mu = Nk.map((nk, k) => { let a = 0, b = 0; X.forEach((x, i) => { a += R[i][k] * x[0]; b += R[i][k] * x[1]; }); return [a / nk, b / nk]; });
    const S = Nk.map((nk, k) => {
      let a = 0, b = 0, d = 0;
      X.forEach((x, i) => { const u = x[0] - mu[k][0], v = x[1] - mu[k][1], g = R[i][k]; a += g * u * u; b += g * u * v; d += g * v * v; });
      return [[a / nk + floor, b / nk], [b / nk, d / nk + floor]];
    });
    return { pi: Nk.map(v => v / n), mu, S, Nk };
  }
  // a starting mixture: given means, equal weights, round covariances s²I with s² = (mean feature variance) / K
  function gmmInit(X, means) {
    const K = means.length, n = X.length || 1;
    const v = [0, 1].map(j => { const m = X.reduce((s, x) => s + x[j], 0) / n; return X.reduce((s, x) => s + (x[j] - m) ** 2, 0) / n; });
    const s2 = Math.max(1e-3, (v[0] + v[1]) / 2 / Math.max(1, K));
    return { pi: means.map(() => 1 / K), mu: means.map(m => m.slice()), S: means.map(() => [[s2, 0], [0, s2]]) };
  }
  // the principal axes of a 2×2 covariance: standard deviations and the angle of the long axis
  function axes2(S) {
    const a = S[0][0], b = S[0][1], d = S[1][1], tr = a + d, dt = a * d - b * b, disc = Math.sqrt(Math.max(0, tr * tr / 4 - dt));
    const l1 = tr / 2 + disc, l2 = Math.max(0, tr / 2 - disc);
    return { sd: [Math.sqrt(l1), Math.sqrt(l2)], angle: Math.abs(b) < 1e-15 ? (a >= d ? 0 : 90) : Math.atan2(l1 - a, b) * 180 / Math.PI };
  }

  /* ---------- DBSCAN, as a trace: the order in which points join clusters ---------- */
  // ε-neighborhoods include the point itself and use distance ≤ ε (as scikit-learn). Seeds are taken in index order,
  // each cluster is grown to the end before the next starts, and a border point keeps the first cluster that reaches it.
  function dbscan(X, eps, minPts) {
    const n = X.length, e2 = eps * eps, nb = [];
    for (let i = 0; i < n; i++) { const l = []; for (let j = 0; j < n; j++) if (dist2(X[i], X[j]) <= e2) l.push(j); nb.push(l); }
    const core = nb.map(l => l.length >= minPts), labels = new Array(n).fill(-1), trace = [];
    let cl = 0;
    for (let i = 0; i < n; i++) {
      if (labels[i] !== -1 || !core[i]) continue;
      const stack = []; let j = i, from = -1;
      for (;;) {
        if (labels[j] === -1) {
          labels[j] = cl; trace.push({ i: j, c: cl, from, core: core[j] });
          if (core[j]) for (const v of nb[j]) if (labels[v] === -1) stack.push([v, j]);
        }
        if (!stack.length) break;
        [j, from] = stack.pop();
      }
      cl++;
    }
    const role = labels.map((l, i) => (core[i] ? 'core' : l >= 0 ? 'border' : 'noise'));
    return { labels, core, nb, trace, role, clusters: cl, eps, minPts };
  }
  // k-distance: the distance from each point to its k-th nearest point, counting the point itself as the first
  // (k = minPts). A point is a core point exactly when its k-distance ≤ ε.
  function kDistance(X, k) {
    return X.map((x, i) => { const d = X.map(y => Math.sqrt(dist2(x, y))).sort((a, b) => a - b); return d[Math.min(k, d.length) - 1]; });
  }

  /* ---------- agglomerative clustering (Lance–Williams updates), merges in SciPy's linkage format ---------- */
  // Z[s] = [id_a, id_b, height, size]; leaves are 0..n−1, the cluster made at step s is n + s. Ward uses Euclidean
  // distances, so its heights match scipy.cluster.hierarchy.linkage(X, 'ward').
  function linkage(X, method) {
    const n = X.length, D = new Float64Array(n * n), id = [], size = [], act = [];
    for (let i = 0; i < n; i++) { id.push(i); size.push(1); act.push(true); for (let j = 0; j < n; j++) D[i * n + j] = Math.sqrt(dist2(X[i], X[j])); }
    // nearest active neighbor of each active slot (a cache, refreshed when it goes stale)
    const nn = new Int32Array(n).fill(-1), nd = new Float64Array(n).fill(Infinity);
    const refresh = i => { let b = -1, bd = Infinity; for (let j = 0; j < n; j++) if (j !== i && act[j] && D[i * n + j] < bd) { bd = D[i * n + j]; b = j; } nn[i] = b; nd[i] = bd; };
    for (let i = 0; i < n; i++) refresh(i);
    const Z = [], members = [];
    for (let i = 0; i < n; i++) members.push([i]);
    for (let s = 0; s < n - 1; s++) {
      let a = -1, bd = Infinity;
      for (let i = 0; i < n; i++) if (act[i] && nd[i] < bd) { bd = nd[i]; a = i; }
      const b = nn[a], h = D[a * n + b], na = size[a], nb2 = size[b];
      Z.push([Math.min(id[a], id[b]), Math.max(id[a], id[b]), h, na + nb2]);
      members.push(members[id[a]].concat(members[id[b]]));
      act[b] = false;
      for (let k = 0; k < n; k++) {
        if (!act[k] || k === a) continue;
        const dak = D[a * n + k], dbk = D[b * n + k], nk = size[k];
        let v;
        if (method === 'single') v = Math.min(dak, dbk);
        else if (method === 'complete') v = Math.max(dak, dbk);
        else if (method === 'average') v = (na * dak + nb2 * dbk) / (na + nb2);
        else v = Math.sqrt(Math.max(0, ((na + nk) * dak * dak + (nb2 + nk) * dbk * dbk - nk * h * h) / (na + nb2 + nk)));
        D[a * n + k] = D[k * n + a] = v;
      }
      id[a] = n + s; size[a] = na + nb2;
      for (let k = 0; k < n; k++) if (act[k] && (k === a || nn[k] === a || nn[k] === b)) refresh(k);
      for (let k = 0; k < n; k++) if (act[k] && k !== a && D[k * n + a] < nd[k]) { nd[k] = D[k * n + a]; nn[k] = a; }
    }
    return { Z, members, n, method };
  }
  // the linkage distance between two sets of points, computed straight from its definition (the Inspector shows it)
  function linkDist(X, Aset, Bset, method) {
    if (method === 'ward') {
      const ca = M.meanVec(Aset.map(i => X[i])), cb = M.meanVec(Bset.map(i => X[i])), na = Aset.length, nb = Bset.length;
      return { d: Math.sqrt(2 * na * nb / (na + nb) * dist2(ca, cb)), ca, cb };
    }
    let best = method === 'single' ? Infinity : -Infinity, pair = null, sum = 0;
    for (const i of Aset) for (const j of Bset) {
      const d = Math.sqrt(dist2(X[i], X[j])); sum += d;
      if (method === 'single' ? d < best : d > best) { best = d; pair = [i, j]; }
    }
    if (method === 'average') return { d: sum / (Aset.length * Bset.length), sum, pairs: Aset.length * Bset.length };
    return { d: best, pair };
  }
  // leaf order of the dendrogram (left child first) and x positions of every node
  function dendroLayout(L) {
    const { Z, n } = L, order = [], x = new Float64Array(Math.max(0, 2 * n - 1)), y = new Float64Array(Math.max(0, 2 * n - 1));
    if (!n) return { order, x, y };
    const walk = id => { if (id < n) { x[id] = order.length; order.push(id); return; } const z = Z[id - n]; walk(z[0]); walk(z[1]); x[id] = (x[z[0]] + x[z[1]]) / 2; y[id] = z[2]; };
    walk(n === 1 ? 0 : 2 * n - 2);
    return { order, x, y };
  }
  // flat clusters after the first n − k merges; clusters numbered left to right in the leaf order
  function cutTree(L, k, order) {
    const n = L.n; if (!n) return { labels: [], top: [], k: 0 };
    const parent = Array.from({ length: 2 * n - 1 }, (_, i) => i);
    const find = i => { while (parent[i] !== i) i = parent[i] = parent[parent[i]]; return i; };
    const m = Math.max(0, Math.min(n - 1, n - k));
    for (let s = 0; s < m; s++) { const z = L.Z[s]; parent[find(z[0])] = n + s; parent[find(z[1])] = n + s; }
    const roots = new Map(), labels = new Array(n), top = new Array(n);
    for (const i of order || [...Array(n).keys()]) { const r = find(i); if (!roots.has(r)) roots.set(r, roots.size); labels[i] = roots.get(r); top[i] = r; }
    return { labels, top, k: roots.size };
  }
  // the first merge that takes in leaf i, and the merge that made its cluster at the cut (k clusters)
  function mergeOf(L, i, k) {
    const n = L.n, m = Math.max(0, Math.min(n - 1, n - k));
    let first = -1, last = -1, cur = i;
    for (let s = 0; s < m; s++) { const z = L.Z[s]; if (z[0] === cur || z[1] === cur) { if (first < 0) first = s; last = s; cur = n + s; } }
    return { first, last };
  }

  /* ---------- mean shift with a Gaussian kernel ---------- */
  // one move of z: m(z) = Σ_j w_j x_j / Σ_j w_j with w_j = exp(−‖z − x_j‖² / (2h²))
  function msShift(z, X, h) {
    const k = 1 / (2 * h * h); let sw = 0, sx = 0, sy = 0; const w = new Array(X.length);
    for (let j = 0; j < X.length; j++) { const v = Math.exp(-dist2(z, X[j]) * k); w[j] = v; sw += v; sx += v * X[j][0]; sy += v * X[j][1]; }
    return { m: sw > 0 ? [sx / sw, sy / sw] : z.slice(), w, sw };
  }
  // every point climbs the kernel density estimate until no point moves more than tol; trajectories kept per iteration.
  // Points that end within h/4 of each other share a mode.
  function meanShift(X, h, o) {
    o = o || {};
    const n = X.length, maxIter = o.maxIter || 300, tol = o.tol || 5e-4;
    let Z = X.map(x => x.slice());
    const P = [Float64Array.from(Z.flat())], shift = [];
    for (let t = 0; t < maxIter && n; t++) {
      let mx = 0;
      Z = Z.map(z => { const m = msShift(z, X, h).m; mx = Math.max(mx, Math.sqrt(dist2(m, z))); return m; });
      P.push(Float64Array.from(Z.flat())); shift.push(mx);
      if (mx < tol) break;
    }
    const modes = [], labels = new Array(n);
    Z.forEach((z, i) => {
      let b = -1, bd = (h / 4) ** 2;
      modes.forEach((m, c) => { const d = dist2(z, m.at); if (d < bd) { bd = d; b = c; } });
      if (b < 0) { modes.push({ at: z.slice(), sum: [0, 0], count: 0 }); b = modes.length - 1; }
      labels[i] = b; modes[b].count++; modes[b].sum[0] += z[0]; modes[b].sum[1] += z[1];
    });
    modes.forEach(m => { m.at = [m.sum[0] / m.count, m.sum[1] / m.count]; delete m.sum; });
    return { P, shift, iters: P.length - 1, Z, modes, labels, h, converged: !shift.length || shift[shift.length - 1] < tol };
  }
  // the kernel density estimate (Gaussian kernel, bandwidth h) at z
  const kde = (z, X, h) => { const k = 1 / (2 * h * h); let s = 0; for (const x of X) s += Math.exp(-dist2(z, x) * k); return X.length ? s / (X.length * 2 * Math.PI * h * h) : 0; };

  /* ---------- symmetric eigen-decomposition: Householder tridiagonalization + implicit QL (as in JAMA) ---------- */
  // returns eigenvalues ascending and the eigenvectors as rows: vecs[j] is the eigenvector of vals[j]
  function eigh(Ain) {
    const n = Ain.length, V = Ain.map(r => Float64Array.from(r)), d = new Float64Array(n), e = new Float64Array(n);
    if (!n) return { vals: [], vecs: [] };
    for (let j = 0; j < n; j++) d[j] = V[n - 1][j];
    for (let i = n - 1; i > 0; i--) {
      let scale = 0, h = 0;
      for (let k = 0; k < i; k++) scale += Math.abs(d[k]);
      if (scale === 0) {
        e[i] = d[i - 1];
        for (let j = 0; j < i; j++) { d[j] = V[i - 1][j]; V[i][j] = 0; V[j][i] = 0; }
      } else {
        for (let k = 0; k < i; k++) { d[k] /= scale; h += d[k] * d[k]; }
        let f = d[i - 1], g = Math.sqrt(h);
        if (f > 0) g = -g;
        e[i] = scale * g; h -= f * g; d[i - 1] = f - g;
        for (let j = 0; j < i; j++) e[j] = 0;
        for (let j = 0; j < i; j++) {
          f = d[j]; V[j][i] = f; g = e[j] + V[j][j] * f;
          for (let k = j + 1; k <= i - 1; k++) { g += V[k][j] * d[k]; e[k] += V[k][j] * f; }
          e[j] = g;
        }
        f = 0;
        for (let j = 0; j < i; j++) { e[j] /= h; f += e[j] * d[j]; }
        const hh = f / (h + h);
        for (let j = 0; j < i; j++) e[j] -= hh * d[j];
        for (let j = 0; j < i; j++) {
          f = d[j]; g = e[j];
          for (let k = j; k <= i - 1; k++) V[k][j] -= (f * e[k] + g * d[k]);
          d[j] = V[i - 1][j]; V[i][j] = 0;
        }
      }
      d[i] = h;
    }
    for (let i = 0; i < n - 1; i++) {
      V[n - 1][i] = V[i][i]; V[i][i] = 1;
      const h = d[i + 1];
      if (h !== 0) {
        for (let k = 0; k <= i; k++) d[k] = V[k][i + 1] / h;
        for (let j = 0; j <= i; j++) {
          let g = 0; for (let k = 0; k <= i; k++) g += V[k][i + 1] * V[k][j];
          for (let k = 0; k <= i; k++) V[k][j] -= g * d[k];
        }
      }
      for (let k = 0; k <= i; k++) V[k][i + 1] = 0;
    }
    for (let j = 0; j < n; j++) { d[j] = V[n - 1][j]; V[n - 1][j] = 0; }
    V[n - 1][n - 1] = 1; e[0] = 0;
    // QL on the tridiagonal matrix, rotating the transposed vectors (rows) for speed
    const W = Array.from({ length: n }, (_, j) => { const r = new Float64Array(n); for (let k = 0; k < n; k++) r[k] = V[k][j]; return r; });
    for (let i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0;
    let f = 0, tst1 = 0;
    const EPS = Math.pow(2, -52);
    for (let l = 0; l < n; l++) {
      tst1 = Math.max(tst1, Math.abs(d[l]) + Math.abs(e[l]));
      let m = l;
      while (m < n) { if (Math.abs(e[m]) <= EPS * tst1) break; m++; }
      if (m > l) {
        let iter = 0;
        do {
          iter++;
          let g = d[l], p = (d[l + 1] - g) / (2 * e[l]), r = Math.hypot(p, 1);
          if (p < 0) r = -r;
          d[l] = e[l] / (p + r); d[l + 1] = e[l] * (p + r);
          const dl1 = d[l + 1]; let h = g - d[l];
          for (let i = l + 2; i < n; i++) d[i] -= h;
          f += h;
          p = d[m];
          let c = 1, c2 = c, c3 = c, s = 0, s2 = 0;
          const el1 = e[l + 1];
          for (let i = m - 1; i >= l; i--) {
            c3 = c2; c2 = c; s2 = s;
            g = c * e[i]; h = c * p; r = Math.hypot(p, e[i]);
            e[i + 1] = s * r; s = e[i] / r; c = p / r;
            p = c * d[i] - s * g; d[i + 1] = h + s * (c * g + s * d[i]);
            const wi = W[i], wi1 = W[i + 1];
            for (let k = 0; k < n; k++) { const t = wi1[k]; wi1[k] = s * wi[k] + c * t; wi[k] = c * wi[k] - s * t; }
          }
          p = -s * s2 * c3 * el1 * e[l] / dl1; e[l] = s * p; d[l] = c * p;
        } while (Math.abs(e[l]) > EPS * tst1 && iter < 60);
      }
      d[l] = d[l] + f; e[l] = 0;
    }
    const idx = [...Array(n).keys()].sort((a, b) => d[a] - d[b]);
    return { vals: idx.map(i => d[i]), vecs: idx.map(i => Array.from(W[i])) };
  }

  /* ---------- spectral clustering (normalized Laplacian, Ng–Jordan–Weiss) ---------- */
  // W_ij = exp(−γ‖x_i − x_j‖²) for i ≠ j and W_ii = 0; L_sym = I − D^{-1/2} W D^{-1/2}. The embedding U holds the
  // eigenvectors of the k smallest eigenvalues of L_sym as columns; k-means runs on its rows scaled to length 1 (Y).
  function affinity(X, gamma) {
    const n = X.length, W = Array.from({ length: n }, () => new Float64Array(n));
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { const v = Math.exp(-gamma * dist2(X[i], X[j])); W[i][j] = W[j][i] = v; }
    return W;
  }
  function spectralEmbed(X, gamma, k) {
    const n = X.length, W = affinity(X, gamma), deg = W.map(r => r.reduce((s, v) => s + v, 0)), is = deg.map(v => 1 / Math.sqrt(Math.max(v, 1e-12)));
    const L = W.map((r, i) => Array.from(r, (v, j) => (i === j ? 1 : 0) - is[i] * v * is[j]));
    const E = eigh(L), kk = Math.min(k, n);
    const vecs = E.vecs.slice(0, kk).map(v => { let b = 0; v.forEach((a, i) => { if (Math.abs(a) > Math.abs(v[b])) b = i; }); return v[b] < 0 ? v.map(a => -a) : v; });   // sign: largest entry positive
    const U = X.map((_, i) => vecs.map(v => v[i]));
    const Y = U.map(u => { const s = Math.sqrt(u.reduce((a, b) => a + b * b, 0)) || 1; return u.map(a => a / s); });
    return { gamma, k: kk, deg, vals: E.vals.slice(0, Math.min(n, 12)), U, Y };
  }

  /* ---------- scores ---------- */
  // silhouette: s_i = (b_i − a_i) / max(a_i, b_i); points with label < 0 (noise) are left out; size-1 clusters give 0
  function silhouette(X, labels) {
    const idx = X.map((_, i) => i).filter(i => labels[i] >= 0), ks = [...new Set(idx.map(i => labels[i]))];
    const s = new Array(X.length).fill(NaN), a = new Array(X.length).fill(NaN), b = new Array(X.length).fill(NaN);
    if (ks.length < 2 || ks.length >= idx.length) return { mean: NaN, s, a, b };
    const pos = new Map(ks.map((k, c) => [k, c])), cnt = zeros(ks.length);
    idx.forEach(i => cnt[pos.get(labels[i])]++);
    let tot = 0;
    for (const i of idx) {
      const sum = zeros(ks.length);
      for (const j of idx) if (j !== i) sum[pos.get(labels[j])] += Math.sqrt(dist2(X[i], X[j]));
      const c = pos.get(labels[i]);
      if (cnt[c] < 2) { s[i] = 0; continue; }
      a[i] = sum[c] / (cnt[c] - 1);
      b[i] = Math.min(...sum.map((v, q) => (q === c ? Infinity : v / cnt[q])));
      s[i] = (b[i] - a[i]) / Math.max(a[i], b[i]) || 0;
      tot += s[i];
    }
    s.forEach((v, i) => { if (labels[i] >= 0 && cnt[pos.get(labels[i])] < 2) s[i] = 0; });
    return { mean: idx.reduce((t, i) => t + s[i], 0) / idx.length, s, a, b };
  }
  // adjusted Rand index from the pair counts (scikit-learn's formula); every label value, −1 included, is a group
  function ari(u, v) {
    const n = u.length; if (n < 2) return NaN;
    const map = new Map(); let ru = new Map(), cv = new Map(), ss = 0;
    for (let i = 0; i < n; i++) { const key = u[i] + '|' + v[i]; map.set(key, (map.get(key) || 0) + 1); ru.set(u[i], (ru.get(u[i]) || 0) + 1); cv.set(v[i], (cv.get(v[i]) || 0) + 1); }
    for (const c of map.values()) ss += c * c;
    let sr = 0, sc = 0; for (const c of ru.values()) sr += c * c; for (const c of cv.values()) sc += c * c;
    const tp = ss - n, fp = sc - ss, fn = sr - ss, tn = n * n - fp - fn - ss;
    if (fn === 0 && fp === 0) return 1;
    return 2 * (tp * tn - fn * fp) / ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn));
  }
  // within-cluster sum of squares of any partition (noise left out)
  function wcss(X, labels) {
    const S = new Map();
    X.forEach((x, i) => { const l = labels[i]; if (l < 0) return; const s = S.get(l) || { n: 0, a: 0, b: 0, q: 0 }; s.n++; s.a += x[0]; s.b += x[1]; s.q += x[0] * x[0] + x[1] * x[1]; S.set(l, s); });
    let t = 0; for (const s of S.values()) t += s.q - (s.a * s.a + s.b * s.b) / s.n;
    return Math.max(0, t);
  }
  // elbow and silhouette for k = 1..kmax: k-means++ seeding, best of `tries` runs
  function elbow(X, kmax, seedNum, tries) {
    const out = [];
    for (let k = 1; k <= kmax; k++) {
      if (k > X.length) { out.push({ k, inertia: NaN, sil: NaN }); continue; }
      let best = null;
      for (let t = 0; t < (tries || 3); t++) { const r = kmeans(X, seed(X, k, 'plusplus', rng(seedNum * 977 + k * 31 + t)).C); if (!best || r.inertia < best.inertia) best = r; }
      out.push({ k, inertia: best.inertia, sil: k > 1 ? silhouette(X, best.labels).mean : NaN });
    }
    return out;
  }

  /* ---------- the explain modes: the numbers behind "why", each one a sum whose parts the page shows ---------- */
  // k-means: one point against every center (squared distances; the nearest wins, ties to the lower index)
  function kmWhy(x, C) {
    const d2 = C.map(c => dist2(x, c)); let b = 0, s = -1;
    d2.forEach((v, c) => { if (v < d2[b]) b = c; });
    d2.forEach((v, c) => { if (c !== b && (s < 0 || v < d2[s])) s = c; });
    return { d2, best: b, second: s, margin: s >= 0 ? d2[s] - d2[b] : NaN };
  }
  // the inertia split by cluster: J = Σ_c J_c, with J_c the squared distances of cluster c's points to its center
  function inertiaParts(X, labels, C) {
    const k = C.length, parts = zeros(k), counts = zeros(k);
    X.forEach((x, i) => { const c = labels[i]; if (c >= 0 && c < k) { parts[c] += dist2(x, C[c]); counts[c]++; } });
    return { parts, counts, total: parts.reduce((a, b) => a + b, 0) };
  }
  // one k-means half-step, summed up: how many points changed cluster, how far each center moved, the cluster sizes
  function kmStepInfo(prevLabels, labels, prevC, C) {
    const changed = labels && prevLabels && prevLabels.length === labels.length ? labels.filter((l, i) => l !== prevLabels[i]).length : labels ? labels.length : 0;
    const moves = prevC && C && prevC.length === C.length ? C.map((c, j) => Math.sqrt(dist2(c, prevC[j]))) : C ? C.map(() => 0) : [];
    const counts = zeros(C ? C.length : 0); if (labels) labels.forEach(l => { if (l >= 0 && l < counts.length) counts[l]++; });
    return { changed, moves, maxMove: moves.length ? Math.max(...moves) : 0, counts };
  }
  // Gaussian mixture at one point: the parts π_k N(x | μ_k, Σ_k), their sum p(x), and γ_k = part_k / p(x)
  function gmmWhy(x, G) {
    const lw = G.pi.map((p, k) => Math.log(p) + logN(x, G.mu[k], G.S[k])), top = Math.max(...lw);
    const logp = top + Math.log(lw.reduce((a, v) => a + Math.exp(v - top), 0));
    return { dens: G.mu.map((m, k) => Math.exp(logN(x, m, G.S[k]))), parts: lw.map(Math.exp), logParts: lw, p: Math.exp(logp), logp, gamma: lw.map(v => Math.exp(v - logp)) };
  }
  // DBSCAN: why point i has its role. Its ε-neighbors (itself included), split by their own role, add up to the count.
  function dbWhy(res, i) {
    const nb = res.nb[i], by = { core: 0, border: 0, noise: 0 };
    nb.forEach(j => by[res.role[j]]++);
    const cores = nb.filter(j => j !== i && res.core[j]);
    return { count: nb.length, minPts: res.minPts, core: res.core[i], role: res.role[i], by, coreNb: cores.length, firstCore: cores.length ? cores[0] : -1 };
  }
  // agglomerative clustering: the merges that grow the cluster of point i, in order, up to the cut into k clusters
  // (each with the size of the cluster it takes in), and the first merge above the cut that would take it further
  function mergeChain(L, i, k) {
    const n = L.n, m = Math.max(0, Math.min(n - 1, n - k)), chain = []; let cur = i, next = null;
    for (let s = 0; s < n - 1; s++) {
      const z = L.Z[s]; if (z[0] !== cur && z[1] !== cur) continue;
      const o = z[0] === cur ? z[1] : z[0], e = { s, h: z[2], size: z[3], other: o < n ? 1 : L.Z[o - n][3] };
      if (s < m) { chain.push(e); cur = n + s; } else { next = e; break; }
    }
    return { chain, next, cuts: m, size: chain.length ? chain[chain.length - 1].size : 1 };
  }
  // mean shift at z: each weight as a share of the total (the top m, then the rest together); m(z) = Σ_j share_j x_j
  function msWhy(z, X, h, m) {
    const s = msShift(z, X, h), ord = s.w.map((_, j) => j).sort((a, b) => s.w[b] - s.w[a]);
    const top = ord.slice(0, m).map(j => ({ j, w: s.w[j], share: s.sw > 0 ? s.w[j] / s.sw : 0 }));
    const rest = s.sw > 0 ? ord.slice(m).reduce((a, j) => a + s.w[j], 0) / s.sw : 0;
    return { top, rest, m: s.m, sw: s.sw, move: Math.sqrt(dist2(s.m, z)) };
  }
  // mean shift after iteration t: how many points moved less than tol in that iteration (settled) and how many more
  // (still moving); settled + moving = n. Before the first iteration every point counts as moving.
  function msProgress(res, t, tol) {
    const n = res.P[0].length / 2; t = Math.min(t, res.iters);
    if (t < 1) return { settled: 0, moving: n };
    const a = res.P[t - 1], b = res.P[t]; let s = 0;
    for (let i = 0; i < n; i++) if (Math.hypot(b[2 * i] - a[2 * i], b[2 * i + 1] - a[2 * i + 1]) < tol) s++;
    return { settled: s, moving: n - s };
  }
  // spectral clustering: the affinities of point i (the m strongest, then the rest together) add up to its degree d_i
  function affWhy(X, i, gamma, m) {
    const w = X.map((x, j) => (j === i ? 0 : Math.exp(-gamma * dist2(X[i], x)))), ord = w.map((_, j) => j).filter(j => j !== i).sort((a, b) => w[b] - w[a]);
    return { top: ord.slice(0, m).map(j => ({ j, w: w[j] })), rest: ord.slice(m).reduce((a, j) => a + w[j], 0), deg: w.reduce((a, b) => a + b, 0) };
  }
  // two clusterings u, v of the same points: the contingency table N (rows: u's labels, columns: v's), the pair counts
  // behind the adjusted Rand index, and the points where they disagree once each v cluster is matched to the u cluster
  // it overlaps most (ties to the lower u label)
  function agree(u, v) {
    const n = u.length, ru = [...new Set(u)].sort((a, b) => a - b), cv = [...new Set(v)].sort((a, b) => a - b);
    const ri = new Map(ru.map((l, i) => [l, i])), ci = new Map(cv.map((l, j) => [l, j])), N = ru.map(() => cv.map(() => 0));
    for (let i = 0; i < n; i++) N[ri.get(u[i])][ci.get(v[i])]++;
    const a = N.map(r => r.reduce((s, x) => s + x, 0)), b = cv.map((_, j) => N.reduce((s, r) => s + r[j], 0)), c2 = x => x * (x - 1) / 2;
    const same = N.reduce((s, r) => s + r.reduce((t, x) => t + c2(x), 0), 0), sa = a.reduce((s, x) => s + c2(x), 0), sb = b.reduce((s, x) => s + c2(x), 0), total = c2(n);
    const expected = total ? sa * sb / total : 0, max = (sa + sb) / 2;
    const best = cv.map((_, j) => { let bi = 0; N.forEach((r, i) => { if (r[j] > N[bi][j]) bi = i; }); return bi; });
    const mismatch = u.map((l, i) => ri.get(l) !== best[ci.get(v[i])]);
    return { ru, cv, N, a, b, n, same, sa, sb, total, expected, max, ari: n < 2 ? NaN : max === expected ? 1 : (same - expected) / (max - expected), match: best.map(i => ru[i]), mismatch, nMismatch: mismatch.filter(Boolean).length };
  }

  return { DATASETS, makeData, kmAssign, kmUpdate, kmeans, inertiaOf, seedProbs, seed, sample, logN, gmmE, gmmM, gmmInit, axes2, dbscan, kDistance, linkage, linkDist, dendroLayout, cutTree, mergeOf, msShift, meanShift, kde, eigh, affinity, spectralEmbed, silhouette, ari, wcss, elbow,
    kmWhy, inertiaParts, kmStepInfo, gmmWhy, dbWhy, mergeChain, msWhy, msProgress, affWhy, agree };
});
