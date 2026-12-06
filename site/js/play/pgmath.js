/* Playgrounds: shared pure math (no DOM). Loads in the browser as window.PGM and in node with require().
   Seeded random numbers, 2-D datasets, small linear algebra and a few numeric helpers.
   Every lab's algorithm file builds on this, so tools/check_playgrounds.py can test the algorithms in node. */
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.PGM = M;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  /* ---------- random numbers (one stream per purpose: data, training, sampling) ---------- */
  function rng(seed) {
    let a = (seed >>> 0) || 1;
    const f = function () {
      a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    let spare = null;
    f.normal = () => {
      if (spare !== null) { const s = spare; spare = null; return s; }
      let u = 0, v = 0; while (u === 0) u = f(); v = f();
      const r = Math.sqrt(-2 * Math.log(u)); spare = r * Math.sin(2 * Math.PI * v); return r * Math.cos(2 * Math.PI * v);
    };
    f.int = n => Math.floor(f() * n);
    f.pick = arr => arr[Math.floor(f() * arr.length)];
    f.shuffle = arr => { for (let i = arr.length - 1; i > 0; i--) { const j = Math.floor(f() * (i + 1)); const t = arr[i]; arr[i] = arr[j]; arr[j] = t; } return arr; };
    return f;
  }

  /* ---------- 2-D datasets in the box [-1, 1]^2 (labels 0, 1, 2) ---------- */
  const DATASETS = {
    blobs: 'Two blobs', blobs3: 'Three blobs', moons: 'Two moons', circles: 'Circles', xor: 'XOR', spiral: 'Spirals',
    overlap: 'Overlapping', linear: 'Linear with noise', stripes: 'Stripes'
  };
  function data2d(name, o) {
    o = o || {};
    const n = o.n || 120, noise = o.noise == null ? 0.15 : o.noise, r = rng(o.seed || 1), X = [], y = [];
    const push = (a, b, c) => { X.push([a + noise * 0.35 * r.normal(), b + noise * 0.35 * r.normal()]); y.push(c); };
    if (name === 'blobs') { for (let i = 0; i < n; i++) { const c = i % 2; push(c ? 0.42 : -0.42, c ? 0.3 : -0.3, c); X[i][0] += 0.18 * r.normal(); X[i][1] += 0.18 * r.normal(); } }
    else if (name === 'blobs3') { const C = [[-0.5, -0.35], [0.5, -0.35], [0, 0.5]]; for (let i = 0; i < n; i++) { const c = i % 3; push(C[c][0] + 0.17 * r.normal(), C[c][1] + 0.17 * r.normal(), c); } }
    else if (name === 'overlap') { for (let i = 0; i < n; i++) { const c = i % 2; push((c ? 0.22 : -0.22) + 0.32 * r.normal(), (c ? 0.12 : -0.12) + 0.32 * r.normal(), c); } }
    else if (name === 'moons') { for (let i = 0; i < n; i++) { const c = i % 2, t = Math.PI * r(); const a = c ? 1 - Math.cos(t) : Math.cos(t), b = c ? 0.5 - Math.sin(t) : Math.sin(t); push(0.6 * (a - 0.5), 0.75 * (b - 0.25), c); } }
    else if (name === 'circles') { for (let i = 0; i < n; i++) { const c = i % 2, t = 2 * Math.PI * r(), rad = c ? 0.32 * Math.sqrt(r()) : 0.62 + 0.18 * r(); push(rad * Math.cos(t), rad * Math.sin(t), c); } }
    else if (name === 'xor') { for (let i = 0; i < n; i++) { let a = 1.7 * r() - 0.85, b = 1.7 * r() - 0.85; if (Math.abs(a) < 0.06) a += a < 0 ? -0.06 : 0.06; if (Math.abs(b) < 0.06) b += b < 0 ? -0.06 : 0.06; push(a, b, a * b > 0 ? 0 : 1); } }
    else if (name === 'spiral') { for (let i = 0; i < n; i++) { const c = i % 2, t = 0.25 + 2.6 * (Math.floor(i / 2) / (n / 2)); const a = 1.75 * t + c * Math.PI, rad = 0.28 * t; push(rad * Math.cos(a), rad * Math.sin(a), c); } }
    else if (name === 'stripes') { for (let i = 0; i < n; i++) { const a = 1.8 * r() - 0.9, b = 1.8 * r() - 0.9; push(a, b, Math.floor((a + b + 1.8) / 0.6) % 2); } }
    else { /* linear */ for (let i = 0; i < n; i++) { const a = 1.8 * r() - 0.9, b = 1.8 * r() - 0.9; push(a, b, (b > 0.6 * a + 0.1 * r.normal() * 3 ? 1 : 0)); } }
    for (const p of X) { p[0] = Math.max(-0.98, Math.min(0.98, p[0])); p[1] = Math.max(-0.98, Math.min(0.98, p[1])); }
    return { X, y, k: Math.max(...y) + 1 };
  }

  /* ---------- vectors and small dense matrices (arrays of rows) ---------- */
  const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
  const zeros = (n, m) => m === undefined ? new Array(n).fill(0) : Array.from({ length: n }, () => new Array(m).fill(0));
  const eye = n => zeros(n, n).map((r, i) => (r[i] = 1, r));
  const transpose = A => A[0].map((_, j) => A.map(r => r[j]));
  const matmul = (A, B) => A.map(r => B[0].map((_, j) => { let s = 0; for (let k = 0; k < r.length; k++) s += r[k] * B[k][j]; return s; }));
  const matvec = (A, v) => A.map(r => dot(r, v));
  const norm = v => Math.sqrt(dot(v, v));
  const sub = (a, b) => a.map((v, i) => v - b[i]);
  const add = (a, b) => a.map((v, i) => v + b[i]);
  const scale = (a, s) => a.map(v => v * s);
  const dist2 = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; s += d * d; } return s; };
  // solve A x = b by Gaussian elimination with partial pivoting (A is copied)
  function solve(A, b) {
    const n = A.length, M = A.map((r, i) => r.concat([b[i]]));
    for (let c = 0; c < n; c++) {
      let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      if (Math.abs(M[p][c]) < 1e-14) throw new Error('singular matrix');
      [M[c], M[p]] = [M[p], M[c]];
      for (let r = c + 1; r < n; r++) { const f = M[r][c] / M[c][c]; if (f) for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
    }
    const x = zeros(n);
    for (let r = n - 1; r >= 0; r--) { let s = M[r][n]; for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k]; x[r] = s / M[r][r]; }
    return x;
  }
  function inv(A) { const n = A.length, I = eye(n), cols = I.map(e => solve(A, e)); return transpose(cols); }
  function det(A) {
    const n = A.length, M = A.map(r => r.slice()); let d = 1;
    for (let c = 0; c < n; c++) {
      let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      if (Math.abs(M[p][c]) < 1e-300) return 0;
      if (p !== c) { [M[c], M[p]] = [M[p], M[c]]; d = -d; }
      d *= M[c][c];
      for (let r = c + 1; r < n; r++) { const f = M[r][c] / M[c][c]; for (let k = c; k < n; k++) M[r][k] -= f * M[c][k]; }
    }
    return d;
  }
  function cholesky(A) {
    const n = A.length, L = zeros(n, n);
    for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
      let s = A[i][j]; for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      if (i === j) { if (s <= 0) throw new Error('not positive definite'); L[i][i] = Math.sqrt(s); } else L[i][j] = s / L[j][j];
    }
    return L;
  }
  // eigen-decomposition of a symmetric matrix by cyclic Jacobi rotations: values descending, vectors as columns
  function eigSym(A) {
    const n = A.length, a = A.map(r => r.slice()), V = eye(n);
    for (let sweep = 0; sweep < 100; sweep++) {
      let off = 0; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += a[i][j] * a[i][j];
      if (off < 1e-22) break;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
        if (Math.abs(a[p][q]) < 1e-300) continue;
        const th = (a[q][q] - a[p][p]) / (2 * a[p][q]), t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) { const akp = a[k][p], akq = a[k][q]; a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq; }
        for (let k = 0; k < n; k++) { const apk = a[p][k], aqk = a[q][k]; a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk; }
        for (let k = 0; k < n; k++) { const vkp = V[k][p], vkq = V[k][q]; V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq; }
      }
    }
    const idx = a.map((_, i) => i).sort((i, j) => a[j][j] - a[i][i]);
    return { values: idx.map(i => a[i][i]), vectors: V.map(r => idx.map(i => r[i])) };
  }

  /* ---------- statistics and numeric helpers ---------- */
  const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
  const meanVec = X => X[0].map((_, j) => mean(X.map(r => r[j])));
  // covariance with divisor n (maximum likelihood) unless ddof = 1
  function cov(X, ddof) { const m = meanVec(X), d = X[0].length, C = zeros(d, d), n = X.length; for (const x of X) for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) C[i][j] += (x[i] - m[i]) * (x[j] - m[j]); const dv = n - (ddof || 0); return C.map(r => r.map(v => v / dv)); }
  const logsumexp = a => { const m = Math.max(...a); if (!isFinite(m)) return m; let s = 0; for (const v of a) s += Math.exp(v - m); return m + Math.log(s); };
  const softmax = a => { const m = Math.max(...a), e = a.map(v => Math.exp(v - m)), s = e.reduce((p, q) => p + q, 0); return e.map(v => v / s); };
  const sigmoid = z => z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
  const clamp = (v, a, b) => v < a ? a : v > b ? b : v;
  // log density of a 2-D (or d-D) Gaussian
  function logGauss(x, m, S) { const d = x.length, diff = sub(x, m), Si = inv(S), q = dot(diff, matvec(Si, diff)); return -0.5 * (d * Math.log(2 * Math.PI) + Math.log(det(S)) + q); }
  function argmax(a) { let k = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[k]) k = i; return k; }

  return { rng, DATASETS, data2d, dot, zeros, eye, transpose, matmul, matvec, norm, sub, add, scale, dist2, solve, inv, det, cholesky, eigSym, mean, meanVec, cov, logsumexp, softmax, sigmoid, clamp, logGauss, argmax };
});
