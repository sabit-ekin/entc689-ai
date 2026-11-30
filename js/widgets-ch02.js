/* Chapter 2 simulations: linear algebra, calculus and probability refreshers.
   Widgets: c2vectors, c2matrix, c2eigen, c2deriv, c2dist, c2mle, c2kl.
   The math lives in plain functions on C2 (no DOM), so it can be tested with node:
     const C2 = require('./site/js/widgets-ch02.js');
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), play?(), destroy?() } */
(function () {
  'use strict';

  /* =====================================================================
     Pure math. 2-vectors are [x, y]; 2x2 matrices are [a, b, c, d] = [[a, b], [c, d]].
     ===================================================================== */
  const M = {};
  M.dot = (a, b) => a[0] * b[0] + a[1] * b[1];
  M.norm = a => Math.hypot(a[0], a[1]);
  M.norm1 = a => Math.abs(a[0]) + Math.abs(a[1]);
  M.normInf = a => Math.max(Math.abs(a[0]), Math.abs(a[1]));
  M.add = (a, b) => [a[0] + b[0], a[1] + b[1]];
  // angle between two vectors in radians (0..pi); NaN if either is the zero vector
  M.angle = function (a, b) {
    const na = M.norm(a), nb = M.norm(b);
    if (!na || !nb) return NaN;
    return Math.acos(Math.max(-1, Math.min(1, M.dot(a, b) / (na * nb))));
  };
  // projection of a onto the line through b
  M.proj = function (a, b) {
    const bb = M.dot(b, b);
    if (!bb) return [0, 0];
    const k = M.dot(a, b) / bb;
    return [k * b[0], k * b[1]];
  };
  M.apply = (A, v) => [A[0] * v[0] + A[1] * v[1], A[2] * v[0] + A[3] * v[1]];
  M.mul = (A, B) => [A[0] * B[0] + A[1] * B[2], A[0] * B[1] + A[1] * B[3], A[2] * B[0] + A[3] * B[2], A[2] * B[1] + A[3] * B[3]];
  M.det = A => A[0] * A[3] - A[1] * A[2];
  M.inv = function (A) {
    const d = M.det(A);
    if (Math.abs(d) < 1e-9) return null;
    return [A[3] / d, -A[1] / d, -A[2] / d, A[0] / d];
  };
  M.rot = t => [Math.cos(t), -Math.sin(t), Math.sin(t), Math.cos(t)];
  M.lerp4 = (A, B, t) => A.map((v, i) => v + (B[i] - v) * t);

  // Eigenvalues and unit eigenvectors of a real 2x2 matrix.
  //   { real:false, re, im }                      complex pair re ± i·im
  //   { real:true, vals:[l1,l2], vecs:[v1,v2] }   l1 >= l2
  //   { real:true, repeated:true, all:true }      A = l·I, every direction is an eigenvector
  //   { real:true, repeated:true, defective:true } one eigen-direction only (a shear)
  M.eig = function (A) {
    const a = A[0], b = A[1], c = A[2], d = A[3];
    const tr = a + d, det = a * d - b * c, disc = tr * tr / 4 - det;
    const scale = Math.max(1e-12, Math.abs(a), Math.abs(b), Math.abs(c), Math.abs(d));
    const tol = 1e-9 * scale * scale;
    if (disc < -tol) return { real: false, re: tr / 2, im: Math.sqrt(-disc), vals: [], vecs: [] };
    const unit = function (l) {
      const v1 = [b, l - a], v2 = [l - d, c], n1 = M.norm(v1), n2 = M.norm(v2);
      const v = n1 >= n2 ? v1 : v2, n = Math.max(n1, n2);
      if (n < 1e-7 * scale) return null;
      let u = [v[0] / n, v[1] / n];
      if (u[0] < -1e-12 || (Math.abs(u[0]) <= 1e-12 && u[1] < 0)) u = [-u[0], -u[1]];
      return u;
    };
    if (disc <= tol) {
      const l = tr / 2, v = unit(l);
      if (!v) return { real: true, repeated: true, all: true, vals: [l, l], vecs: [[1, 0], [0, 1]] };
      return { real: true, repeated: true, defective: true, vals: [l, l], vecs: [v] };
    }
    const s = Math.sqrt(disc), l1 = tr / 2 + s, l2 = tr / 2 - s;
    return { real: true, vals: [l1, l2], vecs: [unit(l1), unit(l2)] };
  };

  // SVD of a real 2x2 matrix written as rotate, stretch, rotate:
  //   A = R(alpha) · diag(s1, s2signed) · R(beta)^T,  s1 >= |s2signed| >= 0.
  // Both R are proper rotations; a negative s2signed means A flips orientation (det < 0).
  // The singular values are s = [s1, |s2signed|].
  M.svd = function (A) {
    const a = A[0], b = A[1], c = A[2], d = A[3];
    const p = a * a + c * c, q = a * b + c * d, r = b * b + d * d;     // A^T A = [[p, q], [q, r]]
    const beta = 0.5 * Math.atan2(2 * q, p - r);
    const v1 = [Math.cos(beta), Math.sin(beta)], v2 = [-Math.sin(beta), Math.cos(beta)];
    const w1 = M.apply(A, v1), w2 = M.apply(A, v2), s1 = M.norm(w1);
    const alpha = s1 > 1e-12 ? Math.atan2(w1[1], w1[0]) : 0;
    const u1 = [Math.cos(alpha), Math.sin(alpha)], u2 = [-Math.sin(alpha), Math.cos(alpha)];
    const s2 = M.dot(w2, u2);
    return { alpha, beta, s: [s1, Math.abs(s2)], s2signed: s2, flip: s2 < -1e-12, U: [u1, u2], V: [v1, v2] };
  };
  // The partly applied transformation for the "rotate, stretch, rotate" animation, t in [0, 3].
  M.svdStage = function (sv, t) {
    const cl = v => Math.max(0, Math.min(1, v));
    const t1 = cl(t), t2 = cl(t - 1), t3 = cl(t - 2);
    const S = [1 + (sv.s[0] - 1) * t2, 0, 0, 1 + (sv.s2signed - 1) * t2];
    return M.mul(M.rot(sv.alpha * t3), M.mul(S, M.rot(-sv.beta * t1)));
  };

  /* ---------- calculus ---------- */
  M.FN1 = {
    quad: { label: 'f(x) = x²', f: x => x * x, df: x => 2 * x, view: [-3, 3, -1.5, 9.5], x0: 1 },
    cubic: { label: 'f(x) = x³/3 − x', f: x => x * x * x / 3 - x, df: x => x * x - 1, view: [-3, 3, -4, 4], x0: 1.5 },
    sin: { label: 'f(x) = sin x', f: Math.sin, df: Math.cos, view: [-4, 4, -1.8, 1.8], x0: 0.5 },
    relu: { label: 'f(x) = max(0, x)  (ReLU)', f: x => Math.max(0, x), df: x => (x > 0 ? 1 : x < 0 ? 0 : NaN), view: [-3, 3, -1, 3.5], x0: 1 }
  };
  M.forward = (f, x, h) => (f(x + h) - f(x)) / h;
  M.central = (f, x, h) => (f(x + h) - f(x - h)) / (2 * h);
  M.FN2 = {
    bowl: { label: 'f = ½x² + y²  (bowl)', f: (x, y) => 0.5 * x * x + y * y, g: (x, y) => [x, 2 * y], p0: [2.5, 1.2] },
    saddle: { label: 'f = ½(x² − y²)  (saddle)', f: (x, y) => 0.5 * (x * x - y * y), g: (x, y) => [x, -y], p0: [1.5, 1.5] },
    plane: { label: 'f = x + 2y  (plane)', f: (x, y) => x + 2 * y, g: () => [1, 2], p0: [1, 0.5] },
    hills: { label: 'f = 2 sin x · cos y  (hills)', f: (x, y) => 2 * Math.sin(x) * Math.cos(y), g: (x, y) => [2 * Math.cos(x) * Math.cos(y), -2 * Math.sin(x) * Math.sin(y)], p0: [0.6, 0.7] }
  };
  // Marching squares: line segments [x1, y1, x2, y2] of the level set f = level on a grid.
  M.contourSegs = function (f, x0, x1, y0, y1, nx, ny, level) {
    const segs = [], dx = (x1 - x0) / nx, dy = (y1 - y0) / ny;
    const val = [];
    for (let j = 0; j <= ny; j++) { const row = []; for (let i = 0; i <= nx; i++) row.push(f(x0 + i * dx, y0 + j * dy) - level); val.push(row); }
    const cross = (xa, ya, va, xb, yb, vb) => { const t = va / (va - vb); return [xa + (xb - xa) * t, ya + (yb - ya) * t]; };
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const xa = x0 + i * dx, xb = xa + dx, ya = y0 + j * dy, yb = ya + dy;
      const v00 = val[j][i], v10 = val[j][i + 1], v11 = val[j + 1][i + 1], v01 = val[j + 1][i];
      const pts = [];
      if ((v00 < 0) !== (v10 < 0)) pts.push(cross(xa, ya, v00, xb, ya, v10));
      if ((v10 < 0) !== (v11 < 0)) pts.push(cross(xb, ya, v10, xb, yb, v11));
      if ((v11 < 0) !== (v01 < 0)) pts.push(cross(xb, yb, v11, xa, yb, v01));
      if ((v01 < 0) !== (v00 < 0)) pts.push(cross(xa, yb, v01, xa, ya, v00));
      for (let k = 0; k + 1 < pts.length; k += 2) segs.push([pts[k][0], pts[k][1], pts[k + 1][0], pts[k + 1][1]]);
    }
    return segs;
  };

  /* ---------- probability ---------- */
  M.mulberry = function (a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  };
  M.gauss = function (rnd) { const u = 1 - rnd(), v = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
  M.binomPmf = function (n, p) {
    const out = new Array(n + 1).fill(0);
    if (p <= 0) { out[0] = 1; return out; }
    if (p >= 1) { out[n] = 1; return out; }
    out[0] = Math.pow(1 - p, n);
    for (let k = 1; k <= n; k++) out[k] = out[k - 1] * (n - k + 1) / k * p / (1 - p);
    return out;
  };
  M.normalPdf = (x, mu, sd) => Math.exp(-0.5 * Math.pow((x - mu) / sd, 2)) / (sd * Math.sqrt(2 * Math.PI));
  M.DIST = {
    bern: {
      name: 'Bernoulli(p)', discrete: true, view: [-0.6, 1.6],
      params: [{ k: 'p', label: 'Probability of a 1, p', min: 0.05, max: 0.95, step: 0.05, val: 0.3, dp: 2 }],
      mean: P => P.p, variance: P => P.p * (1 - P.p), pmf: P => [1 - P.p, P.p],
      sample: (rnd, P) => (rnd() < P.p ? 1 : 0)
    },
    binom: {
      name: 'Binomial(n, p)', discrete: true, view: [-0.6, 30.6],
      params: [{ k: 'n', label: 'Number of trials, n', min: 1, max: 30, step: 1, val: 10, dp: 0 }, { k: 'p', label: 'Success probability, p', min: 0.05, max: 0.95, step: 0.05, val: 0.3, dp: 2 }],
      mean: P => P.n * P.p, variance: P => P.n * P.p * (1 - P.p), pmf: P => M.binomPmf(P.n, P.p),
      sample: (rnd, P) => { let s = 0; for (let i = 0; i < P.n; i++) if (rnd() < P.p) s++; return s; }
    },
    unif: {
      name: 'Uniform(a, b)', discrete: false, view: [-1, 11],
      params: [{ k: 'a', label: 'Lower end, a', min: 0, max: 4, step: 0.5, val: 1, dp: 1 }, { k: 'b', label: 'Upper end, b', min: 5, max: 10, step: 0.5, val: 7, dp: 1 }],
      mean: P => (P.a + P.b) / 2, variance: P => Math.pow(P.b - P.a, 2) / 12,
      pdf: (x, P) => (x >= P.a && x <= P.b ? 1 / (P.b - P.a) : 0),
      sample: (rnd, P) => P.a + (P.b - P.a) * rnd()
    },
    norm: {
      name: 'Normal(μ, σ²)', discrete: false, view: [-8, 8],
      params: [{ k: 'mu', label: 'Mean, μ', min: -3, max: 3, step: 0.25, val: 0, dp: 2 }, { k: 'sd', label: 'Standard deviation, σ', min: 0.4, max: 3, step: 0.1, val: 1.5, dp: 1 }],
      mean: P => P.mu, variance: P => P.sd * P.sd, pdf: (x, P) => M.normalPdf(x, P.mu, P.sd),
      sample: (rnd, P) => P.mu + P.sd * M.gauss(rnd)
    }
  };
  // Histogram bins on [lo, hi]. For lattice data (multiples of `lattice`) each bin holds a whole
  // number of lattice points and is centred on them, so the bars do not form a comb.
  M.makeBins = function (lo, hi, lattice, target) {
    let bw = (hi - lo) / target, off = lo;
    if (lattice) {
      const k = Math.max(1, Math.ceil(bw / lattice - 1e-9));
      bw = k * lattice; off = Math.floor(lo / lattice) * lattice - lattice / 2;
    }
    const n = Math.max(1, Math.ceil((hi - off) / bw - 1e-9));
    return { off, bw, n, idx: x => Math.floor((x - off) / bw) };
  };
  M.meanSd = function (a) {
    const n = a.length; if (!n) return { mean: NaN, sd: NaN };
    let s = 0; for (let i = 0; i < n; i++) s += a[i];
    const m = s / n; let v = 0; for (let i = 0; i < n; i++) v += (a[i] - m) * (a[i] - m);
    return { mean: m, sd: Math.sqrt(v / n) };
  };

  /* ---------- likelihood, entropy, KL (natural log: nats) ---------- */
  // log-likelihood of h heads and t tails for a coin with P(heads) = p; uses 0·log 0 = 0
  M.logLik = (p, h, t) => (h ? h * Math.log(p) : 0) + (t ? t * Math.log(1 - p) : 0);
  M.mle = (h, t) => (h + t ? h / (h + t) : NaN);
  M.entropy = function (p) { let s = 0; for (const v of p) if (v > 0) s -= v * Math.log(v); return s; };
  M.crossEntropy = function (p, q) {
    let s = 0;
    for (let i = 0; i < p.length; i++) if (p[i] > 0) { if (!(q[i] > 0)) return Infinity; s -= p[i] * Math.log(q[i]); }
    return s;
  };
  M.klTerms = (p, q) => p.map((v, i) => (v > 0 ? (q[i] > 0 ? v * Math.log(v / q[i]) : Infinity) : 0));
  M.kl = function (p, q) { let s = 0; for (const t of M.klTerms(p, q)) s += t; return Math.max(0, s); };
  // set bar i of a distribution to v and rescale the others so the total stays 1
  M.setBar = function (p, i, v) {
    v = Math.max(0, Math.min(1, v));
    let rest = 0; p.forEach((x, k) => { if (k !== i) rest += x; });
    return p.map((x, k) => (k === i ? v : rest > 1e-12 ? x * (1 - v) / rest : (1 - v) / (p.length - 1)));
  };

  if (typeof module !== 'undefined' && module.exports) module.exports = M;
  if (typeof window === 'undefined' || typeof document === 'undefined') return;
  window.C2 = M;

  /* =====================================================================
     Shared drawing and interaction helpers (browser only from here on)
     ===================================================================== */
  const W = (window.Widgets = window.Widgets || {});
  const G = window.GD;
  let uid = 0, cssDone = false;
  const motion = () => !G.reducedMotion();
  const C = () => ({
    ink: G.css('--ink'), ink2: G.css('--ink-2'), rule: G.css('--line'), gray: G.css('--gray'), sunk: G.css('--sunk'),
    surface: G.css('--surface'), maroon: G.css('--maroon-ink'), blue: G.css('--ink-blue'), good: G.css('--good'),
    warn: G.css('--warn'), font: G.css('--ui') || 'sans-serif'
  });
  const esc = s => String(s).replace(/[&<>"]/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[ch]));
  const fmt = function (v, d) {
    if (!isFinite(v)) return isNaN(v) ? '–' : (v > 0 ? '∞' : '−∞');
    const s = v.toFixed(d == null ? 2 : d);
    return (parseFloat(s) === 0 ? s.replace('-', '') : s).replace('-', '−');
  };
  const vec = (v, d) => '(' + fmt(v[0], d) + ', ' + fmt(v[1], d) + ')';
  const deg = r => r * 180 / Math.PI;
  const fsOf = w => Math.max(10, Math.min(15, w / 44));
  function css() {
    if (cssDone) return; cssDone = true;
    const s = document.createElement('style');
    s.textContent = `
.c2-drag{touch-action:none;cursor:grab}
.c2-drag:focus-visible{outline:2px solid var(--ink-blue);outline-offset:2px}
.c2-btns .btn{font-size:.76em;padding:.5em .7em}
.c2-mat{display:grid;grid-template-columns:auto 1fr 1fr;gap:.3em .4em;align-items:center;font:600 .82em var(--ui)}
.c2-mat span{grid-row:span 2}
.c2-mat input{width:100%;min-width:0;box-sizing:border-box;font:600 1em var(--mono);padding:.3em .4em;border:1px solid var(--line);border-radius:5px;background:var(--bg);color:var(--ink);text-align:right}
.c2-mat input.c2-k1{border-bottom:.2em solid var(--maroon-ink)}
.c2-mat input.c2-k2{border-bottom:.2em solid var(--ink-blue)}
.c2-seg{display:flex;border:1px solid var(--line);border-radius:6px;overflow:hidden}
.c2-seg button{flex:1;font:600 .78em var(--ui);padding:.5em .4em;border:0;background:var(--surface);color:var(--ink);cursor:pointer}
.c2-seg button+button{border-left:1px solid var(--line)}
.c2-seg button[aria-pressed=true]{background:var(--maroon);color:var(--on-maroon)}
.c2-sel{width:100%;box-sizing:border-box;font:600 .82em var(--ui);padding:.4em;border:1px solid var(--line);border-radius:6px;background:var(--surface);color:var(--ink)}
.c2-note{font:400 .78em/1.4 var(--ui);color:var(--ink-2)}
.c2-stack{display:grid;gap:.35em}
.c2-cv{width:100%;max-width:27em;margin:0 auto}
.c2-key{display:flex;gap:.9em;flex-wrap:wrap;font:600 .74em var(--ui);color:var(--ink-2)}
.c2-key i{display:inline-block;width:1.1em;height:.3em;border-radius:2px;vertical-align:middle;margin-right:.35em}
`;
    document.head.appendChild(s);
  }
  // Size a canvas by CSS aspect-ratio (not a pinned pixel height), so it follows its em-sized wrapper
  // when the slide engine shrinks the font to fit; then let GD.fit match the bitmap to the box.
  function fitA(cv, aspect) {
    const a = String(aspect);
    if (cv.dataset.c2Aspect !== a) { cv.dataset.c2Aspect = a; cv.style.aspectRatio = a; cv.style.height = 'auto'; }
    return G.fit(cv);
  }
  // equal-scale plane centred on the origin: x in [-rx, rx], y range follows from the canvas shape
  function plane(w, H, rx) {
    const s = w / (2 * rx);
    return { s, rx, ry: H / (2 * s), x: v => w / 2 + v * s, y: v => H / 2 - v * s, inv: (px, py) => [(px - w / 2) / s, (H / 2 - py) / s] };
  }
  function grid(ctx, P, w, H, c, fs, faint) {
    const nx = Math.floor(P.rx), ny = Math.floor(P.ry), mn = n => String(n).replace('-', '−');
    ctx.save();
    ctx.lineWidth = 1; ctx.strokeStyle = c.rule; ctx.globalAlpha = faint ? 0.55 : 1;
    ctx.beginPath();
    for (let i = -nx; i <= nx; i++) { ctx.moveTo(P.x(i), 0); ctx.lineTo(P.x(i), H); }
    for (let j = -ny; j <= ny; j++) { ctx.moveTo(0, P.y(j)); ctx.lineTo(w, P.y(j)); }
    ctx.stroke();
    ctx.globalAlpha = 1; ctx.strokeStyle = c.gray; ctx.lineWidth = 1.3;
    ctx.beginPath(); ctx.moveTo(0, P.y(0)); ctx.lineTo(w, P.y(0)); ctx.moveTo(P.x(0), 0); ctx.lineTo(P.x(0), H); ctx.stroke();
    ctx.fillStyle = c.ink2; ctx.font = (fs * 0.85) + 'px ' + c.font;
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    for (let i = -nx; i <= nx; i++) if (i && i % 2 === 0) ctx.fillText(mn(i), P.x(i), P.y(0) + 3);
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    for (let j = -ny; j <= ny; j++) if (j && j % 2 === 0) ctx.fillText(mn(j), P.x(0) - 4, P.y(j));
    ctx.restore();
  }
  function arrow(ctx, P, a, b, color, width, o) {
    o = o || {};
    const x1 = P.x(a[0]), y1 = P.y(a[1]), x2 = P.x(b[0]), y2 = P.y(b[1]), L = Math.hypot(x2 - x1, y2 - y1);
    if (!(L >= 1)) return;
    const ux = (x2 - x1) / L, uy = (y2 - y1) / L, hd = Math.min(L, 5 + width * 3);
    ctx.save();
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = width; ctx.lineCap = 'round';
    if (o.alpha) ctx.globalAlpha = o.alpha;
    if (o.dash) ctx.setLineDash(o.dash);
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2 - ux * hd * 0.8, y2 - uy * hd * 0.8); ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath(); ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - ux * hd - uy * hd * 0.45, y2 - uy * hd + ux * hd * 0.45);
    ctx.lineTo(x2 - ux * hd + uy * hd * 0.45, y2 - uy * hd - ux * hd * 0.45);
    ctx.closePath(); ctx.fill();
    if (o.label) {
      const f = o.fs || 13, off = f * 1.05;
      ctx.font = 'italic 700 ' + f + 'px ' + (o.font || 'sans-serif'); ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText(o.label, x2 + ux * off, y2 + uy * off);
    }
    ctx.restore();
  }
  function knob(ctx, P, p, color, active, c) {
    ctx.save();
    ctx.beginPath(); ctx.arc(P.x(p[0]), P.y(p[1]), active ? 8 : 6.5, 0, 7);
    ctx.fillStyle = c.surface; ctx.fill(); ctx.strokeStyle = color; ctx.lineWidth = 2.5; ctx.stroke();
    ctx.restore();
  }
  function seg(ctx, P, a, b, color, width, dash, alpha) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = width; ctx.globalAlpha = alpha || 1;
    if (dash) ctx.setLineDash(dash);
    ctx.beginPath(); ctx.moveTo(P.x(a[0]), P.y(a[1])); ctx.lineTo(P.x(b[0]), P.y(b[1])); ctx.stroke();
    ctx.restore();
  }
  // Pointer dragging plus arrow keys for a focused canvas.
  //   o.hit(px, py, tol) -> handle index or -1;  o.move(i, px, py);  o.key(dx, dy);  o.next()
  function bindDrag(cv, o) {
    let st = null;
    const pos = e => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    cv.addEventListener('pointerdown', e => {
      if (e.button > 0 || (window.Ink && window.Ink.tool)) return;
      const p = pos(e), i = o.hit(p[0], p[1], e.pointerType === 'touch' ? 28 : 16);
      if (i < 0) return;
      st = { i };
      try { cv.setPointerCapture(e.pointerId); } catch (_) { /* ignore */ }
      cv.style.cursor = 'grabbing';
      e.preventDefault();
      o.move(i, p[0], p[1]);
    });
    cv.addEventListener('pointermove', e => { if (st) { const p = pos(e); o.move(st.i, p[0], p[1]); } });
    const end = () => { if (st) { st = null; cv.style.cursor = ''; if (o.end) o.end(); } };
    cv.addEventListener('pointerup', end);
    cv.addEventListener('pointercancel', end);
    cv.addEventListener('keydown', e => {
      const k = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
      if (k && o.key) { e.preventDefault(); e.stopPropagation(); o.key(k[0], k[1]); }
      else if ((e.key === 'Enter' || e.key === ' ') && o.next) { e.preventDefault(); e.stopPropagation(); o.next(); }
    });
  }
  const slider = (id, label, min, max, step, val) =>
    `<div class="ctl"><div class="r"><label for="${id}">${label}</label><output></output></div><input id="${id}" type="range" min="${min}" max="${max}" step="${step}" value="${val}"></div>`;
  const matInputs = (id, lab) => `<div class="c2-mat"><span>${lab} =</span>` +
    ['a', 'b', 'c', 'd'].map((k, i) => `<input id="${id}${k}" class="c2-k${i % 2 + 1}" type="number" step="0.1" min="-3" max="3" aria-label="Entry row ${i < 2 ? 1 : 2}, column ${i % 2 + 1}">`).join('') + '</div>';
  // the unit square with an "F" inside, pushed through the matrix A
  function drawSquare(ctx, P, A, c, fillAlpha) {
    const q = [[0, 0], [1, 0], [1, 1], [0, 1]].map(v => M.apply(A, v)), col = M.det(A) >= 0 ? c.maroon : c.blue;
    ctx.save();
    ctx.beginPath(); q.forEach((v, i) => (i ? ctx.lineTo(P.x(v[0]), P.y(v[1])) : ctx.moveTo(P.x(v[0]), P.y(v[1])))); ctx.closePath();
    ctx.fillStyle = col; ctx.globalAlpha = fillAlpha || 0.18; ctx.fill();
    ctx.globalAlpha = 0.9; ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.stroke();
    ctx.globalAlpha = 1; ctx.strokeStyle = c.ink; ctx.lineWidth = 2; ctx.lineJoin = 'round'; ctx.lineCap = 'round';
    [[[0.3, 0.15], [0.3, 0.85], [0.72, 0.85]], [[0.3, 0.52], [0.6, 0.52]]].forEach(line => {
      ctx.beginPath();
      line.forEach((v, i) => { const t = M.apply(A, v); i ? ctx.lineTo(P.x(t[0]), P.y(t[1])) : ctx.moveTo(P.x(t[0]), P.y(t[1])); });
      ctx.stroke();
    });
    ctx.restore();
  }

  /* =====================================================================
     c2vectors: two draggable vectors, their sum, dot product, angle, norms, projection
     ===================================================================== */
  W.c2vectors = function (el) {
    css();
    const id = 'c2v' + (++uid);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Two vectors')}</b><span class="stable"></span></div>
      <div class="bench-b">
        <div class="c2-cv"><canvas class="c2-drag" tabindex="0" aria-label="Two vectors a and b drawn from the origin. Drag a tip to move it. With the keyboard: arrow keys move the selected tip, Enter switches between a and b."></canvas></div>
        <div class="panel">
          <div class="metrics">
            <div><span>a · b</span><b class="m0">–</b></div><div><span>Angle</span><b class="m1">–</b></div><div><span>cos θ</span><b class="m2">–</b></div>
            <div><span>‖a‖</span><b class="m3">–</b></div><div><span>‖b‖</span><b class="m4">–</b></div><div><span>‖a + b‖</span><b class="m5">–</b></div>
          </div>
          <div class="liveeq" aria-live="polite"></div>
          <label class="chk"><input type="checkbox" id="${id}s" class="sum" checked> Show the sum a + b</label>
          <label class="chk"><input type="checkbox" id="${id}p" class="prj" checked> Show the projection of a onto b</label>
          <label class="chk"><input type="checkbox" id="${id}g" class="snap" checked> Snap tips to the half-grid</label>
          <div class="btns c2-btns"><button class="btn" data-p="perp">Make perpendicular</button><button class="btn" data-p="par">Make parallel</button><button class="btn" data-p="opp">Make opposite</button><button class="btn" data-p="reset">Reset</button></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), cv = $('canvas'), RX = 4.8;
    const S = { a: [3, 1], b: [1, 2], act: 0 };
    let P = plane(480, 320, RX);
    const snap = v => ($('.snap').checked ? Math.round(v * 2) / 2 : Math.round(v * 100) / 100);
    function draw() {
      const a = S.a, b = S.b, d = M.dot(a, b), th = M.angle(a, b), pr = M.proj(a, b), sum = M.add(a, b);
      const zero = Math.abs(d) < 1e-9;
      $('.m0').textContent = fmt(d); $('.m1').textContent = isNaN(th) ? '–' : fmt(deg(th), 1) + '°'; $('.m2').textContent = isNaN(th) ? '–' : fmt(Math.cos(th));
      $('.m3').textContent = fmt(M.norm(a)); $('.m4').textContent = fmt(M.norm(b)); $('.m5').textContent = fmt(M.norm(sum));
      const st = $('.stable');
      st.className = 'stable' + (zero ? ' ok' : '');
      st.textContent = isNaN(th) ? 'a zero vector has no direction' : zero ? 'a · b = 0: perpendicular' : d > 0 ? 'a · b > 0: less than 90° apart' : 'a · b < 0: more than 90° apart';
      $('.liveeq').innerHTML = `a · b = (${fmt(a[0])})(${fmt(b[0])}) + (${fmt(a[1])})(${fmt(b[1])}) = <b>${fmt(d)}</b><br>` +
        `a = ${vec(a)}: ‖a‖₂ = ${fmt(M.norm(a))}, ‖a‖₁ = ${fmt(M.norm1(a))}, ‖a‖∞ = ${fmt(M.normInf(a))}<br>` +
        `projection of a onto b = <b>${vec(pr)}</b>`;
      if (!cv.offsetParent) return;
      const c = C(), F = fitA(cv, 1.5), ctx = F.ctx, fs = fsOf(F.w);
      P = plane(F.w, F.h, RX);
      ctx.clearRect(0, 0, F.w, F.h);
      grid(ctx, P, F.w, F.h, c, fs);
      if ($('.sum').checked) {
        seg(ctx, P, a, sum, c.blue, 1.4, [5, 4], 0.7); seg(ctx, P, b, sum, c.maroon, 1.4, [5, 4], 0.7);
        arrow(ctx, P, [0, 0], sum, c.ink2, 2.2, { label: 'a + b', fs, font: c.font });
      }
      if ($('.prj').checked && M.norm(b) > 0) {
        seg(ctx, P, a, pr, c.good, 1.5, [4, 4]);
        seg(ctx, P, [0, 0], pr, c.good, 6, null, 0.55);
      }
      if (!isNaN(th) && th > 0.02) {
        const ta = Math.atan2(a[1], a[0]); let df = Math.atan2(b[1], b[0]) - ta;
        while (df > Math.PI) df -= 2 * Math.PI; while (df <= -Math.PI) df += 2 * Math.PI;
        const r = Math.min(0.8, 0.45 * Math.min(M.norm(a), M.norm(b)));
        ctx.save(); ctx.strokeStyle = c.ink; ctx.lineWidth = 1.4; ctx.beginPath();
        for (let k = 0; k <= 24; k++) { const t = ta + df * k / 24, X = P.x(r * Math.cos(t)), Y = P.y(r * Math.sin(t)); k ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
        ctx.stroke();
        const tm = ta + df / 2;
        ctx.fillStyle = c.ink; ctx.font = 'italic ' + fs + 'px ' + c.font; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.fillText('θ', P.x((r + 0.3) * Math.cos(tm)), P.y((r + 0.3) * Math.sin(tm)));
        ctx.restore();
      }
      arrow(ctx, P, [0, 0], a, c.maroon, 3, { label: 'a', fs: fs * 1.15, font: c.font });
      arrow(ctx, P, [0, 0], b, c.blue, 3, { label: 'b', fs: fs * 1.15, font: c.font });
      knob(ctx, P, a, c.maroon, S.act === 0, c); knob(ctx, P, b, c.blue, S.act === 1, c);
    }
    const clampV = v => [Math.max(-RX + 0.3, Math.min(RX - 0.3, v[0])), Math.max(-P.ry + 0.2, Math.min(P.ry - 0.2, v[1]))];
    const setV = (i, v) => { v = clampV(v); S[i ? 'b' : 'a'] = [snap(v[0]), snap(v[1])]; S.act = i; draw(); };
    bindDrag(cv, {
      hit(px, py, tol) {
        const da = Math.hypot(px - P.x(S.a[0]), py - P.y(S.a[1])), db = Math.hypot(px - P.x(S.b[0]), py - P.y(S.b[1]));
        const i = da <= db ? 0 : 1;
        return Math.min(da, db) <= tol * 1.6 ? i : -1;
      },
      move(i, px, py) { setV(i, P.inv(px, py)); },
      key(dx, dy) { const v = S.act ? S.b : S.a; setV(S.act, [v[0] + dx * 0.5, v[1] + dy * 0.5]); },
      next() { S.act = 1 - S.act; draw(); }
    });
    el.querySelectorAll('input[type=checkbox]').forEach(i => i.addEventListener('input', draw));
    el.querySelectorAll('[data-p]').forEach(bt => (bt.onclick = () => {
      const k = bt.dataset.p, na = M.norm(S.a), nb = M.norm(S.b) || 2;
      const r2 = v => [Math.round(v[0] * 100) / 100, Math.round(v[1] * 100) / 100];
      if (k === 'reset') { S.a = [3, 1]; S.b = [1, 2]; }
      else if (na > 0) {
        const u = [S.a[0] / na, S.a[1] / na];
        S.b = r2(k === 'perp' ? [-u[1] * nb, u[0] * nb] : k === 'par' ? [u[0] * nb, u[1] * nb] : [-u[0] * nb, -u[1] * nb]);
      }
      draw();
    }));
    draw();
    return { redraw: draw, onSlide: draw };
  };

  /* =====================================================================
     c2matrix: a 2x2 matrix as a transformation of the plane
     ===================================================================== */
  W.c2matrix = function (el) {
    css();
    const id = 'c2m' + (++uid);
    const PRE = {
      example: [2, 1, 0, 3], identity: [1, 0, 0, 1], rotation: M.rot(Math.PI / 6), shear: [1, 1, 0, 1],
      scale: [2, 0, 0, 1.5], reflection: [0, 1, 1, 0], projection: [0.5, 0.5, 0.5, 0.5]
    };
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'A matrix moves the plane')}</b><span class="stable"></span></div>
      <div class="bench-b">
        <div class="c2-cv"><canvas class="c2-drag" tabindex="0" aria-label="The plane after applying the matrix A. The two arrows are the images of the basis vectors, the columns of A. Drag an arrow tip to change A. With the keyboard: arrow keys move the selected tip, Enter switches tips."></canvas></div>
        <div class="panel">
          ${matInputs(id, 'A')}
          <div class="c2-key"><span><i style="background:var(--maroon-ink)"></i>column 1 = A e₁</span><span><i style="background:var(--ink-blue)"></i>column 2 = A e₂</span></div>
          <div class="btns c2-btns">
            <button class="btn" data-p="example">A (running example)</button><button class="btn" data-p="identity">Identity</button><button class="btn" data-p="rotation">Rotation</button><button class="btn" data-p="shear">Shear</button>
            <button class="btn" data-p="scale">Scale</button><button class="btn" data-p="reflection">Reflection</button><button class="btn" data-p="projection">Projection</button>
          </div>
          <div class="btns"><button class="btn primary" data-a="replay">Replay from the identity</button></div>
          <div class="metrics"><div><span>det A</span><b class="m0">–</b></div><div><span>Area ×</span><b class="m1">–</b></div><div><span>Orientation</span><b class="m2">–</b></div></div>
          <div class="liveeq" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), cv = $('canvas'), RX = 4.8;
    const inp = ['a', 'b', 'c', 'd'].map(k => $('#' + id + k));
    const S = { A: [2, 1, 0, 3], cur: [2, 1, 0, 3], act: 0 };   // the running example of 2.1
    let P = plane(480, 320, RX), raf = 0;
    const sync = () => inp.forEach((e, i) => { e.value = String(Math.round(S.A[i] * 100) / 100); });
    function draw() {
      const A = S.cur, d = M.det(A), sing = Math.abs(d) < 1e-9, Ai = M.inv(A);
      $('.m0').textContent = fmt(d); $('.m1').textContent = fmt(Math.abs(d)); $('.m2').textContent = sing ? 'lost' : d > 0 ? 'kept' : 'flipped';
      const st = $('.stable');
      st.className = 'stable ' + (sing ? 'bad' : 'ok');
      st.textContent = sing ? 'singular: det A = 0, no inverse' : 'invertible: det A ≠ 0';
      $('.liveeq').innerHTML = sing || !Ai
        ? 'The plane is squashed onto a line (or a point). Different inputs land on the same output, so the map cannot be undone.'
        : `A⁻¹ = [ ${fmt(Ai[0])}  ${fmt(Ai[1])} ; ${fmt(Ai[2])}  ${fmt(Ai[3])} ]<br>A sends (1, 2) to <b>${vec(M.apply(A, [1, 2]))}</b>`;
      if (!cv.offsetParent) return;
      const c = C(), F = fitA(cv, 1.5), ctx = F.ctx, fs = fsOf(F.w);
      P = plane(F.w, F.h, RX);
      ctx.clearRect(0, 0, F.w, F.h);
      grid(ctx, P, F.w, F.h, c, fs, true);
      ctx.save(); ctx.strokeStyle = c.ink2; ctx.lineWidth = 1; ctx.globalAlpha = 0.5; ctx.beginPath();
      for (let k = -9; k <= 9; k++) {
        let p = M.apply(A, [k, -10]), q = M.apply(A, [k, 10]);
        ctx.moveTo(P.x(p[0]), P.y(p[1])); ctx.lineTo(P.x(q[0]), P.y(q[1]));
        p = M.apply(A, [-10, k]); q = M.apply(A, [10, k]);
        ctx.moveTo(P.x(p[0]), P.y(p[1])); ctx.lineTo(P.x(q[0]), P.y(q[1]));
      }
      ctx.stroke(); ctx.restore();
      ctx.save(); ctx.strokeStyle = c.ink2; ctx.lineWidth = 1.2; ctx.setLineDash([4, 4]);
      ctx.strokeRect(P.x(0), P.y(1), P.s, P.s); ctx.restore();
      drawSquare(ctx, P, A, c);
      const e1 = [A[0], A[2]], e2 = [A[1], A[3]];
      arrow(ctx, P, [0, 0], e1, c.maroon, 3, { label: 'A e₁', fs, font: c.font });
      arrow(ctx, P, [0, 0], e2, c.blue, 3, { label: 'A e₂', fs, font: c.font });
      knob(ctx, P, e1, c.maroon, S.act === 0, c); knob(ctx, P, e2, c.blue, S.act === 1, c);
    }
    function go(B, from) {
      cancelAnimationFrame(raf);
      S.A = B.slice(); sync();
      if (!motion() || !cv.offsetParent) { S.cur = B.slice(); return draw(); }
      const A0 = (from || S.cur).slice(), t0 = performance.now();
      const tick = now => {
        const t = Math.min(1, (now - t0) / 700), e = t * t * (3 - 2 * t);
        S.cur = M.lerp4(A0, B, e);
        if (t < 1 && cv.offsetParent) { draw(); raf = requestAnimationFrame(tick); } else { S.cur = B.slice(); draw(); }
      };
      raf = requestAnimationFrame(tick);
    }
    const setCol = (i, v) => {
      cancelAnimationFrame(raf);
      const r = x => Math.round(Math.max(-3, Math.min(3, x)) * 10) / 10;
      S.A[i] = r(v[0]); S.A[i + 2] = r(v[1]); S.cur = S.A.slice(); S.act = i; sync(); draw();
    };
    bindDrag(cv, {
      hit(px, py, tol) {
        const A = S.A, d0 = Math.hypot(px - P.x(A[0]), py - P.y(A[2])), d1 = Math.hypot(px - P.x(A[1]), py - P.y(A[3]));
        return Math.min(d0, d1) <= tol * 1.6 ? (d0 <= d1 ? 0 : 1) : -1;
      },
      move(i, px, py) { setCol(i, P.inv(px, py)); },
      key(dx, dy) { const i = S.act; setCol(i, [S.A[i] + dx * 0.1, S.A[i + 2] + dy * 0.1]); },
      next() { S.act = 1 - S.act; draw(); }
    });
    inp.forEach((e, i) => e.addEventListener('input', () => {
      const v = parseFloat(e.value);
      if (!isFinite(v)) return;
      cancelAnimationFrame(raf);
      S.A[i] = Math.max(-3, Math.min(3, v)); S.cur = S.A.slice(); draw();
    }));
    el.querySelectorAll('[data-p]').forEach(bt => (bt.onclick = () => go(PRE[bt.dataset.p])));
    $('[data-a=replay]').onclick = () => go(S.A.slice(), [1, 0, 0, 1]);
    sync(); draw();
    return { redraw: draw, onSlide: draw, play() { go(S.A.slice(), [1, 0, 0, 1]); }, destroy() { cancelAnimationFrame(raf); } };
  };

  /* =====================================================================
     c2eigen: which directions does a matrix only stretch?  Plus the SVD as rotate, stretch, rotate.
     data-mode="svd" starts in the SVD view.
     ===================================================================== */
  W.c2eigen = function (el) {
    css();
    const id = 'c2e' + (++uid);
    const PRE = { sym: [2, 1, 1, 2], diag: [2, 0, 0, 0.5], nonsym: [2, 1, 0, 1], shear: [1, 1, 0, 1], rot: [0.6, -0.8, 0.8, 0.6], proj: [0.5, 0.5, 0.5, 0.5] };
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Eigenvectors and the SVD')}</b><span class="stable"></span></div>
      <div class="bench-b">
        <div class="c2-cv"><canvas class="c2-drag" tabindex="0" aria-label="A probe vector x on the unit circle and its image A x. Drag the probe around the circle, or use the arrow keys. When x and A x lie on one line, x is an eigenvector."></canvas></div>
        <div class="panel">
          ${matInputs(id, 'A')}
          <div class="btns c2-btns">
            <button class="btn" data-p="sym">Symmetric</button><button class="btn" data-p="diag">Diagonal</button><button class="btn" data-p="nonsym">Not symmetric</button>
            <button class="btn" data-p="shear">Shear</button><button class="btn" data-p="rot">Rotation</button><button class="btn" data-p="proj">Projection</button>
          </div>
          <div class="c2-seg" role="group" aria-label="View"><button data-m="eig">Eigenvectors</button><button data-m="svd">SVD: rotate, stretch, rotate</button></div>
          <div class="eigc">${slider(id + 't', 'Probe direction', 0, 360, 1, 20)}</div>
          <div class="svdc" hidden>${slider(id + 's', 'Step (0 start, 1 Vᵀ, 2 Σ, 3 U)', 0, 3, 0.01, 3)}</div>
          <div class="btns"><button class="btn primary" data-a="play">Spin the probe</button></div>
          <div class="metrics"><div><span class="l0">λ₁</span><b class="m0">–</b></div><div><span class="l1">λ₂</span><b class="m1">–</b></div><div><span class="l2">Turn</span><b class="m2">–</b></div></div>
          <div class="liveeq" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), cv = $('canvas'), RX = 4.8;
    const inp = ['a', 'b', 'c', 'd'].map(k => $('#' + id + k));
    const sPhi = $('#' + id + 't'), sT = $('#' + id + 's');
    const S = { A: PRE.sym.slice(), mode: el.dataset.mode === 'svd' ? 'svd' : 'eig', phi: 20, t: 3, run: false };
    let P = plane(480, 320, RX), raf = 0, last = 0;
    const sync = () => inp.forEach((e, i) => { e.value = String(Math.round(S.A[i] * 100) / 100); });
    const setTiles = (labels, vals) => { labels.forEach((t, i) => { $('.l' + i).textContent = t; $('.m' + i).textContent = vals[i]; }); };
    function draw() {
      const A = S.A, E = M.eig(A), sv = M.svd(A), st = $('.stable'), eigMode = S.mode === 'eig';
      el.querySelectorAll('.c2-seg button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.m === S.mode)));
      $('.eigc').hidden = !eigMode; $('.svdc').hidden = eigMode;
      sPhi.value = String(Math.round(S.phi)); sT.value = String(S.t);
      $('.eigc output').textContent = Math.round(S.phi) + '°'; $('.svdc output').textContent = fmt(S.t, 2);
      $('[data-a=play]').textContent = eigMode ? (S.run ? 'Stop' : 'Spin the probe') : (S.run ? 'Pause' : 'Play the three steps');
      const ph = S.phi * Math.PI / 180, x = [Math.cos(ph), Math.sin(ph)], y = M.apply(A, x), ny = M.norm(y);
      const turn = ny > 1e-9 ? deg(Math.atan2(x[0] * y[1] - x[1] * y[0], M.dot(x, y))) : 0;
      const aligned = ny <= 1e-9 || Math.abs(turn) < 1.5 || Math.abs(Math.abs(turn) - 180) < 1.5;
      const symm = Math.abs(A[1] - A[2]) < 1e-9;
      if (eigMode) {
        setTiles(['λ₁', 'λ₂', 'Turn'], [E.real ? fmt(E.vals[0]) : 'complex', E.real ? fmt(E.vals[1]) : 'complex', fmt(turn, 1) + '°']);
        st.className = 'stable ' + (!E.real ? 'bad' : aligned ? 'ok' : '');
        st.textContent = !E.real ? 'no real eigenvectors: every direction is turned' : aligned ? 'x is an eigenvector: A x = λ x' : 'A x points away from x';
        let note;
        if (!E.real) note = `Eigenvalues ${fmt(E.re)} ± ${fmt(E.im)}i: a rotation is hiding in A.`;
        else if (E.all) note = 'A is a multiple of the identity: every direction is an eigenvector.';
        else if (E.defective) note = 'One repeated eigenvalue and only one eigen-direction.';
        else { const d = M.dot(E.vecs[0], E.vecs[1]); note = symm ? `A is symmetric: v₁ · v₂ = ${fmt(d)}, the eigenvectors are perpendicular.` : `A is not symmetric: v₁ · v₂ = ${fmt(d)}.`; }
        $('.liveeq').innerHTML = `x = ${vec(x)}<br>A x = ${vec(y)}` + (aligned ? ` = <b>${fmt(M.dot(x, y))}</b> · x` : `: stretched ×${fmt(ny)}, turned ${fmt(Math.abs(turn), 1)}°`) + '<br>' + note;
      } else {
        setTiles(['σ₁', 'σ₂', '|det A|'], [fmt(sv.s[0]), fmt(sv.s[1]), fmt(Math.abs(M.det(A)))]);
        st.className = 'stable ok';
        st.textContent = 'A = U Σ Vᵀ' + (sv.flip ? ' · includes a flip (det A < 0)' : '');
        const k = S.t < 1 ? 0 : S.t < 2 ? 1 : 2;
        $('.liveeq').innerHTML = [
          `Step 1 · <b>Vᵀ</b> rotates by ${fmt(-deg(sv.beta), 1)}°: v₁ and v₂ turn onto the axes.`,
          `Step 2 · <b>Σ</b> stretches the axes by σ₁ = ${fmt(sv.s[0])} and σ₂ = ${fmt(sv.s[1])}` + (sv.flip ? ', and flips the second one.' : '.'),
          `Step 3 · <b>U</b> rotates by ${fmt(deg(sv.alpha), 1)}°. The result is A.`
        ][k] + (S.t >= 3 ? '<br>The circle has become an ellipse with semi-axes σ₁ and σ₂.' : '');
      }
      if (!cv.offsetParent) return;
      const c = C(), F = fitA(cv, 1.5), ctx = F.ctx, fs = fsOf(F.w);
      P = plane(F.w, F.h, RX);
      ctx.clearRect(0, 0, F.w, F.h);
      grid(ctx, P, F.w, F.h, c, fs, true);
      const loop = (T, color, width, dash) => {
        ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = width; if (dash) ctx.setLineDash(dash);
        ctx.beginPath();
        for (let k = 0; k <= 96; k++) { const a = k / 96 * 2 * Math.PI, p = M.apply(T, [Math.cos(a), Math.sin(a)]); k ? ctx.lineTo(P.x(p[0]), P.y(p[1])) : ctx.moveTo(P.x(p[0]), P.y(p[1])); }
        ctx.stroke(); ctx.restore();
      };
      loop([1, 0, 0, 1], c.ink2, 1.2, [4, 4]);
      if (eigMode) {
        loop(A, c.ink2, 1.6);
        if (E.real && !E.all) E.vecs.forEach((v, i) => {
          seg(ctx, P, [-7 * v[0], -7 * v[1]], [7 * v[0], 7 * v[1]], c.good, 2, null, 0.85);
          const r = Math.min(4.2, (P.ry - 0.35) / Math.max(1e-6, Math.abs(v[1])), (RX - 0.9) / Math.max(1e-6, Math.abs(v[0])));
          ctx.save(); ctx.fillStyle = c.good; ctx.font = '700 ' + fs + 'px ' + c.font; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
          ctx.fillText('λ = ' + fmt(E.vals[E.defective ? 0 : i]), P.x(-r * v[0]) + (Math.abs(v[1]) > 0.9 ? fs * 2.6 : 0), P.y(-r * v[1]) - (Math.abs(v[1]) > 0.9 ? 0 : fs * 0.9));
          ctx.restore();
        });
        arrow(ctx, P, [0, 0], y, c.maroon, 3, { label: 'A x', fs, font: c.font });
        arrow(ctx, P, [0, 0], x, c.blue, 3, { label: 'x', fs, font: c.font });
        knob(ctx, P, x, c.blue, true, c);
      } else {
        const T = M.svdStage(sv, S.t);
        drawSquare(ctx, P, T, c, 0.1);
        loop(T, c.ink, 2);
        arrow(ctx, P, [0, 0], sv.V[0], c.maroon, 1.6, { dash: [4, 3], alpha: 0.6, label: 'v₁', fs: fs * 0.95, font: c.font });
        arrow(ctx, P, [0, 0], sv.V[1], c.blue, 1.6, { dash: [4, 3], alpha: 0.6, label: 'v₂', fs: fs * 0.95, font: c.font });
        const done = S.t >= 3;
        arrow(ctx, P, [0, 0], M.apply(T, sv.V[0]), c.maroon, 3, done ? { label: 'σ₁u₁', fs, font: c.font } : null);
        arrow(ctx, P, [0, 0], M.apply(T, sv.V[1]), c.blue, 3, done ? { label: 'σ₂u₂', fs, font: c.font } : null);
      }
    }
    function stop() { cancelAnimationFrame(raf); raf = 0; if (S.run) { S.run = false; draw(); } }
    function frame(now) {
      raf = 0;
      if (!cv.offsetParent) return stop();
      const dt = Math.min(0.05, (now - last) / 1000); last = now;
      if (S.mode === 'eig') S.phi = (S.phi + 40 * dt) % 360;
      else { S.t = Math.min(3, S.t + dt * 0.7); if (S.t >= 3) return stop(); }
      draw(); raf = requestAnimationFrame(frame);
    }
    function play() {
      if (S.run) return stop();
      if (!motion()) { if (S.mode === 'svd') S.t = 3; else S.phi = (S.phi + 15) % 360; return draw(); }
      if (S.mode === 'svd' && S.t >= 3) S.t = 0;
      S.run = true; last = performance.now(); draw(); raf = requestAnimationFrame(frame);
    }
    const setPhi = d => { S.phi = ((d % 360) + 360) % 360; };
    bindDrag(cv, {
      hit() { return S.mode === 'eig' ? 0 : -1; },
      move(i, px, py) {
        stop();
        const p = P.inv(px, py);
        if (M.norm(p) < 0.05) return;
        let d = deg(Math.atan2(p[1], p[0]));
        const E = M.eig(S.A);
        if (E.real && !E.all) E.vecs.forEach(v => [0, 180].forEach(o => {
          const t = deg(Math.atan2(v[1], v[0])) + o; const df = ((d - t) % 360 + 540) % 360 - 180;
          if (Math.abs(df) < 3) d = t;
        }));
        setPhi(d); draw();
      },
      key(dx, dy) { if (S.mode === 'eig') { stop(); setPhi(S.phi + dx + dy * 5); } else { stop(); S.t = Math.max(0, Math.min(3, S.t + (dx + dy) * 0.05)); } draw(); }
    });
    sPhi.addEventListener('input', () => { stop(); S.phi = +sPhi.value; draw(); });
    sT.addEventListener('input', () => { stop(); S.t = +sT.value; draw(); });
    inp.forEach((e, i) => e.addEventListener('input', () => { const v = parseFloat(e.value); if (!isFinite(v)) return; S.A[i] = Math.max(-3, Math.min(3, v)); draw(); }));
    el.querySelectorAll('[data-p]').forEach(bt => (bt.onclick = () => { S.A = PRE[bt.dataset.p].slice(); sync(); draw(); }));
    el.querySelectorAll('[data-m]').forEach(bt => (bt.onclick = () => { stop(); S.mode = bt.dataset.m; draw(); }));
    $('[data-a=play]').onclick = play;
    sync(); draw();
    return { redraw: draw, onSlide: draw, play() { if (!S.run && S.mode === 'eig') play(); }, destroy() { cancelAnimationFrame(raf); raf = 0; S.run = false; } };
  };

  /* =====================================================================
     c2deriv: slope of a curve (tangent vs. secant), and the gradient of a surface.
     data-mode="2d" starts in the gradient view.
     ===================================================================== */
  W.c2deriv = function (el) {
    css();
    const id = 'c2d' + (++uid);
    const opt = o => Object.keys(o).map(k => `<option value="${k}">${esc(o[k].label)}</option>`).join('');
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Slope and gradient')}</b><span class="stable"></span></div>
      <div class="bench-b">
        <div class="c2-cv"><canvas class="c2-drag" tabindex="0" aria-label="Graph with a draggable point. Drag the point or use the arrow keys."></canvas></div>
        <div class="panel">
          <div class="c2-seg" role="group" aria-label="View"><button data-m="1d">One variable: slope</button><button data-m="2d">Two variables: gradient</button></div>
          <div class="c2-stack d1">
            <select class="c2-sel" id="${id}f" aria-label="Function of one variable">${opt(M.FN1)}</select>
            ${slider(id + 'x', 'Point x', -3, 3, 0.01, 1)}
            ${slider(id + 'h', 'Step h', -3, 0.3, 0.05, 0)}
            <label class="chk"><input type="checkbox" id="${id}c" class="cen"> Central difference: use x − h and x + h</label>
            <div class="btns"><button class="btn primary" data-a="shrink">Shrink h</button></div>
          </div>
          <div class="c2-stack d2" hidden>
            <select class="c2-sel" id="${id}g" aria-label="Function of two variables">${opt(M.FN2)}</select>
            ${slider(id + 'u', 'Direction u', 0, 360, 1, 0)}
            <div class="btns c2-btns"><button class="btn" data-a="along">Point u along ∇f</button><button class="btn" data-a="level">Point u along the level set</button></div>
          </div>
          <div class="metrics"><div><span class="l0"></span><b class="m0">–</b></div><div><span class="l1"></span><b class="m1">–</b></div><div><span class="l2"></span><b class="m2">–</b></div></div>
          <div class="liveeq" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), cv = $('canvas'), RX = 4.8;
    const selF = $('#' + id + 'f'), selG = $('#' + id + 'g'), sX = $('#' + id + 'x'), sH = $('#' + id + 'h'), sU = $('#' + id + 'u');
    const S = { mode: el.dataset.mode === '2d' ? '2d' : '1d', f: 'quad', x: 1, lh: 0, g: 'bowl', p: M.FN2.bowl.p0.slice(), u: 0 };
    let P = plane(480, 320, RX), map1 = null, raf = 0, last = 0;
    const levelsCache = {};
    const small = v => (!isFinite(v) ? '–' : Math.abs(v) >= 0.001 || v === 0 ? fmt(v, 3) : v.toExponential(1).replace('-', '−'));
    const setTiles = (labels, vals) => { labels.forEach((t, i) => { $('.l' + i).textContent = t; $('.m' + i).textContent = vals[i]; }); };
    function contours(key) {
      if (levelsCache[key]) return levelsCache[key];
      const f = M.FN2[key].f, ry = RX / 1.5; let lo = Infinity, hi = -Infinity;
      for (let j = 0; j <= 24; j++) for (let i = 0; i <= 36; i++) { const v = f(-RX + i * 2 * RX / 36, -ry + j * 2 * ry / 24); lo = Math.min(lo, v); hi = Math.max(hi, v); }
      const out = [], n = 13;
      for (let k = 0; k < n; k++) { const level = lo + (hi - lo) * (k + 0.5) / n; out.push({ k: k / (n - 1), segs: M.contourSegs(f, -RX, RX, -ry - 0.2, ry + 0.2, 60, 42, level) }); }
      return (levelsCache[key] = out);
    }
    function draw1(c, F, ctx, fs) {
      const fn = M.FN1[S.f], v = fn.view, w = F.w, H = F.h, h = Math.pow(10, S.lh), cen = $('.cen').checked;
      const mx = x => (x - v[0]) / (v[1] - v[0]) * w, my = y => H - (y - v[2]) / (v[3] - v[2]) * H;
      map1 = { inv: px => v[0] + px / w * (v[1] - v[0]) };
      ctx.save(); ctx.strokeStyle = c.rule; ctx.lineWidth = 1; ctx.beginPath();
      for (let i = Math.ceil(v[0]); i <= v[1]; i++) { ctx.moveTo(mx(i), 0); ctx.lineTo(mx(i), H); }
      for (let j = Math.ceil(v[2]); j <= v[3]; j++) { ctx.moveTo(0, my(j)); ctx.lineTo(w, my(j)); }
      ctx.stroke();
      ctx.strokeStyle = c.gray; ctx.lineWidth = 1.3; ctx.beginPath(); ctx.moveTo(0, my(0)); ctx.lineTo(w, my(0)); ctx.moveTo(mx(0), 0); ctx.lineTo(mx(0), H); ctx.stroke();
      ctx.fillStyle = c.ink2; ctx.font = (fs * 0.85) + 'px ' + c.font; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      for (let i = Math.ceil(v[0]); i <= v[1]; i++) if (i) ctx.fillText(String(i).replace('-', '−'), mx(i), my(0) + 3);
      ctx.restore();
      const line = (xa, ya, m, color, width, dash) => {
        ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = width; if (dash) ctx.setLineDash(dash);
        ctx.beginPath(); ctx.moveTo(mx(v[0]), my(ya + m * (v[0] - xa))); ctx.lineTo(mx(v[1]), my(ya + m * (v[1] - xa))); ctx.stroke(); ctx.restore();
      };
      ctx.save(); ctx.strokeStyle = c.ink; ctx.lineWidth = 2.6; ctx.lineJoin = 'round'; ctx.beginPath();
      for (let k = 0; k <= 300; k++) { const x = v[0] + (v[1] - v[0]) * k / 300; k ? ctx.lineTo(mx(x), my(fn.f(x))) : ctx.moveTo(mx(x), my(fn.f(x))); }
      ctx.stroke(); ctx.restore();
      const x = S.x, fx = fn.f(x), d = fn.df(x), xa = cen ? x - h : x, xb = x + h, fa = fn.f(xa), fb = fn.f(xb), sec = (fb - fa) / (xb - xa);
      if (isFinite(d)) line(x, fx, d, c.blue, 2.2, [7, 5]);
      line(xa, fa, sec, c.maroon, 2.2);
      ctx.save(); ctx.strokeStyle = c.maroon; ctx.lineWidth = 1.2; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(mx(xa), my(fa)); ctx.lineTo(mx(xb), my(fa)); ctx.lineTo(mx(xb), my(fb)); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = c.maroon; [[xa, fa], [xb, fb]].forEach(q => { ctx.beginPath(); ctx.arc(mx(q[0]), my(q[1]), 4, 0, 7); ctx.fill(); });
      ctx.restore();
      ctx.save(); ctx.beginPath(); ctx.arc(mx(x), my(fx), 7, 0, 7); ctx.fillStyle = c.surface; ctx.fill(); ctx.strokeStyle = c.blue; ctx.lineWidth = 2.5; ctx.stroke(); ctx.restore();
      ctx.save(); ctx.font = '700 ' + fs + 'px ' + c.font; ctx.textBaseline = 'top'; ctx.textAlign = 'left';
      ctx.fillStyle = c.blue; ctx.fillText('- - tangent (exact slope)', 8, 6); ctx.fillStyle = c.maroon; ctx.fillText('— secant (step h)', 8, 6 + fs * 1.4);
      ctx.restore();
    }
    function draw2(c, F, ctx, fs) {
      const fn = M.FN2[S.g], p = S.p, g = fn.g(p[0], p[1]), gn = M.norm(g), ua = S.u * Math.PI / 180, u = [Math.cos(ua), Math.sin(ua)];
      P = plane(F.w, F.h, RX);
      grid(ctx, P, F.w, F.h, c, fs, true);
      contours(S.g).forEach(L => {
        ctx.save(); ctx.strokeStyle = c.ink2; ctx.lineWidth = 1 + 0.6 * L.k; ctx.globalAlpha = 0.25 + 0.6 * L.k; ctx.beginPath();
        L.segs.forEach(s => { ctx.moveTo(P.x(s[0]), P.y(s[1])); ctx.lineTo(P.x(s[2]), P.y(s[3])); });
        ctx.stroke(); ctx.restore();
      });
      ctx.save(); ctx.strokeStyle = c.blue; ctx.lineWidth = 2.4; ctx.beginPath();
      M.contourSegs(fn.f, -RX, RX, -P.ry - 0.2, P.ry + 0.2, 96, 64, fn.f(p[0], p[1])).forEach(s => { ctx.moveTo(P.x(s[0]), P.y(s[1])); ctx.lineTo(P.x(s[2]), P.y(s[3])); });
      ctx.stroke(); ctx.restore();
      if (gn > 1e-9) {
        const len = Math.min(2.4, 0.3 + gn * 0.45), gu = [g[0] / gn, g[1] / gn], t = [-gu[1], gu[0]];
        seg(ctx, P, [p[0] - 1.3 * t[0], p[1] - 1.3 * t[1]], [p[0] + 1.3 * t[0], p[1] + 1.3 * t[1]], c.blue, 1.6, [5, 4]);
        const k = 0.22; ctx.save(); ctx.strokeStyle = c.ink2; ctx.lineWidth = 1.2; ctx.beginPath();
        ctx.moveTo(P.x(p[0] + k * gu[0]), P.y(p[1] + k * gu[1])); ctx.lineTo(P.x(p[0] + k * gu[0] + k * t[0]), P.y(p[1] + k * gu[1] + k * t[1])); ctx.lineTo(P.x(p[0] + k * t[0]), P.y(p[1] + k * t[1])); ctx.stroke(); ctx.restore();
        arrow(ctx, P, p, [p[0] + len * gu[0], p[1] + len * gu[1]], c.maroon, 3.2, { label: '∇f', fs: fs * 1.1, font: c.font });
      }
      arrow(ctx, P, p, [p[0] + 1.25 * u[0], p[1] + 1.25 * u[1]], c.ink, 2.2, { label: 'u', fs: fs * 1.1, font: c.font });
      knob(ctx, P, p, c.maroon, true, c);
      ctx.save(); ctx.font = '700 ' + fs + 'px ' + c.font; ctx.textBaseline = 'top'; ctx.textAlign = 'left'; ctx.fillStyle = c.blue;
      ctx.fillText('— level set through the point', 8, 6); ctx.fillStyle = c.ink2; ctx.fillText('darker contours = higher f', 8, 6 + fs * 1.4);
      ctx.restore();
    }
    function draw() {
      const one = S.mode === '1d', st = $('.stable');
      el.querySelectorAll('.c2-seg button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.m === S.mode)));
      $('.d1').hidden = !one; $('.d2').hidden = one;
      if (one) {
        const fn = M.FN1[S.f], h = Math.pow(10, S.lh), cen = $('.cen').checked;
        sX.min = String(fn.view[0] + 0.2); sX.max = String(fn.view[1] - 0.2); sX.value = String(S.x); sH.value = String(S.lh);
        const d = fn.df(S.x), sec = cen ? M.central(fn.f, S.x, h) : M.forward(fn.f, S.x, h), xa = cen ? S.x - h : S.x;
        $('.d1 .ctl output').textContent = fmt(S.x, 2); el.querySelectorAll('.d1 .ctl output')[1].textContent = h >= 0.1 ? fmt(h, 2) : h.toPrecision(2);
        setTiles(['Slope f′(x)', 'Secant slope', 'Error'], [isFinite(d) ? fmt(d, 4) : 'none', fmt(sec, 4), isFinite(d) ? small(Math.abs(sec - d)) : '–']);
        st.className = 'stable' + (isFinite(d) ? '' : ' bad');
        st.textContent = !isFinite(d) ? 'kink: no single slope here' : cen ? 'central difference: error shrinks like h²' : 'forward difference: error shrinks like h';
        $('.liveeq').innerHTML = (cen ? '(f(x + h) − f(x − h)) / 2h' : '(f(x + h) − f(x)) / h') +
          `<br>= (${fmt(fn.f(S.x + h), 4)} − ${fmt(fn.f(xa), 4)}) / ${cen ? fmt(2 * h, 4) : fmt(h, 4)} = <b>${fmt(sec, 4)}</b>`;
        $('[data-a=shrink]').textContent = raf ? 'Stop' : 'Shrink h';
      } else {
        const fn = M.FN2[S.g], p = S.p, g = fn.g(p[0], p[1]), gn = M.norm(g), ua = S.u * Math.PI / 180, u = [Math.cos(ua), Math.sin(ua)], du = M.dot(g, u);
        const th = gn > 1e-9 ? deg(Math.acos(Math.max(-1, Math.min(1, du / gn)))) : NaN;
        sU.value = String(Math.round(S.u)); $('.d2 .ctl output').textContent = Math.round(S.u) + '°';
        setTiles(['f(x, y)', '‖∇f‖', 'Slope along u'], [fmt(fn.f(p[0], p[1])), fmt(gn), fmt(du)]);
        st.className = 'stable' + (th < 2 ? ' ok' : '');
        st.textContent = isNaN(th) ? 'flat point: ∇f = 0' : th < 2 ? 'u along ∇f: steepest ascent' : Math.abs(th - 90) < 2 ? 'u along the level set: slope 0' : th > 178 ? 'u along −∇f: steepest descent' : 'slope along u = ∇f · u';
        $('.liveeq').innerHTML = `∇f = ${vec(g)} at ${vec(p)}<br>` + (isNaN(th) ? 'Every direction has slope 0 here.' : `u is ${fmt(th, 0)}° from ∇f: slope = ‖∇f‖ cos θ = <b>${fmt(du)}</b>`);
      }
      if (!cv.offsetParent) return;
      const c = C(), F = fitA(cv, 1.5), fs = fsOf(F.w);
      F.ctx.clearRect(0, 0, F.w, F.h);
      (one ? draw1 : draw2)(c, F, F.ctx, fs);
    }
    function stop() { cancelAnimationFrame(raf); raf = 0; }
    function frame(now) {
      raf = 0;
      if (!cv.offsetParent || S.mode !== '1d') return draw();
      const dt = Math.min(0.05, (now - last) / 1000); last = now;
      S.lh = Math.max(-3, S.lh - dt * 0.9);
      if (S.lh > -3) raf = requestAnimationFrame(frame);
      draw();
    }
    function shrink() {
      if (raf) { stop(); return draw(); }
      if (S.mode !== '1d') return;
      if (!motion()) { S.lh = -3; return draw(); }
      if (S.lh < -2.5) S.lh = 0.3;
      last = performance.now(); raf = requestAnimationFrame(frame); draw();
    }
    const setX = x => { const v = M.FN1[S.f].view; S.x = Math.round(Math.max(v[0] + 0.2, Math.min(v[1] - 0.2, x)) * 100) / 100; };
    const setP = p => { S.p = [Math.round(Math.max(-RX + 0.3, Math.min(RX - 0.3, p[0])) * 20) / 20, Math.round(Math.max(-P.ry + 0.3, Math.min(P.ry - 0.3, p[1])) * 20) / 20]; };
    bindDrag(cv, {
      hit() { return 0; },
      move(i, px, py) { if (S.mode === '1d') { if (map1) setX(map1.inv(px)); } else setP(P.inv(px, py)); draw(); },
      key(dx, dy) { if (S.mode === '1d') setX(S.x + (dx + dy) * 0.05); else setP([S.p[0] + dx * 0.1, S.p[1] + dy * 0.1]); draw(); }
    });
    selF.addEventListener('change', () => { stop(); S.f = selF.value; S.x = M.FN1[S.f].x0; draw(); });
    selG.addEventListener('change', () => { S.g = selG.value; S.p = M.FN2[S.g].p0.slice(); draw(); });
    sX.addEventListener('input', () => { S.x = +sX.value; draw(); });
    sH.addEventListener('input', () => { stop(); S.lh = +sH.value; draw(); });
    sU.addEventListener('input', () => { S.u = +sU.value; draw(); });
    $('.cen').addEventListener('input', draw);
    $('[data-a=shrink]').onclick = shrink;
    const aim = off => { const g = M.FN2[S.g].g(S.p[0], S.p[1]); if (M.norm(g) > 1e-9) S.u = ((Math.round(deg(Math.atan2(g[1], g[0])) + off) % 360) + 360) % 360; draw(); };
    $('[data-a=along]').onclick = () => aim(0);
    $('[data-a=level]').onclick = () => aim(90);
    el.querySelectorAll('[data-m]').forEach(bt => (bt.onclick = () => { stop(); S.mode = bt.dataset.m; draw(); }));
    draw();
    return { redraw: draw, onSlide: draw, play: shrink, destroy: stop };
  };

  /* =====================================================================
     c2dist: distribution explorer with sampling (law of large numbers) and
     the distribution of sample means (central limit theorem).
     data-dist="bern|binom|unif|norm", data-mode="means" set the starting view.
     ===================================================================== */
  W.c2dist = function (el) {
    css();
    const id = 'c2p' + (++uid), CAP = 5000;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Distributions and sampling')}</b><span class="stable ok"></span></div>
      <div class="bench-b">
        <div class="c2-cv">
          <canvas class="main" aria-label="The chosen distribution with its mean and standard deviation marked, and a histogram of the samples drawn so far."></canvas>
          <div class="lln"><div class="mini" style="margin-top:.5em">Running mean of the samples</div><canvas class="runc" aria-label="Running mean of the samples against the number of samples, with the true mean as a dashed line."></canvas></div>
        </div>
        <div class="panel">
          <select class="c2-sel" id="${id}d" aria-label="Distribution">${Object.keys(M.DIST).map(k => `<option value="${k}">${esc(M.DIST[k].name)}</option>`).join('')}</select>
          <div class="pars c2-stack"></div>
          <div class="c2-seg" role="group" aria-label="What to draw"><button data-m="one">Single samples</button><button data-m="means">Means of n samples</button></div>
          <div class="nwrap" hidden>${slider(id + 'n', 'Samples per mean, n', 1, 50, 1, 5)}</div>
          <div class="btns c2-btns"><button class="btn" data-a="one">Draw 1</button><button class="btn primary" data-a="run">Run</button><button class="btn" data-a="clear">Clear</button></div>
          <div class="metrics"><div><span class="l0"></span><b class="m0">–</b></div><div><span class="l1"></span><b class="m1">–</b></div><div><span class="l2"></span><b class="m2">–</b></div></div>
          <div class="liveeq" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), main = $('.main'), runc = $('.runc'), sel = $('#' + id + 'd'), sN = $('#' + id + 'n');
    const S = { d: M.DIST[el.dataset.dist] ? el.dataset.dist : 'binom', P: {}, mode: el.dataset.mode === 'means' ? 'means' : 'one', n: 5, xs: [], run: [], sum: 0, seed: 11, rnd: null, timer: 0 };
    function buildPars() {
      const D = M.DIST[S.d];
      S.P = {};
      $('.pars').innerHTML = D.params.map((q, i) => slider(id + 'q' + i, q.label, q.min, q.max, q.step, q.val)).join('');
      D.params.forEach((q, i) => {
        S.P[q.k] = q.val;
        $('#' + id + 'q' + i).addEventListener('input', e => { S.P[q.k] = q.dp === 0 ? Math.round(+e.target.value) : +e.target.value; reset(true); draw(); });
      });
    }
    function add(k) {
      const D = M.DIST[S.d], n = S.mode === 'means' ? S.n : 1;
      for (let j = 0; j < k && S.xs.length < CAP; j++) {
        let v = 0;
        for (let i = 0; i < n; i++) v += D.sample(S.rnd, S.P);
        v /= n; S.xs.push(v); S.sum += v; S.run.push(S.sum / S.xs.length);
      }
    }
    function reset(pre) { S.xs = []; S.run = []; S.sum = 0; S.rnd = M.mulberry(S.seed); if (pre) add(S.mode === 'means' ? 400 : 60); }
    function theory(ctx, D, mx, my, v, color, width, alpha) {
      ctx.save(); ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = width; ctx.globalAlpha = alpha;
      if (D.discrete) {
        D.pmf(S.P).forEach((pr, k) => {
          ctx.beginPath(); ctx.moveTo(mx(k), my(0)); ctx.lineTo(mx(k), my(pr)); ctx.stroke();
          ctx.beginPath(); ctx.arc(mx(k), my(pr), width + 1.5, 0, 7); ctx.fill();
        });
      } else {
        ctx.lineJoin = 'round'; ctx.beginPath();
        for (let k = 0; k <= 480; k++) { const x = v[0] + (v[1] - v[0]) * k / 480, y = D.pdf(x, S.P); k ? ctx.lineTo(mx(x), my(y)) : ctx.moveTo(mx(x), my(y)); }
        ctx.stroke();
      }
      ctx.restore();
    }
    function draw() {
      const D = M.DIST[S.d], means = S.mode === 'means', n = means ? S.n : 1, N = S.xs.length;
      const mu = D.mean(S.P), sd = Math.sqrt(D.variance(S.P)), sdn = sd / Math.sqrt(n), st = M.meanSd(S.xs);
      el.querySelectorAll('.c2-seg button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.m === S.mode)));
      sel.value = S.d; $('.nwrap').hidden = !means; $('.lln').hidden = means; $('.nwrap output').textContent = String(S.n);
      D.params.forEach((q, i) => { const o = el.querySelectorAll('.pars output')[i]; if (o) o.textContent = fmt(S.P[q.k], q.dp); });
      [['Samples', 'Sample mean', 'Sample sd'], ['Means drawn', 'Mean of means', 'sd of means']][means ? 1 : 0].forEach((t, i) => { $('.l' + i).textContent = t; });
      $('.m0').textContent = String(N); $('.m1').textContent = N ? fmt(st.mean, 3) : '–'; $('.m2').textContent = N ? fmt(st.sd, 3) : '–';
      $('[data-a=run]').textContent = S.timer ? 'Pause' : 'Run';
      $('[data-a=one]').textContent = means ? 'Draw 1 mean' : 'Draw 1';
      $('.stable').textContent = means ? 'central limit theorem: the means pile up in a bell shape' : 'law of large numbers: the running mean settles at μ';
      $('.liveeq').innerHTML = means
        ? `Each value is the mean of n = ${S.n} sample${S.n > 1 ? 's' : ''}.<br>Theory: mean μ = ${fmt(mu, 3)}, sd σ/√n = ${fmt(sd, 3)}/√${S.n} = <b>${fmt(sdn, 3)}</b>`
        : `True mean μ = <b>${fmt(mu, 3)}</b>, true sd σ = <b>${fmt(sd, 3)}</b><br>Sample mean − μ = ${N ? fmt(st.mean - mu, 3) : '–'}`;
      if (!main.offsetParent) return;
      const c = C(), F = fitA(main, means ? 1.6 : 2.1), ctx = F.ctx, w = F.w, H = F.h, fs = fsOf(w), v = D.view;
      const pl = 8, pr = 8, pt = fs * 1.6, pb = fs * 1.7;
      const mx = x => pl + (x - v[0]) / (v[1] - v[0]) * (w - pl - pr);
      const bins = M.makeBins(v[0], v[1], D.discrete ? 1 / n : 0, 60), cnt = new Array(bins.n).fill(0);
      S.xs.forEach(x => { const i = bins.idx(x); if (i >= 0 && i < bins.n) cnt[i]++; });
      const dens = cnt.map(k => (N ? k / (N * bins.bw) : 0));
      const peak0 = D.discrete ? Math.max.apply(null, D.pmf(S.P)) : (S.d === 'unif' ? 1 / (S.P.b - S.P.a) : M.normalPdf(0, 0, sd));
      const peak = means ? Math.max(M.normalPdf(0, 0, sdn), n === 1 ? peak0 : 0) : peak0;
      const ymax = 1.18 * Math.max(peak, Math.max.apply(null, dens));
      const my = y => H - pb - y / ymax * (H - pt - pb);
      ctx.clearRect(0, 0, w, H);
      ctx.save(); ctx.fillStyle = c.blue; ctx.globalAlpha = 0.1;
      ctx.fillRect(mx(mu - sdn), pt, mx(mu + sdn) - mx(mu - sdn), H - pt - pb); ctx.restore();
      ctx.save(); ctx.fillStyle = c.maroon; ctx.globalAlpha = 0.45;
      const inset = D.discrete && bins.bw * (w - pl - pr) / (v[1] - v[0]) > 6 ? 0.14 : 0;
      dens.forEach((dv, i) => {
        if (!dv) return;
        const x0 = mx(bins.off + (i + inset) * bins.bw), x1 = mx(bins.off + (i + 1 - inset) * bins.bw);
        ctx.fillRect(x0, my(dv), Math.max(1, x1 - x0 - (inset ? 0 : 0.6)), my(0) - my(dv));
      });
      ctx.restore();
      if (means) {
        theory(ctx, D, mx, my, v, c.ink2, 1.3, 0.45);
        ctx.save(); ctx.strokeStyle = c.blue; ctx.lineWidth = 2.4; ctx.beginPath();
        for (let k = 0; k <= 480; k++) { const x = v[0] + (v[1] - v[0]) * k / 480, y = M.normalPdf(x, mu, sdn); k ? ctx.lineTo(mx(x), my(y)) : ctx.moveTo(mx(x), my(y)); }
        ctx.stroke(); ctx.restore();
      } else theory(ctx, D, mx, my, v, c.ink, 2, 1);
      ctx.save();
      ctx.strokeStyle = c.gray; ctx.lineWidth = 1.3; ctx.beginPath(); ctx.moveTo(pl, my(0)); ctx.lineTo(w - pr, my(0)); ctx.stroke();
      ctx.strokeStyle = c.ink; ctx.lineWidth = 1.4; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(mx(mu), pt); ctx.lineTo(mx(mu), my(0)); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = c.ink2; ctx.font = (fs * 0.85) + 'px ' + c.font; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      const span = v[1] - v[0], stepT = span <= 3 ? 1 : span <= 20 ? 2 : 5;
      for (let t = Math.ceil(v[0] / stepT) * stepT; t <= v[1]; t += stepT) ctx.fillText(String(t).replace('-', '−'), mx(t), my(0) + 4);
      ctx.fillStyle = c.ink; ctx.font = '700 ' + (fs * 0.9) + 'px ' + c.font; ctx.textBaseline = 'bottom';
      ctx.fillText(means ? 'μ ± σ/√n' : 'μ ± σ', Math.max(pl + fs * 3, Math.min(w - pr - fs * 3, mx(mu))), pt - 2);
      if (N && !means) { const last = S.xs[N - 1]; ctx.fillStyle = c.maroon; ctx.beginPath(); ctx.moveTo(mx(last), my(0) + 1); ctx.lineTo(mx(last) - 5, my(0) + 9); ctx.lineTo(mx(last) + 5, my(0) + 9); ctx.closePath(); ctx.fill(); }
      ctx.restore();
      if (means || !runc.offsetParent) return;
      const R = fitA(runc, 5.5), rc = R.ctx, rw = R.w, rh = R.h, xmax = Math.max(100, N);
      const rx = i => pl + i / xmax * (rw - pl - pr - fs * 2.5), ry = y => rh / 2 - (y - mu) / (1.1 * sd) * (rh / 2 - 3);
      rc.clearRect(0, 0, rw, rh);
      rc.save();
      rc.strokeStyle = c.ink; rc.lineWidth = 1.2; rc.setLineDash([5, 4]); rc.beginPath(); rc.moveTo(pl, ry(mu)); rc.lineTo(rw - pr, ry(mu)); rc.stroke(); rc.setLineDash([]);
      rc.fillStyle = c.ink; rc.font = '700 ' + (fs * 0.85) + 'px ' + c.font; rc.textAlign = 'right'; rc.textBaseline = 'bottom'; rc.fillText('μ', rw - pr, ry(mu) - 2);
      rc.fillStyle = c.ink2; rc.font = (fs * 0.8) + 'px ' + c.font; rc.textBaseline = 'bottom'; rc.fillText(xmax + ' samples', rw - pr, rh - 1);
      if (N) {
        const stp = Math.max(1, Math.floor(N / 700));
        rc.strokeStyle = c.maroon; rc.lineWidth = 2; rc.lineJoin = 'round'; rc.beginPath();
        for (let i = 0; i < N; i += stp) { const X = rx(i + 1), Y = Math.max(2, Math.min(rh - 2, ry(S.run[i]))); i ? rc.lineTo(X, Y) : rc.moveTo(X, Y); }
        rc.lineTo(rx(N), Math.max(2, Math.min(rh - 2, ry(S.run[N - 1])))); rc.stroke();
      }
      rc.restore();
    }
    function stop() { clearInterval(S.timer); S.timer = 0; }
    function run() {
      if (S.timer) { stop(); return draw(); }
      if (S.xs.length >= CAP) reset(false);
      if (!motion()) { add(CAP); return draw(); }
      S.timer = setInterval(() => {
        if (!main.offsetParent) return stop();
        add(1 + Math.floor(S.xs.length / 25));
        if (S.xs.length >= CAP) stop();
        draw();
      }, 50);
      draw();
    }
    sel.addEventListener('change', () => { stop(); S.d = sel.value; buildPars(); reset(true); draw(); });
    sN.addEventListener('input', () => { stop(); S.n = Math.max(1, Math.round(+sN.value)); reset(true); draw(); });
    el.querySelectorAll('[data-m]').forEach(bt => (bt.onclick = () => { stop(); S.mode = bt.dataset.m; reset(true); draw(); }));
    $('[data-a=one]').onclick = () => { stop(); add(1); draw(); };
    $('[data-a=run]').onclick = run;
    $('[data-a=clear]').onclick = () => { stop(); S.seed++; reset(false); draw(); };
    buildPars(); reset(true); draw();
    return { redraw: draw, onSlide: draw, play() { if (!S.timer) run(); }, destroy: stop };
  };

  /* =====================================================================
     c2mle: likelihood and log-likelihood of a coin's bias after h heads and t tails
     ===================================================================== */
  W.c2mle = function (el) {
    css();
    const id = 'c2l' + (++uid);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Likelihood of a coin')}</b><span class="stable ok"></span></div>
      <div class="bench-b">
        <div class="c2-cv">
          <div class="mini">Likelihood L(p), scaled so its maximum is 1</div>
          <canvas class="lik" aria-label="Likelihood of the observed flips as a function of the coin's probability of heads p, with the maximum marked."></canvas>
          <div class="mini" style="margin-top:.5em">Log-likelihood ℓ(p) = log L(p)</div>
          <canvas class="ll" aria-label="Log-likelihood as a function of p. It peaks at the same p as the likelihood."></canvas>
        </div>
        <div class="panel">
          ${slider(id + 'h', 'Heads', 0, 100, 1, 7)}
          ${slider(id + 't', 'Tails', 0, 100, 1, 3)}
          ${slider(id + 'p', 'Your guess for p', 0.01, 0.99, 0.01, 0.5)}
          <div class="btns c2-btns"><button class="btn" data-a="x10">10 times more data</button><button class="btn" data-a="reset">7 heads, 3 tails</button></div>
          <div class="metrics"><div><span>p̂ = heads / n</span><b class="m0">–</b></div><div><span>ℓ at p̂</span><b class="m1">–</b></div><div><span>ℓ(guess) − ℓ(p̂)</span><b class="m2">–</b></div></div>
          <div class="liveeq" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), sH = $('#' + id + 'h'), sT = $('#' + id + 't'), sP = $('#' + id + 'p'), cl = $('.lik'), cll = $('.ll');
    function plot(cv, c, fn, lo, hi, color, hd, tl, phat, guess, yl) {
      const F = fitA(cv, 3.1), ctx = F.ctx, w = F.w, H = F.h, fs = fsOf(w * 1.0);
      const pl = fs * 3.2, pr = 10, pt = 6, pb = fs * 1.5;
      const mx = p => pl + p * (w - pl - pr), my = y => pt + (hi - Math.max(lo, Math.min(hi, y))) / (hi - lo) * (H - pt - pb);
      ctx.clearRect(0, 0, w, H);
      ctx.save();
      ctx.strokeStyle = c.rule; ctx.lineWidth = 1; ctx.fillStyle = c.ink2; ctx.font = (fs * 0.85) + 'px ' + c.font;
      ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      [0, 0.25, 0.5, 0.75, 1].forEach(p => { ctx.beginPath(); ctx.moveTo(mx(p), pt); ctx.lineTo(mx(p), H - pb); ctx.stroke(); ctx.fillText(String(p), mx(p), H - pb + 3); });
      ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      yl.forEach(t => { ctx.beginPath(); ctx.moveTo(pl, my(t[0])); ctx.lineTo(w - pr, my(t[0])); ctx.stroke(); ctx.fillText(t[1], pl - 4, my(t[0])); });
      ctx.beginPath(); ctx.rect(pl, pt - 2, w - pl - pr, H - pt - pb + 2); ctx.clip();
      ctx.beginPath();
      for (let k = 0; k <= 400; k++) { const p = k / 400, y = fn(p); k ? ctx.lineTo(mx(p), my(y)) : ctx.moveTo(mx(p), my(y)); }
      ctx.strokeStyle = color; ctx.lineWidth = 2.6; ctx.lineJoin = 'round'; ctx.stroke();
      ctx.lineTo(mx(1), my(lo)); ctx.lineTo(mx(0), my(lo)); ctx.closePath(); ctx.fillStyle = color; ctx.globalAlpha = 0.1; ctx.fill(); ctx.globalAlpha = 1;
      if (!isNaN(phat)) { ctx.strokeStyle = c.maroon; ctx.lineWidth = 1.6; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(mx(phat), pt); ctx.lineTo(mx(phat), H - pb); ctx.stroke(); ctx.setLineDash([]); }
      ctx.strokeStyle = c.blue; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(mx(guess), pt); ctx.lineTo(mx(guess), H - pb); ctx.stroke();
      ctx.fillStyle = c.blue; ctx.beginPath(); ctx.arc(mx(guess), my(fn(guess)), 5, 0, 7); ctx.fill();
      if (!isNaN(phat)) { ctx.fillStyle = c.maroon; ctx.beginPath(); ctx.arc(mx(phat), my(fn(phat)), 5, 0, 7); ctx.fill(); }
      ctx.restore();
    }
    function draw() {
      const hd = Math.round(+sH.value), tl = Math.round(+sT.value), g = +sP.value, n = hd + tl, phat = M.mle(hd, tl);
      const lmax = n ? M.logLik(phat, hd, tl) : 0, lg = M.logLik(g, hd, tl), outs = el.querySelectorAll('.ctl output');
      outs[0].textContent = String(hd); outs[1].textContent = String(tl); outs[2].textContent = fmt(g, 2);
      $('.m0').textContent = n ? fmt(phat, 3) : '–'; $('.m1').textContent = fmt(lmax, 2); $('.m2').textContent = fmt(lg - lmax, 2);
      $('.stable').textContent = n ? `maximum at p̂ = ${hd}/${n} = ${fmt(phat, 2)}` : 'no data yet: every p is equally likely';
      $('[data-a=x10]').disabled = !(n > 0 && hd * 10 <= 100 && tl * 10 <= 100);
      $('.liveeq').innerHTML = `L(p) = p<sup>${hd}</sup>(1 − p)<sup>${tl}</sup><br>At your guess p = ${fmt(g, 2)}: L = ${Math.exp(lg).toExponential(2).replace('-', '−')}, which is <b>${fmt(Math.exp(lg - lmax), 3)}</b> of the maximum`;
      if (!cl.offsetParent) return;
      const c = C();
      plot(cl, c, p => Math.exp(M.logLik(p, hd, tl) - lmax), 0, 1.05, c.maroon, hd, tl, phat, g, [[0, '0'], [0.5, '0.5'], [1, '1']]);
      plot(cll, c, p => M.logLik(p, hd, tl), lmax - 10, lmax + 0.5, c.ink, hd, tl, phat, g, [[lmax, fmt(lmax, 1)], [lmax - 5, fmt(lmax - 5, 1)], [lmax - 10, fmt(lmax - 10, 1)]]);
    }
    [sH, sT, sP].forEach(s => s.addEventListener('input', draw));
    $('[data-a=x10]').onclick = () => { sH.value = String(+sH.value * 10); sT.value = String(+sT.value * 10); draw(); };
    $('[data-a=reset]').onclick = () => { sH.value = '7'; sT.value = '3'; sP.value = '0.5'; draw(); };
    draw();
    return { redraw: draw, onSlide: draw };
  };

  /* =====================================================================
     c2kl: two distributions with draggable bars; entropy, cross-entropy and KL both ways
     ===================================================================== */
  W.c2kl = function (el) {
    css();
    const id = 'c2k' + (++uid), K = 5, NAMES = ['A', 'B', 'C', 'D', 'E'];
    const P0 = [0.4, 0.3, 0.15, 0.1, 0.05], Q0 = [0.2, 0.2, 0.2, 0.2, 0.2];
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Entropy, cross-entropy and KL divergence')}</b><span class="stable"></span></div>
      <div class="bench-b">
        <div class="c2-cv">
          <canvas class="c2-drag bars" tabindex="0" aria-label="Bar chart of two distributions p and q over five outcomes A to E. Drag a bar up or down; the other bars of that distribution rescale so the total stays 1. With the keyboard: left and right choose a bar, up and down change it."></canvas>
          <div class="mini" style="margin-top:.5em">Each outcome's share of KL(p ‖ q): p · log(p / q)</div>
          <canvas class="terms" aria-label="The contribution of each outcome to the KL divergence from p to q."></canvas>
        </div>
        <div class="panel">
          <div class="c2-key"><span><i style="background:var(--maroon-ink)"></i>p: the data</span><span><i style="background:var(--ink-blue)"></i>q: the model</span></div>
          <div class="metrics">
            <div><span>H(p)</span><b class="m0">–</b></div><div><span>H(p, q)</span><b class="m1">–</b></div><div><span>KL(p ‖ q)</span><b class="m2">–</b></div>
            <div><span>H(q)</span><b class="m3">–</b></div><div><span>H(q, p)</span><b class="m4">–</b></div><div><span>KL(q ‖ p)</span><b class="m5">–</b></div>
          </div>
          <div class="liveeq" aria-live="polite"></div>
          <label class="chk"><input type="checkbox" id="${id}b" class="bits"> Show in bits (log base 2) instead of nats</label>
          <div class="btns c2-btns"><button class="btn" data-a="same">Set q = p</button><button class="btn" data-a="unif">Make q uniform</button><button class="btn" data-a="swap">Swap p and q</button><button class="btn" data-a="zero">q rules out E</button><button class="btn" data-a="reset">Reset</button></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), cv = $('.bars'), ct = $('.terms');
    const S = { p: P0.slice(), q: Q0.slice(), sel: 0, ymax: 0.5, drag: false };
    let geo = null;
    const fitY = () => { S.ymax = Math.max(0.5, Math.min(1, Math.ceil(Math.max.apply(null, S.p.concat(S.q)) * 10 + 1e-9) / 10 + 0.1)); };
    function draw() {
      const p = S.p, q = S.q, bits = $('.bits').checked, u = bits ? Math.LN2 : 1, un = bits ? 'bits' : 'nats';
      const Hp = M.entropy(p) / u, Hq = M.entropy(q) / u, Hpq = M.crossEntropy(p, q) / u, Hqp = M.crossEntropy(q, p) / u, Kpq = M.kl(p, q) / u, Kqp = M.kl(q, p) / u;
      [Hp, Hpq, Kpq, Hq, Hqp, Kqp].forEach((v, i) => { $('.m' + i).textContent = fmt(v, 3); });
      const same = Kpq < 5e-7 && Kqp < 5e-7, st = $('.stable');
      st.className = 'stable' + (same ? ' ok' : !isFinite(Kpq) || !isFinite(Kqp) ? ' bad' : '');
      st.textContent = same ? 'p = q: both divergences are 0' : `KL(p ‖ q) = ${fmt(Kpq, 3)} ≠ KL(q ‖ p) = ${fmt(Kqp, 3)} ${un}`;
      $('.liveeq').innerHTML = `H(p, q) = H(p) + KL(p ‖ q)<br>${fmt(Hpq, 3)} = ${fmt(Hp, 3)} + <b>${fmt(Kpq, 3)}</b> ${un}` +
        (!isFinite(Kpq) ? '<br>q gives probability 0 to an outcome that p produces: infinite surprise.' : '');
      if (!cv.offsetParent) return;
      if (!S.drag) fitY();
      const c = C(), F = fitA(cv, 2), ctx = F.ctx, w = F.w, H = F.h, fs = fsOf(w);
      const pl = fs * 2.6, pr = 6, pt = fs * 1.2, pb = fs * 1.7, slot = (w - pl - pr) / K;
      const my = v => H - pb - v / S.ymax * (H - pt - pb);
      geo = { pl, slot, inv: py => (H - pb - py) / (H - pt - pb) * S.ymax };
      ctx.clearRect(0, 0, w, H);
      ctx.save();
      ctx.strokeStyle = c.rule; ctx.lineWidth = 1; ctx.fillStyle = c.ink2; ctx.font = (fs * 0.85) + 'px ' + c.font; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      for (let k = 0; k <= Math.round(S.ymax * 10); k++) {
        const y = my(k / 10); ctx.beginPath(); ctx.moveTo(pl, y); ctx.lineTo(w - pr, y); ctx.stroke();
        if (k % 2 === 0) ctx.fillText((k / 10).toFixed(1), pl - 4, y);
      }
      ctx.strokeStyle = c.gray; ctx.lineWidth = 1.3; ctx.beginPath(); ctx.moveTo(pl, my(0)); ctx.lineTo(w - pr, my(0)); ctx.stroke();
      for (let i = 0; i < K; i++) {
        [p[i], q[i]].forEach((v, d) => {
          const x0 = pl + (i + (d ? 0.52 : 0.14)) * slot, bw = slot * 0.34, y = my(Math.min(v, S.ymax));
          ctx.fillStyle = d ? c.blue : c.maroon; ctx.globalAlpha = 0.82; ctx.fillRect(x0, y, bw, my(0) - y); ctx.globalAlpha = 1;
          if (S.sel === i * 2 + d) { ctx.strokeStyle = c.ink; ctx.lineWidth = 2; ctx.strokeRect(x0 - 1.5, Math.min(y, my(0) - 3) - 1.5, bw + 3, Math.max(3, my(0) - y) + 3); }
          ctx.fillStyle = c.ink; ctx.font = '600 ' + (fs * 0.8) + 'px ' + c.font; ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
          ctx.fillText(v.toFixed(2), x0 + bw / 2, y - 3);
        });
        ctx.fillStyle = c.ink2; ctx.font = '700 ' + fs + 'px ' + c.font; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
        ctx.fillText(NAMES[i], pl + (i + 0.5) * slot, my(0) + 4);
      }
      ctx.restore();
      if (!ct.offsetParent) return;
      const T = fitA(ct, 5.6), tc = T.ctx, th = T.h, terms = M.klTerms(p, q).map(v => v / u), fin = terms.filter(isFinite);
      const hi = Math.max(0.12, Math.max.apply(null, fin.concat([0]))) * 1.35, lo = Math.min(-0.04, Math.min.apply(null, fin.concat([0]))) * 1.35;
      const ty = v => 2 + (hi - v) / (hi - lo) * (th - 4);
      tc.clearRect(0, 0, T.w, th);
      tc.save();
      tc.strokeStyle = c.gray; tc.lineWidth = 1.2; tc.beginPath(); tc.moveTo(pl, ty(0)); tc.lineTo(T.w - pr, ty(0)); tc.stroke();
      terms.forEach((v, i) => {
        const x0 = pl + (i + 0.3) * slot, bw = slot * 0.4, inf = !isFinite(v), y = inf ? 2 : ty(v);
        tc.fillStyle = inf ? c.warn : v >= 0 ? c.maroon : c.blue; tc.globalAlpha = 0.8;
        tc.fillRect(x0, Math.min(y, ty(0)), bw, Math.max(1, Math.abs(ty(0) - y))); tc.globalAlpha = 1;
        tc.fillStyle = c.ink; tc.font = '600 ' + (fs * 0.8) + 'px ' + c.font; tc.textAlign = 'left'; tc.textBaseline = 'middle';
        tc.fillText(inf ? '∞' : fmt(v, 3), x0 + bw + 4, inf ? th / 2 : Math.max(fs * 0.5, Math.min(th - fs * 0.5, (y + ty(0)) / 2)));
      });
      tc.restore();
    }
    const setBar = (idx, v) => { const d = idx % 2, i = idx >> 1, k = d ? 'q' : 'p'; S[k] = M.setBar(S[k], i, Math.round(v * 100) / 100); S.sel = idx; draw(); };
    bindDrag(cv, {
      hit(px) {
        if (!geo) return -1;
        const f = (px - geo.pl) / geo.slot, i = Math.floor(f);
        if (i < 0 || i >= K) return -1;
        S.drag = true;
        return i * 2 + (f - i < 0.5 ? 0 : 1);
      },
      move(idx, px, py) { setBar(idx, Math.max(0, Math.min(S.ymax, geo.inv(py)))); },
      end() { S.drag = false; draw(); },
      key(dx, dy) {
        if (dx) { S.sel = (S.sel + dx + 2 * K) % (2 * K); return draw(); }
        const d = S.sel % 2, i = S.sel >> 1; setBar(S.sel, (d ? S.q : S.p)[i] + dy * 0.01);
      }
    });
    $('.bits').addEventListener('input', draw);
    const act = {
      same() { S.q = S.p.slice(); }, unif() { S.q = Q0.slice(); }, swap() { const t = S.p; S.p = S.q; S.q = t; },
      zero() { S.q = M.setBar(S.q, K - 1, 0); if (S.p[K - 1] <= 0) S.p = M.setBar(S.p, K - 1, 0.05); },
      reset() { S.p = P0.slice(); S.q = Q0.slice(); }
    };
    el.querySelectorAll('[data-a]').forEach(bt => (bt.onclick = () => { act[bt.dataset.a](); draw(); }));
    draw();
    return { redraw: draw, onSlide: draw };
  };
})();
