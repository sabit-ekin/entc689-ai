/* Diffusion and generative lab: the algorithms, with no DOM, so tools/check_playgrounds.py can test them in node.
   Targets (2-D shapes), a Gaussian mixture fitted by EM, kernel density sampling, small multilayer perceptrons
   with Adam (used by the GAN, the VAE and the diffusion noise predictor), DDPM / DDIM samplers with an exact
   ("oracle") score, a smoothed oracle or a trained network, and two sample-quality measures.
   The page (generative.js) draws and explains from these same objects. */
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const A = factory(node ? require('./pgmath.js') : root.PGM);
  if (node) module.exports = A; else (root.PGA = root.PGA || {}).generative = A;
})(typeof self !== 'undefined' ? self : this, function (M) {
  'use strict';
  const { rng, logsumexp } = M;

  /* ---------- targets: 2-D shapes with roughly unit spread, inside [-2, 2]^2 ---------- */
  const TARGETS = { ring: 'Ring of 8 Gaussians', moons: 'Two moons', spiral: 'Spiral', checker: 'Checkerboard', swiss: 'Swiss roll', smiley: 'Smiley' };
  const RING_R = 1.5, RING_S = 0.08;
  const ringCenters = () => Array.from({ length: 8 }, (_, k) => [RING_R * Math.cos(2 * Math.PI * k / 8), RING_R * Math.sin(2 * Math.PI * k / 8)]);
  function target(name, n, seed) {
    const r = rng(seed || 1), X = [];
    const g = s => s * r.normal();
    for (let i = 0; i < n; i++) {
      if (name === 'ring') { const c = ringCenters()[i % 8]; X.push([c[0] + g(RING_S), c[1] + g(RING_S)]); }
      else if (name === 'moons') {
        const t = Math.PI * r(), up = i % 2 === 0;
        const a = up ? Math.cos(t) : 1 - Math.cos(t), b = up ? Math.sin(t) : 0.5 - Math.sin(t);
        X.push([1.25 * (a - 0.5) + g(0.06), 1.25 * (b - 0.25) + g(0.06)]);
      } else if (name === 'spiral') {
        const arm = i % 2, t = 0.15 + 0.85 * Math.sqrt(r()), ang = 3.1 * Math.PI * t + arm * Math.PI, rad = 1.75 * t;
        X.push([rad * Math.cos(ang) + g(0.05), rad * Math.sin(ang) + g(0.05)]);
      } else if (name === 'checker') {
        // a 4 x 4 board on [-1.6, 1.6]^2: points fill the 8 dark squares uniformly
        const sq = r.int(8), row = Math.floor(sq / 2), col = 2 * (sq % 2) + (row % 2);
        X.push([-1.6 + 0.8 * (col + r()), -1.6 + 0.8 * (row + r())]);
      } else if (name === 'swiss') {
        const t = 1.5 * Math.PI * (1 + 2 * r());
        X.push([t * Math.cos(t) / 7.5 + g(0.04), t * Math.sin(t) / 7.5 + g(0.04)]);
      } else {   // smiley: face outline, two eyes, a mouth
        const u = r();
        if (u < 0.5) { const a = 2 * Math.PI * r(); X.push([1.55 * Math.cos(a) + g(0.04), 1.55 * Math.sin(a) + g(0.04)]); }
        else if (u < 0.68) { const s = r() < 0.5 ? -1 : 1; X.push([0.52 * s + g(0.1), 0.5 + g(0.1)]); }
        else { const a = Math.PI * (1.15 + 0.7 * r()); X.push([0.9 * Math.cos(a) + g(0.04), 0.9 * Math.sin(a) + 0.05 + g(0.04)]); }
      }
    }
    return X;
  }

  /* ---------- sample-quality measures ---------- */
  // energy distance, V-statistic (all n^2 pairs, the zero diagonal included): E = 2 mean|X - Y| - mean|X - X'| - mean|Y - Y'|
  function energy(Xa, Xb) {
    if (!Xa.length || !Xb.length) return NaN;
    const md = (P, Q) => { let s = 0; for (const p of P) for (const q of Q) s += Math.hypot(p[0] - q[0], p[1] - q[1]); return s / (P.length * Q.length); };
    return 2 * md(Xa, Xb) - md(Xa, Xa) - md(Xb, Xb);
  }
  // modes of the ring covered: a sample belongs to the nearest center if within 3 standard deviations;
  // a mode counts as covered when it holds at least 2% of the samples
  function ringModes(Xs) {
    const C = ringCenters(), cnt = new Array(8).fill(0);
    let good = 0;
    for (const x of Xs) {
      let b = 0, bd = Infinity;
      C.forEach((c, k) => { const d = Math.hypot(x[0] - c[0], x[1] - c[1]); if (d < bd) { bd = d; b = k; } });
      if (bd < 3 * RING_S) { cnt[b]++; good++; }
    }
    const thr = Math.max(1, 0.02 * Xs.length);
    return { covered: cnt.filter(v => v >= thr).length, counts: cnt, quality: Xs.length ? good / Xs.length : NaN };
  }
  // the share of samples within d of some training point (d = 0.01, 1% of the data's spread: a near copy)
  function copies(Xs, Xt, d) { d = d || 0.01; return Xs.length && Xt.length ? nearestDist(Xs, Xt).filter(o => o.d < d).length / Xs.length : NaN; }
  // distance from each sample to its nearest training point (memorization check)
  function nearestDist(Xs, Xt) {
    return Xs.map(x => { let bd = Infinity, bi = -1; Xt.forEach((t, i) => { const d = Math.hypot(x[0] - t[0], x[1] - t[1]); if (d < bd) { bd = d; bi = i; } }); return { d: bd, i: bi }; });
  }

  /* ---------- 2 x 2 helpers ---------- */
  const inv2 = S => { const d = S[0][0] * S[1][1] - S[0][1] * S[1][0]; return [[S[1][1] / d, -S[0][1] / d], [-S[1][0] / d, S[0][0] / d]]; };
  const det2 = S => S[0][0] * S[1][1] - S[0][1] * S[1][0];
  const chol2 = S => { const a = Math.sqrt(Math.max(S[0][0], 1e-300)), b = S[1][0] / a; return [[a, 0], [b, Math.sqrt(Math.max(S[1][1] - b * b, 1e-300))]]; };
  function logN2(x, m, S) { const P = inv2(S), d0 = x[0] - m[0], d1 = x[1] - m[1]; return -Math.log(2 * Math.PI) - 0.5 * Math.log(det2(S)) - 0.5 * (d0 * (P[0][0] * d0 + P[0][1] * d1) + d1 * (P[1][0] * d0 + P[1][1] * d1)); }

  /* ---------- Gaussian mixture fitted by expectation-maximization (full covariances) ---------- */
  // init: { weights, means, covs } or a seed for k-means++ style starting means (covariances = data covariance / K)
  function gmmInit(X, K, seed) {
    const r = rng(seed || 1), n = X.length, means = [X[r.int(n)].slice()];
    while (means.length < K) {
      const d2 = X.map(x => Math.min(...means.map(m => (x[0] - m[0]) ** 2 + (x[1] - m[1]) ** 2)));
      const s = d2.reduce((a, b) => a + b, 0);
      let u = r() * s, j = 0; while (j < n - 1 && (u -= d2[j]) > 0) j++;
      means.push(X[j].slice());
    }
    const C = M.cov(X), f = 1 / Math.max(1, K);
    return { weights: new Array(K).fill(1 / K), means, covs: means.map(() => [[C[0][0] * f + 1e-3, C[0][1] * f], [C[1][0] * f, C[1][1] * f + 1e-3]]) };
  }
  function gmmLogResp(X, g) {
    return X.map(x => { const l = g.means.map((m, k) => Math.log(g.weights[k]) + logN2(x, m, g.covs[k])), z = logsumexp(l); return { l: l.map(v => v - z), z }; });
  }
  function gmmLogLik(X, g) { return X.length ? gmmLogResp(X, g).reduce((s, r) => s + r.z, 0) / X.length : NaN; }
  // one E step and one M step; reg is added to the diagonal of every covariance (scikit-learn's reg_covar)
  function gmmStep(X, g, reg) {
    reg = reg == null ? 1e-6 : reg;
    const R = gmmLogResp(X, g).map(r => r.l.map(Math.exp)), K = g.means.length, n = X.length;
    const Nk = new Array(K).fill(0); R.forEach(r => r.forEach((v, k) => (Nk[k] += v)));
    const nk = Nk.map(v => v + 10 * 2.220446049250313e-16);   // as in scikit-learn
    const means = nk.map((s, k) => { let a = 0, b = 0; X.forEach((x, i) => { a += R[i][k] * x[0]; b += R[i][k] * x[1]; }); return [a / s, b / s]; });
    const covs = means.map((m, k) => { let a = 0, b = 0, c = 0; X.forEach((x, i) => { const d0 = x[0] - m[0], d1 = x[1] - m[1], w = R[i][k]; a += w * d0 * d0; b += w * d0 * d1; c += w * d1 * d1; }); return [[a / nk[k] + reg, b / nk[k]], [b / nk[k], c / nk[k] + reg]]; });
    return { weights: nk.map(v => v / n), means, covs };
  }
  // sample with fixed random numbers per sample (u for the component, z for the Gaussian), so the samples move smoothly while EM runs
  function gmmSample(g, noise) {
    const cum = []; let s = 0; g.weights.forEach(w => cum.push((s += w)));
    const L = g.covs.map(chol2);
    return noise.map(({ u, z }) => {
      let k = 0; while (k < cum.length - 1 && u * s > cum[k]) k++;
      const l = L[k];
      return { x: [g.means[k][0] + l[0][0] * z[0], g.means[k][1] + l[1][0] * z[0] + l[1][1] * z[1]], comp: k };
    });
  }
  const gmmExplain = (g, x) => { const l = g.means.map((m, k) => Math.log(g.weights[k]) + logN2(x, m, g.covs[k])), z = logsumexp(l); return { logJoint: l, logDensity: z, resp: l.map(v => Math.exp(v - z)) }; };

  /* ---------- kernel density estimate with a Gaussian kernel of bandwidth h ---------- */
  // a sample from the KDE = a training point picked uniformly + h × standard normal noise
  function kdeSample(X, h, noise) { return X.length ? noise.map(({ u, z }) => { const j = Math.min(X.length - 1, Math.floor(u * X.length)); return { x: [X[j][0] + h * z[0], X[j][1] + h * z[1]], src: j }; }) : []; }
  function kdeLogDensity(X, h, x) { const l = X.map(t => -Math.log(2 * Math.PI * h * h) - ((x[0] - t[0]) ** 2 + (x[1] - t[1]) ** 2) / (2 * h * h)); return logsumexp(l) - Math.log(X.length); }
  function kdeExplain(X, h, x) { const l = X.map(t => -((x[0] - t[0]) ** 2 + (x[1] - t[1]) ** 2) / (2 * h * h)), z = logsumexp(l); return { logDensity: kdeLogDensity(X, h, x), share: l.map(v => Math.exp(v - z)) }; }
  // the fixed random numbers of N samples: u ~ U(0, 1), z ~ N(0, I)
  const noiseBank = (N, seed) => { const r = rng(seed || 1); return Array.from({ length: N }, () => ({ u: r(), z: [r.normal(), r.normal()] })); };

  /* ---------- small multilayer perceptron with backpropagation, and Adam ---------- */
  const ACTS = {
    tanh: { f: v => Math.tanh(v), d: (v, a) => 1 - a * a },
    relu: { f: v => (v > 0 ? v : 0), d: v => (v > 0 ? 1 : 0) },
    lrelu: { f: v => (v > 0 ? v : 0.2 * v), d: v => (v > 0 ? 1 : 0.2) },
    silu: { f: v => v / (1 + Math.exp(-v)), d: v => { const s = 1 / (1 + Math.exp(-v)); return s * (1 + v * (1 - s)); } }
  };
  // sizes [in, h1, ..., out]; hidden layers use act, the output layer is linear. He/Xavier-style initialization.
  function mlp(sizes, act, seed) {
    const r = rng(seed || 1), A = ACTS[act || 'tanh'], L = sizes.length - 1;
    const W = [], b = [], gW = [], gb = [], z = [], a = [];
    for (let l = 0; l < L; l++) {
      const nin = sizes[l], nout = sizes[l + 1], s = Math.sqrt((act === 'tanh' ? 1 : 2) / nin) * (l === L - 1 ? 0.5 : 1);
      W.push(Float64Array.from({ length: nin * nout }, () => s * r.normal())); b.push(new Float64Array(nout));
      gW.push(new Float64Array(nin * nout)); gb.push(new Float64Array(nout));
      z.push(new Float64Array(nout)); a.push(new Float64Array(nout));
    }
    const x0 = new Float64Array(sizes[0]);
    const net = {
      sizes, act: act || 'tanh', W, b, gW, gb,
      // forward pass; keeps the activations for the next backward()
      forward(x) {
        for (let i = 0; i < sizes[0]; i++) x0[i] = x[i];
        let inp = x0;
        for (let l = 0; l < L; l++) {
          const nin = sizes[l], nout = sizes[l + 1], Wl = W[l], zl = z[l], al = a[l], last = l === L - 1;
          for (let o = 0; o < nout; o++) { let s = b[l][o]; const off = o * nin; for (let i = 0; i < nin; i++) s += Wl[off + i] * inp[i]; zl[o] = s; al[o] = last ? s : A.f(s); }
          inp = al;
        }
        return Array.from(a[L - 1]);
      },
      // backward pass for the last forward(): adds dLoss/dparams into gW, gb (unless noParams) and returns dLoss/dx
      backward(dout, noParams) {
        let d = Float64Array.from(dout);
        for (let l = L - 1; l >= 0; l--) {
          const nin = sizes[l], nout = sizes[l + 1], Wl = W[l], inp = l ? a[l - 1] : x0, last = l === L - 1;
          if (!last) for (let o = 0; o < nout; o++) d[o] *= A.d(z[l][o], a[l][o]);
          const dn = new Float64Array(nin);
          for (let o = 0; o < nout; o++) {
            const off = o * nin, g = d[o];
            if (g === 0) continue;
            if (!noParams) { gb[l][o] += g; for (let i = 0; i < nin; i++) gW[l][off + i] += g * inp[i]; }
            for (let i = 0; i < nin; i++) dn[i] += g * Wl[off + i];
          }
          d = dn;
        }
        return Array.from(d);
      },
      zero() { gW.forEach(g => g.fill(0)); gb.forEach(g => g.fill(0)); },
      params() { const p = []; for (let l = 0; l < L; l++) { p.push([W[l], gW[l]]); p.push([b[l], gb[l]]); } return p; },
      count: () => W.reduce((s, w) => s + w.length, 0) + b.reduce((s, v) => s + v.length, 0)
    };
    return net;
  }
  function adam(net, o) {
    o = o || {};
    const P = net.params(), m = P.map(([w]) => new Float64Array(w.length)), v = P.map(([w]) => new Float64Array(w.length));
    let t = 0;
    return {
      lr: o.lr || 1e-3, b1: o.b1 == null ? 0.9 : o.b1, b2: o.b2 == null ? 0.999 : o.b2, eps: 1e-8,
      get t() { return t; },
      // one step with the gradients in the net, divided by scale (the batch size); then zero them
      step(scale) {
        t++; const k = 1 / (scale || 1), c1 = 1 - Math.pow(this.b1, t), c2 = 1 - Math.pow(this.b2, t);
        P.forEach(([w, g], j) => { const mj = m[j], vj = v[j]; for (let i = 0; i < w.length; i++) { const gi = g[i] * k; mj[i] = this.b1 * mj[i] + (1 - this.b1) * gi; vj[i] = this.b2 * vj[i] + (1 - this.b2) * gi * gi; w[i] -= this.lr * (mj[i] / c1) / (Math.sqrt(vj[i] / c2) + this.eps); g[i] = 0; } });
      }
    };
  }

  /* ---------- generative adversarial network: G: z in R^2 -> x, D: x -> logit ---------- */
  const softplus = v => (v > 0 ? v + Math.log1p(Math.exp(-v)) : Math.log1p(Math.exp(v)));
  function gan(o) {
    o = o || {};
    const H = o.hidden || 32, G = mlp([2, H, H, 2], o.act || 'lrelu', (o.seed || 1) * 7 + 1), D = mlp([2, H, H, 1], o.act || 'lrelu', (o.seed || 1) * 7 + 2);
    const optG = adam(G, { lr: o.lrG || 1e-3, b1: 0.5 }), optD = adam(D, { lr: o.lrD || 1e-3, b1: 0.5 });
    const r = rng((o.seed || 1) * 7 + 3);
    const sig = M.sigmoid;
    const g = {
      G, D, optG, optD, loss: o.loss || 'ns', batch: o.batch || 64, it: 0, hist: [],
      gen: z => G.forward(z),
      d: x => sig(D.forward(x)[0]),
      // dLossG/dx at a generated point x, through D only (the arrow on a fake point is minus this)
      genGrad(x) {
        const a = D.forward(x)[0], p = sig(a), dl = g.loss === 'ns' ? p - 1 : -p;   // ns: -log D;  minimax: log(1 - D)
        return { logit: a, D: p, dLda: dl, grad: D.backward([dl], true), lossG: g.loss === 'ns' ? softplus(-a) : -softplus(a) };
      },
      // one discriminator step on a batch of real points and fresh fakes: minimize -log D(x) - log(1 - D(G(z)))
      dStep(X) {
        if (!X.length) return null;
        const B = g.batch; let L = 0, dr = 0, df = 0;
        for (let k = 0; k < B; k++) {
          const x = X[r.int(X.length)], a = D.forward(x)[0]; L += softplus(-a); dr += sig(a); D.backward([sig(a) - 1]);
          const f = G.forward([r.normal(), r.normal()]), af = D.forward(f)[0]; L += softplus(af); df += sig(af); D.backward([sig(af)]);
        }
        optD.step(B); g.it++;
        const s = { lossD: L / B, dReal: dr / B, dFake: df / B };
        g.last = Object.assign(g.last || {}, s); return s;
      },
      // one generator step: non-saturating -log D(G(z)) or minimax log(1 - D(G(z)))
      gStep() {
        const B = g.batch; let L = 0;
        for (let k = 0; k < B; k++) {
          const f = G.forward([r.normal(), r.normal()]), e = g.genGrad(f);
          L += e.lossG; G.backward(e.grad);
        }
        optG.step(B);
        const s = { lossG: L / B };
        g.last = Object.assign(g.last || {}, s); return s;
      },
      step(X, kD) { let s; for (let i = 0; i < (kD || 1); i++) s = g.dStep(X); const t = g.gStep(); g.hist.push({ it: g.it, lossD: s ? s.lossD : NaN, lossG: t.lossG, dReal: s ? s.dReal : NaN, dFake: s ? s.dFake : NaN }); if (g.hist.length > 4000) g.hist.splice(0, g.hist.length - 4000); return g.hist[g.hist.length - 1]; }
    };
    return g;
  }

  /* ---------- variational autoencoder: encoder x -> (mu, log sigma^2) in R^2, decoder z -> x ---------- */
  function vae(o) {
    o = o || {};
    const H = o.hidden || 32, E = mlp([2, H, H, 4], o.act || 'tanh', (o.seed || 1) * 11 + 1), Dn = mlp([2, H, H, 2], o.act || 'tanh', (o.seed || 1) * 11 + 2);
    const optE = adam(E, { lr: o.lr || 2e-3 }), optD = adam(Dn, { lr: o.lr || 2e-3 });
    const r = rng((o.seed || 1) * 11 + 3);
    const v = {
      E, Dn, optE, optD, beta: o.beta == null ? 1 : o.beta, sx: o.sx || 0.1, batch: o.batch || 64, it: 0, hist: [],
      encode(x) { const h = E.forward(x); return { mu: [h[0], h[1]], lv: [h[2], h[3]] }; },
      decode: z => Dn.forward(z),
      // the training loss of one point with a given eps (reparameterization z = mu + sigma * eps) and its gradients
      lossAt(x, eps, grads) {
        const h = E.forward(x), mu = [h[0], h[1]], lv = [h[2], h[3]], sd = lv.map(l => Math.exp(0.5 * l));
        const z = [mu[0] + sd[0] * eps[0], mu[1] + sd[1] * eps[1]], xh = Dn.forward(z);
        const s2 = v.sx * v.sx, rec = ((xh[0] - x[0]) ** 2 + (xh[1] - x[1]) ** 2) / (2 * s2);
        const kl = 0.5 * (mu[0] ** 2 + mu[1] ** 2 + Math.exp(lv[0]) + Math.exp(lv[1]) - 2 - lv[0] - lv[1]);
        const out = { mu, lv, sd, z, xh, rec, kl, loss: rec + v.beta * kl, elbo: -rec - Math.log(2 * Math.PI * s2) - kl };
        if (grads) {
          const dz = Dn.backward([(xh[0] - x[0]) / s2, (xh[1] - x[1]) / s2]);
          const dmu = [dz[0] + v.beta * mu[0], dz[1] + v.beta * mu[1]];
          const dlv = [0, 1].map(j => dz[j] * 0.5 * sd[j] * eps[j] + v.beta * 0.5 * (Math.exp(lv[j]) - 1));
          E.backward([dmu[0], dmu[1], dlv[0], dlv[1]]); out.dmu = dmu; out.dlv = dlv;
        }
        return out;
      },
      step(X) {
        if (!X.length) return null;
        const B = v.batch; let L = 0, R = 0, K = 0;
        for (let k = 0; k < B; k++) { const x = X[r.int(X.length)], e = v.lossAt(x, [r.normal(), r.normal()], true); L += e.loss; R += e.rec; K += e.kl; }
        optE.step(B); optD.step(B); v.it++;
        const s = { it: v.it, loss: L / B, rec: R / B, kl: K / B, elbo: -(R + K) / B - Math.log(2 * Math.PI * v.sx * v.sx) };
        v.hist.push(s); if (v.hist.length > 4000) v.hist.splice(0, v.hist.length - 4000);
        return s;
      }
    };
    return v;
  }

  /* ---------- diffusion: schedules ---------- */
  // linear: beta from 1e-4 to 0.02 at T = 1000, scaled by 1000 / T (so any T ends near pure noise);
  // cosine: alphabar(t) = f(t) / f(0), f(t) = cos^2(((t/T + s) / (1 + s)) * pi / 2), s = 0.008, beta capped at 0.999.
  // Arrays are indexed by t = 0..T with abar[0] = 1 (beta[0], alpha[0] unused).
  function schedule(T, kind) {
    const beta = new Array(T + 1).fill(0), alpha = new Array(T + 1).fill(1), abar = new Array(T + 1).fill(1);
    if (kind === 'cosine') {
      const s = 0.008, f = t => Math.cos(((t / T + s) / (1 + s)) * Math.PI / 2) ** 2;
      for (let t = 1; t <= T; t++) { beta[t] = Math.min(1 - f(t) / f(t - 1), 0.999); }
    } else {
      const k = 1000 / T, b0 = 1e-4 * k, b1 = 0.02 * k;
      for (let t = 1; t <= T; t++) beta[t] = Math.min(T === 1 ? b1 : b0 + (b1 - b0) * (t - 1) / (T - 1), 0.999);
    }
    for (let t = 1; t <= T; t++) { alpha[t] = 1 - beta[t]; abar[t] = abar[t - 1] * alpha[t]; }
    // posterior variance of q(x_{t-1} | x_t, x_0): beta~_t = (1 - abar_{t-1}) / (1 - abar_t) * beta_t
    const post = beta.map((b, t) => (t ? (1 - abar[t - 1]) / (1 - abar[t]) * b : 0));
    return { T, kind: kind || 'linear', beta, alpha, abar, post };
  }
  // the time steps the sampler visits: S + 1 roughly even integers from T down to 0
  function timesteps(T, S) {
    S = Math.max(1, Math.min(S, T)); const out = [];
    for (let i = S; i >= 0; i--) { const t = Math.round(i * T / S); if (!out.length || out[out.length - 1] !== t) out.push(t); }
    return out;
  }
  // forward noising: x_t = sqrt(abar) x0 + sqrt(1 - abar) eps
  const noisy = (x0, eps, ab) => [Math.sqrt(ab) * x0[0] + Math.sqrt(1 - ab) * eps[0], Math.sqrt(ab) * x0[1] + Math.sqrt(1 - ab) * eps[1]];

  /* ---------- score models ---------- */
  // the noised training set is a Gaussian mixture: p_t(x) = 1/N sum_i N(x; sqrt(abar) mu_i, s^2 I), s^2 = abar h^2 + 1 - abar
  // (h = 0: the exact oracle of the empirical data; h > 0: each training point blurred by a Gaussian of width h first)
  function mixScore(X, ab, h, x) {
    const q = Math.sqrt(ab), s2 = ab * h * h + (1 - ab), N = X.length;
    let mx = -Infinity, top = -1; const l = new Float64Array(N);
    for (let i = 0; i < N; i++) { const d0 = x[0] - q * X[i][0], d1 = x[1] - q * X[i][1]; l[i] = -(d0 * d0 + d1 * d1) / (2 * s2); if (l[i] > mx) { mx = l[i]; top = i; } }
    let Z = 0, m0 = 0, m1 = 0;
    for (let i = 0; i < N; i++) { const w = Math.exp(l[i] - mx); Z += w; m0 += w * X[i][0]; m1 += w * X[i][1]; }
    m0 /= Z; m1 /= Z;   // the weighted mean of the training points (the posterior mean of x0 given x_t, for h = 0)
    const score = [-(x[0] - q * m0) / s2, -(x[1] - q * m1) / s2];
    return { score, s2, mean0: [m0, m1], logp: mx + Math.log(Z) - Math.log(N) - Math.log(2 * Math.PI * s2), maxW: 1 / Z, top };
  }
  function mixLogDensity(X, ab, h, x) { return mixScore(X, ab, h, x).logp; }
  // the network's input: x_t and features of the noise level u = sqrt(1 - abar_t), so it works for any schedule
  const tFeat = ab => { const u = Math.sqrt(1 - ab), f = [u]; for (let k = 1; k <= 3; k++) f.push(Math.sin(k * Math.PI * u), Math.cos(k * Math.PI * u)); return f; };
  function epsNet(o) {
    o = o || {};
    const H = o.hidden || 64, net = mlp([2 + 7, H, H, 2], o.act || 'silu', (o.seed || 1) * 13 + 1), opt = adam(net, { lr: o.lr || 2e-3 }), r = rng((o.seed || 1) * 13 + 2);
    const e = {
      net, opt, batch: o.batch || 64, it: 0, hist: [],
      eps: (x, ab) => net.forward([x[0], x[1]].concat(tFeat(ab))),
      // one Adam step on || eps - eps_theta(sqrt(abar) x0 + sqrt(1 - abar) eps, t) ||^2 with t uniform in 1..T
      step(X, sch) {
        if (!X.length) return null;
        const B = e.batch; let L = 0;
        for (let k = 0; k < B; k++) {
          const x0 = X[r.int(X.length)], t = 1 + r.int(sch.T), ab = sch.abar[t], ep = [r.normal(), r.normal()], xt = noisy(x0, ep, ab);
          const p = e.eps(xt, ab), d0 = p[0] - ep[0], d1 = p[1] - ep[1];
          L += d0 * d0 + d1 * d1; net.backward([2 * d0, 2 * d1]);
        }
        opt.step(B); e.it++;
        const s = { it: e.it, loss: L / B }; e.hist.push(s); if (e.hist.length > 6000) e.hist.splice(0, e.hist.length - 6000);
        return s;
      }
    };
    return e;
  }
  // a score model: { eps(x, abar), score(x, abar) } with eps = -sqrt(1 - abar) score
  function scoreModel(kind, o) {
    if (kind === 'net') return { kind, eps: (x, ab) => o.net.eps(x, ab), score: (x, ab) => { const e = o.net.eps(x, ab), s = Math.sqrt(1 - ab); return [-e[0] / s, -e[1] / s]; } };
    const h = kind === 'smooth' ? o.h : 0;
    return { kind, h, eps: (x, ab) => { const s = mixScore(o.X, ab, h, x).score, k = Math.sqrt(1 - ab); return [-k * s[0], -k * s[1]]; }, score: (x, ab) => mixScore(o.X, ab, h, x).score };
  }

  /* ---------- samplers ---------- */
  // one reverse step from t to s < t (s = the next visited step). With skipped steps the update uses the
  // respaced alpha' = abar_t / abar_s and beta' = 1 - alpha'; when s = t - 1 these are the usual alpha_t, beta_t.
  // DDPM: x_s = (x_t - beta' / sqrt(1 - abar_t) eps) / sqrt(alpha') + sigma z, sigma^2 = (1 - abar_s) / (1 - abar_t) beta'
  // DDIM (eta = 0): x0^ = (x_t - sqrt(1 - abar_t) eps) / sqrt(abar_t), x_s = sqrt(abar_s) x0^ + sqrt(1 - abar_s) eps
  function stepCoef(sch, t, s) {
    const abT = sch.abar[t], abS = sch.abar[s], al = abT / abS, be = 1 - al;
    return { t, s, abT, abS, alpha: al, beta: be, c1: 1 / Math.sqrt(al), c2: be / Math.sqrt(1 - abT), sigma: Math.sqrt(Math.max(0, (1 - abS) / (1 - abT) * be)) };
  }
  function reverseStep(sampler, c, x, eps, z) {
    const x0 = [(x[0] - Math.sqrt(1 - c.abT) * eps[0]) / Math.sqrt(c.abT), (x[1] - Math.sqrt(1 - c.abT) * eps[1]) / Math.sqrt(c.abT)];
    if (sampler === 'ddim') return { x: [Math.sqrt(c.abS) * x0[0] + Math.sqrt(1 - c.abS) * eps[0], Math.sqrt(c.abS) * x0[1] + Math.sqrt(1 - c.abS) * eps[1]], x0 };
    return { x: [c.c1 * (x[0] - c.c2 * eps[0]) + c.sigma * z[0], c.c1 * (x[1] - c.c2 * eps[1]) + c.sigma * z[1]], x0 };
  }
  // run the sampler on N particles; stores every step: path[k][i] = particle i after k steps (path[0] = x_T),
  // and for each step k the eps used, the noise z drawn and the coefficients, so the Inspector can rebuild each step exactly
  function sample(o) {
    const sch = o.sch, ts = timesteps(sch.T, o.steps), r = rng(o.seed || 1), N = o.N;
    const xT = o.xT || Array.from({ length: N }, () => [r.normal(), r.normal()]);
    const rz = rng(o.zseed != null ? o.zseed : (o.seed || 1) * 101 + 5);   // the DDPM noise z has its own stream
    const path = [xT.map(p => p.slice())], eps = [], zs = [], x0s = [], coef = [];
    let cur = xT.map(p => p.slice());
    for (let k = 0; k + 1 < ts.length; k++) {
      const c = stepCoef(sch, ts[k], ts[k + 1]), E = [], Z = [], X0 = [], nxt = [];
      for (let i = 0; i < cur.length; i++) {
        const e = o.model.eps(cur[i], c.abT), z = [rz.normal(), rz.normal()], st = reverseStep(o.sampler, c, cur[i], e, z);
        E.push(e); Z.push(z); X0.push(st.x0); nxt.push(st.x);
      }
      eps.push(E); zs.push(Z); x0s.push(X0); coef.push(c); path.push(nxt); cur = nxt;
    }
    return { ts, path, eps, zs, x0s, coef, sampler: o.sampler, final: cur };
  }
  // DDIM run backwards (x_0 -> x_T): x_t = sqrt(abar_t) x0^(x_s) + sqrt(1 - abar_t) eps(x_s), eps evaluated at the previous point
  function ddimInvert(model, sch, steps, X0) {
    const ts = timesteps(sch.T, steps).reverse();
    let cur = X0.map(p => p.slice());
    for (let k = 0; k + 1 < ts.length; k++) {
      const s = ts[k], t = ts[k + 1], abS = sch.abar[s], abT = sch.abar[t];
      cur = cur.map(x => { const e = model.eps(x, abS), x0 = [(x[0] - Math.sqrt(1 - abS) * e[0]) / Math.sqrt(abS), (x[1] - Math.sqrt(1 - abS) * e[1]) / Math.sqrt(abS)]; return [Math.sqrt(abT) * x0[0] + Math.sqrt(1 - abT) * e[0], Math.sqrt(abT) * x0[1] + Math.sqrt(1 - abT) * e[1]]; });
    }
    return cur;
  }

  /* ---------- the explain modes: one step taken apart, two runs compared, a guessing game ---------- */
  // one reverse step written as a sum of three vectors: x_s = keep + remove + noise
  // DDPM: keep = c1 x_t, remove = -c1 c2 eps, noise = sigma z (mean = keep + remove);
  // DDIM: keep = sqrt(abar_s / abar_t) x_t, remove = (sqrt(1 - abar_s) - sqrt(abar_s (1 - abar_t) / abar_t)) eps, noise = 0.
  // post = the DDPM mean written as the posterior mean of q(x_s | x_t, x0^): a x0^ + b x_t
  function stepParts(sampler, c, x, eps, z) {
    const ddim = sampler === 'ddim';
    const k1 = ddim ? Math.sqrt(c.abS / c.abT) : c.c1, k2 = ddim ? Math.sqrt(1 - c.abS) - Math.sqrt(c.abS * (1 - c.abT) / c.abT) : -c.c1 * c.c2, s = ddim ? 0 : c.sigma;
    const keep = [k1 * x[0], k1 * x[1]], remove = [k2 * eps[0], k2 * eps[1]], noise = [s * z[0], s * z[1]];
    const mean = [keep[0] + remove[0], keep[1] + remove[1]], sum = [mean[0] + noise[0], mean[1] + noise[1]];
    const x0 = [(x[0] - Math.sqrt(1 - c.abT) * eps[0]) / Math.sqrt(c.abT), (x[1] - Math.sqrt(1 - c.abT) * eps[1]) / Math.sqrt(c.abT)];
    const post = { a: Math.sqrt(c.abS) * c.beta / (1 - c.abT), b: Math.sqrt(c.alpha) * (1 - c.abS) / (1 - c.abT) };
    return { k1, k2, sigma: s, keep, remove, noise, mean, sum, x0, post };
  }
  // forward noising written as a sum: x_t = signal + noise, signal = sqrt(abar) x0, noise = sqrt(1 - abar) eps
  function fwdParts(x0, eps, ab) {
    const a = Math.sqrt(ab), b = Math.sqrt(1 - ab), signal = [a * x0[0], a * x0[1]], noise = [b * eps[0], b * eps[1]];
    return { a, b, signal, noise, sum: [signal[0] + noise[0], signal[1] + noise[1]] };
  }
  // two runs from the same starting noise: the distance between the endpoints of each pair, its mean, and the share of pairs farther than thr apart
  function pairStats(PA, PB, thr) {
    const n = Math.min(PA.length, PB.length), d = [];
    for (let i = 0; i < n; i++) d.push(Math.hypot(PA[i][0] - PB[i][0], PA[i][1] - PB[i][1]));
    return { d, mean: n ? d.reduce((s, v) => s + v, 0) / n : NaN, far: n ? d.filter(v => v > thr).length / n : NaN, thr };
  }
  // a multiple-choice question: particle i ends at finals[i]; three decoys are the endpoints of other particles, each at least
  // minSep from the answer and from each other (the closest-to-that rule relaxes if the run has too few far-apart endpoints).
  // The order is shuffled by seed. Returns { opts: [[x, y] x 4], ids: [particle of each option], answer: index of the right one }.
  function guessOptions(finals, i, seed, minSep) {
    const r = rng(seed || 1), n = finals.length, picks = [i];
    const far = (j, sep) => picks.every(p => Math.hypot(finals[j][0] - finals[p][0], finals[j][1] - finals[p][1]) >= sep);
    const order = Array.from({ length: n }, (_, j) => j); for (let j = n - 1; j > 0; j--) { const q = r.int(j + 1); [order[j], order[q]] = [order[q], order[j]]; }
    for (let sep = minSep || 0.5; picks.length < Math.min(4, n) && sep > 1e-6; sep /= 2) for (const j of order) { if (picks.length >= 4) break; if (!picks.includes(j) && far(j, sep)) picks.push(j); }
    for (const j of order) { if (picks.length >= Math.min(4, n)) break; if (!picks.includes(j)) picks.push(j); }
    const slots = picks.map((p, k) => [r(), k]).sort((a, b) => a[0] - b[0]).map(s => picks[s[1]]);
    return { ids: slots, opts: slots.map(p => finals[p].slice()), answer: slots.indexOf(i) };
  }

  return { TARGETS, RING_R, RING_S, ringCenters, target, energy, ringModes, nearestDist, copies, inv2, det2, chol2, logN2,
    gmmInit, gmmStep, gmmLogLik, gmmLogResp, gmmSample, gmmExplain, kdeSample, kdeLogDensity, kdeExplain, noiseBank,
    ACTS, mlp, adam, softplus, gan, vae, schedule, timesteps, noisy, mixScore, mixLogDensity, tFeat, epsNet, scoreModel,
    stepCoef, reverseStep, sample, ddimInvert, stepParts, fwdParts, pairStats, guessOptions };
});
