/* Playgrounds · Physics-informed networks: the lab's math.
   The network, its loss, its hand-written gradients and Adam all come from section 9.4 (window.C9P in
   js/widgets-ch09b.js, loaded first through the catalog's `scripts`), so the lab and the section train the very
   same model. This file only adds what the lab needs on top:
     setup(o)       the measurements, collocation points and networks for a run (forward or inverse, made-up or yours)
     terms(net, R)  the three parts of the loss of one network now (data, equation, start conditions)
     at(net, t, R)  u, u', u'' and the residual at one time, for the Inspector
     prepare(t, u)  your table → scaled time in [0, 1], scaled displacement, and a stiffness from the zero crossings
     dataRMSE, exactRMSE
   Pure (no DOM). In node: require this file (it requires ../widgets-ch09b.js). In the browser: window.PGA.pinn. */
(function (root, factory) {
  const C = typeof module !== 'undefined' && module.exports ? require('../widgets-ch09b.js') : root.C9P;
  const A = factory(C);
  if (typeof module !== 'undefined' && module.exports) module.exports = A;
  else { root.PGA = root.PGA || {}; root.PGA.pinn = A; }
})(typeof window !== 'undefined' ? window : globalThis, function (P) {
  'use strict';
  const A = { P };
  // physics weights λ the slider steps through (0 = physics off)
  A.LAMS = [0, 0.001, 0.01, 0.1, 1, 10];
  A.H = 32;            // tanh units, as in 9.4
  A.STEPS = P.STEPS;   // 30,000 Adam steps with the learning rate decaying from 1e-2 to 5e-4 (never change P.STEPS: 9.4 shares it)

  /* o: { problem 'fwd' | 'inv', lam, nd, reach, nc, noise, seed, ext }
     ext (your table, from prepare): { t, u, k } in scaled units; then there is no exact curve and no start conditions.
     Returns R = { problem, data {t, u}, colloc, k, c, ic, nets [A data only, B with physics] or [one learning c], lam } */
  A.setup = function (o) {
    const inv = o.problem === 'inv', ext = o.ext || null;
    const data = ext ? { t: Float64Array.from(ext.t), u: Float64Array.from(ext.u) } : P.data(o.nd, o.reach, o.noise, o.seed == null ? 7 : o.seed);
    const colloc = P.linspace(0, P.T, Math.max(2, o.nc | 0));
    const lam = inv ? Math.max(o.lam, A.LAMS[1]) : o.lam;   // the damping is learned only through the equation, so the inverse problem needs λ > 0
    const nets = inv ? [P.net(A.H, 1, true)] : [P.net(A.H, 1, false), P.net(A.H, 1, false)];
    return { problem: inv ? 'inv' : 'fwd', data, colloc, k: ext ? ext.k : P.K, c: P.C, ic: !ext, ext: !!ext, lam, nets };
  };
  // the loss options of network i (A, the data-only network of the forward problem, has λ = 0)
  A.opts = (R, i) => ({ data: R.data, colloc: R.colloc, k: R.k, c: R.c, ic: R.ic, lam: R.problem === 'fwd' && i === 0 ? 0 : R.lam });
  // n Adam steps of every network (stops at A.STEPS); returns the steps done
  A.train = function (R, n) {
    let done = 0;
    for (; done < n && R.nets[0].it < A.STEPS; done++) R.nets.forEach((net, i) => P.step(net, A.opts(R, i)));
    return done;
  };
  A.finished = R => R.nets[0].it >= A.STEPS;
  // the parts of the loss now: L = Ld + λ (Lr + Lic)
  A.terms = function (net, R, i) {
    const o = A.opts(R, i == null ? 1 : i), lg = P.lossGrad(net, Object.assign({}, o, { lam: o.lam > 0 ? o.lam : 1 }));
    return { Ld: lg.Ld, Lr: lg.Lr, Lic: o.ic ? lg.Lic : 0, lam: o.lam, L: lg.Ld + o.lam * (lg.Lr + (o.ic ? lg.Lic : 0)) };
  };
  // the network and its equation residual at one time
  A.at = function (net, t, R) {
    const [u, du, d2] = P.evalNet(net, t), c = net.cc == null ? R.c : net.cc;
    return { t, u, du, d2, c, k: R.k, r: (d2 + c * du + R.k * u) / R.k };
  };
  A.dataRMSE = function (net, data) {
    let s = 0;
    for (let i = 0; i < data.t.length; i++) { const e = P.evalNet(net, data.t[i])[0] - data.u[i]; s += e * e; }
    return Math.sqrt(s / Math.max(1, data.t.length));
  };
  A.exactRMSE = net => P.error(net);
  A.truth = t => P.truth(t);

  /* your table: rows of (time, displacement). Sorted by time; time shifted to start at 0 and divided by its span S, so
     it runs over [0, 1]; displacement divided by its largest size M. In scaled time τ = (t − t0)/S the equation
     u'' + c u' + k u = 0 becomes u_ττ + (c S) u_τ + (k S²) u = 0, so the lab learns c S and uses k S².
     The stiffness comes from the zero crossings: they are half a period π/ω apart, and k ≈ ω² (the damping shifts it by
     c²/4, small for a lightly damped spring). Returns { t, u, k, S, t0, M, omega, crossings, notes } or { error }. */
  A.prepare = function (tt, uu) {
    const rows = [];
    for (let i = 0; i < tt.length; i++) if (isFinite(tt[i]) && isFinite(uu[i])) rows.push([+tt[i], +uu[i]]);
    rows.sort((a, b) => a[0] - b[0]);
    const notes = [];
    if (rows.length < 6) return { error: 'The lab needs at least 6 rows with a number for time and for displacement.' };
    const t0 = rows[0][0], S = rows[rows.length - 1][0] - t0;
    if (!(S > 0)) return { error: 'Every row has the same time; the time column must run forward.' };
    const M = Math.max(...rows.map(r => Math.abs(r[1])));
    if (!(M > 0)) return { error: 'Every displacement is 0, so there is nothing to fit.' };
    const t = rows.map(r => (r[0] - t0) / S), u = rows.map(r => r[1] / M);
    const z = [];
    for (let i = 1; i < t.length; i++) if (u[i - 1] * u[i] < 0) z.push(t[i - 1] + (t[i] - t[i - 1]) * u[i - 1] / (u[i - 1] - u[i]));
    if (z.length < 3) return { error: `The displacement ${z.length ? `crosses 0 only ${z.length === 1 ? 'once' : 'twice'}` : 'never crosses 0'}. The lab reads the stiffness from the crossings, so it needs a motion that swings through 0 at least three times (equilibrium at 0).` };
    const omega = Math.PI * (z.length - 1) / (z[z.length - 1] - z[0]);
    let k = omega * omega;
    if (k > 1600) { notes.push('The motion swings more than about six times in the window; the small network cannot follow that many, so the stiffness was capped. Use a shorter stretch of time.'); k = 1600; }
    return { t, u, k, S, t0, M, omega, crossings: z.length, notes };
  };
  // the learned scaled damping c S back in the table's units, and the stiffness k S² back too
  A.unscaleC = (cs, S) => cs / S;
  A.unscaleK = (ks, S) => ks / (S * S);
  // a made-up table for "Your data": a spring with other numbers than the lab's (c = 5 per s, k = 400 per s², 0.8 s, 40 rows, noise 0.04)
  A.springCSV = function () {
    const c = 5, k = 400, d = c / 2, w = Math.sqrt(k - d * d), lines = ['time_s,displacement_cm'];
    let a = 11;
    const rnd = () => { a = (a * 16807) % 2147483647; return a / 2147483647; };
    for (let i = 0; i < 40; i++) {
      const t = 0.8 * i / 39, u = 2.5 * Math.exp(-d * t) * (Math.cos(w * t) + (d / w) * Math.sin(w * t)) + 0.04 * (rnd() + rnd() + rnd() - 1.5) * 2;
      lines.push(t.toFixed(4) + ',' + u.toFixed(4));
    }
    return lines.join('\n') + '\n';
  };
  return A;
});
