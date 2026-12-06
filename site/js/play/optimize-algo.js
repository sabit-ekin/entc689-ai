/* Optimizer arena: loss surfaces and optimizers, with no DOM (tested in node by tools/check_playgrounds.py).
   Update rules follow the PyTorch documentation (torch.optim.SGD with momentum/nesterov, Adagrad, RMSprop, Adam),
   so the numbers the Inspector shows are the ones a deep-learning library would compute. */
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const A = factory(node ? require('./pgmath.js') : root.PGM);
  if (node) module.exports = A; else (root.PGA = root.PGA || {}).optimize = A;
})(typeof self !== 'undefined' ? self : this, function (M) {
  'use strict';

  /* ---------- surfaces: f, gradient, Hessian ---------- */
  // a linear-regression loss L(w, b) = mean((w x_i + b − y_i)²) on 40 seeded points: the only surface with a real
  // minibatch gradient (stochastic gradient descent samples a batch of points each step)
  const REG = (() => { const r = M.rng(11), X = [], Y = []; for (let i = 0; i < 40; i++) { const x = 4 * r() - 2; X.push(x); Y.push(1.5 * x - 0.8 + 0.6 * r.normal()); } return { X, Y }; })();
  function regMoments(idx) {
    let sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0; const n = idx.length;
    for (const i of idx) { const x = REG.X[i], y = REG.Y[i]; sx += x; sy += y; sxx += x * x; sxy += x * y; syy += y * y; }
    return { sx: sx / n, sy: sy / n, sxx: sxx / n, sxy: sxy / n, syy: syy / n };
  }
  const ALL = REG.X.map((_, i) => i), RM = regMoments(ALL);
  const regLoss = (m, w, b) => w * w * m.sxx + 2 * w * b * m.sx + b * b - 2 * w * m.sxy - 2 * b * m.sy + m.syy;
  const regGrad = (m, w, b) => [2 * (w * m.sxx + b * m.sx - m.sxy), 2 * (w * m.sx + b - m.sy)];

  function bowl(kappa, theta) {
    // f = ½ (u² + κ v²) / κ^0.5 in coordinates rotated by θ: condition number κ (ratio of the curvatures)
    const c = Math.cos(theta), s = Math.sin(theta), a = 1, b = kappa, sc = 1 / Math.sqrt(kappa);
    const H = [[sc * (a * c * c + b * s * s), sc * (a - b) * c * s], [sc * (a - b) * c * s, sc * (a * s * s + b * c * c)]];
    return {
      f: (x, y) => 0.5 * (H[0][0] * x * x + 2 * H[0][1] * x * y + H[1][1] * y * y),
      g: (x, y) => [H[0][0] * x + H[0][1] * y, H[0][1] * x + H[1][1] * y],
      h: () => H
    };
  }
  const SURF = {
    bowl: { name: 'Narrow valley (quadratic)', box: { x0: -3, x1: 3, y0: -2, y1: 2 }, start: [-2.6, 1.4], minima: [[0, 0]], lrs: { gd: 0.3, momentum: 0.03, nesterov: 0.03, adagrad: 1, rmsprop: 0.1, adam: 0.2, newton: 1 }, params: true,
      note: 'A quadratic bowl whose curvatures differ by the condition number κ. Plain gradient descent zig-zags across the narrow direction; momentum and adaptive methods fix that in different ways.' },
    rosenbrock: { name: 'Rosenbrock banana', box: { x0: -2, x1: 2, y0: -1, y1: 3 }, start: [-1.5, 2.5], minima: [[1, 1]], lrs: { gd: 0.001, momentum: 0.0005, nesterov: 0.0005, adagrad: 0.5, rmsprop: 0.01, adam: 0.05, newton: 1 },
      f: (x, y) => (1 - x) ** 2 + 100 * (y - x * x) ** 2,
      g: (x, y) => [-2 * (1 - x) - 400 * x * (y - x * x), 200 * (y - x * x)],
      h: (x, y) => [[2 - 400 * (y - x * x) + 800 * x * x, -400 * x], [-400 * x, 200]],
      note: 'f = (1 − x)² + 100(y − x²)². Finding the curved valley is easy; following it to the minimum at (1, 1) is hard because the valley floor is almost flat.' },
    beale: { name: 'Beale', box: { x0: -4.5, x1: 4.5, y0: -4.5, y1: 4.5 }, start: [0.7, 1.4], minima: [[3, 0.5]], lrs: { gd: 0.0005, momentum: 0.0001, nesterov: 0.0001, adagrad: 0.3, rmsprop: 0.01, adam: 0.05, newton: 1 },
      f: (x, y) => (1.5 - x + x * y) ** 2 + (2.25 - x + x * y * y) ** 2 + (2.625 - x + x * y ** 3) ** 2,
      g: (x, y) => { const a = 1.5 - x + x * y, b = 2.25 - x + x * y * y, c = 2.625 - x + x * y ** 3; return [2 * a * (y - 1) + 2 * b * (y * y - 1) + 2 * c * (y ** 3 - 1), 2 * a * x + 4 * b * x * y + 6 * c * x * y * y]; },
      h: (x, y) => { const a = 1.5 - x + x * y, b = 2.25 - x + x * y * y, c = 2.625 - x + x * y ** 3; const hxx = 2 * (y - 1) ** 2 + 2 * (y * y - 1) ** 2 + 2 * (y ** 3 - 1) ** 2; const hxy = 2 * x * (y - 1) + 2 * a + 4 * x * y * (y * y - 1) + 4 * b * y + 6 * x * y * y * (y ** 3 - 1) + 6 * c * y * y; const hyy = 2 * x * x + 8 * x * x * y * y + 4 * b * x + 18 * x * x * y ** 4 + 12 * c * x * y; return [[hxx, hxy], [hxy, hyy]]; },
      note: 'Steep walls and flat plateaus: gradients range over many orders of magnitude, so a single learning rate is either too small on the plateau or too large near the walls. Minimum at (3, 0.5).' },
    himmelblau: { name: 'Himmelblau (four minima)', box: { x0: -5, x1: 5, y0: -5, y1: 5 }, start: [-0.3, -0.9], minima: [[3, 2], [-2.805118, 3.131312], [-3.779310, -3.283186], [3.584428, -1.848126]], lrs: { gd: 0.01, momentum: 0.003, nesterov: 0.003, adagrad: 0.5, rmsprop: 0.05, adam: 0.1, newton: 1 },
      f: (x, y) => (x * x + y - 11) ** 2 + (x + y * y - 7) ** 2,
      g: (x, y) => [4 * x * (x * x + y - 11) + 2 * (x + y * y - 7), 2 * (x * x + y - 11) + 4 * y * (x + y * y - 7)],
      h: (x, y) => [[12 * x * x + 4 * y - 42, 4 * x + 4 * y], [4 * x + 4 * y, 4 * x + 12 * y * y - 26]],
      note: 'Four equally good minima. Which one an optimizer reaches depends on where it starts and on its momentum: drag the start point and watch them split.' },
    saddle: { name: 'Saddle point', box: { x0: -2, x1: 2, y0: -2, y1: 2 }, start: [-1.8, 0.002], minima: [[0, 1], [0, -1]], lrs: { gd: 0.1, momentum: 0.03, nesterov: 0.03, adagrad: 0.3, rmsprop: 0.03, adam: 0.05, newton: 1 },
      f: (x, y) => 0.5 * x * x + 0.25 * y ** 4 - 0.5 * y * y,
      g: (x, y) => [x, y ** 3 - y],
      h: (x, y) => [[1, 0], [0, 3 * y * y - 1]],
      note: 'f = x²/2 + y⁴/4 − y²/2 has a saddle at the origin and minima at (0, ±1). Starting almost on the ridge, plain gradient descent lingers near the saddle; noise and momentum escape faster. Pure Newton\'s method would jump to the saddle (the Hessian is not positive definite there); the damped version here adds λI to make every step go downhill.' },
    rastrigin: { name: 'Rastrigin (many local minima)', box: { x0: -5.12, x1: 5.12, y0: -5.12, y1: 5.12 }, start: [-4.3, 3.6], minima: [[0, 0]], lrs: { gd: 0.002, momentum: 0.001, nesterov: 0.001, adagrad: 0.3, rmsprop: 0.02, adam: 0.05, newton: 1 },
      f: (x, y) => 20 + x * x - 10 * Math.cos(2 * Math.PI * x) + y * y - 10 * Math.cos(2 * Math.PI * y),
      g: (x, y) => [2 * x + 20 * Math.PI * Math.sin(2 * Math.PI * x), 2 * y + 20 * Math.PI * Math.sin(2 * Math.PI * y)],
      h: (x, y) => [[2 + 40 * Math.PI * Math.PI * Math.cos(2 * Math.PI * x), 0], [0, 2 + 40 * Math.PI * Math.PI * Math.cos(2 * Math.PI * y)]],
      note: 'An egg-crate of local minima around one global minimum at the origin. Every local method gets trapped somewhere; this is why random restarts and noise matter in non-convex problems.' },
    linreg: { name: 'Linear regression loss (minibatches)', box: { x0: -2, x1: 4, y0: -3, y1: 2 }, start: [-1.5, 1.5], minima: null, lrs: { gd: 0.1, momentum: 0.03, nesterov: 0.03, adagrad: 0.5, rmsprop: 0.03, adam: 0.1, newton: 1 }, stochastic: true,
      f: (w, b) => regLoss(RM, w, b), g: (w, b) => regGrad(RM, w, b), h: () => [[2 * RM.sxx, 2 * RM.sx], [2 * RM.sx, 2]],
      note: 'The mean squared error of a line y = w x + b on 40 points, as a function of the two parameters w and b. With a batch size below 40, each step uses the gradient of a random minibatch: stochastic gradient descent.' }
  };
  (() => { const H = SURF.linreg.h(), det = H[0][0] * H[1][1] - H[0][1] ** 2; const g0 = regGrad(RM, 0, 0); SURF.linreg.minima = [[-(H[1][1] * g0[0] - H[0][1] * g0[1]) / det, -(-H[0][1] * g0[0] + H[0][0] * g0[1]) / det]]; })();
  function surface(key, o) {
    o = o || {};
    const s = SURF[key];
    if (key === 'bowl') { const b = bowl(o.kappa || 10, o.theta == null ? 0.5 : o.theta); return Object.assign({ key }, s, b); }
    return Object.assign({ key }, s);
  }

  /* ---------- optimizers ---------- */
  const OPT = {
    gd: { name: 'Gradient descent', short: 'GD', hp: {} },
    momentum: { name: 'Momentum', short: 'Momentum', hp: { mu: 0.9 } },
    nesterov: { name: 'Nesterov momentum', short: 'Nesterov', hp: { mu: 0.9 } },
    adagrad: { name: 'AdaGrad', short: 'AdaGrad', hp: { eps: 1e-8 } },
    rmsprop: { name: 'RMSProp', short: 'RMSProp', hp: { rho: 0.9, eps: 1e-8 } },
    adam: { name: 'Adam', short: 'Adam', hp: { b1: 0.9, b2: 0.999, eps: 1e-8 } },
    newton: { name: 'Newton\'s method', short: 'Newton', hp: { damp: 1e-3 } }
  };
  // one step of optimizer `key` from θ with gradient g (and Hessian H for Newton). state is updated in place.
  // returns the step taken and the intermediate quantities (for the Inspector)
  function step(key, th, g, st, hp, lr, H) {
    const t = (st.t = (st.t || 0) + 1), d = [0, 0], info = { t, g: g.slice() };
    if (key === 'gd') { for (let i = 0; i < 2; i++) d[i] = -lr * g[i]; }
    else if (key === 'momentum' || key === 'nesterov') {
      const mu = hp.mu, v = st.v || (st.v = [0, 0]);
      info.vPrev = v.slice();
      for (let i = 0; i < 2; i++) v[i] = t === 1 ? g[i] : mu * v[i] + g[i];   // PyTorch: the buffer starts at the first gradient
      info.v = v.slice();
      for (let i = 0; i < 2; i++) d[i] = -lr * (key === 'nesterov' ? g[i] + mu * v[i] : v[i]);
    } else if (key === 'adagrad') {
      const s = st.s || (st.s = [0, 0]);
      for (let i = 0; i < 2; i++) { s[i] += g[i] * g[i]; d[i] = -lr * g[i] / (Math.sqrt(s[i]) + hp.eps); }
      info.s = s.slice();
    } else if (key === 'rmsprop') {
      const s = st.s || (st.s = [0, 0]);
      for (let i = 0; i < 2; i++) { s[i] = hp.rho * s[i] + (1 - hp.rho) * g[i] * g[i]; d[i] = -lr * g[i] / (Math.sqrt(s[i]) + hp.eps); }
      info.s = s.slice();
    } else if (key === 'adam') {
      const m = st.m || (st.m = [0, 0]), v = st.v || (st.v = [0, 0]), mh = [0, 0], vh = [0, 0];
      for (let i = 0; i < 2; i++) {
        m[i] = hp.b1 * m[i] + (1 - hp.b1) * g[i]; v[i] = hp.b2 * v[i] + (1 - hp.b2) * g[i] * g[i];
        mh[i] = m[i] / (1 - Math.pow(hp.b1, t)); vh[i] = v[i] / (1 - Math.pow(hp.b2, t));
        d[i] = -lr * mh[i] / (Math.sqrt(vh[i]) + hp.eps);
      }
      Object.assign(info, { m: m.slice(), v: v.slice(), mh, vh });
    } else if (key === 'newton') {
      // damped Newton: solve (H + λI) d = −g, raising λ until H + λI is positive definite (so the step goes downhill)
      let lam = hp.damp, Hd;
      const ev = M.eigSym(H).values;
      if (ev[1] <= 0) lam = -ev[1] + Math.max(hp.damp, 0.1 * Math.abs(ev[0]) + 1e-6);
      Hd = [[H[0][0] + lam, H[0][1]], [H[1][0], H[1][1] + lam]];
      const s = M.solve(Hd, g);
      d[0] = -lr * s[0]; d[1] = -lr * s[1];
      Object.assign(info, { H, lam, eig: ev, newtonDir: [-s[0], -s[1]] });
    }
    info.d = d;
    return info;
  }

  // run optimizer key on surface S from start for n steps. o: { lr, hp, noise, batch, seed }
  function run(S, key, start, n, o) {
    o = o || {};
    const hp = Object.assign({}, OPT[key].hp, o.hp || {}), lr = o.lr == null ? S.lrs[key] : o.lr;
    const r = M.rng(o.seed || 1), st = {}, path = [{ x: start.slice(), f: S.f(start[0], start[1]) }];
    let th = start.slice();
    for (let k = 0; k < n; k++) {
      let g, batch = null;
      if (S.stochastic && o.batch && o.batch < REG.X.length) {
        batch = r.shuffle(ALL.slice()).slice(0, o.batch).sort((a, b) => a - b);
        g = regGrad(regMoments(batch), th[0], th[1]);
      } else g = S.g(th[0], th[1]);
      if (o.noise) g = [g[0] + o.noise * r.normal(), g[1] + o.noise * r.normal()];
      const H = key === 'newton' ? (S.stochastic && batch ? (m => [[2 * m.sxx, 2 * m.sx], [2 * m.sx, 2]])(regMoments(batch)) : S.h(th[0], th[1])) : null;
      const info = step(key, th, g, st, hp, lr, H);
      info.batch = batch; info.lr = lr; info.hp = hp;
      th = [th[0] + info.d[0], th[1] + info.d[1]];
      const f = S.f(th[0], th[1]);
      path.push({ x: th.slice(), f, info });
      if (!isFinite(f) || Math.abs(th[0]) > 1e6 || Math.abs(th[1]) > 1e6) { path.diverged = k + 1; break; }
    }
    return path;
  }

  return { SURF, OPT, surface, step, run, REG, regMoments, regLoss, regGrad };
});
