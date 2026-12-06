"""Optimizer arena (site/js/play/optimize-algo.js): update rules against an independent NumPy implementation of
the PyTorch formulas, surfaces against finite differences, and closed forms."""
import numpy as np

SURFS = ["bowl", "rosenbrock", "beale", "himmelblau", "saddle", "rastrigin", "linreg"]


def close(a, b, tol, what):
    a, b = np.asarray(a, float), np.asarray(b, float)
    err = np.max(np.abs(a - b) / (1 + np.abs(b)))
    assert err < tol, f"{what}: max relative difference {err:.2e} (tolerance {tol:g})"


def test_gradients_and_hessians_by_finite_differences(js):
    r = js(f"""
const pts = [[0.3, -0.7], [1.1, 0.4], [-0.6, 1.3], [0.05, 0.9]], h = 1e-5;
out = {SURFS}.map(k => {{ const S = A.surface(k, {{kappa: 7, theta: 0.4}}); return pts.map(([x, y]) => {{
  const g = S.g(x, y), H = S.h(x, y);
  const fd = [(S.f(x + h, y) - S.f(x - h, y)) / (2 * h), (S.f(x, y + h) - S.f(x, y - h)) / (2 * h)];
  const gx = [(S.g(x + h, y)[0] - S.g(x - h, y)[0]) / (2 * h), (S.g(x, y + h)[0] - S.g(x, y - h)[0]) / (2 * h)];
  const gy = [(S.g(x + h, y)[1] - S.g(x - h, y)[1]) / (2 * h), (S.g(x, y + h)[1] - S.g(x, y - h)[1]) / (2 * h)];
  return {{ g, fd, H, fdH: [gx, gy] }}; }}); }});""")
    for k, rows in zip(SURFS, r):
        for p in rows:
            close(p["g"], p["fd"], 1e-6, f"{k} gradient")
            close(p["H"], p["fdH"], 1e-5, f"{k} Hessian")


def test_minima_have_zero_gradient(js):
    r = js("out = Object.keys(A.SURF).map(k => { const S = A.surface(k, {kappa: 10}); return S.minima.map(m => S.g(m[0], m[1])); });")
    for k, gs in zip(SURFS, r):
        for g in gs:
            assert np.max(np.abs(g)) < 1e-4, f"{k}: gradient {g} at a listed minimum"


def numpy_run(opt, f_grad, x0, n, lr, hp):
    """Independent implementation of torch.optim update rules (SGD+momentum/nesterov, Adagrad, RMSprop, Adam)."""
    x = np.array(x0, float); m = np.zeros(2); v = np.zeros(2); s = np.zeros(2); out = [x.copy()]
    for t in range(1, n + 1):
        g = np.array(f_grad(*x))
        if opt == "gd":
            x = x - lr * g
        elif opt in ("momentum", "nesterov"):
            m = g.copy() if t == 1 else hp["mu"] * m + g
            x = x - lr * ((g + hp["mu"] * m) if opt == "nesterov" else m)
        elif opt == "adagrad":
            s = s + g * g; x = x - lr * g / (np.sqrt(s) + 1e-8)
        elif opt == "rmsprop":
            s = hp["rho"] * s + (1 - hp["rho"]) * g * g; x = x - lr * g / (np.sqrt(s) + 1e-8)
        elif opt == "adam":
            m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
            mh = m / (1 - 0.9 ** t); vh = v / (1 - 0.999 ** t)
            x = x - lr * mh / (np.sqrt(vh) + 1e-8)
        out.append(x.copy())
    return np.array(out)


def himmel_grad(x, y):
    return [4 * x * (x * x + y - 11) + 2 * (x + y * y - 7), 2 * (x * x + y - 11) + 4 * y * (x + y * y - 7)]


def test_update_rules_match_numpy_reference(js):
    hp = {"mu": 0.9, "rho": 0.9}
    for opt, lr in [("gd", 0.01), ("momentum", 0.003), ("nesterov", 0.003), ("adagrad", 0.5), ("rmsprop", 0.05), ("adam", 0.1)]:
        r = js(f"const S = A.surface('himmelblau'); out = A.run(S, '{opt}', [-0.3, -0.9], 60, {{lr: {lr}}}).map(p => p.x);")
        ref = numpy_run(opt, himmel_grad, [-0.3, -0.9], 60, lr, hp)
        close(r, ref, 1e-9, opt)


def test_adam_first_step_is_bias_corrected(js):
    # with a constant gradient g, the bias-corrected moments equal g and g² from step 1, so the step is lr·g/(|g|+eps)
    r = js("""const st = {}, info = A.step('adam', [0, 0], [0.3, -2], st, {b1: 0.9, b2: 0.999, eps: 1e-8}, 0.1);
const st2 = {}; A.step('adam', [0, 0], [0.3, -2], st2, {b1: 0.9, b2: 0.999, eps: 1e-8}, 0.1); const i2 = A.step('adam', [0, 0], [0.3, -2], st2, {b1: 0.9, b2: 0.999, eps: 1e-8}, 0.1);
out = {mh: info.mh, vh: info.vh, d: info.d, mh2: i2.mh, vh2: i2.vh};""")
    close(r["mh"], [0.3, -2], 1e-12, "m-hat at t=1"); close(r["vh"], [0.09, 4], 1e-12, "v-hat at t=1")
    close(r["mh2"], [0.3, -2], 1e-12, "m-hat at t=2"); close(r["vh2"], [0.09, 4], 1e-12, "v-hat at t=2")
    close(r["d"], [-0.1 * 0.3 / (0.3 + 1e-8), 0.1 * 2 / (2 + 1e-8)], 1e-12, "first Adam step")


def test_gradient_descent_on_quadratic_closed_form(js):
    # on f = ½ xᵀHx, gradient descent gives x_k = (I − ηH)^k x_0; Newton reaches the minimum in one step
    r = js("""const S = A.surface('bowl', {kappa: 9, theta: 0.3}); const H = S.h();
out = {H, gd: A.run(S, 'gd', [-2, 1], 25, {lr: 0.2}).map(p => p.x), nt: A.run(S, 'newton', [-2, 1], 1, {lr: 1, hp: {damp: 0}}).map(p => p.x)};""")
    H = np.array(r["H"]); x0 = np.array([-2, 1.0]); P = np.eye(2) - 0.2 * H
    ref = [np.linalg.matrix_power(P, k) @ x0 for k in range(26)]
    close(r["gd"], ref, 1e-10, "gradient descent iterates")
    close(r["nt"][1], [0, 0], 1e-10, "one Newton step")
    ev = np.linalg.eigvalsh(H); assert abs(ev.max() / ev.min() - 9) < 1e-9, f"condition number {ev.max() / ev.min()}"


def test_minibatch_gradient_is_unbiased(js):
    # the full-batch gradient equals the mean of the per-point gradients, and the minimum solves the normal equations
    r = js("""const S = A.surface('linreg'), w = 0.4, b = -0.2;
const per = A.REG.X.map((_, i) => A.regGrad(A.regMoments([i]), w, b));
out = {full: S.g(w, b), mean: [0, 1].map(j => per.reduce((s, g) => s + g[j], 0) / per.length), X: A.REG.X, Y: A.REG.Y, min: S.minima[0]};""")
    close(r["full"], r["mean"], 1e-12, "full gradient vs mean of per-point gradients")
    X = np.c_[r["X"], np.ones(len(r["X"]))]; beta = np.linalg.lstsq(X, r["Y"], rcond=None)[0]
    close(r["min"], beta, 1e-10, "least-squares minimum")


def test_damped_newton_goes_downhill_at_a_saddle(js):
    r = js("""const S = A.surface('saddle'); const p = A.run(S, 'newton', [0.5, 0.05], 1, {}); out = {f0: p[0].f, f1: p[1].f, lam: p[1].info.lam};""")
    assert r["f1"] < r["f0"], f"damped Newton step should decrease f: {r['f0']} -> {r['f1']}"
    assert r["lam"] > 0.9, f"damping should exceed the negative curvature, got {r['lam']}"
