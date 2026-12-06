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


# ---------- the modes: inside one update (block diagram, "adds up" view) and the race winner ----------

ANAT_CASES = [  # (surface, optimizer, options as JS, steps k to check)
    ("himmelblau", "gd", "{noise: 2, seed: 3}", [1, 7]),
    ("himmelblau", "momentum", "{noise: 2, seed: 3}", [1, 2, 9, 40]),
    ("himmelblau", "nesterov", "{noise: 2, seed: 3}", [1, 2, 9, 40]),
    ("rosenbrock", "adagrad", "{noise: 5, seed: 4}", [1, 3, 25]),
    ("rosenbrock", "rmsprop", "{hp: {rho: 0.8}, noise: 5, seed: 4}", [1, 3, 25]),
    ("linreg", "adam", "{batch: 4, seed: 7, hp: {b1: 0.85, b2: 0.99}}", [1, 2, 13, 60]),
    ("saddle", "newton", "{}", [1, 2, 5]),
    ("beale", "newton", "{}", [1, 3]),
]


def numpy_anatomy(opt, gs, k, lr, hp, H=None, lam=None):
    """Recompute update k from the gradient sequence gs[1..k] alone (gs[0] unused): buffers, direction u, rate r, step d."""
    eps = 1e-8; out = {}
    G = np.array(gs[1:k + 1], float); g = G[-1]; ages = np.arange(k - 1, -1, -1)  # age k − j of g_j
    if opt == "gd":
        out.update(u=g, r=[lr, lr])
    elif opt in ("momentum", "nesterov"):
        v = (hp["mu"] ** ages)[:, None] * G; v = v.sum(0)
        out.update(v=v, u=(g + hp["mu"] * v) if opt == "nesterov" else v, r=[lr, lr])
    elif opt in ("adagrad", "rmsprop"):
        w = np.ones(k) if opt == "adagrad" else (1 - hp["rho"]) * hp["rho"] ** ages
        s = (w[:, None] * G * G).sum(0)
        out.update(s=s, u=g, r=lr / (np.sqrt(s) + eps))
    elif opt == "adam":
        b1, b2 = hp["b1"], hp["b2"]
        m = ((1 - b1) * b1 ** ages)[:, None] * G; m = m.sum(0); v = ((1 - b2) * b2 ** ages)[:, None] * G * G; v = v.sum(0)
        mh, vh = m / (1 - b1 ** k), v / (1 - b2 ** k)
        out.update(m=m, v=v, mh=mh, vh=vh, u=mh, r=lr / (np.sqrt(vh) + eps))
    elif opt == "newton":
        Hd = np.array(H) + lam * np.eye(2)
        out.update(u=np.linalg.solve(Hd, g), r=[lr, lr])
    out["d"] = -np.asarray(out["r"]) * np.asarray(out["u"])
    return out


def test_update_anatomy_matches_numpy(js):
    # every number in the block diagram (buffers, direction, rate, step) recomputed from the path's own gradients
    for surf, opt, o, ks in ANAT_CASES:
        r = js(f"""const S = A.surface('{surf}'); const p = A.run(S, '{opt}', S.start, {max(ks)}, {o});
out = {{gs: p.map(q => q.info ? q.info.g : null), an: {ks}.map(k => A.anatomy('{opt}', p, k))}};""")
        for k, a in zip(ks, r["an"]):
            ref = numpy_anatomy(opt, r["gs"], k, a["lr"], a["hp"], a.get("H"), a.get("lam"))
            for name, val in ref.items():
                close(a[name], val, 1e-9, f"{surf}/{opt} update {k}: {name}")
            close(np.add(a["th0"], a["d"]), a["th1"], 1e-12, f"{surf}/{opt} update {k}: theta before + step = theta after")
            close(a["g"], r["gs"][k], 1e-15, f"{surf}/{opt} update {k}: gradient")


def test_update_parts_add_up(js):
    # the "adds up" view: the parts (one per past gradient, or per eigenvector for Newton) sum to the step,
    # or to AdaGrad's / RMSProp's scale s; each part is recomputed independently
    for surf, opt, o, ks in ANAT_CASES:
        r = js(f"""const S = A.surface('{surf}'); const p = A.run(S, '{opt}', S.start, {max(ks)}, {o});
out = {{gs: p.map(q => q.info ? q.info.g : null), an: {ks}.map(k => A.anatomy('{opt}', p, k))}};""")
        for k, a in zip(ks, r["an"]):
            P = a["parts"]; C = np.array([t["c"] for t in P["terms"]])
            close(C.sum(0), P["total"], 1e-9, f"{surf}/{opt} update {k}: parts add up to the total")
            close(P["total"], a["s"] if opt in ("adagrad", "rmsprop") else a["d"], 1e-12, f"{surf}/{opt} update {k}: total")
            lr, hp = a["lr"], a["hp"]
            if opt == "newton":
                H = np.array(a["H"]); ev, E = np.linalg.eigh(H)
                ref = sum(-lr * (E[:, i] @ a["g"]) / (ev[i] + a["lam"]) * E[:, i] for i in range(2))
                close(ref, a["d"], 1e-9, f"{surf}/newton update {k}: eigen decomposition")
                for t in P["terms"]:  # each part lies along an eigenvector: H c = λ c
                    c = np.array(t["c"]); close(H @ c, t["ev"] * c, 1e-8, f"{surf}/newton update {k}: part along an eigenvector")
                close((H + a["lam"] * np.eye(2)) @ a["u"], a["g"], 1e-10, f"{surf}/newton update {k}: (H + lambda I) u = g")
                continue
            for t in P["terms"]:
                j, gj, age = t["j"], np.array(r["gs"][t["j"]]), k - t["j"]
                if opt == "gd": ref = -lr * gj
                elif opt == "momentum": ref = -lr * hp["mu"] ** age * gj
                elif opt == "nesterov": ref = -lr * ((1 + hp["mu"]) if j == k else hp["mu"] ** (age + 1)) * gj
                elif opt == "adagrad": ref = gj * gj
                elif opt == "rmsprop": ref = (1 - hp["rho"]) * hp["rho"] ** age * gj * gj
                elif opt == "adam": ref = -np.array(a["r"]) * (1 - hp["b1"]) * hp["b1"] ** age / (1 - hp["b1"] ** k) * gj
                close(t["c"], ref, 1e-9, f"{surf}/{opt} update {k}: part from step {j}")
            if opt == "adam":
                w = sum(t["w"] for t in P["terms"])
                assert abs(w - 1) < 1e-12, f"Adam's weights on past gradients add up to {w}, not 1"


def test_race_winner_matches_numpy(js):
    # Guess the winner: the first optimizer within 1e-3 of the lowest loss wins (diverged last; nobody there: lowest loss)
    cases = [("bowl", 60, "{}"), ("rosenbrock", 400, "{}"), ("rastrigin", 200, "{}"), ("himmelblau", 80, "{lrs: {gd: 0.05}}"), ("beale", 150, "{}")]
    for surf, n, extra in cases:
        r = js(f"""const S = A.surface('{surf}'), X = {extra}, keys = Object.keys(A.OPT), paths = {{}};
keys.forEach(k => {{ paths[k] = A.run(S, k, S.start, {n}, {{lr: (X.lrs || {{}})[k] || S.lrs[k]}}); }});
const fmin = Math.min(...S.minima.map(m => S.f(m[0], m[1])));
out = {{fmin, f: Object.fromEntries(keys.map(k => [k, paths[k].map(q => q.f)])), div: Object.fromEntries(keys.map(k => [k, paths[k].diverged || 0])),
  race: A.rank(paths, fmin, {n}, {{by: 'race'}}), loss: A.rank(paths, fmin, {n}, {{by: 'loss'}})}};""")
        fmin, score = r["fmin"], {}
        for k, fs in r["f"].items():
            fs = np.array([float(v) for v in fs]); last = fs[min(n, len(fs) - 1)]
            div = bool(r["div"][k]) and n >= r["div"][k]
            hits = np.nonzero(fs[: n + 1] - fmin < 1e-3)[0]
            score[k] = (1 if div else 0, hits[0] if len(hits) else 1e9, last if np.isfinite(last) else 1e300)
        best = min(score.values())
        want = sorted(k for k, s in score.items() if s[0] == 0 and s[1] == best[1] and (best[1] < 1e9 or abs(s[2] - best[2]) <= 1e-12 * (1 + abs(best[2]))))
        if best[0] == 1: want = []
        assert sorted(r["race"]["winners"]) == want, f"{surf}: winners {r['race']['winners']} vs NumPy {want}"
        order = [row["k"] for row in r["race"]["rows"]]
        assert [score[k] for k in order] == sorted(score[k] for k in order), f"{surf}: race order {order}"
        lo = [row["f"] for row in r["loss"]["rows"]]
        lo = [float(v) if np.isfinite(float(v)) else 1e300 for v in lo]
        assert lo == sorted(lo), f"{surf}: leaderboard not sorted by loss"


def test_shown_rows_and_card_numbers(js):
    # the seven rows of the "adds up" view (five recent parts, the older ones together, the total) and the extra
    # numbers in the Inspector cards: bias-correction factors, damped Hessian, plain gradient step, effective rates
    for surf, opt, o, ks in ANAT_CASES:
        r = js(f"""const S = A.surface('{surf}'); const p = A.run(S, '{opt}', S.start, {max(ks)}, {o});
out = {ks}.map(k => A.anatomy('{opt}', p, k));""")
        for k, a in zip(ks, r):
            P, rows = a["parts"], a["rows"]
            assert len(rows) == 7 and rows[-1]["kind"] == "total", f"{surf}/{opt} update {k}: seven rows ending in the total"
            parts = [x for x in rows[:-1] if x["c"] is not None]
            close(np.sum([x["c"] for x in parts], 0), P["total"], 1e-9, f"{surf}/{opt} update {k}: the rows add up to the total")
            close(rows[-1]["sum"], P["total"], 1e-9, f"{surf}/{opt} update {k}: 'sum of the rows'")
            terms = P["terms"]
            if P["kind"] != "eigen" and len(terms) > 5:
                old = rows[5]; rest = terms[5:]
                close(old["c"], np.sum([t["c"] for t in rest], 0), 1e-12, f"{surf}/{opt} update {k}: older row")
                assert old["n"] == len(rest) == k - 5 and old["j0"] == k - 5 and old["j1"] == 1, f"{surf}/{opt} update {k}: older row covers steps 1 to k-5"
                close(old["w"], sum(t["w"] for t in rest), 1e-12, f"{surf}/{opt} update {k}: older weights")
                hp = a["hp"]; ages = np.arange(5, k)
                ref_w = {"momentum": hp.get("mu", 0) ** ages, "nesterov": hp.get("mu", 0) ** (ages + 1), "adagrad": np.ones(len(ages)),
                         "rmsprop": (1 - hp.get("rho", 0)) * hp.get("rho", 0) ** ages, "adam": (1 - hp.get("b1", 0)) * hp.get("b1", 0) ** ages / (1 - hp.get("b1", 0) ** k)}
                if opt in ref_w: close(old["w"], ref_w[opt].sum(), 1e-10, f"{surf}/{opt} update {k}: older weights vs NumPy")
            for i, x in enumerate(rows[:min(5, len(terms))]):
                close(x["c"], terms[i]["c"], 0 + 1e-15, f"{surf}/{opt} update {k}: row {i}")
            g, d, lr = np.array(a["g"]), np.array(a["d"]), a["lr"]
            close(a["gdStep"], -lr * g, 1e-14, f"{surf}/{opt} update {k}: plain gradient step")
            close([e if e is not None else 0 for e in a["eff"]], [-d[i] / g[i] if abs(g[i]) > 1e-12 else 0 for i in range(2)], 1e-12, f"{surf}/{opt} update {k}: effective rate")
            close(a["len"], np.linalg.norm(d), 1e-14, "step length"); close(a["gnorm"], np.linalg.norm(g), 1e-14, "gradient length")
            close(a["df"], a["f1"] - a["f0"], 1e-14, "loss change")
            if opt == "adam":
                close([a["c1"], a["c2"]], [1 - a["hp"]["b1"] ** k, 1 - a["hp"]["b2"] ** k], 1e-14, f"{surf}/adam update {k}: bias-correction factors")
            if opt == "newton":
                Hd = np.array(a["H"]) + a["lam"] * np.eye(2)
                close(a["Hd"], Hd, 1e-14, f"{surf}/newton update {k}: H + lambda I")
                close(a["minEig"], np.linalg.eigvalsh(Hd).min(), 1e-9, f"{surf}/newton update {k}: smallest eigenvalue of H + lambda I")
                assert a["minEig"] > 0, f"{surf}/newton update {k}: H + lambda I must be positive definite"
