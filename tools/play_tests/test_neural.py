"""Neural network lab (site/js/play/neural-algo.js) against NumPy: forward pass, gradients by central finite
differences (every activation, with L2), PyTorch's SGD / momentum / Adam formulas, the numbers the Inspector
shows (neuron terms, edge record, backprop phases), initial weight variances, XOR training and inverted dropout;
the explain modes: the output sum that adds up (Detective), one gradient step on one example (Storyteller), and the
test split shared by made-up data and tables (Your data)."""
import json
import numpy as np

LEAK = 0.01
ACT = {
    "relu": (lambda z: np.maximum(z, 0), lambda z: (z > 0).astype(float)),
    "leaky": (lambda z: np.where(z > 0, z, LEAK * z), lambda z: np.where(z > 0, 1.0, LEAK)),
    "tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
    "sigmoid": (lambda z: 1 / (1 + np.exp(-z)), lambda z: (1 / (1 + np.exp(-z))) * (1 - 1 / (1 + np.exp(-z)))),
    "linear": (lambda z: z, lambda z: np.ones_like(z)),
}


def close(a, b, tol, what):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, f"{what}: shapes {a.shape} vs {b.shape}"
    err = np.max(np.abs(a - b)) if a.size else 0.0
    assert err < tol, f"{what}: max difference {err:.2e} (tolerance {tol:g})"


def mats(net):
    """weights and biases of a JS net as lists of NumPy arrays (index 0 unused, like the JS)."""
    return [None] + [np.array(w, float) for w in net["W"][1:]], [None] + [np.array(b, float) for b in net["b"][1:]]


def np_forward(W, b, act, task, a0):
    f = ACT[act][0]
    L = len(W) - 1
    a, z = [np.array(a0, float)], [None]
    for l in range(1, L + 1):
        zl = W[l] @ a[-1] + b[l]
        z.append(zl)
        a.append((zl if task == "reg" else 1 / (1 + np.exp(-zl))) if l == L else f(zl))
    return a, z


def np_loss(W, b, act, task, F, Y, lam):
    tot = 0.0
    for x, y in zip(F, Y):
        a, z = np_forward(W, b, act, task, x)
        zL = z[-1][0]
        tot += 0.5 * (zL - y) ** 2 if task == "reg" else np.log1p(np.exp(-abs(zL))) + max(0.0, zL) - y * zL
    return tot / len(F) + 0.5 * lam * sum(np.sum(w ** 2) for w in W[1:])


NET = """
function build(act, task, hidden, init, seed, feats) {
  const D = A.makeData({task, data: task === 'reg' ? 'wave' : 'moons', n: 24, noise: 0.2, seed: 3, testFrac: 0});
  const keys = feats || ['x1', 'x2', 'x1x2', 'sin1'];
  const F = D.X.map(x => A.features(x, keys));
  const net = A.createNet({nIn: keys.length, hidden, act, init: init || 'xavier', seed: seed || 5, task});
  // nonzero biases, so no unit sits exactly on the ReLU kink at z = 0 (where the derivative is a convention)
  const r = M.rng(77); net.b.forEach(bl => bl && bl.forEach((_, j) => (bl[j] = 0.2 * r.normal())));
  return {D, F, net};
}
"""


def test_forward_matches_numpy(js):
    for act in ACT:
        for task in ["cls", "reg"]:
            r = js(NET + f"""const {{D, F, net}} = build('{act}', '{task}', [5, 3, 4], 'he', 2);
const cp = A.compile(net, ['x1', 'x2', 'x1x2', 'sin1']);
const fast = D.X.map(x => {{ const o = cp.run(x); return [o].concat(cp.acts.map(v => Array.from(v))); }});
out = {{net, F, a: F.map(x => A.forward(net, x).a), pred: F.map(x => A.predict(net, x)), fast}};""")
            W, b = mats(r["net"])
            for x, aj in zip(r["F"], r["a"]):
                a, _ = np_forward(W, b, act, task, x)
                for l in range(len(a)):
                    close(aj[l], a[l], 1e-12, f"{act}/{task} layer {l}")
            close(r["pred"], [np_forward(W, b, act, task, x)[0][-1][0] for x in r["F"]], 1e-12, f"{act}/{task} prediction")
            for x, fa in zip(r["F"], r["fast"]):   # the drawing evaluator gives the same numbers
                a, _ = np_forward(W, b, act, task, x)
                close(fa[0], a[-1][0], 1e-12, f"{act}/{task} compiled output")
                for l in range(len(a)):
                    close(fa[l + 1], a[l], 1e-12, f"{act}/{task} compiled layer {l}")


def test_gradient_check_every_activation_with_l2(js):
    lam = 0.03
    for act in ACT:
        for task in ["cls", "reg"]:
            r = js(NET + f"""const {{D, F, net}} = build('{act}', '{task}', [4, 3], 'xavier', 7);
const G = A.batchGrad(net, F, D.y, {{l2: {lam}}});
out = {{net, F, y: D.y, g: G.g, gb: G.gb, obj: A.objective(net, F, D.y, {lam})}};""")
            W, b = mats(r["net"])
            F, Y = np.array(r["F"]), np.array(r["y"], float)
            close(r["obj"], np_loss(W, b, act, task, F, Y, lam), 1e-12, f"{act}/{task} objective")
            h = 1e-6
            for l in range(1, len(W)):
                gnum = np.zeros_like(W[l])
                for idx in np.ndindex(W[l].shape):
                    Wp = [w if w is None else w.copy() for w in W]; Wp[l][idx] += h
                    Wm = [w if w is None else w.copy() for w in W]; Wm[l][idx] -= h
                    gnum[idx] = (np_loss(Wp, b, act, task, F, Y, lam) - np_loss(Wm, b, act, task, F, Y, lam)) / (2 * h)
                close(r["g"][l], gnum, 2e-7, f"{act}/{task} dL/dW{l}")
                bnum = np.zeros_like(b[l])
                for j in range(len(b[l])):
                    bp = [v if v is None else v.copy() for v in b]; bp[l][j] += h
                    bm = [v if v is None else v.copy() for v in b]; bm[l][j] -= h
                    bnum[j] = (np_loss(W, bp, act, task, F, Y, lam) - np_loss(W, bm, act, task, F, Y, lam)) / (2 * h)
                close(r["gb"][l], bnum, 2e-7, f"{act}/{task} dL/db{l}")


def torch_like(kind, p, grads, lr, mu=0.9, b1=0.9, b2=0.999, eps=1e-8):
    """PyTorch documentation formulas (torch.optim.SGD with momentum, dampening 0; torch.optim.Adam)."""
    p = p.copy(); buf = np.zeros_like(p); m = np.zeros_like(p); v = np.zeros_like(p); traj = []
    for t, g in enumerate(grads, start=1):
        if kind == "sgd":
            p = p - lr * g
        elif kind == "momentum":
            buf = g.copy() if t == 1 else mu * buf + g
            p = p - lr * buf
        else:
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
            p = p - lr * mh / (np.sqrt(vh) + eps)
        traj.append(p.copy())
    return np.array(traj)


def test_optimizers_follow_pytorch_formulas(js):
    rs = np.random.default_rng(0)
    p0 = rs.normal(size=(3, 2)); b0 = rs.normal(size=3); G = rs.normal(size=(6, 3, 2)); Gb = rs.normal(size=(6, 3))
    for kind, lr in [("sgd", 0.1), ("momentum", 0.05), ("adam", 0.01)]:
        r = js(f"""const net = {{sizes: [2, 3], W: [null, {json.dumps(p0.tolist())}], b: [null, {json.dumps(b0.tolist())}], act: 'linear', task: 'reg'}};
const S = A.optInit(net, '{kind}'), G = {json.dumps(G.tolist())}, Gb = {json.dumps(Gb.tolist())}, traj = [], trajb = [];
G.forEach((g, t) => {{ A.optStep(net, S, [null, g], [null, Gb[t]], {lr}); traj.push(JSON.parse(JSON.stringify(net.W[1]))); trajb.push(net.b[1].slice()); }});
out = {{traj, trajb}};""")
        close(r["traj"], torch_like(kind, p0, G, lr), 1e-12, f"{kind} weights")
        close(r["trajb"], torch_like(kind, b0, Gb, lr), 1e-12, f"{kind} biases")


def test_training_step_and_edge_record(js):
    """one full minibatch step of the trainer equals NumPy (gradient + L2 + optimizer); the Inspector's edge record
    (gradient parts, m, v, m-hat, v-hat, step) is consistent with it."""
    for kind in ["sgd", "momentum", "adam"]:
        r = js(f"""const D = A.makeData({{task: 'cls', data: 'spiral', n: 60, noise: 0.1, seed: 4, testFrac: 0.25}});
const T = A.trainer({{X: D.X, y: D.y, isTest: D.isTest, task: 'cls', feats: ['x1', 'x2', 'x1sq'], hidden: [4, 3], act: 'tanh', init: 'xavier', seed: 3, opt: '{kind}', lr: 0.05, batch: 8, l2: 0.01, drop: 0}});
T.step(); T.step();
const before = JSON.parse(JSON.stringify({{W: T.net.W, b: T.net.b}})), S0 = JSON.parse(JSON.stringify({{m: T.opt.mW, v: T.opt.vW, t: T.opt.t}}));
T.step();
const e = A.edgeInfo(T, 2, 1, 2), e1 = A.edgeInfo(T, 1, 3, 0), after = JSON.parse(JSON.stringify({{W: T.net.W, b: T.net.b}}));
T.set({{opt: '{kind}' === 'adam' ? 'sgd' : 'adam'}});   // a new optimizer has no step to show yet
out = {{before, S0, after, F: T.last.idx.map(i => T.F[i]), y: T.last.idx.map(i => D.y[i]), e, e1, fresh: A.edgeInfo(T, 2, 1, 2)}};""")
        W, b = mats(r["before"]); Wa, _ = mats(r["after"])
        assert r["fresh"]["ready"] is False, f"{kind}: after switching the optimizer the edge record must wait for a step"
        F, Y = np.array(r["F"]), np.array(r["y"], float)
        # NumPy gradient of the batch objective (finite differences of the independent loss)
        h = 1e-6
        for (l, j, i), e in [((2, 1, 2), r["e"]), ((1, 3, 0), r["e1"])]:
            Wp = [w if w is None else w.copy() for w in W]; Wp[l][j, i] += h
            Wm = [w if w is None else w.copy() for w in W]; Wm[l][j, i] -= h
            g = (np_loss(Wp, b, "tanh", "cls", F, Y, 0.01) - np_loss(Wm, b, "tanh", "cls", F, Y, 0.01)) / (2 * h)
            close(e["g"], g, 1e-7, f"{kind} edge gradient W{l}[{j},{i}]")
            close(e["l2part"], 0.01 * W[l][j, i], 1e-14, f"{kind} L2 part")
            close(e["wBefore"], W[l][j, i], 1e-14, f"{kind} weight before")
            close(e["w"], Wa[l][j, i], 1e-14, f"{kind} weight after")
            close(e["wBefore"] - e["step"], e["w"], 1e-14, f"{kind} w_before - step = w")
            if kind == "sgd":
                close(e["step"], 0.05 * g, 1e-8, "SGD step")
            if kind == "momentum":
                close(e["uPrev"], r["S0"]["m"][l][j][i], 1e-12, "momentum buffer before")
                close(e["u"], 0.9 * e["uPrev"] + e["g"], 1e-14, "momentum buffer")
                close(e["step"], 0.05 * e["u"], 1e-14, "momentum step")
            if kind == "adam":
                t = e["t"]; assert t == 3, f"Adam step count {t}"
                close(e["mPrev"], r["S0"]["m"][l][j][i], 1e-12, "Adam m before")
                close(e["vPrev"], r["S0"]["v"][l][j][i], 1e-12, "Adam v before")
                m = 0.9 * e["mPrev"] + 0.1 * g; v = 0.999 * e["vPrev"] + 0.001 * g * g
                close([e["m"], e["v"]], [m, v], 1e-9, "Adam m, v")
                close([e["mhat"], e["vhat"]], [m / (1 - 0.9 ** 3), v / (1 - 0.999 ** 3)], 1e-9, "Adam bias correction")
                close(e["step"], 0.05 * e["mhat"] / (np.sqrt(e["vhat"]) + 1e-8), 1e-12, "Adam step")


def test_inspector_neuron_terms_and_backprop_phases(js):
    for act in ["relu", "tanh", "sigmoid"]:
        r = js(NET + f"""const {{D, F, net}} = build('{act}', 'cls', [4, 3], 'he', 11);
const x = F[5], c = A.forward(net, x), P = A.phases(net, x, D.y[5]);
out = {{net, x, y: D.y[5], nt: A.neuronTerms(net, c, 2, 1), list: P.list}};""")
        W, b = mats(r["net"]); x = np.array(r["x"]); y = r["y"]
        a, z = np_forward(W, b, act, "cls", x)
        nt = r["nt"]
        close([t["prod"] for t in nt["terms"]], W[2][1] * a[1], 1e-14, f"{act} terms w_i a_i")
        close(sum(t["prod"] for t in nt["terms"]) + nt["b"], z[2][1], 1e-12, f"{act} z = sum + b")
        close(nt["a"], a[2][1], 1e-14, f"{act} activation")
        # backward by hand: delta_L = yhat - y; delta_l = (W^T delta) * f'(z)
        df = ACT[act][1]
        d = {3: np.array([a[3][0] - y])}
        d[2] = (W[3].T @ d[3]) * df(z[2]); d[1] = (W[2].T @ d[2]) * df(z[1])
        bw = {p["l"]: p for p in r["list"] if p["type"] == "bwd"}
        loss = [p for p in r["list"] if p["type"] == "loss"][0]
        close(loss["delta"], d[3], 1e-14, f"{act} output delta")
        close(loss["loss"], np.log1p(np.exp(-abs(z[3][0]))) + max(0, z[3][0]) - y * z[3][0], 1e-12, f"{act} loss")
        for l in (2, 1):
            close(bw[l]["delta"], d[l], 1e-12, f"{act} delta layer {l}")
            close(bw[l]["back"], W[l + 1].T @ d[l + 1], 1e-12, f"{act} W^T delta layer {l}")
        gr = [p for p in r["list"] if p["type"] == "grad"][0]["grads"]
        for l in (1, 2, 3):
            close(gr[l], np.outer(d[l], a[l - 1]), 1e-12, f"{act} per-example gradient W{l}")
        fw = [p for p in r["list"] if p["type"] == "fwd"]
        assert [p["l"] for p in fw] == [1, 2, 3], "one forward phase per layer"


def test_initial_weight_variances(js):
    r = js("""const r = M.rng(9), out2 = {};
for (const k of ['xavier', 'he', 'small', 'large', 'zeros']) out2[k] = A.initWeights(300, 200, k, r);
out = out2;""")
    want = {"xavier": 2 / 500, "he": 2 / 300, "small": 1e-4, "large": 2.25}
    for k, v in want.items():
        w = np.array(r[k])
        assert w.shape == (200, 300), f"{k}: shape {w.shape}"
        assert abs(w.var() / v - 1) < 0.03, f"{k}: variance {w.var():.4g}, expected {v:.4g}"
        assert abs(w.mean()) < 0.02 * np.sqrt(v) * 10, f"{k}: mean {w.mean():.3g} should be near 0"
    assert np.all(np.array(r["zeros"]) == 0), "zeros init"


def test_xor_2_4_1_tanh_reaches_100_percent(js):
    # full-batch Adam is deterministic and smooth: 100% by step 291 with this seed, and it stays there.
    # Minibatches of 10 get there too (step 186 with seed 2), but then jitter around the points next to the axes.
    r = js("""const D = M.data2d('xor', {n: 200, noise: 0, seed: 1}), none = D.X.map(() => false);
const run = (batch, seed, steps) => { const T = A.trainer({X: D.X, y: D.y, isTest: none, task: 'cls', feats: ['x1', 'x2'], hidden: [4], act: 'tanh', init: 'xavier', seed, opt: 'adam', lr: batch === 200 ? 0.05 : 0.03, batch, l2: 0, drop: 0});
  let first = -1; for (let k = 1; k <= steps; k++) { T.step(); if (first < 0 && T.scores().train === 1) first = k; } return {first, final: T.scores().train, loss: T.losses().train, sizes: T.net.sizes, epoch: T.epoch}; };
out = {full: run(200, 3, 2000), mini: run(10, 2, 1000)};""")
    f, m = r["full"], r["mini"]
    assert f["sizes"] == [2, 4, 1], f["sizes"]
    assert 0 < f["first"] <= 1500, f"full batch: first 100% at step {f['first']} (budget 1500)"
    assert f["final"] == 1.0 and f["loss"] < 0.05, f"full batch after 2000 steps: accuracy {f['final']}, loss {f['loss']}"
    assert f["epoch"] == 2000, f"a full batch is one epoch per step, got {f['epoch']} epochs"
    assert 0 < m["first"] <= 1000, f"minibatch 10: first 100% at step {m['first']} (budget 1000)"
    assert m["epoch"] == 50, f"1000 steps of 10 on 200 points should be 50 epochs, got {m['epoch']}"


def test_inverted_dropout_keeps_expected_activation(js):
    r = js(NET + """const {F, net} = build('relu', 'cls', [6, 5], 'he', 4);
const x = F[2], p = 0.4, r = M.rng(5), N = 40000, mean1 = new Array(6).fill(0), keep = [];
for (let s = 0; s < N; s++) { const m = A.dropMasks(net, p, r); const c = A.forward(net, x, m); c.a[1].forEach((v, j) => (mean1[j] += v / N)); keep.push(m[1].filter(v => v > 0).length / 6); m[1].forEach(v => { if (v !== 0 && Math.abs(v - 1 / (1 - p)) > 1e-12) throw new Error('kept unit scale'); }); }
out = {mean1, plain: A.forward(net, x).a[1], keep: keep.reduce((s, v) => s + v, 0) / N, none: A.dropMasks(net, 0, r)};""")
    assert r["none"] is None, "p = 0 means no masks"
    assert abs(r["keep"] - 0.6) < 0.01, f"share of kept units {r['keep']}"
    plain = np.array(r["plain"]); mean1 = np.array(r["mean1"])
    close(mean1, plain, 0.03 * max(1e-9, plain.max()), "E[dropout activation] = activation (inverted scaling)")


# ---------- the explain modes (Detective, Storyteller, Guess first) and Your data ----------

def test_test_split_is_the_same_draw_for_tables(js):
    """a table is split with splitTest; made-up data uses the same function, so the draw did not change."""
    r = js("""const out2 = [];
for (const [task, data, n, seed, frac] of [['cls', 'moons', 120, 3, 0.3], ['reg', 'wave', 80, 7, 0.45], ['cls', 'xor', 40, 1, 0], ['cls', 'circles', 5, 2, 1]]) {
  const D = A.makeData({task, data, n, noise: 0.1, seed, testFrac: frac});
  out2.push({D: D.isTest, S: A.splitTest(D.X.length, seed, frac), frac});
}
out = {cases: out2, big: A.splitTest(20000, 9, 0.3)};""")
    for c in r["cases"]:
        assert c["D"] == c["S"], "makeData and splitTest must hold out the same points"
    assert not any(r["cases"][2]["S"]), "test fraction 0: no test points"
    assert r["cases"][3]["S"][0] is False and all(r["cases"][3]["S"][1:]), "fraction 1: all test but the first point (one training point is kept)"
    share = np.mean(r["big"])
    assert abs(share - 0.3) < 0.01, f"share held out {share:.4f}, expected 0.3"


def test_anatomy_output_sum_adds_up(js):
    """Detective: every connection's flow is w_ji a_i, and the output sum z = b + sum_j w_j a_j (the waterfall's parts
    add up to the bar 'output sum z'), with p = sigmoid(z) or y-hat = z; checked against an independent NumPy pass."""
    for task in ["cls", "reg"]:
        for hidden, feats in [("[]", "['x1', 'x2', 'x1x2']"), ("[4, 3]", "['x1', 'x2']"), ("[8, 8, 8, 8]", "['x1','x2','x1sq','x2sq','x1x2','sin1','sin2']")]:
            r = js(NET + f"""const {{D, F, net}} = build('tanh', '{task}', {hidden}, 'xavier', 5, {feats});
out = {{net, F: F.slice(0, 6), an: F.slice(0, 6).map(x => A.anatomy(net, x))}};""")
            W, b = mats(r["net"]); L = len(W) - 1
            for x, an in zip(r["F"], r["an"]):
                a, z = np_forward(W, b, "tanh", task, x)
                o = an["out"]
                parts = np.array([p["c"] for p in o["parts"]])
                close(parts, W[L][0] * a[L - 1], 1e-13, f"{task}/{hidden} parts w_j a_j")
                close([p["w"] for p in o["parts"]], W[L][0], 1e-15, f"{task}/{hidden} part weights")
                close([p["a"] for p in o["parts"]], a[L - 1], 1e-13, f"{task}/{hidden} part activations")
                close(o["b"] + parts.sum(), o["z"], 1e-12, f"{task}/{hidden} bias + parts = z (adds up)")
                close(o["sum"], o["z"], 1e-12, f"{task}/{hidden} the reported sum")
                tot = abs(o["b"]) + np.abs(parts).sum()
                close([p["share"] for p in o["parts"]] + [o["bShare"]], list(np.abs(parts) / tot) + [abs(o["b"]) / tot], 1e-13, f"{task}/{hidden} shares")
                close(sum(p["share"] for p in o["parts"]) + o["bShare"], 1.0, 1e-12, f"{task}/{hidden} shares add up to 1")
                close(o["z"], z[L][0], 1e-12, f"{task}/{hidden} z against NumPy")
                close(o["yhat"], 1 / (1 + np.exp(-z[L][0])) if task == "cls" else z[L][0], 1e-13, f"{task}/{hidden} output")
                for l in range(1, L + 1):
                    close(an["flow"][l], W[l] * a[l - 1][None, :], 1e-13, f"{task}/{hidden} flows of layer {l}")
                    close(np.array(an["flow"][l]).sum(axis=1) + b[l], z[l], 1e-12, f"{task}/{hidden} flows + bias = z of layer {l}")
                    close(an["z"][l], z[l], 1e-12, f"{task}/{hidden} z of layer {l}")


def test_one_gradient_step_on_one_example(js):
    """Storyteller's last step: w <- w - eta * delta_j a_i on a copy; NumPy recomputes the gradient by finite
    differences of the single-example loss, and the output and loss before and after."""
    for act, task, lr in [("tanh", "cls", 0.03), ("relu", "cls", 3), ("sigmoid", "reg", 0.5), ("tanh", "reg", 0.01)]:
        r = js(NET + f"""const {{D, F, net}} = build('{act}', '{task}', [4, 3], 'he', 6);
const x = F[4], y = D.y[4], before = JSON.stringify(net), u = A.sgdOne(net, x, y, {lr});
out = {{net, x, y, u, same: JSON.stringify(net) === before}};""")
        W, b = mats(r["net"]); x = np.array(r["x"]); y = r["y"]; u = r["u"]
        assert r["same"], f"{act}/{task}: the live network must not change"
        def loss(Wm, bm):
            a, z = np_forward(Wm, bm, act, task, x); zL = z[-1][0]
            return 0.5 * (zL - y) ** 2 if task == "reg" else np.log1p(np.exp(-abs(zL))) + max(0.0, zL) - y * zL
        h, steps = 1e-6, []
        W2, b2 = mats(u["net"])
        for l in range(1, len(W)):
            g = np.zeros_like(W[l])
            for idx in np.ndindex(W[l].shape):
                Wp = [w if w is None else w.copy() for w in W]; Wp[l][idx] += h
                Wm = [w if w is None else w.copy() for w in W]; Wm[l][idx] -= h
                g[idx] = (loss(Wp, b) - loss(Wm, b)) / (2 * h)
            gb = np.zeros_like(b[l])
            for j in range(len(b[l])):
                bp = [v if v is None else v.copy() for v in b]; bp[l][j] += h
                bm = [v if v is None else v.copy() for v in b]; bm[l][j] -= h
                gb[j] = (loss(W, bp) - loss(W, bm)) / (2 * h)
            close(W2[l], W[l] - lr * g, 1e-7 * max(1, lr), f"{act}/{task} new W{l}")
            close(b2[l], b[l] - lr * gb, 1e-7 * max(1, lr), f"{act}/{task} new b{l}")
            steps += list(np.abs(lr * g).ravel()) + list(np.abs(lr * gb))
        close(u["maxStep"], max(steps), 1e-7 * max(1, lr), f"{act}/{task} largest change")
        a0, z0 = np_forward(W, b, act, task, x); a1, z1 = np_forward(W2, b2, act, task, x)
        close([u["before"]["yhat"], u["after"]["yhat"]], [a0[-1][0], a1[-1][0]], 1e-12, f"{act}/{task} output before and after")
        close([u["before"]["loss"], u["after"]["loss"]], [loss(W, b), loss(W2, b2)], 1e-12, f"{act}/{task} loss before and after")
        if lr <= 0.03:
            assert u["after"]["loss"] < u["before"]["loss"], f"{act}/{task}: a small step must lower the loss of its own example"
