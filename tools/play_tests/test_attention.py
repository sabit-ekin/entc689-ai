"""Attention lab (site/js/play/attention-algo.js): the tiny transformer against NumPy and finite differences."""
import json
import numpy as np


def close(a, b, tol, what):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, f"{what}: shapes {a.shape} vs {b.shape}"
    err = np.max(np.abs(a - b)) if a.size else 0.0
    assert err < tol, f"{what}: max difference {err:.2e} (tolerance {tol:g})"


def W(weights, name):
    w = weights[name]
    return np.array(w["data"], float).reshape(w["shape"])


def np_layernorm(X, g, b, eps=1e-5):
    mu = X.mean(axis=1, keepdims=True)
    var = ((X - mu) ** 2).mean(axis=1, keepdims=True)
    return (X - mu) / np.sqrt(var + eps) * g + b


def np_gelu(z):
    return 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z ** 3)))


def np_softmax(S):
    S = S - S.max(axis=-1, keepdims=True)
    E = np.exp(S)
    return E / E.sum(axis=-1, keepdims=True)


def np_forward(wts, cfg, x, no_scale=False, temp=1.0):
    """The same model written with NumPy: pre-norm blocks, multi-head attention, GELU MLP, final layer norm.
    temp: every score also divided by this softmax temperature (rival B of the Showdown mode)."""
    d, H, L, T = cfg["d"], cfg["H"], cfg["L"], cfg["T"]
    dk = d // H
    n = len(x)
    X = W(wts, "tok")[x]
    if cfg["pos"] == "learned":
        X = X + W(wts, "pos")[:n]
    elif cfg["pos"] == "sin":
        X = X + W(wts, "sin")[:n]
    atts = []
    for l in range(L):
        p = lambda k: W(wts, f"L{l}.{k}")
        A = np_layernorm(X, p("ln1.g"), p("ln1.b"))
        Q, K, V = A @ p("Wq"), A @ p("Wk"), A @ p("Wv")
        heads, layer_att = [], []
        for h in range(H):
            sl = slice(h * dk, (h + 1) * dk)
            S = Q[:, sl] @ K[:, sl].T
            if not no_scale:
                S = S / np.sqrt(dk)
            S = S / temp
            if cfg["causal"]:
                S = np.where(np.tril(np.ones((n, n))) > 0, S, -np.inf)
            att = np_softmax(S)
            layer_att.append(att)
            heads.append(att @ V[:, sl])
        atts.append(layer_att)
        X = X + np.concatenate(heads, axis=1) @ p("Wo") + p("bo")
        B = np_layernorm(X, p("ln2.g"), p("ln2.b"))
        X = X + np_gelu(B @ p("W1") + p("b1")) @ p("W2") + p("b2")
    Z = np_layernorm(X, W(wts, "lnf.g"), W(wts, "lnf.b"))
    logits = Z @ W(wts, "Wout") + W(wts, "bout")
    return atts, logits


def trained(js, cfg, steps, seq, extra="", opts="{}"):
    """Build a seeded model, train it a little (so every weight, gain and bias has moved), run forward on seq."""
    return js(f"""
const tr = A.Trainer({json.dumps(cfg)}, {{seed: 3, lr: 0.01, batch: 8}});
for (let s = 0; s < {steps}; s++) tr.step();
const m = tr.m, f = m.forward({json.dumps(seq)}, {opts});
out = {{cfg: m.cfg, w: m.exportWeights(), att: f.layers.map(L => L.att.map(a => Array.from(a))), logits: Array.from(f.logits),
        probs: f.probs, S: f.layers.map(L => L.S.map(a => Array.from(a))) {extra}}};""")


def test_forward_matches_numpy(js):
    cases = [
        ({"task": "reverse", "T": 6, "d": 16, "H": 2, "L": 2, "mlp": 2, "pos": "learned"}, [3, 1, 4, 1, 5, 9]),
        ({"task": "sort", "T": 7, "d": 16, "H": 4, "L": 1, "mlp": 4, "pos": "sin"}, [2, 7, 1, 8, 2, 8, 1]),
        ({"task": "induction", "T": 8, "d": 32, "H": 2, "L": 2, "mlp": 2, "pos": "learned"}, [4, 0, 7, 2, 4, 0, 7, 2]),
        ({"task": "count", "T": 5, "d": 16, "H": 1, "L": 1, "mlp": 2, "pos": "none"}, [1, 3, 1, 5, 1]),
    ]
    for cfg, seq in cases:
        r = trained(js, cfg, 15, seq)
        c = r["cfg"]
        atts, logits = np_forward(r["w"], c, seq)
        n = len(seq)
        for l in range(c["L"]):
            for h in range(c["H"]):
                close(np.array(r["att"][l][h]).reshape(n, n), atts[l][h], 1e-12, f"{cfg['task']} attention L{l} h{h}")
        close(np.array(r["logits"]).reshape(n, -1), logits, 1e-10, f"{cfg['task']} logits")
        close(r["probs"], np_softmax(logits), 1e-12, f"{cfg['task']} output probabilities")


def test_without_scaling_matches_numpy(js):
    cfg = {"task": "reverse", "T": 6, "d": 32, "H": 2, "L": 1, "mlp": 2, "pos": "learned"}
    seq = [0, 9, 8, 2, 2, 5]
    r = trained(js, cfg, 30, seq, opts="{noScale: true}", extra=", S1: m.forward(" + json.dumps(seq) + ").layers[0].S.map(a => Array.from(a))")
    atts, logits = np_forward(r["w"], r["cfg"], seq, no_scale=True)
    close(np.array(r["att"][0][0]).reshape(6, 6), atts[0][0], 1e-12, "unscaled attention")
    close(np.array(r["logits"]).reshape(6, -1), logits, 1e-10, "unscaled logits")
    dk = 16
    close(np.array(r["S"][0][1]), np.sqrt(dk) * np.array(r["S1"][1]), 1e-10, "unscaled scores = sqrt(d_k) x scaled scores")


def test_causal_mask(js):
    r = js("""
const m = A.createModel({task: 'max', T: 8, d: 16, H: 2, L: 2, mlp: 2, pos: 'learned'}, 5);
const a = m.forward([3, 1, 4, 1, 5, 9, 2, 6]), b = m.forward([3, 1, 4, 1, 5, 0, 7, 7]);
out = {causal: m.cfg.causal, att: a.layers.map(L => L.att.map(x => Array.from(x))), la: Array.from(a.logits), lb: Array.from(b.logits), V: m.cfg.vout,
       S: Array.from(a.layers[0].S[0]).map(v => typeof v === 'number' && !isFinite(v) ? null : v)};""")
    assert r["causal"], "the running-max task should default to a causal mask"
    n = 8
    for l, layer in enumerate(r["att"]):
        for h, a in enumerate(layer):
            a = np.array(a).reshape(n, n)
            assert np.all(np.triu(a, 1) == 0), f"L{l} h{h}: a query attends to a later key"
            close(a.sum(axis=1), np.ones(n), 1e-12, f"L{l} h{h} rows")
    la, lb = np.array(r["la"]).reshape(n, -1), np.array(r["lb"]).reshape(n, -1)
    close(la[:5], lb[:5], 1e-12, "outputs before the first changed token must not change")
    assert np.max(np.abs(la[5:] - lb[5:])) > 1e-6, "outputs from the changed token on should change"
    S = np.array([np.nan if v is None else v for v in r["S"]]).reshape(n, n)
    assert np.all(np.isnan(S[np.triu_indices(n, 1)])), "masked scores should be minus infinity"


def test_layer_norm(js):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(5, 12)) * 3 + 1
    g, b = rng.normal(size=12), rng.normal(size=12)
    r = js(f"""const X = Float64Array.from({json.dumps(X.ravel().tolist())});
const o = A.lnFwd(X, 5, 12, {json.dumps(g.tolist())}, {json.dumps(b.tolist())});
out = {{Y: Array.from(o.Y), mu: Array.from(o.MU), v: Array.from(o.VAR)}};""")
    close(np.array(r["Y"]).reshape(5, 12), np_layernorm(X, g, b), 1e-12, "layer norm")
    close(r["mu"], X.mean(axis=1), 1e-12, "row means")
    close(r["v"], X.var(axis=1), 1e-12, "row variances (divisor d)")


def test_sinusoidal_positions(js):
    T, d = 8, 16
    r = js(f"out = Array.from(A.sinusoid({T}, {d}));")
    pe = np.zeros((T, d))
    pos = np.arange(T)[:, None]
    k = np.arange(0, d, 2)[None, :]
    pe[:, 0::2] = np.sin(pos / 10000 ** (k / d))
    pe[:, 1::2] = np.cos(pos / 10000 ** (k / d))
    close(np.array(r).reshape(T, d), pe, 1e-12, "sinusoidal table")


def test_gradients_vs_finite_differences(js):
    for cfg in [{"task": "reverse", "T": 5, "d": 8, "H": 2, "L": 2, "mlp": 2, "pos": "learned"},
                {"task": "induction", "T": 6, "d": 8, "H": 2, "L": 1, "mlp": 2, "pos": "sin"}]:
        r = js(f"""
const tr = A.Trainer({json.dumps(cfg)}, {{seed: 11, lr: 0.02, batch: 8}});
for (let s = 0; s < 10; s++) tr.step();
const m = tr.m, batch = A.makeSet(m.cfg.task, m.cfg.T, 4, M.rng(99));
m.lossAndGrad(batch);
const res = [];
for (const p of m.P) {{
  const idx = [0, Math.floor(p.w.length / 3), Math.floor(2 * p.w.length / 3), p.w.length - 1];
  if (p.name === 'tok') {{ const t = batch[0].x[0], d = m.cfg.d; idx.push(t * d, t * d + 1, t * d + d - 1); }}
  for (const k of idx) {{
    const g = p.g[k], h = 1e-5, w0 = p.w[k];
    p.w[k] = w0 + h; const lp = m.loss(batch); p.w[k] = w0 - h; const lm = m.loss(batch); p.w[k] = w0;
    res.push([p.name, p.group, g, (lp - lm) / (2 * h)]);
  }}
}}
out = res;""")
        groups = set()
        worst = 0
        for name, group, g, fd in r:
            groups.add(group)
            err = abs(g - fd) / max(1e-4, abs(g) + abs(fd))
            worst = max(worst, err)
            assert err < 1e-5, f"{cfg['task']} {name}: backprop {g:.8g} vs finite difference {fd:.8g}"
        need = {"embeddings", "Wq", "Wk", "Wv", "Wo", "MLP", "layer norm gains", "layer norm biases", "output"}
        assert need <= groups, f"untested parameter groups: {need - groups}"
        live = {group for name, group, g, fd in r if abs(g) > 1e-6}
        assert need <= live, f"parameter groups checked only where the gradient is zero: {need - live}"


def test_softmax_rows_sum_to_one(js):
    r = js("""
const m = A.createModel({task: 'sort', T: 8, d: 32, H: 4, L: 2, mlp: 2, pos: 'learned'}, 2);
const out_ = [];
for (const noScale of [false, true]) { const f = m.forward([9, 0, 3, 3, 7, 1, 2, 8], {noScale});
  f.layers.forEach(L => L.att.forEach(a => { for (let i = 0; i < 8; i++) { let s = 0, mn = 1; for (let j = 0; j < 8; j++) { s += a[i * 8 + j]; mn = Math.min(mn, a[i * 8 + j]); } out_.push([s, mn]); } }));
  f.probs.forEach(p => out_.push([p.reduce((x, y) => x + y, 0), Math.min(...p)])); }
out = out_;""")
    r = np.array(r)
    close(r[:, 0], np.ones(len(r)), 1e-12, "row sums")
    assert np.all(r[:, 1] >= 0), "negative probability"


def test_order_blind_without_positions(js):
    # no positional information and no mask: permuting the input permutes every output the same way
    r = js("""
const m = A.createModel({task: 'reverse', T: 7, d: 16, H: 2, L: 2, mlp: 2, pos: 'none'}, 4);
const x = [5, 2, 8, 0, 3, 3, 9], perm = [3, 0, 6, 1, 5, 2, 4], xp = perm.map(i => x[i]);
const a = m.forward(x), b = m.forward(xp);
out = {pa: perm.map(i => a.probs[i]), pb: b.probs};""")
    close(r["pa"], r["pb"], 1e-12, "permutation equivariance")


def test_task_targets(js):
    r = js("""const s = {}; for (const t of A.TASK_ORDER) s[t] = A.makeSet(t, 8, 30, M.rng(5)); out = s;""")
    for b in r["reverse"]:
        assert b["y"] == b["x"][::-1]
    for b in r["sort"]:
        assert b["y"] == sorted(b["x"])
    for b in r["copy"]:
        assert b["y"] == b["x"]
    for b in r["max"]:
        assert b["y"] == list(np.maximum.accumulate(b["x"]))
    for b in r["count"]:
        assert b["y"] == [b["x"].count(v) for v in b["x"]] and max(b["x"]) <= 5
    for b in r["induction"]:
        x, P = b["x"], 4
        assert len(set(x[:P])) == P and x[P:] == x[:P]
        assert b["y"] == [x[i + 1] if P - 1 <= i < 7 else -1 for i in range(8)]


def test_training_reaches_95_percent_on_reverse(js):
    r = js("""
const res = [];
for (const T of [6, 8]) {
  const tr = A.Trainer({task: 'reverse', T, d: 32, H: 2, L: 1, mlp: 2, pos: 'learned'}, {seed: 1, lr: 0.003, batch: 32});
  for (let s = 0; s < 600; s++) tr.step();
  const e = tr.record(), hp = A.headPatterns(tr.m, tr.evalSet.slice(0, 40));
  res.push({T, loss0: tr.hist[0].loss, acc: e.acc, seqAcc: e.seqAcc, best: hp[0].map(h => h.best), mirror: hp[0].map(h => h.mirror)});
}
out = res;""")
    for t in r:
        assert t["acc"] >= 0.95, f"T={t['T']}: token accuracy {t['acc']:.3f} after 600 steps"
        assert abs(t["loss0"] - np.log(10)) < 0.6, f"T={t['T']}: untrained loss {t['loss0']:.3f} should be near ln 10"
        assert "mirror" in t["best"], f"T={t['T']}: no head detected as the anti-diagonal: {t['best']} {t['mirror']}"


def test_reverse_fails_without_positions(js):
    r = js("""
const tr = A.Trainer({task: 'reverse', T: 6, d: 32, H: 2, L: 1, mlp: 2, pos: 'none'}, {seed: 1, lr: 0.003, batch: 32});
for (let s = 0; s < 500; s++) tr.step();
out = tr.record();""")
    assert r["acc"] < 0.5, f"without positions reverse should stay near guessing, got {r['acc']:.3f}"


def test_inspector_numbers(js):
    """explainCell / explainToken: the numbers the Inspector prints, recomputed with NumPy from the same weights."""
    for cfg, seq, cells in [
        ({"task": "reverse", "T": 6, "d": 16, "H": 2, "L": 2, "mlp": 2, "pos": "learned"}, [3, 1, 4, 1, 5, 9], [(0, 1, 2, 3), (1, 0, 5, 0)]),
        ({"task": "max", "T": 7, "d": 16, "H": 4, "L": 1, "mlp": 2, "pos": "sin"}, [2, 7, 1, 8, 2, 8, 1], [(0, 3, 4, 2), (0, 2, 1, 5)]),
    ]:
        r = js(f"""
const tr = A.Trainer({json.dumps(cfg)}, {{seed: 3, lr: 0.01, batch: 8}});
for (let s = 0; s < 15; s++) tr.step();
const m = tr.m, f = m.forward({json.dumps(seq)});
const fix = v => (typeof v === 'number' && !isFinite(v) ? null : v);
out = {{cfg: m.cfg, w: m.exportWeights(), cells: {json.dumps(cells)}.map(([l, h, i, j]) => {{ const e = A.explainCell(f, l, h, i, j); e.scores = e.scores.map(fix); e.scaled = fix(e.scaled); return e; }}),
       toks: [0, {len(seq) - 1}].map(i => A.explainToken(f, i))}};""")
        c, w = r["cfg"], r["w"]
        d, H, dk, n = c["d"], c["H"], c["d"] // c["H"], len(seq)
        # recompute the residual stream with NumPy, keeping Q, K, V and the head outputs
        X = W(w, "tok")[seq] + (W(w, "pos")[:n] if c["pos"] == "learned" else W(w, "sin")[:n] if c["pos"] == "sin" else 0)
        X0, keep = X.copy(), []
        for l in range(c["L"]):
            p = lambda k: W(w, f"L{l}.{k}")
            A1 = np_layernorm(X, p("ln1.g"), p("ln1.b"))
            Q, K, V = A1 @ p("Wq"), A1 @ p("Wk"), A1 @ p("Wv")
            heads = []
            for h in range(H):
                sl = slice(h * dk, (h + 1) * dk)
                S = Q[:, sl] @ K[:, sl].T / np.sqrt(dk)
                if c["causal"]:
                    S = np.where(np.tril(np.ones((n, n))) > 0, S, -np.inf)
                heads.append(np_softmax(S) @ V[:, sl])
            O = np.concatenate(heads, axis=1)
            X1 = X + O @ p("Wo") + p("bo")
            X2 = X1 + np_gelu(np_layernorm(X1, p("ln2.g"), p("ln2.b")) @ p("W1") + p("b1")) @ p("W2") + p("b2")
            keep.append(dict(Xin=X, Q=Q, K=K, V=V, O=O, X1=X1, X2=X2))
            X = X2
        for e in r["cells"]:
            l, h, i, j = e["l"], e["h"], e["i"], e["j"]
            k_ = keep[l]
            sl = slice(h * dk, (h + 1) * dk)
            q, k, v = k_["Q"][i, sl], k_["K"][j, sl], k_["V"][j, sl]
            close(e["q"], q, 1e-12, "q_i"); close(e["k"], k, 1e-12, "k_j"); close(e["v"], v, 1e-12, "v_j")
            assert abs(e["dot"] - q @ k) < 1e-12, "q.k"
            S = k_["Q"][i, sl] @ k_["K"][:, sl].T / np.sqrt(dk)
            if c["causal"]:
                S[i + 1:] = -np.inf
            a = np_softmax(S)
            masked = c["causal"] and j > i
            assert e["masked"] == masked
            if not masked:
                assert abs(e["scaled"] - q @ k / np.sqrt(dk)) < 1e-12, "q.k / sqrt(d_k)"
            close(e["alphas"], a, 1e-12, "softmax row")
            assert abs(e["alpha"] - a[j]) < 1e-15, "alpha_ij"
            close(e["contrib"], a[j] * v, 1e-12, "alpha_ij v_j")
            close(e["out"], a @ k_["V"][:, sl], 1e-12, "head output = sum_j alpha_ij v_j")
            close(e["out"], k_["O"][i, sl], 1e-12, "head output = its slice of the concatenation")
            assert abs(e["entropy"] + np.sum(a[a > 0] * np.log(a[a > 0]))) < 1e-12, "row entropy"
        for t in r["toks"]:
            i = t["i"]
            close(t["x0"], X0[i], 1e-12, "embedding + position")
            close(np.add(t["emb"], t["pos"]), X0[i], 1e-12, "x0 = e + p")
            for l, b in enumerate(t["blocks"]):
                close(b["afterAtt"], keep[l]["X1"][i], 1e-12, f"stream after attention, block {l}")
                close(b["afterMlp"], keep[l]["X2"][i], 1e-12, f"stream after MLP, block {l}")
                close(np.add(b["ln1"]["xin"], b["attOut"]), b["afterAtt"], 1e-12, "residual: x + attention")
                close(np.add(b["afterAtt"], b["mlpOut"]), b["afterMlp"], 1e-12, "residual: x + MLP")
                close(np.concatenate(b["heads"]), b["concat"], 1e-15, "concatenated heads")
                xin = np.array(b["ln1"]["xin"])
                assert abs(b["ln1"]["mu"] - xin.mean()) < 1e-12 and abs(b["ln1"]["v"] - xin.var()) < 1e-12, "layer norm mean and variance"
            close(t["probs"], np_softmax(np.array(t["logits"])), 1e-12, "output softmax")


def np_blocks(w, c, seq, causal=None):
    """The residual stream through every block with NumPy, keeping LN1(x), Q, K, V, the head outputs and W_O's output."""
    d, H = c["d"], c["H"]
    dk, n = d // H, len(seq)
    causal = c["causal"] if causal is None else causal
    X = W(w, "tok")[seq] + (W(w, "pos")[:n] if c["pos"] == "learned" else W(w, "sin")[:n] if c["pos"] == "sin" else 0)
    keep = []
    for l in range(c["L"]):
        p = lambda k: W(w, f"L{l}.{k}")
        A1 = np_layernorm(X, p("ln1.g"), p("ln1.b"))
        Q, K, V = A1 @ p("Wq"), A1 @ p("Wk"), A1 @ p("Wv")
        heads = []
        for h in range(H):
            sl = slice(h * dk, (h + 1) * dk)
            S = Q[:, sl] @ K[:, sl].T / np.sqrt(dk)
            if causal:
                S = np.where(np.tril(np.ones((n, n))) > 0, S, -np.inf)
            heads.append(np_softmax(S) @ V[:, sl])
        O = np.concatenate(heads, axis=1)
        attOut = O @ p("Wo") + p("bo")
        X1 = X + attOut
        X2 = X1 + np_gelu(np_layernorm(X1, p("ln2.g"), p("ln2.b")) @ p("W1") + p("b1")) @ p("W2") + p("b2")
        keep.append(dict(Xin=X, A1=A1, Q=Q, K=K, V=V, O=O, attOut=attOut, X1=X1))
        X = X2
    return keep


def test_explain_query(js):
    """explainQuery: every number of the Detective diagram, the Storyteller stages and the Guess-first answer,
    recomputed with NumPy from the exported weights; the "adds up" views (weights to 1, parts to the length of o)."""
    for cfg, seq, focus in [
        ({"task": "reverse", "T": 6, "d": 16, "H": 2, "L": 2, "mlp": 2, "pos": "learned"}, [3, 1, 4, 1, 5, 9], [(0, 1, 2), (1, 0, 5), (1, 1, 0)]),
        ({"task": "max", "T": 7, "d": 16, "H": 4, "L": 1, "mlp": 2, "pos": "sin"}, [2, 7, 1, 8, 2, 8, 1], [(0, 3, 4), (0, 2, 0), (0, 0, 6)]),
    ]:
        r = js(f"""
const tr = A.Trainer({json.dumps(cfg)}, {{seed: 3, lr: 0.01, batch: 8}});
for (let s = 0; s < 15; s++) tr.step();
const m = tr.m, f = m.forward({json.dumps(seq)});
const fix = v => (typeof v === 'number' && !isFinite(v) ? null : v);
out = {{cfg: m.cfg, w: m.exportWeights(), qs: {json.dumps(focus)}.map(([l, h, i]) => {{ const e = A.explainQuery(f, l, h, i); e.keys.forEach(k => {{ k.score = fix(k.score); k.scaled = fix(k.scaled); }}); return e; }})}};""")
        c, w = r["cfg"], r["w"]
        dk, n = c["d"] // c["H"], len(seq)
        keep = np_blocks(w, c, seq)
        for e in r["qs"]:
            l, h, i = e["l"], e["h"], e["i"]
            k_, sl = keep[l], slice(h * dk, (h + 1) * dk)
            q = k_["Q"][i, sl]
            close(e["xin"], k_["Xin"][i], 1e-12, "query input x")
            close(e["xln"], k_["A1"][i], 1e-12, "query input after LN1")
            close(e["q"], q, 1e-12, "q_i")
            assert abs(e["qNorm"] - np.linalg.norm(q)) < 1e-12, "|q|"
            S = q @ k_["K"][:, sl].T / np.sqrt(dk)
            masked = np.arange(n) > i if c["causal"] else np.zeros(n, bool)
            S[masked] = -np.inf
            a = np_softmax(S)
            o = a @ k_["V"][:, sl]
            u = o / np.linalg.norm(o)
            for k in e["keys"]:
                j = k["j"]
                close(k["k"], k_["K"][j, sl], 1e-12, "k_j"); close(k["v"], k_["V"][j, sl], 1e-12, "v_j")
                assert abs(k["dot"] - q @ k_["K"][j, sl]) < 1e-12, "q.k_j"
                assert k["masked"] == bool(masked[j]), "mask"
                if masked[j]:
                    assert k["score"] is None and k["alpha"] == 0, "a masked key: score -inf, weight 0"
                else:
                    assert abs(k["score"] - S[j]) < 1e-12 and abs(k["scaled"] - S[j]) < 1e-12, "s_j = q.k_j / sqrt(d_k)"
                assert abs(k["alpha"] - a[j]) < 1e-14, "alpha_j"
                close(k["contrib"], a[j] * k_["V"][j, sl], 1e-12, "alpha_j v_j")
                assert abs(k["part"] - (a[j] * k_["V"][j, sl]) @ u) < 1e-12, "part_j = (alpha_j v_j).o/|o|"
                assert abs(k["kNorm"] - np.linalg.norm(k_["K"][j, sl])) < 1e-12 and abs(k["vNorm"] - np.linalg.norm(k_["V"][j, sl])) < 1e-12, "|k|, |v|"
                assert abs(k["cNorm"] - np.linalg.norm(a[j] * k_["V"][j, sl])) < 1e-12, "|alpha v|"
            # the softmax of the Storyteller card: e^s / sum e^s over the keys that are not masked
            sc = np.array([k["score"] for k in e["keys"] if not k["masked"]])
            close(np.exp(sc) / np.exp(sc).sum(), a[~masked], 1e-12, "alpha = e^s / sum e^s")
            # the adds-up views
            assert abs(e["alphaSum"] - 1) < 1e-12 and abs(sum(k["alpha"] for k in e["keys"]) - 1) < 1e-12, "the weights add to 1"
            close(e["out"], o, 1e-12, "o = sum_j alpha_j v_j")
            close(e["out"], k_["O"][i, sl], 1e-12, "o = this head's slice of the concatenation")
            assert abs(e["oNorm"] - np.linalg.norm(o)) < 1e-12, "|o|"
            assert abs(sum(k["part"] for k in e["keys"]) - np.linalg.norm(o)) < 1e-12, "the parts add to |o|"
            assert abs(e["partsSum"] - np.linalg.norm(o)) < 1e-12, "partsSum = |o|"
            assert e["maxDiff"] < 1e-12, "the shown check |sum alpha v - o|"
            # the Guess-first answer and the row entropy
            assert e["top"] == int(np.argmax(a)) and e["tops"] == [int(j) for j in np.flatnonzero(a >= a.max() - 1e-9)], "the key with the most attention"
            assert abs(e["entropy"] + np.sum(a[a > 0] * np.log(a[a > 0]))) < 1e-12, "row entropy"
            assert e["allowed"] == int((~masked).sum()), "keys the query can see"
            # after the head: concatenation, W_O and the residual add
            for hh, v in enumerate(e["heads"]):
                close(v, k_["O"][i, hh * dk:(hh + 1) * dk], 1e-12, f"head {hh} output")
            close(e["concat"], k_["O"][i], 1e-12, "concatenated heads")
            close(e["attOut"], k_["O"][i] @ W(w, f"L{l}.Wo") + W(w, f"L{l}.bo"), 1e-12, "a = concat W_O + b_O")
            close(e["after"], k_["Xin"][i] + k_["attOut"][i], 1e-12, "residual: x + a")


def test_guess_counts_exact_ties(js):
    """Without positions and with one repeated token every key looks the same: every key ties and counts as right."""
    r = js("""
const m = A.createModel({task: 'copy', T: 5, d: 16, H: 2, L: 1, mlp: 2, pos: 'none'}, 4);
const e = A.explainQuery(m.forward([7, 7, 7, 7, 7]), 0, 1, 2);
out = {tops: e.tops, alphas: e.keys.map(k => k.alpha)};""")
    close(r["alphas"], np.full(5, 0.2), 1e-12, "uniform weights")
    assert r["tops"] == [0, 1, 2, 3, 4], f"every tied key should count, got {r['tops']}"


def test_showdown_rivals_match_numpy(js):
    """Rival B of the Showdown: a softmax temperature, and the causal mask added to or removed from the trained model."""
    cfg = {"task": "reverse", "T": 6, "d": 32, "H": 2, "L": 2, "mlp": 2, "pos": "learned"}
    seq = [0, 9, 8, 2, 2, 5]
    for tau in [0.5, 3.0]:
        r = trained(js, cfg, 30, seq, opts=f"{{temp: {tau}}}")
        atts, logits = np_forward(r["w"], r["cfg"], seq, temp=tau)
        for l in range(2):
            for h in range(2):
                close(np.array(r["att"][l][h]).reshape(6, 6), atts[l][h], 1e-12, f"attention at temperature {tau}, block {l} head {h}")
        close(np.array(r["logits"]).reshape(6, -1), logits, 1e-10, f"logits at temperature {tau}")
    # the bidirectional model with a causal mask added at inference
    r = trained(js, cfg, 30, seq, opts="{causal: true}")
    c = dict(r["cfg"], causal=True)
    atts, logits = np_forward(r["w"], c, seq)
    close(np.array(r["att"][0][1]).reshape(6, 6), atts[0][1], 1e-12, "mask added: attention")
    close(np.array(r["logits"]).reshape(6, -1), logits, 1e-10, "mask added: logits")
    # a causal model with its mask removed
    cm = {"task": "max", "T": 6, "d": 16, "H": 2, "L": 1, "mlp": 2, "pos": "learned"}
    r = trained(js, cm, 20, [3, 1, 4, 1, 5, 9], opts="{causal: false}")
    assert r["cfg"]["causal"], "running max trains with the mask"
    atts, logits = np_forward(r["w"], dict(r["cfg"], causal=False), [3, 1, 4, 1, 5, 9])
    close(np.array(r["att"][0][0]).reshape(6, 6), atts[0][0], 1e-12, "mask removed: attention")
    assert np.max(np.triu(atts[0][0], 1)) > 0, "without the mask a query should see later keys"
    close(np.array(r["logits"]).reshape(6, -1), logits, 1e-10, "mask removed: logits")


def test_showdown_accuracy_and_row_comparison(js):
    """The Showdown's numbers: token accuracy of A and B on evaluation sequences, and compareRows (total variation, entropies, top keys)."""
    cfg = {"task": "reverse", "T": 5, "d": 16, "H": 2, "L": 1, "mlp": 2, "pos": "learned"}
    r = js(f"""
const tr = A.Trainer({json.dumps(cfg)}, {{seed: 2, lr: 0.01, batch: 16, nEval: 12}});
for (let s = 0; s < 60; s++) tr.step();
const m = tr.m, set = tr.evalSet, x = set[0].x;
const fA = m.forward(x), fB = m.forward(x, {{noScale: true}});
const rA = Array.from(fA.layers[0].att[1].subarray(2 * 5, 3 * 5)), rB = Array.from(fB.layers[0].att[1].subarray(2 * 5, 3 * 5));
out = {{cfg: m.cfg, w: m.exportWeights(), set, accA: m.evaluate(set).acc, accB: m.evaluate(set, {{noScale: true}}).acc, accT: m.evaluate(set, {{temp: 2}}).acc,
       rA, rB, cmp: A.compareRows(rA, rB), cmp2: A.compareRows([0.1, 0.6, 0.3], [0.5, 0.25, 0.25])}};""")
    for key, kw in [("accA", {}), ("accB", {"no_scale": True}), ("accT", {"temp": 2.0})]:
        ok = tot = 0
        for b in r["set"]:
            _, logits = np_forward(r["w"], r["cfg"], b["x"], **kw)
            ok += int(np.sum(np.argmax(logits, axis=1) == np.array(b["y"])))
            tot += len(b["y"])
        assert abs(r[key] - ok / tot) < 1e-12, f"{key}: {r[key]} vs NumPy {ok / tot}"
    for (a, b, c) in [(r["rA"], r["rB"], r["cmp"]), ([0.1, 0.6, 0.3], [0.5, 0.25, 0.25], r["cmp2"])]:
        a, b = np.array(a), np.array(b)
        assert abs(c["tv"] - 0.5 * np.abs(a - b).sum()) < 1e-12, "total variation distance"
        ent = lambda p: -np.sum(p[p > 0] * np.log(p[p > 0]))
        assert abs(c["entA"] - ent(a)) < 1e-12 and abs(c["entB"] - ent(b)) < 1e-12, "row entropies"
        assert c["topA"] == int(np.argmax(a)) and c["topB"] == int(np.argmax(b)), "largest keys"
    assert abs(r["cmp2"]["tv"] - 0.4) < 1e-12, "hand-checked total variation: (0.4 + 0.35 + 0.05) / 2"


def test_showdown_row_stats_and_predictions(js):
    """The Showdown verdict box: rowStats (spread of the scores, weight on later keys) and comparePredictions
    (predictions of A and B, how many changed, how many each gets right), with the mask removed and with the scaling removed."""
    cfg = {"task": "max", "T": 7, "d": 16, "H": 2, "L": 1, "mlp": 2, "pos": "learned"}
    seq = [2, 7, 1, 8, 2, 8, 1]
    rows = [0, 3, 6]
    r = js(f"""
const tr = A.Trainer({json.dumps(cfg)}, {{seed: 5, lr: 0.01, batch: 16}});
for (let s = 0; s < 40; s++) tr.step();
const m = tr.m, x = {json.dumps(seq)}, tgt = A.TASKS.max.target(x);
const fA = m.forward(x), fB = m.forward(x, {{causal: false}}), fC = m.forward(x, {{noScale: true}});
const st = f => {json.dumps(rows)}.map(i => A.rowStats(A.explainQuery(f, 0, 1, i)));
out = {{cfg: m.cfg, w: m.exportWeights(), tgt, sA: st(fA), sB: st(fB), sC: st(fC),
       pAB: A.comparePredictions(fA, fB, tgt), pAC: A.comparePredictions(fA, fC, tgt)}};""")
    c, w, tgt = r["cfg"], r["w"], np.array(r["tgt"])
    assert c["causal"], "running max trains with the mask"
    dk, n = c["d"] // c["H"], len(seq)
    X = W(w, "tok")[seq] + W(w, "pos")[:n]
    A1 = np_layernorm(X, W(w, "L0.ln1.g"), W(w, "L0.ln1.b"))
    Q, K = (A1 @ W(w, "L0.Wq"))[:, dk:], (A1 @ W(w, "L0.Wk"))[:, dk:]
    for key, causal, no_scale in [("sA", True, False), ("sB", False, False), ("sC", True, True)]:
        S = Q @ K.T / (1 if no_scale else np.sqrt(dk))
        if causal:
            S = np.where(np.tril(np.ones((n, n))) > 0, S, -np.inf)
        a = np_softmax(S)
        for s, i in zip(r[key], rows):
            ok = np.isfinite(S[i])
            assert abs(s["span"] - (S[i][ok].max() - S[i][ok].min())) < 1e-12, f"{key}: score span of query {i}"
            assert abs(s["later"] - a[i, i + 1:].sum()) < 1e-12, f"{key}: weight on the keys after query {i}"
    assert all(s["later"] == 0 for s in r["sA"]), "under the causal mask no weight falls on later keys"
    assert r["sB"][0]["later"] > 0, "without the mask query 0 sees later keys"
    _, la = np_forward(w, c, seq)
    pa = np.argmax(la, axis=1)
    sc = tgt >= 0
    for key, kw in [("pAB", dict(c=dict(c, causal=False))), ("pAC", dict(c=c, no_scale=True))]:
        _, lb = np_forward(w, kw["c"], seq, no_scale=kw.get("no_scale", False))
        pb = np.argmax(lb, axis=1)
        p = r[key]
        assert p["pA"] == pa.tolist() and p["pB"] == pb.tolist(), f"{key}: predictions"
        assert p["changed"] == int((pa != pb).sum()), f"{key}: changed predictions"
        assert p["scored"] == int(sc.sum()), f"{key}: scored positions"
        assert p["rightA"] == int((pa == tgt)[sc].sum()) and p["rightB"] == int((pb == tgt)[sc].sum()), f"{key}: right predictions"
