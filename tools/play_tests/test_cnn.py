"""Convolution lab (site/js/play/cnn-algo.js) against NumPy and SciPy."""
import itertools
import numpy as np
from scipy.signal import correlate2d


def close(a, b, tol, what):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, f"{what}: shape {a.shape} vs {b.shape}"
    err = np.max(np.abs(a - b)) if a.size else 0.0
    assert err < tol, f"{what}: max difference {err:.2e} (tolerance {tol:g})"


def dilate(K, d):
    k = K.shape[0]
    D = np.zeros((d * (k - 1) + 1, d * (k - 1) + 1))
    D[::d, ::d] = K
    return D


def ref_conv(x, K, s, p, d, b=0.0):
    """Independent reference: zero-pad, dilate the kernel, correlate (valid), then subsample by the stride."""
    xp = np.pad(np.asarray(x, float), p)
    Kd = dilate(np.asarray(K, float), d)
    if Kd.shape[0] > xp.shape[0] or Kd.shape[1] > xp.shape[1]:
        return np.zeros((0, 0))
    return correlate2d(xp, Kd, mode="valid")[::s, ::s] + b


def test_correlate_matches_scipy(js):
    r = js("""
const R = M.rng(3), x = Array.from({length: 11}, () => Array.from({length: 9}, () => R() * 2 - 1));
const ks = [A.KERNELS.sobelx.k, A.KERNELS.gauss5.k, A.KERNELS.emboss.k];
out = {x, ks, res: ks.map(K => ['valid', 'same', 'full'].map(m => A.correlate(x, K, m)))};
""")
    x = np.array(r["x"])
    for K, res in zip(r["ks"], r["res"]):
        for mode, got in zip(["valid", "same", "full"], res):
            close(got, correlate2d(x, np.array(K), mode=mode), 1e-12, f"{mode} with a {len(K)}x{len(K)} kernel")


def test_stride_dilation_bias(js):
    combos = [(k, s, p, d) for k in (3, 5) for s in (1, 2, 3) for p in (0, 1, 3) for d in (1, 2, 3)]
    r = js(f"""
const R = M.rng(8), x = Array.from({{length: 28}}, () => Array.from({{length: 28}}, () => R()));
const combos = {[list(c) for c in combos]};
const Ks = {{3: A.KERNELS.laplace.k, 5: Array.from({{length: 5}}, () => Array.from({{length: 5}}, () => R() - 0.5))}};
out = {{x, Ks, res: combos.map(([k, s, p, d]) => A.conv2d(x, Ks[k], {{stride: s, pad: p, dilation: d, bias: 0.3}}))}};
""")
    x = np.array(r["x"])
    for (k, s, p, d), got in zip(combos, r["res"]):
        close(got, ref_conv(x, np.array(r["Ks"][str(k)]), s, p, d, 0.3), 1e-12, f"k={k} s={s} p={p} d={d}")


def test_output_size_formula(js):
    combos = [(n, k, s, p, d) for n in (5, 7, 28) for k in (1, 3, 5) for s in (1, 2, 3) for p in (0, 1, 2, 4) for d in (1, 2, 3)]
    r = js(f"""
const combos = {[list(c) for c in combos]};
out = combos.map(([n, k, s, p, d]) => {{
  const x = Array.from({{length: n}}, () => new Array(n).fill(1)), K = Array.from({{length: k}}, () => new Array(k).fill(1));
  const y = A.conv2d(x, K, {{stride: s, pad: p, dilation: d}});
  return [A.outSize(n, k, s, p, d), y.length, y.length ? y[0].length : 0];
}});
""")
    zero_cases = 0
    for (n, k, s, p, d), (f, h, w) in zip(combos, r):
        ref = ref_conv(np.ones((n, n)), np.ones((k, k)), s, p, d).shape
        expect = max(0, (n + 2 * p - d * (k - 1) - 1) // s + 1)
        assert f == expect == ref[0] and h == f and (w == f or f == 0), f"n={n} k={k} s={s} p={p} d={d}: formula {f}, JS {h}x{w}, NumPy {ref}"
        zero_cases += f == 0
    assert zero_cases > 0, "no case with a kernel larger than the padded input was tested"


def test_conv_terms_sum_to_output(js):
    """The products the Inspector lists (padded taps included) add up to the feature-map value."""
    r = js("""
const img = A.makeImage('d3', 2).ch[0], K = A.KERNELS.sobely.k, o = {stride: 2, pad: 2, dilation: 2, bias: -0.2};
const y = A.conv2d(img, K, o), out2 = [];
for (const [i, j] of [[0, 0], [3, 5], [y.length - 1, y.length - 1]]) { const e = A.convAt(img, K, o, i, j); out2.push([y[i][j], e.total, e.terms.reduce((s, t) => s + t.w * t.x, 0) + e.bias, e.terms.filter(t => t.pad).length, e.terms.filter(t => t.pad && t.x !== 0).length]); }
out = out2;
""")
    for v, tot, rec, npad, bad in r:
        assert abs(v - tot) < 1e-12 and abs(v - rec) < 1e-12, f"terms {rec} / total {tot} vs map {v}"
        assert bad == 0, "a padded tap has a non-zero input"
    assert r[0][3] > 0, "the corner output should use padded taps"


def test_pooling_vs_reshape(js):
    r = js("""
const R = M.rng(4), x = Array.from({length: 12}, () => Array.from({length: 12}, () => R() * 2 - 1));
const odd = Array.from({length: 13}, () => Array.from({length: 13}, () => R()));
const e = A.poolAt(x, {size: 3, stride: 3, type: 'max'}, 1, 2);
out = {x, odd, mx2: A.pool2d(x, {size: 2, type: 'max'}), av2: A.pool2d(x, {size: 2, type: 'avg'}), mx3: A.pool2d(x, {size: 3, type: 'max'}),
       av3: A.pool2d(x, {size: 3, type: 'avg'}), oddm: A.pool2d(odd, {size: 2, type: 'max'}), ov: A.pool2d(odd, {size: 3, stride: 2, type: 'avg'}),
       win: e.cells[e.win], wv: e.value};
""")
    x, odd = np.array(r["x"]), np.array(r["odd"])
    for k, key in [(2, "mx2"), (3, "mx3")]:
        close(r[key], x.reshape(12 // k, k, 12 // k, k).max(axis=(1, 3)), 1e-12, f"max pool {k}")
    for k, key in [(2, "av2"), (3, "av3")]:
        close(r[key], x.reshape(12 // k, k, 12 // k, k).mean(axis=(1, 3)), 1e-12, f"average pool {k}")
    close(r["oddm"], odd[:12, :12].reshape(6, 2, 6, 2).max(axis=(1, 3)), 1e-12, "max pool drops the last odd row and column")
    ov = np.array([[odd[i:i + 3, j:j + 3].mean() for j in range(0, 11, 2)] for i in range(0, 11, 2)])
    close(r["ov"], ov, 1e-12, "overlapping average pool (size 3, stride 2)")
    w = r["win"]
    assert w["v"] == r["wv"] == x[3:6, 6:9].max() and x[w["r"], w["c"]] == w["v"], "max pool winner"


def test_receptive_field_brute_force(js):
    """Perturb each input pixel and see which outputs change; compare with r_l = r_{l-1} + d_l (k_l - 1) prod s_i."""
    stacks = [
        [(3, 1, 0, 1), (2, 2, 0, 1), (3, 1, 0, 1), (2, 2, 0, 1)],
        [(3, 2, 1, 1), (3, 1, 1, 2), (2, 2, 0, 1)],
        [(5, 1, 2, 1), (3, 3, 0, 1), (3, 1, 0, 3)],
    ]
    r = js(f"""
const stacks = {[[list(l) for l in st] for st in stacks]}, R = M.rng(12), n = 40;
function run(x, st) {{
  let y = x;
  for (const [k, s, p, d] of st) {{
    if (k === 2 && s === 2 && p === 0) {{ y = A.pool2d(y, {{size: 2, stride: 2, type: 'avg'}}); continue; }}
    const K = Array.from({{length: k}}, (_, a) => Array.from({{length: k}}, (_, b) => 0.5 + ((a * 7 + b * 3) % 5) / 5));
    y = A.conv2d(y, K, {{stride: s, pad: p, dilation: d}});
  }}
  return y;
}}
out = stacks.map(st => {{
  const x = Array.from({{length: n}}, () => Array.from({{length: n}}, () => R() + 0.5)), y0 = run(x, st);
  const i = Math.floor(y0.length / 2), j = Math.floor(y0[0].length / 2), hit = [];
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {{ const x2 = x.map(row => row.slice()); x2[r][c] += 1; if (Math.abs(run(x2, st)[i][j] - y0[i][j]) > 1e-12) hit.push([r, c]); }}
  const layers = st.map(([k, s, p, d]) => ({{k, s, p, d}}));
  return {{hit, size: A.rfSize(layers), box: A.rfBox(layers, i, j), steps: A.rfSteps(layers).map(t => t.r)}};
}});
""")
    for st, res in zip(stacks, r):
        h = np.array(res["hit"])
        r0, c0 = h.min(0)
        r1, c1 = h.max(0)
        b = res["box"]
        assert (r0, r1, c0, c1) == (b["r0"], b["r1"], b["c0"], b["c1"]), f"{st}: brute force rows {r0}-{r1} cols {c0}-{c1}, rfBox {b}"
        assert r1 - r0 + 1 == res["size"] == c1 - c0 + 1, f"{st}: brute-force size {r1 - r0 + 1}, formula {res['size']}"
        # the recursion by hand
        rr, jump = 1, 1
        for k, s, p, d in st:
            rr += d * (k - 1) * jump
            jump *= s
        assert rr == res["size"] == res["steps"][-1], f"{st}: recursion {rr}"


def test_multichannel(js):
    r = js("""
const img = A.makeImage('color', 1), Ks = [A.KERNELS.sobelx.k, A.KERNELS.laplace.k, A.KERNELS.box.k], o = {stride: 2, pad: 1, bias: 0.1};
const y = A.conv2dMulti(img.ch, Ks, o), e = A.convAtMulti(img.ch, Ks, o, 4, 7);
out = {X: img.ch, Ks, y, e: [e.total, e.terms.reduce((s, t) => s + t.w * t.x, 0) + e.bias, e.terms.length, e.perChannel]};
""")
    X, Ks = np.array(r["X"]), np.array(r["Ks"])
    ref = sum(ref_conv(X[c], Ks[c], 2, 1, 1) for c in range(3)) + 0.1
    close(r["y"], ref, 1e-12, "3-channel convolution")
    tot, rec, n, per = r["e"]
    assert abs(tot - ref[4, 7]) < 1e-12 and abs(rec - tot) < 1e-12 and n == 27, "per-term listing of a 3-channel output"
    close(per, [ref_conv(X[c], Ks[c], 2, 1, 1)[4, 7] for c in range(3)], 1e-12, "per-channel subtotals")


def test_pipeline_shapes_and_explanations(js):
    r = js("""
const x = A.makeImage('d8', 1).ch[0], res = [];
for (const cfg of [{bank: 6, pad: 'valid', pool: 'max', psize: 2}, {bank: 4, pad: 'same', pool: 'avg', psize: 2}, {bank: 6, pad: 'valid', pool: 'max', psize: 3}]) {
  const P = A.pipeline(x, cfg), shapes = P.stages.map(s => [s.maps.length, s.maps[0].length, s.maps[0].length ? s.maps[0][0].length : 0]);
  const checks = [];
  for (let s = 1; s < P.stages.length; s++) {
    const m = P.stages[s].maps[0], i = Math.floor(m.length / 2), j = Math.floor(m[0].length / 3), e = A.pipelineAt(P, s, P.stages[s].maps.length - 1, i, j);
    let rec;
    if (e.kind === 'conv') rec = e.e.terms.reduce((t, q) => t + q.w * q.x, 0) + e.e.bias;
    else if (e.kind === 'relu') rec = Math.max(0, e.z);
    else if (e.kind === 'pool') rec = cfg.pool === 'max' ? Math.max(...e.e.cells.map(c => c.v)) : e.e.cells.reduce((t, c) => t + c.v, 0) / e.e.cells.length;
    else rec = Math.max(0, e.e.terms.reduce((t, q) => t + q.w * q.x, 0) + e.e.bias);
    checks.push([s, e.value, rec, e.rfSize]);
  }
  res.push({shapes, checks});
}
out = res;
""")
    exp = [
        [[1, 28, 28], [6, 26, 26], [6, 26, 26], [6, 13, 13], [4, 11, 11], [4, 5, 5]],
        [[1, 28, 28], [4, 28, 28], [4, 28, 28], [4, 14, 14], [4, 14, 14], [4, 7, 7]],
        [[1, 28, 28], [6, 26, 26], [6, 26, 26], [6, 8, 8], [4, 6, 6], [4, 2, 2]],
    ]
    rfs = [[3, 3, 4, 8, 10], [3, 3, 4, 8, 10], [3, 3, 5, 11, 17]]
    for res, e, rf in zip(r, exp, rfs):
        assert res["shapes"] == e, f"pipeline shapes {res['shapes']} (expected {e})"
        for s, v, rec, size in res["checks"]:
            assert abs(v - rec) < 1e-12, f"stage {s}: the explanation gives {rec}, the map holds {v}"
        assert [c[3] for c in res["checks"]] == rf, f"receptive fields {[c[3] for c in res['checks']]} (expected {rf})"


def test_kernel_gradient_vs_finite_differences(js):
    r = js("""
const st = A.learnInit({seed: 9, n: 3, size: 9, target: A.KERNELS.sobelx.k});
st.W = st.W.map(row => row.map(v => v + 0.3)); st.b = 0.17;
const g = A.lossGrad(st.X, st.Y, st.W, st.b), t = A.gradTerms(st.X, g.E, 1, 2, g.M);
out = {X: st.X, Y: st.Y, W: st.W, b: st.b, L: g.L, gW: g.gW, gb: g.gb, term: t.g, n: t.terms.length};
""")
    X, Y, W, b = np.array(r["X"]), np.array(r["Y"]), np.array(r["W"]), r["b"]

    def loss(W, b):
        E = [correlate2d(x, W, mode="valid") + b - y for x, y in zip(X, Y)]
        return sum((e ** 2).sum() for e in E) / (2 * sum(e.size for e in E))

    assert abs(loss(W, b) - r["L"]) < 1e-12, "loss"
    h = 1e-6
    num = np.zeros((3, 3))
    for a, c in itertools.product(range(3), range(3)):
        Wp, Wm = W.copy(), W.copy()
        Wp[a, c] += h
        Wm[a, c] -= h
        num[a, c] = (loss(Wp, b) - loss(Wm, b)) / (2 * h)
    close(r["gW"], num, 1e-7, "dL/dw vs central differences")
    assert abs(r["gb"] - (loss(W, b + h) - loss(W, b - h)) / (2 * h)) < 1e-7, "dL/db vs central differences"
    assert abs(r["term"] - r["gW"][1][2]) < 1e-12 and r["n"] == 3 * 7 * 7, "the Inspector's sum of error x input terms"


def test_training_recovers_hidden_kernel(js):
    """The page's defaults (noise images, learning rate 0.25, no momentum) recover each hidden kernel."""
    r = js("""
const res = {};
for (const key of ['sobelx', 'sobely', 'laplace', 'gauss', 'sharpen', 'emboss']) {
  const st = A.learnInit({target: A.KERNELS[key].k}); let n = 0;
  while (n < 400) { A.learnStep(st); n++; }
  res[key] = {W: st.W, T: st.T, b: st.b, L: st.hist[st.hist.length - 1], L0: st.hist[0]};
}
const st2 = A.learnInit({target: A.KERNELS.sobelx.k}); A.learnStep(st2);
const g0 = A.lossGrad(st2.X, st2.Y, st2.Ws[0], 0);
res.update = {w0: st2.Ws[0], w1: st2.W, g: g0.gW, lr: st2.lr};
out = res;
""")
    for key, v in r.items():
        if key == "update":
            continue
        close(v["W"], v["T"], 1e-4, f"learned {key} kernel")
        assert abs(v["b"]) < 1e-4 and v["L"] < 1e-8 * max(1, v["L0"]), f"{key}: bias {v['b']}, loss {v['L']}"
    u = r["update"]
    close(np.array(u["w1"]), np.array(u["w0"]) - u["lr"] * np.array(u["g"]), 1e-12, "one step w <- w - eta * grad")


# ---------- the explain modes (Inside a pixel, Step by step, Showdown, Guess first, your image) ----------

def test_explain_pixel_stages_add_up(js):
    """The diagram's stages: group sums add up to the dot product, + bias, ReLU, then the 2x2 pool window."""
    r = js("""
const g = A.makeImage('d3', 2), c = A.makeImage('color', 1), res = [];
const cases = [
  [g.ch, [A.KERNELS.sobelx.k], {stride: 1, pad: 1, dilation: 1, bias: -0.3}, {relu: true, pool: 'max'}],
  [g.ch, [A.KERNELS.gauss5.k], {stride: 2, pad: 2, dilation: 1, bias: 0.1}, {relu: false, pool: 'avg'}],
  [g.ch, [A.KERNELS.laplace.k], {stride: 1, pad: 0, dilation: 2, bias: 0}, {relu: true, pool: 'none'}],
  [c.ch, [A.KERNELS.sobely.k, A.KERNELS.box.k, A.KERNELS.emboss.k], {stride: 1, pad: 1, dilation: 1, bias: 0.2}, {relu: true, pool: 'max'}],
];
for (const [X, Ks, o, cfg] of cases) {
  const y = A.conv2dMulti(X, Ks, o), n = y.length;
  for (const [i, j] of [[0, 0], [5, 8], [n - 1, n - 1], [Math.floor(n / 2), 3]]) res.push({X, Ks, o, cfg, i, j, e: A.explainPixel(X, Ks, o, i, j, cfg)});
}
out = res;
""")
    pools = 0
    for c in r:
        X, o, cfg, i, j, e = np.array(c["X"]), c["o"], c["cfg"], c["i"], c["j"], c["e"]
        Ks = [np.array(K) for K in c["Ks"]]
        y = sum(ref_conv(X[q], Ks[q], o["stride"], o["pad"], o["dilation"]) for q in range(len(X))) + o["bias"]
        act = np.maximum(y, 0) if cfg["relu"] else y
        what = f"pixel ({i}, {j}) of {len(X)} channel(s), {cfg}"
        assert abs(e["total"] - y[i, j]) < 1e-12 and abs(e["dot"] + e["bias"] - e["total"]) < 1e-12, what + ": dot + bias"
        sums = [gr["sum"] for gr in e["groups"]]
        assert len(sums) == (len(X) if len(X) > 1 else len(Ks[0])), what + ": one group per row or channel"
        assert abs(sum(sums) - e["dot"]) < 1e-12 and abs(e["groups"][-1]["cum"] - e["dot"]) < 1e-12, what + ": the groups add up"
        assert all(abs(gr["cum"] - sum(sums[:q + 1])) < 1e-12 for q, gr in enumerate(e["groups"])), what + ": running sums"
        if len(X) == 1:   # a row group is that row of the kernel times its patch row
            for a, gr in enumerate(e["groups"]):
                rows = [t for t in e["terms"] if t["a"] == a]
                assert abs(gr["sum"] - sum(t["w"] * t["x"] for t in rows)) < 1e-12, what + f": row {a}"
        assert abs(e["act"] - act[i, j]) < 1e-12, what + ": ReLU"
        p = e["pool"]
        if cfg["pool"] == "none":
            assert p is None and abs(e["value"] - act[i, j]) < 1e-12, what + ": no pooling"
            continue
        I, J = i // 2, j // 2
        if I >= act.shape[0] // 2 or J >= act.shape[1] // 2:
            assert p["dropped"], what + ": this pixel is in the row or column pooling drops"
            continue
        pools += 1
        win = act[2 * I:2 * I + 2, 2 * J:2 * J + 2]
        ref = win.max() if cfg["pool"] == "max" else win.mean()
        assert abs(p["value"] - ref) < 1e-12 and abs(e["value"] - ref) < 1e-12, what + f": pool {p['value']} vs {ref}"
        if cfg["pool"] == "max":
            flat = [act[2 * I + a, 2 * J + b] for a in range(2) for b in range(2)]
            first = int(np.argmax(flat))
            assert p["isWin"] == ((2 * I + first // 2, 2 * J + first % 2) == (i, j)), what + ": winner"
    assert pools >= 4, "too few pooled pixels were checked"


def test_waterfall_bars_add_up(js):
    r = js("""
const g = A.makeImage('d5', 3), c = A.makeImage('color', 1), res = [];
for (const [X, Ks, o] of [[g.ch, [A.KERNELS.sobelx.k], {pad: 1, bias: 0.25}], [g.ch, [A.KERNELS.box5.k], {pad: 2, bias: -0.1}], [c.ch, [A.KERNELS.laplace.k, A.KERNELS.sobely.k, A.KERNELS.gauss.k], {pad: 1, bias: 0.05}]]) {
  for (const [i, j] of [[0, 0], [9, 12], [14, 4]]) { const e = A.explainPixel(X, Ks, o, i, j, {}); res.push({prods: e.terms.map(t => t.prod), bias: e.bias, total: e.total, w: A.waterfall(e.terms, e.bias, 9)}); }
}
out = res;
""")
    for c in r:
        prods, w = np.array(c["prods"]), c["w"]
        bars = w["bars"]
        n = min(9, len(prods))
        assert len(bars) == n + (1 if len(prods) > 9 else 0) + 1, "bar count is fixed by the settings"
        assert abs(sum(b["v"] for b in bars) - c["total"]) < 1e-12 and abs(w["total"] - c["total"]) < 1e-12, "the bars add up to the output"
        assert all(abs(b["to"] - b["from"] - b["v"]) < 1e-15 for b in bars) and bars[0]["from"] == 0, "each bar starts where the last ended"
        top = sorted(np.abs(prods), reverse=True)[:n]
        assert np.allclose([abs(b["v"]) for b in bars[:n]], top, atol=1e-15), "the single bars are the largest products"
        if len(prods) > 9:
            assert bars[n]["rest"] == len(prods) - 9, "the rest bar counts the other products"
        assert bars[-1]["bias"] and bars[-1]["v"] == c["bias"], "the last bar is the bias"


def test_showdown_difference_and_firing(js):
    """y_A - y_B = (w_A - w_B) * x with a 3x3 kernel set inside 5x5 zeros; the firing classes and counts."""
    r = js("""
const x = A.makeImage('lE', 2).ch[0], [KA, KB] = A.matchSize(A.KERNELS.sobelx.k, A.KERNELS.gauss5.k), o = {stride: 1, pad: 2, dilation: 1, bias: 0};
const yA = A.conv2d(x, KA, o), yB = A.conv2d(x, KB, o), D = KA.map((r, a) => r.map((v, b) => v - KB[a][b]));
const e = A.explainPixel([x], [D], o, 11, 9, {}), f = A.fireMap(yA, yB, 0.5);
const small = A.conv2d(x, A.KERNELS.sobelx.k, {pad: 1});
out = {x, KA, KB, yA, yB, e: e.total, cls: f.cls, cnt: [f.none, f.onlyA, f.onlyB, f.both], small};
""")
    x, KA, KB = np.array(r["x"]), np.array(r["KA"]), np.array(r["KB"])
    assert KA.shape == KB.shape == (5, 5) and np.all(KA[[0, 4], :] == 0) and np.all(KA[:, [0, 4]] == 0), "3x3 kernel embedded in 5x5 zeros"
    yA, yB = ref_conv(x, KA, 1, 2, 1), ref_conv(x, KB, 1, 2, 1)
    close(r["yA"], yA, 1e-12, "map A")
    close(r["yB"], yB, 1e-12, "map B")
    close(r["small"], yA, 1e-12, "embedding a kernel in zeros (with 1 more padding) does not change its map")
    assert abs(r["e"] - (yA - yB)[11, 9]) < 1e-12, "the difference kernel's sum is y_A - y_B"
    tA, tB = 0.5 * yA.max(), 0.5 * yB.max()
    cls = (yA > tA).astype(int) + 2 * (yB > tB).astype(int)
    assert np.array_equal(np.array(r["cls"]), cls), "firing classes"
    assert r["cnt"] == [int((cls == q).sum()) for q in range(4)] and sum(r["cnt"]) == yA.size, "firing counts"


def test_guess_rounds(js):
    r = js("""
const res = [];
for (const name of ['d3', 'lH', 'scene', 'checker']) {
  const x = A.makeImage(name, 1).ch[0];
  for (let s = 1; s <= 6; s++) { const g = A.guessRound(x, s), g2 = A.guessRound(x, s); res.push({x, opts: g.options.map(o => [o.kernel, o.family]), maps: g.options.map(o => o.map), answer: g.answer, gap: g.gap, same: JSON.stringify(g) === JSON.stringify(g2)}); }
}
const blank = A.guessRound(A.grid(28, 28), 3);
out = {res, fam: A.FAMILIES.map(f => [f.key, f.ks]), blank: blank.flat};
""")
    fam = {k: ks for k, ks in r["fam"]}
    answers = set()
    for g in r["res"]:
        assert g["same"], "a round is the same for the same seed"
        kernels, fams = [o[0] for o in g["opts"]], [o[1] for o in g["opts"]]
        assert len(set(fams)) == 3 and all(k in fam[f] for k, f in g["opts"]), "three kernels from three families"
        assert 0 <= g["answer"] < 3, "the answer is one of the options"
        answers.add(g["answer"])
        x = np.array(g["x"])
        for m, k in zip(g["maps"], kernels):
            K = np.array(r_kernel(js, k))
            close(m, correlate2d(x, K, mode="same"), 1e-12, f"option map of {k}")
        norm = [np.array(m) / (np.abs(m).max() or 1) for m in g["maps"]]
        gap = min(np.abs(norm[p] - norm[q]).max() for p in range(3) for q in range(p + 1, 3))
        assert abs(gap - g["gap"]) < 1e-12 and gap >= 0.05, f"the three maps differ ({gap})"
    assert answers == {0, 1, 2}, "the right answer is not always in the same place"
    assert r["blank"], "a blank picture is reported as flat"


_KCACHE = {}


def r_kernel(js, key):
    if not _KCACHE:
        _KCACHE.update(js("out = Object.fromEntries(Object.entries(A.KERNELS).map(([k, v]) => [k, v.k]));"))
    return _KCACHE[key]


def test_image_from_rgba(js):
    """Your image: block means of a 280x280 RGBA picture, alpha over black, luminance, and the color test."""
    r = js("""
const R = M.rng(21), S = 280, mk = f => { const d = new Array(S * S * 4); for (let r = 0; r < S; r++) for (let c = 0; c < S; c++) { const k = 4 * (r * S + c), v = f(r, c); d[k] = v[0]; d[k + 1] = v[1]; d[k + 2] = v[2]; d[k + 3] = v[3]; } return d; };
const col = mk(() => [Math.floor(R() * 256), Math.floor(R() * 256), Math.floor(R() * 256), 128 + Math.floor(R() * 128)]);
const gry = mk((r, c) => { const v = (r * 3 + c * 7) % 256; return [v, v, v, 255]; });
const a = A.fromRGBA(col, S, 28), b = A.fromRGBA(gry, S, 28), inv = A.invert(b);
out = {col, gry, a, b, inv: inv.ch[0]};
""")
    S, n = 280, 28
    for key, data in (("a", r["col"]), ("b", r["gry"])):
        d = np.array(data, float).reshape(S, S, 4)
        rgb = d[..., :3] * (d[..., 3:] / 255) / 255
        means = rgb.reshape(n, S // n, n, S // n, 3).mean(axis=(1, 3))
        chroma = (rgb.max(-1) - rgb.min(-1)).mean()
        got = r[key]
        assert abs(got["chroma"] - chroma) < 1e-12, f"{key}: chroma"
        assert got["color"] == (chroma > 0.08), f"{key}: color test"
        if got["color"]:
            close(np.array(got["ch"]), means.transpose(2, 0, 1), 1e-12, f"{key}: block means per channel")
        else:
            close(got["ch"][0], means @ np.array([0.299, 0.587, 0.114]), 1e-12, f"{key}: luminance")
    assert r["a"]["color"] and not r["b"]["color"], "random colors stay in color, a gray ramp turns gray"
    close(r["inv"], 1 - np.array(r["b"]["ch"][0]), 1e-15, "invert")
