"""Calibration and conformal lab (site/js/play/calibrate-algo.js, on top of section 8.3's c8callib in
site/js/widgets-ch08.js): reliability bins, ECE, Brier and log loss against NumPy and scikit-learn; the fitted
temperature against SciPy; Platt scaling against scikit-learn's LogisticRegression on the logit; isotonic regression
against scikit-learn's IsotonicRegression; the conformal quantile against NumPy; and the claims the lab's text makes."""
import json
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

EPS = 1e-6


def ref_metrics(p, y, M, binning):
    p, y = np.asarray(p, float), np.asarray(y, float)
    n = len(p)
    if binning == "count":
        groups = np.array_split(np.argsort(p, kind="stable"), M)
    else:
        b = np.minimum(M - 1, np.floor(p * M).astype(int))
        groups = [np.where(b == m)[0] for m in range(M)]
    ece = sum(len(g) / n * abs(y[g].mean() - p[g].mean()) for g in groups if len(g))
    q = np.clip(p, EPS, 1 - EPS)
    return ece, np.mean((p - y) ** 2), log_loss(y, q), [len(g) for g in groups], [float(y[g].mean()) if len(g) else None for g in groups]


def data(js, kind, n, seed):
    return js(f"out = A.makeA('{kind}', {n}, {seed})")


def test_metrics_match_numpy_and_sklearn(js):
    d = data(js, "over", 700, 5)
    z, y = np.array(d["z"]), np.array(d["y"])
    p = expit(z)
    for M in (5, 10, 15):
        for binning in ("width", "count"):
            r = js(f"const d = A.makeA('over', 700, 5), p = d.z.map(A.sig); const m = A.metrics(p, d.y, {M}, '{binning}'); out = {{ ece: m.ece, brier: m.brier, ll: m.logloss, ns: m.bins.map(b => b.n), fr: m.bins.map(b => b.n ? b.frac : null) }};")
            ece, brier, ll, ns, fr = ref_metrics(p, y, M, binning)
            assert abs(r["ece"] - ece) < 1e-12 and abs(r["brier"] - brier) < 1e-12 and abs(r["ll"] - ll) < 1e-10, (M, binning, r["ece"], ece, r["ll"], ll)
            assert r["ns"] == ns, (r["ns"], ns)
            assert all((a is None and b is None) or abs(a - b) < 1e-12 for a, b in zip(r["fr"], fr))
    assert abs(brier_score_loss(y, p) - js("const d = A.makeA('over', 700, 5); out = A.metrics(d.z.map(A.sig), d.y, 10, 'width').brier")) < 1e-12
    # section 8.3's worked example: three bins of its own choosing give ECE 0.16; with edges 0.5/0.7/0.9 as equal-count bins of 4, 3, 3
    conf = [0.55, 0.60, 0.65, 0.60, 0.75, 0.80, 0.85, 0.90, 0.95, 0.95]
    ok = [1, 0, 1, 0, 1, 1, 0, 1, 1, 0]
    r = js(f"out = A.metrics({json.dumps(conf)}, {json.dumps(ok)}, 3, 'count').ece")
    assert abs(r - 0.16) < 1e-12, r
    # edge values: p = 1 is in the top bin, p = 0.1 exactly in bin 1 of 10 (floor), and clipped log loss stays finite
    r = js("out = A.metrics([0, 0.1, 1, 1], [0, 1, 1, 0], 10, 'width')")
    assert [b["n"] for b in r["bins"]] == [1, 1, 0, 0, 0, 0, 0, 0, 0, 2] and np.isfinite(r["logloss"]), r


def test_temperature_matches_scipy(js):
    for kind, n, seed in (("over", 500, 11), ("under", 300, 4), ("shift", 150, 9), ("warp", 60, 2)):
        d = data(js, kind, n, seed)
        z, y = np.array(d["z"]), np.array(d["y"])
        nll = lambda b: np.mean(np.logaddexp(0, b * z) - y * b * z)
        best = minimize_scalar(nll, bounds=(1 / 20, 1 / 0.05), method="bounded", options={"xatol": 1e-12})
        r = js(f"const d = A.makeA('{kind}', {n}, {seed}); const S = A.fitT(d.z, d.y); out = {{ T: 1 / S.beta, it: S.it, path: S.path.map(q => q.nll), nll: A.nllT(d.z, d.y, 1 / S.beta) }};")
        assert abs(r["T"] - 1 / best.x) < 1e-4 * (1 / best.x), (kind, r["T"], 1 / best.x)
        assert abs(r["nll"] - nll(best.x)) < 1e-10 and r["it"] < 20, r
        assert all(b <= a + 1e-15 for a, b in zip(r["path"], r["path"][1:])), r["path"]     # every Newton step lowers the log loss
    # a score that ranks the classes backwards: the best β would be negative, so the fit stops at the largest T (20)
    r = js("const z = [], y = []; for (let i = 0; i < 40; i++) { z.push(i / 10 - 2); y.push(i < 20 ? 1 : 0); } const S = A.fitT(z, y); out = { T: 1 / S.beta, hit: S.hit };")
    assert abs(r["T"] - 20) < 1e-9 and r["hit"] == "max", r


def test_platt_matches_sklearn(js):
    for kind, n, seed in (("shift", 400, 13), ("over", 300, 8), ("warp", 120, 3)):
        d = data(js, kind, n, seed)
        z, y = np.array(d["z"]), np.array(d["y"])
        lr = LogisticRegression(penalty=None, tol=1e-12, max_iter=10000).fit(z[:, None], y)
        r = js(f"const d = A.makeA('{kind}', {n}, {seed}); const S = A.fitPlatt(d.z, d.y); out = {{ a: S.a, b: S.b, it: S.it, sep: S.sep }};")
        assert abs(r["a"] - lr.coef_[0, 0]) < 1e-5 and abs(r["b"] - lr.intercept_[0]) < 1e-5 and not r["sep"], (kind, r, lr.coef_, lr.intercept_)
    r = js("const z = [-3, -2, -1, 1, 2, 3], y = [0, 0, 0, 1, 1, 1]; const S = A.fitPlatt(z, y); out = { sep: S.sep, done: S.done };")
    assert r["done"], r            # separable: no finite maximum, the fit stops instead of running forever


def test_isotonic_matches_sklearn(js):
    for kind, n, seed, rnd in (("warp", 400, 21, None), ("over", 250, 6, 2), ("under", 90, 1, 1)):
        d = data(js, kind, n, seed)
        t = data(js, kind, 300, seed + 50)
        p, y, pt = expit(np.array(d["z"])), np.array(d["y"]), expit(np.array(t["z"]))
        if rnd is not None:                                    # rounded probabilities: many ties, pooled first
            p, pt = np.round(p, rnd), np.round(pt, rnd)
        pt = np.concatenate([pt, [0.0, 1.0, p.min(), p.max()]])
        iso = IsotonicRegression(out_of_bounds="clip").fit(p, y)
        r = js(f"const p = {json.dumps(p.tolist())}, y = {json.dumps(y.tolist())}; const S = A.fitIso(p, y); const f = A.isoValues(S);"
               f" out = {{ tr: p.map(v => A.isoPredict(S, v, f)), te: {json.dumps(pt.tolist())}.map(v => A.isoPredict(S, v, f)), ties: S.ties }};")
        assert np.max(np.abs(np.array(r["tr"]) - iso.predict(p))) < 1e-12, kind
        assert np.max(np.abs(np.array(r["te"]) - iso.predict(pt))) < 1e-12, kind
        if rnd is not None:
            assert r["ties"] > 0
    # step by step (a few scores per step) ends where one pass ends
    r = js("const d = A.makeA('warp', 300, 21), p = d.z.map(A.sig); const S = A.isoInit(p, d.y); let k = 0; while (!S.done) { A.isoStep(S, 7); k++; }"
           " const F = A.fitIso(p, d.y); out = { a: A.isoValues(S), b: A.isoValues(F), k, blocks: S.blocks.length };")
    assert r["a"] == r["b"] and r["k"] == int(np.ceil(300 / 7)), r["k"]
    f = np.array(r["a"])
    assert np.all(np.diff(f) >= -1e-15) and r["blocks"] == len(set(np.round(f, 12)))


def test_dataset_claims(js):
    # the text of the lab: T > 1 for the overconfident network, T < 1 for the underconfident one; with 500 validation
    # examples Platt beats temperature on the biased model and isotonic has the lowest test ECE on the warped one
    r = js("""const res = {};
      for (const k of ['over', 'under', 'shift', 'warp']) {
        const V = A.makeA(k, 500, A.VAL_SEED), T = A.makeA(k, A.N_TEST, A.TEST_SEED);
        const fits = { T: A.fitT(V.z, V.y), P: A.fitPlatt(V.z, V.y), I: A.fitIso(V.z.map(A.sig), V.y) };
        const e = m => A.metrics(A.apply(m, fits, T.z), T.y, 10, 'width').ece;
        res[k] = { T: 1 / fits.T.beta, none: e('none'), temp: e('temp'), platt: e('platt'), iso: e('iso') };
      } out = res;""")
    assert r["over"]["T"] > 1.5 and r["under"]["T"] < 0.8, r
    assert r["over"]["temp"] < r["over"]["none"] / 2 and r["under"]["temp"] < r["under"]["none"] / 2
    assert r["shift"]["platt"] < r["shift"]["temp"] / 3, r["shift"]
    assert r["warp"]["iso"] < min(r["warp"]["platt"], r["warp"]["temp"]), r["warp"]
    # truth curves: p = σ(s), true chance as stated in the lab's descriptions
    t = js("out = [A.truth('over', 0.9), A.truth('under', 0.6), A.truth('shift', 0.5), A.truth('warp', 0.5)]")
    s9, s6 = np.log(9), np.log(0.6 / 0.4)
    assert np.allclose(t, [expit(s9 / 2.2), expit(s6 / 0.55), expit(-0.9), 0.1 + 0.8 * 0.125], atol=1e-6), t


def test_conformal_quantile_matches_numpy(js):
    s = [0.0, 0.1, 0.2, 0.4, 0.6, 0.7, 0.8, 0.8, 0.9, 0.9, 1.0, 1.0, 1.3, 1.4, 1.4, 1.4, 1.5, 1.7, 2.3]   # section 8.3's example
    r = js(f"out = {{ k: A.kOf(19, 0.1), q: A.quantile({json.dumps(s)}, 0.1) }}")
    assert r == {"k": 18, "q": 1.7}, r
    rng = np.random.default_rng(4)
    cases = []
    for n in (5, 9, 19, 20, 37, 99, 100, 250):
        for a in (0.05, 0.1, 0.2, 0.25, 0.5):
            cases.append((rng.exponential(size=n).round(6).tolist(), a))
    r = js(f"out = {json.dumps(cases)}.map(([s, a]) => [A.kOf(s.length, a), A.quantile(s, a)])")
    for (sc, a), (k, q) in zip(cases, r):
        n = len(sc)
        kk = int(np.ceil(round((n + 1) * (1 - a), 9)))
        assert k == kk, (n, a, k, kk)
        if kk > n:
            assert q == "Infinity", (n, a, q)            # too few points for this α: the band is the whole line
        else:
            assert q == np.sort(sc)[kk - 1] == np.quantile(sc, kk / n, method="inverted_cdf"), (n, a, q)
    # (n + 1)(1 − α) a whole number: n = 19, α = 0.05 gives k = 19 exactly (no rounding up past it)
    assert js("out = A.kOf(19, 0.05)") == 19 and js("out = A.kOf(9, 0.1)") == 9


def test_split_matches_section_and_numpy(js):
    # the lab's split is section 8.3's: same q̂ and coverage as c8callib.conformalRun, for both scores
    r = js("""const m = A.secModel(), out2 = [];
      for (const [mode, sm] of [['abs', 'same'], ['scaled', 'scaled']]) for (const [al, n, s] of [[0.1, 100, 0], [0.2, 30, 3], [0.05, 500, 7]]) {
        const a = A.runB(m, A.secSplit(n, s), al, mode), b = A.L.conformalRun(m, al, n, sm, s);
        out2.push([a.q, b.q, a.cov, b.cov, a.covL, b.covL, a.covR, b.covR, a.width, b.width]);
      }
      const R = A.runB(m, A.secSplit(40, 2), 0.1, 'scaled');
      out = { cmp: out2, cal: R.cal, q: R.q, pts: R.pts.slice(0, 50), mu: R.pts.slice(0, 50).map(p => m.mu(p.x)), sg: R.pts.slice(0, 50).map(p => m.sig(p.x)), csg: R.cal.map(c => m.sig(c.x)), cmu: R.cal.map(c => m.mu(c.x)) };""")
    for row in r["cmp"]:
        assert all(abs(row[i] - row[i + 1]) < 1e-12 for i in range(0, 10, 2)), row
    cal = r["cal"]
    s = np.abs(np.array([c["y"] for c in cal]) - np.array(r["cmu"])) / np.array(r["csg"])
    assert abs(np.quantile(s, int(np.ceil(41 * 0.9)) / 40, method="inverted_cdf") - r["q"]) < 1e-12
    for p, mu, sg in zip(r["pts"], r["mu"], r["sg"]):
        assert p["ok"] == bool(abs(p["y"] - mu) <= r["q"] * sg)


def test_coverage_over_many_splits(js):
    # marginal guarantee: averaged over splits, coverage is k/(n + 1) ≥ 1 − α; a single split is below 1 − α often
    r = js("""const m = A.secModel(), res = {};
      for (const [n, al] of [[20, 0.1], [100, 0.1], [50, 0.2]]) for (const mode of ['abs', 'scaled']) {
        const c = []; for (let s = 0; s < 400; s++) c.push(A.runB(m, A.secSplit(n, s), al, mode).cov);
        res[n + '_' + al + '_' + mode] = { mean: c.reduce((a, b) => a + b, 0) / c.length, below: A.shareBelow(c, 1 - al), k: A.kOf(n, al) };
      }
      const L5 = A.runB(m, A.secSplit(5, 1), 0.1, 'abs');
      out = { res, inf: L5.q, cov5: L5.cov };""")
    for key, v in r["res"].items():
        n, al = int(key.split("_")[0]), float(key.split("_")[1])
        assert abs(v["mean"] - v["k"] / (n + 1)) < 0.012, (key, v)
        assert v["mean"] > 1 - al - 0.01, (key, v)
        assert 0.15 < v["below"] < 0.8, (key, v)
    assert r["inf"] == "Infinity" and r["cov5"] == 1, r


def test_your_tables(js):
    # Part A: two labels any values (the larger is class 1), probabilities or scores, clear errors otherwise
    r = js("out = A.prepareA([...Array(30)].map((_, i) => i % 2 ? 5 : 2), [...Array(30)].map((_, i) => (i % 7) / 7))")
    assert r["kind"] == "prob" and set(r["y"]) == {0, 1} and r["y"][1] == 1 and any("counts as class 1" in n for n in r["notes"]), r
    r = js("out = A.prepareA([...Array(30)].map((_, i) => i % 2), [...Array(30)].map((_, i) => i - 15))")
    assert r["kind"] == "score" and r["z"][0] == -15
    assert "error" in js("out = A.prepareA([...Array(30)].map((_, i) => i % 3), [...Array(30)].map(() => 0.5))")     # three labels
    assert "error" in js("out = A.prepareA([...Array(30)].map(() => 1), [...Array(30)].map((_, i) => i / 30))")       # one class
    assert "error" in js("out = A.prepareA([0, 1, 0], [0.2, 0.8, 0.4])")                                                # too few rows
    # the sample tables parse with the shared reader and give back their own numbers
    r = js("""const D = require(require('path').resolve('site/js/play/data-algo.js'));
      const a = D.parse(A.csvA('prob')), b = D.parse(A.csvA('svm')), c = D.parse(A.csvB('xy')), d = D.parse(A.csvB('pred'));
      const pa = A.prepareA(a.rows.map(r => +r[0]), a.rows.map(r => +r[1])), pb = A.prepareA(b.rows.map(r => +r[0]), b.rows.map(r => +r[1]));
      const pc = A.prepareB(c.rows.map(r => +r[0]), c.rows.map(r => +r[1]), false), pd = A.prepareB(d.rows.map(r => +r[1]), d.rows.map(r => +r[0]), true);
      const sp = A.splitA(pa, 3);
      const run = A.runB(pc.model, A.ownSplit(pc, 120, 0), 0.1, 'scaled'), rd = A.runB(pd.model, A.ownSplit(pd, 100, 0), 0.1, 'abs');
      out = { ka: pa.kind, kb: pb.kind, na: pa.n, h: [sp.val.z.length, sp.test.z.length], ntr: pc.train.X.length, npool: pc.pool.X.length, cov: run.cov, n: run.n, pts: run.pts.length, dp: pd.asPred, dcov: rd.cov, dn: rd.n };""")
    assert r["ka"] == "prob" and r["kb"] == "score" and r["na"] == 600 and r["h"] == [300, 300], r
    assert r["ntr"] == 160 and r["npool"] == 240 and r["n"] == 120 and r["pts"] == 120 and 0.75 < r["cov"] <= 1, r
    assert r["dp"] and r["dn"] == 100 and 0.75 < r["dcov"] <= 1, r
    assert "error" in js("out = A.prepareB([1, 2, 3], [1, 2, 3], false)")
    assert "error" in js("out = A.prepareB([...Array(50)].map(() => 4), [...Array(50)].map((_, i) => i), false)")
