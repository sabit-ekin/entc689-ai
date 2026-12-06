"""Classifier studio's explain modes (site/js/play/classify-views-algo.js): the waterfall adds up.

For every method, with two and three classes, at many places: start + every bar = the total, and the total lands
on the side of the dashed line that matches the model's own prediction (or the case is one the page explains)."""
import json, os

ALGO = os.path.join(os.path.dirname(__file__), "..", "..", "site", "js", "play", "classify-algo.js")
PARAMS = {
    "logreg": {"degree": 3, "lambda": 1e-3}, "knn": {"k": 7}, "gnb": {}, "lda": {}, "qda": {"reg": 0.01},
    "tree": {"maxDepth": 4, "minLeaf": 1, "criterion": "gini"}, "forest": {"trees": 25, "maxDepth": 6, "maxFeatures": 1},
    "ada": {"rounds": 30, "lr": 1, "depth": 1}, "gboost": {"rounds": 40, "lr": 0.3, "depth": 2},
    "svm": {"kernel": "rbf", "C": 1, "gamma": 4},
}


def run(js, data, model, params):
    return js(f"""
const CA = require({json.dumps(os.path.abspath(ALGO))});
const D = M.data2d({json.dumps(data)}, {{n: 120, noise: 0.25, seed: 3}});
const m = CA.MODELS[{json.dumps(model)}].fit(D.X, D.y, D.k, {json.dumps(params)});
const pts = [];
for (let i = 0; i < 9; i++) for (let j = 0; j < 9; j++) pts.push([-0.9 + 0.225 * i, -0.9 + 0.225 * j]);
pts.push(D.X[0], D.X[5]);
out = pts.map(q => {{
  const w = A.margin(m, q, {{ y: D.y }}), all = w.all.reduce((s, t) => s + t.v, 0), shown = w.items.reduce((s, t) => s + t.v, 0);
  return {{ k: D.k, base: w.base[1], all, shown, total: w.total, thr: w.thr, pos: w.pos, neg: w.neg, pred: w.pred, real: CA.predict(m, q), n: w.items.length, note: w.note }};
}});
""")


def check(js, data, k):
    for model, p in PARAMS.items():
        if model == "knn":
            p = dict(p, weights="uniform")
        rows = run(js, data, model, p)
        assert rows[0]["k"] == k, (data, rows[0]["k"])
        for r in rows:
            assert abs(r["base"] + r["all"] - r["total"]) < 1e-6, (data, model, "start + bars != total", r)
            assert abs(r["shown"] - r["all"]) < 1e-6, (data, model, "the grouped bars lose a part", r)
            assert r["n"] <= 12, (data, model, r["n"])
            assert r["pred"] == r["real"], (data, model, "margin uses another prediction", r)
            gap = r["total"] - r["thr"]
            if abs(gap) < 1e-9:
                continue   # a tie: the page says so instead of naming a side
            if k == 2:
                assert (gap > 0) == (r["real"] == 1), (data, model, "the total lands on the wrong side", r)
            else:
                assert r["pos"] == r["real"] and r["neg"] != r["pos"], (data, model, r)
                assert gap > 0, (data, model, "the winner's margin over the runner-up is not positive", r)


def test_two_classes(js):
    check(js, "moons", 2)


def test_three_classes(js):
    check(js, "blobs3", 3)


def test_knn_distance_on_a_point(js):
    r = js(f"""
const CA = require({json.dumps(os.path.abspath(ALGO))});
const D = M.data2d('moons', {{n: 60, noise: 0.2, seed: 1}});
const m = CA.MODELS.knn.fit(D.X, D.y, D.k, {{k: 5, weights: 'distance'}});
const w = A.margin(m, D.X[3], {{ y: D.y }});
out = {{ base: w.base[1], all: w.all.reduce((s, t) => s + t.v, 0), total: w.total, note: w.note }};
""")
    assert abs(r["base"] + r["all"] - r["total"]) < 1e-9 and "exactly on a training point" in r["note"], r
