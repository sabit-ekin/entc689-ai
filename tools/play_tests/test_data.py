"""The "Your data" reader (site/js/play/data-algo.js): parsing, columns, classes, PCA and scaling,
checked against Python's csv module, NumPy and scikit-learn on the real sample tables."""
import csv, io, json, os
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

SAMPLES = os.path.join(os.path.dirname(__file__), "..", "..", "site", "data", "samples")
read = lambda name: open(os.path.join(SAMPLES, name)).read()


def test_parse_edge_cases(js):
    text = '﻿name,"note, with comma",value\r\n"a ""quoted"" word",x,1.5\r\nb,"two\nlines",2e3\r\n\r\n'
    r = js(f"out = A.parse({json.dumps(text)})")
    ref = list(csv.reader(io.StringIO(text.lstrip("﻿"))))
    ref = [[c.strip() for c in row] for row in ref if any(c.strip() for c in row)]
    assert r["header"] == ref[0], r["header"]
    assert r["rows"] == ref[1:], r["rows"]
    for delim, txt in [("\t", "a\tb\tc\n1\t2\tx\n3\t4\ty\n"), (";", "a;b;c\n1,5;2;x\n3;4,25;y\n"), ("|", "a|b\n1|2\n")]:
        r = js(f"out = A.parse({json.dumps(txt)})")
        assert r["delim"] == delim, (delim, r["delim"])
    r = js("out = A.parse('a;b;c\\n1,5;2;x\\n3;4,25;y\\n')")
    assert r["rows"][0][0] == "1.5" and r["rows"][1][1] == "4.25", r["rows"]
    r = js("out = A.parse('1,2,a\\n3,4,b\\n5,6,a\\n')")
    assert not r["hasHeader"] and r["header"] == ["column 1", "column 2", "column 3"] and len(r["rows"]) == 3, r
    r = js("out = A.parse('x,y,cls\\n1,2\\n3,4,b,extra\\n')")
    assert r["rows"] == [["1", "2", ""], ["3", "4", "b"]] and any("padded" in n for n in r["notes"]), r
    for bad in ["''", "'just one column\\n1\\n2'", "'a,b\\n'"]:
        assert "error" in js(f"out = A.parse({bad})"), bad


def test_columns_and_guess(js):
    r = js(f"const t = A.parse({json.dumps(read('iris.csv'))}); out = {{cols: A.describe(t), g: A.guess(A.describe(t))}}")
    cols = r["cols"]
    assert [c["numeric"] for c in cols] == [True] * 4 + [False]
    assert cols[4]["unique"] == 3 and r["g"] == {"label": 4, "x": 0, "y": 1}, r["g"]
    r = js("const t = A.parse('a,b,c\\n1,NA,x\\n2,?,y\\n3,7,x\\n'); out = A.describe(t)")
    assert r[1]["numeric"] and r[1]["nMissing"] == 2, r[1]


def test_build_scales_and_unscales(js):
    r = js(f"""const t = A.parse({json.dumps(read('iris.csv'))});
const b = A.build(t, {{label: 4, x: 2, y: 3}});
out = {{X: b.X, y: b.y, classes: b.classes, counts: b.counts, back: b.X.map(p => [A.unscale(b.axes[0], p[0]), A.unscale(b.axes[1], p[1])]), notes: b.notes}};""")
    rows = list(csv.reader(io.StringIO(read("iris.csv"))))[1:]
    raw = np.array([[float(row[2]), float(row[3])] for row in rows])
    X = np.array(r["X"])
    assert r["classes"] == ["setosa", "versicolor", "virginica"] and r["counts"] == [50, 50, 50]
    assert np.allclose(X.min(0), -0.9) and np.allclose(X.max(0), 0.9), (X.min(0), X.max(0))
    assert np.allclose(np.array(r["back"]), raw, atol=1e-9)
    assert any("repeat" in n for n in r["notes"]), "Iris petal values repeat; the reader should say so"
    # 'same' scale keeps the ratio of the two spans
    r = js(f"const b = A.build(A.parse({json.dumps(read('iris.csv'))}), {{label: 4, x: 2, y: 3, scale: 'same'}}); out = b.X")
    X = np.array(r)
    ratio = (X[:, 1].max() - X[:, 1].min()) / (X[:, 0].max() - X[:, 0].min())
    assert abs(ratio - np.ptp(raw[:, 1]) / np.ptp(raw[:, 0])) < 1e-9, ratio


def test_pca_matches_sklearn(js):
    for name, label in [("iris.csv", 4), ("wine.csv", 13)]:
        r = js(f"const b = A.build(A.parse({json.dumps(read(name))}), {{label: {label}, x: 'pca', maxRows: 1000}}); out = {{S: b.pca.scores, ex: b.pca.explained, n: b.X.length}}")
        rows = list(csv.reader(io.StringIO(read(name))))[1:]
        Z = np.array([[float(v) for i, v in enumerate(row) if i != label] for row in rows])
        sk = PCA(2).fit(StandardScaler().fit_transform(Z))
        S = sk.transform(StandardScaler().fit_transform(Z))
        mine = np.array(r["S"])
        for k in range(2):   # principal directions are defined up to sign
            s = np.sign(np.dot(mine[:, k], S[:, k]))
            assert np.allclose(mine[:, k], s * S[:, k], atol=1e-6), (name, k, np.abs(mine[:, k] - s * S[:, k]).max())
        assert np.allclose(r["ex"], sk.explained_variance_ratio_, atol=1e-9), (name, r["ex"], sk.explained_variance_ratio_)


def test_subsample_keeps_class_shares(js):
    r = js(f"const b = A.build(A.parse({json.dumps(read('breast-cancer.csv'))}), {{label: 30, x: 0, y: 1, maxRows: 300, seed: 3}}); out = {{n: b.X.length, counts: b.counts, classes: b.classes, notes: b.notes, rep: b.report}}")
    assert r["n"] <= 300 and r["n"] >= 298, r["n"]
    full = {"malignant": 212, "benign": 357}
    for c, n in zip(r["classes"], r["counts"]):
        assert abs(n - full[c] * 300 / 569) <= 1, (c, n)
    assert r["rep"]["usable"] == 569 and any("random" in n for n in r["notes"])
    a = js(f"out = A.build(A.parse({json.dumps(read('breast-cancer.csv'))}), {{label: 30, x: 0, y: 1, seed: 3}}).X")
    b = js(f"out = A.build(A.parse({json.dumps(read('breast-cancer.csv'))}), {{label: 30, x: 0, y: 1, seed: 3}}).X")
    assert a == b, "the same seed must give the same sample"


def test_classes_missing_and_errors(js):
    many = "x,y,c\n" + "".join(f"{i % 7},{(i * 3) % 5},{'abcde'[i % 5] if i % 10 else 'a'}\n" for i in range(60))
    r = js(f"const b = A.build(A.parse({json.dumps(many)}), {{label: 2, x: 0, y: 1}}); out = {{c: b.classes, notes: b.notes}}")
    assert len(r["c"]) == 3 and r["c"][0] == "a" and any("left out" in n for n in r["notes"]), r
    r = js(f"const b = A.build(A.parse({json.dumps(many)}), {{label: 2, x: 0, y: 1, keep: ['d', 'e']}}); out = b.classes")
    assert r == ["d", "e"], r
    miss = "x,y,c\n1,2,a\n,3,b\n4,NA,a\n5,6,b\n7,8,\n9,1,a\n2,2,b\n"
    r = js(f"const b = A.build(A.parse({json.dumps(miss)}), {{label: 2, x: 0, y: 1}}); out = {{n: b.X.length, notes: b.notes}}")
    assert r["n"] == 4 and any("3 rows" in n for n in r["notes"]), r
    errs = {
        "one class": ("x,y,c\n1,2,a\n3,4,a\n", "{label: 2, x: 0, y: 1}"),
        "numeric label": ("x,y,v\n" + "".join(f"{i},{i * i % 7},{i * 1.5}\n" for i in range(40)), "{label: 2, x: 0, y: 1}"),
        "same column": ("x,y,c\n1,2,a\n3,4,b\n", "{label: 2, x: 0, y: 0}"),
        "text axis": ("x,y,c\n1,u,a\n3,v,b\n", "{label: 2, x: 0, y: 1}"),
        "constant": ("x,y,c\n1,5,a\n3,5,b\n4,5,a\n", "{label: 2, x: 0, y: 1}"),
    }
    for what, (txt, spec) in errs.items():
        r = js(f"out = A.build(A.parse({json.dumps(txt)}), {spec})")
        assert "error" in r, (what, r)


def test_models_on_real_data(js):
    """Real data brings duplicates and quantized values; the classifiers must still agree with scikit-learn."""
    cls = os.path.join(os.path.dirname(__file__), "..", "..", "site", "js", "play", "classify-algo.js")
    r = js(f"""const C = require({json.dumps(cls)});
const b = A.build(A.parse({json.dumps(read('iris.csv'))}), {{label: 4, x: 2, y: 3}});
const G = [[-0.5, -0.5], [0.1, 0.2], [0.4, 0.3], [0.8, 0.85], [-0.9, -0.9]];
const k = C.MODELS.knn.fit(b.X, b.y, 3, {{k: 7, weights: 'distance', metric: 'euclid'}});
const g = C.MODELS.gnb.fit(b.X, b.y, 3, {{}});
const q = C.MODELS.qda.fit(b.X, b.y, 3, {{reg: 0}});
out = {{X: b.X, y: b.y, G, knn: G.concat(b.X.slice(0, 5)).map(x => k.proba(x)), gnb: G.map(x => g.proba(x)), qda: G.map(x => q.proba(x))}};""")
    X, y, G = np.array(r["X"]), np.array(r["y"]), np.array(r["G"])
    assert np.isfinite(np.array(r["knn"])).all(), "k-NN with 1/distance votes must handle points that sit on a training point"
    sk = KNeighborsClassifier(7, weights="distance").fit(X, y)
    assert (np.argmax(r["knn"][:5], 1) == sk.predict(G)).all()
    assert np.allclose(r["gnb"], GaussianNB(var_smoothing=1e-9).fit(X, y).predict_proba(G), atol=1e-6)
    assert np.allclose(r["qda"], QuadraticDiscriminantAnalysis(reg_param=0).fit(X, y).predict_proba(G), atol=1e-6)


def test_points_and_target_kinds(js):
    """No-label points (clustering, dimensionality reduction) and a numeric target (regression), with the
    standardized full table that labs working in more than two dimensions use."""
    iris = read("iris.csv")
    r = js(f"const t = A.parse({json.dumps(iris)}); out = A.build(t, {{kind: 'points', label: -1, x: 0, y: 2}})")
    assert "error" not in r, r
    assert r["unlabeled"] and len(r["X"]) == 150 and set(r["y"]) == {0} and r["classes"] == [], (len(r["X"]), r["classes"])
    Z = np.array(r["full"]["Z"]); ref = StandardScaler().fit_transform(np.loadtxt(io.StringIO(iris), delimiter=",", skiprows=1, usecols=range(4)))
    assert r["full"]["names"] == list(csv.reader(io.StringIO(iris)))[0][:4] and np.allclose(Z, ref, atol=1e-9), "full table is not the standardized numbers"
    r = js(f"const t = A.parse({json.dumps(iris)}); out = A.build(t, {{kind: 'points', label: 4, x: 'pca', maxClasses: 8}})")
    assert "error" not in r and len(r["classes"]) == 3 and len(r["X"]) == 150, r.get("error")
    # target: petal width from petal length, in the box, and back to the table's own units
    r = js(f"const t = A.parse({json.dumps(iris)}); const b = A.build(t, {{kind: 'target', label: 3, x: 2}}); out = {{b, back: b.X.map(p => [A.unscale(b.axes[0], p[0]), A.unscale(b.axes[1], p[1])])}}")
    b = r["b"]; raw = np.loadtxt(io.StringIO(iris), delimiter=",", skiprows=1, usecols=(2, 3))
    assert b["target"] and len(b["X"]) == 150 and set(b["y"]) == {0}, b.get("error")
    X = np.array(b["X"]); assert np.isclose(X.min(), -0.9) and np.isclose(X.max(), 0.9)
    assert np.allclose(np.array(r["back"]), raw, atol=1e-9), "target scaling does not invert"
    assert b["full"]["names"] == list(csv.reader(io.StringIO(iris)))[0][:3], b["full"]["names"]
    r = js(f"const t = A.parse({json.dumps(iris)}); out = A.build(t, {{kind: 'target', label: 3, x: 'pca'}})")
    pc1 = PCA(1).fit(StandardScaler().fit_transform(np.loadtxt(io.StringIO(iris), delimiter=",", skiprows=1, usecols=range(3))))
    assert abs(r["pca"]["explained"][0] - pc1.explained_variance_ratio_[0]) < 1e-9, r["pca"]["explained"]
    for spec, word in [("{kind: 'target', label: 4, x: 0}", "text"), ("{kind: 'target', label: 3, x: 3}", "target"), ("{kind: 'target', label: 3, x: 4}", "text")]:
        e = js(f"const t = A.parse({json.dumps(iris)}); out = A.build(t, {spec})")
        assert "error" in e and word in e["error"], (spec, e)
