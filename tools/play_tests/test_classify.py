"""Classifier studio (site/js/play/classify-algo.js) against scikit-learn 1.4."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC

GRID = [[a, b] for a in np.linspace(-0.95, 0.95, 9) for b in np.linspace(-0.9, 0.9, 9)]


def run(js, data, model, params, extra=""):
    return js(f"""
const D = M.data2d({data[0]!r}, {{n: {data[1]}, noise: {data[2]}, seed: {data[3]}}});
const m = A.MODELS[{model!r}].fit(D.X, D.y, D.k, {params});
const G = {GRID};
out = {{X: D.X, y: D.y, k: D.k, P: G.map(g => m.proba(g)), PX: D.X.map(x => m.proba(x)) {extra}}};
""")


def close(a, b, tol, what):
    a, b = np.asarray(a, float), np.asarray(b, float)
    err = np.max(np.abs(a - b))
    assert err < tol, f"{what}: max difference {err:.2e} (tolerance {tol:g})"


def test_logistic_binary_and_poly(js):
    for deg, lam in [(1, 0.01), (2, 0.003), (3, 0.01)]:
        r = run(js, ("moons", 80, 0.2, 3), "logreg", f"{{degree: {deg}, lambda: {lam}}}")
        X, y = np.array(r["X"]), np.array(r["y"])
        pf = PolynomialFeatures(deg, include_bias=False)
        sk = LogisticRegression(C=1 / (lam * len(y)), tol=1e-12, max_iter=10000).fit(pf.fit_transform(X), y)
        close(r["P"], sk.predict_proba(pf.transform(GRID)), 2e-5, f"degree {deg}")


def test_logistic_multinomial(js):
    r = run(js, ("blobs3", 90, 0.4, 5), "logreg", "{degree: 1, lambda: 0.01}")
    X, y = np.array(r["X"]), np.array(r["y"])
    sk = LogisticRegression(C=1 / (0.01 * len(y)), tol=1e-12, max_iter=10000).fit(X, y)
    close(r["P"], sk.predict_proba(GRID), 2e-5, "3 classes")


def test_knn(js):
    for w in ["uniform", "distance"]:
        r = run(js, ("blobs3", 60, 0.5, 2), "knn", f"{{k: 7, weights: '{w}'}}")
        sk = KNeighborsClassifier(7, weights=w).fit(r["X"], r["y"])
        close(r["P"], sk.predict_proba(GRID), 1e-9, w)


def test_naive_bayes(js):
    r = run(js, ("overlap", 70, 0.3, 4), "gnb", "{}")
    sk = GaussianNB().fit(r["X"], r["y"])
    close(r["P"], sk.predict_proba(GRID), 1e-9, "GaussianNB")


def test_lda_qda(js):
    r = run(js, ("blobs3", 90, 0.4, 6), "lda", "{}")
    close(r["P"], LinearDiscriminantAnalysis().fit(r["X"], r["y"]).predict_proba(GRID), 1e-8, "LDA")
    r = run(js, ("blobs3", 90, 0.4, 6), "qda", "{reg: 0.05}")
    close(r["P"], QuadraticDiscriminantAnalysis(reg_param=0.05).fit(r["X"], r["y"]).predict_proba(GRID), 1e-8, "QDA")


def test_tree(js):
    for crit in ["gini", "entropy"]:
        r = run(js, ("moons", 100, 0.25, 8), "tree", f"{{maxDepth: 4, criterion: '{crit}'}}",
                ", root: [m.tree.feature, m.tree.threshold]")
        sk = DecisionTreeClassifier(max_depth=4, criterion=crit, random_state=0).fit(r["X"], r["y"])
        assert r["root"][0] == sk.tree_.feature[0] and abs(r["root"][1] - sk.tree_.threshold[0]) < 1e-6, f"{crit} root split {r['root']} vs sklearn {sk.tree_.feature[0], sk.tree_.threshold[0]}"
        close(r["P"], sk.predict_proba(GRID), 1e-9, crit)


def test_gradient_boosting(js):
    for data in [("moons", 80, 0.25, 9), ("blobs3", 90, 0.5, 10)]:
        r = run(js, data, "gboost", "{rounds: 15, lr: 0.3, depth: 2}")
        sk = GradientBoostingClassifier(n_estimators=15, learning_rate=0.3, max_depth=2, random_state=0).fit(r["X"], r["y"])
        # scikit-learn's trees store thresholds in float32, so compare on the training points (never on a threshold)
        close(r["PX"], sk.predict_proba(r["X"]), 1e-9, data[0])


def test_adaboost(js):
    for data in [("circles", 80, 0.2, 11), ("blobs3", 90, 0.6, 16)]:
        r = run(js, data, "ada", "{rounds: 12, lr: 1}", ", alphas: m.stumps.map(s => s.alpha)")
        sk = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=12, algorithm="SAMME", random_state=0).fit(r["X"], r["y"])
        close(r["alphas"], sk.estimator_weights_[:len(r["alphas"])], 1e-6, data[0] + " stage weights")
        close(r["PX"], sk.predict_proba(r["X"]), 1e-9, data[0] + " probabilities")


def test_svm_against_svc(js):
    for kern, extra, data in [("linear", "", ("blobs", 60, 0.5, 12)), ("rbf", ", gamma: 4", ("circles", 70, 0.2, 13)), ("poly", ", gamma: 1, degree: 3, coef0: 1", ("moons", 60, 0.2, 14))]:
        r = js(f"""
const D = M.data2d({data[0]!r}, {{n: {data[1]}, noise: {data[2]}, seed: {data[3]}}});
const m = A.MODELS.svm.fit(D.X, D.y, 2, {{kernel: '{kern}', C: 2{extra}, tol: 1e-7}});
out = {{X: D.X, y: D.y, f: {GRID}.map(g => m.decision(g)[0]), nsv: m.pairs[0].sv.length, conv: m.pairs[0].converged}};
""")
        kw = dict(kernel=kern, C=2, tol=1e-9)
        if kern == "rbf": kw["gamma"] = 4
        if kern == "poly": kw.update(gamma=1, degree=3, coef0=1)
        sk = SVC(**kw).fit(r["X"], r["y"])
        assert r["conv"], f"{kern}: SMO did not converge"
        close(r["f"], sk.decision_function(GRID), 2e-4, f"{kern} decision function")
        assert abs(r["nsv"] - len(sk.support_)) <= 1, f"{kern}: {r['nsv']} support vectors vs sklearn {len(sk.support_)}"


def test_svm_closed_form(js):
    # two points at x1 = -1 and +1: w = (1, 0), b = 0, both are support vectors with alpha = 1/2
    r = js("""const m = A.MODELS.svm.fit([[-1, 0], [1, 0]], [0, 1], 2, {kernel: 'linear', C: 10, tol: 1e-10});
out = {f: [m.decision([0.5, 3])[0], m.decision([0, 0])[0]], a: m.pairs[0].sv.map(t => t.alpha)};""")
    close(r["f"], [0.5, 0.0], 1e-9, "decision values")
    close(r["a"], [0.5, 0.5], 1e-9, "alphas")


def test_forest_is_average_of_trees(js):
    r = js("""const D = M.data2d('moons', {n: 80, noise: 0.2, seed: 15});
const m = A.MODELS.forest.fit(D.X, D.y, 2, {trees: 9, maxDepth: 5, maxFeatures: 2, seed: 3});
const x = [0.1, 0.2], per = m.perTree(x), avg = [0, 1].map(c => per.reduce((s, p) => s + p[c], 0) / per.length);
const same = m.trees.every(t => JSON.stringify(A.growTree(D.X, D.y, t.boot, {K: 2, criterion: 'gini', maxDepth: 5, minLeaf: 1})) === JSON.stringify(t.tree));
out = {p: m.proba(x), avg, same, acc: A.accuracy(m, D.X, D.y)};""")
    close(r["p"], r["avg"], 1e-12, "forest = mean of trees")
    assert r["same"], "each tree should equal CART grown on its bootstrap sample"
    assert r["acc"] > 0.9, f"training accuracy {r['acc']}"


def test_training_step_by_step(js):
    # fitting with {upTo: k} stops after k steps; k = the full count gives the full model, every partial model is a
    # proper classifier, and a tree grown k splits has exactly k splits
    r = js("""
const D = M.data2d('moons', {n: 90, noise: 0.25, seed: 21}), G = [[0.1, 0.2], [-0.5, 0.3], [0.7, -0.4], [0, 0]];
const cases = [['logreg', {degree: 3, lambda: 0.003}], ['tree', {maxDepth: 4}], ['forest', {trees: 8, maxDepth: 5}],
  ['ada', {rounds: 10, lr: 1}], ['gboost', {rounds: 12, lr: 0.3, depth: 2}], ['svm', {kernel: 'rbf', C: 2, gamma: 4}]];
out = cases.map(([key, p]) => {
  const full = A.MODELS[key].fit(D.X, D.y, 2, p), s = A.trainSteps(full);
  const atEnd = A.MODELS[key].fit(D.X, D.y, 2, Object.assign({}, p, {upTo: s.total}));
  const parts = [s.first, Math.floor(s.total / 2)].map(k => A.MODELS[key].fit(D.X, D.y, 2, Object.assign({}, p, {upTo: k})));
  const ok = parts.every(m => G.every(g => { const q = m.proba(g); return q.every(Number.isFinite) && Math.abs(q[0] + q[1] - 1) < 1e-9; }));
  return {key, total: s.total, diff: Math.max(...G.map(g => Math.abs(full.proba(g)[1] - atEnd.proba(g)[1]))), ok,
    splits: key === 'tree' ? [parts[1].splits, Math.floor(s.total / 2)] : null};
});
out.push({none: ['knn', 'gnb', 'lda', 'qda'].map(k => A.trainSteps(A.MODELS[k].fit(D.X, D.y, 2, {}))) });
""")
    for c in r[:-1]:
        assert c["total"] >= 1, f"{c['key']}: no training steps"
        assert c["diff"] < 1e-6, f"{c['key']}: fitting to the last step differs from the full fit by {c['diff']:.2e}"
        assert c["ok"], f"{c['key']}: a partly trained model gave invalid probabilities"
        if c["splits"]: assert c["splits"][0] == c["splits"][1], f"tree: {c['splits'][0]} splits, wanted {c['splits'][1]}"
    assert r[-1]["none"] == [None] * 4, "one-pass models should have no training steps"
