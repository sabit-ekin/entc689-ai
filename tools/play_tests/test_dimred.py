"""Dimensionality reduction lab (site/js/play/dimred-algo.js) against NumPy, SciPy and scikit-learn 1.4."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap, trustworthiness
from sklearn.neighbors import NearestNeighbors


def close(a, b, tol, what):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, f"{what}: shapes {a.shape} vs {b.shape}"
    err = np.max(np.abs(a - b)) if a.size else 0.0
    assert err < tol, f"{what}: max difference {err:.2e} (tolerance {tol:g})"


def up_to_sign(a, b, tol, what):
    """columns of a equal columns of b up to a sign flip per column"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    for c in range(a.shape[1]):
        s = 1.0 if np.dot(a[:, c], b[:, c]) >= 0 else -1.0
        close(a[:, c], s * b[:, c], tol, f"{what}, column {c}")


def test_pca_against_sklearn(js):
    for name, n in [("roll", 300), ("clusters10", 250), ("digits", 300)]:
        r = js(f"""const D = A.makeData({name!r}, {{n: {n}, seed: 4}}); const p = A.pca(D.X);
out = {{X: D.X, ratio: p.ratio, comps: p.comps, Z: p.Z, values: p.values}};""")
        X = np.array(r["X"])
        sk = PCA().fit(X)
        d = X.shape[1]
        close(r["ratio"][:d], sk.explained_variance_ratio_, 1e-9, f"{name}: explained variance ratio")
        close(r["values"][:d], sk.explained_variance_, 1e-8 * max(1, sk.explained_variance_[0]), f"{name}: eigenvalues")
        k = min(d, 6)
        up_to_sign(np.array(r["comps"])[:k].T, sk.components_[:k].T, 1e-6, f"{name}: principal axes")
        up_to_sign(np.array(r["Z"])[:, :2], sk.transform(X)[:, :2], 1e-6, f"{name}: 2-D scores")


def test_pca_reconstruction_error(js):
    # what the Inspector shows: ||x - x_hat_k||^2 equals the sum of the squared scores that were dropped
    r = js("""const D = A.makeData('digits', {n: 200, seed: 2}); const p = A.pca(D.X);
const rows = [0, 17, 99].map(i => { const z = p.scores(D.X[i], 64), xh = p.reconstruct(z, 10);
  return {err: D.X[i].reduce((s, v, t) => s + (v - xh[t]) ** 2, 0), tail: z.slice(10).reduce((s, v) => s + v * v, 0), xh}; });
out = {X: D.X, rows};""")
    X = np.array(r["X"])
    sk = PCA(n_components=10).fit(X)
    for i, row in zip([0, 17, 99], r["rows"]):
        assert abs(row["err"] - row["tail"]) < 1e-9, f"point {i}: error {row['err']} vs dropped energy {row['tail']}"
        close(row["xh"], sk.inverse_transform(sk.transform(X[i:i + 1]))[0], 1e-8, f"point {i}: reconstruction from 10 components")


def test_classical_mds_recovers_2d_distances(js):
    rng = np.random.default_rng(3)
    Y2 = rng.normal(size=(70, 2)) * [3.0, 1.0]
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    X3 = np.c_[Y2, np.zeros(70)] @ Q.T + [5.0, -2.0, 1.0]
    r = js(f"""const X = {X3.tolist()}; const D2 = A.sqdist(X), m = A.classicalMDS(D2, X.length, 2);
out = {{Y: m.Y, values: m.values, ritz: m.ritz, D2: Array.from(D2)}};""")
    Y = np.array(r["Y"])
    De = np.sqrt(((Y[:, None] - Y[None]) ** 2).sum(-1))
    D0 = np.sqrt(((X3[:, None] - X3[None]) ** 2).sum(-1))
    close(De, D0, 1e-8, "embedded distances vs original distances")
    ritz = np.sort(r["ritz"])[::-1]
    assert abs(ritz[2]) < 1e-8 * ritz[0], f"third eigenvalue should be 0 for flat data, got {ritz[2]}"
    # the eigenvalues of B are the squared lengths along the axes: compare with the centered data
    Xc = X3 - X3.mean(0)
    close(sorted(r["values"], reverse=True), np.linalg.svd(Xc, compute_uv=False)[:2] ** 2, 1e-7, "eigenvalues of B")


def test_isomap_against_sklearn(js):
    for name, n, k in [("roll", 300, 8), ("scurve", 250, 10), ("clusters3", 200, 6)]:
        r = js(f"""const D = A.makeData({name!r}, {{n: {n}, seed: 6}}); const D2 = A.sqdist(D.X), iso = A.isomap(D2, {n}, {k});
out = {{X: D.X, G: Array.from(iso.G), Y: iso.Y, pieces: iso.pieces}};""")
        X = np.array(r["X"])
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sk = Isomap(n_neighbors=k, n_components=2).fit(X)
        close(np.array(r["G"]).reshape(n, n), sk.dist_matrix_, 1e-9, f"{name}: geodesic distances")
        up_to_sign(r["Y"], sk.embedding_, 1e-6 * np.abs(sk.embedding_).max(), f"{name}: embedding")
        if name == "clusters3":
            assert r["pieces"] > 1, "the clusters should give a graph in several pieces (joined like scikit-learn)"


def test_isomap_path_is_shortest(js):
    r = js("""const D = A.makeData('roll', {n: 200, seed: 2}); const D2 = A.sqdist(D.X), iso = A.isomap(D2, 200, 8);
const p = A.path(iso.pred, 200, 3, 150); let L = 0; for (let t = 1; t < p.length; t++) L += Math.sqrt(D2[p[t - 1] * 200 + p[t]]);
out = {L, G: iso.G[3 * 200 + 150], edges: p.slice(1).every((v, t) => iso.adj[p[t]].has(v))};""")
    assert r["edges"], "every step of the path must be an edge of the graph"
    assert abs(r["L"] - r["G"]) < 1e-9, f"path length {r['L']} vs geodesic {r['G']}"


def test_tsne_perplexity_calibration(js):
    for perp in [5, 30, 60]:
        r = js(f"""const D = A.makeData('clusters10', {{n: 180, seed: 1}}); const D2 = A.sqdist(D.X), T = A.tsneP(D2, 180, {perp});
out = {{cond: Array.from(T.cond), H: Array.from(T.Hbits), sigma: T.sigma, X: D.X, P: Array.from(T.P)}};""")
        n = 180
        Pc = np.array(r["cond"]).reshape(n, n)
        close(Pc.sum(1), np.ones(n), 1e-12, "each p(.|i) sums to 1")
        with np.errstate(divide="ignore", invalid="ignore"):
            H = -np.nansum(np.where(Pc > 0, Pc * np.log2(Pc), 0.0), axis=1)
        close(2 ** H, np.full(n, perp), 1e-6 * perp, f"perplexity 2^H(P_i) at target {perp}")
        close(H, r["H"], 1e-8, "entropy reported to the Inspector")
        # p(j|i) really is a Gaussian kernel with the reported sigma_i
        X = np.array(r["X"]); D2 = ((X[:, None] - X[None]) ** 2).sum(-1); s = np.array(r["sigma"])
        K = np.exp(-D2 / (2 * s[:, None] ** 2)); np.fill_diagonal(K, 0); K /= K.sum(1, keepdims=True)
        close(K, Pc, 1e-9, "p(j|i) = Gaussian with sigma_i")
        P = np.array(r["P"]).reshape(n, n)
        close(P, P.T, 1e-15, "P is symmetric"); assert abs(P.sum() - 1) < 1e-12
        try:   # scikit-learn's own binary search (float32), if this private helper is available
            from sklearn.manifold._utils import _binary_search_perplexity
            sk = _binary_search_perplexity(D2.astype(np.float32), float(perp), 0)
            close(sk, Pc, 2e-4, "conditional P vs scikit-learn")
        except ImportError:
            pass


def kl_numpy(P, Y):
    D = ((Y[:, None] - Y[None]) ** 2).sum(-1)
    W = 1 / (1 + D); np.fill_diagonal(W, 0); Q = W / W.sum()
    m = P > 0
    return float(np.sum(P[m] * np.log(P[m] / Q[m])))


def test_tsne_gradient_finite_differences(js):
    r = js("""const D = A.makeData('clusters3', {n: 30, seed: 8}); const T = A.tsneP(A.sqdist(D.X), 30, 8);
const r = M.rng(4), Y = new Float64Array(60).map(() => 2 * r.normal()); const g = A.tsneGrad(T.P, Y, 30, 1);
const pt = A.tsnePoint(T, Y, 30, 5, 1);
out = {P: Array.from(T.P), Y: Array.from(Y), grad: Array.from(g.grad), kl: g.kl, pt: pt.grad, att: pt.attract, rep: pt.repel};""")
    n = 30
    P = np.array(r["P"]).reshape(n, n); Y = np.array(r["Y"]).reshape(n, 2)
    assert abs(kl_numpy(P, Y) - r["kl"]) < 1e-12, "KL(P||Q) as computed in NumPy"
    eps, fd = 1e-6, np.zeros_like(Y)
    for i in range(n):
        for c in range(2):
            Yp, Ym = Y.copy(), Y.copy(); Yp[i, c] += eps; Ym[i, c] -= eps
            fd[i, c] = (kl_numpy(P, Yp) - kl_numpy(P, Ym)) / (2 * eps)
    G = np.array(r["grad"]).reshape(n, 2)
    close(G, fd, 1e-7, "gradient vs central finite differences")
    close(r["pt"], G[5], 1e-12, "Inspector gradient of point 5")
    close(np.add(r["att"], r["rep"]), G[5], 1e-12, "attraction + repulsion = gradient")


def test_tsne_kl_decreases(js):
    r = js("""const D = A.makeData('roll', {n: 200, seed: 3}); const T = A.tsneP(A.sqdist(D.X), 200, 30);
const s1 = A.tsneInit(200, {seed: 2}); for (let t = 0; t < 40; t++) A.tsneStep(s1, T.P, {lr: 5, exag: 1, exagIters: 0, momentum: 0, gains: false});
const s2 = A.tsneInit(200, {seed: 2}); for (let t = 0; t < 600; t++) A.tsneStep(s2, T.P, {lr: 100, exag: 12, exagIters: 100});
out = {plain: s1.hist.map(h => h[1]), full: s2.hist.map(h => h[1])};""")
    plain = np.array(r["plain"])
    assert np.all(np.diff(plain) < 0), f"plain gradient steps must lower KL every step: {plain[:6]}"
    full = np.array(r["full"])
    assert full[-1] < 0.5 * full[100], f"KL after 600 steps {full[-1]:.3f} vs after exaggeration {full[100]:.3f}"
    assert full[599] <= full[300] + 1e-9, f"KL should keep falling in the second phase: {full[300]:.4f} -> {full[599]:.4f}"


def test_trustworthiness_against_sklearn(js):
    r = js("""const D = A.makeData('roll', {n: 250, seed: 5}); const n = 250, D2 = A.sqdist(D.X), no = A.neighborOrder(D2, n);
const p = A.pca(D.X), iso = A.isomap(D2, n, 8); const out2 = {};
for (const [name, Y] of [['pca', p.Y], ['iso', iso.Y]]) for (const k of [5, 10]) out2[name + k] = A.trustworthiness(no.rank, n, A.knnLists(A.sqdist(Y), n, k), k);
out = {X: D.X, Yp: p.Y, Yi: iso.Y, T: out2, pres: A.preservation(A.knnLists(D2, n, 10), A.knnLists(A.sqdist(p.Y), n, 10))};""")
    X = np.array(r["X"])
    for name, Y in [("pca", r["Yp"]), ("iso", r["Yi"])]:
        for k in [5, 10]:
            sk = trustworthiness(X, np.array(Y), n_neighbors=k)
            assert abs(sk - r["T"][f"{name}{k}"]) < 1e-12, f"{name} k={k}: {r['T'][f'{name}{k}']} vs sklearn {sk}"
    a = NearestNeighbors(n_neighbors=11).fit(X).kneighbors(X, return_distance=False)[:, 1:]
    Yp = np.array(r["Yp"]); b = NearestNeighbors(n_neighbors=11).fit(Yp).kneighbors(Yp, return_distance=False)[:, 1:]
    pres = np.mean([len(set(a[i]) & set(b[i])) / 10 for i in range(len(X))])
    assert abs(pres - r["pres"]) < 1e-12, f"neighbor preservation {r['pres']} vs {pres}"


# ---------- any number of dimensions, "Your data" tables, and the explain modes ----------
import os

PLAY = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "site")
DATA_ALGO = os.path.join(PLAY, "js", "play", "data-algo.js")
SAMPLES = os.path.join(PLAY, "data", "samples")


def test_methods_work_in_any_dimension(js):
    rng = np.random.default_rng(11)
    for d in [2, 7]:
        X = rng.normal(size=(120, d)) * np.linspace(2.0, 0.5, d) + rng.normal(size=d)
        r = js(f"""const X = {X.tolist()}; const n = X.length, D2 = A.sqdist(X), p = A.pca(X), v = A.view3(X, p);
const iso = A.isomap(D2, n, 8), mds = A.classicalMDS(D2, n, 2), T = A.tsneP(D2, n, 15);
out = {{ratio: p.ratio, Z: p.Z, v, G: Array.from(iso.G), Y: mds.Y, H: Array.from(T.Hbits)}};""")
        sk = PCA().fit(X)
        close(r["ratio"], sk.explained_variance_ratio_, 1e-9, f"d = {d}: explained variance ratio")
        up_to_sign(np.array(r["Z"]), sk.transform(X), 1e-6, f"d = {d}: scores")
        v = np.array(r["v"])
        assert v.shape == (120, 3), f"d = {d}: the 3-D view needs three coordinates, got {v.shape}"
        close(v[:, :min(d, 3)], np.array(r["Z"])[:, :min(d, 3)], 1e-12, f"d = {d}: 3-D view = first principal components")
        if d < 3:
            assert np.all(v[:, d:] == 0), "missing coordinates of the 3-D view are padded with zeros"
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ski = Isomap(n_neighbors=8, n_components=2).fit(X)
        close(np.array(r["G"]).reshape(120, 120), ski.dist_matrix_, 1e-9, f"d = {d}: geodesic distances")
        Y = np.array(r["Y"])
        up_to_sign(Y, sk.transform(X)[:, :2], 1e-6 * np.abs(Y).max(), f"d = {d}: classical MDS = PCA scores")
        close(2 ** np.array(r["H"]), np.full(120, 15.0), 1e-6 * 15, f"d = {d}: t-SNE perplexity")


def _table(js, name, label, extra=""):
    path = os.path.join(SAMPLES, name)
    return js(f"""const DA = require({DATA_ALGO!r}), fs = require('fs');
const b = DA.build(DA.parse(fs.readFileSync({path!r}, 'utf8')), {{kind: 'points', label: {label}, x: 'pca', maxClasses: 10, maxRows: 500, seed: 1}});
{extra}""")


def test_your_data_tables(js):
    # what the lab uses from a table: every number column of the rows kept, standardized (population standard deviation)
    r = _table(js, "wine.csv", 13, """const Z = b.full.Z, n = Z.length, D2 = A.sqdist(Z), p = A.pca(Z), iso = A.isomap(D2, n, 8);
out = {Z, names: b.full.names, y: b.y, classes: b.classes, ratio: p.ratio, S: p.Z, G: Array.from(iso.G)};""")
    import csv
    with open(os.path.join(SAMPLES, "wine.csv")) as f:
        rows = list(csv.reader(f))
    raw = np.array([[float(v) for v in row[:13]] for row in rows[1:]])
    std = (raw - raw.mean(0)) / raw.std(0)
    close(r["Z"], std, 1e-9, "wine: standardized columns")
    assert len(r["names"]) == 13 and r["classes"] == sorted(set(row[13] for row in rows[1:]), key=lambda c: [row[13] for row in rows[1:]].index(c)), "wine: 13 columns, 3 cultivars"
    sk = PCA().fit(std)
    close(r["ratio"], sk.explained_variance_ratio_, 1e-9, "wine: explained variance ratio")
    up_to_sign(np.array(r["S"])[:, :3], sk.transform(std)[:, :3], 1e-6, "wine: scores")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ski = Isomap(n_neighbors=8, n_components=2).fit(std)
    close(np.array(r["G"]).reshape(len(std), len(std)), ski.dist_matrix_, 1e-9, "wine: geodesic distances")
    # no groups (label -1): every row, every number column; and the row cap of the lab (500)
    r = _table(js, "iris.csv", -1, "out = {n: b.full.Z.length, d: b.full.Z[0].length, unl: !!b.unlabeled};")
    assert r == {"n": 150, "d": 4, "unl": True}, f"iris without groups: {r}"
    r = _table(js, "breast-cancer.csv", 30, "out = {n: b.full.Z.length, d: b.full.Z[0].length, k: b.classes.length};")
    assert r["n"] == 500 and r["d"] == 30 and r["k"] == 2, f"breast cancer capped at 500 rows: {r}"


def test_pca_terms_add_up(js):
    # Detective: z_c = sum over features of loading x centered feature; the top terms plus the bucket equal the score
    for name in ["roll", "clusters10", "digits"]:
        r = js(f"""const D = A.makeData({name!r}, {{n: 200, seed: 3}}); const p = A.pca(D.X);
out = {{X: D.X, Z: p.Z, t: [5, 77, 150].map(i => [0, 1].map(c => {{ const e = A.pcaTerms(p, D.X[i], c, 6);
  return {{total: e.total, shown: e.shown.map(s => s.term), ws: e.shown.map(s => s.w * s.v), rest: e.rest.sum, count: e.rest.count}}; }}))}};""")
        X = np.array(r["X"]); sk = PCA().fit(X); S = sk.transform(X); Z = np.array(r["Z"])
        for i, row in zip([5, 77, 150], r["t"]):
            for c, e in enumerate(row):
                parts = sum(e["shown"]) + e["rest"]
                assert abs(parts - e["total"]) < 1e-9, f"{name} #{i} z{c + 1}: parts {parts} vs total {e['total']}"
                assert abs(e["total"] - Z[i, c]) < 1e-9, f"{name} #{i} z{c + 1}: sum {e['total']} vs score {Z[i, c]}"
                assert abs(abs(e["total"]) - abs(S[i, c])) < 1e-7, f"{name} #{i} z{c + 1}: vs scikit-learn {S[i, c]}"
                close(e["shown"], e["ws"], 1e-15, "each term is loading x centered value")
                assert len(e["shown"]) + e["count"] == X.shape[1], "every feature is counted once"
                a = np.abs(e["shown"]); assert np.all(np.diff(a) <= 1e-15), "the largest terms are shown first"


def test_mds_terms_and_double_centering(js):
    # Detective for MDS and Isomap: B_ij = -1/2 (D2_ij - r_i - r_j + g) and y_ic = sum_j B_ij y_jc / lambda_c
    r = js("""const D = A.makeData('roll', {n: 220, seed: 4}), n = 220, D2 = A.sqdist(D.X);
const fits = {euc: A.classicalMDS(D2, n, 2), man: A.classicalMDS(A.sqManhattan(D.X), n, 2)};
const iso = A.isomap(D2, n, 8); fits.iso = {B: iso.B, Y: iso.Y, values: iso.values};
const D2s = {euc: D2, man: A.sqManhattan(D.X), iso: iso.G2};
out = {X: D.X, res: {}};
for (const k of ['euc', 'man', 'iso']) { const f = fits[k];
  out.res[k] = [3, 101].map(i => ({y: f.Y[i], cp: A.centerParts(D2s[k], n, i, 17), B: f.B[i * n + 17], Bii: f.B[i * n + i], cpi: A.centerParts(D2s[k], n, i, i),
    t: [0, 1].map(c => { const e = A.mdsTerms(f.B, f.Y, f.values[c], n, i, c, 6); return {total: e.total, parts: e.shown.reduce((s, x) => s + x.term, 0) + e.rest.sum, count: e.shown.length + e.rest.count}; })})); }""")
    X = np.array(r["X"]); Xc = X - X.mean(0)
    for k, rows in r["res"].items():
        for i, row in zip([3, 101], rows):
            assert abs(row["cp"]["b"] - row["B"]) < 1e-9 * max(1, abs(row["B"])), f"{k} #{i}: double-centered entry {row['cp']['b']} vs B {row['B']}"
            assert abs(row["cpi"]["b"] - row["Bii"]) < 1e-9 * max(1, abs(row["Bii"])), f"{k} #{i}: diagonal entry"
            if k == "euc":
                assert abs(row["B"] - Xc[i] @ Xc[17]) < 1e-9, f"#{i}: with Euclidean distances B is the centered inner product"
            for c, e in enumerate(row["t"]):
                assert e["count"] == 220, "every point is counted once"
                assert abs(e["parts"] - e["total"]) < 1e-9 * max(1, abs(e["total"])), f"{k} #{i} y{c + 1}: parts vs total"
                assert abs(e["total"] - row["y"][c]) < 1e-6 * max(1, abs(row["y"][c])), f"{k} #{i} y{c + 1}: sum {e['total']} vs coordinate {row['y'][c]}"


def test_showdown_and_guess(js):
    r = js("""const D = A.makeData('roll', {n: 200, seed: 2}), n = 200, D2 = A.sqdist(D.X), no = A.neighborOrder(D2, n), k = 8;
const orig = no.order.map(o => o.slice(0, k)), p = A.pca(D.X), iso = A.isomap(D2, n, 8);
const ka = A.knnLists(A.sqdist(iso.Y), n, k), kb = A.knnLists(A.sqdist(p.Y), n, k), s = A.showdown(orig, ka, kb);
out = {per: s.per.map(q => [q.both, q.onlyA, q.onlyB, q.neither]), presA: s.presA, presB: s.presB, gap: s.gap,
  pa: A.preservation(orig, ka), pb: A.preservation(orig, kb), orig, ka, kb,
  w1: A.winners({pca: 0.9, mds: 0.9, iso: 0.97, tsne: 0.9695}, 5e-4), w2: A.winners({pca: 0.9, mds: 0.9 - 1e-12, iso: 0.8, tsne: 0.7}, 5e-4)};""")
    for i, (both, oa, ob, ne) in enumerate(r["per"]):
        o, a, b = set(r["orig"][i]), set(r["ka"][i]), set(r["kb"][i])
        assert set(both) == o & a & b and set(oa) == (o & a) - b and set(ob) == (o & b) - a and set(ne) == o - a - b, f"point {i}: the four groups"
        assert len(both) + len(oa) + len(ob) + len(ne) == 8, f"point {i}: the groups hold all k neighbors"
        assert r["gap"][i] == len(oa) - len(ob)
    assert abs(r["presA"] - r["pa"]) < 1e-12 and abs(r["presB"] - r["pb"]) < 1e-12, "showdown shares = neighbor preservation"
    assert sorted(r["w1"]) == ["iso", "tsne"], f"winners within the tolerance: {r['w1']}"
    assert sorted(r["w2"]) == ["mds", "pca"], f"PCA and MDS tie: {r['w2']}"


def test_tsne_p_against_q_for_a_point(js):
    # Detective for t-SNE: p(j|i) in the data and q(j|i) in the map each sum to 1; q(j|i) is the Student-t kernel
    r = js("""const D = A.makeData('clusters3', {n: 60, seed: 3}); const T = A.tsneP(A.sqdist(D.X), 60, 10);
const s = A.tsneInit(60, {seed: 1}); for (let t = 0; t < 150; t++) A.tsneStep(s, T.P, {});
const pt = A.tsnePoint(T, s.Y, 60, 7, 1); out = {rows: pt.rows, Y: Array.from(s.Y), cond: Array.from(T.cond)};""")
    rows = r["rows"]; Y = np.array(r["Y"]).reshape(60, 2)
    assert abs(sum(x["pc"] for x in rows) - 1) < 1e-12 and abs(sum(x["qc"] for x in rows) - 1) < 1e-12, "p(.|i) and q(.|i) sum to 1"
    w = 1 / (1 + ((Y[7] - Y) ** 2).sum(1)); w[7] = 0; q = w / w.sum()
    close([x["qc"] for x in rows], [q[x["j"]] for x in rows], 1e-14, "q(j|i) of point 7")
    close([x["pc"] for x in rows], [r["cond"][7 * 60 + x["j"]] for x in rows], 1e-15, "p(j|i) of point 7")
    assert all(rows[t]["pc"] >= rows[t + 1]["pc"] for t in range(len(rows) - 1)), "neighbors with the largest p first"
