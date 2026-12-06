"""Clustering lab (site/js/play/cluster-algo.js) against scikit-learn 1.4, SciPy 1.12 and NumPy."""
import json
import warnings
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.stats import multivariate_normal
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, adjusted_rand_score


def data(js, name, n, noise, seed):
    return np.array(js(f"out = A.makeData({name!r}, {{n: {n}, noise: {noise}, seed: {seed}}}).X;"))


def close(a, b, tol, what):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, f"{what}: shapes {a.shape} vs {b.shape}"
    err = np.max(np.abs(a - b)) if a.size else 0.0
    assert err < tol, f"{what}: max difference {err:.2e} (tolerance {tol:g})"


def test_kmeans_lloyd_vs_sklearn(js):
    for name, k, seed in [("blobs", 3, 2), ("aniso", 3, 3), ("smiley", 4, 4), ("moons", 5, 5)]:
        r = js(f"""
const D = A.makeData({name!r}, {{n: 160, noise: 0.3, seed: {seed}}});
const s = A.seed(D.X, {k}, 'plusplus', M.rng(11)), m = A.kmeans(D.X, s.C);
out = {{X: D.X, C0: s.C, C: m.C, labels: m.labels, inertia: m.inertia}};""")
        sk = KMeans(n_clusters=k, init=np.array(r["C0"]), n_init=1, tol=0, algorithm="lloyd", max_iter=500).fit(np.array(r["X"]))
        assert list(sk.labels_) == r["labels"], f"{name}: labels differ from sklearn"
        close(r["C"], sk.cluster_centers_, 1e-10, f"{name} centers")
        close(r["inertia"], sk.inertia_, 1e-9, f"{name} inertia")


def test_kmeans_half_steps(js):
    # one assign half-step and one update half-step, against NumPy
    r = js("""const D = A.makeData('blobs', {n: 90, noise: 0.4, seed: 7}), C = [[-0.5, 0.2], [0.4, 0.4], [0.1, -0.6]];
const a = A.kmAssign(D.X, C), u = A.kmUpdate(D.X, a.labels, C);
out = {X: D.X, C, labels: a.labels, D: a.D, inertia: a.inertia, C1: u.C, counts: u.counts};""")
    X, C = np.array(r["X"]), np.array(r["C"])
    D = ((X[:, None, :] - C[None]) ** 2).sum(-1)
    close(r["D"], D, 1e-12, "squared distances")
    assert list(D.argmin(1)) == r["labels"], "assignment = argmin of squared distance"
    close(r["inertia"], D.min(1).sum(), 1e-12, "inertia")
    lab = np.array(r["labels"])
    close(r["C1"], [X[lab == c].mean(0) for c in range(3)], 1e-12, "update = cluster means")


def test_kmeanspp_probabilities(js):
    r = js("""const D = A.makeData('blobs', {n: 50, noise: 0.3, seed: 3}), C = [D.X[4].slice(), D.X[30].slice()];
out = {X: D.X, C, pp: A.seedProbs(D.X, C, 'plusplus'), rnd: A.seedProbs(D.X, C, 'random'), first: A.seedProbs(D.X, [], 'plusplus')};""")
    X, C = np.array(r["X"]), np.array(r["C"])
    d2 = ((X[:, None, :] - C[None]) ** 2).sum(-1).min(1)
    close(r["pp"], d2 / d2.sum(), 1e-12, "D^2 sampling probabilities")
    free = (d2 > 0).astype(float)
    close(r["rnd"], free / free.sum(), 1e-12, "random seeding: uniform over unchosen points")
    close(r["first"], np.full(len(X), 1 / len(X)), 1e-15, "first center uniform")


def _gmm_run(js, name, n, seed, K, steps, floor):
    return js(f"""
const D = A.makeData({name!r}, {{n: {n}, noise: 0.3, seed: {seed}}});
const s = A.seed(D.X, {K}, 'plusplus', M.rng(5)), G0 = A.gmmInit(D.X, s.C);
let G = G0; const lls = [];
for (let t = 0; t < {steps}; t++) {{ const e = A.gmmE(D.X, G); lls.push(e.ll); G = A.gmmM(D.X, e.R, {floor}); }}
out = {{X: D.X, G0, G, lls, final: A.gmmE(D.X, G).ll}};""")


def test_gmm_em_vs_sklearn(js):
    for name, K, steps, floor in [("blobs", 3, 6, 1e-6), ("aniso", 3, 10, 1e-3), ("smiley", 4, 4, 1e-2)]:
        r = _gmm_run(js, name, 150, 9, K, steps, floor)
        X, G0 = np.array(r["X"]), r["G0"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sk = GaussianMixture(K, covariance_type="full", weights_init=G0["pi"], means_init=G0["mu"],
                                 precisions_init=[np.linalg.inv(S) for S in G0["S"]], max_iter=steps, tol=0,
                                 reg_covar=floor, n_init=1).fit(X)
        close(r["G"]["mu"], sk.means_, 1e-8, f"{name} means")
        close(r["G"]["pi"], sk.weights_, 1e-8, f"{name} weights")
        close(r["G"]["S"], sk.covariances_, 1e-8, f"{name} covariances")
        # lower_bound_ is the mean log-likelihood of the last E-step (before the last M-step)
        close(r["lls"][-1] / len(X), sk.lower_bound_, 1e-9, f"{name} log-likelihood of the last E-step")
        close(r["final"] / len(X), sk.score(X), 1e-9, f"{name} log-likelihood after the last M-step")


def test_gmm_responsibilities_formula(js):
    r = js("""const D = A.makeData('blobs', {n: 40, noise: 0.3, seed: 1});
const G = {pi: [0.5, 0.3, 0.2], mu: [[-0.4, 0.3], [0.5, 0.5], [0.3, -0.5]], S: [[[0.04, 0.01], [0.01, 0.03]], [[0.01, 0], [0, 0.01]], [[0.02, -0.005], [-0.005, 0.01]]]};
const e = A.gmmE(D.X, G); out = {X: D.X, G, R: e.R, ll: e.ll, ln: D.X.slice(0, 5).map(x => A.logN(x, G.mu[0], G.S[0]))};""")
    X, G = np.array(r["X"]), r["G"]
    dens = np.stack([p * multivariate_normal(m, S).pdf(X) for p, m, S in zip(G["pi"], G["mu"], G["S"])], 1)
    close(r["R"], dens / dens.sum(1, keepdims=True), 1e-12, "responsibilities")
    close(r["ll"], np.log(dens.sum(1)).sum(), 1e-9, "log-likelihood")
    close(r["ln"], multivariate_normal(G["mu"][0], G["S"][0]).logpdf(X[:5]), 1e-12, "log N(x|mu, Sigma)")


def test_gmm_k1_and_monotone(js):
    r = js("""const D = A.makeData('aniso', {n: 120, noise: 0.3, seed: 2});
const G = A.gmmM(D.X, D.X.map(() => [1]), 0);
out = {X: D.X, mu: G.mu[0], S: G.S[0], pi: G.pi};""")
    X = np.array(r["X"])
    close(r["mu"], X.mean(0), 1e-12, "K=1 mean = sample mean")
    close(r["S"], np.cov(X.T, bias=True), 1e-12, "K=1 covariance = sample covariance (divisor n)")
    close(r["pi"], [1.0], 1e-12, "K=1 weight")
    for name, K in [("smiley", 4), ("moons", 3), ("uniform", 5)]:
        lls = _gmm_run(js, name, 200, 4, K, 40, 1e-4)["lls"]
        worst = min(b - a for a, b in zip(lls, lls[1:]))
        assert worst > -1e-8, f"{name}: EM log-likelihood decreased by {-worst:.2e}"


def test_dbscan_vs_sklearn(js):
    for name, eps, mp in [("smiley", 0.12, 5), ("moons", 0.1, 4), ("blobs", 0.08, 6), ("uniform", 0.15, 5), ("circles", 0.09, 3)]:
        r = js(f"""const D = A.makeData({name!r}, {{n: 220, noise: 0.35, seed: 6}});
const d = A.dbscan(D.X, {eps}, {mp}), kd = A.kDistance(D.X, {mp});
out = {{X: D.X, labels: d.labels, core: d.core, kd, trace: d.trace.length, nb: d.nb.map(l => l.length)}};""")
        X = np.array(r["X"])
        sk = DBSCAN(eps=eps, min_samples=mp).fit(X)
        core = np.zeros(len(X), bool); core[sk.core_sample_indices_] = True
        assert list(core) == r["core"], f"{name}: core points differ"
        lab = np.array(r["labels"])
        assert (lab == -1).tolist() == (sk.labels_ == -1).tolist(), f"{name}: noise points differ"
        assert adjusted_rand_score(sk.labels_, lab) == 1.0, f"{name}: partitions differ"
        assert list(lab) == list(sk.labels_), f"{name}: cluster numbering differs (same seed order expected)"
        assert r["trace"] == int((lab >= 0).sum()), f"{name}: the step trace should visit every clustered point once"
        assert (np.array(r["kd"]) <= eps).tolist() == r["core"], f"{name}: core points should be those with k-distance <= eps"
        D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
        assert list((D <= eps).sum(1)) == r["nb"], f"{name}: neighbor counts (point itself included)"


def test_agglomerative_vs_scipy(js):
    for name, seed in [("blobs", 3), ("moons", 4)]:
        for method in ["single", "complete", "average", "ward"]:
            r = js(f"""const D = A.makeData({name!r}, {{n: 70, noise: 0.3, seed: {seed}}});
const L = A.linkage(D.X, {method!r}), lay = A.dendroLayout(L);
const cuts = [2, 3, 4, 6].map(k => A.cutTree(L, k, lay.order).labels);
const direct = L.Z.map((z, s) => A.linkDist(D.X, L.members[z[0]], L.members[z[1]], {method!r}).d);
out = {{X: D.X, Z: L.Z, cuts, direct}};""")
            X, Z = np.array(r["X"]), np.array(r["Z"])
            ref = linkage(X, method)
            close(np.sort(Z[:, 2]), np.sort(ref[:, 2]), 1e-10, f"{name} {method} merge heights")
            close(Z[:, 3], ref[:, 3], 0.5, f"{name} {method} cluster sizes")
            for k, lab in zip([2, 3, 4, 6], r["cuts"]):
                assert adjusted_rand_score(fcluster(ref, k, "maxclust"), lab) == 1.0, f"{name} {method}: cut at k={k} differs"
            close(r["direct"], Z[:, 2], 1e-10, f"{name} {method}: linkage distance from its definition = merge height")


def test_mean_shift_vs_numpy(js):
    h = 0.18
    r = js(f"""const D = A.makeData('blobs', {{n: 120, noise: 0.3, seed: 8}}), R = A.meanShift(D.X, {h}, {{tol: 1e-9, maxIter: 2000}});
const step25 = Array.from(R.P[25]);
out = {{X: D.X, P25: step25, Z: R.Z, modes: R.modes.map(m => m.at), labels: R.labels, iters: R.iters, conv: R.converged,
  fix: R.modes.map(m => A.msShift(m.at, D.X, {h}).m)}};""")
    X = np.array(r["X"])
    Z = X.copy()

    def shift(Z):
        W = np.exp(-((Z[:, None] - X[None]) ** 2).sum(-1) / (2 * h * h))
        return W @ X / W.sum(1, keepdims=True)
    for _ in range(25):
        Z = shift(Z)
    close(np.array(r["P25"]).reshape(-1, 2), Z, 1e-12, "positions after 25 mean-shift iterations")
    for _ in range(4000):
        Zn = shift(Z)
        if np.abs(Zn - Z).max() < 1e-12:
            break
        Z = Zn
    assert r["conv"], "mean shift should converge"
    close(r["Z"], Z, 1e-6, "converged positions vs NumPy")
    close(r["fix"], r["modes"], 1e-7, "modes are fixed points m(z) = z")
    assert len(r["modes"]) == 3, f"three blobs should give three modes, got {len(r['modes'])}"


def test_eigh_vs_numpy(js):
    rs = np.random.default_rng(0)
    B = rs.normal(size=(30, 30))
    S = (B + B.T) / 2
    r = js(f"out = A.eigh({json.dumps(S.tolist())});")
    w, V = np.linalg.eigh(S)
    close(r["vals"], w, 1e-10, "eigenvalues")
    dots = np.abs(np.sum(np.array(r["vecs"]) * V.T, 1))
    close(dots, np.ones(30), 1e-9, "eigenvectors up to sign")


def test_spectral_embedding_vs_eigh(js):
    for name, gamma, k in [("circles", 40, 2), ("moons", 30, 2), ("smiley", 60, 4), ("blobs", 15, 3)]:
        r = js(f"""const D = A.makeData({name!r}, {{n: 120, noise: 0.3, seed: 5}}), S = A.spectralEmbed(D.X, {gamma}, {k});
out = {{X: D.X, vals: S.vals, U: S.U, Y: S.Y, deg: S.deg}};""")
        X = np.array(r["X"])
        W = np.exp(-gamma * ((X[:, None] - X[None]) ** 2).sum(-1))
        np.fill_diagonal(W, 0)
        d = W.sum(1)
        L = np.eye(len(X)) - W / np.sqrt(np.outer(d, d))
        w, V = np.linalg.eigh(L)
        close(r["deg"], d, 1e-10, f"{name} degrees")
        close(r["vals"], w[:len(r["vals"])], 1e-9, f"{name} Laplacian eigenvalues")
        U, Vk = np.array(r["U"]), V[:, :k]
        close(U @ U.T, Vk @ Vk.T, 1e-7, f"{name}: embedding spans the same eigenvector subspace")
        gaps = np.diff(w[:k + 1])
        for j in range(k):   # individual vectors only where the eigenvalue is well separated
            if min(gaps[j - 1] if j else np.inf, gaps[j]) > 1e-4:
                close(abs(U[:, j] @ V[:, j]), 1.0, 1e-6, f"{name}: eigenvector {j + 1} up to sign")
        close(np.linalg.norm(r["Y"], axis=1), np.ones(len(X)), 1e-12, f"{name}: rows of Y have length 1")


def test_spectral_separates_rings(js):
    r = js("""const D = A.makeData('circles', {n: 200, noise: 0.2, seed: 3}), S = A.spectralEmbed(D.X, 40, 2);
let best = null; for (let t = 0; t < 4; t++) { const m = A.kmeans(S.Y, A.seed(S.Y, 2, 'plusplus', M.rng(t + 1)).C); if (!best || m.inertia < best.inertia) best = m; }
out = {y: D.y, lab: best.labels, km: A.kmeans(D.X, A.seed(D.X, 2, 'plusplus', M.rng(1)).C).labels};""")
    assert adjusted_rand_score(r["y"], r["lab"]) > 0.99, "spectral clustering should recover the two rings"
    assert adjusted_rand_score(r["y"], r["km"]) < 0.2, "plain k-means should not"


def test_silhouette_ari_wcss_vs_sklearn(js):
    r = js("""const D = A.makeData('smiley', {n: 150, noise: 0.3, seed: 2}), R = M.rng(4);
const l1 = D.X.map(() => R.int(4)), d = A.dbscan(D.X, 0.12, 5), km = A.kmeans(D.X, A.seed(D.X, 4, 'plusplus', M.rng(2)).C);
out = {X: D.X, y: D.y, l1, ldb: d.labels, km: km.labels, kmI: km.inertia,
  s1: A.silhouette(D.X, l1).mean, sdb: A.silhouette(D.X, d.labels).mean, skm: A.silhouette(D.X, km.labels).s,
  a1: A.ari(D.y, l1), adb: A.ari(D.y, d.labels), akm: A.ari(D.y, km.labels), same: A.ari(km.labels, km.labels.map(v => 3 - v)),
  w: A.wcss(D.X, km.labels)};""")
    X, y = np.array(r["X"]), np.array(r["y"])
    close(r["s1"], silhouette_score(X, r["l1"]), 1e-12, "silhouette of a random labelling")
    keep = np.array(r["ldb"]) >= 0
    close(r["sdb"], silhouette_score(X[keep], np.array(r["ldb"])[keep]), 1e-12, "silhouette without the noise points")
    from sklearn.metrics import silhouette_samples
    close(r["skm"], silhouette_samples(X, r["km"]), 1e-12, "per-point silhouettes")
    close(r["a1"], adjusted_rand_score(y, r["l1"]), 1e-12, "adjusted Rand index (random)")
    close(r["adb"], adjusted_rand_score(y, r["ldb"]), 1e-12, "adjusted Rand index with noise as its own group")
    close(r["akm"], adjusted_rand_score(y, r["km"]), 1e-12, "adjusted Rand index (k-means)")
    close(r["same"], 1.0, 1e-12, "renamed clusters give ARI 1")
    close(r["w"], r["kmI"], 1e-10, "within-cluster sum of squares = k-means inertia")


def test_inspector_helpers(js):
    # covariance axes (standard deviations, angle of the long axis), the kernel density estimate, and the merge lookup
    r = js("""const S = [[[0.05, 0.02], [0.02, 0.01]], [[0.01, -0.004], [-0.004, 0.03]], [[0.02, 0], [0, 0.02]]];
const D = A.makeData('moons', {n: 60, noise: 0.3, seed: 3}), L = A.linkage(D.X, 'average'), zs = [[0.1, 0.2], [-0.5, 0.0]];
out = {S, ax: S.map(A.axes2), X: D.X, kde: zs.map(z => A.kde(z, D.X, 0.15)), zs, Z: L.Z, members: L.members,
  mo: [[0, 5], [7, 3], [33, 1], [59, 10]].map(([i, k]) => [i, k, A.mergeOf(L, i, k)])};""")
    for S, ax in zip(r["S"], r["ax"]):
        w, V = np.linalg.eigh(np.array(S))
        close(ax["sd"], np.sqrt(w[::-1]), 1e-12, "standard deviations along the axes")
        v = V[:, 1]
        if abs(S[0][1]) > 0:
            close(np.tan(np.radians(ax["angle"])), v[1] / v[0], 1e-9, "direction of the long axis")
    X, h = np.array(r["X"]), 0.15
    ref = [np.exp(-((X - z) ** 2).sum(1) / (2 * h * h)).sum() / (len(X) * 2 * np.pi * h * h) for z in r["zs"]]
    close(r["kde"], ref, 1e-12, "kernel density estimate")
    n, Z, mem = len(X), r["Z"], r["members"]
    for i, k, got in r["mo"]:
        hits = [s for s in range(n - k) if i in mem[n + s]]
        assert got["first"] == (hits[0] if hits else -1) and got["last"] == (hits[-1] if hits else -1), f"mergeOf({i}, k={k}) = {got}, brute force {hits[:1]}..{hits[-1:]}"
