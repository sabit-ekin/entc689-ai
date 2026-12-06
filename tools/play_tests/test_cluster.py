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
    # the Detective's silhouette boxes: a (mean distance within the own cluster) and b (to the nearest other cluster)
    ab = js("""const D = A.makeData('smiley', {n: 150, noise: 0.3, seed: 2}), km = A.kmeans(D.X, A.seed(D.X, 4, 'plusplus', M.rng(2)).C), s = A.silhouette(D.X, km.labels);
out = {a: s.a, b: s.b, s: s.s};""")
    lab, Dm = np.array(r["km"]), np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    for i in range(len(X)):
        own = (lab == lab[i]) & (np.arange(len(X)) != i)
        if not own.any():
            continue
        a = Dm[i, own].mean(); b = min(Dm[i, lab == c].mean() for c in set(lab) if c != lab[i])
        close([ab["a"][i], ab["b"][i]], [a, b], 1e-12, f"silhouette a and b of point {i}")
        close(ab["s"][i], (b - a) / max(a, b), 1e-12, f"s = (b - a) / max(a, b) for point {i}")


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


# ---------- the explain modes (Detective, Storyteller, Showdown): every number they show, recomputed ----------
def test_detective_kmeans_and_inertia_parts(js):
    r = js("""const D = A.makeData('blobs', {n: 120, noise: 0.3, seed: 6}), m = A.kmeans(D.X, A.seed(D.X, 4, 'plusplus', M.rng(3)).C);
const ip = A.inertiaParts(D.X, m.labels, m.C);
out = {X: D.X, C: m.C, labels: m.labels, inertia: m.inertia, ip, why: [0, 17, 64, 119].map(i => A.kmWhy(D.X[i], m.C))};""")
    X, C, lab = np.array(r["X"]), np.array(r["C"]), np.array(r["labels"])
    for q, i in enumerate([0, 17, 64, 119]):
        d2 = ((X[i] - C) ** 2).sum(1)
        w = r["why"][q]
        close(w["d2"], d2, 1e-12, "squared distances to every center")
        o = np.argsort(d2, kind="stable")
        assert w["best"] == o[0] == lab[i] and w["second"] == o[1], "nearest and second nearest center"
        close(w["margin"], d2[o[1]] - d2[o[0]], 1e-12, "margin to the second nearest center")
    parts = [((X[lab == c] - C[c]) ** 2).sum() for c in range(len(C))]
    close(r["ip"]["parts"], parts, 1e-12, "inertia of each cluster")
    close(sum(r["ip"]["parts"]), r["ip"]["total"], 1e-12, "the parts add up to the total")
    close(r["ip"]["total"], r["inertia"], 1e-10, "total = k-means inertia")
    assert r["ip"]["counts"] == [int((lab == c).sum()) for c in range(len(C))], "cluster sizes"


def test_storyteller_kmeans_trace(js):
    # the Storyteller replays assign / update half-steps; each step's summary (changed points, center moves, sizes)
    # against NumPy, and the trace's end against A.kmeans
    r = js("""const D = A.makeData('aniso', {n: 150, noise: 0.3, seed: 2}), C0 = A.seed(D.X, 3, 'plusplus', M.rng(8)).C;
let C = C0.map(c => c.slice()), prevL = null, steps = [];
for (let t = 0; t < 60; t++) {
  const a = A.kmAssign(D.X, C), ia = A.kmStepInfo(prevL, a.labels, null, C);
  const u = A.kmUpdate(D.X, a.labels, C), iu = A.kmStepInfo(a.labels, a.labels, C, u.C);
  steps.push({C, labels: a.labels, inertia: a.inertia, changed: ia.changed, C1: u.C, moves: iu.moves, maxMove: iu.maxMove, counts: iu.counts});
  if (prevL && ia.changed === 0) break;
  prevL = a.labels; C = u.C;
}
out = {X: D.X, steps, ref: A.kmeans(D.X, C0)};""")
    X, prev = np.array(r["X"]), None
    for s in r["steps"]:
        C = np.array(s["C"]); D = ((X[:, None] - C[None]) ** 2).sum(-1); lab = D.argmin(1)
        assert list(lab) == s["labels"], "assign step"
        close(s["inertia"], D.min(1).sum(), 1e-12, "inertia after assigning")
        assert s["changed"] == (len(X) if prev is None else int((lab != prev).sum())), "points that changed cluster"
        C1 = np.array([X[lab == c].mean(0) if (lab == c).any() else C[c] for c in range(len(C))])
        close(s["C1"], C1, 1e-12, "update step")
        close(s["moves"], np.sqrt(((C1 - C) ** 2).sum(1)), 1e-12, "how far each center moved")
        close(s["maxMove"], np.sqrt(((C1 - C) ** 2).sum(1)).max(), 1e-12, "largest move")
        assert s["counts"] == [int((lab == c).sum()) for c in range(len(C))] and sum(s["counts"]) == len(X), "cluster sizes add up to n"
        prev = lab
    assert r["steps"][-1]["labels"] == r["ref"]["labels"], "the replay ends where k-means ends"
    close(r["steps"][-1]["C"], r["ref"]["C"], 1e-12, "final centers")


def test_detective_gmm_parts(js):
    r = js("""const D = A.makeData('aniso', {n: 120, noise: 0.3, seed: 4}); let G = A.gmmInit(D.X, A.seed(D.X, 3, 'plusplus', M.rng(2)).C);
for (let t = 0; t < 8; t++) G = A.gmmM(D.X, A.gmmE(D.X, G).R, 1e-3);
const e = A.gmmE(D.X, G);
out = {X: D.X, G, R: e.R, lp: e.lp, why: [3, 40, 99].map(i => A.gmmWhy(D.X[i], G)), Nk: G.Nk};""")
    X, G = np.array(r["X"]), r["G"]
    for q, i in enumerate([3, 40, 99]):
        w = r["why"][q]
        dens = [multivariate_normal(G["mu"][k], G["S"][k]).pdf(X[i]) for k in range(3)]
        close(w["dens"], dens, 1e-9, "Gaussian densities N(x | mu_k, Sigma_k)")
        parts = np.array(G["pi"]) * dens
        close(w["parts"], parts, 1e-9, "parts pi_k N_k")
        close(w["p"], parts.sum(), 1e-9, "the parts add up to p(x)")
        close(w["logp"], r["lp"][i], 1e-10, "log p(x) = the E-step's value")
        close(w["gamma"], parts / parts.sum(), 1e-10, "responsibilities = part / p(x)")
        close(w["gamma"], r["R"][i], 1e-10, "responsibilities = the E-step's")
        close(sum(w["gamma"]), 1.0, 1e-12, "responsibilities add up to 1")
    close(sum(r["Nk"]), len(X), 1e-9, "soft counts N_k add up to n")
    close(np.array(r["R"]).sum(0).sum(), len(X), 1e-9, "the Storyteller's soft counts (column sums of the E-step's responsibilities) add up to n")
    close(sum(G["pi"]), 1.0, 1e-12, "weights add up to 1")


def test_detective_dbscan_roles(js):
    r = js("""const D = A.makeData('smiley', {n: 200, noise: 0.4, seed: 5}), res = A.dbscan(D.X, 0.09, 6);
out = {X: D.X, role: res.role, why: D.X.map((_, i) => A.dbWhy(res, i))};""")
    X = np.array(r["X"])
    sk = DBSCAN(eps=0.09, min_samples=6).fit(X)
    core = np.zeros(len(X), bool); core[sk.core_sample_indices_] = True
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); nb = D <= 0.09
    for i, w in enumerate(r["why"]):
        assert w["count"] == nb[i].sum(), f"point {i}: epsilon-neighbor count"
        assert w["core"] == core[i] == (nb[i].sum() >= 6), f"point {i}: core test"
        assert w["by"]["core"] + w["by"]["border"] + w["by"]["noise"] == w["count"], f"point {i}: neighbor roles add up"
        assert w["by"]["core"] == int(core[nb[i]].sum()), f"point {i}: core neighbors"
        assert w["coreNb"] == int(core[nb[i]].sum() - core[i]), f"point {i}: core neighbors other than itself"
        expect = "core" if core[i] else "border" if w["coreNb"] > 0 else "noise"
        assert w["role"] == expect, f"point {i}: role {w['role']} but the rule says {expect}"


def test_detective_merge_chain(js):
    r = js("""const D = A.makeData('blobs', {n: 70, noise: 0.3, seed: 8}), L = A.linkage(D.X, 'ward');
out = {X: D.X, Z: L.Z, ch: [[0, 3], [11, 5], [42, 2], [69, 70], [5, 1]].map(([i, k]) => [i, k, A.mergeChain(L, i, k)])};""")
    X = np.array(r["X"]); n = len(X)
    Z = linkage(X, "ward")
    close(np.array(r["Z"])[:, 2], Z[:, 2], 1e-9, "merge heights (scipy)")
    Zs = np.array(r["Z"])
    for i, k, got in r["ch"]:
        cur, chain, nxt = i, [], None
        for s in range(n - 1):
            a, b = int(Zs[s, 0]), int(Zs[s, 1])
            if cur not in (a, b):
                continue
            o = b if a == cur else a
            e = (s, Zs[s, 2], int(Zs[s, 3]), 1 if o < n else int(Zs[o - n, 3]))
            if s < n - k:
                chain.append(e); cur = n + s
            else:
                nxt = e; break
        assert [(c["s"], c["size"], c["other"]) for c in got["chain"]] == [(c[0], c[2], c[3]) for c in chain], f"chain of point {i}, k={k}"
        close([c["h"] for c in got["chain"]], [c[1] for c in chain], 1e-12, "heights along the chain")
        assert (got["next"] is None) == (nxt is None) and (nxt is None or got["next"]["s"] == nxt[0]), "first merge above the cut"
        assert 1 + sum(c["other"] for c in got["chain"]) == got["size"], "1 + the clusters taken in = the cluster's size"
        lab = fcluster(Z, k, "maxclust") if k < n else np.arange(n)
        assert got["size"] == int((lab == lab[i]).sum()), f"size of point {i}'s cluster at k={k} (scipy fcluster)"


def test_detective_meanshift_and_affinity_parts(js):
    r = js("""const D = A.makeData('moons', {n: 90, noise: 0.3, seed: 2}), z = [0.05, 0.1];
out = {X: D.X, z, ms: A.msWhy(z, D.X, 0.2, 5), sh: A.msShift(z, D.X, 0.2).m, af: [4, 50].map(i => A.affWhy(D.X, i, 40, 5)), deg: A.spectralEmbed(D.X, 40, 2).deg};""")
    X, z = np.array(r["X"]), np.array(r["z"])
    w = np.exp(-((X - z) ** 2).sum(1) / (2 * 0.2 ** 2)); share = w / w.sum(); o = np.argsort(-w, kind="stable")
    ms = r["ms"]
    assert [t["j"] for t in ms["top"]] == list(o[:5]), "the five largest weights"
    close([t["share"] for t in ms["top"]], share[o[:5]], 1e-12, "weight shares")
    close(sum(t["share"] for t in ms["top"]) + ms["rest"], 1.0, 1e-12, "shares add up to 1")
    close(ms["m"], share @ X, 1e-12, "m(z) = sum of share_j x_j")
    close(ms["m"], r["sh"], 1e-12, "same as the mean-shift step")
    close(ms["move"], np.linalg.norm(share @ X - z), 1e-12, "length of the move")
    for q, i in enumerate([4, 50]):
        W = np.exp(-40 * ((X - X[i]) ** 2).sum(1)); W[i] = 0
        af = r["af"][q]
        close([t["w"] for t in af["top"]], np.sort(W)[::-1][:5], 1e-12, "strongest affinities")
        close(sum(t["w"] for t in af["top"]) + af["rest"], W.sum(), 1e-12, "affinities add up to the degree")
        close(af["deg"], r["deg"][i], 1e-12, "degree = the embedding's")


def test_showdown_agreement(js):
    r = js("""const D = A.makeData('smiley', {n: 160, noise: 0.3, seed: 3}), km = A.kmeans(D.X, A.seed(D.X, 4, 'plusplus', M.rng(1)).C).labels;
const db = A.dbscan(D.X, 0.1, 5).labels, ag = A.cutTree(A.linkage(D.X, 'single'), 4).labels;
out = {y: D.y, km, db, ag, g: [[km, db], [db, km], [km, ag], [D.y, km], [km, km.map(v => 3 - v)]].map(([u, v]) => A.agree(u, v)), ari: [A.ari(km, db), A.ari(db, km), A.ari(km, ag), A.ari(D.y, km)]};""")
    from sklearn.metrics.cluster import contingency_matrix
    pairs = [(r["km"], r["db"]), (r["db"], r["km"]), (r["km"], r["ag"]), (r["y"], r["km"]), (r["km"], [3 - v for v in r["km"]])]
    for q, (u, v) in enumerate(pairs):
        g = r["g"][q]
        Nm = contingency_matrix(u, v)
        assert np.array_equal(np.array(g["N"]), Nm), "contingency table (scikit-learn)"
        assert g["a"] == list(Nm.sum(1)) and g["b"] == list(Nm.sum(0)) and sum(g["a"]) == sum(g["b"]) == len(u), "row and column sums add up to n"
        c2 = lambda x: x * (x - 1) / 2
        close([g["same"], g["sa"], g["sb"], g["total"]], [c2(Nm).sum(), c2(Nm.sum(1)).sum(), c2(Nm.sum(0)).sum(), c2(len(u))], 1e-9, "pair counts")
        close(g["expected"], g["sa"] * g["sb"] / g["total"], 1e-12, "expected index")
        close(g["max"], (g["sa"] + g["sb"]) / 2, 1e-12, "maximum index = the mean of the two pair counts")
        close(g["ari"], adjusted_rand_score(u, v), 1e-12, "adjusted Rand index from the pair counts (scikit-learn)")
        if q < 4:
            close(g["ari"], r["ari"][q], 1e-12, "same as A.ari")
        # disagreements, brute force: match each v cluster to the u cluster it overlaps most (lowest u label on ties)
        ru, cv = sorted(set(u)), sorted(set(v))
        match = {b: ru[int(np.argmax(Nm[:, j]))] for j, b in enumerate(cv)}
        mism = [match[b] != a for a, b in zip(u, v)]
        assert g["mismatch"] == mism and g["nMismatch"] == sum(mism), "points where the two clusterings disagree"
    assert r["g"][4]["nMismatch"] == 0 and r["g"][4]["ari"] == 1, "renamed clusters: no disagreement"


def test_storyteller_meanshift_progress(js):
    r = js("""const D = A.makeData('blobs', {n: 80, noise: 0.3, seed: 4}), res = A.meanShift(D.X, 0.15);
out = {X: D.X, iters: res.iters, P: res.P.map(p => Array.from(p)), g: [0, 1, 2, 5, res.iters, res.iters + 3].map(t => A.msProgress(res, t, 5e-4))};""")
    X, P, n = np.array(r["X"]), [np.array(p).reshape(-1, 2) for p in r["P"]], len(r["X"])
    assert np.allclose(P[0], X), "the climb starts at the points"
    for q, t in enumerate([0, 1, 2, 5, r["iters"], r["iters"] + 3]):
        g, t = r["g"][q], min(t, r["iters"])
        settled = 0 if t < 1 else int((np.linalg.norm(P[t] - P[t - 1], axis=1) < 5e-4).sum())
        assert g["settled"] == settled, f"points settled after iteration {t}"
        assert g["settled"] + g["moving"] == n, "settled + still moving = n"
    assert r["g"][4]["settled"] == n or r["iters"] == 300, "at the end every point has settled (unless the cap stopped it)"
