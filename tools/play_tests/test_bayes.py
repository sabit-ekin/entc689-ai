"""Bayesian inference and sampling lab (site/js/play/bayes-algo.js) against SciPy and scikit-learn 1.4."""
import numpy as np
from scipy import stats, special
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, RBF, Matern, ExpSineSquared, DotProduct


def close(a, b, tol, what):
    a, b = np.asarray(a, float), np.asarray(b, float)
    err = np.max(np.abs(a - b))
    assert err < tol, f"{what}: max difference {err:.2e} (tolerance {tol:g})"


def test_special_functions(js):
    r = js("""const ab = [[0.5, 0.5], [2, 5], [30, 4], [1, 1], [120, 80]], xs = [0.01, 0.2, 0.5, 0.77, 0.99];
out = {inc: ab.map(([a, b]) => xs.map(x => A.betainc(a, b, x))), q: ab.map(([a, b]) => [0.025, 0.5, 0.975].map(p => A.betaQuantile(p, a, b))),
  pdf: ab.map(([a, b]) => xs.map(x => A.betaPdf(x, a, b))), nq: [0.001, 0.025, 0.5, 0.9, 0.975, 0.9999].map(A.normQuantile),
  nc: [-6, -2, -0.3, 0, 1.1, 3].map(A.normCdf), lg: [0.1, 0.5, 1, 3.7, 50, 170].map(A.lnGamma),
  bb: [0, 1, 3, 5].map(k => A.betaBinomPmf(k, 5, 3.5, 2.2)), ab};""")
    xs = [0.01, 0.2, 0.5, 0.77, 0.99]
    for i, (a, b) in enumerate(r["ab"]):
        close(r["inc"][i], special.betainc(a, b, xs), 1e-12, f"incomplete beta I_x({a},{b})")
        close(r["q"][i], stats.beta.ppf([0.025, 0.5, 0.975], a, b), 1e-10, f"Beta({a},{b}) quantiles")
        close(r["pdf"][i], stats.beta.pdf(xs, a, b), 1e-9 * max(1, max(stats.beta.pdf(xs, a, b))), f"Beta({a},{b}) density")
    close(r["nq"], stats.norm.ppf([0.001, 0.025, 0.5, 0.9, 0.975, 0.9999]), 1e-12, "normal quantile")
    close(r["nc"], stats.norm.cdf([-6, -2, -0.3, 0, 1.1, 3]), 1e-14, "normal CDF")
    close(r["lg"], special.gammaln([0.1, 0.5, 1, 3.7, 50, 170]), 1e-10, "log gamma")
    close(r["bb"], stats.betabinom.pmf([0, 1, 3, 5], 5, 3.5, 2.2), 1e-13, "beta-binomial predictive")


def test_beta_binomial_update(js):
    flips = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1]
    r = js(f"out = A.coinPosterior(2, 3, {flips}, 0.9);")
    h = sum(flips); t = len(flips) - h
    a, b = 2 + h, 3 + t
    assert (r["a"], r["b"]) == (a, b), "posterior Beta(a + heads, b + tails)"
    close([r["mean"], r["sd"]], [stats.beta.mean(a, b), stats.beta.std(a, b)], 1e-14, "posterior mean and sd")
    close(r["ci"], stats.beta.ppf([0.05, 0.95], a, b), 1e-10, "90% equal-tailed credible interval")
    close([r["map"], r["mle"]], [(a - 1) / (a + b - 2), h / len(flips)], 1e-14, "MAP and MLE")
    # the posterior is proportional to prior x likelihood: check on a grid
    p = np.linspace(0.05, 0.95, 7)
    unnorm = stats.beta.pdf(p, 2, 3) * p ** h * (1 - p) ** t
    close(unnorm / stats.beta.pdf(p, a, b), np.full(7, (unnorm / stats.beta.pdf(p, a, b))[0]), 1e-12, "posterior proportional to prior x likelihood")
    r0 = js("out = A.coinPosterior(1, 1, [], 0.95);")
    assert r0["mle"] is None and r0["map"] is None, "with no data the MLE is undefined, and Beta(1,1) has no unique mode"


def test_normal_normal_update(js):
    xs = [0.8, 1.4, 0.3, 1.1, 0.9]
    r = js(f"out = A.normalPosterior(-1, 0.7, 0.5, {xs}, 0.95);")
    prec = 1 / 0.7 ** 2 + len(xs) / 0.5 ** 2
    mu = (-1 / 0.7 ** 2 + sum(xs) / 0.5 ** 2) / prec
    close([r["mu"], r["tau"]], [mu, prec ** -0.5], 1e-14, "posterior mean and sd")
    close(r["ci"], stats.norm.ppf([0.025, 0.975], mu, prec ** -0.5), 1e-12, "95% credible interval")
    close([r["pred"]["mean"], r["pred"]["sd"]], [mu, np.sqrt(1 / prec + 0.25)], 1e-14, "posterior predictive")
    # brute force: normalize prior x likelihood numerically
    m = np.linspace(-3, 4, 200001)
    post = stats.norm.pdf(m, -1, 0.7) * np.prod([stats.norm.pdf(x, m, 0.5) for x in xs], axis=0)
    post /= np.trapz(post, m)
    assert abs(np.trapz(m * post, m) - r["mu"]) < 1e-8, "numerical posterior mean"


def sk_kernel(kind, th):
    if kind == "rbf": return C(th["amp"] ** 2, "fixed") * RBF(th["ell"], "fixed")
    if kind == "matern": return C(th["amp"] ** 2, "fixed") * Matern(th["ell"], "fixed", nu=1.5)
    if kind == "periodic": return C(th["amp"] ** 2, "fixed") * ExpSineSquared(th["ell"], th["period"], "fixed", "fixed")
    lin = C(th["slope"] ** 2, "fixed") * DotProduct(th["bias"] / th["slope"], "fixed")
    if kind == "linear": return lin
    return lin + C(th["amp"] ** 2, "fixed") * ExpSineSquared(th["ell"], th["period"], "fixed", "fixed")


TH = {"amp": 1.3, "ell": 0.35, "period": 0.6, "slope": 0.9, "bias": 0.4, "noise": 0.15}
GRID = list(np.linspace(-1.1, 1.1, 23))


def test_gp_posterior_matches_sklearn(js):
    for kind in ["rbf", "matern", "periodic", "linear", "sum"]:
        r = js(f"""const D = A.gpData('trend', 5), th = {TH};
const m = A.gpFit(D.X, D.y, '{kind}', th), G = {GRID};
out = {{X: D.X, y: D.y, mu: G.map(m.mean), v: G.map(m.var), ex: G.map(x => A.gpFit(D.X, D.y, '{kind}', th).explain(x)), lml: m.lml}};""")
        X, y = np.array(r["X"])[:, None], np.array(r["y"])
        gp = GaussianProcessRegressor(sk_kernel(kind, TH), alpha=TH["noise"] ** 2, optimizer=None).fit(X, y)
        mu, sd = gp.predict(np.array(GRID)[:, None], return_std=True)
        close(r["mu"], mu, 1e-9, f"{kind} posterior mean")
        close(r["v"], sd ** 2, 1e-9, f"{kind} posterior variance")
        close([e["mean"] for e in r["ex"]], mu, 1e-9, f"{kind} mean via k*'(K + s2 I)^-1 y")
        close([e["var"] for e in r["ex"]], sd ** 2, 1e-9, f"{kind} variance via k(x,x) - k*'(K + s2 I)^-1 k*")
        assert abs(r["lml"] - gp.log_marginal_likelihood_value_) < 1e-9, f"{kind} log marginal likelihood {r['lml']} vs {gp.log_marginal_likelihood_value_}"


def test_gp_lml_gradient(js):
    # sklearn's gradient is with respect to log(amp^2) and log(length scale): d/dlog(amp) = 2 d/dlog(amp^2)
    for kind in ["rbf", "matern", "periodic"]:
        r = js(f"""const D = A.gpData('sine', 7), g = A.gpLML(D.X, D.y, '{kind}', {TH});
out = {{X: D.X, y: D.y, lml: g.lml, grad: g.grad}};""")
        X, y = np.array(r["X"])[:, None], np.array(r["y"])
        k = sk_kernel(kind, TH)
        kfree = k.clone_with_theta(k.theta)
        if kind == "periodic":
            kfree = C(TH["amp"] ** 2) * ExpSineSquared(TH["ell"], TH["period"])
        else:
            kfree = C(TH["amp"] ** 2) * (RBF(TH["ell"]) if kind == "rbf" else Matern(TH["ell"], nu=1.5))
        gp = GaussianProcessRegressor(kfree, alpha=TH["noise"] ** 2, optimizer=None).fit(X, y)
        lml, g = gp.log_marginal_likelihood(kfree.theta, eval_gradient=True)
        ours = [r["grad"]["amp"] / 2, r["grad"]["ell"]] + ([r["grad"]["period"]] if kind == "periodic" else [])
        assert abs(lml - r["lml"]) < 1e-9, "log marginal likelihood"
        close(ours, g, 1e-7, f"{kind} gradient")
        # the noise gradient by central differences of sklearn's value
        h = 1e-5
        lp = GaussianProcessRegressor(kfree, alpha=(TH["noise"] * np.exp(h)) ** 2, optimizer=None).fit(X, y).log_marginal_likelihood_value_
        lm = GaussianProcessRegressor(kfree, alpha=(TH["noise"] * np.exp(-h)) ** 2, optimizer=None).fit(X, y).log_marginal_likelihood_value_
        assert abs((lp - lm) / (2 * h) - r["grad"]["noise"]) < 1e-5, "noise gradient"


def test_gp_fit_by_marginal_likelihood(js):
    r = js("""const D = A.gpData('sine', 11), th0 = {amp: 0.6, ell: 0.6, noise: 0.1};
const o = A.gpOptimize(D.X, D.y, 'rbf', th0, {fixed: ['noise'], maxIt: 3000});
out = {X: D.X, y: D.y, th: o.th, lml: o.lml, grad: o.grad, start: A.gpLML(D.X, D.y, 'rbf', th0).lml};""")
    X, y = np.array(r["X"])[:, None], np.array(r["y"])
    k = C(0.36, (0.05 ** 2, 25)) * RBF(0.6, (0.02, 3))
    gp = GaussianProcessRegressor(k, alpha=0.01, n_restarts_optimizer=0).fit(X, y)
    assert r["lml"] > r["start"], "ascent should raise the marginal likelihood"
    assert abs(r["lml"] - gp.log_marginal_likelihood_value_) < 1e-4, f"optimum {r['lml']} vs sklearn {gp.log_marginal_likelihood_value_}"
    close([r["th"]["amp"] ** 2, r["th"]["ell"]], np.exp(gp.kernel_.theta), 2e-2, "optimal hyperparameters")


def test_gp_samples_have_posterior_covariance(js):
    r = js("""const D = A.gpData('few'), m = A.gpFit(D.X, D.y, 'rbf', {amp: 1, ell: 0.3, noise: 0.1});
const G = [-0.8, -0.2, 0.3, 0.9], post = A.gpGridPosterior(m, G), r = M.rng(4);
const Z = Array.from({length: 20000}, () => G.map(() => r.normal()));
out = {S: post.S, mean: post.mean, F: A.gpSamples(post, Z)};""")
    F = np.array(r["F"])
    close(F.mean(0), r["mean"], 0.03, "sample mean")
    close(np.cov(F.T), r["S"], 0.03, "sample covariance")


def target_logp(name, x):
    x0, x1 = x
    if name == "banana": u = x1 - 0.25 * x0 ** 2 + 1.5; return -x0 ** 2 / 8 - 2 * u ** 2
    if name == "donut": return -(np.hypot(x0, x1) - 2.2) ** 2 / (2 * 0.09)
    if name == "twomodes":
        return special.logsumexp([-((x0 - m0) ** 2 + (x1 - m1) ** 2) / (2 * 0.36) for m0, m1 in [(-2, -1.2), (2, 1.2)]]) - np.log(2)
    if name == "gauss": return -0.5 * (x0 ** 2 - 1.9 * x0 * x1 + x1 ** 2) / (1.96 * (1 - 0.9025))
    return -x1 ** 2 / 4.5 - x0 ** 2 / (2 * np.exp(x1)) - x1 / 2


def test_target_gradients_by_finite_differences(js):
    r = js("""const pts = [[0.3, -0.7], [-1.2, 1.5], [2.1, 0.4], [0.05, -2]];
out = Object.fromEntries(Object.keys(A.TARGETS).map(k => [k, pts.map(p => ({p, lp: A.TARGETS[k].logp(p), g: A.TARGETS[k].grad(p)}))]));""")
    for name, rows in r.items():
        for row in rows:
            p = np.array(row["p"])
            assert abs(row["lp"] - target_logp(name, p)) < 1e-10, f"{name} log density at {p}"
            fd = [(target_logp(name, p + e) - target_logp(name, p - e)) / 2e-6 for e in np.eye(2) * 1e-6]
            close(row["g"], fd, 1e-5 * max(1, np.abs(fd).max()), f"{name} gradient at {p}")


def test_acceptance_numbers_recorded(js):
    # recompute every recorded acceptance ratio from scratch in Python
    for sampler, extra in [("mh", "sigma: 1.2"), ("mala", "epsM: 0.5"), ("hmc", "eps: 0.2, L: 12")]:
        r = js(f"""const ch = A.makeChain({{target: 'banana', sampler: '{sampler}', {extra}, seed: 3}});
for (let i = 0; i < 300; i++) ch.step();
out = ch.recs.slice(0, 300);""")
        acc = 0
        for rec in r:
            x, xp = np.array(rec["x"]), np.array(rec["xp"])
            if sampler == "mh":
                logA = target_logp("banana", xp) - target_logp("banana", x)
            elif sampler == "mala":
                e = 0.5
                g = np.array(rec["g"]); gp = np.array(rec["mub"]) - xp
                lqf = stats.multivariate_normal.logpdf(xp, x + 0.5 * e * e * g, e * e * np.eye(2))
                lqr = stats.multivariate_normal.logpdf(x, xp + gp, e * e * np.eye(2))
                logA = target_logp("banana", xp) - target_logp("banana", x) + lqr - lqf
            else:
                p0, p1 = np.array(rec["p0"]), np.array(rec["p1"])
                logA = (-target_logp("banana", x) + p0 @ p0 / 2) - (-target_logp("banana", xp) + p1 @ p1 / 2)
            assert abs(logA - rec["logA"]) < 1e-9 * max(1, abs(logA)), f"{sampler} log acceptance ratio {rec['logA']} vs {logA}"
            assert rec["acc"] == (np.log(rec["u"]) < logA), f"{sampler} accept decision"
            acc += rec["acc"]
        assert 0.05 < acc / len(r) < 1, f"{sampler} acceptance rate {acc / len(r)}"


def test_metropolis_recovers_gaussian(js):
    r = js("""const ch = A.makeChain({target: 'gauss', sampler: 'mh', sigma: 1.0, seed: 11, start: [0, 0], maxRec: 10});
for (let i = 0; i < 400000; i++) ch.step();
const S = ch.samples.slice(5000), n = S.length, m = [0, 1].map(d => S.reduce((s, x) => s + x[d], 0) / n);
const c = [[0, 0], [0, 0]]; for (const x of S) for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) c[a][b] += (x[a] - m[a]) * (x[b] - m[b]) / n;
out = {m, c, rate: ch.acc / ch.prop};""")
    S = 1.96 * np.array([[1, 0.95], [0.95, 1]])
    close(r["m"], [0, 0], 0.08, "Metropolis-Hastings mean")
    close(np.array(r["c"]) / S, np.ones((2, 2)), 0.08, "Metropolis-Hastings covariance (relative)")


def test_gibbs_and_hmc_recover_gaussian(js):
    for sampler, extra, steps in [("gibbs", "sigma: 1", 200000), ("hmc", "eps: 0.15, L: 15", 30000)]:
        r = js(f"""const ch = A.makeChain({{target: 'gauss', sampler: '{sampler}', {extra}, seed: 5, start: [0, 0], maxRec: 10}});
for (let i = 0; i < {steps}; i++) ch.step();
const S = ch.samples.slice(1000), n = S.length, m = [0, 1].map(d => S.reduce((s, x) => s + x[d], 0) / n);
const c = [[0, 0], [0, 0]]; for (const x of S) for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) c[a][b] += (x[a] - m[a]) * (x[b] - m[b]) / n;
out = {{m, c, n}};""")
        S = 1.96 * np.array([[1, 0.95], [0.95, 1]])
        close(r["m"], [0, 0], 0.08, f"{sampler} mean")
        close(np.array(r["c"]) / S, np.ones((2, 2)), 0.08, f"{sampler} covariance (relative)")


def test_hmc_energy_and_reversibility(js):
    r = js("""const out2 = {};
for (const k of Object.keys(A.TARGETS)) {
  const T = A.TARGETS[k], x = T.start.slice(), p = [0.7, -0.4];
  const f = A.leapfrog(T, x, p, 0.002, 400), H0 = A.energy(T, x, p), H1 = A.energy(T, f.x, f.p);
  const b = A.leapfrog(T, f.x, [-f.p[0], -f.p[1]], 0.002, 400);
  out2[k] = {dH: H1 - H0, back: [b.x[0] - x[0], b.x[1] - x[1], -b.p[0] - p[0], -b.p[1] - p[1]], moved: Math.hypot(f.x[0] - x[0], f.x[1] - x[1])};
}
out = out2;""")
    for k, v in r.items():
        assert abs(v["dH"]) < 2e-3, f"{k}: energy should be nearly conserved for a small step (dH = {v['dH']:.2e})"
        assert max(abs(t) for t in v["back"]) < 1e-9, f"{k}: leapfrog should be reversible, error {max(abs(t) for t in v['back']):.2e}"
        assert v["moved"] > 0.05, f"{k}: the trajectory should move"


def test_effective_sample_size_ar1(js):
    r = js("""const r = M.rng(9), phi = 0.7, a = [0]; for (let i = 1; i < 200000; i++) a.push(phi * a[i - 1] + r.normal());
out = {ess: A.ess(a, 3000), n: a.length, ac: A.autocorr(a, 3)};""")
    expect = r["n"] * 0.3 / 1.7
    assert abs(r["ess"] / expect - 1) < 0.06, f"ESS {r['ess']:.0f} vs N(1-phi)/(1+phi) = {expect:.0f}"
    close(r["ac"], [1, 0.7, 0.49, 0.343], 0.01, "autocorrelation of AR(1)")


def test_marginals_integrate_to_one(js):
    r = js("""out = Object.fromEntries(Object.keys(A.TARGETS).map(k => { const m = A.marginal(k, 0, 80); return [k, m.d.reduce((s, v) => s + v, 0) * (m.hi - m.lo) / 80]; }));
const g = A.marginal('gauss', 0, 50); out.g = g;""")
    g = r.pop("g")
    for k, v in r.items():
        assert abs(v - 1) < 1e-9, f"{k} marginal integrates to {v}"
    # the correlated Gaussian restricted to its box [-4, 4]^2: p(a) = N(a; 0, s^2) [Phi((4 - rho a)/c) - Phi((-4 - rho a)/c)] / Z
    s, rho = 1.4, 0.95
    a = g["lo"] + (g["hi"] - g["lo"]) * (np.arange(50) + 0.5) / 50
    c = s * np.sqrt(1 - rho ** 2)
    d = stats.norm.pdf(a, 0, s) * (stats.norm.cdf((4 - rho * a) / c) - stats.norm.cdf((-4 - rho * a) / c))
    d /= d.sum() * (g["hi"] - g["lo"]) / 50
    close(g["d"], d, 2e-3, "Gaussian marginal on the box")


def test_coin_bayes_rule_pieces(js):
    # the explain modes: evidence, its chain-rule factors, pseudo-counts that add up, Bayes' rule at a point
    flips = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1]
    r = js(f"out = [A.coinBayes(2.5, 3, {flips}, 0.64), A.coinBayes(13.5, 6, [1], 0.7), A.coinBayes(2, 2, [], 0.3)];")
    b, one, empty = r
    h, t = sum(flips), len(flips) - sum(flips)
    lev = special.betaln(2.5 + h, 3 + t) - special.betaln(2.5, 3)
    assert abs(b["lev"] - lev) < 1e-12, "log evidence log B(a+h, b+t) - log B(a, b)"
    # the evidence of this exact sequence by numerical integration of prior x likelihood
    p = np.linspace(0, 1, 400001)
    ev = np.trapz(stats.beta.pdf(p, 2.5, 3) * p ** h * (1 - p) ** t, p)
    assert abs(np.exp(b["lev"]) / ev - 1) < 1e-6, "evidence by integration"
    # chain rule: each factor is the predictive probability of that flip, and the logs add up to log p(D)
    a1, b1, seq = 2.5, 3.0, []
    for f in flips:
        seq.append(np.log((a1 if f else b1) / (a1 + b1))); a1, b1 = a1 + f, b1 + (1 - f)
    close(b["seq"], seq, 1e-13, "per-flip predictive log probabilities")
    assert abs(sum(b["seq"]) - b["lev"]) < 1e-12, "chain-rule factors add up to log p(D)"
    assert b["parts"]["a"] == [2.5, h] and b["parts"]["b"] == [3, t] and (b["a2"], b["b2"]) == (2.5 + h, 3 + t), "pseudo-counts add up"
    assert abs(sum(b["parts"]["a"]) - b["a2"]) < 1e-12 and abs(sum(b["parts"]["b"]) - b["b2"]) < 1e-12, "a' = a + h, b' = b + t"
    assert abs(b["mean"] - stats.beta.mean(2.5 + h, 3 + t)) < 1e-14, "posterior mean"
    th = 0.64
    close([b["lpr"], b["llk"], b["lpo"]], [stats.beta.logpdf(th, 2.5, 3), h * np.log(th) + t * np.log(1 - th), stats.beta.logpdf(th, 2.5 + h, 3 + t)], 1e-11, "prior, likelihood and posterior at theta")
    assert abs(b["lpr"] + b["llk"] - b["lev"] - b["lpo"]) < 1e-11, "log prior + log likelihood - log evidence = log posterior"
    # one step of the Storyteller: yesterday's posterior is today's prior; the evidence of one flip is its predictive probability
    assert abs(one["lev"] - np.log(13.5 / 19.5)) < 1e-13 and abs(one["lpr"] + one["llk"] - one["lev"] - one["lpo"]) < 1e-11, "one-flip update"
    assert empty["lev"] == 0 and empty["seq"] == [] and abs(empty["lpr"] - empty["lpo"]) < 1e-14, "no data: posterior = prior"


def test_normal_bayes_rule_pieces(js):
    xs = [0.8, 1.4, -0.3, 1.1, 0.9, 2.2]
    r = js(f"out = [A.normalBayes(-1, 0.7, 0.5, {xs}, 0.6), A.normalBayes(0.4, 1.2, 0.9, [], -0.2)];")
    b, empty = r
    n = len(xs)
    cov = 0.25 * np.eye(n) + 0.49 * np.ones((n, n))
    lev = stats.multivariate_normal.logpdf(xs, np.full(n, -1.0), cov)
    assert abs(b["lev"] - lev) < 1e-11, f"closed-form log evidence {b['lev']} vs multivariate normal {lev}"
    # chain rule: N(x_t; mu_{t-1}, tau_{t-1}^2 + sigma^2), each from a fresh posterior on the first t-1 values
    seq = []
    for k in range(n):
        q = js(f"out = A.normalPosterior(-1, 0.7, 0.5, {xs[:k]}, 0.95);")
        seq.append(stats.norm.logpdf(xs[k], q["mu"], np.sqrt(q["tau"] ** 2 + 0.25)))
    close(b["seq"], seq, 1e-12, "per-observation predictive log densities")
    assert abs(sum(b["seq"]) - b["lev"]) < 1e-11, "chain-rule factors add up to log p(x)"
    prec = 1 / 0.49 + n / 0.25
    close(b["parts"]["prec"], [1 / 0.49, n / 0.25], 1e-12, "precision parts")
    assert abs(sum(b["parts"]["prec"]) - 1 / b["tau"] ** 2) < 1e-10 and abs(prec - 1 / b["tau"] ** 2) < 1e-10, "precisions add up"
    assert abs(sum(b["parts"]["w"]) - 1) < 1e-14, "weights add up to one"
    assert abs(sum(b["parts"]["mean"]) - b["mu"]) < 1e-12, "w0 mu0 + (1 - w0) xbar = posterior mean"
    assert abs(b["parts"]["w"][0] - (1 / 0.49) / prec) < 1e-14, "weight of the prior mean"
    th = 0.6
    lpr, llk = stats.norm.logpdf(th, -1, 0.7), stats.norm.logpdf(xs, th, 0.5).sum()
    close([b["lpr"], b["llk"], b["lpo"]], [lpr, llk, stats.norm.logpdf(th, b["mu"], b["tau"])], 1e-11, "Bayes' rule terms")
    assert abs(b["lpr"] + b["llk"] - b["lev"] - b["lpo"]) < 1e-10, "log prior + log likelihood - log evidence = log posterior"
    assert empty["lev"] == 0 and abs(sum(empty["parts"]["mean"]) - 0.4) < 1e-14, "no data"


def test_parse_own_observations(js):
    r = js(r"""out = [A.parseObs('HHT ht, 1 0;1\nheads Tails x 2', 'coin'), A.parseObs('0.5, -1.2; 3e0\n−2.5 abc 7.25', 'mean'), A.parseObs('H'.repeat(1205), 'coin', 1000)];""")
    c, m, big = r
    assert c["values"] == [1, 1, 0, 1, 0, 1, 0, 1, 1, 0], f"coin parse {c['values']}"
    assert c["bad"] == ["x", "2"], "unread coin entries are listed"
    assert m["values"] == [0.5, -1.2, 3, -2.5, 7.25] and m["bad"] == ["abc"], f"number parse {m}"
    assert m["outside"] == 1, "values outside the plot range are counted"
    assert len(big["values"]) == 1000 and big["cut"] == 205, "capped at the maximum"


def test_guess_options(js):
    r = js("out = [A.guessOptions(0.62, [0.5, 0.7, 0.6, 0.61], 0.02), A.guessOptions(-1, [0.3, -1.005, NaN, null], 0.05)];")
    a, b = r
    assert [o["v"] for o in a] == sorted(o["v"] for o in a), "sorted"
    assert [o["v"] for o in a] == [0.5, 0.6, 0.62, 0.7] and sum(o["right"] for o in a) == 1 and [o for o in a if o["right"]][0]["v"] == 0.62, "near-duplicates dropped, right answer kept"
    assert [o["v"] for o in b] == [-1, 0.3], "a distractor too close to the answer, and missing values, are dropped"
    for opts in r:
        vs = [o["v"] for o in opts]
        assert min(np.diff(vs)) >= 0.02 - 1e-12, "options far enough apart"


def test_gp_mean_adds_up(js):
    # the Detective's waterfall: the weights w = (K + s2 I)^-1 k* times y add up to the mean, and the variance is k(x,x) minus the reduction
    r = js("""const D = A.gpData('sine', 4), th = {amp: 1.2, ell: 0.35, noise: 0.15}, m = A.gpFit(D.X, D.y, 'rbf', th);
out = {X: D.X, y: D.y, ex: [-0.95, 0.1, 0.6, 1.05].map(x => m.explain(x)), e0: A.gpFit([], [], 'rbf', th).explain(0.2)};""")
    X, y = np.array(r["X"]), np.array(r["y"])
    k = lambda a, b: 1.44 * np.exp(-(a[:, None] - b[None, :]) ** 2 / (2 * 0.35 ** 2))
    Kn = k(X, X) + 0.0225 * np.eye(len(X))
    for x, e in zip([-0.95, 0.1, 0.6, 1.05], r["ex"]):
        ks = k(np.array([x]), X)[0]
        w = np.linalg.solve(Kn, ks)
        close(e["w"], w, 1e-10, "weights w = (K + s2 I)^-1 k*")
        close(e["contrib"], w * y, 1e-10, "contributions w_i y_i")
        assert abs(sum(e["contrib"]) - e["mean"]) < 1e-10, "contributions add up to the posterior mean"
        assert abs(e["kxx"] - e["reduce"] - e["var"]) < 1e-12, "variance = k(x,x) - k*'w"
        assert abs(e["reduce"] - ks @ w) < 1e-10, "the reduction k*'w"
    e0 = r["e0"]
    assert e0["mean"] == 0 and abs(e0["var"] - 1.44) < 1e-12 and e0["contrib"] == [], "no data: the prior"


def test_propose_commit_and_acceptance_terms(js):
    # propose + commit is the same chain as step (same random numbers), and the named terms add up to log A
    r = js("""const out2 = {};
for (const [sm, ex] of [['mh', {sigma: 1.1}], ['mala', {epsM: 0.5}], ['hmc', {eps: 0.2, L: 10}], ['gibbs', {}]]) {
  const o = Object.assign({target: sm === 'gibbs' ? 'gauss' : 'banana', sampler: sm, seed: 8}, ex), c1 = A.makeChain(o), c2 = A.makeChain(o);
  for (let i = 0; i < 200; i++) c1.step();
  const terms = [];
  for (let i = 0; i < 200; i++) { const rec = c2.propose(); const before = c2.x.slice(); terms.push({t: A.acceptTerms(rec), logA: rec.logA, still: before[0] === c2.x[0] && before[1] === c2.x[1]}); c2.commit(rec); }
  out2[sm] = {same: JSON.stringify(c1.samples) === JSON.stringify(c2.samples) && c1.acc === c2.acc, terms};
}
out = out2;""")
    for sm, v in r.items():
        assert v["same"], f"{sm}: propose + commit should give the same chain as step"
        assert all(t["still"] for t in v["terms"]), f"{sm}: propose must not move the chain"
        for t in v["terms"]:
            if sm == "gibbs":
                assert t["t"] == [] and t["logA"] == 0, "Gibbs: no terms, A = 1"
                continue
            vals = [x[1] for x in t["t"]]
            if all(isinstance(x, (int, float)) for x in vals) and isinstance(t["logA"], (int, float)):
                assert abs(sum(vals) - t["logA"]) < 1e-9 * max(1, abs(t["logA"])), f"{sm}: terms add up to log A"
        assert len(v["terms"][0]["t"]) == {"mh": 2, "mala": 4, "hmc": 4, "gibbs": 0}[sm], f"{sm}: number of terms"


def test_gp_leave_one_out_closed_form(js):
    # the Inspector's leave-one-out numbers equal a refit without that observation (predictive variance adds the noise)
    r = js("""const D = A.gpData('gap', 4), th = {amp: 1.1, ell: 0.4, noise: 0.12}, m = A.gpFit(D.X, D.y, 'matern', th);
out = [0, 3, 7].map(i => { const X2 = D.X.filter((_, j) => j !== i), y2 = D.y.filter((_, j) => j !== i), m2 = A.gpFit(X2, y2, 'matern', th);
  return {loo: m.loo(i), mean: m2.mean(D.X[i]), v: m2.var(D.X[i]) + th.noise * th.noise}; });""")
    for row in r:
        assert abs(row["loo"]["mean"] - row["mean"]) < 1e-9, "leave-one-out mean"
        assert abs(row["loo"]["var"] - row["v"]) < 1e-9, "leave-one-out variance"
