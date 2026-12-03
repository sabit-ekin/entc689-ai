"""Section 5.4 (Gaussian mixture models): computed figures.
    cd tools/figures && uv run --with numpy --with scipy --with scikit-learn --with matplotlib python fig54.py
Writes fig54.json (one SVG string per figure, plus _num with every number the section quotes).
EM is written out here (log-sum-exp E-step, reg_covar on the covariances as in scikit-learn) and checked against
sklearn.mixture.GaussianMixture started from the same parameters. Ellipses are contours of equal Mahalanobis distance:
distance 1 holds 39 percent of a 2-D Gaussian's mass and distance 2 holds 86 percent (chi-square with 2 degrees of freedom)."""
import json, os
import numpy as np
import contourpy
from scipy.special import expit
from scipy.stats import chi2, norm
from sklearn import cluster, datasets, mixture
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from svgkit import f, arrow, text
from fig51 import Map, box_of, frame, svg, licon, PAL

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, NUM = {}, {}
REG = 1e-6
def bold(x, y, s, cls='sm pt', anchor=None): return text(x, y, s, cls, anchor, ' style="font-weight:700"')

# ------------------------------------------------------------------ EM written out, checked against scikit-learn
def log_gauss(X, mu, S):
    d = X.shape[1]; L = np.linalg.cholesky(S); z = np.linalg.solve(L, (X - mu).T)
    return -0.5 * (z ** 2).sum(0) - np.log(np.diag(L)).sum() - d / 2 * np.log(2 * np.pi)
def e_step(X, w, M, S):
    lp = np.stack([np.log(w[k]) + log_gauss(X, M[k], S[k]) for k in range(len(w))], 1)
    m = lp.max(1, keepdims=True); ll = m[:, 0] + np.log(np.exp(lp - m).sum(1))
    return np.exp(lp - ll[:, None]), float(ll.sum())
def m_step(X, R, cov='full', reg=REG):
    n, d = X.shape; Nk = R.sum(0) + 10 * np.finfo(float).eps
    w = Nk / n; M = (R.T @ X) / Nk[:, None]
    C = np.array([((R[:, k, None] * (X - M[k])).T @ (X - M[k])) / Nk[k] for k in range(R.shape[1])])
    I = np.eye(d)
    if cov == 'full': S = C + reg * I
    elif cov == 'diag': S = np.array([np.diag(np.diag(c)) for c in C]) + reg * I
    elif cov == 'spherical': S = np.array([I * np.trace(c) / d for c in C]) + reg * I
    elif cov == 'tied': T = (Nk[:, None, None] * C).sum(0) / Nk.sum() + reg * I; S = np.array([T] * len(Nk))
    return w, M, S
def em(X, w, M, S, cov='full', iters=500, tol=1e-9):
    """returns the parameter history and the log-likelihood (total) of each parameter set"""
    hist = [(w, M, S)]; R, ll = e_step(X, w, M, S); lls = [ll]
    for _ in range(iters):
        w, M, S = m_step(X, R, cov); R, ll = e_step(X, w, M, S)
        hist.append((w, M, S)); lls.append(ll)
        if lls[-1] - lls[-2] < tol * len(X): break
    assert all(b >= a - 1e-7 * len(X) for a, b in zip(lls, lls[1:])), 'EM log-likelihood went down'
    return hist, lls, R
def n_params(K, d, cov):
    c = {'full': K * d * (d + 1) / 2, 'diag': K * d, 'spherical': K, 'tied': d * (d + 1) / 2}[cov]
    return int(c + K * d + K - 1)
def check(X, w, M, S, cov='full'):
    """our EM against scikit-learn from the same start: same means, weights and log-likelihood"""
    hist, lls, R = em(X, w, M, S, cov, iters=20000, tol=1e-12)
    P = np.array([np.linalg.inv(s) for s in S])
    if cov == 'tied': P = P[0]
    elif cov == 'diag': P = np.array([np.diag(p) for p in P])
    elif cov == 'spherical': P = P[:, 0, 0]
    gm = mixture.GaussianMixture(len(w), covariance_type=cov, weights_init=w, means_init=M, precisions_init=P,
                                 reg_covar=REG, tol=0, max_iter=len(lls) - 1).fit(X)   # tol 0: exactly as many iterations as ours
    wf, Mf, Sf = hist[-1]
    assert np.allclose(gm.means_, Mf, atol=1e-5) and np.allclose(gm.weights_, wf, atol=1e-5), (gm.means_, Mf)
    assert abs(gm.score(X) * len(X) - lls[-1]) < 1e-4 * len(X)
    assert gm._n_parameters() == n_params(len(w), X.shape[1], cov)
    assert abs(gm.bic(X) - (-2 * lls[-1] + n_params(len(w), X.shape[1], cov) * np.log(len(X)))) < 1e-2
    return hist, lls, R

# ------------------------------------------------------------------ drawing helpers
def ell(M, mu, S, r=2.0, n=60):
    lam, V = np.linalg.eigh(S); t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    P = mu + (V @ (np.sqrt(lam)[:, None] * np.stack([np.cos(t), np.sin(t)]))).T * r
    return 'M' + ' L'.join(f'{f(M.X(p[0]))},{f(M.Y(p[1]))}' for p in P) + ' Z'
def ellipses(M, Ms, Ss, rs=(1, 2), w=1.8):
    o = ''
    for k, (mu, S) in enumerate(zip(Ms, Ss)):
        o += f'<g class="{PAL[k % len(PAL)]}">' + ''.join(f'<path class="ps" d="{ell(M, mu, S, r)}" style="fill:none;stroke-width:{w if r == rs[-1] else w * .75};{"" if r == rs[-1] else "stroke-dasharray:4 3"}"/>' for r in rs)
        o += f'<circle class="pd" cx="{f(M.X(mu[0]))}" cy="{f(M.Y(mu[1]))}" r="4.2" style="stroke:var(--surface);stroke-width:1.5"/></g>'
    return o
def _dotpath(M, P, r, cls='', op=1):
    d = ''.join(f'M{f(M.X(p[0]))} {f(M.Y(p[1]))}h0' for p in P)
    o = f' style="opacity:{op:g}"' if op < 1 else ''
    return f'<g class="{cls}"{o}><path class="ps" d="{d}" style="stroke-width:{f(2 * r)};stroke-linecap:round;fill:none"/></g>' if len(P) else ''
def soft_pts(M, X, R, r=2.8):
    """each point in the color of its most responsible component, more transparent the less sure it is (5 levels)"""
    K = R.shape[1]; k = R.argmax(1); g = (R.max(1) - 1 / K) / (1 - 1 / K)
    lvl = np.clip(np.ceil(g * 5), 1, 5); o = ''
    for j in range(K):
        for L in range(1, 6):
            o += _dotpath(M, X[(k == j) & (lvl == L)], r, PAL[j % len(PAL)], .2 + .16 * L)
    return o
def blend2(M, X, g1, r=3.0):
    """two components: an orange dot under a blue dot whose opacity is gamma_1 (in steps of 0.1), so the color shows the split"""
    q = np.round(np.asarray(g1) * 10) / 10
    return _dotpath(M, X, r, 'p-orange') + ''.join(_dotpath(M, X[q == L], r, 'p-blue', L) for L in np.unique(q) if L > 0)
def plain(M, X, r=2.6):
    d = ''.join(f'M{f(M.X(p[0]))} {f(M.Y(p[1]))}h0' for p in X)
    return f'<path d="{d}" style="stroke:var(--ink-2);opacity:.7;stroke-width:{f(2 * r)};stroke-linecap:round;fill:none"/>'
def hard(M, X, lab, r=2.8):
    return ''.join(_dotpath(M, X[lab == j], r, PAL[j % len(PAL)]) for j in sorted(set(lab.tolist())))
def pie(cx, cy, r, g1):
    a = 2 * np.pi * g1; x, y = cx + r * np.sin(a), cy - r * np.cos(a)
    o = f'<g class="p-orange"><circle class="pd" cx="{f(cx)}" cy="{f(cy)}" r="{r}" style="stroke:var(--surface);stroke-width:1.5"/></g>'
    if g1 > .999: return o + f'<g class="p-blue"><circle class="pd" cx="{f(cx)}" cy="{f(cy)}" r="{r}"/></g>'
    return o + f'<g class="p-blue"><path class="pd" d="M{f(cx)},{f(cy)} L{f(cx)},{f(cy - r)} A{r},{r} 0 {1 if g1 > .5 else 0} 1 {f(x)},{f(y)} Z" style="stroke:var(--surface);stroke-width:1.2"/></g>'
def mat2(x, y, S, cls='sm'):
    """a 2x2 matrix with drawn brackets, top-left at (x, y)"""
    a = [f'{v:g}' for v in np.round(np.asarray(S).ravel(), 2)]
    cw = 30; o = f'<path d="M{x + 5},{y} h-5 v36 h5 M{x + 2 * cw + 11},{y} h5 v36 h-5" style="fill:none;stroke:var(--ink);stroke-width:1.3"/>'
    for i in range(2):
        for j in range(2): o += text(x + 8 + cw / 2 + j * cw, y + 14 + 17 * i, a[2 * i + j], cls, 'middle')
    return o
def panel_title(x, y, s): return bold(x, y, s, 'h', 'middle')

# ------------------------------------------------------------------ the data sets
# stretched blobs: the same recipe as the comparison grid in Section 5.1, with 300 points
XS, YS = datasets.make_blobs(n_samples=300, random_state=170)
XS = StandardScaler().fit_transform(XS @ np.array([[0.6, -0.6], [-0.4, 0.8]]))
# four groups of different shapes (choosing K, and local optima of EM)
_r4 = np.random.default_rng(12)
X4 = np.vstack([_r4.multivariate_normal(m, S, n) for m, S, n in [((0, 0), [[.5, .2], [.2, .3]], 120), ((3, .5), [[.3, 0], [0, .8]], 100),
                                                                 ((1.2, 3), [[.8, -.3], [-.3, .4]], 100), ((4.2, 3.4), [[.25, .1], [.1, .25]], 80)]])
def kmeans_start(X, K, seed=0):
    km = cluster.KMeans(K, n_init=10, random_state=seed).fit(X)
    R = np.eye(K)[km.labels_]
    return m_step(X, R), km.labels_

# ================================================================== 1. why: k-means vs a Gaussian mixture on stretched blobs
def why():
    (w, M0, S), klab = kmeans_start(XS, 3)
    hist, lls, R = check(XS, w, M0, S)
    glab = R.argmax(1)
    ari_k, ari_g = adjusted_rand_score(YS, klab), adjusted_rand_score(YS, glab)
    W, H = 640, 270; box = box_of(XS, .06)
    g = ''
    for i, (t, sub) in enumerate((('k-means', f'agreement with the true groups: {ari_k:.2f}'), ('Gaussian mixture', f'agreement with the true groups: {ari_g:.2f}'))):
        x0 = 8 + i * 316; Mp = Map(box, x0, 26, 308, 214)
        g += frame(x0, 4, 308, 262) + panel_title(x0 + 154, 22, t) + text(x0 + 154, 258, sub, 'sm', 'middle')
        if i == 0:
            km = cluster.KMeans(3, n_init=10, random_state=0).fit(XS)
            g += hard(Mp, XS, klab) + ''.join(f'<g class="{PAL[k]}">' + f'<circle class="pd" cx="{f(Mp.X(c[0]))}" cy="{f(Mp.Y(c[1]))}" r="5" style="stroke:var(--surface);stroke-width:1.5"/></g>' for k, c in enumerate(km.cluster_centers_))
        else:
            wf, Mf, Sf = hist[-1]; g += soft_pts(Mp, XS, R) + ellipses(Mp, Mf, Sf)
    OUT['why'] = svg((W, H), f'Two scatter plots of the same 300 points, which form three long, slanted groups. Left: k-means cuts them with straight boundaries and mixes the groups; its agreement with the true groups (adjusted Rand index) is {ari_k:.2f}. Right: a Gaussian mixture with three components fits a slanted ellipse to each group; agreement {ari_g:.2f}.', g)
    NUM['why'] = {'n': len(XS), 'ari_k': ari_k, 'ari_g': ari_g, 'iters': len(lls) - 1}

# ================================================================== 2. a mixture in one dimension
MIX1 = [(0.25, -2.5, 0.7), (0.45, 0.0, 0.5), (0.30, 2.6, 0.9)]
def mix1d():
    W, H = 640, 270; x0, pw, y0, ph = 30, 580, 20, 190
    xs = np.linspace(-5, 5.5, 400)
    comp = np.array([p * norm.pdf(xs, m, s) for p, m, s in MIX1]); tot = comp.sum(0)
    top = tot.max() * 1.12
    X = lambda v: x0 + (v + 5) / 10.5 * pw; Y = lambda v: y0 + ph - v / top * ph
    g = f'<line class="axis" x1="{x0}" y1="{y0 + ph}" x2="{x0 + pw}" y2="{y0 + ph}"/>'
    for k, (p, m, s) in enumerate(MIX1):
        g += f'<g class="{PAL[k]}"><path class="pf" d="M{f(X(xs[0]))},{f(Y(0))} ' + ' '.join(f'L{f(X(a))},{f(Y(b))}' for a, b in zip(xs, comp[k])) + f' L{f(X(xs[-1]))},{f(Y(0))} Z" style="stroke-width:1.6;fill-opacity:.35"/>'
        pk = p * norm.pdf(m, m, s)
        g += f'<line class="ps" x1="{f(X(m))}" y1="{f(Y(0))}" x2="{f(X(m))}" y2="{f(Y(pk))}" style="stroke-dasharray:3 3;stroke-width:1.2"/>'
        yh = Y(pk * np.exp(-.5))   # the width sigma: a bar between the two points where the bell is at 61% of its peak
        g += f'<path class="ps" d="M{f(X(m - s))},{f(yh - 5)} V{f(yh + 5)} M{f(X(m - s))},{f(yh)} H{f(X(m + s))} M{f(X(m + s))},{f(yh - 5)} V{f(yh + 5)}" style="stroke-width:1.8"/>'
        g += bold(X(m + s / 2), yh - 5, f'σ{"₁₂₃"[k]}', 'sm pt', 'middle')   # above the bar, inside the bell
        g += bold(X(m), Y(pk) - 26, f'π{"₁₂₃"[k]} = {p:g}', 'sm pt', 'middle') + text(X(m), Y(pk) - 10, f'μ{"₁₂₃"[k]} = {m:g}, σ{"₁₂₃"[k]} = {s:g}', 'sm', 'middle') + '</g>'
    g += '<path d="M' + ' L'.join(f'{f(X(a))},{f(Y(b))}' for a, b in zip(xs, tot)) + '" style="fill:none;stroke:var(--ink);stroke-width:2.6"/>'
    g += bold(X(4.3), Y(norm.pdf(4.3, 2.6, .9) * .3) - 30, 'mixture p(x)', 'sm', 'start')
    rng = np.random.default_rng(4); n = 60
    ks = rng.choice(3, n, p=[p for p, _, _ in MIX1]); smp = np.array([rng.normal(MIX1[k][1], MIX1[k][2]) for k in ks])
    for k in range(3):
        g += f'<g class="{PAL[k]}">' + ''.join(f'<circle class="pd" cx="{f(X(v))}" cy="{f(y0 + ph + 22)}" r="4" style="stroke:var(--surface);stroke-width:1"/>' for v in smp[ks == k]) + '</g>'
    g += text(x0 + pw, y0 + ph + 46, f'{n} points drawn from the mixture, colored by the component that made them', 'sm', 'end')
    OUT['mix1d'] = svg((W, H), 'Three bell curves of different widths and heights, centered at -2.5, 0 and 2.6 with weights 0.25, 0.45 and 0.30, and their sum drawn as one thick curve with three bumps. Below, 60 points drawn from the mixture, colored by the curve that produced them.', g)
    NUM['mix1d'] = {'params': MIX1, 'n': n, 'counts': np.bincount(ks, minlength=3).tolist()}

# ================================================================== 3. one Gaussian in two dimensions: the covariance sets the shape
COVS = [('Spherical', [[1, 0], [0, 1]]), ('Diagonal', [[2, 0], [0, 0.5]]), ('Correlated', [[1, 0.8], [0.8, 1]]), ('Negatively correlated', [[1.5, -0.7], [-0.7, 0.8]])]
def cov2d():
    W, H = 640, 250; g = ''; rng = np.random.default_rng(2); box = [-3.6, 3.6, -3.1, 3.1]
    inside = []
    for i, (t, S) in enumerate(COVS):
        S = np.array(S, float); x0 = 4 + i * 159; Mp = Map(box, x0, 24, 155, 150, pad=4)
        P = rng.multivariate_normal([0, 0], S, 200)
        d2 = np.einsum('ij,jk,ik->i', P, np.linalg.inv(S), P); inside.append([float((d2 <= 1).mean()), float((d2 <= 4).mean())])
        g += frame(x0, 4, 155, 242) + panel_title(x0 + 77, 21, t)
        Pv = P[(np.abs(P[:, 0]) < box[1] - .1) & (np.abs(P[:, 1]) < box[3] - .1)]   # draw only the points inside the panel
        g += _dotpath(Mp, Pv, 1.9, PAL[i], .55)
        g += ellipses(Mp, [np.zeros(2)], [S]).replace(f'class="{PAL[0]}"', f'class="{PAL[i]}"')
        g += text(x0 + 30, 205, 'Σ =', 'sm', 'end') + mat2(x0 + 38, 188, S)
    OUT['cov2d'] = svg((W, H), 'Four panels, each with 200 points from one two-dimensional Gaussian centered at the origin and two ellipses of equal density (inner dashed, outer solid). Spherical, covariance the identity: circles. Diagonal, variances 2 and 0.5: ellipses along the axes. Correlated, covariance 0.8: ellipses tilted up to the right. Negatively correlated, covariance -0.7: tilted down to the right. Each panel shows its covariance matrix.', g)
    NUM['cov2d'] = {'inside': inside, 'mass1': float(chi2.cdf(1, 2)), 'mass2': float(chi2.cdf(4, 2))}

# ================================================================== 4. the recipe that generates the data
GEN = {'w': [0.5, 0.3, 0.2], 'M': [[0, 0], [3, 1.5], [0.5, 3]], 'S': [[[1, .5], [.5, .8]], [[.5, 0], [0, .5]], [[1.2, -.4], [-.4, .3]]]}
def recipe():
    W, H = 640, 250; g = ''
    w = np.array(GEN['w']); Ms = np.array(GEN['M'], float); Ss = np.array(GEN['S'], float)
    # step 1: weights as bars
    g += f'<g class="p-slate"><rect class="pf" x="6" y="8" width="170" height="234" rx="12" style="stroke-width:1.4"/></g>' + licon('dice', 18, 18, 24) + bold(48, 36, '1. Pick a component', 'sm')
    g += text(18, 56, 'with probability πₖ', 'sm')
    for k in range(3):
        y = 76 + k * 50; L = w[k] * 220
        g += f'<g class="{PAL[k]}"><rect class="pf" x="22" y="{y}" width="{f(L)}" height="30" rx="6" style="stroke-width:1.4"/>' + bold(30, y + 20, f'π{"₁₂₃"[k]} = {w[k]:g}', 'sm pt') + '</g>'
    g += f'<g class="p-slate">{arrow(180, 125, 206, 125, "ps", 2)}</g>'
    # step 2: one component, one draw
    g += f'<g class="p-slate"><rect class="pf" x="210" y="8" width="190" height="234" rx="12" style="stroke-width:1.4"/></g>' + bold(224, 36, '2. Draw a point from it', 'sm') + text(224, 56, 'x ~ N(μₖ, Σₖ)', 'sm')
    Mp = Map([-3.2, 3.2, -2.6, 2.6], 214, 66, 182, 172)
    g += ellipses(Mp, [np.zeros(2)], [Ss[0]])
    rng = np.random.default_rng(1); p = rng.multivariate_normal([0, 0], Ss[0])
    g += f'<g class="p-blue"><circle class="pd" cx="{f(Mp.X(p[0]))}" cy="{f(Mp.Y(p[1]))}" r="5.5" style="stroke:var(--ink);stroke-width:1.5"/></g>'
    g += f'<g class="p-slate">{arrow(404, 125, 430, 125, "ps", 2)}</g>'
    # step 3: repeat
    g += f'<g class="p-slate"><rect class="pf" x="434" y="8" width="200" height="234" rx="12" style="stroke-width:1.4"/></g>' + bold(448, 36, '3. Repeat n times', 'sm') + text(448, 56, 'n = 300 points', 'sm')
    rng = np.random.default_rng(3); ks = rng.choice(3, 300, p=w); P = np.array([rng.multivariate_normal(Ms[k], Ss[k]) for k in ks])
    Mp = Map(box_of(P, .04), 438, 62, 192, 178)
    g += hard(Mp, P, ks, 2.1) + ellipses(Mp, Ms, Ss, rs=(2,), w=1.6)
    OUT['recipe'] = svg((W, H), 'Three steps that generate data from a Gaussian mixture. Step 1: pick a component at random, with probabilities 0.5, 0.3 and 0.2 drawn as bars. Step 2: draw one point from that component\'s Gaussian, shown as one dot inside its ellipse. Step 3: repeat 300 times; the result is a scatter plot of three overlapping groups, each with its ellipse.', g)
    NUM['recipe'] = {'counts': np.bincount(ks, minlength=3).tolist()}

# ================================================================== 5. soft assignments in two dimensions
def soft():
    rng = np.random.default_rng(8)
    A = rng.multivariate_normal([0, 0], [[1, .3], [.3, .6]], 130); B = rng.multivariate_normal([2, .8], [[.6, -.2], [-.2, 1]], 110)
    X = np.vstack([A, B])
    (w, M0, S), _ = kmeans_start(X, 2)
    hist, lls, R = check(X, w, M0, S)
    wf, Mf, Sf = hist[-1]
    if Mf[0, 0] > Mf[1, 0]: R = R[:, ::-1]; Mf = Mf[::-1]; Sf = Sf[::-1]; wf = wf[::-1]
    g1 = R[:, 0]
    pick = [int(np.argmax(g1)), int(np.argmin(np.abs(g1 - .6))), int(np.argmin(g1))]
    W, H = 640, 270; Mp = Map(box_of(X, .05), 6, 6, 420, 258)
    g = frame(4, 4, 424, 262) + blend2(Mp, X, g1) + ellipses(Mp, Mf, Sf, rs=(2,), w=1.4).replace('class="p-orange"', 'class="TMP"').replace('class="p-blue"', 'class="p-blue"').replace('class="TMP"', 'class="p-orange"')
    labels = 'ABC'; rows = []
    for j, i in enumerate(pick):
        x, y = Mp.X(X[i, 0]), Mp.Y(X[i, 1])
        g += f'<circle cx="{f(x)}" cy="{f(y)}" r="7.5" style="fill:none;stroke:var(--ink);stroke-width:2"/>' + bold(x + 9, y - 8, labels[j], 'h')
        yy = 30 + j * 80
        g += pie(470, yy + 22, 22, g1[i]) + bold(502, yy + 10, f'point {labels[j]}', 'sm')
        g += f'<g class="p-blue">' + bold(502, yy + 28, f'{g1[i] * 100:.0f}% component 1', 'sm pt') + '</g>' + f'<g class="p-orange">' + bold(502, yy + 44, f'{(1 - g1[i]) * 100:.0f}% component 2', 'sm pt') + '</g>'
        rows.append(float(g1[i]))
    OUT['soft'] = svg((W, H), f'A scatter plot of {len(X)} points in two overlapping groups, with the ellipse of each fitted component. Each point is colored on a scale from blue (component 1) to orange (component 2) by its responsibilities; points in the overlap are in between. Three points are marked, with pie charts: point A is {rows[0] * 100:.0f} percent component 1, point B {rows[1] * 100:.0f} percent component 1 and {(1 - rows[1]) * 100:.0f} percent component 2, point C {rows[2] * 100:.0f} percent component 1.', g)
    NUM['soft'] = {'n': len(X), 'g1': rows, 'unsure': int(((g1 > .1) & (g1 < .9)).sum())}

# ================================================================== 6. worked example: one EM step in one dimension
EXP = {'pi': [0.6, 0.4], 'mu': [0.0, 3.0], 'sd': [1.0, 1.0], 'x': [-0.5, 0.4, 1.5, 2.6, 3.5]}
def example():
    pi, mu, sd, x = (np.array(EXP[k], float) for k in ('pi', 'mu', 'sd', 'x'))
    dens = np.array([norm.pdf(x, mu[k], sd[k]) for k in range(2)]).T
    num = dens * pi; R = num / num.sum(1, keepdims=True)
    R2, _ = e_step(x[:, None], pi, mu[:, None], np.array([[[1.0]], [[1.0]]]))
    assert np.allclose(R, R2)
    Nk = R.sum(0); pi_new = Nk / len(x); mu_new = (R * x[:, None]).sum(0) / Nk
    i = EXP['x'].index(1.5); assert abs(R[i, 0] - 0.6) < 1e-12   # halfway between equal-width components: the weights decide
    W, H = 640, 250; x0, pw, y0, ph = 30, 580, 16, 170
    xs = np.linspace(-3, 6, 300); top = max((pi[k] * norm.pdf(mu[k], mu[k], sd[k]) for k in range(2))) * 1.15
    X = lambda v: x0 + (v + 3) / 9 * pw; Y = lambda v: y0 + ph - v / top * ph
    g = f'<line class="axis" x1="{x0}" y1="{y0 + ph}" x2="{x0 + pw}" y2="{y0 + ph}"/>'
    for t in range(-3, 7): g += f'<line class="axis" x1="{f(X(t))}" y1="{y0 + ph}" x2="{f(X(t))}" y2="{y0 + ph + 4}"/>' + text(X(t), y0 + ph + 17, str(t), 'sm', 'middle')
    for k, cls in enumerate(('p-blue', 'p-orange')):
        g += f'<g class="{cls}"><path class="ps" d="M' + ' L'.join(f'{f(X(a))},{f(Y(pi[k] * norm.pdf(a, mu[k], sd[k])))}' for a in xs) + '" style="fill:none;stroke-width:2.4"/>'
        g += bold(X(mu[k]) + (-14 if k == 0 else 14), Y(pi[k] * norm.pdf(mu[k], mu[k], sd[k])) - 6, f'π{"₁₂"[k]} N(x | μ{"₁₂"[k]} = {mu[k]:g}, σ = 1)', 'sm pt', 'end' if k == 0 else 'start') + '</g>'
    xm = 1.5
    h1, h2 = pi[0] * norm.pdf(xm, mu[0], 1), pi[1] * norm.pdf(xm, mu[1], 1)
    g += f'<g class="p-blue"><line class="ps" x1="{f(X(xm) - 3)}" y1="{f(Y(0))}" x2="{f(X(xm) - 3)}" y2="{f(Y(h1))}" style="stroke-width:4"/></g>'
    g += f'<g class="p-orange"><line class="ps" x1="{f(X(xm) + 3)}" y1="{f(Y(0))}" x2="{f(X(xm) + 3)}" y2="{f(Y(h2))}" style="stroke-width:4"/></g>'
    g += bold(X(xm), Y(h1) - 30, f'at x = 1.5: {h1:.3f} : {h2:.3f}', 'sm', 'middle') + bold(X(xm), Y(h1) - 14, f'= {R[i, 0] * 100:.0f}% : {R[i, 1] * 100:.0f}%', 'sm', 'middle')
    for xi, r in zip(x, R):
        g += f'<g class="p-orange"><circle class="pd" cx="{f(X(xi))}" cy="{f(y0 + ph + 34)}" r="6"/></g><g class="p-blue"><circle class="pd" cx="{f(X(xi))}" cy="{f(y0 + ph + 34)}" r="6" style="opacity:{r[0]:.2f}"/></g>'
        g += text(X(xi), y0 + ph + 56, f'{r[0] * 100:.0f}%', 'sm', 'middle')
    OUT['exfig'] = svg((W, H), f'Two weighted bell curves on a line: component 1 centered at 0 with weight 0.6 (blue) and component 2 centered at 3 with weight 0.4 (orange), both with standard deviation 1. At x = 1.5, halfway between, two bars show the heights {h1:.3f} and {h2:.3f}, in the ratio 60 to 40. Below, the five data points -0.5, 0.4, 1.5, 2.6 and 3.5, each colored by its share of component 1: ' + ', '.join(f'{r * 100:.0f} percent' for r in R[:, 0]) + '.', g, 'fig')
    NUM['example'] = {'dens': dens.tolist(), 'num': num.tolist(), 'R': R.tolist(), 'Nk': Nk.tolist(), 'pi_new': pi_new.tolist(), 'mu_new': mu_new.tolist(), 'h': [h1, h2]}

# ================================================================== 7. the EM loop
def emloop():
    W, H = 640, 230; g = ''
    def box(x, y, w, h, cls, icn, t, lines):
        o = f'<g class="{cls}"><rect class="pf" x="{x}" y="{y}" width="{w}" height="{h}" rx="12" style="stroke-width:1.6"/>'
        o += (licon(icn, x + 10, y + 9, 20) if icn else '') + bold(x + (36 if icn else 12), y + 25, t, 'pt h')
        o += ''.join(text(x + 12, y + 47 + 17 * i, s, 'sm') for i, s in enumerate(lines)) + '</g>'
        return o
    g += box(6, 10, 150, 96, 'p-slate', 'kmeans', 'Start', ['weights, means and', 'covariances, e.g.', 'from k-means'])
    g += f'<g class="p-slate">{arrow(158, 58, 182, 58, "ps", 2)}</g>' + box(184, 10, 200, 96, 'p-blue', 'prob', 'E-step', ['for every point and component:', 'responsibility γᵢₖ, the share', 'of point i owed to component k'])
    g += f'<g class="p-slate">{arrow(386, 58, 410, 58, "ps", 2)}</g>' + box(412, 10, 222, 96, 'p-teal', 'sigma', 'M-step', ['refit each component to its', 'weighted points: new weight,', 'mean and covariance'])
    loop = '<g class="p-gold"><path class="ps" d="M523,108 V140 H284 V110" style="stroke-width:2;fill:none"/><path class="pd" d="M284,108 l-6,10 h12 z"/>' + bold(404, 160, 'repeat: the log-likelihood rises every round', 'sm pt', 'middle') + '</g>'
    stop = box(184, 172, 300, 52, 'p-green', 'lcurve', 'Stop', []).replace('</g>', '') + text(250, 206, 'when the log-likelihood stops changing', 'sm') + '</g>'
    g += f'<g class="f">{loop}</g><g class="f">{stop}</g>'
    OUT['emloop'] = svg((W, H), 'Flowchart of the expectation-maximization (EM) algorithm. Start with weights, means and covariances, for example from k-means. E-step: for every point and component, compute the responsibility, the share of the point owed to that component. M-step: refit each component to its weighted points, giving a new weight, mean and covariance. Repeat; the log-likelihood rises every round. Stop when it stops changing.', g)

# ================================================================== 8. EM in action, and the climb of the log-likelihood
EM_START = 6
def em_start(X, K, seed):
    rng = np.random.default_rng(seed)
    return np.full(K, 1 / K), X[rng.choice(len(X), K, replace=False)].copy(), np.array([np.eye(X.shape[1])] * K)
def emsteps():
    w, M0, S = em_start(XS, 3, EM_START)
    hist, lls, R = check(XS, w, M0, S)
    T = len(lls) - 1; show = [0, 1, 3, 6, 10, T]
    W, H = 640, 300; g = ''; box = box_of(XS, .05)
    for j, t in enumerate(show):
        x0 = 4 + (j % 3) * 211; y0 = 4 + (j // 3) * 148
        Mp = Map(box, x0, y0 + 18, 207, 112, pad=4)
        wt, Mt, St = hist[t]; Rt, _ = e_step(XS, wt, Mt, St)
        g += frame(x0, y0, 207, 144) + bold(x0 + 8, y0 + 15, 'start' if t == 0 else ('converged, ' if t == T else '') + f'iteration {t}', 'sm')
        g += text(x0 + 199, y0 + 15, f'log-lik. {lls[t] / len(XS):.2f}', 'sm', 'end')
        g += soft_pts(Mp, XS, Rt, 1.8) + ellipses(Mp, Mt, St, rs=(2,), w=1.5)
    OUT['emsteps'] = svg((W, H), f'Six snapshots of EM fitting three components to the stretched blobs, from a poor start (three random points as means, round covariances) to convergence after {T} iterations. The ellipses stretch and turn to follow the groups, and the log-likelihood per point rises from {lls[0] / len(XS):.2f} to {lls[-1] / len(XS):.2f}.', g)
    NUM['emsteps'] = {'T': T, 'show': show, 'll': [lls[t] / len(XS) for t in show]}
def loglik():
    runs, fits = [], []
    for s_ in range(10):
        w, M0, S = em_start(X4, 4, 300 + s_); hist, lls, R = em(X4, w, M0, S)
        runs.append(np.array(lls) / len(X4)); fits.append((hist[-1], R))
    best = max(r[-1] for r in runs); good = [abs(r[-1] - best) < 1e-3 for r in runs]
    W, H = 640, 250; x0, pw, y0, ph = 62, 300, 14, 196
    Tm = 40
    lo = min(r[0] for r in runs); lo = np.floor(lo * 2) / 2; hi = best + .1
    X = lambda t: x0 + min(t, Tm) / Tm * pw; Y = lambda v: y0 + ph - (max(v, lo) - lo) / (hi - lo) * ph
    g = f'<line class="axis" x1="{x0}" y1="{y0 + ph}" x2="{x0 + pw}" y2="{y0 + ph}"/><line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + ph}"/>'
    for t in range(0, Tm + 1, 10): g += text(X(t), y0 + ph + 16, str(t), 'sm', 'middle')
    for v in np.arange(np.ceil(lo * 2) / 2, hi, .5): g += text(x0 - 6, Y(v) + 4, f'{v:g}', 'sm', 'end')
    g += text(x0 + pw / 2, y0 + ph + 34, 'iteration', 'sm', 'middle') + f'<text class="sm" transform="translate({x0 - 44},{y0 + ph / 2}) rotate(-90)" text-anchor="middle">log-likelihood per point</text>'
    for r, ok in sorted(zip(runs, good), key=lambda z: z[1]):
        g += f'<g class="{"p-green" if ok else "p-rose"}"><path class="ps" d="M' + ' L'.join(f'{f(X(t))},{f(Y(v))}' for t, v in enumerate(r[:Tm + 1])) + '" style="fill:none;stroke-width:1.8;opacity:.85"/></g>'
    nb = int(sum(good)); worst = min(r[-1] for r in runs)
    g += '<g class="p-green">' + bold(x0 + pw - 4, Y(best) - 8, f'{nb} of 10 starts: best fit', 'sm pt', 'end') + '</g>'
    # one best and one stuck fit
    ib = int(np.argmax([r[-1] for r in runs])); iw = int(np.argmin([r[-1] for r in runs])); box = box_of(X4, .05)
    for j, (i, t, cls) in enumerate(((ib, f'best: {runs[ib][-1]:.2f}', 'p-green'), (iw, f'stuck: {runs[iw][-1]:.2f}', 'p-rose'))):
        px = 400 + j * 120; Mp = Map(box, px, 30, 116, 200, pad=3)
        (wf, Mf, Sf), R = fits[i]
        g += frame(px, 4, 116, 242) + f'<g class="{cls}">' + bold(px + 58, 21, t, 'sm pt', 'middle') + '</g>'
        g += soft_pts(Mp, X4, R, 1.4) + ellipses(Mp, Mf, Sf, rs=(2,), w=1.3)
    OUT['loglik'] = svg((W, H), f'Left: log-likelihood per point against iteration for ten EM runs on the same four-group data, each from a different random start. Every curve rises and never falls. {nb} runs end at the best value, {best:.2f}; the other {10 - nb} level off lower, the lowest at {worst:.2f}. Right: the best fit, with one ellipse per group, and the worst, where two components share one group and one component covers two groups.', g)
    NUM['loglik'] = {'best': best, 'good': nb, 'worst': worst, 'iters': [len(r) - 1 for r in runs]}

# ================================================================== 9. k-means as a limit
def limit():
    W, H = 640, 230; x0, pw, y0, ph = 60, 520, 14, 160
    xs = np.linspace(-1.5, 4.5, 200); mu = (0, 3)
    X = lambda v: x0 + (v + 1.5) / 6 * pw; Y = lambda v: y0 + ph - v * ph
    g = f'<line class="axis" x1="{x0}" y1="{y0 + ph}" x2="{x0 + pw}" y2="{y0 + ph}"/><line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + ph}"/>'
    for v in (0, .5, 1): g += text(x0 - 6, Y(v) + 4, f'{v:g}', 'sm', 'end')
    for t in range(-1, 5): g += text(X(t), y0 + ph + 16, str(t), 'sm', 'middle')
    g += text(x0 + pw / 2, y0 + ph + 34, 'x', 'sm', 'middle') + f'<text class="sm" transform="translate({x0 - 34},{y0 + ph / 2}) rotate(-90)" text-anchor="middle">γ₁(x)</text>'
    for k, m in enumerate(mu): g += f'<g class="{PAL[k]}"><circle class="pd" cx="{f(X(m))}" cy="{f(y0 + ph)}" r="5"/>' + bold(X(m), y0 + ph - 10, f'μ{"₁₂"[k]}', 'sm pt', 'middle') + '</g>'
    vals = {}
    for j, (s, cls) in enumerate(((1.5, 'p-teal'), (0.8, 'p-purple'), (0.4, 'p-gold'), (0.1, 'p-rose'))):
        gm = expit(((xs - mu[1]) ** 2 - (xs - mu[0]) ** 2) / (2 * s * s))
        g += f'<g class="{cls}"><path class="ps" d="M' + ' L'.join(f'{f(X(a))},{f(Y(b))}' for a, b in zip(xs, gm)) + '" style="fill:none;stroke-width:2.2"/>'
        g += bold(x0 + pw + 8, y0 + 18 + 18 * j, f'σ = {s:g}', 'sm pt') + '</g>'
        vals[s] = float(expit(((1.0 - 3) ** 2 - (1.0 - 0) ** 2) / (2 * s * s)))
    g += f'<line x1="{f(X(1.5))}" y1="{y0}" x2="{f(X(1.5))}" y2="{y0 + ph}" style="stroke:var(--ink-2);stroke-dasharray:4 4"/>' + text(X(1.5) + 6, y0 + 10, 'midpoint 1.5', 'sm')
    OUT['limit'] = svg((W, H), 'The responsibility of component 1 as a function of x, for two components with means 0 and 3, equal weights and a shared standard deviation of 1.5, 0.8, 0.4 and 0.1. For large sigma it falls slowly from 1 to 0; as sigma shrinks it becomes a step at the midpoint 1.5: a hard assignment to the nearest mean, as in k-means.', g)
    NUM['limit'] = {'g_at_1': vals}

# ================================================================== 10. covariance types
def covtypes():
    W, H = 640, 250; g = ''; box = box_of(XS, .05); info = {}
    for i, cov in enumerate(('spherical', 'diag', 'tied', 'full')):
        (w, M0, S), _ = kmeans_start(XS, 3)
        if cov != 'full': w, M0, S = m_step(XS, np.eye(3)[cluster.KMeans(3, n_init=10, random_state=0).fit(XS).labels_], cov)
        hist, lls, R = check(XS, w, M0, S, cov)
        wf, Mf, Sf = hist[-1]; p = n_params(3, 2, cov); bic = -2 * lls[-1] + p * np.log(len(XS))
        ari = adjusted_rand_score(YS, R.argmax(1)); info[cov] = {'p': p, 'bic': bic, 'ari': ari}
        x0 = 4 + i * 159; Mp = Map(box, x0, 24, 155, 160, pad=4)
        g += frame(x0, 4, 155, 242) + panel_title(x0 + 77, 21, cov)
        g += soft_pts(Mp, XS, R, 1.7) + ellipses(Mp, Mf, Sf, rs=(2,), w=1.5)
        g += text(x0 + 77, 204, f'{p} parameters', 'sm', 'middle') + text(x0 + 77, 221, f'BIC {bic:.0f}', 'sm', 'middle') + text(x0 + 77, 238, f'agreement {ari:.2f}', 'sm', 'middle')
    best = min(info, key=lambda c: info[c]['bic']); assert best == 'tied'   # the groups are round blobs stretched by one matrix
    g = g.replace(f'>BIC {info[best]["bic"]:.0f}<', f' style="font-weight:700">BIC {info[best]["bic"]:.0f} (lowest)<')
    OUT['covtypes'] = svg((W, H), 'The same stretched data fitted with three components under four covariance types. Spherical: round circles of different sizes. Diag: ellipses aligned with the axes. Tied: three ellipses of one shared shape. Full: each ellipse with its own size, shape and tilt. Under each: the number of parameters, the BIC and the agreement with the true groups: ' + '; '.join(f'{c} {info[c]["p"]} parameters, BIC {info[c]["bic"]:.0f}, agreement {info[c]["ari"]:.2f}' for c in info) + f'. {best.capitalize()} has the lowest BIC.', g)
    NUM['covtypes'] = info; info['best'] = best

# ================================================================== 11. choosing K with BIC and AIC
def bicfig():
    X = X4
    Ks = list(range(1, 9)); bic, aic = [], []
    for K in Ks:
        gm = mixture.GaussianMixture(K, n_init=5, random_state=0, reg_covar=REG).fit(X)
        bic.append(gm.bic(X)); aic.append(gm.aic(X))
        assert abs(gm.bic(X) - (-2 * gm.score(X) * len(X) + n_params(K, 2, 'full') * np.log(len(X)))) < 1e-6 * abs(gm.bic(X))
    kb = Ks[int(np.argmin(bic))]; ka = Ks[int(np.argmin(aic))]
    assert kb == 4
    gm = mixture.GaussianMixture(kb, n_init=5, random_state=0, reg_covar=REG).fit(X)
    W, H = 640, 250; g = ''
    Mp = Map(box_of(X, .05), 6, 8, 230, 234); g += frame(4, 4, 234, 242)
    g += soft_pts(Mp, X, gm.predict_proba(X), 1.8) + ellipses(Mp, gm.means_, gm.covariances_, rs=(2,), w=1.5) + text(121, 240, f'K = {kb}, the BIC choice', 'sm', 'middle')
    x0, pw, y0, ph = 310, 300, 14, 190
    lo, hi = min(min(bic), min(aic)), max(max(bic), max(aic)); pad = (hi - lo) * .08; lo -= pad; hi += pad
    Xk = lambda k: x0 + (k - 1) / 7 * pw; Y = lambda v: y0 + ph - (v - lo) / (hi - lo) * ph
    g += f'<line class="axis" x1="{x0}" y1="{y0 + ph}" x2="{x0 + pw}" y2="{y0 + ph}"/><line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + ph}"/>'
    for k in Ks: g += text(Xk(k), y0 + ph + 16, str(k), 'sm', 'middle')
    g += text(x0 + pw / 2, y0 + ph + 34, 'number of components K', 'sm', 'middle') + f'<text class="sm" transform="translate({x0 - 14},{y0 + ph / 2}) rotate(-90)" text-anchor="middle">lower is better</text>'
    for vals, cls, nm in ((bic, 'p-blue', 'BIC'), (aic, 'p-gold', 'AIC')):
        km = Ks[int(np.argmin(vals))]
        g += f'<g class="{cls}"><path class="ps" d="M' + ' L'.join(f'{f(Xk(k))},{f(Y(v))}' for k, v in zip(Ks, vals)) + '" style="fill:none;stroke-width:2.4"/>' + ''.join(f'<circle class="pd" cx="{f(Xk(k))}" cy="{f(Y(v))}" r="{6 if k == km else 3.5}"/>' for k, v in zip(Ks, vals))
        g += bold(Xk(8) + 6, Y(vals[-1]) + 4, nm, 'sm pt') + '</g>'
    g += '<g class="p-blue">' + bold(Xk(kb), Y(min(bic)) + 22, f'BIC lowest at K = {kb}', 'sm pt', 'middle') + '</g>'
    OUT['bic'] = svg((W, H), f'Left: {len(X)} points in four groups with the fitted four-component mixture. Right: BIC and AIC against the number of components from 1 to 8. Both fall steeply up to K = 4; BIC is lowest at K = {kb} and AIC at K = {ka}.', g)
    NUM['bic'] = {'n': len(X), 'kb': kb, 'ka': ka, 'bic': bic, 'aic': aic}

# ================================================================== 12. beyond clustering: density, anomalies, new samples
def density():
    gm = mixture.GaussianMixture(3, random_state=0, reg_covar=REG).fit(XS)
    W, H = 640, 250; g = ''; box = box_of(XS, .12)
    lp = gm.score_samples(XS); thr = np.quantile(lp, .02); out = lp < thr
    xs = np.linspace(box[0], box[1], 160); ys = np.linspace(box[2], box[3], 140); XX, YY = np.meshgrid(xs, ys)
    Z = gm.score_samples(np.c_[XX.ravel(), YY.ravel()]).reshape(XX.shape)
    cg = contourpy.contour_generator(xs, ys, Z)
    levels = np.quantile(lp, [.02, .2, .5, .8])
    titles = ('Density: log p(x)', f'Anomalies: lowest {out.mean() * 100:.0f}%', 'New samples')
    for i in range(3):
        x0 = 4 + i * 212; Mp = Map(box, x0, 24, 208, 196, pad=4)
        g += frame(x0, 4, 208, 242) + panel_title(x0 + 104, 21, titles[i])
        if i == 0:
            for j, lv in enumerate(levels):
                for seg in cg.lines(lv):
                    g += f'<g class="p-purple"><path class="ps" d="M' + ' L'.join(f'{f(Mp.X(p[0]))},{f(Mp.Y(p[1]))}' for p in seg) + f'" style="fill:none;stroke-width:{1 + .6 * j};opacity:{.45 + .18 * j:.2f}"/></g>'
            g += plain(Mp, XS, 1.5) + text(x0 + 104, 238, 'contours of equal density', 'sm', 'middle')
        elif i == 1:
            for seg in cg.lines(thr): g += '<g class="p-rose"><path class="ps" d="M' + ' L'.join(f'{f(Mp.X(p[0]))},{f(Mp.Y(p[1]))}' for p in seg) + '" style="fill:none;stroke-width:1.4;stroke-dasharray:4 3"/></g>'
            g += plain(Mp, XS[~out], 1.6) + '<g class="p-rose">' + ''.join(f'<circle class="ps" cx="{f(Mp.X(p[0]))}" cy="{f(Mp.Y(p[1]))}" r="5" style="fill:none;stroke-width:2"/><circle class="pd" cx="{f(Mp.X(p[0]))}" cy="{f(Mp.Y(p[1]))}" r="2"/>' for p in XS[out]) + '</g>'
            g += text(x0 + 104, 238, f'{out.sum()} points outside the dashed contour', 'sm', 'middle')
        else:
            S, ks = gm.sample(300); order = np.random.default_rng(0).permutation(len(S)); S, ks = S[order], ks[order]
            g += hard(Mp, S, ks, 1.8) + text(x0 + 104, 238, '300 points the model made up', 'sm', 'middle')
    OUT['density'] = svg((W, H), f'Three uses of a fitted Gaussian mixture on the stretched data. Left: contour lines of equal density around the three groups. Middle: the {out.sum()} points with the lowest density ({out.mean() * 100:.0f} percent) circled as anomalies, outside a dashed contour. Right: 300 new points sampled from the model, which look like the original data.', g)
    NUM['density'] = {'n_out': int(out.sum()), 'frac': float(out.mean())}

# ================================================================== numbers for the check question and the widget's reference run
def poll():
    """weights 0.9 and 0.1, same covariance, point halfway between the means: responsibilities equal the weights"""
    mu = np.array([[0.0, 0.0], [4.0, 0.0]]); S = np.array([np.eye(2)] * 2); R, _ = e_step(np.array([[2.0, 0.0]]), np.array([.9, .1]), mu, S)
    assert np.allclose(R[0], [.9, .1]); NUM['poll'] = R[0].tolist()

for fn in (why, mix1d, cov2d, recipe, soft, example, emloop, emsteps, loglik, limit, covtypes, bicfig, density, poll): fn()
OUT['_num'] = NUM
json.dump(OUT, open(os.path.join(HERE, 'fig54.json'), 'w'), indent=0, default=float)
for k in ('why', 'cov2d', 'soft', 'example', 'emsteps', 'loglik', 'limit', 'covtypes', 'bic', 'density'): print(k, NUM[k])
print({k: len(v) for k, v in OUT.items() if k != '_num'})
