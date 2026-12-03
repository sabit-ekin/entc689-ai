"""Section 5.6 (principal component analysis): computed figures.
    cd tools/figures && uv run --with numpy --with scipy --with scikit-learn --with matplotlib python fig56.py && python3 layout56.py && python3 secmaps.py ch05
Writes fig56.json (one SVG string per figure, plus _num with every number the section quotes).
Data sets: the running 2-D cloud (40 points built so that its sample covariance, with 1/(n-1), is exactly [[5, 2], [2, 2]]),
the four points of the instructor's toy example, the six sensors of the Python cell (same seed and code), a 3-D cloud near a
plane, and three small sets for the limits (a spiral, two flat classes, one outlier)."""
import json, math, os
import numpy as np
from svgkit import f, arrow, text
from fig51 import svg, licon, Map

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, NUM = {}, {}
def bold(x, y, s, cls='sm pt', anchor=None): return text(x, y, s, cls, anchor, ' style="font-weight:700"')
HALO = ' style="paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round"'
def halo(x, y, s, cls='sm', anchor=None, bold_=False):
    return text(x, y, s, cls, anchor, ' style="paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round' + (';font-weight:700' if bold_ else '') + '"')
SUB = lambda s: f'<tspan dy="3" style="font-size:.75em">{s}</tspan><tspan dy="-3"></tspan>'
SUP = lambda s: f'<tspan dy="-6" style="font-size:.75em">{s}</tspan><tspan dy="6"></tspan>'

def pca(X, ddof=1):
    mu = X.mean(0); Xc = X - mu; S = Xc.T @ Xc / (len(X) - ddof)
    lam, V = np.linalg.eigh(S); o = np.argsort(lam)[::-1]; lam, V = lam[o], V[:, o]
    for j in range(V.shape[1]):                     # fixed signs: largest entry positive
        if V[np.argmax(np.abs(V[:, j])), j] < 0: V[:, j] *= -1
    return mu, S, lam, V
def cloud(M, P, r=3, sty='fill:var(--ink-2);opacity:.55'):
    return f'<g style="{sty}">' + ''.join(f'<circle cx="{f(M.X(p[0]))}" cy="{f(M.Y(p[1]))}" r="{r}"/>' for p in P) + '</g>'
def dotsc(M, P, cls, r=3, extra=''):
    return f'<g class="{cls}"{extra}>' + ''.join(f'<circle class="pd" cx="{f(M.X(p[0]))}" cy="{f(M.Y(p[1]))}" r="{r}"/>' for p in P) + '</g>'
def seg(M, a, b, cls='ps', w=1, extra=''):
    return f'<line class="{cls}" x1="{f(M.X(a[0]))}" y1="{f(M.Y(a[1]))}" x2="{f(M.X(b[0]))}" y2="{f(M.Y(b[1]))}" style="stroke-width:{w}{extra}"/>'
def marrow(M, a, b, cls, w=2.6, head=10):
    return f'<g class="{cls}">' + arrow(M.X(a[0]), M.Y(a[1]), M.X(b[0]), M.Y(b[1]), 'ps', w, head) + '</g>'
def axes(M, box, lab=('', '')):
    x0, x1, y0, y1 = box
    o = f'<line x1="{f(M.X(x0))}" y1="{f(M.Y(0))}" x2="{f(M.X(x1))}" y2="{f(M.Y(0))}" style="stroke:var(--line);stroke-width:1.2"/>'
    o += f'<line x1="{f(M.X(0))}" y1="{f(M.Y(y0))}" x2="{f(M.X(0))}" y2="{f(M.Y(y1))}" style="stroke:var(--line);stroke-width:1.2"/>'
    if lab[0]: o += text(M.X(x1) - 2, M.Y(0) + 14, lab[0], 'sm', 'end', ' style="fill:var(--ink-2)"')
    if lab[1]: o += text(M.X(0) + 5, M.Y(y1) + 10, lab[1], 'sm', None, ' style="fill:var(--ink-2)"')
    return o

# ------------------------------------------------------------------ the running cloud: sample covariance exactly [[5, 2], [2, 2]]
S0 = np.array([[5., 2.], [2., 2.]]); n = 40
rng = np.random.default_rng(8); Z0 = rng.normal(size=(n, 2)); Z0 -= Z0.mean(0)
Z0 = Z0 @ np.linalg.inv(np.linalg.cholesky(Z0.T @ Z0 / (n - 1))).T
P = Z0 @ np.linalg.cholesky(S0).T                       # centered, cov S0
mu, S, lam, V = pca(P)
assert np.allclose(S, S0) and np.allclose(lam, [6, 1]) and np.allclose(V[:, 0], np.array([2, 1]) / 5 ** .5)
v1, v2 = V[:, 0], V[:, 1]                                # v2 = (-1, 2)/sqrt5
assert np.allclose(v2, np.array([-1, 2]) / 5 ** .5)
BOX = [-5.6, 5.6, -4, 4]
def var_along(u): u = np.asarray(u) / np.linalg.norm(u); return float(u @ S0 @ u)
NUM['run'] = dict(n=n, lam=lam.tolist(), share=(lam / lam.sum()).tolist(), e1=var_along([1, 0]), e2=var_along([0, 1]))

# ================================================================== 1. why: a 3-D cloud near a plane -> two scores
def why():
    W, H = 640, 270; g = ''
    r = np.random.default_rng(3); m = 70
    t = r.normal(size=(m, 2)) * [3.0, 1.2]
    a = np.array([.8, .45, .4]); a /= np.linalg.norm(a); b = np.cross(a, [0, 0, 1.]); b /= np.linalg.norm(b); c = np.cross(a, b)
    X3 = t[:, :1] * a + t[:, 1:] * b + 0.22 * r.normal(size=(m, 1)) * c
    mu3, S3, l3, V3 = pca(X3); share = l3 / l3.sum()
    NUM['why'] = dict(m=m, share=share.tolist(), keep2=float(share[:2].sum()))
    az, el = math.radians(-35), math.radians(22)
    Rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(el), -math.sin(el)], [0, math.sin(el), math.cos(el)]])
    R = Rx @ Rz
    def pr(p): q = R @ np.asarray(p); return q[0], q[2], q[1]          # screen x, screen y (up), depth
    lo, hi = X3.min(0) - .4, X3.max(0) + .4
    corners = [np.array([[lo, hi][i][0], [lo, hi][j][1], [lo, hi][k][2]]) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    proj = np.array([pr(p)[:2] for p in corners] + [pr(p)[:2] for p in X3])
    bx = [proj[:, 0].min(), proj[:, 0].max(), proj[:, 1].min(), proj[:, 1].max()]
    M = Map(bx, 10, 32, 300, 222)
    PX = lambda p: (M.X(pr(p)[0]), M.Y(pr(p)[1]))
    for i in range(8):
        for j in range(i + 1, 8):
            if np.sum(np.abs(corners[i] - corners[j]) > 1e-9) == 1:
                (x1, y1), (x2, y2) = PX(corners[i]), PX(corners[j])
                g += f'<line x1="{f(x1)}" y1="{f(y1)}" x2="{f(x2)}" y2="{f(y2)}" style="stroke:var(--line);stroke-width:1"/>'
    order = np.argsort([pr(p)[2] for p in X3])[::-1]
    g += '<g class="p-gold">' + ''.join(f'<circle class="pd" cx="{f(PX(X3[i])[0])}" cy="{f(PX(X3[i])[1])}" r="3.4" style="opacity:.85"/>' for i in order) + '</g>'
    for j, (cls, nm) in enumerate([('p-blue', 'PC1'), ('p-orange', 'PC2')]):
        tip = mu3 + V3[:, j] * 2.2 * l3[j] ** .5; tail = mu3 - V3[:, j] * 2.2 * l3[j] ** .5
        (x1, y1), (x2, y2) = PX(tail), PX(tip)
        g += f'<g class="{cls}">' + arrow(x1, y1, x2, y2, 'ps', 2.8, 10) + halo(x2 + (6 if x2 > x1 else -6), y2 - 4, nm, 'sm pt', 'start' if x2 > x1 else 'end', True) + '</g>'
    g += bold(160, 18, '3 features per point', 'h', 'middle')
    g += f'<g class="p-slate">' + arrow(322, 140, 368, 140, 'ps', 2.4) + '</g>' + bold(345, 124, 'PCA', 'sm', 'middle') + text(345, 162, 'keep 2', 'sm', 'middle')
    Zs = (X3 - mu3) @ V3[:, :2]
    bz = [-Zs[:, 0].__abs__().max() - .5, Zs[:, 0].__abs__().max() + .5, -Zs[:, 1].__abs__().max() - .5, Zs[:, 1].__abs__().max() + .5]
    M2 = Map(bz, 380, 32, 254, 222)
    g += f'<g class="p-blue"><line class="ps" x1="{f(M2.X(bz[0]))}" y1="{f(M2.Y(0))}" x2="{f(M2.X(bz[1]))}" y2="{f(M2.Y(0))}" style="stroke-width:2"/>' + bold(M2.X(bz[1]), M2.Y(0) + 16, 'PC1', 'sm pt', 'end') + '</g>'
    g += f'<g class="p-orange"><line class="ps" x1="{f(M2.X(0))}" y1="{f(M2.Y(bz[2]))}" x2="{f(M2.X(0))}" y2="{f(M2.Y(bz[3]))}" style="stroke-width:2"/>' + bold(M2.X(0) + 6, M2.Y(bz[3]) + 10, 'PC2', 'sm pt') + '</g>'
    g += dotsc(M2, Zs, 'p-gold', 3.4, ' style="opacity:.85"')
    g += bold(507, 18, '2 scores per point', 'h', 'middle')
    g += text(507, H - 4, f'the 2 scores keep {100 * share[:2].sum():.1f}% of the variance', 'sm', 'middle')
    OUT['why'] = svg((W, H), f'Left: {m} points in three dimensions, drawn inside a box, that lie close to a tilted plane, with the first two principal directions PC1 and PC2 drawn as arrows. Right: the same points described by only two numbers each, their scores on PC1 and PC2. The two scores keep {100 * share[:2].sum():.1f} percent of the variance.', g)

# ================================================================== 2. uses: six cards
def uses():
    W, H = 640, 250; g = ''
    cards = [('p-blue', 'map', 'Visualization', 'plot many features in 2-D', '64 pixels → 2 scores'),
             ('p-teal', 'img', 'Compression', 'store k scores, not d values', '64 → 8 numbers'),
             ('p-orange', 'wave', 'Denoising', 'rebuild from the top components', 'drop the small ones'),
             ('p-purple', 'pipe', 'Preprocessing', 'fewer, uncorrelated inputs', 'then train a model'),
             ('p-gold', 'feat', 'Feature extraction', 'new features = weighted sums', 'e.g. "eigenfaces"'),
             ('p-green', 'data', 'Exploration', 'which features move together', 'read the loadings')]
    for j, (cls, icn, t, s, ex) in enumerate(cards):
        x = 6 + (j % 3) * 211; y = 8 + (j // 3) * 120
        g += f'<g class="f {cls}"><rect class="pf" x="{x}" y="{y}" width="205" height="112" rx="12"/>' + licon(icn, x + 12, y + 12, 30)
        g += bold(x + 52, y + 33, t, 'pt h') + text(x + 14, y + 64, s, 'sm')
        g += f'<rect x="{x + 12}" y="{y + 76}" width="181" height="26" rx="13" style="fill:var(--surface);stroke:var(--pc);stroke-width:1"/>' + text(x + 102.5, y + 94, ex, 'sm pt', 'middle') + '</g>'
    OUT['uses'] = svg((W, H), 'Six uses of PCA as cards. Visualization: plot many features in two dimensions, for example 64 pixels to 2 scores. Compression: store k scores instead of d values. Denoising: rebuild from the top components and drop the small ones. Preprocessing: fewer, uncorrelated inputs for a model. Feature extraction: new features that are weighted sums of the old ones, such as eigenfaces. Exploration: see which features move together by reading the loadings.', g, 'fig big xl')

# ================================================================== 3. variance along three directions
def variance():
    W, H = 640, 262; g = ''
    dirs = [('p-slate', np.array([1., 0]), 'feature 1 axis'), ('p-blue', v1, 'PC1: the largest'), ('p-orange', v2, 'PC2: the smallest')]
    out = []
    for j, (cls, u, cap) in enumerate(dirs):
        x0 = 4 + j * 212; M = Map(BOX, x0, 8, 204, 170)
        vv = var_along(u); out.append(vv)
        Lp = 5.4
        g += f'<g class="f">' + f'<rect x="{x0}" y="4" width="204" height="254" rx="10" style="fill:none;stroke:var(--line)"/>'
        g += cloud(M, P, 2.6)
        sh = np.outer(P @ u, u)
        g += '<g style="stroke:var(--ink-2);opacity:.35">' + ''.join(seg(M, p, q, '', .8) for p, q in zip(P, sh)) + '</g>'
        g += f'<g class="{cls}">' + seg(M, -Lp * u, Lp * u, 'ps', 2.2) + '</g>' + dotsc(M, sh, cls, 2.4)
        # 1-D strip of the shadows
        sc = P @ u; ys = 200; xs = lambda v: x0 + 102 + v * 15.5
        g += f'<line x1="{x0 + 14}" y1="{ys}" x2="{x0 + 190}" y2="{ys}" style="stroke:var(--line);stroke-width:1.2"/>'
        g += f'<g class="{cls}">' + ''.join(f'<circle class="pd" cx="{f(xs(v))}" cy="{ys}" r="3" style="opacity:.6"/>' for v in sc) + '</g>'
        g += f'<g class="{cls}">' + bold(x0 + 102, 228, cap, 'sm pt', 'middle') + '</g>' + text(x0 + 102, 248, f'variance of the shadows = {vv:.2f}'.replace('.00', ''), 'sm', 'middle') + '</g>'
    assert [round(v, 9) for v in out] == [5, 6, 1]
    NUM['variance'] = out
    OUT['variance'] = svg((W, H), 'The same forty points dropped onto three lines through their mean. Each panel shows the line, the shadows of the points on it, and below it the shadows as a one-dimensional strip. Along the feature 1 axis the shadows have variance 5. Along the first principal component PC1 they are most spread out, variance 6, the largest possible. Along the perpendicular PC2 they are bunched, variance 1, the smallest.', g)

# ================================================================== 4. the recipe in five steps
def recipe():
    W, H = 640, 236; g = ''
    off = np.array([6., 4.]); raw = P + off
    pw, gap, y0, ph = 112, 20, 40, 150
    titles = ['1 · Center, scale', '2 · Covariance', '3 · Eigenvectors', '4 · Keep k = 1', '5 · Project']
    cls = ['p-slate', 'p-teal', 'p-purple', 'p-blue', 'p-gold']
    for j in range(5):
        x0 = j * (pw + gap)
        g += f'<g class="f">' + f'<g class="{cls[j]}"><rect class="pf" x="{x0}" y="6" width="{pw}" height="{H - 10}" rx="10" style="stroke-width:1.2"/>' + bold(x0 + pw / 2, 26, titles[j], 'sm pt', 'middle') + '</g>'
        if j == 0:
            bx = [-1.5, 12, -1.5, 9]; M = Map(bx, x0 + 2, y0, pw - 4, 110)
            g += axes(M, bx) + cloud(M, raw, 1.6, 'fill:var(--ink-2);opacity:.35')
            M2 = Map([-6, 6, -4.4, 4.4], x0 + 2, y0 + 94, pw - 4, 76)
            g += axes(M2, [-6, 6, -4.4, 4.4]) + dotsc(M2, P, 'p-slate', 1.7)
            g += text(x0 + pw / 2, H - 12, 'subtract the mean', 'sm', 'middle')
        elif j == 1:
            vals = [[5, 2], [2, 2]]; cw = 38; cx = x0 + pw / 2 - cw; cy = 72
            for a in range(2):
                for b in range(2):
                    v = vals[a][b]
                    g += f'<g class="p-teal"><rect class="pd" x="{cx + b * cw}" y="{cy + a * cw}" width="{cw - 3}" height="{cw - 3}" rx="4" style="opacity:{0.25 + 0.75 * v / 5:.2f}"/></g>'
                    g += text(cx + b * cw + (cw - 3) / 2, cy + a * cw + 24, str(v), 'h', 'middle', ' style="font-weight:700"')
            g += bold(x0 + pw / 2, 62, 'S =', 'sm', 'middle') if False else ''
            g += text(x0 + pw / 2, 172, 'variances on the', 'sm', 'middle') + text(x0 + pw / 2, 188, 'diagonal, covariance', 'sm', 'middle') + text(x0 + pw / 2, 204, 'off it', 'sm', 'middle')
        elif j == 2:
            M = Map([-5.4, 5.4, -4, 4], x0 + 2, y0 + 6, pw - 4, 120)
            g += cloud(M, P, 1.7)
            g += marrow(M, [0, 0], 2 * 6 ** .5 * v1, 'p-blue', 2.6, 8) + marrow(M, [0, 0], 2 * v2, 'p-orange', 2.6, 8)
            g += f'<g class="p-blue">' + bold(x0 + pw / 2, 186, 'λ' + SUB('1') + ' = 6', 'sm pt', 'middle') + '</g><g class="p-orange">' + bold(x0 + pw / 2, 204, 'λ' + SUB('2') + ' = 1', 'sm pt', 'middle') + '</g>'
        elif j == 3:
            M = Map([-6, 6, -4.4, 4.4], x0 + 2, y0 + 6, pw - 4, 120)
            g += cloud(M, P, 1.7) + f'<g class="p-blue">' + seg(M, -5.2 * v1, 5.2 * v1, 'ps', 2.4) + '</g>'
            g += f'<g class="p-orange" style="opacity:.35">' + seg(M, -2.2 * v2, 2.2 * v2, 'ps', 2, ';stroke-dasharray:4 3') + '</g>'
            g += text(x0 + pw / 2, 186, f'keeps {100 * 6 / 7:.0f}%', 'sm', 'middle') + text(x0 + pw / 2, 204, 'of the variance', 'sm', 'middle')
        else:
            sc = P @ v1; ys = 110; xs = lambda v: x0 + pw / 2 + v * 9.2
            g += f'<g class="p-blue"><line class="ps" x1="{x0 + 6}" y1="{ys}" x2="{x0 + pw - 6}" y2="{ys}" style="stroke-width:1.6"/></g>'
            g += '<g class="p-gold">' + ''.join(f'<circle class="pd" cx="{f(xs(v))}" cy="{ys}" r="2.6" style="opacity:.6"/>' for v in sc) + '</g>'
            g += text(x0 + pw / 2, 186, 'one score', 'sm', 'middle') + text(x0 + pw / 2, 204, 'per point', 'sm', 'middle')
        g += '</g>'
        if j < 4: g += f'<g class="p-slate">' + arrow(x0 + pw + 2, 120, x0 + pw + gap - 2, 120, 'ps', 2, 7) + '</g>'
    OUT['recipe'] = svg((W, H), 'PCA in five steps on the running example of forty points. 1, center: the cloud sits away from the origin; subtracting the mean moves it there. 2, covariance: the 2 by 2 matrix with entries 5, 2, 2, 2, variances on the diagonal and the covariance off it. 3, eigenvectors: two perpendicular arrows, the long one with eigenvalue 6 and the short one with eigenvalue 1. 4, keep k equals 1: only the long direction, which keeps 6 out of 7, 86 percent, of the variance. 5, project: each point becomes one score on that line.', g, 'fig big xl')

# ================================================================== 5. centering and scaling
def center():
    W, H = 640, 244; g = ''
    off = np.array([6., 4.]); raw = P + off
    G = raw.T @ raw / n; lg, Vg = np.linalg.eigh(G); u0 = Vg[:, -1] * np.sign(Vg[0, -1])
    ang_unc = math.degrees(math.atan2(u0[1], u0[0])); ang_mean = math.degrees(math.atan2(off[1], off[0])); ang_pc1 = math.degrees(math.atan2(v1[1], v1[0]))
    bx = [-1.2, 12.2, -1.2, 9.2]; M = Map(bx, 4, 22, 296, 196)
    g += bold(150, 16, 'Skip centering and PCA points at the mean', 'sm', 'middle')
    g += axes(M, bx, ('feature 1', 'feature 2')) + cloud(M, raw, 2.8)
    g += f'<g class="p-rose">' + seg(M, [0, 0], u0 * 12.5, 'ps', 2.4, ';stroke-dasharray:7 4') + halo(M.X(u0[0] * 12.5) - 4, M.Y(u0[1] * 12.5) - 6, 'not centered', 'sm pt', 'end', True) + '</g>'
    g += f'<g class="p-blue">' + seg(M, off - 5.4 * v1, off + 5.4 * v1, 'ps', 2.6) + halo(M.X(off[0] + 5.4 * v1[0]) - 2, M.Y(off[1] + 5.4 * v1[1]) + 18, 'PC1', 'sm pt', 'middle', True) + '</g>'
    g += f'<g class="p-slate"><circle class="pd" cx="{f(M.X(off[0]))}" cy="{f(M.Y(off[1]))}" r="4.5"/></g>' + halo(M.X(off[0]) + 8, M.Y(off[1]) + 16, 'mean', 'sm')
    g += text(150, H - 6, f'not centered: {ang_unc:.0f}° (toward the mean, {ang_mean:.0f}°); PC1: {ang_pc1:.1f}°', 'sm', 'middle')
    # right: loadings of PC1 for height/weight in three unit choices
    Ss = {'cm, kg': np.array([[100., 72], [72, 144]]), 'mm, kg': np.array([[10000., 720], [720, 144]]), 'standardized': np.array([[1., .6], [.6, 1]])}
    ld = {}
    for k, Sm in Ss.items():
        l_, V_ = np.linalg.eigh(Sm); u = V_[:, -1] * np.sign(V_[0, -1]); ld[k] = u.tolist()
    g += bold(482, 16, 'PC1 loadings of height and weight', 'sm', 'middle')
    x0, base, sc = 350, 196, 150
    g += f'<line x1="{x0}" y1="{base}" x2="{x0 + 278}" y2="{base}" style="stroke:var(--ink-2);stroke-width:1.2"/>'
    for gi, (k, u) in enumerate(ld.items()):
        gx = x0 + 12 + gi * 92
        for bi, (cls, v) in enumerate([('p-teal', u[0]), ('p-purple', u[1])]):
            bx_ = gx + bi * 34
            g += f'<g class="f {cls}"><rect class="pd" x="{bx_}" y="{f(base - abs(v) * sc)}" width="30" height="{f(abs(v) * sc)}" rx="3"/>' + bold(bx_ + 15, base - abs(v) * sc - 6, f'{abs(v):.2f}', 'sm pt', 'middle') + '</g>'
        g += text(gx + 32, base + 18, k, 'sm', 'middle')
    g += '<g class="p-teal">' + bold(400, 236, '■ height', 'sm pt') + '</g><g class="p-purple">' + bold(490, 236, '■ weight', 'sm pt') + '</g>'
    NUM['center'] = dict(ang_unc=ang_unc, ang_mean=ang_mean, ang_pc1=ang_pc1, loadings=ld)
    OUT['center'] = svg((W, H), f'Left: the forty points moved away from the origin, with mean at (6, 4). Without centering, the top eigenvector of the uncentered data points from the origin almost straight at the mean, at {ang_unc:.0f} degrees, while the true PC1 through the mean is at {ang_pc1:.1f} degrees. Right: the first principal direction for height and weight, standard deviations 10 centimeters and 12 kilograms with correlation 0.6. In centimeters and kilograms the weights are {abs(ld["cm, kg"][0]):.2f} for height and {abs(ld["cm, kg"][1]):.2f} for weight. In millimeters PC1 is almost pure height, {abs(ld["mm, kg"][0]):.2f} and {abs(ld["mm, kg"][1]):.2f}. Standardized, both get {abs(ld["standardized"][0]):.2f}.', g)

# ================================================================== the six sensors of the Python cell (same code, same seed)
def sensors():
    r = np.random.default_rng(0); m = 200
    causes = r.normal(size=(m, 2)) * [3.0, 1.5]; mix = r.normal(size=(2, 6))
    X = causes @ mix + 0.3 * r.normal(size=(m, 6)) + 10
    mu_, S_, l_, V_ = pca(X)
    Xc = X - mu_; Z = Xc @ V_[:, :2]; Xh = Z @ V_[:, :2].T + mu_
    err = float(((X - Xh) ** 2).sum()); pred = float((m - 1) * l_[2:].sum())
    assert abs(err - pred) < 1e-6 * pred
    return X, S_, l_, dict(lam=l_.tolist(), ratio=(l_ / l_.sum()).tolist(), cum=np.cumsum(l_ / l_.sum()).tolist(), err=err, n=m)
XS, SS, LS, NUM['sensors'] = sensors()

# ================================================================== 6. the covariance matrix of six sensors as a heat map
def cov():
    W, H = 640, 250; g = ''
    Xc = XS - XS.mean(0); rows = Xc[:12]; vm = np.abs(rows).max()
    g += bold(84, 18, 'centered data X' + SUB('c') + ' (first 12 of 200 rows)', 'sm', 'middle')
    cw, ch, x0, y0 = 22, 15, 18, 34
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            cls = 'p-orange' if v > 0 else 'p-blue'
            g += f'<g class="{cls}"><rect class="pd" x="{x0 + j * cw}" y="{y0 + i * ch}" width="{cw - 2}" height="{ch - 2}" rx="2" style="opacity:{0.15 + 0.85 * abs(v) / vm:.2f}"/></g>'
    for j in range(6): g += text(x0 + j * cw + 10, y0 + 12 * ch + 14, str(j + 1), 'sm', 'middle')
    g += text(84, y0 + 12 * ch + 30, 'sensor', 'sm', 'middle')
    g += f'<g class="p-slate">' + arrow(170, 125, 232, 125, 'ps', 2.2) + '</g>' + text(201, 112, 'X' + SUB('c') + SUP('T') + 'X' + SUB('c') + ' / (n − 1)', 'sm', 'middle')
    sm = np.abs(SS).max(); cw2 = 44; x1, y1 = 300, 34
    g += bold(x1 + 3 * cw2, 18, 'covariance matrix S (6 × 6)', 'sm', 'middle')
    for i in range(6):
        for j in range(6):
            v = SS[i, j]; cls = 'p-orange' if v > 0 else 'p-blue'
            g += f'<g class="{cls}"><rect class="pd" x="{x1 + j * cw2}" y="{y1 + i * 30}" width="{cw2 - 3}" height="27" rx="3" style="opacity:{0.15 + 0.85 * abs(v) / sm:.2f}"/></g>'
            g += text(x1 + j * cw2 + (cw2 - 3) / 2, y1 + i * 30 + 18, f'{v:.0f}' if abs(v) >= 9.5 else f'{v:.1f}', 'sm', 'middle', ' style="font-weight:' + ('700' if i == j else '400') + '"')
    g += '<g class="p-orange">' + bold(300, 240, '■ move together', 'sm pt') + '</g><g class="p-blue">' + bold(416, 240, '■ move opposite', 'sm pt') + '</g>' + text(634, 240, 'bold: variances', 'sm', 'end')
    NUM['cov'] = dict(S=np.round(SS, 1).tolist())
    OUT['cov'] = svg((W, H), 'Left: the first twelve rows of the centered readings of six sensors as a grid of colored cells, orange for above the mean and blue for below. An arrow labeled X c transpose X c over n minus 1 leads to the right: the 6 by 6 covariance matrix as a heat map with its values, orange where two sensors move together and blue where they move in opposite directions. The diagonal holds the variances.', g)

# ================================================================== 7. variance along a direction: the curve and its maximum
def opt():
    W, H = 640, 232; g = ''
    th = np.linspace(0, math.pi, 361); vv = [var_along([math.cos(t), math.sin(t)]) for t in th]
    a1 = math.degrees(math.atan2(v1[1], v1[0])); a2 = a1 + 90
    M = Map(BOX, 4, 12, 236, 186)
    g += cloud(M, P, 2.4)
    marks = [(0, 'p-slate'), (90, 'p-green'), (a1, 'p-blue'), (a2, 'p-orange')]
    for deg, cls in marks:
        u = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
        g += f'<g class="{cls}">' + seg(M, -5.2 * u, 5.2 * u, 'ps', 2 if deg in (0, 90) else 2.6, ';stroke-dasharray:6 4' if deg in (0, 90) else '') + '</g>'
    g += bold(122, 222, 'four directions through the mean', 'sm', 'middle')
    x0, x1, yb, yt = 300, 620, 192, 30; X = lambda d: x0 + d / 180 * (x1 - x0); Y = lambda v: yb - v / 6.6 * (yb - yt)
    g += f'<line x1="{x0}" y1="{yb}" x2="{x1}" y2="{yb}" style="stroke:var(--ink-2);stroke-width:1.2"/><line x1="{x0}" y1="{yb}" x2="{x0}" y2="{yt - 6}" style="stroke:var(--ink-2);stroke-width:1.2"/>'
    for v in range(0, 7, 2): g += text(x0 - 6, Y(v) + 4, str(v), 'sm', 'end') + f'<line x1="{x0}" y1="{f(Y(v))}" x2="{x1}" y2="{f(Y(v))}" style="stroke:var(--line);stroke-width:.8"/>'
    for d in range(0, 181, 45): g += text(X(d), yb + 16, f'{d}°', 'sm', 'middle')
    g += text(x0 + 4, yt - 12, 'variance u' + SUP('T') + 'Su along the direction at angle θ', 'sm')
    g += '<g class="p-purple"><path class="ps" d="M' + ' L'.join(f'{f(X(math.degrees(t)))},{f(Y(v))}' for t, v in zip(th, vv)) + '" style="fill:none;stroke-width:2.6"/></g>'
    for deg, cls in marks:
        v = var_along([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
        lab = {0: 'feature 1: 5', 90: 'feature 2: 2'}.get(round(deg), f'v{SUB("1")}: max 6' if cls == 'p-blue' else f'v{SUB("2")}: min 1')
        dy = -10 if cls != 'p-orange' else 18
        g += f'<g class="{cls}"><circle class="pd" cx="{f(X(deg))}" cy="{f(Y(v))}" r="5"/>' + halo(X(deg) + (4 if deg < 170 else -4), Y(v) + dy, lab, 'sm pt', 'start' if deg < 100 else 'middle', True) + '</g>'
    g += text(460, H - 4, f'θ (the maximum is at {a1:.1f}°, the minimum at {a2:.1f}°)', 'sm', 'middle')
    NUM['opt'] = dict(a1=a1, a2=a2)
    OUT['opt'] = svg((W, H), f'Left: the forty points with four lines through their mean: the two feature axes, dashed, and the two principal directions. Right: the variance of the shadows, u transpose S u, as the direction turns from 0 to 180 degrees. It is 5 along feature 1, rises to its maximum 6 at {a1:.1f} degrees, the first eigenvector, falls to 2 along feature 2 at 90 degrees and to its minimum 1 at {a2:.1f} degrees, the second eigenvector.', g)

# ================================================================== 8. more components: rotate the axes, scores are uncorrelated
def kth():
    W, H = 640, 250; g = ''
    M = Map(BOX, 4, 14, 270, 210)
    tt = np.linspace(0, 2 * math.pi, 120)
    ell = np.array([2 * (6 ** .5) * math.cos(t) * v1 + 2 * math.sin(t) * v2 for t in tt])
    g += '<g class="p-purple"><path class="ps" d="M' + ' L'.join(f'{f(M.X(p[0]))},{f(M.Y(p[1]))}' for p in ell) + 'Z" style="fill:none;stroke-width:1.4;stroke-dasharray:5 4"/></g>'
    g += cloud(M, P, 2.6)
    g += marrow(M, [0, 0], 2 * 6 ** .5 * v1, 'p-blue', 2.8) + marrow(M, [0, 0], 2 * v2, 'p-orange', 2.8)
    tip1 = 2 * 6 ** .5 * v1; tip2 = 2 * v2
    g += '<g class="p-blue">' + halo(M.X(tip1[0]) + 4, M.Y(tip1[1]) - 6, 'v' + SUB('1') + ', λ' + SUB('1') + ' = 6', 'sm pt', 'start', True) + '</g>'
    g += '<g class="p-orange">' + halo(M.X(tip2[0]) - 4, M.Y(tip2[1]) - 6, 'v' + SUB('2') + ', λ' + SUB('2') + ' = 1', 'sm pt', 'end', True) + '</g>'
    g += bold(139, 240, 'variances 5 and 2, total 7', 'sm', 'middle')
    g += '<g class="p-slate">' + arrow(282, 120, 340, 120, 'ps', 2.4) + '</g>' + text(311, 106, 'rotate', 'sm', 'middle')
    Zs = P @ V; Cz = Zs.T @ Zs / (n - 1); assert np.allclose(Cz, np.diag([6, 1]))
    M2 = Map(BOX, 352, 14, 284, 210)
    g += f'<g class="p-blue"><line class="ps" x1="{f(M2.X(-5.4))}" y1="{f(M2.Y(0))}" x2="{f(M2.X(5.4))}" y2="{f(M2.Y(0))}" style="stroke-width:2"/>' + bold(M2.X(5.4), M2.Y(0) + 16, 'score on PC1', 'sm pt', 'end') + '</g>'
    g += f'<g class="p-orange"><line class="ps" x1="{f(M2.X(0))}" y1="{f(M2.Y(-3.8))}" x2="{f(M2.X(0))}" y2="{f(M2.Y(3.8))}" style="stroke-width:2"/>' + bold(M2.X(0) + 6, M2.Y(3.8) + 10, 'score on PC2', 'sm pt') + '</g>'
    g += cloud(M2, Zs, 2.6, 'fill:var(--ink);opacity:.6')
    g += bold(494, 240, 'scores: variances 6 and 1, covariance 0', 'sm', 'middle')
    OUT['kth'] = svg((W, H), 'Left: the forty points with the two principal directions as arrows: v1 with eigenvalue 6 and the perpendicular v2 with eigenvalue 1, and a dashed ellipse two standard deviations wide along each. The covariance matrix is 5, 2, 2, 2, total variance 7. An arrow labeled rotate leads to the right: the same points in the new axes, their scores on PC1 and PC2. The covariance of the scores is diagonal, 6 and 1, so the scores are uncorrelated, and the total is still 7.', g)

# ================================================================== 9. the instructor's toy example: four points
TOY = np.array([[2., 0], [0, 1], [-2, 0], [0, -1]])
def toy():
    W, H = 640, 150; g = ''
    nn = len(TOY); Sn = TOY.T @ TOY / nn; S1 = TOY.T @ TOY / (nn - 1)
    rec = TOY.copy(); rec[:, 1] = 0; err = float(((TOY - rec) ** 2).sum())
    assert np.allclose(Sn, np.diag([2, .5])) and np.allclose(S1, np.diag([8 / 3, 2 / 3])) and err == 2
    NUM['toy'] = dict(Sn=Sn.tolist(), S1=S1.tolist(), err=err, share=[0.8, 0.2], deck101=0.5)
    bx = [-2.8, 2.8, -1.5, 1.5]; M = Map(bx, 4, 6, 250, 138)
    g += axes(M, bx, ('PC1', 'PC2'))
    for p, q in zip(TOY, rec):
        if np.any(p != q): g += '<g class="p-rose">' + seg(M, p, q, 'ps', 2.4, ';stroke-dasharray:4 3') + '</g>'
    g += dotsc(M, TOY, 'p-gold', 5.5) + '<g class="p-blue">' + ''.join(f'<circle class="ps" cx="{f(M.X(q[0]))}" cy="{f(M.Y(q[1]))}" r="9" style="fill:none;stroke-width:2.4"/>' for q in rec) + '</g>'
    for p in TOY: g += halo(M.X(p[0]) + (10 if p[0] >= 0 else -10), M.Y(p[1]) - 8, f'({p[0]:g}, {p[1]:g})', 'sm', 'start' if p[0] >= 0 else 'end')
    g += '<g class="p-gold">' + bold(290, 40, '● the four points', 'sm pt') + '</g><g class="p-blue">' + bold(290, 64, '○ rebuilt from PC1 only (k = 1)', 'sm pt') + '</g>'
    g += '<g class="p-rose">' + bold(290, 88, '-- error: two segments of length 1', 'sm pt') + '</g>' + text(290, 116, 'squared error = 1' + SUP('2') + ' + 1' + SUP('2') + ' = 2', 'sm')
    OUT['toy'] = svg((W, H), 'The four points (2, 0), (0, 1), (minus 2, 0) and (0, minus 1). Rebuilt from the first principal component only, the two points on the horizontal axis stay where they are and the two on the vertical axis move to the origin. The two error segments have length 1 each, so the squared reconstruction error is 2.', g, 'fig')

# ================================================================== 10. projection and reconstruction of one point
def project():
    W, H = 640, 250; g = ''
    x = np.array([3., 1.]); z1 = float(x @ v1); xh = z1 * v1; e = x - xh
    assert abs(z1 - 7 / 5 ** .5) < 1e-12 and np.allclose(xh, [2.8, 1.4]) and abs(np.linalg.norm(e) - .2 ** .5) < 1e-12
    NUM['project'] = dict(z1=z1, xh=xh.tolist(), err=float(np.linalg.norm(e)), err2=float(e @ e))
    bx = [-1.0, 4.6, -0.7, 2.3]; M = Map(bx, 4, 4, 632, 232)
    g += axes(M, bx, ('feature 1', 'feature 2')) + cloud(M, P, 3, 'fill:var(--ink-2);opacity:.2')
    g += '<g class="p-blue">' + seg(M, -1.6 * v1, 5.1 * v1, 'ps', 1.6, ';stroke-dasharray:2 5') + seg(M, [0, 0], xh, 'ps', 3.4) + halo(M.X(5.1 * v1[0]), M.Y(5.1 * v1[1]) + 18, 'PC1', 'sm pt', 'end', True) + '</g>'
    g += marrow(M, [0, 0], v1, 'p-slate', 3, 11) + '<g class="p-slate">' + halo(M.X(v1[0] * .55) + 4, M.Y(v1[1] * .55) + 22, 'v' + SUB('1') + ' (length 1)', 'sm pt', 'start', True) + '</g>'
    g += '<g class="p-rose">' + seg(M, x, xh, 'ps', 2.6, ';stroke-dasharray:6 4') + halo(M.X(x[0]) + 14, M.Y(xh[1]) - 2, f'error, length {np.linalg.norm(e):.2f}', 'sm pt', 'start', True) + '</g>'
    g += f'<g class="p-gold"><circle class="pd" cx="{f(M.X(x[0]))}" cy="{f(M.Y(x[1]))}" r="7"/></g>' + halo(M.X(x[0]) + 14, M.Y(x[1]) + 20, 'x = (3, 1)', 'h', 'start', True)
    g += f'<g class="p-blue"><circle class="pd" cx="{f(M.X(xh[0]))}" cy="{f(M.Y(xh[1]))}" r="7"/>' + halo(M.X(xh[0]) - 14, M.Y(xh[1]) - 10, f'x̂ = ({xh[0]:.1f}, {xh[1]:.1f})', 'h pt', 'end', True) + '</g>'
    g += '<g class="p-blue">' + halo(M.X(xh[0] * .5) - 8, M.Y(xh[1] * .5) - 14, f'score z' + SUB('1') + f' = {z1:.2f}', 'sm pt', 'end', True) + '</g>'
    OUT['project'] = svg((W, H), f'The centered point x at (3, 1), the first principal direction v1 as a unit arrow, and the dotted PC1 line. The score of x is its distance along v1, z1 = {z1:.2f}. Walking that far along v1 gives the reconstruction x hat at (2.8, 1.4). The dashed error segment between x and x hat has length {np.linalg.norm(e):.2f} and is perpendicular to PC1.', g)

# ================================================================== 11. the reconstruction error of the whole cloud = dropped variance
def recon():
    W, H = 640, 262; g = ''
    sc = P @ v1; Ph = np.outer(sc, v1)
    tot = float((P ** 2).sum()); kept = float((sc ** 2).sum()); lost = float(((P - Ph) ** 2).sum())
    assert abs(tot - (n - 1) * 7) < 1e-9 and abs(kept - (n - 1) * 6) < 1e-9 and abs(lost - (n - 1) * 1) < 1e-9
    NUM['recon'] = dict(tot=tot, kept=kept, lost=lost)
    M = Map(BOX, 4, 6, 380, 250)
    g += '<g class="p-blue">' + seg(M, -5.5 * v1, 5.5 * v1, 'ps', 2.2) + halo(M.X(5.5 * v1[0]), M.Y(5.5 * v1[1]) + 18, 'PC1', 'sm pt', 'end', True) + '</g>'
    g += '<g class="p-rose" style="opacity:.8">' + ''.join(seg(M, p, q, 'ps', 1.3) for p, q in zip(P, Ph)) + '</g>'
    g += cloud(M, P, 2.8, 'fill:var(--ink);opacity:.7') + dotsc(M, Ph, 'p-blue', 2.4)
    x0, w, base, top = 470, 70, 236, 30; sc_ = (base - top) / tot
    g += bold(505, 18, 'sum of squared lengths', 'sm', 'middle')
    yk = base - kept * sc_
    g += f'<g class="f p-blue"><rect class="pd" x="{x0}" y="{f(yk)}" width="{w}" height="{f(kept * sc_)}" rx="3"/>' + bold(x0 + w + 8, (yk + base) / 2 - 2, f'kept {kept:.0f}', 'sm pt') + text(x0 + w + 8, (yk + base) / 2 + 14, '= 39 × λ' + SUB('1'), 'sm') + '</g>'
    g += f'<g class="f p-rose"><rect class="pd" x="{x0}" y="{f(top)}" width="{w}" height="{f(lost * sc_)}" rx="3"/>' + bold(x0 + w + 8, top + 12, f'lost {lost:.0f}', 'sm pt') + text(x0 + w + 8, top + 28, '= 39 × λ' + SUB('2'), 'sm') + '</g>'
    g += text(x0 - 8, base + 2, '0', 'sm', 'end') + text(x0 - 8, top + 8, f'{tot:.0f}', 'sm', 'end')
    g += text(505, base + 20, f'total {tot:.0f} = 39 × 7', 'sm', 'middle')
    OUT['recon'] = svg((W, H), f'Left: the forty centered points, the PC1 line, each point\'s projection on the line, and the perpendicular error segment from each point to its projection. Right: a stacked bar of the sum of squared lengths of the points, {tot:.0f}, which is n minus 1, 39, times the total variance 7. The part along PC1, {kept:.0f} = 39 times 6, is kept; the error part, {lost:.0f} = 39 times 1, is lost: the dropped eigenvalue.', g)

# ================================================================== 12. PCA through the SVD: block picture
def svdfig():
    W, H = 640, 236; g = ''
    U, s, Vt = np.linalg.svd(P, full_matrices=False)
    for j in range(2):
        if Vt[j, np.argmax(np.abs(Vt[j]))] < 0: Vt[j] *= -1; U[:, j] *= -1
    assert np.allclose(s ** 2 / (n - 1), [6, 1]) and np.allclose(Vt, V.T) and np.allclose(U * s, P @ V)
    assert np.allclose(s ** 2, [234, 39]); NUM['svd'] = dict(s=s.tolist())
    def block(x, y, w, h, cols, label, dims, hi_cols=None, hi_rows=None, cells=None):
        o = ''
        if hi_cols is not None:
            cw = w / cols
            for c in range(cols):
                cls = 'p-blue' if c in hi_cols else 'p-slate'
                o += f'<g class="{cls}"><rect class="pf" x="{f(x + c * cw)}" y="{y}" width="{f(cw)}" height="{h}" style="stroke-width:1.4{";opacity:.45" if c not in hi_cols else ""}"/></g>'
        elif hi_rows is not None:
            rh = h / len(hi_rows)
            for r_, on in enumerate(hi_rows):
                cls = 'p-blue' if on else 'p-slate'
                o += f'<g class="{cls}"><rect class="pf" x="{x}" y="{f(y + r_ * rh)}" width="{w}" height="{f(rh)}" style="stroke-width:1.4{";opacity:.45" if not on else ""}"/></g>'
        else:
            o += f'<g class="p-slate"><rect class="pf" x="{x}" y="{y}" width="{w}" height="{h}" style="stroke-width:1.4"/></g>'
        if cells: o += cells
        o += bold(x + w / 2, y - 8, label, 'h', 'middle') + text(x + w / 2, y + h + 18, dims, 'sm', 'middle')
        return o
    y0 = 40
    g += block(20, y0, 70, 150, 1, 'X' + SUB('c'), 'n × d')
    g += bold(112, y0 + 80, '=', 'h', 'middle')
    g += block(134, y0, 70, 150, 2, 'U', 'n × d', hi_cols={0})
    cells = ''.join(f'<g class="{"p-blue" if j == 0 else "p-slate"}">' + bold(240 + j * 46 + 23, y0 + 28 + j * 46, f'{s[j]:.2f}', 'sm pt', 'middle') + '</g>' for j in range(2))
    g += block(240, y0, 92, 92, 2, 'Σ', 'd × d, diagonal', cells=cells)
    cells2 = ''.join(text(366 + 46 * c + 23, y0 + 28 + 46 * r_, f'{Vt[r_, c]:.2f}', 'sm', 'middle') for r_ in range(2) for c in range(2))
    g += block(366, y0, 92, 92, 2, 'V' + SUP('T'), 'd × d', hi_rows=[True, False], cells=cells2)
    notes = [('p-blue', 'rows of V' + SUP('T') + ': the directions v' + SUB('j')), ('p-blue', 'σ' + SUB('j') + SUP('2') + ' / (n − 1) = λ' + SUB('j') + ': 234 / 39 = 6'), ('p-blue', 'U Σ = the scores Z'), ('p-slate', 'keep the first k: the best'), ('p-slate', 'rank-k approximation')]
    for i, (cls, t_) in enumerate(notes): g += f'<g class="{cls}">' + text(474, y0 + 14 + i * 24, t_, 'sm pt' if cls == 'p-blue' else 'sm') + '</g>'
    g += text(320, H - 6, 'the running example: n = 40 points, d = 2 features, highlighted part = k = 1', 'sm', 'middle')
    OUT['svd'] = svg((W, H), f'Block picture of the singular value decomposition of the centered data: X c, n by d, equals U, n by d, times Sigma, a d by d diagonal matrix with the singular values {s[0]:.2f} and {s[1]:.2f}, times V transpose, d by d, whose rows are the principal directions (0.89, 0.45) and (minus 0.45, 0.89). The first column of U, the first singular value and the first row of V transpose are highlighted: keeping them gives the best rank-1 approximation. Notes: sigma j squared over n minus 1 is lambda j, {s[0]:.2f} squared over 39 is 6; U times Sigma gives the scores.', g)

# ================================================================== 13. scree plot of the six sensors
def evr():
    W, H = 640, 250; g = ''
    from sklearn.datasets import load_digits
    Xd = load_digits().data; Xdc = Xd - Xd.mean(0); sd = np.linalg.svd(Xdc, compute_uv=False); rd = sd ** 2 / (sd ** 2).sum()
    cd = np.cumsum(rd); kd = int(np.searchsorted(cd, .9) + 1)
    NUM['digits'] = dict(ratio=rd[:12].tolist(), k90=kd, cum=cd[:kd].tolist(), n=len(Xd))
    yb, yt = 196, 34; Y = lambda v: yb - v * (yb - yt)
    def panel(r_, x0, x1, nb, title, note, cls_bar, lab_every):
        o = ''; c_ = np.cumsum(r_)[:nb]; bw = (x1 - x0) / nb
        for v in (0, .5, 1): o += f'<line x1="{x0}" y1="{f(Y(v))}" x2="{x1}" y2="{f(Y(v))}" style="stroke:var(--line);stroke-width:.8"/>'
        o += f'<g class="p-rose"><line class="ps" x1="{x0}" y1="{f(Y(.9))}" x2="{x1}" y2="{f(Y(.9))}" style="stroke-width:1.4;stroke-dasharray:6 4"/></g>'
        for j in range(nb):
            v = r_[j]; bx = x0 + j * bw + bw * .18
            o += f'<g class="{cls_bar}"><rect class="pd" x="{f(bx)}" y="{f(Y(v))}" width="{f(bw * .64)}" height="{f(v * (yb - yt))}" rx="2"/></g>'
            if lab_every and (j + 1) % lab_every == 0 or (lab_every == 1) or j == 0: o += text(bx + bw * .32, yb + 15, str(j + 1), 'sm', 'middle')
        pts_ = [(x0 + j * bw + bw / 2, Y(v)) for j, v in enumerate(c_)]
        o += '<g class="p-teal"><path class="ps" d="M' + ' L'.join(f'{f(a_)},{f(b_)}' for a_, b_ in pts_) + '" style="fill:none;stroke-width:2.2"/>' + ''.join(f'<circle class="pd" cx="{f(a_)}" cy="{f(b_)}" r="{4 if nb < 10 else 2.6}"/>' for a_, b_ in pts_) + '</g>'
        o += bold((x0 + x1) / 2, 18, title, 'sm', 'middle') + text((x0 + x1) / 2, yb + 34, note, 'sm', 'middle')
        return o, pts_
    for v in (0, .5, .9, 1): g += text(44, Y(v) + 4, f'{100 * v:.0f}%', 'sm', 'end')
    o1, p1 = panel(np.array(NUM['sensors']['ratio']), 52, 236, 6, 'six sensors (the code): sharp elbow', 'component', 'p-purple', 1)
    o2, p2 = panel(rd, 270, 632, 24, f'{len(Xd):,} handwritten digits: gentle decay', 'component', 'p-blue', 5)
    g += f'<g class="f">{o1}' + '<g class="p-teal">' + halo(p1[1][0] + 6, Y(.9) + 20, f'2 keep {100 * NUM["sensors"]["cum"][1]:.1f}%', 'sm pt', 'start', True) + '</g></g>'
    g += f'<g class="f">{o2}' + f'<g class="p-teal"><circle class="ps" cx="{f(p2[kd - 1][0])}" cy="{f(p2[kd - 1][1])}" r="7" style="fill:none;stroke-width:2"/>' + halo(p2[kd - 1][0] + 4, Y(.62), f'90% needs {kd} of 64', 'sm pt', 'end', True) + '</g></g>'
    g += '<g class="p-purple">' + bold(52, H - 4, '■ share of each component', 'sm pt') + '</g><g class="p-teal">' + bold(270, H - 4, '● cumulative share', 'sm pt') + '</g><g class="p-rose">' + bold(420, H - 4, '-- 90% target', 'sm pt') + '</g>'
    OUT['evr'] = svg((W, H), 'Two scree plots, bars for the share of variance of each component and a line for the cumulative share, with a dashed 90 percent target. Left, the six sensors of the Python code: ' + ', '.join(f'{100 * v:.1f}' for v in NUM['sensors']['ratio']) + f' percent; a sharp elbow after the second component, and two components keep {100 * NUM["sensors"]["cum"][1]:.1f} percent. Right, the first 24 components of {len(Xd):,} handwritten 8 by 8 digit images: the shares fall gently from {100 * rd[0]:.1f} percent, there is no clear elbow, and {kd} of 64 components are needed for 90 percent.', g)

# ================================================================== 14. limits: curved data, low-variance class difference, an outlier
def limits():
    W, H = 640, 270; g = ''
    # (a) a spiral
    t = np.linspace(.6 * math.pi, 3.2 * math.pi, 70); Xs = np.c_[t * np.cos(t), t * np.sin(t)] * .42
    ms, _, ls, Vs = pca(Xs); scs = (Xs - ms) @ Vs[:, 0]
    best = max(((i, j) for i in range(len(t)) for j in range(i + 1, len(t)) if abs(scs[i] - scs[j]) < .05), key=lambda ij: abs(t[ij[0]] - t[ij[1]]))
    i, j = best; arc = float(np.sum(np.linalg.norm(np.diff(Xs[i:j + 1], axis=0), axis=1)))
    # (b) two flat classes that differ along the low-variance direction
    r = np.random.default_rng(4); m = 30
    A = r.normal(size=(m, 2)) * [2.2, .28] + [0, .7]; B = r.normal(size=(m, 2)) * [2.2, .28] + [0, -.7]
    XB = np.r_[A, B]; yB = np.r_[np.ones(m), np.zeros(m)]; mb, _, lb, Vb = pca(XB)
    def best_acc(sc):
        o = np.sort(sc); cands = (o[1:] + o[:-1]) / 2
        return max(max(np.mean((sc > c) == yB), np.mean((sc < c) == yB)) for c in cands)
    acc1 = best_acc((XB - mb) @ Vb[:, 0]); acc2 = best_acc((XB - mb) @ Vb[:, 1])
    # (c) one outlier
    out_pt = np.array([0.0, 10.0]); XO = np.r_[P, [out_pt]]; mo, _, lo_, Vo = pca(XO)
    a0 = math.degrees(math.atan2(v1[1], v1[0])); ao = math.degrees(math.atan2(Vo[1, 0], Vo[0, 0])) % 180
    NUM['limits'] = dict(arc=arc, gap=float(abs(scs[i] - scs[j])), chord=float(np.linalg.norm(Xs[i] - Xs[j])), acc1=acc1, acc2=acc2, share_b=(lb / lb.sum()).tolist(), a0=a0, ao=ao)
    titles = [('p-rose', 'Curved data'), ('p-purple', 'Low variance matters'), ('p-orange', 'One outlier')]
    for k, (cls, tt) in enumerate(titles):
        x0 = 4 + k * 212
        g += f'<g class="f"><rect x="{x0}" y="4" width="204" height="{H - 8}" rx="10" style="fill:none;stroke:var(--line)"/>' + f'<g class="{cls}">' + bold(x0 + 102, 24, tt, 'sm pt', 'middle') + '</g>'
        if k == 0:
            bx = box_sym(Xs); M = Map(bx, x0 + 4, 30, 196, 170)
            g += '<g class="p-slate"><path class="ps" d="M' + ' L'.join(f'{f(M.X(p[0]))},{f(M.Y(p[1]))}' for p in Xs) + '" style="fill:none;stroke-width:1.2;opacity:.5"/></g>'
            g += cloud(M, Xs, 2.2)
            u = Vs[:, 0]; g += '<g class="p-blue">' + seg(M, ms - 4.5 * u, ms + 4.5 * u, 'ps', 1.8, ';stroke-dasharray:5 4') + '</g>'
            g += '<g class="p-rose">' + seg(M, Xs[i], Xs[j], 'ps', 2, ';stroke-dasharray:3 3') + '</g>' + dotsc(M, Xs[[i, j]], 'p-rose', 5)
            g += text(x0 + 102, 218, 'the two red points get the same', 'sm', 'middle') + text(x0 + 102, 234, f'PC1 score but lie {arc:.1f} apart', 'sm', 'middle') + text(x0 + 102, 250, 'along the curve', 'sm', 'middle')
        elif k == 1:
            bx = [-6, 6, -2.4, 2.4]; M = Map(bx, x0 + 4, 34, 196, 120, iso=False)
            u = Vb[:, 0]; g += '<g class="p-blue">' + seg(M, mb - 5.8 * u, mb + 5.8 * u, 'ps', 1.6, ';stroke-dasharray:5 4') + bold(M.X(mb[0] + 5.8 * u[0]), M.Y(mb[1] + 5.8 * u[1]) + 14, 'PC1', 'sm pt', 'end') + '</g>'
            g += dotsc(M, A, 'p-teal', 2.6) + dotsc(M, B, 'p-purple', 2.6)
            ys = 176; xs = lambda v: x0 + 102 + v * 15
            g += f'<line x1="{x0 + 12}" y1="{ys}" x2="{x0 + 192}" y2="{ys}" style="stroke:var(--line)"/>'
            for Q, c in ((A, 'p-teal'), (B, 'p-purple')):
                g += f'<g class="{c}">' + ''.join(f'<circle class="pd" cx="{f(xs((q - mb) @ Vb[:, 0]))}" cy="{ys + (-3 if c == "p-teal" else 3)}" r="2.4" style="opacity:.7"/>' for q in Q) + '</g>'
            g += text(x0 + 102, 204, f'PC1 keeps {100 * lb[0] / lb.sum():.0f}% of the variance', 'sm', 'middle') + text(x0 + 102, 220, f'but its scores mix the classes:', 'sm', 'middle')
            g += text(x0 + 102, 236, f'best split {100 * acc1:.0f}% correct;', 'sm', 'middle') + text(x0 + 102, 252, f'PC2 alone: {100 * acc2:.0f}% correct', 'sm', 'middle')
        else:
            bx = [-6, 6, -4.2, 10.8]; M = Map(bx, x0 + 4, 30, 196, 182)
            g += cloud(M, P, 2.2)
            g += '<g class="p-blue">' + seg(M, -5 * v1, 5 * v1, 'ps', 2.2) + '</g>'
            u = Vo[:, 0]; g += '<g class="p-orange">' + seg(M, mo - 5.5 * u, mo + 5.5 * u, 'ps', 2.2, ';stroke-dasharray:6 4') + '</g>'
            g += f'<g class="p-orange"><circle class="pd" cx="{f(M.X(out_pt[0]))}" cy="{f(M.Y(out_pt[1]))}" r="5.5"/></g>' + halo(M.X(out_pt[0]) + 9, M.Y(out_pt[1]) + 4, 'outlier', 'sm')
            g += '<g class="p-blue">' + text(x0 + 102, 226, f'PC1 without it: {a0:.0f}°', 'sm pt', 'middle') + '</g><g class="p-orange">' + text(x0 + 102, 244, f'with it: {ao:.0f}°', 'sm pt', 'middle') + '</g>'
        g += '</g>'
    OUT['limits'] = svg((W, H), f'Three panels where PCA misleads. Curved data: points along a spiral with the dashed PC1 line; two highlighted points get the same score on PC1 but lie {arc:.1f} apart along the curve. Low variance matters: two flat classes, one above the other; PC1 runs along them and keeps {100 * lb[0] / lb.sum():.0f} percent of the variance, but its scores mix the classes, so the best split on PC1 is only {100 * acc1:.0f} percent correct, while PC2 alone gives {100 * acc2:.0f} percent. One outlier: adding a single far point to the forty-point cloud turns PC1 from {a0:.0f} degrees to {ao:.0f} degrees.', g)
def box_sym(X, m=.08):
    lo, hi = X.min(0), X.max(0); d = hi - lo
    return [lo[0] - m * d[0], hi[0] + m * d[0], lo[1] - m * d[1], hi[1] + m * d[1]]

for fn in (why, uses, variance, recipe, center, cov, opt, kth, toy, project, recon, svdfig, evr, limits): fn()
NUM['poll'] = dict(lam=[5, 3, 1.5, .5], cum=np.cumsum([.5, .3, .15, .05]).tolist(), err2=100 * 2.0)
OUT['_num'] = NUM
json.dump(OUT, open(os.path.join(HERE, 'fig56.json'), 'w'), indent=0, default=float)
for k, v in NUM.items(): print(k, json.dumps(v, default=float)[:300])
