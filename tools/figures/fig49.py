"""Section 4.9 figures (Chapter 1 layout). The pictures come from the Supervised Machine Learning deck, slides 124-140
(random forests and XGBoost), recreated with the section's own data:
  avg       variance of an average of n models against n, for four correlations (slides 129, 131)
  vote      five trees grown on bootstrap samples of the same points, each voting on one query (slides 125-128, 132)
  random    the two sources of randomness: rows drawn with replacement, a few columns at each split (slide 133)
  flow      the training procedure as a flowchart with a loop (slide 130)
  biasvar   bias and variance of one deep tree, bagged trees and a random forest, measured over 30 training sets (slide 134)
  imp       impurity and permutation importance of five features, two of them copies and two pure noise (slide 136)
  seq       bagging builds models side by side, boosting one after another (slide 138)
  boost     the four-point boosting example, stage 0, 1 and 2 (the section's own example)
Every number is computed here, with a small decision tree written in NumPy.
    cd tools/figures && uv run --no-project --python 3.12 --with numpy==1.26.4 python fig49.py
Writes fig49.json and prints the numbers quoted in the section text."""
import json, math
import numpy as np
from svgkit import f, arrow, text
out, nums = {}, {}
CA, CB = 'p-rose', 'p-blue'                 # class A (rose star) and class B (blue triangle), as in the 4.7 and 4.8 widgets
HALO = 'paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round'
r2, r3 = (lambda v: f'{v:.2f}'), (lambda v: f'{v:.3f}')

# ---------------------------------------------------------------- a small CART in NumPy
def grow(X, y, kind='cls', m=None, rng=None, min_leaf=1, max_depth=99, imp=None):
    """kind 'cls' (y in {0, 1}, Gini) or 'reg' (squared error). m features tried at each split (None = all).
    imp, if given, collects the impurity removed by each feature (the Gini or squared-error importance)."""
    n_, d = X.shape; m = d if m is None else m; nodes = []
    def cost(ys):
        if kind == 'reg': return float(((ys - ys.mean()) ** 2).sum())
        p = ys.mean(); return float(len(ys) * 2 * p * (1 - p))
    def make(idx, depth):
        ys = y[idx]; nid = len(nodes); nodes.append({'val': float(ys.mean()), 'n': len(idx)})
        if depth >= max_depth or len(idx) < 2 * min_leaf or cost(ys) <= 1e-12: return nid
        feats = rng.choice(d, m, replace=False) if m < d else range(d)
        best = None
        for j in feats:
            o = idx[np.argsort(X[idx, j], kind='stable')]; xs, yo = X[o, j], y[o]
            n = len(o); nl = np.arange(1, n); nr = n - nl
            sl = np.cumsum(yo)[:-1]; sr = yo.sum() - sl
            if kind == 'reg':
                q = np.cumsum(yo ** 2)[:-1]; c = (q - sl ** 2 / nl) + ((yo ** 2).sum() - q - sr ** 2 / nr)
            else:
                pl, pr = sl / nl, sr / nr; c = nl * 2 * pl * (1 - pl) + nr * 2 * pr * (1 - pr)
            ok = (xs[1:] > xs[:-1]) & (nl >= min_leaf) & (nr >= min_leaf)
            if not ok.any(): continue
            c = np.where(ok, c, np.inf); k = int(np.argmin(c))
            if best is None or c[k] < best[0] - 1e-12: best = (float(c[k]), int(j), float((xs[k] + xs[k + 1]) / 2), o[:k + 1], o[k + 1:])
        if best is None: return nid
        g = cost(ys) - best[0]
        if g <= 1e-12: return nid
        if imp is not None: imp[best[1]] += g
        nodes[nid].update(j=best[1], t=best[2])
        nodes[nid]['L'] = make(best[3], depth + 1); nodes[nid]['R'] = make(best[4], depth + 1)
        return nid
    make(np.arange(n_), 0)
    return nodes
def predict(nodes, X):
    outp = np.empty(len(X)); st = [(0, np.arange(len(X)))]
    while st:
        k, idx = st.pop(); nd = nodes[k]
        if 'j' not in nd: outp[idx] = nd['val']; continue
        go = X[idx, nd['j']] < nd['t']; st += [(nd['L'], idx[go]), (nd['R'], idx[~go])]
    return outp
def leaves(nodes, box):
    res, st = [], [(0, box)]
    while st:
        k, (x0, x1, y0, y1) = st.pop(); nd = nodes[k]
        if 'j' not in nd: res.append(((x0, x1, y0, y1), nd['val'])); continue
        t = nd['t']
        if nd['j'] == 0: st += [(nd['L'], (x0, min(t, x1), y0, y1)), (nd['R'], (max(t, x0), x1, y0, y1))]
        else: st += [(nd['L'], (x0, x1, y0, min(t, y1))), (nd['R'], (x0, x1, max(t, y0), y1))]
    return [(b, v) for b, v in res if b[1] > b[0] and b[3] > b[2]]
def forest(X, y, B, m, rng, kind='cls', min_leaf=1, imp=None):
    trees, bags = [], []
    for _ in range(B):
        b = rng.integers(0, len(X), len(X)); bags.append(b)
        trees.append(grow(X[b], y[b], kind, m, rng, min_leaf, imp=imp))
    return trees, bags

# ---------------------------------------------------------------- drawing helpers
def path(pts): return ''.join(('L' if i else 'M') + f'{f(a)},{f(b)}' for i, (a, b) in enumerate(pts))
def star(x, y, r):
    p = [(x + (r if i % 2 == 0 else r * 0.45) * math.cos(-math.pi / 2 + i * math.pi / 5), y + (r if i % 2 == 0 else r * 0.45) * math.sin(-math.pi / 2 + i * math.pi / 5)) for i in range(10)]
    return f'<path class="pd" d="{path(p)}z" style="stroke:var(--surface);stroke-width:.8"/>'
def tri(x, y, r): return f'<path class="pd" d="{path([(x, y - r), (x + r * 0.9, y + r * 0.62), (x - r * 0.9, y + r * 0.62)])}z" style="stroke:var(--surface);stroke-width:.8"/>'
def mark(x, y, c, r=4.2): return f'<g class="{CB if c else CA}">{tri(x, y, r) if c else star(x, y, r * 1.15)}</g>'
def box(x, y, w, h, col, label, fs=13, bold=True, sub=None, rx=8):
    s = (f'<g class="{col}"><rect class="pf" x="{f(x - w / 2)}" y="{f(y - h / 2)}" width="{f(w)}" height="{f(h)}" rx="{rx}" style="stroke-width:1.6"/>')
    if sub:
        s += f'<text class="pt{" h" if bold else ""}" x="{f(x)}" y="{f(y - 2)}" text-anchor="middle" style="font-size:{fs}px">{label}</text>'
        s += f'<text class="sm" x="{f(x)}" y="{f(y + 13)}" text-anchor="middle">{sub}</text></g>'
    else:
        s += f'<text class="pt{" h" if bold else ""}" x="{f(x)}" y="{f(y + fs * 0.36)}" text-anchor="middle" style="font-size:{fs}px">{label}</text></g>'
    return s
def garrow(x1, y1, x2, y2, col='p-slate', w=1.6): return f'<g class="{col}">{arrow(x1, y1, x2, y2, "ps", w, 8)}</g>'

# =============== A. variance of an average (slides 129, 131) ===============
NS = np.arange(1, 51)
RH = [(0.0, 'p-blue'), (0.1, 'p-teal'), (0.3, 'p-gold'), (0.6, 'p-rose')]
def vavg(n, rho): return rho + (1 - rho) / n
X0, Y0, PW, PH = 70, 250, 420, 210
def px(n): return X0 + (n - 1) / 49 * PW
def py(v): return Y0 - v * PH
g = ['<svg class="fig big c4-h15" viewBox="0 0 640 290" role="img" aria-label="Variance of the average of n models, each with variance 1, against n from 1 to 50, for correlations 0, 0.1, 0.3 and 0.6. Every curve starts at 1 and falls toward the correlation, which it never goes below.">']
for v in (0, 0.25, 0.5, 0.75, 1):
    g.append(f'<line x1="{X0}" y1="{f(py(v))}" x2="{X0 + PW}" y2="{f(py(v))}" style="stroke:var(--line);stroke-width:1"/>')
    g.append(text(X0 - 8, py(v) + 4, f'{v:g}', 'sm', 'end'))
for n in (1, 10, 20, 30, 40, 50): g.append(text(px(n), Y0 + 18, str(n), 'sm', 'middle'))
g.append(f'<line class="axis" x1="{X0}" y1="{Y0}" x2="{X0 + PW}" y2="{Y0}"/><line class="axis" x1="{X0}" y1="{Y0}" x2="{X0}" y2="{Y0 - PH - 6}"/>')
g.append(text(X0 + PW / 2, Y0 + 36, 'number of models averaged, n', 'sm', 'middle'))
g.append(f'<text class="sm" transform="translate({X0 - 44},{Y0 - PH / 2}) rotate(-90)" text-anchor="middle">variance of the average</text>')
for k, (rho, col) in enumerate(RH):
    pts = [(px(n), py(vavg(n, rho))) for n in NS]
    grp = [f'<g class="{col}">']
    if rho > 0: grp.append(f'<line class="ps" x1="{X0}" y1="{f(py(rho))}" x2="{X0 + PW}" y2="{f(py(rho))}" style="stroke-dasharray:4 4;stroke-width:1.2;opacity:.8"/>')
    grp.append(f'<path class="ps" d="{path(pts)}" style="fill:none;stroke-width:2.6"/>')
    v50 = vavg(50, rho)
    grp.append(f'<circle class="pd" cx="{f(px(50))}" cy="{f(py(v50))}" r="4"/>')
    grp.append(text(X0 + PW + 10, py(v50) + 4 + {0.0: 7, 0.1: -5}.get(rho, 0), f'ρ = {rho:g}: {v50:.3f}', 'pt h', 'start', ' style="font-size:13px"'))
    grp.append('</g>')
    g.append((f'<g class="f">' if k else '<g>') + ''.join(grp) + '</g>')
g.append(text(X0 + PW + 10, 28, 'after 50 models', 'sm', 'start'))
g.append('</svg>'); out['avg'] = ''.join(g)
nums['avg'] = {str(r): round(vavg(50, r), 4) for r, _ in RH}

# =============== B. five trees vote on one query (slides 125-128, 132) ===============
def moons(n, noise, rng):
    t = rng.uniform(0, np.pi, n); c = (np.arange(n) % 2).astype(int)
    x = np.where(c == 0, np.cos(t), 1 - np.cos(t)); yy = np.where(c == 0, np.sin(t), 0.5 - np.sin(t))
    return np.c_[x, yy] + rng.normal(0, noise, (n, 2)), c
DOM = (-1.4, 2.4, -0.9, 1.4)
rng = np.random.default_rng(7)
XV, yV = moons(60, 0.3, rng)
TV, BV = forest(XV, yV, 5, 1, np.random.default_rng(11))
# the query: a point on a grid where the five trees split 3 : 2 and the three agree with the true moon
gx, gy = np.meshgrid(np.linspace(-0.6, 1.6, 45), np.linspace(-0.3, 0.8, 23)); G2 = np.c_[gx.ravel(), gy.ravel()]
VV = np.array([predict(t, G2) for t in TV])                       # 5 x points, each 0 or 1
nB = VV.sum(0)
cand = np.where((nB == 2))[0]
q = G2[cand[np.argmin(np.hypot(G2[cand, 0] - 0.5, G2[cand, 1] - 0.25))]]
qv = [int(predict(t, q[None])[0]) for t in TV]; qA = qv.count(0); qB = qv.count(1)
def pmap(x0, y0, w, h):
    sx = w / (DOM[1] - DOM[0]); sy = h / (DOM[3] - DOM[2])
    return (lambda u: x0 + (u - DOM[0]) * sx), (lambda v: y0 + h - (v - DOM[2]) * sy)
def panel(x0, y0, w, h, nodes, pts, cls, qpt, mult=None, r=3.4):
    X_, Y_ = pmap(x0, y0, w, h); s = [f'<rect x="{f(x0)}" y="{f(y0)}" width="{f(w)}" height="{f(h)}" rx="4" style="fill:var(--surface);stroke:var(--line)"/>']
    if nodes is not None:
        for (a, b, c, d), v in leaves(nodes, DOM):
            s.append(f'<g class="{CB if v >= 0.5 else CA}"><rect class="pf" x="{f(X_(a))}" y="{f(Y_(d))}" width="{f(X_(b) - X_(a))}" height="{f(Y_(c) - Y_(d))}" style="stroke:none;opacity:.75"/></g>')
    for i, (p_, c_) in enumerate(zip(pts, cls)):
        rr = r * (1 + 0.28 * (mult[i] - 1)) if mult is not None else r
        s.append(mark(X_(p_[0]), Y_(p_[1]), c_, rr))
    if qpt is not None:
        s.append(f'<g class="p-gold"><circle cx="{f(X_(qpt[0]))}" cy="{f(Y_(qpt[1]))}" r="6.5" style="fill:none;stroke:var(--surface);stroke-width:4.5"/><circle class="ps" cx="{f(X_(qpt[0]))}" cy="{f(Y_(qpt[1]))}" r="6.5" style="fill:none;stroke-width:2.6"/></g>')
    return ''.join(s)
g = ['<svg class="fig big xl c4-h22" viewBox="0 0 640 330" role="img" aria-label="Sixty training points of two classes are resampled five times. A deep tree is grown on each bootstrap sample; its regions are shaded. Each tree classifies the same query point, circled in gold. Three trees say class A, two say class B, and the majority vote says class A.">']
g.append(panel(250, 4, 140, 84, None, XV, yV, q))
g.append(text(320, 102, 'training set: 60 points', 'sm', 'middle'))
PWv, PHv, GAP = 112, 70, 12
xs0 = (640 - 5 * PWv - 4 * GAP) / 2
grp = ['<g class="f">']
for k in range(5):
    x0 = xs0 + k * (PWv + GAP)
    grp.append(f'<line x1="320" y1="108" x2="{f(x0 + PWv / 2)}" y2="132" style="stroke:var(--ink-2);stroke-width:1.2"/>')
    b = BV[k]; uq, ct = np.unique(b, return_counts=True)
    grp.append(panel(x0, 136, PWv, PHv, TV[k], XV[uq], yV[uq], q, mult=ct, r=2.6))
    grp.append(text(x0 + PWv / 2, 222, f'tree {k + 1}', 'sm', 'middle'))
grp.append('</g>'); g += grp
grp = ['<g class="f">']
for k in range(5):
    x0 = xs0 + k * (PWv + GAP); v = qv[k]
    grp.append(box(x0 + PWv / 2, 246, 70, 24, CB if v else CA, 'class B' if v else 'class A', 13))
    grp.append(f'<line x1="{f(x0 + PWv / 2)}" y1="258" x2="320" y2="290" style="stroke:var(--ink-2);stroke-width:1.2"/>')
grp.append(box(320, 306, 260, 34, CA if qA > qB else CB, f'majority vote: {qA} A, {qB} B  →  class {"A" if qA > qB else "B"}', 14))
grp.append('</g>'); g += grp
g.append(mark(560, 14, 0) + text(568, 18, 'class A', 'sm', 'start') + mark(560, 32, 1) + text(568, 36, 'class B', 'sm', 'start'))
g.append(f'<g class="p-gold"><circle class="ps" cx="561" cy="52" r="5" style="fill:none;stroke-width:2.2"/></g>' + text(568, 56, 'query', 'sm', 'start'))
g.append('</svg>'); out['vote'] = ''.join(g)
uniq = [int(len(np.unique(b))) for b in BV]
nums['vote'] = dict(query=[round(float(v), 3) for v in q], votes=qv, unique=uniq, leaves=[sum('j' not in nd for nd in t) for t in TV])

# =============== C. two sources of randomness (slide 133) ===============
rng = np.random.default_rng(2)
NR, NC = 10, 6
draw = rng.integers(0, NR, NR); cnt = np.bincount(draw, minlength=NR)
SPL = [np.sort(rng.choice(NC, 2, replace=False)) for _ in range(3)]
g = ['<svg class="fig big c4-h16" viewBox="0 0 640 300" role="img" aria-label="Left: a table of ten rows and six features. The bootstrap draws ten rows with replacement; rows drawn twice are marked, rows never drawn are faded and become out-of-bag. Right: three splits of one tree, each allowed to look at only two of the six features, chosen at random.">']
CW, RH_ = 30, 21
def table(x0, y0, rowstyle=None, colhi=None, title=None):
    s = []
    for j in range(NC):
        hi = colhi is not None and j in colhi
        s.append(f'<g class="{"p-green" if hi else "p-slate"}">' + text(x0 + j * CW + CW / 2, y0 - 6, f'x<tspan dy="3" style="font-size:9px">{j + 1}</tspan>', 'pt h' if hi else 'sm', 'middle', ' style="font-size:12px"') + '</g>')
    for i in range(NR):
        st = rowstyle(i) if rowstyle else ''
        for j in range(NC):
            hi = colhi is not None and j in colhi
            cls = 'p-green' if hi else ('p-blue' if st == 'in' else 'p-slate')
            op = '.25' if st == 'out' else ('1' if (hi or st == 'in') else '.55')
            s.append(f'<g class="{cls}"><rect class="pf" x="{f(x0 + j * CW + 1)}" y="{f(y0 + i * RH_ + 1)}" width="{CW - 2}" height="{RH_ - 2}" rx="2" style="stroke-width:.8;opacity:{op}"/></g>')
    return ''.join(s)
def rs(i): return 'in' if cnt[i] else 'out'
g.append(text(140, 20, '1. Rows: a bootstrap sample', 'h', 'middle', ' style="font-size:14px"'))
g.append(table(50, 44, rs))
for i in range(NR):
    yy = 44 + i * RH_ + RH_ / 2 + 4
    g.append(text(44, yy, f'{i + 1}', 'sm', 'end'))
    if cnt[i] > 1: g.append(f'<g class="p-blue">' + text(236, yy, f'×{cnt[i]}', 'pt h', 'start', ' style="font-size:12px"') + '</g>')
    elif cnt[i] == 0: g.append(text(236, yy, 'out-of-bag', 'sm', 'start'))
g.append(text(140, 278, f'{int((cnt > 0).sum())} of {NR} rows drawn, {int((cnt == 0).sum())} left out', 'sm', 'middle'))
g.append(f'<line x1="330" y1="14" x2="330" y2="286" style="stroke:var(--line)"/>')
g.append(text(485, 20, '2. Columns: m features at each split', 'h', 'middle', ' style="font-size:14px"'))
grp = []
for k, cols in enumerate(SPL):
    y0 = 52 + k * 78
    s = [f'<g class="f">']
    s.append(box(392, y0 + 22, 84, 40, 'p-slate', f'split {k + 1}', 13, sub='of one tree'))
    for j in range(NC):
        hi = j in cols
        s.append(f'<g class="{"p-green" if hi else "p-slate"}"><rect class="pf" x="{f(448 + j * 30)}" y="{f(y0 + 8)}" width="26" height="28" rx="3" style="stroke-width:{1.6 if hi else .8};opacity:{1 if hi else .35}"/>'
                 + text(448 + j * 30 + 13, y0 + 27, f'x<tspan dy="3" style="font-size:9px">{j + 1}</tspan>', 'pt h' if hi else 'sm', 'middle', ' style="font-size:12px"') + '</g>')
    s.append('</g>'); grp.append(''.join(s))
g += grp
g.append(text(485, 278, 'm = 2 of d = 6 features, a new draw at every split', 'sm', 'middle'))
g.append('</svg>'); out['random'] = ''.join(g)
nums['random'] = dict(draw=(draw + 1).tolist(), drawn=int((cnt > 0).sum()), splits=[(c + 1).tolist() for c in SPL])

# =============== D. the training procedure (slide 130) ===============
g = ['<svg class="fig big" viewBox="0 0 640 170" role="img" aria-label="The random forest procedure: from the training data draw a bootstrap sample, grow a deep tree on it choosing among m random features at every split, store the tree, and repeat B times. To predict, every tree votes (classification) or the predictions are averaged (regression).">']
steps = [('p-slate', 'training data', 'n rows, d features'), ('p-blue', 'bootstrap sample', 'n rows, with replacement'),
         ('p-green', 'grow a deep tree', 'm random features per split'), ('p-teal', 'store tree b', 'no pruning')]
XS = [70, 222, 384, 536]
for k, ((col, a, b), x) in enumerate(zip(steps, XS)):
    g.append((f'<g class="f">' if k else '<g>') + box(x, 50, 136 if k != 2 else 156, 50, col, a, 14, sub=b) + (garrow(XS[k - 1] + (68 if k != 3 else 78), 50, x - (78 if k == 2 else 68) - 2, 50) if k else '') + '</g>')
g.append('<g class="f"><g class="p-purple">' + '<path class="ps" d="M536,75 V104 H222 V82" style="fill:none;stroke-width:1.8;stroke-dasharray:5 4"/>'
         + '<path class="pd" d="M222,77 L217,86 L227,86 z"/>' + text(379, 99, 'repeat for b = 1, …, B', 'pt h', 'middle', f' style="font-size:13px;{HALO}"') + '</g></g>')
g.append('<g class="f">' + box(320, 142, 380, 36, 'p-gold', 'predict: every tree votes (classes) or the trees are averaged (numbers)', 13) + garrow(536, 75, 470, 122, 'p-gold') + '</g>')
g.append('</svg>'); out['flow'] = ''.join(g)

# =============== E. bias and variance: tree, bagging, forest (slide 134) ===============
def ftrue(X): return 3 * np.sin(np.pi * X[:, 0]) + 2.5 * X[:, 1] ** 2 + 1.5 * X[:, 2] + X[:, 3] * X[:, 4]
D_, NTR, SIG, REPS, BT = 6, 200, 1.0, 30, 30
rng = np.random.default_rng(2024)
def feats(n):
    Z = rng.uniform(-1, 1, (n, D_)); Z[:, 5] = 0.8 * Z[:, 0] + 0.2 * rng.uniform(-1, 1, n); return Z   # x6 nearly copies x1
XT = feats(300); fT = ftrue(XT)
P = {'tree': [], 'bag': [], 'rf': []}
for rep in range(REPS):
    Xr = feats(NTR); yr = ftrue(Xr) + rng.normal(0, SIG, NTR)
    r_ = np.random.default_rng(1000 + rep)
    P['tree'].append(predict(grow(Xr, yr, 'reg', None, r_, min_leaf=2), XT))
    P['bag'].append(np.mean([predict(t, XT) for t in forest(Xr, yr, BT, None, r_, 'reg', 2)[0]], 0))
    P['rf'].append(np.mean([predict(t, XT) for t in forest(Xr, yr, BT, 2, r_, 'reg', 2)[0]], 0))
BV_ = {}
for k, v in P.items():
    v = np.array(v); BV_[k] = (float(((v.mean(0) - fT) ** 2).mean()), float(v.var(0).mean()))
nums['biasvar'] = {k: dict(bias2=round(a, 3), var=round(b, 3), total=round(a + b + SIG ** 2, 3)) for k, (a, b) in BV_.items()}
LAB = {'tree': 'one deep tree', 'bag': f'bagged trees (B = {BT})', 'rf': f'random forest (B = {BT}, m = 2)'}
vmax = max(a + b for a, b in BV_.values())
g = ['<svg class="fig big c4-h16" viewBox="0 0 640 250" role="img" aria-label="Squared bias and variance of three models, averaged over 30 training sets. Bias is about the same for all three; variance is largest for one tree, smaller for bagged trees and smallest for the random forest.">']
SX0, SW = 230, 330
def sx(v): return SX0 + v / vmax * SW
for k, key in enumerate(['tree', 'bag', 'rf']):
    a, b = BV_[key]; y0 = 28 + k * 62
    s = [(f'<g class="f">' if k else '<g>'), text(SX0 - 12, y0 + 22, LAB[key], 'h', 'end', ' style="font-size:14px"')]
    s.append(f'<g class="p-slate"><rect class="pf" x="{SX0}" y="{y0}" width="{f(sx(a) - SX0)}" height="34" style="stroke-width:1.2"/></g>')
    s.append(f'<g class="p-orange"><rect class="pf" x="{f(sx(a))}" y="{y0}" width="{f(sx(a + b) - sx(a))}" height="34" style="stroke-width:1.2"/></g>')
    s.append(text(sx(a) / 2 + SX0 / 2, y0 + 22, f'{a:.2f}', 'sm', 'middle'))
    s.append('<g class="p-orange">' + text((sx(a) + sx(a + b)) / 2, y0 + 22, f'{b:.2f}', 'pt h', 'middle', ' style="font-size:13px"') + '</g>')
    s.append('</g>'); g.append(''.join(s))
g.append(f'<g class="p-slate"><rect class="pf" x="{SX0}" y="216" width="14" height="14" style="stroke-width:1"/></g>' + text(SX0 + 20, 228, 'squared bias', 'sm', 'start'))
g.append(f'<g class="p-orange"><rect class="pf" x="{SX0 + 130}" y="216" width="14" height="14" style="stroke-width:1"/></g>' + text(SX0 + 150, 228, 'variance', 'sm', 'start'))
g.append('</svg>'); out['biasvar'] = ''.join(g)

# =============== F. feature importance (slide 136) ===============
rng = np.random.default_rng(5)
def impdata(n):
    x1 = rng.normal(0, 1, n); x2 = x1 + rng.normal(0, 0.3, n); x3 = rng.normal(0, 1, n)
    x4 = rng.normal(0, 1, n); x5 = rng.integers(0, 2, n).astype(float)
    Xi = np.c_[x1, x2, x3, x4, x5]; yi = ((x1 + 0.6 * x3 + rng.normal(0, 0.6, n)) > 0).astype(float)
    return Xi, yi
Xi, yi = impdata(400); Xh, yh = impdata(2000)
impv = np.zeros(5); Ti, _ = forest(Xi, yi, 100, 2, np.random.default_rng(9), 'cls', 1, impv)
def facc(X):
    v = np.mean([predict(t, X) for t in Ti], 0); return float(np.mean((v >= 0.5) == yh))
base = facc(Xh); pimp = []
for j in range(5):
    d_ = []
    for rep in range(5):
        Xp = Xh.copy(); Xp[:, j] = np.random.default_rng(100 + 10 * j + rep).permutation(Xp[:, j]); d_.append(base - facc(Xp))
    pimp.append(float(np.mean(d_)))
impn = impv / impv.sum()
nums['imp'] = dict(base_acc=round(base, 3), impurity=[round(float(v), 3) for v in impn], permutation=[round(v, 3) for v in pimp])
NAMES = ['x₁ (drives y)', 'x₂ (copy of x₁ + noise)', 'x₃ (drives y, weaker)', 'x₄ (pure noise, numbers)', 'x₅ (pure noise, 0 or 1)']
g = ['<svg class="fig big c4-h16" viewBox="0 0 640 260" role="img" aria-label="Impurity importance and permutation importance of five features in a random forest. The label depends on x1 and x3; x2 is a noisy copy of x1; x4 and x5 are noise. Impurity importance splits credit between x1 and x2 and gives the numeric noise feature a clear share; permutation importance on held-out data gives both noise features almost nothing.">']
LX, W1, W2 = 200, 190, 190
mx1 = max(impn); mx2 = max(pimp)
g.append(text(LX + W1 / 2, 18, 'impurity importance (training)', 'h', 'middle', ' style="font-size:13px"'))
g.append(text(LX + W1 + 30 + W2 / 2, 18, 'permutation importance (held-out)', 'h', 'middle', ' style="font-size:13px"'))
for k in range(5):
    y0 = 34 + k * 42; s = [(f'<g class="f">' if k else '<g>'), text(LX - 10, y0 + 18, NAMES[k], 'sm' if k > 2 else 'h', 'end', ' style="font-size:13px"')]
    w1 = impn[k] / mx1 * (W1 - 46); w2 = max(pimp[k], 0) / mx2 * (W2 - 46)
    s.append(f'<g class="p-teal"><rect class="pf" x="{LX}" y="{y0 + 4}" width="{f(max(w1, 1))}" height="22" style="stroke-width:1.2"/>' + text(LX + w1 + 6, y0 + 20, f'{impn[k]:.2f}', 'pt', 'start', ' style="font-size:12px"') + '</g>')
    x2_ = LX + W1 + 30
    s.append(f'<g class="p-purple"><rect class="pf" x="{x2_}" y="{y0 + 4}" width="{f(max(w2, 1))}" height="22" style="stroke-width:1.2"/>' + text(x2_ + w2 + 6, y0 + 20, f'{pimp[k]:.3f}', 'pt', 'start', ' style="font-size:12px"') + '</g>')
    s.append('</g>'); g.append(''.join(s))
g.append(text(LX + W1 + 30 + W2 / 2, 250, f'accuracy drop (from {base:.3f})', 'sm', 'middle'))
g.append(text(LX + W1 / 2, 250, 'share of the Gini decrease', 'sm', 'middle'))
g.append('</svg>'); out['imp'] = ''.join(g)

# =============== G. parallel vs sequential (slide 138) ===============
g = ['<svg class="fig big" viewBox="0 0 640 270" role="img" aria-label="Left, bagging: the data is resampled three times, three deep trees are trained side by side, and they vote. Right, boosting: a small tree is trained, its errors define what the next small tree must fit, and so on; the trees are added up.">']
g.append(text(160, 18, 'Bagging and random forests: in parallel', 'h', 'middle', ' style="font-size:14px"'))
g.append(text(480, 18, 'Boosting: one after another', 'h', 'middle', ' style="font-size:14px"'))
g.append(f'<line x1="320" y1="8" x2="320" y2="262" style="stroke:var(--line)"/>')
L = ['<g>', box(160, 48, 120, 30, 'p-slate', 'training data', 13)]
for k, x in enumerate((70, 160, 250)):
    L.append(f'<line x1="160" y1="63" x2="{x}" y2="92" style="stroke:var(--ink-2);stroke-width:1.2"/>')
    L.append(box(x, 106, 76, 28, 'p-blue', f'sample {k + 1}', 12))
    L.append(garrow(x, 120, x, 140, 'p-slate'))
    L.append(box(x, 160, 76, 34, 'p-green', f'deep tree {k + 1}', 12))
    L.append(f'<line x1="{x}" y1="177" x2="160" y2="210" style="stroke:var(--ink-2);stroke-width:1.2"/>')
L.append(box(160, 226, 150, 32, 'p-gold', 'vote or average', 13)); L.append('</g>'); g += L
R = ['<g class="f">', box(400, 48, 120, 30, 'p-slate', 'training data', 13)]
YS = [100, 160, 220]
for k, y in enumerate(YS):
    R.append(box(400, y, 96, 32, 'p-orange', f'small tree {k + 1}', 12))
    if k: R.append(garrow(400, YS[k - 1] + 16, 400, y - 17, 'p-orange'))
    else: R.append(garrow(400, 63, 400, y - 17, 'p-slate'))
    R.append(f'<line x1="448" y1="{y}" x2="520" y2="{y}" style="stroke:var(--ink-2);stroke-width:1.2;stroke-dasharray:3 3"/>')
for k, y in enumerate(YS[:2]):
    R.append(text(408, y + 38, 'its errors →', 'sm', 'start', f' style="{HALO}"'))
R.append(box(580, 160, 92, 150, 'p-gold', '', 13))
R.append(text(580, 150, 'add them', 'h', 'middle', ' style="font-size:13px"'))
R.append(text(580, 168, 'up, each', 'h', 'middle', ' style="font-size:13px"'))
R.append(text(580, 186, 'scaled by ν', 'h', 'middle', ' style="font-size:13px"'))
R.append('</g>'); g += R
g.append('</svg>'); out['seq'] = ''.join(g)

# =============== H. the four-point boosting example ===============
xb = np.array([1., 2, 3, 4]); yb = np.array([1., 3, 8, 10]); nu = 0.5
def stump(x, r):
    best = None
    for t in (x[:-1] + x[1:]) / 2:
        l, rr = r[x < t], r[x >= t]; s = ((l - l.mean()) ** 2).sum() + ((rr - rr.mean()) ** 2).sum()
        if best is None or s < best[0]: best = (s, t, l.mean(), rr.mean())
    return best[1:]
Fs = [np.full(4, yb.mean())]; Hs = []
for _ in range(2):
    t, a, b = stump(xb, yb - Fs[-1]); h = np.where(xb < t, a, b); Hs.append((t, a, b)); Fs.append(Fs[-1] + nu * h)
mse = [float(np.mean((yb - F_) ** 2)) for F_ in Fs]
nums['boost'] = dict(F=[F_.tolist() for F_ in Fs], stumps=Hs, mse=mse)
g = ['<svg class="fig big c4-h16" viewBox="0 0 640 250" role="img" aria-label="Four points and the boosted model after stage 0, 1 and 2. At stage 0 the model is the mean, 5.5, and the residual arrows are long. Each stage adds half of a stump fitted to the residuals; the arrows shrink and the mean squared error falls from 13.25 to 4.06 to 1.77.">']
for k, F_ in enumerate(Fs):
    x0 = 20 + k * 210; W_, H_ = 190, 170
    X_ = lambda u: x0 + 20 + (u - 1) / 3 * (W_ - 40); Y_ = lambda v: 24 + H_ - v / 11 * H_
    s = [(f'<g class="f">' if k else '<g>'), f'<rect x="{x0}" y="16" width="{W_}" height="{H_ + 16}" rx="6" style="fill:none;stroke:var(--line)"/>']
    s.append(text(x0 + W_ / 2, 12, ['stage 0: the mean', 'stage 1: + 0.5 × stump', 'stage 2: + 0.5 × stump'][k], 'h', 'middle', ' style="font-size:13px"'))
    for xi, yi_, Fi in zip(xb, yb, F_):
        if abs(yi_ - Fi) > 0.05: s.append(f'<g class="p-rose">{arrow(X_(xi), Y_(Fi), X_(xi), Y_(yi_) + (5 if yi_ > Fi else -5), "ps", 1.8, 7)}</g>')
    segs = [(0.6, 2.5), (2.5, 4.4)] if k else [(0.6, 4.4)]
    for (u0, u1) in segs:
        v = F_[0] if u1 <= 2.5 else F_[-1]
        s.append(f'<g class="p-blue"><line class="ps" x1="{f(X_(u0))}" y1="{f(Y_(v))}" x2="{f(X_(u1))}" y2="{f(Y_(v))}" style="stroke-width:3"/></g>')
        s.append('<g class="p-blue">' + text((X_(u0) + X_(u1)) / 2, Y_(v) + (16 if u1 <= 2.5 and k else -8), f'{v:g}', 'pt h', 'middle', f' style="font-size:12px;{HALO}"') + '</g>')
    if k: s.append(f'<line x1="{f(X_(2.5))}" y1="26" x2="{f(X_(2.5))}" y2="{24 + H_}" style="stroke:var(--ink-2);stroke-dasharray:3 3"/>')
    for xi, yi_ in zip(xb, yb): s.append(f'<circle cx="{f(X_(xi))}" cy="{f(Y_(yi_))}" r="5" style="fill:var(--ink);stroke:var(--surface);stroke-width:1.2"/>')
    s.append(text(x0 + W_ / 2, 226, f'MSE {mse[k]:.2f}', 'h', 'middle', ' style="font-size:14px"'))
    s.append('</g>'); g.append(''.join(s))
g.append(f'<circle cx="230" cy="243" r="4.5" style="fill:var(--ink)"/>' + text(238, 247, 'data', 'sm', 'start'))
g.append(f'<g class="p-blue"><line class="ps" x1="284" y1="243" x2="304" y2="243" style="stroke-width:3"/></g>' + text(310, 247, 'model F', 'sm', 'start'))
g.append(f'<g class="p-rose"><line class="ps" x1="376" y1="243" x2="396" y2="243" style="stroke-width:2"/></g>' + text(402, 247, 'residual y − F', 'sm', 'start'))
g.append('</svg>'); out['boost'] = ''.join(g)

# numbers quoted in the prose (layout49 fills @@key@@ with them)
bv = nums['biasvar']
out.update(
    v50_0=r3(vavg(50, 0)), v50_1=r3(vavg(50, 0.1)), v50_3=r3(vavg(50, 0.3)), v50_6=r3(vavg(50, 0.6)),
    vqA=str(qA), vqB=str(qB), vu=', '.join(map(str, uniq)), vleaves=', '.join(map(str, nums['vote']['leaves'])),
    rdrawn=str(nums['random']['drawn']), rout=str(NR - nums['random']['drawn']),
    bt_b=r2(bv['tree']['bias2']), bt_v=r2(bv['tree']['var']), bb_b=r2(bv['bag']['bias2']), bb_v=r2(bv['bag']['var']), br_b=r2(bv['rf']['bias2']), br_v=r2(bv['rf']['var']),
    bv_reps=str(REPS), bv_n=str(NTR), bv_B=str(BT),
    i_base=r3(base), i1=r2(impn[0]), i2=r2(impn[1]), i3=r2(impn[2]), i4=r2(impn[3]), i5=r2(impn[4]),
    p1=r3(pimp[0]), p2=r3(pimp[1]), p3=r3(pimp[2]), p4=r3(pimp[3]), p5=r3(pimp[4]),
    m0=r2(mse[0]), m1=r2(mse[1]), m2=r2(mse[2]))
json.dump(out, open('fig49.json', 'w'))
print(json.dumps(nums, indent=1, default=str))
