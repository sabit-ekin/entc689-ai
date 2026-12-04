"""Section 4.9 figures (Chapter 1 layout). The pictures come from the Supervised Machine Learning deck, slides 124-140
(random forests and XGBoost), recreated with the section's own data:
  avg       variance of an average of n models against n, for four correlations (slides 129, 131)
  vote      five trees grown on bootstrap samples of the same points, each voting on one query, with the deck's three
            stage labels and a tile for the rest of the B trees (slides 125-128, 132)
  random    the two sources of randomness: rows drawn with replacement, a few columns at each split (slide 133)
  flow      the training procedure as a vertical flowchart, steps 1-3 in a loop, beside the two prediction rules (slides 130-131)
  biasvar   bias and variance of one deep tree, bagged trees and a random forest, measured over 30 training sets (slide 134)
  imp       Gini (impurity) and permutation importance of five features, both computed from one forest (slide 136)
  seq       bagging builds models side by side, boosting one after another, drawn as two symmetric halves (slide 138)
  rfchips   when to use a forest: the deck's checklist as five icon chips (slide 137)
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
VW, VH = 1160, 430
LX0 = 118                                            # the stage labels live left of this
PWv, PHv, GAP = 178, 111, 12                         # tree panels, 1.6x the old 112 x 70 in the same units
xs0 = LX0
TB = xs0 + 5 * (PWv + GAP) + 4                       # the "... tree B" tile
CX = xs0 + (5 * PWv + 4 * GAP) / 2                    # center of the five drawn trees
g = [f'<svg class="fig big xl c4-h22" viewBox="0 0 {VW} {VH}" role="img" aria-label="Three stages. Bootstrap sampling: sixty training points of two classes are resampled, once per tree. Growing the trees: a deep tree is grown on each bootstrap sample; its regions are shaded; five trees are drawn and a dashed tile stands for the rest, up to tree B. Aggregating: each tree classifies the same query point, circled in gold. Three of the five drawn trees say class A, two say class B, and their majority vote is class A.">']
TW, TH = 210, 126
g.append(panel(CX - TW / 2, 4, TW, TH, None, XV, yV, q, r=4.4))
g.append(text(CX, 150, 'training set: 60 points', 'sm', 'middle', ' style="font-size:13px"'))
def stage(y, n, a_, b_, col):
    return (f'<g class="{col}"><rect class="pf" x="2" y="{f(y - 26)}" width="{LX0 - 14}" height="52" rx="8" style="stroke-width:1.4"/>'
            + text(10, y - 4, f'{n} · {a_}', 'pt h', 'start', ' style="font-size:14px"') + text(10, y + 15, b_, 'pt', 'start', ' style="font-size:12.5px"') + '</g>')
YT = 182                                             # top of the tree panels
g.append(stage(158, 1, 'Bootstrap', 'resample rows', 'p-blue'))
grp = ['<g class="f">', stage(YT + PHv / 2, 2, 'Grow', 'a deep tree', 'p-green')]
for k in range(5):
    x0 = xs0 + k * (PWv + GAP)
    grp.append(f'<line x1="{f(CX)}" y1="158" x2="{f(x0 + PWv / 2)}" y2="{YT - 4}" style="stroke:var(--ink-2);stroke-width:1.2"/>')
    b = BV[k]; uq, ct = np.unique(b, return_counts=True)
    grp.append(panel(x0, YT, PWv, PHv, TV[k], XV[uq], yV[uq], q, mult=ct, r=3.6))
    grp.append(text(x0 + PWv / 2, YT + PHv + 18, f'tree {k + 1}', 'h', 'middle', ' style="font-size:14px"'))
grp.append(f'<line x1="{f(CX)}" y1="158" x2="{f(TB + 40)}" y2="{YT - 4}" style="stroke:var(--ink-2);stroke-width:1.2;stroke-dasharray:4 4"/>')
grp.append(f'<rect x="{TB}" y="{YT}" width="80" height="{PHv}" rx="6" style="fill:none;stroke:var(--ink-2);stroke-width:1.4;stroke-dasharray:5 4"/>')
grp.append(text(TB + 40, YT + PHv / 2 + 8, '…', 'h', 'middle', ' style="font-size:26px"'))
grp.append(text(TB + 40, YT + PHv + 18, '… tree B', 'h', 'middle', ' style="font-size:14px"'))
grp.append('</g>'); g += grp
YV, YM = YT + PHv + 46, VH - 26                      # vote boxes and the majority box
grp = ['<g class="f">', stage((YV + YM) / 2, 3, 'Aggregate', 'vote or average', 'p-gold')]
for k in range(5):
    x0 = xs0 + k * (PWv + GAP); v = qv[k]
    grp.append(box(x0 + PWv / 2, YV, 92, 28, CB if v else CA, 'class B' if v else 'class A', 14))
    grp.append(f'<line x1="{f(x0 + PWv / 2)}" y1="{YV + 14}" x2="{f(CX)}" y2="{YM - 18}" style="stroke:var(--ink-2);stroke-width:1.2"/>')
grp.append(f'<line x1="{f(TB + 40)}" y1="{YV + 14}" x2="{f(CX)}" y2="{YM - 18}" style="stroke:var(--ink-2);stroke-width:1.2;stroke-dasharray:4 4"/>')
grp.append(box(TB + 40, YV, 60, 28, 'p-slate', '…', 14))
grp.append(box(CX, YM, 380, 38, CA if qA > qB else CB, f'majority vote: {qA} A, {qB} B  →  class {"A" if qA > qB else "B"}', 16))
grp.append('</g>'); g += grp
LGX = VW - 120
g.append(mark(LGX, 16, 0, 5) + text(LGX + 11, 21, 'class A', 'sm', 'start', ' style="font-size:13px"') + mark(LGX, 38, 1, 5) + text(LGX + 11, 43, 'class B', 'sm', 'start', ' style="font-size:13px"'))
g.append(f'<g class="p-gold"><circle class="ps" cx="{LGX + 1}" cy="60" r="6" style="fill:none;stroke-width:2.4"/></g>' + text(LGX + 11, 65, 'query', 'sm', 'start', ' style="font-size:13px"'))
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

# =============== D. the training procedure (slide 130), steps 1-3 in a loop, the two prediction rules beside it ===============
def fo(x, y, w, h, html, fs, cls='fo ink', align='left'):
    return (f'<foreignObject x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}"><div xmlns="http://www.w3.org/1999/xhtml" class="{cls}" '
            f'style="font-size:{fs}px;text-align:{align};white-space:normal">{html}</div></foreignObject>')
def nbox(x, y, w, h, col, num, a_, b_):
    s = f'<g class="{col}"><rect class="pf" x="{f(x - w / 2)}" y="{f(y - h / 2)}" width="{f(w)}" height="{f(h)}" rx="9" style="stroke-width:1.8"/>'
    tx = x - w / 2 + 16
    if num:
        s += f'<circle class="pd" cx="{f(x - w / 2 + 26)}" cy="{f(y)}" r="15"/>' + text(x - w / 2 + 26, y + 6, str(num), 'h', 'middle', ' style="font-size:17px;fill:var(--surface)"')
        tx = x - w / 2 + 52
    s += text(tx, y - 4, a_, 'pt h', 'start', ' style="font-size:17px"') + text(tx, y + 16, b_, 'sm', 'start', ' style="font-size:13.5px"') + '</g>'
    return s
FX, FW, FH = 190, 320, 58
FY = [36, 124, 212, 300]
g = ['<svg class="fig big xl c4-h22" viewBox="0 0 1000 440" role="img" aria-label="Left, the random forest procedure as a flowchart: from the training data, step 1 draws a bootstrap sample, step 2 grows a tree on it choosing among m random features at every split, step 3 grows it deep without pruning and stores it as tree b. A loop repeats steps 1 to 3 for b = 1 to B. After B trees, predict by voting or averaging. Right, the two prediction rules: each tree outputs a class from 1 to K; classification takes the class with the most votes, regression averages the B predictions.">']
g.append(nbox(FX, FY[0], FW, FH, 'p-slate', None, 'training data', 'n rows, d features'))
STEPS = [('p-blue', 1, 'bootstrap sample', 'n rows, drawn with replacement'), ('p-green', 2, 'grow a tree', 'each split: best of m random features'),
         ('p-teal', 3, 'grow it deep, store tree b', 'no pruning')]
for k, (col, n_, a_, b_) in enumerate(STEPS):
    g.append(f'<g class="f">' + garrow(FX, FY[k] + FH / 2, FX, FY[k + 1] - FH / 2 - 1) + nbox(FX, FY[k + 1], FW, FH, col, n_, a_, b_) + '</g>')
XL = FX + FW / 2
g.append('<g class="f"><g class="p-purple">' + f'<path class="ps" d="M{XL},{FY[3]} H{XL + 34} V{FY[1]} H{XL + 9}" style="fill:none;stroke-width:2;stroke-dasharray:6 4"/>'
         + f'<path class="pd" d="M{XL + 1},{FY[1]} L{XL + 11},{FY[1] - 5.5} L{XL + 11},{FY[1] + 5.5} z"/>'
         + text(XL + 44, (FY[1] + FY[3]) / 2 - 6, 'repeat for', 'pt h', 'start', ' style="font-size:15px"')
         + text(XL + 44, (FY[1] + FY[3]) / 2 + 14, 'b = 1, …, B', 'pt h', 'start', ' style="font-size:15px"') + '</g></g>')
YP = 400
g.append('<g class="f">' + garrow(FX, FY[3] + FH / 2, FX, YP - 24, 'p-gold', 2) + '<g class="p-gold">' + text(FX + 10, (FY[3] + FH / 2 + YP - 24) / 2 + 5, 'after B trees', 'pt h', 'start', ' style="font-size:14px"') + '</g>'
         + box(FX, YP, FW, 44, 'p-gold', 'predict: vote or average', 17) + '</g>')
g.append(f'<line x1="476" y1="14" x2="476" y2="426" style="stroke:var(--line)"/>')
RX = 494
g.append('<g class="f">' + fo(RX, 14, 504, 40, r'Each tree outputs a class: \(\hat y^{(b)}(\mathbf{x}) \in \{1, \dots, K\}\)', 19, 'fo ink'))
g.append('<g class="p-gold">' + text(RX, 92, 'Classification: majority vote', 'pt h', 'start', ' style="font-size:17px"') + '</g>')
g.append(fo(RX, 102, 504, 96, r'\(\displaystyle \hat y_{\text{RF}}(\mathbf{x}) = \arg\max_{k}\ \sum_{b=1}^{\class{sym-B}{B}} \mathbf{1}\bigl\{\class{sym-yb}{\hat y^{(b)}}(\mathbf{x}) = k\bigr\}\)', 25, 'fo ink', 'center'))
g.append(fo(RX, 204, 504, 30, r'\(\mathbf{1}\{\cdot\}\) is 1 when tree \(b\) votes for class \(k\), else 0: the sum counts the votes.', 14, 'fo') + '</g>')
g.append('<g class="f"><g class="p-gold">' + text(RX, 284, 'Regression: average', 'pt h', 'start', ' style="font-size:17px"') + '</g>')
g.append(fo(RX, 294, 504, 96, r'\(\displaystyle \hat y_{\text{RF}}(\mathbf{x}) = \frac{1}{\class{sym-B}{B}} \sum_{b=1}^{B} \class{sym-yb}{\hat y^{(b)}}(\mathbf{x})\)', 25, 'fo ink', 'center'))
g.append(fo(RX, 396, 504, 30, r'Here each tree outputs a number, and the forest averages the \(B\) numbers.', 14, 'fo') + '</g>')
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
# One forest of 100 trees (m = 2 of 5 features per split) on the 400 training rows, and both scores from it:
# Gini (impurity) importance: while the trees grow, every split on feature j adds its weighted Gini decrease
#   n_t G_t - n_L G_L - n_R G_R  (G = 2p(1 - p), n = training rows reaching the node) to gini[j]; summed over all splits
#   in all trees and normalized to sum to 1. This is the grow(..., imp=) hook above.
# Permutation importance: shuffle column j of 2000 held-out rows (5 shuffles) and average the drop in the forest's accuracy.
gini = np.zeros(5); Ti, _ = forest(Xi, yi, 100, 2, np.random.default_rng(9), 'cls', 1, gini)
def facc(X):
    v = np.mean([predict(t, X) for t in Ti], 0); return float(np.mean((v >= 0.5) == yh))
base = facc(Xh); pimp = []
for j in range(5):
    d_ = []
    for rep in range(5):
        Xp = Xh.copy(); Xp[:, j] = np.random.default_rng(100 + 10 * j + rep).permutation(Xp[:, j]); d_.append(base - facc(Xp))
    pimp.append(float(np.mean(d_)))
impn = gini / gini.sum()
nums['imp'] = dict(base_acc=round(base, 3), gini_raw=[round(float(v), 2) for v in gini], gini=[round(float(v), 3) for v in impn], permutation=[round(v, 3) for v in pimp])
NAMES = ['x₁ (drives y)', 'x₂ (copy of x₁ + noise)', 'x₃ (drives y, weaker)', 'x₄ (pure noise, numbers)', 'x₅ (pure noise, 0 or 1)']
g = ['<svg class="fig big c4-h16" viewBox="0 0 760 262" role="img" aria-label="Gini (impurity) importance and permutation importance of five features in one random forest. The label depends on x1 and x3; x2 is a noisy copy of x1; x4 and x5 are noise. Gini importance splits credit between x1 and x2 and gives the numeric noise feature a clear share; permutation importance on held-out data gives both noise features almost nothing.">']
LX, W1, W2, GP = 236, 236, 236, 34
mx1 = max(impn); mx2 = max(pimp); X2 = LX + W1 + GP
g.append('<g class="p-teal">' + text(LX + W1 / 2, 20, 'Gini (impurity) importance', 'pt h', 'middle', ' style="font-size:16px"') + '</g>')
g.append('<g class="p-purple">' + text(X2 + W2 / 2, 20, 'permutation importance', 'pt h', 'middle', ' style="font-size:16px"') + '</g>')
g.append(text(LX + W1 / 2, 38, 'training data · share of the total Gini decrease', 'sm', 'middle', ' style="font-size:12.5px"'))
g.append(text(X2 + W2 / 2, 38, f'held-out data · drop in accuracy (from {base:.3f})', 'sm', 'middle', ' style="font-size:12.5px"'))
for k in range(5):
    y0 = 46 + k * 43; s_ = [(f'<g class="f">' if k else '<g>'), text(LX - 12, y0 + 22, NAMES[k], 'sm' if k > 2 else 'h', 'end', ' style="font-size:14px"')]
    w1 = impn[k] / mx1 * (W1 - 50); w2 = max(pimp[k], 0) / mx2 * (W2 - 56)
    s_.append(f'<g class="p-teal"><rect class="pf" x="{LX}" y="{y0 + 4}" width="{f(max(w1, 1.5))}" height="28" style="stroke-width:1.4"/>' + text(LX + max(w1, 1.5) + 6, y0 + 23, f'{impn[k]:.2f}', 'pt h', 'start', ' style="font-size:14px"') + '</g>')
    s_.append(f'<g class="p-purple"><rect class="pf" x="{X2}" y="{y0 + 4}" width="{f(max(w2, 1.5))}" height="28" style="stroke-width:1.4"/>' + text(X2 + max(w2, 1.5) + 6, y0 + 23, f'{pimp[k]:.3f}', 'pt h', 'start', ' style="font-size:14px"') + '</g>')
    s_.append('</g>'); g.append(''.join(s_))
g.append('</svg>'); out['imp'] = ''.join(g)

# =============== G. parallel vs sequential (slide 138): two symmetric halves ===============
g = ['<svg class="fig big c4-h16" viewBox="0 0 760 278" role="img" aria-label="Left, bagging and random forests, in parallel, lowering variance: the data is resampled three times, three deep trees are trained side by side, and they vote or are averaged. Right, boosting, in sequence, lowering bias (and variance with shrinkage and subsampling): small tree 1 is trained on the data, its errors are what small tree 2 must fit, whose errors small tree 3 must fit; the result is a weighted sum of the trees.">']
g.append(f'<line x1="380" y1="8" x2="380" y2="272" style="stroke:var(--line)"/>')
L = ['<g>', text(190, 20, 'Bagging and random forests', 'h', 'middle', ' style="font-size:16px"'),
     '<g class="p-green">' + text(190, 40, 'parallel · variance ↓', 'pt h', 'middle', ' style="font-size:14px"') + '</g>',
     box(190, 76, 130, 30, 'p-slate', 'training data', 14)]
XSL = (75, 190, 305)
for k, x in enumerate(XSL):
    L.append(f'<line x1="190" y1="91" x2="{x}" y2="118" style="stroke:var(--ink-2);stroke-width:1.2"/>')
    L.append(box(x, 132, 90, 28, 'p-blue', f'sample {k + 1}', 13))
    L.append(garrow(x, 146, x, 165, 'p-slate'))
    L.append(box(x, 184, 90, 34, 'p-green', f'deep tree {k + 1}', 13))
    L.append(f'<line x1="{x}" y1="201" x2="190" y2="236" style="stroke:var(--ink-2);stroke-width:1.2"/>')
L.append(box(190, 254, 210, 36, 'p-gold', 'vote or average', 15)); L.append('</g>'); g += L
R = ['<g class="f">', text(570, 20, 'Boosting', 'h', 'middle', ' style="font-size:16px"'),
     '<g class="p-orange">' + text(570, 40, 'sequential · bias ↓', 'pt h', 'middle', ' style="font-size:14px"')
     + text(570, 56, '(variance ↓ with shrinkage and subsampling)', 'pt', 'middle', ' style="font-size:12px"') + '</g>',
     box(570, 86, 130, 30, 'p-slate', 'training data', 14)]
XSR = (455, 570, 685)
for k, x in enumerate(XSR):
    R.append(f'<line x1="570" y1="101" x2="{x}" y2="166" style="stroke:var(--ink-2);stroke-width:1.2"/>')
    R.append(box(x, 184, 84, 34, 'p-orange', f'small tree {k + 1}', 13))
    R.append(f'<line x1="{x}" y1="201" x2="570" y2="236" style="stroke:var(--ink-2);stroke-width:1.2"/>')
for k in range(2):
    x1_, x2_ = XSR[k] + 42, XSR[k + 1] - 42
    R.append(f'<g class="p-rose">{arrow(x1_ + 1, 184, x2_ - 1, 184, "ps", 2.2, 8)}' + text((x1_ + x2_) / 2, 160, 'errors', 'pt h', 'middle', f' style="font-size:12.5px;{HALO}"') + '</g>')
R.append(box(570, 254, 230, 36, 'p-gold', 'weighted sum of the trees', 15)); R.append('</g>'); g += R
g.append('</svg>'); out['seq'] = ''.join(g)

# =============== W. when to use a forest: the deck's checklist as five icon chips (slide 137) ===============
from units import IC
CHK = [('p-blue', 'table', 'tabular data'), ('p-purple', 'wave', 'nonlinear patterns'), ('p-green', 'target', 'a strong baseline'),
       ('p-teal', 'bars', 'feature importance'), ('p-orange', 'gear', 'little feature engineering')]
cw = [len(t) * 8.1 + 54 for _, _, t in CHK]; WW = sum(cw) + 10 * (len(CHK) - 1)
g = [f'<svg class="fig c4-h9" viewBox="0 0 {f(WW + 4)} 46" role="img" aria-label="Use a random forest for: tabular data, nonlinear patterns, a strong baseline, feature importance, little feature engineering.">']
x = 2
for (col, icn, t_), w in zip(CHK, cw):
    g.append(f'<g class="{col}"><rect class="pf" x="{f(x)}" y="4" width="{f(w)}" height="38" rx="19" style="stroke-width:1.6"/>'
             f'<svg x="{f(x + 12)}" y="11" width="24" height="24" viewBox="0 0 24 24" style="fill:none;stroke:var(--pc);stroke-width:1.9;stroke-linecap:round;stroke-linejoin:round">{IC[icn]}</svg>'
             + text(x + 42, 29, t_, 'pt h', 'start', ' style="font-size:15px"') + '</g>')
    x += w + 10
g.append('</svg>'); out['rfchips'] = ''.join(g)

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
