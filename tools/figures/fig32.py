"""Section 3.2 figures: supervised learning flow, the house-price fit, regression and classification,
the three unsupervised tasks, customer segments, the 1-D k-means example, dimensionality reduction,
two anomaly rules on the sensor readings, self-supervised labels, the reinforcement-learning loop,
the "which kind?" flowchart and a hybrid system. Every number is computed here.
Each label goes through Fig.t(), which estimates its box and asserts that labels do not overlap each
other or registered marks and stay 6 px inside the viewBox.
    cd tools/figures && uv run --no-project --python 3.12 --with numpy==1.26.4 python fig32.py"""
import json, re, html
import numpy as np
from svgkit import f, arrow, tex
out, nums = {}, {}
import subprocess, os as _os
_ICONS = json.loads(subprocess.check_output(['node', '-e', "global.window={};require(process.argv[1]);const o={};for(const g of window.COURSE_ICONS.groups)for(const i of g[2])o[i[0]]=i[2];console.log(JSON.stringify(o))", _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../../site/js/icons-data.js')]))

CW = {'h': (8.5, 15), 'sm': (6.0, 11), '': (7.2, 13)}
def vlen(s):
    s = re.sub(r'<[^>]+>', '', s); s = re.sub(r'\\class\{[^}]*\}', '', s)
    s = re.sub(r'\\\((.*?)\\\)', lambda m: 'x' * max(1, len(re.sub(r'\\[a-zA-Z]+|\\class\{[^}]*\}|[{}^_ ]', '', m.group(1)))), s)
    return len(html.unescape(s))

class Fig:
    def __init__(self, W, H):
        self.W, self.H, self.boxes, self.obs = W, H, [], []
    def _box(self, x, y, s, cls, anchor):
        k = 'h' if 'h' in cls.split() else 'sm' if 'sm' in cls.split() else ''
        cw, fs = CW[k]; w = vlen(s) * cw
        x0 = {'start': x, 'middle': x - w / 2, 'end': x - w}[anchor]
        return (x0, y - 0.8 * fs, x0 + w, y + 0.25 * fs)
    def _check(self, b, s):
        W, H = self.W, self.H
        assert b[0] >= 6 and b[2] <= W - 6 and b[1] >= 4 and b[3] <= H - 4, f'label {s!r} leaves the viewBox: {b}'
        for c, t in self.boxes:
            if b[0] < c[2] - 1 and c[0] < b[2] - 1 and b[1] < c[3] - 1 and c[1] < b[3] - 1:
                raise AssertionError(f'labels collide: {s!r} {b} and {t!r} {c}')
        for c in self.obs:
            if b[0] < c[2] and c[0] < b[2] and b[1] < c[3] and c[1] < b[3]:
                raise AssertionError(f'label {s!r} {b} covers a mark {c}')
        self.boxes.append((b, s))
    def t(self, x, y, s, cls='', anchor='start', extra=''):
        self._check(self._box(x, y, s, cls, anchor), s)
        c = f' class="{cls}"' if cls else ''
        a = f' text-anchor="{anchor}"' if anchor != 'start' else ''
        return f'<text{c} x="{f(x)}" y="{f(y)}"{a}{extra}>{s}</text>'
    def m(self, x, y, s, cls='', anchor='start'):
        """MathJax label (tex from svgkit), checked like a text label."""
        self._check(self._box(x, y, s, cls, anchor), s)
        return tex(x, y, s, cls, anchor)
    def mark(self, x, y, r=4):
        self.obs.append((x - r, y - r, x + r, y + r))
def G(cls, *inner): return f'<g class="{cls}">' + ''.join(inner) + '</g>'
def rect(x, y, w, h, cls='pf', rx=9, style=''):
    st = f' style="{style}"' if style else ''
    return f'<rect class="{cls}" x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="{rx}"{st}/>'
def dot(F, x, y, r=4.5, cls='pd', style=''):
    F.mark(x, y, r)
    st = f' style="{style}"' if style else ''
    return f'<circle class="{cls}" cx="{f(x)}" cy="{f(y)}" r="{r}"{st}/>'
def line(x1, y1, x2, y2, cls='ps', style=''):
    st = f' style="{style}"' if style else ''
    return f'<line class="{cls}" x1="{f(x1)}" y1="{f(y1)}" x2="{f(x2)}" y2="{f(y2)}"{st}/>'
def axis(x1, y1, x2, y2): return f'<line class="axis" x1="{f(x1)}" y1="{f(y1)}" x2="{f(x2)}" y2="{f(y2)}"/>'
WHITE = 'fill:var(--surface);font:700 15px var(--ui)'
def svg(W, H, aria, cls='fig big'): return f'<svg class="{cls}" viewBox="0 0 {W} {H}" role="img" aria-label="{aria}">'

# ================================================================ the house data (section's worked example)
hx = np.array([1000, 1400, 1600, 2000, 2400.]); hy = np.array([200, 265, 300, 370, 430.])
slope, icpt = np.polyfit(hx, hy, 1); pred = slope * 1800 + icpt
assert round(slope, 5) == 0.16592 and round(icpt, 2) == 34.25 and round(pred, 1) == 332.9, (slope, icpt, pred)
nums.update(slope=slope, icpt=icpt, pred=pred)

# ---------------- A. supervised learning: training, then use ----------------
F = Fig(640, 176)
g = [svg(640, 176, f'Supervised learning in two steps. Training: five labeled examples, house sizes with their prices, go into a learning algorithm, which produces a model, the line y hat = 0.166 x + 34.2. Use: a new input, 1,800 square feet, goes into the model, which predicts about {pred:.0f} thousand dollars.', 'fig')]
g.append(G('p-blue', rect(6, 8, 176, 160), F.t(94, 30, 'labeled examples', 'pt h', 'middle'), F.t(94, 48, 'size (sq ft) → price ($1,000)', 'sm', 'middle')))
for i, (a, b) in enumerate(zip(hx, hy)):
    g.append(F.t(94, 70 + i * 20, f'{int(a):,} → {int(b)}', '', 'middle'))
g.append(G('p-slate', rect(222, 44, 124, 52), F.t(284, 66, 'learning', 'pt h', 'middle'), F.t(284, 83, 'fits the best line', 'sm', 'middle')))
g.append(G('p-slate', arrow(182, 70, 220, 70, 'ps', 1.8)))
g.append(G('p-blue', rect(386, 44, 124, 52, 'pd'), f'<text x="448" y="66" text-anchor="middle" style="{WHITE}">model</text>'))
F._check((386, 54, 510, 90), 'model box')
g.append('<text x="448" y="84" text-anchor="middle" style="fill:var(--surface);font:500 11px var(--ui)">ŷ = 0.166 x + 34.2</text>')
g.append(G('p-slate', arrow(346, 70, 384, 70, 'ps', 1.8)))
g.append(G('p-teal', rect(222, 118, 124, 50), F.t(284, 139, 'new input', 'pt h', 'middle'), F.t(284, 156, 'x = 1,800 sq ft', 'sm', 'middle')))
g.append(G('p-slate', arrow(346, 143, 430, 99, 'ps', 1.8)))
g.append(G('p-teal', rect(550, 44, 84, 52), F.t(592, 66, 'predict', 'pt h', 'middle'), F.t(592, 83, f'ŷ ≈ {pred:.0f}', 'sm', 'middle')))
g.append(G('p-slate', arrow(510, 70, 548, 70, 'ps', 1.8)))
g.append(G('p-blue', F.t(366, 30, 'training', 'pt h', 'middle')))
g.append(G('p-teal', F.t(396, 150, 'use', 'pt h')))
g.append('</svg>'); out['supflow'] = ''.join(g)

# ---------------- B. the house-price fit ----------------
F = Fig(640, 264)
ox, oy, X0, X1, Y0, Y1 = 66, 222, 800, 2600, 150, 470
sx = (600 - ox) / (X1 - X0); sy = (oy - 16) / (Y1 - Y0)
PX = lambda v: ox + (v - X0) * sx; PY = lambda v: oy - (v - Y0) * sy
g = [svg(640, 264, f'Scatter plot of the five house sales, price against size, with the least-squares line y hat = 0.166 x + 34.2 through them. At 1,800 square feet, a size not in the data, the line gives about {pred:.0f} thousand dollars.')]
g.append(axis(ox, oy, 606, oy) + axis(ox, oy, ox, 12))
for v in range(1000, 2601, 400): g.append(line(PX(v), oy, PX(v), oy + 5, 'axis') + F.t(PX(v), oy + 18, f'{v:,}', 'sm', 'middle'))
for v in range(200, 451, 50): g.append(line(ox - 5, PY(v), ox, PY(v), 'axis') + F.t(ox - 8, PY(v) + 4, str(v), 'sm', 'end'))
g.append(F.t((ox + 600) / 2, 256, 'size x (square feet)', '', 'middle'))
g.append(F.t(ox + 8, 22, 'price y (thousand dollars)', 'sm'))
xa, xb = 850, 2550
g.append(G('p-blue', line(PX(xa), PY(slope * xa + icpt), PX(xb), PY(slope * xb + icpt), 'ps', 'stroke-width:2.6')))
g.append(G('p-blue', *[dot(F, PX(a), PY(b), 6) for a, b in zip(hx, hy)]))
g.append(G('p-blue', F.t(PX(2150), PY(slope * 2150 + icpt) + 34, 'ŷ = 0.166 x + 34.2', 'pt h')))
g.append(G('p-blue', F.t(PX(2150), PY(slope * 2150 + icpt) + 52, 'the least-squares line', 'sm')))
px_, py_ = PX(1800), PY(pred)
F.mark(px_, py_, 8)
g.append('<g class="f">' + G('p-maroon', line(px_, oy, px_, py_, 'ps', 'stroke-dasharray:6 5;stroke-width:1.8'), line(ox, py_, px_, py_, 'ps', 'stroke-dasharray:6 5;stroke-width:1.8'),
                             f'<circle class="pd" cx="{f(px_)}" cy="{f(py_)}" r="8"/>',
                             F.t(px_ - 14, py_ - 30, 'new house: 1,800 sq ft', 'pt h', 'end'), F.t(px_ - 14, py_ - 12, f'predicted price ≈ {pred:.0f} thousand', 'pt', 'end')) + '</g>')
g.append('</svg>'); out['house'] = ''.join(g)

# ---------------- C. regression and classification ----------------
rng = np.random.default_rng(32)
rx = np.sort(rng.uniform(0.6, 9.4, 12)); ry = 1.2 + 0.75 * rx + rng.normal(0, 0.55, 12)
rb, ra = np.polyfit(rx, ry, 1)
A = rng.normal([2.8, 6.6], 0.85, (9, 2)); B = rng.normal([6.8, 2.9], 0.85, (9, 2))
mA, mB = A.mean(0), B.mean(0); wv = mB - mA; c0 = (mA + mB) / 2          # nearest-centroid boundary: w.(p - c0) = 0
side = lambda P: (P - c0) @ wv
assert (side(A) < 0).all() and (side(B) > 0).all(), 'classes must be separated by the boundary'
nums.update(reg_slope=rb, reg_icpt=ra)
F = Fig(640, 262)
g = [svg(640, 262, 'Two panels. Left, regression: twelve points whose output rises with the input, and the fitted line through them; the answer to how much. Right, classification: two groups of points in the plane of two inputs, purple circles upper left and orange squares lower right, separated by a straight dashed boundary; the answer to which class.')]
def panel(x0, w):
    return (lambda v: x0 + 10 + v / 10 * (w - 20)), (lambda v: 236 - v / 10 * 196)
PXr, PYr = panel(36, 260)
g.append(axis(36, 236, 300, 236) + axis(36, 236, 36, 34))
g.append(G('p-blue', F.t(36, 20, 'Regression: how much?', 'pt h')))
g.append(G('p-blue', line(PXr(0.3), PYr(ra + rb * 0.3), PXr(9.8), PYr(ra + rb * 9.8), 'ps', 'stroke-width:2.6'), *[dot(F, PXr(a), PYr(b), 5) for a, b in zip(rx, ry)]))
g.append(F.t(296, 252, 'input x', 'sm', 'end') + F.t(42, 46, 'output y, a number', 'sm'))
g.append('<g class="f">')
PXc, PYc = panel(370, 260)
g.append(axis(370, 236, 634, 236) + axis(370, 236, 370, 34))
g.append(G('p-purple', F.t(370, 20, 'Classification: which class?', 'pt h')))
# boundary line clipped to the panel box [0,10]^2
d = np.array([-wv[1], wv[0]]); ts = []
for k in range(2):
    for b in (0.0, 10.0):
        if abs(d[k]) > 1e-9:
            tt = (b - c0[k]) / d[k]; q = c0 + tt * d
            if -1e-9 <= q[1 - k] <= 10 + 1e-9: ts.append(tt)
p1, p2 = c0 + min(ts) * d, c0 + max(ts) * d
g.append(G('p-slate', line(PXc(p1[0]), PYc(p1[1]), PXc(p2[0]), PYc(p2[1]), 'ps', 'stroke-dasharray:8 6;stroke-width:2.4')))
g.append(G('p-purple', *[dot(F, PXc(a), PYc(b), 5.5) for a, b in A]))
sq = []
for a, b in B:
    F.mark(PXc(a), PYc(b), 5.5); sq.append(f'<rect class="pf" x="{f(PXc(a) - 5)}" y="{f(PYc(b) - 5)}" width="10" height="10" style="stroke-width:2.2"/>')
g.append(G('p-orange', *sq))
# label the boundary near its upper end, on the empty side
top = p1 if p1[1] > p2[1] else p2
for u_ in np.linspace(0, 1, 40):
    q_ = p1 + u_ * (p2 - p1); F.mark(PXc(q_[0]), PYc(q_[1]), 2)
bot = p2 if top is p1 else p1; q_ = bot + 0.7 * (top - bot)
g.append(G('p-slate', F.t(PXc(q_[0]) + 14, PYc(q_[1]) + 18, 'boundary', 'pt h')))
g.append(G('p-purple', F.t(PXc(mA[0]), PYc(A[:, 1].max()) - 14, 'class A', 'pt', 'middle')))
g.append(G('p-orange', F.t(PXc(mB[0]), PYc(B[:, 1].min()) + 22, 'class B', 'pt', 'middle')))
g.append(F.t(630, 252, 'input x₁', 'sm', 'end') + F.t(376, 46, 'input x₂', 'sm'))
g.append('</g></svg>'); out['regclass'] = ''.join(g)

# ================================================================ unsupervised data
def kmeans(P, init, iters=50):
    C = P[init].copy()
    for _ in range(iters):
        lab = np.argmin(((P[:, None, :] - C[None]) ** 2).sum(-1), 1)
        C2 = np.array([P[lab == j].mean(0) for j in range(len(C))])
        if np.allclose(C2, C): break
        C = C2
    return lab, C

# ---------------- D. three unsupervised tasks, three small panels ----------------
r3 = np.random.default_rng(7)
blobs = np.vstack([r3.normal(m, 0.55, (14, 2)) for m in ([2.5, 7.2], [7.4, 7.0], [5.0, 2.6])])
lab3, C3 = kmeans(blobs, [0, 14, 28])
tline = np.sort(r3.uniform(-3.6, 3.6, 18)); dirv = np.array([np.cos(0.62), np.sin(0.62)])
dpts = np.array([5, 5]) + tline[:, None] * dirv + r3.normal(0, 0.28, (18, 1)) * np.array([-dirv[1], dirv[0]])
mu_d = dpts.mean(0); U_, S_, Vt = np.linalg.svd(dpts - mu_d); pc = Vt[0]
keep = S_[0] ** 2 / (S_ ** 2).sum(); nums['dimred3_keep'] = keep
norm = r3.normal([5, 5], [1.0, 0.8], (40, 2)); odd = np.array([[1.4, 8.6], [8.9, 1.5], [8.6, 8.8]])
allp = np.vstack([norm, odd]); dist = np.sqrt((((allp - norm.mean(0)) / norm.std(0)) ** 2).sum(1))
flag = dist > 3.5
assert flag[-3:].all() and not flag[:-3].any(), 'the three odd points, and only they, are flagged'
METHODS = [['k-means', 'DBSCAN', 'hierarchical clustering'], ['PCA', 't-SNE', 'autoencoders'], ['autoencoders', 'clustering', 'k-NN', 'one-class SVM']]
F = Fig(640, 312)
g = [svg(640, 312, 'Three panels. Clustering: 42 unlabeled points fall into three groups, colored by the group k-means assigns; typical methods k-means, DBSCAN, hierarchical clustering. Dimensionality reduction: 18 points lie close to a slanted line; each is projected onto it, so one number describes it; typical methods PCA, t-SNE, autoencoders. Anomaly detection: 40 points form one cloud and three lie far outside it, ringed; typical methods autoencoders, clustering, k-NN, one-class SVM.', 'fig big xl')]
cols = ['p-teal', 'p-purple', 'p-orange']
for k, (ttl, sub) in enumerate([('Clustering', 'find groups'), ('Dimensionality reduction', 'one number instead of two'), ('Anomaly detection', 'points that do not fit')]):
    x0 = 6 + k * 211
    g.append(G('p-teal', rect(x0, 4, 204, 304, 'pf', 10, 'fill-opacity:.35;stroke-width:1.2'), F.t(x0 + 102, 26, ttl, 'pt h', 'middle')))
    g.append(F.t(x0 + 102, 43, sub, 'sm', 'middle'))
    g.append(G('p-slate', line(x0 + 14, 220, x0 + 190, 220, 'ps', 'stroke-width:1;opacity:.5'), F.t(x0 + 102, 236, 'typical methods', 'pt sm', 'middle')))
    for i, mth in enumerate(METHODS[k]): g.append(F.t(x0 + 102, 254 + i * 15, mth, '', 'middle'))
Pk = lambda k: ((lambda v: 6 + k * 211 + 16 + v / 10 * 172), (lambda v: 208 - v / 10 * 150))
px, py = Pk(0)
for j in range(3): g.append(G(cols[j], *[dot(F, px(a), py(b), 4.5) for (a, b), l in zip(blobs, lab3) if l == j]))
g.append(G('p-slate', *[f'<path class="pd" d="M{f(px(a))},{f(py(b) - 7)} l6,10 h-12 z"/>' for a, b in C3]))
px, py = Pk(1)
ends = [mu_d + s * pc for s in (-4.6, 4.6)]
g.append(G('p-slate', line(px(ends[0][0]), py(ends[0][1]), px(ends[1][0]), py(ends[1][1]), 'ps', 'stroke-dasharray:6 5;stroke-width:1.8')))
proj = mu_d + ((dpts - mu_d) @ pc)[:, None] * pc
g.append(G('p-teal', *[line(px(a[0]), py(a[1]), px(b[0]), py(b[1]), 'ps', 'stroke-width:1.2') for a, b in zip(dpts, proj)], *[dot(F, px(a), py(b), 4) for a, b in dpts]))
px, py = Pk(2)
g.append(G('p-teal', *[dot(F, px(a), py(b), 4) for (a, b), fl in zip(allp, flag) if not fl]))
g.append(G('p-rose', *[dot(F, px(a), py(b), 4.5) + f'<circle class="ps" cx="{f(px(a))}" cy="{f(py(b))}" r="10" style="fill:none;stroke-width:2"/>' for (a, b), fl in zip(allp, flag) if fl]))
g.append('</svg>'); out['unsup3'] = ''.join(g)

# ---------------- E. customer segments: k-means on two features ----------------
r4 = np.random.default_rng(3)
grp = [([9.0, 22], [1.1, 5]), ([4.6, 55], [1.0, 7]), ([1.7, 96], [0.5, 9])]
cust = np.vstack([np.column_stack([r4.normal(m[0], s[0], 30), r4.normal(m[1], s[1], 30)]) for m, s in grp])
cust[:, 0] = np.clip(cust[:, 0], 0.3, None); truth = np.repeat([0, 1, 2], 30)
Z = (cust - cust.mean(0)) / cust.std(0)
init = [int(np.argmin(Z[:, 0] + Z[:, 1] * 0)), int(np.argmax(Z[:, 0])), int(np.argmax(Z[:, 1]))]
labS, _ = kmeans(Z, init)
cent = np.array([cust[labS == j].mean(0) for j in range(3)]); cnt = np.bincount(labS, minlength=3)
pur = sum(np.bincount(truth[labS == j]).max() for j in range(3)) / len(truth)
nums.update(seg_centers=cent.tolist(), seg_counts=cnt.tolist(), seg_purity=pur)
order = np.argsort(-cent[:, 0])                     # most visits first
names = {order[0]: 'many small visits', order[1]: 'some mid-size visits', order[2]: 'few big visits'}
segcol = {order[0]: 'p-teal', order[1]: 'p-purple', order[2]: 'p-orange'}
F = Fig(640, 272)
ox, oy = 56, 228; PXs = lambda v: ox + v / 12 * 360; PYs = lambda v: oy - v / 120 * 200
g = [svg(640, 272, f'Scatter plot of 90 customers, visits per month against average spend per visit. Nobody labeled them; k-means finds three groups: ' + '; '.join(f'{names[j]}, {cnt[j]} customers, about {cent[j,0]:.1f} visits and {cent[j,1]:.0f} dollars per visit' for j in order) + '.')]
g.append(axis(ox, oy, ox + 366, oy) + axis(ox, oy, ox, 18))
for v in range(0, 13, 2): g.append(line(PXs(v), oy, PXs(v), oy + 5, 'axis') + F.t(PXs(v), oy + 18, str(v), 'sm', 'middle'))
for v in range(0, 121, 40): g.append(line(ox - 5, PYs(v), ox, PYs(v), 'axis') + F.t(ox - 8, PYs(v) + 4, str(v), 'sm', 'end'))
g.append(F.t(ox + 180, 264, 'visits per month', '', 'middle'))
g.append(F.t(ox + 8, 14, 'average spend per visit (dollars)', 'sm'))
for j in order:
    g.append(G(segcol[j], *[dot(F, PXs(a), PYs(b), 4.2, 'pd', 'opacity:.8') for (a, b), l in zip(cust, labS) if l == j]))
    g.append(G(segcol[j], f'<circle class="ps" cx="{f(PXs(cent[j,0]))}" cy="{f(PYs(cent[j,1]))}" r="11" style="fill:none;stroke-width:2.6"/>'))
ys = sorted([(PYs(cent[j, 1]), j) for j in order]); prev = -99
for y, j in ys:
    y = max(y, prev + 46); prev = y
    g.append(G(segcol[j], f'<circle class="pd" cx="436" cy="{f(y - 4)}" r="6"/>', F.t(446, y, names[j], 'pt h'),
               F.t(446, y + 17, f'{cnt[j]} customers · {cent[j,0]:.1f} visits · ${cent[j,1]:.0f}', 'sm')))
g.append('</svg>'); out['segments'] = ''.join(g)

# ---------------- F. the 1-D k-means example, step by step (notes) ----------------
spend = np.array([12, 15, 18, 60, 66, 72.]); C = np.array([12, 72.]); rows = [('start: two guesses for the centers', None, C.copy())]
labs = np.argmin(abs(spend[:, None] - C[None]), 1); rows.append(('assign each customer to the nearer center', labs.copy(), C.copy()))
C = np.array([spend[labs == j].mean() for j in range(2)]); rows.append(('move each center to the average of its group', labs.copy(), C.copy()))
assert C.tolist() == [15, 66] and (np.argmin(abs(spend[:, None] - C[None]), 1) == labs).all()
F = Fig(640, 222)
g = [svg(640, 222, 'Three number lines of monthly spending from 0 to 80 dollars. First: six customers and two guessed centers at 12 and 72. Second: each customer joins the nearer center, giving groups 12, 15, 18 and 60, 66, 72. Third: each center moves to its group average, 15 and 66. Assigning again changes nothing.', 'fig')]
X = lambda v: 40 + v / 80 * 560
for k, (ttl, lb, Cc) in enumerate(rows):
    y = 52 + k * 70
    g.append(F.t(10, y - 30, f'{k + 1}. {ttl}', 'h'))
    g.append(axis(40, y, 600, y))
    for v in range(0, 81, 20): g.append(line(X(v), y - 3, X(v), y + 3, 'axis'))
    if k == 2:
        for v in range(0, 81, 20): g.append(F.t(X(v), y + 18, f'{v}' + (' dollars' if v == 80 else ''), 'sm', 'middle' if v < 80 else 'end'))
    for i, v in enumerate(spend):
        col = 'p-slate' if lb is None else ('p-teal', 'p-purple')[lb[i]]
        g.append(G(col, dot(F, X(v), y, 5.5)))
    for j, c in enumerate(Cc):
        col = 'p-slate' if lb is None else ('p-teal', 'p-purple')[j]
        g.append(G(col, f'<path class="pd" d="M{f(X(c))},{f(y - 9)} l-7,-12 h14 z"/>', F.t(X(c) + 12, y - 12, f'{c:g}', 'pt h')))
g.append('</svg>'); out['kmeans1d'] = ''.join(g)

# ---------------- G. dimensionality reduction ----------------
r5 = np.random.default_rng(12)
t12 = np.sort(r5.uniform(-1, 1, 12)); base = np.array([0.5, 0.5]); dv = np.array([0.88, 0.48]); dv /= np.linalg.norm(dv)
P12 = base + t12[:, None] * dv * 0.45 + r5.normal(0, 0.022, (12, 1)) * np.array([-dv[1], dv[0]])
m12 = P12.mean(0); _, S12, V12 = np.linalg.svd(P12 - m12); u = V12[0] if V12[0][0] > 0 else -V12[0]
keep12 = S12[0] ** 2 / (S12 ** 2).sum(); nums['dimred_keep'] = keep12
sc = (P12 - m12) @ u
F = Fig(640, 236)
PXd = lambda v: 40 + v * 250; PYd = lambda v: 216 - v * 180
g = [svg(640, 236, f'Left: twelve points in the plane of two sensors, close to a slanted dashed line, the direction in which they spread most. Each point drops to the line. Right: the same twelve points described by one number each, their position along the line. That one number keeps {keep12*100:.0f} percent of the spread.')]
g.append(axis(40, 216, 296, 216) + axis(40, 216, 40, 30))
g.append(F.t(292, 229, 'sensor 1', 'sm', 'end') + F.t(46, 40, 'sensor 2', 'sm'))
g.append(F.t(168, 18, 'two numbers per point', 'h', 'middle'))
e1, e2 = m12 - 0.5 * u, m12 + 0.5 * u
g.append(G('p-slate', line(PXd(e1[0]), PYd(e1[1]), PXd(e2[0]), PYd(e2[1]), 'ps', 'stroke-dasharray:7 5;stroke-width:2')))
pr12 = m12 + sc[:, None] * u
g.append(G('p-teal', *[line(PXd(a[0]), PYd(a[1]), PXd(b[0]), PYd(b[1]), 'ps', 'stroke-width:1.4') for a, b in zip(P12, pr12)], *[dot(F, PXd(a), PYd(b), 5) for a, b in P12]))
g.append('<g class="f">')
g.append(G('p-slate', arrow(310, 128, 350, 128, 'ps', 2)))
g.append(G('p-slate', line(366, 128, 626, 128, 'ps', 'stroke-dasharray:7 5;stroke-width:2')))
lo, hi = sc.min(), sc.max(); PXl = lambda v: 380 + (v - lo) / (hi - lo) * 232
g.append(G('p-teal', *[dot(F, PXl(v), 128, 5) for v in sc]))
g.append(F.t(496, 18, 'one number per point', 'h', 'middle'))
g.append(G('p-slate', F.t(496, 160, 'position along the dashed line', 'pt', 'middle')))
g.append(G('p-teal', F.t(496, 96, f'keeps {keep12*100:.0f}% of the spread', 'pt h', 'middle')))
g.append('</g></svg>'); out['dimred'] = ''.join(g)

# ---------------- H. anomalies: z-score band and box-plot fences on the sensor readings ----------------
rd = np.array([20.1, 19.8, 20.3, 20.0, 19.9, 20.2, 20.1, 19.6]); new = [20.4, 21.2]
mu, sd = rd.mean(), rd.std()                      # population standard deviation, as in the worked example
q1, med, q3 = np.percentile(rd, [25, 50, 75]); iqr = q3 - q1; lof, hif = q1 - 1.5 * iqr, q3 + 1.5 * iqr
zs = [(v - mu) / sd for v in new]
assert round(mu, 1) == 20.0 and round(sd, 3) == 0.212 and [round(z, 1) for z in zs] == [1.9, 5.7]
assert lof < 20.4 < hif and 21.2 > hif, 'the fences must agree with the z rule'
nums.update(mu=mu, sd=sd, q1=q1, med=med, q3=q3, iqr=iqr, lof=lof, hif=hif, z=zs)
F = Fig(640, 262)
Y = lambda v: 236 - (v - 19.3) / (21.45 - 19.3) * 214
g = [svg(640, 262, f'Two ways to flag the sensor readings. Left: the eight normal readings over time, their average {mu:.1f}, and a band of plus or minus 3 standard deviations, from {mu-3*sd:.2f} to {mu+3*sd:.2f}. The new reading 20.4 lies inside the band; 21.2 lies far above it. Right: a box plot of the eight readings: quartiles {q1:.3f} and {q3:.3f}, interquartile range {iqr:.2f}, fences at {lof:.2f} and {hif:.2f}. Again 20.4 is inside and 21.2 outside.')]
g.append(axis(56, 236, 392, 236) + axis(56, 236, 56, 18))
for v in [19.5, 20.0, 20.5, 21.0]: g.append(line(51, Y(v), 56, Y(v), 'axis') + F.t(48, Y(v) + 4, f'{v:.1f}', 'sm', 'end'))
g.append(F.t(62, 14, 'temperature (degrees)', 'sm'))
Xt = lambda i: 76 + i * 30
g.append(G('p-blue', rect(60, Y(mu + 3 * sd), 330, Y(mu - 3 * sd) - Y(mu + 3 * sd), 'pf', 4, 'fill-opacity:.6;stroke-width:1'),
           line(60, Y(mu), 390, Y(mu), 'ps', 'stroke-dasharray:5 4;stroke-width:1.6')))
g.append(G('p-blue', F.t(62, Y(mu + 3 * sd) - 8, f'average ± 3 standard deviations: {mu-3*sd:.2f} to {mu+3*sd:.2f}', 'pt sm')))
g.append(G('p-teal', *[dot(F, Xt(i), Y(v), 5) for i, v in enumerate(rd)]))
for i, v in enumerate(new):
    x_ = Xt(8 + i); col = 'p-teal' if i == 0 else 'p-rose'
    g.append('<g class="f">' + G(col, dot(F, x_, Y(v), 6), f'<circle class="ps" cx="{f(x_)}" cy="{f(Y(v))}" r="11" style="fill:none;stroke-width:2;stroke-dasharray:3 3"/>' if i == 0 else f'<circle class="ps" cx="{f(x_)}" cy="{f(Y(v))}" r="11" style="fill:none;stroke-width:2.4"/>',
                                 F.t(x_ - 14, Y(v) + 4, f'{v}: z = {zs[i]:.1f}', 'pt h', 'end')) + '</g>')
for i in range(10): g.append(line(Xt(i), 236, Xt(i), 241, 'axis') + F.t(Xt(i), 253, str(i + 1), 'sm', 'middle'))
# box plot
bx = 470; g.append(axis(430, 236, 430, 18))
g.append(F.t(530, 14, 'box plot of the 8 normal readings', 'sm', 'middle'))
g.append(G('p-purple', rect(bx, Y(q3), 60, Y(q1) - Y(q3), 'pf', 3, 'stroke-width:2'), line(bx, Y(med), bx + 60, Y(med), 'ps', 'stroke-width:2.4'),
           line(bx + 30, Y(q3), bx + 30, Y(rd.max()), 'ps', 'stroke-width:1.6'), line(bx + 30, Y(q1), bx + 30, Y(rd.min()), 'ps', 'stroke-width:1.6'),
           line(bx + 18, Y(rd.max()), bx + 42, Y(rd.max()), 'ps', 'stroke-width:1.6'), line(bx + 18, Y(rd.min()), bx + 42, Y(rd.min()), 'ps', 'stroke-width:1.6')))
g.append(G('p-rose', line(436, Y(hif), 634, Y(hif), 'ps', 'stroke-dasharray:7 5;stroke-width:2'), line(436, Y(lof), 634, Y(lof), 'ps', 'stroke-dasharray:7 5;stroke-width:2'),
           F.t(634, Y(hif) - 6, f'fence {hif:.2f}', 'pt sm', 'end'), F.t(634, Y(lof) + 14, f'fence {lof:.2f}', 'pt sm', 'end')))
g.append(G('p-purple', F.t(bx + 66, Y(q3) + 4, f'Q3 {q3:.3f}', 'pt sm'), F.t(bx + 66, Y(q1) + 4, f'Q1 {q1:.3f}', 'pt sm')))
g.append('<g class="f">' + G('p-teal', dot(F, 600, Y(20.4), 6)) + G('p-rose', dot(F, 600, Y(21.2), 6), F.t(588, Y(21.2) + 4, 'outside', 'pt h', 'end')) + G('p-teal', F.t(588, Y(20.4) + 4, 'inside', 'pt', 'end')) + '</g>')
g.append('</svg>'); out['fences'] = ''.join(g)

# ---------------- I. self-supervised: the data supply the label ----------------
words = 'The pump failed because the bearing was worn'.split()
nums['selfsup_words'] = len(words)
F = Fig(640, 196)
g = [svg(640, 196, f'The sentence: the pump failed because the bearing was worn, as {len(words)} word tiles, shown twice. In the first copy the last word is hidden and becomes the label, worn. In the second copy the word bearing is hidden and becomes the label. Each hidden word gives one training example, so this sentence alone gives {len(words)}.')]
for row, hide in enumerate([7, 5]):
    y = 16 + row * 92; x = 104
    g.append(F.t(10, y + 21, f'example {row + 1}', 'h'))
    for i, w in enumerate(words):
        wd = len(w) * 7.2 + 18
        if i == hide:
            g.append(G('p-blue', f'<rect class="pf" x="{f(x)}" y="{y}" width="{f(wd)}" height="30" rx="6" style="stroke-dasharray:5 4;stroke-width:2"/>', F.t(x + wd / 2, y + 21, '?', 'pt h', 'middle')))
            g.append('<g class="f">' + G('p-blue', arrow(x + wd / 2, y + 32, x + wd / 2, y + 50, 'ps', 1.8), rect(x + wd / 2 - 62, y + 52, 124, 26, 'pd', 13),
                                         f'<text x="{f(x + wd / 2)}" y="{y + 70}" text-anchor="middle" style="fill:var(--surface);font:700 14px var(--ui)">label: {w}</text>') + '</g>')
            F._check((x + wd / 2 - 62, y + 52, x + wd / 2 + 62, y + 78), 'label pill ' + w)
        else:
            g.append(G('p-teal', rect(x, y, wd, 30, 'pf', 6), F.t(x + wd / 2, y + 20, w, '', 'middle')))
        x += wd + 6
    assert x < 634
g.append('</svg>'); out['selfsup'] = ''.join(g)

# ---------------- K. which kind of learning? a flowchart ----------------
F = Fig(640, 330)
def node(cx, cy, w, h, col, title, sub, cls='pf', white=False, icon=None):
    s = rect(cx - w / 2, cy - h / 2, w, h, cls, 10)
    tx = cx
    if icon:  # (library key, title width): a white icon just left of the title
        x0 = cx - (icon[1] + 23) / 2; tx = x0 + 23 + icon[1] / 2
        s += f'<svg class="licon inv" x="{f(x0)}" y="{f(cy - 18)}" width="18" height="18" viewBox="0 0 24 24" aria-hidden="true">' + _ICONS[icon[0]] + '</svg>'
    if white:
        F._check((cx - w / 2 + 4, cy - h / 2 + 4, cx + w / 2 - 4, cy + h / 2 - 4), title)
        s += f'<text x="{f(tx)}" y="{f(cy - 2)}" text-anchor="middle" style="{WHITE}">{title}</text><text x="{f(cx)}" y="{f(cy + 15)}" text-anchor="middle" style="fill:var(--surface);font:500 11px var(--ui)">{sub}</text>'
    else:
        s += F.t(cx, cy - 2, title, 'pt h', 'middle') + F.t(cx, cy + 15, sub, 'sm', 'middle')
    return G(col, s)
def elbow(x1, y1, x2, y2, ym):
    return G('p-slate', f'<path class="ps" d="M{f(x1)},{f(y1)} L{f(x1)},{f(ym)} L{f(x2)},{f(ym)} L{f(x2)},{f(y2 - 8)}" style="fill:none;stroke-width:1.8"/>', arrow(x2, y2 - 9, x2, y2, 'ps', 1.8))
g = [svg(640, 330, 'A decision flowchart. First question: do you have labels, the correct output for past cases? If yes: is the output a number or a class? A number leads to regression, a class to classification; both are supervised. If no: do the system\'s actions lead to rewards over a sequence of decisions? If yes, reinforcement learning; if no, unsupervised learning.', 'fig big xl')]
g.append(node(320, 34, 270, 50, 'p-slate', 'Labels for past cases?', 'the correct output for each example'))
g.append(elbow(320, 59, 160, 122, 90) + elbow(320, 59, 480, 122, 90))
g.append(G('p-blue', F.t(232, 84, 'yes', 'pt h', 'middle')) + G('p-slate', F.t(408, 84, 'no', 'pt h', 'middle')))
g.append(node(160, 147, 250, 50, 'p-blue', 'A number or a class?', 'what kind of output'))
g.append(node(480, 147, 250, 50, 'p-slate', 'Decisions with rewards?', 'actions change what happens next'))
g.append(elbow(160, 172, 85, 240, 204) + elbow(160, 172, 235, 240, 204) + elbow(480, 172, 405, 240, 204) + elbow(480, 172, 555, 240, 204))
g.append(G('p-blue', F.t(116, 198, 'a number', 'pt sm', 'middle'), F.t(204, 198, 'a class', 'pt sm', 'middle')))
g.append(G('p-gold', F.t(438, 198, 'yes', 'pt sm', 'middle')) + G('p-teal', F.t(522, 198, 'no', 'pt sm', 'middle')))
g.append('<g class="f">')
g.append(node(85, 270, 144, 56, 'p-blue', 'Regression', 'house price', 'pd', True, ('reg', 81)))
g.append(node(235, 270, 144, 56, 'p-blue', 'Classification', 'spam or not', 'pd', True, ('cls', 100)))
g.append(node(405, 270, 144, 56, 'p-gold', 'Reinforcement', 'game, robot, scheduler', 'pd', True, ('rl', 112)))
g.append(node(555, 270, 144, 56, 'p-teal', 'Unsupervised', 'groups, anomalies', 'pd', True, ('unsup', 102)))
g.append(G('p-blue', F.t(160, 318, 'supervised', 'pt h', 'middle')))
g.append(G('p-blue', line(20, 304, 300, 304, 'ps', 'stroke-width:2')))
g.append('</g></svg>'); out['flow'] = ''.join(g)

# ---------------- L. a hybrid system: cluster, predict, decide ----------------
p_true = np.array([0.20, 0.35, 0.50, 0.70])          # the bandit rates of the section's Python cell
F = Fig(640, 214)
g = [svg(640, 214, 'An online store that uses all three kinds of learning. Step 1, unsupervised: cluster the customers into segments. Step 2, supervised: for each segment, predict what a customer will buy. Step 3, reinforcement: choose which offer to show, learning from clicks; four offers with click rates 0.20, 0.35, 0.50 and 0.70, the best highlighted.')]
steps3 = [('p-teal', '1 · Cluster users', 'unsupervised', 'segments of customers'), ('p-blue', '2 · Predict behavior', 'supervised', 'what each will buy'), ('p-gold', '3 · Choose actions', 'reinforcement', 'which offer to show')]
for k, (col, ttl, kind, sub) in enumerate(steps3):
    x0 = 8 + k * 218
    g.append(G(col, rect(x0, 8, 188, 198, 'pf', 12), F.t(x0 + 94, 32, ttl, 'pt h', 'middle'), F.t(x0 + 94, 48, kind, 'pt sm', 'middle'), F.t(x0 + 94, 196, sub, 'sm', 'middle')))
    if k < 2: g.append(G('p-slate', arrow(x0 + 190, 107, x0 + 216, 107, 'ps', 2)))
# mini 1: the customer segments
mx = lambda v: 8 + 24 + v / 12 * 140; my = lambda v: 176 - v / 120 * 112
for j in order: g.append(G(segcol[j], *[f'<circle class="pd" cx="{f(mx(a))}" cy="{f(my(b))}" r="2.6" style="opacity:.85"/>' for (a, b), l in zip(cust, labS) if l == j]))
# mini 2: the house line
hx0 = 226 + 24; mx2 = lambda v: hx0 + (v - 900) / 1600 * 140; my2 = lambda v: 176 - (v - 180) / 270 * 112
g.append(G('p-blue', line(mx2(950), my2(slope * 950 + icpt), mx2(2450), my2(slope * 2450 + icpt), 'ps', 'stroke-width:2.2'),
           *[f'<circle class="pd" cx="{f(mx2(a))}" cy="{f(my2(b))}" r="4"/>' for a, b in zip(hx, hy)]))
# mini 3: offer click rates as bars
for i, p in enumerate(p_true):
    bxx = 444 + 30 + i * 34; h_ = p / 0.7 * 104
    g.append(G('p-gold', f'<rect class="{"pd" if i == 3 else "pf"}" x="{bxx}" y="{f(176 - h_)}" width="24" height="{f(h_)}" rx="3"/>', F.t(bxx + 12, 186 - h_ - 16, f'{p:.2f}', 'sm', 'middle')))
g.append('</svg>'); out['hybrid'] = ''.join(g)

# ---------------- M. supervised learning with pictures: labeled images, training, a label for a new image ----------------
def icon(kind, cx, cy, sc=1.0, col='p-blue'):
    """Simple pictograms drawn with palette classes, about 56 px wide at sc = 1."""
    S = lambda v: f(v * sc)
    if kind == 'apple':
        s = (f'<circle class="pd" cx="{f(cx - 9 * sc)}" cy="{f(cy + 4 * sc)}" r="{S(15)}"/><circle class="pd" cx="{f(cx + 9 * sc)}" cy="{f(cy + 4 * sc)}" r="{S(15)}"/>'
             f'<line class="ps" x1="{f(cx)}" y1="{f(cy - 9 * sc)}" x2="{f(cx + 3 * sc)}" y2="{f(cy - 22 * sc)}" style="stroke-width:{S(3)}"/>'
             f'<ellipse class="pf" cx="{f(cx + 12 * sc)}" cy="{f(cy - 18 * sc)}" rx="{S(8)}" ry="{S(4)}"/>')
    elif kind == 'car':
        s = (f'<path class="pd" d="M{f(cx - 28 * sc)},{f(cy + 8 * sc)} v-12 l10,-2 l8,-12 h22 l10,12 l6,2 v12 z" transform="translate({f(cx - (cx) * sc)},{f(cy - cy * sc)}) scale({sc})"/>' if False else
             f'<path class="pd" d="M{f(cx - 28 * sc)},{f(cy + 8 * sc)} L{f(cx - 28 * sc)},{f(cy - 4 * sc)} L{f(cx - 18 * sc)},{f(cy - 6 * sc)} L{f(cx - 10 * sc)},{f(cy - 18 * sc)} L{f(cx + 12 * sc)},{f(cy - 18 * sc)} L{f(cx + 22 * sc)},{f(cy - 6 * sc)} L{f(cx + 28 * sc)},{f(cy - 4 * sc)} L{f(cx + 28 * sc)},{f(cy + 8 * sc)} z"/>'
             f'<circle class="pf" cx="{f(cx - 15 * sc)}" cy="{f(cy + 9 * sc)}" r="{S(7)}" style="stroke-width:{S(3)}"/><circle class="pf" cx="{f(cx + 15 * sc)}" cy="{f(cy + 9 * sc)}" r="{S(7)}" style="stroke-width:{S(3)}"/>')
    elif kind == 'house':
        s = (f'<path class="pd" d="M{f(cx - 24 * sc)},{f(cy - 2 * sc)} L{f(cx)},{f(cy - 24 * sc)} L{f(cx + 24 * sc)},{f(cy - 2 * sc)} z"/>'
             f'<rect class="pf" x="{f(cx - 18 * sc)}" y="{f(cy - 2 * sc)}" width="{S(36)}" height="{S(24)}" style="stroke-width:{S(2.5)}"/>'
             f'<rect class="pd" x="{f(cx - 5 * sc)}" y="{f(cy + 8 * sc)}" width="{S(10)}" height="{S(14)}"/>')
    else:  # tree
        s = (f'<path class="pd" d="M{f(cx)},{f(cy - 26 * sc)} L{f(cx + 20 * sc)},{f(cy + 8 * sc)} L{f(cx - 20 * sc)},{f(cy + 8 * sc)} z"/>'
             f'<rect class="pd" x="{f(cx - 4 * sc)}" y="{f(cy + 8 * sc)}" width="{S(8)}" height="{S(14)}"/>')
    return G(col, s)
F = Fig(640, 262)
g = [svg(640, 262, 'Supervised learning with pictures. Four labeled images, an apple, a car, a house and a tree, each with its label, go into model training. The trained model is then given a new image with no label, another car, and outputs the label car.')]
items = [('apple', 'p-rose'), ('car', 'p-blue'), ('house', 'p-orange'), ('tree', 'p-green')]
g.append(G('p-slate', F.t(118, 20, 'labeled images', 'pt h', 'middle')))
for i, (kd, col) in enumerate(items):
    tx, ty = 8 + (i % 2) * 114, 30 + (i // 2) * 114
    g.append(G('p-slate', rect(tx, ty, 106, 106, 'pf', 8, 'fill-opacity:.4;stroke-width:1.2')))
    g.append(icon(kd, tx + 53, ty + 44, 1.0, col))
    g.append(G(col, rect(tx + 18, ty + 76, 70, 22, 'pd', 11)) + f'<text x="{f(tx + 53)}" y="{f(ty + 92)}" text-anchor="middle" style="{WHITE.replace("15px", "13px")}">{kd}</text>')
    F._check((tx + 18, ty + 76, tx + 88, ty + 98), 'pill ' + kd)
g.append(G('p-slate', arrow(234, 112, 270, 112, 'ps', 2)))
g.append(G('p-gold', rect(272, 82, 120, 60, 'pf', 10), F.t(332, 108, 'model', 'pt h', 'middle'), F.t(332, 126, 'training', 'pt h', 'middle')))
g.append(G('p-slate', arrow(392, 112, 428, 112, 'ps', 2)))
g.append(G('p-blue', rect(430, 82, 96, 60, 'pd', 10), f'<text x="478" y="117" text-anchor="middle" style="{WHITE}">model</text>'))
F._check((434, 100, 522, 124), 'model')
# a new, unlabeled image goes into the trained model
g.append(G('p-slate', rect(426, 176, 104, 80, 'pf', 8, 'fill-opacity:.4;stroke-width:1.2;stroke-dasharray:5 4')))
g.append(icon('car', 478, 214, 0.95, 'p-purple'))
g.append(G('p-slate', F.t(420, 196, 'new image,', 'sm', 'end'), F.t(420, 211, 'no label', 'sm', 'end')))
g.append(G('p-slate', arrow(478, 176, 478, 145, 'ps', 2)))
g.append(G('p-slate', arrow(526, 112, 556, 112, 'ps', 2)))
g.append(G('p-blue', rect(558, 96, 76, 32, 'pf', 16, 'stroke-width:2.2'), F.t(596, 117, '"car"', 'pt h', 'middle')))
g.append(G('p-blue', F.t(596, 82, 'predicted', 'sm', 'middle'), F.t(596, 146, 'label', 'sm', 'middle')))
g.append('</svg>'); out['supicons'] = ''.join(g)

# ---------------- N. dimensionality reduction, three numbers to two ----------------
r6 = np.random.default_rng(21)
n3 = 60; uu = r6.uniform(-1, 1, (n3, 2))
e1 = np.array([1.0, 0.35, 0.25]); e1 /= np.linalg.norm(e1)
e2 = np.cross(e1, [0.2, -0.4, 1.0]); e2 = np.cross(e2, e1); e2 /= np.linalg.norm(e2); nrm = np.cross(e1, e2)
P3 = uu[:, :1] * 1.15 * e1 + uu[:, 1:] * 0.75 * e2 + r6.normal(0, 0.12, (n3, 1)) * nrm
m3 = P3.mean(0); _, S3, V3 = np.linalg.svd(P3 - m3); keep3 = (S3[:2] ** 2).sum() / (S3 ** 2).sum()
Z2 = (P3 - m3) @ V3[:2].T
if Z2[:, 0] @ uu[:, 0] < 0: Z2[:, 0] *= -1; V3[0] *= -1
if Z2[:, 1] @ uu[:, 1] < 0: Z2[:, 1] *= -1; V3[1] *= -1
nums['dimred3d_keep'] = keep3; nums['dimred3d_n'] = n3
quad = (Z2[:, 0] > 0).astype(int) + 2 * (Z2[:, 1] > 0).astype(int)
qcol = ['p-teal', 'p-purple', 'p-orange', 'p-blue']
th, ph = np.radians(-60), np.radians(20)
right = np.array([-np.sin(th), np.cos(th), 0]); up = np.array([-np.sin(ph) * np.cos(th), -np.sin(ph) * np.sin(th), np.cos(ph)])
depth = np.cross(right, up)          # toward the viewer
def scr(p, ox=150, oy=146, k=88): return ox + p @ right * k, oy - p @ up * k
F = Fig(640, 280)
g = [svg(640, 280, f'Left: {n3} points in the space of three sensors x1, x2 and x3, drawn in an oblique view; they lie close to a tilted plane, drawn as a parallelogram. Right: the same points described by two numbers each, their position in that plane. The two numbers keep {keep3*100:.0f} percent of the spread. Colors mark the four quarters of the plane, so each point can be found in both views.')]
g.append(F.t(165, 18, 'three numbers per point', 'h', 'middle'))
# a small axis triad in the corner: the directions of the three sensors
tx0, ty0 = 26, 252
for e_, lab in [(np.eye(3)[0], 'x₁'), (np.eye(3)[1], 'x₂'), (np.eye(3)[2], 'x₃')]:
    dx, dy = e_ @ right * 34, -(e_ @ up) * 34
    g.append(G('p-slate', arrow(tx0, ty0, tx0 + dx, ty0 + dy, 'ps', 1.4, 6)))
    Ln = np.hypot(dx, dy); g.append(F.t(tx0 + dx + dx / Ln * 9, ty0 + dy + dy / Ln * 9 + 4, lab, 'sm', 'middle'))
corners = [m3 + a * 1.35 * V3[0] * 1.0 + b * 1.05 * V3[1] for a, b in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
pts2 = ' '.join(f'{f(scr(c)[0])},{f(scr(c)[1])}' for c in corners)
for q_ in list(corners) + list(P3):
    sx_, sy_ = scr(q_); assert 6 <= sx_ <= 322 and 28 <= sy_ <= 274, ('3-D view leaves its panel', sx_, sy_)
# points behind the plane first (fainter), then the plane, then the points in front with a line down to the plane
sd = (P3 - m3) @ V3[2]; front = sd * (V3[2] @ depth) > 0
nums['dimred3d_front'] = int(front.sum())
def pt3(i, op):
    x_, y_ = scr(P3[i]); F.mark(x_, y_, 4)
    return G(qcol[quad[i]], f'<circle class="pd" cx="{f(x_)}" cy="{f(y_)}" r="4" style="stroke:var(--surface);stroke-width:.8;opacity:{op}"/>')
order3 = np.argsort(P3 @ depth)
for i in order3:
    if not front[i]: g.append(pt3(i, .5))
g.append(G('p-slate', f'<polygon class="pf" points="{pts2}" style="fill-opacity:.55;stroke-dasharray:6 4;stroke-width:1.4"/>'))
for i in order3:
    if front[i]:
        q_ = P3[i] - sd[i] * V3[2]; (x1, y1), (x2, y2) = scr(P3[i]), scr(q_)
        g.append(G(qcol[quad[i]], line(x1, y1, x2, y2, 'ps', 'stroke-width:1.2;opacity:.8')) + pt3(i, 1))
g.append('<g class="f">')
g.append(G('p-slate', arrow(318, 140, 360, 140, 'ps', 2)))
bx0, by0, bw, bh = 372, 40, 262, 200
g.append(G('p-slate', rect(bx0, by0, bw, bh, 'pf', 6, 'fill-opacity:.45;stroke-dasharray:6 4;stroke-width:1.4')))
zx = lambda v: bx0 + bw / 2 + v / 1.45 * (bw / 2 - 10); zy = lambda v: by0 + bh / 2 - v / 1.1 * (bh / 2 - 10)
for i in range(n3): g.append(G(qcol[quad[i]], dot(F, zx(Z2[i, 0]), zy(Z2[i, 1]), 4)))
g.append(F.t(503, 18, 'two numbers per point', 'h', 'middle'))
g.append(G('p-teal', F.t(503, 264, f'keeps {keep3*100:.0f}% of the spread', 'pt h', 'middle')))
g.append('</g></svg>'); out['dimred3d'] = ''.join(g)
# the same points for the c3project animation (widgets-ch03c.js embeds this, rounded)
keep1 = S3[0] ** 2 / (S3 ** 2).sum(); nums['dimred1d_keep'] = keep1
out['_c3project'] = {'P': np.round(P3 - m3, 3).tolist(), 'V': np.round(V3, 4).tolist(), 'quad': quad.tolist(), 'keep': float(keep3), 'keep1': float(keep1)}

# ---------------- O. inside the agent: policy and learning algorithm ----------------
F = Fig(640, 292)
g = [svg(640, 292, 'Inside the agent. The agent box holds a policy, which maps the state to an action, and a learning algorithm. The environment sends the state, or observation, to the policy and to the learning algorithm, and sends the reward to the learning algorithm. The policy sends the action to the environment. The learning algorithm updates the policy.')]
g.append(G('p-gold', rect(150, 8, 340, 164, 'pf', 14, 'fill-opacity:.5'), F.t(162, 30, 'Agent', 'pt h')))
g.append(G('p-purple', rect(330, 38, 146, 54, 'pd', 10), f'<text x="403" y="62" text-anchor="middle" style="{WHITE}">Policy</text><text x="403" y="80" text-anchor="middle" style="fill:var(--surface);font:500 11px var(--ui)">state → action</text>'))
F._check((334, 44, 472, 88), 'policy')
g.append(G('p-gold', rect(168, 104, 150, 56, 'pd', 10), f'<text x="243" y="128" text-anchor="middle" style="{WHITE}">Learning</text><text x="243" y="146" text-anchor="middle" style="fill:var(--surface);font:500 11px var(--ui)">algorithm</text>'))
F._check((172, 108, 314, 156), 'learning')
g.append(G('p-gold', arrow(318, 124, 380, 94, 'ps', 2.2), F.t(356, 128, 'policy update', 'pt sm')))
g.append(G('p-slate', rect(222, 222, 196, 52, 'pf', 10), F.t(320, 245, 'Environment', 'pt h', 'middle'), F.t(320, 262, 'everything it acts on', 'sm', 'middle')))
g.append(G('p-gold', f'<path class="ps" d="M476,65 L560,65 L560,248 L428,248" style="fill:none;stroke-width:2.6"/>', arrow(440, 248, 420, 248, 'ps', 2.6), F.t(568, 160, 'action', 'pt h')))
g.append(G('p-teal', f'<path class="ps" d="M222,262 L60,262 L60,65 L318,65" style="fill:none;stroke-width:2.6"/>', arrow(310, 65, 328, 65, 'ps', 2.6),
           f'<path class="ps" d="M60,120 L156,120" style="fill:none;stroke-width:2.6"/>', arrow(150, 120, 166, 120, 'ps', 2.6), F.t(68, 284, 'state (observation)', 'pt h')))
g.append(G('p-green', f'<path class="ps" d="M222,236 L100,236 L100,146 L156,146" style="fill:none;stroke-width:2.6"/>', arrow(150, 146, 166, 146, 'ps', 2.6), F.t(108, 228, 'reward', 'pt h')))
g.append('</svg>'); out['rlinside'] = ''.join(g)

# ---------------- P. the bandit: average reward per pull for three values of epsilon ----------------
p_bandit = np.array([0.20, 0.35, 0.50, 0.70]); RUNS, PULLS = 2000, 500
def bandit_curve(eps, seed):
    rng_ = np.random.default_rng(seed); Q = np.zeros((RUNS, 4)); Nn = np.zeros((RUNS, 4)); R_ = np.zeros((RUNS, PULLS)); ar = np.arange(RUNS)
    for t in range(PULLS):
        best = Q == Q.max(1, keepdims=True)
        greedy = np.array([rng_.choice(np.flatnonzero(b)) if b.sum() > 1 else int(np.argmax(b)) for b in best])
        a = np.where(rng_.random(RUNS) < eps, rng_.integers(0, 4, RUNS), greedy)
        r = (rng_.random(RUNS) < p_bandit[a]).astype(float)
        Nn[ar, a] += 1; Q[ar, a] += (r - Q[ar, a]) / Nn[ar, a]; R_[:, t] = r
    return R_.mean(0), float(R_.mean()), float((Nn[:, 3] / PULLS).mean())
curves = {}
for e, sd_ in [(0.0, 100), (0.1, 101), (1.0, 102)]:
    curves[e] = bandit_curve(e, sd_); nums[f'bandit_eps{e}'] = curves[e][1:]
WIN = 25; nums['bandit_win'] = WIN
F = Fig(640, 280)
ECOL = {0.0: 'p-rose', 0.1: 'p-gold', 1.0: 'p-slate'}
g = [svg(640, 280, 'Two panels for four machines that pay with probabilities 0.20, 0.35, 0.50 and 0.70, 2,000 players for each epsilon, 500 pulls each. Left: average reward per pull, smoothed over 25 pulls. ' + '; '.join(f'epsilon {e:g}: average {curves[e][1]:.3f}' for e in curves) + '. The dotted line at 0.70 is the best machine. Right: the share of pulls on the best machine: ' + ', '.join(f'epsilon {e:g}: {curves[e][2]*100:.0f} percent' for e in curves) + '.')]
ox, oy, xw = 50, 236, 316
XB = lambda t: ox + t / PULLS * xw; YB = lambda v: oy - (v - 0.3) / 0.45 * 196
g.append(G('p-slate', F.t(ox, 18, 'Reward per pull', 'pt h')))
g.append(axis(ox, oy, ox + xw + 4, oy) + axis(ox, oy, ox, 32))
for v in [0.3, 0.4, 0.5, 0.6, 0.7]: g.append(line(ox - 5, YB(v), ox, YB(v), 'axis') + F.t(ox - 8, YB(v) + 4, f'{v:.1f}', 'sm', 'end'))
for t in range(0, PULLS + 1, 100): g.append(line(XB(t), oy, XB(t), oy + 5, 'axis') + F.t(XB(t), oy + 18, str(t), 'sm', 'middle'))
g.append(F.t(ox + xw / 2, 272, 'pull', 'sm', 'middle'))
g.append(G('p-slate', line(ox, YB(0.7), ox + xw, YB(0.7), 'ps', 'stroke-dasharray:2 4;stroke-width:1.6'), F.t(ox + 8, YB(0.7) - 6, 'best machine, 0.70', 'pt sm')))
for e in (1.0, 0.0, 0.1):
    c = curves[e][0]; sm_ = np.convolve(c, np.ones(WIN) / WIN, mode='valid'); ts = np.arange(len(sm_)) + WIN // 2
    pts = ' '.join(f'{f(XB(t))},{f(YB(v))}' for t, v in zip(ts, sm_))
    g.append(G(ECOL[e], f'<polyline class="ps" points="{pts}" style="stroke-width:2.6;stroke-linejoin:round"/>'))
ends = sorted([(YB(np.mean(curves[e][0][-WIN:])), e) for e in curves]); prev = -99
for y, e in ends:
    y = max(y + 5, prev + 22); prev = y
    g.append(G(ECOL[e], F.t(ox + xw + 10, y, f'ε = {e:g}', 'pt h')))
# right panel: share of pulls on the best machine
bx, bb, bh_ = 470, 236, 176
g.append(G('p-slate', F.t(bx - 6, 18, 'On the best machine', 'pt h')))
g.append(axis(bx, bb, 632, bb))
for k, (e, word) in enumerate([(0.0, 'exploit'), (0.1, 'both'), (1.0, 'explore')]):
    cx_ = bx + 27 + k * 54; hh = curves[e][2] * bh_
    g.append(G(ECOL[e], rect(cx_ - 17, bb - hh, 34, hh, 'pd', 3), F.t(cx_, bb - hh - 7, f'{curves[e][2]*100:.0f}%', 'pt h', 'middle'),
               F.t(cx_, bb + 16, f'ε = {e:g}', 'pt sm', 'middle')))
    g.append(F.t(cx_, bb + 30, word, 'sm', 'middle'))
g.append('</svg>'); out['banditcurve'] = ''.join(g)

# ---------------- Q. three small agent-environment loops ----------------
loops = [('Walking robot', 'controller', 'body and floor', 'motor commands', 'joint angles, speed', 'distance, no falls', 'p-gold'),
         ('Board game', 'player program', 'board, opponent', 'a move', 'board position', 'win or loss at end', 'p-purple'),
         ('Network scheduler', 'scheduler', 'users, channel', 'who sends, at what power', 'channel quality, queues', 'throughput, fairness', 'p-teal')]
F = Fig(640, 262)
g = [svg(640, 262, 'Three small agent-environment loops side by side. ' + ' '.join(f'{t}: the agent is the {a}, the environment is the {e}; action: {ac}; state: {st}; reward: {rw}.' for t, a, e, ac, st, rw, _ in loops))]
for k, (ttl, ag, env, ac, st_, rw, col) in enumerate(loops):
    x0 = 6 + k * 211; cxk = x0 + 102
    g.append(G(col, rect(x0, 4, 204, 254, 'pf', 12, 'fill-opacity:.3;stroke-width:1.2'), F.t(cxk, 24, ttl, 'pt h', 'middle')))
    g.append(G('p-gold', rect(cxk - 62, 34, 124, 36, 'pd', 8)) + f'<text x="{f(cxk)}" y="{f(57)}" text-anchor="middle" style="fill:var(--surface);font:700 13px var(--ui)">{ag}</text>')
    F._check((cxk - 58, 40, cxk + 58, 66), 'agent ' + ag)
    g.append(G('p-slate', rect(cxk - 62, 206, 124, 36, 'pf', 8), F.t(cxk, 229, env, 'pt', 'middle')))
    g.append(G('p-gold', f'<path class="ps" d="M{f(cxk + 62)},52 L{f(x0 + 194)},52 L{f(x0 + 194)},224 L{f(cxk + 70)},224" style="fill:none;stroke-width:2"/>', arrow(cxk + 74, 224, cxk + 63, 224, 'ps', 2)))
    g.append(G('p-teal', f'<path class="ps" d="M{f(cxk - 62)},224 L{f(x0 + 10)},224 L{f(x0 + 10)},52 L{f(cxk - 70)},52" style="fill:none;stroke-width:2"/>', arrow(cxk - 74, 52, cxk - 63, 52, 'ps', 2)))
    for i, (kw, txt, c2) in enumerate([('action', ac, 'p-gold'), ('state', st_, 'p-teal'), ('reward', rw, 'p-green')]):
        y = 96 + i * 38
        g.append(G(c2, F.t(cxk, y, kw, 'pt h', 'middle')) + F.t(cxk, y + 15, txt, 'sm', 'middle'))
g.append('</svg>'); out['rlex3'] = ''.join(g)

# ---------------- R. the three kinds as a triangle ----------------
F = Fig(640, 300)
g = [svg(640, 300, 'A triangle with the three kinds of learning at its corners. Top, supervised: feedback labels, goal predict. Bottom left, unsupervised: feedback none, goal discover structure. Bottom right, reinforcement: feedback rewards, goal decide. On the edge between supervised and unsupervised sits self-supervised learning, whose labels are made from the data themselves. In the middle: what feedback does the learner get?')]
V = {'sup': (320, 48), 'uns': (130, 250), 'rl': (510, 250)}
g.append(G('p-slate', line(*V['sup'], *V['uns'], 'ps', 'stroke-width:2;opacity:.6'), line(*V['sup'], *V['rl'], 'ps', 'stroke-width:2;opacity:.6'), line(*V['uns'], *V['rl'], 'ps', 'stroke-width:2;opacity:.6')))
def licon(key, x, y, s): return f'<svg class="licon" x="{f(x)}" y="{f(y)}" width="{s}" height="{s}" viewBox="0 0 24 24" aria-hidden="true">{_ICONS[key]}</svg>'
for key, ttl, fb, goal, col, ik, tw in [('sup', 'Supervised', 'feedback: labels', 'goal: predict', 'p-blue', 'sup', 82), ('uns', 'Unsupervised', 'feedback: none', 'goal: discover structure', 'p-teal', 'unsup', 103), ('rl', 'Reinforcement', 'feedback: rewards', 'goal: decide', 'p-gold', 'rl', 112)]:
    cx_, cy_ = V[key]; wv_ = 210; x0 = cx_ - (tw + 26) / 2
    g.append(G(col, rect(cx_ - wv_ / 2, cy_ - 40, wv_, 80, 'pf', 14, 'stroke-width:2.2'), licon(ik, x0, cy_ - 30, 21), F.t(x0 + 26 + tw / 2, cy_ - 13, ttl, 'pt h', 'middle'), F.t(cx_, cy_ + 7, fb, '', 'middle'), F.t(cx_, cy_ + 25, goal, '', 'middle')))
g.append(G('p-slate', F.t(320, 196, 'What feedback', 'pt h', 'middle'), F.t(320, 213, 'does the learner get?', 'pt h', 'middle')))
# self-supervised: a node on the supervised-unsupervised edge (labels, but made from the data themselves)
sx, sy = 216, 150
g.append('<g class="f">' + G('p-purple', rect(sx - 80, sy - 23, 160, 46, 'pf', 12, 'stroke-width:2'), licon('self', sx - 71, sy - 18, 20), F.t(sx + 14, sy - 3, 'Self-supervised', 'pt h', 'middle'), F.t(sx, sy + 15, 'labels made from the data', 'sm', 'middle')) + '</g>')
g.append('</svg>'); out['triangle'] = ''.join(g)

def plain(v):
    if isinstance(v, (list, tuple, np.ndarray)): return [plain(x) for x in v]
    return float(v) if isinstance(v, (float, np.floating, np.integer)) and not isinstance(v, bool) else v
out['_nums'] = {k: plain(v) for k, v in nums.items()}
json.dump(out, open('fig32.json', 'w'), indent=1)
for k, v in nums.items(): print(k, v)
