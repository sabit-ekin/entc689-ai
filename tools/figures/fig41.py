"""Section 4.1 figures (Chapter 1 layout): the recipe, the chapter's models, the anatomy of a line, residual squares,
Gaussian noise, two ways to the bottom of the bowl, the centroid and covariance, the derivation flow, the design matrix,
a plane through points in 3-D, the projection picture and R². Every number is computed here.
    cd tools/figures && uv run --no-project --python 3.12 --with numpy==1.26.4 python fig41.py
Writes fig41.json (one SVG string per figure) and prints the numbers quoted in the section text."""
import json, math, os, sys
import numpy as np
from svgkit import f, arrow, text, tex as M
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'site', 'py'))
from course import x as CX, y as CY
from units import IC
out, nums = {}, {}

def icon(name, x, y, s=1.0):
    return f'<g transform="translate({f(x)},{f(y)}) scale({s:g})" style="fill:none;stroke:var(--pc);stroke-width:1.7;stroke-linecap:round;stroke-linejoin:round">{IC[name]}</g>'
def fo(x, y, w, h, content, fs=14, cls='ink', align='center'):
    """An HTML box (MathJax typesets the math in it) centred vertically in the rectangle."""
    return (f'<foreignObject x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}"><div xmlns="http://www.w3.org/1999/xhtml" class="fo {cls}" '
            f'style="font-size:{fs}px;text-align:{align};height:100%;display:flex;flex-direction:column;justify-content:center;line-height:1.25"><div style="white-space:normal">{content}</div></div></foreignObject>')
def lsq(x, y):
    xb, yb = x.mean(), y.mean(); w = np.sum((x - xb) * (y - yb)) / np.sum((x - xb) ** 2); return w, yb - w * xb

# ---- A. the recipe: model, loss, minimizer ----
g = ['<svg class="fig" viewBox="0 0 640 150" role="img" aria-label="Three steps of every supervised model: a model with parameters, a loss that scores it on the data, and a minimizer that finds the best parameters.">']
steps = [('p-blue', 'scatter', '1 · Model', r'\(\hat y = wx + b\)'), ('p-teal', 'target', '2 · Loss', 'mean squared error'), ('p-gold', 'bowl', '3 · Minimizer', 'a formula, or gradient descent')]
icmap = {'scatter': 'cluster', 'target': 'target', 'bowl': 'bowl'}
for k, (col, ic_, ttl, sub) in enumerate(steps):
    x0 = 14 + k * 214
    g.append(f'<g class="f"><g class="{col}"><rect class="pf" x="{x0}" y="14" width="184" height="118" rx="14" style="stroke-width:2.2"/>'
             + icon(icmap[ic_], x0 + 71, 18, 1.75) + text(x0 + 92, 82, ttl, 'pt h', 'middle') + '</g>'
             + fo(x0 + 6, 90, 172, 36, sub, 14) + '</g>')
    if k < 2: g.append('<g class="p-slate">' + arrow(x0 + 188, 73, x0 + 210, 73, 'ps', 2) + '</g>')
g.append('</svg>'); out['recipe'] = ''.join(g)

# ---- B. the chapter's models (a recreation of the deck's overview table) ----
rows = [('Linear regression', 'p-blue', r'\(w, b\) (squared error)', 'reg', 'p', 2, 1),
        ('Logistic regression', 'p-orange', r'\(w, b\) (log loss)', 'cls', 'p', 2, 1),
        ('k-nearest neighbors', 'p-teal', 'nothing: keeps the data', 'both', 'n', 1, 4),
        ('Decision tree', 'p-green', 'questions and thresholds', 'both', 'n', 3, 1),
        ('Random forest', 'p-gold', 'many trees, averaged', 'both', 'n', 4, 3),
        ('Gradient boosting', 'p-purple', 'trees added one by one', 'both', 'n', 4, 3),
        ('Support vector machine', 'p-slate', 'support vectors', 'both', 'e', 4, 3),
        ('Naive Bayes', 'p-rose', r'\(P(y)\), \(P(x_j \mid y)\)', 'cls', 'p', 1, 1),
        ('Neural network', 'p-blue', 'weights and biases', 'both', 'p', 4, 2)]
task = {'reg': ('p-blue', 'regression'), 'cls': ('p-orange', 'classification'), 'both': ('p-purple', 'both')}
kind = {'p': ('p-teal', 'parametric'), 'n': ('p-green', 'non-parametric'), 'e': ('p-slate', 'either')}
lvl = {1: ('p-green', 'very low'), 2: ('p-green', 'low'), 3: ('p-gold', 'medium'), 4: ('p-rose', 'high')}
RH, Y0 = 33, 44
g = [f'<svg class="fig big xl" viewBox="0 0 640 {Y0 + RH * len(rows) + 6}" role="img" aria-label="Table of the supervised models in this chapter: what each one learns, whether it does regression, classification or both, whether it is parametric, and how costly training and prediction are.">']
cols = [(12, 'Model'), (198, 'What it learns'), (356, 'Task'), (452, 'Kind'), (538, 'Train'), (590, 'Predict')]
for x0, h in cols: g.append(text(x0, 26, h, 'h'))
g.append(f'<line class="axis" x1="8" y1="35" x2="632" y2="35"/>')
for k, (name, col, learns, t, kd, tr, pr) in enumerate(rows):
    y0 = Y0 + k * RH
    g.append(f'<g class="f">')
    g.append(f'<g class="{col}"><rect class="pf" x="8" y="{y0}" width="624" height="{RH - 4}" rx="7" style="stroke-width:0;fill-opacity:.55"/><rect class="pd" x="8" y="{y0}" width="5" height="{RH - 4}" rx="2"/>'
             + text(18, y0 + 20, name, 'pt h', None, ' style="font-size:14px"') + '</g>')
    g.append(fo(196, y0, 154, RH - 4, learns, 12.5, 'ink', 'left'))
    tc, tl = task[t]; g.append(f'<g class="{tc}"><rect class="pf" x="352" y="{y0 + 5}" width="{88 if t == "cls" else 70 if t == "reg" else 40}" height="{RH - 14}" rx="9" style="stroke-width:1.2"/>' + text(352 + (44 if t == "cls" else 35 if t == "reg" else 20), y0 + 19, tl, 'pt sm', 'middle') + '</g>')
    kc, kl = kind[kd]; g.append(f'<g class="{kc}">' + text(452, y0 + 19, kl, 'pt sm') + '</g>')
    for x0, v in ((538, tr), (590, pr)):
        lc, _ = lvl[v]
        g.append(f'<g class="{lc}">' + ''.join(f'<circle class="{"pd" if i < v else "pf"}" cx="{x0 + 5 + i * 11}" cy="{y0 + 14}" r="4.2" style="stroke-width:1"/>' for i in range(4)) + '</g>')
    g.append('</g>')
g.append('</svg>'); out['roster'] = ''.join(g)

# ---- C. anatomy of a line (a recreation of the deck's linear-regression infographic) ----
rng = np.random.default_rng(4)
ax_ = np.sort(rng.uniform(0.8, 9.4, 13)); ay_ = 0.62 * ax_ + 1.9 + rng.normal(0, 0.75, 13)
aw, ab = lsq(ax_, ay_); nums['anatomy'] = dict(w=round(aw, 3), b=round(ab, 3))
OX, OY, SX, SY = 54, 262, 31, 23           # data x 0..10, y 0..10
P = lambda X, Y: (OX + X * SX, OY - Y * SY)
g = ['<svg class="fig big" viewBox="0 0 640 300" role="img" aria-label="Scattered points with the least-squares line. The intercept b is where the line meets the vertical axis, the slope w is the rise over a run of one, and a residual is the vertical gap between a point and the line.">']
g.append(f'<line class="axis" x1="{OX}" y1="{OY}" x2="{OX + 10.4 * SX}" y2="{OY}"/><line class="axis" x1="{OX}" y1="{OY}" x2="{OX}" y2="{OY - 10.6 * SY}"/>')
g.append(text(OX + 5.2 * SX, OY + 28, 'input x (independent variable)', 'sm', 'middle'))
g.append(f'<text class="sm" transform="translate({OX - 14},{OY - 5 * SY}) rotate(-90)" text-anchor="middle">output y (dependent variable)</text>')
x1, y1 = P(0, ab); x2, y2 = P(10, aw * 10 + ab)
g.append(f'<g class="p-blue">' + ''.join(f'<circle class="pd" cx="{f(P(a, b)[0])}" cy="{f(P(a, b)[1])}" r="5.5" style="fill-opacity:.85"/>' for a, b in zip(ax_, ay_)) + '</g>')
g.append(f'<g class="p-purple"><line class="ps" x1="{f(x1)}" y1="{f(y1)}" x2="{f(x2)}" y2="{f(y2)}" style="stroke-width:3.2"/></g>')
g.append('<g class="p-purple">' + M(P(0.4, 9.8)[0], P(0.4, 9.8)[1], rf'\(\hat y = {aw:.2f}\,x + {ab:.2f}\)', 'pt h') + '</g>')
# intercept
g.append(f'<g class="f"><g class="p-orange"><circle class="pd" cx="{f(x1)}" cy="{f(y1)}" r="7"/>' + M(x1 + 12, y1 + 22, r'intercept \(b\)', 'pt h') + '</g></g>')
# slope triangle at x = 6.5 .. 8.5 (run 2, rise 2w)
sa, sb = P(2.0, aw * 2.0 + ab), P(4.0, aw * 2.0 + ab); sc = P(4.0, aw * 4.0 + ab)
g.append(f'<g class="f"><g class="p-teal"><path class="ps" d="M{f(sa[0])},{f(sa[1])} L{f(sb[0])},{f(sb[1])} L{f(sc[0])},{f(sc[1])}" style="stroke-width:2.4"/>'
         + text((sa[0] + sb[0]) / 2, sa[1] + 18, 'run 2', 'pt h', 'middle', extra=' style="paint-order:stroke;stroke:var(--bg);stroke-width:5px;stroke-linejoin:round"') + text(sb[0] + 8, (sb[1] + sc[1]) / 2 + 5, 'rise 2w', 'pt h', extra=' style="paint-order:stroke;stroke:var(--bg);stroke-width:5px;stroke-linejoin:round"') + '</g></g>')
# one residual: the point with the largest gap among the middle ones
r_ = ay_ - (aw * ax_ + ab); k = int(np.argmax(np.abs(r_[8:]))) + 8
pa, pb = P(ax_[k], ay_[k]), P(ax_[k], aw * ax_[k] + ab)
g.append(f'<g class="f"><g class="p-green"><line class="ps" x1="{f(pa[0])}" y1="{f(pa[1])}" x2="{f(pb[0])}" y2="{f(pb[1])}" style="stroke-width:3;stroke-dasharray:5 4"/>'
         + text(pa[0] - 10, (pa[1] + pb[1]) / 2 + 5, 'residual', 'pt h', 'end', extra=' style="paint-order:stroke;stroke:var(--bg);stroke-width:5px;stroke-linejoin:round"') + '</g></g>')
cards = [('p-orange', r'Intercept \(b\)', r'The prediction when \(x = 0\).'), ('p-teal', r'Slope \(w\)', r'How much \(\hat y\) grows when \(x\) grows by one.'),
         ('p-green', 'Residual', 'The vertical gap between a point and the line.')]
for i, (col, ttl, body) in enumerate(cards):
    y0 = 18 + i * 92
    g.append(f'<g class="f"><g class="{col}"><rect class="pf" x="408" y="{y0}" width="224" height="80" rx="11" style="stroke-width:1.8"/><rect class="pd" x="408" y="{y0}" width="6" height="80" rx="3"/></g>'
             + f'<g class="{col}">' + M(424, y0 + 24, ttl, 'pt h') + '</g>' + fo(422, y0 + 32, 204, 44, body, 13, 'ink', 'left') + '</g>')
g.append('</svg>'); out['anatomy'] = ''.join(g)

# ---- D. residuals and their squares ----
rx = np.array([1., 2., 3., 4., 5.]); ry = np.array([1.9, 1.1, 2.9, 2.0, 3.0]); gw, gb = 0.4, 0.6
rr = gw * rx + gb - ry; nums['resid'] = dict(r=[round(v, 2) for v in rr], mse=round(float(np.mean(rr ** 2)), 4))
OX, OY, U = 56, 262, 72
P = lambda X, Y: (OX + X * U, OY - Y * U)
g = ['<svg class="fig big" viewBox="0 0 640 290" role="img" aria-label="Five points and a line. A vertical segment joins each point to the line, and a square is drawn on each segment; its area is the squared residual.">']
g.append(f'<line class="axis" x1="{OX}" y1="{OY}" x2="{OX + 6.6 * U}" y2="{OY}"/><line class="axis" x1="{OX}" y1="{OY}" x2="{OX}" y2="{OY - 3.4 * U}"/>')
sq = []
for a, b, r in zip(rx, ry, rr):
    top = max(b, gw * a + gb); s = abs(r) * U
    sq.append(f'<rect class="pf" x="{f(P(a, 0)[0])}" y="{f(P(0, top)[1])}" width="{f(s)}" height="{f(s)}" style="fill-opacity:.55;stroke-width:1.2"/>')
g.append('<g class="f"><g class="p-orange">' + ''.join(sq) + '</g></g>')
l1, l2 = P(0, gb), P(6.4, gw * 6.4 + gb)
g.append(f'<g class="p-purple"><line class="ps" x1="{f(l1[0])}" y1="{f(l1[1])}" x2="{f(l2[0])}" y2="{f(l2[1])}" style="stroke-width:3"/></g>')
for a, b, r in zip(rx, ry, rr):
    pa, pb = P(a, b), P(a, gw * a + gb)
    g.append(f'<g class="{"p-rose" if r < 0 else "p-teal"}"><line class="ps" x1="{f(pa[0])}" y1="{f(pa[1])}" x2="{f(pb[0])}" y2="{f(pb[1])}" style="stroke-width:3"/></g>')
g.append('<g class="p-blue">' + ''.join(f'<circle class="pd" cx="{f(P(a, b)[0])}" cy="{f(P(a, b)[1])}" r="6.5"/>' for a, b in zip(rx, ry)) + '</g>')
pa = P(3, ry[2]); pb = P(3, gw * 3 + gb)
g.append('<g class="p-blue">' + M(pa[0] - 10, pa[1] + 4, r'\(y_i\)', 'pt lbl', 'end') + '</g>')
g.append('<g class="p-purple">' + M(pb[0] - 10, pb[1] + 12, r'\(\hat y_i\)', 'pt lbl', 'end') + '</g>')
g.append('<g class="p-rose">' + M(P(3, 0)[0] - 10, (pa[1] + pb[1]) / 2 + 6, r'\(r_i < 0\)', 'pt', 'end') + '</g>')
g.append('<g class="p-teal">' + M(P(2, 0)[0] - 10, P(0, 1.27)[1], r'\(r_i > 0\)', 'pt', 'end') + '</g>')
g.append('<g class="f"><g class="p-orange">' + M(460, 196, r'area of each square \(= r_i^2\)', 'pt h') + M(460, 222, rf'their mean: {nums["resid"]["mse"]:.3f}', 'pt') + '</g></g>')
g.append(M(P(6.6, 0)[0], OY + 22, r'\(x\)', 'lbl', 'end') + M(OX - 10, OY - 3.3 * U, r'\(y\)', 'lbl', 'end'))
g.append('</svg>'); out['resid'] = ''.join(g)

# ---- E. why squares: a line plus Gaussian noise ----
rng = np.random.default_rng(7)
gx = rng.uniform(0.5, 9.5, 46); sig = 0.85; gy = 0.7 * gx + 1.2 + rng.normal(0, sig, 46)
OX, OY, SX, SY = 50, 270, 56, 26
P = lambda X, Y: (OX + X * SX, OY - Y * SY)
g = ['<svg class="fig big" viewBox="0 0 640 300" role="img" aria-label="Points scattered around a straight line. At four places along the line a bell curve is drawn sideways: the spread of y around the line is the same normal distribution everywhere.">']
g.append(f'<line class="axis" x1="{OX}" y1="{OY}" x2="{OX + 10 * SX}" y2="{OY}"/><line class="axis" x1="{OX}" y1="{OY}" x2="{OX}" y2="{OY - 9.6 * SY}"/>')
for xc in (2, 4, 6, 8):
    mu = 0.7 * xc + 1.2; ys = np.linspace(mu - 3 * sig, mu + 3 * sig, 41); d = np.exp(-0.5 * ((ys - mu) / sig) ** 2)
    pts = ' '.join(f'{f(P(xc, v)[0] + 52 * dd)},{f(P(xc, v)[1])}' for v, dd in zip(ys, d))
    base = P(xc, ys[0]), P(xc, ys[-1])
    g.append(f'<g class="f"><g class="p-teal"><path class="pf" d="M{f(base[0][0])},{f(base[0][1])} L{pts} L{f(base[1][0])},{f(base[1][1])} z" style="fill-opacity:.5;stroke-width:1.6"/>'
             f'<line class="ps" x1="{f(base[0][0])}" y1="{f(base[0][1])}" x2="{f(base[1][0])}" y2="{f(base[1][1])}" style="stroke-width:1;stroke-dasharray:3 3"/></g></g>')
l1, l2 = P(0, 1.2), P(10, 8.2)
g.append(f'<g class="p-purple"><line class="ps" x1="{f(l1[0])}" y1="{f(l1[1])}" x2="{f(l2[0])}" y2="{f(l2[1])}" style="stroke-width:3"/></g>')
g.append('<g class="p-blue">' + ''.join(f'<circle class="pd" cx="{f(P(a, b)[0])}" cy="{f(P(a, b)[1])}" r="4.5" style="fill-opacity:.85"/>' for a, b in zip(gx, gy)) + '</g>')
g.append('<g class="p-purple">' + M(P(10, 8.2)[0] - 4, P(10, 8.2)[1] - 14, r'\(wx + b\)', 'pt h', 'end') + '</g>')
g.append('<g class="p-teal">' + M(70, 28, r'\(y = wx + b + \varepsilon,\quad \varepsilon \sim \mathcal{N}(0, \sigma^2)\)', 'pt h') + '</g>')
g.append(M(OX + 10 * SX, OY + 22, r'\(x\)', 'lbl', 'end') + M(OX - 10, OY - 9.4 * SY, r'\(y\)', 'lbl', 'end'))
g.append('</svg>'); out['gauss'] = ''.join(g)

# ---- F. two ways to the bottom: closed form vs gradient descent, on the course's 40 points ----
X2 = np.column_stack([CX, np.ones_like(CX)]); H = X2.T @ X2 / len(CX)
wst, bst = lsq(CX, CY); Lst = float(np.mean((wst * CX + bst - CY) ** 2))
lam, V = np.linalg.eigh(H)
start = np.array([0.3, 2.6]); eta = 0.12; th = start.copy(); path = [th.copy()]
for _ in range(400):
    th = th - eta * 2 * H @ (th - np.array([wst, bst])); path.append(th.copy())
path = np.array(path); Lpath = [float(np.mean((p[0] * CX + p[1] - CY) ** 2)) for p in path]
n_close = int(np.argmax(np.array(Lpath) - Lst < 0.01 * (Lpath[0] - Lst)))
nums['twoways'] = dict(w=round(wst, 3), b=round(bst, 3), mse=round(Lst, 3), eta=eta, steps_to_1pct=n_close, lam=[round(v, 3) for v in lam])
OX, OY = 70, 262; SX, SY = 165, 70           # w in [0, 3.3], b in [-0.8, 3.0]
P = lambda w_, b_: (OX + w_ * SX, OY - (b_ + 0.8) * SY)
g = ['<svg class="fig big" viewBox="0 0 640 296" role="img" aria-label="Contour lines of the mean squared error over the slope w and the intercept b: long thin ellipses around the minimum. The closed form jumps straight to the minimum; gradient descent zigzags toward it in many small steps.">']
g.append('<defs><clipPath id="c41-clip"><rect x="70" y="10" width="560" height="252"/></clipPath></defs>')
g.append('<g clip-path="url(#c41-clip)"><g class="p-slate">')
for c in (0.05, 0.2, 0.6, 1.5, 3.5, 7, 13):
    t = np.linspace(0, 2 * np.pi, 160); E = V @ np.vstack([np.sqrt(c / lam[0]) * np.cos(t), np.sqrt(c / lam[1]) * np.sin(t)])
    g.append('<path class="ps" style="stroke-width:1.1;opacity:.55" d="M' + ' L'.join(f'{f(P(wst + a, bst + b)[0])},{f(P(wst + a, bst + b)[1])}' for a, b in E.T) + ' z"/>')
g.append('</g></g>')
g.append(f'<line class="axis" x1="{OX}" y1="{OY}" x2="{OX + 3.3 * SX}" y2="{OY}"/><line class="axis" x1="{OX}" y1="{OY}" x2="{OX}" y2="10"/>')
for v in (0, 1, 2, 3): g.append(text(P(v, -0.8)[0], OY + 16, str(v), 'sm', 'middle'))
for v in (0, 1, 2, 3): g.append(text(OX - 8, P(0, v)[1] + 4, str(v), 'sm', 'end'))
g.append(M(OX + 3.3 * SX, OY + 30, r'slope \(w\)', '', 'end') + M(OX - 8, 18, r'\(b\)', 'lbl', 'end'))
s0 = P(*start); s1 = P(wst, bst)
g.append(f'<g class="p-slate"><circle class="pd" cx="{f(s0[0])}" cy="{f(s0[1])}" r="6"/></g>' + M(s0[0] + 10, s0[1] - 6, 'start', 'sm'))
g.append(f'<g class="f"><g class="p-gold">' + arrow(s0[0], s0[1], s1[0], s1[1], 'ps', 3.2, 12) + M((s0[0] + s1[0]) / 2 - 14, (s0[1] + s1[1]) / 2 + 26, 'closed form: one jump', 'pt h', 'end') + '</g></g>')
pp = path[:160]
g.append('<g class="f"><g class="p-blue"><path class="ps" style="stroke-width:1.8" d="M' + ' L'.join(f'{f(P(*p)[0])},{f(P(*p)[1])}' for p in pp) + '"/>'
         + ''.join(f'<circle class="pd" cx="{f(P(*p)[0])}" cy="{f(P(*p)[1])}" r="2.6"/>' for p in pp[:40:2]) + M(P(*path[6])[0] + 12, P(*path[6])[1] + 30, 'gradient descent: many small steps', 'pt h') + '</g></g>')
g.append(f'<g class="p-rose"><path class="pd" d="{"M" + " L".join(f"{f(s1[0] + 10 * math.cos(a))},{f(s1[1] + 10 * math.sin(a))}" for a in [(-90 + 72 * i) * math.pi / 180 if i % 2 == 0 else 0 for i in range(1)])}"/></g>')
star = ' L'.join(f'{f(s1[0] + (10 if i % 2 == 0 else 4.2) * math.cos(math.radians(-90 + 36 * i)))},{f(s1[1] + (10 if i % 2 == 0 else 4.2) * math.sin(math.radians(-90 + 36 * i)))}' for i in range(10))
g[-1] = f'<g class="p-rose"><path class="pd" d="M{star} z"/>' + M(s1[0] + 14, s1[1] + 24, rf'minimum \(({wst:.2f},\ {bst:.2f})\)', 'pt h') + '</g>'
g.append('</svg>'); out['twoways'] = ''.join(g)

# ---- G. the centroid and the covariance: signed rectangles ----
rng = np.random.default_rng(4)
cx = np.array([1.0, 1.8, 2.6, 3.4, 4.3, 5.1, 5.9, 6.8]); cy = 0.75 * cx + 1.0 + rng.normal(0, 1.1, 8)
xb, yb = cx.mean(), cy.mean(); prod = (cx - xb) * (cy - yb); cw, cb = lsq(cx, cy)
nums['centroid'] = dict(xbar=round(xb, 3), ybar=round(yb, 3), pos=round(float(prod[prod > 0].sum()), 3), neg=round(float(-prod[prod < 0].sum()), 3),
                        sxy=round(float(prod.sum()), 3), sxx=round(float(np.sum((cx - xb) ** 2)), 3), w=round(cw, 3), b=round(cb, 3))
OX, OY, U = 50, 272, 34
P = lambda X, Y: (OX + X * U, OY - Y * U)
g = ['<svg class="fig big" viewBox="0 0 640 300" role="img" aria-label="Eight points and dashed lines through their mean point. Each point spans a rectangle with the mean point: teal when the point is up-right or down-left of the mean (a positive product), rose otherwise. The least-squares line passes through the mean point.">']
g.append(f'<line class="axis" x1="{OX}" y1="{OY}" x2="{OX + 7.8 * U}" y2="{OY}"/><line class="axis" x1="{OX}" y1="{OY}" x2="{OX}" y2="{OY - 7.6 * U}"/>')
for a, b, p in zip(cx, cy, prod):
    q0, q1 = P(min(a, xb), max(b, yb)), P(max(a, xb), min(b, yb))
    g.append(f'<g class="f"><g class="{"p-teal" if p > 0 else "p-rose"}"><rect class="pf" x="{f(q0[0])}" y="{f(q0[1])}" width="{f(q1[0] - q0[0])}" height="{f(q1[1] - q0[1])}" style="fill-opacity:.45;stroke-width:1.2"/></g></g>')
c0 = P(xb, yb)
g.append(f'<g class="p-slate"><line class="ps" x1="{f(c0[0])}" y1="{OY}" x2="{f(c0[0])}" y2="{f(OY - 7.6 * U)}" style="stroke-width:1.3;stroke-dasharray:5 4"/><line class="ps" x1="{OX}" y1="{f(c0[1])}" x2="{f(OX + 7.8 * U)}" y2="{f(c0[1])}" style="stroke-width:1.3;stroke-dasharray:5 4"/></g>')
l1, l2 = P(0.2, cw * 0.2 + cb), P(7.6, cw * 7.6 + cb)
g.append(f'<g class="f"><g class="p-purple"><line class="ps" x1="{f(l1[0])}" y1="{f(l1[1])}" x2="{f(l2[0])}" y2="{f(l2[1])}" style="stroke-width:3"/></g></g>')
g.append('<g class="p-blue">' + ''.join(f'<circle class="pd" cx="{f(P(a, b)[0])}" cy="{f(P(a, b)[1])}" r="5.5"/>' for a, b in zip(cx, cy)) + '</g>')
g.append(f'<g class="p-gold"><circle class="pd" cx="{f(c0[0])}" cy="{f(c0[1])}" r="7"/></g>')
g.append('<g class="p-gold">' + M(c0[0] - 10, c0[1] - 12, r'\((\bar x, \bar y)\)', 'pt h', 'end') + '</g>')
d = nums['centroid']
g.append('<g class="p-teal">' + M(372, 60, rf'teal area: \(+{d["pos"]:.1f}\)', 'pt h') + '</g>')
g.append('<g class="p-rose">' + M(372, 88, rf'rose area: \(-{d["neg"]:.1f}\)', 'pt h') + '</g>')
g.append(M(372, 122, rf'\(\sum_i (x_i - \bar x)(y_i - \bar y) = {d["sxy"]:.1f}\)', 'ink', fs=15))
g.append(M(372, 152, rf'\(\sum_i (x_i - \bar x)^2 = {d["sxx"]:.1f}\)', 'ink', fs=15))
g.append('<g class="p-purple">' + M(372, 186, rf'slope \(w^\star = {d["sxy"]:.1f} / {d["sxx"]:.1f} = {d["w"]:.2f}\)', 'pt h') + '</g>')
g.append('</svg>'); out['centroid'] = ''.join(g)

# ---- H. the derivation as a flow (a recreation of the deck's arrows) ----
def mbox(x, y, w, h, col, content, fs=15, bold=False):
    st = 'stroke-width:2.6' if bold else 'stroke-width:1.5'
    return f'<g class="{col}"><rect class="{"pf" if True else ""}" x="{x}" y="{y}" width="{w}" height="{h}" rx="10" style="{st}"/></g>' + fo(x + 4, y, w - 8, h, content, fs)
g = ['<svg class="fig big xl" viewBox="0 0 640 372" role="img" aria-label="The derivation as a flow chart. Setting the derivative with respect to b to zero gives b equals y-bar minus w times x-bar. Setting the derivative with respect to w to zero, and substituting that b, gives w as covariance over variance.">']
g.append(mbox(20, 10, 270, 46, 'p-teal', r'\(\dfrac{\partial L}{\partial b} = 0\)'))
g.append(mbox(350, 10, 270, 46, 'p-blue', r'\(\dfrac{\partial L}{\partial w} = 0\)'))
g.append('<g class="f">' + '<g class="p-slate">' + arrow(155, 58, 155, 82, 'ps', 2) + '</g>' + mbox(20, 84, 270, 46, 'p-teal', r'\(\sum_i (w x_i + b - y_i) = 0\)', 14)
         + '<g class="p-slate">' + arrow(155, 132, 155, 156, 'ps', 2) + '</g>' + mbox(20, 158, 270, 50, 'p-gold', r'\(b = \bar y - w\,\bar x\)', 17, True) + '</g>')
g.append('<g class="f">' + '<g class="p-slate">' + arrow(485, 58, 485, 82, 'ps', 2) + '</g>' + mbox(350, 84, 270, 46, 'p-blue', r'\(\sum_i (w x_i + b - y_i)\,x_i = 0\)', 14) + '</g>')
g.append('<g class="f">' + '<g class="p-gold">' + arrow(292, 183, 420, 236, 'ps', 2.2) + M(330, 183, 'substitute', 'pt sm') + '</g>'
         + '<g class="p-slate">' + arrow(485, 132, 485, 222, 'ps', 2) + '</g>' + mbox(350, 224, 270, 50, 'p-blue', r'\(w \sum_i (x_i - \bar x)\,x_i = \sum_i (y_i - \bar y)\,x_i\)', 13.5) + '</g>')
g.append('<g class="f">' + '<g class="p-slate">' + arrow(485, 276, 485, 296, 'ps', 2) + '</g>'
         + mbox(330, 298, 310, 70, 'p-gold', r'\(w^\star = \dfrac{\sum_i (x_i - \bar x)(y_i - \bar y)}{\sum_i (x_i - \bar x)^2}\)', 16, True)
         + fo(20, 300, 290, 66, r'Replace the last \(x_i\) by \(x_i - \bar x\): both sides gain a multiple of \(\sum_i (x_i - \bar x) = 0\), so nothing changes.', 12.5, 'ink2', 'left') + '</g>')
g.append('</svg>'); out['derive'] = ''.join(g)

# ---- I. the design matrix: shapes ----
g = ['<svg class="fig big" viewBox="0 0 640 286" role="img" aria-label="The matrix X has one row per example: a column of ones, then one column per feature. X times the parameter vector (b, w1, ..., wd) gives the column of predictions, one per example.">']
cw_, ch_ = 50, 34; x0, y0 = 108, 46
cells = [[r'\(1\)', r'\(x_{11}\)', r'\(x_{12}\)', r'\(\cdots\)', r'\(x_{1d}\)'], [r'\(1\)', r'\(x_{21}\)', r'\(x_{22}\)', r'\(\cdots\)', r'\(x_{2d}\)'],
         [r'\(\vdots\)', r'\(\vdots\)', r'\(\vdots\)', '', r'\(\vdots\)'], [r'\(1\)', r'\(x_{n1}\)', r'\(x_{n2}\)', r'\(\cdots\)', r'\(x_{nd}\)']]
for i, row in enumerate(cells):
    for j, c in enumerate(row):
        col = 'p-gold' if j == 0 else 'p-blue'
        g.append(f'<g class="{col}"><rect class="pf" x="{x0 + j * cw_}" y="{y0 + i * ch_}" width="{cw_ - 3}" height="{ch_ - 3}" rx="4" style="stroke-width:1.2"/></g>' + fo(x0 + j * cw_, y0 + i * ch_, cw_ - 3, ch_ - 3, c, 13))
g.append('<g class="p-gold">' + text(x0 + 24, y0 - 10, 'bias', 'pt sm', 'middle') + '</g><g class="p-blue">' + text(x0 + 3.0 * cw_, y0 - 10, 'features', 'pt sm', 'middle') + '</g>')
for i, lab in [(0, 'example 1'), (1, 'example 2'), (3, 'example n')]: g.append(text(x0 - 10, y0 + i * ch_ + 21, lab, 'sm', 'end'))
g.append(M(x0 + 2.5 * cw_, y0 + 4 * ch_ + 26, r'\(X\): \(n \times (d+1)\)', 'h', 'middle'))
g.append(text(x0 + 5 * cw_ + 18, y0 + 2 * ch_ + 6, '×', 'h', 'middle'))
wx = x0 + 5 * cw_ + 36
for i, c in enumerate([r'\(b\)', r'\(w_1\)', r'\(w_2\)', r'\(\vdots\)', r'\(w_d\)']):
    g.append(f'<g class="p-teal"><rect class="pf" x="{wx}" y="{y0 - 10 + i * 30}" width="44" height="27" rx="4" style="stroke-width:1.2"/></g>' + fo(wx, y0 - 10 + i * 30, 44, 27, c, 13))
g.append(M(wx + 22, y0 + 4 * ch_ + 26, r'\(\mathbf{w}\): \((d+1) \times 1\)', 'h', 'middle'))
g.append(text(wx + 84, y0 + 2 * ch_ + 6, '=', 'h', 'middle'))
yx = wx + 112
for i, c in enumerate([r'\(\hat y_1\)', r'\(\hat y_2\)', r'\(\vdots\)', r'\(\hat y_n\)']):
    g.append(f'<g class="p-purple"><rect class="pf" x="{yx}" y="{y0 + i * ch_}" width="48" height="{ch_ - 3}" rx="4" style="stroke-width:1.2"/></g>' + fo(yx, y0 + i * ch_, 48, ch_ - 3, c, 13))
g.append(M(yx + 24, y0 + 4 * ch_ + 26, r'\(\hat{\mathbf y}\): \(n \times 1\)', 'h', 'middle'))
g.append('<g class="f"><g class="p-slate">' + M(320, 270, r'row \(i\) of \(X\) times \(\mathbf{w}\) is \(b + w_1 x_{i1} + \dots + w_d x_{id} = \hat y_i\)', 'pt', 'middle') + '</g></g>')
g.append('</svg>'); out['design'] = ''.join(g)

# ---- J. two features: a plane through points in 3-D (a recreation of the deck's plane figure) ----
rng = np.random.default_rng(9)
n3 = 30; X1, X2_ = rng.uniform(0, 1, n3), rng.uniform(0, 1, n3); Y3 = 1.0 + 1.6 * X1 + 1.0 * X2_ + rng.normal(0, 0.38, n3)
A3 = np.column_stack([np.ones(n3), X1, X2_]); c3 = np.linalg.lstsq(A3, Y3, rcond=None)[0]
nums['plane'] = dict(b=round(c3[0], 3), w1=round(c3[1], 3), w2=round(c3[2], 3), mse=round(float(np.mean((A3 @ c3 - Y3) ** 2)), 4))
def Q0(a, b, c):   # oblique projection: x1 to the lower right, x2 to the upper right, y up
    return (a * 300 + b * 190, a * 52 - b * 92 - c * 52)
_pts = [Q0(a, b, c) for a, b, c in [(0, 0, 0), (1.15, 0, 0), (0, 1.15, 0), (0, 0, 4.6)]] + [Q0(a, b, c) for a, b, c in zip(X1, X2_, Y3)]
_x0, _x1 = min(p[0] for p in _pts), max(p[0] for p in _pts); _y0, _y1 = min(p[1] for p in _pts), max(p[1] for p in _pts)
_s = min((600 - 60) / (_x1 - _x0), (300 - 30) / (_y1 - _y0))
def Q(a, b, c):
    u, v = Q0(a, b, c); return (60 + (u - _x0) * _s, 14 + (v - _y0) * _s)
g = ['<svg class="fig big" viewBox="0 0 640 312" role="img" aria-label="Points floating in three dimensions above and below a tilted plane, the least-squares fit for two features. A vertical stick joins each point to the plane.">']
o = Q(0, 0, 0)
for (a, b, c, lab) in [(1.15, 0, 0, r'\(x_1\)'), (0, 1.15, 0, r'\(x_2\)'), (0, 0, 4.6, r'\(y\)')]:
    e = Q(a, b, c); g.append('<g class="p-slate">' + arrow(o[0], o[1], e[0], e[1], 'ps', 1.8) + '</g>' + M(e[0] + 8, e[1] + 4, lab, 'lbl'))
pl = lambda a, b: c3[0] + c3[1] * a + c3[2] * b
res = Y3 - A3 @ c3
def stem(i):
    p, q = Q(X1[i], X2_[i], Y3[i]), Q(X1[i], X2_[i], pl(X1[i], X2_[i]))
    return f'<line class="ps" x1="{f(p[0])}" y1="{f(p[1])}" x2="{f(q[0])}" y2="{f(q[1])}" style="stroke-width:1.3"/><circle class="pd" cx="{f(p[0])}" cy="{f(p[1])}" r="5"/>'
g.append('<g class="p-rose" style="opacity:.75">' + ''.join(stem(i) for i in range(n3) if res[i] < 0) + '</g>')
corners = [Q(0, 0, pl(0, 0)), Q(1, 0, pl(1, 0)), Q(1, 1, pl(1, 1)), Q(0, 1, pl(0, 1))]
grid = ''.join(f'<line class="ps" x1="{f(Q(t, 0, pl(t, 0))[0])}" y1="{f(Q(t, 0, pl(t, 0))[1])}" x2="{f(Q(t, 1, pl(t, 1))[0])}" y2="{f(Q(t, 1, pl(t, 1))[1])}" style="stroke-width:.8;opacity:.7"/>'
               f'<line class="ps" x1="{f(Q(0, t, pl(0, t))[0])}" y1="{f(Q(0, t, pl(0, t))[1])}" x2="{f(Q(1, t, pl(1, t))[0])}" y2="{f(Q(1, t, pl(1, t))[1])}" style="stroke-width:.8;opacity:.7"/>' for t in np.linspace(0, 1, 6))
g.append('<g class="p-teal"><path class="pf" style="fill-opacity:.78;stroke-width:1.6" d="M' + ' L'.join(f'{f(a)},{f(b)}' for a, b in corners) + ' z"/>' + grid + '</g>')
g.append('<g class="p-rose">' + ''.join(stem(i) for i in range(n3) if res[i] >= 0) + '</g>')
g.append('<g class="p-teal">' + M(632, 292, rf'\(\hat y = {c3[0]:.2f} + {c3[1]:.2f}\,x_1 + {c3[2]:.2f}\,x_2\)', 'pt h', 'end') + '</g>')
g.append('</svg>'); out['plane'] = ''.join(g)

# ---- K. least squares as a projection ----
g = ['<svg class="fig big" viewBox="0 0 640 264" role="img" aria-label="The vector y above a plane, the column space of X. Its shadow on the plane is the prediction X w-star, and the residual joins the two at a right angle to the plane.">']
g.append('<g class="p-slate"><path class="pf" d="M60,226 L430,226 L590,128 L220,128 z" style="fill-opacity:.6;stroke-width:1.4"/></g>')
g.append(M(70, 250, r'column space of \(X\): every possible \(X\mathbf{w}\)', 'sm'))
g.append('<g class="p-purple">' + arrow(200, 200, 420, 166, 'ps', 3.2, 13) + M(318, 204, r'\(\hat{\mathbf y} = X\mathbf{w}^\star\)', 'pt h') + '</g>')
g.append('<g class="p-blue">' + arrow(200, 200, 420, 36, 'ps', 3.2, 13) + M(396, 28, r'\(\mathbf{y}\)', 'pt lbl', 'end') + '</g>')
g.append('<g class="f"><g class="p-rose"><line class="ps" x1="420" y1="166" x2="420" y2="40" style="stroke-width:2.6;stroke-dasharray:6 4"/><path class="ps" d="M407,168 L407,154 L420,152" style="stroke-width:1.6"/>'
         + M(432, 96, r'residual \(\mathbf{y} - X\mathbf{w}^\star\)', 'pt h') + M(432, 120, r'perpendicular to every column of \(X\)', 'pt sm') + '</g></g>')
g.append('</svg>'); out['proj'] = ''.join(g)

# ---- L. R²: variation around the mean vs. around the line (same 8 points as the centroid figure) ----
sst = float(np.sum((cy - yb) ** 2)); ssr = float(np.sum((cw * cx + cb - cy) ** 2)); r2 = 1 - ssr / sst
nums['r2'] = dict(sst=round(sst, 3), ssr=round(ssr, 3), r2=round(r2, 3), check=round(float(np.corrcoef(cx, cy)[0, 1] ** 2), 3))
g = ['<svg class="fig big" viewBox="0 0 640 286" role="img" aria-label="Two panels with the same eight points. Left: gaps from each point to the horizontal line at the mean of y, the total variation. Right: gaps from each point to the least-squares line, the part left unexplained.">']
for p, (title, sub, col, fn) in enumerate([('around the mean', rf'\(\sum_i (y_i - \bar y)^2 = {sst:.1f}\)', 'p-slate', lambda a: yb),
                                           ('around the line', rf'\(\sum_i r_i^2 = {ssr:.1f}\)', 'p-purple', lambda a: cw * a + cb)]):
    OX, OY, U = 40 + p * 316, 232, 27
    P = lambda X, Y: (OX + X * U, OY - Y * U)
    g.append(f'<line class="axis" x1="{OX}" y1="{OY}" x2="{OX + 7.6 * U}" y2="{OY}"/><line class="axis" x1="{OX}" y1="{OY}" x2="{OX}" y2="{OY - 7.4 * U}"/>')
    l1, l2 = P(0.3, fn(0.3)), P(7.4, fn(7.4))
    g.append(f'<g class="{col}"><line class="ps" x1="{f(l1[0])}" y1="{f(l1[1])}" x2="{f(l2[0])}" y2="{f(l2[1])}" style="stroke-width:2.8"/></g>')
    g.append(f'<g class="{"f" if p else ""}"><g class="p-orange">' + ''.join(f'<line class="ps" x1="{f(P(a, b)[0])}" y1="{f(P(a, b)[1])}" x2="{f(P(a, fn(a))[0])}" y2="{f(P(a, fn(a))[1])}" style="stroke-width:2.6"/>' for a, b in zip(cx, cy)) + '</g></g>')
    g.append('<g class="p-blue">' + ''.join(f'<circle class="pd" cx="{f(P(a, b)[0])}" cy="{f(P(a, b)[1])}" r="4.8"/>' for a, b in zip(cx, cy)) + '</g>')
    g.append(f'<g class="{col}">' + text(OX + 3.8 * U, 18, title, 'pt h', 'middle') + '</g>' + M(OX + 3.8 * U, OY + 30, sub, 'ink', 'middle'))
g.append('<g class="f"><g class="p-green">' + M(320, 278, rf'\(R^2 = 1 - {ssr:.1f} / {sst:.1f} = {r2:.2f}\)', 'pt h', 'middle') + '</g></g>')
g.append('</svg>'); out['r2'] = ''.join(g)

# ---- numbers quoted in the text ----
xb3, yb3 = 2.0, 10 / 3; X3 = np.array([[1, 1], [1, 2], [1, 3.]]); y3 = np.array([2, 3, 5.])
nums['worked'] = dict(w=np.linalg.solve(X3.T @ X3, X3.T @ y3).round(4).tolist(), XtX=(X3.T @ X3).tolist(), Xty=(X3.T @ y3).tolist(),
                      mse=round(float(np.mean((X3 @ np.linalg.solve(X3.T @ X3, X3.T @ y3) - y3) ** 2)), 4), guess_mse=round(float(np.mean((np.array([2, 3, 4.]) - y3) ** 2)), 4))
nums['course'] = dict(w=round(wst, 3), b=round(bst, 3), mse=round(Lst, 3), r2=round(1 - np.sum((wst * CX + bst - CY) ** 2) / np.sum((CY - CY.mean()) ** 2), 3))
# covariance form on the plane data
Xc = np.column_stack([X1, X2_]); Xt = Xc - Xc.mean(0); yt = Y3 - Y3.mean()
Sxx, Sxy = Xt.T @ Xt / n3, Xt.T @ yt / n3; wv = np.linalg.solve(Sxx, Sxy)
nums['covform'] = dict(w=wv.round(3).tolist(), b=round(float(Y3.mean() - Xc.mean(0) @ wv), 3), matches=bool(np.allclose(wv, c3[1:])))
json.dump(out, open('fig41.json', 'w'))
print(json.dumps(nums, indent=1))
