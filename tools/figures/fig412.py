"""Section 4.12 figures (Chapter 1 layout). The topics come from the Deep Learning 2 deck, slides 101-110 (bias-variance
tradeoff) and 122-128 (overfitting and underfitting), and the Deep Learning 1 deck, slides 57-59 (decomposition, capacity,
curse of dimensionality), recreated with the section's own running example: y = sin(2 pi x) + noise, sigma = 0.3,
one point in each of n equal slices of [0, 1] (the same data as the c4bv and c4lc simulations).
  draws     four training sets from the same process, four different degree-3 fits (DL2 104)
  targets   the four bias/variance targets, drawn with palette colors
  pile1     twenty straight-line fits, their average, and bias^2 / variance / noise bars (DL2 106, 125)
  pile9     the same for degree 9 (DL2 107, 126)
  moves     variance against training-set size for the line and degree 9; bias^2 stays flat (DL2 108)
  head      the identity in words, test error = bias^2 + variance + noise, in the colors of the bar charts
  ucurve    the U-shaped curve as a smooth SCHEMATIC (bias^2, variance, noise floor, their sum, training error, zones,
            sweet spot); the per-degree numbers for the notes are still computed below (R) (DL2 102, 109, 128)
  capacity  low and high capacity in four model families on one training set (DL1 58)
  curse     side of a cube holding 1% of the data, farthest/nearest distance ratio, and ball/cube volume, against d (DL1 58, 59)
  grid      underfit / good fit / overfit for regression, classification and loss against epochs, computed (DL2 124)
  diag      target, training and validation error for three cases, with avoidable bias and gap marked (DL2 124)
  lc        learning curves against n for the line and degree 9, computed
Every number is computed here. The n = 25 bias^2 and variance of each degree come from ONE run (R below, 2,000 training
sets, seed 0): the piles, the more-data chart and the notes all quote it, printed by fv().
    cd tools/figures && uv run --no-project --python 3.12 --with numpy==1.26.4 python fig412.py
Writes fig412.json and prints the numbers quoted in the section text."""
import json, math
import numpy as np
from svgkit import f, text
out, nums = {}, {}
HALO = 'paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round'
SIG = 0.3
truth = lambda x: np.sin(2 * np.pi * x)
GX = (np.arange(200) + 0.5) / 200                       # test inputs, uniform on [0, 1]

def legendre(x, deg):
    t = 2 * np.asarray(x) - 1; P = [np.ones_like(t)]
    if deg >= 1: P.append(t)
    for k in range(2, deg + 1): P.append(((2 * k - 1) * t * P[-1] - (k - 1) * P[-2]) / k)
    return np.stack(P, 1)
def sample(rng, n, sigma=SIG):
    x = (np.arange(n) + rng.uniform(size=n)) / n
    return x, truth(x) + sigma * rng.normal(size=n)
def polyfit(x, y, deg, lam=0.0):
    A = legendre(x, deg)
    if lam: return np.linalg.solve(A.T @ A + lam * np.eye(deg + 1), A.T @ y)
    return np.linalg.lstsq(A, y, rcond=None)[0]
def polyeval(c, x): return legendre(x, len(c) - 1) @ c
def bv(deg, n, sigma=SIG, K=2000, seed=0):
    rng = np.random.default_rng(seed); P = np.empty((K, GX.size)); tr = np.empty(K)
    for k in range(K):
        x, y = sample(rng, n, sigma); c = polyfit(x, y, deg); P[k] = polyeval(c, GX); tr[k] = np.mean((polyeval(c, x) - y) ** 2)
    m = P.mean(0); b2 = float(np.mean((m - truth(GX)) ** 2)); v = float(np.mean(P.var(0)))
    return dict(bias2=b2, var=v, noise=sigma ** 2, total=b2 + v + sigma ** 2, train=float(tr.mean()), P=P)

class Ax:
    """Maps data to a pixel rectangle (separate x and y scales, optional log x)."""
    def __init__(s, px, py, pw, ph, x0, x1, y0, y1, logx=False):
        s.px, s.py, s.pw, s.ph, s.x0, s.x1, s.y0, s.y1, s.logx = px, py, pw, ph, x0, x1, y0, y1, logx
    def X(s, u):
        if s.logx: return s.px + (math.log(u) - math.log(s.x0)) / (math.log(s.x1) - math.log(s.x0)) * s.pw
        return s.px + (u - s.x0) / (s.x1 - s.x0) * s.pw
    def Y(s, v): return s.py + s.ph - (min(max(v, s.y0), s.y1) - s.y0) / (s.y1 - s.y0) * s.ph
    def frame(s): return f'<rect x="{f(s.px)}" y="{f(s.py)}" width="{f(s.pw)}" height="{f(s.ph)}" rx="4" style="fill:var(--surface);stroke:var(--line)"/>'
    def axes(s): return (f'<line class="axis" x1="{f(s.px)}" y1="{f(s.py + s.ph)}" x2="{f(s.px + s.pw)}" y2="{f(s.py + s.ph)}"/>'
                         f'<line class="axis" x1="{f(s.px)}" y1="{f(s.py + s.ph)}" x2="{f(s.px)}" y2="{f(s.py)}"/>')
    def path(s, xs, ys): return ''.join(('L' if i else 'M') + f'{f(s.X(a))},{f(s.Y(b))}' for i, (a, b) in enumerate(zip(xs, ys)))
def curve(A, xs, ys, col, w=2.4, extra=''): return f'<g class="{col}"><path class="ps" d="{A.path(xs, ys)}" style="fill:none;stroke-width:{w}{extra}"/></g>'
def dashed(A, xs, ys, w=1.8): return f'<path d="{A.path(xs, ys)}" style="fill:none;stroke:var(--ink-2);stroke-width:{w};stroke-dasharray:6 5"/>'
def pts(A, xs, ys, col, r=3.6): return f'<g class="{col}">' + ''.join(f'<circle class="pd" cx="{f(A.X(a))}" cy="{f(A.Y(b))}" r="{r}" style="stroke:var(--surface);stroke-width:.8"/>' for a, b in zip(xs, ys)) + '</g>'
FX = np.linspace(0, 1, 121)
def fv(v): return f'{v:.4f}' if v < 0.01 else f'{v:.3f}'     # one format for every bias^2 / variance quoted anywhere

# =============== 0. the identity in words, for the opening slide ===============
TERMS = [('Test error', 'p-teal', None), ('=', None, None), ('bias²', 'p-gold', ['error from too-simple', 'assumptions']), ('+', None, None),
         ('variance', 'p-purple', ['error from sensitivity', 'to the training set']), ('+', None, None), ('noise', 'p-slate', ['irreducible: chance', 'in the labels'])]
XS = [72, 160, 240, 322, 404, 486, 566]
g = ['<svg class="fig c4-h9" viewBox="0 0 640 92" style="max-height:4.5em" role="img" aria-label="Test error equals bias squared plus variance plus noise. Bias squared: error from too-simple assumptions. Variance: error from sensitivity to the training set. Noise: irreducible chance in the labels.">']
for (w, col, gl), x in zip(TERMS, XS):
    t = text(x, 32, w, 'pt h' if col else 'h', 'middle', ' style="font-size:27px"')
    if gl: t += ''.join(text(x, 58 + 16 * i, line, 'pt', 'middle', ' style="font-size:12.5px;font-weight:600"') for i, line in enumerate(gl))
    g.append(f'<g class="{col}">{t}</g>' if col else t)
g.append('</svg>'); out['head'] = ''.join(g)

# =============== A. one training set is one draw (DL2 104) ===============
rng = np.random.default_rng(3)
cols = ['p-blue', 'p-teal', 'p-gold', 'p-purple']
g = ['<svg class="fig big c4-h16" viewBox="0 2 640 194" role="img" aria-label="Four panels. Each shows a different random training set of 25 points drawn from the same dashed sine curve plus noise, and the degree-3 polynomial fitted to it. The four fitted curves differ from each other and from the dashed curve.">']
fits3 = []
for k in range(4):
    A = Ax(6 + k * 159, 26, 150, 150, 0, 1, -1.7, 1.7)
    x, y = sample(rng, 25); c = polyfit(x, y, 3); fits3.append(polyeval(c, FX))
    blk = A.frame() + dashed(A, FX, truth(FX)) + pts(A, x, y, 'p-slate', 2.6) + curve(A, FX, fits3[-1], cols[k], 2.6)
    blk += f'<g class="{cols[k]}">' + text(A.px + A.pw / 2, 18, f'training set {k + 1}', 'pt h', 'middle', ' style="font-size:13.5px"') + '</g>'
    g.append(blk if k == 0 else f'<g class="f">{blk}</g>')
g.append(text(320, 192, 'dashed: the true f(x), the same in every panel.  Points: the sample.  Color: the fitted model', 'sm', 'middle'))
g.append('</svg>'); out['draws'] = ''.join(g)

# =============== B. targets, recolored ===============
rng = np.random.default_rng(7)
g = ['<svg class="fig big c4-h13" viewBox="0 0 640 170" role="img" aria-label="Four targets. Low bias and low variance: hits clustered on the centre. Low bias and high variance: hits scattered around the centre. High bias and low variance: a tight cluster away from the centre. High bias and high variance: hits scattered and off centre.">']
for k, (bx, by, sp, col, l1, l2) in enumerate([(0, 0, 4, 'p-teal', 'low bias', 'low variance'), (0, 0, 17, 'p-blue', 'low bias', 'high variance'),
                                                 (26, -20, 4, 'p-gold', 'high bias', 'low variance'), (24, -16, 17, 'p-rose', 'high bias', 'high variance')]):
    cx, cy = 82 + k * 158, 60
    s = ''.join(f'<circle cx="{cx}" cy="{cy}" r="{r}" style="fill:none;stroke:var(--line);stroke-width:1.6"/>' for r in (50, 34, 18))
    s += f'<circle cx="{cx}" cy="{cy}" r="3.6" style="fill:var(--ink)"/>'
    d = rng.normal(0, sp, (9, 2))
    s += f'<g class="{col}">' + ''.join(f'<circle class="pd" cx="{f(cx + bx + a)}" cy="{f(cy + by + b)}" r="4.4" style="stroke:var(--surface);stroke-width:.8"/>' for a, b in d)
    s += text(cx, 134, l1, 'pt h', 'middle', ' style="font-size:13.5px"') + text(cx, 152, l2, 'pt h', 'middle', ' style="font-size:13.5px"') + '</g>'
    g.append(s if k == 0 else f'<g class="f">{s}</g>')
g.append('</svg>'); out['targets'] = ''.join(g)

# =============== C, D. piles for degree 1 and degree 9 (DL2 106, 107, 125, 126) ===============
R = {d: bv(d, 25) for d in range(0, 11)}
def pile(deg, col, label, aria):
    r = R[deg]
    g = [f'<svg class="fig big c4-h15" viewBox="0 0 640 236" role="img" aria-label="{aria}">']
    A = Ax(8, 12, 380, 212, 0, 1, -1.8, 1.8)
    g.append(A.frame() + ''.join(curve(A, GX, r['P'][k], col, 1.2, ';opacity:.35') for k in range(20)))
    g.append(curve(A, GX, r['P'].mean(0), col, 3.6) + dashed(A, FX, truth(FX), 2.4))      # the truth on top, so it stays visible
    g.append(f'<g class="{col}">' + text(20, 32, label, 'pt h', 'start', f' style="font-size:14px;{HALO}"') + '</g>')
    g.append(text(20, 214, 'thin: 20 fits · thick: their average · dashed: the truth', 'sm', 'start', f' style="{HALO}"'))
    B = Ax(430, 40, 200, 140, 0, 3, 0, 0.25)
    g.append('<g class="f">' + text(530, 22, 'error terms (2,000 training sets)', 'h', 'middle', ' style="font-size:13px"'))
    g.append(f'<line x1="{B.px - 6}" y1="{f(B.Y(0))}" x2="{B.px + B.pw}" y2="{f(B.Y(0))}" style="stroke:var(--ink-2);stroke-width:1.2"/>')
    for i, (key, nm, c2) in enumerate([('bias2', 'bias²', 'p-gold'), ('var', 'variance', 'p-purple'), ('noise', 'noise', 'p-slate')]):
        v = r[key]; x = B.px + 10 + i * 64; y = B.Y(v)
        g.append(f'<g class="{c2}"><rect class="pf" x="{x}" y="{f(y)}" width="50" height="{f(B.Y(0) - y)}" style="stroke-width:1.6"/>'
                 + text(x + 25, y - 6, fv(v), 'pt h', 'middle', ' style="font-size:13px"') + text(x + 25, B.Y(0) + 16, nm, 'pt h', 'middle', ' style="font-size:12.5px"') + '</g>')
    g.append(text(530, 214, f'training error {r["train"]:.3f}', 'sm', 'middle') + text(530, 230, f'test error {r["total"]:.3f}', 'h', 'middle', ' style="font-size:13px"') + '</g>')
    g.append('</svg>')
    return ''.join(g)
out['pile1'] = pile(1, 'p-blue', 'straight line: every fit is wrong the same way',
                    'Twenty straight-line fits, each to its own training set of 25 points from the dashed sine curve. The lines nearly coincide and their average misses the curve. Bars: squared bias ' + f"{fv(R[1]['bias2'])}, variance {fv(R[1]['var'])}, noise 0.09.")
out['pile9'] = pile(9, 'p-rose', 'degree 9: right on average, wild one by one',
                    'Twenty degree-9 polynomial fits, each to its own training set of 25 points. They disagree strongly with each other, but their average lies on the dashed sine curve. Bars: squared bias ' + f"{fv(R[9]['bias2'])}, variance {fv(R[9]['var'])}, noise 0.09.")

# =============== E. what moves each term: n (DL2 108) ===============
NS = [25, 50, 100, 200]
V = {d: [R[d] if n == 25 else bv(d, n, seed=10 + n) for n in NS] for d in (1, 9)}     # n = 25 is the same run as the piles
g = ['<svg class="fig big c4-h14" viewBox="0 0 640 230" role="img" aria-label="Variance against training-set size on log scales, for the straight line and the degree-9 polynomial. Both fall by about half each time the data double. The squared bias of the straight line stays flat at ' + fv(R[1]['bias2']) + '.">']
A = Ax(62, 8, 440, 188, 20, 240, 0.0006, 0.4, logx=True)
def ly(v): return A.py + A.ph - (math.log10(v) - math.log10(A.y0)) / (math.log10(A.y1) - math.log10(A.y0)) * A.ph
g.append(A.axes())
for v in (0.001, 0.01, 0.1):
    g.append(f'<line x1="{A.px}" y1="{f(ly(v))}" x2="{A.px + A.pw}" y2="{f(ly(v))}" style="stroke:var(--line);stroke-width:1"/>' + text(A.px - 6, ly(v) + 4, f'{v:g}', 'sm', 'end'))
for n in NS: g.append(text(A.X(n), A.py + A.ph + 16, str(n), 'sm', 'middle'))
g.append(text(A.px + A.pw / 2, 228, 'training-set size n (doubling)', 'sm', 'middle'))
g.append(f'<text class="sm" transform="translate(16,{f(A.py + A.ph / 2)}) rotate(-90)" text-anchor="middle">error (log scale)</text>')
def lpath(xs, ys): return ''.join(('L' if i else 'M') + f'{f(A.X(a))},{f(ly(b))}' for i, (a, b) in enumerate(zip(xs, ys)))
b1 = [r['bias2'] for r in V[1]]
g.append('<g class="p-gold"><path class="ps" d="' + lpath(NS, b1) + '" style="fill:none;stroke-width:2.6;stroke-dasharray:7 4"/>'
         + text(A.X(200) + 14, ly(b1[-1]) + 5, 'bias², line', 'pt h', 'start', ' style="font-size:13.5px"')
         + text(A.X(25), ly(b1[0]) - 9, 'bias² ' + fv(b1[0]) + ' at every n', 'pt h', 'start', f' style="font-size:13px;{HALO}"') + '</g>')
for d, col, lab in ((1, 'p-blue', 'variance, line'), (9, 'p-rose', 'variance, degree 9')):
    vs = [r['var'] for r in V[d]]
    s = f'<g class="{col}"><path class="ps" d="{lpath(NS, vs)}" style="fill:none;stroke-width:2.8"/>' + ''.join(f'<circle class="pd" cx="{f(A.X(n))}" cy="{f(ly(v))}" r="4.6"/>' for n, v in zip(NS, vs))
    s += ''.join(text(A.X(n), ly(v) - 10, fv(v), 'pt h', 'middle', f' style="font-size:12.5px;{HALO}"') for n, v in zip(NS, vs))
    s += text(A.X(200) + 14, ly(vs[-1]) + 5, lab, 'pt h', 'start', ' style="font-size:13.5px"') + '</g>'
    g.append(f'<g class="f">{s}</g>')
g.append('</svg>'); out['moves'] = ''.join(g)

# noise doubled at n = 25
N2 = {d: bv(d, 25, sigma=0.6, seed=77) for d in (1, 9)}

# =============== F. the U-curve: a smooth SCHEMATIC (DL2 102, 109, 128) ===============
# R (2,000 training sets per degree, n = 25) still gives the computed numbers quoted in the notes; the figure is a schematic
D = list(range(0, 11))
best = min(D, key=lambda d: R[d]['total'])
cc = np.linspace(0, 1, 201)
sb = 0.42 * np.exp(-4.6 * cc); sv = 0.01 * np.exp(3.9 * cc); sn = 0.09 + 0 * cc; st = sb + sv + sn; stt = 0.48 * np.exp(-3.2 * cc)
assert np.all(stt < st), 'schematic training error must stay below the test error'
ib = int(np.argmin(st)); cbest = cc[ib]
g = ['<svg class="fig big c4-h16" viewBox="0 0 640 262" role="img" aria-label="Schematic of error against model complexity. Squared bias falls, variance rises, the noise floor is flat, and their sum, the test error, is U-shaped with its lowest point at the sweet spot. Training error keeps falling. Left of the sweet spot is underfitting, right of it overfitting.">']
A = Ax(40, 30, 470, 196, 0, 1, 0, 0.62)
for x0, x1, col in ((0, cbest, 'p-gold'), (cbest, 1, 'p-purple')):
    g.append(f'<g class="{col}"><rect class="pd" x="{f(A.X(x0))}" y="{A.py}" width="{f(A.X(x1) - A.X(x0))}" height="{A.ph}" style="opacity:.09"/></g>')
g.append('<g class="p-gold">' + text(A.X(cbest) - 8, A.py - 10, '← underfitting: high bias', 'pt h', 'end', ' style="font-size:13.5px"') + '</g>')
g.append('<g class="p-purple">' + text(A.X(cbest) + 8, A.py - 10, 'overfitting: high variance →', 'pt h', 'start', ' style="font-size:13.5px"') + '</g>')
g.append(A.axes())
g.append(text(A.px + A.pw / 2, A.py + A.ph + 20, 'model complexity (capacity) →', 'sm', 'middle', ' style="font-size:12.5px"'))
g.append(f'<text class="sm" transform="translate(24,{f(A.py + A.ph / 2)}) rotate(-90)" text-anchor="middle" style="font-size:12.5px">error</text>')
g.append(dashed(A, [0, 1], [0.09, 0.09], 1.6) + text(A.X(1) + 6, A.Y(0.09) + 4, 'noise σ²', 'sm', 'start', ' style="font-size:12.5px"'))
g.append(f'<line x1="{f(A.X(cbest))}" y1="{A.py}" x2="{f(A.X(cbest))}" y2="{A.py + A.ph}" style="stroke:var(--ink);stroke-width:1.4;stroke-dasharray:4 4"/>')
def scurve(ys, col, w=3): return f'<g class="{col}"><path class="ps" d="{A.path(cc, ys)}" style="fill:none;stroke-width:{w}"/>'
g.append('<g class="f">' + scurve(sb, 'p-gold') + text(A.X(0.12), A.Y(sb[24]) + 20, 'bias²', 'pt h', 'start', f' style="font-size:14px;{HALO}"') + '</g></g>')
g.append('<g class="f">' + scurve(sv, 'p-purple') + text(A.X(0.86), A.Y(0.25) + 4, 'variance', 'pt h', 'start', f' style="font-size:14px;{HALO}"') + '</g></g>')
g.append('<g class="f">' + scurve(st, 'p-teal', 3.6) + text(A.X(1) + 6, A.Y(st[-1]) + 5, 'test error', 'pt h', 'start', ' style="font-size:14px"')
         + text(A.X(1) + 6, A.Y(st[-1]) + 21, '= sum', 'pt', 'start', ' style="font-size:12.5px"') + '</g>'
         + f'<circle cx="{f(A.X(cbest))}" cy="{f(A.Y(st[ib]))}" r="5" style="fill:var(--surface);stroke:var(--ink);stroke-width:1.6"/>'
         + text(A.X(cbest) + 8, A.Y(st[ib]) + 20, 'sweet spot', 'h', 'start', f' style="font-size:13.5px;{HALO}"') + '</g>')
g.append('<g class="f">' + scurve(stt, 'p-blue', 2.6) + text(A.X(1) + 6, A.Y(stt[-1]) - 2, 'training', 'pt h', 'start', ' style="font-size:13.5px"')
         + text(A.X(1) + 6, A.Y(stt[-1]) + 13, 'error', 'pt h', 'start', ' style="font-size:13.5px"') + '</g></g>')
g.append('</svg>'); out['ucurve'] = ''.join(g)

# =============== G. capacity in four model families (DL1 58) ===============
rng = np.random.default_rng(21)
xc, yc = sample(rng, 30)
def knn(x, y, q, k):
    d = np.abs(q[:, None] - x[None]); idx = np.argsort(d, 1)[:, :k]; return y[idx].mean(1)
def tree(x, y, depth):
    o = np.argsort(x); x, y = x[o], y[o]
    def grow(lo, hi, dep):
        if dep == 0 or hi - lo < 2: return ('leaf', y[lo:hi].mean())
        best_ = None
        for i in range(lo + 1, hi):
            a, b = y[lo:i], y[i:hi]; s = ((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()
            if best_ is None or s < best_[0]: best_ = (s, i)
        i = best_[1]; t = (x[i - 1] + x[i]) / 2
        return ('split', t, grow(lo, i, dep - 1), grow(i, hi, dep - 1))
    T = grow(0, len(x), depth)
    def pred(q):
        n = T
        while n[0] == 'split': n = n[2] if q < n[1] else n[3]
        return n[1]
    return lambda Q: np.array([pred(q) for q in Q])
FX2 = np.linspace(0, 1, 401)                            # dense, so the wild degree-12 curves stay smooth up to the clip edge
fam = [('Polynomial', 'degree 1', 'degree 12', polyeval(polyfit(xc, yc, 1), FX2), polyeval(polyfit(xc, yc, 12), FX2)),
       ('k-nearest neighbors', 'k = 12', 'k = 1', knn(xc, yc, FX2, 12), knn(xc, yc, FX2, 1)),
       ('Decision tree', 'depth 1', 'depth 6', tree(xc, yc, 1)(FX2), tree(xc, yc, 6)(FX2)),
       ('Regularization', 'strong (λ = 1)', 'weak (λ = 10⁻⁶)', polyeval(polyfit(xc, yc, 12, 1.0), FX2), polyeval(polyfit(xc, yc, 12, 1e-6), FX2))]
def upath(A, xs, ys):
    """Unclamped path (the clipPath around the panel cuts it at the frame); values far outside are capped only to keep numbers short."""
    lo, hi = A.y0 - 3 * (A.y1 - A.y0), A.y1 + 3 * (A.y1 - A.y0)
    def Yu(v): v = min(max(v, lo), hi); return A.py + A.ph - (v - A.y0) / (A.y1 - A.y0) * A.ph
    return ''.join(('L' if i else 'M') + f'{f(A.X(a))},{f(Yu(b))}' for i, (a, b) in enumerate(zip(xs, ys)))
g = ['<svg class="fig big c4-h16" viewBox="0 0 640 206" role="img" aria-label="The same 30 training points fitted by four model families, each at low capacity in blue and high capacity in rose: a polynomial of degree 1 and 12, k-nearest neighbors with k = 12 and k = 1, a decision tree of depth 1 and 6, and a degree-12 polynomial with strong and weak regularization. Low capacity gives smooth fits that miss the wave; high capacity follows every point.">']
g.append('<defs>' + ''.join(f'<clipPath id="c04s12-cap{k}"><rect x="{3 + k * 160}" y="22" width="154" height="150" rx="4"/></clipPath>' for k in range(4)) + '</defs>')
for k, (nm, lo, hi, ylo, yhi) in enumerate(fam):
    A = Ax(3 + k * 160, 22, 154, 150, 0, 1, -1.8, 1.8)
    blk = A.frame() + f'<g clip-path="url(#c04s12-cap{k})">' + dashed(A, FX, truth(FX), 1.4) + pts(A, xc, yc, 'p-slate', 2.6)
    blk += f'<g class="p-blue"><path class="ps" d="{upath(A, FX2, ylo)}" style="fill:none;stroke-width:2.6"/></g>'
    blk += f'<g class="p-rose"><path class="ps" d="{upath(A, FX2, yhi)}" style="fill:none;stroke-width:2.2"/></g></g>'
    blk += text(A.px + A.pw / 2, 15, nm, 'h', 'middle', ' style="font-size:13.5px"')
    blk += '<g class="p-blue">' + text(A.px + 4, 187, '— ' + lo, 'pt h', 'start', ' style="font-size:12.5px"') + '</g><g class="p-rose">' + text(A.px + 4, 203, '— ' + hi, 'pt h', 'start', ' style="font-size:12.5px"') + '</g>'
    g.append(blk if k == 0 else f'<g class="f">{blk}</g>')
g.append('</svg>'); out['capacity'] = ''.join(g)

# =============== H. the curse of dimensionality (DL1 58, 59) ===============
dims = [1, 2, 3, 10, 100]
side = {d: 0.01 ** (1 / d) for d in dims}
rng = np.random.default_rng(0)
ratio = {}
for d in [2, 10, 100, 1000]:
    X = rng.uniform(size=(500, d)); q = rng.uniform(size=d); dist = np.sqrt(((X - q) ** 2).sum(1)); ratio[d] = float(dist.max() / dist.min())
ball = {d: math.pi ** (d / 2) / math.gamma(d / 2 + 1) * 0.5 ** d for d in (2, 3, 10)}
g = ['<svg class="fig big c4-h14" viewBox="0 0 640 222" role="img" aria-label="Three bar charts. Left: the side length of a cube that holds 1 percent of uniformly spread data, for 1, 2, 3, 10 and 100 dimensions: '
     + ', '.join(f'{side[d]:.2f}' for d in dims) + ' of the full range. Middle: the distance to the farthest of 500 random points divided by the distance to the nearest, for 2, 10, 100 and 1000 dimensions: it falls toward 1. Right: the fraction of the unit cube filled by the ball that just fits inside it, for 2, 3 and 10 dimensions: '
     + f'{ball[2]:.3f}, {ball[3]:.3f} and {ball[10]:.4f}.">']
g.append(text(118, 14, 'side of a cube holding 1% of data', 'h', 'middle', ' style="font-size:12.5px"'))
B = Ax(20, 34, 196, 150, 0, 5, 0, 1)
g.append(f'<line x1="{B.px}" y1="{f(B.Y(1))}" x2="{B.px + B.pw}" y2="{f(B.Y(1))}" style="stroke:var(--ink-2);stroke-width:1.2;stroke-dasharray:5 4"/>' + text(B.px + 2, B.Y(1) - 5, 'the whole range', 'sm', 'start'))
for i, d in enumerate(dims):
    v = side[d]; x = B.px + 6 + i * 40; y = B.Y(v)
    g.append(f'<g class="p-gold"><rect class="pf" x="{x}" y="{f(y)}" width="30" height="{f(B.Y(0) - y)}" style="stroke-width:1.6"/>' + text(x + 15, y - 6 if v < 0.8 else y + 16, f'{v:.2f}', 'pt h', 'middle', ' style="font-size:12.5px"') + '</g>'
             + text(x + 15, B.Y(0) + 15, f'{d}', 'sm', 'middle'))
g.append(f'<line x1="{B.px}" y1="{f(B.Y(0))}" x2="{B.px + B.pw}" y2="{f(B.Y(0))}" style="stroke:var(--ink-2);stroke-width:1.2"/>')
g.append(text(B.px - 3, B.Y(0) + 15, 'd', 'sm', 'end') + text(118, 214, 'd = number of features', 'sm', 'middle'))
C = Ax(262, 34, 180, 150, 0, 4, 0, 1)
g.append('<g class="f">' + text(C.px + 90, 14, 'farthest ÷ nearest of 500 points', 'h', 'middle', ' style="font-size:12.5px"'))
def lg(v): return C.Y(math.log10(v) / 2)          # log scale 1..100
for v in (1, 10, 100): g.append(f'<line x1="{C.px}" y1="{f(lg(v))}" x2="{C.px + C.pw}" y2="{f(lg(v))}" style="stroke:var(--line)"/>' + text(C.px - 4, lg(v) + 4, str(v), 'sm', 'end'))
for i, d in enumerate([2, 10, 100, 1000]):
    v = ratio[d]; x = C.px + 8 + i * 44; y = lg(v)
    g.append(f'<g class="p-purple"><rect class="pf" x="{x}" y="{f(y)}" width="32" height="{f(lg(1) - y + .01)}" style="stroke-width:1.6"/>' + text(x + 16, y - 6, f'{v:.1f}' if v < 10 else f'{v:.0f}', 'pt h', 'middle', ' style="font-size:12.5px"') + '</g>'
             + text(x + 16, C.Y(0) + 15, f'{d}', 'sm', 'middle'))
g.append(text(C.px - 4, C.Y(0) + 15, 'd', 'sm', 'end') + text(C.px + 90, 214, 'all points about equally far', 'sm', 'middle') + '</g>')
E = Ax(478, 34, 158, 150, 0, 3, 0, 1)
s = text(E.px + 79, 14, 'ball ÷ cube volume', 'h', 'middle', ' style="font-size:12.5px"')
s += f'<line x1="{E.px}" y1="{f(E.Y(1))}" x2="{E.px + E.pw}" y2="{f(E.Y(1))}" style="stroke:var(--ink-2);stroke-width:1.2;stroke-dasharray:5 4"/>' + text(E.px + 2, E.Y(1) - 5, 'the whole cube', 'sm', 'start')
for i, d in enumerate((2, 3, 10)):
    v = ball[d]; x = E.px + 10 + i * 52; y = E.Y(v)
    s += f'<g class="p-teal"><rect class="pf" x="{x}" y="{f(y)}" width="38" height="{f(E.Y(0) - y + .01)}" style="stroke-width:1.6"/>' + text(x + 19, y - 6, f'{v:.3f}' if v > 0.01 else f'{v:.4f}', 'pt h', 'middle', ' style="font-size:12.5px"') + '</g>'
    s += text(x + 19, E.Y(0) + 15, f'{d}', 'sm', 'middle')
s += f'<line x1="{E.px}" y1="{f(E.Y(0))}" x2="{E.px + E.pw}" y2="{f(E.Y(0))}" style="stroke:var(--ink-2);stroke-width:1.2"/>'
s += text(E.px - 3, E.Y(0) + 15, 'd', 'sm', 'end') + text(E.px + 79, 214, 'the volume moves to the corners', 'sm', 'middle')
g.append(f'<g class="f">{s}</g>')
g.append('</svg>'); out['curse'] = ''.join(g)

# =============== I0. underfit, good fit, overfit: a 3 x 3 grid, computed (DL2 124, redrawn) ===============
# row 1: polynomials of degree 1, 3 and 9 fitted to one training set of 15 points from the running example
# row 2: a two-class toy (below / above an arch, 8% of labels flipped): logistic regression on x1, x2;
#        logistic regression on quadratic features; 1-nearest neighbor
# row 3: an actual training run: gradient descent (step 1/L) on 2, 7 and 40 Gaussian-bump features plus a bias, the same
#        15 training points, mean squared error on them and on 200 fresh validation points, after each epoch
rng = np.random.default_rng(4)
gx, gy = sample(rng, 15); vx, vy = sample(rng, 200)
REG = {d: polyfit(gx, gy, d) for d in (1, 3, 9)}
GREG = {d: (float(np.mean((polyeval(REG[d], gx) - gy) ** 2)), float(np.mean((polyeval(REG[d], vx) - vy) ** 2))) for d in (1, 3, 9)}
rng = np.random.default_rng(12)
cx_ = rng.uniform(0.04, 0.96, size=(70, 2)); cl = (cx_[:, 1] < 0.78 - 2.6 * (cx_[:, 0] - 0.5) ** 2).astype(float)
flip = rng.uniform(size=70) < 0.08; cl[flip] = 1 - cl[flip]
def qfeat(X, quad): return np.column_stack([np.ones(len(X)), X] + ([X[:, 0] ** 2, X[:, 1] ** 2, X[:, 0] * X[:, 1]] if quad else []))
def logreg(X, t, lam=1e-3):
    w = np.zeros(X.shape[1])
    for _ in range(60):
        p = 1 / (1 + np.exp(-X @ w)); H = X.T @ (X * (p * (1 - p))[:, None]) + lam * np.eye(X.shape[1])
        w -= np.linalg.solve(H, X.T @ (p - t) + lam * w)
    return w
WL, WQ = logreg(qfeat(cx_, False), cl), logreg(qfeat(cx_, True), cl)
gg = np.linspace(0, 1, 91); GXX, GYY = np.meshgrid(gg, gg); GP = np.column_stack([GXX.ravel(), GYY.ravel()])
def nn_field(P):        # distance to the nearest class-0 point minus distance to the nearest class-1 point: zero on the 1-NN boundary
    d = np.sqrt(((P[:, None, :] - cx_[None]) ** 2).sum(2)); return d[:, cl == 0].min(1) - d[:, cl == 1].min(1)
FIELDS = [(qfeat(GP, False) @ WL).reshape(91, 91), (qfeat(GP, True) @ WQ).reshape(91, 91), nn_field(GP).reshape(91, 91)]
CACC = [float(np.mean(((qfeat(cx_, False) @ WL) > 0) == cl)), float(np.mean(((qfeat(cx_, True) @ WQ) > 0) == cl)), 1.0]
def contour(Z):
    """Marching squares for the zero level of Z (Z[j, i] at x = gg[i], y = gg[j]); returns line segments in data units."""
    seg = []
    for j in range(len(gg) - 1):
        for i in range(len(gg) - 1):
            c = [(gg[i], gg[j], Z[j, i]), (gg[i + 1], gg[j], Z[j, i + 1]), (gg[i + 1], gg[j + 1], Z[j + 1, i + 1]), (gg[i], gg[j + 1], Z[j + 1, i])]
            p = []
            for k in range(4):
                (x1, y1, z1), (x2, y2, z2) = c[k], c[(k + 1) % 4]
                if (z1 > 0) != (z2 > 0):
                    u = z1 / (z1 - z2); p.append((x1 + u * (x2 - x1), y1 + u * (y2 - y1)))
            if len(p) == 2: seg.append(p)
            elif len(p) == 4: seg += [p[:2], p[2:]]
    return seg
def gdrun(K, w, epochs=300):
    C = np.linspace(0, 1, K)
    feat = lambda x: np.column_stack([np.exp(-(x[:, None] - C[None]) ** 2 / (2 * w * w)), np.ones(len(x))])
    Ft, Fv = feat(gx), feat(vx); th = np.zeros(Ft.shape[1]); eta = 1 / np.linalg.eigvalsh(Ft.T @ Ft / len(gx)).max(); tl, vl = [], []
    for _ in range(epochs):
        th -= eta * Ft.T @ (Ft @ th - gy) / len(gx); tl.append(float(np.mean((Ft @ th - gy) ** 2))); vl.append(float(np.mean((Fv @ th - vy) ** 2)))
    return tl, vl
RUNS = [gdrun(2, 0.6), gdrun(7, 0.13), gdrun(40, 0.03)]
EP = np.arange(1, 301)
COLS = [('underfit', 'p-gold'), ('good fit', 'p-teal'), ('overfit', 'p-purple')]
ROWS = ['regression', 'classification', 'loss against epochs']
X0, CW, RH, Y0 = 26, 204, 100, 24
g = ['<svg class="fig big c4-h16" viewBox="0 0 640 326" role="img" aria-label="A three by three grid. Columns: underfit, good fit, overfit. Row 1, regression on 15 noisy points of a sine curve: a straight line misses the wave, a degree-3 curve follows it, a degree-9 curve wiggles through the points. Row 2, classification of two classes below and above an arch: a straight boundary, a curved boundary that follows the arch, and a jagged 1-nearest-neighbor boundary around single points. Row 3, training and validation loss against epochs of an actual training run: both stay high; both fall low and stay together; training loss falls toward zero while validation loss falls and then rises.">']
g.append('<defs>' + ''.join(f'<clipPath id="c04s12-grid{r}{c}"><rect x="{X0 + c * CW + 4}" y="{Y0 + r * RH + 4}" width="{CW - 8}" height="{RH - 8}" rx="4"/></clipPath>' for r in range(3) for c in range(3)) + '</defs>')
for c, (nm, col) in enumerate(COLS):
    g.append(f'<g class="{col}">' + text(X0 + c * CW + CW / 2, 17, nm, 'pt h', 'middle', ' style="font-size:15px"') + '</g>')
for r, nm in enumerate(ROWS):
    g.append(f'<text class="h" transform="translate({X0 - 9},{Y0 + r * RH + RH / 2}) rotate(-90)" text-anchor="middle" style="font-size:12.5px">{("regression", "classification", "loss")[r]}</text>')
def cell(r, c, body): return f'<g clip-path="url(#c04s12-grid{r}{c})">{body}</g>'
for c, (nm, col) in enumerate(COLS):
    blk = ''
    # regression
    A = Ax(X0 + c * CW + 4, Y0 + 4, CW - 8, RH - 8, 0, 1, -1.9, 1.9)
    deg = (1, 3, 9)[c]
    blk += A.frame() + cell(0, c, dashed(A, FX, truth(FX), 1.3) + pts(A, gx, gy, 'p-slate', 3) + f'<g class="{col}"><path class="ps" d="{upath(A, FX2, polyeval(REG[deg], FX2))}" style="fill:none;stroke-width:2.6"/></g>')
    blk += text(A.px + A.pw - 6, A.py + A.ph - 6, f'degree {deg}', 'sm', 'end', f' style="{HALO}"')
    # classification
    A = Ax(X0 + c * CW + 4, Y0 + RH + 4, CW - 8, RH - 8, 0, 1, 0, 1)
    pa = ''.join(f'M{f(A.X(a[0]))},{f(A.Y(a[1]))}L{f(A.X(b[0]))},{f(A.Y(b[1]))}' for a, b in contour(FIELDS[c]))
    dots = ''.join(f'<g class="{("p-blue", "p-rose")[int(t)]}"><circle class="pd" cx="{f(A.X(p[0]))}" cy="{f(A.Y(p[1]))}" r="3.1" style="stroke:var(--surface);stroke-width:.7"/></g>' for p, t in zip(cx_, cl))
    blk += A.frame() + cell(1, c, dots + f'<g class="{col}"><path class="ps" d="{pa}" style="fill:none;stroke-width:2.4;stroke-linecap:round"/></g>')
    blk += text(A.px + A.pw - 6, A.py + A.ph - 6, ('linear', 'quadratic', '1-nearest neighbor')[c], 'sm', 'end', f' style="{HALO}"')
    # loss against epochs (log scale)
    tl, vl = RUNS[c]
    A = Ax(X0 + c * CW + 4, Y0 + 2 * RH + 4, CW - 8, RH - 8, 1, 300, 0, 0.7, logx=True)
    Ai = Ax(A.px + 8, A.py + 8, A.pw - 16, A.ph - 20, 1, 300, 0, 0.7, logx=True)
    blk += A.frame() + cell(2, c, f'<g class="p-blue"><path class="ps" d="{Ai.path(EP, tl)}" style="fill:none;stroke-width:2.4"/></g><g class="p-rose"><path class="ps" d="{Ai.path(EP, vl)}" style="fill:none;stroke-width:2.4"/></g>'
                                 )
    blk += text(A.px + A.pw - 6, A.py + A.ph - 4, 'epochs (log scale)', 'sm', 'end')
    if c == 0:
        blk += '<g class="p-rose">' + text(A.px + A.pw - 6, Ai.Y(vl[-1]) - 6, 'validation', 'pt h', 'end', f' style="font-size:12px;{HALO}"') + '</g>'
        blk += '<g class="p-blue">' + text(A.px + A.pw - 6, Ai.Y(tl[-1]) + 15, 'training', 'pt h', 'end', f' style="font-size:12px;{HALO}"') + '</g>'
    g.append(blk if c == 0 else f'<g class="f">{blk}</g>')
g.append('</svg>'); out['grid'] = ''.join(g)

# =============== I. two numbers and a yardstick (DL2 124) ===============
cases = [('underfitting', 'p-gold', 5, 14, 15), ('overfitting', 'p-purple', 5, 6, 15), ('a good fit', 'p-teal', 5, 6, 7)]
g = ['<svg class="fig big c4-h14" viewBox="0 0 640 214" role="img" aria-label="Three cases with target, training and validation error in percent. Underfitting: 5, 14, 15, a large avoidable bias and a small gap. Overfitting: 5, 6, 15, a small avoidable bias and a large gap. A good fit: 5, 6, 7.">']
B = Ax(20, 22, 600, 150, 0, 3, 0, 17)
for k, (nm, col, tg, tr, va) in enumerate(cases):
    x0 = 30 + k * 205
    s = f'<g class="{col}">' + text(x0 + 80, 16, nm, 'pt h', 'middle', ' style="font-size:14px"') + '</g>'
    s += f'<line x1="{x0 - 4}" y1="{f(B.Y(0))}" x2="{x0 + 168}" y2="{f(B.Y(0))}" style="stroke:var(--ink-2);stroke-width:1.2"/>'
    for i, (v, lab, c2) in enumerate([(tg, 'target', 'p-slate'), (tr, 'train', 'p-blue'), (va, 'test (val.)', 'p-rose')]):
        x = x0 + i * 46; y = B.Y(v)
        s += f'<g class="{c2}"><rect class="pf" x="{x}" y="{f(y)}" width="34" height="{f(B.Y(0) - y)}" style="stroke-width:1.6"/>' + text(x + 17, y - 5, f'{v}%', 'pt h', 'middle', ' style="font-size:12.5px"') + text(x + 17, B.Y(0) + 15, lab, 'sm', 'middle', ' style="font-size:11px"') + '</g>'
    bx = x0 + 150
    for (a, b_, lab, c2, off) in ((tg, tr, 'avoidable bias', 'p-gold', 0), (tr, va, 'gap', 'p-purple', 1)):
        if b_ - a >= 2:
            ya, yb = B.Y(a), B.Y(b_); xx = bx + off * 4
            s += f'<g class="{c2}"><path class="ps" d="M{xx - 4},{f(ya)}h4V{f(yb)}h-4" style="fill:none;stroke-width:2"/>' + text(xx + 4, (ya + yb) / 2 + 4, lab, 'pt h', 'start', ' style="font-size:12px"') + '</g>'
    g.append(s if k == 0 else f'<g class="f">{s}</g>')
g.append(text(320, 208, 'train vs test (validation) error in percent; the target is the error you believe is achievable', 'sm', 'middle'))
g.append('</svg>'); out['diag'] = ''.join(g)

# =============== J. learning curves against n, computed ===============
LN = [12, 15, 20, 25, 30, 40, 50, 65, 80, 100, 130, 160, 200, 250, 320]
def lcurve(deg, trials=300, seed=5):
    rng = np.random.default_rng(seed); tr, va = [], []
    for n in LN:
        a = b = 0.0
        for _ in range(trials):
            x, y = sample(rng, n); c = polyfit(x, y, deg)
            a += np.mean((polyeval(c, x) - y) ** 2); b += np.mean((polyeval(c, GX) - truth(GX)) ** 2) + SIG ** 2
        tr.append(a / trials); va.append(b / trials)
    return tr, va
LC = {d: lcurve(d) for d in (1, 9)}
GAPN = 20                                                # where the gap bracket sits on the degree-9 panel
g = ['<svg class="fig big c4-h16" viewBox="0 0 640 250" role="img" aria-label="Learning curves against training-set size on a log scale. Left, a straight line: training and validation error meet quickly at about '
     + f'{LC[1][1][-1]:.2f}' + ', far above the noise floor of 0.09, marked as the distance above the floor. Right, a degree-9 polynomial: training error starts near zero, validation error starts off the chart, the gap between them is marked, and both approach the noise floor as the training set grows.">']
def bracket(A, x, ya, yb, col, lab, side=1):
    Ya, Yb = A.Y(ya), A.Y(yb); xx = A.X(x)
    return (f'<g class="{col}"><path class="ps" d="M{f(xx - 5 * side)},{f(Ya)}h{f(5 * side)}V{f(Yb)}h{f(-5 * side)}" style="fill:none;stroke-width:2"/>'
            + text(xx + 6 * side, (Ya + Yb) / 2 + 4, lab, 'pt h', 'start' if side > 0 else 'end', f' style="font-size:12.5px;{HALO}"') + '</g>')
for k, (deg, title, foot) in enumerate([(1, 'straight line: high bias', 'curves meet, too high: data will not help'), (9, 'degree 9: high variance', 'wide gap, still closing: data will help')]):
    A = Ax(52 + k * 322, 24, 262, 180, 12, 320, 0, 0.5, logx=True)
    tr, va = LC[deg]
    s = A.axes() + text(A.px + 4, 14, title, 'h', 'start', ' style="font-size:14px"')
    s += f'<text class="sm" transform="translate({f(A.px - 34)},{f(A.py + A.ph / 2)}) rotate(-90)" text-anchor="middle">error</text>'
    for v in (0, 0.25, 0.5): s += text(A.px - 6, A.Y(v) + 4, f'{v:g}', 'sm', 'end')
    for n in (12, 30, 80, 320): s += text(A.X(n), A.py + A.ph + 15, str(n), 'sm', 'middle')
    s += text(A.px + A.pw / 2, A.py + A.ph + 29, 'training-set size n (log scale)', 'sm', 'middle')
    s += dashed(A, [12, 320], [SIG ** 2] * 2, 1.6) + (text(A.px + 6, A.Y(SIG ** 2) + 14, 'noise floor', 'sm', 'start') if deg == 1 else '')
    if va[0] > A.y1: s += '<g class="p-rose">' + text(A.X(15) + 6, A.Y(A.y1) + 14, f'{va[0]:.1f} at n = 12: off the chart', 'pt', 'start', f' style="font-size:11.5px;{HALO}"') + '</g>'
    s += curve(A, LN, tr, 'p-blue', 2.8) + curve(A, LN, va, 'p-rose', 2.8)
    i = 3 if deg == 1 else 9
    s += '<g class="p-rose">' + text(A.X(LN[i]) + 4, A.Y(va[i]) - 8 - (0 if deg == 1 else 6), 'validation', 'pt h', 'start', f' style="font-size:13px;{HALO}"') + '</g>'
    s += '<g class="p-blue">' + text(A.X(LN[i]) + 4, A.Y(tr[i]) + 18, 'training', 'pt h', 'start', f' style="font-size:13px;{HALO}"') + '</g>'
    if deg == 1: s += bracket(A, 320, SIG ** 2, va[-1], 'p-gold', 'above floor', -1)
    else:
        j = LN.index(GAPN); s += bracket(A, GAPN, tr[j], va[j], 'p-purple', 'gap', -1)
    s += text(A.px + A.pw / 2, 247, foot, 'h', 'middle', ' style="font-size:12.5px"')
    g.append(s if k == 0 else f'<g class="f">{s}</g>')
g.append('</svg>'); out['lc'] = ''.join(g)

# ---------------------------------------------------------------- numbers for the text
def r3(v): return f'{v:.3f}'
def r4(v): return f'{v:.4f}'
for d in (1, 3, 9):
    out[f'b{d}'] = fv(R[d]['bias2']); out[f'v{d}'] = fv(R[d]['var']); out[f't{d}'] = r3(R[d]['total']); out[f'tr{d}'] = r3(R[d]['train'])
for d in D: out[f'T{d}'] = r3(R[d]['total'])
out['best'] = str(best)
for d in (1, 9):
    for n, r in zip(NS, V[d]): out[f'v{d}n{n}'] = fv(r['var'])
    assert out[f'v{d}n25'] == out[f'v{d}']             # the more-data chart and the piles quote the same run
    out[f'v{d}s6'] = r3(N2[d]['var'])
out['b1n'] = fv(b1[0]); out['b1min'] = fv(min(b1)); out['b1max'] = fv(max(b1))
out['b1s6'] = r3(N2[1]['bias2'])
for d in (2, 10, 100): out[f'side{d}'] = f'{side[d]:.3f}' if d == 100 else f'{side[d]:.2f}'
for d in (2, 1000): out[f'ratio{d}'] = f'{ratio[d]:.0f}' if ratio[d] >= 10 else f'{ratio[d]:.2f}'
out['lc1'] = r3(LC[1][1][-1]); out['lc1gap'] = r3(LC[1][1][-1] - SIG ** 2); out['lc9v12'] = r3(LC[9][1][0]); out['lc9v320'] = r3(LC[9][1][-1]); out['lc9t320'] = r3(LC[9][0][-1])
out['lc9v15'] = r3(LC[9][1][1]); j = LN.index(GAPN); out['gapn'] = str(GAPN); out['lc9tg'] = r3(LC[9][0][j]); out['lc9vg'] = r3(LC[9][1][j])
# the grid: training and validation error of the three regression fits, accuracy of the three classifiers, the loss runs
for d in (1, 3, 9): out[f'g{d}tr'] = r3(GREG[d][0]); out[f'g{d}va'] = r3(GREG[d][1])
for k, nm in enumerate(('lin', 'quad', 'nn')): out[f'acc{nm}'] = f'{100 * CACC[k]:.0f}'
for k, nm in enumerate(('u', 'g', 'o')):
    tl, vl = RUNS[k]; out[f'e{nm}tr'] = r3(tl[-1]); out[f'e{nm}va'] = r3(vl[-1]); out[f'e{nm}vmin'] = r3(min(vl)); out[f'e{nm}vat'] = str(int(np.argmin(vl)) + 1)
out['ucbest'] = f'{cbest:.2f}'
out['ball2'] = f'{ball[2]:.3f}'; out['ball3'] = f'{ball[3]:.3f}'; out['ball10'] = f'{ball[10]:.4f}'
json.dump(out, open('fig412.json', 'w'))
print({k: v for k, v in out.items() if len(v) < 20})
