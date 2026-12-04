"""Section 4.12 figures (Chapter 1 layout). The topics come from the Deep Learning 2 deck, slides 101-110 (bias-variance
tradeoff) and 122-128 (overfitting and underfitting), and the Deep Learning 1 deck, slides 57-59 (decomposition, capacity,
curse of dimensionality), recreated with the section's own running example: y = sin(2 pi x) + noise, sigma = 0.3,
one point in each of n equal slices of [0, 1] (the same data as the c4bv and c4lc simulations).
  draws     four training sets from the same process, four different degree-3 fits (DL2 104)
  targets   the four bias/variance targets, drawn with palette colors
  pile1     twenty straight-line fits, their average, and bias^2 / variance / noise bars (DL2 106, 125)
  pile9     the same for degree 9 (DL2 107, 126)
  moves     variance against training-set size for the line and degree 9; bias^2 stays flat (DL2 108)
  ucurve    bias^2, variance, noise and their sum for degrees 0-10, computed (DL2 102, 109, 128)
  capacity  low and high capacity in four model families on one training set (DL1 58)
  curse     side of a cube holding 1% of the data, and farthest/nearest distance ratio, against d (DL1 58, 59)
  diag      target, training and validation error for three cases, with avoidable bias and gap marked (DL2 124)
  lc        learning curves against n for the line and degree 8, computed
Every number is computed here.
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

# =============== A. one training set is one draw (DL2 104) ===============
rng = np.random.default_rng(3)
cols = ['p-blue', 'p-teal', 'p-gold', 'p-purple']
g = ['<svg class="fig big c4-h13" viewBox="0 0 640 196" role="img" aria-label="Four panels. Each shows a different random training set of 25 points drawn from the same dashed sine curve plus noise, and the degree-3 polynomial fitted to it. The four fitted curves differ from each other and from the dashed curve.">']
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
def fv(v): return f'{v:.3f}' if v >= 0.01 else f'{v:.4f}'   # variances: 4 decimals when small, the same everywhere

def pile(deg, col, label, aria):
    r = R[deg]
    g = [f'<svg class="fig big c4-h15" viewBox="0 0 640 236" role="img" aria-label="{aria}">']
    A = Ax(8, 12, 380, 212, 0, 1, -1.8, 1.8)
    g.append(A.frame() + ''.join(curve(A, GX, r['P'][k], col, 1.2, ';opacity:.35') for k in range(20)))
    g.append(dashed(A, FX, truth(FX), 2.2) + curve(A, GX, r['P'].mean(0), col, 3.6))
    g.append(f'<g class="{col}">' + text(20, 32, label, 'pt h', 'start', f' style="font-size:14px;{HALO}"') + '</g>')
    g.append(text(20, 214, 'thin: 20 fits · thick: their average · dashed: the truth', 'sm', 'start', f' style="{HALO}"'))
    B = Ax(430, 40, 200, 140, 0, 3, 0, 0.25)
    g.append('<g class="f">' + text(530, 22, 'error terms (2,000 training sets)', 'h', 'middle', ' style="font-size:13px"'))
    g.append(f'<line x1="{B.px - 6}" y1="{f(B.Y(0))}" x2="{B.px + B.pw}" y2="{f(B.Y(0))}" style="stroke:var(--ink-2);stroke-width:1.2"/>')
    for i, (key, nm, c2) in enumerate([('bias2', 'bias²', 'p-gold'), ('var', 'variance', 'p-purple'), ('noise', 'noise', 'p-slate')]):
        v = r[key]; x = B.px + 10 + i * 64; y = B.Y(v)
        g.append(f'<g class="{c2}"><rect class="pf" x="{x}" y="{f(y)}" width="50" height="{f(B.Y(0) - y)}" style="stroke-width:1.6"/>'
                 + text(x + 25, y - 6, fv(v) if key == 'var' else f'{v:.3f}', 'pt h', 'middle', ' style="font-size:13px"') + text(x + 25, B.Y(0) + 16, nm, 'pt h', 'middle', ' style="font-size:12.5px"') + '</g>')
    g.append(text(530, 214, f'training error {r["train"]:.3f}', 'sm', 'middle') + text(530, 230, f'test error {r["total"]:.3f}', 'h', 'middle', ' style="font-size:13px"') + '</g>')
    g.append('</svg>')
    return ''.join(g)
out['pile1'] = pile(1, 'p-blue', 'straight line: every fit is wrong the same way',
                    'Twenty straight-line fits, each to its own training set of 25 points from the dashed sine curve. The lines nearly coincide and their average misses the curve. Bars: squared bias ' + f"{R[1]['bias2']:.2f}, variance {fv(R[1]['var'])}, noise 0.09.")
out['pile9'] = pile(9, 'p-rose', 'degree 9: right on average, wild one by one',
                    'Twenty degree-9 polynomial fits, each to its own training set of 25 points. They disagree strongly with each other, but their average lies on the dashed sine curve. Bars: squared bias ' + f"{R[9]['bias2']:.3f}, variance {fv(R[9]['var'])}, noise 0.09.")

# =============== E. what moves each term: n (DL2 108) ===============
NS = [25, 50, 100, 200]
V = {d: [R[d] if n == 25 else bv(d, n, seed=10 + n) for n in NS] for d in (1, 9)}   # n = 25 reuses the pile runs so every quoted number agrees
g = ['<svg class="fig big c4-h15" viewBox="0 0 640 236" role="img" aria-label="Variance against training-set size on log scales, for the straight line and the degree-9 polynomial. Both fall by about half each time the data double. The squared bias of the straight line stays flat at 0.20.">']
A = Ax(70, 14, 400, 180, 20, 240, 0.001, 0.4, logx=True)
def ly(v): return A.py + A.ph - (math.log10(v) - math.log10(A.y0)) / (math.log10(A.y1) - math.log10(A.y0)) * A.ph
g.append(A.axes())
for v in (0.001, 0.01, 0.1):
    g.append(f'<line x1="{A.px}" y1="{f(ly(v))}" x2="{A.px + A.pw}" y2="{f(ly(v))}" style="stroke:var(--line);stroke-width:1"/>' + text(A.px - 6, ly(v) + 4, f'{v:g}', 'sm', 'end'))
for n in NS: g.append(text(A.X(n), A.py + A.ph + 16, str(n), 'sm', 'middle'))
g.append(text(A.px + A.pw / 2, 230, 'training-set size n (doubling)', 'sm', 'middle') + text(16, 12, 'error', 'sm', 'start'))
def lpath(xs, ys): return ''.join(('L' if i else 'M') + f'{f(A.X(a))},{f(ly(b))}' for i, (a, b) in enumerate(zip(xs, ys)))
b1 = [r['bias2'] for r in V[1]]
g.append('<g class="p-gold"><path class="ps" d="' + lpath(NS, b1) + '" style="fill:none;stroke-width:2.6;stroke-dasharray:7 4"/>' + text(A.X(200) + 30, ly(b1[-1]) + 4, 'bias², line', 'pt h', 'start', ' style="font-size:13px"') + '</g>')
for d, col, lab in ((1, 'p-blue', 'variance, line'), (9, 'p-rose', 'variance, degree 9')):
    vs = [r['var'] for r in V[d]]
    s = f'<g class="{col}"><path class="ps" d="{lpath(NS, vs)}" style="fill:none;stroke-width:2.6"/>' + ''.join(f'<circle class="pd" cx="{f(A.X(n))}" cy="{f(ly(v))}" r="4.2"/>' for n, v in zip(NS, vs))
    s += ''.join(text(A.X(n), ly(v) - 9, f'{v:.3f}' if v >= 0.01 else f'{v:.4f}', 'pt', 'middle', f' style="font-size:12px;{HALO}"') for n, v in zip(NS, vs))
    s += text(A.X(200) + 30, ly(vs[-1]) + 4, lab, 'pt h', 'start', ' style="font-size:13px"') + '</g>'
    g.append(f'<g class="f">{s}</g>')
g.append('</svg>'); out['moves'] = ''.join(g)

# noise doubled at n = 25
N2 = {d: bv(d, 25, sigma=0.6, seed=77) for d in (1, 9)}

# =============== F. the U-curve, computed (DL2 102, 109, 128) ===============
D = list(range(0, 11))
best = min(D, key=lambda d: R[d]['total'])
g = ['<svg class="fig big c4-h16" viewBox="0 0 640 258" role="img" aria-label="Squared bias, variance, noise and expected test error against polynomial degree from 0 to 10, for 25 training points with noise 0.3. Squared bias falls, variance rises, noise is flat, and the sum is lowest at degree 3.">']
A = Ax(56, 12, 470, 200, -0.3, 10.3, 0, 0.62)
g.append(A.axes())
for v in (0, 0.2, 0.4, 0.6): g.append(text(A.px - 6, A.Y(v) + 4, f'{v:g}', 'sm', 'end'))
for d in D: g.append(text(A.X(d), A.py + A.ph + 16, str(d), 'sm', 'middle'))
g.append(text(A.px + A.pw / 2, 250, 'model complexity: polynomial degree', 'sm', 'middle') + text(10, 10, 'error', 'sm', 'start'))
g.append(text(A.X(0), A.py + A.ph + 34, '← underfitting', 'sm', 'start') + text(A.X(10), A.py + A.ph + 34, 'overfitting →', 'sm', 'end'))
g.append(dashed(A, [-0.3, 10.3], [SIG ** 2] * 2) + text(A.X(10.3) + 6, A.Y(SIG ** 2) + 4, 'noise σ²', 'sm', 'start'))
def series(key, col, w=2.6):
    ys = [R[d][key] for d in D]
    return f'<g class="{col}"><path class="ps" d="{A.path(D, ys)}" style="fill:none;stroke-width:{w}"/>' + ''.join(f'<circle class="pd" cx="{f(A.X(d))}" cy="{f(A.Y(v))}" r="3.6"/>' for d, v in zip(D, ys)) + '</g>'
def legend(x, y, col, lab, w=2.6): return f'<g class="{col}"><line class="ps" x1="{x}" y1="{y - 4}" x2="{x + 22}" y2="{y - 4}" style="stroke-width:{w}"/>' + text(x + 28, y, lab, 'pt h', 'start', ' style="font-size:13px"') + '</g>'
g.append('<g class="f">' + series('bias2', 'p-gold') + legend(250, 26, 'p-gold', 'bias²') + '</g>')
g.append('<g class="f">' + series('var', 'p-purple') + legend(330, 26, 'p-purple', 'variance') + '</g>')
tot = R[best]['total']
g.append('<g class="f">' + series('total', 'p-teal', 3.2) + legend(440, 26, 'p-teal', 'test error = sum', 3.2)
         + f'<line x1="{f(A.X(best))}" y1="{f(A.Y(tot) - 6)}" x2="{f(A.X(best))}" y2="{f(A.Y(tot) - 26)}" style="stroke:var(--ink);stroke-width:1.2"/>'
         + f'<g class="p-teal">' + text(A.X(best) + 4, A.Y(tot) - 30, f'best: degree {best}', 'pt h', 'start', f' style="font-size:13px;{HALO}"') + '</g></g>')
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
fam = [('Polynomial', 'degree 1', 'degree 12', polyeval(polyfit(xc, yc, 1), FX), polyeval(polyfit(xc, yc, 12), FX)),
       ('k-nearest neighbors', 'k = 12', 'k = 1', knn(xc, yc, FX, 12), knn(xc, yc, FX, 1)),
       ('Decision tree', 'depth 1', 'depth 6', tree(xc, yc, 1)(FX), tree(xc, yc, 6)(FX)),
       ('Regularization', 'strong (λ = 1)', 'weak (λ = 10⁻⁶)', polyeval(polyfit(xc, yc, 12, 1.0), FX), polyeval(polyfit(xc, yc, 12, 1e-6), FX))]
g = ['<svg class="fig big c4-h15" viewBox="0 0 640 214" role="img" aria-label="The same 30 training points fitted by four model families, each at low capacity in blue and high capacity in rose: a polynomial of degree 1 and 12, k-nearest neighbors with k = 12 and k = 1, a decision tree of depth 1 and 6, and a degree-12 polynomial with strong and weak regularization. Low capacity gives smooth fits that miss the wave; high capacity follows every point.">']
for k, (nm, lo, hi, ylo, yhi) in enumerate(fam):
    A = Ax(6 + k * 159, 26, 150, 140, 0, 1, -1.8, 1.8)
    blk = A.frame() + dashed(A, FX, truth(FX), 1.4) + pts(A, xc, yc, 'p-slate', 2.4)
    blk += curve(A, FX, ylo, 'p-blue', 2.4) + curve(A, FX, np.clip(yhi, -1.8, 1.8), 'p-rose', 2.0)
    blk += text(A.px + A.pw / 2, 18, nm, 'h', 'middle', ' style="font-size:13px"')
    blk += '<g class="p-blue">' + text(A.px + 4, 184, '— ' + lo, 'pt h', 'start', ' style="font-size:12px"') + '</g><g class="p-rose">' + text(A.px + 4, 202, '— ' + hi, 'pt h', 'start', ' style="font-size:12px"') + '</g>'
    g.append(blk if k == 0 else f'<g class="f">{blk}</g>')
g.append('</svg>'); out['capacity'] = ''.join(g)

# =============== H. the curse of dimensionality (DL1 58, 59) ===============
dims = [1, 2, 3, 10, 100]
side = {d: 0.01 ** (1 / d) for d in dims}
rng = np.random.default_rng(0)
ratio = {}
for d in [2, 10, 100, 1000]:
    X = rng.uniform(size=(500, d)); q = rng.uniform(size=d); dist = np.sqrt(((X - q) ** 2).sum(1)); ratio[d] = float(dist.max() / dist.min())
g = ['<svg class="fig big c4-h15" viewBox="0 0 640 230" role="img" aria-label="Left: the side length of a cube that holds 1 percent of uniformly spread data, for 1, 2, 3, 10 and 100 dimensions: 0.01, 0.10, 0.22, 0.63 and 0.95 of the full range. Right: the distance to the farthest of 500 random points divided by the distance to the nearest, for 2, 10, 100 and 1000 dimensions: it falls toward 1.">']
g.append(text(150, 16, 'side of a cube that holds 1% of the data', 'h', 'middle', ' style="font-size:13px"'))
B = Ax(30, 30, 260, 150, 0, 5, 0, 1)
g.append(f'<line x1="{B.px}" y1="{f(B.Y(1))}" x2="{B.px + B.pw}" y2="{f(B.Y(1))}" style="stroke:var(--ink-2);stroke-width:1.2;stroke-dasharray:5 4"/>' + text(B.px + 4, B.Y(1) + 14, 'the whole range', 'sm', 'start'))
for i, d in enumerate(dims):
    v = side[d]; x = B.px + 8 + i * 52; y = B.Y(v)
    g.append(f'<g class="p-gold"><rect class="pf" x="{x}" y="{f(y)}" width="38" height="{f(B.Y(0) - y)}" style="stroke-width:1.6"/>' + text(x + 19, y - 6 if v < 0.8 else y + 17, f'{v:.2f}', 'pt h', 'middle', ' style="font-size:13px"') + '</g>'
             + text(x + 19, B.Y(0) + 16, f'd = {d}', 'sm', 'middle'))
g.append(f'<line x1="{B.px}" y1="{f(B.Y(0))}" x2="{B.px + B.pw}" y2="{f(B.Y(0))}" style="stroke:var(--ink-2);stroke-width:1.2"/>')
g.append(text(150, 222, '“nearby” covers almost everything', 'sm', 'middle'))
C = Ax(370, 30, 250, 150, 0, 4, 0, 1)
g.append('<g class="f">' + text(495, 16, 'farthest ÷ nearest of 500 random points', 'h', 'middle', ' style="font-size:13px"'))
def lg(v): return C.Y(math.log10(v) / 2)          # log scale 1..100
for v in (1, 10, 100): g.append(f'<line x1="{C.px}" y1="{f(lg(v))}" x2="{C.px + C.pw}" y2="{f(lg(v))}" style="stroke:var(--line)"/>' + text(C.px - 6, lg(v) + 4, str(v), 'sm', 'end'))
for i, d in enumerate([2, 10, 100, 1000]):
    v = ratio[d]; x = C.px + 14 + i * 60; y = lg(v)
    g.append(f'<g class="p-purple"><rect class="pf" x="{x}" y="{f(y)}" width="40" height="{f(lg(1) - y + .01)}" style="stroke-width:1.6"/>' + text(x + 20, y - 6, f'{v:.1f}' if v < 10 else f'{v:.0f}', 'pt h', 'middle', ' style="font-size:13px"') + '</g>'
             + text(x + 20, C.Y(0) + 16, f'd = {d}', 'sm', 'middle'))
g.append(text(495, 222, 'all points end up about equally far', 'sm', 'middle') + '</g>')
g.append('</svg>'); out['curse'] = ''.join(g)

# =============== I. two numbers and a yardstick (DL2 124) ===============
cases = [('underfitting', 'p-gold', 5, 14, 15), ('overfitting', 'p-purple', 5, 6, 15), ('a good fit', 'p-teal', 5, 6, 7)]
g = ['<svg class="fig big c4-h14" viewBox="0 0 640 214" role="img" aria-label="Three cases with target, training and validation error in percent. Underfitting: 5, 14, 15, a large avoidable bias and a small gap. Overfitting: 5, 6, 15, a small avoidable bias and a large gap. A good fit: 5, 6, 7.">']
B = Ax(20, 22, 600, 150, 0, 3, 0, 17)
for k, (nm, col, tg, tr, va) in enumerate(cases):
    x0 = 30 + k * 205
    s = f'<g class="{col}">' + text(x0 + 80, 16, nm, 'pt h', 'middle', ' style="font-size:14px"') + '</g>'
    s += f'<line x1="{x0 - 4}" y1="{f(B.Y(0))}" x2="{x0 + 168}" y2="{f(B.Y(0))}" style="stroke:var(--ink-2);stroke-width:1.2"/>'
    for i, (v, lab, c2) in enumerate([(tg, 'target', 'p-slate'), (tr, 'train', 'p-blue'), (va, 'validation', 'p-rose')]):
        x = x0 + i * 46; y = B.Y(v)
        s += f'<g class="{c2}"><rect class="pf" x="{x}" y="{f(y)}" width="34" height="{f(B.Y(0) - y)}" style="stroke-width:1.6"/>' + text(x + 17, y - 5, f'{v}%', 'pt h', 'middle', ' style="font-size:12.5px"') + text(x + 17, B.Y(0) + 15, lab, 'sm', 'middle', ' style="font-size:11px"') + '</g>'
    bx = x0 + 150
    for (a, b_, lab, c2, off) in ((tg, tr, 'avoidable bias', 'p-gold', 0), (tr, va, 'gap', 'p-purple', 1)):
        if b_ - a >= 2:
            ya, yb = B.Y(a), B.Y(b_); xx = bx + off * 4
            s += f'<g class="{c2}"><path class="ps" d="M{xx - 4},{f(ya)}h4V{f(yb)}h-4" style="fill:none;stroke-width:2"/>' + text(xx + 4, (ya + yb) / 2 + 4, lab, 'pt h', 'start', ' style="font-size:12px"') + '</g>'
    g.append(s if k == 0 else f'<g class="f">{s}</g>')
g.append(text(320, 208, 'error in percent; the target is the error level you believe is achievable', 'sm', 'middle'))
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
LC = {d: lcurve(d) for d in (1, 8)}
g = ['<svg class="fig big c4-h15" viewBox="0 0 640 236" role="img" aria-label="Learning curves against training-set size on a log scale. Left, a straight line: training and validation error meet quickly at about 0.29, far above the noise floor of 0.09. Right, a degree-8 polynomial: training error starts near zero, validation error starts off the chart, and both approach the noise floor as the training set grows.">']
for k, (deg, title, foot) in enumerate([(1, 'straight line: high bias', 'curves meet, too high: data will not help'), (8, 'degree 8: high variance', 'wide gap, still closing: data will help')]):
    A = Ax(48 + k * 316, 26, 260, 160, 12, 320, 0, 0.5, logx=True)
    tr, va = LC[deg]
    s = A.axes() + text(A.px + 4, 16, title, 'h', 'start', ' style="font-size:13.5px"')
    for v in (0, 0.25, 0.5): s += text(A.px - 6, A.Y(v) + 4, f'{v:g}', 'sm', 'end')
    for n in (12, 30, 80, 320): s += text(A.X(n), A.py + A.ph + 15, str(n), 'sm', 'middle')
    s += dashed(A, [12, 320], [SIG ** 2] * 2, 1.6) + text(A.px + 6, A.Y(SIG ** 2) - 6, 'noise floor', 'sm', 'start')
    s += curve(A, LN, tr, 'p-blue', 2.6) + curve(A, LN, va, 'p-rose', 2.6)
    i = 3 if deg == 1 else 9
    s += '<g class="p-rose">' + text(A.X(LN[i]) + 4, A.Y(va[i]) - 8 - (0 if deg == 1 else 6), 'validation', 'pt h', 'start', f' style="font-size:12.5px;{HALO}"') + '</g>'
    s += '<g class="p-blue">' + text(A.X(LN[i]) + 4, A.Y(tr[i]) + 18, 'training', 'pt h', 'start', f' style="font-size:12.5px;{HALO}"') + '</g>'
    s += text(A.px + A.pw / 2, 230, foot, 'sm', 'middle')
    g.append(s if k == 0 else f'<g class="f">{s}</g>')
g.append('</svg>'); out['lc'] = ''.join(g)

# ---------------------------------------------------------------- numbers for the text
def r3(v): return f'{v:.3f}'
def r4(v): return f'{v:.4f}'
for d in (1, 3, 9):
    out[f'b{d}'] = r3(R[d]['bias2']); out[f'v{d}'] = fv(R[d]['var']); out[f't{d}'] = r3(R[d]['total']); out[f'tr{d}'] = r3(R[d]['train'])
for d in D: out[f'T{d}'] = r3(R[d]['total'])
out['best'] = str(best)
for d in (1, 9):
    for n, r in zip(NS, V[d]): out[f'v{d}n{n}'] = fv(r['var'])
    out[f'v{d}s6'] = r3(N2[d]['var'])
out['b1n'] = r3(np.mean(b1))
out['b1s6'] = r3(N2[1]['bias2'])
for d in (2, 10, 100): out[f'side{d}'] = f'{side[d]:.3f}' if d == 100 else f'{side[d]:.2f}'
for d in (2, 1000): out[f'ratio{d}'] = f'{ratio[d]:.0f}' if ratio[d] >= 10 else f'{ratio[d]:.2f}'
out['lc1'] = r3(LC[1][1][-1]); out['lc1gap'] = r3(LC[1][1][-1] - SIG ** 2); out['lc8v12'] = r3(LC[8][1][0]); out['lc8v320'] = r3(LC[8][1][-1]); out['lc8t320'] = r3(LC[8][0][-1])
ball = {d: math.pi ** (d / 2) / math.gamma(d / 2 + 1) * 0.5 ** d for d in (2, 3, 10)}
out['ball2'] = f'{ball[2]:.3f}'; out['ball3'] = f'{ball[3]:.3f}'; out['ball10'] = f'{ball[10]:.4f}'
json.dump(out, open('fig412.json', 'w'))
print({k: v for k, v in out.items() if len(v) < 20})
