"""Section 4.10 figures (Chapter 1 layout). The pictures come from the Supervised Machine Learning deck, slides 141-162
(support vector machines), recreated with the section's own data:
  what      a trained SVM labeled with the three key concepts, plus linear vs curved mini-panels (slides 142, 143)
  idea      three separating lines and the widest band each one allows (slides 144, 145)
  geom      the geometry: w, the lines f = -1, 0, +1, a point's distance, 1/|w| on each side (slide 146)
  only      the same boundary from all the points and from the support vectors alone (slide 147)
  flow      how an SVM is trained and used, as a flowchart (slide 148)
  soft      a soft-margin SVM on overlapping data with the slack of every violating point (slide 149)
  cvals     the same data at C = 0.01, 1 and 100 (slide 149)
  hinge     hinge, logistic, squared and 0/1 losses against y f(x), with the three zones (slides 150, 151)
  hs1-3     small hinge sketches for the three "why the hinge" cards; ic_log, ic_hinge: header icons of the comparison table
  rbf       the RBF kernel against distance for four gammas, and f(x) of an RBF SVM on the ring data as a heat map (153, 154, 159)
  simdisk   the RBF similarity of a near and a far point, as disks of equal similarity (slide 159)
  pred1     the starting picture of the linear simulation (the same 30 points), a far point and where it is dragged
  pred2     the starting picture of the RBF simulation (the ring data, gamma = 1) with its support vectors
  kern3     linear, polynomial and RBF kernels on the same two-moons data, with pros and cons (slides 155, 160)
Every number is computed here, with a small SVM solver (SMO, maximal violating pair) written in NumPy.
The linear simulation (c4svm in site/js/widgets-ch04b.js, "Separable") starts on the 30 points X1 below; the ring data are
generated exactly as that widget generates them (mulberry32 seed 8), so figures, prose and simulations quote the same numbers.
    cd tools/figures && uv run --no-project --python 3.12 --with numpy==1.26.4 python fig410.py
Writes fig410.json and prints the numbers quoted in the section text."""
import json, math, os
import numpy as np
from svgkit import f, arrow, text, tex as M
out, nums = {}, {}
CA, CB = 'p-rose', 'p-blue'                 # class A (y = -1, rose star) and class B (y = +1, blue triangle), as in 4.3, 4.7-4.9
HALO = 'paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round'
BG = '<span style="background:var(--surface);padding:0 3px;border-radius:3px">{}</span>'
r2, r3 = (lambda v: f'{v:.2f}'), (lambda v: f'{v:.3f}')
def MC(x, y, s, col, anchor='start', fs=13, bold=True):
    """A MathJax label in a palette color."""
    return M(x, y, s, 'pt h' if bold else 'pt', anchor, fs, col)

# ---------------------------------------------------------------- the SVM
def kern(A, B, kind='lin', gamma=1.0, deg=3, c0=1.0):
    if kind == 'lin': return A @ B.T
    if kind == 'poly': return (A @ B.T + c0) ** deg
    return np.exp(-gamma * ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
def svm(X, y, C, kind='lin', **kw):
    """Soft-margin SVM dual by SMO with the maximal violating pair. y in {-1, +1}. Returns a dict with alpha, b, f()."""
    n = len(y); K = kern(X, X, kind, **kw); Q = (y[:, None] * y[None, :]) * K
    a = np.zeros(n); G = -np.ones(n); eps = 1e-12
    for it in range(500000):
        v = -y * G
        up = ((a < C - eps) & (y > 0)) | ((a > eps) & (y < 0)); lo = ((a < C - eps) & (y < 0)) | ((a > eps) & (y > 0))
        iu, il = np.where(up)[0], np.where(lo)[0]
        i = iu[np.argmax(v[iu])]; j = il[np.argmin(v[il])]
        if v[i] - v[j] < 1e-10: break
        eta = max(K[i, i] + K[j, j] - 2 * K[i, j], 1e-12)
        t = min((v[i] - v[j]) / eta, (C - a[i]) if y[i] > 0 else a[i], a[j] if y[j] > 0 else (C - a[j]))
        a[i] += y[i] * t; a[j] -= y[j] * t
        G += t * (y[i] * Q[:, i] - y[j] * Q[:, j])
    a = np.clip(a, 0, C)
    free = (a > 1e-8 * max(1, C)) & (a < C * (1 - 1e-8))
    b = float(np.mean((-y * G)[free])) if free.any() else float((v[i] + v[j]) / 2)
    sv = a > 1e-8 * max(1, C)
    m = dict(a=a, b=b, sv=sv, X=X, y=y, kind=kind, kw=kw, C=C, iters=it)
    m['f'] = lambda Z: kern(Z, X[sv], kind, **kw) @ (a[sv] * y[sv]) + b
    if kind == 'lin': m['w'] = (a * y) @ X
    return m

# ---------------------------------------------------------------- drawing helpers
def path(pts): return ''.join(('L' if i else 'M') + f'{f(a)},{f(b)}' for i, (a, b) in enumerate(pts))
def star(x, y, r):
    p = [(x + (r if i % 2 == 0 else r * 0.45) * math.cos(-math.pi / 2 + i * math.pi / 5), y + (r if i % 2 == 0 else r * 0.45) * math.sin(-math.pi / 2 + i * math.pi / 5)) for i in range(10)]
    return f'<path class="pd" d="{path(p)}z" style="stroke:var(--surface);stroke-width:.8"/>'
def tri(x, y, r): return f'<path class="pd" d="{path([(x, y - r), (x + r * 0.9, y + r * 0.62), (x - r * 0.9, y + r * 0.62)])}z" style="stroke:var(--surface);stroke-width:.8"/>'
def mark(x, y, c, r=4.2): return f'<g class="{CB if c > 0 else CA}">{tri(x, y, r) if c > 0 else star(x, y, r * 1.15)}</g>'
def ring(x, y, r=8.5, w=2.4, col='p-gold'): return f'<g class="{col}"><circle cx="{f(x)}" cy="{f(y)}" r="{r}" style="fill:none;stroke:var(--surface);stroke-width:{w + 2}"/><circle class="ps" cx="{f(x)}" cy="{f(y)}" r="{r}" style="fill:none;stroke-width:{w}"/></g>'
def garrow(x1, y1, x2, y2, col='p-slate', w=1.6): return f'<g class="{col}">{arrow(x1, y1, x2, y2, "ps", w, 8)}</g>'
def leader(x1, y1, x2, y2): return f'<line x1="{f(x1)}" y1="{f(y1)}" x2="{f(x2)}" y2="{f(y2)}" style="stroke:var(--ink-2);stroke-width:1"/>'

class Plot:
    """Maps data coordinates (x0..x1, y0..) to a pixel rectangle with equal scales on both axes."""
    def __init__(s, x0, x1, y0, px, py, pw, ph):
        s.x0, s.x1, s.y0 = x0, x1, y0; s.k = pw / (x1 - x0); s.y1 = y0 + ph / s.k
        s.px, s.py, s.pw, s.ph = px, py, pw, ph
    def X(s, u): return s.px + (u - s.x0) * s.k
    def Y(s, v): return s.py + s.ph - (v - s.y0) * s.k
    def frame(s): return f'<rect x="{f(s.px)}" y="{f(s.py)}" width="{f(s.pw)}" height="{f(s.ph)}" rx="4" style="fill:var(--surface);stroke:var(--line)"/>'
    def corners(s): return [(s.x0, s.y0), (s.x1, s.y0), (s.x1, s.y1), (s.x0, s.y1)]
    def clipline(s, w, b, c):
        """Endpoints of the line w.x + b = c inside the plot."""
        pts = []
        for (p, q) in zip(s.corners(), s.corners()[1:] + s.corners()[:1]):
            fp, fq = w @ np.array(p) + b - c, w @ np.array(q) + b - c
            if fp == 0: pts.append(p)
            if fp * fq < 0: t = fp / (fp - fq); pts.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
        return pts[:2]
    def band(s, w, b, lo=-1, hi=1):
        """Polygon of the region lo <= w.x + b <= hi inside the plot (Sutherland-Hodgman)."""
        poly = s.corners()
        for sign, c in ((1, lo), (-1, hi)):
            res = []
            for p, q in zip(poly, poly[1:] + poly[:1]):
                fp, fq = sign * (w @ np.array(p) + b - c), sign * (w @ np.array(q) + b - c)
                if fp >= 0: res.append(p)
                if fp * fq < 0: t = fp / (fp - fq); res.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
            poly = res
        return poly
    def line(s, w, b, c, style):
        p = s.clipline(w, b, c)
        return f'<line x1="{f(s.X(p[0][0]))}" y1="{f(s.Y(p[0][1]))}" x2="{f(s.X(p[1][0]))}" y2="{f(s.Y(p[1][1]))}" style="{style}"/>' if len(p) == 2 else ''
    def poly(s, pts, cls, style): return f'<path class="{cls}" d="{path([(s.X(a), s.Y(b)) for a, b in pts])}z" style="{style}"/>'
SOLID = 'stroke:var(--ink);stroke-width:2.4'
DASH = 'stroke:var(--ink-2);stroke-width:1.6;stroke-dasharray:6 5'
def lin_panel(P, X, y, w, b, svs=None, band=True, r=4.2, rr=8.5, rw=2.4):
    s = [P.frame()]
    if band: s.append('<g class="p-slate">' + P.poly(P.band(w, b), 'pf', 'stroke:none;opacity:.55') + '</g>')
    s.append(P.line(w, b, 1, DASH) + P.line(w, b, -1, DASH) + P.line(w, b, 0, SOLID))
    s += [mark(P.X(p[0]), P.Y(p[1]), c, r) for p, c in zip(X, y)]
    if svs is not None: s += [ring(P.X(X[i, 0]), P.Y(X[i, 1]), rr, rw) for i in np.where(svs)[0]]
    return ''.join(s)
def contour(Fg, gx, gy, c, P_):
    """Marching squares: segments of Fg = c, in pixel coordinates."""
    segs = []
    ny, nx = Fg.shape
    for i in range(ny - 1):
        for j in range(nx - 1):
            v = [Fg[i, j] - c, Fg[i, j + 1] - c, Fg[i + 1, j + 1] - c, Fg[i + 1, j] - c]
            p = [(gx[j], gy[i]), (gx[j + 1], gy[i]), (gx[j + 1], gy[i + 1]), (gx[j], gy[i + 1])]
            e = []
            for a in range(4):
                b_ = (a + 1) % 4
                if (v[a] < 0) != (v[b_] < 0):
                    t = v[a] / (v[a] - v[b_]); e.append((p[a][0] + t * (p[b_][0] - p[a][0]), p[a][1] + t * (p[b_][1] - p[a][1])))
            for q in range(0, len(e) - 1, 2): segs.append((e[q], e[q + 1]))
    return ''.join(f'M{f(P_.X(a[0]))},{f(P_.Y(a[1]))}L{f(P_.X(b[0]))},{f(P_.Y(b[1]))}' for a, b in segs)
def cells(P_, fn, nx, ny, level):
    """Shade the plot by fn on an nx x ny grid of cells; level(v) -> (palette class, opacity) or None.
    Runs of equal cells along a row are merged into one rectangle."""
    xs = np.linspace(P_.x0, P_.x1, nx + 1); ys = np.linspace(P_.y0, P_.y1, ny + 1); dx, dy = xs[1] - xs[0], ys[1] - ys[0]
    CX, CY = np.meshgrid((xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2); V = fn(np.c_[CX.ravel(), CY.ravel()]).reshape(CX.shape)
    groups = {}
    for i in range(ny):
        j = 0
        while j < nx:
            key = level(V[i, j]); k = j
            while k + 1 < nx and level(V[i, k + 1]) == key: k += 1
            if key: groups.setdefault(key, []).append(f'M{f(P_.X(xs[j]))},{f(P_.Y(ys[i + 1]))}h{f((k - j + 1) * dx * P_.k + 0.3)}v{f(dy * P_.k + 0.3)}h{f(-(k - j + 1) * dx * P_.k - 0.3)}z')
            j = k + 1
    return ''.join(f'<g class="{c}"><path class="pd" d="{"".join(v)}" style="opacity:{o}"/></g>' for (c, o), v in groups.items())
def sign_level(v): return (CB, .2) if v > 0 else (CA, .2)
def fgrid(P_, fn, n=81):
    gx = np.linspace(P_.x0, P_.x1, n); gy = np.linspace(P_.y0, P_.y1, int(n * (P_.y1 - P_.y0) / (P_.x1 - P_.x0)) + 2); GX, GY = np.meshgrid(gx, gy)
    return fn(np.c_[GX.ravel(), GY.ravel()]).reshape(GX.shape), gx, gy

# ---------------------------------------------------------------- the data
def blobs(n, mA, mB, sd, seed):
    rng = np.random.default_rng(seed)
    X = np.r_[rng.normal(mA, sd, (n, 2)), rng.normal(mB, sd, (n, 2))]; y = np.r_[-np.ones(n), np.ones(n)]
    return X, y
X1, y1 = blobs(15, (2.6, 4.7), (6.6, 2.3), 0.75, 4)          # separable
X1 = np.round(X1, 2)                                          # two decimals, so the simulation can start on exactly these points
H = svm(X1, y1, 1e6)
w1, b1 = H['w'], H['b']; nw1 = float(np.linalg.norm(w1)); marg1 = 2 / nw1
assert np.all(y1 * H['f'](X1) > 1 - 1e-6), 'D1 must be separable'
nums['what'] = dict(w=w1.round(4).tolist(), b=round(b1, 4), margin=round(marg1, 4), nsv=int(H['sv'].sum()), iters=H['iters'])
SEP_JS = '[' + ','.join(f'[{p[0]:g},{p[1]:g},{int(c > 0)}]' for p, c in zip(X1, y1)) + ']'   # pasted into c4svm (x1, x2, class 0/1)
WJS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'site', 'js', 'widgets-ch04b.js')
if SEP_JS not in open(WJS).read(): print('WARNING: c4svm does not hold the current separable points; paste this into its preset:\n' + SEP_JS)
# the simulation's default settings (C = 100) on these points, and C = 0.01
sim = {}
for C_ in (100.0, 0.01):
    Mk = svm(X1, y1, C_); sim[C_] = dict(margin=2 / float(np.linalg.norm(Mk['w'])), nsv=int(Mk['sv'].sum()))
assert abs(sim[100.0]['margin'] - marg1) < 1e-6, 'C = 100 must give the hard margin'
nums['sim'] = {str(k): v for k, v in sim.items()}

# the ring data of the RBF simulation, generated exactly as C4B.make('circles', 36, 8, 0.9) in widgets-ch04b.js
def mulberry(a):
    st = [a & 0xffffffff]; MK = 0xffffffff
    def imul(x, y): return (x * y) & MK
    def r():
        a = (st[0] + 0x6D2B79F5) & MK; st[0] = a
        t = imul(a ^ (a >> 15), 1 | a)
        t = ((t + imul(t ^ (t >> 7), 61 | t)) & MK) ^ t
        return ((t ^ (t >> 14)) & MK) / 4294967296
    return r
def ring_data(n=36, seed=8, s=0.9):
    r = mulberry(seed); X, y = [], []
    def g(): u = 1 - r(); v = r(); return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v)
    for i in range(n):
        c = i % 2; t = 2 * math.pi * r(); R = 0.6 if c else 1.65
        X.append([max(-2.9, min(2.9, R * math.cos(t) + 0.24 * s * g())), max(-2.15, min(2.15, R * math.sin(t) + 0.24 * s * g()))]); y.append(1.0 if c else -1.0)
    return np.array(X), np.array(y)
XR, yR = ring_data()
assert abs(XR[0, 0] - 0.82159) < 1e-5 and abs(XR[2, 0] + 1.719866) < 1e-5, 'ring data must match the widget'
RB = {g_: svm(XR, yR, 10.0, 'rbf', gamma=g_) for g_ in (1.0, 10.0)}
RL = svm(XR, yR, 10.0)
nums['ring'] = dict(nsv1=int(RB[1.0]['sv'].sum()), nsv10=int(RB[10.0]['sv'].sum()), err1=int((yR * RB[1.0]['f'](XR) < 0).sum()), lin_err=int((yR * RL['f'](XR) < 0).sum()))
assert (nums['ring']['nsv1'], nums['ring']['nsv10'], nums['ring']['lin_err']) == (14, 32, 13), ('the widget (node) gives 14, 32 and 13', nums['ring'])
RV = Plot(-2.6, 2.6, -2.25, 0, 0, 1, 1)                     # data extent of the ring plots (pixel box set per figure)

# =============== A. what an SVM is (slides 142, 143) ===============
P = Plot(0.6, 8.7, 0.6, 2, 2, 252, 216)
g = ['<svg class="fig big c4-h15" viewBox="0 0 640 220" role="img" aria-label="Two classes of points and the support vector machine trained on them: a solid separating hyperplane, a shaded band between two dashed lines that is empty of points (the margin), and the two points on the edge of the band circled as support vectors. On the right, two small panels: a linear boundary on separable data, and a curved boundary around a ring of points drawn with a kernel.">']
g.append(P.frame() + ''.join(mark(P.X(p[0]), P.Y(p[1]), c, 5) for p, c in zip(X1, y1)))
g.append('<g class="f">' + '<g class="p-slate">' + P.poly(P.band(w1, b1), 'pf', 'stroke:none;opacity:.55') + '</g>' + P.line(w1, b1, 1, DASH) + P.line(w1, b1, -1, DASH) + P.line(w1, b1, 0, SOLID)
         + ''.join(mark(P.X(p[0]), P.Y(p[1]), c, 5) for p, c in zip(X1, y1)) + '</g>')
u = w1 / nw1
along = np.array([-u[1], u[0]]); along = along * np.sign(along[1] or 1)          # along the boundary, pointing up
c0 = X1[H['sv']].mean(0); c0 = c0 - (u @ c0 + b1 / nw1) * u                      # a point of the boundary near the support vectors
LX = 300                                                                         # the key-concept column
def picto(kind, x, y):
    if kind == 'hyp': return f'<line x1="{x}" y1="{y + 11}" x2="{x + 22}" y2="{y - 11}" style="stroke:var(--ink);stroke-width:2.6;stroke-linecap:round"/>'
    if kind == 'mar': return (f'<line x1="{x}" y1="{y - 12}" x2="{x}" y2="{y + 12}" style="{DASH}"/><line x1="{x + 22}" y1="{y - 12}" x2="{x + 22}" y2="{y + 12}" style="{DASH}"/>'
                              + '<g class="p-purple">' + arrow(x + 11, y, x + 2, y, 'ps', 2, 6) + arrow(x + 11, y, x + 20, y, 'ps', 2, 6) + '</g>')
    return (f'<line x1="{x - 2}" y1="{y + 12}" x2="{x + 24}" y2="{y - 12}" style="stroke:var(--ink-2);stroke-width:1.4;stroke-dasharray:4 3"/>'
            + mark(x + 5, y + 6, -1, 4) + mark(x + 17, y - 5, 1, 4) + ring(x + 5, y + 6, 6.5, 1.8) + ring(x + 17, y - 5, 6.5, 1.8))
pb = c0 + along * 2.2
g2 = ['<g class="f">', leader(P.X(pb[0]), P.Y(pb[1]), LX - 36, 40), picto('hyp', LX - 30, 40),
      text(LX, 36, 'hyperplane', 'h', 'start', ' style="font-size:15px"'), M(LX, 57, r'\(\mathbf{w}^\top\mathbf{x} + b = 0\)', 'ink', 'start', 13)]
pm = c0 - along * 1.6; pA, pB = pm - u / nw1, pm + u / nw1
g2.append('<g class="p-purple">' + arrow(P.X(pm[0]), P.Y(pm[1]), P.X(pA[0]), P.Y(pA[1]), 'ps', 2, 7) + arrow(P.X(pm[0]), P.Y(pm[1]), P.X(pB[0]), P.Y(pB[1]), 'ps', 2, 7) + '</g>')
g2.append(leader(P.X(pB[0]) + 3, P.Y(pB[1]), LX - 36, 184) + picto('mar', LX - 30, 184))
g2.append('<g class="p-purple">' + text(LX, 180, 'margin', 'pt h', 'start', ' style="font-size:15px"') + '</g>' + text(LX, 199, f'empty band, {marg1:.2f} wide', 'sm', 'start', ' style="font-size:12.5px"'))
g2.append('</g>'); g += g2
g3 = ['<g class="f">'] + [ring(P.X(X1[i, 0]), P.Y(X1[i, 1]), 10) for i in np.where(H['sv'])[0]]
sv0 = X1[np.where(H['sv'])[0][-1]]
g3.append(leader(P.X(sv0[0]) + 10, P.Y(sv0[1]), LX - 36, 112) + picto('sv', LX - 30, 112))
g3.append('<g class="p-gold">' + text(LX, 108, 'support vectors', 'pt h', 'start', ' style="font-size:15px"') + '</g>' + text(LX, 127, f'{int(H["sv"].sum())} points fix the line', 'sm', 'start', ' style="font-size:12.5px"'))
g3.append('</g>'); g += g3
# linear vs curved, two mini panels (the deck's "Linear vs. Non-Linear")
SX = 448
Lp = Plot(0.9, 8.4, 1.25, SX, 30, 92, 92)
Rp = Plot(-2.45, 2.45, -2.45, SX + 100, 30, 92, 92)
s = ['<g class="f">', text(SX + 96, 18, 'straight or curved', 'h', 'middle', ' style="font-size:14px"')]
s.append(lin_panel(Lp, X1, y1, w1, b1, r=2.6))
RBm = RB[1.0]
s.append(Rp.frame() + cells(Rp, RBm['f'], 30, 30, sign_level))
Fg, gx, gy = fgrid(Rp, RBm['f'], 61)
s.append(f'<path d="{contour(Fg, gx, gy, 0, Rp)}" style="{SOLID};stroke-width:2;fill:none;stroke-linecap:round"/>')
s += [mark(Rp.X(p[0]), Rp.Y(p[1]), c_, 2.6) for p, c_ in zip(XR, yR)]
s.append(text(SX + 46, 140, 'linear', 'h', 'middle', ' style="font-size:13px"') + text(SX + 46, 156, 'a hyperplane', 'sm', 'middle', ' style="font-size:12px"'))
s.append(text(SX + 146, 140, 'with a kernel', 'h', 'middle', ' style="font-size:13px"') + text(SX + 146, 156, 'a curved boundary', 'sm', 'middle', ' style="font-size:12px"'))
s.append('</g>'); g += s
g.append(mark(SX + 10, 190, -1, 5) + text(SX + 20, 195, 'class A (y = −1)', 'sm', 'start', ' style="font-size:12.5px"') + mark(SX + 10, 210, 1, 5) + text(SX + 20, 215, 'class B (y = +1)', 'sm', 'start', ' style="font-size:12.5px"'))
g.append('</svg>'); out['what'] = ''.join(g)

# =============== B. which line? (slides 144, 145) ===============
def gap(theta):
    u_ = np.array([math.cos(theta), math.sin(theta)]); s_ = X1 @ u_
    lo, hi = s_[y1 < 0].max(), s_[y1 > 0].min(); return hi - lo, u_, (hi + lo) / 2
th_star = math.atan2(w1[1], w1[0])
cands = [th_star + math.radians(34), th_star - math.radians(30), th_star]
idea = []
g = ['<svg class="fig big c4-h16" viewBox="0 0 640 222" role="img" aria-label="The same two classes three times. Each panel shows a different separating line with the widest empty band it allows. The first two bands are narrow; the third, the support vector machine, is the widest.">']
for k, th in enumerate(cands):
    gp, u_, mid = gap(th); assert gp > 0
    w_ = u_ * 2 / gp; b_ = -mid * 2 / gp                       # scaled so that the band is f = -1 .. +1
    idea.append(gp)
    Pk = Plot(0.6, 8.7, 0.95, 4 + k * 214, 20, 204, 176)
    col = 'p-green' if k == 2 else 'p-slate'
    s = [(f'<g class="f">' if k else '<g>'), f'<g class="{col}">' + text(Pk.px + 102, 14, ['line 1', 'line 2', 'the SVM line'][k], 'pt h', 'middle', ' style="font-size:14px"') + '</g>']
    s.append(lin_panel(Pk, X1, y1, w_, b_, band=True, r=4.4))
    s.append(f'<g class="{col}">' + text(Pk.px + 102, 216, f'margin {gp:.2f}' + ['  · narrow', '  · narrow', '  · the widest'][k], 'pt h' if k == 2 else 'h', 'middle', ' style="font-size:15px"') + '</g>')
    s.append('</g>'); g.append(''.join(s))
g.append('</svg>'); out['idea'] = ''.join(g)
assert abs(idea[2] - marg1) < 1e-3, (idea, marg1)
nums['idea'] = [round(v, 3) for v in idea]

# =============== C. the geometry (slide 146) ===============
P = Plot(0.6, 8.7, 0.75, 2, 2, 416, 326)
g = ['<svg class="fig big c4-h20" viewBox="0 0 420 330" role="img" aria-label="The geometry of the margin. The weight vector w is perpendicular to the boundary f(x) = 0. The dashed lines f(x) = +1 and f(x) = -1 each lie a distance 1 over the length of w from the boundary, so the margin is 2 over the length of w wide. A point at score f(x) lies a distance f(x) over the length of w from the boundary.">']
g.append(lin_panel(P, X1, y1, w1, b1, H['sv'], band=True, r=5.4, rr=10))
for c, nm, anc, dx in ((-1, r'\(f(\mathbf{x}) = -1\)', 'end', -5), (1, r'\(f(\mathbf{x}) = +1\)', 'start', 5), (0, r'\(f(\mathbf{x}) = 0\)', 'start', 5)):
    pts = P.clipline(w1, b1, c); p_ = min(pts, key=lambda p: P.Y(p[1]))
    g.append(M(P.X(p_[0]) + dx, P.Y(p_[1]) + (17 if c else 42), BG.format(nm), 'ink', anc, 14))
# w arrow from the boundary
base = c0 + along * 1.15; tip = base + u * 1.45
g.append('<g class="p-green">' + arrow(P.X(base[0]), P.Y(base[1]), P.X(tip[0]), P.Y(tip[1]), 'ps', 2.8, 11) + '</g>'
         + MC(P.X(tip[0]) + 6, P.Y(tip[1]) + 2, r'\(\mathbf{w}\)', 'p-green', 'start', 17))
# 1/|w| on each side of the boundary, as two brackets
pm = c0 - along * 1.1
for sgn in (-1, 1):
    a_, b_ = pm, pm + sgn * u / nw1
    g.append('<g class="p-purple">' + arrow(P.X(a_[0]), P.Y(a_[1]), P.X(b_[0]), P.Y(b_[1]), 'ps', 2.2, 7) + arrow(P.X(b_[0]), P.Y(b_[1]), P.X(a_[0]), P.Y(a_[1]), 'ps', 2.2, 7) + '</g>')
    lp = pm + sgn * u / nw1 / 2 - along * 0.5
    g.append(MC(P.X(lp[0]), P.Y(lp[1]) + 6, BG.format(r'\(\tfrac{1}{\lVert\mathbf{w}\rVert}\)'), 'p-purple', 'middle', 16))
# a point and its distance
fx = H['f'](X1)
qi = int(np.argmax(np.where((y1 > 0) & (fx < 3.2), fx, -1)))
q = X1[qi]; fq = float(fx[qi]); foot = q - (fq / nw1) * u
g.append('<g class="p-orange">' + f'<line class="ps" x1="{f(P.X(q[0]))}" y1="{f(P.Y(q[1]))}" x2="{f(P.X(foot[0]))}" y2="{f(P.Y(foot[1]))}" style="stroke-width:2.6;stroke-dasharray:2 3"/>'
         + f'<circle class="ps" cx="{f(P.X(q[0]))}" cy="{f(P.Y(q[1]))}" r="9" style="fill:none;stroke-width:2.2"/></g>')
mq = (q + foot) / 2
g.append(MC(P.X(mq[0]) + 8, P.Y(mq[1]) - 26, BG.format(r'\(\dfrac{|f(\mathbf{x})|}{\lVert\mathbf{w}\rVert}\)'), 'p-orange', 'start', 15))
g.append('</svg>'); out['geom'] = ''.join(g)
nums['geom'] = dict(point=q.round(3).tolist(), fq=round(fq, 4), dist=round(fq / nw1, 4))

# =============== D. only the support vectors matter (slide 147) ===============
S = H['sv']; Hs = svm(X1[S], y1[S], 1e6)
nums['only'] = dict(w_all=w1.round(4).tolist(), b_all=round(b1, 4), w_sv=Hs['w'].round(4).tolist(), b_sv=round(Hs['b'], 4))
assert np.allclose(Hs['w'], w1, atol=1e-5) and abs(Hs['b'] - b1) < 1e-5
g = ['<svg class="fig big c4-h15" viewBox="0 0 640 222" role="img" aria-label="Left: the SVM trained on all thirty points, with its support vectors circled. Right: the SVM trained on the support vectors alone. The two boundaries and margins are identical.">']
for k, (XX, yy, mm, ttl) in enumerate(((X1, y1, H, f'all {len(y1)} points'), (X1[S], y1[S], Hs, f'only the {int(S.sum())} support vectors'))):
    Pk = Plot(0.6, 8.7, 1.0, 4 + k * 324, 2, 312, 194)
    s = [(f'<g class="f">' if k else '<g>'), lin_panel(Pk, XX, yy, mm['w'], mm['b'], mm['sv'], r=5), text(Pk.px + 156, 216, f'trained on {ttl}' + ('' if k == 0 else ': the same line'), 'h', 'middle', ' style="font-size:16px"')]
    s.append('</g>'); g.append(''.join(s))
g.append('</svg>'); out['only'] = ''.join(g)

# =============== E. training and using an SVM (slide 148) ===============
def box(x, y, w, h, col, label, sub, fs=14, rx=8):
    return (f'<g class="{col}"><rect class="pf" x="{f(x - w / 2)}" y="{f(y - h / 2)}" width="{f(w)}" height="{f(h)}" rx="{rx}" style="stroke-width:1.6"/>'
            f'<text class="pt h" x="{f(x)}" y="{f(y - 3)}" text-anchor="middle" style="font-size:{fs}px">{label}</text></g>' + M(x, y + 16, sub, '', 'middle', 12.5))
g = ['<svg class="fig big c4-h13" viewBox="0 0 640 196" role="img" aria-label="How an SVM is trained and used: training data, choose a kernel (linear, polynomial or RBF), solve the quadratic program with SMO, two weights at a time, keep the support vectors (the points with nonzero weight), then classify a new point by the sign of f(x). The settings C and gamma feed into the solver.">']
steps = [('p-slate', 'training data', 'scaled features', 80, 56, 140), ('p-gold', 'choose a kernel', 'linear, polynomial, RBF', 248, 56, 160),
         ('p-blue', 'solve the QP', r'SMO: two \(\alpha_i\) at a time', 432, 56, 172), ('p-green', 'keep the support vectors', r'points with \(\alpha_i &gt; 0\)', 432, 150, 208),
         ('p-purple', 'classify a new point', r'by the sign of \(f(\mathbf{x})\)', 170, 150, 190)]
for k, (col, a, b, x, y, w) in enumerate(steps):
    s = (f'<g class="f">' if k else '<g>') + box(x, y, w, 56, col, a, b)
    if k == 1: s += garrow(150, 56, 166, 56)
    if k == 2: s += garrow(328, 56, 344, 56)
    if k == 3: s += garrow(432, 84, 432, 120)
    if k == 4: s += garrow(326, 150, 267, 150)
    g.append(s + '</g>')
g.append('<g class="f"><g class="p-orange"><rect class="pf" x="545" y="34" width="88" height="44" rx="8" style="stroke-width:1.6"/></g>' + MC(589, 54, r'\(C,\ \gamma\)', 'p-orange', 'middle', 15)
         + text(589, 72, 'settings', 'sm', 'middle') + garrow(544, 56, 520, 56, 'p-orange') + '</g>')
g.append('</svg>'); out['flow'] = ''.join(g)

# =============== F. the soft margin with slack (slide 149) ===============
X2, y2 = blobs(20, (3.2, 4.4), (6.0, 2.8), 1.05, 9)
Sm = svm(X2, y2, 1.0); w2, b2 = Sm['w'], Sm['b']; nw2 = float(np.linalg.norm(w2))
m2 = y2 * Sm['f'](X2); xi = np.maximum(0, 1 - m2)
cat = np.where(xi < 1e-6, 0, np.where(xi <= 1, 1, 2))
nums['soft'] = dict(w=w2.round(4).tolist(), b=round(b2, 4), margin=round(2 / nw2, 3), n0=int((cat == 0).sum()), n1=int((cat == 1).sum()), n2=int((cat == 2).sum()),
                    nsv=int(Sm['sv'].sum()), sumxi=round(float(xi.sum()), 3), obj=round(float(0.5 * w2 @ w2 + xi.sum()), 3))
lo2, hi2 = X2.min(0) - 0.35, X2.max(0) + 0.35
P = Plot(lo2[0], hi2[0], lo2[1], 2, 2, 236 * (hi2[0] - lo2[0]) / (hi2[1] - lo2[1]), 236)
VW = P.pw + 4
g = [f'<svg class="fig big c4-h15" viewBox="0 0 640 240" role="img" aria-label="Overlapping classes with a soft-margin SVM, C = 1. Points inside the band and points on the wrong side are joined to their own margin line by a segment whose length is their slack. Gold segments mark points inside the band; purple segments mark misclassified points.">']
g.append(lin_panel(P, X2, y2, w2, b2, r=5))
segs = ['<g class="f">']
for i in np.where(cat > 0)[0]:
    tgt = X2[i] + y2[i] * xi[i] / nw2 * (w2 / nw2); col = 'p-gold' if cat[i] == 1 else 'p-purple'
    segs.append(f'<g class="{col}"><line class="ps" x1="{f(P.X(X2[i, 0]))}" y1="{f(P.Y(X2[i, 1]))}" x2="{f(P.X(tgt[0]))}" y2="{f(P.Y(tgt[1]))}" style="stroke-width:3.4"/>'
                f'<circle class="ps" cx="{f(P.X(X2[i, 0]))}" cy="{f(P.Y(X2[i, 1]))}" r="8" style="fill:none;stroke-width:2.2"/></g>')
# one example of each kind, joined to its large label on the right
LX = VW + 46
ex0 = int(np.argmax(np.where(cat == 0, -np.abs(m2 - 1.6) + 10 * (y2 > 0), -99)))      # a point well beyond its margin line
picks = [(0, ex0, 'p-slate', 'ξ = 0', f'on or beyond its margin line: {nums["soft"]["n0"]} points'),
         (1, int(np.argmax(np.where(cat == 1, xi, -1))), 'p-gold', '0 &lt; ξ ≤ 1', f'inside the band: {nums["soft"]["n1"]} points'),
         (2, int(np.argmax(np.where(cat == 2, xi, -1))), 'p-purple', 'ξ &gt; 1', f'on the wrong side: {nums["soft"]["n2"]} point' + ('s' if nums['soft']['n2'] != 1 else ''))]
order = sorted(range(3), key=lambda k: P.Y(X2[picks[k][1], 1]))
for k, (c_, i, col, big, small) in enumerate(picks):
    yy = 44 + order.index(k) * 66
    segs.append(leader(P.X(X2[i, 0]) + 9, P.Y(X2[i, 1]), LX - 8, yy - 5))
    if c_ == 0: segs.append(f'<g class="p-slate"><circle class="ps" cx="{f(P.X(X2[i, 0]))}" cy="{f(P.Y(X2[i, 1]))}" r="8" style="fill:none;stroke-width:2.2"/></g>')
    segs.append(f'<g class="{col}">' + text(LX, yy, big + (f' (here {xi[i]:.2f})' if c_ else ''), 'pt h', 'start', ' style="font-size:19px"') + '</g>' + text(LX, yy + 21, small, 'sm', 'start', ' style="font-size:14px"'))
segs.append(MC(LX, 224, r'\(C\) sets the trade-off (here \(C = 1\))', 'p-slate', 'start', 17))
segs.append('</g>'); g += segs
g.append('</svg>'); out['soft'] = ''.join(g)

# =============== G. the role of C (slide 149) ===============
cv = []
g = ['<svg class="fig big c4-h16" viewBox="0 0 640 232" role="img" aria-label="The same overlapping data fitted with C = 0.01, C = 1 and C = 100. Small C gives a wide band with many support vectors; large C a narrow band with few.">']
for k, C in enumerate((0.01, 1.0, 100.0)):
    Mk = svm(X2, y2, C); wk = Mk['w']; nk = float(np.linalg.norm(wk)); errs = int((y2 * Mk['f'](X2) < 0).sum())
    cv.append(dict(C=C, margin=r2(2 / nk), nsv=int(Mk['sv'].sum()), errors=errs))    # one string per quantity, used by figure and prose
    Pk = Plot(-0.2, 7.9, 0.8, 4 + k * 214, 20, 204, 172)
    s = [(f'<g class="f">' if k else '<g>'), text(Pk.px + 102, 14, f'C = {C:g}', 'h', 'middle', ' style="font-size:15px"')]
    s.append(lin_panel(Pk, X2, y2, wk, Mk['b'], Mk['sv'], r=4, rr=6, rw=1.4))
    s.append(text(Pk.px + 102, 210, f'margin {cv[-1]["margin"]}', 'h', 'middle', ' style="font-size:15px"'))
    s.append(text(Pk.px + 102, 228, f'{cv[-1]["nsv"]} support vectors, {errs} error' + ('s' if errs != 1 else ''), 'sm', 'middle', ' style="font-size:13px"'))
    s.append('</g>'); g.append(''.join(s))
g.append('</svg>'); out['cvals'] = ''.join(g)
assert cv[1]['margin'] == r2(2 / nw2)
nums['cvals'] = cv

# =============== H. the hinge loss (slides 150, 151) ===============
X0, Y0, SX, SY = 64, 214, 112, 44                       # m from -2 to 3, loss from 0 to 4
def hx(m): return X0 + (m + 2) * SX
def hy(v): return Y0 - min(v, 4.15) * SY
ms = np.linspace(-2, 3, 201)
g = ['<svg class="fig big c4-h13" viewBox="0 0 640 262" role="img" aria-label="Four losses against y times f(x). Below 0 the point is misclassified, between 0 and 1 it is inside the margin, above 1 it is beyond the margin. The hinge loss falls in a straight line to zero at 1 and stays at zero. The logistic loss is never exactly zero. The squared loss rises again for confident points.">']
for (a, b_, col, lab) in ((-2, 0, 'p-rose', 'misclassified'), (0, 1, 'p-gold', 'inside the margin'), (1, 3, 'p-green', 'beyond the margin')):
    g.append(f'<g class="{col}"><rect class="pf" x="{f(hx(a))}" y="{f(hy(4.15))}" width="{f(hx(b_) - hx(a))}" height="{f(Y0 - hy(4.15))}" style="stroke:none;opacity:.5"/>'
             + text((hx(a) + hx(b_)) / 2, hy(4.15) - 8, lab, 'pt h', 'middle', ' style="font-size:15px"') + '</g>')
g.append(f'<line class="axis" x1="{X0}" y1="{Y0}" x2="{f(hx(3))}" y2="{Y0}"/><line class="axis" x1="{f(hx(0))}" y1="{Y0}" x2="{f(hx(0))}" y2="{f(hy(4.15))}"/>')
for m in (-2, -1, 0, 1, 2, 3): g.append(text(hx(m), Y0 + 20, f'{m:g}'.replace('-', '−'), 'sm', 'middle', ' style="font-size:14px"'))
for v in (1, 2, 3, 4): g.append(text(hx(0) - 7, hy(v) + 5, str(v), 'sm', 'end', ' style="font-size:14px"'))
g.append(M(hx(1.5), Y0 + 44, r'\(y_i\, f(\mathbf{x}_i)\)', 'ink', 'middle', 15) + text(X0 - 8, hy(2) + 5, 'loss', 'sm', 'end', ' style="font-size:14px"'))
g.append(f'<path d="{path([(hx(-2), hy(1)), (hx(0), hy(1)), (hx(0), hy(0)), (hx(3), hy(0))])}" style="fill:none;stroke:var(--ink-2);stroke-width:1.8;stroke-dasharray:4 4"/>' + text(hx(-1.95), hy(1) - 7, '0/1 loss', 'sm', 'start', f' style="font-size:13.5px;{HALO}"'))
g.append('<g class="f"><g class="p-purple">' + f'<path class="ps" d="{path([(hx(-2), hy(3)), (hx(1), hy(0)), (hx(3), hy(0))])}" style="fill:none;stroke-width:3.6"/>'
         + f'<circle class="pd" cx="{f(hx(1))}" cy="{f(hy(0))}" r="5"/>' + text(hx(-1.95), hy(3.3), 'hinge', 'pt h', 'start', f' style="font-size:16px;{HALO}"') + '</g></g>')
lg = [(hx(m), hy(math.log(1 + math.exp(-m)))) for m in ms]
sq = [(hx(m), hy((1 - m) ** 2)) for m in ms if (1 - m) ** 2 <= 4.15]
g.append('<g class="f"><g class="p-blue">' + f'<path class="ps" d="{path(lg)}" style="fill:none;stroke-width:2.4"/>' + text(hx(2.15), hy(0.55), 'logistic (4.3)', 'pt h', 'middle', f' style="font-size:14px;{HALO}"') + '</g>'
         + '<g class="p-orange">' + f'<path class="ps" d="{path(sq)}" style="fill:none;stroke-width:2.2;stroke-dasharray:7 4"/>' + text(hx(2.95), hy(3.3), 'squared', 'pt h', 'end', f' style="font-size:14px;{HALO}"') + '</g></g>')
g.append('</svg>'); out['hinge'] = ''.join(g)
nums['hinge'] = {str(m): dict(hinge=max(0, 1 - m), logistic=round(math.log(1 + math.exp(-m)), 3), squared=(1 - m) ** 2) for m in (-1, 0.4, 2.5)}

# small hinge sketches for the "why the hinge" cards (colored by the card's palette class)
PS = 'fill:none;stroke:var(--pc);stroke-linecap:round;stroke-linejoin:round'
def sketch(kind):
    x0, y0 = 8, 40; sx = 20                                   # m from -0.4 to 4.4 (x 0..), loss: 1 unit = 14 px
    hxs = lambda m: x0 + (m + 0.3) * sx; hys = lambda v: y0 - v * 14
    s = [f'<svg viewBox="0 0 110 46" aria-hidden="true" style="display:block;width:100%;height:4.2em;margin:.35em 0 .15em">',
         f'<line x1="4" y1="{y0}" x2="106" y2="{y0}" style="stroke:var(--ink-2);stroke-width:1"/><line x1="{f(hxs(0))}" y1="{y0}" x2="{f(hxs(0))}" y2="4" style="stroke:var(--ink-2);stroke-width:1"/>']
    hinge = path([(hxs(-0.3), hys(1.3)), (hxs(1), hys(0)), (hxs(4.6), hys(0))])
    if kind == 'margin':      # the flat part beyond the margin, highlighted
        s.append(f'<path d="{hinge}" style="{PS};stroke-width:2;opacity:.5"/><path d="{path([(hxs(1), hys(0)), (hxs(4.6), hys(0))])}" style="{PS};stroke-width:4.4"/>')
        s.append(f'<line x1="{f(hxs(1))}" y1="{y0 + 3}" x2="{f(hxs(1))}" y2="6" style="stroke:var(--ink-2);stroke-width:1;stroke-dasharray:2 2"/>')
    elif kind == 'sparse':    # points on the flat part have zero loss: hollow; points on the slope carry loss: filled
        s.append(f'<path d="{hinge}" style="{PS};stroke-width:2"/>')
        s += [f'<circle cx="{f(hxs(m))}" cy="{f(hys(max(0, 1 - m)))}" r="3.2" style="fill:var(--pc)"/>' for m in (-0.1, 0.35, 0.75)]
        s += [f'<circle cx="{f(hxs(m))}" cy="{f(hys(0))}" r="3.2" style="{PS};stroke-width:1.5;fill:var(--surface)"/>' for m in (1.6, 2.2, 2.8, 3.4, 4.0)]
    else:                     # convex, with a corner at y f = 1
        s.append(f'<path d="{hinge}" style="{PS};stroke-width:2.4"/><circle cx="{f(hxs(1))}" cy="{f(hys(0))}" r="6" style="{PS};stroke-width:1.6"/>')
    s.append('</svg>')
    return ''.join(s)
out['hs1'], out['hs2'], out['hs3'] = sketch('margin'), sketch('sparse'), sketch('corner')
# header icons of the comparison table: the log loss (smooth) and the hinge (a corner)
ms2 = np.linspace(-1.5, 3, 40)
out['ic_log'] = ('<svg viewBox="0 0 40 20" aria-hidden="true" style="width:2.2em;height:1.1em;vertical-align:-.15em;margin-right:.35em">'
                 f'<path d="{path([(4 + (m + 1.5) * 7.5, 18 - math.log(1 + math.exp(-m)) * 6.5) for m in ms2])}" style="fill:none;stroke:currentColor;stroke-width:2.2"/></svg>')
out['ic_hinge'] = ('<svg viewBox="0 0 40 20" aria-hidden="true" style="width:2.2em;height:1.1em;vertical-align:-.15em;margin-right:.35em">'
                   f'<path d="M4,{f(18 - 2.5 * 6.5)}L{f(4 + 2.5 * 7.5)},18L38,18" style="fill:none;stroke:currentColor;stroke-width:2.2"/></svg>')

# =============== I. the RBF kernel (slides 153, 154, 159) ===============
GAM = [(0.1, 'p-green'), (0.5, 'p-blue'), (2, 'p-purple'), (10, 'p-rose')]
LX0, LY0, LW, LH = 52, 206, 236, 170
def kx(d): return LX0 + d / 3 * LW
def ky(v): return LY0 - v * LH
g = ['<svg class="fig big c4-h16" viewBox="0 0 640 262" role="img" aria-label="Left: the RBF kernel k against the distance between two points for gamma 0.1, 0.5, 2 and 10. Every curve starts at 1 and falls to 0; a large gamma falls fast. Right: the score f(x) of an RBF support vector machine on a ring of points, as a heat map. Each support vector carries a bump of color, blue for the inner class and rose for the ring; where the bumps cancel, f(x) = 0, the closed boundary.">']
g.append(f'<line class="axis" x1="{LX0}" y1="{LY0}" x2="{f(kx(3))}" y2="{LY0}"/><line class="axis" x1="{LX0}" y1="{LY0}" x2="{LX0}" y2="{f(ky(1.08))}"/>')
for d in (0, 1, 2, 3): g.append(text(kx(d), LY0 + 18, str(d), 'sm', 'middle', ' style="font-size:13.5px"'))
for v in (0, 0.5, 1): g.append(text(LX0 - 7, ky(v) + 5, f'{v:g}', 'sm', 'end', ' style="font-size:13.5px"'))
g.append(M(kx(1.5), LY0 + 42, r'distance \(\lVert\mathbf{x}-\mathbf{z}\rVert\)', 'ink', 'middle', 14) + M(LX0 + 8, ky(1.1) + 2, r'\(k(\mathbf{x},\mathbf{z}) = e^{-\gamma\lVert\mathbf{x}-\mathbf{z}\rVert^2}\)', 'ink', 'start', 14))
ds = np.linspace(0, 3, 121)
for k, (gm, col) in enumerate(GAM):
    pts = [(kx(d), ky(math.exp(-gm * d * d))) for d in ds]
    lx = {0.1: (2.3, 0.66), 0.5: (1.18, 0.66), 2: (0.66, 0.38), 10: (0.4, 0.12)}[gm]
    g.append(f'<g class="{col}"><path class="ps" d="{path(pts)}" style="fill:none;stroke-width:2.6"/></g>' + MC(kx(lx[0]) + 4, ky(lx[1]), BG.format(rf'\(\gamma = {gm:g}\)'), col, 'start', 14))
# right: f(x) of the RBF SVM on the ring data (gamma = 1, C = 10), a heat map
RB1 = RB[1.0]
Rp = Plot(-2.55, 2.55, -2.2, 352, 24, 280, 216)
fmax = float(np.abs(RB1['f'](XR)).max())
def heat_level(v):
    q = min(7, int(abs(v) / (fmax / 7.5)))
    return ((CB if v > 0 else CA), round(0.08 + 0.085 * q, 3))
s = ['<g class="f">', Rp.frame(), cells(Rp, RB1['f'], 84, 65, heat_level)]
Fg, gx, gy = fgrid(Rp, RB1['f'], 111)
s.append(f'<path d="{contour(Fg, gx, gy, 0, Rp)}" style="{SOLID};stroke-width:2.8;fill:none;stroke-linecap:round"/>')
s += [mark(Rp.X(p[0]), Rp.Y(p[1]), c_, 4.4) for p, c_ in zip(XR, yR)]
s += [ring(Rp.X(XR[i, 0]), Rp.Y(XR[i, 1]), 8, 1.8) for i in np.where(RB1['sv'])[0]]
s.append(M(Rp.px + Rp.pw / 2, 14, rf'\(f(\mathbf{{x}})\) of an RBF SVM, \(\gamma = 1\)', 'ink h', 'middle', 14.5))
s.append(text(Rp.px + Rp.pw / 2, 258, f'one bump per support vector (ringed, {nums["ring"]["nsv1"]}); solid: f(x) = 0', 'sm', 'middle', ' style="font-size:13px"'))
s.append('</g>'); g += s
g.append('</svg>'); out['rbf'] = ''.join(g)

# =============== simdisk: similarity of a near and a far point (slide 159) ===============
x_, z_ = np.array([1.0, 2.0]), np.array([3.0, 4.0])
near, far = np.array([1.5, 2.2]), np.array([5.0, 6.0])
GE = 0.5                                                     # gamma = 1/(2 sigma^2) with the deck's sigma = 1
P = Plot(-2.3, 6.4, -1.25, 4, 4, 292, 292)
g = ['<svg class="fig big c4-h16" viewBox="0 0 300 300" role="img" aria-label="The point x = (1, 2) with circles of equal RBF similarity around it (gamma 0.5): 0.5, 0.1 and 0.01. The near point (1.5, 2.2) sits deep inside the 0.5 circle, similarity 0.865. The far point (5, 6) lies far outside the 0.01 circle, similarity about one in ten million.">', P.frame()]
for kk, (lev, op) in enumerate(((0.01, .16), (0.1, .3), (0.5, .5))):
    rad = math.sqrt(math.log(1 / lev) / GE)
    g.append(f'<g class="p-green"><circle class="pd" cx="{f(P.X(x_[0]))}" cy="{f(P.Y(x_[1]))}" r="{f(rad * P.k)}" style="opacity:{op}"/></g>')
    ang = math.radians(-58)
    g.append(text(P.X(x_[0]) + rad * P.k * math.cos(ang) + 3, P.Y(x_[1]) - rad * P.k * math.sin(ang) + 4 + 12, f'{lev:g}', 'sm', 'start', f' style="font-size:14.5px;{HALO}"'))
g.append(f'<g class="p-slate"><circle class="pd" cx="{f(P.X(x_[0]))}" cy="{f(P.Y(x_[1]))}" r="5.5"/></g>' + M(P.X(x_[0]) - 8, P.Y(x_[1]) + 4, r'\(\mathbf{x}\)', 'ink h', 'end', 16))
g.append(f'<g class="p-blue"><circle class="pd" cx="{f(P.X(near[0]))}" cy="{f(P.Y(near[1]))}" r="5"/></g>')
g.append(f'<g class="p-rose"><circle class="pd" cx="{f(P.X(far[0]))}" cy="{f(P.Y(far[1]))}" r="5.5"/></g>')
kn, kf = math.exp(-GE * ((x_ - near) ** 2).sum()), math.exp(-GE * ((x_ - far) ** 2).sum())
g.append(f'<g class="p-blue">' + text(P.X(near[0]) + 4, P.Y(near[1]) - 38, f'near: k = {kn:.3f}', 'pt h', 'start', f' style="font-size:16px;{HALO}"') + '</g>'
         + leader(P.X(near[0]) + 2, P.Y(near[1]) - 6, P.X(near[0]) + 14, P.Y(near[1]) - 32))
g.append(f'<g class="p-rose">' + text(P.X(far[0]) - 4, P.Y(far[1]) + 26, 'far: k ≈ 0', 'pt h', 'end', f' style="font-size:16px;{HALO}"') + '</g>')
g.append(text(P.px + 8, P.py + 19, 'circles: equal similarity', 'sm', 'start', ' style="font-size:15px"'))
g.append('</svg>'); out['simdisk'] = ''.join(g)

# =============== pred1: the starting picture of the linear simulation ===============
P = Plot(0.6, 8.7, 0.95, 2, 2, 356, 266)
fx = H['f'](X1)
cand = []
for i in np.where(~H['sv'] & (y1 * fx > 2.2))[0]:
    tip = X1[i] + y1[i] * u * 1.1
    if P.x0 + 0.3 < tip[0] < P.x1 - 0.3 and P.y0 + 0.3 < tip[1] < P.y1 - 0.3: cand.append((y1[i] * fx[i], i, tip))
_, fi, ftip = max(cand)
g = ['<svg class="fig big c4-h20" viewBox="0 0 360 270" role="img" aria-label="The simulation at the start: thirty points, the boundary, the shaded margin with its two support vectors circled, and one point far from the boundary circled with a dashed arrow showing where it is dragged, further away.">']
g.append(lin_panel(P, X1, y1, w1, b1, H['sv'], r=5.2, rr=10))
g.append(f'<g class="p-orange"><circle class="ps" cx="{f(P.X(X1[fi, 0]))}" cy="{f(P.Y(X1[fi, 1]))}" r="11" style="fill:none;stroke-width:2.4;stroke-dasharray:4 3"/>'
         + f'<line class="ps" x1="{f(P.X(X1[fi, 0]) + (ftip[0] - X1[fi, 0]) * 0.15 * P.k)}" y1="{f(P.Y(X1[fi, 1]) - (ftip[1] - X1[fi, 1]) * 0.15 * P.k)}" x2="{f(P.X(ftip[0]))}" y2="{f(P.Y(ftip[1]))}" style="stroke-width:2.4;stroke-dasharray:6 4"/>'
         + arrow(P.X(ftip[0]) - (ftip[0] - X1[fi, 0]) * 0.01, P.Y(ftip[1]) + (ftip[1] - X1[fi, 1]) * 0.01, P.X(ftip[0]) + (ftip[0] - X1[fi, 0]) * 8, P.Y(ftip[1]) - (ftip[1] - X1[fi, 1]) * 8, 'ps', 2.4, 10)
         + text(P.X(X1[fi, 0]), P.Y(X1[fi, 1]) + 28 * (1 if X1[fi, 1] > 3 else -1), 'drag', 'pt h', 'middle', f' style="font-size:15px;{HALO}"') + '</g>')
g.append(text(P.px + 10, P.py + 20, f'C = 100, margin {marg1:.2f}', 'h', 'start', f' style="font-size:14px;{HALO}"'))
g.append('</svg>'); out['pred1'] = ''.join(g)

# =============== pred2: the starting picture of the RBF simulation ===============
P = Plot(-2.6, 2.6, -2.25, 2, 2, 316, 316 * 4.5 / 5.2)
g = [f'<svg class="fig big c4-h20" viewBox="0 0 320 {f(P.ph + 4)}" role="img" aria-label="The RBF simulation at the start: the ring data, the closed boundary of an RBF support vector machine with gamma 1, and its {nums["ring"]["nsv1"]} support vectors circled.">']
g.append(P.frame() + cells(P, RB1['f'], 52, 45, sign_level))
Fg, gx, gy = fgrid(P, RB1['f'], 111)
g.append(f'<path d="{contour(Fg, gx, gy, 1, P)}{contour(Fg, gx, gy, -1, P)}" style="{DASH};stroke-width:1.3;fill:none"/>')
g.append(f'<path d="{contour(Fg, gx, gy, 0, P)}" style="{SOLID};fill:none;stroke-linecap:round"/>')
g += [mark(P.X(p[0]), P.Y(p[1]), c_, 5) for p, c_ in zip(XR, yR)]
g += [ring(P.X(XR[i, 0]), P.Y(XR[i, 1]), 9.5, 2) for i in np.where(RB1['sv'])[0]]
g.append(M(P.px + 10, P.py + 20, BG.format(rf'\(\gamma = 1\): {nums["ring"]["nsv1"]} support vectors'), 'ink h', 'start', 14))
g.append('</svg>'); out['pred2'] = ''.join(g)

# =============== J. three kernels on the same data (slides 155, 160) ===============
def moons(n, noise, seed):
    rng = np.random.default_rng(seed); t = rng.uniform(0, np.pi, n); c = np.arange(n) % 2
    x = np.where(c == 0, np.cos(t), 1 - np.cos(t)); yy = np.where(c == 0, np.sin(t), 0.5 - np.sin(t))
    return np.c_[x, yy] + rng.normal(0, noise, (n, 2)), np.where(c == 0, -1.0, 1.0)
Xm, ym = moons(80, 0.18, 3); Xt, yt = moons(1000, 0.18, 4)
KS = [('lin', {}, 'linear', 'p-slate', ['✓ fast on many features', '✓ no parameters to tune', '✗ straight boundaries only']),
      ('poly', dict(deg=3, c0=1.0), 'polynomial, degree 3', 'p-gold', ['✓ smooth curved boundaries', '✗ overfits at high degree', '✗ numerically unstable']),
      ('rbf', dict(gamma=2.0), r'RBF, \(\gamma = 2\)', 'p-green', ['✓ the most flexible', '✓ the usual default', r'✗ needs careful \(\gamma\) tuning'])]
k3 = []
g = ['<svg class="fig big xl c4-h22" viewBox="0 0 640 336" role="img" aria-label="The same two-moons data classified with a linear kernel, a polynomial kernel of degree 3 and an RBF kernel. The linear boundary is a straight line and misclassifies the tips of the moons; the polynomial boundary bends once; the RBF boundary follows the moons. Under each panel: held-out accuracy, the number of support vectors, two strengths or weaknesses and one more.">']
for k, (kind, kw, name, col, pc) in enumerate(KS):
    C = 1.0
    Mk = svm(Xm, ym, C, kind, **kw)
    acc = float(np.mean(np.sign(Mk['f'](Xt)) == yt)); k3.append(dict(kernel=name, acc=round(acc, 3), nsv=int(Mk['sv'].sum()), iters=Mk['iters']))
    Pk = Plot(-1.45, 2.45, -1.0, 8 + k * 212, 24, 200, 176)
    Fg, gx, gy = fgrid(Pk, Mk['f'], 81)
    s = [(f'<g class="f">' if k else '<g>'), MC(Pk.px + 100, 16, name, col, 'middle', 15), Pk.frame(), cells(Pk, Mk['f'], 40, 35, lambda v: (CB, .2) if v > 0 else (CA, .2))]
    s.append(f'<path d="{contour(Fg, gx, gy, 1, Pk)}{contour(Fg, gx, gy, -1, Pk)}" style="{DASH};stroke-width:1.2;fill:none"/>')
    s.append(f'<path d="{contour(Fg, gx, gy, 0, Pk)}" style="{SOLID};fill:none;stroke-linecap:round"/>')
    s += [mark(Pk.X(p[0]), Pk.Y(p[1]), c_, 3.2) for p, c_ in zip(Xm, ym)]
    s.append(text(Pk.px + 100, 221, f'held-out accuracy {100 * acc:.1f}%', 'h', 'middle', ' style="font-size:14px"'))
    s.append(text(Pk.px + 100, 239, f'{int(Mk["sv"].sum())} support vectors', 'sm', 'middle', ' style="font-size:13px"'))
    for j, line in enumerate(pc):
        cc = 'p-green' if line.startswith('✓') else 'p-rose'
        s.append(MC(Pk.px + 100, 268 + j * 22, line, cc, 'middle', 14, bold=False) if '\\(' in line else f'<g class="{cc}">' + text(Pk.px + 100, 268 + j * 22, line, 'pt', 'middle', ' style="font-size:14px"') + '</g>')
    s.append('</g>'); g.append(''.join(s))
g.append('</svg>'); out['kern3'] = ''.join(g)
nums['kern3'] = k3

# =============== K. the kernel examples of slides 156-159 ===============
phi3 = lambda v: np.array([v[0] ** 2, math.sqrt(2) * v[0] * v[1], v[1] ** 2])                     # (x^T z)^2, c = 0
phi6 = lambda v: np.array([1, math.sqrt(2) * v[0], math.sqrt(2) * v[1], v[0] ** 2, math.sqrt(2) * v[0] * v[1], v[1] ** 2])   # (x^T z + 1)^2
ex = dict(lin=float(x_ @ z_), poly0=float((x_ @ z_) ** 2), poly1=float((x_ @ z_ + 1) ** 2),
          phi3x=phi3(x_).round(4).tolist(), phi3z=phi3(z_).round(4).tolist(), phi3dot=float(phi3(x_) @ phi3(z_)), phi3terms=(phi3(x_) * phi3(z_)).round(6).tolist(),
          phi6dot=float(phi6(x_) @ phi6(z_)), phi6terms=(phi6(x_) * phi6(z_)).round(6).tolist(),
          dnear=float(((x_ - near) ** 2).sum()), knear=kn, dfar=float(((x_ - far) ** 2).sum()), kfar=kf)
assert abs(ex['phi3dot'] - ex['poly0']) < 1e-9 and abs(ex['phi6dot'] - ex['poly1']) < 1e-9
nums['ex'] = ex
t3, t6 = [round(v) for v in ex['phi3terms']], [round(v) for v in ex['phi6terms']]
assert np.allclose(ex['phi3terms'], t3) and np.allclose(ex['phi6terms'], t6)

# numbers quoted in the prose (layout410 fills @@key@@ with them)
so, cvn = nums['soft'], nums['cvals']
out.update(
    w_m=r2(marg1), w_nsv=str(nums['what']['nsv']), w_n=str(len(y1)), w_w=f'({w1[0]:.3f}, {w1[1]:.3f})', o_w=f'({Hs["w"][0]:.3f}, {Hs["w"][1]:.3f})', o_b=r3(Hs['b']), w_b=r3(b1), w_nw=r3(nw1),
    i1=r2(idea[0]), i2=r2(idea[1]), i3=r2(idea[2]),
    g_f=r2(fq), g_d=r2(fq / nw1),
    s_m=r2(2 / nw2), s_n0=str(so['n0']), s_n1=str(so['n1']), s_n2=str(so['n2']), s_nsv=str(so['nsv']), s_n=str(len(y2)), s_xi=r2(xi.sum()),
    c1_m=cvn[0]['margin'], c1_sv=str(cvn[0]['nsv']), c1_e=str(cvn[0]['errors']), c2_m=cvn[1]['margin'], c2_sv=str(cvn[1]['nsv']), c2_e=str(cvn[1]['errors']),
    c3_m=cvn[2]['margin'], c3_sv=str(cvn[2]['nsv']), c3_e=str(cvn[2]['errors']),
    sim_m100=r2(sim[100.0]['margin']), sim_sv100=str(sim[100.0]['nsv']), sim_m001=r2(sim[0.01]['margin']), sim_sv001=str(sim[0.01]['nsv']),
    rg_n=str(len(yR)), rg_sv1=str(nums['ring']['nsv1']), rg_sv10=str(nums['ring']['nsv10']), rg_lin=str(nums['ring']['lin_err']),
    k_l=f'{100 * k3[0]["acc"]:.1f}', k_p=f'{100 * k3[1]["acc"]:.1f}', k_r=f'{100 * k3[2]["acc"]:.1f}', k_lsv=str(k3[0]['nsv']), k_psv=str(k3[1]['nsv']), k_rsv=str(k3[2]['nsv']),
    e_lin=f'{ex["lin"]:g}', e_p0=f'{ex["poly0"]:g}', e_p1=f'{ex["poly1"]:g}', e_t3=' + '.join(map(str, t3)), e_t6=' + '.join(map(str, t6)),
    e_dn=f'{ex["dnear"]:.2f}', e_kn=f'{ex["knear"]:.3f}', e_df=f'{ex["dfar"]:g}', e_kf=f'{ex["kfar"]:.1e}'.replace('e-0', ' \\times 10^{-').replace('e-', ' \\times 10^{-') + '}')
json.dump(out, open('fig410.json', 'w'))
print(json.dumps(nums, indent=1, default=str))
