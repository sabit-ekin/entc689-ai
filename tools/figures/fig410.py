"""Section 4.10 figures (Chapter 1 layout). The pictures come from the Supervised Machine Learning deck, slides 141-162
(support vector machines), recreated with the section's own data:
  what      a trained SVM with its hyperplane, margin and support vectors labeled (slides 142, 143)
  idea      three separating lines and the widest band each one allows (slides 144, 145)
  geom      the geometry: w, the lines f = -1, 0, +1, a point's distance, the margin width 2/|w| (slide 146)
  only      the same boundary from all the points and from the support vectors alone (slide 147)
  flow      how an SVM is trained and used, as a flowchart (slide 148)
  soft      a soft-margin SVM on overlapping data with the slack of every violating point (slide 149)
  cvals     the same data at C = 0.01, 1 and 100 (slide 149)
  hinge     hinge, logistic, squared and 0/1 losses against y f(x), with the three zones (slides 150, 151)
  rbf       the RBF kernel against distance for four gammas, and a 1-D RBF SVM as a sum of bumps (slides 153, 154, 159)
  kern3     linear, polynomial and RBF kernels on the same two-moons data, with pros and cons (slides 155, 160)
Every number is computed here, with a small SVM solver (SMO, maximal violating pair) written in NumPy.
    cd tools/figures && uv run --no-project --python 3.12 --with numpy==1.26.4 python fig410.py
Writes fig410.json and prints the numbers quoted in the section text."""
import json, math
import numpy as np
from svgkit import f, arrow, text, tex as M
out, nums = {}, {}
CA, CB = 'p-rose', 'p-blue'                 # class A (y = -1, rose star) and class B (y = +1, blue triangle), as in 4.3, 4.7-4.9
HALO = 'paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round'
r2, r3 = (lambda v: f'{v:.2f}'), (lambda v: f'{v:.3f}')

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
def ring(x, y, r=8.5): return f'<g class="p-gold"><circle cx="{f(x)}" cy="{f(y)}" r="{r}" style="fill:none;stroke:var(--surface);stroke-width:4.5"/><circle class="ps" cx="{f(x)}" cy="{f(y)}" r="{r}" style="fill:none;stroke-width:2.4"/></g>'
def box(x, y, w, h, col, label, fs=13, bold=True, sub=None, rx=8):
    s = f'<g class="{col}"><rect class="pf" x="{f(x - w / 2)}" y="{f(y - h / 2)}" width="{f(w)}" height="{f(h)}" rx="{rx}" style="stroke-width:1.6"/>'
    if sub:
        s += f'<text class="pt{" h" if bold else ""}" x="{f(x)}" y="{f(y - 2)}" text-anchor="middle" style="font-size:{fs}px">{label}</text>'
        s += f'<text class="sm" x="{f(x)}" y="{f(y + 13)}" text-anchor="middle">{sub}</text></g>'
    else:
        s += f'<text class="pt{" h" if bold else ""}" x="{f(x)}" y="{f(y + fs * 0.36)}" text-anchor="middle" style="font-size:{fs}px">{label}</text></g>'
    return s
def garrow(x1, y1, x2, y2, col='p-slate', w=1.6): return f'<g class="{col}">{arrow(x1, y1, x2, y2, "ps", w, 8)}</g>'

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
def lin_panel(P, X, y, w, b, svs=None, band=True, r=4.2):
    s = [P.frame()]
    if band: s.append('<g class="p-slate">' + P.poly(P.band(w, b), 'pf', 'stroke:none;opacity:.55') + '</g>')
    s.append(P.line(w, b, 1, DASH) + P.line(w, b, -1, DASH) + P.line(w, b, 0, SOLID))
    s += [mark(P.X(p[0]), P.Y(p[1]), c, r) for p, c in zip(X, y)]
    if svs is not None: s += [ring(P.X(X[i, 0]), P.Y(X[i, 1])) for i in np.where(svs)[0]]
    return ''.join(s)

# ---------------------------------------------------------------- the data
def blobs(n, mA, mB, sd, seed):
    rng = np.random.default_rng(seed)
    X = np.r_[rng.normal(mA, sd, (n, 2)), rng.normal(mB, sd, (n, 2))]; y = np.r_[-np.ones(n), np.ones(n)]
    return X, y
X1, y1 = blobs(15, (2.6, 4.7), (6.6, 2.3), 0.75, 4)          # separable
H = svm(X1, y1, 1e6)
w1, b1 = H['w'], H['b']; nw1 = float(np.linalg.norm(w1)); marg1 = 2 / nw1
assert np.all(y1 * H['f'](X1) > 1 - 1e-6), 'D1 must be separable'
nums['what'] = dict(w=w1.round(4).tolist(), b=round(b1, 4), margin=round(marg1, 4), nsv=int(H['sv'].sum()), iters=H['iters'])

# =============== A. what an SVM is (slides 142, 143) ===============
P = Plot(0.6, 8.7, 1.0, 14, 8, 390, 284)
g = ['<svg class="fig big c4-h16" viewBox="0 0 640 300" role="img" aria-label="Two classes of points and the support vector machine trained on them: a solid separating line, a shaded band between two dashed lines that is empty of points, and the few points on the edge of the band circled as support vectors.">']
g.append(P.frame() + ''.join(mark(P.X(p[0]), P.Y(p[1]), c, 5.6) for p, c in zip(X1, y1)))
g.append('<g class="f">' + '<g class="p-slate">' + P.poly(P.band(w1, b1), 'pf', 'stroke:none;opacity:.55') + '</g>' + P.line(w1, b1, 1, DASH) + P.line(w1, b1, -1, DASH) + P.line(w1, b1, 0, SOLID)
         + ''.join(mark(P.X(p[0]), P.Y(p[1]), c, 5.6) for p, c in zip(X1, y1)) + '</g>')
# labels on the right with leader lines
u = w1 / nw1
pmid = -b1 / nw1 * u                                   # foot of the origin on the boundary
along = np.array([-u[1], u[0]])
c0 = X1[H['sv']].mean(0); c0 = c0 - (u @ c0 + b1 / nw1) * u      # a point of the boundary near the support vectors
pb = c0 + along * 1.6 * np.sign(along[0] or 1)
g2 = ['<g class="f">']
lab = [(pb, 'separating hyperplane', 'f(x) = w·x + b = 0', 70)]
for (pt, a, bb, yy) in lab:
    g2.append(f'<line x1="{f(P.X(pt[0]))}" y1="{f(P.Y(pt[1]))}" x2="432" y2="{yy}" style="stroke:var(--ink-2);stroke-width:1"/>')
    g2.append(text(438, yy - 4, a, 'h', 'start', ' style="font-size:14px"') + text(438, yy + 13, bb, 'sm', 'start'))
# margin double arrow across the band
pm = c0 - along * 1.2 * np.sign(along[0] or 1)
pA, pB = pm - u / nw1, pm + u / nw1
g2.append('<g class="p-purple">' + arrow(P.X(pm[0]), P.Y(pm[1]), P.X(pA[0]), P.Y(pA[1]), 'ps', 2, 7) + arrow(P.X(pm[0]), P.Y(pm[1]), P.X(pB[0]), P.Y(pB[1]), 'ps', 2, 7) + '</g>')
g2.append(f'<line x1="{f(P.X(pB[0]))}" y1="{f(P.Y(pB[1]))}" x2="432" y2="150" style="stroke:var(--ink-2);stroke-width:1"/>')
g2.append('<g class="p-purple">' + text(438, 146, 'margin', 'pt h', 'start', ' style="font-size:14px"') + '</g>' + text(438, 163, f'the empty band, {marg1:.2f} wide', 'sm', 'start'))
g2.append('</g>'); g += g2
g3 = ['<g class="f">'] + [ring(P.X(X1[i, 0]), P.Y(X1[i, 1]), 11) for i in np.where(H['sv'])[0]]
sv0 = X1[np.where(H['sv'])[0][-1]]
g3.append(f'<line x1="{f(P.X(sv0[0]) + 8)}" y1="{f(P.Y(sv0[1]))}" x2="432" y2="232" style="stroke:var(--ink-2);stroke-width:1"/>')
g3.append('<g class="p-gold">' + text(438, 228, 'support vectors', 'pt h', 'start', ' style="font-size:14px"') + '</g>' + text(438, 245, f'{int(H["sv"].sum())} points on the edge of the band;', 'sm', 'start') + text(438, 260, 'they alone fix the line', 'sm', 'start'))
g3.append('</g>'); g += g3
g.append(mark(446, 286, -1) + text(454, 290, 'class A (y = −1)', 'sm', 'start') + mark(552, 286, 1) + text(560, 290, 'class B (+1)', 'sm', 'start'))
g.append('</svg>'); out['what'] = ''.join(g)

# =============== B. which line? (slides 144, 145) ===============
def gap(theta):
    u_ = np.array([math.cos(theta), math.sin(theta)]); s_ = X1 @ u_
    lo, hi = s_[y1 < 0].max(), s_[y1 > 0].min(); return hi - lo, u_, (hi + lo) / 2
th_star = math.atan2(w1[1], w1[0])
cands = [th_star + math.radians(34), th_star - math.radians(30), th_star]
idea = []
g = ['<svg class="fig big c4-h15" viewBox="0 0 640 236" role="img" aria-label="The same two classes three times. Each panel shows a different separating line with the widest empty band it allows. The first two bands are narrow; the third, the support vector machine, is the widest.">']
for k, th in enumerate(cands):
    gp, u_, mid = gap(th); assert gp > 0
    w_ = u_ * 2 / gp; b_ = -mid * 2 / gp                       # scaled so that the band is f = -1 .. +1
    idea.append(round(gp, 3))
    Pk = Plot(0.6, 8.7, 0.8, 8 + k * 212, 22, 200, 172)
    col = 'p-green' if k == 2 else 'p-slate'
    s = [(f'<g class="f">' if k else '<g>'), f'<g class="{col}">' + text(Pk.px + 100, 15, ['line 1', 'line 2', 'the SVM line'][k], 'pt h', 'middle', ' style="font-size:14px"') + '</g>']
    s.append(lin_panel(Pk, X1, y1, w_, b_, band=True, r=4.4))
    s.append(f'<g class="{col}">' + text(Pk.px + 100, 214, f'margin {gp:.2f}', 'pt h' if k == 2 else 'h', 'middle', ' style="font-size:15px"') + '</g>')
    s.append(text(Pk.px + 100, 231, ['narrow', 'narrow', 'the widest possible'][k], 'sm', 'middle'))
    s.append('</g>'); g.append(''.join(s))
g.append('</svg>'); out['idea'] = ''.join(g)
assert abs(idea[2] - marg1) < 1e-3, (idea, marg1)
nums['idea'] = idea

# =============== C. the geometry (slide 146) ===============
P = Plot(0.6, 8.7, 1.0, 10, 6, 360, 262)
g = ['<svg class="fig big c4-h16" viewBox="0 0 640 274" role="img" aria-label="The geometry of the margin. The weight vector w is perpendicular to the boundary f(x) = 0. The dashed lines f(x) = +1 and f(x) = -1 lie a distance 1 over the length of w on either side, so the margin is 2 over the length of w wide. A point at score f(x) lies a distance f(x) over the length of w from the boundary.">']
g.append(lin_panel(P, X1, y1, w1, b1, band=True, r=4.8))
# line labels at the top edge
BG = '<span style="background:var(--surface);padding:0 3px;border-radius:3px">{}</span>'
for c, nm, end, anc, dx, dy in ((-1, r'\(f(\mathbf{x}) = -1\)', 'top', 'end', -5, 16), (1, r'\(f(\mathbf{x}) = +1\)', 'top', 'start', 5, 16), (0, r'\(f(\mathbf{x}) = 0\)', 'top', 'middle', 0, 40)):
    pts = P.clipline(w1, b1, c); p_ = (min if end == 'top' else max)(pts, key=lambda p: P.Y(p[1]))
    g.append(M(P.X(p_[0]) + dx, P.Y(p_[1]) + dy, BG.format(nm), 'ink', anc, 12.5))
# w arrow from the boundary
base = c0 + along * 0.9 * np.sign(along[0] or 1); tip = base + u * 1.5
g.append('<g class="f"><g class="p-green">' + arrow(P.X(base[0]), P.Y(base[1]), P.X(tip[0]), P.Y(tip[1]), 'ps', 2.6, 10) + '</g>'
         + M(P.X(tip[0]) + 6, P.Y(tip[1]) + 2, r'\(\mathbf{w}\)', 'pt h', 'start', 16).replace('<foreignObject', '<foreignObject class="p-green"', 1) + '</g>')
# a point and its distance
qi = int(np.argmax(np.where(y1 > 0, y1 * H['f'](X1), -1) * (np.abs(H['f'](X1)) < 3.2)))
q = X1[qi]; fq = float(H['f'](q[None])[0]); foot = q - (fq / nw1) * u
g.append('<g class="f"><g class="p-orange">' + f'<line class="ps" x1="{f(P.X(q[0]))}" y1="{f(P.Y(q[1]))}" x2="{f(P.X(foot[0]))}" y2="{f(P.Y(foot[1]))}" style="stroke-width:2.4;stroke-dasharray:2 3"/>'
         + f'<circle class="ps" cx="{f(P.X(q[0]))}" cy="{f(P.Y(q[1]))}" r="8" style="fill:none;stroke-width:2.2"/></g>'
         + f'<line x1="{f((P.X(q[0]) + P.X(foot[0])) / 2)}" y1="{f((P.Y(q[1]) + P.Y(foot[1])) / 2)}" x2="392" y2="120" style="stroke:var(--ink-2);stroke-width:1"/>'
         + M(398, 120, r'distance of \(\mathbf{x}\) from the line: \(\dfrac{|f(\mathbf{x})|}{\lVert\mathbf{w}\rVert}\)', 'ink', 'start', 14) + '</g>')
# margin width
pm = c0 - along * 1.9 * np.sign(along[0] or 1); pA, pB = pm - u / nw1, pm + u / nw1
g.append('<g class="f"><g class="p-purple">' + arrow(P.X(pm[0]), P.Y(pm[1]), P.X(pA[0]), P.Y(pA[1]), 'ps', 2, 7) + arrow(P.X(pm[0]), P.Y(pm[1]), P.X(pB[0]), P.Y(pB[1]), 'ps', 2, 7) + '</g>'
         + f'<line x1="{f(P.X(pm[0]))}" y1="{f(P.Y(pm[1]))}" x2="392" y2="200" style="stroke:var(--ink-2);stroke-width:1"/>'
         + M(398, 200, r'margin width: \(\dfrac{2}{\lVert\mathbf{w}\rVert}\)', 'ink', 'start', 14) + M(398, 236, f'here \\(\\lVert\\mathbf{{w}}\\rVert = {nw1:.3f}\\), width {marg1:.2f}', 'ink', 'start', 12.5) + '</g>')
g.append('</svg>'); out['geom'] = ''.join(g)
nums['geom'] = dict(point=q.round(3).tolist(), fq=round(fq, 4), dist=round(fq / nw1, 4))

# =============== D. only the support vectors matter (slide 147) ===============
S = H['sv']; Hs = svm(X1[S], y1[S], 1e6)
nums['only'] = dict(w_all=w1.round(4).tolist(), b_all=round(b1, 4), w_sv=Hs['w'].round(4).tolist(), b_sv=round(Hs['b'], 4))
assert np.allclose(Hs['w'], w1, atol=1e-5) and abs(Hs['b'] - b1) < 1e-5
g = ['<svg class="fig big c4-h15" viewBox="0 0 640 250" role="img" aria-label="Left: the SVM trained on all thirty points, with its support vectors circled. Right: the SVM trained on the support vectors alone. The two boundaries and margins are identical.">']
for k, (XX, yy, mm, ttl) in enumerate(((X1, y1, H, f'all {len(y1)} points'), (X1[S], y1[S], Hs, f'only the {int(S.sum())} support vectors'))):
    Pk = Plot(0.6, 8.7, 1.2, 14 + k * 322, 24, 290, 196)
    s = [(f'<g class="f">' if k else '<g>'), text(Pk.px + 145, 16, f'trained on {ttl}', 'h', 'middle', ' style="font-size:14px"')]
    s.append(lin_panel(Pk, XX, yy, mm['w'], mm['b'], mm['sv'], r=4.8))
    s.append(text(Pk.px + 145, 242, f'w = ({mm["w"][0]:.3f}, {mm["w"][1]:.3f}),  b = {mm["b"]:.3f}', 'sm', 'middle', ' style="font-family:var(--mono)"'))
    s.append('</g>'); g.append(''.join(s))
g.append('</svg>'); out['only'] = ''.join(g)

# =============== E. training and using an SVM (slide 148) ===============
g = ['<svg class="fig big" viewBox="0 0 640 196" role="img" aria-label="How an SVM is trained and used: training data, choose a kernel (linear, polynomial or RBF), solve the quadratic program with SMO, two weights at a time, keep the support vectors (the points with nonzero weight), then classify a new point by the sign of f(x). The settings C and gamma feed into the solver.">']
steps = [('p-slate', 'training data', 'scaled features', 80, 56, 140), ('p-gold', 'choose a kernel', 'linear, polynomial, RBF', 248, 56, 160),
         ('p-blue', 'solve the QP', 'SMO: two α at a time', 432, 56, 172), ('p-green', 'keep the support vectors', 'points with α > 0', 432, 150, 208),
         ('p-purple', 'classify a new x', 'by the sign of f(x)', 170, 150, 190)]
for k, (col, a, b, x, y, w) in enumerate(steps):
    s = (f'<g class="f">' if k else '<g>') + box(x, y, w, 52, col, a, 14, sub=b)
    if k == 1: s += garrow(150, 56, 166, 56)
    if k == 2: s += garrow(328, 56, 344, 56)
    if k == 3: s += garrow(432, 82, 432, 122)
    if k == 4: s += garrow(326, 150, 267, 150)
    g.append(s + '</g>')
g.append('<g class="f">' + box(588, 56, 86, 40, 'p-orange', 'C, γ', 14, sub='settings') + garrow(544, 56, 520, 56, 'p-orange') + '</g>')
g.append('</svg>'); out['flow'] = ''.join(g)

# =============== F. the soft margin with slack (slide 149) ===============
X2, y2 = blobs(20, (3.2, 4.4), (6.0, 2.8), 1.05, 9)
Sm = svm(X2, y2, 1.0); w2, b2 = Sm['w'], Sm['b']; nw2 = float(np.linalg.norm(w2))
m2 = y2 * Sm['f'](X2); xi = np.maximum(0, 1 - m2)
cat = np.where(xi < 1e-6, 0, np.where(xi <= 1, 1, 2))
nums['soft'] = dict(w=w2.round(4).tolist(), b=round(b2, 4), margin=round(2 / nw2, 3), n0=int((cat == 0).sum()), n1=int((cat == 1).sum()), n2=int((cat == 2).sum()),
                    nsv=int(Sm['sv'].sum()), sumxi=round(float(xi.sum()), 3), obj=round(float(0.5 * w2 @ w2 + xi.sum()), 3))
P = Plot(-0.2, 7.9, 1.15, 10, 8, 380, 280)
g = ['<svg class="fig big c4-h16" viewBox="0 0 640 296" role="img" aria-label="Overlapping classes with a soft-margin SVM, C = 1. Points inside the band and points on the wrong side are joined to their own margin line by a segment whose length is their slack. Gold segments mark points inside the band; purple segments mark misclassified points.">']
g.append(lin_panel(P, X2, y2, w2, b2, r=5))
segs = ['<g class="f">']
for i in np.where(cat > 0)[0]:
    tgt = X2[i] + y2[i] * xi[i] / nw2 * (w2 / nw2); col = 'p-gold' if cat[i] == 1 else 'p-purple'
    segs.append(f'<g class="{col}"><line class="ps" x1="{f(P.X(X2[i, 0]))}" y1="{f(P.Y(X2[i, 1]))}" x2="{f(P.X(tgt[0]))}" y2="{f(P.Y(tgt[1]))}" style="stroke-width:3.2"/>'
                f'<circle class="ps" cx="{f(P.X(X2[i, 0]))}" cy="{f(P.Y(X2[i, 1]))}" r="7.5" style="fill:none;stroke-width:2"/></g>')
# label the largest slack of each kind
for c_ in (1, 2):
    i = int(np.argmax(np.where(cat == c_, xi, -1)))
    segs.append(text(P.X(X2[i, 0]) + 10, P.Y(X2[i, 1]) - 9, f'ξ = {xi[i]:.2f}', 'h', 'start', f' style="font-size:13px;{HALO}"'))
segs.append('</g>'); g += segs
LX = 412
g.append('<g class="f">' + text(LX, 40, f'C = 1, margin {2 / nw2:.2f}', 'h', 'start', ' style="font-size:14px"')
         + '<g class="p-slate"><circle class="pf" cx="' + str(LX + 8) + '" cy="72" r="6"/></g>' + text(LX + 22, 76, f'ξ = 0: on or beyond its margin line ({nums["soft"]["n0"]})', 'sm', 'start')
         + '<g class="p-gold"><line class="ps" x1="' + str(LX) + '" y1="102" x2="' + str(LX + 16) + '" y2="102" style="stroke-width:3"/></g>' + text(LX + 22, 106, f'0 &lt; ξ ≤ 1: inside the band ({nums["soft"]["n1"]})', 'sm', 'start')
         + '<g class="p-purple"><line class="ps" x1="' + str(LX) + '" y1="132" x2="' + str(LX + 16) + '" y2="132" style="stroke-width:3"/></g>' + text(LX + 22, 136, f'ξ &gt; 1: on the wrong side ({nums["soft"]["n2"]})', 'sm', 'start')
         + text(LX, 176, 'segment length = ξ / ‖w‖:', 'sm', 'start') + text(LX, 192, 'how far the point falls short', 'sm', 'start') + text(LX, 208, 'of its own margin line', 'sm', 'start') + '</g>')
g.append('</svg>'); out['soft'] = ''.join(g)

# =============== G. the role of C (slide 149) ===============
cv = []
g = ['<svg class="fig big c4-h13" viewBox="0 0 640 248" role="img" aria-label="The same overlapping data fitted with C = 0.01, C = 1 and C = 100. Small C gives a wide band with many support vectors; large C a narrow band with few.">']
for k, C in enumerate((0.01, 1.0, 100.0)):
    Mk = svm(X2, y2, C); wk = Mk['w']; nk = float(np.linalg.norm(wk)); errs = int((y2 * Mk['f'](X2) < 0).sum())
    cv.append(dict(C=C, margin=round(2 / nk, 3), nsv=int(Mk['sv'].sum()), errors=errs))
    Pk = Plot(-0.2, 7.9, 0.8, 8 + k * 212, 24, 200, 168)
    s = [(f'<g class="f">' if k else '<g>'), text(Pk.px + 100, 16, f'C = {C:g}', 'h', 'middle', ' style="font-size:15px"')]
    s.append(lin_panel(Pk, X2, y2, wk, Mk['b'], Mk['sv'], r=4).replace('r="8.5"', 'r="7"'))
    s.append(text(Pk.px + 100, 212, f'margin {2 / nk:.2f}', 'h', 'middle', ' style="font-size:14px"'))
    s.append(text(Pk.px + 100, 230, f'{int(Mk["sv"].sum())} support vectors, {errs} errors', 'sm', 'middle'))
    s.append('</g>'); g.append(''.join(s))
g.append('<g class="f">' + text(320, 246, '', 'sm', 'middle') + '</g>')
g.append('</svg>'); out['cvals'] = ''.join(g)
nums['cvals'] = cv

# =============== H. the hinge loss (slides 150, 151) ===============
X0, Y0, SX, SY = 70, 230, 110, 52                       # m from -2 to 3, loss from 0 to 4
def hx(m): return X0 + (m + 2) * SX
def hy(v): return Y0 - min(v, 4.15) * SY
ms = np.linspace(-2, 3, 201)
g = ['<svg class="fig big c4-h16" viewBox="0 0 640 262" role="img" aria-label="Four losses against y times f(x). Below 0 the point is misclassified, between 0 and 1 it is inside the margin, above 1 it is beyond the margin. The hinge loss falls in a straight line to zero at 1 and stays at zero. The logistic loss is never exactly zero. The squared loss rises again for confident points.">']
for (a, b_, col, lab) in ((-2, 0, 'p-rose', 'misclassified'), (0, 1, 'p-gold', 'inside the margin'), (1, 3, 'p-green', 'beyond the margin')):
    g.append(f'<g class="{col}"><rect class="pf" x="{f(hx(a))}" y="{f(hy(4.15))}" width="{f(hx(b_) - hx(a))}" height="{f(Y0 - hy(4.15))}" style="stroke:none;opacity:.5"/>'
             + text((hx(a) + hx(b_)) / 2, hy(4.15) + 16, lab, 'pt h', 'middle', ' style="font-size:13px"') + '</g>')
g.append(f'<line class="axis" x1="{X0}" y1="{Y0}" x2="{f(hx(3))}" y2="{Y0}"/><line class="axis" x1="{f(hx(0))}" y1="{Y0}" x2="{f(hx(0))}" y2="{f(hy(4.15))}"/>')
for m in (-2, -1, 0, 1, 2, 3): g.append(text(hx(m), Y0 + 17, f'{m:g}'.replace('-', '−'), 'sm', 'middle'))
for v in (1, 2, 3, 4): g.append(text(hx(0) - 6, hy(v) + 4, str(v), 'sm', 'end'))
g.append(text(hx(3), Y0 + 32, 'y · f(x)', 'sm', 'end') + text(hx(0) + 6, hy(3.6) + 4, 'loss', 'sm', 'start'))
g.append(f'<path d="{path([(hx(-2), hy(1)), (hx(0), hy(1)), (hx(0), hy(0)), (hx(3), hy(0))])}" style="fill:none;stroke:var(--ink-2);stroke-width:1.8;stroke-dasharray:4 4"/>' + text(hx(-1.95), hy(1) - 6, '0/1 loss', 'sm', 'start'))
g.append('<g class="f"><g class="p-purple">' + f'<path class="ps" d="{path([(hx(-2), hy(3)), (hx(1), hy(0)), (hx(3), hy(0))])}" style="fill:none;stroke-width:3.4"/>'
         + f'<circle class="pd" cx="{f(hx(1))}" cy="{f(hy(0))}" r="5"/>' + text(hx(-1.2), hy(2.2), 'hinge', 'pt h', 'end', f' style="font-size:15px;{HALO}"') + '</g></g>')
lg = [(hx(m), hy(math.log(1 + math.exp(-m)))) for m in ms]
sq = [(hx(m), hy((1 - m) ** 2)) for m in ms if (1 - m) ** 2 <= 4.15]
g.append('<g class="f"><g class="p-blue">' + f'<path class="ps" d="{path(lg)}" style="fill:none;stroke-width:2.4"/>' + text(hx(2.2), hy(0.1) - 12, 'logistic (4.3)', 'pt h', 'middle', f' style="font-size:13px;{HALO}"') + '</g>'
         + '<g class="p-orange">' + f'<path class="ps" d="{path(sq)}" style="fill:none;stroke-width:2.2;stroke-dasharray:7 4"/>' + text(hx(2.75), hy(3.2), 'squared', 'pt h', 'middle', f' style="font-size:13px;{HALO}"') + '</g></g>')
g.append('</svg>'); out['hinge'] = ''.join(g)
nums['hinge'] = {str(m): dict(hinge=max(0, 1 - m), logistic=round(math.log(1 + math.exp(-m)), 3), squared=(1 - m) ** 2) for m in (-1, 0.4, 2.5)}

# =============== I. the RBF kernel (slides 153, 154, 159) ===============
GAM = [(0.1, 'p-green'), (0.5, 'p-blue'), (2, 'p-purple'), (10, 'p-rose')]
LX0, LY0, LW, LH = 52, 206, 236, 170
def kx(d): return LX0 + d / 3 * LW
def ky(v): return LY0 - v * LH
g = ['<svg class="fig big c4-h16" viewBox="0 0 640 262" role="img" aria-label="Left: the RBF kernel k against the distance between two points for gamma 0.1, 0.5, 2 and 10. Every curve starts at 1 and falls to 0; a large gamma falls fast. Right: a one-dimensional RBF SVM. Each support vector carries a bump, up for class B and down for class A; their sum is the score f(x), and the classes are separated where f(x) = 0.">']
g.append(f'<line class="axis" x1="{LX0}" y1="{LY0}" x2="{f(kx(3))}" y2="{LY0}"/><line class="axis" x1="{LX0}" y1="{LY0}" x2="{LX0}" y2="{f(ky(1.08))}"/>')
for d in (0, 1, 2, 3): g.append(text(kx(d), LY0 + 16, str(d), 'sm', 'middle'))
for v in (0, 0.5, 1): g.append(text(LX0 - 6, ky(v) + 4, f'{v:g}', 'sm', 'end'))
g.append(M(kx(1.5), LY0 + 36, r'distance \(\lVert\mathbf{x}-\mathbf{z}\rVert\)', 'ink', 'middle', 12.5) + M(LX0 + 6, ky(1.1) + 2, r'\(k(\mathbf{x},\mathbf{z})\)', 'ink', 'start', 12.5))
ds = np.linspace(0, 3, 121)
for k, (gm, col) in enumerate(GAM):
    pts = [(kx(d), ky(math.exp(-gm * d * d))) for d in ds]
    lx = {0.1: (2.45, 0.6), 0.5: (1.2, 0.62), 2: (0.66, 0.34), 10: (0.42, 0.1)}[gm]
    g.append(f'<g class="{col}"><path class="ps" d="{path(pts)}" style="fill:none;stroke-width:2.4"/>' + text(kx(lx[0]) + 4, ky(lx[1]), f'γ = {gm:g}', 'pt h', 'start', f' style="font-size:12.5px;{HALO}"') + '</g>')
# right: a 1-D RBF SVM
x1d = np.array([-2.9, -2.4, -1.9, -1.4, -0.7, -0.2, 0.3, 0.9, 1.5, 2.0, 2.5, 3.0]); y1d = np.where(np.abs(x1d - 0.05) < 1.2, 1.0, -1.0)
R1 = svm(x1d[:, None], y1d, 10.0, 'rbf', gamma=1.0)
RX0, RW, RY0, RS = 340, 290, 130, 40
def rx(x): return RX0 + (x + 3.2) / 6.4 * RW
def ry(v): return RY0 - v * RS
xs = np.linspace(-3.2, 3.2, 161); F1 = R1['f'](xs[:, None])
roots = [float(xs[i] - F1[i] * (xs[i + 1] - xs[i]) / (F1[i + 1] - F1[i])) for i in range(len(xs) - 1) if F1[i] * F1[i + 1] < 0]
s = ['<g class="f">', f'<line class="axis" x1="{RX0}" y1="{RY0}" x2="{RX0 + RW}" y2="{RY0}"/>']
for r_ in roots: s.append(f'<line x1="{f(rx(r_))}" y1="{f(ry(2.2))}" x2="{f(rx(r_))}" y2="{f(ry(-2.4))}" style="stroke:var(--ink);stroke-width:1.4;stroke-dasharray:3 3"/>')
for i in np.where(R1['sv'])[0]:
    bump = R1['a'][i] * y1d[i] * np.exp(-1.0 * (xs - x1d[i]) ** 2)
    s.append(f'<g class="{CB if y1d[i] > 0 else CA}"><path class="ps" d="{path([(rx(a), ry(max(-2.4, min(2.4, v)))) for a, v in zip(xs, bump)])}" style="fill:none;stroke-width:1.4;stroke-dasharray:4 3;opacity:.9"/></g>')
s.append(f'<path d="{path([(rx(a), ry(max(-2.4, min(2.4, v)))) for a, v in zip(xs, F1)])}" style="fill:none;stroke:var(--ink);stroke-width:2.6"/>')
s += [mark(rx(x_), RY0, c_, 5) for x_, c_ in zip(x1d, y1d)]
s += [ring(rx(x1d[i]), RY0, 8) for i in np.where(R1['sv'])[0]]
s.append(text(RX0 + RW / 2, 14, 'a 1-D RBF SVM: f(x) is a sum of bumps', 'h', 'middle', ' style="font-size:13.5px"'))
s.append(text(RX0 + RW / 2, 242, 'dashed: one bump per support vector', 'sm', 'middle') + text(RX0 + RW / 2, 257, 'solid: their sum f(x), zero at the dotted lines', 'sm', 'middle'))
s.append('</g>'); g += s
g.append('</svg>'); out['rbf'] = ''.join(g)
nums['rbf'] = dict(nsv=int(R1['sv'].sum()), roots=[round(r_, 3) for r_ in roots], b=round(R1['b'], 3), iters=R1['iters'])

# =============== J. three kernels on the same data (slides 155, 160) ===============
def moons(n, noise, seed):
    rng = np.random.default_rng(seed); t = rng.uniform(0, np.pi, n); c = np.arange(n) % 2
    x = np.where(c == 0, np.cos(t), 1 - np.cos(t)); yy = np.where(c == 0, np.sin(t), 0.5 - np.sin(t))
    return np.c_[x, yy] + rng.normal(0, noise, (n, 2)), np.where(c == 0, -1.0, 1.0)
Xm, ym = moons(80, 0.18, 3); Xt, yt = moons(1000, 0.18, 4)
KS = [('lin', {}, 'linear', 'p-slate', ['✓ fast, nothing to tune', '✗ straight boundaries only']),
      ('poly', dict(deg=3, c0=1.0), 'polynomial, degree 3', 'p-gold', ['✓ smooth curved boundaries', '✗ slow and unstable at high degree']),
      ('rbf', dict(gamma=2.0), 'RBF, γ = 2', 'p-green', ['✓ the most flexible; the default', '✗ tune γ together with C'])]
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
k3 = []
g = ['<svg class="fig big xl c4-h20" viewBox="0 0 640 300" role="img" aria-label="The same two-moons data classified with a linear kernel, a polynomial kernel of degree 3 and an RBF kernel. The linear boundary is a straight line and misclassifies the tips of the moons; the polynomial boundary bends once; the RBF boundary follows the moons. Under each panel: held-out accuracy, the number of support vectors, one strength and one weakness.">']
for k, (kind, kw, name, col, pc) in enumerate(KS):
    C = 1.0
    Mk = svm(Xm, ym, C, kind, **kw)
    acc = float(np.mean(np.sign(Mk['f'](Xt)) == yt)); k3.append(dict(kernel=name, acc=round(acc, 3), nsv=int(Mk['sv'].sum()), iters=Mk['iters']))
    Pk = Plot(-1.45, 2.45, -1.0, 8 + k * 212, 24, 200, 152)
    gx = np.linspace(Pk.x0, Pk.x1, 81); gy = np.linspace(Pk.y0, Pk.y1, 63); GX, GY = np.meshgrid(gx, gy)
    Fg = Mk['f'](np.c_[GX.ravel(), GY.ravel()]).reshape(GX.shape)
    s = [(f'<g class="f">' if k else '<g>'), f'<g class="{col}">' + text(Pk.px + 100, 16, name, 'pt h', 'middle', ' style="font-size:14px"') + '</g>', Pk.frame()]
    cx_ = np.linspace(Pk.x0, Pk.x1, 41); cy_ = np.linspace(Pk.y0, Pk.y1, 32); dx, dy = cx_[1] - cx_[0], cy_[1] - cy_[0]
    CX, CY = np.meshgrid((cx_[:-1] + cx_[1:]) / 2, (cy_[:-1] + cy_[1:]) / 2); Fc = Mk['f'](np.c_[CX.ravel(), CY.ravel()])
    for cls_, sgn in ((CA, -1), (CB, 1)):
        rects = ''.join(f'M{f(Pk.X(cx - dx / 2))},{f(Pk.Y(cy + dy / 2))}h{f(dx * Pk.k)}v{f(dy * Pk.k)}h{f(-dx * Pk.k)}z' for cx, cy, fv in zip(CX.ravel(), CY.ravel(), Fc) if np.sign(fv) == sgn)
        s.append(f'<g class="{cls_}"><path class="pf" d="{rects}" style="stroke:none;opacity:.45"/></g>')
    s.append(f'<path d="{contour(Fg, gx, gy, 1, Pk)}{contour(Fg, gx, gy, -1, Pk)}" style="{DASH};stroke-width:1.2;fill:none"/>')
    s.append(f'<path d="{contour(Fg, gx, gy, 0, Pk)}" style="{SOLID};fill:none;stroke-linecap:round"/>')
    s += [mark(Pk.X(p[0]), Pk.Y(p[1]), c_, 3) for p, c_ in zip(Xm, ym)]
    s.append(text(Pk.px + 100, 196, f'held-out accuracy {100 * acc:.1f}%', 'h', 'middle', ' style="font-size:13.5px"'))
    s.append(text(Pk.px + 100, 213, f'{int(Mk["sv"].sum())} support vectors', 'sm', 'middle'))
    s.append(f'<g class="p-green">' + text(Pk.px + 100, 248, pc[0], 'pt', 'middle', ' style="font-size:12.5px"') + '</g>')
    s.append(f'<g class="p-rose">' + text(Pk.px + 100, 268, pc[1], 'pt', 'middle', ' style="font-size:12.5px"') + '</g>')
    s.append('</g>'); g.append(''.join(s))
g.append('</svg>'); out['kern3'] = ''.join(g)
nums['kern3'] = k3

# =============== K. the kernel examples of slides 156-159 ===============
x_, z_ = np.array([1.0, 2.0]), np.array([3.0, 4.0])
phi = lambda v: np.array([1, math.sqrt(2) * v[0], math.sqrt(2) * v[1], v[0] ** 2, math.sqrt(2) * v[0] * v[1], v[1] ** 2])
near, far = np.array([1.5, 2.2]), np.array([5.0, 6.0])
ex = dict(lin=float(x_ @ z_), poly=float((x_ @ z_ + 1) ** 2), phix=phi(x_).round(4).tolist(), phiz=phi(z_).round(4).tolist(), phidot=float(phi(x_) @ phi(z_)),
          dnear=float(((x_ - near) ** 2).sum()), knear=float(math.exp(-0.5 * ((x_ - near) ** 2).sum())), dfar=float(((x_ - far) ** 2).sum()), kfar=float(math.exp(-0.5 * ((x_ - far) ** 2).sum())))
assert abs(ex['phidot'] - ex['poly']) < 1e-9
nums['ex'] = ex

# numbers quoted in the prose (layout410 fills @@key@@ with them)
so, cvn = nums['soft'], nums['cvals']
out.update(
    w_m=r2(marg1), w_nsv=str(nums['what']['nsv']), w_n=str(len(y1)), w_w=f'({w1[0]:.3f}, {w1[1]:.3f})', w_b=r3(b1), w_nw=r3(nw1),
    i1=r2(idea[0]), i2=r2(idea[1]), i3=r2(idea[2]),
    g_f=r2(fq), g_d=r2(fq / nw1),
    s_m=r2(2 / nw2), s_n0=str(so['n0']), s_n1=str(so['n1']), s_n2=str(so['n2']), s_nsv=str(so['nsv']), s_n=str(len(y2)), s_xi=r2(so['sumxi']),
    c1_m=r2(cvn[0]['margin']), c1_sv=str(cvn[0]['nsv']), c1_e=str(cvn[0]['errors']), c2_m=r2(cvn[1]['margin']), c2_sv=str(cvn[1]['nsv']), c2_e=str(cvn[1]['errors']),
    c3_m=r2(cvn[2]['margin']), c3_sv=str(cvn[2]['nsv']), c3_e=str(cvn[2]['errors']),
    r_nsv=str(nums['rbf']['nsv']), r_n=str(len(y1d)),
    k_l=f'{100 * k3[0]["acc"]:.1f}', k_p=f'{100 * k3[1]["acc"]:.1f}', k_r=f'{100 * k3[2]["acc"]:.1f}', k_lsv=str(k3[0]['nsv']), k_psv=str(k3[1]['nsv']), k_rsv=str(k3[2]['nsv']),
    e_dn=f'{ex["dnear"]:.2f}', e_kn=f'{ex["knear"]:.3f}', e_df=f'{ex["dfar"]:g}', e_kf=f'{ex["kfar"]:.1e}'.replace('e-0', ' × 10^{-').replace('e-', ' × 10^{-') + '}')
json.dump(out, open('fig410.json', 'w'))
print(json.dumps(nums, indent=1, default=str))
