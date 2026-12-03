"""Section 4.11 figures (Chapter 1 layout). The pictures come from the Supervised Machine Learning deck, slides 163-178
(naive Bayes), recreated with the section's own data:
  what      three classes, Gaussian naive Bayes regions, and the posterior of one query point (slide 164)
  venn      Bayes' rule on 100 emails: a Venn diagram with counts and the formula with its four named parts (slides 166, 167)
  flow      how naive Bayes is trained and used, as a flowchart (slide 168)
  params    parameters per class for d yes/no features: the full table against the naive model (slide 170)
  gauss     two bell curves and the likelihood of one reading under each (slide 171)
  bound     equal spreads give a straight boundary, different spreads a curved one (slides 164, 177)
  tennis    the deck's ten-day table with the query's cells marked and the counts as tallies (slides 174, 175)
  kinds     Gaussian, multinomial and Bernoulli naive Bayes, one small picture each (slides 165, 171-173)
  words     word probabilities in spam and ham, before smoothing (slide 172)
  smooth    the same probabilities after Laplace smoothing (slide 173)
  under     multiplying 200 small probabilities underflows to 0; adding their logs does not (slide 170)
Every number is computed here.
    cd tools/figures && uv run --no-project --python 3.12 --with numpy==1.26.4 python fig411.py
Writes fig411.json and prints the numbers quoted in the section text."""
import json, math
import numpy as np
from svgkit import f, arrow, text, tex
out, nums = {}, {}
CA, CB, CC = 'p-rose', 'p-blue', 'p-teal'
HALO = 'paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round'
r2, r3, r4 = (lambda v: f'{v:.2f}'), (lambda v: f'{v:.3f}'), (lambda v: f'{v:.4f}')

# ---------------------------------------------------------------- drawing helpers (as in fig410.py)
def path(pts): return ''.join(('L' if i else 'M') + f'{f(a)},{f(b)}' for i, (a, b) in enumerate(pts))
def star(x, y, r):
    p = [(x + (r if i % 2 == 0 else r * 0.45) * math.cos(-math.pi / 2 + i * math.pi / 5), y + (r if i % 2 == 0 else r * 0.45) * math.sin(-math.pi / 2 + i * math.pi / 5)) for i in range(10)]
    return f'<path class="pd" d="{path(p)}z" style="stroke:var(--surface);stroke-width:.8"/>'
def tri(x, y, r): return f'<path class="pd" d="{path([(x, y - r), (x + r * 0.9, y + r * 0.62), (x - r * 0.9, y + r * 0.62)])}z" style="stroke:var(--surface);stroke-width:.8"/>'
def dot(x, y, r): return f'<circle class="pd" cx="{f(x)}" cy="{f(y)}" r="{f(r * 0.8)}" style="stroke:var(--surface);stroke-width:.8"/>'
def mark(x, y, c, r=4.2):
    col = [CA, CB, CC][c]; shp = [lambda: star(x, y, r * 1.15), lambda: tri(x, y, r), lambda: dot(x, y, r)][c]()
    return f'<g class="{col}">{shp}</g>'
def cross(x, y, r=6): return f'<path d="M{f(x - r)},{f(y - r)}L{f(x + r)},{f(y + r)}M{f(x - r)},{f(y + r)}L{f(x + r)},{f(y - r)}" style="stroke:var(--surface);stroke-width:6;stroke-linecap:round"/><path d="M{f(x - r)},{f(y - r)}L{f(x + r)},{f(y + r)}M{f(x - r)},{f(y + r)}L{f(x + r)},{f(y - r)}" style="stroke:var(--ink);stroke-width:2.6;stroke-linecap:round"/>'
def box(x, y, w, h, col, lines, fs=13):
    s = f'<g class="{col}"><rect class="pf" x="{f(x - w / 2)}" y="{f(y - h / 2)}" width="{f(w)}" height="{f(h)}" rx="8" style="stroke-width:1.6"/>'
    n = len(lines); y0 = y - (n - 1) * 8
    for k, ln in enumerate(lines):
        cls, size = ('pt h', fs) if k == 0 else ('sm', 12)
        s += text(x, y0 + k * 16 + size * 0.35, ln, cls, 'middle', f' style="font-size:{size}px"')
    return s + '</g>'
def garrow(x1, y1, x2, y2, col='p-slate', w=1.6): return f'<g class="{col}">{arrow(x1, y1, x2, y2, "ps", w, 8)}</g>'

class Plot:
    """Maps data coordinates to a pixel rectangle with equal scales on both axes."""
    def __init__(s, x0, x1, y0, px, py, pw, ph):
        s.x0, s.x1, s.y0 = x0, x1, y0; s.k = pw / (x1 - x0); s.y1 = y0 + ph / s.k
        s.px, s.py, s.pw, s.ph = px, py, pw, ph
    def X(s, u): return s.px + (u - s.x0) * s.k
    def Y(s, v): return s.py + s.ph - (v - s.y0) * s.k
    def frame(s): return f'<rect x="{f(s.px)}" y="{f(s.py)}" width="{f(s.pw)}" height="{f(s.ph)}" rx="4" style="fill:var(--surface);stroke:var(--line)"/>'
SOLID = 'stroke:var(--ink);stroke-width:2.4'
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
def regions(P_, label_fn, ncls, nx=48, opacity=.42):
    """Soft fills of the predicted class on a grid of cells."""
    cx_ = np.linspace(P_.x0, P_.x1, nx + 1); ny = max(2, round(nx * (P_.y1 - P_.y0) / (P_.x1 - P_.x0)))
    cy_ = np.linspace(P_.y0, P_.y1, ny + 1); dx, dy = cx_[1] - cx_[0], cy_[1] - cy_[0]
    CX, CY = np.meshgrid((cx_[:-1] + cx_[1:]) / 2, (cy_[:-1] + cy_[1:]) / 2); L = label_fn(np.c_[CX.ravel(), CY.ravel()])
    s = ''
    for c in range(ncls):
        d = ''.join(f'M{f(P_.X(x - dx / 2))},{f(P_.Y(y + dy / 2))}h{f(dx * P_.k + .3)}v{f(dy * P_.k + .3)}h{f(-dx * P_.k - .3)}z' for x, y, l in zip(CX.ravel(), CY.ravel(), L) if l == c)
        s += f'<g class="{[CA, CB, CC][c]}"><path class="pf" d="{d}" style="stroke:none;opacity:{opacity}"/></g>'
    return s

# ---------------------------------------------------------------- Gaussian naive Bayes
def gnb_fit(X, y, tied=False):
    cl = np.unique(y); mu = np.array([X[y == c].mean(0) for c in cl]); var = np.array([X[y == c].var(0) for c in cl])
    if tied: var = np.tile(sum((y == c).sum() * var[k] for k, c in enumerate(cl)) / len(y), (len(cl), 1))
    pri = np.array([(y == c).mean() for c in cl])
    return dict(mu=mu, var=var, pri=pri)
def gnb_log(M, Z):
    return np.log(M['pri'])[None, :] + (-0.5 * np.log(2 * np.pi * M['var'])[None] - (Z[:, None, :] - M['mu'][None]) ** 2 / (2 * M['var'][None])).sum(-1)
def gnb_post(M, Z):
    L = gnb_log(M, Z); L -= L.max(1, keepdims=True); P = np.exp(L); return P / P.sum(1, keepdims=True)
def npdf(x, m, s): return math.exp(-(x - m) ** 2 / (2 * s * s)) / math.sqrt(2 * math.pi * s * s)

# =============== A. what naive Bayes does (slide 164) ===============
rng = np.random.default_rng(11)
spec = [((1.9, 4.5), (0.5, 0.55), 14), ((5.9, 4.6), (0.75, 0.5), 14), ((3.9, 1.9), (0.85, 0.42), 14)]
XW = np.vstack([rng.normal(m, s, (n, 2)) for m, s, n in spec]); yW = np.repeat([0, 1, 2], [n for _, _, n in spec])
MW = gnb_fit(XW, yW)
assert np.mean(gnb_post(MW, XW).argmax(1) == yW) > 0.95
q = np.array([3.7, 3.4]); pq = gnb_post(MW, q[None])[0]
P = Plot(0.2, 8.0, 0.6, 14, 8, 380, 284)
g = ['<svg class="fig big c4-h16" viewBox="0 0 640 300" role="img" aria-label="Three classes of points with the regions where Gaussian naive Bayes predicts each class, and a query point between them. A bar chart on the right gives the probability of each class for the query; the tallest bar is the prediction.">']
g.append(P.frame() + ''.join(mark(P.X(p[0]), P.Y(p[1]), c, 6.2) for p, c in zip(XW, yW)))
g.append('<g class="f">' + regions(P, lambda Z: gnb_post(MW, Z).argmax(1), 3, 48, .75) + ''.join(mark(P.X(p[0]), P.Y(p[1]), c, 6.2) for p, c in zip(XW, yW)) + '</g>')
g.append('<g class="f">' + cross(P.X(q[0]), P.Y(q[1]), 7) + text(P.X(q[0]) + 11, P.Y(q[1]) - 9, 'new point', 'h', 'start', f' style="font-size:13px;{HALO}"'))
BX, BW, BY, BH = 430, 56, 52, 170
g.append(text(520, 26, 'P(class | new point)', 'h', 'middle', ' style="font-size:14px"'))
g.append(f'<line x1="{BX - 8}" y1="{BY + BH}" x2="{BX + 3 * BW + 30}" y2="{BY + BH}" style="stroke:var(--ink-2);stroke-width:1.2"/>')
best = int(pq.argmax())
for c in range(3):
    x = BX + c * (BW + 12); hh = BH * pq[c]
    g.append(f'<g class="{[CA, CB, CC][c]}"><rect class="pf" x="{x}" y="{f(BY + BH - hh)}" width="{BW}" height="{f(hh)}" style="stroke-width:{2.6 if c == best else 1.4}"/>'
             + text(x + BW / 2, BY + BH - hh - 7, f'{pq[c]:.2f}', 'pt h', 'middle', ' style="font-size:14px"') + '</g>')
    g.append(mark(x + BW / 2, BY + BH + 16, c, 6) + text(x + BW / 2, BY + BH + 38, 'ABC'[c], 'sm', 'middle'))
g.append(f'<g class="{[CA, CB, CC][best]}">' + text(520, 290, f'predict class {"ABC"[best]}: the most probable', 'pt h', 'middle', ' style="font-size:13.5px"') + '</g></g>')
g.append('</svg>'); out['what'] = ''.join(g)
nums['what'] = dict(post=pq.round(3).tolist(), train_acc=float(np.mean(gnb_post(MW, XW).argmax(1) == yW)))

# =============== B. Bayes' rule on 100 emails (slides 166, 167) ===============
N_, NS, NF, NB = 100, 40, 25, 15
pS, pF, pFgS, pSgF = NS / N_, NF / N_, NB / NS, NB / NF
assert abs(pFgS * pS / pF - pSgF) < 1e-12
g = ['<svg class="fig big xl c4-h20" viewBox="0 0 640 290" role="img" aria-label="A Venn diagram of 100 emails: 40 are spam, 25 contain the word free, 15 are both. Next to it, Bayes rule written out, with its four parts named posterior, likelihood, prior and evidence, and the numbers: 0.375 times 0.40 divided by 0.25 equals 0.60, the same as 15 out of 25.">']
g.append('<rect x="8" y="40" width="262" height="200" rx="6" style="fill:var(--surface);stroke:var(--line)"/>' + text(16, 58, '100 emails', 'sm', 'start'))
g.append(f'<g class="{CA}"><circle class="pf" cx="110" cy="146" r="74" style="opacity:.9;stroke-width:2"/></g><g class="p-gold"><circle class="pf" cx="186" cy="146" r="56" style="opacity:.75;stroke-width:2"/></g>')
g.append(f'<g class="{CA}">' + text(84, 30, f'spam ({NS})', 'pt h', 'middle', ' style="font-size:14px"') + '</g><g class="p-gold">' + text(206, 30, f'contains “free” ({NF})', 'pt h', 'middle', ' style="font-size:14px"') + '</g>')
for x, y, v in ((82, 152, NS - NB), (152, 152, NB), (212, 152, NF - NB), (246, 228, N_ - NS - NF + NB)):
    g.append(text(x, y, str(v), 'h', 'middle', f' style="font-size:{22 if v == NB else 17}px;{HALO}"'))
g.append(text(152, 172, 'both', 'sm', 'middle', f' style="{HALO}"'))
# the formula, drawn so that its parts can be labeled
FX = 300; FY = 138
g.append('<g class="f">')
g.append(f'<g class="p-purple">' + text(FX, FY + 6, 'P(spam | free)', 'pt h', 'start', ' style="font-size:17px"') + '</g>' + text(FX + 132, FY + 6, '=', 'h', 'start', ' style="font-size:17px"'))
NX = FX + 150
g.append(f'<g class="p-teal">' + text(NX, FY - 14, 'P(free | spam)', 'pt h', 'start', ' style="font-size:17px"') + '</g>' + text(NX + 128, FY - 14, '·', 'h', 'start', ' style="font-size:17px"')
         + f'<g class="p-gold">' + text(NX + 140, FY - 14, 'P(spam)', 'pt h', 'start', ' style="font-size:17px"') + '</g>')
g.append(f'<line x1="{NX - 2}" y1="{FY}" x2="{NX + 210}" y2="{FY}" style="stroke:var(--ink);stroke-width:1.6"/>')
g.append(f'<g class="p-slate">' + text(NX + 104, FY + 24, 'P(free)', 'pt h', 'middle', ' style="font-size:17px"') + '</g>')
for col, x1, y1, x2, y2, lab, sub, anc in (('p-teal', NX + 40, FY - 52, NX + 52, FY - 34, 'likelihood', 'free, given spam', 'middle'), ('p-gold', NX + 178, FY - 52, NX + 176, FY - 34, 'prior', 'spam, before reading', 'middle'),
                                         ('p-purple', FX + 50, FY + 50, FX + 54, FY + 18, 'posterior', 'spam, given free', 'middle'), ('p-slate', NX + 104, FY + 72, NX + 104, FY + 38, 'evidence', 'how common “free” is', 'middle')):
    up = y1 < y2
    g.append(f'<g class="{col}">' + arrow(x1, y1, x2, y2, 'ps', 1.4, 7) + text(x1, y1 - 20 if up else y1 + 14, lab, 'pt h', anc, ' style="font-size:13.5px"') + '</g>'
             + text(x1, y1 - 6 if up else y1 + 28, sub, 'sm', anc))
g.append('</g><g class="f">' + text(FX, 262, f'= {pFgS:.3f} × {pS:.2f} / {pF:.2f} = {pSgF:.2f}', 'h', 'start', ' style="font-size:15px"')
         + text(FX, 282, f'check in the diagram: {NB} of the {NF} “free” emails are spam, {NB}/{NF} = {pSgF:.2f}', 'sm', 'start') + '</g>')
g.append('</svg>'); out['venn'] = ''.join(g)

# =============== C. the procedure (slide 168) ===============
g = ['<svg class="fig big c4-h15" viewBox="0 0 600 236" role="img" aria-label="Training: from the labeled training data, count the class shares to get the priors, and fit one small model per feature and class to get the likelihoods. Prediction: for a new example, score every class by prior times likelihoods, normalize the scores into posteriors, and predict the largest.">']
g.append(text(6, 16, 'training: one pass over the data', 'h', 'start', ' style="font-size:13.5px"') + text(6, 146, 'prediction: one score per class', 'h', 'start', ' style="font-size:13.5px"'))
g.append(box(82, 74, 150, 58, 'p-slate', ['training data', 'rows with a class'], 14))
g.append(garrow(158, 62, 222, 48) + garrow(158, 86, 222, 102))
g.append(box(330, 44, 210, 44, 'p-gold', ['priors P(c)', 'share of each class'], 14))
g.append(box(330, 104, 210, 50, 'p-teal', ['likelihoods P(xⱼ | c)', 'one small model per feature'], 14))
g.append('<g class="f">')
g.append(box(82, 198, 150, 56, 'p-slate', ['new example x', 'its d feature values'], 14))
g.append(garrow(158, 198, 213, 198))
g.append(box(300, 198, 170, 58, 'p-blue', ['score each class', 'P(c) · ∏ⱼ P(xⱼ | c)'], 14))
g.append(garrow(330, 130, 330, 167, 'p-slate', 1.2) + text(338, 154, 'the model', 'sm', 'start'))
g.append(garrow(386, 198, 418, 198))
g.append(box(506, 198, 170, 58, 'p-purple', ['pick the largest', 'posteriors add up to 1'], 14))
g.append('</g></svg>'); out['flow'] = ''.join(g)

# =============== D. how many numbers per class (slide 170) ===============
D = np.arange(1, 31)
full = 2.0 ** D - 1; naive = D.astype(float)
PX0, PX1, PY0, PY1 = 70, 620, 240, 22
xm = lambda d: PX0 + (d - 1) / 29 * (PX1 - PX0); ym = lambda v: PY0 - math.log10(v) / 9.5 * (PY0 - PY1)
g = ['<svg class="fig big c4-h15" viewBox="0 0 640 276" role="img" aria-label="Numbers to estimate per class against the number of yes or no features, on a logarithmic scale. The full table needs 2 to the d minus 1 numbers, more than a billion at 30 features. The naive model needs d numbers, 30 at 30 features. A dashed line marks a training set of 1,000 examples, which the full table passes at 10 features.">']
for k in range(0, 10):
    yy = ym(10 ** k); lab = ['1', '10', '100', '1,000', '10⁴', '10⁵', '10⁶', '10⁷', '10⁸', '10⁹'][k]
    g.append(f'<line x1="{PX0}" y1="{f(yy)}" x2="{PX1}" y2="{f(yy)}" style="stroke:var(--line);stroke-width:1"/>' + text(PX0 - 6, yy + 4, lab, 'sm', 'end'))
for d in (1, 5, 10, 15, 20, 25, 30): g.append(text(xm(d), PY0 + 17, str(d), 'sm', 'middle'))
g.append(text((PX0 + PX1) / 2, PY0 + 34, 'number of yes/no features d', 'sm', 'middle'))
g.append(text(PX0 - 6, 12, 'numbers per class', 'sm', 'start'))
g.append(f'<line x1="{PX0}" y1="{f(ym(1000))}" x2="{PX1}" y2="{f(ym(1000))}" style="stroke:var(--ink-2);stroke-width:1.4;stroke-dasharray:6 5"/>' + text(PX1 - 4, ym(1000) - 6, '1,000 training examples', 'sm', 'end', f' style="{HALO}"'))
g.append('<g class="f"><g class="p-rose"><path class="ps" d="' + path([(xm(d), ym(v)) for d, v in zip(D, full)]) + '" style="fill:none;stroke-width:2.8"/>'
         + text(xm(21), ym(full[20]) - 12, 'full table: 2ᵈ − 1', 'pt h', 'end', f' style="font-size:14px;{HALO}"')
         + text(xm(27), ym(full[-1]) - 2, f'{int(full[-1]):,} at d = 30', 'pt', 'end', f' style="font-size:12.5px;{HALO}"') + '</g></g>')
g.append('<g class="f"><g class="p-blue"><path class="ps" d="' + path([(xm(d), ym(v)) for d, v in zip(D, naive)]) + '" style="fill:none;stroke-width:2.8"/>'
         + text(xm(30), ym(30) + 18, 'naive: d (30 at d = 30)', 'pt h', 'end', f' style="font-size:14px;{HALO}"') + '</g></g>')
g.append('</svg>'); out['params'] = ''.join(g)
nums['params'] = dict(full30=int(full[-1]), cross1000=int(D[np.argmax(full > 1000)]))

# =============== E. bell curves and one reading (slide 171) ===============
G = dict(normal=(60, 5, 0.9), faulty=(75, 8, 0.1)); xq = 72.0
h_n, h_f = npdf(xq, 60, 5), npdf(xq, 75, 8)
TX0, TX1 = 40, 100; GX0, GX1, GY0 = 56, 616, 232; S_ = 2000
xg = lambda v: GX0 + (v - TX0) / (TX1 - TX0) * (GX1 - GX0); yg = lambda p: GY0 - p * S_
g = ['<svg class="fig big c4-h15" viewBox="0 0 640 272" role="img" aria-label="Two bell curves of temperature: normal machines centered at 60 degrees, faulty machines centered at 75 and wider. At a reading of 72 degrees the faulty curve is about ten times higher than the normal curve. Multiplied by the priors 0.9 and 0.1 the two scores are nearly equal.">']
g.append(f'<line class="axis" x1="{GX0}" y1="{GY0}" x2="{GX1}" y2="{GY0}"/>')
for v in range(40, 101, 10): g.append(text(xg(v), GY0 + 17, str(v), 'sm', 'middle'))
g.append(text(GX1, GY0 + 34, 'temperature (°C)', 'sm', 'end'))
xs = np.linspace(TX0, TX1, 241)
for nm, col, lx in (('normal', CB, 60), ('faulty', CA, 88)):
    m, s, _ = G[nm]
    g.append(f'<g class="{col}"><path class="pf" d="{path([(xg(x), yg(npdf(x, m, s))) for x in xs])}L{f(xg(TX1))},{GY0}L{f(xg(TX0))},{GY0}z" style="opacity:.55;stroke:none"/>'
             f'<path class="ps" d="{path([(xg(x), yg(npdf(x, m, s))) for x in xs])}" style="fill:none;stroke-width:2.4"/>'
             + text(xg(lx), yg(npdf(lx, m, s)) - 10, f'{nm}: N({m}, {s}²)', 'pt h', 'middle' if nm == 'normal' else 'start', f' style="font-size:13.5px;{HALO}"') + '</g>')
g.append('<g class="f">' + f'<line x1="{f(xg(xq))}" y1="{GY0}" x2="{f(xg(xq))}" y2="22" style="stroke:var(--ink);stroke-width:1.6;stroke-dasharray:5 4"/>' + text(xg(xq), 16, f'reading x = {xq:g} °C', 'h', 'middle', ' style="font-size:13px"'))
for col, hv, dx, anc in ((CB, h_n, 10, 'start'), (CA, h_f, 10, 'start')):
    g.append(f'<g class="{col}"><circle class="pd" cx="{f(xg(xq))}" cy="{f(yg(hv))}" r="5.5" style="stroke:var(--surface);stroke-width:1.5"/>'
             + text(xg(xq) + dx, yg(hv) - 6, f'p = {hv:.4f}', 'pt h', anc, f' style="font-size:13.5px;{HALO}"') + '</g>')
g.append('</g><g class="f">' + text(440, 40, f'faulty curve {h_f / h_n:.0f}× higher; times the priors:', 'h', 'start', ' style="font-size:13.5px"')
         + f'<g class="{CB}">' + text(440, 60, f'normal: 0.9 × {h_n:.4f} = {0.9 * h_n:.4f}', 'pt', 'start', ' style="font-size:12.5px"') + '</g>'
         + f'<g class="{CA}">' + text(440, 77, f'faulty: 0.1 × {h_f:.4f} = {0.1 * h_f:.4f}', 'pt', 'start', ' style="font-size:12.5px"') + '</g>'
         + text(440, 96, 'almost a tie: one feature is not enough', 'sm', 'start') + '</g>')
g.append('</svg>'); out['gauss'] = ''.join(g)
v_n, v_f = npdf(4.0, 2, 1), npdf(4.0, 5, 1.5)
sn, sf = 0.9 * h_n * v_n, 0.1 * h_f * v_f
nums['gauss'] = dict(h_n=h_n, h_f=h_f, ratio=h_f / h_n, v_n=v_n, v_f=v_f, sn=sn, sf=sf, post_f=sf / (sn + sf), post_f_temp=0.1 * h_f / (0.1 * h_f + 0.9 * h_n))
assert abs(nums['gauss']['post_f'] - 0.82) < 0.006 and abs(nums['gauss']['post_f_temp'] - 0.54) < 0.006

# =============== F. straight or curved boundary (slides 164, 177) ===============
rng = np.random.default_rng(5)
XE = np.vstack([rng.normal((2.4, 3.3), 0.75, (30, 2)), rng.normal((5.2, 3.7), 0.75, (30, 2))]); yE = np.repeat([0, 1], 30)
XU = np.vstack([rng.normal((3.0, 3.4), (0.42, 0.45), (30, 2)), rng.normal((4.6, 3.2), (1.35, 1.0), (30, 2))]); yU = np.repeat([0, 1], 30)
g = ['<svg class="fig big xl c4-h20" viewBox="0 0 640 300" role="img" aria-label="Two panels of Gaussian naive Bayes. Left: both classes have the same spread, each class is drawn with ellipses of one and two standard deviations, and the boundary is a straight line. Right: one class is tight and the other spread out; the boundary curves around the tight class.">']
bd = []
for k, (X_, y_, tied, ttl, sub) in enumerate(((XE, yE, True, 'same spread in both classes', 'the boundary is a straight line'), (XU, yU, False, 'different spreads', 'the boundary curves around the tight class'))):
    M_ = gnb_fit(X_, y_, tied)
    Pk = Plot(-0.2, 8.2, 0.0, 8 + k * 318, 30, 306, 218)
    s = ['<g class="f">' if k else '<g>', text(Pk.px + 153, 18, ttl, 'h', 'middle', ' style="font-size:14px"'), Pk.frame(), regions(Pk, lambda Z: gnb_log(M_, Z).argmax(1), 2, 56, .5)]
    for c in range(2):
        for r_ in (1, 2):
            s.append(f'<g class="{[CA, CB][c]}"><ellipse cx="{f(Pk.X(M_["mu"][c, 0]))}" cy="{f(Pk.Y(M_["mu"][c, 1]))}" rx="{f(r_ * math.sqrt(M_["var"][c, 0]) * Pk.k)}" ry="{f(r_ * math.sqrt(M_["var"][c, 1]) * Pk.k)}" class="ps" style="fill:none;stroke-width:1.4;stroke-dasharray:{"none" if r_ == 1 else "5 4"}"/></g>')
    gx = np.linspace(Pk.x0, Pk.x1, 121); gy = np.linspace(Pk.y0, Pk.y1, 95); GX, GY = np.meshgrid(gx, gy)
    LL = gnb_log(M_, np.c_[GX.ravel(), GY.ravel()]); Fg = (LL[:, 1] - LL[:, 0]).reshape(GX.shape)
    s.append(f'<path d="{contour(Fg, gx, gy, 0, Pk)}" style="{SOLID};fill:none;stroke-linecap:round"/>')
    s += [mark(Pk.X(p[0]), Pk.Y(p[1]), c, 4.4) for p, c in zip(X_, y_)]
    acc = float(np.mean(gnb_log(M_, X_).argmax(1) == y_)); bd.append(acc)
    s.append(text(Pk.px + 153, 270, sub, 'h', 'middle', ' style="font-size:13.5px"'))
    s.append(text(Pk.px + 153, 288, 'solid ellipse: 1 standard deviation; dashed: 2', 'sm', 'middle'))
    s.append('</g>'); g.append(''.join(s))
g.append('</svg>'); out['bound'] = ''.join(g)
nums['bound'] = dict(train_acc=bd)

# =============== G. the deck's tennis table (slides 174-176) ===============
T = [('Sunny', 'Weak', 'No'), ('Sunny', 'Strong', 'No'), ('Sunny', 'Weak', 'Yes'), ('Overcast', 'Weak', 'Yes'), ('Overcast', 'Strong', 'Yes'),
     ('Rain', 'Weak', 'Yes'), ('Rain', 'Strong', 'No'), ('Rain', 'Weak', 'Yes'), ('Sunny', 'Strong', 'No'), ('Overcast', 'Weak', 'Yes')]
def tennis(wq, dq, alpha=0):
    res = {}
    for c in ('Yes', 'No'):
        rows = [r for r in T if r[2] == c]; n = len(rows)
        a = sum(r[0] == wq for r in rows); b = sum(r[1] == dq for r in rows)
        pw, pd_ = (a + alpha) / (n + 3 * alpha), (b + alpha) / (n + 2 * alpha)
        res[c] = dict(n=n, a=a, b=b, prior=n / len(T), pw=pw, pd=pd_, s=n / len(T) * pw * pd_)
    tot = res['Yes']['s'] + res['No']['s']
    for c in res: res[c]['post'] = res[c]['s'] / tot if tot else float('nan')
    return res
TN = tennis('Sunny', 'Strong'); TL = tennis('Sunny', 'Strong', 1); TO = tennis('Overcast', 'Strong'); TOL = tennis('Overcast', 'Strong', 1)
assert TN['Yes']['n'] == 6 and TN['Yes']['a'] == 1 and TN['Yes']['b'] == 1 and TN['No']['a'] == 3 and TN['No']['b'] == 3
assert abs(TN['Yes']['s'] - 0.6 / 36) < 1e-12 and abs(TN['No']['s'] - 0.225) < 1e-12
nums['tennis'] = dict(raw=TN, laplace=TL, overcast=TO, overcast_laplace=TOL)
g = ['<svg class="fig big c4-h16" viewBox="0 0 640 300" role="img" aria-label="The ten-day table: weather, wind and whether tennis was played. The query is a sunny, windy day. Rows are colored by the answer, Yes or No; the sunny and the strong-wind cells are outlined. On the right, tallies: of the 6 Yes days 1 was sunny and 1 windy; of the 4 No days 3 were sunny and 3 windy.">']
cols = [(16, 30, '#'), (46, 92, 'Weather'), (138, 76, 'Wind'), (214, 62, 'Play?')]
RH, TY = 24, 32
for x, w, lab in cols: g.append(f'<rect x="{x}" y="{TY - 22}" width="{w}" height="22" style="fill:var(--sunk);stroke:var(--line)"/>' + text(x + w / 2, TY - 6, lab, 'h', 'middle', ' style="font-size:13px"'))
for i, (wv, dv, pv) in enumerate(T):
    y = TY + i * RH; col = CB if pv == 'Yes' else CA
    vals = [str(i + 1), wv, dv, pv]
    for k, (x, w, _) in enumerate(cols):
        hi = (k == 1 and wv == 'Sunny') or (k == 2 and dv == 'Strong')
        fill = 'class="pf" ' if k == 3 else ''
        cell = f'<rect {fill}x="{x}" y="{y}" width="{w}" height="{RH}" style="{"" if k == 3 else "fill:var(--surface);"}stroke:var(--line)"/>'
        g.append(f'<g class="{col}">{cell}</g>' if k == 3 else cell)
        g.append(f'<g class="{col}">' + text(x + w / 2, y + 16.5, vals[k], 'pt h', 'middle', ' style="font-size:13px"') + '</g>' if k == 3 else text(x + w / 2, y + 16.5, vals[k], '', 'middle', ' style="font-size:13px"'))
        if hi: g.append(f'<g class="p-gold"><rect class="ps" x="{x + 2}" y="{y + 2}" width="{w - 4}" height="{RH - 4}" rx="3" style="fill:none;stroke-width:2.4"/></g>')
g.append(text(146, TY + 10 * RH + 20, 'new day: Weather = Sunny, Wind = Strong', 'h', 'middle', ' style="font-size:13.5px"'))
# tallies
def tally(x, y, n, k, col):
    s = ''
    for i in range(n):
        s += f'<g class="{"p-gold" if i < k else col}"><rect class="{"pd" if i < k else "pf"}" x="{x + i * 19}" y="{y}" width="15" height="15" rx="3" style="stroke-width:1.2"/></g>'
    return s
TXc = 312
g.append('<g class="f">')
for j, c in enumerate(('Yes', 'No')):
    y0 = 30 + j * 130; col = CB if c == 'Yes' else CA; R = TN[c]
    g.append(f'<g class="{col}">' + text(TXc, y0 + 4, f'Play = {c}: {R["n"]} of 10 days', 'pt h', 'start', ' style="font-size:15.5px"') + '</g>')
    g.append(text(TXc, y0 + 31, 'sunny', '', 'start', ' style="font-size:13.5px"') + tally(TXc + 50, y0 + 18, R['n'], R['a'], col) + text(TXc + 50 + R['n'] * 19 + 6, y0 + 30, f'{R["a"]} of {R["n"]}', 'h', 'start', ' style="font-size:14px"'))
    g.append(text(TXc, y0 + 57, 'windy', '', 'start', ' style="font-size:13.5px"') + tally(TXc + 50, y0 + 44, R['n'], R['b'], col) + text(TXc + 50 + R['n'] * 19 + 6, y0 + 56, f'{R["b"]} of {R["n"]}', 'h', 'start', ' style="font-size:14px"'))
    g.append(text(TXc, y0 + 86, f'score = {R["prior"]:.1f} × {R["a"]}/{R["n"]} × {R["b"]}/{R["n"]} = {R["s"]:.4f}', 'h', 'start', ' style="font-size:15px"'))
g.append('</g><g class="f"><g class="p-rose">' + text(TXc, 284, f'predict No: P(No | day) = {TN["No"]["post"]:.2f}', 'pt h', 'start', ' style="font-size:16px"') + '</g></g>')
g.append('</svg>'); out['tennis'] = ''.join(g)

# =============== H. three kinds of naive Bayes (slides 165, 171-173) ===============
g = ['<svg class="fig big xl c4-h20" viewBox="0 0 640 286" role="img" aria-label="Three kinds of naive Bayes. Gaussian: a bell curve per feature and class, for numeric features such as temperature. Multinomial: a probability per word, raised to the word count, for counts such as words in an email. Bernoulli: the probability that each word is present or absent, for yes or no features.">']
K3 = [('p-teal', 'Gaussian', 'numbers', 'temperature, height, a reading'), ('p-gold', 'Multinomial', 'counts', 'how often each word occurs'), ('p-purple', 'Bernoulli', 'yes / no', 'whether each word occurs')]
for k, (col, nm, kind, ex) in enumerate(K3):
    x0 = 8 + k * 212; s = [f'<g class="f">' if k else '<g>', f'<g class="{col}"><rect class="pf" x="{x0}" y="8" width="200" height="270" rx="10" style="stroke-width:1.6;opacity:.55"/>'
                                                         + text(x0 + 100, 32, nm, 'pt h', 'middle', ' style="font-size:16px"') + text(x0 + 100, 50, kind, 'pt', 'middle', ' style="font-size:13px"') + '</g>']
    if k == 0:
        xs_ = np.linspace(-3, 3, 61)
        s.append(f'<line x1="{x0 + 20}" y1="150" x2="{x0 + 180}" y2="150" style="stroke:var(--ink-2)"/>')
        for m, sd, c2 in ((-0.8, 0.7, CB), (1.0, 0.9, CA)):
            s.append(f'<g class="{c2}"><path class="ps" d="{path([(x0 + 100 + x * 26, 150 - 70 * math.exp(-(x - m) ** 2 / (2 * sd * sd)) * 0.7 / sd) for x in xs_])}" style="fill:none;stroke-width:2.2"/></g>')
        s.append(text(x0 + 100, 168, 'one bell curve per feature and class', 'sm', 'middle'))
    elif k == 1:
        W_, Cn = ['free', 'win', 'today', 'lunch'], [3, 1, 2, 0]
        for i, (wd, cn) in enumerate(zip(W_, Cn)):
            bx = x0 + 28 + i * 40
            s.append(f'<g class="{col}"><rect class="pd" x="{bx}" y="{150 - cn * 22}" width="26" height="{cn * 22}"/></g>' + text(bx + 13, 146 - cn * 22, str(cn), 'h', 'middle', ' style="font-size:12px"') + text(bx + 13, 164, wd, 'sm', 'middle'))
        s.append(f'<line x1="{x0 + 20}" y1="150" x2="{x0 + 180}" y2="150" style="stroke:var(--ink-2)"/>')
    else:
        W_, Pr = ['free', 'win', 'today', 'lunch'], [1, 1, 1, 0]
        for i, (wd, pr) in enumerate(zip(W_, Pr)):
            yy = 78 + i * 22
            s.append(text(x0 + 60, yy + 4, wd, '', 'start', ' style="font-size:13px"') + (f'<g class="p-green">' + text(x0 + 130, yy + 5, '✓ 1', 'pt h', 'start', ' style="font-size:14px"') + '</g>' if pr else f'<g class="p-rose">' + text(x0 + 130, yy + 5, '✗ 0', 'pt h', 'start', ' style="font-size:14px"') + '</g>'))
        s.append(text(x0 + 100, 176, 'present or not; counts ignored', 'sm', 'middle'))
    form = ['\\(p(x_j\\mid c) = \\mathcal N(x_j;\\,\\mu_{jc},\\sigma^2_{jc})\\)', '\\(P(\\mathbf x\\mid c) = \\prod_j \\theta_{jc}^{\\,x_j}\\)', '\\(\\theta_{jc}^{\\,x_j}(1-\\theta_{jc})^{1-x_j}\\)'][k]
    s.append(tex(x0 + 100, 212, form, 'ink', 'middle', 15))
    s.append(text(x0 + 100, 252, 'for: ' + ex, 'sm', 'middle'))
    s.append('</g>'); g.append(''.join(s))
g.append('</svg>'); out['kinds'] = ''.join(g)

# =============== I, J. word probabilities before and after smoothing (slides 172, 173) ===============
VOC = ['free', 'win', 'money', 'meeting', 'lunch', 'today']
CS, CH = np.array([3, 2, 3, 0, 0, 2]), np.array([1, 0, 0, 4, 4, 3])
NSm, NHm = 4, 6; V = len(VOC)
def theta(alpha): return (CS + alpha) / (CS.sum() + alpha * V), (CH + alpha) / (CH.sum() + alpha * V)
tS0, tH0 = theta(0); tS1, tH1 = theta(1)
assert abs(tS0.sum() - 1) < 1e-12 and abs(tH1.sum() - 1) < 1e-12
def fr(c, n): return f'{c}/{n}'
def bars(tS, tH, ghost=None, ttl='', lab=None):
    BX0, BY0, BH_ = 52, 232, 520
    s = [f'<line class="axis" x1="{BX0 - 8}" y1="{BY0}" x2="{BX0 + 6 * 96}" y2="{BY0}"/>']
    for v in (0.1, 0.2, 0.3):
        s.append(f'<line x1="{BX0 - 8}" y1="{f(BY0 - v * BH_)}" x2="{BX0 + 6 * 96}" y2="{f(BY0 - v * BH_)}" style="stroke:var(--line)"/>' + text(BX0 - 12, BY0 - v * BH_ + 4, f'{v:.1f}', 'sm', 'end'))
    for i, wd in enumerate(VOC):
        x = BX0 + i * 96
        for j, (tv, col, lb) in enumerate(((tS[i], CA, lab[0][i] if lab else None), (tH[i], CB, lab[1][i] if lab else None))):
            bx = x + 8 + j * 38; hh = tv * BH_
            if ghost is not None:
                gv = ghost[j][i] * BH_
                s.append(f'<g class="{col}"><rect x="{bx}" y="{f(BY0 - gv)}" width="34" height="{f(gv)}" class="ps" style="fill:none;stroke-width:1.4;stroke-dasharray:4 3"/></g>')
            s.append(f'<g class="{col}"><rect class="pd" x="{bx}" y="{f(BY0 - hh)}" width="34" height="{f(hh)}" style="opacity:.9"/></g>')
            if tv == 0:
                s.append(f'<g class="p-gold">' + text(bx + 17, BY0 - 8, '0', 'pt h', 'middle', ' style="font-size:16px"') + '</g>')
            top = max(hh, ghost[j][i] * BH_ if ghost is not None else 0)
            s.append(text(bx + 17, BY0 - top - (6 if top else 26), lb, 'sm', 'middle', f' style="{HALO}"'))
        s.append(text(x + 46, BY0 + 18, wd, 'h', 'middle', ' style="font-size:13px"'))
    s.append(f'<g class="{CA}"><rect class="pd" x="420" y="10" width="14" height="14"/></g>' + text(440, 22, 'spam', 'sm', 'start') + f'<g class="{CB}"><rect class="pd" x="496" y="10" width="14" height="14"/></g>' + text(516, 22, 'ham', 'sm', 'start'))
    s.append(text(52, 22, ttl, 'h', 'start', ' style="font-size:13.5px"'))
    return ''.join(s)
g = ['<svg class="fig big c4-h15" viewBox="0 0 640 252" role="img" aria-label="For each of six words, its probability in spam and in ham, estimated by counting: free 3/10 and 1/12, win 2/10 and 0, money 3/10 and 0, meeting 0 and 4/12, lunch 0 and 4/12, today 2/10 and 3/12. Four of the twelve probabilities are zero.">']
g.append(bars(tS0, tH0, ttl='θ = count of the word / words in the class', lab=([fr(c, CS.sum()) if c else '' for c in CS], [fr(c, CH.sum()) if c else '' for c in CH])))
g.append('</svg>'); out['words'] = ''.join(g)
g = ['<svg class="fig big c4-h15" viewBox="0 0 640 252" role="img" aria-label="The same word probabilities after Laplace smoothing, with the unsmoothed values as dashed outlines. Every zero has become a small positive number, 1/16 in spam or 1/18 in ham, and the large probabilities shrink a little.">']
g.append(bars(tS1, tH1, ghost=(tS0, tH0), ttl='θ = (count + 1) / (words in the class + 6)', lab=([fr(c + 1, CS.sum() + V) for c in CS], [fr(c + 1, CH.sum() + V) for c in CH])))
g.append('</svg>'); out['smooth'] = ''.join(g)
def spam_score(msg, alpha):
    tS, tH = theta(alpha); s, h = 0.4, 0.6
    for wd in msg: k = VOC.index(wd); s *= tS[k]; h *= tH[k]
    return s, h
ft = spam_score(['free', 'today'], 0); wml0 = spam_score(['win', 'money', 'lunch'], 0); wml = spam_score(['win', 'money', 'lunch'], 1); fffl = spam_score(['free'] * 3 + ['lunch'], 1)
nums['spam'] = dict(free_today=ft, p_ft=ft[0] / sum(ft), wml0=wml0, wml=wml, p_wml=wml[0] / sum(wml), logs=[math.log(v) for v in wml], fffl=fffl[0] / sum(fffl))
assert abs(nums['spam']['p_ft'] - 0.66) < 0.006 and wml0 == (0.0, 0.0) and abs(nums['spam']['p_wml'] - 0.69) < 0.006

# =============== K. underflow (slide 170) ===============
prod, firstzero, ys = 1.0, None, []
for n in range(1, 401):
    prod *= 0.01
    if prod == 0.0 and firstzero is None: firstzero = n
    ys.append(prod)
UX0, UX1, UY0, UY1 = 70, 616, 214, 26
LMIN, NMAX = -1200, 250
ux = lambda n: UX0 + n / NMAX * (UX1 - UX0); uy = lambda v: UY1 + v / LMIN * (UY0 - UY1)
g = ['<svg class="fig big c4-h15" viewBox="0 0 640 262" role="img" aria-label="The score of a message with n words, each of probability 0.01. Computed as a product of probabilities, its logarithm falls in a straight line until 162 words, where the product becomes exactly zero in floating point and the curve ends. Computed as a sum of logarithms, the score keeps falling in a straight line, reaching minus 921 at 200 words.">']
for v in (0, -300, -600, -900, -1200):
    g.append(f'<line x1="{UX0}" y1="{f(uy(v))}" x2="{UX1}" y2="{f(uy(v))}" style="stroke:var(--line)"/>' + text(UX0 - 6, uy(v) + 4, f'{v:,}'.replace('-', '−'), 'sm', 'end'))
for n in (0, 50, 100, 150, 200, 250): g.append(text(ux(n), UY0 + 18, str(n), 'sm', 'middle'))
g.append(text((UX0 + UX1) / 2, UY0 + 36, 'number of words n, each with probability 0.01', 'sm', 'middle') + text(UX0 - 6, 12, 'natural log of the score', 'sm', 'start'))
g.append('<g class="p-blue"><path class="ps" d="' + path([(ux(n), uy(n * math.log(0.01))) for n in (0, NMAX)]) + '" style="fill:none;stroke-width:3.2"/>' + '</g>')
yz = uy(math.log(ys[firstzero - 2])); xz = ux(firstzero - 1)
g.append('<g class="f"><g class="p-rose"><path class="ps" d="' + path([(ux(n), uy(math.log(v))) for n, v in zip(range(1, firstzero), ys[:firstzero - 1])]) + '" style="fill:none;stroke-width:2.4;stroke-dasharray:7 4"/>'
         + f'<circle class="pd" cx="{f(xz)}" cy="{f(yz)}" r="5.5"/>'
         + text(xz + 12, yz - 24, f'product of probabilities: at n = {firstzero}', 'pt h', 'start', f' style="font-size:13.5px;{HALO}"')
         + text(xz + 12, yz - 8, 'it is stored as exactly 0.0 (underflow)', 'pt', 'start', f' style="font-size:13px;{HALO}"') + '</g></g>')
g.append('<g class="f"><g class="p-blue">' + f'<circle class="pd" cx="{f(ux(200))}" cy="{f(uy(200 * math.log(0.01)))}" r="5.5"/>'
         + text(ux(200) - 14, uy(200 * math.log(0.01)) + 6, f'sum of logs: {200 * math.log(0.01):.0f} at n = 200'.replace('-', '−'), 'pt h', 'end', f' style="font-size:13.5px;{HALO}"')
         + text(ux(200) - 14, uy(200 * math.log(0.01)) + 22, 'an ordinary number', 'pt', 'end', f' style="font-size:13px;{HALO}"') + '</g></g>')
g.append('</svg>'); out['under'] = ''.join(g)
nums['under'] = dict(firstzero=firstzero, log200=200 * math.log(0.01))

# numbers quoted in the prose (layout411 fills @@key@@ with them)
gs, sp = nums['gauss'], nums['spam']
out.update(
    q_a=r2(pq[0]), q_b=r2(pq[1]), q_c=r2(pq[2]),
    v_sf=r3(pSgF), v_fs=r3(pFgS),
    p30=f'{nums["params"]["full30"]:,}', pcross=str(nums['params']['cross1000']),
    g_hn=r4(gs['h_n']), g_hf=r4(gs['h_f']), g_ratio=f'{gs["ratio"]:.1f}', g_vn=r4(gs['v_n']), g_vf=r4(gs['v_f']), g_sn=f'{gs["sn"]:.5f}', g_sf=f'{gs["sf"]:.5f}', g_pf=r2(gs['post_f']), g_pft=r2(gs['post_f_temp']),
    g_pn=r4(0.9 * gs['h_n']), g_pfp=r4(0.1 * gs['h_f']),
    t_sy=r4(TN['Yes']['s']), t_sn=r4(TN['No']['s']), t_pn=r3(TN['No']['post']), t_py=r3(TN['Yes']['post']),
    tl_wy=r3(TL['Yes']['pw']), tl_dy=r3(TL['Yes']['pd']), tl_wn=r3(TL['No']['pw']), tl_dn=r3(TL['No']['pd']), tl_sy=r4(TL['Yes']['s']), tl_sn=r4(TL['No']['s']), tl_pn=r2(TL['No']['post']),
    to_pn=r2(TOL['No']['post']), to_py=r2(TOL['Yes']['post']),
    s_ft_s=r4(sp['free_today'][0]), s_ft_h=r4(sp['free_today'][1]), s_pft=r2(sp['p_ft']),
    s_wml_s=f'{sp["wml"][0]:.5f}', s_wml_h=f'{sp["wml"][1]:.5f}', s_pwml=r2(sp['p_wml']), s_ls=r3(sp['logs'][0]), s_lh=r3(sp['logs'][1]), s_dl=r3(sp['logs'][0] - sp['logs'][1]),
    s_pwml3=r3(1 / (1 + math.exp(-(sp['logs'][0] - sp['logs'][1])))), s_fffl=r2(sp['fffl']),
    u_zero=str(firstzero), u_200=f'{200 * math.log(0.01):.0f}'.replace('-', '−'))
json.dump(out, open('fig411.json', 'w'))
print(json.dumps(nums, indent=1, default=str))
