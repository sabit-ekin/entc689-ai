"""Section 4.11 figures (Chapter 1 layout). The pictures come from the Supervised Machine Learning deck, slides 163-178
(naive Bayes), recreated with the section's own data:
  what      three classes, Gaussian naive Bayes regions, and the posterior of one query point (slide 164)
  venn      Bayes' rule on 100 emails: a Venn diagram with counts; the formula is MathJax in the slide (slides 166, 167)
  flow      how naive Bayes is trained and used, as a flowchart (slide 168)
  params    parameters per class for d yes/no features: the full table against the naive model (slide 170)
  gauss     two bell curves and the likelihood of one reading under each (slide 171)
  bound     equal spreads give a straight boundary, different spreads a curved one (slides 164, 177)
  tennis    the deck's ten-day table with the query's cells marked and the counts as tallies (slides 174, 175)
  kinds     Gaussian, multinomial and Bernoulli naive Bayes, one small picture each (slides 165, 171-173)
  words     word probabilities in spam and ham, before smoothing (slide 172)
  smooth    the same probabilities after Laplace smoothing (slide 173)
  logtbl    table: the product of n probabilities 0.01 underflows to 0.0 at n = 162; the sum of logs does not (slide 170)
  pipe      the text pipeline: email -> bag of words -> P(spam | words) -> tag (slide 165)
  th_*      thumbnails of each model's typical boundary for the comparison table (slide 178)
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
g = ['<svg class="fig big c4-h20" viewBox="0 0 900 300" role="img" aria-label="Three classes of points with the regions where Gaussian naive Bayes predicts each class, and a query point between them. A bar chart gives the probability of each class for the query; the tallest bar is the prediction. Beside it, Bayes rule: the probability of a class given x equals the likelihood of x given the class times the prior, divided by the evidence.">']
g.append(P.frame() + ''.join(mark(P.X(p[0]), P.Y(p[1]), c, 6.2) for p, c in zip(XW, yW)))
g.append('<g class="f">' + regions(P, lambda Z: gnb_post(MW, Z).argmax(1), 3, 48, .75) + ''.join(mark(P.X(p[0]), P.Y(p[1]), c, 6.2) for p, c in zip(XW, yW)) + '</g>')
g.append('<g class="f">' + cross(P.X(q[0]), P.Y(q[1]), 7) + text(P.X(q[0]) + 11, P.Y(q[1]) - 9, 'new point x', 'h', 'start', f' style="font-size:14px;{HALO}"'))
BX, BW, BY, BH = 424, 56, 52, 170
g.append(text(526, 26, 'P(class | x)', 'h', 'middle', ' style="font-size:15px"'))
g.append(f'<line x1="{BX - 8}" y1="{BY + BH}" x2="{BX + 3 * BW + 30}" y2="{BY + BH}" style="stroke:var(--ink-2);stroke-width:1.2"/>')
best = int(pq.argmax())
for c in range(3):
    x = BX + c * (BW + 12); hh = BH * pq[c]
    g.append(f'<g class="{[CA, CB, CC][c]}"><rect class="pf" x="{x}" y="{f(BY + BH - hh)}" width="{BW}" height="{f(hh)}" style="stroke-width:{2.6 if c == best else 1.4}"/>'
             + text(x + BW / 2, BY + BH - hh - 7, f'{pq[c]:.2f}', 'pt h', 'middle', ' style="font-size:15px"') + '</g>')
    g.append(mark(x + BW / 2, BY + BH + 16, c, 6) + text(x + BW / 2, BY + BH + 40, 'ABC'[c], 'h', 'middle', ' style="font-size:14px"'))
g.append(f'<g class="{[CA, CB, CC][best]}">' + text(526, 290, f'predict {"ABC"[best]}: the most probable class', 'pt h', 'middle', ' style="font-size:15px"') + '</g></g>')
# Bayes' rule beside the bars, typeset by MathJax, with its four parts named
RX = 768
g.append('<g class="f">' + f'<rect x="{RX - 128}" y="58" width="256" height="184" rx="10" style="fill:var(--sunk);stroke:var(--line)"/>'
         + text(RX, 84, "Bayes' rule", 'h', 'middle', ' style="font-size:15px"')
         + tex(RX, 136, r'\(P(c\mid\mathbf{x}) = \dfrac{P(\mathbf{x}\mid c)\,P(c)}{P(\mathbf{x})}\)', 'ink', 'middle', 22)
         + text(RX, 196, 'posterior = likelihood × prior', 'sm', 'middle', ' style="font-size:13px"')
         + text(RX, 214, '÷ evidence', 'sm', 'middle', ' style="font-size:13px"') + '</g>')
g.append('</svg>'); out['what'] = ''.join(g)
nums['what'] = dict(post=pq.round(3).tolist(), train_acc=float(np.mean(gnb_post(MW, XW).argmax(1) == yW)))

# =============== B. Bayes' rule on 100 emails (slides 166, 167) ===============
N_, NS, NF, NB = 100, 40, 25, 15
pS, pF, pFgS, pSgF = NS / N_, NF / N_, NB / NS, NB / NF
assert abs(pFgS * pS / pF - pSgF) < 1e-12
pFgH = (NF - NB) / (N_ - NS)
assert abs(pFgS * pS + pFgH * (1 - pS) - pF) < 1e-12 and abs(pF - 0.25) < 1e-12 and abs(pSgF - 0.60) < 1e-12
g = ['<svg class="fig c4-h13" viewBox="0 0 290 262" role="img" aria-label="A Venn diagram of 100 emails: 40 are spam, 25 contain the word free, 15 are both, 50 are neither. Of the 25 emails with free, 15 are spam, so P(spam given free) is 15 out of 25, 0.60.">']
g.append('<rect x="8" y="34" width="274" height="196" rx="6" style="fill:var(--surface);stroke:var(--line)"/>' + text(16, 52, '100 emails', 'sm', 'start', ' style="font-size:13px"'))
g.append(f'<g class="{CA}"><circle class="pf" cx="112" cy="136" r="74" style="opacity:.9;stroke-width:2"/></g><g class="p-gold"><circle class="pf" cx="190" cy="136" r="56" style="opacity:.75;stroke-width:2"/></g>')
g.append(f'<g class="{CA}">' + text(80, 22, f'spam ({NS})', 'pt h', 'middle', ' style="font-size:15px"') + '</g><g class="p-gold">' + text(210, 22, f'“free” ({NF})', 'pt h', 'middle', ' style="font-size:15px"') + '</g>')
for x, y, v in ((84, 142, NS - NB), (156, 142, NB), (216, 142, NF - NB), (258, 220, N_ - NS - NF + NB)):
    g.append(text(x, y, str(v), 'h', 'middle', f' style="font-size:{24 if v == NB else 18}px;{HALO}"'))
g.append(text(156, 162, 'both', 'sm', 'middle', f' style="font-size:12.5px;{HALO}"'))
g.append(text(145, 254, f'{NB} of the {NF} “free” emails are spam: {NB}/{NF} = {pSgF:.2f}', 'sm', 'middle', ' style="font-size:13px"'))
g.append('</svg>'); out['venn'] = ''.join(g)

# =============== C. the procedure (slide 168) ===============
g = ['<svg class="fig big c4-h13" viewBox="0 0 600 236" role="img" aria-label="Training: from the labeled training data, count the class shares to get the priors, and fit a model of what each class looks like to get the likelihood. Prediction: for a new example, score every class by prior times likelihood, normalize the scores into posteriors, and predict the largest.">']
g.append(text(6, 16, 'training: one pass over the data', 'h', 'start', ' style="font-size:13.5px"') + text(6, 146, 'prediction: one score per class', 'h', 'start', ' style="font-size:13.5px"'))
g.append(box(82, 74, 150, 58, 'p-slate', ['training data', 'rows with a class'], 14))
g.append(garrow(158, 62, 222, 48) + garrow(158, 86, 222, 102))
g.append(box(330, 44, 210, 44, 'p-gold', ['priors P(c)', 'share of each class'], 14))
g.append(box(330, 104, 210, 50, 'p-teal', ['likelihood P(x | c)', 'what each class looks like'], 14))
g.append('<g class="f">')
g.append(box(82, 198, 150, 56, 'p-slate', ['new example x', 'its d feature values'], 14))
g.append(garrow(158, 198, 213, 198))
g.append(box(300, 198, 170, 58, 'p-blue', ['score each class', 'P(c) · P(x | c)'], 14))
g.append(garrow(330, 130, 330, 167, 'p-slate', 1.2) + text(338, 154, 'the model', 'sm', 'start'))
g.append(garrow(386, 198, 418, 198))
g.append(box(506, 198, 170, 58, 'p-purple', ['pick the largest', 'posteriors add up to 1'], 14))
g.append('</g></svg>'); out['flow'] = ''.join(g)

# =============== D. how many numbers per class (slide 170) ===============
D = np.arange(1, 31)
full = 2.0 ** D - 1; naive = D.astype(float)
PX0, PX1, PY0, PY1 = 70, 620, 150, 20
FS = ' style="font-size:14px"'
xm = lambda d: PX0 + (d - 1) / 29 * (PX1 - PX0); ym = lambda v: PY0 - math.log10(v) / 9.5 * (PY0 - PY1)
g = ['<svg class="fig big c4-h9" viewBox="0 0 640 192" role="img" aria-label="Numbers to estimate per class against the number of yes or no features, on a logarithmic scale. The full table needs 2 to the d minus 1 numbers, more than a billion at 30 features. The naive model needs d numbers, 30 at 30 features. A dashed line marks a training set of 1,000 examples, which the full table passes at 10 features.">']
for k in range(0, 10, 3):
    yy = ym(10 ** k); lab = ['1', '1,000', '10⁶', '10⁹'][k // 3]
    g.append(f'<line x1="{PX0}" y1="{f(yy)}" x2="{PX1}" y2="{f(yy)}" style="stroke:var(--line);stroke-width:1"/>' + text(PX0 - 6, yy + 5, lab, 'sm', 'end', FS))
for d in (1, 5, 10, 15, 20, 25, 30): g.append(text(xm(d), PY0 + 18, str(d), 'sm', 'middle', FS))
g.append(text((PX0 + PX1) / 2, PY0 + 38, 'number of yes/no features d', 'sm', 'middle', FS))
g.append(text(PX0 + 6, 14, 'numbers per class', 'sm', 'start', FS))
g.append(f'<line x1="{PX0}" y1="{f(ym(1000))}" x2="{PX1}" y2="{f(ym(1000))}" style="stroke:var(--ink-2);stroke-width:1.4;stroke-dasharray:6 5"/>' + text(PX1 - 4, ym(1000) - 6, '1,000 training examples', 'sm', 'end', f' style="font-size:13.5px;{HALO}"'))
g.append('<g class="f"><g class="p-rose"><path class="ps" d="' + path([(xm(d), ym(v)) for d, v in zip(D, full)]) + '" style="fill:none;stroke-width:3"/>'
         + text(xm(19), ym(full[18]) - 10, 'full table: 2ᵈ − 1', 'pt h', 'end', f' style="font-size:16px;{HALO}"')
         + text(xm(28.4), 15, f'{int(full[-1]):,} at d = 30', 'pt h', 'end', f' style="font-size:14px;{HALO}"') + '</g></g>')
g.append('<g class="f"><g class="p-blue"><path class="ps" d="' + path([(xm(d), ym(v)) for d, v in zip(D, naive)]) + '" style="fill:none;stroke-width:3"/>'
         + text(xm(12), ym(1000) + 19, 'naive: d (30 at d = 30)', 'pt h', 'start', f' style="font-size:16px;{HALO}"') + '</g></g>')
g.append('</svg>'); out['params'] = ''.join(g)
nums['params'] = dict(full30=int(full[-1]), cross1000=int(D[np.argmax(full > 1000)]))

# =============== E. bell curves and one reading (slide 171) ===============
# class parameters, defined once: (mean, standard deviation) of each sensor, and the prior
G = dict(normal=dict(temp=(60, 5), vib=(2, 1), prior=0.9), faulty=dict(temp=(75, 8), vib=(5, 1.5), prior=0.1))
xq, vq = 72.0, 4.0
h_n, h_f = npdf(xq, *G['normal']['temp']), npdf(xq, *G['faulty']['temp'])
v_n, v_f = npdf(vq, *G['normal']['vib']), npdf(vq, *G['faulty']['vib'])
pr_n, pr_f = G['normal']['prior'], G['faulty']['prior']
sn, sf = pr_n * h_n * v_n, pr_f * h_f * v_f
nums['gauss'] = dict(h_n=h_n, h_f=h_f, ratio=h_f / h_n, v_n=v_n, v_f=v_f, sn=sn, sf=sf, post_f=sf / (sn + sf), post_f_temp=pr_f * h_f / (pr_f * h_f + pr_n * h_n))
assert abs(nums['gauss']['post_f'] - 0.82) < 0.006 and abs(nums['gauss']['post_f_temp'] - 0.54) < 0.006
gpf, gpft = nums['gauss']['post_f'], nums['gauss']['post_f_temp']
TX0, TX1 = 40, 100; GX0, GX1, GY0 = 30, 520, 236; S_ = 2000
xg = lambda v: GX0 + (v - TX0) / (TX1 - TX0) * (GX1 - GX0); yg = lambda p: GY0 - p * S_
g = [f'<svg class="fig big c4-h13" viewBox="0 0 860 280" role="img" aria-label="Two bell curves of temperature: normal machines centered at 60 degrees, faulty machines centered at 75 and wider. At a reading of 72 degrees the faulty curve is about ten times higher than the normal curve. Multiplied by the priors 0.9 and 0.1 the two scores are nearly equal, P(faulty) = {gpft:.2f}. Adding a vibration reading of 4.0 millimeters per second, far more typical of a faulty machine, gives P(faulty) = {gpf:.2f}.">']
g.append(f'<line class="axis" x1="{GX0}" y1="{GY0}" x2="{GX1}" y2="{GY0}"/>')
for v in range(40, 101, 10): g.append(text(xg(v), GY0 + 19, str(v), 'sm', 'middle', ' style="font-size:14px"'))
g.append(text(GX1, GY0 + 38, 'temperature (°C)', 'sm', 'end', ' style="font-size:14px"'))
xs = np.linspace(TX0, TX1, 241)
for nm, col, lx in (('normal', CB, 60), ('faulty', CA, 88)):
    m, sd = G[nm]['temp']
    g.append(f'<g class="{col}"><path class="pf" d="{path([(xg(x), yg(npdf(x, m, sd))) for x in xs])}L{f(xg(TX1))},{GY0}L{f(xg(TX0))},{GY0}z" style="opacity:.55;stroke:none"/>'
             f'<path class="ps" d="{path([(xg(x), yg(npdf(x, m, sd))) for x in xs])}" style="fill:none;stroke-width:2.6"/>'
             + text(xg(lx) + (0 if nm == 'normal' else -6), yg(npdf(lx, m, sd)) - 12, f'{nm}: N({m}, {sd}²)', 'pt h', 'middle' if nm == 'normal' else 'start', f' style="font-size:16px;{HALO}"') + '</g>')
g.append('<g class="f">' + f'<line x1="{f(xg(xq))}" y1="{GY0}" x2="{f(xg(xq))}" y2="24" style="stroke:var(--ink);stroke-width:1.6;stroke-dasharray:5 4"/>' + text(xg(xq), 16, f'reading x = {xq:g} °C', 'h', 'middle', ' style="font-size:15px"'))
for col, hv in ((CB, h_n), (CA, h_f)):
    g.append(f'<g class="{col}"><circle class="pd" cx="{f(xg(xq))}" cy="{f(yg(hv))}" r="6" style="stroke:var(--surface);stroke-width:1.5"/>'
             + text(xg(xq) + 11, yg(hv) - 7, f'p = {hv:.4f}', 'pt h', 'start', f' style="font-size:15px;{HALO}"') + '</g>')
AX = 556
g.append(f'</g><g class="f">' + text(AX, 40, f'faulty curve {h_f / h_n:.0f}× higher; times the priors:', 'h', 'start', ' style="font-size:15px"')
         + f'<g class="{CB}">' + text(AX, 64, f'normal: {pr_n:g} × {h_n:.4f} = {pr_n * h_n:.4f}', 'pt h', 'start', ' style="font-size:15px"') + '</g>'
         + f'<g class="{CA}">' + text(AX, 86, f'faulty: {pr_f:g} × {h_f:.4f} = {pr_f * h_f:.4f}', 'pt h', 'start', ' style="font-size:15px"') + '</g>'
         + text(AX, 110, f'almost a tie: P(faulty) = {gpft:.2f}', 'h', 'start', ' style="font-size:15px"') + '</g>')
mvn, svn = G['normal']['vib']; mvf, svf = G['faulty']['vib']
g.append(f'<g class="f"><rect x="{AX - 10}" y="132" width="{860 - AX + 4}" height="112" rx="8" style="fill:var(--sunk);stroke:var(--line)"/>'
         + text(AX, 156, f'add a second sensor: vibration {vq:.1f} mm/s', 'h', 'start', ' style="font-size:15px"')
         + text(AX, 178, f'normal N({mvn}, {svn}²): p = {v_n:.4f}', 'sm', 'start', ' style="font-size:14px"')
         + text(AX, 198, f'faulty N({mvf}, {svf}²): p = {v_f:.4f}', 'sm', 'start', ' style="font-size:14px"')
         + f'<g class="{CA}">' + text(AX, 228, f'→ P(faulty) = {gpf:.2f}: faulty wins', 'pt h', 'start', ' style="font-size:17px"') + '</g></g>')
g.append('</svg>'); out['gauss'] = ''.join(g)

# =============== F. straight or curved boundary (slides 164, 177) ===============
rng = np.random.default_rng(5)
XE = np.vstack([rng.normal((2.4, 3.3), 0.75, (30, 2)), rng.normal((5.2, 3.7), 0.75, (30, 2))]); yE = np.repeat([0, 1], 30)
XU = np.vstack([rng.normal((3.0, 3.4), (0.42, 0.45), (30, 2)), rng.normal((4.6, 3.2), (1.35, 1.0), (30, 2))]); yU = np.repeat([0, 1], 30)
g = ['<svg class="fig big c4-h16" viewBox="0 0 900 292" role="img" aria-label="Two panels of Gaussian naive Bayes. Left: both classes have the same spread, each class is drawn with ellipses of one and two standard deviations, and the boundary is a straight line. Right: one class is tight and the other spread out; the boundary curves around the tight class. In both panels the ellipses are aligned with the axes, which is the naive assumption.">']
bd = []
PWB, PHB = 436, 218
for k, (X_, y_, tied, ttl, sub) in enumerate(((XE, yE, True, 'same spread in both classes', 'the boundary is a straight line'), (XU, yU, False, 'different spreads', 'the boundary curves around the tight class'))):
    M_ = gnb_fit(X_, y_, tied)
    Pk = Plot(-1.6, 9.6, 0.55, 8 + k * (PWB + 20), 30, PWB, PHB)
    assert Pk.y1 > 6.0
    s = ['<g class="f">' if k else '<g>', text(Pk.px + PWB / 2, 20, ttl, 'h', 'middle', ' style="font-size:16px"'), Pk.frame(), regions(Pk, lambda Z: gnb_log(M_, Z).argmax(1), 2, 72, .5)]
    for c in range(2):
        for r_ in (1, 2):
            s.append(f'<g class="{[CA, CB][c]}"><ellipse cx="{f(Pk.X(M_["mu"][c, 0]))}" cy="{f(Pk.Y(M_["mu"][c, 1]))}" rx="{f(r_ * math.sqrt(M_["var"][c, 0]) * Pk.k)}" ry="{f(r_ * math.sqrt(M_["var"][c, 1]) * Pk.k)}" class="ps" style="fill:none;stroke-width:1.5;stroke-dasharray:{"none" if r_ == 1 else "5 4"}"/></g>')
    gx = np.linspace(Pk.x0, Pk.x1, 161); gy = np.linspace(Pk.y0, Pk.y1, 95); GX, GY = np.meshgrid(gx, gy)
    LL = gnb_log(M_, np.c_[GX.ravel(), GY.ravel()]); Fg = (LL[:, 1] - LL[:, 0]).reshape(GX.shape)
    s.append(f'<path d="{contour(Fg, gx, gy, 0, Pk)}" style="{SOLID};fill:none;stroke-linecap:round"/>')
    s += [mark(Pk.X(p[0]), Pk.Y(p[1]), c, 4.8) for p, c in zip(X_, y_)]
    acc = float(np.mean(gnb_log(M_, X_).argmax(1) == y_)); bd.append(acc)
    s.append(text(Pk.px + PWB / 2, 266, sub, 'h', 'middle', ' style="font-size:15.5px"'))
    if k == 0: s.append(text(Pk.px + PWB / 2, 286, 'solid ellipse: 1 standard deviation; dashed: 2', 'sm', 'middle', ' style="font-size:13.5px"'))
    else: s.append('<g class="p-purple">' + text(Pk.px + PWB / 2, 287, 'ellipses always axis-aligned = the naive assumption', 'pt h', 'middle', ' style="font-size:14.5px"') + '</g>')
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
g = ['<svg class="fig big xl c4-h22" viewBox="0 0 722 330" role="img" aria-label="Three kinds of naive Bayes. Gaussian: a bell curve per feature and class, with a mean and a variance, for continuous data such as height or a sensor reading. Multinomial: a probability per word and class, raised to the word count, for text and topics. Bernoulli: the probability that each word is present, for presence or absence of words.">']
K3 = [('p-teal', 'Gaussian', 'numbers', 'for: height, age, readings'), ('p-gold', 'Multinomial', 'counts', 'for: text, topics, spam'), ('p-purple', 'Bernoulli', 'yes / no', 'for: word present or absent')]
PAR = [(r'\(\mu_{jc},\ \sigma^2_{jc}\): mean and variance', r'of feature \(j\) in class \(c\)'),
       (r'\(\theta_{jc}\): share of word \(j\) in class \(c\)', r'\(x_j\): how often word \(j\) occurs'),
       (r'\(\theta_{jc}\): share of class \(c\) with word \(j\)', r'\(x_j = 1\) present, \(x_j = 0\) absent')]
CW = 234
for k, (col, nm, kind, ex) in enumerate(K3):
    x0 = 6 + k * (CW + 6); cx = x0 + CW / 2
    s = [f'<g class="f">' if k else '<g>', f'<g class="{col}"><rect class="pf" x="{x0}" y="6" width="{CW}" height="318" rx="10" style="stroke-width:1.6;opacity:.55"/>'
                                                         + text(cx, 32, nm, 'pt h', 'middle', ' style="font-size:18px"') + text(cx, 52, kind, 'pt', 'middle', ' style="font-size:14px"') + '</g>']
    if k == 0:
        xs_ = np.linspace(-3, 3, 61)
        s.append(f'<line x1="{x0 + 25}" y1="160" x2="{x0 + CW - 25}" y2="160" style="stroke:var(--ink-2)"/>')
        for m, sd, c2 in ((-0.8, 0.7, CB), (1.0, 0.9, CA)):
            s.append(f'<g class="{c2}"><path class="ps" d="{path([(cx + x * 28, 160 - 72 * math.exp(-(x - m) ** 2 / (2 * sd * sd)) * 0.7 / sd) for x in xs_])}" style="fill:none;stroke-width:2.4"/></g>')
        s.append(text(cx, 180, 'one bell curve per feature and class', 'sm', 'middle', ' style="font-size:12.5px"'))
    elif k == 1:
        W_, Cn = ['free', 'win', 'today', 'lunch'], [3, 1, 2, 0]
        for i, (wd, cn) in enumerate(zip(W_, Cn)):
            bx = x0 + 33 + i * 44
            s.append(f'<g class="{col}"><rect class="pd" x="{bx}" y="{160 - cn * 24}" width="30" height="{cn * 24}"/></g>' + text(bx + 15, 155 - cn * 24, str(cn), 'h', 'middle', ' style="font-size:13px"') + text(bx + 15, 176, wd, 'sm', 'middle', ' style="font-size:12.5px"'))
        s.append(f'<line x1="{x0 + 25}" y1="160" x2="{x0 + CW - 25}" y2="160" style="stroke:var(--ink-2)"/>')
    else:
        W_, Pr = ['free', 'win', 'today', 'lunch'], [1, 1, 1, 0]
        for i, (wd, pr) in enumerate(zip(W_, Pr)):
            yy = 84 + i * 23
            s.append(text(x0 + 70, yy + 4, wd, '', 'start', ' style="font-size:14px"') + (f'<g class="p-green">' + text(x0 + 140, yy + 5, '✓ 1', 'pt h', 'start', ' style="font-size:15px"') + '</g>' if pr else f'<g class="p-rose">' + text(x0 + 140, yy + 5, '✗ 0', 'pt h', 'start', ' style="font-size:15px"') + '</g>'))
        s.append(text(cx, 180, 'present or not; counts ignored', 'sm', 'middle', ' style="font-size:12.5px"'))
    form = [r'\(p(x_j\mid c) = \mathcal N(x_j;\mu_{jc},\sigma^2_{jc})\)', r'\(P(\mathbf x\mid c) = \prod_j \theta_{jc}^{\,x_j}\)', r'\(\theta_{jc}^{\,x_j}(1-\theta_{jc})^{1-x_j}\)'][k]
    s.append(tex(cx, 226, form, 'ink', 'middle', 19.5))
    s.append(tex(cx, 262, PAR[k][0], '', 'middle', 13) + tex(cx, 281, PAR[k][1], '', 'middle', 13))
    s.append(f'<g class="{col}">' + text(cx, 310, ex, 'pt h', 'middle', ' style="font-size:13px"') + '</g>')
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
            top = max(hh, ghost[j][i] * BH_ if ghost is not None else 0)
            s.append(text(bx + 17, BY0 - top - (6 if top else 26), lb, 'sm', 'middle', f' style="font-size:12px;{HALO}"'))
            was0 = tv == 0 if ghost is None else ghost[j][i] == 0
            if was0:   # a zero count: a red badge, at the base of an empty bar or above the smoothed one
                zy = BY0 - 12 if tv == 0 else BY0 - top - 32
                s.append(f'<g class="p-rose"><circle class="pd" cx="{bx + 17}" cy="{f(zy)}" r="10.5" style="stroke:var(--surface);stroke-width:1.5"/>'
                         + text(bx + 17, zy + 5, '0', 'h', 'middle', ' style="font-size:15px;fill:var(--surface)"') + '</g>')
        s.append(text(x + 46, BY0 + 18, wd, 'h', 'middle', ' style="font-size:13px"'))
    s.append(f'<g class="{CA}"><rect class="pd" x="400" y="10" width="14" height="14"/></g>' + text(420, 22, 'spam', 'sm', 'start', ' style="font-size:12.5px"') + f'<g class="{CB}"><rect class="pd" x="464" y="10" width="14" height="14"/></g>' + text(484, 22, 'ham', 'sm', 'start', ' style="font-size:12.5px"')
             + f'<g class="p-rose"><circle class="pd" cx="532" cy="17" r="8.5"/>' + text(532, 21.5, '0', 'h', 'middle', ' style="font-size:12px;fill:var(--surface)"') + '</g>' + text(545, 22, 'zero count' if ghost is None else 'was zero', 'sm', 'start', ' style="font-size:12.5px"'))
    s.append(text(52, 22, ttl, 'h', 'start', ' style="font-size:14px"'))
    return ''.join(s)
g = ['<svg class="fig big c4-h15" viewBox="0 0 640 252" role="img" aria-label="For each of six words, its probability in spam and in ham, estimated by counting: free 3/10 and 1/12, win 2/10 and 0, money 3/10 and 0, meeting 0 and 4/12, lunch 0 and 4/12, today 2/10 and 3/12. Four of the twelve probabilities are zero.">']
g.append(bars(tS0, tH0, ttl='θ = count of the word / words in the class', lab=([fr(c, CS.sum()) if c else '' for c in CS], [fr(c, CH.sum()) if c else '' for c in CH])))
g.append('</svg>'); out['words'] = ''.join(g)
g = ['<svg class="fig big c4-h11" viewBox="0 0 640 252" role="img" aria-label="The same word probabilities after Laplace smoothing, with the unsmoothed values as dashed outlines. The four probabilities that were zero are marked with a red 0; each has become a small positive number, 1/16 in spam or 1/18 in ham, and the large probabilities shrink a little.">']
g.append(bars(tS1, tH1, ghost=(tS0, tH0), ttl='α = 1; dashed: before smoothing', lab=([fr(c + 1, CS.sum() + V) for c in CS], [fr(c + 1, CH.sum() + V) for c in CH])))
g.append('</svg>'); out['smooth'] = ''.join(g)
def spam_score(msg, alpha):
    tS, tH = theta(alpha); s, h = 0.4, 0.6
    for wd in msg: k = VOC.index(wd); s *= tS[k]; h *= tH[k]
    return s, h
ft = spam_score(['free', 'today'], 0); wml0 = spam_score(['win', 'money', 'lunch'], 0); wml = spam_score(['win', 'money', 'lunch'], 1); fffl = spam_score(['free'] * 3 + ['lunch'], 1)
nums['spam'] = dict(free_today=ft, p_ft=ft[0] / sum(ft), wml0=wml0, wml=wml, p_wml=wml[0] / sum(wml), logs=[math.log(v) for v in wml], fffl=fffl[0] / sum(fffl))
assert abs(nums['spam']['p_ft'] - 0.66) < 0.006 and wml0 == (0.0, 0.0) and abs(nums['spam']['p_wml'] - 0.69) < 0.006

# =============== K. underflow (slide 170): a table, computed in float64 ===============
# multiply n probabilities of 0.01 one at a time, as a classifier would, and add their logs
prod, firstzero, PROD = 1.0, None, {}
for n in range(1, 401):
    prod *= 0.01
    PROD[n] = prod
    if prod == 0.0 and firstzero is None: firstzero = n
assert firstzero == 162 and 0.01 ** 161 > 0.0 == 0.01 ** 162 and PROD[161] > 0.0
LOGS = {n: n * math.log(0.01) for n in PROD}
def sci(v):   # 1e-200 -> 10^−200 as HTML
    m, e = f'{v:.0e}'.split('e'); assert m == '1'
    return f'10<sup>−{-int(e)}</sup>'
def lg(v): return f'{v:.1f}'.replace('-', '−')
assert lg(LOGS[100]) == '−460.5' and lg(LOGS[162]) == '−746.0' and lg(LOGS[200]) == '−921.0' and f'{PROD[100]:.0e}' == '1e-200'
rows = [(100, sci(PROD[100]), ''), (161, sci(PROD[161]), 'the smallest it gets'), (162, '0.0', 'underflow: stored as exactly zero'), (200, '0.0', 'still zero: no class can win')]
t = ['<div class="c4b-tbl"><table style="font-size:1.08em">', '<tr><th class="num">n words, each 0.01</th><th class="num">product \\(0.01^n\\)</th><th class="num">sum of logs \\(n \\log 0.01\\)</th><th></th></tr>']
for n, pv, note in rows:
    bad = pv == '0.0'
    t.append(f'<tr><td class="num">{n}</td><td class="num{" n" if bad else ""}">{pv}</td><td class="num y">{lg(LOGS[n])}</td><td>{note}</td></tr>')
t.append('</table></div>')
out['logtbl'] = ''.join(t)
nums['under'] = dict(firstzero=firstzero, p100=PROD[100], p161=PROD[161], log100=LOGS[100], log162=LOGS[162], log200=LOGS[200])

# =============== L. the text pipeline (slide 165): email -> bag of words -> P(spam | words) -> tag ===============
MSG = ['get', 'it', 'free', 'today']          # words outside the 6-word vocabulary are ignored
bag = [MSG.count(w) for w in VOC]
inv = [w for w in MSG if w in VOC]
assert inv == ['free', 'today']
ps_, ph_ = spam_score(inv, 0); pspam = ps_ / (ps_ + ph_)
assert abs(pspam - nums['spam']['p_ft']) < 1e-12 and pspam > 0.5
g = [f'<svg class="fig big c4-h11" viewBox="0 0 900 150" role="img" aria-label="The spam filter as a pipeline. An email reading get it free today; the words free and today are in the vocabulary, the others are ignored. The bag of words counts free 1 and today 1, every other vocabulary word 0. Naive Bayes computes P(spam given the words) = {pspam:.2f}, so the email is tagged spam.">']
# 1. the email
g.append('<g class="p-slate"><rect class="pf" x="6" y="18" width="208" height="112" rx="8" style="stroke-width:1.6"/></g>' + text(18, 40, 'new email', 'h', 'start', ' style="font-size:14px"'))
xw = 20
for w in ['Get', 'it', 'free', 'today!']:
    key = w.strip('!').lower(); wid = 9.2 * len(w) + 4
    if key in VOC:
        g.append(f'<g class="p-gold"><rect class="pf" x="{f(xw - 3)}" y="64" width="{f(wid)}" height="26" rx="4" style="stroke-width:1.4"/></g>' + text(xw, 83, w, 'h', 'start', ' style="font-size:16px;fill:var(--ink)"'))
    else:
        g.append(text(xw, 83, w, '', 'start', ' style="font-size:16px;opacity:.6"'))
    xw += wid + 6
g.append(text(18, 116, 'grey: not in the vocabulary', 'sm', 'start', ' style="font-size:12.5px"'))
g.append(garrow(220, 74, 254, 74, 'p-slate', 2))
# 2. bag of words
g.append('<g class="p-gold"><rect class="pf" x="260" y="8" width="176" height="134" rx="8" style="stroke-width:1.6"/></g>' + text(348, 28, 'bag of words', 'h', 'middle', ' style="font-size:14px"'))
for i, (w, n) in enumerate(zip(VOC, bag)):
    col_, row_ = i % 2, i // 2
    xx, yy = 272 + col_ * 86, 54 + row_ * 30
    g.append(text(xx, yy, w, '', 'start', f' style="font-size:14px{";opacity:.55" if n == 0 else ""}"') + text(xx + 72, yy, str(n), 'h', 'end', f' style="font-size:15px{";opacity:.55" if n == 0 else ""}"'))
g.append(garrow(442, 74, 476, 74, 'p-slate', 2))
# 3. the naive Bayes score
g.append('<g class="p-purple"><rect class="pf" x="482" y="8" width="244" height="134" rx="8" style="stroke-width:1.6"/></g>' + text(604, 28, 'naive Bayes', 'h', 'middle', ' style="font-size:14px"'))
g.append(f'<g class="{CA}">' + text(494, 56, f'spam: 0.4 × 3/10 × 2/10 = {ps_:.4f}', 'pt h', 'start', ' style="font-size:13.5px"') + '</g>')
g.append(f'<g class="{CB}">' + text(494, 80, f'ham: 0.6 × 1/12 × 3/12 = {ph_:.4f}', 'pt h', 'start', ' style="font-size:13.5px"') + '</g>')
g.append('<g class="p-purple">' + text(604, 120, f'P(spam | words) = {pspam:.2f}', 'pt h', 'middle', ' style="font-size:17px"') + '</g>')
g.append(garrow(732, 74, 766, 74, 'p-slate', 2))
# 4. the tag
g.append(f'<g class="{CA}"><path class="pd" d="M776,48 h96 a6,6 0 0 1 6,6 v40 a6,6 0 0 1 -6,6 h-96 l-12,-26 z"/></g>' + text(826, 82, 'spam', 'h', 'middle', ' style="font-size:22px;fill:var(--surface);letter-spacing:.04em"'))
g.append(text(822, 124, f'since {pspam:.2f} > 0.5', 'sm', 'middle', ' style="font-size:13px"'))
g.append('</svg>'); out['pipe'] = ''.join(g)

# =============== M. thumbnails of each model's typical boundary, for the comparison table ===============
def thumb(kind, label):
    W, H = 72, 44
    blue = {'nb': 'M44,0 C26,4 22,22 30,34 C36,44 56,44 72,36 V0 Z', 'lr': 'M30,0 L72,0 L72,44 L50,44 Z', 'svm': 'M30,0 L72,0 L72,44 L50,44 Z',
            'knn': 'M34,0 L40,6 L36,12 L44,17 L40,24 L48,29 L45,36 L52,44 L72,44 L72,0 Z', 'tree': 'M36,0 V16 H48 V30 H58 V44 H72 V0 Z'}[kind]
    edge = blue.replace(' Z', '').split(' L72,')[0] if kind in ('lr', 'svm') else None
    line = {'nb': 'M44,0 C26,4 22,22 30,34 C36,44 56,44 72,36', 'lr': 'M30,0 L50,44', 'svm': 'M30,0 L50,44', 'knn': 'M34,0 L40,6 L36,12 L44,17 L40,24 L48,29 L45,36 L52,44', 'tree': 'M36,0 V16 H48 V30 H58 V44'}[kind]
    s = (f'<svg class="fig" viewBox="0 0 {W} {H}" style="width:4.6em;height:2.8em;max-height:none;display:inline-block;vertical-align:middle" role="img" aria-label="{label}">'
         f'<g class="{CA}"><rect class="pf" x="0" y="0" width="{W}" height="{H}" style="stroke:none"/></g><g class="{CB}"><path class="pf" d="{blue}" style="stroke:none"/></g>')
    if kind == 'svm':
        s += '<path d="M22,0 L42,44 M38,0 L58,44" style="stroke:var(--ink-2);stroke-width:1.2;stroke-dasharray:3 2;fill:none"/>'
    s += f'<path d="{line}" style="stroke:var(--ink);stroke-width:2;fill:none;stroke-linejoin:round"/>'
    s += f'<rect x=".5" y=".5" width="{W - 1}" height="{H - 1}" rx="3" style="fill:none;stroke:var(--line)"/></svg>'
    return s
out['th_nb'] = thumb('nb', 'a curved boundary around one class')
out['th_lr'] = thumb('lr', 'a straight boundary')
out['th_svm'] = thumb('svm', 'a straight boundary in the middle of the widest margin')
out['th_knn'] = thumb('knn', 'a jagged boundary that follows the training points')
out['th_tree'] = thumb('tree', 'a staircase of axis-aligned cuts')

# numbers quoted in the prose (layout411 fills @@key@@ with them)
gs, sp = nums['gauss'], nums['spam']
out.update(
    q_a=r2(pq[0]), q_b=r2(pq[1]), q_c=r2(pq[2]),
    v_sf=r2(pSgF), v_fs=r3(pFgS), v_ps=r2(pS), v_pf=r2(pF), v_fh=r3(pFgH), v_ph=r2(1 - pS), v_fhq=f'{NF - NB}/{N_ - NS}',
    p30=f'{nums["params"]["full30"]:,}', pcross=str(nums['params']['cross1000']),
    g_hn=r4(gs['h_n']), g_hf=r4(gs['h_f']), g_ratio=f'{gs["ratio"]:.1f}', g_vn=r4(gs['v_n']), g_vf=r4(gs['v_f']), g_sn=f'{gs["sn"]:.5f}', g_sf=f'{gs["sf"]:.5f}', g_pf=r2(gs['post_f']), g_pft=r2(gs['post_f_temp']),
    g_pn=r4(pr_n * gs['h_n']), g_pfp=r4(pr_f * gs['h_f']), g_pn2=r2(gs['sn'] / (gs['sn'] + gs['sf'])),
    g_tn=f"N({G['normal']['temp'][0]}, {G['normal']['temp'][1]}^2)", g_tf=f"N({G['faulty']['temp'][0]}, {G['faulty']['temp'][1]}^2)",
    g_vibn=f"N({G['normal']['vib'][0]}, {G['normal']['vib'][1]}^2)", g_vibf=f"N({G['faulty']['vib'][0]}, {G['faulty']['vib'][1]}^2)",
    g_prn=f'{pr_n:g}', g_prf=f'{pr_f:g}', g_prpct=f'{pr_n * 100:.0f}', g_xq=f'{xq:g}', g_vq=f'{vq:.1f}', p_spam_pipe=r2(pspam),
    t_sy=r4(TN['Yes']['s']), t_sn=r4(TN['No']['s']), t_pn=r3(TN['No']['post']), t_py=r3(TN['Yes']['post']),
    tl_wy=r3(TL['Yes']['pw']), tl_dy=r3(TL['Yes']['pd']), tl_wn=r3(TL['No']['pw']), tl_dn=r3(TL['No']['pd']), tl_sy=r4(TL['Yes']['s']), tl_sn=r4(TL['No']['s']), tl_pn=r2(TL['No']['post']),
    to_pn=r2(TOL['No']['post']), to_py=r2(TOL['Yes']['post']),
    s_ft_s=r4(sp['free_today'][0]), s_ft_h=r4(sp['free_today'][1]), s_pft=r2(sp['p_ft']),
    s_wml_s=f'{sp["wml"][0]:.5f}', s_wml_h=f'{sp["wml"][1]:.5f}', s_pwml=r2(sp['p_wml']), s_ls=r3(sp['logs'][0]), s_lh=r3(sp['logs'][1]), s_dl=r3(sp['logs'][0] - sp['logs'][1]),
    s_pwml3=r3(1 / (1 + math.exp(-(sp['logs'][0] - sp['logs'][1])))), s_fffl=r2(sp['fffl']),
    u_zero=str(firstzero), u_200=lg(LOGS[200]), u_100=lg(LOGS[100]))
json.dump(out, open('fig411.json', 'w'))
print(json.dumps(nums, indent=1, default=str))
