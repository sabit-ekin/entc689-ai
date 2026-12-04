"""Section 4.13 figures (Chapter 1 layout). The deck has two text slides for this section (Supervised Machine Learning,
slides 193-194: other well-known models and the families they fall into); everything else is recreated from the section's
own content.
  opinion   five small panels, one per model, each showing the shape of answer the model assumes (schematic data)
  heat      the gallery scoreboard: held-out accuracy of six models on four datasets, best per row marked
            (numbers read from the c4gallery widget at its first sample, noise 1; the section quotes the same table)
  nfl       no free lunch as a picture: two models trade wins across all problems, equal on average (schematic)
  matrix1   assumptions and usability as a symbol matrix (from the section's comparison table)
  matrix2   training cost, prediction cost and hyperparameters (from the section's comparison table)
  recipe    a flowchart for choosing a first model
  fair      the three-way split as a pipeline: fit on training, choose on validation, test once
  noise     measured validation accuracy of two models (true 90% and 91%) on 200 and 2,000 examples, exact binomial
  winner    the best of ten equally good models on a 200-example test set, exact distribution of the maximum
  ideas     six core ideas and the named models built on them (deck slides 193-194; in the notes)
  chips     the deck's key takeaway as a row of five chips: the core ideas most models build on (slide 194)
Every number is computed here.
    cd tools/figures && uv run --no-project --python 3.12 --with numpy==1.26.4 python fig413.py
Writes fig413.json and prints the numbers quoted in the section text."""
import json, math
import numpy as np
from svgkit import f, text, arrow
out, nums = {}, {}
CA, CB = 'p-rose', 'p-blue'
HALO = 'paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round'

def path(pts): return ''.join(('L' if i else 'M') + f'{f(a)},{f(b)}' for i, (a, b) in enumerate(pts))
def star(x, y, r):
    p = [(x + (r if i % 2 == 0 else r * 0.45) * math.cos(-math.pi / 2 + i * math.pi / 5), y + (r if i % 2 == 0 else r * 0.45) * math.sin(-math.pi / 2 + i * math.pi / 5)) for i in range(10)]
    return f'<path class="pd" d="{path(p)}z" style="stroke:var(--surface);stroke-width:.8"/>'
def tri(x, y, r): return f'<path class="pd" d="{path([(x, y - r), (x + r * 0.9, y + r * 0.62), (x - r * 0.9, y + r * 0.62)])}z" style="stroke:var(--surface);stroke-width:.8"/>'
def mark(x, y, c, r=4.6): return f'<g class="{[CA, CB][c]}">{star(x, y, r * 1.15) if c == 0 else tri(x, y, r)}</g>'
def cross(x, y, r=5.5):
    d = f'M{f(x - r)},{f(y - r)}L{f(x + r)},{f(y + r)}M{f(x - r)},{f(y + r)}L{f(x + r)},{f(y - r)}'
    return f'<path d="{d}" style="stroke:var(--surface);stroke-width:6;stroke-linecap:round"/><path d="{d}" style="stroke:var(--ink);stroke-width:2.4;stroke-linecap:round"/>'
def garrow(x1, y1, x2, y2, col='p-slate', w=1.6): return f'<g class="{col}">{arrow(x1, y1, x2, y2, "ps", w, 8)}</g>'
def T(x, y, s, cls='', anchor=None, size=None, extra=''):
    st = f' style="font-size:{size}px{";" + extra if extra else ""}"' if size else (f' style="{extra}"' if extra else '')
    return text(x, y, s, cls, anchor, st)

class Sq:
    """Unit square [0,1]^2 mapped to a pixel square."""
    def __init__(s, px, py, w): s.px, s.py, s.w = px, py, w
    def X(s, u): return s.px + u * s.w
    def Y(s, v): return s.py + (1 - v) * s.w
    def frame(s): return f'<rect x="{f(s.px)}" y="{f(s.py)}" width="{f(s.w)}" height="{f(s.w)}" rx="4" style="fill:var(--surface);stroke:var(--line)"/>'
    def clip(s, k): return f'<clipPath id="c413{k}"><rect x="{f(s.px)}" y="{f(s.py)}" width="{f(s.w)}" height="{f(s.w)}" rx="4"/></clipPath>'
    def rect(s, x0, y0, x1, y1, col, op=.22):
        return f'<g class="{col}"><rect class="pd" x="{f(s.X(x0))}" y="{f(s.Y(y1))}" width="{f((x1 - x0) * s.w)}" height="{f((y1 - y0) * s.w)}" style="opacity:{op}"/></g>'
SOLID = 'fill:none;stroke:var(--ink);stroke-width:2.2'

# ---------------------------------------------------------------- opinion: five assumptions
rng = np.random.default_rng(413)
PW, GAP, X0, Y0 = 136, 22, 14, 12
g = ['<svg class="fig big xl c4-h16" viewBox="0 0 800 262" role="img" aria-label="Five small panels, each with two classes of points and the kind of boundary one model assumes. Logistic regression: one straight line. k-nearest neighbors: a query point takes the vote of the five points inside a circle around it. Trees and forests: boxes with sides parallel to the axes. Support vector machine with a radial basis function kernel: a smooth closed curve with a wide empty margin on both sides, and three ringed support vectors on the margin. Naive Bayes: each class is an ellipse aligned with the axes, the product of one bell curve per feature.">']
S = [Sq(X0 + i * (PW + GAP) + 7, Y0, PW) for i in range(5)]
g.append('<defs>' + ''.join(s.clip(i) for i, s in enumerate(S)) + '</defs>')
def pts(n, rule, keep=lambda p: True):
    P = []
    while len(P) < n:
        p = rng.uniform(0.05, 0.95, 2)
        if keep(p): P.append(p)
    return [(p, int(rule(p))) for p in P]
# 1 logistic regression: a straight line
s = S[0]; g.append(s.frame()); g.append('<g clip-path="url(#c4130)">')
lr = lambda p: p[0] + p[1] > 1.0
g.append(f'<g class="{CB}"><path class="pd" d="M{f(s.X(1))},{f(s.Y(0))}L{f(s.X(1))},{f(s.Y(1))}L{f(s.X(0))},{f(s.Y(1))}z" style="opacity:.2"/></g>')
g.append(f'<g class="{CA}"><path class="pd" d="M{f(s.X(0))},{f(s.Y(0))}L{f(s.X(1))},{f(s.Y(0))}L{f(s.X(0))},{f(s.Y(1))}z" style="opacity:.2"/></g>')
g.append(f'<path d="M{f(s.X(0))},{f(s.Y(1))}L{f(s.X(1))},{f(s.Y(0))}" style="{SOLID}"/></g>')
for p, c in pts(24, lr, lambda p: abs(p[0] + p[1] - 1) / math.sqrt(2) > 0.07): g.append(mark(s.X(p[0]), s.Y(p[1]), c))
# 2 k-NN: a query point and its five neighbors
s = S[1]; g.append(s.frame())
kr = lambda p: p[1] > 0.5 + 0.2 * math.sin(2 * math.pi * 1.2 * p[0])
P2 = pts(30, kr, lambda p: abs(p[1] - 0.5 - 0.2 * math.sin(2 * math.pi * 1.2 * p[0])) > 0.05)
def _nn(q): return sorted(((np.hypot(*(p - q)), p, c) for p, c in P2), key=lambda t: t[0])
cand = [np.array([a, b]) for a in np.arange(.3, .71, .02) for b in np.arange(.3, .71, .02)]
cand = [c_ for c_ in cand if sum(t[2] for t in _nn(c_)[:5]) in (2, 3) and _nn(c_)[0][0] > .05]
q = min(cand, key=lambda c_: np.hypot(*(c_ - .5))); d = _nn(q)          # a query near the middle with a 3-to-2 vote
R = (d[4][0] + d[5][0]) / 2; votes = [t[2] for t in d[:5]]
g.append(f'<circle cx="{f(s.X(q[0]))}" cy="{f(s.Y(q[1]))}" r="{f(R * s.w)}" style="fill:var(--sunk);stroke:var(--ink-2);stroke-width:1.4;stroke-dasharray:5 4"/>')
for t in d[:5]: g.append(f'<line x1="{f(s.X(q[0]))}" y1="{f(s.Y(q[1]))}" x2="{f(s.X(t[1][0]))}" y2="{f(s.Y(t[1][1]))}" style="stroke:var(--ink-2);stroke-width:1"/>')
for p, c in P2: g.append(mark(s.X(p[0]), s.Y(p[1]), c))
g.append(cross(s.X(q[0]), s.Y(q[1])))
nb_ = sum(votes); win = int(nb_ >= 3)
g.append(T(s.X(0.04), s.Y(0.04), f'vote {max(nb_, 5 - nb_)} to {min(nb_, 5 - nb_)}', 'sm', None, 11.5, HALO))
nums['knn_votes'] = votes
# 3 trees: axis-parallel boxes
s = S[2]; g.append(s.frame()); g.append('<g clip-path="url(#c4132)">')
tr_ = lambda p: (p[0] > 0.55 and p[1] < 0.62) or (p[0] < 0.3 and p[1] < 0.34)
for (a, b, c_, e), col in [((0, 0, .3, .34), CB), ((.3, 0, .55, .62), CA), ((0, .34, .3, .62), CA), ((.55, 0, 1, .62), CB), ((0, .62, 1, 1), CA)]:
    g.append(s.rect(a, b, c_, e, col))
for seg in [((0, .62), (1, .62)), ((.55, 0), (.55, .62)), ((.3, 0), (.3, .62)), ((0, .34), (.3, .34))]:
    g.append(f'<path d="M{f(s.X(seg[0][0]))},{f(s.Y(seg[0][1]))}L{f(s.X(seg[1][0]))},{f(s.Y(seg[1][1]))}" style="{SOLID}"/>')
g.append('</g>')
near = lambda p: min(abs(p[1] - .62), abs(p[0] - .55) if p[1] < .62 else 1, abs(p[0] - .3) if p[1] < .62 else 1, abs(p[1] - .34) if p[0] < .3 else 1) > 0.045
for p, c in pts(28, tr_, near): g.append(mark(s.X(p[0]), s.Y(p[1]), c))
# 4 SVM with RBF kernel: smooth closed boundary, wide margin, support vectors
s = S[3]; g.append(s.frame()); g.append('<g clip-path="url(#c4133)">')
r0, mg = 0.27, 0.085
g.append(f'<g class="{CA}"><rect class="pd" x="{f(s.px)}" y="{f(s.py)}" width="{PW}" height="{PW}" style="opacity:.2"/></g>')
g.append(f'<circle cx="{f(s.X(.5))}" cy="{f(s.Y(.5))}" r="{f(r0 * s.w)}" style="fill:var(--surface)"/>')
g.append(f'<g class="{CB}"><circle class="pd" cx="{f(s.X(.5))}" cy="{f(s.Y(.5))}" r="{f(r0 * s.w)}" style="opacity:.2"/></g>')
for rr in (r0 - mg, r0 + mg): g.append(f'<circle cx="{f(s.X(.5))}" cy="{f(s.Y(.5))}" r="{f(rr * s.w)}" style="fill:none;stroke:var(--ink-2);stroke-width:1.3;stroke-dasharray:5 4"/>')
g.append(f'<circle cx="{f(s.X(.5))}" cy="{f(s.Y(.5))}" r="{f(r0 * s.w)}" style="{SOLID}"/></g>')
rad = lambda p: math.hypot(p[0] - .5, p[1] - .5)
for p, c in pts(24, lambda p: rad(p) < r0, lambda p: abs(rad(p) - r0) > mg + 0.03): g.append(mark(s.X(p[0]), s.Y(p[1]), c))
for ang, rr, c in [(0.6, r0 - mg, 1), (2.9, r0 + mg, 0), (4.4, r0 + mg, 0)]:
    x, y = .5 + rr * math.cos(ang), .5 + rr * math.sin(ang)
    g.append(f'<circle cx="{f(s.X(x))}" cy="{f(s.Y(y))}" r="8.5" style="fill:none;stroke:var(--ink);stroke-width:1.5"/>' + mark(s.X(x), s.Y(y), c))
# 5 naive Bayes: axis-aligned ellipses, one bell curve per feature
s = S[4]; g.append(s.frame()); g.append('<g clip-path="url(#c4134)">')
NBc = [((.33, .64), (.13, .075)), ((.67, .34), (.075, .13))]
for c, ((mx, my), (sx, sy)) in enumerate(NBc):
    col = [CA, CB][c]
    for k, op in ((2, .14), (1, .26)):
        g.append(f'<g class="{col}"><ellipse class="pd" cx="{f(s.X(mx))}" cy="{f(s.Y(my))}" rx="{f(k * sx * s.w)}" ry="{f(k * sy * s.w)}" style="opacity:{op}"/>'
                 f'<ellipse class="ps" cx="{f(s.X(mx))}" cy="{f(s.Y(my))}" rx="{f(k * sx * s.w)}" ry="{f(k * sy * s.w)}" style="fill:none;stroke-width:1.2"/></g>')
    us = np.linspace(0, 1, 80); hx = np.exp(-(us - mx) ** 2 / (2 * sx * sx)); hy = np.exp(-(us - my) ** 2 / (2 * sy * sy))
    g.append(f'<g class="{col}"><path class="ps" d="{path([(s.X(u), s.Y(0) - 16 * h) for u, h in zip(us, hx)])}" style="fill:none;stroke-width:1.8"/>'
             f'<path class="ps" d="{path([(s.X(0) + 16 * h, s.Y(u)) for u, h in zip(us, hy)])}" style="fill:none;stroke-width:1.8"/></g>')
g.append('</g>')
for c, ((mx, my), (sx, sy)) in enumerate(NBc):
    k = 0
    while k < 9:
        x, y = rng.normal(mx, sx * .9), rng.normal(my, sy * .9)
        if .06 < x < .94 and .06 < y < .94: g.append(mark(s.X(x), s.Y(y), c)); k += 1
LAB = [('Logistic regression', 'one straight line', 'splits the classes'), ('k-NN', 'close points', 'share a label'),
       ('Trees, forests', 'classes live in', 'axis-parallel boxes'), ('SVM, RBF kernel', 'a smooth boundary', 'with the widest margin'),
       ('Naive Bayes', 'features independent', 'within each class')]
COLS = ['p-blue', 'p-teal', 'p-green', 'p-purple', 'p-orange']
for s, (a, b, c), col in zip(S, LAB, COLS):
    cx = s.px + PW / 2
    g.append(f'<g class="{col}">{T(cx, Y0 + PW + 26, a, "pt h", "middle", 15.5)}</g>')
    g.append(T(cx, Y0 + PW + 47, b, 'sm', 'middle', 13) + T(cx, Y0 + PW + 64, c, 'sm', 'middle', 13))
g.append('</svg>'); out['opinion'] = ''.join(g)

# ---------------------------------------------------------------- heat: the gallery scoreboard
MOD = ['Logistic', 'k-NN', 'Tree', 'Forest', 'SVM', 'Naive Bayes']
DS = ['Linear', 'Moons', 'Circles', 'XOR']
ACC = [[96.0, 95.2, 91.8, 94.8, 94.7, 95.5], [85.7, 96.8, 95.5, 95.7, 96.8, 86.7],
       [50.8, 98.7, 96.3, 98.3, 97.7, 95.7], [50.7, 97.8, 97.8, 97.7, 98.3, 54.7]]
LX, TY, CW, CH = 112, 46, 84, 44
g = [f'<svg class="fig big c4-h15" viewBox="0 0 {LX + 6 * CW + 14} {TY + 4 * CH + 30}" role="img" aria-label="A table of held-out accuracy, six models across, four datasets down, each cell shaded by its accuracy. Linear data: logistic regression is best at 96.0 percent. Moons: k-NN and the SVM tie at 96.8. Circles: k-NN is best at 98.7, logistic regression is at 50.8. XOR: the SVM is best at 98.3, logistic regression 50.7 and naive Bayes 54.7. No model is best in every row.">']
for j, m in enumerate(MOD): g.append(T(LX + j * CW + CW / 2, TY - 14, m, 'h', 'middle', 14))
for i, (dn, row) in enumerate(zip(DS, ACC)):
    y = TY + i * CH; best = max(row)
    g.append(T(LX - 12, y + CH / 2 + 5, dn, 'h', 'end', 14.5))
    for j, a in enumerate(row):
        x = LX + j * CW
        if a < 70: cell = f'<g class="p-rose"><rect class="pd" x="{f(x + 2)}" y="{f(y + 2)}" width="{CW - 4}" height="{CH - 4}" rx="5" style="opacity:.55"/></g>'
        else: cell = f'<g class="p-teal"><rect class="pd" x="{f(x + 2)}" y="{f(y + 2)}" width="{CW - 4}" height="{CH - 4}" rx="5" style="opacity:{f(0.12 + 0.75 * (a - 85) / 14)}"/></g>'
        g.append(cell)
        if a == best: g.append(f'<g class="p-gold"><rect class="ps" x="{f(x + 2)}" y="{f(y + 2)}" width="{CW - 4}" height="{CH - 4}" rx="5" style="fill:none;stroke-width:3.4"/></g>')
        g.append(T(x + CW / 2, y + CH / 2 + 5, f'{a:.1f}', 'h' if a == best else '', 'middle', 15, HALO))
g.append(f'<g class="p-gold"><rect class="ps" x="{LX}" y="{TY + 4 * CH + 10}" width="22" height="14" rx="3" style="fill:none;stroke-width:3"/></g>'
         + T(LX + 30, TY + 4 * CH + 22, 'best in its row', 'sm', None, 13)
         + f'<g class="p-rose"><rect class="pd" x="{LX + 160}" y="{TY + 4 * CH + 10}" width="22" height="14" rx="3" style="opacity:.55"/></g>'
         + T(LX + 190, TY + 4 * CH + 22, 'near a coin flip (50%)', 'sm', None, 13)
         + T(LX + 6 * CW, TY + 4 * CH + 22, 'held-out accuracy, %', 'sm', 'end', 13))
g.append('</svg>'); out['heat'] = ''.join(g)
nums['heat_best'] = {d: [MOD[j] for j, a in enumerate(r) if a == max(r)] for d, r in zip(DS, ACC)}

# ---------------------------------------------------------------- nfl: no free lunch, schematic
W, H, px, py, pw, ph = 660, 236, 40, 14, 500, 168
g = [f'<svg class="fig big c4-h13" viewBox="0 0 {W} {H - 14}" role="img" aria-label="A schematic. The horizontal axis runs over all possible problems, the vertical axis is accuracy on new data. Two curves, model A and model B, take turns being higher. A dashed line marks their averages, which are equal. A shaded band marks the problems we actually meet, where model A is higher.">']
us = np.linspace(0, 1, 240)
A_ = 0.5 + 0.22 * np.sin(2 * np.pi * 2 * us + 0.4) + 0.05 * np.sin(2 * np.pi * 7 * us)
B_ = 1.0 - A_
YY = lambda v: py + ph - v * ph; XX = lambda u: px + u * pw
band = (0.02, 0.2)
g.append(f'<g class="p-gold"><rect class="pd" x="{f(XX(band[0]))}" y="{py}" width="{f((band[1] - band[0]) * pw)}" height="{ph}" style="opacity:.18"/></g>')
g.append(f'<g class="p-gold">{T(XX((band[0] + band[1]) / 2), py + 18, "problems", "pt h", "middle", 13.5)}{T(XX((band[0] + band[1]) / 2), py + 34, "we meet", "pt h", "middle", 13.5)}</g>')
g.append(f'<line class="axis" x1="{px}" y1="{py + ph}" x2="{px + pw}" y2="{py + ph}"/><line class="axis" x1="{px}" y1="{py}" x2="{px}" y2="{py + ph}"/>')
g.append(f'<path d="M{px},{f(YY(.5))}H{px + pw}" style="stroke:var(--ink-2);stroke-width:1.6;stroke-dasharray:6 5"/>')
g.append(f'<g class="p-blue"><path class="ps" d="{path([(XX(u), YY(v)) for u, v in zip(us, A_)])}" style="fill:none;stroke-width:2.8"/></g>')
g.append(f'<g class="p-rose"><path class="ps" d="{path([(XX(u), YY(v)) for u, v in zip(us, B_)])}" style="fill:none;stroke-width:2.8;stroke-dasharray:9 5"/></g>')
g.append(f'<g class="p-blue">{T(XX(.4), YY(.79), "model A", "pt h", "middle", 14.5, HALO)}</g><g class="p-rose">{T(XX(.66), YY(.84), "model B", "pt h", "middle", 14.5, HALO)}</g>')
g.append(T(px + pw + 10, YY(.5) - 4, 'averages', 'sm', None, 13) + T(px + pw + 10, YY(.5) + 13, 'are equal', 'sm', None, 13))
g.append(T(px + pw / 2, H - 22, 'all possible problems →', 'sm', 'middle', 13.5))
g.append(f'<text class="sm" transform="translate(22 {py + ph / 2}) rotate(-90)" text-anchor="middle" style="font-size:13px">accuracy on new data</text>')
g.append('</svg>'); out['nfl'] = ''.join(g)
nums['nfl_mean_gap'] = float(np.mean(A_) - np.mean(B_))

# ---------------------------------------------------------------- matrix1 and matrix2
MODELS = [('Linear, logistic', '4.1, 4.3', 'p-blue'), ('k-NN', '4.7', 'p-teal'), ('Decision tree', '4.8', 'p-green'),
          ('Random forest', '4.9', 'p-green'), ('Gradient boosting', '4.9', 'p-green'), ('SVM', '4.10', 'p-purple'), ('Naive Bayes', '4.11', 'p-orange')]
ASSUME = ['a weighted sum of the features', 'nearby points share a label', 'axis-parallel boxes', 'an average of many trees',
          'a sum of many small trees', 'widest margin; kernel sets shape', 'features independent per class']
def sym(x, y, v):
    if v == 2: return f'<g class="p-green"><circle class="pd" cx="{f(x)}" cy="{f(y)}" r="10"/><path d="M{f(x - 5)},{f(y)}l3.6,3.8 6.6,-7.4" style="fill:none;stroke:var(--surface);stroke-width:2.4;stroke-linecap:round;stroke-linejoin:round"/></g>'
    if v == 1: return f'<g class="p-gold"><circle class="ps" cx="{f(x)}" cy="{f(y)}" r="9.2" style="fill:var(--surface);stroke-width:2.2"/><path class="pd" d="M{f(x)},{f(y - 9.2)}A9.2,9.2 0 0 1 {f(x)},{f(y + 9.2)}z"/></g>'
    return f'<g class="p-rose"><circle class="ps" cx="{f(x)}" cy="{f(y)}" r="9.2" style="fill:var(--surface);stroke-width:2.2"/><path class="ps" d="M{f(x - 4.2)},{f(y - 4.2)}l8.4,8.4M{f(x + 4.2)},{f(y - 4.2)}l-8.4,8.4" style="stroke-width:2.2;stroke-linecap:round"/></g>'
RH, TOP = 36, 52
def rows_frame(Wd, cols):
    s = []
    for i, (m, sec, col) in enumerate(MODELS):
        y = TOP + i * RH
        if i % 2 == 0: s.append(f'<rect x="4" y="{y}" width="{Wd - 8}" height="{RH}" rx="4" style="fill:var(--sunk)"/>')
        s.append(f'<g class="{col}"><rect class="pd" x="10" y="{y + 9}" width="5" height="{RH - 18}" rx="2"/>{T(24, y + RH / 2 + 5, m, "pt h", None, 15)}</g>')
        s.append(T(200, y + RH / 2 + 5, sec, 'sm', 'end', 12))
    return s
# matrix1: scaling, readability, curved boundary
M1 = [(1, 2, 1), (0, 1, 2), (2, 1, 2), (2, 1, 2), (2, 1, 2), (0, 1, 2), (2, 2, 1)]
W1 = 760; C1 = [494, 590, 690]
g = [f'<svg class="fig big xl c4-h20" viewBox="0 0 {W1} {TOP + 7 * RH + 34}" role="img" aria-label="A table of symbols for seven models. Columns: core assumption, works without scaling, readable, curved boundary. A green check means yes, a half-filled gold circle means partly, a rose cross means no. Linear and logistic regression: scaling recommended, readable, curved only with added features. k-NN: needs scaling, readable by example, curved. Decision tree, random forest and gradient boosting: no scaling needed, readable in part, curved. SVM: needs scaling, readable in part, curved with a kernel. Naive Bayes: no scaling, readable, curved but without interactions.">']
g.append(T(214, TOP - 14, 'core assumption', 'h', None, 14))
for x, h1 in zip(C1, ['works without', 'readable', 'curved']): g.append(T(x, TOP - 30, h1, 'h', 'middle', 14))
for x, h2 in zip(C1, ['scaling', '', 'boundary']): g.append(T(x, TOP - 14, h2, 'h', 'middle', 14))
g += rows_frame(W1, C1)
for i, (a, v) in enumerate(zip(ASSUME, M1)):
    y = TOP + i * RH + RH / 2
    g.append(T(214, y + 5, a, '', None, 14))
    for x, vv in zip(C1, v): g.append(sym(x, y, vv))
ly = TOP + 7 * RH + 22
g.append(sym(206, ly - 5, 2) + T(222, ly, 'yes', 'sm', None, 13) + sym(276, ly - 5, 1) + T(292, ly, 'partly', 'sm', None, 13) + sym(360, ly - 5, 0) + T(376, ly, 'no', 'sm', None, 13))
g.append('</svg>'); out['matrix1'] = ''.join(g)
# matrix2: training cost, prediction cost, hyperparameters
TRC = [2, 0, 2, 3, 3, 4, 1]; PRC = [1, 4, 1, 3, 2, 3, 1]
HYP = ['regularization strength', 'k, distance measure', 'max depth, min leaf size', 'number of trees, features per split',
       'stages, learning rate, depth', 'C, kernel, γ', 'smoothing α']
def meter(x, y, lv, col):
    if lv == 0: return T(x + 26, y + 5, 'none', 'sm', 'middle', 13)
    return f'<g class="{col}">' + ''.join(f'<rect class="{"pd" if k < lv else "pf"}" x="{f(x + k * 13)}" y="{f(y + 6 - 4 - 3 * k)}" width="9" height="{f(8 + 3 * k)}" rx="1.5" style="{"" if k < lv else "opacity:.45"}"/>' for k in range(4)) + '</g>'
W2 = 760
g = [f'<svg class="fig big xl c4-h20" viewBox="0 0 {W2} {TOP + 7 * RH + 14}" role="img" aria-label="A table for seven models with a four-step meter for training cost and for prediction cost, and the main hyperparameters. k-NN costs nothing to train and the most to predict. Kernel SVMs cost the most to train. Linear models, trees and naive Bayes are cheap to query. Hyperparameters: regularization strength for linear models; k and the distance for k-NN; depth and leaf size for trees; number of trees and features per split for forests; stages, learning rate and depth for boosting; C, the kernel and gamma for the SVM; smoothing alpha for naive Bayes.">']
for x, h1 in zip([250, 352], ['training', 'prediction']): g.append(T(x, TOP - 30, h1, 'h', 'middle', 14))
for x in (250, 352): g.append(T(x, TOP - 14, 'cost', 'h', 'middle', 14))
g.append(T(432, TOP - 14, 'main hyperparameters', 'h', None, 14))
g += rows_frame(W2, [])
for i in range(7):
    y = TOP + i * RH + RH / 2
    g.append(meter(224, y - 4, TRC[i], 'p-purple') + meter(326, y - 4, PRC[i], 'p-orange'))
    g.append(T(432, y + 5, HYP[i], '', None, 14))
g.append('</svg>'); out['matrix2'] = ''.join(g)

# ---------------------------------------------------------------- recipe: choosing a first model
def rbox(x, y, w, h, col, lines, n=None, fs=15):
    s = f'<g class="{col}"><rect class="pf" x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="9" style="stroke-width:1.8"/>'
    tx = x + (34 if n else 12)
    if n: s += f'<circle class="pd" cx="{f(x + 17)}" cy="{f(y + h / 2)}" r="11"/>' + T(x + 17, y + h / 2 + 5, str(n), '', 'middle', 13.5, 'fill:var(--surface);font-weight:700')
    y0 = y + h / 2 - (len(lines) - 1) * 9 + 5
    for k, ln in enumerate(lines): s += T(tx, y0 + k * 18, ln, 'pt h' if k == 0 else 'sm', None, fs if k == 0 else 13.5)
    return s + '</g>'
g = ['<svg class="fig big xl c4-h20" viewBox="0 0 760 330" role="img" aria-label="A flowchart. Step 1: set a baseline, such as always predicting the majority class. Step 2: fit a simple model, logistic or linear regression. Step 3: ask what kind of data it is. A table of mixed features: a random forest, then gradient boosting. Small, clean, numeric data: an SVM or k-NN with scaled features. Text as word counts: naive Bayes or logistic regression. Images, audio or text at scale: neural networks, from Chapter 6 on. All branches lead to step 4: keep the simplest model whose validation score is within noise of the best.">']
g.append(rbox(4, 18, 214, 58, 'p-slate', ['Set a baseline', 'majority class, or the mean'], 1))
g.append(rbox(4, 112, 214, 58, 'p-blue', ['Fit a simple model', 'linear or logistic'], 2))
g.append(rbox(4, 206, 214, 58, 'p-gold', ['What kind of data?', 'pick the candidates'], 3))
g.append(garrow(111, 76, 111, 110) + garrow(111, 170, 111, 204))
BR = [('p-green', ['Table, mixed features', 'random forest, then boosting']), ('p-purple', ['Small, clean, numeric', 'SVM or k-NN, scaled']),
      ('p-orange', ['Text as word counts', 'naive Bayes or logistic']), ('p-rose', ['Images, audio, text at scale', 'neural networks (Ch. 6 on)'])]
for k, (col, ln) in enumerate(BR):
    y = 10 + k * 80
    g.append(garrow(218, 235, 270, y + 29, col, 1.6))
    g.append(rbox(272, y, 248, 58, col, ln, None, 14.5))
    g.append(garrow(520, y + 29, 570, 165, col, 1.6))
g.append(rbox(570, 106, 182, 118, 'p-teal', ['Keep the simplest', 'model whose', 'validation score is', 'within noise of', 'the best'], 4, 15))
g.append('</svg>'); out['recipe'] = ''.join(g)

# ---------------------------------------------------------------- fair: the three-way split as a pipeline
g = ['<svg class="fig big xl c4-h16" viewBox="0 0 760 262" role="img" aria-label="One dataset split into three parts: training 60 percent, validation 20 percent and test 20 percent, the test part locked. Under training: fit every candidate model, and the scaler, on these rows only. Under validation: score the candidates, tune them, choose one. Under test: score the chosen model once and report that number. Arrows run from training to validation to test; three candidate models go in, one comes out.">']
segs = [(0, .6, 'p-blue', 'training 60%'), (.6, .8, 'p-gold', 'validation 20%'), (.8, 1, 'p-rose', 'test 20%')]
BX, BW = 14, 732
for a, b, col, lab in segs:
    g.append(f'<g class="{col}"><rect class="pd" x="{f(BX + a * BW + 1.5)}" y="18" width="{f((b - a) * BW - 3)}" height="40" rx="7" style="opacity:.85"/></g>')
    g.append(T(BX + (a + b) / 2 * BW, 44, lab, 'h', 'middle', 15, 'fill:var(--surface)'))
lx, ly_ = BX + .9 * BW + 52, 38
g.append(f'<g style="fill:none;stroke:var(--surface);stroke-width:2"><rect x="{f(lx - 7)}" y="{ly_ - 3}" width="14" height="11" rx="2"/><path d="M{f(lx - 4)},{ly_ - 3}v-4a4,4 0 0 1 8,0v4"/></g>')
def step(x, w, col, title, l2, l3):
    return (f'<g class="{col}"><rect class="pf" x="{f(x)}" y="92" width="{f(w)}" height="96" rx="9" style="stroke-width:1.8"/>'
            + T(x + w / 2, 120, title, 'pt h', 'middle', 15.5) + T(x + w / 2, 145, l2, '', 'middle', 14) + T(x + w / 2, 166, l3, '', 'middle', 14) + '</g>')
g.append(step(BX + 40, 330, 'p-blue', 'Fit every candidate', 'models A, B, C, and the scaler,', 'on these rows only'))
g.append(step(BX + .6 * BW + 4, 138, 'p-gold', 'Choose one', 'score, tune,', 'pick the best'))
g.append(step(BX + .8 * BW + 4, 138, 'p-rose', 'Test once', 'score the choice,', 'report that number'))
g.append(garrow(BX + 372, 140, BX + .6 * BW + 2, 140, 'p-slate', 1.8) + garrow(BX + .6 * BW + 142, 140, BX + .8 * BW + 2, 140, 'p-slate', 1.8))
for k, (a, b, col, _) in enumerate(segs):
    xm = BX + (a + b) / 2 * BW if k else BX + 40 + 165
    g.append(f'<line x1="{f(xm)}" y1="60" x2="{f(xm)}" y2="90" style="stroke:var(--ink-2);stroke-width:1.4;stroke-dasharray:3 3"/>')
chips = [('A', 'p-teal'), ('B', 'p-purple'), ('C', 'p-orange')]
for k, (n, col) in enumerate(chips):
    x = BX + 140 + k * 46
    g.append(f'<g class="{col}"><rect class="pd" x="{x}" y="206" width="36" height="28" rx="6"/></g>' + T(x + 18, 225, n, 'h', 'middle', 15, 'fill:var(--surface)'))
g.append(garrow(BX + 284, 220, BX + .6 * BW + 40, 220, 'p-slate', 1.6))
g.append(f'<g class="p-purple"><rect class="pd" x="{f(BX + .6 * BW + 44)}" y="206" width="36" height="28" rx="6"/></g>' + T(BX + .6 * BW + 62, 225, 'B', 'h', 'middle', 15, 'fill:var(--surface)'))
g.append(garrow(BX + .6 * BW + 84, 220, BX + .8 * BW + 50, 220, 'p-slate', 1.6))
g.append(T(BX + .8 * BW + 56, 225, 'its test score', 'h', None, 14))
g.append(T(BX + 20, 225, 'three go in', 'sm', None, 13) + T(BX + .6 * BW + 110, 248, 'one comes out', 'sm', 'middle', 13))
g.append('</svg>'); out['fair'] = ''.join(g)

# ---------------------------------------------------------------- noise: is 91% better than 90%?
from math import comb, lgamma, log, exp
def pmf(n, p):
    k = np.arange(n + 1)
    lg = np.array([lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) for i in k])
    return np.exp(lg + k * log(p) + (n - k) * log(1 - p))
def p_ge(n, pa, pb):
    """P(measured accuracy of A >= that of B) for independent test sets of size n."""
    fa, fb = pmf(n, pa), pmf(n, pb); Fb = np.cumsum(fb)
    return float(np.sum(fa * Fb))
def p_gt(n, pa, pb):
    fa, fb = pmf(n, pa), pmf(n, pb); Fb = np.concatenate([[0], np.cumsum(fb)[:-1]])
    return float(np.sum(fa * Fb))
NS = [200, 2000]
for n in NS:
    nums[f'se{n}'] = math.sqrt(.9 * .1 / n)
    nums[f'pge{n}'] = p_ge(n, .90, .91); nums[f'pgt{n}'] = p_gt(n, .90, .91)
g = ['<svg class="fig big c4-h15" viewBox="0 0 700 250" role="img" aria-label="Two panels. Each shows the spread of measured validation accuracy for model A, truly 90 percent accurate, and model B, truly 91 percent, treating their mistakes as independent. With 200 validation examples the two spreads overlap almost completely, and A measures at least as high as B in about @@pge200@@ percent of draws. With 2,000 examples the spreads are narrower but still overlap, and A still ties or wins in about @@pge2000@@ percent.">']
for k, (n, lo, hi) in enumerate([(200, .82, .98), (2000, .875, .935)]):
    px, py, pw, ph = 22 + k * 348, 30, 320, 160
    g.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="4" style="fill:var(--surface);stroke:var(--line)"/>')
    g.append(T(px + pw / 2, py - 10, f'{n:,} validation examples', 'h', 'middle', 15))
    XX = lambda v: px + (v - lo) / (hi - lo) * pw
    fa, fb = pmf(n, .90), pmf(n, .91); dens = max(fa.max(), fb.max()) * 1.12
    for p_, col, dash in [(.90, 'p-blue', ''), (.91, 'p-rose', ';stroke-dasharray:7 4')]:
        fp = pmf(n, p_); ks = np.arange(n + 1) / n; m = (ks >= lo) & (ks <= hi)
        P_ = [(XX(a), py + ph - b / dens * ph) for a, b in zip(ks[m], fp[m])]
        g.append(f'<g class="{col}"><path class="pd" d="{path([(P_[0][0], py + ph)] + P_ + [(P_[-1][0], py + ph)])}z" style="opacity:.16"/><path class="ps" d="{path(P_)}" style="fill:none;stroke-width:2.4{dash}"/></g>')
        g.append(f'<g class="{col}"><line class="ps" x1="{f(XX(p_))}" y1="{py + 4}" x2="{f(XX(p_))}" y2="{py + ph}" style="stroke-width:1.2;stroke-dasharray:2 3"/></g>')
    ticks = [.85, .90, .95] if n == 200 else [.88, .90, .92]
    for t in ticks: g.append(T(XX(t), py + ph + 18, f'{t:.2f}', 'sm', 'middle', 12.5))
    g.append(T(px + pw / 2, py + ph + 38, 'measured accuracy', 'sm', 'middle', 13))
    g.append(T(px + 10, py + 22, f'SE ≈ {nums[f"se{n}"]:.3f}', 'sm', None, 13, HALO))
g.append(f'<g class="p-blue"><line class="ps" x1="200" y1="244" x2="226" y2="244" style="stroke-width:2.6"/>{T(232, 248, "A: truly 90%", "pt h", None, 13.5)}</g>'
         f'<g class="p-rose"><line class="ps" x1="380" y1="244" x2="406" y2="244" style="stroke-width:2.6;stroke-dasharray:7 4"/>{T(412, 248, "B: truly 91%", "pt h", None, 13.5)}</g>')
g.append('</svg>')
out['noise'] = ''.join(g).replace('@@pge200@@', f'{100 * nums["pge200"]:.0f}').replace('@@pge2000@@', f'{100 * nums["pge2000"]:.0f}')
out['viewBoxFixNoise'] = ''
# ---------------------------------------------------------------- winner: the best of ten on the test set
N, PT, M = 200, .85, 10
f1 = pmf(N, PT); F1 = np.cumsum(f1); FM = F1 ** M; fM = np.diff(np.concatenate([[0], FM]))
ks = np.arange(N + 1) / N
nums['w_mean1'] = float(np.sum(ks * f1)); nums['w_meanM'] = float(np.sum(ks * fM))
nums['w_p_over'] = float(1 - FM[int(round(PT * N))])            # P(best measured > 0.85)
nums['w_q90'] = float(1 - FM[int(round(.90 * N)) - 1])           # P(best measured >= 0.90)
g = ['<svg class="fig big c4-h15" viewBox="0 0 660 236" role="img" aria-label="Ten models that are all truly 85 percent accurate, with independent mistakes, are scored on a 200-example test set. The spread of one model\'s measured accuracy is centered on 0.85. The spread of the best of the ten is shifted right, centered near @@wm@@. Reporting the best of ten overstates the accuracy by about @@wd@@ percentage points.">']
px, py, pw, ph, lo, hi = 40, 16, 600, 164, .77, .93
XX = lambda v: px + (v - lo) / (hi - lo) * pw
dens = max(f1.max(), fM.max()) * 1.1
g.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="4" style="fill:var(--surface);stroke:var(--line)"/>')
for fp, col, dash in [(f1, 'p-slate', ';stroke-dasharray:7 4'), (fM, 'p-rose', '')]:
    m = (ks >= lo) & (ks <= hi); P_ = [(XX(a), py + ph - b / dens * ph) for a, b in zip(ks[m], fp[m])]
    g.append(f'<g class="{col}"><path class="pd" d="{path([(P_[0][0], py + ph)] + P_ + [(P_[-1][0], py + ph)])}z" style="opacity:.16"/><path class="ps" d="{path(P_)}" style="fill:none;stroke-width:2.6{dash}"/></g>')
g.append(f'<line x1="{f(XX(PT))}" y1="{py}" x2="{f(XX(PT))}" y2="{py + ph}" style="stroke:var(--ink);stroke-width:1.6;stroke-dasharray:3 3"/>')
g.append(T(XX(PT) - 6, py + 18, 'true accuracy 0.85', 'sm', 'end', 13, HALO))
g.append(f'<g class="p-rose"><line class="ps" x1="{f(XX(nums["w_meanM"]))}" y1="{py}" x2="{f(XX(nums["w_meanM"]))}" y2="{py + ph}" style="stroke-width:1.6"/>{T(px + pw - 10, py + 22, "best of ten", "pt h", "end", 14, HALO)}{T(px + pw - 10, py + 40, "average " + f"{nums["w_meanM"]:.3f}", "pt h", "end", 14, HALO)}</g>')
g.append(f'<g class="p-slate">{T(XX(.805), py + 70, "one model", "pt h", "middle", 13.5, HALO)}</g>')
for t in (.78, .80, .82, .84, .86, .88, .90, .92): g.append(T(XX(t), py + ph + 18, f'{t:.2f}', 'sm', 'middle', 12.5))
g.append(T(px + pw / 2, py + ph + 40, 'measured test accuracy (200 examples)', 'sm', 'middle', 13))
g.append('</svg>')
out['winner'] = ''.join(g).replace('@@wm@@', f'{nums["w_meanM"]:.3f}').replace('@@wd@@', f'{100 * (nums["w_meanM"] - PT):.1f}')
del out['viewBoxFixNoise']

# ---------------------------------------------------------------- ideas: six core ideas
def ibox(x, y, w, h, col, title, lines, sec):
    s = f'<g class="{col}"><rect class="pf" x="{x}" y="{y}" width="{w}" height="{h}" rx="10" style="stroke-width:1.8"/>' + T(x + 12, y + 24, title, 'pt h', None, 16)
    s += T(x + w - 10, y + 24, sec, 'pt', 'end', 12) + '</g>'
    for k, ln in enumerate(lines): s += T(x + 12, y + 46 + k * 18, ln, '', None, 13.5)
    return s
g = ['<svg class="fig big xl c4-h20" viewBox="0 0 760 360" role="img" aria-label="A map of supervised learning. In the center, supervised models. Around it six ideas, each with the models built on it. Weighted sums: linear and logistic regression, ridge and lasso, Bayesian linear regression. Distances: k-nearest neighbors. Splits: decision trees, random forests, gradient boosting such as XGBoost, LightGBM, CatBoost and AdaBoost. Kernels and margins: support vector machines, Gaussian processes. Probabilities: naive Bayes, linear and quadratic discriminant analysis, Bayesian logistic regression. Learned features: neural networks, multilayer perceptrons, convolutional and recurrent networks, transformers. Along the bottom: combine any of them by bagging, boosting or stacking.">']
BXS = [(8, 10, 'p-blue', 'Weighted sums', ['linear, logistic regression', 'ridge and lasso', 'Bayesian linear regression'], '4.1, 4.3, 4.6'),
       (262, 10, 'p-teal', 'Distances', ['k-NN', 'any method built on', '"the closest examples"'], '4.7'),
       (516, 10, 'p-green', 'Splits', ['trees, random forests', 'boosting: XGBoost, LightGBM,', 'CatBoost, AdaBoost'], '4.8, 4.9'),
       (8, 206, 'p-purple', 'Kernels, margins', ['SVM', 'Gaussian processes', 'kernel ridge regression'], '4.10'),
       (262, 206, 'p-orange', 'Probabilities', ['naive Bayes', 'LDA, QDA', 'Bayesian logistic regression'], '4.11'),
       (516, 206, 'p-rose', 'Learned features', ['neural networks: MLP,', 'CNN, RNN, transformers', 'learn the features too'], 'Ch. 6 on')]
for x, y, col, t_, ln, sec in BXS:
    cx, cy = x + 118, (y + 102 if y < 100 else y)
    g.append(f'<line x1="380" y1="167" x2="{cx}" y2="{cy}" style="stroke:var(--line);stroke-width:2"/>')
for x, y, col, t_, ln, sec in BXS: g.append(ibox(x, y, 236, 102, col, t_, ln, sec))
g.append(f'<g class="p-maroon"><ellipse class="pf" cx="380" cy="160" rx="96" ry="30" style="stroke-width:2"/>{T(380, 165, "supervised models", "pt h", "middle", 16)}</g>')
g.append(f'<rect x="8" y="320" width="744" height="34" rx="8" style="fill:var(--sunk);stroke:var(--line);stroke-dasharray:5 4"/>'
         + T(380, 342, 'Combine any of them: bagging, boosting, stacking', 'h', 'middle', 15))
g.append('</svg>'); out['ideas'] = ''.join(g)

# ---------------------------------------------------------------- chips: the five core ideas (slide 194 takeaway)
CHIPS = [('p-blue', 'linear models'), ('p-green', 'trees'), ('p-teal', 'distances'), ('p-purple', 'kernels'), ('p-rose', 'neural networks')]
LEAD = 'Most models build on a few core ideas:'
cw = [len(t) * 8.6 + 34 for _, t in CHIPS]; lw = len(LEAD) * 7.4 + 14
W_ = lw + sum(cw) + 10 * (len(CHIPS) - 1)
g = [f'<svg class="fig c4-h9" viewBox="0 0 {f(W_ + 8)} 44" role="img" aria-label="Most supervised models build on a few core ideas: linear models, trees, distances, kernels and neural networks.">']
g.append(T(4, 27, LEAD, 'h', None, 14))
x = 4 + lw
for (col, t_), w in zip(CHIPS, cw):
    g.append(f'<g class="{col}"><rect class="pf" x="{f(x)}" y="6" width="{f(w)}" height="30" rx="15" style="stroke-width:1.6"/>' + T(x + w / 2, 26, t_, 'pt h', 'middle', 15) + '</g>')
    x += w + 10
g.append('</svg>'); out['chips'] = ''.join(g)

r1 = lambda v: f'{100 * v:.0f}'
out.update(se200=f'{nums["se200"]:.3f}', se2000=f'{nums["se2000"]:.4f}', pge200=r1(nums['pge200']), pge2000=r1(nums['pge2000']),
           w_mean=f'{nums["w_meanM"]:.3f}', w_d=f'{100 * (nums["w_meanM"] - PT):.1f}', w_over=f'{100 * nums["w_p_over"]:.1f}', w_q90=r1(nums['w_q90']),
           w_mean1=f'{nums["w_mean1"]:.3f}')
json.dump(out, open('fig413.json', 'w'))
print(json.dumps(nums, indent=1, default=str))
