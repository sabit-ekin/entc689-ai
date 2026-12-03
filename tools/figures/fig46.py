"""Section 4.6 figures (Chapter 1 layout). The pictures come from the Deep Learning 2 deck, slides 138-149 and 151
(regularization), recreated with the section's own data: fits with and without a penalty (slide 139), error against
lambda and its bias-variance split (140, 149), the valley that L2 turns into a bowl (144), weight decay step by step
(151), the one-weight shrink rules of L1 and L2 (145, 146), the three penalty regions (138, 143, 147, 148) and choosing
lambda by cross-validation (149). Slides 150 and 152-154 (dropout, early stopping, augmentation) belong to 8.1.
Every number is computed here; the data are those of the section's Python cells (sin(2 pi x) + noise 0.3, rng seed 4,
n = 15, degree 9, folds from permutation seed 0).
    cd tools/figures && uv run --no-project --python 3.12 --with numpy==1.26.4 python fig46.py
Writes fig46.json and prints the numbers quoted in the section text."""
import json, math
import numpy as np
from svgkit import f, arrow, text, tex as M
out, nums = {}, {}
TR, VA, TE, FIT = 'p-teal', 'p-gold', 'p-rose', 'p-blue'     # training, validation, test, fitted model (as in 4.5)
L1C, L2C, ENC = 'p-purple', 'p-green', 'p-orange'           # lasso, ridge, elastic net
SUP = str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')
def p10(e): return '1' if e == 0 else ('10' if e == 1 else '10' + str(e).translate(SUP))

def path(pts, lo=None, hi=None, box=None):
    """SVG path through (x, y) pixel points, clipped to box = (x0, y0, x1, y1); lo/hi alone clip only in y."""
    if box is None and lo is not None: box = (-1e9, lo, 1e9, hi)
    if box is None: return ''.join(('L' if i else 'M') + f'{f(a)},{f(b)}' for i, (a, b) in enumerate(pts))
    X0, Y0, X1, Y1 = box; d, last = [], None
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):          # Liang-Barsky clipping of each segment
        dx, dy, t0, t1, ok = bx - ax, by - ay, 0.0, 1.0, True
        for p_, q_ in ((-dx, ax - X0), (dx, X1 - ax), (-dy, ay - Y0), (dy, Y1 - ay)):
            if p_ == 0:
                if q_ < 0: ok = False
            else:
                r = q_ / p_
                if p_ < 0: t0 = max(t0, r)
                else: t1 = min(t1, r)
        if not ok or t0 > t1: last = None; continue
        P0, P1 = (ax + t0 * dx, ay + t0 * dy), (ax + t1 * dx, ay + t1 * dy)
        if last is None or abs(last[0] - P0[0]) > 1e-6 or abs(last[1] - P0[1]) > 1e-6: d.append(f'M{f(P0[0])},{f(P0[1])}')
        d.append(f'L{f(P1[0])},{f(P1[1])}'); last = P1
    return ''.join(d)
def curve(pts, col, w=2.4, dash=None, lo=None, hi=None, op=1):
    ds = f';stroke-dasharray:{dash}' if dash else ''
    return f'<g class="{col}"><path class="ps" d="{path(pts, lo, hi)}" style="fill:none;stroke-width:{w}{ds};opacity:{op}"/></g>'
def dot(x, y, col, r=4, ring=False, op=1):
    st = 'stroke:var(--surface);stroke-width:1.4' if not ring else 'fill:none;stroke-width:2.2'
    return f'<g class="{col}"><circle class="{"ps" if ring else "pd"}" cx="{f(x)}" cy="{f(y)}" r="{r}" style="{st};opacity:{op}"/></g>'
def key(x, y, col, s, kind='line'):
    if kind == 'dot': m = dot(x + 8, y - 4, col, 4)
    elif kind == 'dash': m = f'<g class="{col}"><line class="ps" x1="{x}" y1="{y - 4}" x2="{x + 18}" y2="{y - 4}" style="stroke-width:2.2;stroke-dasharray:5 4"/></g>'
    else: m = f'<g class="{col}"><line class="ps" x1="{x}" y1="{y - 4}" x2="{x + 18}" y2="{y - 4}" style="stroke-width:2.6"/></g>'
    return m + text(x + 24, y, s, 'sm', 'start')
HALO = 'paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round'
def frame(x0, y0, w, h): return f'<rect x="{f(x0)}" y="{f(y0)}" width="{f(w)}" height="{f(h)}" rx="6" style="fill:none;stroke:var(--line)"/>'
def cross(x, y, s=5): return f'<path d="M{f(x - s)},{f(y - s)} L{f(x + s)},{f(y + s)} M{f(x + s)},{f(y - s)} L{f(x - s)},{f(y + s)}" style="stroke:var(--ink);stroke-width:2"/>'

# ---------------- the section's data (exactly as in the Python cells) ----------------
ftrue = lambda x: np.sin(2 * np.pi * x)
rng = np.random.default_rng(4); n = 15
x = (np.arange(n) + rng.uniform(size=n)) / n
y = ftrue(x) + 0.3 * rng.normal(size=n)
x_test = np.linspace(0, 1, 400); y_test = ftrue(x_test) + 0.3 * rng.normal(size=400)
def features(xs, d=9): return np.vander(2 * xs - 1, d + 1, increasing=True)[:, 1:]
def ridge(X, yy, lam):
    xm, ym = X.mean(0), yy.mean()
    w = np.linalg.solve((X - xm).T @ (X - xm) + lam * np.eye(X.shape[1]), (X - xm).T @ (yy - ym))
    return w, ym - xm @ w
X, Xt = features(x), features(x_test)
def errs(lam):
    w, b = ridge(X, y, lam)
    return float(np.mean((X @ w + b - y) ** 2)), float(np.mean((Xt @ w + b - y_test) ** 2)), float(np.linalg.norm(w))
E = {lam: errs(lam) for lam in [1e-8, 1e-5, 1e-3, 1e-1, 1, 10]}
assert round(E[1e-8][0], 3) == 0.034 and round(E[1e-8][1], 2) == 3.20 and round(E[1e-8][2]) == 97
assert round(E[0.1][0], 3) == 0.131 and round(E[0.1][1], 3) == 0.143 and abs(E[10][0] - 0.41) < 0.01 and abs(E[10][1] - 0.41) < 0.01
nums['errors'] = {f'{k:g}': [round(v, 4) for v in vals] for k, vals in E.items()}
folds = np.array_split(np.random.default_rng(0).permutation(n), 5)
LAMS = 10.0 ** np.arange(-8, 2)
FOLD = []
for lam in LAMS:
    e = []
    for i in range(5):
        tr = np.concatenate([folds[j] for j in range(5) if j != i]); w, b = ridge(X[tr], y[tr], lam)
        e.append(float(np.mean((X[folds[i]] @ w + b - y[folds[i]]) ** 2)))
    FOLD.append(e)
FOLD = np.array(FOLD); CV = FOLD.mean(1); TESTG = np.array([errs(l)[1] for l in LAMS])
pick = int(np.argmin(CV)); tbest = int(np.argmin(TESTG))
assert LAMS[pick] == 1 and round(TESTG[pick], 3) == 0.252 and LAMS[tbest] == 0.1
nums['cv'] = dict(lams=LAMS.tolist(), cv=np.round(CV, 4).tolist(), test=np.round(TESTG, 4).tolist(), pick=float(LAMS[pick]),
                  fold_min=round(float(FOLD.min()), 3), fold_max=round(float(FOLD.max()), 1))
GL = np.logspace(-8, 2, 161)
TRF = np.array([errs(l)[0] for l in GL]); TEF = np.array([errs(l)[1] for l in GL])
ib = int(np.argmin(TEF)); nums['fine'] = dict(best_lam=float(GL[ib]), best_test=round(float(TEF[ib]), 4))

# ---- A. without and with a penalty (Deep Learning 2, slide 139) ----
xs = np.linspace(0, 1, 241)
g = ['<svg class="fig big" viewBox="0 0 640 256" role="img" aria-label="The same degree-9 polynomial fitted to the same 15 points with three penalty strengths. Lambda 10 to the minus 8: the curve swings wildly between the points, training error 0.034, test error 3.20. Lambda 0.1: the curve follows the sine wave, training error 0.131, test error 0.143. Lambda 10: the curve is too flat, both errors about 0.41.">']
PAN = [(1e-8, '10⁻⁸', 'too flexible', TE), (0.1, '0.1', 'about right', 'p-green'), (10, '10', 'too stiff', 'p-orange')]
for k, (lam, ls, tag, tc) in enumerate(PAN):
    x0, y0, w0, h0 = 14 + 212 * k, 40, 192, 156
    X_ = lambda v: x0 + 8 + v * (w0 - 16); Y_ = lambda v: y0 + h0 / 2 - v * (h0 / 2 - 6) / 2.2
    wv, bv = ridge(X, y, lam); fx = features(xs) @ wv + bv
    tr_, te_, _ = errs(lam)
    s = ['<g class="f">' if k else '<g>', frame(x0, y0, w0, h0)]
    s.append(f'<line x1="{f(x0)}" y1="{f(Y_(0))}" x2="{f(x0 + w0)}" y2="{f(Y_(0))}" style="stroke:var(--line)"/>')
    s.append(text(x0 + 4, 22, f'λ = {ls}', 'h', 'start', ' style="font-size:15px"'))
    s.append(f'<g class="{tc}">' + text(x0 + w0 - 4, 22, tag, 'pt sm', 'end', ' style="font-weight:700"') + '</g>')
    s.append(curve([(X_(a), Y_(ftrue(a))) for a in xs], 'p-slate', 1.4, '5 4', op=0.8))
    s.append(curve([(X_(a), Y_(v)) for a, v in zip(xs, fx)], FIT, 2.6, lo=y0 + 2, hi=y0 + h0 - 2))
    s.extend(dot(X_(a), Y_(v), TR, 3.6) for a, v in zip(x, y))
    s.append(text(x0 + w0 / 2, y0 + h0 + 20, f'train {tr_:.3f} · test {te_:.3f}', 'sm', 'middle', ' style="font-family:var(--mono);font-weight:700"'))
    s.append('</g>'); g.append(''.join(s))
g.append(key(150, 248, TR, 'training points', 'dot') + key(286, 248, 'p-slate', 'true sin(2πx)', 'dash') + key(424, 248, FIT, 'degree-9 fit'))
g.append('</svg>'); out['fits'] = ''.join(g)

# ---- B. error against lambda, and its bias-variance split (slides 140, 149) ----
R = np.random.default_rng(11); NS = 500
xg = np.linspace(0, 1, 200); Fg = features(xg); BL = np.logspace(-8, 2, 41)
preds = np.zeros((len(BL), NS, len(xg))); TRN = np.zeros((len(BL), NS))
for s_ in range(NS):
    xx = (np.arange(n) + R.uniform(size=n)) / n; yy = ftrue(xx) + 0.3 * R.normal(size=n); XX = features(xx)
    for i, lam in enumerate(BL):
        wv, bv = ridge(XX, yy, lam); preds[i, s_] = Fg @ wv + bv; TRN[i, s_] = np.mean((XX @ wv + bv - yy) ** 2)
TRN = TRN.mean(1)
BIAS2 = ((preds.mean(1) - ftrue(xg)) ** 2).mean(1); VAR = preds.var(1).mean(1); TOT = BIAS2 + VAR + 0.09
ibv = int(np.argmin(TOT))
nums['biasvar'] = dict(best_lam=float(BL[ibv]), bias2=round(float(BIAS2[ibv]), 4), var=round(float(VAR[ibv]), 4), total=round(float(TOT[ibv]), 4),
                       var_small=round(float(VAR[0]), 1), bias2_small=round(float(BIAS2[0]), 4), bias2_large=round(float(BIAS2[-1]), 3), var_large=round(float(VAR[-1]), 4))
assert BIAS2[-1] > BIAS2[0] and VAR[-1] < VAR[0]
def lx(lam, a, b): return a + (math.log10(lam) + 8) / 10 * (b - a)
def ly(v, lo, hi, a, b): return b - (math.log10(max(v, 10 ** lo)) - lo) / (hi - lo) * (b - a)
g = ['<svg class="fig big" viewBox="0 0 640 296" role="img" aria-label="Left: training and test error of the degree-9 fit against lambda on log scales. With tiny lambda the training error is 0.034 and the test error 3.20; the test error is lowest near lambda 0.05; with large lambda both errors meet near 0.4. Right: over 500 training sets, the squared bias rises with lambda and the variance falls; their sum plus the noise is smallest near lambda 0.02.">']
LA, LB, YT, YB = 58, 300, 40, 214
lo, hi = math.log10(0.02), math.log10(6)
g.append(text(LA, 22, 'This training set', 'h', 'start', ' style="font-size:14px"'))
g.append(f'<line class="axis" x1="{LA}" y1="{YB}" x2="{LB}" y2="{YB}"/><line class="axis" x1="{LA}" y1="{YT}" x2="{LA}" y2="{YB}"/>')
for v in [0.03, 0.1, 0.3, 1, 3]:
    g.append(text(LA - 6, ly(v, lo, hi, YT, YB) + 4, f'{v:g}', 'sm', 'end'))
for e in [-8, -6, -4, -2, 0, 2]:
    g.append(text(lx(10 ** e, LA, LB), YB + 16, p10(e), 'sm', 'middle'))
g.append(text((LA + LB) / 2, YB + 34, 'penalty strength λ', 'sm', 'middle'))
g.append(text(LA - 44, YT - 8, 'MSE', 'sm', 'start', ' style="font-weight:700"'))
yn = ly(0.09, lo, hi, YT, YB)
g.append(f'<g class="p-slate"><line class="ps" x1="{LA}" y1="{f(yn)}" x2="{LB}" y2="{f(yn)}" style="stroke-dasharray:3 4;stroke-width:1.2;opacity:.8"/></g>')
g.append(text(LB - 2, yn + 14, 'noise σ² = 0.09', 'sm', 'end'))
g.append(curve([(lx(l, LA, LB), ly(v, lo, hi, YT, YB)) for l, v in zip(GL, TRF)], TR, 2.4))
g.append(curve([(lx(l, LA, LB), ly(v, lo, hi, YT, YB)) for l, v in zip(GL, TEF)], TE, 2.6))
g.append(f'<g class="{TR}">' + text(LA + 6, ly(TRF[0], lo, hi, YT, YB) + 16, 'training', 'pt sm', 'start', ' style="font-weight:700"') + '</g>')
g.append(f'<g class="{TE}">' + text(LA + 6, ly(TEF[0], lo, hi, YT, YB) - 8, 'test', 'pt sm', 'start', ' style="font-weight:700"') + '</g>')
bx, by_ = lx(GL[ib], LA, LB), ly(TEF[ib], lo, hi, YT, YB)
ty_ = ly(0.75, lo, hi, YT, YB)
g.append(f'<g class="{TE}"><line class="ps" x1="{f(bx)}" y1="{f(by_ - 6)}" x2="{f(bx + 14)}" y2="{f(ty_ + 4)}" style="stroke-width:1.2"/></g>')
g.append(dot(bx, by_, TE, 5) + f'<g class="{TE}">' + text(bx + 16, ty_, f'lowest test, λ ≈ {GL[ib]:.2f}', 'pt sm', 'start', ' style="font-weight:700;' + HALO + '"') + '</g>')
g.append(text(LA + 8, ly(0.35, lo, hi, YT, YB), '← too flexible', 'sm', 'start', ' style="font-style:italic"') + text(LB - 4, YT + 12, 'too stiff →', 'sm', 'end', ' style="font-style:italic"'))
RA, RB = 380, 624
lo2, hi2 = -3, math.log10(300)
s = ['<g class="f">', text(RA - 10, 22, 'Averaged over 500 training sets', 'h', 'start', ' style="font-size:14px"')]
s.append(f'<line class="axis" x1="{RA}" y1="{YB}" x2="{RB}" y2="{YB}"/><line class="axis" x1="{RA}" y1="{YT}" x2="{RA}" y2="{YB}"/>')
for v in [0.001, 0.01, 0.1, 1, 10, 100]:
    s.append(text(RA - 6, ly(v, lo2, hi2, YT, YB) + 4, f'{v:g}', 'sm', 'end'))
for e in [-8, -6, -4, -2, 0, 2]:
    s.append(text(lx(10 ** e, RA, RB), YB + 16, p10(e), 'sm', 'middle'))
s.append(text((RA + RB) / 2, YB + 34, 'penalty strength λ', 'sm', 'middle'))
s.append(curve([(lx(l, RA, RB), ly(v, lo2, hi2, YT, YB)) for l, v in zip(BL, BIAS2)], 'p-purple', 2.6))
s.append(curve([(lx(l, RA, RB), ly(v, lo2, hi2, YT, YB)) for l, v in zip(BL, VAR)], 'p-orange', 2.6))
s.append(curve([(lx(l, RA, RB), ly(v, lo2, hi2, YT, YB)) for l, v in zip(BL, TOT)], TE, 2, '6 4'))
s.append(dot(lx(BL[ibv], RA, RB), ly(TOT[ibv], lo2, hi2, YT, YB), TE, 4.5))
s.append(f'<g class="p-purple">' + text(RB, ly(BIAS2[-1], lo2, hi2, YT, YB) - 8, 'bias²', 'pt sm', 'end', ' style="font-weight:700"') + '</g>')
s.append(f'<g class="p-orange">' + text(RA + 6, ly(0.06, lo2, hi2, YT, YB), 'variance', 'pt sm', 'start', ' style="font-weight:700"') + '</g>')
s.append(f'<g class="{TE}">' + text(lx(BL[ibv], RA, RB), ly(TOT[ibv], lo2, hi2, YT, YB) - 12, 'bias² + variance + σ²', 'pt sm', 'middle', ' style="font-weight:700"') + '</g>')
s.append('</g>'); g.append(''.join(s))
g.append('<g class="f">' + text(320, 286, 'Raising λ trades variance for bias. The best λ balances the two.', 'sm', 'middle', ' style="font-weight:700"') + '</g>')
g.append('</svg>'); out['tradeoff'] = ''.join(g)

# ---- B2. the same trade-off as the familiar U (slides 140, 149): model complexity grows as lambda falls ----
# averages over the 500 training sets above; expected test error = bias^2 + variance + sigma^2
assert TRN[0] < TRN[-1] and TOT[0] > TOT[ibv] < TOT[-1]
nums['ucurve'] = dict(train_flex=round(float(TRN[0]), 3), train_stiff=round(float(TRN[-1]), 3), test_flex=round(float(TOT[0]), 3),
                      test_stiff=round(float(TOT[-1]), 3), best_lam=float(BL[ibv]), best=round(float(TOT[ibv]), 3))
UX0, UX1, UY0, UY1, UTOP = 70, 560, 44, 214, 0.9
ux = lambda lam: UX0 + (2 - math.log10(lam)) / 10 * (UX1 - UX0); uy = lambda v: UY1 - v / UTOP * (UY1 - UY0)
g = ['<svg class="fig big" viewBox="0 0 640 290" role="img" aria-label="Average training and test error of the degree-9 fit over 500 training sets, against model complexity: lambda falls from 100 on the left to 10 to the minus 8 on the right. Training error falls steadily, from ' + f'{TRN[-1]:.2f} to {TRN[0]:.2f}' + '. Test error falls to its lowest value, ' + f'{TOT[ibv]:.2f}' + ', and rises again to ' + f'{TOT[0]:.2f}' + ': underfitting on the left, overfitting on the right. The second view splits the test error into squared bias, which falls with complexity, variance, which rises, and the noise 0.09.">']
g.append(f'<line class="axis" x1="{UX0}" y1="{UY1}" x2="{UX1 + 14}" y2="{UY1}"/><line class="axis" x1="{UX0}" y1="{UY0 - 14}" x2="{UX0}" y2="{UY1}"/>')
g.append(f'<path d="M{UX1 + 14},{UY1 - 5} L{UX1 + 22},{UY1} L{UX1 + 14},{UY1 + 5}z" style="fill:var(--gray)"/><path d="M{UX0 - 5},{UY0 - 14} L{UX0},{UY0 - 22} L{UX0 + 5},{UY0 - 14}z" style="fill:var(--gray)"/>')
for v in [0, 0.3, 0.6, 0.9]:
    g.append(text(UX0 - 8, uy(v) + 4, f'{v:g}', 'sm', 'end'))
g.append(text(UX0 - 10, UY0 - 26, 'error (MSE)', 'sm', 'start', ' style="font-weight:700"'))
g.append(text((UX0 + UX1) / 2, UY1 + 22, 'model complexity →', 'h', 'middle', ' style="font-size:14px"'))
g.append(text(UX0, UY1 + 40, 'λ = 100 (stiff)', 'sm', 'start') + text(UX1, UY1 + 40, 'λ = 10⁻⁸ (flexible)', 'sm', 'end'))
bxu = ux(BL[ibv])
g.append(f'<line x1="{f(bxu)}" y1="{UY0 - 10}" x2="{f(bxu)}" y2="{UY1}" style="stroke:var(--maroon-ink);stroke-width:1.4;stroke-dasharray:4 4"/>')
g.append(text(bxu - 10, UY0 - 4, '← underfitting', 'sm', 'end', ' style="font-weight:700"') + text(bxu + 10, UY0 - 4, 'overfitting →', 'sm', 'start', ' style="font-weight:700"'))
g.append(curve([(ux(l), uy(v)) for l, v in zip(BL, TRN)], TR, 3))
g.append(curve([(ux(l), uy(v)) for l, v in zip(BL, TOT)], TE, 3.2))
g.append(dot(bxu, uy(TOT[ibv]), TE, 5.5))
g.append(f'<g class="{TE}">' + text(bxu + 8, uy(0.27), f'best fit: {TOT[ibv]:.2f}', 'pt sm', 'start', ' style="font-weight:700;' + HALO + '"') + '</g>')
g.append(f'<g class="{TE}">' + text(UX1 + 4, uy(TOT[0]) + 4, 'test', 'pt h', 'start', ' style="font-size:14px"') + '</g>')
g.append(f'<g class="{TR}">' + text(UX1 + 4, uy(TRN[0]) - 8, 'training', 'pt h', 'start', ' style="font-size:14px"') + '</g>')
s = ['<g class="f">']
s.append(curve([(ux(l), uy(v)) for l, v in zip(BL, BIAS2)], 'p-purple', 1.8, '6 4'))
s.append(curve([(ux(l), uy(v)) for l, v in zip(BL, VAR)], 'p-orange', 1.8, '6 4'))
s.append(f'<g class="p-slate"><line class="ps" x1="{UX0}" y1="{f(uy(0.09))}" x2="{f(ux(1e-6))}" y2="{f(uy(0.09))}" style="stroke-width:1.4;stroke-dasharray:2 4"/></g>')
s.append(f'<text x="320" y="284" text-anchor="middle" style="font:700 15px var(--ui)"><tspan class="p-rose" style="fill:var(--pc)">test error</tspan><tspan style="fill:var(--ink)"> = </tspan>'
         f'<tspan class="p-purple" style="fill:var(--pc)">bias²</tspan><tspan style="fill:var(--ink)"> + </tspan><tspan class="p-orange" style="fill:var(--pc)">variance</tspan>'
         f'<tspan style="fill:var(--ink)"> + </tspan><tspan class="p-slate" style="fill:var(--pc)">σ²</tspan></text>')
s.append('</g>'); g.append(''.join(s))
g.append('</svg>'); out['ucurve'] = ''.join(g)

# ---- C. the valley that L2 turns into a bowl (slide 144) ----
R = np.random.default_rng(1); nv = 30
x1 = R.normal(size=nv); yv = 2 * x1 + 0.3 * R.normal(size=nv)
Sxx, Sxy = float(np.mean(x1 ** 2)), float(np.mean(x1 * yv)); shat = Sxy / Sxx          # x2 is an exact copy of x1
LAMV = 0.4
Av = Sxx * np.ones((2, 2)) + LAMV * np.eye(2); wv = np.linalg.solve(Av, Sxy * np.ones(2))
assert abs(np.linalg.det(Sxx * np.ones((2, 2)))) < 1e-12 and abs(wv[0] - wv[1]) < 1e-12
Syy = float(np.mean(yv ** 2))
nums['valley'] = dict(shat=round(shat, 3), lam=LAMV, w=round(float(wv[0]), 3), sxx=Sxx, sxy=Sxy, syy=Syy)
out['v_sxx'], out['v_sxy'], out['v_syy'] = f'{Sxx:.6f}', f'{Sxy:.6f}', f'{Syy:.6f}'
VW = (-1, 3)
g = ['<svg class="fig big" viewBox="0 0 640 290" role="img" aria-label="Two copies of the same feature, so only the sum of the two weights matters. Left, without a penalty: the loss contours are parallel lines and every point on the line w1 + w2 = ' + f'{shat:.2f}' + ' is a minimum, a flat valley. Right, with an L2 penalty: the contours become ellipses with a single minimum at w1 = w2 = ' + f'{wv[0]:.2f}' + '.">']
for k in range(2):
    x0, y0, sz = 60 + 330 * k, 40, 210
    sc = sz / (VW[1] - VW[0]); Xp = lambda v: x0 + (v - VW[0]) * sc; Yp = lambda v: y0 + sz - (v - VW[0]) * sc
    s = ['<g class="f">' if k else '<g>', frame(x0, y0, sz, sz)]
    s.append(f'<line x1="{f(x0)}" y1="{f(Yp(0))}" x2="{f(x0 + sz)}" y2="{f(Yp(0))}" style="stroke:var(--ink-2);opacity:.6"/><line x1="{f(Xp(0))}" y1="{f(y0)}" x2="{f(Xp(0))}" y2="{f(y0 + sz)}" style="stroke:var(--ink-2);opacity:.6"/>')
    s.append(text(x0 + sz - 4, Yp(0) - 6, 'w₁', 'sm', 'end') + text(Xp(0) + 6, y0 + 14, 'w₂', 'sm', 'start'))
    if k == 0:
        s.append(text(x0, 24, 'No penalty: a flat valley', 'h', 'start', ' style="font-size:14px"'))
        for dl in [0.05, 0.2, 0.45, 0.8, 1.25]:
            d = math.sqrt(2 * dl / Sxx)
            for c in (shat - d, shat + d):
                pts = [(a, c - a) for a in np.linspace(VW[0], VW[1], 2)]
                s.append(f'<path d="{path([(Xp(a), Yp(b)) for a, b in [(a, c - a) for a in np.linspace(VW[0], VW[1], 81)]], box=(x0, y0, x0 + sz, y0 + sz))}" style="fill:none;stroke:var(--ink-2);stroke-width:1;opacity:.45"/>')
        s.append(curve([(Xp(a), Yp(shat - a)) for a in np.linspace(VW[0], VW[1], 81)], TE, 3.4, lo=y0, hi=y0 + sz))
        s.append(f'<g class="{TE}">' + text(Xp(-0.85), Yp(0.75), 'every point on', 'pt sm', 'start', ' style="font-weight:700;' + HALO + '"')
                 + text(Xp(-0.85), Yp(0.75) + 15, 'the line is a minimum', 'pt sm', 'start', ' style="font-weight:700;' + HALO + '"') + '</g>')
        s.append(M(x0 + sz / 2, y0 + sz + 26, '\\(X^{\\top}X\\) has no inverse', 'ink', 'middle', 13))
    else:
        s.append(text(x0, 24, f'With L2, λ = {LAMV}: a bowl', 'h', 'start', ' style="font-size:14px"'))
        ev, V = np.linalg.eigh(Av)
        for lv in [0.02, 0.08, 0.18, 0.32, 0.5, 0.72]:
            pts = []
            for th in np.linspace(0, 2 * math.pi, 145):
                d = V @ np.array([math.sqrt(2 * lv / ev[0]) * math.cos(th), math.sqrt(2 * lv / ev[1]) * math.sin(th)])
                pts.append((Xp(wv[0] + d[0]), Yp(wv[1] + d[1])))
            s.append(f'<path d="{path(pts, box=(x0, y0, x0 + sz, y0 + sz))}" style="fill:none;stroke:var(--ink-2);stroke-width:1;opacity:.5"/>')
        s.append(dot(Xp(wv[0]), Yp(wv[1]), FIT, 6))
        s.append(f'<g class="{FIT}">' + text(x0 + sz - 6, y0 + sz - 24, 'one minimum:', 'pt sm', 'end', ' style="font-weight:700;' + HALO + '"')
                 + text(x0 + sz - 6, y0 + sz - 9, f'w₁ = w₂ = {wv[0]:.2f}', 'pt sm', 'end', ' style="font-weight:700;' + HALO + '"') + '</g>')
        s.append(M(x0 + sz / 2, y0 + sz + 26, '\\(X^{\\top}X + \\lambda I\\) has an inverse', 'ink', 'middle', 13))
    s.append('</g>'); g.append(''.join(s))
g.append('</svg>'); out['valley'] = ''.join(g)

# ---- D. weight decay, step by step (slide 151) ----
R = np.random.default_rng(2); nd = 50
Z = R.normal(size=(nd, 2)); Z[:, 1] = 0.6 * Z[:, 0] + 0.8 * Z[:, 1]
yd = Z @ np.array([1.6, 0.9]) + 0.5 * R.normal(size=nd)
Hd = Z.T @ Z / nd; gd = Z.T @ yd / nd
wls = np.linalg.solve(Hd, gd); LAMD, ETA = 0.5, 0.25; wrd = np.linalg.solve(Hd + LAMD * np.eye(2), gd)
def run(lam, steps=300, w0=(-0.8, 2.4)):
    w = np.array(w0, float); P = [w.copy()]
    for _ in range(steps):
        w = (1 - ETA * lam) * w - ETA * (Hd @ w - gd); P.append(w.copy())
    return np.array(P)
P0, P1 = run(0), run(LAMD)
assert np.allclose(P0[-1], wls, atol=2e-3) and np.allclose(P1[-1], wrd, atol=2e-3)
nums['decay'] = dict(ls=np.round(wls, 2).tolist(), ridge=np.round(wrd, 2).tolist(), eta=ETA, lam=LAMD, factor=1 - ETA * LAMD)
DW = (-1.2, 2.8)
g = ['<svg class="fig big" viewBox="0 0 640 290" role="img" aria-label="Left: gradient descent in the plane of two weights, started at the same point. Without decay the path ends at the least-squares weights; with weight decay it ends at the ridge weights, closer to the origin. Right: one step of weight decay enlarged: first the weights are scaled toward zero by the factor 1 minus eta lambda, then the usual gradient step is taken.">']
x0, y0, sz = 40, 36, 220
sc = sz / (DW[1] - DW[0]); Xp = lambda v: x0 + (v - DW[0]) * sc; Yp = lambda v: y0 + sz - (v - DW[0]) * sc
g.append(text(x0, 22, 'Gradient descent on two weights', 'h', 'start', ' style="font-size:14px"'))
g.append(frame(x0, y0, sz, sz))
g.append(f'<line x1="{f(x0)}" y1="{f(Yp(0))}" x2="{f(x0 + sz)}" y2="{f(Yp(0))}" style="stroke:var(--ink-2);opacity:.6"/><line x1="{f(Xp(0))}" y1="{f(y0)}" x2="{f(Xp(0))}" y2="{f(y0 + sz)}" style="stroke:var(--ink-2);opacity:.6"/>')
g.append(text(x0 + sz - 4, Yp(0) - 6, 'w₁', 'sm', 'end') + text(Xp(0) + 6, y0 + 14, 'w₂', 'sm', 'start'))
ev, V = np.linalg.eigh(Hd)
for lv in [0.03, 0.12, 0.3, 0.6, 1.0, 1.5, 2.1]:
    pts = []
    for th in np.linspace(0, 2 * math.pi, 145):
        d = V @ np.array([math.sqrt(2 * lv / ev[0]) * math.cos(th), math.sqrt(2 * lv / ev[1]) * math.sin(th)])
        pts.append((Xp(wls[0] + d[0]), Yp(wls[1] + d[1])))
    g.append(f'<path d="{path(pts, box=(x0, y0, x0 + sz, y0 + sz))}" style="fill:none;stroke:var(--ink-2);stroke-width:1;opacity:.4"/>')
g.append(cross(Xp(wls[0]), Yp(wls[1])))
g.append(curve([(Xp(a), Yp(b)) for a, b in P0[:80]], 'p-slate', 1.6, '4 3'))
g.extend(dot(Xp(a), Yp(b), 'p-slate', 2.2) for a, b in P0[:40:2])
s = ['<g class="f">', curve([(Xp(a), Yp(b)) for a, b in P1[:80]], L2C, 2.2)]
s.extend(dot(Xp(a), Yp(b), L2C, 2.6) for a, b in P1[:40:2])
s.append(dot(Xp(wrd[0]), Yp(wrd[1]), L2C, 6))
s.append(f'<g class="{L2C}">' + text(Xp(wrd[0]) - 8, Yp(wrd[1]) + 22, f'ridge ({wrd[0]:.2f}, {wrd[1]:.2f})', 'pt sm', 'end', ' style="font-weight:700"') + '</g>')
s.append('</g>'); g.append(''.join(s))
g.append(text(Xp(wls[0]) + 8, Yp(wls[1]) - 8, f'least squares ({wls[0]:.2f}, {wls[1]:.2f})', 'sm', 'start', ' style="font-weight:700;' + HALO + '"'))
g.append(dot(Xp(P0[0][0]), Yp(P0[0][1]), 'p-slate', 5) + text(Xp(P0[0][0]) + 9, Yp(P0[0][1]) - 6, 'start', 'sm', 'start', ' style="font-weight:700;' + HALO + '"'))
g.append(key(x0, y0 + sz + 24, 'p-slate', 'plain gradient descent', 'dash') + key(x0 + 150, y0 + sz + 24, L2C, 'with weight decay'))
# right: one step enlarged
w0_ = P1[0]; wsh = (1 - ETA * LAMD) * w0_; w1_ = P1[1]
pts_ = np.array([w0_, wsh, w1_]); cx_, cy_ = pts_.mean(0); span = np.ptp(pts_, 0).max() * 1.5
RX0, RY0, RS = 344, 36, 220
zs = RS / span; Zx = lambda v: RX0 + RS / 2 + (v - cx_) * zs; Zy = lambda v: RY0 + RS / 2 - (v - cy_) * zs
s = ['<g class="f">', text(RX0, 22, 'One step, enlarged', 'h', 'start', ' style="font-size:14px"'), frame(RX0, RY0, RS, RS)]
dirx, diry = -w0_ / np.linalg.norm(w0_)
s.append(f'<line x1="{f(Zx(w0_[0]))}" y1="{f(Zy(w0_[1]))}" x2="{f(Zx(w0_[0]) + dirx * RS * 0.75)}" y2="{f(Zy(w0_[1]) - diry * RS * 0.75)}" style="stroke:var(--ink-2);stroke-dasharray:3 4;opacity:.7"/>')
s.append(text(Zx(w0_[0]) + dirx * RS * 0.62 + 6, Zy(w0_[1]) - diry * RS * 0.62 + 14, 'toward 0', 'sm', 'start', ' style="font-style:italic"'))
s.append(f'<g class="{L2C}">' + arrow(Zx(w0_[0]), Zy(w0_[1]), Zx(wsh[0]), Zy(wsh[1]), 'ps', 3, 12) + '</g>')
s.append(f'<g class="{FIT}">' + arrow(Zx(wsh[0]), Zy(wsh[1]), Zx(w1_[0]), Zy(w1_[1]), 'ps', 3, 12) + '</g>')
s.append(dot(Zx(w0_[0]), Zy(w0_[1]), 'p-slate', 6) + text(Zx(w0_[0]) + 10, Zy(w0_[1]) - 8, 'w', 'sm', 'start', ' style="font-weight:700;font-size:14px"'))
s.append(dot(Zx(w1_[0]), Zy(w1_[1]), L2C, 6))
mx, my = (Zx(w0_[0]) + Zx(wsh[0])) / 2, (Zy(w0_[1]) + Zy(wsh[1])) / 2
s.append(M(mx + 12, my - 4, '\\(\\times\\,(1-\\eta\\lambda) = ' + f'{1 - ETA * LAMD:g}' + '\\)', 'pt', 'start', 14).replace('<foreignObject', f'<foreignObject class="{L2C}"', 1))
mx, my = (Zx(wsh[0]) + Zx(w1_[0])) / 2, (Zy(wsh[1]) + Zy(w1_[1])) / 2
s.append(M(mx, my - 22, '\\(-\\,\\eta\\,\\nabla L\\)', 'pt', 'middle', 14).replace('<foreignObject', f'<foreignObject class="{FIT}"', 1))
s.append(M(RX0 + RS / 2, RY0 + RS + 30, '\\(\\mathbf{w} \\leftarrow (1-\\eta\\lambda)\\,\\mathbf{w} - \\eta\\,\\nabla L(\\mathbf{w})\\)', 'ink', 'middle', 15))
s.append('</g>'); g.append(''.join(s))
g.append('</svg>'); out['decay'] = ''.join(g)

# ---- E. one weight: what each penalty does (slides 145, 146) ----
g = ['<svg class="fig big" viewBox="0 0 640 262" role="img" aria-label="Penalized weight against unpenalized weight for one weight, with lambda equal to 1. The L2 line passes through the origin with slope one half: every weight is halved. The L1 line is flat at zero between minus one and one and has slope one outside: small weights become exactly zero and large ones move toward zero by one.">']
AX0, AX1, AY0, AY1 = 120, 500, 14, 226
ax_ = lambda a: AX0 + (a + 3) / 6 * (AX1 - AX0); ay_ = lambda v: AY1 - (v + 3) / 6 * (AY1 - AY0)
g.append(f'<line class="axis" x1="{AX0}" y1="{f(ay_(0))}" x2="{AX1}" y2="{f(ay_(0))}"/><line class="axis" x1="{f(ax_(0))}" y1="{AY0}" x2="{f(ax_(0))}" y2="{AY1}"/>')
for a in [-3, -2, -1, 1, 2, 3]:
    g.append(f'<line x1="{f(ax_(a))}" y1="{f(ay_(0))}" x2="{f(ax_(a))}" y2="{f(ay_(0) + 4)}" style="stroke:var(--ink-2)"/>')
g.append(text(ax_(-1), ay_(0) - 8, '−λ', 'sm', 'middle', ' style="font-weight:700;' + HALO + '"') + text(ax_(1), ay_(0) + 18, 'λ', 'sm', 'middle', ' style="font-weight:700;' + HALO + '"'))
g.append(text(AX1 + 6, ay_(0) + 4, 'a', 'sm', 'start', ' style="font-weight:700;font-style:italic;font-size:14px"'))
g.append(text(AX1 + 6, ay_(0) + 20, 'without penalty', 'sm', 'start'))
g.append(text(ax_(0) + 8, AY0 + 10, 'w', 'sm', 'start', ' style="font-weight:700;font-style:italic;font-size:14px"') + text(ax_(0) + 20, AY0 + 10, 'with penalty', 'sm', 'start'))
g.append(curve([(ax_(-3), ay_(-3)), (ax_(3), ay_(3))], 'p-slate', 1.4, '5 4'))
g.append(text(ax_(3) + 6, ay_(3) + 4, 'no penalty', 'sm', 'start'))
TBL = [2.0, 0.5, -3.0]
s = ['<g class="f">', curve([(ax_(-3), ay_(-1.5)), (ax_(3), ay_(1.5))], L2C, 2.8)]
s.append(f'<g class="{L2C}">' + M(ax_(3) + 6, ay_(1.5) + 6, 'L2: \\(a/(1+\\lambda)\\)', 'pt', 'start', 13) + '</g>')
s.extend(dot(ax_(a), ay_(a / 2), L2C, 4.5) for a in TBL)
s.append('</g>'); g.append(''.join(s))
s = ['<g class="f">', curve([(ax_(-3), ay_(-2)), (ax_(-1), ay_(0)), (ax_(1), ay_(0)), (ax_(3), ay_(2))], L1C, 3)]
s.append(f'<g class="{L1C}">' + M(ax_(3) + 6, ay_(2) - 8, 'L1: shift by \\(\\lambda\\), or 0', 'pt', 'start', 13) + '</g>')
s.append(f'<g class="{L1C}"><rect class="pd" x="{f(ax_(-1))}" y="{f(ay_(0) - 3)}" width="{f(ax_(1) - ax_(-1))}" height="6" rx="3" style="opacity:.35"/>'
         + text(ax_(0) + 8, ay_(0) + 40, 'exactly 0 for |a| ≤ λ', 'pt sm', 'start', ' style="font-weight:700;' + HALO + '"') + '</g>')
s.extend(dot(ax_(a), ay_(np.sign(a) * max(abs(a) - 1, 0)), L1C, 4.5) for a in TBL)
s.append('</g>'); g.append(''.join(s))
g.append(text(AX0 - 100, 40, 'λ = 1', 'h', 'start', ' style="font-size:14px"'))
g.append(text(AX0 - 100, 60, 'dots: a = 2, 0.5, −3', 'sm', 'start'))
g.append(text(AX0 - 100, 76, '(the table in the notes)', 'sm', 'start'))
g.append('</svg>'); out['shrink'] = ''.join(g)

# ---- F. three penalty regions (slides 138, 143, 147, 148) ----
Hr = np.array([[1.0, 0.45], [0.45, 0.8]]); cr = np.array([0.5, 1.9]); ALPHA = 0.5
def Lq(w): d = w - cr; return 0.5 * d @ Hr @ d
TH = np.concatenate([np.linspace(0, 2 * math.pi, 72001)[:-1], [0, math.pi / 2, math.pi, 3 * math.pi / 2]])
def boundary(kind, th):
    u = np.array([math.cos(th), math.sin(th)]); s1 = abs(u[0]) + abs(u[1])
    if kind == 'l2': r = 1
    elif kind == 'l1': r = 1 / s1
    else: r = (-ALPHA * s1 + math.sqrt((ALPHA * s1) ** 2 + 4 * (1 - ALPHA))) / (2 * (1 - ALPHA))
    return r * u
SOL = {}
for kind in ['l2', 'l1', 'en']:
    best = min(TH, key=lambda t: Lq(boundary(kind, t)))
    w_ = boundary(kind, best); w_[np.abs(w_) < 1e-9] = 0.0; SOL[kind] = w_
assert SOL['l1'][0] == 0 and abs(SOL['l1'][1] - 1) < 1e-9 and min(abs(SOL['l2'])) > 0.2
nums['regions'] = {k: np.round(v, 3).tolist() for k, v in SOL.items()}
RV = (-1.35, 2.45)
g = ['<svg class="fig big" viewBox="0 0 640 274" role="img" aria-label="Three penalty regions in the plane of two weights, each with the same budget and the same loss contours around the unpenalized minimum marked with a cross. Ridge: a circle, touched at a point where both weights are nonzero. Lasso: a diamond, touched at its upper corner, where w1 is exactly zero. Elastic net: a diamond with bulging sides, between the two.">']
PR = [('l2', 'Ridge (L2)', L2C, '\\(w_1^2 + w_2^2 \\le t\\)'), ('l1', 'Lasso (L1)', L1C, '\\(|w_1| + |w_2| \\le t\\)'), ('en', 'Elastic net', ENC, 'a mix of both')]
evr, Vr = np.linalg.eigh(Hr)
for k, (kind, title, col, formula) in enumerate(PR):
    x0, y0, sz = 14 + 214 * k, 34, 186
    sc = sz / (RV[1] - RV[0]); Xp = lambda v: x0 + (v - RV[0]) * sc; Yp = lambda v: y0 + sz - (v - RV[0]) * sc
    s = ['<g class="f">' if k else '<g>', frame(x0, y0, sz, sz)]
    s.append(f'<line x1="{f(x0)}" y1="{f(Yp(0))}" x2="{f(x0 + sz)}" y2="{f(Yp(0))}" style="stroke:var(--ink-2);opacity:.6"/><line x1="{f(Xp(0))}" y1="{f(y0)}" x2="{f(Xp(0))}" y2="{f(y0 + sz)}" style="stroke:var(--ink-2);opacity:.6"/>')
    s.append(f'<g class="{col}">' + text(x0 + 2, 22, title, 'pt h', 'start', ' style="font-size:14px"') + '</g>')
    bpts = [boundary(kind, t) for t in np.linspace(0, 2 * math.pi, 361)]
    s.append(f'<g class="{col}"><path class="pf" d="{path([(Xp(a), Yp(b)) for a, b in bpts])}z" style="stroke-width:2;fill-opacity:.7"/></g>')
    lstar = Lq(SOL[kind])
    for lv in [lstar * 0.12, lstar * 0.45, lstar * 1.9, lstar * 3.4]:
        pts = []
        for th in np.linspace(0, 2 * math.pi, 145):
            d = Vr @ np.array([math.sqrt(2 * lv / evr[0]) * math.cos(th), math.sqrt(2 * lv / evr[1]) * math.sin(th)])
            pts.append((Xp(cr[0] + d[0]), Yp(cr[1] + d[1])))
        s.append(f'<path d="{path(pts, box=(x0, y0, x0 + sz, y0 + sz))}" style="fill:none;stroke:var(--ink-2);stroke-width:1;opacity:.45"/>')
    pts = []
    for th in np.linspace(0, 2 * math.pi, 181):
        d = Vr @ np.array([math.sqrt(2 * lstar / evr[0]) * math.cos(th), math.sqrt(2 * lstar / evr[1]) * math.sin(th)])
        pts.append((Xp(cr[0] + d[0]), Yp(cr[1] + d[1])))
    s.append(f'<g class="{FIT}"><path class="ps" d="{path(pts, box=(x0, y0, x0 + sz, y0 + sz))}" style="fill:none;stroke-width:2"/></g>')
    s.append(cross(Xp(cr[0]), Yp(cr[1])))
    w_ = SOL[kind]
    s.append(dot(Xp(w_[0]), Yp(w_[1]), FIT, 5.5))
    lab = 'w₁ = 0 exactly' if w_[0] == 0 else f'w = ({w_[0]:.2f}, {w_[1]:.2f})'
    s.append(f'<g class="{FIT}">' + text(x0 + sz / 2, y0 + sz + 20, lab, 'pt sm', 'middle', ' style="font-weight:700"') + '</g>')
    s.append(M(x0 + sz / 2, y0 + sz + 44, formula, 'ink', 'middle', 13) if '\\(' in formula else text(x0 + sz / 2, y0 + sz + 40, formula, 'sm', 'middle'))
    s.append('</g>'); g.append(''.join(s))
g.append('</svg>'); out['regions'] = ''.join(g)

# ---- G. choosing lambda by cross-validation (slide 149) ----
CX0, CX1, CY0, CY1 = 72, 560, 26, 206
clo, chi = math.log10(0.03), math.log10(300)
cxp = lambda i: CX0 + 16 + i / (len(LAMS) - 1) * (CX1 - CX0 - 32); cyp = lambda v: ly(v, clo, chi, CY0, CY1)
FMIN, FMAX = FOLD.min(1), FOLD.max(1)
nums['cv']['band_left'] = [round(float(FMIN[0]), 3), round(float(FMAX[0]), 1)]; nums['cv']['band_pick'] = [round(float(FMIN[pick]), 3), round(float(FMAX[pick]), 3)]
g = ['<svg class="fig big" viewBox="0 0 640 262" role="img" aria-label="Five-fold cross-validation of the degree-9 ridge fit for ten values of lambda from 10 to the minus 8 to 10, on log scales. Blue: the mean validation error, lowest at lambda 1 (' + f'{CV[pick]:.2f}' + '). Gold band: the range of the five fold errors, very wide for small lambda and narrow near the choice. Faint dashed rose: the test error, lowest at lambda 0.1.">']
g.append(f'<line class="axis" x1="{CX0}" y1="{CY1}" x2="{CX1}" y2="{CY1}"/><line class="axis" x1="{CX0}" y1="{CY0}" x2="{CX0}" y2="{CY1}"/>')
for v in [0.1, 1, 10, 100]:
    yv_ = cyp(v); g.append(text(CX0 - 6, yv_ + 4, f'{v:g}', 'sm', 'end'))
    g.append(f'<line x1="{CX0}" y1="{f(yv_)}" x2="{CX1}" y2="{f(yv_)}" style="stroke:var(--line);opacity:.6"/>')
for i, lam in enumerate(LAMS):
    g.append(text(cxp(i), CY1 + 16, p10(int(round(math.log10(lam)))), 'sm', 'middle', ' style="font-family:var(--mono)"'))
g.append(text((CX0 + CX1) / 2, CY1 + 34, 'penalty strength λ', 'sm', 'middle') + text(CX0 - 54, CY0 - 10, 'MSE', 'sm', 'start', ' style="font-weight:700"'))
band = [(cxp(i), cyp(v)) for i, v in enumerate(FMAX)] + [(cxp(i), cyp(v)) for i, v in reversed(list(enumerate(FMIN)))]
g.append(f'<g class="{VA}"><path class="pf" d="{path(band)}z" style="stroke-width:1;fill-opacity:.85;stroke-opacity:.6"/></g>')
g.append(f'<g class="{VA}">' + text(cxp(1) + 10, cyp(FMAX[1]) + 2, 'range of the 5 folds', 'pt sm', 'start', ' style="font-weight:700;' + HALO + '"') + '</g>')
g.append(curve([(cxp(i), cyp(v)) for i, v in enumerate(CV)], FIT, 3))
g.extend(dot(cxp(i), cyp(v), FIT, 4.5) for i, v in enumerate(CV))
g.append(f'<g class="{FIT}">' + text(cxp(0) + 10, cyp(CV[0]) - 4, 'mean = cross-validation error', 'pt sm', 'start', ' style="font-weight:700;' + HALO + '"') + '</g>')
s = ['<g class="f">', curve([(cxp(i), cyp(v)) for i, v in enumerate(TESTG)], TE, 1.6, '5 4', op=0.75)]
s.append(f'<g class="{TE}" style="opacity:.85">' + text(cxp(tbest), cyp(TESTG[tbest]) + 18, f'test: best at λ = 0.1', 'pt sm', 'middle', ' style="' + HALO + '"') + '</g>')
s.append(dot(cxp(pick), cyp(CV[pick]), FIT, 12, ring=True))
s.append(f'<g class="{FIT}"><line class="ps" x1="{f(cxp(pick))}" y1="{f(cyp(CV[pick]) - 12)}" x2="{f(cxp(pick))}" y2="{f(cyp(6) + 4)}" style="stroke-width:1.2"/>' + text(cxp(pick) + 4, cyp(6), f'cross-validation picks λ = 1', 'pt h', 'end', ' style="font-size:14px;' + HALO + '"') + '</g>')
s.append('</g>'); g.append(''.join(s))
g.append('</svg>'); out['cvlam'] = ''.join(g)

# ---- H. dropout, as a picture only (slide 150; the method is taught in 8.1) ----
Rd = np.random.default_rng(5); LAY = [4, 5, 5, 3]
def drop2():
    m = np.zeros(5, bool); m[Rd.choice(5, 2, replace=False)] = True; return m
OFF = [np.zeros(4, bool), drop2(), drop2(), np.zeros(3, bool)]          # 2 of 5 units off in each hidden layer
assert OFF[1].sum() == 2 and OFF[2].sum() == 2
def net(x0, off, title):
    xs = [x0 + 48 * k for k in range(4)]; ys = [[84 + (j - (m - 1) / 2) * 25 for j in range(m)] for m in LAY]
    s = [text(x0 + 72, 18, title, 'sm', 'middle', ' style="font-weight:700;font-size:12px"')]
    for k in range(3):
        for i in range(LAY[k]):
            for j in range(LAY[k + 1]):
                if off is None or not (off[k][i] or off[k + 1][j]):
                    s.append(f'<line x1="{xs[k]}" y1="{f(ys[k][i])}" x2="{xs[k + 1]}" y2="{f(ys[k + 1][j])}" style="stroke:var(--ink-2);stroke-width:.8;opacity:.55"/>')
    for k in range(4):
        for i in range(LAY[k]):
            if off is not None and off[k][i]:
                s.append(f'<circle cx="{xs[k]}" cy="{f(ys[k][i])}" r="7" style="fill:var(--surface);stroke:var(--ink-2);stroke-dasharray:2 2"/>' + cross(xs[k], ys[k][i], 4).replace('var(--ink)', 'var(--p-rose)'))
            else:
                s.append(dot(xs[k], ys[k][i], 'p-teal' if 0 < k < 3 else 'p-slate', 7))
    return ''.join(s)
g = ['<svg class="fig" viewBox="0 0 400 150" style="max-height:9.5em" role="img" aria-label="Dropout: a small network with all its units, and the same network during one training step with ' + str(int(OFF[1].sum() + OFF[2].sum())) + ' of its 10 hidden units switched off and their connections removed.">']
g.append(net(22, None, 'all units'))
g.append('<g class="p-slate">' + arrow(184, 84, 214, 84) + '</g>')
g.append(net(234, OFF, 'one training step'))
g.append('</svg>'); out['dropout'] = ''.join(g)

json.dump(out, open('fig46.json', 'w'))
print(json.dumps(nums, indent=1))
