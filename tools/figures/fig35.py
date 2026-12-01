"""Section 3.5 figures: training vs. test error on one fit, memorizing with a lookup table, three models
(underfitting / balanced / overfitting), the two error curves with their regions, the generalization gap,
the validation curve that picks the degree, the optimism of choosing on the test set, and the tradeoff sketch.
Every number is computed here, from the data of the section's Python cells (numpy default_rng(5), 15 training,
15 validation and 500 test points; numpy default_rng(0) for the coin-flip experiment).
    cd tools/figures && uv run --no-project --python 3.12 --with numpy==1.26.4 python fig35.py"""
import json
import numpy as np
from numpy.polynomial import Polynomial
from svgkit import f, arrow, text
out, nums = {}, {}

# ---- the data, exactly as in the cells c03-s05-degrees and c03-s05-validation ----
def ftrue(x): return np.sin(1.5 * np.pi * x) + 0.6 * x
rng = np.random.default_rng(5)
x_tr = np.linspace(0.02, 0.98, 15); y_tr = ftrue(x_tr) + rng.normal(0, 0.25, 15)
x_va = rng.uniform(0, 1, 15);       y_va = ftrue(x_va) + rng.normal(0, 0.25, 15)
x_te = rng.uniform(0, 1, 500);      y_te = ftrue(x_te) + rng.normal(0, 0.25, 500)
mse = lambda p, x, y: float(np.mean((p(x) - y) ** 2))
DEG = list(range(15))
P = {d: Polynomial.fit(x_tr, y_tr, d) for d in DEG}
TR = {d: mse(P[d], x_tr, y_tr) for d in DEG}
VA = {d: mse(P[d], x_va, y_va) for d in DEG}
TE = {d: mse(P[d], x_te, y_te) for d in DEG}
best = min(DEG, key=lambda d: TE[d])
good = [d for d in DEG if TE[d] <= 1.15 * TE[best]]          # within 15% of the lowest test error (the rule of c3fit)
assert good == [3, 4, 5, 6], good
CELL = [0, 1, 2, 3, 4, 5, 7, 9, 11, 14]                        # the degrees of the Python cells
vbest = min(CELL, key=lambda d: VA[d])
assert not np.isin(x_te, x_tr).any()                          # no test input is in the lookup table
lookup_test = float(np.mean(y_te ** 2))                        # lookup table answers 0 off the table
nums.update(best=best, good=good, vbest=vbest, lookup_test=lookup_test,
            tr={d: round(TR[d], 5) for d in DEG}, te={d: round(TE[d], 4) for d in DEG}, va={d: round(VA[d], 4) for d in CELL})
SIG2 = 0.25 ** 2
TRAIN, TEST, VAL, UNDER, GOOD, OVER, SLATE = 'p-blue', 'p-orange', 'p-gold', 'p-purple', 'p-green', 'p-rose', 'p-slate'
fm = lambda v: f'{v:.3f}' if v < 10 else f'{v:.1f}'
sel = np.random.default_rng(1).choice(500, 100, replace=False)  # which 100 test points are drawn

def clip_path(xs, ys, X, Y, lo, hi):
    """Polyline through (xs, ys), cut where it leaves lo <= y <= hi (segments clipped at the edges)."""
    d, pen = [], False
    for k in range(len(xs) - 1):
        x0, y0, x1, y1 = xs[k], ys[k], xs[k + 1], ys[k + 1]
        if (y0 < lo and y1 < lo) or (y0 > hi and y1 > hi): pen = False; continue
        a0, b0, a1, b1 = x0, y0, x1, y1
        for edge in (lo, hi):
            if (b0 - edge) * (b1 - edge) < 0:
                t = (edge - y0) / (y1 - y0); xe = x0 + t * (x1 - x0)
                if (edge == lo and b0 < lo) or (edge == hi and b0 > hi): a0, b0 = xe, edge
                else: a1, b1 = xe, edge
        if not pen or (a0, b0) != (x0, y0): d.append(f'M{f(X(a0))},{f(Y(b0))}')
        d.append(f'L{f(X(a1))},{f(Y(b1))}'); pen = (a1, b1) == (x1, y1)
    return ' '.join(d)

def dots(xs, ys, X, Y, r, cls='pd', extra=''):
    return ''.join(f'<circle class="{cls}" cx="{f(X(a))}" cy="{f(Y(b))}" r="{r}"{extra}/>' for a, b in zip(xs, ys))

def frame(x, y, w, h): return f'<rect class="axis" x="{x}" y="{y}" width="{w}" height="{h}" rx="4"/>'

xs_fine = np.linspace(0, 1, 401)

# ---- A. one model, two errors (degree 4) ----
X = lambda v: 20 + v * 380; YR = (-1.3, 1.9); Y = lambda v: 186 - (v - YR[0]) / (YR[1] - YR[0]) * 172
g = [f'<svg class="fig" viewBox="0 0 640 200" role="img" aria-label="A polynomial of degree 4 fitted to 15 training points, shown with 100 of the 500 test points. Its average squared error is {TR[4]:.3f} on the training points and {TE[4]:.3f} on the test points.">']
g.append(frame(14, 10, 392, 182))
g.append(f'<g class="{TEST}">' + dots(x_te[sel], y_te[sel], X, Y, 2.6, 'ps', ' style="stroke-width:1.3;opacity:.75"') + '</g>')
g.append(f'<g class="{GOOD}"><path class="ps" d="{clip_path(xs_fine, P[4](xs_fine), X, Y, *YR)}" style="stroke-width:3"/></g>')
g.append(f'<g class="{TRAIN}">' + dots(x_tr, y_tr, X, Y, 4.6) + '</g>')
g.append(f'<g class="{TRAIN}"><circle class="pd" cx="432" cy="40" r="5"/>' + text(446, 45, f'training error {TR[4]:.3f}', 'pt h') + text(446, 63, 'on the 15 points it was fitted to', 'sm') + '</g>')
g.append(f'<g class="{TEST}"><circle class="ps" cx="432" cy="100" r="4.5" style="stroke-width:1.8"/>' + text(446, 105, f'test error {TE[4]:.3f}', 'pt h') + text(446, 123, 'on 500 new points (100 shown)', 'sm') + '</g>')
g.append(f'<g class="{GOOD}"><line class="ps" x1="424" y1="160" x2="440" y2="160" style="stroke-width:3"/>' + text(446, 164, 'the model: degree-4 polynomial', 'sm') + '</g>')
g.append('</svg>'); out['errfit'] = ''.join(g)

# ---- B. memorizing (a lookup table) vs. generalizing (degree 4); the third panel (the U curve) is added below ----
YR = (-1.3, 1.9)
gB = [f'<svg class="fig big" viewBox="0 0 640 250" role="img" aria-label="Left: a lookup table that stores the 15 training points and answers 0 for any other input. Its training error is 0 and its test error is {lookup_test:.3f}. Middle: a polynomial of degree 4, with training error {TR[4]:.3f} and test error {TE[4]:.3f}. Right: training and test error against polynomial degree from 0 to 14. Training error falls at every step; test error falls to its lowest value, {TE[best]:.3f} at degree {best}, then rises, to {TE[14]:.1f} at degree 14. Underfitting is to the left of the best degree, overfitting to the right.">']
for k, (x0, ttl, col) in enumerate([(8, 'Memorizing', OVER), (220, 'Generalizing', GOOD)]):
    X = lambda v, x0=x0: x0 + 5 + v * 190; Y = lambda v: 188 - (v - YR[0]) / (YR[1] - YR[0]) * 156
    gB.append(f'<g class="{col}">' + text(x0, 18, ttl, 'pt h') + '</g>' + frame(x0, 28, 200, 164))
    gB.append(f'<g class="{TEST}">' + dots(x_te[sel], y_te[sel], X, Y, 2.1, 'ps', ' style="stroke-width:1.1;opacity:.6"') + '</g>')
    if k == 0:
        gB.append(f'<g class="{OVER}"><line class="ps" x1="{f(X(0))}" y1="{f(Y(0))}" x2="{f(X(1))}" y2="{f(Y(0))}" style="stroke-width:2.4;stroke-dasharray:6 4"/>'
                  + dots(x_tr, y_tr, X, Y, 6.2, 'ps', ' style="stroke-width:1.8"') + '</g>')
        gB.append(f'<g class="{OVER}">' + text(x0, 210, 'a lookup table; else answer 0', 'sm pt') + '</g>')
        tr_, te_ = 0.0, lookup_test
    else:
        gB.append(f'<g class="{GOOD}"><path class="ps" d="{clip_path(xs_fine, P[4](xs_fine), X, Y, *YR)}" style="stroke-width:2.8"/></g>')
        gB.append(f'<g class="{GOOD}">' + text(x0, 210, 'degree 4: follows the trend', 'sm pt') + '</g>')
        tr_, te_ = TR[4], TE[4]
    gB.append(f'<g class="{TRAIN}">' + dots(x_tr, y_tr, X, Y, 3.6) + text(x0, 232, f'train {tr_:.3f}', 'pt') + '</g>')
    gB.append(f'<g class="{TEST}">' + text(x0 + 200, 232, f'test {te_:.3f}', 'pt h', 'end') + '</g>')

# ---- C. three models: underfitting, balanced, overfitting ----
YR = (-0.95, 1.85)
g = [f'<svg class="fig big" viewBox="0 0 640 244" role="img" aria-label="The same 15 points fitted by a straight line, a polynomial of degree 4 and a polynomial of degree 14. The line misses the bend: training error {TR[1]:.3f}, test error {TE[1]:.3f}. Degree 4 follows the trend: {TR[4]:.3f} and {TE[4]:.3f}. Degree 14 passes through every point and swings wildly between them: training error 0, test error {TE[14]:.1f}.">']
panels = [(10, 1, UNDER, 'Underfitting: degree 1', 'too simple: misses the bend'),
          (220, 4, GOOD, 'Balanced: degree 4', 'follows the trend'),
          (430, 14, OVER, 'Overfitting: degree 14', 'through every point, wild between')]
for x0, d, col, ttl, sub in panels:
    X = lambda v, x0=x0: x0 + 5 + v * 190; Y = lambda v: 188 - (v - YR[0]) / (YR[1] - YR[0]) * 158
    g.append(f'<g class="{col}">' + text(x0, 18, ttl, 'pt h') + '</g>' + frame(x0, 28, 200, 162))
    xx = np.linspace(0, 1, 1201) if d == 14 else xs_fine
    g.append(f'<g class="{col}"><path class="ps" d="{clip_path(xx, P[d](xx), X, Y, YR[0], YR[1])}" style="stroke-width:2.8"/></g>')
    g.append(f'<g class="{TRAIN}">' + dots(x_tr, y_tr, X, Y, 3.8) + '</g>')
    g.append(f'<g class="{TRAIN}">' + text(x0 + 2, 210, f'train {TR[d]:.3f}', 'pt') + '</g>')
    g.append(f'<g class="{TEST}">' + text(x0 + 198, 210, f'test {fm(TE[d])}', 'pt h', 'end') + '</g>')
    g.append(text(x0 + 100, 232, sub, 'sm', 'middle'))
g.append('</svg>'); out['three'] = ''.join(g)

# ---- shared axes for the error-curve figures ----
def curve_axes(g, X, Y, ticks, x0, x1, y0, y1, degs, xlabel='polynomial degree'):
    g.append(f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}"/><line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}"/>')
    for t in ticks: g.append(text(x0 - 6, Y(t) + 4, f'{t:g}', 'sm', 'end'))
    for d in degs: g.append(text(X(d), y0 + 16, str(d), 'sm', 'middle'))
    g.append(text((x0 + x1) / 2, y0 + 34, xlabel, '', 'middle'))
    g.append(f'<text class="sm" transform="translate(14,{f((y0 + y1) / 2)}) rotate(-90)" text-anchor="middle">mean squared error</text>')

def series(degs, vals, X, Y, col, hi, r=3.6, dash=None):
    xs = np.array(degs, float); ys = np.array([vals[d] for d in degs])
    st = f';stroke-dasharray:{dash}' if dash else ''
    s = f'<g class="{col}"><path class="ps" d="{clip_path(xs, ys, X, Y, -1, hi)}" style="stroke-width:2.6{st}"/>'
    s += ''.join(f'<circle class="pd" cx="{f(X(d))}" cy="{f(Y(vals[d]))}" r="{r}"/>' for d in degs if vals[d] <= hi)
    return s + '</g>'

# ---- D. the two error curves, with underfitting / about right / overfitting ----
HI = 0.42; x0, x1, y0, y1 = 56, 600, 254, 34
X = lambda d: x0 + 12 + d * (x1 - x0 - 24) / 14; Y = lambda v: y0 - v / HI * (y0 - y1)
g = [f'<svg class="fig big xl" viewBox="0 0 640 296" role="img" aria-label="Training and test error of polynomials of degree 0 to 14 fitted to 15 points. Training error falls at every step, from {TR[0]:.3f} to 0. Test error falls to its lowest value, {TE[best]:.3f} at degree {best}, stays within 15 percent of it from degree 3 to degree 6, then rises: {TE[9]:.3f} at degree 9, {TE[13]:.2f} at degree 13 and {TE[14]:.1f} at degree 14. Degrees 0 to 2 are underfitting, 3 to 6 about right, 7 to 14 overfitting.">']
for a, b, col, lab in [(-0.5, 2.5, UNDER, 'underfitting'), (2.5, 6.5, GOOD, 'about right'), (6.5, 14.5, OVER, 'overfitting')]:
    xa, xb = max(X(a), x0 + 1), min(X(b), x1)
    g.append(f'<g class="{col}"><rect class="pf" x="{f(xa)}" y="{y1}" width="{f(xb - xa)}" height="{y0 - y1}" style="stroke:none;opacity:.55"/>' + text((xa + xb) / 2, 24, lab, 'pt h', 'middle') + '</g>')
curve_axes(g, X, Y, [0, 0.1, 0.2, 0.3, 0.4], x0, x1, y0, y1, DEG, 'polynomial degree (model complexity)')
g.append(f'<g class="{SLATE}"><line class="ps" x1="{x0}" y1="{f(Y(SIG2))}" x2="{x1}" y2="{f(Y(SIG2))}" style="stroke-width:1.4;stroke-dasharray:2 4"/>' + text(x1 - 4, Y(SIG2) - 6, 'noise level 0.0625', 'sm pt', 'end') + '</g>')
g.append(series(DEG, TR, X, Y, TRAIN, HI)); g.append(series(DEG, TE, X, Y, TEST, HI))
g.append(f'<g class="{TEST}">' + ''.join(arrow(X(d), y1 + 26, X(d), y1 + 2, 'ps', 2, 8) for d in (13, 14))
         + text(X(12) - 10, y1 + 22, f'off the chart: {TE[13]:.2f} at degree 13, {TE[14]:.1f} at 14', 'pt', 'end') + '</g>')
g.append(f'<g class="{TEST}">' + text(X(10), Y(TE[10]) - 22, 'test error', 'pt h', 'middle') + '</g>')
g.append(f'<g class="{TRAIN}">' + text(X(10.3), Y(0) - 10, 'training error', 'pt h', 'middle') + '</g>')
g.append(f'<g class="{GOOD}"><line class="ps" x1="{f(X(best))}" y1="{f(Y(0.14) + 4)}" x2="{f(X(best))}" y2="{f(Y(TE[best]) - 8)}" style="stroke-width:1.6;stroke-dasharray:4 3"/>'
         f'<circle class="ps" cx="{f(X(best))}" cy="{f(Y(TE[best]))}" r="7.5" style="stroke-width:2.4"/>'
         + text(X(best), Y(0.14) - 14, f'best: degree {best}', 'pt h', 'middle') + text(X(best), Y(0.14), f'test error {TE[best]:.3f}', 'sm pt', 'middle') + '</g>')
g.append('</svg>'); out['errcurve'] = ''.join(g)

# ---- B, third panel: the U curve of figure D in small (same data, same 15% rule) ----
HI = 0.42; x0, x1, y0, y1 = 456, 632, 192, 34
X = lambda d: x0 + 6 + d * (x1 - x0 - 12) / 14; Y = lambda v: y0 - v / HI * (y0 - y1)
gB.append(text(432, 18, 'Error vs. complexity', 'h'))
for a_, b_, col in [(-0.5, min(good) - 0.5, UNDER), (min(good) - 0.5, max(good) + 0.5, GOOD), (max(good) + 0.5, 14.5, OVER)]:
    xa, xb = max(X(a_), x0 + 1), min(X(b_), x1)
    gB.append(f'<g class="{col}"><rect class="pf" x="{f(xa)}" y="{y1}" width="{f(xb - xa)}" height="{y0 - y1}" style="stroke:none;opacity:.55"/></g>')
gB.append(f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}"/><line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}"/>')
for t_ in (0, 0.2, 0.4): gB.append(text(x0 - 4, Y(t_) + 4, f'{t_:g}', 'sm', 'end'))
for d in (0, best, 14): gB.append(text(X(d), y0 + 13, str(d), 'sm', 'middle'))
gB.append(series(DEG, TR, X, Y, TRAIN, HI, 2.4)); gB.append(series(DEG, TE, X, Y, TEST, HI, 2.4))
gB.append(f'<g class="{TEST}">' + text(X(10), Y(TE[10]) - 12, 'test', 'pt h', 'middle') + '</g>')
gB.append(f'<g class="{TRAIN}">' + text(X(10.5), Y(0.055), 'training', 'pt h', 'middle') + '</g>')
gB.append(f'<g class="{GOOD}"><circle class="ps" cx="{f(X(best))}" cy="{f(Y(TE[best]))}" r="5.5" style="stroke-width:2"/>'
          f'<line class="ps" x1="{f(X(best))}" y1="{f(Y(0.2))}" x2="{f(X(best))}" y2="{f(Y(TE[best]) - 7)}" style="stroke-width:1.4;stroke-dasharray:3 3"/>'
          + text(X(best), Y(0.2) - 5, f'best: {best}', 'pt h', 'middle') + '</g>')
gB.append(f'<g class="{UNDER}">' + text(x0, 220, 'underfitting', 'sm pt') + '</g>' + f'<g class="{OVER}">' + text(x1, 220, 'overfitting', 'sm pt', 'end') + '</g>')
gB.append(text((x0 + x1) / 2, 238, 'polynomial degree', 'sm', 'middle'))
gB.append('</svg>'); out['lookup'] = ''.join(gB)

# ---- E. the generalization gap ----
HI = 0.40; D12 = list(range(13)); x0, x1, y0, y1 = 56, 620, 236, 30
X = lambda d: x0 + 14 + d * (x1 - x0 - 28) / 12; Y = lambda v: y0 - v / HI * (y0 - y1)
gap = {d: TE[d] - TR[d] for d in DEG}
nums['gap'] = {d: round(gap[d], 4) for d in DEG}
g = [f'<svg class="fig big" viewBox="0 0 640 276" role="img" aria-label="Training and test error for degrees 0 to 12, with the space between them shaded: the generalization gap. At degree {best} the gap is {gap[best]:.3f}; at degree 9 it is {gap[9]:.3f}. At degree 1 the test error happens to be lower than the training error, a gap of {gap[1]:.3f}.">']
band = ' '.join(f'{f(X(d))},{f(Y(TE[d]))}' for d in D12) + ' ' + ' '.join(f'{f(X(d))},{f(Y(TR[d]))}' for d in reversed(D12))
g.append(f'<g class="{TEST}"><polygon class="pf" points="{band}" style="stroke:none;opacity:.7"/></g>')
curve_axes(g, X, Y, [0, 0.1, 0.2, 0.3, 0.4], x0, x1, y0, y1, D12)
g.append(series(D12, TR, X, Y, TRAIN, HI)); g.append(series(D12, TE, X, Y, TEST, HI))
for d, lx, ly, anc in [(best, X(best), Y(0.14) - 2, 'middle'), (9, X(9) + 10, Y((TE[9] + TR[9]) / 2) + 18, 'start')]:
    ya, yb = Y(TE[d]), Y(TR[d])
    g.append(f'<g class="{SLATE}"><line class="ps" x1="{f(X(d))}" y1="{f(ya)}" x2="{f(X(d))}" y2="{f(yb)}" style="stroke-width:2.2"/>'
             f'<line class="ps" x1="{f(X(d) - 5)}" y1="{f(ya)}" x2="{f(X(d) + 5)}" y2="{f(ya)}" style="stroke-width:2.2"/><line class="ps" x1="{f(X(d) - 5)}" y1="{f(yb)}" x2="{f(X(d) + 5)}" y2="{f(yb)}" style="stroke-width:2.2"/></g>')
    if d == best: g.append(f'<g class="{SLATE}"><line class="ps" x1="{f(X(d))}" y1="{f(ly + 6)}" x2="{f(X(d))}" y2="{f(ya - 4)}" style="stroke-width:1.2;stroke-dasharray:3 3"/></g>')
    g.append(text(lx, ly - 16, f'degree {d}', 'sm', anc) + text(lx, ly, f'gap {gap[d]:.3f}', 'h', anc))
g.append(f'<g class="{TEST}">' + text(X(11.2), Y(TE[11]) - 16, 'test error', 'pt h', 'middle') + '</g>')
g.append(f'<g class="{TRAIN}">' + text(X(1.9), y0 - 8, 'training error', 'pt h', 'middle') + '</g>')
g.append('</svg>'); out['gap'] = ''.join(g)

# ---- F. the validation set chooses the degree ----
HI = 0.5; x0, x1, y0, y1 = 56, 600, 236, 30
X = lambda d: x0 + 12 + d * (x1 - x0 - 24) / 14; Y = lambda v: y0 - v / HI * (y0 - y1)
g = [f'<svg class="fig big" viewBox="0 0 640 276" role="img" aria-label="Training error and validation error for the ten candidate degrees 0, 1, 2, 3, 4, 5, 7, 9, 11 and 14. The validation error is lowest at degree {vbest}, {VA[vbest]:.3f}, so degree {vbest} is chosen. Only then is the chosen model measured on the test set, once: {TE[vbest]:.3f}. Degree 14 has validation error {VA[14]:.2f}, off the chart.">']
curve_axes(g, X, Y, [0, 0.1, 0.2, 0.3, 0.4, 0.5], x0, x1, y0, y1, CELL, 'candidate degree')
g.append(series(CELL, TR, X, Y, TRAIN, HI)); g.append(series(CELL, VA, X, Y, VAL, HI))
g.append(f'<g class="{VAL}">' + arrow(X(14), y1 + 30, X(14), y1 + 2, 'ps', 2, 8) + text(X(14) - 8, y1 + 22, f'{VA[14]:.2f}', 'pt h', 'end') + '</g>')
g.append(f'<g class="{VAL}">' + text(X(8.6), Y(VA[9]) - 16, 'validation error', 'pt h', 'middle') + '</g>')
g.append(f'<g class="{TRAIN}">' + text(X(8.6), y0 - 12, 'training error', 'pt h', 'middle') + '</g>')
bx, by, bw, bh = X(vbest) - 20, 46, 250, 70
g.append(f'<g class="{VAL}"><circle class="ps" cx="{f(X(vbest))}" cy="{f(Y(VA[vbest]))}" r="7.5" style="stroke-width:2.4"/></g>')
g.append(f'<g class="{SLATE}">' + arrow(X(vbest), Y(VA[vbest]) - 10, X(vbest), by + bh + 2, 'ps', 1.8, 8) + '</g>')
g.append(f'<g class="{GOOD}"><rect class="pf" x="{f(bx)}" y="{by}" width="{bw}" height="{bh}" rx="9"/>'
         + text(bx + 12, by + 20, f'chosen: degree {vbest}', 'pt h') + text(bx + 12, by + 38, f'lowest validation error, {VA[vbest]:.3f}', 'ink') + '</g>'
         + f'<g class="{TEST}">' + text(bx + 12, by + 58, f'then the test set, once: {TE[vbest]:.3f}', 'pt h') + '</g>')
g.append('</svg>'); out['valcurve'] = ''.join(g)

# ---- G. choosing on the test set: the best of 200 random guessers (cell c03-s05-luck) ----
r0 = np.random.default_rng(0)
y_test = r0.integers(0, 2, 50); guesses = r0.integers(0, 2, (200, 50)); scores = (guesses == y_test).mean(axis=1)
y_new = r0.integers(0, 2, 100000); best_new = float((r0.integers(0, 2, 100000) == y_new).mean())
nums.update(luck_mean=float(scores.mean()), luck_best=float(scores.max()), luck_new=best_new, luck_60=int((scores >= 0.6).sum()))
SX = lambda a: 30 + (a - 0.22) / 0.48 * 360
g = [f'<svg class="fig big" viewBox="0 0 640 250" role="img" aria-label="Test accuracy on 50 coin-flip labels of 200 models that guess at random, one dot per model. The scores spread from {scores.min()*100:.0f} to {scores.max()*100:.0f} percent around an average of {scores.mean()*100:.1f} percent. The best model scores {scores.max()*100:.0f} percent on the test set and {best_new*100:.1f} percent on 100,000 new examples.">']
g.append(text(30, 18, '200 models that guess at random', 'h'))
g.append(f'<line class="axis" x1="24" y1="206" x2="396" y2="206"/>')
for a in (0.3, 0.4, 0.5, 0.6, 0.7): g.append(text(SX(a), 222, f'{a*100:.0f}%', 'sm', 'middle'))
g.append(text(210, 242, 'accuracy on the 50 test examples', '', 'middle'))
cnt = {}
ib = int(np.argmax(scores))
for i, s in enumerate(scores):
    k = int(round(s * 50)); cnt[k] = cnt.get(k, 0) + 1
    cy = 206 - 4.5 - (cnt[k] - 1) * 7
    if i == ib: hb = (SX(s), cy)
    else: g.append(f'<g class="{SLATE}"><circle class="pd" cx="{f(SX(s))}" cy="{f(cy)}" r="3.1" style="opacity:.7"/></g>')
assert max(cnt.values()) <= 22
g.append(f'<g class="{SLATE}"><line class="ps" x1="{f(SX(scores.mean()))}" y1="40" x2="{f(SX(scores.mean()))}" y2="206" style="stroke-width:1.6;stroke-dasharray:5 4"/>' + text(SX(scores.mean()), 36, f'average {scores.mean()*100:.1f}%', 'pt', 'middle') + '</g>')
g.append(f'<g class="{OVER}"><circle class="pd" cx="{f(hb[0])}" cy="{f(hb[1])}" r="5.5"/>' + f'<line class="ps" x1="{f(hb[0])}" y1="{f(hb[1] - 9)}" x2="{f(hb[0])}" y2="150" style="stroke-width:1.4"/>' + text(hb[0], 144, 'the best', 'pt h', 'middle') + '</g>')
# right: the best model's two scores
g.append(text(430, 18, 'the best of the 200', 'h'))
for k, (v, col, l1, l2) in enumerate([(scores.max(), OVER, 'reported on', 'the test set'), (best_new, SLATE, 'on 100,000', 'new examples')]):
    bx = 446 + k * 96; hgt = v * 100 * 1.6
    g.append(f'<g class="{col}"><rect class="pd" x="{bx}" y="{f(206 - hgt)}" width="64" height="{f(hgt)}" rx="4" style="opacity:.85"/>'
             + text(bx + 32, 206 - hgt - 8, f'{v*100:.1f}%' if k else f'{v*100:.0f}%', 'pt h', 'middle') + '</g>')
    g.append(text(bx + 32, 222, l1, 'sm', 'middle') + text(bx + 32, 236, l2, 'sm', 'middle'))
g.append('<line class="axis" x1="436" y1="206" x2="630" y2="206"/>')
g.append('</svg>'); out['peek'] = ''.join(g)

# ---- H. the tradeoff, as a sketch (same colors as the measured curves) ----
tx = np.linspace(60, 610, 111)                                  # a sketched test curve with its lowest point at x = 290
ty = np.where(tx < 290, 124 - 84 * ((290 - tx) / 230) ** 2, 124 - 90 * (np.abs(tx - 290) / 320) ** 1.6)
tcurve = 'M' + ' L'.join(f'{f(a)},{f(b)}' for a, b in zip(tx, ty))
g = ['<svg class="fig big" viewBox="0 0 640 250" role="img" aria-label="Sketch of error against model complexity. The training error falls steadily. The test error falls, reaches a minimum at the best model and rises again. Left of the minimum is underfitting, right of it overfitting.">']
g.append(f'<g class="{UNDER}"><rect class="pf" x="51" y="30" width="239" height="180" style="stroke:none;opacity:.5"/>' + text(170, 230, 'underfitting: too simple', 'pt h', 'middle') + '</g>')
g.append(f'<g class="{OVER}"><rect class="pf" x="290" y="30" width="330" height="180" style="stroke:none;opacity:.5"/>' + text(455, 230, 'overfitting: fits the noise', 'pt h', 'middle') + '</g>')
g.append('<line class="axis" x1="50" y1="210" x2="620" y2="210"/><line class="axis" x1="50" y1="210" x2="50" y2="24"/>')
g.append(text(614, 246, 'model complexity', 'sm', 'end') + text(58, 20, 'error', 'sm'))
g.append(f'<g class="{TRAIN}"><path class="ps" d="M60,50 C160,160 320,186 610,200" style="stroke-width:3"/>' + text(606, 190, 'training error', 'pt h', 'end') + '</g>')
g.append(f'<g class="f"><g class="{TEST}"><path class="ps" d="{tcurve}" style="stroke-width:3"/>' + text(520, 52, 'test error', 'pt h', 'end') + '</g></g>')
g.append(f'<g class="f"><g class="{GOOD}"><line class="ps" x1="290" y1="210" x2="290" y2="134" style="stroke-width:1.8;stroke-dasharray:5 4"/><circle class="pd" cx="290" cy="124" r="6"/>' + text(290, 92, 'best model', 'pt h', 'middle') + '</g></g>')
g.append('</svg>'); out['tradeoff'] = ''.join(g)

json.dump(out, open('fig35.json', 'w'), indent=1)
for k, v in nums.items(): print(k, v)
