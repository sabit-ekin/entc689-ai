"""Section 4.2 figures (Chapter 1 layout): gradient descent in one picture, the algorithm as a flow chart,
learning curves for four step sizes, the worked example's first three steps, least squares versus gradient
descent, and the three variants (batch, stochastic, mini-batch). Every number is computed here.
    cd tools/figures && uv run --no-project --python 3.12 --with numpy==1.26.4 python fig42.py
Writes fig42.json (one SVG string per figure) and prints the numbers quoted in the section text,
plus the data for the c4gdsync animation (widgets-ch04d.js)."""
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
    return (f'<foreignObject x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}"><div xmlns="http://www.w3.org/1999/xhtml" class="fo {cls}" '
            f'style="font-size:{fs}px;text-align:{align};height:100%;display:flex;flex-direction:column;justify-content:center;line-height:1.25"><div style="white-space:normal">{content}</div></div></foreignObject>')
def poly(pts): return 'M' + ' L'.join(f'{f(a)},{f(b)}' for a, b in pts)

def gd(x, y, w, b, eta, steps):
    path = [(w, b)]
    for _ in range(steps):
        r = w * x + b - y
        w, b = w - eta * 2 * np.mean(r * x), b - eta * 2 * np.mean(r)
        path.append((w, b))
    return path
def loss(x, y, w, b): return float(np.mean((w * x + b - y) ** 2))
def lsq(x, y):
    xb, yb = x.mean(), y.mean(); w = np.sum((x - xb) * (y - yb)) / np.sum((x - xb) ** 2); return w, yb - w * xb

WS, BS = lsq(CX, CY); LSTAR = loss(CX, CY, WS, BS)
X2 = np.column_stack([CX, np.ones_like(CX)]); EIG = np.linalg.eigvalsh(2 / len(CX) * X2.T @ X2)
nums['course'] = dict(w=round(WS, 3), b=round(BS, 3), Lstar=round(LSTAR, 4), eig=[round(e, 3) for e in EIG], limit=round(2 / EIG[-1], 4))

# ---- A. gradient descent in one picture (a recreation of the deck's infographic) ----
W0, B0, ETA = -0.5, 4.0, 0.1
path = gd(CX, CY, W0, B0, ETA, 200)
Ls = [loss(CX, CY, w, b) for w, b in path]
k99 = next(k for k, L in enumerate(Ls) if L - LSTAR <= 0.01 * (Ls[0] - LSTAR))
nums['picture'] = dict(L0=round(Ls[0], 3), L1=round(Ls[1], 3), L5=round(Ls[5], 3), L20=round(Ls[20], 3), k99=k99, w20=round(path[20][0], 3), b20=round(path[20][1], 3))
g = ['<svg class="fig big xl" viewBox="0 0 640 384" role="img" aria-label="Gradient descent in four panels. One: the data and a poor first line. Two: the loss of each line, a bowl with the first line high up its side. Three: each step computes the gradient, updates the parameters and repeats. Four: the lines turn toward the best fit while the loss falls to its minimum.">']
def panel(x0, y0, w, h, col, title):
    return (f'<g class="{col}"><rect class="pf" x="{x0}" y="{y0}" width="{w}" height="{h}" rx="12" style="stroke-width:1.4;fill-opacity:.35"/>'
            + text(x0 + 12, y0 + 22, title, 'pt h') + '</g>')
# panel 1: data and the first line
g.append('<g class="f">' + panel(8, 6, 306, 168, 'p-blue', '1 · Data and a first guess'))
ox, oy, sx, sy = 30, 160, 270 / 4.0, 120 / 7.4
P = lambda X, Y: (ox + X * sx, oy - Y * sy)
g.append(f'<line class="axis" x1="{ox}" y1="{oy}" x2="{f(ox + 4.0 * sx)}" y2="{oy}"/><line class="axis" x1="{ox}" y1="{oy}" x2="{ox}" y2="{f(oy - 7.4 * sy)}"/>')
g.append('<g class="p-blue">' + ''.join(f'<circle class="pd" cx="{f(P(a, c)[0])}" cy="{f(P(a, c)[1])}" r="3.2"/>' for a, c in zip(CX, CY)) + '</g>')
(a1, b1), (a2, b2) = P(0, B0), P(4.0, W0 * 4 + B0)
g.append(f'<g class="p-rose"><line class="ps" x1="{f(a1)}" y1="{f(b1)}" x2="{f(a2)}" y2="{f(b2)}" style="stroke-width:2.6;stroke-dasharray:7 5"/>'
         + text(a2 - 4, b2 - 8, 'first line', 'pt sm', 'end') + '</g></g>')
# panel 2: the loss along w (b held at its best value)
g.append('<g class="f">' + panel(326, 6, 306, 168, 'p-teal', '2 · The loss scores the line'))
wl = np.linspace(-0.8, 4.1, 120); Lw = np.array([loss(CX, CY, w, BS) for w in wl])
ox2, oy2 = 350, 160; sx2 = 262 / (wl[-1] - wl[0]); sy2 = 118 / Lw.max()
Q = lambda W, L: (ox2 + (W - wl[0]) * sx2, oy2 - L * sy2)
g.append(f'<line class="axis" x1="{ox2}" y1="{oy2}" x2="{ox2 + 268}" y2="{oy2}"/><line class="axis" x1="{ox2}" y1="{oy2}" x2="{ox2}" y2="{oy2 - 124}"/>')
g.append(text(ox2 + 268, oy2 + 13, 'w', 'sm', 'end'))
g.append(f'<g class="p-teal"><path class="ps" style="stroke-width:2.6;fill:none" d="{poly([Q(w, L) for w, L in zip(wl, Lw)])}"/></g>')
hx, hy = Q(W0, loss(CX, CY, W0, BS)); lx, ly = Q(WS, LSTAR)
g.append(f'<g class="p-rose"><circle class="pd" cx="{f(hx)}" cy="{f(hy)}" r="6"/>' + text(hx + 10, hy + 4, 'high loss', 'pt sm') + '</g>')
g.append(f'<g class="p-green"><circle class="pd" cx="{f(lx)}" cy="{f(ly)}" r="6"/>' + text(lx, ly - 11, 'lowest loss', 'pt sm', 'middle') + '</g></g>')
# panel 3: the three moves
g.append('<g class="f">' + panel(8, 184, 306, 160, 'p-gold', '3 · Step downhill, again and again'))
moves = [('p-orange', 'search', 'Compute the gradient', 'which way is uphill?'), ('p-purple', 'gear', 'Update the parameters', r'step the other way: \(\theta - \eta\nabla L\)'),
         ('p-green', 'cycle', 'Repeat', 'until the loss stops falling')]
for i, (col, ic_, t1, t2) in enumerate(moves):
    yy = 214 + i * 42
    g.append(f'<g class="{col}"><rect class="pf" x="20" y="{yy}" width="282" height="36" rx="8" style="stroke-width:1.2"/>' + icon(ic_, 26, yy + 6, 1.0) + text(58, yy + 15, t1, 'pt h', None, ' style="font-size:13.5px"') + '</g>')
    g.append(fo(58, yy + 17, 240, 18, t2, 12, 'ink2', 'left'))
g.append('</g>')
# panel 4: lines turn, loss falls
g.append('<g class="f">' + panel(326, 184, 306, 160, 'p-purple', '4 · Until it settles'))
ox3, oy3, sx3, sy3 = 340, 330, 136 / 4.0, 110 / 7.4
R = lambda X, Y: (ox3 + X * sx3, oy3 - Y * sy3)
g.append(f'<line class="axis" x1="{ox3}" y1="{oy3}" x2="{ox3 + 140}" y2="{oy3}"/><line class="axis" x1="{ox3}" y1="{oy3}" x2="{ox3}" y2="{oy3 - 114}"/>')
g.append(f'<clipPath id="c42-p4"><rect x="{ox3}" y="{oy3 - 114}" width="140" height="114"/></clipPath><g clip-path="url(#c42-p4)">')
g.append('<g class="p-blue" style="opacity:.55">' + ''.join(f'<circle class="pd" cx="{f(R(a, c)[0])}" cy="{f(R(a, c)[1])}" r="2"/>' for a, c in zip(CX, CY)) + '</g>')
for j, k in enumerate([0, 1, 2, 4, 8, 16, 40]):
    w, b = path[k]; (p1x, p1y), (p2x, p2y) = R(0, b), R(4, w * 4 + b)
    g.append(f'<g class="p-purple"><line class="ps" x1="{f(p1x)}" y1="{f(p1y)}" x2="{f(p2x)}" y2="{f(p2y)}" style="stroke-width:{1 + 0.35 * j:.2f};opacity:{0.3 + 0.1 * j:.2f}"/></g>')
g.append('</g>')
g.append(text(ox3 + 70, oy3 + 13, 'lines turn', 'sm', 'middle'))
ox4, oy4 = 494, 330; K = 30; sx4 = 128 / K; sy4 = 108 / Ls[0]
g.append(f'<line class="axis" x1="{ox4}" y1="{oy4}" x2="{ox4 + 132}" y2="{oy4}"/><line class="axis" x1="{ox4}" y1="{oy4}" x2="{ox4}" y2="{oy4 - 114}"/>')
g.append(f'<g class="p-purple"><path class="ps" style="stroke-width:2.4;fill:none" d="{poly([(ox4 + k * sx4, oy4 - Ls[k] * sy4) for k in range(K + 1)])}"/>'
         + ''.join(f'<circle class="pd" cx="{f(ox4 + k * sx4)}" cy="{f(oy4 - Ls[k] * sy4)}" r="2.4"/>' for k in range(0, 9)) + '</g>')
g.append(text(ox4 + 66, oy4 + 13, 'loss falls with each step k', 'sm', 'middle') + '</g>')
g.append('<g class="f"><g class="p-maroon"><rect class="pd" x="150" y="352" width="340" height="28" rx="6"/></g>'
         + text(320, 371, 'Goal: the line with the lowest loss', 'h', 'middle', ' style="fill:var(--surface)"') + '</g>')
g.append('</svg>'); out['picture'] = ''.join(g)

# ---- B. the algorithm as a flow chart (a recreation of the deck's flow chart) ----
g = ['<svg class="fig big" viewBox="0 0 640 318" role="img" aria-label="Flow chart of batch gradient descent. Start, initialize the parameters, then ask whether the run has converged. If not, compute the gradient, update the parameters and ask again. If so, stop. A note lists three stopping rules.">']
def box(x, y, w, h, col, s, rx=10, fs=14, cls='ink'):
    return f'<g class="{col}"><rect class="pf" x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" style="stroke-width:1.8"/></g>' + fo(x + 4, y, w - 8, h, s, fs, cls)
g.append(box(200, 6, 180, 36, 'p-green', '<b>Start</b>', 18))
g.append('<g class="p-slate">' + arrow(290, 42, 290, 58, 'ps', 2) + '</g>')
g.append(box(200, 60, 180, 44, 'p-blue', r'Initialize \(\theta_0\) (zeros or random)', 10, 13.5))
g.append('<g class="p-slate">' + arrow(290, 104, 290, 122, 'ps', 2) + '</g>')
g.append('<g class="f">')
g.append('<g class="p-orange"><path class="pf" d="M290,124 L380,166 L290,208 L200,166 z" style="stroke-width:1.8"/></g>' + fo(224, 146, 132, 40, 'Converged?', 14.5))
g.append('<g class="p-slate">' + arrow(200, 166, 166, 166, 'ps', 2) + text(184, 158, 'no', 'sm', 'middle') + '</g>')
g.append(box(14, 146, 150, 40, 'p-teal', r'Compute \(\nabla L(\theta_t)\)', 10, 14))
g.append('<g class="p-slate">' + arrow(89, 186, 89, 214, 'ps', 2) + '</g>')
g.append(box(14, 216, 150, 44, 'p-purple', r'\(\theta_{t+1} = \theta_t - \eta\,\nabla L(\theta_t)\)', 10, 13))
g.append(f'<g class="p-slate"><path class="ps" style="stroke-width:2;fill:none" d="M14,238 L4,238 L4,130 L270,130"/></g>')
g.append('<g class="p-slate">' + arrow(270, 130, 278, 134, 'ps', 2, 7) + '</g>')
g.append('<g class="p-slate">' + arrow(290, 208, 290, 252, 'ps', 2) + text(302, 236, 'yes', 'sm') + '</g>')
g.append(box(215, 254, 150, 36, 'p-green', '<b>Stop</b>: return \\(\\theta_t\\)', 18, 14))
g.append('</g>')
g.append('<g class="f"><g class="p-gold"><path class="pf" d="M420,92 L616,92 L632,108 L632,238 L420,238 z" style="stroke-width:1.5"/><path class="ps" style="fill:none;stroke-width:1.2" d="M616,92 L616,108 L632,108"/>'
         + text(434, 116, 'Converged when', 'pt h') + '</g>'
         + fo(432, 124, 192, 110, '<ul style="margin:0;padding-left:1.1em;text-align:left"><li>the loss stops falling,</li><li>the gradient is nearly zero, or</li><li>a step budget runs out.</li></ul>', 13.5, 'ink', 'left')
         + '<g class="p-gold"><line class="ps" x1="420" y1="166" x2="380" y2="166" style="stroke-width:1.2;stroke-dasharray:4 4"/></g></g>')
g.append('</svg>'); out['algo'] = ''.join(g)

# ---- C. learning curves for four step sizes ----
etas = [(0.02, 'p-blue'), (0.10, 'p-teal'), (0.15, 'p-gold'), (0.16, 'p-rose')]
KMAX = 60
curves = {e: [loss(CX, CY, w, b) for w, b in gd(CX, CY, W0, B0, e, KMAX)] for e, _ in etas}
lo, hi = 0.3, 60.0
ox, oy, W_, H_ = 70, 266, 400, 244
Xk = lambda k: ox + k / KMAX * W_
Yl = lambda L: oy - (math.log10(min(max(L, lo), hi)) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * H_
g = ['<svg class="fig big" viewBox="0 0 640 300" role="img" aria-label="The loss after each step for four learning rates, on a logarithmic scale. Step size 0.02 falls slowly, 0.10 reaches the minimum quickly, 0.15 also gets there while oscillating, and 0.16 climbs off the chart.">']
g.append(f'<line class="axis" x1="{ox}" y1="{oy}" x2="{ox + W_}" y2="{oy}"/><line class="axis" x1="{ox}" y1="{oy}" x2="{ox}" y2="{oy - H_}"/>')
for v in (0.3, 1, 3, 10, 30):
    yy = Yl(v); g.append(f'<line class="axis" x1="{ox - 4}" y1="{f(yy)}" x2="{ox}" y2="{f(yy)}"/>' + text(ox - 8, yy + 4, f'{v:g}', 'sm', 'end'))
for k in range(0, KMAX + 1, 10): g.append(text(Xk(k), oy + 16, str(k), 'sm', 'middle'))
g.append(text(ox + W_ / 2, oy + 32, 'step k', 'sm', 'middle'))
g.append(M(ox - 46, oy - H_ - 8, r'loss \(L(\theta_k)\)', 'sm', 'start', 12))
g.append(f'<g class="p-slate"><line class="ps" x1="{ox}" y1="{f(Yl(LSTAR))}" x2="{ox + W_}" y2="{f(Yl(LSTAR))}" style="stroke-width:1.2;stroke-dasharray:5 4"/></g>' + M(ox + W_ + 6, Yl(LSTAR) + 5, r'minimum \(L^\star = ' + f'{LSTAR:.2f}' + r'\)', 'sm', 'start', 12))
for j, (e, col) in enumerate(etas):
    Lc = curves[e]; pts = []
    for k, L in enumerate(Lc):
        pts.append((Xk(k), Yl(L)))
        if L > hi: break
    g.append(f'<g class="f"><g class="{col}"><path class="ps" style="stroke-width:2.6;fill:none" d="{poly(pts)}"/>')
    yy = 70 + j * 30
    g.append(f'<line class="ps" x1="{ox + W_ + 16}" y1="{yy}" x2="{ox + W_ + 44}" y2="{yy}" style="stroke-width:3"/>'
             + M(ox + W_ + 52, yy + 5, r'\(\eta = ' + f'{e:.2f}' + r'\)' + (' diverges' if Lc[-1] > Lc[0] else ''), 'pt h', 'start', 14) + '</g></g>')
g.append('</svg>'); out['curves'] = ''.join(g)
nums['curves'] = {f'{e:.2f}': dict(L10=round(curves[e][10], 3), L60=round(curves[e][60], 3)) for e, _ in etas}
nums['curves']['k_within_1pct'] = {f'{e:.2f}': next((k for k, L in enumerate(curves[e]) if L <= 1.01 * LSTAR), None) for e, _ in etas}

# ---- D. the worked example: three steps from (0, 0) toward the least-squares line ----
ex, ey = np.array([1., 2, 3]), np.array([2., 3, 5]); EETA = 0.05
ep = gd(ex, ey, 0.0, 0.0, EETA, 300)
eL = [loss(ex, ey, w, b) for w, b in ep]
ews, ebs = lsq(ex, ey)
k01 = next(k for k, (w, b) in enumerate(ep) if abs(w - ews) < 0.01 and abs(b - ebs) < 0.01)
rows = []
for k in range(4):
    w, b = ep[k]; r = w * ex + b - ey
    rows.append(dict(k=k, w=round(w, 4), b=round(b, 4), L=round(eL[k], 4), r=[round(v, 4) for v in r], sum_r=round(r.sum(), 4), sum_rx=round((r * ex).sum(), 4),
                     gw=round(2 * np.mean(r * ex), 4), gb=round(2 * np.mean(r), 4)))
nums['worked'] = dict(rows=rows, ls=(round(ews, 4), round(ebs, 4), round(loss(ex, ey, ews, ebs), 4)), k_within_001=k01,
                      H_eig=[round(v, 4) for v in np.linalg.eigvalsh(2 / 3 * np.column_stack([ex, np.ones(3)]).T @ np.column_stack([ex, np.ones(3)]))])
g = ['<svg class="fig big" viewBox="0 0 640 286" role="img" aria-label="Three points and the lines of the first three gradient-descent steps, starting from the flat line at zero and turning toward the dashed least-squares line. A table lists w, b and the loss after each step.">']
ox, oy, sx, sy = 46, 262, 62, 44
P = lambda X, Y: (ox + X * sx, oy - Y * sy)
g.append(f'<line class="axis" x1="{ox}" y1="{oy}" x2="{ox + 3.8 * sx}" y2="{oy}"/><line class="axis" x1="{ox}" y1="{oy}" x2="{ox}" y2="{oy - 5.6 * sy}"/>')
for v in (1, 2, 3): g.append(text(P(v, 0)[0], oy + 16, str(v), 'sm', 'middle'))
for v in (1, 2, 3, 4, 5): g.append(text(ox - 8, P(0, v)[1] + 4, str(v), 'sm', 'end'))
cols = ['p-slate', 'p-blue', 'p-teal', 'p-purple']
(a1, b1), (a2, b2) = P(0, ebs), P(3.4, ews * 3.4 + ebs)
lsline = f'<g class="p-green"><line class="ps" x1="{f(a1)}" y1="{f(b1)}" x2="{f(a2)}" y2="{f(b2)}" style="stroke-width:2.4;stroke-dasharray:7 5"/>' + text(a2 - 2, b2 - 8, 'least squares', 'pt sm', 'end') + '</g>'   # revealed with the LS row
steplines = []
for k in range(4):
    w, b = ep[k]; (a1, b1), (a2, b2) = P(0, b), P(3.4, w * 3.4 + b)
    steplines.append(f'<g class="{cols[k]}"><line class="ps" x1="{f(a1)}" y1="{f(b1)}" x2="{f(a2)}" y2="{f(b2)}" style="stroke-width:2.6"/>' + text(a2 + 4, b2 + 4, f'k = {k}', 'pt sm') + '</g>')
g.append('<g class="p-orange">' + ''.join(f'<circle class="pd" cx="{f(P(a, c)[0])}" cy="{f(P(a, c)[1])}" r="6"/>' for a, c in zip(ex, ey)) + '</g>')
tx = 352; hdr = [(tx, 'step k'), (tx + 62, 'w'), (tx + 142, 'b'), (tx + 222, 'loss L')]
for x0, h in hdr: g.append(text(x0, 34, h, 'h'))
g.append(f'<line class="axis" x1="{tx - 6}" y1="42" x2="{tx + 284}" y2="42"/>')
for k in range(4):
    yy = 70 + k * 36; w, b = ep[k]
    g.append(f'<g class="f">' + steplines[k] + f'<g class="{cols[k]}"><rect class="pf" x="{tx - 6}" y="{yy - 22}" width="290" height="30" rx="7" style="stroke-width:0;fill-opacity:.5"/>' + text(tx + 16, yy, str(k), 'pt h', 'middle') + '</g>'
             + text(tx + 62, yy, f'{w:.4f}') + text(tx + 142, yy, f'{b:.4f}') + text(tx + 222, yy, f'{eL[k]:.4f}') + '</g>')
yy = 70 + 4 * 36 + 8
g.append(f'<g class="f">' + lsline + f'<g class="p-green"><rect class="pf" x="{tx - 6}" y="{yy - 22}" width="290" height="30" rx="7" style="stroke-width:1.2"/>' + text(tx + 16, yy, 'LS', 'pt h', 'middle') + '</g>'
         + text(tx + 62, yy, f'{ews:.4f}') + text(tx + 142, yy, f'{ebs:.4f}') + text(tx + 222, yy, f'{loss(ex, ey, ews, ebs):.4f}') + '</g>')
g.append('</svg>'); out['iters'] = ''.join(g)

# ---- E. least squares versus gradient descent (from the deck's comparison table) ----
pairs = [('table', 'One formula, exact answer', 'cycle', 'Many small steps, stop when close'),
         ('gear', r'Solves with \(X^\top X\): about \(nd^2 + d^3\) work', 'bars', r'About \(nd\) work per step, no matrix to invert'),
         ('dbx', 'Needs all the data at once', 'wave', 'Can stream the data in batches'),
         ('scale', 'Squared error and linear models only', 'net', 'Any differentiable loss and model')]
g = ['<svg class="fig big" viewBox="0 0 640 286" role="img" aria-label="Least squares compared with gradient descent in four rows: exact formula versus iterative steps; a matrix to invert versus cheap steps; all data at once versus streaming; linear models only versus any differentiable model.">']
g.append('<g class="p-gold"><rect class="pd" x="10" y="6" width="300" height="34" rx="8"/></g>' + text(160, 29, 'Least squares (Section 4.1)', 'h', 'middle', ' style="fill:var(--surface)"'))
g.append('<g class="p-blue"><rect class="pd" x="330" y="6" width="300" height="34" rx="8"/></g>' + text(480, 29, 'Gradient descent', 'h', 'middle', ' style="fill:var(--surface)"'))
for i, (i1, t1, i2, t2) in enumerate(pairs):
    yy = 50 + i * 58
    g.append('<g class="f">')
    g.append(f'<g class="p-gold"><rect class="pf" x="10" y="{yy}" width="300" height="50" rx="9" style="stroke-width:1.2"/>' + icon(i1, 20, yy + 13, 1.0) + '</g>' + fo(52, yy, 252, 50, t1, 14, 'ink', 'left'))
    g.append(f'<g class="p-blue"><rect class="pf" x="330" y="{yy}" width="300" height="50" rx="9" style="stroke-width:1.2"/>' + icon(i2, 340, yy + 13, 1.0) + '</g>' + fo(372, yy, 252, 50, t2, 14, 'ink', 'left'))
    g.append('</g>')
g.append('</svg>'); out['versus'] = ''.join(g)

# ---- F. the three variants: how many examples feed one step ----
rng = np.random.default_rng(3)
pts = rng.uniform(0, 1, (12, 2)); pts = pts[np.argsort(pts[:, 0])]
g = ['<svg class="fig big" viewBox="0 0 640 230" role="img" aria-label="Three panels of the same twelve points. Batch gradient descent uses all twelve for one step, stochastic gradient descent uses one, and mini-batch gradient descent uses a small group of four.">']
variants = [('p-blue', 'Batch', 'all n examples per step', list(range(12))), ('p-rose', 'Stochastic', 'one example per step', [7]),
            ('p-teal', 'Mini-batch', 'a batch of B examples per step', [1, 4, 8, 10])]
for j, (col, name, sub, used) in enumerate(variants):
    x0 = 8 + j * 212
    g.append(f'<g class="f"><g class="{col}"><rect class="pf" x="{x0}" y="6" width="200" height="216" rx="12" style="stroke-width:1.4;fill-opacity:.3"/>' + text(x0 + 100, 30, name, 'pt h', 'middle') + '</g>')
    g.append(text(x0 + 100, 48, sub, 'sm', 'middle'))
    for i, (u, v) in enumerate(pts):
        cx, cy = x0 + 24 + u * 152, 200 - v * 130
        if i in used: g.append(f'<g class="{col}"><circle class="pd" cx="{f(cx)}" cy="{f(cy)}" r="7"/></g>')
        else: g.append(f'<circle cx="{f(cx)}" cy="{f(cy)}" r="6" style="fill:none;stroke:var(--ink-2);stroke-width:1.3;opacity:.55"/>')
    g.append('</g>')
g.append('</svg>'); out['variants'] = ''.join(g)

# ---- D2. worked examples for steps 2 and 3 (HTML, every number from the run above) ----
def ex_html(k):
    w, b = ep[k - 1]; r = w * ex + b - ey; yh = w * ex + b
    gw, gb = 2 * np.mean(r * ex), 2 * np.mean(r); w1, b1 = ep[k]
    n4 = lambda v: f'{v:.4f}' if abs(v - round(v)) > 5e-5 else f'{v:.0f}'
    sg = lambda v: f'+ {n4(v)}' if v >= 0 else f'- {n4(-v)}'
    terms = '\\) \\(+ '.join(f'({n4(ri)})({xi:g})' for ri, xi in zip(r, ex))
    ordw = {2: 'second', 3: 'third'}[k]
    return (f'<div class="example" data-title="The {ordw} step of gradient descent">\n'
            f'    <div class="ex-prob"><p>Continue the worked example from \\((w_{k-1}, b_{k-1}) = ({n4(w)},\\ {n4(b)})\\) with \\(\\eta = 0.05\\). Compute \\(w_{k}\\) and \\(b_{k}\\).</p></div>\n'
            f'    <div class="ex-sol"><ol class="ex-steps">\n'
            f'      <li><span>Residuals of \\(\\hat y = {n4(w)}x {sg(b)}\\): \\(r = ({n4(r[0])},\\ {n4(r[1])},\\) \\({n4(r[2])}).\\)</span></li>\n'
            f'      <li><span>Slope gradient: \\(\\frac23\\bigl[{terms}\\bigr]\\) \\(= \\frac23({n4(np.sum(r * ex))}) = {n4(gw)}.\\)</span></li>\n'
            f'      <li><span>Intercept gradient: \\(\\frac23({n4(np.sum(r))}) = {n4(gb)}.\\)</span></li>\n'
            f'      <li><span>Step: \\(w_{k} = {n4(w)} - 0.05({n4(gw)})\\) \\(= {n4(w1)},\\) \\(b_{k} = {n4(b)} - 0.05({n4(gb)})\\) \\(= {n4(b1)}.\\)</span></li>\n'
            f'    </ol>\n'
            f'    <p class="ex-ans">\\(w_{k} = {n4(w1)},\\ b_{k} = {n4(b1)}\\). The loss falls from {n4(eL[k - 1])} to {n4(eL[k])}.</p></div>\n'
            f'  </div>\n  <p class="notes-only">The predictions at the start of this step are \\(\\hat y = ({",\\ ".join(n4(v) for v in yh)})\\) for \\(x = 1, 2, 3\\).</p>')
out['ex2'], out['ex3'] = ex_html(2), ex_html(3)

# ---- D3. one run, three views (a recreation of the deck's slide 51): bowl, contour map, loss per step ----
KL = 10
pl = ep[:KL + 1]; Lk = eL[:KL + 1]
Hm = 2 / 3 * np.column_stack([ex, np.ones(3)]).T @ np.column_stack([ex, np.ones(3)])
def stepcol(k):   # green -> gold -> rose, theme-aware through the palette tokens
    t = k / KL
    return (f'color-mix(in srgb, var(--p-gold) {t * 200:.0f}%, var(--p-green))' if t <= 0.5
            else f'color-mix(in srgb, var(--p-rose) {(t - 0.5) * 200:.0f}%, var(--p-gold))')
VW0, VW1, VB0, VB1 = -0.3, 2.0, -0.7, 1.3
g = ['<svg class="fig big xl" viewBox="0 0 640 372" role="img" aria-label="One run of gradient descent on the worked example, seen three ways. Top left: the loss surface, a long narrow trough, with the first ten steps as colored dots running down into it. Top right: the same steps on the contour map, from green at the start to red at step ten. Bottom: the loss at each step, falling steeply for three steps and then flattening, with the dots in the same colors.">']
# top right: contour map
mx0, my0, mw, mh = 372, 14, 256, 196
MX = lambda w: mx0 + (w - VW0) / (VW1 - VW0) * mw
MY = lambda b: my0 + mh - (b - VB0) / (VB1 - VB0) * mh
evals, evecs = np.linalg.eigh(Hm); ws_, bs_ = ews, ebs; LS = loss(ex, ey, ews, ebs)
g.append(f'<clipPath id="c42-lc-clip"><rect x="{mx0}" y="{my0}" width="{mw}" height="{mh}"/></clipPath>')
g.append(f'<g clip-path="url(#c42-lc-clip)"><g class="p-blue"><rect class="pf" x="{mx0}" y="{my0}" width="{mw}" height="{mh}" style="stroke-width:0;fill-opacity:.9"/>')
levels = [20, 12, 6, 3, 1.4, 0.6, 0.25, 0.08]
for j, c in enumerate(levels):
    th = np.linspace(0, 2 * np.pi, 160)
    pts = [(ws_ + sum(evecs[0, i] * math.sqrt(2 * c / evals[i]) * (math.cos(t) if i == 0 else math.sin(t)) for i in range(2)),
            bs_ + sum(evecs[1, i] * math.sqrt(2 * c / evals[i]) * (math.cos(t) if i == 0 else math.sin(t)) for i in range(2))) for t in th]
    g.append(f'<path d="{poly([(MX(a), MY(bb)) for a, bb in pts])} z" style="fill:var(--surface);fill-opacity:{0.28 + 0.09 * j:.2f};stroke:var(--ink-2);stroke-width:.8;stroke-opacity:.6"/>')
g.append('</g></g>')
g.append(f'<rect x="{mx0}" y="{my0}" width="{mw}" height="{mh}" style="fill:none;stroke:var(--line)"/>')
for v in (0, 1, 2): g.append(text(MX(v), my0 + mh + 15, str(v), 'sm', 'middle'))
for v in (-0.5, 0, 0.5, 1): g.append(text(mx0 - 6, MY(v) + 4, f'{v:g}', 'sm', 'end'))
g.append(M(mx0 + mw + 4, my0 + mh - 8, r'\(w\)', 'sm', 'start', 13) + M(mx0 - 30, my0 - 2, r'\(b\)', 'sm', 'start', 13))
g.append('<g style="stroke:var(--ink);stroke-width:1.6;fill:none">' + f'<path d="{poly([(MX(a), MY(bb)) for a, bb in pl])}"/></g>')
for k, (a, bb) in enumerate(pl):
    g.append(f'<circle cx="{f(MX(a))}" cy="{f(MY(bb))}" r="{5.5 if k < 4 else 4.2}" style="fill:{stepcol(k)};stroke:var(--ink);stroke-width:.8"/>')
g.append(f'<g class="p-slate"><path class="ps" style="stroke-width:2" d="M{f(MX(ws_) - 5)},{f(MY(bs_) - 5)} L{f(MX(ws_) + 5)},{f(MY(bs_) + 5)} M{f(MX(ws_) + 5)},{f(MY(bs_) - 5)} L{f(MX(ws_) - 5)},{f(MY(bs_) + 5)}"/></g>')
g.append(text(MX(pl[0][0]) + 8, MY(pl[0][1]) + 16, 'start', 'sm'))
# top left: the loss surface as a wireframe, the same steps as dots on it
ZMAX = 16.0
def P3(w, b, z):
    u = (w - VW0) / (VW1 - VW0) * 2 - 1; v = (b - VB0) / (VB1 - VB0) * 2 - 1
    return 172 + 112 * u - 70 * v, 190 + 24 * u + 20 * v - min(z, ZMAX) / ZMAX * 128
fl = [P3(VW0, VB0, 0), P3(VW1, VB0, 0), P3(VW1, VB1, 0), P3(VW0, VB1, 0)]
g.append(f'<path d="{poly(fl)} z" style="fill:var(--sunk);stroke:var(--line);stroke-width:1"/>')
lines = []
for a in np.linspace(VW0, VW1, 13):
    seg = []
    for bb in np.linspace(VB0, VB1, 60):
        z = loss(ex, ey, a, bb)
        if z <= ZMAX: seg.append(P3(a, bb, z))
        elif seg: lines.append(seg); seg = []
    if seg: lines.append(seg)
for bb in np.linspace(VB0, VB1, 11):
    seg = []
    for a in np.linspace(VW0, VW1, 60):
        z = loss(ex, ey, a, bb)
        if z <= ZMAX: seg.append(P3(a, bb, z))
        elif seg: lines.append(seg); seg = []
    if seg: lines.append(seg)
g.append('<g style="fill:none;stroke:var(--ink-2);stroke-width:.8;opacity:.55">' + ''.join(f'<path d="{poly(sg_)}"/>' for sg_ in lines if len(sg_) > 1) + '</g>')
g.append('<g style="stroke:var(--ink);stroke-width:1.4;fill:none">' + f'<path d="{poly([P3(a, bb, loss(ex, ey, a, bb)) for a, bb in pl])}"/></g>')
for k, (a, bb) in enumerate(pl):
    X_, Y_ = P3(a, bb, loss(ex, ey, a, bb)); g.append(f'<circle cx="{f(X_)}" cy="{f(Y_)}" r="{5 if k < 4 else 3.8}" style="fill:{stepcol(k)};stroke:var(--ink);stroke-width:.8"/>')
g.append(M(8, 12, r'loss surface \(L(w, b)\)', 'sm', 'start', 13))
g.append(M(mx0, my0 - 22 + 6, r'contour map', 'sm', 'start', 13) if False else '')
fw = P3((VW0 + VW1) / 2, VB0, 0); fb = P3(VW0, (VB0 + VB1) / 2, 0)
g.append(M(fw[0] + 4, fw[1] + 2, r'\(w\)', 'sm', 'start', 13) + M(fb[0] - 22, fb[1] - 4, r'\(b\)', 'sm', 'start', 13))
# bottom: the loss per step
g.append('<g class="f">')
ox, oy, W_, H_ = 70, 350, 520, 88
Xk = lambda k: ox + k / KL * W_; Yk = lambda L: oy - L / eL[0] * H_
g.append(f'<line class="axis" x1="{ox}" y1="{oy}" x2="{ox + W_ + 10}" y2="{oy}"/><line class="axis" x1="{ox}" y1="{oy}" x2="{ox}" y2="{oy - H_ - 6}"/>')
for k in range(0, KL + 1, 2): g.append(text(Xk(k), oy + 15, str(k), 'sm', 'middle'))
for v in (0, 5, 10): g.append(text(ox - 6, Yk(v) + 4, str(v), 'sm', 'end'))
g.append(M(ox + W_ + 14, oy + 6, r'step \(k\)', 'sm', 'start', 13) + M(ox + 14, oy - H_ - 14, r'loss \(L(w_k, b_k)\)', 'sm', 'start', 13))
g.append(f'<g class="p-slate"><line class="ps" x1="{ox}" y1="{f(Yk(LS))}" x2="{ox + W_}" y2="{f(Yk(LS))}" style="stroke-width:1.1;stroke-dasharray:5 4"/></g>')
g.append('<g style="stroke:var(--ink);stroke-width:1.8;fill:none">' + f'<path d="{poly([(Xk(k), Yk(L)) for k, L in enumerate(Lk)])}"/></g>')
for k, L in enumerate(Lk): g.append(f'<circle cx="{f(Xk(k))}" cy="{f(Yk(L))}" r="5.5" style="fill:{stepcol(k)};stroke:var(--ink);stroke-width:.8"/>')
g.append(M(Xk(1) + 10, Yk(Lk[1]) - 4, f'{Lk[1]:.2f}', 'sm', 'start', 12) + M(Xk(0) + 10, Yk(Lk[0]) + 2, f'{Lk[0]:.2f}', 'sm', 'start', 12))
g.append('</g></svg>'); out['lcurve'] = ''.join(g)
nums['lcurve'] = dict(L=[round(v, 4) for v in Lk], w=[round(a, 4) for a, _ in pl], b=[round(bb, 4) for _, bb in pl], Lstar=round(LS, 4))

# ---- D4. random search in many dimensions: the best of P random directions vs the steepest one ----
rs = np.random.default_rng(5)
def best_cos(d, P, trials=4000):
    u = rs.normal(size=(trials, P, d)) if d * P * trials < 4e7 else None
    if u is None:
        out_ = []
        for _ in range(trials):
            v = rs.normal(size=(P, d)); out_.append(np.max(v[:, 0] / np.linalg.norm(v, axis=1)))
        return float(np.mean(out_))
    return float(np.mean(np.max(u[:, :, 0] / np.linalg.norm(u, axis=2), axis=1)))
nums['search_cos'] = {f'd={d}': round(best_cos(d, 8, 2000 if d > 100 else 4000), 3) for d in (2, 10, 100, 1000)}

# ---- data for the c4gdsync animation (one parameter, model y = theta x) ----
rng = np.random.default_rng(11)
sxs = np.sort(rng.uniform(0.03, 0.95, 20)); sys_ = 1.9 * sxs + rng.normal(0, 0.13, 20)
sxs, sys_ = np.round(sxs, 3), np.round(sys_, 3)   # the widget uses these rounded values
th_star = float(np.sum(sxs * sys_) / np.sum(sxs ** 2)); curv = float(2 * np.mean(sxs ** 2))
nums['sync'] = dict(theta_star=round(th_star, 4), L_star=round(float(np.mean((th_star * sxs - sys_) ** 2)), 4), curvature=round(curv, 4), limit=round(2 / curv, 3),
                    xs=[round(v, 3) for v in sxs], ys=[round(v, 3) for v in sys_])

# ---- D5. random search pictured (a recreation of the deck's slide 47): a bowl above its contour map ----
# A generic bowl J(w) = w1^2 + 2 w2^2; from each point try 5 random directions of length 1, keep the best.
Jb = lambda u, v: u * u + 2 * v * v
rng = np.random.default_rng(15); RA = 1.0; wq = np.array([-2.8, 0.5]); rpath, rcands = [wq], []
for s_ in range(2):
    ph = rng.uniform(0, 2 * np.pi, 5); C = wq + RA * np.column_stack([np.cos(ph), np.sin(ph)])
    Js = [Jb(*c) for c in C]; i = int(np.argmin(Js)); assert Js[i] < Jb(*wq)
    rcands.append((C, i)); wq = C[i]; rpath.append(wq)
nums['rspic'] = dict(J=[round(Jb(*q), 2) for q in rpath], downhill=[int(sum(Jb(*c) < Jb(*q) for c in C)) for (C, _), q in zip(rcands, rpath)])
CXp, CYp, GAP, HZ = 280, 304, 74, 10.5
PL = lambda u, v: (CXp + 54 * u + 30 * v, CYp - 24 * v)              # point on the floor (the contour map)
PB = lambda u, v: (PL(u, v)[0], PL(u, v)[1] - GAP - HZ * Jb(u, v))   # point on the bowl above it
pth = lambda pts: 'M' + ' L'.join(f'{f(a)},{f(b)}' for a, b in pts)
ring = lambda J, P: [P(math.sqrt(J) * math.cos(t), math.sqrt(J / 2) * math.sin(t)) for t in np.linspace(0, 2 * np.pi, 73)]
g = ['<svg class="fig big xl" viewBox="0 0 640 376" role="img" aria-label="A bowl-shaped loss surface floats above its contour map. On the map, three points w0, w1 and w2 move toward the centre. Around each of the first two, dotted arrows show five random directions that were tried and a solid arrow shows the one that was kept, the one with the lowest loss.">']
# the floor and its filled contours
g.append('<path d="' + pth([PL(-3.9, -2.5), PL(3.9, -2.5), PL(3.9, 2.5), PL(-3.9, 2.5)]) + ' z" style="fill:var(--surface);stroke:var(--ink-2);stroke-width:1"/>')
g.append('<g class="p-blue">' + ''.join(f'<path class="pf" d="{pth(ring(J, PL))} z" style="fill-opacity:.38;stroke-width:.8"/>' for J in (9, 6, 3.6, 1.8, 0.6, 0.15)) + '</g>')
# the bowl: rings of equal loss and meridians
mesh = [pth(ring(J, PB)) for J in (0.25, 1, 2.25, 4, 6.25, 9)]
for t in np.linspace(0, 2 * np.pi, 17)[:-1]:
    mesh.append(pth([PB(r * math.cos(t), r * math.sin(t) / math.sqrt(2)) for r in np.linspace(0, 3, 13)]))
g.append('<g style="fill:none;stroke:var(--ink-2);stroke-width:.8;opacity:.75">' + ''.join(f'<path d="{d}"/>' for d in mesh) + '</g>')
# the minimum: from the bottom of the bowl down to the centre of the map
(xb, yb), (xm, ym) = PB(0, 0), PL(0, 0)
g.append('<g class="p-slate">' + arrow(xb, yb, xm, ym - 3, 'ps', 1.4, 7) + '</g>' + text(xb + 8, (yb + ym) / 2 - 4, 'minimum', 'sm'))
g.append(M(PB(-3, 0)[0] - 8, PB(-3, 0)[1] - 18, r'\(J(\mathbf{w})\)', 'lbl', 'end', 19))
# the search on the floor: tried directions (dotted), the kept one (solid), and the same points on the bowl
pc = ['p-green', 'p-gold', 'p-rose']
def karrow(x1, y1, x2, y2, head=9):   # the kept direction, in ink
    dx, dy = x2 - x1, y2 - y1; L = math.hypot(dx, dy); ux, uy = dx / L, dy / L
    bx, by = x2 - ux * head, y2 - uy * head; px, py = -uy * head * 0.45, ux * head * 0.45
    return (f'<line x1="{f(x1)}" y1="{f(y1)}" x2="{f(bx)}" y2="{f(by)}" style="stroke:var(--ink);stroke-width:2.4"/>'
            f'<path d="M{f(x2)},{f(y2)} L{f(bx+px)},{f(by+py)} L{f(bx-px)},{f(by-py)} z" style="fill:var(--ink)"/>')
for k, (C, i) in enumerate(rcands):
    q = rpath[k]; x0, y0 = PL(*q)
    g.append('<g class="p-slate"><path class="ps" d="' + pth([PL(q[0] + RA * math.cos(t), q[1] + RA * math.sin(t)) for t in np.linspace(0, 2 * np.pi, 49)]) + ' z" style="fill:none;stroke-width:.8;opacity:.6"/>')
    for j, c in enumerate(C):
        if j != i: g.append(f'<line class="ps" x1="{f(x0)}" y1="{f(y0)}" x2="{f(PL(*c)[0])}" y2="{f(PL(*c)[1])}" style="stroke-width:1.3;stroke-dasharray:2 3"/>')
    g.append('</g>' + karrow(x0, y0, *PL(*C[i])))
for k, q in enumerate(rpath):
    (x0, y0), (x1, y1) = PL(*q), PB(*q)
    g.append(f'<g class="{pc[k]}"><circle class="pd" cx="{f(x0)}" cy="{f(y0)}" r="5.5" style="stroke:var(--ink);stroke-width:.8"/><circle class="pd" cx="{f(x1)}" cy="{f(y1)}" r="4.5" style="stroke:var(--ink);stroke-width:.8"/></g>')
    g.append(M(x0, y0 - 30, rf'\(\mathbf{{w}}^{k}\)', 'h', 'middle', 15))
# legend
lx, ly = 488, 112
g.append('<g class="p-slate">' + f'<line class="ps" x1="{lx}" y1="{ly}" x2="{lx + 38}" y2="{ly}" style="stroke-width:1.3;stroke-dasharray:2 3"/>' + '</g>' + text(lx + 48, ly + 5, 'direction tried', 'sm'))
g.append(karrow(lx, ly + 28, lx + 38, ly + 28) + text(lx + 48, ly + 33, 'direction kept', 'sm'))
g.append(text(lx, ly + 62, 'step length 1', 'sm') + text(lx, ly + 80, '5 directions per step', 'sm'))
g.append('</svg>'); out['rspic'] = ''.join(g)

json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig42.json'), 'w'))
print(json.dumps(nums, indent=1))
