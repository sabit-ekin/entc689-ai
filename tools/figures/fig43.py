"""Section 4.3 figures (Chapter 1 layout), recreated from the Supervised ML deck (slides 60-81) with computed data:
logistic regression in one picture, the model as a neuron, likelihood as a product of bars, the training loop,
the boundary with two features, two classes or many, softmax step by step, one-hot labels, the matrix shapes,
four classes and four regions, and binary versus multiclass. Every number is computed here.
    cd tools/figures && uv run --no-project --python 3.12 --with numpy==1.26.4 python fig43.py
Writes fig43.json (SVG strings and HTML snippets) and prints the numbers quoted in the section text."""
import json, math, os, sys
import numpy as np
from svgkit import f, arrow, text, tex as M
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'site', 'py'))
from course import two_classes, blobs
out, nums = {}, {}
C0, C1 = 'p-rose', 'p-blue'                      # class 0 / class 1 everywhere in this section
KC = ['p-rose', 'p-blue', 'p-gold', 'p-teal']    # classes of the multiclass figures

def fo(x, y, w, h, content, fs=14, cls='ink', align='center'):
    return (f'<foreignObject x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}"><div xmlns="http://www.w3.org/1999/xhtml" class="fo {cls}" '
            f'style="font-size:{fs}px;text-align:{align};height:100%;display:flex;flex-direction:column;justify-content:center;line-height:1.25"><div style="white-space:normal">{content}</div></div></foreignObject>')
def poly(pts): return 'M' + ' L'.join(f'{f(a)},{f(b)}' for a, b in pts)
def panel(x0, y0, w, h, col, title):
    return (f'<g class="{col}"><rect class="pf" x="{x0}" y="{y0}" width="{w}" height="{h}" rx="12" style="stroke-width:1.4;fill-opacity:.35"/>'
            + text(x0 + 12, y0 + 22, title, 'pt h') + '</g>')
def box(x, y, w, h, col, s, rx=10, fs=14, cls='ink', sw=1.8):
    return f'<g class="{col}"><rect class="pf" x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="{rx}" style="stroke-width:{sw}"/></g>' + fo(x + 4, y, w - 8, h, s, fs, cls)
def dots(pts, r=3.2):
    return ''.join(f'<circle class="pd" cx="{f(a)}" cy="{f(b)}" r="{r}"/>' for a, b in pts)
sig = lambda z: 1 / (1 + np.exp(-z))

# ---------- the 1-D data of the c4sigmoid widget (widgets-ch04a.js points1d), ported bit for bit ----------
def mulberry32(a):
    st = [a & 0xFFFFFFFF]
    def r():
        a = st[0] = (st[0] + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((a ^ (a >> 15)) * (1 | a)) & 0xFFFFFFFF
        t = ((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ t
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296
    return r
def points1d():
    r = mulberry32(3); xs, cs = [], []
    for i in range(24):
        c = i % 2; u, v = 1 - r(), r()
        g = math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v)
        xs.append(min(4.6, max(-4.6, (1.1 if c else -1.1) + 1.4 * g))); cs.append(c)
    return np.array(xs), np.array(cs, float)
X1, Y1 = points1d()
assert abs(X1[0] - 1.0689) < 1e-4 and abs(X1[23] + 0.3082) < 1e-4, 'points1d port differs from widgets-ch04a.js'
def logloss(x, y, w, b):
    z = w * x + b; return float(np.mean(np.logaddexp(0, -z) * y + np.logaddexp(0, z) * (1 - y)))
def newton1d(x, y):
    w = b = 0.0
    for _ in range(60):
        p = sig(w * x + b); e = p - y; v = p * (1 - p)
        g = np.array([np.sum(e * x), np.sum(e)]); H = np.array([[np.sum(v * x * x), np.sum(v * x)], [np.sum(v * x), np.sum(v)]])
        d = np.linalg.solve(H, g); w, b = w - d[0], b - d[1]
        if abs(d).sum() < 1e-12: break
    return w, b
WB, BB = newton1d(X1, Y1); LB = logloss(X1, Y1, WB, BB)
gW = np.mean((sig(WB * X1 + BB) - Y1) * X1)
acc1 = float(np.mean(((WB * X1 + BB) >= 0) == (Y1 == 1)))
nums['fit1d'] = dict(w=round(WB, 4), b=round(BB, 4), loss=round(LB, 4), boundary=round(-BB / WB, 3), acc=round(acc1, 3), grad=float(f'{gW:.1e}'))

# ---- A. logistic regression in one picture (a recreation of the deck's infographic, slide 63) ----
g = ['<svg class="fig big xl" viewBox="0 0 640 384" role="img" aria-label="Logistic regression in four panels. One: points labeled 0 and 1 along one feature. Two: a straight score z = w x + b that crosses zero at the boundary. Three: the sigmoid turns the score into a probability between 0 and 1. Four: a threshold at one half turns the probability into a class.">']
XL, XR = -4.2, 4.2
def pnl(x0, y0, ymin, ymax, w=270, h=108):
    sx = w / (XR - XL); sy = h / (ymax - ymin)
    return lambda X, Y: (x0 + (X - XL) * sx, y0 + h - (Y - ymin) * sy)
xb = -BB / WB; xs = np.linspace(XL, XR, 120)
# panel 1
g.append('<g class="f">' + panel(8, 6, 306, 168, 'p-slate', '1 · Labeled data'))
P = pnl(30, 40, -0.15, 1.15)
g.append(f'<line class="axis" x1="{f(P(XL,0)[0])}" y1="{f(P(XL,0)[1])}" x2="{f(P(XR,0)[0])}" y2="{f(P(XR,0)[1])}"/><line class="axis" x1="{f(P(XL,1)[0])}" y1="{f(P(XL,1)[1])}" x2="{f(P(XR,1)[0])}" y2="{f(P(XR,1)[1])}" style="stroke-dasharray:3 4"/>')
g.append(f'<g class="{C0}">' + dots([P(a, 0) for a, c in zip(X1, Y1) if c == 0]) + text(P(XL, 0)[0] + 2, P(XL, 0)[1] - 8, 'y = 0', 'pt sm') + '</g>')
g.append(f'<g class="{C1}">' + dots([P(a, 1) for a, c in zip(X1, Y1) if c == 1]) + text(P(XR, 1)[0] - 2, P(XR, 1)[1] + 18, 'y = 1', 'pt sm', 'end') + '</g>')
g.append(text(P(XR, 0)[0], P(XR, 0)[1] + 20, 'feature x', 'sm', 'end') + '</g>')
# panel 2
g.append('<g class="f">' + panel(326, 6, 306, 168, 'p-teal', '2 · A score: a straight line'))
zmax = 7.2; P = pnl(348, 40, -zmax, zmax)
g.append(f'<line class="axis" x1="{f(P(XL,0)[0])}" y1="{f(P(XL,0)[1])}" x2="{f(P(XR,0)[0])}" y2="{f(P(XR,0)[1])}"/>')
g.append('<g class="p-teal"><path class="ps" style="stroke-width:2.6;fill:none" d="' + poly([P(a, WB * a + BB) for a in (XL, XR)]) + '"/></g>')
g.append(f'<g class="{C0}">' + dots([P(a, WB * a + BB) for a, c in zip(X1, Y1) if c == 0], 2.8) + '</g><g class="' + C1 + '">' + dots([P(a, WB * a + BB) for a, c in zip(X1, Y1) if c == 1], 2.8) + '</g>')
bx, by = P(xb, 0)
g.append(f'<circle cx="{f(bx)}" cy="{f(by)}" r="4.5" style="fill:var(--surface);stroke:var(--ink);stroke-width:1.6"/>' + text(bx + 8, by + 16, 'z = 0', 'sm'))
g.append(M(P(XL, 0)[0] + 4, P(XL, 6)[1] + 6, r'\(z = wx + b\)', 'ink', 'start', 13))
g.append(text(P(XR, -5)[0], P(XR, -5)[1], 'z &lt; 0 left, z &gt; 0 right', 'sm', 'end') + '</g>')
# panel 3
g.append('<g class="f">' + panel(8, 184, 306, 160, 'p-purple', '3 · The sigmoid: a probability'))
P = pnl(30, 214, -0.1, 1.1, 270, 104)
g.append(f'<line class="axis" x1="{f(P(XL,0)[0])}" y1="{f(P(XL,0)[1])}" x2="{f(P(XR,0)[0])}" y2="{f(P(XR,0)[1])}"/><line class="axis" x1="{f(P(XL,0.5)[0])}" y1="{f(P(XL,0.5)[1])}" x2="{f(P(XR,0.5)[0])}" y2="{f(P(XR,0.5)[1])}" style="stroke-dasharray:3 4"/>')
g.append(f'<g class="{C0}">' + dots([P(a, 0) for a, c in zip(X1, Y1) if c == 0], 2.8) + f'</g><g class="{C1}">' + dots([P(a, 1) for a, c in zip(X1, Y1) if c == 1], 2.8) + '</g>')
g.append('<g class="p-purple"><path class="ps" style="stroke-width:2.6;fill:none" d="' + poly([P(a, sig(WB * a + BB)) for a in xs]) + '"/></g>')
g.append(M(P(XL, 0.9)[0] + 2, P(XL, 0.9)[1], r'\(p = \sigma(z)\)', 'ink', 'start', 13) + text(P(XR, 0.5)[0], P(XR, 0.5)[1] - 6, '0.5', 'sm', 'end') + '</g>')
# panel 4
g.append('<g class="f">' + panel(326, 184, 306, 160, 'p-green', '4 · Threshold at 0.5: a class'))
P = pnl(348, 214, -0.1, 1.1, 270, 104)
(xa, ya), (xc, yc) = P(XL, 1.05), P(xb, -0.05); xr_ = P(XR, 0)[0]
g.append(f'<g class="{C0}"><rect class="pf" x="{f(xa)}" y="{f(ya)}" width="{f(xc - xa)}" height="{f(yc - ya)}" style="stroke-width:0;fill-opacity:.8"/></g>'
         f'<g class="{C1}"><rect class="pf" x="{f(xc)}" y="{f(ya)}" width="{f(xr_ - xc)}" height="{f(yc - ya)}" style="stroke-width:0;fill-opacity:.8"/></g>')
g.append(f'<line x1="{f(xc)}" y1="{f(ya)}" x2="{f(xc)}" y2="{f(yc)}" style="stroke:var(--ink);stroke-width:2"/>')
g.append(f'<g class="{C0}">' + dots([P(a, 0.12) for a, c in zip(X1, Y1) if c == 0], 2.8) + text((xa + xc) / 2, ya + 20, 'predict 0', 'pt h', 'middle') + '</g>')
g.append(f'<g class="{C1}">' + dots([P(a, 0.34) for a, c in zip(X1, Y1) if c == 1], 2.8) + text((xc + xr_) / 2, ya + 20, 'predict 1', 'pt h', 'middle') + '</g>')
g.append(text(xc + 6, ya + 44, f'boundary x = {xb:.3f}', 'sm', 'start') + text(xr_, yc + 16, f'{round(acc1 * len(Y1))} of {len(Y1)} points correct', 'sm', 'end') + '</g>')
g.append('<g class="f"><g class="p-maroon"><rect class="pd" x="120" y="352" width="400" height="28" rx="6"/></g>'
         + text(320, 371, 'Fit w and b by minimizing the log loss', 'h', 'middle', ' style="fill:var(--surface)"') + '</g>')
g.append('</svg>'); out['picture'] = ''.join(g)

# ---- B. the model as a neuron (deck slide 69) ----
g = ['<svg class="fig big" viewBox="0 0 640 270" role="img" aria-label="Logistic regression drawn as one neuron. Inputs x1 to xd are multiplied by weights w1 to wd and summed with the bias b into the score z. The sigmoid turns z into the probability p, and a threshold at one half gives the class.">']
ins = [(46, 46, r'\(x_1\)'), (46, 104, r'\(x_2\)'), (46, 214, r'\(x_d\)')]
SX, SY = 268, 130
g.append('<g class="f">')
for (x, y, lab), wl in zip(ins, [r'\(w_1\)', r'\(w_2\)', r'\(w_d\)']):
    g.append(f'<g class="p-teal"><line class="ps" x1="{x + 22}" y1="{y}" x2="{SX - 30}" y2="{SY + (y - SY) * 0.18}" style="stroke-width:2"/></g>')
    mx, my = (x + 22 + SX - 30) / 2, (y + SY + (y - SY) * 0.18) / 2
    g.append(M(mx, my - 4, wl, 'pt', 'middle', 14).replace('class="fo pt"', 'class="fo pt" ').replace('<foreignObject', '<foreignObject class="p-teal"', 1))
    g.append(f'<g class="p-blue"><circle class="pf" cx="{x}" cy="{y}" r="22" style="stroke-width:1.8"/></g>' + fo(x - 22, y - 22, 44, 44, lab, 15))
g.append(text(46, 166, '⋮', 'h', 'middle') + text(46, 262, 'features', 'sm', 'middle') + '</g>')
g.append('<g class="f"><g class="p-gold"><circle class="pf" cx="268" cy="130" r="30" style="stroke-width:2"/></g>' + fo(238, 100, 60, 60, r'\(\Sigma\)', 24))
g.append('<g class="p-gold"><line class="ps" x1="268" y1="200" x2="268" y2="166" style="stroke-width:2"/><path class="pd" d="M268,160 L263.5,169 L272.5,169 z"/><circle class="pf" cx="268" cy="214" r="16" style="stroke-width:1.8"/></g>' + fo(252, 198, 32, 32, r'\(b\)', 15))
g.append(fo(196, 236, 144, 30, r'\(z = \mathbf{w}^\top\mathbf{x} + b\)', 13) + '</g>')
g.append('<g class="f"><g class="p-slate">' + arrow(298, 130, 360, 130, 'ps', 2) + '</g>' + M(329, 120, r'\(z\)', 'ink', 'middle', 14))
g.append('<g class="p-purple"><rect class="pf" x="362" y="100" width="72" height="60" rx="10" style="stroke-width:2"/>'
         '<path class="ps" style="fill:none;stroke-width:2.4" d="M370,150 C392,150 392,110 426,110"/></g>' + fo(350, 166, 96, 34, r'\(p = \sigma(z)\)', 13) + '</g>')
g.append('<g class="f"><g class="p-slate">' + arrow(434, 130, 486, 130, 'ps', 2) + '</g>' + M(460, 120, r'\(p\)', 'ink', 'middle', 14))
g.append(box(488, 104, 66, 52, 'p-green', r'\(p \ge 0.5\)?', 10, 13))
g.append('<g class="p-slate">' + arrow(554, 130, 584, 130, 'ps', 2) + '</g>')
g.append(f'<g class="{C1}"><circle class="pf" cx="608" cy="130" r="22" style="stroke-width:1.8"/></g>' + fo(586, 108, 44, 44, r'\(\hat y\)', 16)
         + fo(560, 160, 80, 34, 'class 0 or 1', 12) + '</g>')
g.append('</svg>'); out['neuron'] = ''.join(g)

# ---- C. likelihood: the probability each point gives its own label (deck slide 68) ----
W0, B0 = 0.5, 2.0                                  # the start of the c4sigmoid widget
order = np.argsort(X1)
def lik_panel(x0, w, b, col, title):
    p = sig(w * X1 + b); own = np.where(Y1 == 1, p, 1 - p); LL = float(np.sum(np.log(own)))
    s = [panel(x0, 6, 306, 312, col, title)]
    P = lambda X, Y: (x0 + 22 + (X - XL) * 262 / (XR - XL), 128 - Y * 82)
    s.append(f'<line class="axis" x1="{f(P(XL,0)[0])}" y1="{f(P(XL,0)[1])}" x2="{f(P(XR,0)[0])}" y2="{f(P(XR,0)[1])}"/><line class="axis" x1="{f(P(XL,1)[0])}" y1="{f(P(XL,1)[1])}" x2="{f(P(XR,1)[0])}" y2="{f(P(XR,1)[1])}" style="stroke-dasharray:3 4"/>')
    s.append(f'<path d="{poly([P(a, sig(w * a + b)) for a in xs])}" style="fill:none;stroke:var(--ink);stroke-width:2.2"/>')
    s.append(f'<g class="{C0}">' + dots([P(a, 0) for a, c in zip(X1, Y1) if c == 0], 2.8) + f'</g><g class="{C1}">' + dots([P(a, 1) for a, c in zip(X1, Y1) if c == 1], 2.8) + '</g>')
    bw = 262 / 24; base = 262
    s.append(f'<line class="axis" x1="{x0 + 22}" y1="{base}" x2="{x0 + 284}" y2="{base}"/><line class="axis" x1="{x0 + 22}" y1="{base - 96}" x2="{x0 + 284}" y2="{base - 96}" style="stroke-dasharray:3 4"/>')
    s.append(text(x0 + 18, base - 92, '1', 'sm', 'end') + text(x0 + 18, base + 4, '0', 'sm', 'end'))
    for j, i in enumerate(order):
        hgt = own[i] * 96; c = C1 if Y1[i] == 1 else C0
        s.append(f'<g class="{c}"><rect class="pd" x="{f(x0 + 22 + j * bw + 1.2)}" y="{f(base - hgt)}" width="{f(bw - 2.4)}" height="{f(hgt)}" rx="1.5"/></g>')
    s.append(text(x0 + 153, base + 18, 'each point: P(its own label)', 'sm', 'middle'))
    s.append(fo(x0 + 10, base + 22, 286, 30, rf'log-likelihood \(= \sum \ln(\text{{bar}}) = {LL:.2f}\)', 13.5))
    return ''.join(s), LL, own
sA, LLa, ownA = lik_panel(8, W0, B0, 'p-orange', 'A poor curve: w = 0.5, b = 2')
sB, LLb, ownB = lik_panel(326, WB, BB, 'p-green', f'The best curve: w = {WB:.2f}, b = {BB:.2f}')
g = ['<svg class="fig big" viewBox="0 0 640 324" role="img" aria-label="Likelihood as a product of bars, for two curves on the same 24 points. Under each curve, one bar per point shows the probability the model gives to that point\'s own label. The poor curve has several short bars and a log-likelihood of ' + f'{LLa:.2f}' + '; the best curve has mostly tall bars and a log-likelihood of ' + f'{LLb:.2f}' + '.">']
g.append('<g class="f">' + sA + '</g><g class="f">' + sB + '</g></svg>'); out['likeli'] = ''.join(g)
nums['likeli'] = dict(LLpoor=round(LLa, 2), LLbest=round(LLb, 2), Lpoor=round(-LLa / 24, 4), Lbest=round(-LLb / 24, 4),
                      Lik_poor=float(f'{math.exp(LLa):.2e}'), Lik_best=float(f'{math.exp(LLb):.2e}'), min_bar_poor=round(float(ownA.min()), 4), min_bar_best=round(float(ownB.min()), 4))

# ---- D. the training loop (deck slide 70) ----
g = ['<svg class="fig big" viewBox="0 0 640 300" role="img" aria-label="The training loop as four boxes in a circle: predict the probabilities, compare them with the labels, compute the gradient, update the weights, and repeat.">']
cards_loop = [(170, 8, 300, 'p-blue', r'<b>1 · Predict</b><br>\(p_i = \sigma(\mathbf{w}^\top\mathbf{x}_i + b)\)'),
              (420, 112, 210, 'p-rose', r'<b>2 · Compare</b><br>error \(p_i - y_i\)'),
              (170, 216, 300, 'p-gold', r'<b>3 · Gradient</b><br>\(\nabla_{\mathbf{w}} L = \frac1n\sum_i (p_i - y_i)\,\mathbf{x}_i\)'),
              (10, 112, 210, 'p-purple', r'<b>4 · Update</b><br>\(\mathbf{w} \leftarrow \mathbf{w} - \eta\,\nabla_{\mathbf{w}} L\)')]
arrs = [((470, 60), (545, 108), (530, 62)), ((545, 192), (470, 246), (532, 240)), ((170, 246), (95, 192), (108, 240)), ((95, 108), (170, 60), (108, 62))]
def carc(p, q, c):
    (x1, y1), (x2, y2), (cx, cy) = p, q, c
    L = math.hypot(x2 - cx, y2 - cy); ux, uy = (x2 - cx) / L, (y2 - cy) / L; bx_, by_ = x2 - 10 * ux, y2 - 10 * uy
    return (f'<g class="p-slate"><path class="ps" d="M{x1},{y1} Q{cx},{cy} {f(bx_)},{f(by_)}" style="fill:none;stroke-width:2.2"/>'
            f'<path class="pd" d="M{x2},{y2} L{f(bx_ - 4.5 * uy)},{f(by_ + 4.5 * ux)} L{f(bx_ + 4.5 * uy)},{f(by_ - 4.5 * ux)} z"/></g>')
for i, (x, y, w_, col, s_) in enumerate(cards_loop):
    g.append('<g class="f">' + (carc(*arrs[i - 1]) if i else '') + box(x, y, w_, 76, col, s_, 12, 14.5) + '</g>')
g.append('<g class="f">' + carc(*arrs[3]) + fo(230, 112, 180, 76, 'repeat until the loss stops falling', 14.5, 'ink2') + '</g>')
g.append('</svg>'); out['loop'] = ''.join(g)

# ---- E. worked example: one step of training on four points ----
ex, ey = np.array([-2., -1., 1., 2.]), np.array([0., 1., 0., 1.])
w, b, eta = 0.0, 0.0, 1.0
p0 = sig(w * ex + b); e0 = p0 - ey; gw, gb = float(np.mean(e0 * ex)), float(np.mean(e0))
w1, b1 = w - eta * gw, b - eta * gb
p1 = sig(w1 * ex + b1); L0, L1 = logloss(ex, ey, w, b), logloss(ex, ey, w1, b1)
wst, bst = newton1d(ex, ey); Lst = logloss(ex, ey, wst, bst)
def n4(v): return f'{v:.4f}'.rstrip('0').rstrip('.')
def fmt(v): s = n4(abs(v)); return ('-' if v < 0 else '') + s
terms = r'\) \(+ '.join(f'({fmt(e)})({x:g})' for e, x in zip(e0, ex))
out['ex1'] = f'''<div class="example" data-title="One step of training">
    <div class="ex-prob"><p>Four points on one feature: \\(x = (-2, -1, 1, 2)\\) with labels \\(y = (0, 1, 0, 1)\\). Start from \\(w = 0,\\ b = 0\\) and take one gradient-descent step with \\(\\eta = 1\\).</p></div>
    <div class="ex-sol"><ol class="ex-steps">
      <li><span>Scores \\(z = wx + b = 0\\) for every point, so \\(p = \\sigma(0) = 0.5\\) for every point.</span></li>
      <li><span>Errors \\(p - y = (0.5,\\ -0.5,\\) \\(0.5,\\ -0.5).\\)</span></li>
      <li><span>Weight gradient: \\(\\frac14\\bigl[{terms}\\bigr]\\) \\(= {fmt(gw)}.\\)</span></li>
      <li><span>Bias gradient: \\(\\frac14(0.5 - 0.5 + 0.5 - 0.5) = {fmt(gb)}.\\)</span></li>
      <li><span>Step: \\(w_1 = 0 - 1\\cdot({fmt(gw)}) = {fmt(w1)}\\) and \\(b_1 = 0 - 1\\cdot 0 = 0.\\)</span></li>
    </ol>
    <p class="ex-ans">\\(w_1 = {fmt(w1)},\\ b_1 = 0\\). The log loss falls from \\(\\ln 2 = {L0:.4f}\\) to \\({L1:.4f}\\).</p></div>
  </div>'''
nums['worked'] = dict(gw=gw, gb=gb, w1=w1, b1=b1, L0=round(L0, 4), L1=round(L1, 4), p1=[round(v, 4) for v in p1], wstar=round(wst, 4), bstar=round(bst, 4), Lstar=round(Lst, 4))

# ---- F. the boundary with two features (deck slide 71), on the data of the Python cell ----
X2, y2 = two_classes(n=200, separation=2.0, spread=1.0, seed=0); y2 = y2.astype(float)
def newton(X, y, iters=50):
    A = np.column_stack([X, np.ones(len(X))]); th = np.zeros(A.shape[1])
    for _ in range(iters):
        p = sig(A @ th); gr = A.T @ (p - y); H = A.T @ (A * (p * (1 - p))[:, None])
        d = np.linalg.solve(H, gr); th -= d
        if np.abs(d).sum() < 1e-12: break
    return th
th = newton(X2, y2); wv, b2 = th[:2], th[2]
acc2 = float(np.mean(((X2 @ wv + b2) >= 0) == (y2 == 1))); nw = float(np.linalg.norm(wv))
nums['bound2d'] = dict(w=[round(v, 3) for v in wv], b=round(b2, 3), acc=round(acc2, 3), norm=round(nw, 3), band=round(2 * math.log(3) / nw, 3),
                       loss=round(float(np.mean(np.logaddexp(0, -(X2 @ wv + b2)) * y2 + np.logaddexp(0, X2 @ wv + b2) * (1 - y2))), 4))
g = ['<svg class="fig big" viewBox="0 0 640 330" role="img" aria-label="Two hundred points of two classes in the plane, with the fitted logistic regression. The solid line is the decision boundary where the score is zero and p is one half. Dashed lines mark p equal to 0.25 and 0.75. An arrow shows the weight vector w, perpendicular to the boundary and pointing toward class 1.">']
V = (-3.6, 3.6, -3.0, 3.0); ox, oy, S_ = 14, 8, 314 / 7.2
Q = lambda a, c: (ox + (a - V[0]) * S_, oy + (V[3] - c) * S_)
g.append(f'<clipPath id="c43-b2"><rect x="{ox}" y="{oy}" width="314" height="{f(6 * S_)}"/></clipPath><g clip-path="url(#c43-b2)">')
def zline(z, ext=8):
    # points of w.x + b = z, far enough to cross the box
    n = wv / nw; p0_ = n * (z - b2) / nw; t = np.array([-n[1], n[0]])
    return p0_ - ext * t, p0_ + ext * t
def strip(z1, z2):
    a1, a2 = zline(z1); c1, c2 = zline(z2); return poly([Q(*a1), Q(*a2), Q(*c2), Q(*c1)]) + ' z'
levels = [-30, -2 * math.log(3) * 1.5, -math.log(3), 0, math.log(3), 2 * math.log(3) * 1.5, 30]
ops = [.85, .55, .3, .3, .55, .85]
for (z1, z2), op in zip(zip(levels[:-1], levels[1:]), ops):
    col = C1 if z1 >= 0 else C0
    g.append(f'<g class="{col}"><path class="pf" d="{strip(z1, z2)}" style="stroke-width:0;fill-opacity:{op}"/></g>')
g.append(f'<g class="{C0}">' + dots([Q(*q) for q, c in zip(X2, y2) if c == 0], 2.6) + f'</g><g class="{C1}">' + dots([Q(*q) for q, c in zip(X2, y2) if c == 1], 2.6) + '</g>')
for z, dash in [(0, ''), (math.log(3), '6 5'), (-math.log(3), '6 5')]:
    a1, a2 = zline(z); (u1, v1), (u2, v2) = Q(*a1), Q(*a2)
    g.append(f'<line x1="{f(u1)}" y1="{f(v1)}" x2="{f(u2)}" y2="{f(v2)}" style="stroke:var(--ink);stroke-width:{2.6 if not dash else 1.4};{"stroke-dasharray:" + dash if dash else ""}"/>')
g.append('</g>' + f'<rect x="{ox}" y="{oy}" width="314" height="{f(6 * S_)}" style="fill:none;stroke:var(--line)"/>')
# w arrow from the point of the boundary nearest the data mean
c0 = X2.mean(0); n_ = wv / nw; foot = c0 - n_ * ((c0 @ wv + b2) / nw)
(fx, fy), (tx, ty) = Q(*foot), Q(*(foot + n_ * 1.3))
g.append('<g class="f"><g class="p-green">' + arrow(fx, fy, tx, ty, 'ps', 3, 12) + '</g>'
         + f'<circle cx="{f(fx)}" cy="{f(fy)}" r="4" style="fill:var(--ink)"/>' + M(tx + 6, ty - 2, r'\(\mathbf{w}\)', 'h', 'start', 16) + '</g>')
chip = lambda s: '<span style="background:var(--surface);padding:0 3px;border-radius:4px">' + s + '</span>'
lab = lambda z, s, d: (lambda q: M(q[0], q[1], chip(s), 'ink', 'middle', 12.5))(Q(*(zline(z)[0] + (zline(z)[1] - zline(z)[0]) * d)))
g.append(lab(0, r'\(p = 0.5\)', 0.3) + lab(math.log(3), r'\(p = 0.75\)', 0.6) + lab(-math.log(3), r'\(p = 0.25\)', 0.4))
facts = [('p-slate', r'<b>On the solid line</b><br>\(\mathbf{w}^\top\mathbf{x} + b = 0\) and \(p = 0.5\)'),
         ('p-green', r'<b>\(\mathbf{w}\) is perpendicular</b> to the line and points toward class 1'),
         ('p-blue', r'<b>One step along \(\mathbf{w}\)</b> raises the score by \(\lVert\mathbf{w}\rVert\)'),
         ('p-gold', f'<b>Accuracy {round(100 * acc2)}%</b>: the classes overlap, so no line does much better')]
for i, (col, s) in enumerate(facts):
    g.append('<g class="f">' + box(342, 8 + i * 66, 290, 58, col, s, 10, 13.5, 'ink', 1.2) + '</g>')
g.append('</svg>'); out['bound2d'] = ''.join(g)

# ---- softmax regression helpers (multiclass figures) ----
def softmax(Z): Z = Z - Z.max(1, keepdims=True); E = np.exp(Z); return E / E.sum(1, keepdims=True)
def fit_softmax(X, lab, K, steps=20000, eta=0.5):
    A = np.column_stack([X, np.ones(len(X))]); Y = np.eye(K)[lab]; Th = np.zeros((3, K))
    for _ in range(steps):
        P = softmax(A @ Th); G = A.T @ (P - Y) / len(X); Th -= eta * G
    return Th, float(np.abs(G).max())
def clip_poly(pg, a, c):   # keep a.x + c >= 0 (Sutherland-Hodgman, one half-plane)
    res = []
    for i in range(len(pg)):
        P_, Q_ = np.array(pg[i]), np.array(pg[(i + 1) % len(pg)]); fp, fq = a @ P_ + c, a @ Q_ + c
        if fp >= 0: res.append(tuple(P_))
        if (fp >= 0) != (fq >= 0): t = fp / (fp - fq); res.append(tuple(P_ + t * (Q_ - P_)))
    return res
def regions(Th, box_):
    x0, x1, y0, y1 = box_; K = Th.shape[1]; out_ = []
    for k in range(K):
        pg = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        for j in range(K):
            if j == k: continue
            d = Th[:, k] - Th[:, j]; pg = clip_poly(pg, d[:2], d[2])
            if not pg: break
        out_.append(pg)
    return out_
def region_svg(X, lab, Th, box_, Qf, r=2.6, edges=True):
    s = []
    for k, pg in enumerate(regions(Th, box_)):
        if pg: s.append(f'<g class="{KC[k]}"><path class="pf" d="{poly([Qf(*q) for q in pg])} z" style="stroke-width:0;fill-opacity:.85"/></g>')
    if edges:
        for k, pg in enumerate(regions(Th, box_)):
            if pg: s.append(f'<path d="{poly([Qf(*q) for q in pg])} z" style="fill:none;stroke:var(--ink);stroke-width:1.6;stroke-linejoin:round"/>')
    for k in range(Th.shape[1]):
        s.append(f'<g class="{KC[k]}">' + ''.join(f'<circle class="pd" cx="{f(Qf(*q)[0])}" cy="{f(Qf(*q)[1])}" r="{r}" style="stroke:var(--surface);stroke-width:.6"/>' for q, c in zip(X, lab) if c == k) + '</g>')
    return ''.join(s)

# ---- G. two classes or many (deck slide 72) ----
Xb, yb = two_classes(n=80, separation=2.0, spread=1.0, seed=1); thb = newton(Xb, yb.astype(float))
X3, l3 = blobs(n=150, centers=3, spread=1.2, seed=0); Th3, g3 = fit_softmax(X3, l3, 3)
acc3 = float(np.mean(np.argmax(np.column_stack([X3, np.ones(len(X3))]) @ Th3, 1) == l3))
nums['multi3'] = dict(acc=round(acc3, 3), maxgrad=float(f'{g3:.1e}'))
g = ['<svg class="fig big" viewBox="0 0 640 300" role="img" aria-label="Left: two classes split by one straight line. Right: three classes split into three regions whose edges are straight line segments that meet at one point.">']
for j, (title, col) in enumerate([('Two classes: one line, sigmoid', 'p-slate'), ('Three classes: K scores, softmax', 'p-purple')]):
    x0 = 8 + j * 318
    g.append('<g class="f">' + panel(x0, 6, 306, 288, col, title))
    bx_ = (-4.4, 4.4, -3.9, 3.9) if j else (-3.4, 3.4, -3.0, 3.0)
    sc = 270 / (bx_[1] - bx_[0]); Qf = (lambda x0_, bb, s_: (lambda a, c: (x0_ + 18 + (a - bb[0]) * s_, 36 + (bb[3] - c) * s_)))(x0, bx_, sc)
    hh = (bx_[3] - bx_[2]) * sc
    g.append(f'<clipPath id="c43-bm{j}"><rect x="{x0 + 18}" y="36" width="270" height="{f(hh)}"/></clipPath><g clip-path="url(#c43-bm{j})">')
    if j == 0:
        Th2 = np.column_stack([np.zeros(3), thb])   # two-class softmax with scores (0, z): the same boundary
        g.append(region_svg(Xb, yb, Th2, bx_, Qf, 3).replace(KC[1], 'TMP').replace(KC[0], C0).replace('TMP', C1))
    else:
        g.append(region_svg(X3, l3, Th3, bx_, Qf, 2.6))
    g.append('</g>' + f'<rect x="{x0 + 18}" y="36" width="270" height="{f(hh)}" style="fill:none;stroke:var(--line)"/>')
    g.append(M(x0 + 153, 36 + hh + 20, [r'\(p = \sigma(z)\), predict 1 if \(p \ge 0.5\)', r'\(\mathbf{p} = \mathrm{softmax}(\mathbf{z})\), predict \(\arg\max_k p_k\)'][j], 'ink', 'middle', 13) + '</g>')
g.append('</svg>'); out['binmulti'] = ''.join(g)

# ---- H. softmax step by step, with the deck's logits (slide 74) ----
zl = np.array([1.3, 5.1, 2.2, 0.7, 1.1]); ez = np.exp(zl); S5 = float(ez.sum()); p5 = ez / S5
nums['softpipe'] = dict(ez=[round(v, 2) for v in ez], sum=round(S5, 2), p=[round(v, 3) for v in p5], ce_true2=round(-math.log(p5[1]), 4), ce_true1=round(-math.log(p5[0]), 4))
g = ['<svg class="fig big" viewBox="0 0 640 372" role="img" aria-label="Softmax step by step for five classes. The logits 1.3, 5.1, 2.2, 0.7 and 1.1 are exponentiated, then divided by their sum, giving probabilities that are positive and add up to one; class B gets 0.90. Below, a box gives both steps as one formula: p sub i equals e to the z sub i over the sum of e to the z sub j.">']
names = 'ABCDE'
cols = [(20, 'p-blue', 'logits z', [f'{v:.1f}' for v in zl], zl / 5.1),
        (240, 'p-gold', r'\(e^{z}\)', [f'{v:.2f}' for v in ez], ez / ez.max()),
        (460, 'p-green', 'probabilities p', [f'{v:.3f}' for v in p5], p5 / p5.max())]
for ci, (x0, col, head, vals, frac) in enumerate(cols):
    g.append('<g class="f">' + (M(x0 + 80, 20, head, 'h', 'middle', 21) if '\\(' in head else text(x0 + 80, 26, head, 'h', 'middle')))
    for i in range(5):
        y = 44 + i * 46
        g.append(f'<g class="{col}"><rect class="pf" x="{x0}" y="{y}" width="160" height="38" rx="8" style="stroke-width:1.2;fill-opacity:.5"/>'
                 f'<rect class="pd" x="{x0 + 38}" y="{y + 26}" width="{f(110 * frac[i])}" height="6" rx="3"/></g>'
                 + text(x0 + 14, y + 24, names[i], 'h') + text(x0 + 148, y + 20, vals[i], '', 'end'))
    if ci == 1: g.append(text(x0 + 80, 286, f'sum = {S5:.2f}', 'sm', 'middle'))
    if ci == 2: g.append(text(x0 + 80, 286, 'sum = 1', 'sm', 'middle'))
    if ci: g.append('<g class="p-slate">' + arrow(x0 - 48, 158, x0 - 8, 158, 'ps', 2.2) + '</g>' + text(x0 - 28, 146, ['', 'exp', '÷ sum'][ci], 'sm', 'middle'))
    g.append('</g>')
# the deck's formula box: both steps in one line
g.append('<g class="f"><g class="p-slate"><path class="ps" d="M20,296 V304 H620 V296 M320,304 V316" style="fill:none;stroke-width:1.4"/>'
         '<rect class="pf" x="130" y="316" width="380" height="52" rx="10" style="stroke-width:1.4"/></g>'
         + fo(130, 316, 380, 52, r'softmax:&nbsp; \(p_i = \dfrac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}\), &nbsp;\(K = 5\)', 17) + '</g>')
g.append('</svg>'); out['softpipe'] = ''.join(g)

# ---- I. one-hot labels (deck slide 75; our own example) ----
rows = [('day 1', 'sunny'), ('day 2', 'rainy'), ('day 3', 'cloudy'), ('day 4', 'sunny')]
cls3 = ['sunny', 'cloudy', 'rainy']; ccol = ['p-gold', 'p-slate', 'p-blue']
g = ['<svg class="fig big" viewBox="0 0 640 270" role="img" aria-label="Two tables for the same four days. Left: the label and an integer code 1, 2 or 3. Right: the one-hot encoding, one column per class with a single 1 in each row.">']
def cell(x, y, w, s, col=None, bold=False, op=.5):
    r = f'<g class="{col}"><rect class="pf" x="{x}" y="{y}" width="{w}" height="34" style="stroke-width:1;fill-opacity:{op}"/></g>' if col else f'<rect x="{x}" y="{y}" width="{w}" height="34" style="fill:var(--surface);stroke:var(--line)"/>'
    return r + text(x + w / 2, y + 22, s, 'h' if bold else '', 'middle')
g.append('<g class="f">' + text(130, 22, 'Label encoding', 'h', 'middle'))
for j, (hd, w_) in enumerate([('sample', 70), ('label', 80), ('code', 70)]):
    xx = 20 + [0, 70, 150][j]; g.append(cell(xx, 34, w_, hd, 'p-slate', True, .35))
    for i, (d, l) in enumerate(rows):
        v = [d, l, str(cls3.index(l) + 1)][j]; g.append(cell(xx, 68 + i * 34, w_, v, ccol[cls3.index(l)] if j == 2 else None, False, .35))
g.append(fo(10, 210, 240, 54, 'Codes 1 &lt; 2 &lt; 3 suggest an order that the classes do not have.', 13, 'ink2') + '</g>')
g.append('<g class="f"><g class="p-slate">' + arrow(250, 135, 296, 135, 'ps', 2.4) + '</g>' + text(330 + 140, 22, 'One-hot encoding', 'h', 'middle'))
for j, hd in enumerate(['sample'] + cls3):
    xx = 310 + j * 78; g.append(cell(xx, 34, 78, hd, ccol[j - 1] if j else 'p-slate', True, .55 if j else .35))
    for i, (d, l) in enumerate(rows):
        if j == 0: g.append(cell(xx, 68 + i * 34, 78, d))
        else:
            one = cls3.index(l) == j - 1; g.append(cell(xx, 68 + i * 34, 78, '1' if one else '0', ccol[j - 1] if one else None, one, .9))
g.append(fo(310, 210, 312, 54, r'Day 2 is \(\mathbf{y} = (0, 0, 1)\). Every pair of classes is the same distance apart.', 13, 'ink2') + '</g>')
g.append('</svg>'); out['onehot'] = ''.join(g)

# ---- J. all samples at once: the matrix shapes (deck slide 77) ----
g = ['<svg class="fig big" viewBox="0 0 640 330" role="img" aria-label="Matrix shapes of softmax regression. The data matrix X, n by d, times the weight matrix W, d by K, plus the biases gives the score matrix Z, n by K. Softmax on each row gives P, n by K. The gradient is X transposed times P minus Y, divided by n, which is d by K like W.">']
u = 15   # px per row/column unit; n = 6, d = 2, K = 3 in the picture
def mat(x, y, r, c, col, name, dims, op=.45):
    s = f'<g class="{col}"><rect class="pf" x="{x}" y="{y}" width="{c * u}" height="{r * u}" rx="3" style="stroke-width:1.6;fill-opacity:{op}"/>'
    s += ''.join(f'<line class="ps" x1="{x}" y1="{y + i * u}" x2="{x + c * u}" y2="{y + i * u}" style="stroke-width:.5;opacity:.5"/>' for i in range(1, r))
    s += ''.join(f'<line class="ps" x1="{x + j * u}" y1="{y}" x2="{x + j * u}" y2="{y + r * u}" style="stroke-width:.5;opacity:.5"/>' for j in range(1, c)) + '</g>'
    return s + M(x + c * u / 2, y - 12, name, 'h', 'middle', 15) + M(x + c * u / 2, y + r * u + 16, dims, 'ink', 'middle', 12)
op_ = lambda x, y, s: M(x, y, s, 'h', 'middle', 18)
g.append('<g class="f">' + text(10, 26, 'Scores and probabilities', 'h'))
y0 = 64
g.append(mat(20, y0, 6, 2, 'p-blue', r'\(X\)', r'\(n\times d\)') + op_(64, y0 + 50, r'\(\cdot\)') + mat(80, y0 + 30, 2, 3, 'p-teal', r'\(W\)', r'\(d\times K\)')
         + op_(148, y0 + 50, '+') + mat(166, y0, 6, 3, 'p-slate', r'\(\mathbf{1}\mathbf{b}^\top\)', r'\(n\times K\)', .25) + op_(234, y0 + 50, '=')
         + mat(252, y0, 6, 3, 'p-gold', r'\(Z\)', r'\(n\times K\)') + '</g>')
g.append('<g class="f"><g class="p-slate">' + arrow(312, y0 + 45, 380, y0 + 45, 'ps', 2.2) + '</g>' + M(346, y0 + 32, 'softmax', 'ink2', 'middle', 11.5) + M(346, y0 + 60, 'row by row', 'ink2', 'middle', 11.5)
         + mat(392, y0, 6, 3, 'p-green', r'\(P\)', r'\(n\times K\)') + M(530, y0 + 46, 'each row sums to 1', 'ink2', 'middle', 12.5) + '</g>')
y1 = 238
g.append('<g class="f">' + text(10, y1 - 20, 'Gradient', 'h') + M(120, y1 + 22, r'\(\nabla_W L = \frac{1}{n}\)', 'h', 'middle', 16)
         + mat(176, y1, 2, 6, 'p-blue', r'\(X^\top\)', r'\(d\times n\)') + op_(282, y1 + 22, r'\(\cdot\)')
         + mat(300, y1 - 22, 6, 3, 'p-rose', r'\((P - Y)\)', r'\(n\times K\)') + op_(368, y1 + 22, '=') + mat(386, y1 + 8, 2, 3, 'p-teal', r'\(\nabla_W L\)', r'\(d\times K\)')
         + M(530, y1 + 22, 'same shape as W', 'ink2', 'middle', 12.5) + '</g>')
g.append('</svg>'); out['matrix'] = ''.join(g)

# ---- K. four classes, four regions (deck slide 80) ----
X4, l4 = blobs(n=200, centers=4, spread=1.0, seed=0); Th4, g4 = fit_softmax(X4, l4, 4)
A4 = np.column_stack([X4, np.ones(len(X4))]); acc4 = float(np.mean(np.argmax(A4 @ Th4, 1) == l4))
nums['regions'] = dict(acc=round(acc4, 3), maxgrad=float(f'{g4:.1e}'), steps=20000, eta=0.5,
                       loss=round(float(-np.mean(np.log(softmax(A4 @ Th4)[np.arange(200), l4]))), 4))
g = ['<svg class="fig big" viewBox="0 0 640 330" role="img" aria-label="Two hundred points of four classes. Softmax regression splits the plane into four regions with straight edges; neighboring regions meet where their two scores are equal.">']
bx4 = (-4.8, 4.8, -4.2, 4.2); s4 = 314 / 8.4; Qf = lambda a, c: (14 + (a - bx4[0]) * s4, 8 + (bx4[3] - c) * s4)
g.append(f'<clipPath id="c43-r4"><rect x="14" y="8" width="{f(9.6 * s4)}" height="314"/></clipPath><g clip-path="url(#c43-r4)">' + region_svg(X4, l4, Th4, bx4, Qf, 3) + '</g>')
g.append(f'<rect x="14" y="8" width="{f(9.6 * s4)}" height="314" style="fill:none;stroke:var(--line)"/>')
facts = [('p-slate', r'<b>Predict the class with the largest score</b> \(z_k = \mathbf{w}_k^\top\mathbf{x} + b_k\)'),
         ('p-purple', r'<b>Edge between classes \(j\) and \(k\)</b>: \(z_j = z_k\), a straight line'),
         ('p-teal', f'<b>{round(acc4 * len(l4))} of {len(l4)} points correct</b>; the misses sit where the blobs overlap')]
for i, (col, s) in enumerate(facts):
    g.append('<g class="f">' + box(386, 20 + i * 100, 246, 84, col, s, 10, 14, 'ink', 1.2) + '</g>')
g.append('</svg>'); out['regions'] = ''.join(g)

# ---- L. binary versus multiclass (deck slide 81) ----
rowsBM = [('Output', r'one probability \(p = \sigma(\mathbf{w}^\top\mathbf{x} + b)\)', r'\(K\) probabilities \(\mathbf{p} = \mathrm{softmax}(W^\top\mathbf{x} + \mathbf{b})\)'),
          ('Label', r'\(y \in \{0, 1\}\)', r'one-hot \(\mathbf{y}\), a single 1'),
          ('Loss', r'log loss \(-[y\ln p + (1-y)\ln(1-p)]\)', r'cross-entropy \(-\sum_k y_k \ln p_k\)'),
          ('Gradient', r'\((p - y)\,\mathbf{x}\)', r'\(\mathbf{x}\,(\mathbf{p} - \mathbf{y})^\top\)'),
          ('Boundary', 'one straight line (hyperplane)', 'straight-edged regions')]
g = ['<svg class="fig big" viewBox="0 0 640 312" role="img" aria-label="Binary and multiclass logistic regression compared in five rows: output, label, loss, gradient and decision boundary.">']
g.append('<g class="p-blue"><rect class="pd" x="96" y="6" width="266" height="34" rx="8"/></g>' + text(229, 29, 'Two classes (sigmoid)', 'h', 'middle', ' style="fill:var(--surface)"'))
g.append('<g class="p-purple"><rect class="pd" x="370" y="6" width="264" height="34" rx="8"/></g>' + text(502, 29, 'K classes (softmax)', 'h', 'middle', ' style="fill:var(--surface)"'))
for i, (lab_, a_, b_) in enumerate(rowsBM):
    yy = 48 + i * 52
    g.append('<g class="f">' + text(88, yy + 28, lab_, 'h', 'end'))
    g.append(box(96, yy, 266, 46, 'p-blue', a_, 9, 13.5, 'ink', 1.2) + box(370, yy, 264, 46, 'p-purple', b_, 9, 13.5, 'ink', 1.2) + '</g>')
g.append('</svg>'); out['binvsmulti'] = ''.join(g)

json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig43.json'), 'w'))
print(json.dumps(nums, indent=1))
