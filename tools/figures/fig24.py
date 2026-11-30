import json, math
import numpy as np
from svgkit import f, arrow, axes, text
out, nums = {}, {}
def poly(pts): return ' '.join(f'{f(a)},{f(b)}' for a, b in pts)

# ---- fair die: mean and one standard deviation ----
vals = np.arange(1, 7); p = np.full(6, 1/6); mu = (vals*p).sum(); var = ((vals-mu)**2*p).sum(); sd = math.sqrt(var)
nums['die'] = (mu, var, sd)
ox, oy, bw, sy = 90, 190, 52, 600   # 1/6 -> 100 px
X = lambda v: ox + (v - 0.5) * bw
g = ['<svg class="fig" viewBox="0 0 640 225" role="img" aria-label="A fair die: six bars of height one sixth. The mean 3.5 is marked, with a band of one standard deviation, about 1.71, on each side.">']
g.append(f'<g class="p-blue"><rect class="pf" x="{f(X(mu-sd))}" y="30" width="{f(2*sd*bw)}" height="{oy-30}" style="fill-opacity:.55;stroke:none"/></g>')
g.append(f'<line class="axis" x1="{ox-10}" y1="{oy}" x2="{f(X(6.5)+10)}" y2="{oy}"/>')
for v in vals:
    g.append(f'<g class="p-teal"><rect class="pf" x="{f(X(v)-bw*0.32)}" y="{f(oy - sy/6)}" width="{f(bw*0.64)}" height="{f(sy/6)}" rx="3"/></g>')
    g.append(text(X(v), oy + 18, str(v), 'h', 'middle'))
g.append(text(X(1) - bw*0.6, oy - sy/6 + 4, '1/6', 'sm', 'end'))
g.append(f'<g class="p-orange"><line class="ps" x1="{f(X(mu))}" y1="22" x2="{f(X(mu))}" y2="{oy}" stroke-dasharray="6 4"/>{text(X(mu), 18, "μ = 3.5", "pt h", "middle")}</g>')
g.append(f'<g class="p-blue">{text(X(mu) + 6, 52, "± σ ≈ " + format(sd, ".2f"), "pt")}</g>')
lx = 470
g.append(text(lx, 80, 'E[X] = 3.5', 'h')); g.append(text(lx, 104, f'Var(X) = 35/12 ≈ {var:.2f}', '')); g.append(text(lx, 128, f'σ ≈ {sd:.2f}', ''))
g.append(text(lx, 166, '3.5 is never rolled:', 'sm')); g.append(text(lx, 182, 'a long-run average', 'sm'))
g.append('</svg>'); out['exp'] = ''.join(g)

# ---- joint table as colored tiles with margins ----
J = np.array([[0.019, 0.001], [0.049, 0.931]]); rows, cols = J.sum(1), J.sum(0)
nums['marg'] = (rows.tolist(), cols.tolist(), J[0, 0] / cols[0])
g = ['<svg class="fig" viewBox="0 0 640 200" role="img" aria-label="The joint probability table of defective or good parts and flagged or passed parts: 0.019, 0.001, 0.049 and 0.931. Row totals 0.02 and 0.98; column totals 0.068 and 0.932.">']
X0, Y0, cw, ch = 210, 40, 120, 52
g.append(text(X0 + cw/2, Y0 - 12, 'flagged', 'h', 'middle')); g.append(text(X0 + 1.5*cw, Y0 - 12, 'passed', 'h', 'middle'))
g.append(text(X0 + 2*cw + 60, Y0 - 12, 'row total', 'sm', 'middle'))
for i, rn in enumerate(['defective', 'good']):
    g.append(text(X0 - 12, Y0 + i*ch + ch/2 + 5, rn, 'h', 'end'))
    for j in range(2):
        col = ['p-rose', 'p-teal'][i]
        op = 0.25 + 0.75 * math.sqrt(J[i, j] / J.max())
        g.append(f'<g class="{col}"><rect class="pf" x="{X0 + j*cw + 3}" y="{Y0 + i*ch + 3}" width="{cw - 6}" height="{ch - 6}" rx="5" style="fill-opacity:{op:.2f}"/>{text(X0 + j*cw + cw/2, Y0 + i*ch + ch/2 + 6, f"{J[i, j]:.3f}", "h ink", "middle")}</g>')
    g.append(f'<g class="p-purple">{text(X0 + 2*cw + 60, Y0 + i*ch + ch/2 + 6, f"{rows[i]:.2f}", "pt h", "middle")}</g>')
for j in range(2):
    g.append(f'<g class="p-purple">{text(X0 + j*cw + cw/2, Y0 + 2*ch + 26, f"{cols[j]:.3f}", "pt h", "middle")}</g>')
g.append(text(X0 - 12, Y0 + 2*ch + 26, 'column total', 'sm', 'end'))
g.append(f'<line class="axis" x1="{X0}" y1="{Y0 + 2*ch + 8}" x2="{X0 + 2*cw}" y2="{Y0 + 2*ch + 8}"/><line class="axis" x1="{X0 + 2*cw + 14}" y1="{Y0}" x2="{X0 + 2*cw + 14}" y2="{Y0 + 2*ch}"/>')
g.append(text(X0 + cw, 194, 'all four add up to 1', 'sm', 'middle'))
g.append('</svg>'); out['joint'] = ''.join(g)

# ---- gallery of five distributions ----
from math import comb
binom = [comb(10, k) * 0.3**k * 0.7**(10-k) for k in range(11)]
nums['binom_mode'] = (int(np.argmax(binom)), binom[3])
panels = [('Bernoulli', 'p-blue', 'p = 0.3', 'mean p'),
          ('Binomial', 'p-teal', 'n = 10, p = 0.3', 'mean np'),
          ('Uniform', 'p-gold', 'on [a, b]', 'mean (a+b)/2'),
          ('Normal', 'p-purple', 'N(μ, σ²)', 'mean μ, var σ²'),
          ('Categorical', 'p-rose', 'K = 4 classes', 'p₁ + … + p_K = 1')]
W_, H_ = 112, 110
g = ['<svg class="fig big" viewBox="0 0 640 230" role="img" aria-label="Five common distributions side by side: Bernoulli with p = 0.3, binomial with n = 10 and p = 0.3, uniform on an interval, the normal bell curve, and a categorical distribution over four classes.">']
for k, (name, col, par, mom) in enumerate(panels):
    x0 = 12 + k * 126; y0 = 150
    g.append(f'<rect x="{x0}" y="12" width="{W_+6}" height="206" rx="8" style="fill:none;stroke:var(--line)"/>')
    g.append(f'<g class="{col}">{text(x0 + W_/2 + 3, 34, name, "pt h", "middle")}</g>')
    g.append(f'<line class="axis" x1="{x0+8}" y1="{y0}" x2="{x0+W_}" y2="{y0}"/>')
    inner = []
    if name == 'Bernoulli':
        for i, (lab, pv) in enumerate([('0', 0.7), ('1', 0.3)]):
            bx = x0 + 30 + i*42; bh = pv * 100
            inner.append(f'<rect class="pf" x="{bx}" y="{f(y0-bh)}" width="26" height="{f(bh)}" rx="2"/>'); g.append(text(bx + 13, y0 + 14, lab, 'sm', 'middle'))
    elif name == 'Binomial':
        for kk, pv in enumerate(binom):
            bh = pv / max(binom) * 90; bx = x0 + 12 + kk * 9
            inner.append(f'<rect class="pf" x="{f(bx)}" y="{f(y0-bh)}" width="7" height="{f(bh)}"/>')
        g.append(text(x0 + 12 + 3*9 + 3.5, y0 + 14, '3', 'sm', 'middle'))
    elif name == 'Uniform':
        inner.append(f'<rect class="pf" x="{x0+22}" y="{y0-60}" width="{W_-34}" height="60"/>')
        g.append(text(x0 + 22, y0 + 14, 'a', 'sm', 'middle')); g.append(text(x0 + W_ - 12, y0 + 14, 'b', 'sm', 'middle'))
    elif name == 'Normal':
        xs = np.linspace(-3.2, 3.2, 70); ys = np.exp(-xs**2/2)
        pts = [(x0 + 12 + (t + 3.2) / 6.4 * (W_ - 18), y0 - v * 92) for t, v in zip(xs, ys)]
        inner.append(f'<polygon class="pf" points="{poly([(pts[0][0], y0)] + pts + [(pts[-1][0], y0)])}"/>')
        g.append(text(x0 + 12 + (W_ - 18)/2, y0 + 14, 'μ', 'sm', 'middle'))
    else:
        for i, pv in enumerate([0.4, 0.3, 0.2, 0.1]):
            bx = x0 + 18 + i * 22; bh = pv * 200
            inner.append(f'<rect class="pf" x="{bx}" y="{f(y0-bh)}" width="16" height="{f(bh)}" rx="2"/>'); g.append(text(bx + 8, y0 + 14, 'ABCD'[i], 'sm', 'middle'))
    g.append(f'<g class="{col}">' + ''.join(inner) + '</g>')
    g.append(text(x0 + W_/2 + 3, 186, par, 'sm', 'middle')); g.append(text(x0 + W_/2 + 3, 204, mom, 'sm', 'middle'))
g.append('</svg>'); out['dists'] = ''.join(g)
print(json.dumps(nums, default=float)); json.dump(out, open('fig24.json', 'w'))
