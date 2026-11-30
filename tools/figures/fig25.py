import json, math
import numpy as np
from svgkit import f, arrow, axes, text
out, nums = {}, {}
def poly(pts): return ' '.join(f'{f(a)},{f(b)}' for a, b in pts)
L = lambda p: p**7 * (1-p)**3
nums['L'] = (L(0.5), L(0.7), L(0.7)/L(0.5))

# ---- likelihood: the flips and two candidate coins ----
seq = 'HHTHHHTHTH'; assert seq.count('H') == 7
g = ['<svg class="fig" viewBox="0 0 640 170" role="img" aria-label="Ten flips, seven heads and three tails. The probability of this exact sequence is about 0.00098 for a fair coin and about 0.00222 for a coin with p = 0.7, about 2.3 times larger.">']
for i, c in enumerate(seq):
    col = 'p-teal' if c == 'H' else 'p-rose'
    g.append(f'<g class="{col}"><circle class="pf" cx="{40 + i*34}" cy="50" r="14"/>{text(40 + i*34, 55, c, "pt h", "middle")}</g>')
g.append(text(193, 92, 'the data: 7 heads, 3 tails', '', 'middle'))
mx = L(0.7)
for k, (pv, col) in enumerate([(0.5, 'p-slate'), (0.7, 'p-orange')]):
    y = 40 + k * 50; wd = L(pv) / mx * 110
    g.append(f'<g class="{col}"><rect class="pd" style="opacity:.85" x="452" y="{y}" width="{f(wd)}" height="30" rx="4"/>{text(442, y + 20, f"p = {pv}", "pt h", "end")}{text(452 + wd + 8, y + 20, f"{L(pv):.5f}", "pt h")}</g>')
g.append(text(505, 150, f'ℒ(0.7) / ℒ(0.5) ≈ {L(0.7)/L(0.5):.1f}', 'h', 'middle'))
g.append(text(505, 24, 'ℒ(p) = p⁷(1 − p)³', 'h', 'middle'))
g.append('</svg>'); out['lik'] = ''.join(g)

# ---- log: same peak, and no underflow ----
ps = np.linspace(0.02, 0.98, 97)
Ls = ps**7 * (1-ps)**3; ls = 7*np.log(ps) + 3*np.log(1-ps)
nums['peak'] = (float(ps[Ls.argmax()]), float(ps[ls.argmax()]), 7*math.log(0.7) + 3*math.log(0.3), 0.5**2000, 2000*math.log(0.5), 0.5**1074, 0.5**1075)
g = ['<svg class="fig" viewBox="0 0 640 210" role="img" aria-label="Left: the likelihood of the coin data as a function of p. Right: the log-likelihood. Both peak at p = 0.7. The log-likelihood is about −6.11 there.">']
for k, (vals, ttl, col, lo, hi) in enumerate([(Ls, 'likelihood ℒ(p)', 'p-blue', 0, Ls.max()*1.1), (ls, 'log-likelihood ℓ(p)', 'p-purple', -30, 0)]):
    ox, oy, W_, H_ = 50 + k*320, 175, 250, 140
    X = lambda p: ox + p * W_; Y = lambda v: oy - (v - lo) / (hi - lo) * H_
    g.append(f'<line class="axis" x1="{ox}" y1="{oy}" x2="{ox+W_}" y2="{oy}"/><line class="axis" x1="{ox}" y1="{oy}" x2="{ox}" y2="{oy-H_}"/>')
    g.append(f'<g class="{col}"><polyline class="ps" points="{poly([(X(p), Y(max(v, lo))) for p, v in zip(ps, vals)])}"/>{text(ox + W_/2, 22, ttl, "pt h", "middle")}</g>')
    pk = Y(vals[np.abs(ps - 0.7).argmin()])
    g.append(f'<g class="p-orange"><line class="ps" x1="{f(X(0.7))}" y1="{oy}" x2="{f(X(0.7))}" y2="{f(pk)}" stroke-dasharray="5 4" style="stroke-width:1.6"/><circle class="pd" cx="{f(X(0.7))}" cy="{f(pk)}" r="4.5"/></g>')
    g.append(text(X(0.7), oy + 16, '0.7', 'sm', 'middle')); g.append(text(ox + W_, oy + 16, 'p', 'lbl', 'end'))
    if k == 1: g.append(f'<g class="p-orange">{text(X(0.7) - 8, pk - 10, "ℓ(0.7) ≈ " + format(7*math.log(0.7) + 3*math.log(0.3), ".2f").replace("-", "−"), "pt sm", "end")}</g>')
g.append(text(320, 205, 'same peak, but the log turns a product into a sum: 0.5²⁰⁰⁰ underflows to 0, its log is −1386.3', 'sm', 'middle'))
g.append('</svg>'); out['log'] = ''.join(g)

# ---- normal mean: squares and the sum-of-squares parabola ----
xs = np.array([2.1, 2.9, 3.4, 4.0, 4.6, 5.8]); xb = xs.mean(); sse = lambda m: ((xs - m)**2).sum()
nums['normal'] = (xb, sse(xb), sse(3.0))
g = ['<svg class="fig" viewBox="0 0 640 220" role="img" aria-label="Left: six measurements on a line and the squared distance from each to the candidate mean, drawn as squares. Right: the sum of the squares as a function of the candidate mean, a parabola lowest at the sample mean 3.8.">']
ox, oy, sc = 30, 150, 46
X = lambda v: ox + (v - 1.5) * sc
g.append(f'<line class="axis" x1="{ox}" y1="{oy}" x2="{f(X(6.6))}" y2="{oy}"/>')
for i, v in enumerate(xs):
    d = v - xb; side = abs(d) * sc * 0.55
    x0 = min(X(v), X(xb)) if False else X(v) - (side if d > 0 else 0)
    g.append(f'<g class="p-teal"><rect class="pf" x="{f(X(v) - side if d > 0 else X(v))}" y="{f(oy - side)}" width="{f(side)}" height="{f(side)}" style="fill-opacity:.55"/></g>')
for v in xs:
    g.append(f'<g class="p-blue"><circle class="pd" cx="{f(X(v))}" cy="{oy}" r="5"/></g>')
g.append(f'<g class="p-orange"><line class="ps" x1="{f(X(xb))}" y1="{oy+14}" x2="{f(X(xb))}" y2="30" stroke-dasharray="6 4"/>{text(X(xb), 24, "μ̂ = mean = " + format(xb, ".1f"), "pt h", "middle")}</g>')
g.append(text(X(4), oy + 32, 'squares: (xᵢ − μ)² for each measurement', 'sm', 'middle'))
ox2, oy2, W_, H_ = 400, 180, 210, 140
ms = np.linspace(2.0, 5.6, 60); top = sse(2.0)
Xm = lambda m: ox2 + (m - 2.0) / 3.6 * W_; Ym = lambda v: oy2 - v / top * H_
g.append(f'<line class="axis" x1="{ox2}" y1="{oy2}" x2="{ox2+W_}" y2="{oy2}"/><line class="axis" x1="{ox2}" y1="{oy2}" x2="{ox2}" y2="{oy2-H_}"/>')
g.append(f'<g class="p-teal"><polyline class="ps" points="{poly([(Xm(m), Ym(sse(m))) for m in ms])}"/></g>')
g.append(f'<g class="p-orange"><circle class="pd" cx="{f(Xm(xb))}" cy="{f(Ym(sse(xb)))}" r="5"/>{text(Xm(xb), Ym(sse(xb)) + 22, "lowest at the mean", "pt sm", "middle")}</g>')
g.append(text(ox2 + W_/2, 24, 'sum of squares vs μ', 'h', 'middle')); g.append(text(ox2 + W_, oy2 + 16, 'μ', 'lbl', 'end'))
g.append('</svg>'); out['normal'] = ''.join(g)

# ---- KL: p, q and H(p,q) = H(p) + KL ----
p = np.array([0.4, 0.3, 0.15, 0.1, 0.05]); q = np.full(5, 0.2)
Hp = -(p*np.log(p)).sum(); Hpq = -(p*np.log(q)).sum(); KL = Hpq - Hp
nums['kl'] = (Hp, Hpq, KL)
g = ['<svg class="fig" viewBox="0 0 640 200" role="img" aria-label="Left: the data distribution p = 0.4, 0.3, 0.15, 0.1, 0.05 beside a uniform model q of 0.2 each. Right: the cross-entropy H(p, q) = 1.609 nats is the entropy H(p) = 1.392 plus the KL divergence 0.217.">']
ox, oy = 40, 170
for i in range(5):
    for d, (vals, col) in enumerate([(p, 'p-maroon'), (q, 'p-blue')]):
        bh = vals[i] * 300; x = ox + i * 56 + d * 22
        g.append(f'<g class="{col}"><rect class="pf" x="{x}" y="{f(oy - bh)}" width="20" height="{f(bh)}" rx="2"/></g>')
    g.append(text(ox + i*56 + 21, oy + 16, 'ABCDE'[i], 'h', 'middle'))
g.append(f'<line class="axis" x1="{ox-6}" y1="{oy}" x2="{ox+5*56}" y2="{oy}"/>')
g.append(f'<g class="p-maroon">{text(ox, 26, "■ p: the data", "pt h")}</g><g class="p-blue">{text(ox + 130, 26, "■ q: the model", "pt h")}</g>')
bx, by, sc = 370, 80, 150
g.append(f'<g class="p-teal"><rect class="pf" x="{bx}" y="{by}" width="{f(Hp*sc)}" height="36" rx="4"/>{text(bx + Hp*sc/2, by + 23, f"H(p) = {Hp:.3f}", "pt h", "middle")}</g>')
g.append(f'<g class="p-rose"><rect class="pf" x="{f(bx + Hp*sc)}" y="{by}" width="{f(KL*sc)}" height="36" rx="4"/>{text(bx + Hp*sc + KL*sc/2, by + 60, f"KL = {KL:.3f}", "pt h", "middle")}</g>')
g.append(f'<line class="axis" x1="{bx}" y1="{by-14}" x2="{f(bx + Hpq*sc)}" y2="{by-14}"/>')
g.append(text(bx + Hpq*sc/2, by - 22, f'H(p, q) = {Hpq:.3f} nats', 'h', 'middle'))
g.append(text(bx + Hpq*sc/2, 180, 'the extra surprise from using q instead of p', 'sm', 'middle'))
g.append('</svg>'); out['kl'] = ''.join(g)
print(json.dumps(nums, default=float)); json.dump(out, open('fig25.json', 'w'))
