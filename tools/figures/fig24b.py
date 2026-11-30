"""Section 2.4, more visuals: spread, independence, the 68-95-99.7 rule, the central limit theorem."""
import json, math
import numpy as np
from svgkit import f, arrow, axes, text, tex as M
out, nums = {}, {}
def poly(pts): return ' '.join(f'{f(a)},{f(b)}' for a, b in pts)

# ---- A. same mean, different spread ----
dice = [('fair die', 'p-teal', {k: 1/6 for k in range(1, 7)}), ('a die that only rolls 3 or 4', 'p-purple', {3: .5, 4: .5})]
g = ['<svg class="fig big" viewBox="0 0 640 240" role="img" aria-label="Left: a fair die, mean 3.5, standard deviation about 1.71. Right: a die that only rolls 3 or 4, also mean 3.5, standard deviation 0.5. Same mean, very different spread.">']
for k, (name, col, pm) in enumerate(dice):
    mu = sum(v * p for v, p in pm.items()); var = sum((v - mu) ** 2 * p for v, p in pm.items()); sd = math.sqrt(var)
    nums[name] = (mu, var, sd)
    ox, oy, bw, sy = 40 + k * 320, 190, 44, 260
    X = lambda v: ox + (v - 0.5) * bw
    g.append(f'<g class="{col}"><rect class="pf" x="{f(X(mu - sd))}" y="40" width="{f(2 * sd * bw)}" height="{oy - 40}" style="fill-opacity:.5;stroke:none"/></g>')
    g.append(f'<line class="axis" x1="{ox - 6}" y1="{oy}" x2="{f(X(6.5) + 6)}" y2="{oy}"/>')
    for v in range(1, 7):
        p = pm.get(v, 0)
        if p: g.append(f'<g class="{col}"><rect class="pf" x="{f(X(v) - bw * .32)}" y="{f(oy - p * sy)}" width="{f(bw * .64)}" height="{f(p * sy)}" rx="3"/></g>')
        g.append(text(X(v), oy + 18, str(v), 'h', 'middle'))
    g.append(f'<g class="p-orange"><line class="ps" x1="{f(X(mu))}" y1="34" x2="{f(X(mu))}" y2="{oy}" stroke-dasharray="6 4"/></g>')
    g.append(f'<g class="{col}">{text(X(3.5), 24, name, "pt h", "middle")}</g>')
    g.append(M(X(3.5), 228, rf'\(\mu = 3.5,\ \ \sigma \approx {sd:.2f}\)'.replace('0.50', '0.5'), 'h', 'middle'))
g.append('</svg>'); out['spread'] = ''.join(g)

# ---- B. independent or not: mosaic plots ----
cases = [('two coin flips', 'first flip', ['heads', 'tails'], [.5, .5], 'second flip heads', [.5, .5], 'p-blue', 'independent: the same split in every column'),
         ('rain and umbrella', 'weather', ['rain', 'dry'], [.3, .7], 'carries an umbrella', [.8, .1], 'p-teal', 'dependent: rain changes the umbrella odds')]
g = ['<svg class="fig big" viewBox="0 0 640 250" role="img" aria-label="Two area diagrams. Left, two coin flips: the second flip is heads half the time whatever the first flip was, so they are independent. Right, rain and umbrella: with rain 80 percent carry an umbrella, when dry 10 percent, so they are dependent.">']
for k, (ttl, xname, cats, px, yname, py, col, verdict) in enumerate(cases):
    x0, y0, W_, H_ = 50 + k * 320, 46, 230, 150
    g.append(text(x0 + W_ / 2, 24, ttl, 'h', 'middle'))
    xx = x0
    for c, p, q in zip(cats, px, py):
        w_ = W_ * p
        g.append(f'<g class="{col}"><rect class="pd" x="{f(xx + 1)}" y="{f(y0 + H_ * (1 - q))}" width="{f(w_ - 2)}" height="{f(H_ * q)}" style="opacity:.85"/></g>')
        g.append(f'<g class="p-slate"><rect class="pf" x="{f(xx + 1)}" y="{y0}" width="{f(w_ - 2)}" height="{f(H_ * (1 - q))}" style="stroke:none;fill-opacity:.6"/></g>')
        g.append(text(xx + w_ / 2, y0 + H_ + 16, c, 'sm', 'middle'))
        inside = q > 0.25
        lab = rf'\({round(q * 100)}\%\)'
        g.append(M(xx + w_ / 2, y0 + H_ * (1 - q) + (22 if inside else -8), f'<span style="color:var(--surface)">{lab}</span>' if inside else lab, 'h ink', 'middle'))
        nums[f'{ttl}:{c}'] = (p, q, p * q)
        xx += w_
    g.append(f'<g class="{col}">{text(x0 + W_ / 2, y0 + H_ + 36, verdict, "pt sm", "middle")}</g>')
g.append('</svg>'); out['indep'] = ''.join(g)

# ---- C. the normal curve: 68-95-99.7 ----
within = [math.erf(k / math.sqrt(2)) for k in (1, 2, 3)]; nums['within'] = within
g = ['<svg class="fig big" viewBox="0 0 640 262" role="img" aria-label="The standard normal curve with the area within one standard deviation of the mean shaded: about 68.3 percent; within two: 95.4 percent; within three: 99.7 percent.">']
ox, oy, sx, sy = 300, 158, 66, 330
X = lambda z: ox + z * sx; pdf = lambda z: math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
for k, col in [(3, 'p-slate'), (2, 'p-blue'), (1, 'p-teal')]:
    zs = np.linspace(-k, k, 80)
    g.append(f'<g class="{col}"><polygon class="pd" points="{poly([(X(-k), oy)] + [(X(z), oy - pdf(z) * sy) for z in zs] + [(X(k), oy)])}" style="opacity:.55"/></g>')
zs = np.linspace(-4.2, 4.2, 160)
g.append(f'<polyline class="curve" points="{poly([(X(z), oy - pdf(z) * sy) for z in zs])}"/>')
g.append(f'<line class="axis" x1="{X(-4.4)}" y1="{oy}" x2="{X(4.4)}" y2="{oy}"/>')
for z in range(-3, 4):
    g.append(M(X(z), oy + 20, r'\(\mu\)' if z == 0 else rf'\({"+" if z > 0 else "-"}{abs(z) if abs(z) > 1 else ""}\sigma\)', 'sm', 'middle'))
for k, col, y in [(1, 'p-teal', oy + 42), (2, 'p-blue', oy + 66), (3, 'p-slate', oy + 90)]:
    g.append(f'<g class="{col}"><line class="ps" x1="{X(-k)}" y1="{y}" x2="{X(k)}" y2="{y}" style="stroke-width:2"/><line class="ps" x1="{X(-k)}" y1="{y - 6}" x2="{X(-k)}" y2="{y + 6}" style="stroke-width:2"/><line class="ps" x1="{X(k)}" y1="{y - 6}" x2="{X(k)}" y2="{y + 6}" style="stroke-width:2"/></g>')
    g.append(f'<g class="{col}">{M(X(k) + 10, y + 5, rf"within \({k}\sigma\): \({within[k - 1] * 100:.1f}\%\)", "pt h")}</g>')
g.append('</svg>'); out['normal'] = ''.join(g)

# ---- D. central limit theorem: means of exponential draws ----
rng = np.random.default_rng(7); S = 20000
g = ['<svg class="fig big" viewBox="0 0 640 230" role="img" aria-label="Histograms of the average of n draws from a lopsided distribution with mean 1 and standard deviation 1, for n = 1, 2, 5 and 30. The first is skewed; by n = 30 it is a narrow bell around 1, close to the normal curve with standard deviation 1 over the square root of n.">']
cols = ['p-orange', 'p-gold', 'p-teal', 'p-blue']
for k, n in enumerate([1, 2, 5, 30]):
    m = rng.exponential(1.0, size=(S, n)).mean(axis=1); sd = m.std()
    nums[f'clt n={n}'] = (float(m.mean()), float(sd), 1 / math.sqrt(n))
    x0, y0, W_, H_ = 18 + k * 157, 186, 140, 130
    edges = np.linspace(0, 3, 31); h_, _ = np.histogram(m, bins=edges, density=True); top = 2.4
    X = lambda v: x0 + v / 3 * W_; Y = lambda d: y0 - min(d, top) / top * H_
    for i in range(30):
        g.append(f'<g class="{cols[k]}"><rect class="pf" x="{f(X(edges[i]) + .4)}" y="{f(Y(h_[i]))}" width="{f(W_ / 30 - .8)}" height="{f(y0 - Y(h_[i]))}" style="stroke-width:.6"/></g>')
    if n > 1:
        zs = np.linspace(0.02, 2.98, 100); s_ = 1 / math.sqrt(n)
        g.append(f'<polyline class="curve" points="{poly([(X(z), Y(math.exp(-(z - 1) ** 2 / (2 * s_ * s_)) / (s_ * math.sqrt(2 * math.pi)))) for z in zs])}" style="stroke-width:1.6"/>')
    g.append(f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0 + W_}" y2="{y0}"/>')
    g.append(f'<line class="axis" x1="{X(1)}" y1="{y0}" x2="{X(1)}" y2="{y0 + 5}"/>')
    g.append(M(X(1), y0 + 20, r'\(\mu = 1\)' if k == 0 else r'\(1\)', 'sm', 'middle'))
    g.append(f'<g class="{cols[k]}">{M(x0 + W_ / 2, 24, rf"\(n = {n}\)", "pt h", "middle")}</g>')
    g.append(M(x0 + W_ / 2, 44, rf'spread \(\approx {sd:.2f}\)', 'sm', 'middle'))
g.append('</svg>'); out['clt'] = ''.join(g)
print(json.dumps(nums, default=float)); json.dump(out, open('fig24b.json', 'w'))
