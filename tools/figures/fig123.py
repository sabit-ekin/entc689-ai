# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==1.26.4", "scikit-learn==1.4.2"]
# ///
"""Figures and data of Section 12.3 (generative adversarial networks).
    cd tools/figures && uv run fig123.py            writes fig123.json, prints the numbers quoted in the text
    uv run fig123.py --paste                         also pastes the figures into site/lectures/ch12/03-gans.html
                                                     (replaces <!--FIG:name--> markers or an svg with data-fig="name")
                                                     and the ring-of-8 training snapshots into site/js/widgets-ch12c.js
The ring-of-8 data: two small GANs (NumPy, hand-written backpropagation, Adam with beta1 = 0.9, learning rate 3e-3,
6,000 steps, seed 0) trained on eight Gaussians on a circle. "plain" is the standard GAN with the non-saturating
loss; "pac" is the same GAN whose discriminator sees 4 samples at once (PacGAN, Lin et al. 2018). Everything is seeded."""
import json, math, os, re, sys
import numpy as np
from sklearn.datasets import load_digits
from svgkit import f, arrow, text, tex

HERE = os.path.dirname(os.path.abspath(__file__))
out, nums = {}, {}
SQ2PI = math.sqrt(2 * math.pi)
def npdf(x, m, s): return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * SQ2PI)
def sig(a): return 1 / (1 + np.exp(-np.clip(a, -30, 30)))
def poly(xs, ys): return ' '.join(f'{f(a)},{f(b)}' for a, b in zip(xs, ys))
def box(x, y, w, h, cls='pf', rx=10, extra=''): return f'<rect class="{cls}" x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="{rx}"{extra}/>'

DIG = load_digits()
def thumb(x, y, size, img, cls=''):
    """An 8 x 8 gray image (values 0..1) as small squares filled with the ink color."""
    c = size / 8
    s = [f'<rect x="{f(x)}" y="{f(y)}" width="{f(size)}" height="{f(size)}" rx="2" style="fill:var(--surface);stroke:var(--line)"/>']
    for i in range(8):
        for j in range(8):
            v = float(img[i * 8 + j])
            if v > 0.04: s.append(f'<rect x="{f(x + j * c)}" y="{f(y + i * c)}" width="{f(c)}" height="{f(c)}" style="fill:var(--ink);opacity:{v:.2f}"/>')
    return ''.join(s)

# ---------------- 1. the GAN pipeline (recreates deck slides 15 and 18) ----------------
real = DIG.data[DIG.target == 3][5] / 16
rng = np.random.default_rng(4)
noise = rng.random(64)
fake = np.clip(0.75 * real + 0.45 * rng.random(64) - 0.12, 0, 1)
g = ['<svg class="fig big" viewBox="0 0 640 268" role="img" aria-label="The GAN pipeline. Top row: a real image from the training set goes into the discriminator. Bottom row: random noise z goes into the generator, which makes a fake image that also goes into the discriminator. The discriminator outputs the probability that its input is real. Dotted arrows carry the feedback (gradients) back to both networks.">']
# top row: training set -> real image
g.append('<g class="p-green"><ellipse class="pf" cx="40" cy="46" rx="22" ry="7"/><path class="pf" d="M18,46 v30 a22,7 0 0 0 44,0 v-30"/><ellipse class="pf" cx="40" cy="61" rx="22" ry="7" style="fill:none"/>'
         + text(40, 104, 'training set', 'pt h', 'middle') + '</g>')
g.append(f'<g class="p-green">{arrow(68, 62, 112, 62, "ps", 2.4)}</g>')
g.append(thumb(118, 28, 68, real))
g.append(text(152, 112, 'real x', 'sm', 'middle'))
# bottom row: noise -> G -> fake
g.append(thumb(14, 160, 52, noise))
g.append(tex(40, 232, 'noise \\(\\mathbf{z}\\)', 'sm', 'middle', 12))
g.append(f'<g class="p-orange">{arrow(70, 186, 100, 186, "ps", 2.4)}'
         f'<path class="pf" d="M104,170 L180,146 L180,226 L104,202 z" style="stroke-width:2"/>{text(142, 192, "G", "pt h", "middle", " style=\"font-size:22px\"")}'
         f'{text(142, 246, "generator", "pt h", "middle")}{arrow(184, 186, 214, 186, "ps", 2.4)}</g>')
g.append(thumb(218, 152, 68, fake))
g.append(tex(252, 238, 'fake \\(G(\\mathbf{z})\\)', 'sm', 'middle', 12))
# both into D
g.append(f'<g class="p-slate">{arrow(190, 62, 330, 62, "ps", 2)}<line class="ps" x1="330" y1="62" x2="350" y2="62" style="stroke-width:2"/>'
         f'{arrow(350, 62, 350, 112, "ps", 2)}{arrow(290, 186, 350, 186, "ps", 2)}{arrow(350, 186, 350, 158, "ps", 2)}</g>')
g.append(f'<g class="p-blue"><path class="pf" d="M322,112 L410,124 L410,148 L322,160 z" style="stroke-width:2"/>{text(366, 141, "D", "pt h", "middle", " style=\"font-size:22px\"")}'
         f'{text(366, 98, "discriminator", "pt h", "middle")}{arrow(414, 136, 446, 136, "ps", 2.4)}</g>')
g.append(box(450, 104, 74, 64, 'pf', 10, ' style="fill:var(--surface);stroke:var(--line);stroke-width:1.6"'))
g.append(tex(487, 128, '\\(D(\\mathbf{x})\\)', 'sm', 'middle', 13))
g.append(text(487, 156, '= 0.83', 'h', 'middle'))
g.append(f'<g class="p-green">{arrow(528, 124, 566, 92, "ps", 2.4)}{text(572, 92, "real (1)", "pt h", "start")}</g>')
g.append(f'<g class="p-rose">{arrow(528, 150, 566, 182, "ps", 2.4)}{text(572, 188, "fake (0)", "pt h", "start")}</g>')
# feedback, dotted
g.append('<g class="p-purple"><path class="ps" d="M487,172 V258 H142 V250" style="stroke-width:2;stroke-dasharray:3 5"/><path class="ps" d="M366,258 V166" style="stroke-width:2;stroke-dasharray:3 5"/>'
         + text(600, 256, 'gradients', 'pt sm', 'end') + '</g>')
g.append('</svg>'); out['pipeline'] = ''.join(g)

# ---------------- 2. the optimal discriminator ----------------
md, sd, mg, sg = -1.0, 0.6, 1.8, 1.0
xs = np.linspace(-4, 5, 361)
pdat, pgen = npdf(xs, md, sd), npdf(xs, mg, sg)
dstar = pdat / (pdat + pgen)
# where D* = 1/2: p_data = p_g, solved on the grid
k = np.where(np.diff(np.sign(pdat - pgen)) != 0)[0]
cross = [float(xs[i] - (pdat - pgen)[i] * (xs[i + 1] - xs[i]) / ((pdat - pgen)[i + 1] - (pdat - pgen)[i])) for i in k]
nums['dstar_half_at'] = [round(c, 3) for c in cross]
x0, x1, ox, W_, base, top = -4, 5, 40, 560, 196, 30
X = lambda v: ox + (v - x0) / (x1 - x0) * W_
Yd = lambda v: base - v / 0.7 * (base - top)          # densities, max 0.665
Yp = lambda v: base - v * (base - top)                 # probabilities 0..1
g = ['<svg class="fig big" viewBox="0 0 640 230" role="img" aria-label="Data density p_data (dashed) centered at minus 1 and generator density p_g centered at 1.8. The optimal discriminator D star equals p_data over p_data plus p_g: close to 1 where only real data lives, close to 0 where only fakes live, and exactly one half where the two densities are equal.">']
g.append(f'<line class="axis" x1="{ox}" y1="{base}" x2="{ox + W_}" y2="{base}"/>')
for v in range(-4, 6):
    g.append(f'<line class="axis" x1="{f(X(v))}" y1="{base}" x2="{f(X(v))}" y2="{base + 4}"/>' + text(X(v), base + 16, str(v).replace('-', '−'), 'sm', 'middle'))
for p, lab in [(0, '0'), (0.5, '½'), (1, '1')]:
    g.append(f'<line x1="{ox}" y1="{f(Yp(p))}" x2="{ox + W_}" y2="{f(Yp(p))}" style="stroke:var(--line);stroke-dasharray:2 4"/>' + text(ox + W_ + 6, Yp(p) + 4, lab, 'sm', 'start'))
g.append(f'<g class="p-blue"><polyline class="ps" points="{poly(X(xs), Yd(pdat))}" style="stroke-dasharray:6 5"/>{tex(X(md) - 26, Yd(npdf(md, md, sd)) - 4, "\\(p_{\\text{data}}\\)", "pt", "end", 15)}</g>')
g.append(f'<g class="p-orange"><polyline class="ps" points="{poly(X(xs), Yd(pgen))}"/>{tex(X(mg) + 30, Yd(npdf(mg, mg, sg)) - 2, "\\(p_g\\)", "pt", "start", 15)}</g>')
g.append(f'<g class="p-purple"><polyline class="ps" points="{poly(X(xs), Yp(dstar))}" style="stroke-width:3"/>{tex(X(-3.9), Yp(1) - 10, "\\(D^*(x)\\)", "pt", "start", 15)}')
for c in cross:
    if -4 < c < 5: g.append(f'<circle class="pd" cx="{f(X(c))}" cy="{f(Yp(0.5))}" r="5"/>')
g.append('</g>')
c = [c for c in cross if -4 < c < 5][0]
g.append(text(X(c) + 10, Yp(0.5) - 10, f'D* = ½ where the curves cross (x = {c:.2f})', 'sm', 'start'))
g.append(text(X(-4) + 2, 222, 'real data only: D* ≈ 1', 'sm', 'start') + text(X(5) - 2, 222, 'fakes only: D* ≈ 0', 'sm', 'end'))
g.append('</svg>'); out['dstarfig'] = ''.join(g)

# worked examples
nums['ex_dstar_point'] = 0.30 / (0.30 + 0.10)
xg = np.linspace(-12, 14, 260001); dx = xg[1] - xg[0]
def js(p, q):
    m = 0.5 * (p + q)
    a = np.where(p > 0, p * np.log(np.where(p > 0, p, 1) / np.where(m > 0, m, 1)), 0)
    b = np.where(q > 0, q * np.log(np.where(q > 0, q, 1) / np.where(m > 0, m, 1)), 0)
    return 0.5 * (a.sum() + b.sum()) * dx
p1, p2 = npdf(xg, 0, 1), npdf(xg, 2, 1)
d1 = p1 / (p1 + p2)
V = ((p1 * np.log(d1)).sum() + (p2 * np.log(1 - d1)).sum()) * dx
nums['ex_gauss'] = dict(dstar_at_0=float(1 / (1 + math.exp(-2))), dstar_at_1=0.5, dstar_at_2=float(1 / (1 + math.exp(2))),
                        V=round(float(V), 4), JS=round(float(js(p1, p2)), 4), minus_log4=round(-math.log(4), 4),
                        check=round(float(-math.log(4) + 2 * js(p1, p2)), 4))
pq = npdf(xg, md, sd), npdf(xg, mg, sg)
nums['stage_JS'] = round(float(js(*pq)), 4)
nums['log2'] = round(math.log(2), 4)

# ---------------- 3. the training loop (deck slide 23) ----------------
steps = [('p-green', 'Real batch', 'x₁ … x_m from the data'), ('p-slate', 'Noise batch', 'z₁ … z_m ~ N(0, I)'),
         ('p-blue', 'Update D', 'one gradient ascent step on V'), ('p-slate', 'Fresh noise', 'new z₁ … z_m'),
         ('p-orange', 'Update G', 'one step that raises log D(G(z))')]
g = ['<svg class="fig big" viewBox="0 0 640 200" role="img" aria-label="The GAN training loop: take a batch of real data and a batch of noise, update the discriminator, draw fresh noise, update the generator, and repeat.">']
for i, (col, h, s) in enumerate(steps):
    x = 8 + i * 127
    g.append(f'<g class="{col} f">{box(x, 40, 114, 96, "pf", 12, " style=\"stroke-width:2\"")}<circle class="pd" cx="{x + 20}" cy="62" r="13"/>'
             f'<text x="{x + 20}" y="67" text-anchor="middle" style="fill:var(--surface);font:700 14px var(--ui)">{i + 1}</text>'
             f'{text(x + 40, 67, h, "pt h", "start", " style=\"font-size:14px\"")}'
             f'<foreignObject x="{x + 6}" y="82" width="102" height="52"><div xmlns="http://www.w3.org/1999/xhtml" class="fo" style="font-size:11.5px;white-space:normal;text-align:center;font-weight:500">{s}</div></foreignObject>')
    if i < 4: g.append(f'<g class="p-slate">{arrow(x + 115, 88, x + 126, 88, "ps", 2, 7)}</g>')
    g.append('</g>')
g.append('<g class="p-purple f"><path class="ps" d="M577,138 V168 H65 V144" style="stroke-width:2.2"/><path class="pd" d="M65,138 l-6,10 h12 z"/>'
         + text(320, 186, 'repeat until the samples look right (or training breaks down)', 'pt sm', 'middle') + '</g>')
g.append(text(134, 26, 'train the detective', 'sm', 'middle') + text(452, 26, 'train the counterfeiter', 'sm', 'middle'))
g.append('</svg>'); out['loop'] = ''.join(g)

# ---------------- 4. saturating versus non-saturating generator loss ----------------
D = np.linspace(0.002, 0.998, 400)
ox, W_, base, top = 60, 470, 190, 22
X = lambda v: ox + v * W_
Y = lambda v: (base + top) / 2 - v / 5.0 * (base - top) / 2     # y from -5 to 5
g = ['<svg class="fig big" viewBox="0 0 640 214" role="img" aria-label="Two generator losses plotted against D of G of z, the discriminator\'s score for a fake. The original minimax loss log(1 minus D) is flat near zero, where training starts, so the generator gets almost no gradient. The non-saturating loss minus log D is steep there, so the generator learns fast.">']
g.append(f'<line class="axis" x1="{ox}" y1="{f(Y(0))}" x2="{ox + W_}" y2="{f(Y(0))}"/><line class="axis" x1="{ox}" y1="{top}" x2="{ox}" y2="{base}"/>')
for v in (0, 0.25, 0.5, 0.75, 1):
    g.append(f'<line class="axis" x1="{f(X(v))}" y1="{f(Y(0))}" x2="{f(X(v))}" y2="{f(Y(0) + 4)}"/>' + text(X(v), Y(0) + 16, f'{v:g}', 'sm', 'middle'))
for v in (-4, -2, 2, 4):
    g.append(text(ox - 6, Y(v) + 4, str(v).replace('-', '−'), 'sm', 'end'))
g.append(f'<rect x="{ox}" y="{top}" width="{f(0.12 * W_)}" height="{base - top}" style="fill:var(--p-rose-soft);opacity:.8"/>')
g.append(text(ox + 0.06 * W_, base - 6, 'start of training', 'sm', 'middle'))
g.append(f'<g class="p-slate"><polyline class="ps" points="{poly(X(D), Y(np.log(1 - D)))}"/>{tex(X(0.62), Y(math.log(1 - 0.62)) + 26, "minimax: \\(\\log(1 - D)\\)", "pt", "start", 14)}</g>')
g.append(f'<g class="p-orange"><polyline class="ps" points="{poly(X(D), Y(-np.log(D)))}" style="stroke-width:3"/>{tex(X(0.2), Y(-math.log(0.2)) - 10, "non-saturating: \\(-\\log D\\)", "pt", "start", 14)}</g>')
g.append(tex(X(0.5), base + 22, 'the discriminator\'s score for a fake, \\(D(G(\\mathbf{z}))\\)', 'sm', 'middle', 12))
g.append(text(ox + W_ + 10, 40, 'generator', 'sm', 'start') + text(ox + W_ + 10, 54, 'loss (G makes', 'sm', 'start') + text(ox + W_ + 10, 68, 'it smaller)', 'sm', 'start'))
g.append('</svg>'); out['nonsat'] = ''.join(g)
a = math.log(0.01 / 0.99)
nums['nonsat'] = dict(D=0.01, slope_minimax=round(-1 / (1 + math.exp(-a)), 3), slope_nonsat=round(-(1 - 1 / (1 + math.exp(-a))), 3))

# ---------------- 5. JS versus Wasserstein for two point masses ----------------
ox, W_, base, top = 50, 380, 180, 30
X = lambda v: ox + (v + 2) / 4 * W_
Y = lambda v: base - v / 2.0 * (base - top)
th = np.linspace(-2, 2, 401)
g = ['<svg class="fig big" viewBox="0 0 640 214" role="img" aria-label="Two spikes, real data at 0 and the generator at theta. As theta moves, the Jensen-Shannon divergence stays at log 2 (flat, no gradient) until the spikes coincide, while the Wasserstein distance equals the absolute value of theta and always points toward the data.">']
g.append(f'<line class="axis" x1="{ox}" y1="{base}" x2="{ox + W_}" y2="{base}"/><line class="axis" x1="{f(X(0))}" y1="{top - 6}" x2="{f(X(0))}" y2="{base}"/>')
for v in (-2, -1, 0, 1, 2):
    g.append(f'<line class="axis" x1="{f(X(v))}" y1="{base}" x2="{f(X(v))}" y2="{base + 4}"/>' + text(X(v), base + 16, str(v).replace('-', '−'), 'sm', 'middle'))
g.append(tex(X(2.0) + 4, base + 4, '\\(\\theta\\)', 'sm', 'start', 13))
g.append(f'<g class="p-blue"><polyline class="ps" points="{poly(X(th), Y(np.abs(th)))}" style="stroke-width:3"/>{tex(X(1.15), Y(1.5) - 2, "Wasserstein \\(|\\theta|\\)", "pt", "start", 14)}</g>')
L2 = math.log(2)
g.append(f'<g class="p-rose"><line class="ps" x1="{f(X(-2))}" y1="{f(Y(L2))}" x2="{f(X(-0.02))}" y2="{f(Y(L2))}" style="stroke-width:3"/><line class="ps" x1="{f(X(0.02))}" y1="{f(Y(L2))}" x2="{f(X(2))}" y2="{f(Y(L2))}" style="stroke-width:3"/>'
         f'<circle class="pd" cx="{f(X(0))}" cy="{f(Y(0))}" r="4.5"/>{tex(X(-1.95), Y(L2) - 10, "Jensen–Shannon: \\(\\log 2 = 0.693\\)", "pt", "start", 13)}</g>')
# inset: the two spikes
ix = 470
g.append(box(ix, 40, 160, 120, '', 10, ' style="fill:var(--sunk);stroke:var(--line)"'))
g.append(f'<line class="axis" x1="{ix + 14}" y1="130" x2="{ix + 146}" y2="130"/>')
g.append(f'<g class="p-blue"><line class="ps" x1="{ix + 50}" y1="130" x2="{ix + 50}" y2="62" style="stroke-width:4"/>{text(ix + 50, 148, "data at 0", "pt sm", "middle")}</g>')
g.append(f'<g class="p-orange"><line class="ps" x1="{ix + 112}" y1="130" x2="{ix + 112}" y2="62" style="stroke-width:4"/>{tex(ix + 112, 152, "\\(G\\) at \\(\\theta\\)", "pt sm", "middle", 11)}</g>')
g.append(f'<g class="p-slate">{arrow(ix + 104, 80, ix + 60, 80, "ps", 2, 7)}</g>')
g.append(text(ix + 80, 34, 'no overlap at all', 'sm', 'middle'))
g.append('</svg>'); out['wgan'] = ''.join(g)

# ---------------- 6. DCGAN generator ----------------
layers = [('z', 1, 100, '100'), ('4×4×1024', 4, 1024, ''), ('8×8×512', 8, 512, ''), ('16×16×256', 16, 256, ''), ('32×32×128', 32, 128, ''), ('64×64×3', 64, 3, '')]
g = ['<svg class="fig big" viewBox="0 0 640 220" role="img" aria-label="The DCGAN generator: a 100-number noise vector is projected to a 4 by 4 grid with 1024 channels, and four transposed convolutions double the size and halve the channels each time: 8 by 8 by 512, 16 by 16 by 256, 32 by 32 by 128, and a 64 by 64 color image.">']
x = 14
cols = ['p-slate', 'p-orange', 'p-orange', 'p-orange', 'p-orange', 'p-green']
for i, (lab, s, ch, _) in enumerate(layers):
    h = 14 + 24 * math.log2(s) if i else 120       # height grows with the spatial size
    dep = 6 + 7 * math.log2(ch) / 2 if i < 5 else 6  # depth with the channel count
    w = 10 if i == 0 else dep
    y = 110 - h / 2
    sk = min(14, h * 0.18)
    g.append(f'<g class="{cols[i]}"><path class="pf" d="M{f(x)},{f(y)} l{f(sk)},{f(-sk)} h{f(w)} l{f(-sk)},{f(sk)} z" style="stroke-width:1.4"/>'
             f'<path class="pf" d="M{f(x + w)},{f(y)} l{f(sk)},{f(-sk)} v{f(h)} l{f(-sk)},{f(sk)} z" style="stroke-width:1.4;opacity:.75"/>'
             f'{box(x, y, w, h, "pf", 1, " style=\"stroke-width:1.4\"")}'
             f'{text(x + w / 2 + sk / 2, 200, lab, "pt sm", "middle", " style=\"font-weight:700\"")}</g>')
    if i == 0: g.append(text(x + 5, 182, 'noise', 'sm', 'middle'))
    nx = x + w + sk + (34 if i < 5 else 0)
    if i < 5:
        g.append(f'<g class="p-slate">{arrow(x + w + sk + 4, 110, nx - 4, 110, "ps", 1.8, 7)}</g>')
        g.append(text((x + w + sk + nx) / 2, 98, 'project' if i == 0 else 'up ×2', 'sm', 'middle'))
    x = nx
g.append(text(320, 22, 'each step: transposed convolution, batch normalization, ReLU (tanh at the end)', 'sm', 'middle'))
g.append('</svg>'); out['dcgan'] = ''.join(g)

# ---------------- 7. conditional GAN ----------------
seven = DIG.data[DIG.target == 7][2] / 16
g = ['<svg class="fig big" viewBox="0 0 640 210" role="img" aria-label="A conditional GAN. The label y, here the digit 7, is given to the generator together with the noise z, and to the discriminator together with the image. The generator must make a 7, and the discriminator judges whether the image is a real 7.">']
g.append(f'<g class="p-gold">{box(20, 82, 74, 46, "pf", 10, " style=\"stroke-width:2\"")}{tex(57, 108, "label \\(y = 7\\)", "pt h", "middle", 14)}</g>')
g.append(thumb(26, 148, 40, np.random.default_rng(2).random(64)))
g.append(tex(84, 174, '\\(\\mathbf{z}\\)', 'sm', 'start', 14))
g.append(f'<g class="p-gold">{arrow(96, 100, 154, 100, "ps", 2.2)}<path class="ps" d="M94,112 C340,126 300,30 410,72" style="stroke-width:2.2"/><path class="pd" d="M418,76 l-11,-1 4,-8 z"/></g>')
g.append(f'<g class="p-slate">{arrow(68, 166, 154, 124, "ps", 2)}</g>')
g.append(f'<g class="p-orange"><path class="pf" d="M158,92 L230,72 L230,148 L158,128 z" style="stroke-width:2"/>{text(194, 116, "G", "pt h", "middle", " style=\"font-size:20px\"")}{arrow(234, 110, 268, 110, "ps", 2.2)}</g>')
g.append(thumb(272, 80, 60, seven))
g.append(f'<g class="p-slate">{arrow(336, 110, 412, 104, "ps", 2)}</g>')
g.append(f'<g class="p-blue"><path class="pf" d="M416,70 L496,84 L496,112 L416,126 z" style="stroke-width:2"/>{text(456, 104, "D", "pt h", "middle", " style=\"font-size:20px\"")}{arrow(500, 98, 530, 98, "ps", 2.2)}</g>')
g.append(text(536, 92, 'a real 7?', 'h', 'start') + text(536, 110, 'yes / no', 'sm', 'start'))
g.append(text(302, 160, 'G(z, y)', 'sm', 'middle') + text(456, 150, 'D(x, y)', 'sm', 'middle'))
g.append('</svg>'); out['cgan'] = ''.join(g)

# ---------------- 8. image-to-image: pix2pix and CycleGAN ----------------
g = ['<svg class="fig big" viewBox="0 0 640 230" role="img" aria-label="Left, pix2pix: paired examples; a generator turns an input image (for example an edge drawing) into an output image (a photo), trained with an adversarial loss plus a pixel loss against the true output. Right, CycleGAN: two unpaired collections X and Y; a generator G maps X to Y and a second generator F maps Y back to X, and going around the cycle must return the original image.">']
g.append(box(8, 10, 300, 210, '', 12, ' style="fill:var(--sunk);stroke:var(--line)"') + box(332, 10, 300, 210, '', 12, ' style="fill:var(--sunk);stroke:var(--line)"'))
g.append(text(158, 34, 'pix2pix: paired data', 'h', 'middle') + text(482, 34, 'CycleGAN: unpaired data', 'h', 'middle'))
# pix2pix: edge drawing -> G -> photo, compared with the true photo
edge = np.zeros(64); img = DIG.data[DIG.target == 0][1] / 16
for i in range(8):
    for j in range(8):
        v = img[i * 8 + j]
        nb = [img[a * 8 + b] for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)) if 0 <= a < 8 and 0 <= b < 8]
        edge[i * 8 + j] = 1.0 if v > 0.4 and min(nb + [0] * (4 - len(nb))) < 0.4 else 0
g.append(thumb(24, 70, 58, edge) + text(53, 146, 'input', 'sm', 'middle'))
g.append(f'<g class="p-orange">{arrow(86, 99, 112, 99, "ps", 2)}<path class="pf" d="M116,78 L168,62 L168,136 L116,120 z" style="stroke-width:2"/>{text(142, 104, "G", "pt h", "middle")}{arrow(172, 99, 198, 99, "ps", 2)}</g>')
g.append(thumb(202, 70, 58, img) + text(231, 146, 'output', 'sm', 'middle'))
g.append(f'<g class="p-blue">{text(158, 176, "loss = adversarial (D) + λ · |output − true|", "pt sm", "middle")}</g>')
g.append(text(158, 196, 'needs the true output for every input', 'sm', 'middle'))
# CycleGAN: two domains with G and F
g.append(f'<g class="p-teal"><ellipse class="pf" cx="400" cy="118" rx="46" ry="58" style="stroke-width:2"/>{text(400, 112, "X", "pt h", "middle", " style=\"font-size:20px\"")}{text(400, 132, "summer photos", "pt sm", "middle")}</g>')
g.append(f'<g class="p-purple"><ellipse class="pf" cx="566" cy="118" rx="46" ry="58" style="stroke-width:2"/>{text(566, 112, "Y", "pt h", "middle", " style=\"font-size:20px\"")}{text(566, 132, "winter photos", "pt sm", "middle")}</g>')
g.append(f'<g class="p-orange"><path class="ps" d="M440,86 Q483,58 526,86" style="stroke-width:2.4"/><path class="pd" d="M531,90 l-11,-1 4,-8 z"/>{text(483, 62, "G: X → Y", "pt sm", "middle", " style=\"font-weight:700\"")}</g>')
g.append(f'<g class="p-rose"><path class="ps" d="M526,150 Q483,178 440,150" style="stroke-width:2.4"/><path class="pd" d="M435,146 l11,1 -4,8 z"/>{text(483, 186, "F: Y → X", "pt sm", "middle", " style=\"font-weight:700\"")}</g>')
g.append(tex(482, 210, 'cycle: \\(F(G(\\mathbf{x})) \\approx \\mathbf{x}\\)', 'sm', 'middle', 12))
g.append('</svg>'); out['img2img'] = ''.join(g)

# ---------------- 9. StyleGAN ----------------
g = ['<svg class="fig big" viewBox="0 0 640 250" role="img" aria-label="StyleGAN. A mapping network of eight fully connected layers turns the noise z into a style vector w. The synthesis network starts from a learned constant 4 by 4 block and doubles the resolution up to 1024 by 1024; at every resolution the style w is injected, and random noise adds fine detail. Styles at coarse resolutions set pose and face shape, middle ones facial features, fine ones color and texture.">']
g.append(f'<g class="p-slate">{box(14, 30, 42, 26, "pf", 6)}{tex(35, 48, "\\(\\mathbf{z}\\)", "pt", "middle", 14)}</g>')
g.append(f'<g class="p-purple">')
for i in range(8):
    g.append(box(14, 66 + i * 17, 42, 12, 'pf', 3))
g.append(f'{text(35, 222, "mapping", "pt sm", "middle", " style=\"font-weight:700\"")}{text(35, 236, "8 layers", "pt sm", "middle")}</g>')
g.append(f'<g class="p-purple">{box(76, 120, 42, 26, "pf", 6, " style=\"stroke-width:2\"")}{tex(97, 138, "\\(\\mathbf{w}\\)", "pt", "middle", 14)}{arrow(56, 133, 74, 133, "ps", 2, 6)}</g>')
res = ['4²', '8²', '16²', '32²', '64²', '128²', '256²', '1024²']
bands = [('p-blue', 'coarse: pose, face shape', 0, 2), ('p-teal', 'middle: features, eyes', 2, 4), ('p-gold', 'fine: color, texture', 4, 8)]
for col, lab, a, b in bands:
    xa, xb = 150 + a * 58, 150 + b * 58 - 8
    g.append(f'<g class="{col}">{box(xa - 4, 172, xb - xa + 8, 26, "pf", 8)}{text((xa + xb) / 2, 189, lab, "pt sm", "middle", " style=\"font-weight:700\"")}</g>')
for i, r in enumerate(res):
    x = 150 + i * 58; s = 16 + i * 4.5
    col = 'p-blue' if i < 2 else 'p-teal' if i < 4 else 'p-gold'
    g.append(f'<g class="{col}">{box(x, 120 - s / 2 + 13, 50, s, "pf", 4, " style=\"stroke-width:1.8\"")}{text(x + 25, 138 + s / 2 + 2 - s / 2 + 4, r, "pt sm", "middle", " style=\"font-weight:700\"")}</g>')
    if i: g.append(f'<g class="p-slate">{arrow(x - 8, 133, x - 1, 133, "ps", 1.6, 5)}</g>')
    g.append(f'<g class="p-purple"><line class="ps" x1="{x + 25}" y1="70" x2="{x + 25}" y2="{f(120 - s / 2 + 11)}" style="stroke-width:1.6"/></g>')
    g.append(f'<g class="p-slate"><circle class="pf" cx="{x + 42}" cy="{f(120 - s / 2 + 2)}" r="4"/></g>')
g.append(f'<g class="p-purple"><path class="ps" d="M118,128 H130 V70 H581" style="stroke-width:1.6"/>{text(370, 62, "the style w enters at every resolution", "pt sm", "middle")}</g>')
g.append(text(150, 108 - 2, 'const', 'sm', 'start'))
g.append(text(592, 214, '○ = random noise for fine detail', 'sm', 'end'))
g.append(text(370, 236, 'style mixing: take the coarse styles from one face and the fine styles from another', 'sm', 'middle'))
g.append('</svg>'); out['stylegan'] = ''.join(g)

# ---------------- 10. ring-of-8 training runs for the widget ----------------
def ring(n, rng, std=0.05):
    k = rng.integers(0, 8, n); t = 2 * np.pi * k / 8
    return np.c_[2 * np.cos(t), 2 * np.sin(t)] + std * rng.standard_normal((n, 2))
class MLP:
    def __init__(s, sizes, rng):
        s.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        s.b = [np.zeros(b) for b in sizes[1:]]
        s.m = [np.zeros_like(p) for p in s.W + s.b]; s.v = [np.zeros_like(p) for p in s.W + s.b]; s.t = 0
    def fwd(s, x):
        s.h = [x]
        for i, (W, b) in enumerate(zip(s.W, s.b)):
            x = x @ W + b
            if i < len(s.W) - 1: x = np.where(x > 0, x, 0.2 * x)       # leaky ReLU
            s.h.append(x)
        return x
    def bwd(s, gr):
        gW, gb = [None] * len(s.W), [None] * len(s.W)
        for i in reversed(range(len(s.W))):
            if i < len(s.W) - 1: gr = gr * np.where(s.h[i + 1] > 0, 1, 0.2)
            gW[i] = s.h[i].T @ gr; gb[i] = gr.sum(0); gr = gr @ s.W[i].T
        return gW, gb, gr
    def adam(s, gW, gb, lr, b1=0.9, b2=0.999):
        s.t += 1
        for j, (p, gr) in enumerate(zip(s.W + s.b, gW + gb)):
            s.m[j] = b1 * s.m[j] + (1 - b1) * gr; s.v[j] = b2 * s.v[j] + (1 - b2) * gr * gr
            p -= lr * (s.m[j] / (1 - b1 ** s.t)) / (np.sqrt(s.v[j] / (1 - b2 ** s.t)) + 1e-8)
def train_ring(pac, seed=0, steps=6000, every=300, H=64, n=128, lr=3e-3, npts=160):
    rng = np.random.default_rng(seed)
    G, Dn = MLP([2, H, H, 2], rng), MLP([2 * pac, H, H, 1], rng)
    zfix = np.random.default_rng(99).standard_normal((npts, 2))
    snaps = []
    for t in range(steps + 1):
        if t % every == 0: snaps.append(G.fwd(zfix).copy())
        if t == steps: break
        xr = ring(n * pac, rng).reshape(n, 2 * pac); xf = G.fwd(rng.standard_normal((n * pac, 2))).reshape(n, 2 * pac)
        ar = Dn.fwd(xr); gWr, gbr, _ = Dn.bwd(-(1 - sig(ar)) / n)
        af = Dn.fwd(xf); gWf, gbf, _ = Dn.bwd(sig(af) / n)
        Dn.adam([u + v for u, v in zip(gWr, gWf)], [u + v for u, v in zip(gbr, gbf)], lr)
        z = rng.standard_normal((n * pac, 2)); xf = G.fwd(z)
        af = Dn.fwd(xf.reshape(n, 2 * pac)); _, _, gx = Dn.bwd(-(1 - sig(af)) / n)     # non-saturating loss
        gW, gb, _ = G.bwd(gx.reshape(n * pac, 2)); G.adam(gW, gb, lr)
    return snaps
def coverage(x):
    t = 2 * np.pi * np.arange(8) / 8; C = np.c_[2 * np.cos(t), 2 * np.sin(t)]
    d = np.linalg.norm(x[:, None] - C[None], axis=2); k = d.argmin(1); ok = d.min(1) < 0.6
    return np.bincount(k[ok], minlength=8), float(ok.mean())
RINGS = {}
for name, pac in (('plain', 1), ('pac', 4)):
    sn = train_ring(pac)
    cov = [coverage(s) for s in sn]
    RINGS[name] = {'pts': [np.round(s * 100).astype(int).flatten().tolist() for s in sn],
                   'counts': [c[0].tolist() for c in cov], 'near': [round(c[1], 3) for c in cov]}
    nums['ring_' + name] = {'modes_ge8': [int((c[0] >= 8).sum()) for c in cov], 'final_counts': cov[-1][0].tolist(), 'near_final': round(cov[-1][1], 3)}
RINGS['every'] = 300

json.dump(out, open(os.path.join(HERE, 'fig123.json'), 'w'))
print(json.dumps(nums, indent=1))

if '--paste' in sys.argv:
    p = os.path.join(HERE, '../../site/lectures/ch12/03-gans.html')
    s = open(p).read()
    for k, v in out.items():
        v = v.replace('<svg ', f'<svg data-fig="{k}" ', 1)
        s2 = s.replace(f'<!--FIG:{k}-->', v)
        if s2 == s:
            s2 = re.sub(r'<svg data-fig="%s" .*?</svg>' % k, lambda m: v, s, flags=re.S)
        s = s2
    open(p, 'w').write(s)
    w = os.path.join(HERE, '../../site/js/widgets-ch12c.js')
    js_src = open(w).read()
    blob = json.dumps(RINGS, separators=(',', ':'))
    js_src = re.sub(r'/\*RING-DATA-START\*/.*?/\*RING-DATA-END\*/', lambda m: '/*RING-DATA-START*/' + blob + '/*RING-DATA-END*/', js_src, flags=re.S)
    open(w, 'w').write(js_src)
    print('pasted into', p, 'and', w, len(blob) // 1024, 'KB ring data')
