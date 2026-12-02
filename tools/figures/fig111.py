# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==1.26.4", "matplotlib", "scikit-learn==1.4.2"]
# ///
"""Figures of Section 11.1 (what generative models learn). Writes fig111.json (one SVG string per figure)
and prints the numbers quoted in the text.   cd tools/figures && uv run fig111.py
Then paste with:  uv run fig111.py --paste   (replaces <!--FIG:name--> markers, or an existing figure that
carries data-fig="name", in site/lectures/ch11/01-generative-modeling.html)."""
import json, math, os, re, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from svgkit import f, arrow, text

HERE = os.path.dirname(os.path.abspath(__file__))
out, nums = {}, {}

def contour_paths(X, Y, Z, levels):
    cs = plt.contour(X, Y, Z, levels=levels)
    res = []
    for lev, segs in zip(cs.levels, cs.allsegs):
        res.append((lev, [s for s in segs if len(s) > 2]))
    plt.close('all')
    return res

def path_d(seg, tx, ty):
    return 'M' + ' L'.join(f'{f(tx(x))},{f(ty(y))}' for x, y in seg[::2]) + ' z'

# ---------------- 1. discriminative vs generative ----------------
rng = np.random.default_rng(3)
mA, mB, S = np.array([-1.2, 0.6]), np.array([1.2, -0.5]), np.array([[0.55, 0.25], [0.25, 0.45]])
A = rng.multivariate_normal(mA, S, 28); B = rng.multivariate_normal(mB, S, 28)
NA = rng.multivariate_normal(mA, S, 7); NB = rng.multivariate_normal(mB, S, 7)
Si = np.linalg.inv(S); wv = Si @ (mB - mA); b0 = -0.5 * (mB @ Si @ mB - mA @ Si @ mA)   # equal priors: shared-covariance boundary
W_, H_ = 290, 230
def panel(ox):
    tx = lambda x: ox + W_ / 2 + x * 44; ty = lambda y: 144 - y * 40
    return tx, ty
g = ['<svg class="fig big" viewBox="0 0 640 262" role="img" aria-label="Two panels with the same two classes of points. Left, discriminative: a straight boundary line separates the classes; the model answers which class a point belongs to. Right, generative: oval contours describe where each class lives, and new points (hollow) are drawn from them.">']
for k, ox in enumerate([10, 340]):
    tx, ty = panel(ox)
    g.append(f'<rect x="{ox}" y="34" width="{W_}" height="{H_-10}" rx="10" style="fill:var(--sunk);stroke:var(--line)"/>')
    g.append(f'<clipPath id="c11s1clip{k}"><rect x="{ox}" y="34" width="{W_}" height="{H_-10}" rx="10"/></clipPath><g clip-path="url(#c11s1clip{k})">')
    if k == 0:
        # line w.x + b0 = 0 clipped to the panel box
        xs = np.linspace(-2.7, 2.7, 2); ys = -(wv[0] * xs + b0) / wv[1]
        g.append(f'<g class="p-purple"><line class="ps" x1="{f(tx(xs[0]))}" y1="{f(ty(ys[0]))}" x2="{f(tx(xs[1]))}" y2="{f(ty(ys[1]))}" style="stroke-width:3"/></g>')
    else:
        gx = np.linspace(-3, 3, 200); gy = np.linspace(-2.1, 2.1, 160); X, Y = np.meshgrid(gx, gy)
        for m, col in [(mA, 'p-blue'), (mB, 'p-orange')]:
            D = np.stack([X - m[0], Y - m[1]], -1); q = np.einsum('...i,ij,...j->...', D, Si, D)
            for lev, segs in contour_paths(X, Y, q, [1, 4]):
                for s in segs:
                    g.append(f'<g class="{col}"><path class="ps" d="{path_d(s, tx, ty)}" style="stroke-width:1.6;fill:var(--ps);fill-opacity:{.55 if lev < 2 else .3}"/></g>')
    for pts, col in [(A, 'p-blue'), (B, 'p-orange')]:
        g.append(f'<g class="{col}">' + ''.join(f'<circle class="pd" cx="{f(tx(x))}" cy="{f(ty(y))}" r="3.6" style="opacity:{.35 if k else 1}"/>' for x, y in pts) + '</g>')
    g.append('</g>')
    if k:
        g.append('<g class="f">')
        for pts, col in [(NA, 'p-blue'), (NB, 'p-orange')]:
            g.append(f'<g class="{col}">' + ''.join(f'<path class="ps" d="M{f(tx(x))},{f(ty(y) - 6)} l6,6 -6,6 -6,-6 z" style="stroke-width:2;fill:var(--surface)"/>' for x, y in pts) + '</g>')
        g.append('</g>')
g.append(f'<g class="p-purple">{text(10 + W_/2, 22, "Discriminative: which class?", "pt h", "middle")}</g>')
g.append(f'<g class="p-teal">{text(340 + W_/2, 22, "Generative: what does data look like?", "pt h", "middle")}</g>')
g.append(text(10 + W_/2, 244, 'learns p(y | x): a boundary', 'sm', 'middle'))
g.append(text(340 + W_/2, 244, 'learns p(x | y); ◇ = new samples', 'sm', 'middle'))
g.append('</svg>'); out['discgen'] = ''.join(g)

# ---------------- 2. learn, then sample ----------------
rng = np.random.default_rng(5)
t = rng.uniform(0.15, np.pi - 0.15, 90)
D = np.c_[1.3 * np.cos(t), 1.3 * np.sin(t) - 0.55] + rng.normal(0, 0.13, (90, 2))
h = 0.22
gx = np.linspace(-2, 2, 160); gy = np.linspace(-1.2, 1.3, 120); X, Y = np.meshgrid(gx, gy)
Z = np.zeros_like(X)
for x, y in D: Z += np.exp(-((X - x) ** 2 + (Y - y) ** 2) / (2 * h * h))
Z /= len(D) * 2 * np.pi * h * h
idx = rng.integers(0, len(D), 40); NS = D[idx] + rng.normal(0, h, (40, 2))
g = ['<svg class="fig big" viewBox="0 0 640 220" role="img" aria-label="Three panels. Training data: 90 points along an arch. The fitted model: contour lines of a density that follows the arch. New samples: 40 new points drawn from the model, also along the arch but not copies of the training points.">']
for k, (ox, title, col) in enumerate([(8, 'training data', 'p-slate'), (226, 'model p_θ(x)', 'p-blue'), (444, 'new samples', 'p-orange')]):
    tx = lambda x, ox=ox: ox + 94 + x * 44; ty = lambda y: 118 - y * 44
    g.append(f'<rect x="{ox}" y="32" width="188" height="150" rx="10" style="fill:var(--sunk);stroke:var(--line)"/>')
    g.append(f'<g class="{col}">{text(ox + 94, 22, title, "pt h", "middle")}</g>')
    if k == 0:
        g.append('<g class="p-slate">' + ''.join(f'<circle class="pd" cx="{f(tx(x))}" cy="{f(ty(y))}" r="2.8"/>' for x, y in D) + '</g>')
    elif k == 1:
        lv = Z.max() * np.array([0.12, 0.35, 0.65])
        for i, (lev, segs) in enumerate(contour_paths(X, Y, Z, lv)):
            for s in segs:
                g.append(f'<g class="p-blue"><path class="ps" d="{path_d(s, tx, ty)}" style="stroke-width:1.5;fill:var(--ps);fill-opacity:{.35 + .2 * i}"/></g>')
    else:
        g.append('<g class="p-slate">' + ''.join(f'<circle class="pd" cx="{f(tx(x))}" cy="{f(ty(y))}" r="2.2" style="opacity:.25"/>' for x, y in D) + '</g>')
        g.append('<g class="p-orange">' + ''.join(f'<circle class="pd" cx="{f(tx(x))}" cy="{f(ty(y))}" r="3.4"/>' for x, y in NS) + '</g>')
g.append('<g class="p-blue">' + arrow(198, 107, 224, 107, w=2.4) + '</g>' + text(211, 96, 'fit', 'sm', 'middle'))
g.append('<g class="p-orange">' + arrow(416, 107, 442, 107, w=2.4) + '</g>' + text(429, 96, 'sample', 'sm', 'middle'))
g.append(text(320, 212, 'gray in the last panel: the training points, for comparison', 'sm', 'middle'))
g.append('</svg>'); out['goal'] = ''.join(g)

# ---------------- 3. why images are hard ----------------
dg = load_digits(); imgs = dg.images / 16.0
nums['digits'] = len(imgs)
nums['log10_17_64'] = 64 * math.log10(17)
nums['log10_256_12288'] = 64 * 64 * 3 * math.log10(256)
rng = np.random.default_rng(9)
def thumb(x0, y0, img, s=4.2, cls='p-slate'):
    r = [f'<rect x="{f(x0-1)}" y="{f(y0-1)}" width="{f(8*s+2)}" height="{f(8*s+2)}" rx="2" style="fill:var(--surface);stroke:var(--line)"/>']
    for i in range(8):
        for j in range(8):
            v = img[i, j]
            if v > 0.06:
                r.append(f'<rect x="{f(x0 + j*s)}" y="{f(y0 + i*s)}" width="{f(s)}" height="{f(s)}" style="fill:var(--ink);opacity:{v:.2f}"/>')
    return ''.join(r)
g = ['<svg class="fig big" viewBox="0 0 640 250" role="img" aria-label="The space of all 8 by 8 gray images drawn as a large box. Random images, scattered everywhere, look like noise. Real handwritten digits sit on a thin curved band through the box, and neighbors along the band are similar digits.">']
g.append('<rect x="10" y="10" width="620" height="230" rx="12" style="fill:var(--sunk);stroke:var(--line)"/>')
g.append(text(24, 32, 'all 8 × 8 gray images', 'h'))
band = lambda u: (70 + 500 * u, 160 - 95 * math.sin(math.pi * u * 0.95) )
pts = [band(u) for u in np.linspace(0, 1, 60)]
g.append('<g class="p-teal"><path class="ps" d="M' + ' L'.join(f'{f(x)},{f(y)}' for x, y in pts) + '" style="stroke-width:46;opacity:.22;stroke-linecap:round"/></g>')
order = [0, 6, 5, 8, 3, 2, 7, 1, 4, 9]
for k, u in enumerate(np.linspace(0.02, 0.98, 10)):
    x, y = band(u)
    img = imgs[np.where(dg.target == order[k])[0][3]]
    g.append(thumb(x - 17, y - 17, img))
for (x, y) in [(470, 200), (140, 52), (330, 214), (580, 48), (40, 210)]:
    g.append(thumb(x, y, rng.uniform(0, 1, (8, 8)), s=3.2))
g.append(f'<g class="p-teal">{text(316, 112, "real digits: a thin band", "pt h", "middle")}</g>')
g.append(text(486, 196, 'random images: noise', 'sm', 'end'))
g.append('</svg>'); out['hard'] = ''.join(g)

# ---------------- 4. the trade-off triangle ----------------
V = {'q': (320, 40), 'd': (112, 228), 's': (528, 228)}
g = ['<svg class="fig big" viewBox="0 0 640 262" role="img" aria-label="A triangle with corners high sample quality, diversity (covers all of the data) and fast sampling. GANs sit on the edge between quality and speed, VAEs between diversity and speed, and diffusion models between quality and diversity.">']
g.append(f'<path d="M{V["q"][0]},{V["q"][1]} L{V["d"][0]},{V["d"][1]} L{V["s"][0]},{V["s"][1]} z" style="fill:var(--sunk);stroke:var(--line);stroke-width:2"/>')
for k, lab, dy, anc in [('q', 'high quality', -14, 'middle'), ('d', 'diversity', 22, 'middle'), ('s', 'fast sampling', 22, 'middle')]:
    g.append(text(V[k][0], V[k][1] + dy, lab, 'h', anc))
mid = lambda a, b: ((V[a][0] + V[b][0]) / 2, (V[a][1] + V[b][1]) / 2)
for (a, b), name, col, dx, dy, anc in [(('q', 's'), 'GANs', 'p-orange', 14, 0, 'start'), (('d', 's'), 'VAEs', 'p-purple', 0, 30, 'middle'), (('q', 'd'), 'Diffusion', 'p-blue', -14, 0, 'end')]:
    x, y = mid(a, b)
    g.append(f'<g class="{col} f"><circle class="pd" cx="{f(x)}" cy="{f(y)}" r="9"/>{text(x + dx, y + dy + 5, name, "pt h", anc)}</g>')
g.append(text(320, 170, 'each family gives up one corner', 'sm', 'middle'))
g.append('</svg>'); out['trilemma'] = ''.join(g)

# ---------------- 5. timeline ----------------
EV = [(2013, 'VAE', 'p-purple', 'Kingma and Welling'), (2014, 'GAN', 'p-orange', 'Goodfellow et al.'),
      (2015, 'Diffusion idea', 'p-blue', 'Sohl-Dickstein et al.'), (2018, 'StyleGAN faces', 'p-orange', 'Karras et al.'),
      (2019, 'Score models', 'p-blue', 'Song and Ermon'), (2020, 'DDPM', 'p-blue', 'Ho et al.'),
      (2021, 'Latent diffusion', 'p-teal', 'Rombach et al.'), (2022, 'Text-to-image apps', 'p-teal', 'DALL·E 2, Stable Diffusion'),
      (2024, 'Video, flow matching', 'p-rose', 'text-to-video models')]
X = lambda i: 52 + i * 67
g = ['<svg class="fig big xl" viewBox="0 0 640 300" role="img" aria-label="Timeline from 2013 to 2024: VAE 2013, GAN 2014, the diffusion idea 2015, StyleGAN faces 2018, score-based models 2019, DDPM 2020, latent diffusion 2021, text-to-image apps such as DALL·E 2 and Stable Diffusion 2022, and video models and flow matching 2024.">']
g.append(f'<line class="axis" x1="24" y1="150" x2="616" y2="150" style="stroke-width:2"/>')
LEV = [(-1, 70), (1, 232), (-1, 126), (1, 178)]          # (side, outermost label line) cycling, so neighbors never collide
for i, (yr, name, col, who) in enumerate(EV):
    side, yl = LEV[i % 4]; x = X(i)
    if side < 0:   # label above the axis: year, name, who, reading down to the stem
        ys = (yl - 32, yl - 16, yl); yend = yl + 6
    else:          # label below the axis
        ys = (yl, yl + 16, yl + 32); yend = yl - 14
    g.append(f'<g class="{col} f"><line class="ps" x1="{f(x)}" y1="150" x2="{f(x)}" y2="{f(yend)}" style="stroke-width:1.6"/><circle class="pd" cx="{f(x)}" cy="150" r="6"/>'
             f'{text(x, ys[0], str(yr), "pt sm", "middle", " style=\"font-weight:700\"")}'
             f'{text(x, ys[1], name, "pt h", "middle")}{text(x, ys[2], who, "sm", "middle")}</g>')
g.append('</svg>'); out['timeline'] = ''.join(g)

json.dump(out, open(os.path.join(HERE, 'fig111.json'), 'w'))
print(json.dumps(nums, indent=1))

if '--paste' in sys.argv:
    p = os.path.join(HERE, '../../site/lectures/ch11/01-generative-modeling.html')
    s = open(p).read()
    for k, v in out.items():
        v = v.replace('<svg ', f'<svg data-fig="{k}" ', 1)
        s2 = s.replace(f'<!--FIG:{k}-->', v)
        if s2 == s:
            s2 = re.sub(r'<svg data-fig="%s" .*?</svg>' % k, lambda m: v, s, flags=re.S)
        s = s2
    open(p, 'w').write(s)
    print('pasted into', p)
