# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==1.26.4", "scipy==1.12.0", "scikit-learn==1.4.2"]
# ///
"""Figures of Section 11.6 (evaluating generative models). Writes fig116.json (one SVG string per figure)
and prints every number quoted in the text.   cd tools/figures && uv run fig116.py
Then paste with:  uv run fig116.py --paste   (replaces <!--FIG:name--> markers, or an existing figure that
carries data-fig="name", in site/lectures/ch11/06-evaluating-generative.html)."""
import json, math, os, re, sys
import numpy as np
from scipy.linalg import sqrtm
from sklearn.datasets import load_digits
from svgkit import f, arrow, text

HERE = os.path.dirname(os.path.abspath(__file__))
out, nums = {}, {}
dg = load_digits(); imgs = dg.images / 16.0; flat = dg.data / 16.0

def thumb(x0, y0, img, s=4.2):
    r = [f'<rect x="{f(x0-1)}" y="{f(y0-1)}" width="{f(8*s+2)}" height="{f(8*s+2)}" rx="2" style="fill:var(--surface);stroke:var(--line)"/>']
    n = img.shape[0]; c = s * 8 / n            # a noise image may be coarser (4 x 4) to keep the SVG small
    for i in range(n):
        for j in range(n):
            v = img[i, j]
            if v > 0.12:
                r.append(f'<rect x="{f(x0 + j*c)}" y="{f(y0 + i*c)}" width="{f(c)}" height="{f(c)}" style="fill:var(--ink);opacity:{v:.1f}"/>')
    return ''.join(r)

def frechet(m1, S1, m2, S2):
    C = sqrtm(S1 @ S2).real
    return float(np.sum((m1 - m2) ** 2)), float(np.trace(S1 + S2 - 2 * C))

def ellipse(m, S, tx, ty, sx, k=2.0):
    """SVG ellipse of the k-sigma contour of N(m, S); sx = pixels per unit (same on both axes)."""
    w, V = np.linalg.eigh(S)
    ang = -math.degrees(math.atan2(V[1, 1], V[0, 1]))
    return (f'<ellipse cx="{f(tx(m[0]))}" cy="{f(ty(m[1]))}" rx="{f(k*math.sqrt(w[1])*sx)}" ry="{f(k*math.sqrt(w[0])*sx)}" '
            f'transform="rotate({f(ang)} {f(tx(m[0]))} {f(ty(m[1]))})"')

# ---------------- 1. likelihood is not sample quality ----------------
D = 32 * 32 * 3
nums['bpd_penalty_1pct'] = math.log2(100) / D            # mixing 1 % of a model with 99 % noise
nums['log2_100'] = math.log2(100)
rng = np.random.default_rng(6)
g = ['<svg class="fig big" viewBox="0 0 640 214" role="img" aria-label="Two models with almost the same likelihood. Model A draws good digits. Model B is one per cent model A and ninety-nine per cent noise, so nearly all of its samples are noise, yet its bits per dimension are worse by at most 0.0022.">']
for k, (ox, col, title) in enumerate([(10, 'p-teal', 'Model A: a good model'), (330, 'p-orange', 'Model B: 1 % A + 99 % noise')]):
    g.append(f'<rect x="{ox}" y="34" width="300" height="124" rx="10" style="fill:var(--sunk);stroke:var(--line)"/>')
    g.append(f'<g class="{col}">{text(ox + 150, 22, title, "pt h", "middle")}</g>')
    for i in range(12):
        x = ox + 18 + (i % 6) * 46; y = 48 + (i // 6) * 54
        if k == 0 or i == 7:
            img = imgs[40 + i * 7]
        else:
            img = rng.uniform(0, 1, (4, 4))
        g.append(thumb(x, y, img, 4.6))
g.append(f'<g class="p-teal">{text(160, 184, "bits per dimension: b", "pt h", "middle")}</g>')
g.append(f'<g class="p-orange">{text(480, 184, "at most b + %.4f" % nums["bpd_penalty_1pct"], "pt h", "middle")}</g>')
g.append(text(320, 208, 'for 32 × 32 color images: log₂ 100 / 3,072 bits per dimension', 'sm', 'middle'))
g.append('</svg>'); out['likelihood'] = ''.join(g)

# ---------------- 2. Inception Score: worked numbers and the bar picture ----------------
def kl(p, q): p = np.asarray(p); q = np.asarray(q); return float(np.sum(p * np.log(p / q)))
def inception_score(P):
    P = np.asarray(P, float); m = P.mean(0)
    return math.exp(np.mean([kl(p, m) for p in P]))
A = [[.9, .05, .05], [.05, .9, .05], [.05, .05, .9]]
B = [[.9, .05, .05]] * 3
C = [[1/3, 1/3, 1/3]] * 3
nums['IS_A'] = inception_score(A); nums['IS_B'] = inception_score(B); nums['IS_C'] = inception_score(C)
nums['IS_A_kl_each'] = kl(A[0], [1/3] * 3)

def bars(ox, vals, col, title, note):
    s = [f'<g class="{col}">{text(ox + 95, 22, title, "pt h", "middle")}</g>',
         f'<rect x="{ox}" y="32" width="190" height="122" rx="10" style="fill:var(--sunk);stroke:var(--line)"/>',
         f'<line class="axis" x1="{ox+14}" y1="140" x2="{ox+176}" y2="140"/>']
    for i, v in enumerate(vals):
        h = 96 * v
        s.append(f'<g class="{col}"><rect class="pd" x="{f(ox + 18 + i * 16)}" y="{f(140 - h)}" width="11" height="{f(max(h, .8))}"/></g>')
    s.append(text(ox + 95, 176, note, 'sm', 'middle'))
    return ''.join(s)
one = [.02] * 10; one[3] = .82
flat_ = [.1] * 10
peak = [.02] * 10; peak[7] = .82
g = ['<svg class="fig big" viewBox="0 0 640 196" role="img" aria-label="Three bar charts over ten classes. One sample: the classifier puts almost all probability on one class. All samples together, good model: every class equally often. All samples together, mode collapse: almost everything is one class, so the Inception Score is low.">']
g.append(bars(14, one, 'p-blue', 'one sample: p(y | x)', 'sharp: the classifier is sure'))
g.append(bars(225, flat_, 'p-teal', 'all samples: p(y)', 'flat: every class appears'))
g.append(bars(436, peak, 'p-rose', 'mode collapse: p(y)', 'one class only: low score'))
g.append('</svg>'); out['is'] = ''.join(g)

# ---------------- 3. Fréchet distance: worked example and the pipeline picture ----------------
m1, S1 = np.zeros(2), np.eye(2)
m2, S2 = np.array([0.6, 0.8]), np.diag([4.0, 0.25])
mt, ct = frechet(m1, S1, m2, S2)
nums['fd_example'] = {'mean_term': mt, 'cov_term': ct, 'total': mt + ct}
rng = np.random.default_rng(16)
Sr = np.array([[1.0, 0.45], [0.45, 0.7]]); Sg = np.array([[0.55, -0.1], [-0.1, 0.45]])
mr, mg = np.array([-0.5, 0.2]), np.array([0.9, -0.4])
R = rng.multivariate_normal(mr, Sr, 45); Gp = rng.multivariate_normal(mg, Sg, 45)
g = ['<svg class="fig big" viewBox="0 0 640 232" role="img" aria-label="How FID is computed. Real images and generated images both go through the same pretrained network, which turns each image into a feature vector. A Gaussian is fitted to each cloud of feature vectors, and the Fréchet distance compares the two Gaussians: the gap between their means and the difference in their shapes.">']
for k, (y, col, lab, base) in enumerate([(46, 'p-blue', 'real images', 0), (142, 'p-orange', 'generated images', 900)]):
    g.append(f'<g class="{col}">{text(70, y - 12, lab, "pt h", "middle")}</g>')
    for j in range(3):
        g.append(thumb(20 + j * 34, y, imgs[base + j * 13], 3.6))
    g.append(f'<g class="{col}">{arrow(124, y + 15, 214, 98 + 18 * k, "ps", 2)}</g>')
g.append('<g class="p-slate"><rect class="pf" x="218" y="80" width="112" height="56" rx="10" style="stroke-width:2"/>'
         f'{text(274, 104, "pretrained", "pt h", "middle")}{text(274, 122, "network", "pt h", "middle")}</g>')
g.append(text(274, 156, 'Inception-v3: 2,048', 'sm', 'middle'))
g.append(text(274, 171, 'features per image', 'sm', 'middle'))
g.append(f'<g class="p-slate">{arrow(332, 108, 384, 108, "ps", 2)}</g>')
g.append('<rect x="388" y="20" width="244" height="190" rx="10" style="fill:var(--sunk);stroke:var(--line)"/>')
sx = 46; tx = lambda v: 510 + v * sx; ty = lambda v: 118 - v * sx
for P, m, S, col in [(R, mr, Sr, 'p-blue'), (Gp, mg, Sg, 'p-orange')]:
    g.append(f'<g class="{col}">' + ''.join(f'<circle class="pd" cx="{f(tx(a))}" cy="{f(ty(b))}" r="2.3" style="opacity:.55"/>' for a, b in P))
    g.append(ellipse(m, S, tx, ty, sx) + ' class="ps" style="fill:none;stroke-width:2.2"/>')
    g.append(f'<circle class="pd" cx="{f(tx(m[0]))}" cy="{f(ty(m[1]))}" r="5"/></g>')
g.append(f'<g class="p-purple">{arrow(tx(mr[0]) + 6, ty(mr[1]) + 2.5, tx(mg[0]) - 6, ty(mg[1]) - 2.5, "ps", 2.4)}'
         f'{text(510, 200, "mean term + shape term", "pt h", "middle")}</g>')
g.append(text(510, 40, 'feature space (2 of 2,048 axes)', 'sm', 'middle'))
g.append('</svg>'); out['fid'] = ''.join(g)

# ---------------- 4. FID is biased: two samples of the SAME distribution ----------------
d = 64
Ns = [100, 200, 500, 1000, 2000, 5000, 10000]
rng = np.random.default_rng(64)
def fd_samples(X, Y):
    a, b = frechet(X.mean(0), np.cov(X, rowvar=False), Y.mean(0), np.cov(Y, rowvar=False))
    return a + b
bias = []
for N in Ns:
    vals = [fd_samples(rng.standard_normal((N, d)), rng.standard_normal((N, d))) for _ in range(5)]
    bias.append(float(np.mean(vals)))
nums['fid_bias_d64'] = dict(zip(Ns, [round(v, 3) for v in bias]))
g = ['<svg class="fig big" viewBox="0 0 640 230" role="img" aria-label="Line chart. The Fréchet distance between two samples of the very same 64-dimensional distribution, against the number of samples on a log scale. It is far above zero for small samples and falls toward zero as the sample grows.">']
X0, X1, Y0, Y1 = 90, 600, 190, 30
lx = lambda N: X0 + (math.log10(N) - 2) / 2 * (X1 - X0)
ymax = 25; ly = lambda v: Y0 - v / ymax * (Y0 - Y1)
g.append(f'<line class="axis" x1="{X0}" y1="{Y0}" x2="{X1}" y2="{Y0}"/><line class="axis" x1="{X0}" y1="{Y0}" x2="{X0}" y2="{Y1-6}"/>')
for v in [0, 5, 10, 15, 20, 25]:
    g.append(text(X0 - 8, ly(v) + 4, str(v), 'sm', 'end'))
    if v: g.append(f'<line x1="{X0}" y1="{f(ly(v))}" x2="{X1}" y2="{f(ly(v))}" style="stroke:var(--line);stroke-dasharray:3 4"/>')
for N in [100, 1000, 10000]:
    g.append(text(lx(N), Y0 + 18, f'{N:,}', 'sm', 'middle'))
g.append(text((X0 + X1) / 2, Y0 + 36, 'number of samples (log scale)', 'sm', 'middle'))
g.append(f'<text class="sm" transform="translate(28 {f((Y0+Y1)/2)}) rotate(-90)" text-anchor="middle">Fréchet distance</text>')
g.append('<g class="p-rose"><polyline class="ps" points="' + ' '.join(f'{f(lx(N))},{f(ly(v))}' for N, v in zip(Ns, bias)) + '" style="fill:none;stroke-width:3"/>')
g.append(''.join(f'<circle class="pd" cx="{f(lx(N))}" cy="{f(ly(v))}" r="4.5"/>' for N, v in zip(Ns, bias)))
g.append(text(lx(200) + 10, ly(bias[1]) - 4, f'{bias[1]:.1f} with 200 samples', 'pt h', 'start') + '</g>')
g.append(f'<g class="p-teal"><line class="ps" x1="{X0}" y1="{Y0-1}" x2="{X1}" y2="{Y0-1}" style="stroke-width:2.4;stroke-dasharray:6 4"/>{text(X1, Y0 - 8, "true distance: 0", "pt h", "end")}</g>')
g.append('</svg>'); out['fidbias'] = ''.join(g)

# ---------------- 5. precision and recall with k-nearest-neighbor balls ----------------
def knn_radius(P, k):
    Dm = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
    return np.sort(Dm, 1)[:, k]           # column 0 is the point itself
def covered(Q, P, rad):
    Dm = np.sqrt(((Q[:, None] - P[None]) ** 2).sum(-1))
    return (Dm <= rad[None]).any(1)
rng = np.random.default_rng(5)
cr = np.array([[-1.6, 0.8], [0.1, -0.9], [1.6, 0.7]])
real = np.vstack([rng.normal(c, 0.32, (14, 2)) for c in cr])
fake = np.vstack([rng.normal(cr[0], 0.36, (19, 2)), rng.normal(cr[2], 0.36, (19, 2)), rng.uniform([-2.4, -1.5], [2.4, 1.6], (4, 2))])
k = 3
rr, rf = knn_radius(real, k), knn_radius(fake, k)
pin = covered(fake, real, rr); rin = covered(real, fake, rf)
nums['pr_fig'] = {'k': k, 'precision': [int(pin.sum()), len(fake)], 'recall': [int(rin.sum()), len(real)]}
g = ['<svg class="fig big" viewBox="0 0 640 262" role="img" aria-label="Two panels. Precision: balls around the real points mark the real manifold; most generated points fall inside, a few fall outside. Recall: balls around the generated points mark the generated manifold; the real points of one whole cluster fall outside it, because the generator never makes that kind of sample.">']
for p, (ox, title, col_b, Pb, rad, col_p, Pp, inside, lab) in enumerate([
        (10, 'Precision: are the fakes realistic?', 'p-blue', real, rr, 'p-orange', fake, pin, 'precision = %d / %d generated points inside' % (pin.sum(), len(fake))),
        (330, 'Recall: is all of the data covered?', 'p-orange', fake, rf, 'p-blue', real, rin, 'recall = %d / %d real points inside' % (rin.sum(), len(real)))]):
    tx = lambda v, ox=ox: ox + 150 + v * 56; ty = lambda v: 140 - v * 56
    g.append(f'<rect x="{ox}" y="34" width="300" height="196" rx="10" style="fill:var(--sunk);stroke:var(--line)"/>')
    g.append(f'<clipPath id="c11s6clip{p}"><rect x="{ox}" y="34" width="300" height="196" rx="10"/></clipPath><g clip-path="url(#c11s6clip{p})">')
    g.append(f'<g class="{col_b}">' + ''.join(f'<circle class="pf" cx="{f(tx(a))}" cy="{f(ty(b))}" r="{f(r*56)}" style="stroke-width:.8;opacity:.5"/>' for (a, b), r in zip(Pb, rad)) + '</g>')
    g.append(f'<g class="{col_b}">' + ''.join(f'<circle class="pd" cx="{f(tx(a))}" cy="{f(ty(b))}" r="1.8" style="opacity:.6"/>' for a, b in Pb) + '</g>')
    pts = []
    for (a, b), ins in zip(Pp, inside):
        if ins: pts.append(f'<circle class="pd" cx="{f(tx(a))}" cy="{f(ty(b))}" r="4"/>')
        else: pts.append(f'<circle class="ps" cx="{f(tx(a))}" cy="{f(ty(b))}" r="4.5" style="fill:var(--surface);stroke-width:2.4"/>')
    g.append(f'<g class="{col_p}">' + ''.join(pts) + '</g></g>')
    g.append(f'<g class="{col_p}">{text(ox + 150, 22, title, "pt h", "middle")}</g>')
    g.append(text(ox + 150, 252, lab, 'sm', 'middle'))
g.append('</svg>'); out['pr'] = ''.join(g)

# ---------------- 6. CLIP score diagram ----------------
cos_ex = math.cos(math.radians(72))
nums['clip_cos_72deg'] = cos_ex
nums['clipscore_w25'] = 2.5 * max(cos_ex, 0)
g = ['<svg class="fig big" viewBox="0 0 640 220" role="img" aria-label="CLIP score. The prompt goes through a text encoder and the generated image through an image encoder; both give a vector in the same space. The score is the cosine of the angle between the two vectors: a small angle means the image matches the text.">']
g.append('<g class="p-purple"><rect class="pf" x="10" y="30" width="190" height="52" rx="10" style="stroke-width:2"/></g>')
g.append(text(105, 52, '“a red bicycle', 'h', 'middle') + text(105, 70, 'next to a lake”', 'h', 'middle'))
g.append('<g class="p-teal"><rect class="pf" x="54" y="120" width="102" height="80" rx="8" style="stroke-width:2"/>'
         '<circle class="pd" cx="80" cy="146" r="8"/><path class="ps" d="M60,190 L92,158 L112,176 L128,164 L150,190" style="fill:none;stroke-width:2.4"/></g>')
g.append(text(105, 214, 'generated image', 'sm', 'middle'))
for (y, col, lab) in [(56, 'p-purple', 'text encoder'), (160, 'p-teal', 'image encoder')]:
    g.append(f'<g class="{col}">{arrow(204, y, 246, y, "ps", 2)}<rect class="pf" x="250" y="{y-22}" width="120" height="44" rx="10" style="stroke-width:2"/>{text(310, y + 5, lab, "pt h", "middle")}{arrow(374, y, 430, 108 + (y - 108) * 0.25, "ps", 2)}</g>')
cx, cy, Rr = 520, 118, 82
g.append(f'<circle cx="{cx}" cy="{cy}" r="{Rr}" style="fill:var(--sunk);stroke:var(--line)"/>')
a1, a2 = math.radians(18), math.radians(90)
g.append(f'<g class="p-purple">{arrow(cx, cy, cx + Rr * math.cos(a2), cy - Rr * math.sin(a2), "ps", 3)}{text(cx + 8, cy - Rr + 16, "text", "pt h")}</g>')
g.append(f'<g class="p-teal">{arrow(cx, cy, cx + Rr * math.cos(a1), cy - Rr * math.sin(a1), "ps", 3)}{text(cx + Rr * math.cos(a1) - 4, cy - Rr * math.sin(a1) + 22, "image", "pt h", "end")}</g>')
g.append(f'<path d="M{f(cx + 34*math.cos(a1))},{f(cy - 34*math.sin(a1))} A34,34 0 0 0 {f(cx)},{f(cy-34)}" style="fill:none;stroke:var(--ink-2);stroke-width:1.6"/>')
g.append(text(cx + 30, cy - 34, 'θ', 'h'))
g.append(text(cx, cy + Rr + 18, 'score ∝ cos θ', 'h', 'middle'))
g.append('</svg>'); out['clip'] = ''.join(g)

# ---------------- 7. memorization check: nearest training neighbors ----------------
rng = np.random.default_rng(3)
perm = rng.permutation(len(flat)); tr_idx, ho_idx = perm[300:], perm[:300]
Xtr = flat[tr_idx]
new = flat[ho_idx[4]]                                    # a digit the "model" never saw
cp = np.clip(Xtr[57] + rng.normal(0, 0.03, 64), 0, 1)   # a training digit with tiny noise: a copy
rows = []
for name, q in [('new', new), ('copy', cp)]:
    dd = np.sqrt(((Xtr - q) ** 2).sum(1)); o = np.argsort(dd)[:3]
    rows.append((name, q, o, dd[o]))
    nums['memo_' + name] = {'d1': round(float(dd[o[0]]), 2), 'd2': round(float(dd[o[1]]), 2), 'ratio': round(float(dd[o[0]] / dd[o[1]]), 2)}
g = ['<svg class="fig big" viewBox="0 0 640 236" role="img" aria-label="Memorization check. For each generated digit, the three nearest training digits and their distances. A genuinely new digit has several neighbors at similar distances. A copied digit has one neighbor that is almost identical, much closer than the second.">']
for r, (name, q, o, dd) in enumerate(rows):
    y = 30 + r * 104; col = 'p-teal' if name == 'new' else 'p-rose'
    lab = 'a new sample' if name == 'new' else 'a copied sample'
    g.append(f'<g class="{col}">{text(66, y, lab, "pt h", "middle")}</g>')
    g.append(thumb(36, y + 10, q.reshape(8, 8), 7.4))
    g.append(f'<g class="{col}">{arrow(108, y + 40, 158, y + 40, "ps", 2)}</g>')
    for j in range(3):
        x = 176 + j * 104
        g.append(thumb(x, y + 10, Xtr[o[j]].reshape(8, 8), 7.4))
        g.append(text(x + 30, y + 88, f'distance {dd[j]:.2f}', 'sm', 'middle'))
    ratio = dd[0] / dd[1]
    g.append(f'<g class="{col}">{text(520, y + 36, f"nearest / second", "pt h", "start")}{text(520, y + 56, f"= {ratio:.2f}", "pt h", "start")}</g>')
    g.append(text(520, y + 76, 'looks new' if ratio > 0.6 else 'a near-copy', 'sm', 'start'))
g.append(text(280, 30, 'its three nearest training digits', 'sm', 'middle'))
g.append('</svg>'); out['memo'] = ''.join(g)

# ---------------- 8. the families compared ----------------
FAM = [('Autoregressive', 'p-slate', [2, 3, 1, 'exact', 3]),
       ('VAE', 'p-purple', [1, 3, 3, 'bound', 3]),
       ('GAN', 'p-orange', [3, 1, 3, 'none', 1]),
       ('Normalizing flow', 'p-green', [2, 3, 3, 'exact', 2]),
       ('Diffusion', 'p-blue', [3, 3, 1, 'bound', 3])]
COLS = ['quality', 'diversity', 'sampling speed', 'likelihood', 'stable training']
g = ['<svg class="fig big xl" viewBox="0 0 640 262" role="img" aria-label="Table of five families rated on quality, diversity, sampling speed, likelihood and training stability. Autoregressive: medium quality on images, high diversity, slow, exact likelihood, stable. VAE: lower quality, high diversity, fast, a bound, stable. GAN: high quality, low diversity, fast, no likelihood, unstable. Normalizing flow: medium quality, high diversity, fast, exact likelihood, fairly stable. Diffusion: high quality, high diversity, slow, a bound, stable.">']
cx0, cw = 186, 90
for j, c in enumerate(COLS):
    words = c.split(' ')
    for k_, w_ in enumerate(words):
        g.append(text(cx0 + j * cw + cw / 2, 30 - 15 * (len(words) - 1 - k_), w_, 'h', 'middle'))
for i, (name, col, vals) in enumerate(FAM):
    y = 50 + i * 42
    g.append(f'<rect x="8" y="{y}" width="624" height="36" rx="8" style="fill:var(--sunk);stroke:var(--line)"/>')
    g.append(f'<g class="{col}">{text(20, y + 24, name, "pt h")}')
    for j, v in enumerate(vals):
        xc = cx0 + j * cw + cw / 2
        if isinstance(v, str):
            g.append(text(xc, y + 23, v, 'pt h', 'middle'))
        else:
            for t in range(3):
                cls = 'pd' if t < v else 'ps'
                st = '' if t < v else ' style="fill:none;stroke-width:1.6"'
                g.append(f'<circle class="{cls}" cx="{f(xc - 18 + t * 18)}" cy="{y + 18}" r="6"{st}/>')
    g.append('</g>')
g.append(text(320, 258, 'three dots = strong; a typical picture for images, with plenty of exceptions', 'sm', 'middle'))
g.append('</svg>'); out['compare'] = ''.join(g)

# ---------------- 9. Elo: win probability against rating gap ----------------
g = ['<svg class="fig big" viewBox="0 0 640 210" role="img" aria-label="The Elo curve: the probability that model A beats model B rises in an S shape with the rating gap R_A minus R_B. At a gap of 0 it is one half; at a gap of 100 it is about 0.64; at 400 it is about 0.91.">']
X0, X1, Y0, Y1 = 70, 600, 180, 24
px = lambda d: X0 + (d + 400) / 800 * (X1 - X0)
py = lambda p_: Y0 - p_ * (Y0 - Y1)
g.append(f'<line class="axis" x1="{X0}" y1="{Y0}" x2="{X1}" y2="{Y0}"/><line class="axis" x1="{px(0)}" y1="{Y0}" x2="{px(0)}" y2="{Y1 - 6}"/>')
for d in (-400, -200, 0, 200, 400):
    g.append(text(px(d), Y0 + 16, str(d), 'sm', 'middle'))
for p_ in (0.5, 1.0):
    g.append(f'<line class="axis" x1="{px(0) - 4}" y1="{f(py(p_))}" x2="{px(0) + 4}" y2="{f(py(p_))}"/>' + text(px(0) - 8, py(p_) + 4, str(p_), 'sm', 'end'))
pts = ' '.join(f'{f(px(d))},{f(py(1 / (1 + 10 ** (-d / 400))))}' for d in range(-400, 401, 10))
g.append(f'<g class="p-blue"><polyline class="ps" points="{pts}" style="fill:none;stroke-width:3"/></g>')
for d in (100, 400):
    p_ = 1 / (1 + 10 ** (-d / 400))
    g.append(f'<g class="p-orange"><circle class="pd" cx="{f(px(d))}" cy="{f(py(p_))}" r="6"/>{text(px(d) - 10, py(p_) - 12, f"gap {d}: {p_:.2f}", "pt h", "end")}</g>')
g.append(text(X1, Y0 - 8, 'rating gap R_A − R_B', 'sm', 'end'))
g.append(text(px(0) + 10, Y1 + 4, 'P(A beats B)', 'sm', 'start'))
g.append('</svg>'); out['elo'] = ''.join(g)

# ---------------- other numbers quoted in the text ----------------
nums['elo_expected_100'] = 1 / (1 + 10 ** (-100 / 400))
nums['elo_update_win_K32'] = 32 * (1 - nums['elo_expected_100'])
nums['elo_update_loss_K32'] = 32 * (0 - nums['elo_expected_100'])

json.dump(out, open(os.path.join(HERE, 'fig116.json'), 'w'))
print(json.dumps(nums, indent=1))

if '--paste' in sys.argv:
    p = os.path.join(HERE, '../../site/lectures/ch11/06-evaluating-generative.html')
    s = open(p).read()
    for k_, v in out.items():
        v = v.replace('<svg ', f'<svg data-fig="{k_}" ', 1)
        s2 = s.replace(f'<!--FIG:{k_}-->', v)
        if s2 == s:
            s2 = re.sub(r'<svg data-fig="%s" .*?</svg>' % k_, lambda m: v, s, flags=re.S)
        s = s2
    open(p, 'w').write(s)
    print('pasted into', p)
