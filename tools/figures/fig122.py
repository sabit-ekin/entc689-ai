# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==1.26.4", "scikit-learn==1.4.2"]
# ///
"""Figures of Section 12.2 (autoencoders and variational autoencoders). Writes fig122.json (one SVG string
per figure) and prints every number quoted in the text.   cd tools/figures && uv run fig122.py
Then paste with:  uv run fig122.py --paste   (replaces <!--FIG:name--> markers, or an existing figure that
carries data-fig="name", in site/lectures/ch12/02-autoencoders-vae.html).
The digit models come from site/js/data-ch12-digits.js (written by ch12_digits.py); the figures decode with
their decoders, so every digit image drawn here is a real model output."""
import json, math, os, re, sys
import numpy as np
from sklearn.datasets import load_digits
from svgkit import f, arrow, text, tex

HERE = os.path.dirname(os.path.abspath(__file__))
js = open(os.path.join(HERE, '../../site/js/data-ch12-digits.js')).read()
D = json.loads(js[js.index('{'):js.rindex('}') + 1])
out, nums = {}, {}

def decode(m, Z):
    d = D['models'][m]['dec']
    g = np.maximum(0, np.asarray(Z) @ np.array(d['V1']) + np.array(d['c1']))
    return 1 / (1 + np.exp(-(g @ np.array(d['V2']) + np.array(d['c2']))))

def thumb(x, y, img, size=36, frame=True, cls=''):
    """An 8 x 8 gray image as SVG squares (ink on surface), so it reads in light and dark themes."""
    c = size / 8; s = []
    if frame:
        s.append(f'<rect x="{f(x - 1)}" y="{f(y - 1)}" width="{f(size + 2)}" height="{f(size + 2)}" rx="2" style="fill:var(--surface);stroke:var(--line)"/>')
    for k, v in enumerate(np.asarray(img).ravel()):
        if v < 0.04: continue
        s.append(f'<rect x="{f(x + (k % 8) * c)}" y="{f(y + (k // 8) * c)}" width="{f(c + .05)}" height="{f(c + .05)}" style="fill:var(--ink);opacity:{min(1, v):.2f}"/>')
    return ''.join(s)

def trap(x, y, w, h, narrow, cls, label, right=True):
    """Encoder (wide to narrow, right=True) or decoder trapezoid."""
    a, b = (h, narrow) if right else (narrow, h)
    pts = f'{f(x)},{f(y - a/2)} {f(x + w)},{f(y - b/2)} {f(x + w)},{f(y + b/2)} {f(x)},{f(y + a/2)}'
    return f'<g class="{cls}"><polygon class="pf" points="{pts}" style="stroke-width:2"/>{text(x + w/2, y + 5, label, "pt h", "middle")}</g>'

test = np.array(D['test']); labels = D['testLabels']
codes = {m: np.array(D['models'][m]['codes']) for m in D['models']}

# ---------------- numbers ----------------
for m in D['models']:
    nums['model_' + m] = dict(beta=D['models'][m]['beta'], rec=D['models'][m]['rec'], kl=D['models'][m]['kl'],
                              neg_elbo=round(D['models'][m]['rec'] + D['models'][m]['kl'], 2))
A, V = codes['ae'][:, :2], codes['vae'][:, :2]
nums['ae_code_range'] = [A[:, 0].min().round(2), A[:, 0].max().round(2), A[:, 1].min().round(2), A[:, 1].max().round(2)]
nums['vae_code_mean'] = V.mean(0).round(2).tolist(); nums['vae_code_std'] = V.std(0).round(2).tolist()
rng = np.random.default_rng(0)
Zp = rng.standard_normal((2000, 2))
def far_share(C, Z, r):
    d = np.sqrt(((Z[:, None, :] - C[None, :, :]) ** 2).sum(-1)).min(1)
    return float((d > r).mean())
nums['prior_far_from_ae_codes(>0.5)'] = round(far_share(A, Zp, 0.5), 3)
nums['prior_far_from_vae_codes(>0.5)'] = round(far_share(V, Zp, 0.5), 3)
def near_labels(C, lab, Z, r):    # share of prior samples whose nearest code (within r) carries each label
    d = np.sqrt(((Z[:, None, :] - C[None, :, :]) ** 2).sum(-1))
    j = d.argmin(1); ok = d.min(1) <= r
    return [round(float(((lab[j] == k) & ok).mean()), 3) for k in range(10)]
nums['prior_near_ae_by_digit'] = near_labels(A, codes['ae'][:, 2].astype(int), Zp, 0.5)
nums['prior_near_vae_by_digit'] = near_labels(V, codes['vae'][:, 2].astype(int), Zp, 0.5)
nums['ae_codes_within_r2'] =round(float((np.sqrt((A ** 2).sum(1)) < 2).mean()), 3)
nums['vae_codes_within_r2'] = round(float((np.sqrt((V ** 2).sum(1)) < 2).mean()), 3)
nums['b4_code_maxabs'] = float(np.abs(codes['vae_b4'][:, :2]).max())
img_b4 = decode('vae_b4', Zp[:50]); nums['b4_decoded_spread(max pixel std over 50 samples)'] = round(float(img_b4.std(0).max()), 4)
img_v = decode('vae', Zp[:50]); nums['vae_decoded_spread'] = round(float(img_v.std(0).max()), 4)

# KL worked example
mu_e, sg_e = np.array([1.0, -0.5]), np.array([0.5, 2.0])
terms = sg_e ** 2 + mu_e ** 2 - 1 - np.log(sg_e ** 2)
nums['kl_example_terms'] = terms.round(4).tolist(); nums['kl_example'] = round(0.5 * terms.sum(), 4)
eps = rng.standard_normal((200000, 2)); z = mu_e + sg_e * eps
logq = (-0.5 * eps ** 2 - np.log(sg_e) - 0.5 * np.log(2 * np.pi)).sum(1)
logp = (-0.5 * z ** 2 - 0.5 * np.log(2 * np.pi)).sum(1)
nums['kl_example_montecarlo'] = round(float((logq - logp).mean()), 3)

# linear autoencoder versus PCA on the digits (2 latent numbers, squared error)
dg = load_digits(); X = dg.data / 16.0; Xc = X - X.mean(0)
U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
P2 = Vt[:2]; rec_pca = Xc @ P2.T @ P2
nums['pca2_mse_per_image'] = round(float(((Xc - rec_pca) ** 2).sum(1).mean()), 3)
nums['total_var_per_image'] = round(float((Xc ** 2).sum(1).mean()), 3)
r2 = np.random.default_rng(2); We = r2.normal(0, .1, (64, 2)); Wd = r2.normal(0, .1, (2, 64))
mE, vE, mD, vD = [np.zeros_like(a) for a in (We, We, Wd, Wd)]
for t in range(1, 4001):
    Z = Xc @ We; R = Z @ Wd - Xc
    gD = Z.T @ R * 2 / len(Xc); gE = Xc.T @ (R @ Wd.T) * 2 / len(Xc)
    for p, g, m, v in ((We, gE, mE, vE), (Wd, gD, mD, vD)):
        m *= .9; m += .1 * g; v *= .999; v += .001 * g * g
        p -= 0.01 * (m / (1 - .9 ** t)) / (np.sqrt(v / (1 - .999 ** t)) + 1e-8)
rec_lin = Xc @ We @ Wd
nums['linear_ae2_mse_per_image'] = round(float(((Xc - rec_lin) ** 2).sum(1).mean()), 3)
Q, _ = np.linalg.qr(Wd.T); cosang = np.linalg.svd(P2 @ Q, compute_uv=False)
nums['principal_angle_cosines(lin AE vs PCA subspace)'] = cosang.round(4).tolist()

# ---------------- 1. autoencoder ----------------
k = 20  # a test 6 that the 2-number autoencoder reconstructs well
recon = decode('ae', [codes['ae'][k, :2]])[0]
g = ['<svg class="fig big" viewBox="0 0 640 230" role="img" aria-label="An autoencoder. An 8 by 8 image of a handwritten digit (64 numbers) goes into an encoder, which squeezes it to a code of just 2 numbers, the bottleneck. A decoder expands the code back to 64 numbers: the reconstruction, which looks like the input but slightly smoother.">']
g.append(thumb(18, 70, test[k], 90))
g.append(text(63, 186, 'input x', 'h', 'middle')); g.append(text(63, 204, '64 pixels', 'sm', 'middle'))
g.append('<g class="p-blue">' + arrow(114, 115, 150, 115) + '</g>')
g.append(trap(156, 115, 120, 150, 50, 'p-blue', 'encoder'))
g.append(text(216, 214, 'f(x)', 'sm', 'middle'))
z0 = codes['ae'][k, :2]
g.append(f'<g class="p-orange"><rect class="pf" x="292" y="80" width="56" height="70" rx="8" style="stroke-width:2.4"/>'
         f'{text(320, 106, f"{z0[0]:.2f}", "pt h", "middle")}{text(320, 132, f"{z0[1]:.2f}", "pt h", "middle")}</g>')
g.append(text(320, 176, 'code z', 'h', 'middle')); g.append(text(320, 194, '2 numbers', 'sm', 'middle')); g.append(text(320, 66, 'bottleneck', 'sm', 'middle'))
g.append(trap(364, 115, 120, 150, 50, 'p-purple', 'decoder', right=False))
g.append(text(424, 214, 'g(z)', 'sm', 'middle'))
g.append('<g class="p-purple">' + arrow(488, 115, 524, 115) + '</g>')
g.append(thumb(530, 70, recon, 90))
g.append(text(575, 186, 'reconstruction x̂', 'h', 'middle')); g.append(text(575, 204, '64 pixels', 'sm', 'middle'))
g.append('<g class="p-slate">' + '<path class="ps" d="M63,64 C63,18 575,18 575,64" style="fill:none;stroke-width:1.6;stroke-dasharray:5 4"/>' + '</g>')
g.append(text(320, 22, 'loss: how far is x̂ from x?', 'sm', 'middle'))
g.append('</svg>'); out['ae'] = ''.join(g)

# ---------------- 2. linear AE versus PCA ----------------
idx = [3, 9, 12, 13]   # test digits 1, 2, 5, 3
gm = X.mean(0)
# reconstruct held-out test images through both linear models (fitted on all digits, centered)
Tc = test - gm
rows = [('original', test), ('PCA, 2 components', Tc @ P2.T @ P2 + gm), ('linear autoencoder, 2 numbers', Tc @ We @ Wd + gm)]
g = ['<svg class="fig big" viewBox="0 0 640 250" role="img" aria-label="Four handwritten digits (top row), their reconstructions from the first two principal components (middle row) and from a linear autoencoder with a 2-number code (bottom row). The two bottom rows look the same: a linear autoencoder learns the same subspace as PCA.">']
for r, (name, imgs) in enumerate(rows):
    y = 14 + r * 78
    g.append(text(230, y + 40, name, 'h' if r == 0 else 'h', 'end'))
    for j, i in enumerate(idx):
        g.append(thumb(250 + j * 78, y, np.clip(imgs[i], 0, 1), 62))
g.append(text(560, 120, f'error {nums["pca2_mse_per_image"]:.2f}', 'sm', 'start'))
g.append(text(560, 198, f'error {nums["linear_ae2_mse_per_image"]:.2f}', 'sm', 'start'))
g.append('</svg>'); out['pca'] = ''.join(g)
nums['pca_fig_test_labels'] = [labels[i] for i in idx]

# ---------------- 3. point versus distribution (AE vs VAE) ----------------
g = ['<svg class="fig big" viewBox="0 0 640 250" role="img" aria-label="Left, autoencoder: each image is mapped to one point in the latent space, and the points leave gaps between them. Right, variational autoencoder: each image is mapped to a small Gaussian cloud with a mean and a spread; the clouds overlap and fill the space around the origin, where the prior N(0, I) lives.">']
for k2, ox in enumerate([10, 330]):
    g.append(f'<rect x="{ox}" y="34" width="300" height="190" rx="10" style="fill:var(--sunk);stroke:var(--line)"/>')
g.append('<g class="p-purple">' + text(160, 22, 'Autoencoder: a point per image', 'pt h', 'middle') + '</g>')
g.append('<g class="p-teal">' + text(480, 22, 'VAE: a small cloud per image', 'pt h', 'middle') + '</g>')
cols = ['p-blue', 'p-orange', 'p-green', 'p-rose', 'p-purple', 'p-gold', 'p-teal', 'p-slate', 'p-maroon', 'p-blue']
ra = np.random.default_rng(5)
cent = [(-2.2, 1.1), (1.6, 1.5), (0.3, -1.4), (-1.0, -0.3), (2.3, -0.8)]
for j, (cx, cy) in enumerate(cent):
    pts = np.array([cx, cy]) + 0.35 * ra.standard_normal((7, 2))
    tx = lambda x: 160 + x * 42; ty = lambda y: 132 - y * 36
    g.append(f'<g class="{cols[j]}">' + ''.join(f'<circle class="pd" cx="{f(tx(a))}" cy="{f(ty(b))}" r="3.6"/>' for a, b in pts) + '</g>')
    tx = lambda x: 480 + x * 32; ty = lambda y: 132 - y * 27
    sc = 0.8
    g.append(f'<g class="{cols[j]}">' + ''.join(f'<ellipse class="pf" cx="{f(tx(a*sc))}" cy="{f(ty(b*sc))}" rx="{f(14 + 6*ra.random())}" ry="{f(12 + 6*ra.random())}" style="fill-opacity:.35;stroke-width:1"/>' for a, b in pts) + '</g>')
g.append(f'<g class="p-slate"><circle class="ps" cx="480" cy="132" r="64" style="fill:none;stroke-dasharray:6 4;stroke-width:1.8"/></g>')
g.append(text(480, 214, 'dashed: the prior N(0, I)', 'sm', 'middle'))
g.append('<g class="p-rose">' + text(150, 205, 'gaps: decode a point here → ?', 'pt sm', 'middle') + '</g>')
g.append('<g class="p-rose"><circle class="ps" cx="136" cy="178" r="11" style="fill:none;stroke-width:2;stroke-dasharray:3 3"/></g>')
g.append('</svg>'); out['aevae'] = ''.join(g)

# ---------------- 4. VAE architecture (recreates the deck's encoder / sampler / decoder slide) ----------------
k = 9
mu_k = codes['vae'][k, :2]
rec_k = decode('vae', [mu_k])[0]
g = ['<svg class="fig big xl" viewBox="0 0 640 300" role="img" aria-label="A variational autoencoder. The encoder maps an image x to two vectors, a mean mu and a log-variance log sigma squared. Noise epsilon drawn from N(0, I) enters from below. The latent z equals mu plus sigma times epsilon. The decoder maps z to a reconstruction x hat. Two loss terms: reconstruction error between x and x hat, and the KL divergence between N(mu, sigma squared) and the prior N(0, I).">']
g.append(thumb(10, 96, test[k], 72))
g.append(text(46, 190, 'x', 'h', 'middle'))
g.append(trap(96, 132, 104, 140, 50, 'p-blue', 'encoder'))
g.append(text(148, 222, 'q_φ(z | x)', 'sm', 'middle'))
g.append('<g class="p-blue">' + arrow(200, 120, 246, 86) + arrow(200, 144, 246, 168) + '</g>')
g.append('<g class="p-blue"><rect class="pf" x="248" y="64" width="64" height="44" rx="8" style="stroke-width:2"/></g>' + tex(280, 92, r'\(\boldsymbol\mu\)', 'pt h', 'middle', 18))
g.append('<g class="p-blue"><rect class="pf" x="248" y="146" width="64" height="44" rx="8" style="stroke-width:2"/></g>' + tex(280, 174, r'\(\boldsymbol\sigma\)', 'pt h', 'middle', 18))
g.append('<g class="p-gold"><rect class="pf" x="248" y="222" width="64" height="44" rx="8" style="stroke-width:2"/></g>' + tex(280, 250, r'\(\boldsymbol\varepsilon\)', 'pt h', 'middle', 18))
g.append(text(280, 288, 'ε ~ N(0, I): outside noise', 'sm', 'middle'))
g.append('<g class="p-slate">' + arrow(312, 86, 370, 120) + arrow(312, 168, 352, 150) + arrow(312, 244, 352, 166) + '</g>')
g.append('<g class="p-slate"><circle class="pf" cx="362" cy="158" r="11" style="stroke-width:1.8"/></g>' + text(362, 163, '×', 'h', 'middle'))
g.append('<g class="p-slate">' + arrow(372, 152, 384, 140) + '</g>')
g.append('<g class="p-orange"><rect class="pf" x="384" y="100" width="56" height="62" rx="8" style="stroke-width:2.4"/></g>' + tex(412, 136, r'\(\mathbf z\)', 'pt h', 'middle', 20))
g.append(tex(412, 196, r'\(\mathbf z = \boldsymbol\mu + \boldsymbol\sigma \odot \boldsymbol\varepsilon\)', 'pt', 'middle', 15))
g.append(trap(456, 132, 96, 140, 50, 'p-purple', 'decoder', right=False))
g.append(text(504, 222, 'p_θ(x | z)', 'sm', 'middle'))
g.append(thumb(560, 96, rec_k, 72))
g.append(text(596, 190, 'x̂', 'h', 'middle'))
g.append('<g class="p-rose"><path class="ps" d="M46,90 C46,28 596,28 596,90" style="fill:none;stroke-width:1.6;stroke-dasharray:5 4"/></g>')
g.append('<g class="p-rose">' + text(320, 22, 'loss 1: reconstruction error between x and x̂', 'pt sm', 'middle') + '</g>')
g.append('<g class="p-teal">' + text(148, 252, 'loss 2: KL(N(μ, σ²) ‖ N(0, I))', 'pt sm', 'middle') + '</g>')
g.append('</svg>'); out['arch'] = ''.join(g)

# ---------------- 5. ELBO as a bar ----------------
g = ['<svg class="fig big" viewBox="0 0 640 210" role="img" aria-label="The log-likelihood log p(x) drawn as a bar. It splits into the ELBO, which we can compute and maximize, and a gap equal to the KL divergence between the encoder q(z | x) and the true posterior p(z | x), which is never negative. The ELBO itself is the reconstruction term minus the KL divergence to the prior.">']
x0, x1, xm = 40, 600, 470
g.append(f'<g class="p-blue"><rect class="pf" x="{x0}" y="40" width="{x1-x0}" height="36" rx="6" style="stroke-width:2"/></g>')
g.append(tex((x0 + x1) / 2, 64, r'\(\log p_\theta(\mathbf x)\): what we want (cannot compute)', 'pt h', 'middle', 15))
g.append(f'<g class="p-teal"><rect class="pf" x="{x0}" y="96" width="{xm-x0}" height="36" rx="6" style="stroke-width:2"/></g>')
g.append(tex((x0 + xm) / 2, 120, r'ELBO: what we maximize', 'pt h', 'middle', 15))
g.append(f'<g class="p-rose"><rect class="pf" x="{xm+4}" y="96" width="{x1-xm-4}" height="36" rx="6" style="stroke-width:2;stroke-dasharray:5 3"/></g>')
g.append(tex((xm + x1) / 2, 120, r'gap \(\ge 0\)', 'pt h', 'middle', 15))
g.append(tex((xm + x1) / 2, 158, r'\(\mathrm{KL}(q_\phi(\mathbf z|\mathbf x)\,\|\,p_\theta(\mathbf z|\mathbf x))\)', 'pt sm', 'middle', 13))
g.append(tex((x0 + xm) / 2, 158, r'\(=\) reconstruction \(-\) \(\mathrm{KL}(q_\phi(\mathbf z|\mathbf x)\,\|\,p(\mathbf z))\)', 'pt sm', 'middle', 14))
g.append(text(320, 196, 'a better encoder shrinks the gap; a better decoder raises both bars', 'sm', 'middle'))
g.append('</svg>'); out['elbo'] = ''.join(g)

# ---------------- 6. interpolation: AE versus VAE ----------------
a_i, b_i = 9, 20   # test digit 2 -> test digit 6
steps = np.linspace(0, 1, 8)
g = ['<svg class="fig big" viewBox="0 0 640 220" role="img" aria-label="Walking in a straight line through the latent space from the code of a 2 to the code of a 6, decoding 8 points along the way. Top row, autoencoder: the middle of the path crosses empty space and decodes to smudges that are no digit. Bottom row, VAE: every step decodes to a plausible digit, passing through a 3, a 9 and a 0 on the way.">']
for r, m in enumerate(['ae', 'vae']):
    za, zb = codes[m][a_i, :2], codes[m][b_i, :2]
    imgs = decode(m, [za + t * (zb - za) for t in steps])
    y = 34 + r * 96
    g.append(f'<g class="{"p-purple" if r == 0 else "p-teal"}">' + (text(6, y + 27, 'auto-', 'pt sm', 'start', ' style="font-weight:700"') + text(6, y + 42, 'encoder', 'pt sm', 'start', ' style="font-weight:700"') if r == 0 else text(6, y + 35, 'VAE', 'pt h', 'start')) + '</g>')
    for j, im in enumerate(imgs):
        g.append(thumb(64 + j * 72, y, im, 60))
g.append(text(94, 22, f'from a {labels[a_i]}', 'sm', 'middle')); g.append(text(568, 22, f'to a {labels[b_i]}', 'sm', 'middle'))
g.append('<g class="p-slate">' + arrow(150, 20, 520, 20, w=1.4) + '</g>')
g.append(text(320, 214, 'z = (1 − t) z_A + t z_B, t from 0 to 1, each z decoded', 'sm', 'middle'))
g.append('</svg>'); out['interp'] = ''.join(g)
nums['interp_from_to'] = [labels[a_i], labels[b_i]]

# ---------------- 7. denoising autoencoder ----------------
k = 5
noisy = np.clip(test[k] + np.random.default_rng(4).normal(0, .35, 64), 0, 1)
g = ['<svg class="fig big" viewBox="0 0 640 170" role="img" aria-label="A denoising autoencoder. A clean digit has noise added; the network gets the noisy version as input but is trained to output the clean original. To succeed it must learn what digits look like.">']
g.append(thumb(20, 40, test[k], 80)); g.append(text(60, 146, 'clean x', 'h', 'middle'))
g.append('<g class="p-rose">' + arrow(108, 80, 168, 80) + text(138, 68, '+ noise', 'pt sm', 'middle') + '</g>')
g.append(thumb(176, 40, noisy, 80)); g.append(text(216, 146, 'noisy x̃ (input)', 'h', 'middle'))
g.append('<g class="p-blue">' + arrow(264, 80, 296, 80) + '</g>')
g.append(trap(300, 80, 60, 90, 34, 'p-blue', ''))
g.append(f'<g class="p-orange"><rect class="pf" x="362" y="64" width="18" height="32" rx="4" style="stroke-width:2"/></g>')
g.append(trap(382, 80, 60, 90, 34, 'p-purple', '', right=False))
g.append(text(371, 146, 'autoencoder', 'h', 'middle'))
g.append('<g class="p-purple">' + arrow(446, 80, 478, 80) + '</g>')
g.append(thumb(486, 40, test[k], 80)); g.append(text(526, 146, 'target: clean x', 'h', 'middle'))
g.append('</svg>'); out['dae'] = ''.join(g)

json.dump(out, open(os.path.join(HERE, 'fig122.json'), 'w'))
print(json.dumps(nums, indent=1, default=float))

if '--paste' in sys.argv:
    p = os.path.join(HERE, '../../site/lectures/ch12/02-autoencoders-vae.html')
    s = open(p).read()
    for k, v in out.items():
        v = v.replace('<svg ', f'<svg data-fig="{k}" ', 1)
        s2 = s.replace(f'<!--FIG:{k}-->', v)
        if s2 == s:
            s2 = re.sub(r'<svg data-fig="%s" .*?</svg>' % k, lambda m: v, s, flags=re.S)
        s = s2
    open(p, 'w').write(s)
    print('pasted into', p)
