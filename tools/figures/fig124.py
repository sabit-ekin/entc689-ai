# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==1.26.4", "scikit-learn==1.4.2"]
# ///
"""Figures of Section 12.4 (diffusion models). Writes fig124.json (one SVG string per figure) and prints the
numbers quoted in the text.   cd tools/figures && uv run fig124.py
Then paste with:  uv run fig124.py --paste   (replaces <!--FIG:name--> markers, or an existing figure that
carries data-fig="name", in site/lectures/ch12/04-diffusion.html).

Everything uses exact formulas, no trained network: the data are small Gaussian mixtures, whose noised
versions are again Gaussian mixtures, so the score (and the ideal noise prediction) is known in closed form."""
import json, math, os, re, sys
import numpy as np
from sklearn.datasets import load_digits
from svgkit import f, arrow, text, tex

HERE = os.path.dirname(os.path.abspath(__file__))
out, nums = {}, {}

# ---------------- schedules ----------------
T = 1000
beta = np.linspace(1e-4, 0.02, T)                      # linear schedule of Ho et al. (2020)
abar = np.cumprod(1 - beta)                             # abar[t-1] = alpha-bar_t
def cos_abar(T=1000, s=0.008):                          # cosine schedule of Nichol and Dhariwal (2021), beta clipped at 0.999
    fc = lambda t: np.cos((t / T + s) / (1 + s) * np.pi / 2) ** 2
    ab = fc(np.arange(0, T + 1)) / fc(0)
    b = np.minimum(1 - ab[1:] / ab[:-1], 0.999)
    return np.cumprod(1 - b)
abar_c = cos_abar()
AB = lambda t: 1.0 if t == 0 else abar[t - 1]
for t in [1, 100, 250, 500, 750, 1000]:
    nums[f'lin_abar_{t}'] = float(abar[t - 1]); nums[f'lin_sqrt_{t}'] = float(np.sqrt(abar[t - 1]))
    nums[f'lin_noise_{t}'] = float(np.sqrt(1 - abar[t - 1])); nums[f'cos_abar_{t}'] = float(abar_c[t - 1])
nums['lin_half_signal_t'] = int(np.argmax(np.sqrt(abar) < 0.5) + 1)
nums['cos_half_signal_t'] = int(np.argmax(np.sqrt(abar_c) < 0.5) + 1)
nums['beta_1'], nums['beta_T'] = float(beta[0]), float(beta[-1])
# worked example: one pixel x0 = 0.8, t = 250, eps = -0.5
x0, e = 0.8, -0.5
nums['ex_jump'] = float(np.sqrt(abar[249]) * x0 + np.sqrt(1 - abar[249]) * e)
# worked example: denoising score matching / Tweedie on N(2, 0.5^2), abar = 0.25, x_t = 0
mu0, s0, ab_, xt = 2.0, 0.5, 0.25, 0.0
m, v = np.sqrt(ab_) * mu0, ab_ * s0 ** 2 + 1 - ab_
sc = -(xt - m) / v; eh = -np.sqrt(1 - ab_) * sc; x0h = (xt - np.sqrt(1 - ab_) * eh) / np.sqrt(ab_)
nums.update(dsm_mean=m, dsm_var=v, dsm_score=sc, dsm_eps=eh, dsm_x0hat=x0h,
            dsm_x0hat_direct=mu0 + s0 ** 2 * np.sqrt(ab_) / v * (xt - m))

# ---------------- digits ----------------
dg = load_digits(); IM = dg.images / 16.0
digit = IM[np.where(dg.target == 3)[0][2]] * 2 - 1          # pixels scaled to [-1, 1]
rng = np.random.default_rng(4)
EPS = rng.standard_normal((8, 8))
def noisy(img, t, eps=EPS): a = AB(t); return np.sqrt(a) * img + np.sqrt(1 - a) * eps

def thumb(x0, y0, img, s=7.0, frame='var(--line)'):
    """img in [-1, 1]; drawn as ink with opacity (v+1)/2, all 64 pixels."""
    r = [f'<rect x="{f(x0-1)}" y="{f(y0-1)}" width="{f(8*s+2)}" height="{f(8*s+2)}" rx="2" style="fill:var(--surface);stroke:{frame}"/>']
    for i in range(8):
        for j in range(8):
            v = float(np.clip((img[i, j] + 1) / 2, 0, 1))
            if v > 0.04:
                r.append(f'<rect x="{f(x0 + j*s)}" y="{f(y0 + i*s)}" width="{f(s)}" height="{f(s)}" style="fill:var(--ink);opacity:{v:.2f}"/>')
    return ''.join(r)

# ---------------- 1. the idea: destroy, then learn to undo ----------------
ts = [0, 60, 150, 300, 500, 1000]
g = ['<svg class="fig big" viewBox="0 0 640 250" role="img" aria-label="Top row: a handwritten 3 gets more and more noise added in six steps until it is pure noise. Bottom row: the same pictures in reverse order, from pure noise back to the clean 3. The top direction is a fixed recipe; the bottom direction is what the network learns.">']
X = [30 + 104 * i for i in range(6)]
for i, t in enumerate(ts):
    g.append(thumb(X[i], 40, noisy(digit, t)))
    g.append(text(X[i] + 28, 116, f't = {t}', 'sm', 'middle'))
for i, t in enumerate(ts[::-1]):
    g.append(thumb(X[i], 150, noisy(digit, t)))
g.append(f'<g class="p-orange">{arrow(40, 26, 600, 26, w=2.4)}{text(320, 18, "forward: add a little noise at each step (fixed, no learning)", "pt h", "middle")}</g>')
g.append(f'<g class="p-blue">{arrow(40, 222, 600, 222, w=2.4)}{text(320, 244, "reverse: remove a little noise at each step (a learned network)", "pt h", "middle")}</g>')
g.append('</svg>'); out['idea'] = ''.join(g)

# ---------------- 2. the Markov chain (after Figure 2 of Ho et al., 2020) ----------------
g = ['<svg class="fig big" viewBox="0 0 640 216" role="img" aria-label="A chain of images from x_T (pure noise) on the left to x_0 (a clean digit) on the right, with x_t and x_(t-1) in the middle. Solid arrows to the right are the learned reverse steps p_theta of x_(t-1) given x_t; dashed arrows to the left are the fixed forward steps q of x_t given x_(t-1).">']
nodes = [(40, 1000, r'\(\mathbf{x}_T\)'), (250, 420, r'\(\mathbf{x}_t\)'), (390, 380, r'\(\mathbf{x}_{t-1}\)'), (544, 0, r'\(\mathbf{x}_0\)')]
for x, t, lab in nodes:
    g.append(thumb(x, 64, noisy(digit, t)))
    g.append(tex(x + 28, 148, lab, 'ink', 'middle', 17))
for xa, xb in [(104, 244), (456, 538)]:
    g.append(f'<g class="p-slate">' + ''.join(f'<circle class="pd" cx="{f(xa + (xb - xa) * k / 4)}" cy="92" r="2.4"/>' for k in (1, 2, 3)) + '</g>')
g.append(f'<g class="p-blue">{arrow(316, 80, 384, 80, w=2.6)}</g>')
g.append(tex(350, 54, r'\(p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t)\)', 'pt p-blue', 'middle', 15, 'p-blue'))
g.append(f'<g class="p-orange">{arrow(384, 106, 316, 106, w=2.2).replace('stroke-width:2.2"', 'stroke-width:2.2;stroke-dasharray:5 4"', 1)}</g>')
g.append(tex(350, 128, r'\(q(\mathbf{x}_t \mid \mathbf{x}_{t-1})\)', 'pt', 'middle', 15, 'p-orange'))
g.append(f'<g class="p-blue">{text(320, 190, "generate: right, one learned step at a time", "pt sm", "middle")}</g>')
g.append(f'<g class="p-orange">{text(320, 206, "train: noise images to the left with the fixed recipe", "pt sm", "middle")}</g>')
g.append('</svg>'); out['chain'] = ''.join(g)

# ---------------- 3. why small steps: the reverse of one step is a bell, the reverse of all steps is not ----------------
W1 = [0.5, 0.5]; M1 = [-1.5, 1.5]; S1 = 0.3
def mix_pdf(x, ab, w=W1, m=M1, s=S1):
    v = ab * s * s + 1 - ab
    return sum(wk * np.exp(-0.5 * (x - np.sqrt(ab) * mk) ** 2 / v) / np.sqrt(2 * np.pi * v) for wk, mk in zip(w, m))
tq, xt_ = 500, 0.15
grid = np.linspace(-3.2, 3.2, 1281)
def back(s_):
    a_t, a_s = AB(tq), AB(s_)
    r = a_t / a_s
    post = mix_pdf(grid, a_s) * np.exp(-0.5 * (xt_ - np.sqrt(r) * grid) ** 2 / (1 - r))
    return post / (post.sum() * (grid[1] - grid[0]))
p_small, p_all = back(tq - 10), back(0)
mean_s = (grid * p_small).sum() * (grid[1] - grid[0]); sd_s = np.sqrt(((grid - mean_s) ** 2 * p_small).sum() * (grid[1] - grid[0]))
nums.update(small_t=tq, small_xt=xt_, small_mean=float(mean_s), small_sd=float(sd_s),
            all_left_mass=float(p_all[grid < 0].sum() * (grid[1] - grid[0])))
g = ['<svg class="fig big" viewBox="0 0 640 230" role="img" aria-label="Two plots for the same noisy value x_t at step 500. Left: where x at step 490 could have been, one small step back: a single narrow bell. Right: where the clean x_0 could have been, all the way back: two separate peaks.">']
for k, (pp, ttl, col) in enumerate([(p_small, 'one small step back: x at t − 10', 'p-blue'), (p_all, 'all the way back: x₀', 'p-orange')]):
    ox = 20 + k * 320; W_, H_ = 280, 150; base = 190
    tx = lambda x, ox=ox: ox + (x + 3.2) / 6.4 * W_
    ymax = pp.max() * 1.08
    ty = lambda y: base - y / ymax * H_
    g.append(f'<line class="axis" x1="{f(ox)}" y1="{base}" x2="{f(ox + W_)}" y2="{base}"/>')
    d = 'M' + ' L'.join(f'{f(tx(x))},{f(ty(y))}' for x, y in zip(grid[::8], pp[::8]))
    g.append(f'<g class="{col}"><path class="ps" d="{d} L{f(tx(3.2))},{base} L{f(tx(-3.2))},{base} z" style="stroke-width:2.4;fill:var(--ps);fill-opacity:.25"/></g>')
    for v in (-2, 0, 2):
        g.append(text(tx(v), base + 16, str(v).replace('-', '−'), 'sm', 'middle'))
    g.append(f'<g class="{col}">{text(ox + W_ / 2, 22, ttl, "pt h", "middle")}</g>')
g.append('</svg>'); out['small'] = ''.join(g)

# ---------------- 4. the denoiser: predict the noise ----------------
t4 = 300; e4 = rng.standard_normal((8, 8)); xt4 = noisy(digit, t4, e4)
x0hat = (xt4 - np.sqrt(1 - AB(t4)) * e4) / np.sqrt(AB(t4))
g = ['<svg class="fig big" viewBox="0 0 640 220" role="img" aria-label="A noisy digit x_t and the step number t go into a network box labeled epsilon_theta. Out comes its guess of the noise that was added. Subtracting the scaled noise and rescaling gives an estimate of the clean digit.">']
g.append(thumb(14, 60, xt4)); g.append(tex(42, 142, r'\(\mathbf{x}_t\)', 'ink', 'middle', 16)); g.append(text(42, 166, f't = {t4}', 'sm', 'middle'))
g.append(f'<g class="p-slate">{arrow(78, 88, 150, 88, w=2.2)}</g>')
g.append('<g class="p-purple"><rect class="pf" x="152" y="52" width="150" height="74" rx="12" style="stroke-width:2"/></g>')
g.append(tex(227, 86, r'\(\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\)', 'ink', 'middle', 17)); g.append(text(227, 112, 'a U-Net', 'sm', 'middle'))
g.append(f'<g class="p-slate">{arrow(302, 88, 360, 88, w=2.2)}</g>')
g.append(thumb(364, 60, e4)); g.append(text(392, 142, 'predicted noise', 'sm', 'middle'))
g.append(f'<g class="p-slate">{arrow(428, 88, 500, 88, w=2.2)}</g>')
g.append(text(464, 76, 'remove it', 'sm', 'middle'))
g.append(thumb(504, 60, np.clip(x0hat, -1, 1))); g.append(tex(532, 142, r'\(\hat{\mathbf{x}}_0\)', 'ink', 'middle', 16))
g.append(f'<g class="p-teal">{text(320, 200, "training compares the predicted noise with the noise that was really added", "pt sm", "middle")}</g>')
g.append('</svg>'); out['denoise'] = ''.join(g)

# ---------------- 2-D mixtures used by the score, sampling and steps figures ----------------
def ring(K=8, R=1.6, s=0.12):
    th = 2 * np.pi * np.arange(K) / K
    return np.ones(K) / K, np.c_[R * np.cos(th), R * np.sin(th)], s
def score2(x, ab, w, M, s):
    """score of the noised mixture sum_k w_k N(sqrt(ab) m_k, (ab s^2 + 1 - ab) I) at points x (n x 2)."""
    v = ab * s * s + 1 - ab
    d = x[:, None, :] - np.sqrt(ab) * M[None]
    lw = np.log(w)[None] - 0.5 * (d ** 2).sum(-1) / v
    r = np.exp(lw - lw.max(1, keepdims=True)); r /= r.sum(1, keepdims=True)
    return -(r[:, :, None] * d).sum(1) / v

def sample(n, steps, ddim, w, M, s, seed=0):
    rr = np.random.default_rng(seed)
    tau = np.unique(np.round(np.linspace(0, T, steps + 1)).astype(int))   # 0 = clean
    x = rr.standard_normal((n, 2))
    for i in range(len(tau) - 1, 0, -1):
        t, tp = tau[i], tau[i - 1]
        a, ap = AB(t), AB(tp)
        eh = -np.sqrt(1 - a) * score2(x, a, w, M, s)
        x0 = (x - np.sqrt(1 - a) * eh) / np.sqrt(a)
        if ddim:
            x = np.sqrt(ap) * x0 + np.sqrt(1 - ap) * eh
        else:                                                    # DDPM ancestral step with the posterior variance
            b = 1 - a / ap
            mean = (x - b / np.sqrt(1 - a) * eh) / np.sqrt(1 - b)
            var = b * (1 - ap) / (1 - a)
            x = mean + (np.sqrt(var) * rr.standard_normal(x.shape) if tp > 0 else 0)
    return x
def on_target(x, M, s):
    d = np.sqrt(((x[:, None, :] - M[None]) ** 2).sum(-1)).min(1)
    return float((d < 3 * s).mean())

w8, M8, s8 = ring()
cfgs = [('DDPM, 1000 steps', 1000, False), ('DDIM, 50 steps', 50, True), ('DDIM, 10 steps', 10, True), ('DDIM, 2 steps', 2, True)]
res = []
for name, st, dd in cfgs:
    xs = sample(260, st, dd, w8, M8, s8, seed=3)
    res.append((name, xs, on_target(xs, M8, s8)))
    nums['steps_' + name] = res[-1][2]

# ---------------- 5. the score: arrows that point uphill ----------------
g = ['<svg class="fig big" viewBox="0 0 640 260" role="img" aria-label="Left: a one-dimensional density with two peaks, and arrows under it showing the score: they point toward the nearer peak and are long where the density falls off steeply. Right: the same idea in two dimensions, a field of arrows over the contour lines of a two-peak density, all pointing toward the peaks.">']
W2 = np.array([0.3, 0.7]); M2 = np.array([[-1.4, 0.5], [1.2, -0.4]]); S2 = 0.45
# left: 1-D
xs1 = np.linspace(-3, 3, 400)
p1 = 0.3 * np.exp(-0.5 * ((xs1 + 1.5) / 0.5) ** 2) + 0.7 * np.exp(-0.5 * ((xs1 - 1.5) / 0.5) ** 2)
p1 /= 0.5 * np.sqrt(2 * np.pi)
ox, W_, base, H_ = 20, 280, 160, 120
tx = lambda x: ox + (x + 3) / 6 * W_; ty = lambda y: base - y / p1.max() * H_
g.append(f'<line class="axis" x1="{ox}" y1="{base}" x2="{ox + W_}" y2="{base}"/>')
g.append('<g class="p-slate"><path class="ps" d="M' + ' L'.join(f'{f(tx(a))},{f(ty(b))}' for a, b in zip(xs1[::4], p1[::4])) + f' L{f(tx(3))},{base} L{f(tx(-3))},{base} z" style="stroke-width:2;fill:var(--ps);fill-opacity:.18"/></g>')
for xv in np.linspace(-2.75, 2.75, 12):
    r0 = 0.3 * np.exp(-0.5 * ((xv + 1.5) / 0.5) ** 2); r1 = 0.7 * np.exp(-0.5 * ((xv - 1.5) / 0.5) ** 2)
    sc1 = (r0 * -(xv + 1.5) + r1 * -(xv - 1.5)) / (0.25 * (r0 + r1))
    L = float(np.clip(sc1 * 8, -34, 34))
    if abs(L) > 3:
        g.append(f'<g class="p-teal">{arrow(tx(xv), base + 30, tx(xv) + L, base + 30, w=2, head=7)}</g>')
    else:
        g.append(f'<g class="p-teal"><circle class="pd" cx="{f(tx(xv))}" cy="{base + 30}" r="2.6"/></g>')
g.append(f'<g class="p-slate">{text(ox + W_ / 2, 22, "density p(x)", "pt h", "middle")}</g>')
g.append(f'<g class="p-teal">{text(ox + W_ / 2, base + 58, "score: arrows point uphill", "pt sm", "middle")}</g>')
# right: 2-D
ox2, oy2, sc = 340, 130, 46
X2 = lambda x: ox2 + 140 + x * sc; Y2 = lambda y: oy2 - y * sc
g.append(f'<rect x="{ox2}" y="30" width="280" height="200" rx="10" style="fill:var(--sunk);stroke:var(--line)"/>')
for (mx, my), wk in zip(M2, W2):
    for kk, rad in enumerate([0.5, 1.0, 1.6]):
        g.append(f'<g class="p-slate"><ellipse class="ps" cx="{f(X2(mx))}" cy="{f(Y2(my))}" rx="{f(rad * S2 * sc * (1.25 if wk > .5 else 1))}" ry="{f(rad * S2 * sc * (1.25 if wk > .5 else 1))}" style="stroke-width:1.2;fill:none;opacity:{.8 - .2 * kk}"/></g>')
for gx in np.linspace(-2.7, 2.7, 13):
    for gy in np.linspace(-1.9, 1.9, 9):
        p = np.array([[gx, gy]])
        s_ = score2(p, 1.0, W2, M2, S2)[0]
        nrm = np.hypot(*s_); Lp = min(nrm * 3.2, 15)
        if nrm < 1e-6: continue
        ux, uy = s_ / nrm
        g.append(f'<g class="p-teal">{arrow(X2(gx), Y2(gy), X2(gx) + ux * Lp, Y2(gy) - uy * Lp, w=1.4, head=5)}</g>')
g.append(f'<g class="p-teal">{text(ox2 + 140, 22, "score field in 2-D", "pt h", "middle")}</g>')
g.append('</svg>'); out['score'] = ''.join(g)

# ---------------- 6. steps: fewer steps, worse samples ----------------
g = ['<svg class="fig big" viewBox="0 0 640 210" role="img" aria-label="Four panels of samples from the same eight-cluster ring, made with an exact noise predictor: DDPM with 1000 steps and DDIM with 50 steps both land on the eight clusters; DDIM with 10 steps is a little blurrier; DDIM with 2 steps puts many points between the clusters.">']
for k, (name, xs, sh) in enumerate(res):
    ox = 8 + k * 158; cx, cy, scl = ox + 73, 102, 34
    g.append(f'<rect x="{ox}" y="28" width="146" height="146" rx="8" style="fill:var(--sunk);stroke:var(--line)"/>')
    g.append('<g class="p-slate">' + ''.join(f'<circle class="ps" cx="{f(cx + a * scl)}" cy="{f(cy - b * scl)}" r="{f(3 * s8 * scl)}" style="fill:none;stroke-width:1;opacity:.5"/>' for a, b in M8) + '</g>')
    col = 'p-blue' if sh > 0.9 else 'p-orange'
    g.append(f'<g class="{col}">' + ''.join(f'<circle class="pd" cx="{f(cx + a * scl)}" cy="{f(cy - b * scl)}" r="1.5"/>' for a, b in xs if abs(a) < 2.1 and abs(b) < 2.1) + '</g>')
    g.append(text(ox + 73, 20, name, 'h', 'middle'))
    g.append(f'<g class="{col}">{text(ox + 73, 194, f"{round(sh * 100)} % on a cluster", "pt sm", "middle")}</g>')
g.append('</svg>'); out['steps'] = ''.join(g)

# ---------------- 7. reverse sampling, frame by frame (static version of the simulation) ----------------
rr = np.random.default_rng(5)
tau = np.unique(np.round(np.linspace(0, T, 101)).astype(int))
x = rr.standard_normal((200, 2)); frames = {1000: x.copy()}
for i in range(len(tau) - 1, 0, -1):
    t, tp = tau[i], tau[i - 1]; a, ap = AB(t), AB(tp)
    eh = -np.sqrt(1 - a) * score2(x, a, w8, M8, s8)
    b = 1 - a / ap
    x = (x - b / np.sqrt(1 - a) * eh) / np.sqrt(1 - b) + (np.sqrt(b * (1 - ap) / (1 - a)) * rr.standard_normal(x.shape) if tp > 0 else 0)
    if tp in (600, 300, 150, 0): frames[tp] = x.copy()
g = ['<svg class="fig big" viewBox="0 0 640 170" role="img" aria-label="Five snapshots of 200 points during reverse diffusion on an eight-cluster ring: at t = 1000 a round cloud of noise, at 600 still a cloud, at 300 the ring starts to show, at 150 eight blurry clusters, at 0 eight sharp clusters.">']
for k, t in enumerate([1000, 600, 300, 150, 0]):
    ox = 6 + k * 127; cx, cy, scl = ox + 59, 88, 22
    g.append(f'<rect x="{ox}" y="28" width="118" height="118" rx="8" style="fill:var(--sunk);stroke:var(--line)"/>')
    g.append('<g class="p-blue">' + ''.join(f'<circle class="pd" cx="{f(cx + a * scl)}" cy="{f(cy - b * scl)}" r="1.4"/>' for a, b in frames[t] if abs(a) < 2.6 and abs(b) < 2.6) + '</g>')
    g.append(text(ox + 59, 20, f't = {t}', 'h', 'middle'))
g.append(f'<g class="p-blue">{arrow(40, 160, 600, 160, w=2, head=8)}</g>')
g.append('</svg>'); out['revframes'] = ''.join(g)

# ---------------- 8. forward SDE and probability-flow ODE in 1-D ----------------
# VP SDE of Song et al. (2021): beta(s) = 0.1 + 19.9 s on s in [0, 1]; abar(s) = exp(-(0.1 s + 9.95 s^2))
W3, M3, S3 = np.array([0.35, 0.65]), np.array([-1.3, 1.1]), 0.22
bf = lambda s: 0.1 + 19.9 * s
abf = lambda s: np.exp(-(0.1 * s + 9.95 * s * s))
def score1(x, ab):
    v = ab * S3 ** 2 + 1 - ab
    d = x[:, None] - np.sqrt(ab) * M3[None]
    lw = np.log(W3)[None] - 0.5 * d ** 2 / v
    r = np.exp(lw - lw.max(1, keepdims=True)); r /= r.sum(1, keepdims=True)
    return -(r * d).sum(1) / v
def pdf1(x, ab):
    v = ab * S3 ** 2 + 1 - ab
    return sum(wk * np.exp(-0.5 * (x - np.sqrt(ab) * mk) ** 2 / v) / np.sqrt(2 * np.pi * v) for wk, mk in zip(W3, M3))
N3, K3 = 12, 400; ds = 1 / K3
r3 = np.random.default_rng(8)
kk = r3.random(N3) < W3[0]; xf = np.where(kk, M3[0], M3[1]) + S3 * r3.standard_normal(N3)
fw = [xf.copy()]
for i in range(K3):
    s = i * ds
    xf = xf - 0.5 * bf(s) * xf * ds + np.sqrt(bf(s) * ds) * r3.standard_normal(N3); fw.append(xf.copy())
xo = np.linspace(-2.2, 2.2, N3); od = [xo.copy()]
for i in range(K3, 0, -1):          # probability-flow ODE, integrated backward in time (Euler)
    s = i * ds
    xo = xo + (0.5 * bf(s) * xo + 0.5 * bf(s) * score1(xo, abf(s))) * ds; od.append(xo.copy())
od = od[::-1]                        # od[i] is the state at s = i * ds
nums['ode_end_left_share'] = float((od[0] < 0).mean())
g = ['<svg class="fig big" viewBox="0 0 640 250" role="img" aria-label="Two panels with time running from the data (left) to noise (right). Gray curves turned sideways show the density at five times: two peaks at the start, one wide bell at the end. Left panel: twelve jagged random paths of the forward process carry data points into noise. Right panel: twelve smooth paths of the probability-flow equation carry noise points back to the two peaks.">']
for k in range(2):
    ox = 14 + k * 316; W_, top, H_ = 296, 34, 186
    tx = lambda s, ox=ox: ox + 10 + s * (W_ - 20); ty = lambda y: top + H_ / 2 - y / 3.0 * (H_ / 2)
    g.append(f'<rect x="{ox}" y="{top}" width="{W_}" height="{H_}" rx="8" style="fill:var(--sunk);stroke:var(--line)"/>')
    yy = np.linspace(-3, 3, 121)
    for s in (0, 0.25, 0.5, 0.75, 1.0):
        pp = pdf1(yy, abf(s)); xx0 = tx(s)
        pts = ' L'.join(f'{f(xx0 + 30 * q / 1.0)},{f(ty(y))}' for y, q in zip(yy, pp))
        g.append(f'<g class="p-slate"><path class="ps" d="M{f(xx0)},{f(ty(-3))} L{pts} L{f(xx0)},{f(ty(3))}" style="stroke-width:1.2;fill:var(--ps);fill-opacity:.15"/></g>')
    paths = fw if k == 0 else od
    for j in range(N3):
        col = 'p-orange' if k == 0 else ('p-blue' if paths[0][j] > 0 else 'p-purple')
        pts = ' L'.join(f'{f(tx(i * ds))},{f(ty(np.clip(paths[i][j], -3, 3)))}' for i in range(0, K3 + 1, 8))
        g.append(f'<g class="{col}"><path class="ps" d="M{pts}" style="stroke-width:{1.2 if k == 0 else 1.8};fill:none;opacity:.9"/></g>')
    g.append(text(tx(0), top + H_ + 14, 'data', 'sm', 'middle')); g.append(text(tx(1), top + H_ + 14, 'noise', 'sm', 'middle'))
    ttl = 'forward SDE: random paths into noise' if k == 0 else 'probability-flow ODE: smooth paths back'
    g.append(f'<g class="{"p-orange" if k == 0 else "p-blue"}">{text(ox + W_ / 2, 22, ttl, "pt h", "middle")}</g>')
g.append('</svg>'); out['sde'] = ''.join(g)

# ---------------- 9. the U-Net denoiser ----------------
g = ['<svg class="fig big" viewBox="0 0 640 250" role="img" aria-label="A U-shaped network. The noisy image enters at the top left, goes down through three blocks that shrink the image and add channels, through a bottleneck, and up through three blocks that enlarge it again to the predicted noise at the top right. Skip connections join each down block to the up block at the same size. The step number t is turned into an embedding vector that is added inside every block.">']
lv = [(60, 46, 54, 64), (130, 104, 46, 50), (200, 156, 38, 38)]   # x, y, w, h of the down blocks
for i, (x, y, w_, h_) in enumerate(lv):
    g.append(f'<g class="p-blue"><rect class="pf" x="{x}" y="{y}" width="{w_}" height="{h_}" rx="6"/></g>')
    xr = 640 - x - w_
    g.append(f'<g class="p-teal"><rect class="pf" x="{xr}" y="{y}" width="{w_}" height="{h_}" rx="6"/></g>')
    g.append(f'<g class="p-slate"><line class="ps" x1="{x + w_}" y1="{y + h_ / 2}" x2="{xr}" y2="{y + h_ / 2}" style="stroke-dasharray:4 4;stroke-width:1.6"/></g>')
    if i < 2:
        nx, ny, nw, nh = lv[i + 1]
        g.append(f'<g class="p-blue">{arrow(x + w_ / 2, y + h_, nx + 4, ny + nh / 2, w=2, head=7)}</g>')
        g.append(f'<g class="p-teal">{arrow(640 - nx - 4, ny + nh / 2, xr + w_ / 2, y + h_, w=2, head=7)}</g>')
g.append('<g class="p-purple"><rect class="pf" x="282" y="196" width="76" height="34" rx="6"/></g>'); g.append(text(320, 218, 'bottleneck', 'sm', 'middle'))
g.append(f'<g class="p-blue">{arrow(238, 194, 282, 210, w=2, head=7)}</g><g class="p-teal">{arrow(358, 210, 402, 194, w=2, head=7)}</g>')
g.append(tex(87, 30, r'\(\mathbf{x}_t\) in', 'ink', 'middle', 15)); g.append(tex(553, 30, r'\(\hat{\boldsymbol\epsilon}\) out', 'ink', 'middle', 15))
g.append(text(320, 66, 'skip connections keep the fine detail', 'sm', 'middle'))
g.append('<g class="p-gold"><rect class="pf" x="18" y="200" width="92" height="34" rx="17"/></g>'); g.append(tex(64, 223, r'step \(t\)', 'ink', 'middle', 14))
g.append('<g class="p-gold">' + ''.join(f'<line class="ps" x1="110" y1="217" x2="{x + 6}" y2="{y + h_ - 6}" style="stroke-dasharray:2 3;stroke-width:1.4"/>' for x, y, w_, h_ in lv) + '</g>')
g.append(f'<g class="p-gold">{text(140, 246, "time embedding, added in every block", "pt sm", "start")}</g>')
g.append(text(20, 180, 'down: smaller, more channels', 'sm', 'start'))
g.append('</svg>'); out['unet'] = ''.join(g)

json.dump(out, open(os.path.join(HERE, 'fig124.json'), 'w'))
print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in nums.items()}, indent=1))

if '--paste' in sys.argv:
    p = os.path.join(HERE, '../../site/lectures/ch12/04-diffusion.html')
    s = open(p).read()
    for k, v in out.items():
        v = v.replace('<svg ', f'<svg data-fig="{k}" ', 1)
        s2 = s.replace(f'<!--FIG:{k}-->', v)
        if s2 == s:
            s2 = re.sub(r'<svg data-fig="%s" .*?</svg>' % k, lambda m: v, s, flags=re.S)
        s = s2
    open(p, 'w').write(s)
    print('pasted into', p)
